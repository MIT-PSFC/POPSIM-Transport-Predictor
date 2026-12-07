import chex
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import ArrayLike
from popsim import TimeDepModule
from popsim.math_utils import smooth_clamp
from popsim.ml.envs import ModuleTrainingEnv
from popsim.simulate import StepperType

from transport_study.modules.normalization import InputNormalizer

# Model types with p_oh / p_rad submodule predictors, each trained as its own prereq case
MODEL_TYPES_WITH_SUBMODULES = ("sciml-taue-scalinglaw", "sciml-taue-nn")
# The submodule pseudo-model-types of those prereq cases
SUBMODULE_MODEL_TYPES = ("p_oh", "p_rad")
# Model types the multiobjective case axis applies to: the transformer's head also predicts P_oh and P_rad for the loss to anchor
MULTIOBJECTIVE_MODEL_TYPES = ("transformer",)
# Model types fed their own predicted Wtot, their normalizer is built with_energy
MODEL_TYPES_WITH_ENERGY_INPUT = ("mlp", "transformer")


MIN_POWER = -40  # Lower bound on the predicted dW/dt [MW]
MAX_POWER = 40  # Upper bound on the predicted dW/dt [MW]
MIN_WTOT_MJ = 0.001  # Floor for predicted stored energy [MJ], keeps Wtot strictly positive

# Smoothing width of every smooth_clamp bound, as a fraction of the bound range.
# smooth_clamp is identity inside (min+width, max-width) and its gradient tail
# decays as exp(-overshoot/width), staying alive ~10x further out than tanh soft_clip
BOUND_CLAMP_WIDTH_FRAC = 0.1


@chex.dataclass
class TauePredictorOutputs:
    taue_pred: float  # [s]
    debug_info: dict | None = None


class PowerBalance(TimeDepModule):
    """Base for the time-dependent stored-energy models.

    Inputs are always in PHYSICAL units plus the device index
    Each concrete model normalizes for its neural networks internally
    (see transport_study.modules.normalization)
    physics pieces like the scaling laws and the Wtot/tau_e power balance consume the physical values.
    """

    @chex.dataclass
    class State:
        energy_mhd_MJ: float

    # The 7 physical inputs plus the device index selecting per-device normalization statistics
    Inputs = InputNormalizer.Inputs

    @chex.dataclass
    class Output:
        energy_mhd_MJ_pred: float
        P_cond_MW: float
        taue_predictor_output: TauePredictorOutputs
        # Submodule predictions, exposed so the training loss can anchor them
        # to the measured signals. NaN for model types without submodules.
        power_ohm_MW_pred: float = float("nan")
        power_radiated_MW_pred: float = float("nan")

    @staticmethod
    def positive_wtot(wtot_mj: ArrayLike) -> ArrayLike:
        """Stored energy floored to MIN_WTOT_MJ, used for outputs and physics terms.

        The Euler stepper can integrate the raw state below zero
        (nothing bounds dW/dt against it), so every consumer of the
        state goes through this floor instead of reading it raw.
        """
        return jnp.maximum(wtot_mj, MIN_WTOT_MJ)

    @staticmethod
    def bound_wtot_dot(wtot_mj: ArrayLike, wtot_mj_dot: ArrayLike) -> ArrayLike:
        """The single dW/dt path every model type routes through.

        Smooth-clamps the raw dW/dt to [MIN_POWER, MAX_POWER]
        (identity in the interior, only the edges smooth),
        then blocks further decrease once the integrated state is
        at the Wtot floor so the raw state cannot run away to large negative values.
        The clamp is the same physical prior for all model types:
        the structured models can otherwise emit unbounded dW/dt
        (P_cond at the tau_e floor, the unbounded leaky softplus P_oh/P_rad submodules).
        """
        width = BOUND_CLAMP_WIDTH_FRAC * (MAX_POWER - MIN_POWER)
        bounded = smooth_clamp(wtot_mj_dot, MIN_POWER, MAX_POWER, width, width)
        return jnp.where(wtot_mj <= MIN_WTOT_MJ, jnp.maximum(bounded, 0.0), bounded)


# The PowerBalanceSciMLTaue submodules a freeze_submodules case keeps out of the trainable selection, in both studies
FREEZABLE_SUBMODULES = ("p_oh_predictor", "p_rad_predictor")


class PowerBalanceEnv(ModuleTrainingEnv):
    module: PowerBalance
    # Keyword-only, ModuleEvalEnv's defaulted stepper precedes it
    domain_adaptation: str | None = eqx.field(static=True, kw_only=True)
    freeze_submodules: list[str] = eqx.field(static=True, default_factory=list)
    stepper: StepperType = eqx.field(static=True, default=StepperType.SIMPLE_EULER)

    def create_state(self, observations: dict[str, ArrayLike], inputs: dict[str, ArrayLike]):
        # The model files import this module, so the env imports them where it branches on the model
        from transport_study.modules.power_balance.dd_transformer import (
            WTOT_HISTORY_VAR,
            PowerBalanceTransformer,
        )

        energy_mhd_MJ = observations["energy_mhd_MJ"].data
        if isinstance(self.module, PowerBalanceTransformer):
            # Seed the Wtot history with the measured Wtot of the steps before the sample, most recent last.
            # The dataloader repeats the first step of a shot where the shot has no earlier step
            history_measured = jnp.asarray(observations[WTOT_HISTORY_VAR].data)
            history_len = self.module.history_len
            if history_measured.shape[-1] < history_len:
                num_steps_held = history_measured.shape[-1]
                raise ValueError(f"The dataloader holds {num_steps_held} steps of Wtot history, the transformer needs {history_len}.")
            history = history_measured[..., -history_len:]
            energy_mhd_MJ = jnp.asarray(energy_mhd_MJ)
            return PowerBalanceTransformer.State(energy_mhd_MJ=energy_mhd_MJ, history=history)
        return PowerBalance.State(energy_mhd_MJ=energy_mhd_MJ)

    @staticmethod
    def create_inputs(inputs: dict[str, ArrayLike]):
        # Top-level module inputs are always in physical units,
        # normalization happens inside the modules
        return InputNormalizer.inputs_from_dict(inputs)

    def get_trainable(self):
        """Trainable leaves for the optimizer partition.

        Selects NN leaves explicitly, never whole modules
        normalizer statistics are ordinary array leaves on every module and must stay frozen
        (a broad eqx.filter over a module would silently train them)
        """
        from transport_study.modules.power_balance.dd_mlp import PowerBalanceMLP
        from transport_study.modules.power_balance.dd_transformer import (
            PowerBalanceTransformer,
        )
        from transport_study.modules.power_balance.sciml_taue import (
            PowerBalanceSciMLTaue,
        )
        from transport_study.modules.power_balance.sciml_taue_nn import (
            PowerBalanceSciMLTaueNN,
        )
        from transport_study.modules.power_balance.sciml_taue_scalinglaw import (
            SCALING_LAW_FIELDS,
            PowerBalanceSciMLTaueScalingLaw,
        )

        if self.domain_adaptation == "transfer":
            last_layer_leaves = []
            if isinstance(self.module, PowerBalanceMLP):
                last_layer_leaves += [
                    self.module.nn.layers[-1].weight,
                    self.module.nn.layers[-1].bias,
                ]
            if isinstance(self.module, PowerBalanceTransformer):
                last_layer_leaves += [
                    self.module.head.layers[-1].weight,
                    self.module.head.layers[-1].bias,
                ]
            if isinstance(self.module, PowerBalanceSciMLTaueNN):
                last_layer_leaves += [
                    self.module.taue_predictor.nn.layers[-1].weight,
                    self.module.taue_predictor.nn.layers[-1].bias,
                ]
            if isinstance(self.module, PowerBalanceSciMLTaueScalingLaw):
                # No last-layer analog, fine-tune all three coefficient dicts
                for name in SCALING_LAW_FIELDS:
                    scaling = getattr(self.module.taue_predictor, name)
                    last_layer_leaves += list(scaling.values())
            if isinstance(self.module, PowerBalanceSciMLTaue):
                if "p_oh_predictor" not in self.freeze_submodules:
                    last_layer_leaves += [
                        self.module.p_oh_predictor.nn.layers[-1].weight,
                        self.module.p_oh_predictor.nn.layers[-1].bias,
                    ]
                if "p_rad_predictor" not in self.freeze_submodules:
                    last_layer_leaves += [
                        self.module.p_rad_predictor.nn.layers[-1].weight,
                        self.module.p_rad_predictor.nn.layers[-1].bias,
                    ]
            return last_layer_leaves

        trainable_leaves = {}
        if isinstance(self.module, PowerBalanceSciMLTaue):
            if "p_oh_predictor" not in self.freeze_submodules:
                trainable_leaves["p_oh_predictor"] = eqx.filter(self.module.p_oh_predictor.nn, eqx.is_inexact_array)
            if "p_rad_predictor" not in self.freeze_submodules:
                trainable_leaves["p_rad_predictor"] = eqx.filter(self.module.p_rad_predictor.nn, eqx.is_inexact_array)

        if isinstance(self.module, PowerBalanceSciMLTaueNN):
            trainable_leaves["taue_predictor"] = eqx.filter(self.module.taue_predictor.nn, eqx.is_inexact_array)
        elif isinstance(self.module, PowerBalanceSciMLTaueScalingLaw):
            trainable_leaves["taue_predictor"] = eqx.filter(self.module.taue_predictor, eqx.is_inexact_array)
        elif isinstance(self.module, PowerBalanceMLP):
            trainable_leaves["nn"] = eqx.filter(self.module.nn, eqx.is_inexact_array)
        elif isinstance(self.module, PowerBalanceTransformer):
            trainable_leaves["feature_embed"] = eqx.filter(self.module.feature_embed, eqx.is_inexact_array)
            trainable_leaves["wtot_embed"] = eqx.filter(self.module.wtot_embed, eqx.is_inexact_array)
            trainable_leaves["pos_embed"] = self.module.pos_embed
            trainable_leaves["attention"] = eqx.filter(self.module.attention, eqx.is_inexact_array)
            trainable_leaves["head"] = eqx.filter(self.module.head, eqx.is_inexact_array)

        return trainable_leaves
