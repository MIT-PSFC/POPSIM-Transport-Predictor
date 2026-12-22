import abc
import math
from typing import ClassVar

import chex
import equinox as eqx
import jax.numpy as jnp
from jaxtyping import ArrayLike
from popsim import TimeDepModule
from popsim.math_utils import identity_clamp
from popsim.ml.envs import ModuleTrainingEnv
from popsim.simulate import StepperType

from transport_study.modules.model_types import NN_INIT_DEFAULTS, DeclaresModelTypes
from transport_study.modules.normalization import MIN_WTOT_MJ, InputNormalizer

MIN_POWER = -40  # Lower bound on the predicted dW/dt [MW]
MAX_POWER = 40  # Upper bound on the predicted dW/dt [MW]

# Width of the bend at an identity_clamp bound, as a fraction of the bound range
# (the floor of a physical tau_e takes sciml_taue.TAUE_CLAMP_MIN_WIDTH instead).
# A value passes through unchanged between the knees, one width inside each bound,
# and past a knee its gradient decays as exp(-overshoot / width)
BOUND_CLAMP_WIDTH_FRAC = 0.1

# Bound of a network output read as the logarithm of a multiplier, a factor 100 each way of the start of the head.
# Without it a runaway output overflows the exponential, and its gradient with it
LOG_MULTIPLIER_LIMIT = math.log(100.0)
# Width of the bend at each bound of the logarithm, an output further than this from both bounds is unchanged
LOG_MULTIPLIER_CLAMP_WIDTH = 1.0


def log_head_multiplier(network_output: ArrayLike) -> ArrayLike:
    """Multiplier of a log head, exp of the network output bounded to +-LOG_MULTIPLIER_LIMIT

    1 at a zero output, between 0.01 and 100, and exp(output) itself while the output is within 3.6 of zero.
    """
    log_multiplier = identity_clamp(
        network_output, -LOG_MULTIPLIER_LIMIT, LOG_MULTIPLIER_LIMIT, LOG_MULTIPLIER_CLAMP_WIDTH, LOG_MULTIPLIER_CLAMP_WIDTH
    )
    return jnp.exp(log_multiplier)


@chex.dataclass
class TauePredictorOutputs:
    taue_pred: float  # [s]
    debug_info: dict | None = None


class PowerBalance(TimeDepModule, DeclaresModelTypes):
    """Base for the time-dependent stored-energy models.

    Inputs are always in PHYSICAL units plus the device index
    Each concrete model builds the inputs of its neural networks internally,
    from those inputs and its stored-energy state (normalization.InputNormalizer),
    and turns a network output back into physical units (see the feature sets there).
    The Wtot/tau_e power balance consumes the physical values,
    and the scaling laws build the factors of their feature set from them.

    A subclass declares its model types (DeclaresModelTypes) and what the study and the TRB must prepare for it in the ClassVars below,
    and implements init, trainable_leaves, and __call__.
    """

    # Holds p_oh / p_rad submodule predictors, each trained as a prereq case and handed to init
    TAKES_SUBMODULES: ClassVar[bool] = False
    # Measured signals the training loss anchors the predictions of the model to, whatever the multiobjective axis.
    # A case without a dedicated P_rad predicts no radiated power and drops that anchor
    ANCHORED_SIGNALS: ClassVar[tuple[str, ...]] = ()
    # Signals anchored in a multiobjective case alone, a model with none ignores the multiobjective case axis
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ()
    # Signals whose measured values before each sample the dataloader attaches (history_vars)
    HISTORY_VARS: ClassVar[tuple[str, ...]] = ()
    # Measured signals the state of a sample starts from, each mapped to the output variable of a rollout predicting it.
    # A horizon method rewrites these at the start of a training segment (segment_starts)
    STATE_PREDICTION_VARS: ClassVar[dict[str, str]] = {"energy_mhd_MJ": "output.energy_mhd_MJ_pred"}

    @chex.dataclass
    class State:
        energy_mhd_MJ: float

    # The 7 physical inputs plus the device index, which selects the normalization statistics and the number of the device embedding
    Inputs = InputNormalizer.Inputs

    @chex.dataclass
    class Output:
        energy_mhd_MJ_pred: float
        # Wtot / tau_e, the conducted power, which also holds the radiated power in a case without a dedicated P_rad
        P_cond_MW: float
        taue_predictor_output: TauePredictorOutputs
        # Predicted powers, exposed so the training loss can anchor them to the measured signals.
        # NaN where the model predicts none
        power_ohm_MW_pred: float = float("nan")
        power_radiated_MW_pred: float = float("nan")

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        """Model init config entries of model_type that no case axis sets, before any tuned config"""
        return dict(NN_INIT_DEFAULTS)

    @classmethod
    @abc.abstractmethod
    def init(cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer, submodules: tuple | None) -> "PowerBalance":
        """Build the model of model_type from its model init config

        normalizer: input normalizer of the case, its stat stage fitted on the training data
        submodules: the (p_oh, p_rad) predictors, p_rad None in a case without a dedicated P_rad, None unless TAKES_SUBMODULES
        """

    @abc.abstractmethod
    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        """Trainable leaves for the optimizer partition, the last layers alone in a transfer finetune

        Selects NN leaves explicitly, never whole modules:
        normalizer statistics are ordinary array leaves on every module and must stay frozen
        (a broad eqx.filter over a module would silently train them).
        freeze_submodules: names of the submodules kept out of the selection (FREEZABLE_SUBMODULES)
        """

    def initial_state(self, observations: dict[str, ArrayLike]) -> "PowerBalance.State":
        """State at the start of a sample, from the measured signals the dataloader hands over"""
        return PowerBalance.State(energy_mhd_MJ=observations["energy_mhd_MJ"].data)

    @staticmethod
    def positive_wtot(wtot_mj: ArrayLike) -> ArrayLike:
        """Stored energy floored to MIN_WTOT_MJ, used for outputs, network inputs, and physics terms.

        The Euler stepper can integrate the raw state below zero
        (nothing bounds dW/dt against it), so every consumer of the
        state goes through this floor instead of reading it raw.
        """
        return jnp.maximum(wtot_mj, MIN_WTOT_MJ)

    @staticmethod
    def bound_wtot_dot(wtot_mj: ArrayLike, wtot_mj_dot: ArrayLike) -> ArrayLike:
        """dW/dt as every model type integrates it

        Clamps the raw dW/dt to [MIN_POWER, MAX_POWER] with identity_clamp:
        a dW/dt between -32 and 32 [MW] is returned unchanged,
        and one beyond approaches the bound exponentially over a width of 8 [MW].
        Then blocks further decrease once the integrated state is at the Wtot floor,
        so the raw state cannot run away to large negative values.
        The clamp is the same physical prior for all model types:
        the structured models can otherwise emit a very large dW/dt
        (P_cond at the tau_e floor, the Spitzer scale of P_oh at a low stored energy).
        """
        width = BOUND_CLAMP_WIDTH_FRAC * (MAX_POWER - MIN_POWER)
        bounded = identity_clamp(wtot_mj_dot, MIN_POWER, MAX_POWER, width, width)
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
        return self.module.initial_state(observations)

    @staticmethod
    def create_inputs(inputs: dict[str, ArrayLike]):
        # Top-level module inputs are always in physical units,
        # normalization happens inside the modules
        return InputNormalizer.inputs_from_dict(inputs)

    def get_trainable(self):
        return self.module.trainable_leaves(self.domain_adaptation == "transfer", self.freeze_submodules)
