from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field
from popsim.ml.dataloading import HISTORY_VALID_VAR, HISTORY_VAR_SUFFIX

from transport_study.modules.attention_block import (
    D_MODEL_MULTIPLE,
    TRANSFORMER_WIDTH_FLOOR,
    AttentionBlock,
    history_buffer_len,
    input_history_rows,
    last_history_rows,
    shifted_buffer,
)
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    linear_parameter_count,
    mlp_parameter_count,
)
from transport_study.modules.normalization import (
    N_FEATURES,
    NORM_INPUT_VARS,
    InputNormalizer,
)
from transport_study.modules.power_balance.module import (
    PowerBalance,
    TauePredictorOutputs,
)

# Measured Wtot of the steps before a sample, attached by the dataloader of a transformer case (history_vars)
WTOT_HISTORY_VAR = f"energy_mhd_MJ{HISTORY_VAR_SUFFIX}"


class PowerBalanceTransformer(PowerBalance):
    """Purely data-driven dW/dt predictor, one attention block over the recent steps

    A rolling buffer of the Wtot and of the normalized input features of the last steps is carried in the module State as DISCRETE fields.
    It starts as the measured values of the steps before the sample, and every step shifts its Wtot state and its features in.
    The simple-Euler stepper integrates only continuous state (energy_mhd_MJ)
    and passes discrete fields through as the next state directly
    (see popsim.simulate._single_step and popsim.modules.delay.DelayBuffer for the pattern),
    so the buffer update is an exact discrete shift.
    no_save keeps the buffers out of the recorded simulation output.

    Each step:
    1: shift the current (floored) Wtot state and the current normalized features into the buffers
    2: take every history_stride-th buffered step as a token, the current one included,
    history_len tokens over (history_len - 1) history_stride steps
    3: each token is the embedded Wtot of its step plus the embedded features of its step plus a learned per-slot position embedding
    4: one AttentionBlock, where the token of the current step is the residual stream and attends over the valid tokens
    (causal by construction, the buffer only ever holds current and past steps)
    5: an MLP head reads the latent and gives a bounded energy_mhd_MJ_dot
    Without the position embedding attention would be permutation-invariant over the history and unable to read trends.
    As in the mlp, the normalizer (built with_energy) scales every buffered Wtot at the current inputs
    and maps the head output back to dW/dt (normalize_with_energy, energy_rate_scale).
    The buffered features are kept as normalized at their step.

    A buffer row is valid when it holds a step of the shot: a measured step before the sample (popsim HISTORY_VALID_VAR) or a step of the rollout.
    The dataloader fills the rows before the start of a shot with copies of its first step,
    which would say the plasma sat at its first value for the whole window, so the attention never reads them.

    With predicts_powers (a multiobjective case) the head has two more outputs,
    P_oh and P_rad on the same normalized power scale as dW/dt.
    They do not enter the Wtot update, they only give the training loss extra targets to anchor.
    """

    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-transformer": "Data-driven transformer"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1, "d_model": D_MODEL_MULTIPLE}
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": TRANSFORMER_WIDTH_FLOOR, "d_model": TRANSFORMER_WIDTH_FLOOR}
    # The two power outputs of a multiobjective case are outside the sized count
    SIZING_CASE_AXES: ClassVar[dict] = {"multiobjective": False}
    TAKES_ENERGY_INPUT: ClassVar[bool] = True
    # The measured powers the two extra head outputs of a multiobjective case predict
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ("power_ohm_MW", "power_radiated_MW")
    # The buffers start as the measured Wtot and the measured inputs of the steps before each sample
    HISTORY_VARS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", *NORM_INPUT_VARS)

    normalizer: InputNormalizer
    feature_embed: eqx.nn.Linear
    wtot_embed: eqx.nn.Linear
    pos_embed: Array
    block: AttentionBlock
    head: eqx.nn.MLP
    # Number of history tokens, every history_stride-th buffered step with the current one included
    history_len: int = eqx.field(static=True)
    history_stride: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    predicts_powers: bool = eqx.field(static=True)

    @chex.dataclass
    class State:
        energy_mhd_MJ: float
        # The three buffers hold the history_buffer_len steps before the current one, most recent last:
        # measured before the sample, predicted within it.
        # (buffer_len,) energy_mhd_MJ
        history: Array = discrete_no_save_field(default=None)
        # (buffer_len, N_FEATURES) input features, normalized at their step
        feature_history: Array = discrete_no_save_field(default=None)
        # (buffer_len,) bool, False on a row that holds no step of the shot
        history_valid: Array = discrete_no_save_field(default=None)

    def __call__(self, state: "PowerBalanceTransformer.State", inputs: InputNormalizer.Inputs) -> tuple:
        # Shift the buffer by one and insert the current predicted Wtot at the end
        wtot_now = self.positive_wtot(state.energy_mhd_MJ)
        new_history = shifted_buffer(state.history, wtot_now)

        # Every token Wtot normalized at the current inputs, the last token holds the current state
        wtot_tokens = new_history[:: self.history_stride]
        normalized_vecs = jax.vmap(lambda energy_mhd_MJ: self.normalizer.normalize_with_energy(inputs, energy_mhd_MJ))(wtot_tokens)
        features_now = normalized_vecs[-1, :N_FEATURES]
        normalized_wtot = normalized_vecs[:, N_FEATURES]
        new_feature_history = shifted_buffer(state.feature_history, features_now)
        new_history_valid = shifted_buffer(state.history_valid, True)

        wtot_embedded = jax.vmap(self.wtot_embed)(normalized_wtot[:, jnp.newaxis])
        features_embedded = jax.vmap(self.feature_embed)(new_feature_history[:: self.history_stride])
        tokens = wtot_embedded + features_embedded + self.pos_embed
        latent = self.block(tokens, new_history_valid[:: self.history_stride])
        # [dW/dt] or, with predicts_powers, [dW/dt, P_oh, P_rad], all on the normalized power scale
        nn_out = self.head(latent)
        energy_rate_scale = self.normalizer.energy_rate_scale(inputs)
        energy_mhd_MJ_dot_unbounded = energy_rate_scale * nn_out[0]
        energy_mhd_MJ_dot = self.bound_wtot_dot(state.energy_mhd_MJ, energy_mhd_MJ_dot_unbounded)
        state_out = PowerBalanceTransformer.State(
            energy_mhd_MJ=energy_mhd_MJ_dot,
            history=new_history,
            feature_history=new_feature_history,
            history_valid=new_history_valid,
        )
        power_ohm_MW_pred = energy_rate_scale * nn_out[1] if self.predicts_powers else jnp.nan
        power_radiated_MW_pred = energy_rate_scale * nn_out[2] if self.predicts_powers else jnp.nan
        output = PowerBalance.Output(
            energy_mhd_MJ_pred=wtot_now,
            P_cond_MW=jnp.nan,  # Not predicted in this model
            taue_predictor_output=TauePredictorOutputs(taue_pred=jnp.nan, debug_info={"nn_out": nn_out[0]}),
            power_ohm_MW_pred=power_ohm_MW_pred,
            power_radiated_MW_pred=power_radiated_MW_pred,
        )
        return state_out, output

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        return {
            "d_model": 16,  # Token embedding width
            "num_heads": 2,
            "history_len": 20,  # Number of history tokens
            "history_stride": 1,  # Steps between two tokens
            **NN_INIT_DEFAULTS,
        }

    @classmethod
    def trainable_parameter_count(cls, model_type: str, model_init_config: dict) -> int:
        d_model = model_init_config["d_model"]
        feature_embed = linear_parameter_count(N_FEATURES, d_model)
        wtot_embed = linear_parameter_count(1, d_model)
        pos_embed = model_init_config["history_len"] * d_model
        block = AttentionBlock.parameter_count(d_model)
        num_outputs = 3 if model_init_config["multiobjective"] else 1
        head = mlp_parameter_count(d_model, num_outputs, model_init_config["nn_width"], model_init_config["nn_depth"])
        return feature_embed + wtot_embed + pos_embed + block + head

    @classmethod
    def init(
        cls, model_type: str, model_init_config: dict, normalizer: InputNormalizer | None, submodules: tuple | None
    ) -> "PowerBalanceTransformer":
        d_model = model_init_config["d_model"]
        history_len = model_init_config["history_len"]
        history_stride = model_init_config["history_stride"]
        predicts_powers = model_init_config["multiobjective"]
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_embed, key_wtot, key_pos, key_block, key_head = jax.random.split(prng_key, 5)
        feature_embed = eqx.nn.Linear(N_FEATURES, d_model, key=key_embed)
        wtot_embed = eqx.nn.Linear(1, d_model, key=key_wtot)
        # Small random init breaks slot symmetry when the buffer holds a constant history
        pos_embed = 0.02 * jax.random.normal(key_pos, (history_len, d_model))
        block = AttentionBlock(d_model, model_init_config["num_heads"], key_block)
        head = eqx.nn.MLP(
            in_size=d_model,
            out_size=3 if predicts_powers else 1,
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=key_head,
        )
        return cls(
            model_type=model_type,
            normalizer=normalizer,
            feature_embed=feature_embed,
            wtot_embed=wtot_embed,
            pos_embed=pos_embed,
            block=block,
            head=head,
            history_len=history_len,
            history_stride=history_stride,
            d_model=d_model,
            predicts_powers=predicts_powers,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "PowerBalanceTransformer.State":
        # Seed the buffers with the measured steps before the sample, most recent last.
        # The dataloader repeats the first step of a shot where the shot has no earlier step, and marks those rows invalid
        buffer_len = history_buffer_len(self.history_len, self.history_stride)
        history = last_history_rows(observations, WTOT_HISTORY_VAR, buffer_len)
        history_valid = last_history_rows(observations, HISTORY_VALID_VAR, buffer_len)
        input_rows = input_history_rows(observations, NORM_INPUT_VARS, buffer_len)
        inputs_history = InputNormalizer.inputs_from_dict(input_rows)
        # The features of a buffered step, normalized with the measured Wtot of that step, floored as the state is in a rollout
        history_floored = self.positive_wtot(history)
        normalized_vecs = jax.vmap(self.normalizer.normalize_with_energy)(inputs_history, history_floored)
        feature_history = normalized_vecs[:, :N_FEATURES]
        energy_mhd_MJ = jnp.asarray(observations["energy_mhd_MJ"].data)
        return PowerBalanceTransformer.State(
            energy_mhd_MJ=energy_mhd_MJ, history=history, feature_history=feature_history, history_valid=history_valid
        )

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        if transfer:
            return [self.head.layers[-1].weight, self.head.layers[-1].bias]
        trained_parts = ("feature_embed", "wtot_embed", "pos_embed", "block", "head")
        trainable = {}
        for name in trained_parts:
            part = getattr(self, name)
            trainable[name] = eqx.filter(part, eqx.is_inexact_array)
        return trainable
