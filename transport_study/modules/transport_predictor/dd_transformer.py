from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field

from transport_study.config import N_RHO_POINTS
from transport_study.modules.attention_block import (
    D_MODEL_MULTIPLE,
    TRANSFORMER_WIDTH_FLOOR,
    AttentionBlock,
    history_buffer_len,
    shifted_buffer,
)
from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    linear_parameter_count,
    mlp_parameter_count,
    zeroed_linear,
)
from transport_study.modules.normalization import (
    InputNormalizer,
    network_input_count,
)
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.torax_common import TAU_REF_S
from transport_study.modules.transport_predictor.module import (
    MEASURED_HISTORY_VARS,
    Inputs,
    Output,
    TransportPredictorDataDriven,
    peak_normalized_rows,
)


class TransportPredictorTransformer(TransportPredictorDataDriven):
    """Transport predictor using a fully data-driven transformer architecture, one attention block over the recent steps

    A rolling buffer of the profiles and of the normalized features of the last steps is carried in the module State as DISCRETE fields.
    It starts as the measured values up to the first step of the sample,
    and every step shifts a predicted profile and the features it was predicted from in.
    The simple-Euler stepper integrates only continuous state
    and passes discrete fields through as the next state directly
    (see popsim.simulate._single_step and popsim.modules.delay.DelayBuffer),
    so the buffer update is an exact discrete shift and the model MUST run under a SIMPLE_EULER stepper.
    no_save keeps the buffers out of the recorded simulation output.

    Each step
    1: derive the stored energy implied by the current buffered profile (there is no input stored energy)
    and the normalized transport features of the current step from it
    2: take every history_stride-th buffered step as a token, the current one included,
    history_len tokens over (history_len - 1) history_stride steps
    3: each token is the embedded profile of its step, peak-normalized plus its two peaks,
    plus the embedded features of its step plus a learned per-slot position embedding
    4: one AttentionBlock, where the token of the current step is the residual stream and attends over the valid tokens
    (causal by construction, the buffer only ever holds current and past steps)
    5: an MLP head reads the latent and gives the change outputs (TransportPredictorDataDriven.advanced_profiles)
    6: the next profile is rolled into the buffer
    The time scales of the change outputs let the network learn a confinement-like time per channel,
    which the features let vary by device and state
    Only the normalized features and the normalized history enter the network, no n_e_line_average or te_approx scale.

    A buffer row is valid when it holds a step of the shot: a measured step up to the sample start (popsim HISTORY_VALID_VAR) or a step of the rollout.
    The dataloader fills the rows before the start of a shot with copies of its first step,
    which would say the plasma sat at its first profile for the whole window, so the attention never reads them.

    With multiobjective the head has two more outputs after those,
    the stored energy as a correction to the profile-implied one and the ohmic power on its W / TAU_REF_S scale.
    They never enter the profile update, they only give the training loss extra targets to anchor.

    Without the position embedding attention is permutation-invariant over the history,
    so the model could not tell the most recent profile from the least recent.
    The reported Output is the profile currently stored for time t
    """

    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-transformer": "Data-driven transformer"}
    WIDTH_HYPERPARAMETERS: ClassVar[dict[str, int]] = {"nn_width": 1, "d_model": D_MODEL_MULTIPLE}
    WIDTH_FLOORS: ClassVar[dict[str, int]] = {"nn_width": TRANSFORMER_WIDTH_FLOOR, "d_model": TRANSFORMER_WIDTH_FLOOR}
    # The stored energy and ohmic power outputs of a multiobjective case are outside the sized count
    SIZING_CASE_AXES: ClassVar[dict] = {"multiobjective": False}
    # The stored energy and the ohmic power the two extra head outputs of a multiobjective case predict
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", "power_ohm_MW")
    # The buffers start as the measured profiles and the measured inputs of the steps before each sample
    HISTORY_VARS: ClassVar[tuple[str, ...]] = MEASURED_HISTORY_VARS
    TRAINED_FIELDS: ClassVar[tuple[str, ...]] = ("feature_embed", "profile_embed", "pos_embed", "block", "head")

    feature_embed: eqx.nn.Linear
    profile_embed: eqx.nn.Linear
    pos_embed: Array
    block: AttentionBlock
    head: eqx.nn.MLP
    # Number of history tokens, every history_stride-th buffered step with the current one included
    history_len: int = eqx.field(static=True)
    history_stride: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    multiobjective: bool = eqx.field(static=True)

    @chex.dataclass
    class State:
        # The buffers hold history_buffer_len steps, most recent last: measured up to the first step of the sample, predicted after it
        # (buffer_len, 2 * n_rho) raw physical profiles [ne | te] up to the current step
        profiles: Array = discrete_no_save_field(default=None)
        # (buffer_len, network inputs) normalized features of the steps before the current one, one step behind the profile rows:
        # the features of the current step come from the inputs of the call
        feature_history: Array = discrete_no_save_field(default=None)
        # (buffer_len,) bool on the profile rows, False on a row that holds no step of the shot
        history_valid: Array = discrete_no_save_field(default=None)

    def __call__(self, state: "TransportPredictorTransformer.State", inputs: Inputs) -> tuple:
        n_rho = len(self.rhogrid)
        rho = jnp.array(self.rhogrid)
        ne_now = state.profiles[-1, :n_rho]
        te_now = state.profiles[-1, n_rho:]

        features, energy_mhd_MJ = self.step_features(ne_now, te_now, inputs)
        # Row i holds the features of the step profile row i was the current one of
        feature_rows = shifted_buffer(state.feature_history, features)

        # Every history_stride-th row is a token, the current one included.
        # Buffer rows are raw physical profiles, the tokens see their shapes and peaks
        profile_tokens = peak_normalized_rows(state.profiles[:: self.history_stride], n_rho)
        profiles_embedded = jax.vmap(self.profile_embed)(profile_tokens)
        features_embedded = jax.vmap(self.feature_embed)(feature_rows[:: self.history_stride])
        tokens = profiles_embedded + features_embedded + self.pos_embed
        latent = self.block(tokens, state.history_valid[:: self.history_stride])
        nn_out = self.head(latent)

        ne_next, te_next, debug_info = self.advanced_profiles(ne_now, te_now, nn_out[: 2 * n_rho + 2])
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ)

        # Shift the buffers by one and insert the newest profile at the end
        new_row = jnp.concatenate([ne_next, te_next])
        new_profiles = shifted_buffer(state.profiles, new_row)
        new_history_valid = shifted_buffer(state.history_valid, True)
        state_out = TransportPredictorTransformer.State(
            profiles=new_profiles, feature_history=feature_rows, history_valid=new_history_valid
        )
        aux_outputs = {}
        if self.multiobjective:
            aux_outputs = {
                "energy_mhd_MJ_pred": energy_mhd_MJ * (1.0 + nn_out[2 * n_rho + 2]),
                "power_ohm_MW_pred": energy_mhd_MJ / TAU_REF_S * nn_out[2 * n_rho + 3],
            }
        output = Output(
            ne=ne_now,
            te=te_now,
            rho=rho,
            debug_info=debug_info,
            **aux_outputs,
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
        num_profile_values = 2 * N_RHO_POINTS + 2
        n_features = network_input_count("transport", model_init_config["data_normalization"])
        feature_embed = linear_parameter_count(n_features, d_model)
        profile_embed = linear_parameter_count(num_profile_values, d_model)
        pos_embed = model_init_config["history_len"] * d_model
        block = AttentionBlock.parameter_count(d_model)
        num_outputs = num_profile_values + (2 if model_init_config["multiobjective"] else 0)
        head = mlp_parameter_count(d_model, num_outputs, model_init_config["nn_width"], model_init_config["nn_depth"])
        return feature_embed + profile_embed + pos_embed + block + head

    @classmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: InputNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictorTransformer":
        d_model = model_init_config["d_model"]
        history_len = model_init_config["history_len"]
        history_stride = model_init_config["history_stride"]
        multiobjective = model_init_config["multiobjective"]
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_feat, key_prof, key_pos, key_block, key_head = jax.random.split(prng_key, 5)
        rhogrid_tuple = static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        feature_embed = eqx.nn.Linear(normalizer.n_features, d_model, key=key_feat)
        # Peak-normalized [ne | te] rows plus their two peaks
        profile_embed = eqx.nn.Linear(2 * n_rho + 2, d_model, key=key_prof)
        # Small random init breaks slot symmetry when the buffer holds a constant history
        pos_embed = 0.02 * jax.random.normal(key_pos, (history_len, d_model))
        block = AttentionBlock(d_model, model_init_config["num_heads"], key_block)
        head = eqx.nn.MLP(
            in_size=d_model,
            # +2 for the ne and te time scales, +2 more for the multiobjective stored energy and ohmic power
            out_size=2 * n_rho + 2 + (2 if multiobjective else 0),
            width_size=model_init_config["nn_width"],
            depth=model_init_config["nn_depth"],
            key=key_head,
        )
        last_layer_zeroed = zeroed_linear(head.layers[-1])
        head = eqx.tree_at(lambda mlp: mlp.layers[-1], head, last_layer_zeroed)
        return cls(
            model_type=model_type,
            normalizer=normalizer,
            feature_embed=feature_embed,
            profile_embed=profile_embed,
            pos_embed=pos_embed,
            block=block,
            head=head,
            rhogrid=rhogrid_tuple,
            history_len=history_len,
            history_stride=history_stride,
            d_model=d_model,
            multiobjective=multiobjective,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "TransportPredictorTransformer.State":
        buffer_len = history_buffer_len(self.history_len, self.history_stride)
        profiles_before, feature_history, valid_before = self.measured_history(observations, buffer_len)

        # The last profile row is the current step, the measured one at the sample start, and always valid
        row_now = self.measured_start_profiles(observations)
        profiles = shifted_buffer(profiles_before, row_now)
        history_valid = shifted_buffer(valid_before, True)
        return TransportPredictorTransformer.State(profiles=profiles, feature_history=feature_history, history_valid=history_valid)

    def last_layer(self) -> eqx.nn.Linear:
        return self.head.layers[-1]
