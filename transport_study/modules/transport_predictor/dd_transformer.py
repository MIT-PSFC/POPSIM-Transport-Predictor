from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field
from popsim.ml.dataloading import HISTORY_VALID_VAR, HISTORY_VAR_SUFFIX
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.attention_block import (
    AttentionBlock,
    history_buffer_len,
    input_history_rows,
    last_history_rows,
    shifted_buffer,
)
from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import FeatureNormalizer
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.torax_common import TAU_REF_S
from transport_study.modules.transport_predictor.module import (
    MIN_PROFILE,
    N_TRANSPORT_NN_INPUTS,
    TRANSPORT_INPUT_VARS,
    Inputs,
    Output,
    TransportPredictor,
    energy_mhd_from_profiles,
)

# Measured profiles of the steps before a sample, attached by the dataloader of a transformer case (history_vars)
NE_HISTORY_VAR = f"n_e_1e20{HISTORY_VAR_SUFFIX}"
TE_HISTORY_VAR = f"t_e_keV{HISTORY_VAR_SUFFIX}"


def _peak_normalized_rows(profiles: Array, n_rho: int) -> Array:
    """(rows, 2 * n_rho + 2) history tokens [ne / ne_peak | te / te_peak | ne_peak, te_peak] of raw [ne | te] rows.

    The profile part is in [0, 1] and the peaks carry the scale history.
    The MIN_PROFILE floor keeps a zero seed row from dividing by 0.
    """
    ne_rows = profiles[:, :n_rho]
    te_rows = profiles[:, n_rho:]
    ne_peaks = jnp.maximum(jnp.max(ne_rows, axis=1, keepdims=True), MIN_PROFILE)
    te_peaks = jnp.maximum(jnp.max(te_rows, axis=1, keepdims=True), MIN_PROFILE)
    return jnp.concatenate([ne_rows / ne_peaks, te_rows / te_peaks, ne_peaks, te_peaks], axis=1)


class TransportPredictorTransformer(TransportPredictor):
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
    1: derive the stored energy implied by the current buffered profile (there is no measured beta_tor_norm)
    and the normalized transport features of the current step from it
    2: take every history_stride-th buffered step as a token, the current one included,
    history_len tokens over (history_len - 1) history_stride steps
    3: each token is the embedded profile of its step, peak-normalized plus its two peaks,
    plus the embedded features of its step plus a learned per-slot position embedding
    4: one AttentionBlock, where the token of the current step is the residual stream and attends over the valid tokens
    (causal by construction, the buffer only ever holds current and past steps)
    5: an MLP head reads the latent and gives the change of every profile point,
    then the log multipliers of TAU_REF_S into the ne and te time scales tau_ne and tau_te
    6: the next profile is the current one plus UNIFORM_TIMEBASE_DT / tau times its change, kept positive by the leaky floor,
    and it is rolled into the buffer
    The change is in profile units, not relative to the current profile, so a profile that got small can still grow back.
    The time scales let the network learn a confinement-like time per channel, which the features let vary by device and state
    The last layer of the head starts at zero, so an untrained model holds the measured profile at tau = TAU_REF_S.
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

    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-transformer": "Data-driven transformer"}
    # The stored energy and the ohmic power the two extra head outputs of a multiobjective case predict
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", "power_ohm_MW")
    # The buffers start as the measured profiles and the measured inputs of the steps before each sample
    HISTORY_VARS: ClassVar[tuple[str, ...]] = ("n_e_1e20", "t_e_keV", *TRANSPORT_INPUT_VARS)

    # Per-device stat stage (CORAL or z-score) over the 11 transport_nn_inputs
    # Frozen like every normalizer, trainable_leaves never includes it
    normalizer: FeatureNormalizer
    feature_embed: eqx.nn.Linear
    profile_embed: eqx.nn.Linear
    pos_embed: Array
    block: AttentionBlock
    head: eqx.nn.MLP
    rhogrid: tuple = eqx.field(static=True)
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
        # (buffer_len, N_TRANSPORT_NN_INPUTS) normalized features of the steps before the current one, one step behind the profile rows:
        # the features of the current step come from the inputs of the call
        feature_history: Array = discrete_no_save_field(default=None)
        # (buffer_len,) bool on the profile rows, False on a row that holds no step of the shot
        history_valid: Array = discrete_no_save_field(default=None)

    def step_features(self, ne: Array, te: Array, inputs: Inputs) -> tuple[Array, ArrayLike]:
        """Normalized transport features of a step and the stored energy [MJ] its profiles imply, which drives every beta-derived feature"""
        rho = jnp.array(self.rhogrid)
        energy_mhd_MJ = energy_mhd_from_profiles(ne, te, rho, inputs.volume_approx)
        transport_nn_inputs = inputs.transport_nn_inputs(energy_mhd_MJ)
        features = self.normalizer(transport_nn_inputs, inputs.ds_source_idx)
        return features, energy_mhd_MJ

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
        profile_tokens = _peak_normalized_rows(state.profiles[:: self.history_stride], n_rho)
        profiles_embedded = jax.vmap(self.profile_embed)(profile_tokens)
        features_embedded = jax.vmap(self.feature_embed)(feature_rows[:: self.history_stride])
        tokens = profiles_embedded + features_embedded + self.pos_embed
        latent = self.block(tokens, state.history_valid[:: self.history_stride])
        nn_out = self.head(latent)

        # The change of every profile point, then the log multipliers of TAU_REF_S into the time scale of each channel
        ne_change = nn_out[:n_rho]
        te_change = nn_out[n_rho : 2 * n_rho]
        tau_ne_s = TAU_REF_S * jnp.exp(nn_out[2 * n_rho])
        tau_te_s = TAU_REF_S * jnp.exp(nn_out[2 * n_rho + 1])
        ne_next = ne_now + UNIFORM_TIMEBASE_DT / tau_ne_s * ne_change
        te_next = te_now + UNIFORM_TIMEBASE_DT / tau_te_s * te_change
        # Floored values enter the buffer so the carried state stays physical
        ne_next, te_next, debug_info = self.positive_profiles(ne_next, te_next)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ, tau_ne_s=tau_ne_s, tau_te_s=tau_te_s)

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
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: FeatureNormalizer | None,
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
        feature_embed = eqx.nn.Linear(N_TRANSPORT_NN_INPUTS, d_model, key=key_feat)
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
        # A zero last layer changes no profile point and gives both time scales TAU_REF_S, so training starts from persistence
        last_layer = head.layers[-1]
        zero_weight = jnp.zeros_like(last_layer.weight)
        zero_bias = jnp.zeros_like(last_layer.bias)
        head = eqx.tree_at(lambda mlp: (mlp.layers[-1].weight, mlp.layers[-1].bias), head, (zero_weight, zero_bias))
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
        # asarray: eager callers hand numpy-backed xr data
        ne0 = jnp.asarray(observations["n_e_1e20"].data)
        te0 = jnp.asarray(observations["t_e_keV"].data)
        # The measured steps before the sample, most recent last.
        # The dataloader repeats the first step of a shot where the shot has no earlier step, and marks those rows invalid
        ne_before = last_history_rows(observations, NE_HISTORY_VAR, buffer_len)
        te_before = last_history_rows(observations, TE_HISTORY_VAR, buffer_len)
        profiles_before = jnp.concatenate([ne_before, te_before], axis=-1)
        valid_before = last_history_rows(observations, HISTORY_VALID_VAR, buffer_len)
        input_rows = input_history_rows(observations, TRANSPORT_INPUT_VARS, buffer_len)
        inputs_before = Inputs(**input_rows)
        # The features of a buffered step, from its measured inputs and the stored energy its measured profile implies
        feature_history, _ = jax.vmap(self.step_features)(ne_before, te_before, inputs_before)

        # The last profile row is the current step, the measured one at the sample start, and always valid
        row_now = jnp.concatenate([ne0, te0])
        profiles = shifted_buffer(profiles_before, row_now)
        history_valid = shifted_buffer(valid_before, True)
        return TransportPredictorTransformer.State(profiles=profiles, feature_history=feature_history, history_valid=history_valid)

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        if transfer:
            return [self.head.layers[-1].weight, self.head.layers[-1].bias]
        trained_parts = ("feature_embed", "profile_embed", "pos_embed", "block", "head")
        trainable = {}
        for name in trained_parts:
            part = getattr(self, name)
            trainable[name] = eqx.filter(part, eqx.is_inexact_array)
        return trainable
