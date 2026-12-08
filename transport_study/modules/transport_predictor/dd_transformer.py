from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
from popsim import discrete_no_save_field
from popsim.ml.dataloading import HISTORY_VAR_SUFFIX
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.normalization import FeatureNormalizer
from transport_study.modules.profile_predictor.module import static_rhogrid
from transport_study.modules.torax_common import TAU_REF_S
from transport_study.modules.transport_predictor.module import (
    MIN_PROFILE,
    N_TRANSPORT_NN_INPUTS,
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
    """Transport predictor using a fully data-driven transformer architecture.

    A rolling buffer of the last history_len profiles is carried in the module State as a DISCRETE field.
    It starts as the measured profiles up to the first step of the sample,
    and every step shifts a predicted profile in.
    The simple-Euler stepper integrates only continuous state
    and passes discrete fields through as the next state directly
    (see popsim.simulate._single_step and popsim.modules.delay.DelayBuffer),
    so the buffer update is an exact discrete shift and the model MUST run under a SIMPLE_EULER stepper.
    no_save keeps the buffer out of the recorded simulation output.

    Each step
    1: derive the stored energy implied by the current buffered profile (there is no measured beta_tor_norm)
    2: embed the normalized transport features of the CURRENT timestep to a query token
    (only profiles are kept as history, never past input features)
    3: embed each buffered profile, peak-normalized plus its two peaks, and add a learned per-slot position embedding to key/value tokens
    4: attend (causal by construction, the buffer only ever contains current and past profiles)
    5: a residual connection and an MLP head produce the change of every profile point,
    then the log multipliers of TAU_REF_S into the ne and te time scales tau_ne and tau_te
    6: the next profile is the current one plus UNIFORM_TIMEBASE_DT / tau times its change, kept positive by the leaky floor,
    and it is rolled into the buffer
    The change is in profile units, not relative to the current profile, so a profile that got small can still grow back.
    The time scales let the network learn a confinement-like time per channel, which the features let vary by device and state
    The head's last layer starts at zero, so an untrained model holds the measured profile at tau = TAU_REF_S.
    Only the normalized features and the normalized history enter the network, no n_e_line_average or te_approx scale.

    With multiobjective the head has two more outputs after those,
    the stored energy as a correction to the profile-implied one and the ohmic power on its W / TAU_REF_S scale.
    They never enter the profile update, they only give the training loss extra targets to anchor.

    Without the position embedding attention is permutation-invariant over the history,
    so the model could not tell the most recent profile from the least recent
    (and the buffer of a sample at the start of a shot holds identical rows, where values alone carry no ordering at all)
    The reported Output is the profile currently stored for time t
    """

    PARADIGM: ClassVar[str] = "dd"
    MODEL_TYPES: ClassVar[dict[str, str]] = {"dd-transformer": "Data-driven transformer"}
    # The stored energy and the ohmic power the two extra head outputs of a multiobjective case predict
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ("energy_mhd_MJ", "power_ohm_MW")
    # The profile buffer starts as the measured profiles of the steps before each sample
    HISTORY_VARS: ClassVar[tuple[str, ...]] = ("n_e_1e20", "t_e_keV")

    # Per-device stat stage (CORAL or z-score) over the 11 transport_nn_inputs
    # Frozen like every normalizer, trainable_leaves never includes it
    normalizer: FeatureNormalizer
    feature_embed: eqx.nn.Linear
    profile_embed: eqx.nn.Linear
    pos_embed: Array
    attention: eqx.nn.MultiheadAttention
    head: eqx.nn.MLP
    rhogrid: tuple = eqx.field(static=True)
    history_len: int = eqx.field(static=True)
    d_model: int = eqx.field(static=True)
    multiobjective: bool = eqx.field(static=True)

    @chex.dataclass
    class State:
        # (history_len, 2 * n_rho) raw physical profiles [ne | te] up to the current step, most recent last:
        # measured up to the first step of the sample, predicted after it
        profiles: Array = discrete_no_save_field(default=None)

    def __call__(self, state: "TransportPredictorTransformer.State", inputs: Inputs) -> tuple:
        n_rho = len(self.rhogrid)
        rho = jnp.array(self.rhogrid)
        ne_now = state.profiles[-1, :n_rho]
        te_now = state.profiles[-1, n_rho:]

        # Stored energy implied by the current profile state drives every beta-derived feature
        energy_mhd_MJ = energy_mhd_from_profiles(ne_now, te_now, rho, inputs.volume_approx)
        features = self.normalizer(inputs.transport_nn_inputs(energy_mhd_MJ), inputs.ds_source_idx)
        query = self.feature_embed(features)

        # Buffer rows are raw physical profiles, the tokens see their shapes and peaks
        history_rows = _peak_normalized_rows(state.profiles, n_rho)
        tokens = jax.vmap(self.profile_embed)(history_rows) + self.pos_embed

        attn_out = self.attention(query[jnp.newaxis, :], tokens, tokens)[0]
        latent = query + attn_out
        nn_out = self.head(latent)

        # The change of every profile point, then the log multipliers of TAU_REF_S into each channel's time scale
        ne_change = nn_out[:n_rho]
        te_change = nn_out[n_rho : 2 * n_rho]
        tau_ne_s = TAU_REF_S * jnp.exp(nn_out[2 * n_rho])
        tau_te_s = TAU_REF_S * jnp.exp(nn_out[2 * n_rho + 1])
        ne_next = ne_now + UNIFORM_TIMEBASE_DT / tau_ne_s * ne_change
        te_next = te_now + UNIFORM_TIMEBASE_DT / tau_te_s * te_change
        # Floored values enter the buffer so the carried state stays physical
        ne_next, te_next, debug_info = self.positive_profiles(ne_next, te_next)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ, tau_ne_s=tau_ne_s, tau_te_s=tau_te_s)

        # Shift the buffer by one and insert the newest profile at the end
        new_row = jnp.concatenate([ne_next, te_next])
        new_profiles = jnp.concatenate([state.profiles[1:], new_row[jnp.newaxis, :]], axis=0)

        state_out = TransportPredictorTransformer.State(profiles=new_profiles)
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
            "history_len": 20,  # Attention window over past profiles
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
        multiobjective = model_init_config["multiobjective"]
        prng_key = jax.random.PRNGKey(model_init_config["prng_seed"])
        key_feat, key_prof, key_pos, key_attn, key_head = jax.random.split(prng_key, 5)
        rhogrid_tuple = static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        feature_embed = eqx.nn.Linear(N_TRANSPORT_NN_INPUTS, d_model, key=key_feat)
        # Peak-normalized [ne | te] rows plus their two peaks
        profile_embed = eqx.nn.Linear(2 * n_rho + 2, d_model, key=key_prof)
        # Small random init breaks slot symmetry when the buffer holds a
        # constant history (a sample at the start of a shot)
        pos_embed = 0.02 * jax.random.normal(key_pos, (history_len, d_model))
        attention = eqx.nn.MultiheadAttention(num_heads=model_init_config["num_heads"], query_size=d_model, key=key_attn)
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
            attention=attention,
            head=head,
            rhogrid=rhogrid_tuple,
            history_len=history_len,
            d_model=d_model,
            multiobjective=multiobjective,
        )

    def initial_state(self, observations: dict[str, ArrayLike]) -> "TransportPredictorTransformer.State":
        # asarray: eager callers hand numpy-backed xr data, and the buffer is indexed with jax-only ops (.at)
        ne0 = jnp.asarray(observations["n_e_1e20"].data)
        te0 = jnp.asarray(observations["t_e_keV"].data)
        # The last buffer row is the profile of the current step, the measured one at the sample start.
        # The rows before it are the measured profiles of the steps before the sample, most recent last.
        # The dataloader repeats the first step of a shot where the shot has no earlier step
        ne_history = jnp.asarray(observations[NE_HISTORY_VAR].data)
        te_history = jnp.asarray(observations[TE_HISTORY_VAR].data)
        rows_measured = jnp.concatenate([ne_history, te_history], axis=-1)
        num_rows_held = rows_measured.shape[0]
        num_rows_before = self.history_len - 1
        if num_rows_held < num_rows_before:
            raise ValueError(f"The dataloader holds {num_rows_held} steps of profile history, the transformer needs {num_rows_before}.")
        rows_before = rows_measured[num_rows_held - num_rows_before :]
        row_now = jnp.concatenate([ne0, te0])
        profiles = jnp.concatenate([rows_before, row_now[jnp.newaxis, :]], axis=0)
        return TransportPredictorTransformer.State(profiles=profiles)

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        if transfer:
            return [self.head.layers[-1].weight, self.head.layers[-1].bias]
        trained_parts = ("feature_embed", "profile_embed", "pos_embed", "attention", "head")
        return {name: eqx.filter(getattr(self, name), eqx.is_inexact_array) for name in trained_parts}
