import math
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from popsim import TimeDepModule, discrete_no_save_field, no_save_field
from popsim.math_utils import safe_log
from popsim.ml.dataloading import HISTORY_VAR_SUFFIX
from popsim.ml.envs import ModuleTrainingEnv
from popsim.ml.rtd_mlp import RtdMLP
from popsim.simulate import StepperType
from scipy.constants import eV
from torax import PostProcessedOutputs, ToraxConfig
from torax import experimental as torax_experimental
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules import plasma_parameters
from transport_study.modules.normalization import (
    FeatureNormalizer,
    InputNormalizer,
    feature_fit_arrays,
    flat_columns,
    make_feature_normalizer,
)
from transport_study.modules.power_balance.module import PowerBalance, PowerBalanceEnv

# Namespace import: the profile predictor also names its input dataclass
# Inputs, and a from-import alias makes ruff and isort fight over sorting
from transport_study.modules.profile_predictor import module as profile_predictor_module
from transport_study.modules.profile_predictor.module import (
    N_NN_INPUTS,
    NN_INPUT_NAMES,
    ProfilePredictor,
)
from transport_study.modules.profile_predictor.torax_module import (
    TAU_REF_S,
    TORAX_MODEL_TYPES,
    advance_clamped_step,
    bound_edge_coefficients,
    bound_source_coefficients,
    bound_transport_coefficients,
    build_geometry,
    check_torax_choices,
    current_formula_psi,
    geometry_shape_coefficients,
    interp_core_profiles,
    make_step_fn_and_grid,
    make_torax_networks,
    sample_runtime_params_provider,
    shared_provider_mapping,
)

# Submodule pseudo-model-types of the sciml prereq cases:
# sciml -> power_balance + profile, power_balance -> p_oh + p_rad
SUBMODULE_MODEL_TYPES = ("power_balance", "profile", "p_oh", "p_rad")
# Model types the multiobjective case axis applies to, each also outputs the stored energy and the ohmic power:
# the transformer from two more head outputs, TORAX from its own post-processing of the state
MULTIOBJECTIVE_MODEL_TYPES = ("transformer", *TORAX_MODEL_TYPES)
# Measured profiles of the steps before a sample, attached by the dataloader of a transformer case (history_vars)
NE_HISTORY_VAR = f"n_e_1e20{HISTORY_VAR_SUFFIX}"
TE_HISTORY_VAR = f"t_e_keV{HISTORY_VAR_SUFFIX}"

# Positivity floor for the profile outputs, ne [1e20 m^-3] and te [keV]
MIN_PROFILE = 1e-3
# Slope of the profiles below MIN_PROFILE (TransportPredictor.positive_profiles)
PROFILE_LEAK_SLOPE = 0.01

# Floors applied to profiles used to seed a TORAX state.
# zero-value cells NaN the TORAX solve regardless of the predicted coefficients
TE_SEED_FLOOR_KEV = 0.05
NE_SEED_FLOOR_20 = 0.02

# Floor on the stored energy when used as a denominator or feature scale.
# paux_norm divides an external input by this denominator,
# so a near-empty plasma turns a normal beam power into an out-of-distribution feature
MIN_W_MJ = 3e-3

# Total over electron pressure in the stored energy implied by the profiles, ions at n_i T_i = n_e T_e.
# The measured W_MHD the normalizers are fit on counts ions and electrons alike,
# so an electron-only W would put the run-time beta features at about half the fitted distribution.
TOTAL_TO_ELECTRON_PRESSURE = 2.0

# The 10 profile predictor feature slots plus one aux power feature
N_TRANSPORT_NN_INPUTS = N_NN_INPUTS + 1

# Names of the transport_nn_inputs slots, in order.
# The beta-derived slots keep the profile predictor's names even though they come from Wtot here
TRANSPORT_NN_INPUT_NAMES = (*NN_INPUT_NAMES, "paux_norm")

# Dataset variables transport_nn_inputs is derived from (no beta_tor_norm - the
# beta-derived slots come from the stored energy)
TRANSPORT_NN_INPUT_SOURCE_VARS = (
    "ip_MA",
    "b0",
    "b_geo",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
    "power_additional_MW",
    "energy_mhd_MJ",
)

# Coefficients predicted by the transport predictor sources network, in the
# order of the network outputs. Unlike ProfilePredictorTorax there is no
# P_aux_total entry: the auxiliary heating magnitude is a prescribed input here,
# the NN only predicts the deposition shape, the particle fueling,
# the absorbed fraction of the injected power, and the exponent of the prescribed current profile.
SOURCE_SHAPE_COEFFICIENT_NAMES = (
    "S_total",
    "gaussian_location",
    "gaussian_width",
    "electron_heat_fraction",
    "absorption_fraction",
    "current_profile_nu",
)

# Bias on the absorption network output, softplus(2.95) = 3:
# a zero output starts the optical depth at 3 per 1e20 m^-2 of line-integrated density
ABSORPTION_DEPTH_BIAS = 2.95

# Exponent nu of the prescribed current profile j_0 (1 - rho_norm^2)^nu that a zero network output gives,
# and the half-width of its range in ln(nu): nu in (1, 4)
# Below 1 the current sits at the edge and heats it, above 4 q on axis falls well under 1
# A larger nu peaks the current and lowers q on axis:
# on a C-Mod-like circular geometry q on axis is q at the LCFS over 3.0 at nu 1 and over 4.7 at nu 2
CURRENT_PROFILE_NU_REFERENCE = 2.0
CURRENT_PROFILE_NU_LOG_RANGE = math.log(2.0)


@chex.dataclass
class Inputs(profile_predictor_module.DerivedPlasmaParameters):
    """Inputs to the transport predictor module.

    Union of the profile predictor and power balance input sets, minus beta_tor_norm:
    the stored energy is part of the predicted state, so every beta-derived
    quantity is computed from the state stored energy via the *_from_energy_mhd methods
    instead of a prescribed input.
    Those use the store's own betan formula with volume_approx as the volume,
    where the store used the reconstruction volume,
    so a measured energy_mhd_MJ does not give back the store's beta_tor_norm exactly.
    """

    ip_MA: float  # Plasma current [MA]
    b0: float  # Vacuum toroidal field at r0, the one IMAS normalizes beta_tor_norm with [T]
    b_geo: float  # Vacuum toroidal field at the geometric axis [T]
    n_e_line_average_1e20: float  # Line-averaged electron density [10^20 m^-3]
    geometric_axis_r: float  # Geometric major radius [m]
    minor_radius: float  # Minor radius [m]
    elongation: float  # Elongation
    triangularity_upper: float  # Upper triangularity
    triangularity_lower: float  # Bottom triangularity
    power_additional_MW: float  # Auxiliary heating power [MW]
    ds_source_idx: float  # Device index selecting per-device normalization statistics

    def beta_tor_norm_from_energy_mhd(self, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """IMAS beta_tor_norm of a stored energy through the store's own formula, volume_approx as the volume."""
        return plasma_parameters.beta_tor_norm_from_energy_mhd_MJ(
            energy_mhd_MJ,
            self.volume_approx,
            self.minor_radius,
            self.b0,
            self.ip_MA,
        )

    def beta_from_energy_mhd(self, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """Toroidal beta as a fraction of a stored energy."""
        beta_tor_norm = self.beta_tor_norm_from_energy_mhd(energy_mhd_MJ)
        return self.beta_tor_of(beta_tor_norm)

    def te_approx_from_energy_mhd(self, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """Single-fluid temperature estimate <p> / n_e [keV] of a stored energy."""
        beta_tor = self.beta_from_energy_mhd(energy_mhd_MJ)
        return self.te_approx_of(beta_tor)

    def nu_star_from_energy_mhd(self, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        te_keV = self.te_approx_from_energy_mhd(energy_mhd_MJ)
        return self.nu_star_of(te_keV)

    def transport_nn_inputs(self, energy_mhd_MJ: ArrayLike) -> Array:
        # The 10 profile predictor feature slots in the same order, with every
        # beta-derived entry computed from the state Wtot instead of a measured
        # beta_tor_norm, plus a dimensionless aux power feature: P_aux over the
        # Wtot / TAU_REF_S power scale, log1p compressed.
        #
        # Every other slot is a ratio of co-varying controlled quantities and so
        # stays bounded. This one divides an INDEPENDENT external input (P_aux)
        # by the evolving state (energy_mhd_MJ), and the state can be small at plasma
        # initiation while P_aux is high.
        #
        # log1p rather than safe_log: it compresses the tail while keeping the
        # P_aux = 0 ohmic phases finite AND at exactly 0, which was the reason
        # the slot originally carried no log at all.
        W_safe = jnp.maximum(energy_mhd_MJ, MIN_W_MJ)
        paux_norm = jnp.log1p(TAU_REF_S * self.power_additional_MW / W_safe)
        inp_array = jnp.array(
            [
                self.beta_from_energy_mhd(W_safe),
                self.q_star,
                self.epsilon,
                self.fGW,
                self.aB0,
                self.beta_tor_norm_from_energy_mhd(W_safe),
                self.elongation,
                self.triangularity_upper,
                self.triangularity_lower,
                safe_log(self.nu_star_from_energy_mhd(W_safe)),
                paux_norm,
            ]
        )
        return inp_array

    def to_power_balance_inputs(self) -> InputNormalizer.Inputs:
        return PowerBalance.Inputs(
            ip_MA=self.ip_MA,
            b_geo=self.b_geo,
            geometric_axis_r=self.geometric_axis_r,
            minor_radius=self.minor_radius,
            elongation=self.elongation,
            n_e_line_average_1e20=self.n_e_line_average_1e20,
            power_additional_MW=self.power_additional_MW,
            ds_source_idx=self.ds_source_idx,
        )

    def to_profile_predictor_inputs(self, rho: Array, beta_tor_norm: ArrayLike) -> "profile_predictor_module.Inputs":
        """Profile predictor inputs. beta_tor_norm is required because it is not a
        measured input here, callers derive it from the state Wtot."""
        return profile_predictor_module.Inputs(
            ip_MA=self.ip_MA,
            b0=self.b0,
            b_geo=self.b_geo,
            beta_tor_norm=beta_tor_norm,
            n_e_line_average_1e20=self.n_e_line_average_1e20,
            geometric_axis_r=self.geometric_axis_r,
            minor_radius=self.minor_radius,
            elongation=self.elongation,
            triangularity_upper=self.triangularity_upper,
            triangularity_lower=self.triangularity_lower,
            ds_source_idx=self.ds_source_idx,
            rho=rho,
        )


# Inputs fields transport_nn_input_matrix reads from a dataset
_TRANSPORT_NN_INPUT_MATRIX_VARS = (
    "ip_MA",
    "b0",
    "b_geo",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
    "power_additional_MW",
)


def transport_nn_input_matrix(ds: xr.Dataset) -> np.ndarray:
    """(N, N_TRANSPORT_NN_INPUTS) matrix of the transport features over a flattened dataset (see flat_columns).

    The beta-derived entries use the MEASURED stored energy
    (at runtime the modules use the state-implied Wtot instead).
    The profile predictor's counterpart is module.nn_input_matrix.
    """
    columns = flat_columns(ds, _TRANSPORT_NN_INPUT_MATRIX_VARS)
    input_columns = dict(zip(_TRANSPORT_NN_INPUT_MATRIX_VARS, columns.T, strict=True))
    energy_mhd_MJ = flat_columns(ds, ["energy_mhd_MJ"])[:, 0]
    # ds_source_idx is unused by transport_nn_inputs
    inputs = Inputs(**input_columns, ds_source_idx=np.zeros(len(columns)))
    return np.asarray(inputs.transport_nn_inputs(energy_mhd_MJ)).T


def make_transport_nn_input_normalizer(method: str, fit_ds: xr.Dataset | None, n_devices: int, target_idx: int) -> FeatureNormalizer:
    """Build the per-device stat stage over the 11 transport features.

    Thin wrapper around normalization.make_feature_normalizer (which holds the
    method dispatch shared with the profile predictor), so fit_ds None yields
    identity statistics with the correct pytree structure for callers about to
    overwrite the buffers from a checkpoint.
    """
    fit_data = None if fit_ds is None else feature_fit_arrays(fit_ds, transport_nn_input_matrix(fit_ds))
    return make_feature_normalizer(method, fit_data, n_devices, N_TRANSPORT_NN_INPUTS, target_idx)


def energy_mhd_from_profiles(ne20: Array, te_keV: Array, rho: Array, volume_m3: ArrayLike) -> ArrayLike:
    """Stored energy [MJ] implied by ne/te profiles on rho, ions included (TOTAL_TO_ELECTRON_PRESSURE).

    p = TOTAL_TO_ELECTRON_PRESSURE n_e T_e, as the measured W_MHD counts the ions too,
    with dV = V d(rho^2) so a flat profile recovers W = (3/2) p V exactly.
    Fast ions, dilution and T_i != T_e are left out.
    """
    pressure_electron_Pa = ne20 * 1e20 * te_keV * 1e3 * eV
    pressure_Pa = TOTAL_TO_ELECTRON_PRESSURE * pressure_electron_Pa
    return 1.5 * jnp.trapezoid(pressure_Pa * 2.0 * rho, rho) * volume_m3 / 1e6


@chex.dataclass
class Output:
    ne: Array  # Electron density profile on rho [1e20 m^-3]
    te: Array  # Electron temperature profile on rho [keV]
    rho: Array  # The rho grid the profiles are evaluated on
    # Predictions the training loss can anchor to the measured signals (see TransportPredictorTRB):
    # the sciml submodules', a multiobjective transformer's heads, TORAX's own stored energy and ohmic power.
    # NaN where a model type predicts none
    energy_mhd_MJ_pred: float = float("nan")
    power_ohm_MW_pred: float = float("nan")
    power_radiated_MW_pred: float = float("nan")
    # Per-step diagnostics (the profiles before the positivity clip, the stored-energy state),
    # no_save keeps them out of the stacked rollout output and the test-eval results
    debug_info: dict | None = no_save_field(default=None)


class TransportPredictor(TimeDepModule):
    """Base for the time-dependent profile predictors.

    Inputs are always in physical units plus the device index.
    Subclasses define their own State: (stored energy, profile history buffer, TORAX internals).
    """

    # A TimeDepModule exposes its State, Inputs, and Output classes as class attributes.
    # Inputs and Output are shared by every subclass and defined at module level, so the class points at them
    Inputs = Inputs
    Output = Output

    # Stepper the module runs under.
    # SIMPLE_EULER integrates a continuous state and takes a discrete field as the next state
    STEPPER_TYPE: ClassVar[StepperType] = StepperType.SIMPLE_EULER

    @staticmethod
    def positive_profiles(ne: Array, te: Array):
        """The profiles kept above MIN_PROFILE by a leaky floor, and a debug dict.

        Each point is unchanged at or above MIN_PROFILE, and MIN_PROFILE + PROFILE_LEAK_SLOPE (x - MIN_PROFILE) below it.
        A hard clip kills the gradients, so a network which drifted there could never bring it back.
        This keeps its the identity when in a reasonable range, so the profiles carried from step to step never drift by its gain.
        A point dips below 0 only from about MIN_PROFILE - MIN_PROFILE / PROFILE_LEAK_SLOPE (-0.1) down.
        """
        ne_pos = jnp.where(ne >= MIN_PROFILE, ne, MIN_PROFILE + PROFILE_LEAK_SLOPE * (ne - MIN_PROFILE))
        te_pos = jnp.where(te >= MIN_PROFILE, te, MIN_PROFILE + PROFILE_LEAK_SLOPE * (te - MIN_PROFILE))
        debug_info = {
            "ne_orig": ne,
            "te_orig": te,
        }
        return ne_pos, te_pos, debug_info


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

    # Per-device stat stage (CORAL or z-score) over the 11 transport_nn_inputs
    # Frozen like every normalizer, the trainable getters never include it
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
    def init(
        cls,
        d_model: int,
        num_heads: int,
        history_len: int,
        nn_width: int,
        nn_depth: int,
        rhogrid: Array,
        normalizer: FeatureNormalizer,
        multiobjective: bool,
        prng_seed: int = 42,
    ) -> "TransportPredictorTransformer":
        key_feat, key_prof, key_pos, key_attn, key_head = jax.random.split(jax.random.PRNGKey(prng_seed), 5)
        rhogrid_tuple = profile_predictor_module.static_rhogrid(rhogrid)
        n_rho = len(rhogrid_tuple)
        feature_embed = eqx.nn.Linear(N_TRANSPORT_NN_INPUTS, d_model, key=key_feat)
        # Peak-normalized [ne | te] rows plus their two peaks
        profile_embed = eqx.nn.Linear(2 * n_rho + 2, d_model, key=key_prof)
        # Small random init breaks slot symmetry when the buffer holds a
        # constant history (a sample at the start of a shot)
        pos_embed = 0.02 * jax.random.normal(key_pos, (history_len, d_model))
        attention = eqx.nn.MultiheadAttention(num_heads=num_heads, query_size=d_model, key=key_attn)
        head = eqx.nn.MLP(
            in_size=d_model,
            # +2 for the ne and te time scales, +2 more for the multiobjective stored energy and ohmic power
            out_size=2 * n_rho + 2 + (2 if multiobjective else 0),
            width_size=nn_width,
            depth=nn_depth,
            key=key_head,
        )
        # A zero last layer changes no profile point and gives both time scales TAU_REF_S, so training starts from persistence
        last_layer = head.layers[-1]
        zero_weight = jnp.zeros_like(last_layer.weight)
        zero_bias = jnp.zeros_like(last_layer.bias)
        head = eqx.tree_at(lambda mlp: (mlp.layers[-1].weight, mlp.layers[-1].bias), head, (zero_weight, zero_bias))
        return cls(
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


class TransportPredictorSciML(TransportPredictor):
    """Transport predictor using a time-dependent power balance and a
    time-independent profile predictor.

    The power balance evolves the stored energy state. Each step the evolving
    Wtot is converted to a normalized beta through the store's own betan formula
    with volume_approx as the volume, exact up to the volume_approx / reconstruction
    volume ratio since the store used the reconstruction volume,
    and fed to the profile predictor, so profile-loss gradients flow into
    the power balance networks and the profiles follow the predicted dynamics.

    The Output surfaces the power balance's Wtot / P_oh / P_rad predictions
    so the training loss can anchor them to the measured signals while the
    whole module trains on the profiles (see TransportPredictorTRB).
    """

    power_balance: PowerBalance
    profile_predictor: ProfilePredictor

    State = PowerBalance.State

    @classmethod
    def init(
        cls,
        power_balance: PowerBalance,
        profile_predictor: ProfilePredictor,
    ) -> "TransportPredictorSciML":
        return cls(power_balance=power_balance, profile_predictor=profile_predictor)

    def __call__(self, state: PowerBalance.State, inputs: Inputs) -> tuple[PowerBalance.State, Output]:
        # The power balance model normalizes internally with its own stats
        pb_state_dot, pb_output = self.power_balance(state=state, inputs=inputs.to_power_balance_inputs())

        # energy_mhd_MJ_pred is the floored current-state estimate (positive_wtot)
        energy_mhd_MJ = pb_output.energy_mhd_MJ_pred
        beta_tor_norm_used = inputs.beta_tor_norm_from_energy_mhd(energy_mhd_MJ)

        rho = jnp.array(self.profile_predictor.rhogrid)
        pp_output = self.profile_predictor(inputs.to_profile_predictor_inputs(rho=rho, beta_tor_norm=beta_tor_norm_used))

        # Unwrap the xr.DataArray profiles: xarray leaves do not survive the
        # stepper output stacking
        ne, te, debug_info = self.positive_profiles(pp_output.ne.data, pp_output.te.data)
        debug_info.update(
            P_cond_MW=pb_output.P_cond_MW,
            taue_pred=pb_output.taue_predictor_output.taue_pred,
            beta_tor_norm_used=beta_tor_norm_used,
        )

        output = Output(
            ne=ne,
            te=te,
            rho=rho,
            energy_mhd_MJ_pred=energy_mhd_MJ,
            power_ohm_MW_pred=pb_output.power_ohm_MW_pred,
            power_radiated_MW_pred=pb_output.power_radiated_MW_pred,
            debug_info=debug_info,
        )
        return pb_state_dot, output


class TransportPredictorTorax(TransportPredictor):
    """TORAX transport predictor carrying the TORAX simulation state between steps.

    Not a ProfilePredictorTorax subclass, the two only share the free functions of torax_module:
    that module is a relaxation estimator which has to infer the auxiliary heating magnitude with a NN,
    while here P_aux is an input fed straight to the generic_heat source,
    and the sources network only predicts the deposition shape, the particle fueling,
    the density-dependent absorbed fraction of the injected power, and the exponent of the prescribed current profile.
    Every beta-derived feature comes from the stored energy implied by the profile state, there is no input beta_tor_norm.

    The State holds the TORAX SimState, so T_i and every other TORAX internal persist over a rollout:
    the ion channel evolves, and no TORAX state is rebuilt between steps.
    The current is not evolved:
    psi of every step comes from the current-profile formula of TORAX at the measured Ip, the geometry of the step,
    and the exponent the sources network predicts for the step (build_provider), so q follows the measured Ip and never relaxes.
    A segment starts from seed_state: the measured ne / te, T_i equal to T_e, and that formula psi.
    One __call__ reports the state at the current time and advances it by exactly one solver step of sim_dt
    under the runtime params and the geometry of the current inputs,
    so the time step calculator of the torax config must hold dt == sim_dt and never cut a step.
    The module returns its next state, which is a TORAX pytree no state partition can split, so it runs under the DISCRETE stepper.
    rhogrid must span [0, 1] inclusive, it doubles as the initial-condition grid.
    """

    STEPPER_TYPE: ClassVar[StepperType] = StepperType.DISCRETE

    rhogrid: tuple = eqx.field(static=True)
    # TORAX transport model the transport network parameterizes, a TRANSPORT_COEFFICIENT_NAMES key
    transport_model: str = eqx.field(static=True)
    # Per-sample geometry builder, one of VALID_GEOMETRY_BUILDERS
    geometry_builder: str = eqx.field(static=True)
    # Radial exponent p in delta(rho_norm) = delta_edge * rho_norm**p, only used by the miller builder
    delta_exponent: float = eqx.field(static=True)

    nn_transport: RtdMLP
    nn_sources: RtdMLP
    nn_edge: RtdMLP
    # Per-device stat stage (CORAL or z-score) over the 11 transport_nn_inputs
    normalizer: FeatureNormalizer

    step_fn: torax_experimental.SimulationStepFn = eqx.field(static=True)

    # Static mesh info for the JAX-differentiable geometry construction, see make_step_fn_and_grid
    _face_centers: tuple = eqx.field(static=True)
    _rho_hires_norm: tuple = eqx.field(static=True)
    # Outer simulation time step [s], the fixed dt of the torax config
    sim_dt: float = eqx.field(static=True)

    @chex.dataclass
    class State:
        # TORAX state at the current time
        sim_state: torax_experimental.SimState
        # Post-processed outputs of the segment start, handed to every step unchanged (see __call__)
        post_processed_initial: PostProcessedOutputs
        # Stored thermal energy [MJ] and ohmic power [MW] TORAX computes for sim_state (inferred_outputs)
        energy_thermal_MJ: Array
        power_ohm_MW: Array

    def __init__(
        self,
        nn_width: int,
        nn_depth: int,
        rhogrid: tuple,
        torax_config: ToraxConfig | dict,
        key: jax.random.PRNGKey,
        normalizer: FeatureNormalizer,
        sim_dt: float,
        transport_model: str,
        geometry_builder: str,
        delta_exponent: float,
    ):
        check_torax_choices(transport_model, geometry_builder)
        self.transport_model = transport_model
        self.geometry_builder = geometry_builder
        self.delta_exponent = float(delta_exponent)
        self.normalizer = normalizer
        self.nn_transport, self.nn_sources, self.nn_edge = make_torax_networks(
            N_TRANSPORT_NN_INPUTS, transport_model, len(SOURCE_SHAPE_COEFFICIENT_NAMES), nn_width, nn_depth, key
        )
        self.step_fn, self._face_centers, self._rho_hires_norm = make_step_fn_and_grid(torax_config, transport_model)
        # Coerce to tuple: arrays in static fields break pytree metadata
        # equality (ambiguous truth value) when two module instances coexist
        self.rhogrid = profile_predictor_module.static_rhogrid(rhogrid)

        # One solver step of sim_dt per __call__:
        # the fixed dt must equal it, and no step may be cut by backtracking or at t_final
        provider = self.step_fn.runtime_params_provider
        time_steps = provider.time_step_calculator
        if time_steps.allow_backtracking:
            raise ValueError("One __call__ is one solver step, time_step_calculator.allow_backtracking must be False")
        dt = float(time_steps.dt.get_value(0.0))
        if abs(dt - sim_dt) > 1e-9:
            raise ValueError(f"The torax config steps by dt = {dt} s, but the outer simulation dt is {sim_dt} s")
        if time_steps.exact_t_final:
            raise ValueError("One __call__ is one solver step of sim_dt, time_step_calculator.exact_t_final must be False")
        # The step function of TORAX returns a sawtooth crash in place of a solver step
        if provider.mhd.sawtooth is not None:
            raise ValueError("One __call__ is one solver step, the torax config must hold no sawtooth model")
        # build_provider prescribes psi every step, which TORAX reads only from profile_conditions with the current not evolved
        if provider.numerics.evolve_current or provider.profile_conditions.psi is None:
            raise ValueError("TransportPredictorTorax prescribes psi: numerics.evolve_current False and psi_source 'profile_conditions'")
        self.sim_dt = float(sim_dt)

    @classmethod
    def init(
        cls,
        rhogrid: Array,
        torax_config: ToraxConfig | dict,
        nn_width: int,
        nn_depth: int,
        prng_seed: int,
        normalizer: FeatureNormalizer,
        sim_dt: float,
        transport_model: str,
        geometry_builder: str,
        delta_exponent: float,
    ):
        return cls(
            nn_width=nn_width,
            nn_depth=nn_depth,
            rhogrid=rhogrid,
            torax_config=torax_config,
            key=jax.random.PRNGKey(prng_seed),
            normalizer=normalizer,
            sim_dt=sim_dt,
            transport_model=transport_model,
            geometry_builder=geometry_builder,
            delta_exponent=delta_exponent,
        )

    def transport_coefficients(self, nn_transport_out: jax.Array, minor_radius: ArrayLike) -> dict:
        """Bound the raw transport-network outputs to physical ranges, see bound_transport_coefficients."""
        return bound_transport_coefficients(self.transport_model, nn_transport_out, minor_radius)

    def nn_coefficients(self, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> dict:
        """Transport, source and edge coefficients from the networks, bounded so the TORAX solver stays stable.

        The shared source coefficients and edge BCs are bound_source_coefficients and bound_edge_coefficients,
        the edge temperature scale from the state-implied stored energy instead of a measured beta_tor_norm.
        The heating MAGNITUDE is not here, it is the measured power_additional_MW input (build_provider).
        The network only predicts its absorbed fraction, 1 - exp(-softplus x n_e_line_average_1e20 x a):
        a dimensionless optical depth per 1e20 m^-2 of line-integrated density n_e a,
        linear in it when optically thin and saturating smoothly toward 1.
        ABSORPTION_DEPTH_BIAS starts the depth at 3 per 1e20 m^-2.
        current_profile_nu, the exponent of the prescribed current profile (build_provider),
        is CURRENT_PROFILE_NU_REFERENCE exp(CURRENT_PROFILE_NU_LOG_RANGE tanh(output)).
        """
        nn_inputs = self.normalizer(inputs.transport_nn_inputs(energy_mhd_MJ), inputs.ds_source_idx)
        nn_transport_out = self.nn_transport(nn_inputs)
        nn_sources_out = self.nn_sources(nn_inputs)
        absorption_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("absorption_fraction")
        absorption_opacity = jax.nn.softplus(nn_sources_out[absorption_idx : absorption_idx + 1] + ABSORPTION_DEPTH_BIAS)
        nu_idx = SOURCE_SHAPE_COEFFICIENT_NAMES.index("current_profile_nu")
        nu_log_offset = CURRENT_PROFILE_NU_LOG_RANGE * jnp.tanh(nn_sources_out[nu_idx : nu_idx + 1])
        current_profile_nu = CURRENT_PROFILE_NU_REFERENCE * jnp.exp(nu_log_offset)
        line_density_1e20_m2 = inputs.n_e_line_average_1e20 * inputs.minor_radius
        return {
            **self.transport_coefficients(nn_transport_out, inputs.minor_radius),
            **bound_source_coefficients(SOURCE_SHAPE_COEFFICIENT_NAMES, nn_sources_out, inputs.n_e_line_average_1e20, inputs.volume_approx),
            "absorption_fraction": 1.0 - jnp.exp(-absorption_opacity * line_density_1e20_m2),
            "current_profile_nu": current_profile_nu,
            **bound_edge_coefficients(
                self.nn_edge(nn_inputs), inputs.n_e_line_average_1e20, inputs.te_approx_from_energy_mhd(energy_mhd_MJ)
            ),
            **geometry_shape_coefficients(self.geometry_builder, inputs, energy_mhd_MJ),
        }

    def build_provider(
        self,
        inputs: Inputs,
        coeffs: dict,
        ne_ic: Array | None = None,
        te_ic: Array | None = None,
    ) -> torax_experimental.RuntimeParamsProvider:
        """Runtime params provider of the current inputs, holding the per-sample geometry and the psi prescribed on it.

        psi is the current-profile formula at the measured Ip with the exponent coeffs["current_profile_nu"].
        ne_ic / te_ic on rhogrid set the initial profile conditions of a seed, T_i equal to T_e.
        """
        geo = build_geometry(self.geometry_builder, inputs, coeffs, self._face_centers, self._rho_hires_norm, self.delta_exponent)
        current_profile_nu = jnp.squeeze(coeffs["current_profile_nu"])
        psi = current_formula_psi(geo, inputs.ip_MA * 1e6, current_profile_nu)
        mapping = shared_provider_mapping(inputs.ip_MA, self.transport_model, coeffs) | {
            # Measured auxiliary heating, the NN-predicted absorption_fraction scales it into absorbed power inside TORAX
            "sources.generic_heat.P_total": torax_experimental.TimeVaryingScalarUpdate(
                value=jnp.atleast_1d(inputs.power_additional_MW * 1e6)
            ),
            "sources.generic_heat.absorption_fraction": torax_experimental.TimeVaryingScalarUpdate(value=coeffs["absorption_fraction"]),
            "profile_conditions.psi": torax_experimental.TimeVaryingArrayUpdate(value=psi[jnp.newaxis, :], rho_norm=geo.rho_norm),
        }
        if ne_ic is not None and te_ic is not None:
            rho_ic = jnp.array(self.rhogrid)
            t_ic_update = torax_experimental.TimeVaryingArrayUpdate(value=te_ic[jnp.newaxis, :], rho_norm=rho_ic)
            # The ion temperature is assumed equal to the electron one
            mapping["profile_conditions.T_e"] = t_ic_update
            mapping["profile_conditions.T_i"] = t_ic_update
            mapping["profile_conditions.n_e"] = torax_experimental.TimeVaryingArrayUpdate(
                value=1e20 * ne_ic[jnp.newaxis, :], rho_norm=rho_ic
            )
        return sample_runtime_params_provider(self.step_fn, mapping, geo)

    @staticmethod
    def inferred_outputs(post_processed: PostProcessedOutputs) -> dict:
        """Stored thermal energy [MJ] and ohmic power [MW] TORAX computes for a state, keyed by their State fields.

        The thermal stored energy counts ions and impurities at T_i, no fast ions.
        A multiobjective case anchors it to the measured energy_mhd, which counts the fast ions too,
        so on beam-heated shots the anchor pulls the thermal energy up by the fast-ion share, a known bias.
        The ohmic power is the flux-surface-averaged sigma <E.B>^2 / <B^2> at the Sauter conductivity of the state.
        """
        return {
            "energy_thermal_MJ": post_processed.W_thermal_total / 1e6,
            "power_ohm_MW": post_processed.P_ohmic_e / 1e6,
        }

    def seed_state(self, inputs: Inputs, ne: Array, te: Array) -> "TransportPredictorTorax.State":
        """Build the state of a segment start from ne / te profiles on rhogrid.

        The profiles are floored first, measured ones can hold exact-zero te points (see TE_SEED_FLOOR_KEV),
        and their edge points are pinned to the NN Dirichlet BCs, a discontinuity at the LCFS can NaN the solver.
        T_i starts equal to T_e, psi is the one build_provider prescribes.
        """
        rho = jnp.array(self.rhogrid)
        ne_floored = jnp.maximum(ne, NE_SEED_FLOOR_20)
        te_floored = jnp.maximum(te, TE_SEED_FLOOR_KEV)
        energy_mhd_MJ = energy_mhd_from_profiles(ne_floored, te_floored, rho, inputs.volume_approx)
        coeffs = self.nn_coefficients(inputs, energy_mhd_MJ)
        te_ic = te_floored.at[-1].set(jnp.squeeze(coeffs["T_e_right_bc"]))
        ne_ic = ne_floored.at[-1].set(jnp.squeeze(coeffs["n_e_right_bc"]))
        provider = self.build_provider(inputs, coeffs, ne_ic=ne_ic, te_ic=te_ic)
        sim_state, post_processed = torax_experimental.get_initial_state_and_post_processed_outputs(
            step_fn=self.step_fn,
            runtime_params_overrides=provider,
        )
        inferred = self.inferred_outputs(post_processed)
        return TransportPredictorTorax.State(
            sim_state=sim_state,
            post_processed_initial=post_processed,
            energy_thermal_MJ=inferred["energy_thermal_MJ"],
            power_ohm_MW=inferred["power_ohm_MW"],
        )

    def __call__(self, state: "TransportPredictorTorax.State", inputs: Inputs) -> tuple:
        rho = jnp.array(self.rhogrid)
        # Profiles at the current time on rhogrid, edge values included
        ne_now, te_now = interp_core_profiles(state.sim_state.core_profiles, self._face_centers, rho)
        energy_mhd_MJ = energy_mhd_from_profiles(ne_now, te_now, rho, inputs.volume_approx)
        coeffs = self.nn_coefficients(inputs, energy_mhd_MJ)
        provider = self.build_provider(inputs, coeffs)

        # Every step is handed the post-processed outputs of the segment start, never those of the step before.
        # TORAX reads the previous outputs only for dW/dt and the cumulative energies, which no prediction reads,
        # and carried through a rollout their cumulative sums make the XLA GPU compiler reject the loop with a fusion cycle.
        # The stored energy and the ohmic power of a step depend on its state alone, which is all inferred_outputs reads
        sim_state_next, post_processed_next = advance_clamped_step(self.step_fn, state.sim_state, state.post_processed_initial, provider)

        ne_now, te_now, debug_info = self.positive_profiles(ne_now, te_now)
        debug_info.update(energy_mhd_MJ_state=energy_mhd_MJ)
        output = Output(
            ne=ne_now,
            te=te_now,
            rho=rho,
            energy_mhd_MJ_pred=state.energy_thermal_MJ,
            power_ohm_MW_pred=state.power_ohm_MW,
            debug_info=debug_info,
        )
        inferred_next = self.inferred_outputs(post_processed_next)
        state_next = TransportPredictorTorax.State(
            sim_state=sim_state_next,
            post_processed_initial=state.post_processed_initial,
            energy_thermal_MJ=inferred_next["energy_thermal_MJ"],
            power_ohm_MW=inferred_next["power_ohm_MW"],
        )
        return state_next, output


class TransportPredictorEnv(ModuleTrainingEnv):
    """Training environment shared by every transport predictor architecture.

    State seeding uses the measured signals at the segment start,
    and for the transformer also the measured profiles of the steps before it (the history_vars of its dataloader config):
    the state_init_vars of the dataloader carry the t0 slice of the profiles, the stored energy,
    and every scalar input (the TORAX seed needs them),
    so create_state never has to slice the time axis itself.
    """

    module: TransportPredictor
    domain_adaptation: str | None = eqx.field(static=True, kw_only=True)
    # The power balance submodules a sciml case keeps out of the trainable selection (FREEZABLE_SUBMODULES),
    # handed to its PowerBalanceEnv
    freeze_submodules: list[str] = eqx.field(static=True, default_factory=list)
    # Always the STEPPER_TYPE of the module, so no caller can pair a module with a stepper it cannot run under
    stepper: StepperType = eqx.field(static=True, init=False)

    def __post_init__(self):
        self.stepper = self.module.STEPPER_TYPE

    def create_state(self, observations: dict[str, ArrayLike], inputs: dict[str, ArrayLike]):
        # asarray: eager callers hand numpy-backed xr data, and the modules
        # index the carried state with jax-only ops (.at)
        ne0 = jnp.asarray(observations["n_e_1e20"].data)
        te0 = jnp.asarray(observations["t_e_keV"].data)

        if isinstance(self.module, TransportPredictorTransformer):
            # The last buffer row is the profile of the current step, the measured one at the sample start.
            # The rows before it are the measured profiles of the steps before the sample, most recent last.
            # The dataloader repeats the first step of a shot where the shot has no earlier step
            ne_history = jnp.asarray(observations[NE_HISTORY_VAR].data)
            te_history = jnp.asarray(observations[TE_HISTORY_VAR].data)
            rows_measured = jnp.concatenate([ne_history, te_history], axis=-1)
            num_rows_held = rows_measured.shape[0]
            num_rows_before = self.module.history_len - 1
            if num_rows_held < num_rows_before:
                raise ValueError(f"The dataloader holds {num_rows_held} steps of profile history, the transformer needs {num_rows_before}.")
            rows_before = rows_measured[num_rows_held - num_rows_before :]
            row_now = jnp.concatenate([ne0, te0])
            profiles = jnp.concatenate([rows_before, row_now[jnp.newaxis, :]], axis=0)
            return TransportPredictorTransformer.State(profiles=profiles)

        if isinstance(self.module, TransportPredictorSciML):
            return PowerBalance.State(energy_mhd_MJ=observations["energy_mhd_MJ"].data)

        if isinstance(self.module, TransportPredictorTorax):
            inputs_initial = self.create_inputs(observations)
            return self.module.seed_state(inputs_initial, ne0, te0)

        raise ValueError(f"Unknown transport predictor module type: {type(self.module)}")

    @staticmethod
    def create_inputs(inputs: dict[str, ArrayLike]):
        # Top-level module inputs are always in physical units,
        # normalization happens inside the modules
        if isinstance(inputs, xr.Dataset):
            inputs = {var: inputs[var].data for var in inputs.data_vars}
        return Inputs(
            ip_MA=inputs["ip_MA"],
            b0=inputs["b0"],
            b_geo=inputs["b_geo"],
            n_e_line_average_1e20=inputs["n_e_line_average_1e20"],
            geometric_axis_r=inputs["geometric_axis_r"],
            minor_radius=inputs["minor_radius"],
            elongation=inputs["elongation"],
            triangularity_upper=inputs["triangularity_upper"],
            triangularity_lower=inputs["triangularity_lower"],
            power_additional_MW=inputs["power_additional_MW"],
            ds_source_idx=inputs["ds_source_idx"],
        )

    def get_trainable(self):
        """Trainable leaves for the optimizer partition.

        Selects NN leaves explicitly, never whole modules: normalizer
        statistics are ordinary array leaves on every module and must stay
        frozen (a broad eqx.filter over a module would silently train them).
        The sciml power balance selection is delegated to PowerBalanceEnv so
        the two studies can never drift apart on what counts as trainable.
        """
        if self.domain_adaptation == "transfer":
            last_layer_leaves = []
            if isinstance(self.module, TransportPredictorTransformer):
                last_layer_leaves += [
                    self.module.head.layers[-1].weight,
                    self.module.head.layers[-1].bias,
                ]
            if isinstance(self.module, TransportPredictorTorax):
                for nn in (self.module.nn_transport, self.module.nn_sources, self.module.nn_edge):
                    last_layer_leaves += [nn.layers[-1].weight, nn.layers[-1].bias]
            if isinstance(self.module, TransportPredictorSciML):
                pb_env = PowerBalanceEnv(
                    module=self.module.power_balance,
                    domain_adaptation="transfer",
                    freeze_submodules=self.freeze_submodules,
                )
                last_layer_leaves += pb_env.get_trainable()
                nn = self.module.profile_predictor.nn
                last_layer_leaves += [nn.layers[-1].weight, nn.layers[-1].bias]
            return last_layer_leaves

        trainable_leaves = {}
        if isinstance(self.module, TransportPredictorTransformer):
            for name in ("feature_embed", "profile_embed", "pos_embed", "attention", "head"):
                trainable_leaves[name] = eqx.filter(getattr(self.module, name), eqx.is_inexact_array)
        elif isinstance(self.module, TransportPredictorTorax):
            for name in ("nn_transport", "nn_sources", "nn_edge"):
                trainable_leaves[name] = eqx.filter(getattr(self.module, name), eqx.is_inexact_array)
        elif isinstance(self.module, TransportPredictorSciML):
            pb_env = PowerBalanceEnv(
                module=self.module.power_balance,
                domain_adaptation=self.domain_adaptation,
                freeze_submodules=self.freeze_submodules,
            )
            trainable_leaves["power_balance"] = pb_env.get_trainable()
            trainable_leaves["profile_predictor"] = eqx.filter(self.module.profile_predictor.nn, eqx.is_inexact_array)

        return trainable_leaves
