import abc
import math
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from popsim import TimeDepModule, no_save_field
from popsim.math_utils import identity_clamp, safe_log
from popsim.ml.dataloading import HISTORY_VALID_VAR, HISTORY_VAR_SUFFIX
from popsim.ml.envs import ModuleTrainingEnv
from popsim.simulate import StepperType
from scipy.constants import eV
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.modules import plasma_parameters
from transport_study.modules.attention_block import (
    input_history_rows,
    last_history_rows,
)
from transport_study.modules.model_types import NN_INIT_DEFAULTS, DeclaresModelTypes
from transport_study.modules.normalization import (
    FeatureNormalizer,
    InputNormalizer,
    feature_fit_arrays,
    flat_columns,
    make_feature_normalizer,
)
from transport_study.modules.power_balance.module import PowerBalance

# Namespace import: the profile predictor also names its input dataclass
# Inputs, and a from-import alias makes ruff and isort fight over sorting
from transport_study.modules.profile_predictor import module as profile_predictor_module
from transport_study.modules.profile_predictor.module import (
    N_NN_INPUTS,
    NN_INPUT_NAMES,
)
from transport_study.modules.torax_common import TAU_REF_S

# Positivity floor for the profile outputs, ne [1e20 m^-3] and te [keV]
MIN_PROFILE = 1e-3
# Slope of the profiles below MIN_PROFILE (TransportPredictor.positive_profiles)
PROFILE_LEAK_SLOPE = 0.01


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

# The physical inputs every transport predictor model consumes (the TRB adds ds_source_idx itself).
# Normalization happens inside the modules.
# There is deliberately no beta_tor_norm, beta quantities come from the evolving state Wtot.
TRANSPORT_INPUT_VARS = (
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

# Dataset variables transport_nn_inputs is derived from, the beta-derived slots from the stored energy
TRANSPORT_NN_INPUT_SOURCE_VARS = (*TRANSPORT_INPUT_VARS, "energy_mhd_MJ")

# Measured profiles of the steps before a sample, attached by the dataloader of a case whose class lists them in HISTORY_VARS
NE_HISTORY_VAR = f"n_e_1e20{HISTORY_VAR_SUFFIX}"
TE_HISTORY_VAR = f"t_e_keV{HISTORY_VAR_SUFFIX}"
# The measured signals a data-driven model with a memory starts from: the profiles and the inputs of the steps before each sample
MEASURED_HISTORY_VARS = ("n_e_1e20", "t_e_keV", *TRANSPORT_INPUT_VARS)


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
        te_approx_keV = self.te_approx_from_energy_mhd(energy_mhd_MJ)
        return self.nu_star_of(te_approx_keV)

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
    # those of the sciml-taue-shape submodules, the extra heads of a multiobjective transformer,
    # and the stored energy and ohmic power TORAX computes.
    # NaN where a model type predicts none
    energy_mhd_MJ_pred: float = float("nan")
    power_ohm_MW_pred: float = float("nan")
    power_radiated_MW_pred: float = float("nan")
    # Per-step diagnostics (the profiles before the positivity clip, the stored-energy state),
    # no_save keeps them out of the stacked rollout output and the test-eval results
    debug_info: dict | None = no_save_field(default=None)


class TransportPredictor(TimeDepModule, DeclaresModelTypes):
    """Base for the time-dependent profile predictors.

    Inputs are always in physical units plus the device index.
    Subclasses define their own State: (stored energy, profile history buffer, TORAX internals).

    A subclass declares its model types (DeclaresModelTypes) and what the study and the TRB must prepare for it in the ClassVars below,
    and implements init, initial_state, trainable_leaves, and __call__.
    """

    # A TimeDepModule exposes its State, Inputs, and Output classes as class attributes.
    # Inputs and Output are shared by every subclass and defined at module level, so the class points at them
    Inputs = Inputs
    Output = Output

    # Stepper the module runs under.
    # SIMPLE_EULER integrates a continuous state and takes a discrete field as the next state
    STEPPER_TYPE: ClassVar[StepperType] = StepperType.SIMPLE_EULER
    # Composed of a trained power balance and a trained profile predictor, each a prereq case handed to init
    TAKES_SUBMODULES: ClassVar[bool] = False
    # False for a model without a feature normalizer, init is then handed None
    NORMALIZES_INPUTS: ClassVar[bool] = True
    # Builds a geometry per step, so the geometry_builder case axis applies
    BUILDS_GEOMETRY: ClassVar[bool] = False
    # Measured signals the training loss anchors the predictions of the model to, in every case
    ANCHORED_SIGNALS: ClassVar[tuple[str, ...]] = ()
    # Signals anchored in a multiobjective case alone, a model with none ignores the multiobjective case axis
    MULTIOBJECTIVE_SIGNALS: ClassVar[tuple[str, ...]] = ()
    # Signals whose measured values before each sample the dataloader attaches (history_vars)
    HISTORY_VARS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        """Model init config entries of model_type that no case axis sets, before any tuned config"""
        return dict(NN_INIT_DEFAULTS)

    @classmethod
    @abc.abstractmethod
    def init(
        cls,
        model_type: str,
        model_init_config: dict,
        rhogrid: ArrayLike,
        normalizer: FeatureNormalizer | None,
        submodules: tuple | None,
    ) -> "TransportPredictor":
        """Build the model of model_type from its model init config

        normalizer: fitted stat stage over the transport features, None when NORMALIZES_INPUTS is False
        submodules: the (power balance, profile predictor) modules, None unless TAKES_SUBMODULES
        """

    @abc.abstractmethod
    def initial_state(self, observations: dict[str, ArrayLike]):
        """State at the start of a sample, from the measured signals the dataloader hands over

        The state_init_vars of the dataloader carry the t0 slice of the profiles, the stored energy, and every scalar input,
        and the history_vars of a model with HISTORY_VARS the measured steps before the sample.
        """

    @abc.abstractmethod
    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        """Trainable leaves for the optimizer partition, the last layers alone in a transfer finetune

        Selects NN leaves explicitly, never whole modules:
        normalizer statistics are ordinary array leaves on every module and must stay frozen
        (a broad eqx.filter over a module would silently train them).
        freeze_submodules: names of the power balance submodules kept out of the selection (FREEZABLE_SUBMODULES)
        """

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


def peak_normalized_rows(profiles: Array, n_rho: int) -> Array:
    """(rows, 2 * n_rho + 2) network inputs [ne / ne_peak | te / te_peak | ne_peak, te_peak] of raw [ne | te] rows.

    The profile part is in [0, 1] and the peaks carry the scale.
    The MIN_PROFILE floor keeps a zero row from dividing by 0.
    """
    ne_rows = profiles[:, :n_rho]
    te_rows = profiles[:, n_rho:]
    ne_peaks = jnp.maximum(jnp.max(ne_rows, axis=1, keepdims=True), MIN_PROFILE)
    te_peaks = jnp.maximum(jnp.max(te_rows, axis=1, keepdims=True), MIN_PROFILE)
    return jnp.concatenate([ne_rows / ne_peaks, te_rows / te_peaks, ne_peaks, te_peaks], axis=1)


# Largest magnitude of the log multipliers of TAU_REF_S into the time scales of the data-driven models:
# the shortest time scale is one step of the data, at which a profile takes its whole change in a step,
# and the longest is as far above TAU_REF_S, 2.5 [s]
LOG_TAU_MULTIPLIER_LIMIT = math.log(TAU_REF_S / UNIFORM_TIMEBASE_DT)
# A log multiplier further than this from both limits is unchanged (popsim identity_clamp)
LOG_TAU_MULTIPLIER_KNEE_WIDTH = 1.0


def zeroed_linear(linear: eqx.nn.Linear) -> eqx.nn.Linear:
    """Return the layer with a zero weight and a zero bias

    As the last layer of a data-driven transport model it changes no profile point and gives both time scales TAU_REF_S,
    so training starts from persistence.
    """
    zero_weight = jnp.zeros_like(linear.weight)
    zero_bias = jnp.zeros_like(linear.bias)
    return eqx.tree_at(lambda layer: (layer.weight, layer.bias), linear, (zero_weight, zero_bias))


class TransportPredictorDataDriven(TransportPredictor):
    """Base of the data-driven transport models, which carry the profiles as state and predict their change

    Every model reads the normalized transport features of the step and the peak-normalized profiles with their two peaks,
    no n_e_line_average or te_approx scale, and its last layer gives 2 n_rho + 2 change outputs (advanced_profiles).
    The last layer starts at zero (zeroed_linear), so an untrained model holds the measured profile.
    The profiles are DISCRETE state: the simple-Euler stepper integrates only continuous state
    and takes a discrete field as the next state directly (see popsim.simulate._single_step),
    so each call returns the profiles of the next step and the model MUST run under a SIMPLE_EULER stepper.
    """

    PARADIGM: ClassVar[str] = "dd"
    # Fields of the class that hold its trained layers, every other float leaf stays frozen
    TRAINED_FIELDS: ClassVar[tuple[str, ...]]

    # Per-device stat stage (CORAL or z-score) over the 11 transport_nn_inputs
    # Frozen like every normalizer, trainable_leaves never includes it
    normalizer: FeatureNormalizer
    rhogrid: tuple = eqx.field(static=True)

    def step_features(self, ne: Array, te: Array, inputs: Inputs) -> tuple[Array, ArrayLike]:
        """Normalized transport features of a step and the stored energy [MJ] its profiles imply, which drives every beta-derived feature"""
        rho = jnp.array(self.rhogrid)
        energy_mhd_MJ = energy_mhd_from_profiles(ne, te, rho, inputs.volume_approx)
        transport_nn_inputs = inputs.transport_nn_inputs(energy_mhd_MJ)
        features = self.normalizer(transport_nn_inputs, inputs.ds_source_idx)
        return features, energy_mhd_MJ

    def advanced_profiles(self, ne_now: Array, te_now: Array, change_outputs: Array) -> tuple[Array, Array, dict]:
        """Profiles of the next step from the change outputs of the network, and a debug dict

        change_outputs: the change of every ne point, of every te point,
            then the log multipliers of TAU_REF_S into the time scales tau_ne and tau_te.
        The next profile is the current one plus UNIFORM_TIMEBASE_DT / tau times its change, kept positive by the leaky floor.
        The change is in profile units, not relative to the current profile, so a profile that got small can still grow back.
        The time scales let the network learn a confinement-like time per channel.
        The log multipliers are bounded to -LOG_TAU_MULTIPLIER_LIMIT to LOG_TAU_MULTIPLIER_LIMIT by popsim identity_clamp,
        unchanged further than LOG_TAU_MULTIPLIER_KNEE_WIDTH from both limits.
        A step moves a profile by UNIFORM_TIMEBASE_DT / tau times its change, and the gradient of the change outputs carries the same factor,
        so at the longest time scale the profiles still move and the change outputs keep a fiftieth of their gradient at TAU_REF_S.
        A log multiplier past a knee keeps a gradient that falls as exp(-overshoot), so a time scale deep in a limit stays there.
        Only change / tau moves a profile and the change is not bounded, so the bound excludes no evolution.
        """
        n_rho = len(self.rhogrid)
        ne_change = change_outputs[:n_rho]
        te_change = change_outputs[n_rho : 2 * n_rho]
        log_tau_multipliers = identity_clamp(
            change_outputs[2 * n_rho : 2 * n_rho + 2],
            -LOG_TAU_MULTIPLIER_LIMIT,
            LOG_TAU_MULTIPLIER_LIMIT,
            LOG_TAU_MULTIPLIER_KNEE_WIDTH,
            LOG_TAU_MULTIPLIER_KNEE_WIDTH,
        )
        tau_ne_s = TAU_REF_S * jnp.exp(log_tau_multipliers[0])
        tau_te_s = TAU_REF_S * jnp.exp(log_tau_multipliers[1])
        ne_next = ne_now + UNIFORM_TIMEBASE_DT / tau_ne_s * ne_change
        te_next = te_now + UNIFORM_TIMEBASE_DT / tau_te_s * te_change
        # Floored values are carried on so the state stays physical
        ne_next, te_next, debug_info = self.positive_profiles(ne_next, te_next)
        debug_info.update(tau_ne_s=tau_ne_s, tau_te_s=tau_te_s)
        return ne_next, te_next, debug_info

    def measured_history(self, observations: dict[str, ArrayLike], num_rows: int) -> tuple[Array, Array, Array]:
        """Measured steps before a sample, most recent last, for a model whose HISTORY_VARS are MEASURED_HISTORY_VARS

        Returns the (num_rows, 2 * n_rho) raw [ne | te] profiles,
        the (num_rows, N_TRANSPORT_NN_INPUTS) normalized features of the same steps,
        from their measured inputs and the stored energy their measured profiles imply,
        and the (num_rows,) validity of each row (popsim HISTORY_VALID_VAR).
        The dataloader repeats the first step of a shot where the shot has no earlier step, and marks those rows invalid.
        """
        ne_before = last_history_rows(observations, NE_HISTORY_VAR, num_rows)
        te_before = last_history_rows(observations, TE_HISTORY_VAR, num_rows)
        profiles_before = jnp.concatenate([ne_before, te_before], axis=-1)
        valid_before = last_history_rows(observations, HISTORY_VALID_VAR, num_rows)
        input_rows = input_history_rows(observations, TRANSPORT_INPUT_VARS, num_rows)
        inputs_before = Inputs(**input_rows)
        features_before, _ = jax.vmap(self.step_features)(ne_before, te_before, inputs_before)
        return profiles_before, features_before, valid_before

    @staticmethod
    def measured_start_profiles(observations: dict[str, ArrayLike]) -> Array:
        """(2 * n_rho,) measured raw [ne | te] profiles of the first step of a sample"""
        # asarray: eager callers hand numpy-backed xr data
        ne0 = jnp.asarray(observations["n_e_1e20"].data)
        te0 = jnp.asarray(observations["t_e_keV"].data)
        return jnp.concatenate([ne0, te0])

    @abc.abstractmethod
    def last_layer(self) -> eqx.nn.Linear:
        """Layer that gives the change outputs, the only one a transfer finetune trains"""

    def trainable_leaves(self, transfer: bool, freeze_submodules: list[str]) -> list | dict:
        if transfer:
            last_layer = self.last_layer()
            return [last_layer.weight, last_layer.bias]
        trainable = {}
        for name in self.TRAINED_FIELDS:
            part = getattr(self, name)
            trainable[name] = eqx.filter(part, eqx.is_inexact_array)
        return trainable


class TransportPredictorEnv(ModuleTrainingEnv):
    """Training environment shared by every transport predictor architecture.

    The module seeds its state from the measured signals at the segment start (TransportPredictor.initial_state),
    so create_state never has to slice the time axis itself.
    """

    module: TransportPredictor
    domain_adaptation: str | None = eqx.field(static=True, kw_only=True)
    # The power balance submodules a case keeps out of the trainable selection (FREEZABLE_SUBMODULES)
    freeze_submodules: list[str] = eqx.field(static=True, default_factory=list)
    # Always the STEPPER_TYPE of the module, so no caller can pair a module with a stepper it cannot run under
    stepper: StepperType = eqx.field(static=True, init=False)

    def __post_init__(self):
        self.stepper = self.module.STEPPER_TYPE

    def create_state(self, observations: dict[str, ArrayLike], inputs: dict[str, ArrayLike]):
        return self.module.initial_state(observations)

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
        return self.module.trainable_leaves(self.domain_adaptation == "transfer", self.freeze_submodules)
