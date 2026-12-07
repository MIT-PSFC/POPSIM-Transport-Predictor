from typing import ClassVar

import chex
import equinox as eqx
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from popsim import TimeDepModule, no_save_field
from popsim.math_utils import safe_log
from popsim.ml.envs import ModuleTrainingEnv
from popsim.simulate import StepperType
from scipy.constants import eV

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
)
from transport_study.modules.torax_common import TAU_REF_S, TORAX_MODEL_TYPES

# Submodule pseudo-model-types of the sciml prereq cases:
# sciml -> power_balance + profile, power_balance -> p_oh + p_rad
SUBMODULE_MODEL_TYPES = ("power_balance", "profile", "p_oh", "p_rad")
# Model types the multiobjective case axis applies to, each also outputs the stored energy and the ohmic power:
# the transformer from two more head outputs, TORAX from its own post-processing of the state
MULTIOBJECTIVE_MODEL_TYPES = ("transformer", *TORAX_MODEL_TYPES)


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
        # The model files import this module, so the env imports them where it branches on the model
        from transport_study.modules.transport_predictor.dd_transformer import (
            NE_HISTORY_VAR,
            TE_HISTORY_VAR,
            TransportPredictorTransformer,
        )
        from transport_study.modules.transport_predictor.sciml_taue_shape import (
            TransportPredictorSciMLTaueShape,
        )
        from transport_study.modules.transport_predictor.sciml_torax import (
            TransportPredictorSciMLTorax,
        )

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

        if isinstance(self.module, TransportPredictorSciMLTaueShape):
            return PowerBalance.State(energy_mhd_MJ=observations["energy_mhd_MJ"].data)

        if isinstance(self.module, TransportPredictorSciMLTorax):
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
        from transport_study.modules.transport_predictor.dd_transformer import (
            TransportPredictorTransformer,
        )
        from transport_study.modules.transport_predictor.sciml_taue_shape import (
            TransportPredictorSciMLTaueShape,
        )
        from transport_study.modules.transport_predictor.sciml_torax import (
            TransportPredictorSciMLTorax,
        )

        if self.domain_adaptation == "transfer":
            last_layer_leaves = []
            if isinstance(self.module, TransportPredictorTransformer):
                last_layer_leaves += [
                    self.module.head.layers[-1].weight,
                    self.module.head.layers[-1].bias,
                ]
            if isinstance(self.module, TransportPredictorSciMLTorax):
                for nn in (self.module.nn_transport, self.module.nn_sources, self.module.nn_edge):
                    last_layer_leaves += [nn.layers[-1].weight, nn.layers[-1].bias]
            if isinstance(self.module, TransportPredictorSciMLTaueShape):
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
        elif isinstance(self.module, TransportPredictorSciMLTorax):
            for name in ("nn_transport", "nn_sources", "nn_edge"):
                trainable_leaves[name] = eqx.filter(getattr(self.module, name), eqx.is_inexact_array)
        elif isinstance(self.module, TransportPredictorSciMLTaueShape):
            pb_env = PowerBalanceEnv(
                module=self.module.power_balance,
                domain_adaptation=self.domain_adaptation,
                freeze_submodules=self.freeze_submodules,
            )
            trainable_leaves["power_balance"] = pb_env.get_trainable()
            trainable_leaves["profile_predictor"] = eqx.filter(self.module.profile_predictor.nn, eqx.is_inexact_array)

        return trainable_leaves
