import abc
from typing import ClassVar

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from jaxtyping import Array, ArrayLike
from popsim import TimeIndepModule
from popsim.math_utils import safe_log
from popsim.ml import DataLoader

from transport_study import RADIAL_DIM
from transport_study.modules import plasma_parameters
from transport_study.modules.model_types import NN_INIT_DEFAULTS, DeclaresModelTypes
from transport_study.modules.normalization import (
    FEATURE_STAT_STAGES,
    FeatureNormalizer,
    feature_fit_arrays,
    flat_columns,
    make_feature_normalizer,
)

# Size of the dimensionless nn_inputs feature vector every profile model consumes
N_NN_INPUTS = 10

# Names of the nn_inputs slots, in order (see Inputs.nn_inputs).
# The data visualization plots these, so it shows exactly the feature space the models consume
NN_INPUT_NAMES = (
    "beta",
    "q_star",
    "epsilon",
    "f_G",
    "aB0",
    "beta_tor_norm",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
    "log_nu_star",
)

# Dataset variables Inputs.nn_inputs is derived from
NN_INPUT_SOURCE_VARS = (
    "ip_MA",
    "b0",
    "b_geo",
    "beta_tor_norm",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
)


class DerivedPlasmaParameters:
    """Dimensionless parameters shared by the profile and transport Inputs, which both carry the fields read here."""

    @property
    def epsilon(self):
        return plasma_parameters.inverse_aspect_ratio(self.minor_radius, self.geometric_axis_r)

    @property
    def q_star(self):
        return plasma_parameters.q_star(
            self.ip_MA,
            self.b_geo,
            self.geometric_axis_r,
            self.minor_radius,
            self.elongation,
            self.triangularity_upper,
            self.triangularity_lower,
        )

    @property
    def fGW(self):
        return plasma_parameters.greenwald_fraction(self.n_e_line_average_1e20, self.ip_MA, self.minor_radius)

    @property
    def aB0(self):
        return plasma_parameters.a_b0(self.minor_radius, self.b_geo)

    @property
    def volume_approx(self):
        return plasma_parameters.volume_approx(self.geometric_axis_r, self.minor_radius, self.elongation)

    def beta_tor_of(self, beta_tor_norm: ArrayLike) -> ArrayLike:
        """Toroidal beta as a fraction, from the IMAS percent beta_tor_norm with b0 at r0."""
        return plasma_parameters.beta_tor_from_beta_tor_norm(beta_tor_norm, self.ip_MA, self.minor_radius, self.b0)

    def te_approx_of(self, beta_tor: ArrayLike) -> ArrayLike:
        """Single-fluid temperature estimate <p> / n_e [keV] of a toroidal beta."""
        return plasma_parameters.te_approx_keV(beta_tor, self.b0, self.n_e_line_average_1e20)

    def nu_star_of(self, te_approx_keV: ArrayLike) -> ArrayLike:
        """Collisionality at a single-fluid temperature estimate <p> / n_e [keV], twice the temperature at T_e = T_i

        The safety factor is q_star of the LCFS shape, where Verdoolaege et al. 2021 take q_cyl.
        """
        temperature_keV = te_approx_keV / 2.0
        return plasma_parameters.nu_star(temperature_keV, self.n_e_line_average_1e20, self.q_star, self.geometric_axis_r, self.minor_radius)


@chex.dataclass
class Inputs(DerivedPlasmaParameters):
    ip_MA: float  # Plasma current [MA]
    b0: float  # Vacuum toroidal field at r0, the one IMAS normalizes beta_tor_norm with [T]
    b_geo: float  # Vacuum toroidal field at the geometric axis [T]
    beta_tor_norm: float  # Normalized beta [-]
    n_e_line_average_1e20: float  # line-averaged electron density [10^20 m^-3]
    geometric_axis_r: float  # Geometric major radius [m]
    minor_radius: float  # Minor radius [m]
    elongation: float  # Elongation [-]
    triangularity_upper: float  # Upper triangularity [-]
    triangularity_lower: float  # Bottom triangularity [-]
    ds_source_idx: float  # Device index selecting per-device normalization statistics

    # Other
    rho: Array  # rho_tor_norm values to evaluate the profiles at

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, rho: Array) -> "Inputs":
        return cls(
            ip_MA=ds["ip_MA"].data,
            b0=ds["b0"].data,
            b_geo=ds["b_geo"].data,
            beta_tor_norm=ds["beta_tor_norm"].data,
            n_e_line_average_1e20=ds["n_e_line_average_1e20"].data,
            geometric_axis_r=ds["geometric_axis_r"].data,
            minor_radius=ds["minor_radius"].data,
            elongation=ds["elongation"].data,
            triangularity_upper=ds["triangularity_upper"].data,
            triangularity_lower=ds["triangularity_lower"].data,
            ds_source_idx=ds["ds_source_idx"].data,
            rho=rho,
        )

    @property
    def beta(self):
        """Toroidal beta as a fraction of the measured beta_tor_norm."""
        return self.beta_tor_of(self.beta_tor_norm)

    @property
    def te_approx(self):
        """Single-fluid temperature estimate <p> / n_e [keV]."""
        return self.te_approx_of(self.beta)

    @property
    def w_approx(self):
        """Stored energy [MJ] of beta_tor_norm through the store's own inverse, with volume_approx as the volume.

        The store's betan used the reconstruction volume,
        so this carries the volume_approx / reconstruction volume ratio.
        """
        return plasma_parameters.energy_mhd_MJ_from_beta_tor_norm(
            self.beta_tor_norm,
            self.volume_approx,
            self.minor_radius,
            self.b0,
            self.ip_MA,
        )

    @property
    def nu_star(self):
        return self.nu_star_of(self.te_approx)

    @property
    def nn_inputs(self):
        # N_NN_INPUTS dimensionless parameters derived from original inputs
        inp_array = jnp.array(
            [
                self.beta,
                self.q_star,
                self.epsilon,
                self.fGW,
                self.aB0,
                self.beta_tor_norm,
                self.elongation,
                self.triangularity_upper,
                self.triangularity_lower,
                safe_log(self.nu_star),
            ]
        )
        return inp_array


# Inputs fields nn_input_matrix reads from a dataset
_NN_INPUT_MATRIX_VARS = (
    "ip_MA",
    "b0",
    "b_geo",
    "beta_tor_norm",
    "n_e_line_average_1e20",
    "geometric_axis_r",
    "minor_radius",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
)


def nn_input_matrix(ds: xr.Dataset) -> np.ndarray:
    """(N, N_NN_INPUTS) matrix of the dimensionless nn_inputs over a flattened dataset (see flat_columns).

    Shared by the normalizer fit and the data visualization,
    so both see exactly the feature space the modules consume.
    """
    columns = flat_columns(ds, _NN_INPUT_MATRIX_VARS)
    input_columns = dict(zip(_NN_INPUT_MATRIX_VARS, columns.T, strict=True))
    # ds_source_idx and rho are unused by nn_inputs
    inputs = Inputs(**input_columns, ds_source_idx=np.zeros(len(columns)), rho=jnp.zeros(1))
    return np.asarray(inputs.nn_inputs).T


def make_nn_input_normalizer(method: str, fit_ds: xr.Dataset | None, n_devices: int, target_idx: int) -> FeatureNormalizer:
    """Build the per-device stat stage over the 10 dimensionless nn_inputs.

    method is one of FEATURE_NORMALIZATIONS, mapped to its stat stage.
    Thin wrapper around normalization.make_feature_normalizer
    (which holds the stage dispatch shared with the transport predictor),
    so fit_ds None yields identity statistics with the correct pytree structure
    for callers about to overwrite the buffers from a checkpoint.
    """
    fit_data = None if fit_ds is None else feature_fit_arrays(fit_ds, nn_input_matrix(fit_ds))
    return make_feature_normalizer(FEATURE_STAT_STAGES[method], fit_data, n_devices, N_NN_INPUTS, target_idx)


@chex.dataclass
class Outputs:
    ne: xr.DataArray  # Electron density profile [10^20 m^-3]
    te: xr.DataArray  # Electron temperature profile [keV]
    debug_info: dict | None = None


def static_rhogrid(rhogrid: ArrayLike) -> tuple:
    """The rho grid as a tuple of floats, since arrays in static fields break pytree metadata equality."""
    return tuple(np.asarray(rhogrid).tolist())


def profile_outputs(rhogrid: tuple, ne: Array, te: Array, debug_info: dict | None = None) -> Outputs:
    """Outputs holding the ne and te profiles labeled with the rho grid."""
    rho_coords = {RADIAL_DIM: list(rhogrid)}
    ne_da = xr.DataArray(data=ne, dims=(RADIAL_DIM,), coords=rho_coords)
    te_da = xr.DataArray(data=te, dims=(RADIAL_DIM,), coords=rho_coords)
    return Outputs(ne=ne_da, te=te_da, debug_info=debug_info)


def scaled_profile_points(output_vector: Array, n_rho: int) -> tuple[Array, Array]:
    """ne and te from an output vector of ne points, te points, then the te and ne scale corrections.

    The one decode of the profile models that predict points directly (dd-mlp, dd-randomfeature, sciml-shape-*).
    """
    ne_points = output_vector[:n_rho]
    te_points = output_vector[n_rho : 2 * n_rho]
    te_correction = jnp.abs(output_vector[-2])
    ne_correction = jnp.abs(output_vector[-1])
    ne = ne_points * ne_correction
    te = te_points * te_correction
    return ne, te


class ProfilePredictor(TimeIndepModule, DeclaresModelTypes):
    """Base of the time-independent profile models

    A subclass declares its model types (DeclaresModelTypes) and what the study and the TRB must prepare for it in the ClassVars below,
    and implements init, networks, and __call__.
    """

    # Holds shape bases fitted on the shape variables of the training data, which a freeze_shapes case keeps out of the trainable selection
    HAS_SHAPES: ClassVar[bool] = False
    # Builds a geometry per sample, so the geometry_builder case axis applies
    BUILDS_GEOMETRY: ClassVar[bool] = False

    rhogrid: tuple = eqx.field(static=True)  # The rho grid on which the profiles are evaluated
    # Per-device stat stage over the 10 dimensionless nn_inputs
    # Identity CORAL buffers when data_normalization is 'physics', fitted CORAL for 'physics-coral', fitted z-score for 'physics-zscore'
    # Frozen like every normalizer, trainable_leaves never includes it
    normalizer: FeatureNormalizer

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        """Model init config entries of model_type that no case axis sets, before any tuned config"""
        return dict(NN_INIT_DEFAULTS)

    @classmethod
    @abc.abstractmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: FeatureNormalizer, fit_dl: DataLoader | None
    ) -> "ProfilePredictor":
        """Build the model of model_type from its model init config

        fit_dl: training dataloader for the parts of the init fitted on data,
        None for a skeleton whose leaves a restore overwrites
        """

    @abc.abstractmethod
    def networks(self) -> tuple:
        """Networks of the model, a transfer finetune trains the last layer of each"""

    def leaves_of(self, parts: list) -> list:
        """Leaves of the model that belong to parts of it, in the leaf order of the model"""
        part_leaves = jax.tree.leaves(parts)
        ids_of_part_leaves = {id(leaf) for leaf in part_leaves}
        model_leaves = jax.tree.leaves(self)
        return [leaf for leaf in model_leaves if id(leaf) in ids_of_part_leaves]

    def trainable_leaves(self, transfer: bool, model_init_config: dict) -> list:
        """Trainable leaves for the optimizer partition: every network, or the last layer of each in a transfer finetune

        Never the normalizer statistics, which a transfer finetune keeps as restored from the pretrain checkpoint.
        model_init_config: holds the case axes a subclass with more trainable parts reads
        """
        networks = self.networks()
        if transfer:
            last_layers = [network.layers[-1] for network in networks]
            return self.leaves_of(last_layers)
        return self.leaves_of(list(networks))

    def assemble_profile_outputs(self, output_vector: Array, debug_info: dict | None = None) -> Outputs:
        """Outputs from an output vector laid out as scaled_profile_points reads it."""
        ne, te = scaled_profile_points(output_vector, len(self.rhogrid))
        return profile_outputs(self.rhogrid, ne, te, debug_info)
