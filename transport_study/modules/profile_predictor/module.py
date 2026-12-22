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
from popsim.ml import DataLoader

from transport_study import RADIAL_DIM
from transport_study.modules import plasma_parameters
from transport_study.modules.model_types import NN_INIT_DEFAULTS, DeclaresModelTypes
from transport_study.modules.normalization import (
    MEASURED_INPUT_VARS,
    InputNormalizer,
)

# Dataset variables a profile model takes as inputs
PROFILE_INPUT_VARS = (*MEASURED_INPUT_VARS["profile"], "energy_mhd_MJ")


class DerivedPlasmaParameters:
    """Parameters shared by the profile and transport Inputs, which both carry the fields read here

    Those that follow the stored energy take it as an argument:
    the profile predictor reads the measured one, and a transport model the one its state implies.
    """

    @property
    def epsilon(self):
        return plasma_parameters.inverse_aspect_ratio(self.minor_radius, self.geometric_axis_r)

    @property
    def q_star(self):
        return plasma_parameters.q_star(self.ip_MA, self.b_geo, self.geometric_axis_r, self.minor_radius, self.elongation_volumetric)

    @property
    def fGW(self):
        return plasma_parameters.greenwald_fraction(self.n_e_line_average_1e20, self.ip_MA, self.minor_radius)

    @property
    def volume_m3(self):
        """Plasma volume [m^3] of the reconstruction, which defines the volumetric elongation"""
        return plasma_parameters.volume_elliptic_torus(self.geometric_axis_r, self.minor_radius, self.elongation_volumetric)

    def te_approx_from_energy_mhd(self, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """Single-fluid temperature estimate <p> / n_e [keV] of a stored energy, twice the temperature at T_e = T_i"""
        temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, self.n_e_line_average_1e20, self.volume_m3)
        return 2.0 * temperature_keV


@chex.dataclass
class Inputs(DerivedPlasmaParameters):
    ip_MA: float  # Plasma current [MA]
    b_geo: float  # Vacuum toroidal field at the geometric axis [T]
    energy_mhd_MJ: float  # Stored energy of the equilibrium reconstruction, fast ions included [MJ]
    n_e_line_average_1e20: float  # line-averaged electron density [10^20 m^-3]
    geometric_axis_r: float  # Geometric major radius [m]
    minor_radius: float  # Minor radius [m]
    elongation_volumetric: float  # Elongation of the plasma volume, V / (2 pi^2 R a^2) [-]
    triangularity_upper: float  # Upper triangularity [-]
    triangularity_lower: float  # Bottom triangularity [-]
    ds_source_idx: float  # Device index selecting per-device normalization statistics

    # Other
    rho: Array  # rho_tor_norm values to evaluate the profiles at

    @classmethod
    def from_dataset(cls, ds: xr.Dataset, rho: Array) -> "Inputs":
        return cls(
            ip_MA=ds["ip_MA"].data,
            b_geo=ds["b_geo"].data,
            energy_mhd_MJ=ds["energy_mhd_MJ"].data,
            n_e_line_average_1e20=ds["n_e_line_average_1e20"].data,
            geometric_axis_r=ds["geometric_axis_r"].data,
            minor_radius=ds["minor_radius"].data,
            elongation_volumetric=ds["elongation_volumetric"].data,
            triangularity_upper=ds["triangularity_upper"].data,
            triangularity_lower=ds["triangularity_lower"].data,
            ds_source_idx=ds["ds_source_idx"].data,
            rho=rho,
        )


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
    # Network inputs at the measured stored energy, its statistics are frozen and only its device embedding trains
    normalizer: InputNormalizer

    @classmethod
    def model_init_defaults(cls, model_type: str) -> dict:
        """Model init config entries of model_type that no case axis sets, before any tuned config"""
        return dict(NN_INIT_DEFAULTS)

    @classmethod
    @abc.abstractmethod
    def init(
        cls, model_type: str, model_init_config: dict, rhogrid: ArrayLike, normalizer: InputNormalizer, fit_dl: DataLoader | None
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
        """Trainable leaves for the optimizer partition

        Every network and the device embedding, or the last layer of each network alone in a transfer finetune.
        Never the normalizer statistics, which a transfer finetune keeps as restored from the pretrain checkpoint.
        model_init_config: holds the case axes a subclass with more trainable parts reads
        """
        networks = self.networks()
        if transfer:
            last_layers = [network.layers[-1] for network in networks]
            return self.leaves_of(last_layers)
        embedding_leaves = self.normalizer.trainable_leaves()
        return self.leaves_of([*networks, embedding_leaves])

    def assemble_profile_outputs(self, output_vector: Array, debug_info: dict | None = None) -> Outputs:
        """Outputs from an output vector laid out as scaled_profile_points reads it."""
        ne, te = scaled_profile_points(output_vector, len(self.rhogrid))
        return profile_outputs(self.rhogrid, ne, te, debug_info)
