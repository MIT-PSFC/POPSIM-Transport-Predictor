"""Input normalization implemented as POPSIM modules

The power balance family reads its network inputs through an InputNormalizer:
the slots of a feature set (FEATURE_SETS, feature_values, logged_feature_vector),
computed in-graph from the 7 measured inputs (NORM_INPUT_VARS) and the stored energy,
then a per-device stat stage over that vector (STAT_STAGES).
The feature sets are the engineering inputs, their dimensionless combinations, and three sets between the two,
each with an optional wall flag.
Under every set but the engineering ones a network predicts in units of the Bohm time (energy_rate_MW).

The profile and transport predictors build their dimensionless feature vector themselves
and hold the stat stage alone (make_feature_normalizer, FEATURE_STAT_STAGES).

Stat stages:
- none: the features unchanged
- zscore-local: per-device zero mean and unit variance
- zscore-global: global zero mean and unit variance
- coral: per-device covariance alignment to the target device covariance (https://arxiv.org/abs/1612.01939)

The statistics are fitted from TRAINING data only, at model_init time, and stored as frozen buffers on the module.
The arrays live in the pytree, so they checkpoint and restore with the model,
which is what carries source-fitted statistics through transfer learning,
but the trainable selectors never include them, so the optimizer never updates them.

organize_data.normalize_domain (data visualization) calls the fit and apply helpers of this file,
so the visualized feature spaces are the ones the models consume.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import chex
import equinox as eqx
import jax.numpy as jnp
import numpy as np
import xarray as xr
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Iterable

    from jaxtyping import ArrayLike
from popsim.module_base import TimeIndepModule

from transport_study.modules import plasma_parameters

# The measured inputs of every power balance model
NORM_INPUT_VARS = (
    "ip_MA",
    "b_geo",
    "geometric_axis_r",
    "minor_radius",
    "elongation_volumetric",
    "n_e_line_average_1e20",
    "power_additional_MW",
)
# Floor of the stored energy [MJ] a feature or a physics term is computed at, the temperature slots divide by it
MIN_WTOT_MJ = 0.001

# A feature whose within-device spread is below this fraction of the target spread
# is treated as constant for that device.
# Whitening it would amplify measurement noise by more than 1/frac, so it keeps the identity slot.
# TODO(ZanderKeith): This treatment sometimes fails for W on TCV, for some reason. MUST revisit handling!
CORAL_DEGENERATE_STD_FRAC = 0.05
# Eigenvalue floor for the device and target covariances in target-std units.
# On the device side it guards non-axis-aligned degeneracy (collinear features) the same way,
# capping the whitening gain of any direction at 1/CORAL_DEGENERATE_STD_FRAC.
# On the target side it keeps the re-coloring full rank,
# so a target whose few shots leave features collinear does not project every device onto a subspace.
CORAL_EIGVAL_FLOOR = CORAL_DEGENERATE_STD_FRAC**2
# A source device needs at least this many distinct shots for a meaningful covariance,
# below it the device keeps the identity transform.
# The samples of one shot are strongly correlated, so the gate counts shots, not samples.
# The target is exempt: its few-shot statistics are poor but still the alignment reference.
MIN_CORAL_SHOTS = 8

# Per-device stages applied to a feature vector, see make_feature_normalizer
STAT_STAGES = ("none", "zscore-local", "zscore-global", "coral")
# Stat stages whose per-device statistics are fitted from data.
# Their transfer cases pretrain through a dedicated transfer_pretrain prereq case,
# whose statistics are fitted on the historic and target data together
# and inherited through the checkpoint restore (see Study.Case.transfer_pretrain_case)
FITTED_STAT_STAGES = ("zscore-local", "zscore-global", "coral")
# Stat stage of each method of the profile and transport studies,
# whose models normalize their dimensionless feature vector themselves and hold the stat stage alone
FEATURE_STAT_STAGES = {"physics": "none", "physics-coral": "coral", "physics-zscore": "zscore-local"}
FEATURE_NORMALIZATIONS = tuple(FEATURE_STAT_STAGES)


# Slots of the engineering feature set: the measured inputs, a power, and the stored energy
ENGINEERING_SLOTS = (
    "ip_MA",
    "b_geo",
    "geometric_axis_r",
    "minor_radius",
    "elongation_volumetric",
    "n_e_line_average_1e20",
    "power_MW",
    "energy_mhd_MJ",
)
# The dimensionless parameters of Verdoolaege et al. 2021 eqs. 1a to 1d, with two changes.
# The safety factor is q_star without triangularity, which holds the aspect ratio term q_cyl lacks,
# at the volumetric elongation in place of the areal one of its formula.
# The power is in stored energies per Bohm time
DIMENSIONLESS_SLOTS = (
    "q_star",
    "epsilon",
    "elongation_volumetric",
    "rho_star_percent",
    "nu_star",
    "beta_t_percent",
    "bohm_heating_rate",
)
# The one remaining direction the 7 dimensionless slots leave out of the 8 engineering ones, in three forms
NORMALIZED_SLOTS = {
    "normalized-fgw": "greenwald_fraction",
    "normalized-debye": "debye_length_over_minor_radius",
    "normalized-atomic": "temperature_over_rydberg",
}
WALL_FLAG_SLOT = "wall_flag"
METAL_SUFFIX = "-metal"
_PLAIN_FEATURE_SET_SLOTS = {
    "engineering": ENGINEERING_SLOTS,
    **{feature_set: (*DIMENSIONLESS_SLOTS, eighth_slot) for feature_set, eighth_slot in NORMALIZED_SLOTS.items()},
    "dimensionless": DIMENSIONLESS_SLOTS,
}
# Slots of every feature set in order, a -metal set holds the wall flag last
FEATURE_SET_SLOTS = {
    **_PLAIN_FEATURE_SET_SLOTS,
    **{feature_set + METAL_SUFFIX: (*slots, WALL_FLAG_SLOT) for feature_set, slots in _PLAIN_FEATURE_SET_SLOTS.items()},
}
FEATURE_SETS = tuple(FEATURE_SET_SLOTS)
# Longest feature vector, the narrowest hidden layer a sized network of the family takes
MAX_FEATURE_COUNT = max(len(slots) for slots in FEATURE_SET_SLOTS.values())
# Sets whose networks predict in units of the Bohm time, every set but the two engineering ones
BOHM_FEATURE_SETS = tuple(feature_set for feature_set in FEATURE_SETS if not feature_set.startswith("engineering"))
# Slots a network reads through a logarithm.
# The stored energy [MJ], lambda_D / a, and T / E_R have a device whose median is below 0.03 or above 30,
# and the collisionality spans more than two decades over the devices
LOGGED_SLOTS = ("energy_mhd_MJ", "nu_star", "debye_length_over_minor_radius", "temperature_over_rydberg")
# Devices with a metal wall, wall flag 1.
# Every other device has a carbon wall, wall flag 0
METAL_WALL_DEVICES = ("cmod",)
DEUTERIUM_MASS_NUMBER = 2.0


def stored_energy_bohm_time_s(
    energy_mhd_MJ: ArrayLike,
    n_e_line_average_1e20: ArrayLike,
    b_geo: ArrayLike,
    geometric_axis_r: ArrayLike,
    minor_radius: ArrayLike,
    elongation_volumetric: ArrayLike,
) -> ArrayLike:
    """Bohm time tau_B [s] at the temperature T = W / (3 n V) of a stored energy, the time unit of the BOHM_FEATURE_SETS"""
    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, n_e_line_average_1e20, volume_m3)
    return plasma_parameters.bohm_time_s(temperature_keV, b_geo, minor_radius)


def feature_values(
    feature_set: str,
    ip_MA: ArrayLike,
    b_geo: ArrayLike,
    geometric_axis_r: ArrayLike,
    minor_radius: ArrayLike,
    elongation_volumetric: ArrayLike,
    n_e_line_average_1e20: ArrayLike,
    power_MW: ArrayLike,
    energy_mhd_MJ: ArrayLike,
    wall_flag: ArrayLike,
) -> dict[str, ArrayLike]:
    """Return the slots of a feature set by name, in the order of FEATURE_SET_SLOTS, none logged

    power_MW is the power of the power slot: P_aux for a network, the heating power for a scaling law.
    energy_mhd_MJ is W_MHD, fast ions included,
    so the temperature T = W / (3 n V) and every slot built on it are not the thermal ones of the ITPA databases.
    energy_mhd_MJ has to be positive: the temperature slots divide by it.
    wall_flag is read by the -metal sets alone.
    """
    slots = FEATURE_SET_SLOTS[feature_set]
    if feature_set not in BOHM_FEATURE_SETS:
        engineering_values = {
            "ip_MA": ip_MA,
            "b_geo": b_geo,
            "geometric_axis_r": geometric_axis_r,
            "minor_radius": minor_radius,
            "elongation_volumetric": elongation_volumetric,
            "n_e_line_average_1e20": n_e_line_average_1e20,
            "power_MW": power_MW,
            "energy_mhd_MJ": energy_mhd_MJ,
            WALL_FLAG_SLOT: wall_flag,
        }
        return {slot: engineering_values[slot] for slot in slots}
    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, n_e_line_average_1e20, volume_m3)
    no_triangularity = jnp.zeros_like(elongation_volumetric)
    # q_star is written for the areal elongation, the volumetric one stands in for it
    q_star = plasma_parameters.q_star(
        ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_volumetric, no_triangularity, no_triangularity
    )
    epsilon = plasma_parameters.inverse_aspect_ratio(minor_radius, geometric_axis_r)
    rho_star_percent = plasma_parameters.rho_star_percent(temperature_keV, b_geo, minor_radius, DEUTERIUM_MASS_NUMBER)
    nu_star = plasma_parameters.nu_star(temperature_keV, n_e_line_average_1e20, q_star, geometric_axis_r, minor_radius)
    beta_t_percent = plasma_parameters.beta_toroidal_percent(energy_mhd_MJ, volume_m3, b_geo)
    bohm_time_s = stored_energy_bohm_time_s(
        energy_mhd_MJ, n_e_line_average_1e20, b_geo, geometric_axis_r, minor_radius, elongation_volumetric
    )
    # tau_B P / W, which is P_hat / beta_t^2 of plasma_parameters.normalized_power
    bohm_heating_rate = bohm_time_s * power_MW / energy_mhd_MJ
    greenwald_fraction = plasma_parameters.greenwald_fraction(n_e_line_average_1e20, ip_MA, minor_radius)
    debye_length_over_minor_radius = plasma_parameters.debye_length_over_minor_radius(temperature_keV, n_e_line_average_1e20, minor_radius)
    temperature_over_rydberg = plasma_parameters.temperature_over_rydberg(temperature_keV)
    bohm_values = {
        "q_star": q_star,
        "epsilon": epsilon,
        "elongation_volumetric": elongation_volumetric,
        "rho_star_percent": rho_star_percent,
        "nu_star": nu_star,
        "beta_t_percent": beta_t_percent,
        "bohm_heating_rate": bohm_heating_rate,
        "greenwald_fraction": greenwald_fraction,
        "debye_length_over_minor_radius": debye_length_over_minor_radius,
        "temperature_over_rydberg": temperature_over_rydberg,
        WALL_FLAG_SLOT: wall_flag,
    }
    return {slot: bohm_values[slot] for slot in slots}


def logged_feature_vector(slot_values: dict[str, ArrayLike]) -> jnp.ndarray:
    """Stack the slots of feature_values on a last axis into the vector a network reads, the LOGGED_SLOTS through a logarithm

    The slots are broadcast against each other, so a scalar wall flag goes with batched inputs.
    A logged slot that is not positive gives a NaN or an infinity, never a finite stand-in.
    """
    features = [jnp.log(value) if slot in LOGGED_SLOTS else value for slot, value in slot_values.items()]
    features_broadcast = jnp.broadcast_arrays(*features)
    return jnp.stack(features_broadcast, axis=-1)


def energy_rate_MW(bohm_rate: ArrayLike, energy_mhd_MJ: ArrayLike, bohm_time_s: ArrayLike) -> ArrayLike:
    """dW/dt [MW] of a network output under a Bohm feature set, tau_B dln(W)/dt

    With Theta = tau_E / tau_B the energy balance dW/dt = P - W / tau_E reads tau_B dln(W)/dt = tau_B P / W - 1 / Theta in these units:
    the bohm_heating_rate slot less 1 / Theta.
    At a fixed density, field, and shape tau_B dln(W)/dt is tau_B dln(beta_t)/dt.
    """
    return energy_mhd_MJ / bohm_time_s * bohm_rate


def fit_z_score_stats(features: np.ndarray, source_idx: np.ndarray, n_devices: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Per-device mean/std from an (N, F) feature matrix.

    Per-feature statistics ignore the entries that are not finite independently
    (z-scoring is elementwise, so incomplete rows still contribute their valid entries).
    Devices absent from the data keep the identity row (mean 0, std 1), as do
    features with zero or undefined spread.
    """
    n_features = features.shape[1]
    means = np.zeros((n_devices, n_features))
    stds = np.ones((n_devices, n_features))
    mask_finite = np.isfinite(features)
    features_finite = np.where(mask_finite, features, np.nan)
    for device_val in np.unique(source_idx):
        device = int(device_val)
        rows = features_finite[source_idx == device]
        with np.errstate(all="ignore"):
            mean = np.nanmean(rows, axis=0)
            std = np.nanstd(rows, axis=0)
        means[device] = np.where(np.isfinite(mean), mean, 0.0)
        stds[device] = np.where(np.isfinite(std) & (std != 0), std, 1.0)
    return jnp.asarray(means), jnp.asarray(stds)


def apply_z_score(vec: jnp.ndarray, ds_source_idx: ArrayLike, means: jnp.ndarray, stds: jnp.ndarray) -> jnp.ndarray:
    """Apply the device's z-score to a feature vector (batched inputs broadcast)."""
    idx = jnp.asarray(ds_source_idx).astype(jnp.int32)
    mean = jnp.take(means, idx, axis=0)
    std = jnp.take(stds, idx, axis=0)
    return (vec - mean) / std


def identity_coral_stats(n_devices: int, n_features: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Identity CORAL statistics: zero means, identity transforms."""
    return (
        jnp.zeros((n_devices, n_features)),
        jnp.tile(jnp.eye(n_features), (n_devices, 1, 1)),
    )


def _sym_matrix_power(mat: np.ndarray, power: float, eigval_floor: float) -> np.ndarray:
    """Symmetric matrix power via eigh with an eigenvalue floor.

    The floor bounds the gain of negative powers on near-singular matrices
    and keeps positive powers full rank.
    """
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, eigval_floor)
    return (eigvecs * eigvals**power) @ eigvecs.T


def fit_coral_stats(
    features: np.ndarray, source_idx: np.ndarray, n_devices: int, shot_idx: np.ndarray, target_idx: int
) -> tuple[jnp.ndarray, jnp.ndarray] | None:
    """Per-device CORAL statistics from an (N, F) feature matrix, aligned to the target device.

    For device d the transform is: center with the device mean, whiten with C_d^{-1/2},
    re-color with C_t^{1/2} (C_t the target device covariance), then re-add the device mean.
    CORAL aligns second moments only, so every device keeps its own mean.
    Only rows finite in all F features contribute (covariances need complete rows).

    The target keeps the identity transform, it is the reference.
    Any number of complete target rows is accepted.
    Other devices need MIN_CORAL_SHOTS distinct shots, below that they keep the identity transform.
    Returns None when the target has no complete rows or no spread in any feature,
    every device then keeps the identity transform.

    Guards, all in target-std units:
    - a feature without target spread has no covariance to align to, it keeps the identity slot on every device
    - a feature whose within-device std is below CORAL_DEGENERATE_STD_FRAC of the target std
      keeps the identity slot on that device (whitening it would amplify noise by more than 1/frac)
    - CORAL_EIGVAL_FLOOR bounds the whitening gain of any remaining near-degenerate direction,
      and keeps the re-coloring by a rank-deficient target covariance full rank
    """
    n_features = features.shape[1]
    mask_finite = np.isfinite(features)
    valid = np.all(mask_finite, axis=1)
    target_rows = features[valid & (source_idx == target_idx)]
    target_std = np.std(target_rows, axis=0) if len(target_rows) else np.zeros(n_features)
    mask_target_spread = target_std > 0
    if not mask_target_spread.any():
        logger.warning(f"CORAL fit has no target device spread ({len(target_rows)} complete target rows), using identity transforms")
        return None
    scale = np.where(mask_target_spread, target_std, 1.0)
    cov_target = np.atleast_2d(np.cov(target_rows / scale, rowvar=False))

    means = np.zeros((n_devices, n_features))
    transforms = np.tile(np.eye(n_features), (n_devices, 1, 1))
    for device_val in np.unique(source_idx[valid]):
        device = int(device_val)
        if device == target_idx:
            continue
        mask_device_rows = valid & (source_idx == device)
        rows = features[mask_device_rows]
        n_device_shots = len(np.unique(shot_idx[mask_device_rows]))
        if n_device_shots < MIN_CORAL_SHOTS:
            logger.warning(f"CORAL fit for device {device} got only {n_device_shots} complete shots, keeping identity")
            continue
        means[device] = np.mean(rows, axis=0)
        live = mask_target_spread & (np.std(rows, axis=0) > CORAL_DEGENERATE_STD_FRAC * target_std)
        if not live.any():
            logger.warning(f"CORAL fit for device {device} found no non-degenerate features, keeping identity")
            continue
        cov_device = np.atleast_2d(np.cov(rows[:, live] / scale[live], rowvar=False))
        cd_neg_half = _sym_matrix_power(cov_device, -0.5, eigval_floor=CORAL_EIGVAL_FLOOR)
        ct_pos_half = _sym_matrix_power(np.atleast_2d(cov_target[np.ix_(live, live)]), 0.5, eigval_floor=CORAL_EIGVAL_FLOOR)
        # Compose back to raw units: the transform rows and columns carry the per-feature scale,
        # so apply_coral stays a single (vec - mean) @ T + mean.
        # The identity slots keep the initial identity rows and columns
        block = (cd_neg_half @ ct_pos_half) * scale[live][None, :] / scale[live][:, None]
        transforms[device][np.ix_(live, live)] = block
    return jnp.asarray(means), jnp.asarray(transforms)


def apply_coral(vec: jnp.ndarray, ds_source_idx: ArrayLike, means: jnp.ndarray, transforms: jnp.ndarray) -> jnp.ndarray:
    """Apply the device's CORAL transform to a feature vector."""
    idx = jnp.asarray(ds_source_idx).astype(jnp.int32)
    mean = jnp.take(means, idx, axis=0)
    transform = jnp.take(transforms, idx, axis=0)
    return (vec - mean) @ transform + mean


class CoralFeatureNormalizer(TimeIndepModule):
    """Per-device CORAL stage over a feature vector, also the identity stage of the stat stage none

    The statistics are frozen buffers: they checkpoint with the model and are never in a trainable selection.
    transforms has shape (n_devices, F, F) and means (n_devices, F), rows in the order of the global config.ds_source_to_idx.
    Sizing by the global device registry keeps the pytree the same whatever devices a case trains on,
    so checkpoints restore between cases.
    An unfitted device keeps the identity transform, see fit_coral_stats for the math.
    """

    means: jnp.ndarray
    transforms: jnp.ndarray

    def __call__(self, vec: jnp.ndarray, ds_source_idx: ArrayLike) -> jnp.ndarray:
        return apply_coral(vec, ds_source_idx, self.means, self.transforms)

    @classmethod
    def identity(cls, n_devices: int, n_features: int) -> CoralFeatureNormalizer:
        means, transforms = identity_coral_stats(n_devices, n_features)
        return cls(means=means, transforms=transforms)

    @classmethod
    def fit_from_features(
        cls, features: np.ndarray, source_idx: np.ndarray, n_devices: int, shot_idx: np.ndarray, target_idx: int
    ) -> CoralFeatureNormalizer:
        stats = fit_coral_stats(features, source_idx, n_devices, shot_idx, target_idx)
        if stats is None:
            return cls.identity(n_devices, features.shape[1])
        means, transforms = stats
        return cls(means=means, transforms=transforms)


class ZScoreFeatureNormalizer(TimeIndepModule):
    """Per-device z-score stage over a feature vector

    Per-feature mean and std only, no covariance alignment,
    and the features come out centered (a z-score does not add the device mean back the way CORAL does).
    means and stds have shape (n_devices, F), rows in the order of the global config.ds_source_to_idx.
    A device absent from the fit data keeps the identity row (mean 0, std 1), so its features pass through unchanged.
    The same frozen buffers as CoralFeatureNormalizer.
    """

    means: jnp.ndarray
    stds: jnp.ndarray

    def __call__(self, vec: jnp.ndarray, ds_source_idx: ArrayLike) -> jnp.ndarray:
        return apply_z_score(vec, ds_source_idx, self.means, self.stds)

    @classmethod
    def identity(cls, n_devices: int, n_features: int) -> ZScoreFeatureNormalizer:
        return cls(means=jnp.zeros((n_devices, n_features)), stds=jnp.ones((n_devices, n_features)))

    @classmethod
    def fit_from_features(cls, features: np.ndarray, source_idx: np.ndarray, n_devices: int) -> ZScoreFeatureNormalizer:
        means, stds = fit_z_score_stats(features, source_idx, n_devices)
        return cls(means=means, stds=stds)


# Either stat stage a module can hold.
# The two classes have different pytree structures, so a restore needs the stat stage its checkpoint was written with
FeatureNormalizer = CoralFeatureNormalizer | ZScoreFeatureNormalizer


def flat_columns(ds: xr.Dataset, variables: tuple[str, ...] | list[str]) -> np.ndarray:
    """(N, len(variables)) float matrix of dataset variables flattened in step.

    Every variable is broadcast against ip_MA first, so per-shot variables line up with the per-timeslice ones.
    """
    reference = ds["ip_MA"]
    return np.column_stack([np.asarray(ds[var].broadcast_like(reference).values, dtype=float).ravel() for var in variables])


def feature_fit_arrays(ds: xr.Dataset, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attach an (N, F) feature matrix built with flat_columns to its device and shot indices.

    NaN device indices (from NaN-padded concatenation) can't be attributed to a device, so their rows are dropped.
    """
    source_idx = flat_columns(ds, ["ds_source_idx"])[:, 0]
    shot_idx = np.asarray(ds["shot"].broadcast_like(ds["ip_MA"]).values).ravel()
    attributed = ~np.isnan(source_idx)
    return features[attributed], source_idx[attributed].astype(int), shot_idx[attributed]


def make_feature_normalizer(
    stat_stage: str,
    fit_data: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    n_devices: int,
    n_features: int,
    target_idx: int,
) -> FeatureNormalizer:
    """Build the per-device stat stage over a feature vector

    fit_data is the (features, source_idx, shot_idx) triple from feature_fit_arrays.
    None gives identity statistics with the pytree structure of the fitted ones,
    for a caller about to overwrite the buffers from a checkpoint (transfer restore).
    The stage none feeds the features to the network unchanged and holds the CORAL identity buffers:
    the class is arbitrary for an identity transform, and fixed here because it names the checkpointed pytree.
    target_idx is the device the coral stage aligns every other device to.
    """
    if stat_stage == "none":
        return CoralFeatureNormalizer.identity(n_devices, n_features)
    if stat_stage == "coral":
        if fit_data is None:
            return CoralFeatureNormalizer.identity(n_devices, n_features)
        features, source_idx, shot_idx = fit_data
        return CoralFeatureNormalizer.fit_from_features(features, source_idx, n_devices, shot_idx, target_idx)
    if stat_stage == "zscore-local":
        if fit_data is None:
            return ZScoreFeatureNormalizer.identity(n_devices, n_features)
        features, source_idx, _ = fit_data
        return ZScoreFeatureNormalizer.fit_from_features(features, source_idx, n_devices)
    if stat_stage == "zscore-global":
        # TODO(ZanderKeith): Implement this
        raise NotImplementedError("Global z-score is not implemented yet.")
    raise ValueError(f"Unknown stat stage: {stat_stage}. Must be one of {STAT_STAGES}.")


def device_wall_flags(device_names: Iterable[str]) -> tuple[float, ...]:
    """Wall flag of each named device, 1 with a metal wall and 0 with a carbon wall"""
    return tuple(float(device in METAL_WALL_DEVICES) for device in device_names)


def variable_arrays(data: dict[str, ArrayLike] | xr.Dataset) -> dict[str, ArrayLike]:
    """Arrays of the variables of a dataloader batch by name, a dict is returned unchanged"""
    if isinstance(data, xr.Dataset):
        return {var: data[var].data for var in data.data_vars}
    return data


def measured_feature_matrix(feature_set: str, ds: xr.Dataset, wall_flag: np.ndarray) -> np.ndarray:
    """(N, F) logged feature matrix of every timeslice of a dataset, flattened as flat_columns does

    The stored energy is the measured one, floored at MIN_WTOT_MJ as the models floor their state,
    and the power is the auxiliary power, so a row is what a network reads at that timeslice before the stat stage.
    wall_flag: (N,) wall flag of the device of each timeslice
    """
    measured_vars = (*NORM_INPUT_VARS, "energy_mhd_MJ")
    columns = flat_columns(ds, measured_vars)
    measured = {var: columns[:, column_idx] for column_idx, var in enumerate(measured_vars)}
    energy_mhd_MJ = np.maximum(measured["energy_mhd_MJ"], MIN_WTOT_MJ)
    slot_values = feature_values(
        feature_set,
        measured["ip_MA"],
        measured["b_geo"],
        measured["geometric_axis_r"],
        measured["minor_radius"],
        measured["elongation_volumetric"],
        measured["n_e_line_average_1e20"],
        measured["power_additional_MW"],
        energy_mhd_MJ,
        wall_flag,
    )
    features = logged_feature_vector(slot_values)
    return np.asarray(features)


class InputNormalizer(TimeIndepModule):
    """Network inputs of the power balance family: the logged slots of a feature set, then a per-device stat stage

    Every network, those of the p_oh and p_rad components included, reads the same vector:
    the slots of its feature set at the measured inputs, the auxiliary power, and the stored energy.
    The scaling laws of tau_E build their factors themselves, from the same feature set at the heating power and without the stat stage.
    The feature set and the wall flags are static and the statistics of the stat stage are frozen buffers,
    so a checkpoint carries the statistics and a restore needs a skeleton of the same feature set and stat stage.
    """

    stat_normalizer: FeatureNormalizer
    feature_set: str = eqx.field(static=True)
    # Wall flag of every device, in the order of the global config.ds_source_to_idx
    wall_flags: tuple[float, ...] = eqx.field(static=True)

    @chex.dataclass
    class Inputs:
        ip_MA: float  # Plasma current [MA]
        b_geo: float  # Vacuum toroidal field at the geometric axis [T]
        geometric_axis_r: float  # Geometric major radius [m]
        minor_radius: float  # Minor radius [m]
        elongation_volumetric: float  # V / (2 pi^2 R_geo a^2)
        n_e_line_average_1e20: float  # Line-averaged electron density [10^20 m^-3]
        power_additional_MW: float  # Auxiliary heating power [MW]
        ds_source_idx: float  # Device index, which selects the wall flag and the statistics of the stat stage

    @classmethod
    def inputs_from_dict(cls, data: dict[str, ArrayLike] | xr.Dataset) -> InputNormalizer.Inputs:
        """Build Inputs from dataset variables keyed by their NORM_INPUT_VARS names."""
        data = variable_arrays(data)
        return cls.Inputs(
            ip_MA=data["ip_MA"],
            b_geo=data["b_geo"],
            geometric_axis_r=data["geometric_axis_r"],
            minor_radius=data["minor_radius"],
            elongation_volumetric=data["elongation_volumetric"],
            n_e_line_average_1e20=data["n_e_line_average_1e20"],
            power_additional_MW=data["power_additional_MW"],
            ds_source_idx=data["ds_source_idx"],
        )

    @property
    def n_features(self) -> int:
        """Length of the feature vector"""
        return len(FEATURE_SET_SLOTS[self.feature_set])

    def device_wall_flag(self, ds_source_idx: ArrayLike) -> jnp.ndarray:
        """Wall flag of the device of a sample"""
        device_idx = jnp.asarray(ds_source_idx).astype(jnp.int32)
        device_wall_flags = jnp.asarray(self.wall_flags)
        return jnp.take(device_wall_flags, device_idx)

    def __call__(self, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> jnp.ndarray:
        """Feature vector of one plasma at a positive stored energy, the auxiliary power in the power slot"""
        wall_flag = self.device_wall_flag(inputs.ds_source_idx)
        slot_values = feature_values(
            self.feature_set,
            inputs.ip_MA,
            inputs.b_geo,
            inputs.geometric_axis_r,
            inputs.minor_radius,
            inputs.elongation_volumetric,
            inputs.n_e_line_average_1e20,
            inputs.power_additional_MW,
            energy_mhd_MJ,
            wall_flag,
        )
        features = logged_feature_vector(slot_values)
        return self.stat_normalizer(features, inputs.ds_source_idx)

    def network_energy_rate_MW(self, network_output: ArrayLike, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """dW/dt [MW] of a network output predicting it: the output itself under an engineering set, tau_B dln(W)/dt under a Bohm set

        Set by the feature set alone, the stat stage never touches an output.
        """
        if self.feature_set not in BOHM_FEATURE_SETS:
            return network_output
        bohm_time_s = stored_energy_bohm_time_s(
            energy_mhd_MJ,
            inputs.n_e_line_average_1e20,
            inputs.b_geo,
            inputs.geometric_axis_r,
            inputs.minor_radius,
            inputs.elongation_volumetric,
        )
        return energy_rate_MW(network_output, energy_mhd_MJ, bohm_time_s)


def make_normalizer(
    feature_set: str,
    stat_stage: str,
    fit_ds: xr.Dataset | None,
    device_names: tuple[str, ...],
    target_idx: int,
) -> InputNormalizer:
    """Build the InputNormalizer of a case

    device_names: every device of the global registry in index order, which sets the wall flags and the rows of the statistics
    fit_ds: training data the stat stage is fitted on, at the measured stored energy.
    None gives identity statistics with the pytree structure of the fitted ones,
    for a caller about to overwrite the module from a checkpoint (transfer restore).
    target_idx: the device the coral stage aligns every other device to
    """
    if feature_set not in FEATURE_SET_SLOTS:
        raise ValueError(f"Unknown feature set: {feature_set}. Must be one of {FEATURE_SETS}.")
    wall_flags = device_wall_flags(device_names)
    fit_data = None
    if fit_ds is not None and stat_stage in FITTED_STAT_STAGES:
        source_idx = flat_columns(fit_ds, ["ds_source_idx"])[:, 0]
        # A NaN device index marks NaN padding, whose rows feature_fit_arrays drops
        mask_padding = np.isnan(source_idx)
        device_idx = np.where(mask_padding, 0, source_idx).astype(int)
        wall_flag_by_device = np.asarray(wall_flags)
        wall_flag = wall_flag_by_device[device_idx]
        features = measured_feature_matrix(feature_set, fit_ds, wall_flag)
        fit_data = feature_fit_arrays(fit_ds, features)
    n_features = len(FEATURE_SET_SLOTS[feature_set])
    stat_normalizer = make_feature_normalizer(stat_stage, fit_data, len(device_names), n_features, target_idx)
    return InputNormalizer(stat_normalizer=stat_normalizer, feature_set=feature_set, wall_flags=wall_flags)
