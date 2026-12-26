"""Input normalization implemented as POPSIM modules

Every model reads its network inputs through an InputNormalizer:
the slots of a feature set (FEATURE_SET_SLOTS, feature_values, logged_feature_vector),
computed in-graph from the measured inputs of its family (MEASURED_INPUT_VARS) and a stored energy,
then a stat stage over that vector (STAT_STAGES).
The feature sets are the engineering inputs and five sets that share 7 dimensionless slots and differ in one more network input:
an ignorable parameter (dimensionless-fgw, dimensionless-debye, and dimensionless-atomic), a 0 (dimensionless-zero),
or a number a small trained network gives each device (dimensionless-embedding).
Plasmas with the same 7 slots and another ignorable parameter are a one-parameter family of similarity (Luce et al. 2008 section 2.4).
Under every set but the engineering one a power balance network predicts in units of the Bohm time (energy_rate_MW).

The three model families (MODEL_FAMILIES) read the same sets with few differences.
The transport family adds the two triangularities, which are dimensionless and enter every set unchanged.
The profile family adds them too, reads no power, and takes beta_n in place of the stored energy in its engineering set.
A network reads every slot but the triangularities and the 0 through a logarithm, the scaling laws read the plain values.

Stat stages:
- none: the features unchanged
- zscore-local: per-device zero mean and unit variance
- zscore-global: zero mean and unit variance over the timeslices of every device together
- impute-local: per-device shift by the 10th percentile and scale by the median standard deviation within a shot,
  the per-device normalization of Zheng et al. 2026
- impute-global: the same two statistics over every device together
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
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Mapping

    from jaxtyping import ArrayLike
from popsim.module_base import TimeIndepModule

from transport_study.modules import plasma_parameters

# The measured inputs every family reads
SHARED_INPUT_VARS = (
    "ip_MA",
    "b_geo",
    "geometric_axis_r",
    "minor_radius",
    "elongation_volumetric",
    "n_e_line_average_1e20",
)
# The measured inputs of every power balance model
NORM_INPUT_VARS = (*SHARED_INPUT_VARS, "power_additional_MW")
TRIANGULARITY_VARS = ("triangularity_upper", "triangularity_lower")
# The measured inputs of each model family beside the stored energy
MEASURED_INPUT_VARS = {
    "power_balance": NORM_INPUT_VARS,
    "profile": (*SHARED_INPUT_VARS, *TRIANGULARITY_VARS),
    "transport": (*NORM_INPUT_VARS, *TRIANGULARITY_VARS),
}
MODEL_FAMILIES = tuple(MEASURED_INPUT_VARS)
# Floor of the stored energy [MJ] a feature or a physics term is computed at, the temperature slots divide by it
MIN_WTOT_MJ = 0.001
# Floor of the stored energy [MJ] the features of each family are computed at.
# The profiles of a transport rollout may imply almost no stored energy at a normal beam power,
# which would send the power slot far outside the fitted distribution
MIN_FEATURE_ENERGY_MJ = {"power_balance": MIN_WTOT_MJ, "profile": MIN_WTOT_MJ, "transport": 3e-3}

# A feature whose within-device spread is below this fraction of the target spread
# is treated as constant for that device.
# Whitening it would amplify measurement noise by more than 1/frac, so it keeps the identity slot.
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

# Stages that shift and scale each slot by statistics of the device the sample comes from
LOCAL_SCALE_STAGES = ("zscore-local", "impute-local")
# Stages that shift and scale each slot by one pair of statistics, fitted on every device together
GLOBAL_STAT_STAGES = ("zscore-global", "impute-global")
# Stat stages whose statistics are fitted from data.
# Their transfer cases pretrain through a transfer_pretrain case,
# whose statistics are fitted on the historic and target data together
# and inherited through the checkpoint restore (see Study.Case.transfer_pretrain_case)
FITTED_STAT_STAGES = ("zscore-local", "zscore-global", "impute-local", "impute-global", "coral")
# Stages applied to a feature vector, see make_feature_normalizer
STAT_STAGES = ("none", *FITTED_STAT_STAGES)
# Percentile of a slot the impute stages shift to 0
IMPUTE_OFFSET_QUANTILE = 0.1
# A slot whose standard deviation is below this fraction of its mean is constant up to rounding
CONSTANT_SPREAD_FRAC = 1e-9

# Slots of the engineering feature set of the power balance family: the measured inputs, a power, and the stored energy
ENGINEERING_SLOTS = (*SHARED_INPUT_VARS, "power_MW", "energy_mhd_MJ")
# The dimensionless parameters of Verdoolaege et al. 2021 eqs. 1a to 1d, with two changes.
# The safety factor is q_star, which holds the aspect ratio term q_cyl lacks.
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
# Slots that need a power
POWER_SLOTS = ("power_MW", "bohm_heating_rate")
# The ignorable parameter of Luce et al. 2008 section 2.4, in three forms, by feature set.
# It is the one dimensionless parameter the 7 slots above leave out of the 8 engineering variables,
# and it alone changes along a family of similar plasmas, as from a small device to a large one.
# Similarity assumes it has no effect
IGNORABLE_SLOTS = {
    "dimensionless-fgw": "greenwald_fraction",
    "dimensionless-debye": "debye_length_over_minor_radius",
    "dimensionless-atomic": "temperature_over_rydberg",
}
# Slot that is always 0.
# Its network has the size of those of the other sets and reads the 7 dimensionless slots alone
ZERO_SLOT = "zero"
# The dimensionless slots, and as the last network input a number the device embedding gives the device (InputNormalizer)
EMBEDDING_FEATURE_SET = "dimensionless-embedding"
# Slots of every feature set in order, in the power balance family
_POWER_BALANCE_SLOTS = {
    "engineering": ENGINEERING_SLOTS,
    **{feature_set: (*DIMENSIONLESS_SLOTS, eighth_slot) for feature_set, eighth_slot in IGNORABLE_SLOTS.items()},
    "dimensionless-zero": (*DIMENSIONLESS_SLOTS, ZERO_SLOT),
    EMBEDDING_FEATURE_SET: DIMENSIONLESS_SLOTS,
}
FEATURE_SETS = tuple(_POWER_BALANCE_SLOTS)


def _profile_slots(power_balance_slots: tuple[str, ...]) -> tuple[str, ...]:
    """Slots of a feature set in the profile family: no power, beta_n in place of the stored energy, and the triangularities"""
    slots_without_power = [slot for slot in power_balance_slots if slot not in POWER_SLOTS]
    slots_with_beta = ["beta_n" if slot == "energy_mhd_MJ" else slot for slot in slots_without_power]
    return (*slots_with_beta, *TRIANGULARITY_VARS)


# Slots of every feature set in order, by model family
FEATURE_SET_SLOTS = {
    "power_balance": _POWER_BALANCE_SLOTS,
    "profile": {feature_set: _profile_slots(slots) for feature_set, slots in _POWER_BALANCE_SLOTS.items()},
    "transport": {feature_set: (*slots, *TRIANGULARITY_VARS) for feature_set, slots in _POWER_BALANCE_SLOTS.items()},
}


def network_input_count(model_family: str, feature_set: str) -> int:
    """Count the inputs of a network under a feature set, its slots and the output of the device embedding where it has one"""
    embedding_count = 1 if feature_set == EMBEDDING_FEATURE_SET else 0
    return len(FEATURE_SET_SLOTS[model_family][feature_set]) + embedding_count


# Longest feature vector of each family, the narrowest hidden layer a sized network of the family takes
MAX_FEATURE_COUNT = {
    model_family: max(network_input_count(model_family, feature_set) for feature_set in FEATURE_SETS) for model_family in MODEL_FAMILIES
}
# Sets whose networks predict in units of the Bohm time
BOHM_FEATURE_SETS = tuple(feature_set for feature_set in FEATURE_SETS if feature_set != "engineering")
# Slots a network reads as they are, every other slot goes through a logarithm.
# Some triangularities are negative, and the zero slot has no finite logarithm
LINEAR_SLOTS = (*TRIANGULARITY_VARS, ZERO_SLOT)
# Added to a slot before its logarithm, for the slots that are 0 in an ohmic plasma.
# A power of 0.1 MW and a heating rate of 0.01 are small in a heated plasma, so the logarithm resolves the heated ones
LOG_OFFSETS = {"power_MW": 0.1, "bohm_heating_rate": 0.01}
DEUTERIUM_MASS_NUMBER = 2.0
# Hidden layers of the device embedding and their width
EMBEDDING_DEPTH = 2
EMBEDDING_WIDTH = 8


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
    slots: tuple[str, ...],
    ip_MA: ArrayLike,
    b_geo: ArrayLike,
    geometric_axis_r: ArrayLike,
    minor_radius: ArrayLike,
    elongation_volumetric: ArrayLike,
    n_e_line_average_1e20: ArrayLike,
    energy_mhd_MJ: ArrayLike,
    power_MW: ArrayLike | None = None,
    triangularity_upper: ArrayLike | None = None,
    triangularity_lower: ArrayLike | None = None,
) -> dict[str, ArrayLike]:
    """Return the values of the slots of a feature set by name, in the order of slots, none logged

    slots: an entry of FEATURE_SET_SLOTS
    power_MW: the power of the POWER_SLOTS, P_aux for a network and the heating power for a scaling law, None without such a slot
    triangularity_upper and triangularity_lower: None without their slots
    energy_mhd_MJ is W_MHD, fast ions included,
    so the temperature T = W / (3 n V) and every slot built on it are not the thermal ones of the ITPA databases.
    energy_mhd_MJ has to be positive: the temperature slots divide by it.
    """
    volume_m3 = plasma_parameters.volume_elliptic_torus(geometric_axis_r, minor_radius, elongation_volumetric)
    temperature_keV = plasma_parameters.stored_energy_temperature_keV(energy_mhd_MJ, n_e_line_average_1e20, volume_m3)
    q_star = plasma_parameters.q_star(ip_MA, b_geo, geometric_axis_r, minor_radius, elongation_volumetric)
    slot_values = {
        "ip_MA": ip_MA,
        "b_geo": b_geo,
        "geometric_axis_r": geometric_axis_r,
        "minor_radius": minor_radius,
        "elongation_volumetric": elongation_volumetric,
        "n_e_line_average_1e20": n_e_line_average_1e20,
        "energy_mhd_MJ": energy_mhd_MJ,
        "triangularity_upper": triangularity_upper,
        "triangularity_lower": triangularity_lower,
        "q_star": q_star,
        "epsilon": plasma_parameters.inverse_aspect_ratio(minor_radius, geometric_axis_r),
        "rho_star_percent": plasma_parameters.rho_star_percent(temperature_keV, b_geo, minor_radius, DEUTERIUM_MASS_NUMBER),
        "nu_star": plasma_parameters.nu_star(temperature_keV, n_e_line_average_1e20, q_star, geometric_axis_r, minor_radius),
        "beta_t_percent": plasma_parameters.beta_toroidal_percent(energy_mhd_MJ, volume_m3, b_geo),
        "beta_n": plasma_parameters.beta_n(energy_mhd_MJ, volume_m3, minor_radius, b_geo, ip_MA),
        "greenwald_fraction": plasma_parameters.greenwald_fraction(n_e_line_average_1e20, ip_MA, minor_radius),
        "debye_length_over_minor_radius": plasma_parameters.debye_length_over_minor_radius(
            temperature_keV, n_e_line_average_1e20, minor_radius
        ),
        "temperature_over_rydberg": plasma_parameters.temperature_over_rydberg(temperature_keV),
        ZERO_SLOT: 0.0,
    }
    if power_MW is not None:
        bohm_time_s = plasma_parameters.bohm_time_s(temperature_keV, b_geo, minor_radius)
        slot_values["power_MW"] = power_MW
        # tau_B P / W, which is P_hat / beta_t^2 of plasma_parameters.normalized_power
        slot_values["bohm_heating_rate"] = bohm_time_s * power_MW / energy_mhd_MJ
    return {slot: slot_values[slot] for slot in slots}


def feature_name(slot: str) -> str:
    """Return the name of a slot as a network reads it, log_<slot> unless it is one of the LINEAR_SLOTS"""
    return slot if slot in LINEAR_SLOTS else f"log_{slot}"


def logged_feature_vector(slot_values: dict[str, ArrayLike]) -> jnp.ndarray:
    """Stack the slots of feature_values on a last axis into the vector a network reads, all but the LINEAR_SLOTS through a logarithm

    A slot of LOG_OFFSETS takes its offset first.
    The slots are broadcast against each other, so the scalar zero slot goes with batched inputs.
    A logged slot that is not positive with its offset gives a NaN or an infinity, never a finite stand-in.
    """
    features = []
    for slot, value in slot_values.items():
        value_shifted = value + LOG_OFFSETS.get(slot, 0.0)
        features.append(value if slot in LINEAR_SLOTS else jnp.log(value_shifted))
    features_broadcast = jnp.broadcast_arrays(*features)
    return jnp.stack(features_broadcast, axis=-1)


def family_features(model_family: str, feature_set: str, measured_inputs: Mapping[str, ArrayLike], energy_mhd_MJ: ArrayLike) -> jnp.ndarray:
    """Return the vector a network of a model family reads before the stat stage, the auxiliary power in the power slot

    measured_inputs: the MEASURED_INPUT_VARS of the family by name
    energy_mhd_MJ: stored energy [MJ], floored at MIN_FEATURE_ENERGY_MJ
    """
    plasma = dict(measured_inputs)
    power_MW = plasma.pop("power_additional_MW", None)
    energy_floored_MJ = jnp.maximum(energy_mhd_MJ, MIN_FEATURE_ENERGY_MJ[model_family])
    slots = FEATURE_SET_SLOTS[model_family][feature_set]
    slot_values = feature_values(slots, **plasma, power_MW=power_MW, energy_mhd_MJ=energy_floored_MJ)
    return logged_feature_vector(slot_values)


def energy_rate_MW(bohm_rate: ArrayLike, energy_mhd_MJ: ArrayLike, bohm_time_s: ArrayLike) -> ArrayLike:
    """dW/dt [MW] of a network output under a Bohm feature set, tau_B dln(W)/dt

    With Theta = tau_E / tau_B the energy balance dW/dt = P - W / tau_E reads tau_B dln(W)/dt = tau_B P / W - 1 / Theta in these units:
    the bohm_heating_rate slot less 1 / Theta.
    At a fixed density, field, and shape tau_B dln(W)/dt is tau_B dln(beta_t)/dt.
    """
    return energy_mhd_MJ / bohm_time_s * bohm_rate


def _median_shot_spread(values: np.ndarray, shot_key: np.ndarray, row_shot_weights: np.ndarray) -> float:
    """Median over the shots of the standard deviation of one slot within a shot, row_shot_weights the weight of the shot at each row"""
    _, shot_positions = np.unique(shot_key, return_inverse=True)
    row_counts = np.bincount(shot_positions)
    shot_means = np.bincount(shot_positions, weights=values) / row_counts
    squared_deviations = (values - shot_means[shot_positions]) ** 2
    shot_variances = np.bincount(shot_positions, weights=squared_deviations) / row_counts
    shot_stds = np.sqrt(shot_variances)
    shot_weights = np.bincount(shot_positions, weights=row_shot_weights) / row_counts
    return np.quantile(shot_stds, 0.5, weights=shot_weights, method="inverted_cdf")


def _slot_offset_and_scale(
    stat_stage: str, values: np.ndarray, shot_key: np.ndarray, weights: np.ndarray, row_shot_weights: np.ndarray
) -> tuple[float, float]:
    """Offset and scale of one slot from its finite rows, (0, 1) without a row

    A statistic over the rows takes weights, and the median over the shots row_shot_weights.

    The impute scale falls back to the standard deviation of the rows where the slot is constant within the median shot,
    as the heating power of a device that is mostly ohmic,
    and every scale falls back to 1 for a constant slot.
    """
    if len(values) == 0:
        return 0.0, 1.0
    mean = np.average(values, weights=weights)
    variance = np.average((values - mean) ** 2, weights=weights)
    std = np.sqrt(variance)
    offset, spread = mean, std
    if stat_stage.startswith("impute"):
        offset = np.quantile(values, IMPUTE_OFFSET_QUANTILE, weights=weights, method="inverted_cdf")
        spread = _median_shot_spread(values, shot_key, row_shot_weights)
    rounding_spread = CONSTANT_SPREAD_FRAC * abs(mean)
    for scale in (spread, std):
        if scale > rounding_spread:
            return offset, scale
    return offset, 1.0


def fit_offsets_and_scales(
    stat_stage: str, features: np.ndarray, source_idx: np.ndarray, shot_idx: np.ndarray, n_devices: int, device_shares: np.ndarray | None
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Offset and scale of every slot for each device from an (N, F) feature matrix, both of shape (n_devices, F)

    A stage of LOCAL_SCALE_STAGES fits each device on its rows,
    and a device absent from the data keeps the identity row (offset 0, scale 1).
    A stage of GLOBAL_STAT_STAGES fits one row on every device together and gives it to all of them, the absent ones included.
    The statistics of a slot ignore its entries that are not finite,
    so an incomplete row still contributes its finite slots.
    device_shares: (n_devices,) share of each device in the statistics of a global stage, however many rows and shots it has.
    None weighs every row and every shot alike, as a stage fitted per device does under any shares
    """
    n_features = features.shape[1]
    offsets = np.zeros((n_devices, n_features))
    scales = np.ones((n_devices, n_features))
    # A shot number may occur on two devices
    _, shot_positions = np.unique(shot_idx, return_inverse=True)
    shot_key = shot_positions * n_devices + source_idx
    row_weights = np.ones(len(features))
    row_shot_weights = np.ones(len(features))
    if device_shares is not None:
        device_row_counts = np.bincount(source_idx, minlength=n_devices)
        shot_devices = np.unique(shot_key) % n_devices
        device_shot_counts = np.bincount(shot_devices, minlength=n_devices)
        row_weights = device_shares[source_idx] / device_row_counts[source_idx]
        row_shot_weights = device_shares[source_idx] / device_shot_counts[source_idx]
    mask_finite = np.isfinite(features)
    if stat_stage in GLOBAL_STAT_STAGES:
        all_devices = np.arange(n_devices)
        mask_all_rows = np.ones(len(features), dtype=bool)
        fit_groups = [(all_devices, mask_all_rows)]
    else:
        fit_groups = [(np.array([device]), source_idx == device) for device in np.unique(source_idx)]
    for group_devices, mask_group in fit_groups:
        for slot_idx in range(n_features):
            mask_rows = mask_group & mask_finite[:, slot_idx]
            values = features[mask_rows, slot_idx]
            offset, scale = _slot_offset_and_scale(
                stat_stage, values, shot_key[mask_rows], row_weights[mask_rows], row_shot_weights[mask_rows]
            )
            offsets[group_devices, slot_idx] = offset
            scales[group_devices, slot_idx] = scale
    return jnp.asarray(offsets), jnp.asarray(scales)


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


class ShiftScaleFeatureNormalizer(TimeIndepModule):
    """Shift and scale of every slot of a feature vector, the stage of the z-score and impute stat stages

    No covariance alignment, and the features come out shifted (CORAL adds the device mean back, this stage does not).
    offsets and scales have shape (n_devices, F), rows in the order of the global config.ds_source_to_idx.
    See fit_offsets_and_scales for the statistics of each stage.
    The same frozen buffers as CoralFeatureNormalizer.
    """

    offsets: jnp.ndarray
    scales: jnp.ndarray

    def __call__(self, vec: jnp.ndarray, ds_source_idx: ArrayLike) -> jnp.ndarray:
        idx = jnp.asarray(ds_source_idx).astype(jnp.int32)
        offset = jnp.take(self.offsets, idx, axis=0)
        scale = jnp.take(self.scales, idx, axis=0)
        return (vec - offset) / scale


# Either stat stage a module can hold.
# The two classes have different pytree structures, so a restore needs the stat stage its checkpoint was written with
FeatureNormalizer = CoralFeatureNormalizer | ShiftScaleFeatureNormalizer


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
    device_shares: np.ndarray | None = None,
) -> FeatureNormalizer:
    """Build the stat stage over a feature vector

    fit_data is the (features, source_idx, shot_idx) triple from feature_fit_arrays.
    None gives identity statistics with the pytree structure of the fitted ones,
    for a caller about to overwrite the buffers from a checkpoint (transfer restore).
    The stage none feeds the features to the network unchanged and holds the CORAL identity buffers:
    the class is arbitrary for an identity transform, and fixed here because it names the checkpointed pytree.
    target_idx is the device the coral stage aligns every other device to.
    device_shares: (n_devices,) share of each device in the statistics of a global stage, None for equal weights of the timeslices
    """
    if stat_stage == "none":
        return CoralFeatureNormalizer.identity(n_devices, n_features)
    if stat_stage == "coral":
        if fit_data is None:
            return CoralFeatureNormalizer.identity(n_devices, n_features)
        features, source_idx, shot_idx = fit_data
        return CoralFeatureNormalizer.fit_from_features(features, source_idx, n_devices, shot_idx, target_idx)
    if stat_stage in (*LOCAL_SCALE_STAGES, *GLOBAL_STAT_STAGES):
        if fit_data is None:
            identity_offsets = jnp.zeros((n_devices, n_features))
            identity_scales = jnp.ones((n_devices, n_features))
            return ShiftScaleFeatureNormalizer(offsets=identity_offsets, scales=identity_scales)
        features, source_idx, shot_idx = fit_data
        offsets, scales = fit_offsets_and_scales(stat_stage, features, source_idx, shot_idx, n_devices, device_shares)
        return ShiftScaleFeatureNormalizer(offsets=offsets, scales=scales)
    raise ValueError(f"Unknown stat stage: {stat_stage}. Must be one of {STAT_STAGES}.")


def variable_arrays(data: dict[str, ArrayLike] | xr.Dataset) -> dict[str, ArrayLike]:
    """Arrays of the variables of a dataloader batch by name, a dict is returned unchanged"""
    if isinstance(data, xr.Dataset):
        return {var: data[var].data for var in data.data_vars}
    return data


def measured_feature_matrix(model_family: str, feature_set: str, ds: xr.Dataset) -> np.ndarray:
    """(N, F) logged feature matrix of every timeslice of a dataset, flattened as flat_columns does

    The stored energy is the measured one,
    so a row is what a network of the family reads at that timeslice before the stat stage.
    """
    input_vars = MEASURED_INPUT_VARS[model_family]
    columns = flat_columns(ds, input_vars)
    measured_inputs = dict(zip(input_vars, columns.T, strict=True))
    energy_mhd_MJ = flat_columns(ds, ["energy_mhd_MJ"])[:, 0]
    features = family_features(model_family, feature_set, measured_inputs, energy_mhd_MJ)
    return np.asarray(features)


class InputNormalizer(TimeIndepModule):
    """Network inputs of a model: the logged slots of a feature set, then a stat stage, then the device embedding

    Every network of a model family, those of the p_oh and p_rad components included, reads the same vector:
    the slots of its feature set at the measured inputs of the family and a stored energy,
    the measured one in the profile family and that of the state in the two time-dependent ones.
    The scaling laws of tau_E build their factors themselves, from the same feature set at the heating power and without the stat stage.
    The model family and the feature set are static and the statistics of the stat stage are frozen buffers,
    so a checkpoint carries the statistics and a restore needs a skeleton of the same family, feature set, and stat stage.

    Under EMBEDDING_FEATURE_SET the last input is the output of the device embedding,
    a network of EMBEDDING_DEPTH hidden layers that reads which device the sample comes from as a one-hot vector.
    A device index as one number would order the devices and put some closer together than others.
    The embedding is trained and never goes through the stat stage.
    """

    stat_normalizer: FeatureNormalizer
    # None under every feature set but EMBEDDING_FEATURE_SET
    device_embedding: eqx.nn.MLP | None
    model_family: str = eqx.field(static=True)
    feature_set: str = eqx.field(static=True)

    # Inputs of the power balance family.
    # The profile and transport families define a class with the fields they read beside these
    @chex.dataclass
    class Inputs:
        ip_MA: float  # Plasma current [MA]
        b_geo: float  # Vacuum toroidal field at the geometric axis [T]
        geometric_axis_r: float  # Geometric major radius [m]
        minor_radius: float  # Minor radius [m]
        elongation_volumetric: float  # V / (2 pi^2 R_geo a^2)
        n_e_line_average_1e20: float  # Line-averaged electron density [10^20 m^-3]
        power_additional_MW: float  # Auxiliary heating power [MW]
        ds_source_idx: float  # Device index, which selects the statistics of the stat stage and the number of the device embedding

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
        return network_input_count(self.model_family, self.feature_set)

    def trainable_leaves(self) -> list:
        """Arrays of the device embedding, the one trained part of a normalizer, an empty list without an embedding

        No transfer selection holds them, the embedding set has no transfer case (Study.Case.is_impossible)
        """
        embedding_arrays = eqx.filter(self.device_embedding, eqx.is_inexact_array)
        return jax.tree.leaves(embedding_arrays)

    def __call__(self, inputs: object, energy_mhd_MJ: ArrayLike) -> jnp.ndarray:
        """Feature vector of one plasma at a stored energy

        inputs: the Inputs of the model family, which hold its MEASURED_INPUT_VARS and ds_source_idx
        """
        measured_inputs = {var: getattr(inputs, var) for var in MEASURED_INPUT_VARS[self.model_family]}
        features = family_features(self.model_family, self.feature_set, measured_inputs, energy_mhd_MJ)
        features_normalized = self.stat_normalizer(features, inputs.ds_source_idx)
        if self.device_embedding is None:
            return features_normalized
        device_idx = jnp.asarray(inputs.ds_source_idx).astype(jnp.int32)
        device_one_hot = jax.nn.one_hot(device_idx, self.device_embedding.in_size)
        device_number = self.device_embedding(device_one_hot)
        return jnp.concatenate([features_normalized, device_number])

    def network_energy_rate_MW(self, network_output: ArrayLike, inputs: Inputs, energy_mhd_MJ: ArrayLike) -> ArrayLike:
        """dW/dt [MW] of a network output predicting it: the output itself under the engineering set, tau_B dln(W)/dt under a Bohm set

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
    model_family: str,
    feature_set: str,
    stat_stage: str,
    fit_ds: xr.Dataset | None,
    device_names: tuple[str, ...],
    target_idx: int,
    prng_seed: int,
    device_shares: Mapping[str, float] | None = None,
) -> InputNormalizer:
    """Build the InputNormalizer of a case

    model_family: one of MODEL_FAMILIES
    device_names: every device of the global registry in index order, which sets the rows of the statistics and the inputs of the device embedding
    fit_ds: training data the stat stage is fitted on, at the measured stored energy.
    None gives identity statistics with the pytree structure of the fitted ones,
    for a caller about to overwrite the module from a checkpoint (transfer restore).
    target_idx: the device the coral stage aligns every other device to
    prng_seed: seed of the initial device embedding
    device_shares: share of each training device in the statistics of a global stat stage, None for equal weights of the timeslices
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}. Must be one of {FEATURE_SETS}.")
    fit_data = None
    if fit_ds is not None and stat_stage in FITTED_STAT_STAGES:
        features = measured_feature_matrix(model_family, feature_set, fit_ds)
        fit_data = feature_fit_arrays(fit_ds, features)
    n_features = len(FEATURE_SET_SLOTS[model_family][feature_set])
    shares_by_idx = None
    if device_shares is not None:
        # A device without a share has no training data, and NaN shows if it has
        shares_by_idx = np.array([device_shares.get(device, np.nan) for device in device_names])
    stat_normalizer = make_feature_normalizer(stat_stage, fit_data, len(device_names), n_features, target_idx, shares_by_idx)
    device_embedding = None
    if feature_set == EMBEDDING_FEATURE_SET:
        embedding_key = jax.random.PRNGKey(prng_seed)
        # A tanh never turns off, where every ReLU of a layer could for one device, which would then learn no number
        device_embedding = eqx.nn.MLP(
            in_size=len(device_names),
            out_size=1,
            width_size=EMBEDDING_WIDTH,
            depth=EMBEDDING_DEPTH,
            activation=jax.nn.tanh,
            key=embedding_key,
        )
    return InputNormalizer(
        stat_normalizer=stat_normalizer, device_embedding=device_embedding, model_family=model_family, feature_set=feature_set
    )
