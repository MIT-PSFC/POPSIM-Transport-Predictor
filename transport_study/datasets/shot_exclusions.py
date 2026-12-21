"""Study-side shot exclusion rules applied when building a device study store"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import xarray as xr

from transport_study import EPISODE_DIM, TIME_DIM
from transport_study.signals import add_hazard, convert_to_working_units


@dataclass(frozen=True, kw_only=True)
class DeviceShotExclusions:
    """Declarative shot exclusions applied during StoreWorkflow.select_source

    excluded_shots: explicit shot numbers to drop
    max_signal_si: pairs of (signal_name, ceiling_si) dropping any shot with a finite sample above the ceiling
    min_median_triangularity: drop shots whose median mean triangularity 0.5 * (delta_u + delta_l) is missing or below this floor
    drop_newer_below_hazard_shot: drop shots with shot number above this reference and PTPS hazard below it
    drop_older_below_hazard_shot: drop shots with shot number below this reference and PTPS hazard below it
    """

    excluded_shots: tuple[int, ...] = ()
    max_signal_si: tuple[tuple[str, float], ...] = ()
    min_median_triangularity: float | None = None
    drop_newer_below_hazard_shot: int | None = None
    drop_older_below_hazard_shot: int | None = None


# Exclude ECRF and LH across all four devices so profiles are not confounded by ECRF aiming or rare LH heating
_NO_EC_OR_LH: tuple[tuple[str, float], ...] = (
    ("power_ec", 0.0),
    ("power_lh", 0.0),
)

# Study-side shot exclusions per device, applied by StoreWorkflow when building dataset_full/ds.zarr
DEVICE_SHOT_EXCLUSIONS: dict[str, DeviceShotExclusions] = {
    "cmod": DeviceShotExclusions(max_signal_si=_NO_EC_OR_LH),
    "mast": DeviceShotExclusions(max_signal_si=_NO_EC_OR_LH),
    "tcv": DeviceShotExclusions(max_signal_si=_NO_EC_OR_LH),
    "d3d": DeviceShotExclusions(
        excluded_shots=(
            # Anomalous IDA profiles
            206604,
            195122,
            206646,
            186574,
            178919,
            # Short L-H profile window held over most of the discharge
            186437,
            # Unusually low stored energy at high current (ramp-up terminations and one low-power L-mode)
            179188,
            206645,
            206658,
            206865,
            187068,
        ),
        max_signal_si=_NO_EC_OR_LH,
        # Exclude negative and near-zero triangularity discharges (positive-delta shots sit at >= 0.38)
        min_median_triangularity=0.08,
        # Prune older low-hazard discharges below pivot 187053 for a reverse-chronology test split
        # into the high-hazard regime without older low-hazard shots preceding the hot test discharges
        drop_older_below_hazard_shot=187053,
    ),
}


def _shots_exceeding_ceiling(ds: xr.Dataset, signal_name: str, ceiling_si: float) -> np.ndarray:
    """Return boolean mask over EPISODE_DIM where any finite sample of signal_name exceeds ceiling_si"""
    da_signal = ds[signal_name].transpose(EPISODE_DIM, TIME_DIM)
    values = da_signal.values
    mask_finite = np.isfinite(values)
    mask_above = mask_finite & (values > ceiling_si)
    return mask_above.any(axis=1)


def _shots_below_median_triangularity(ds: xr.Dataset, min_median: float) -> np.ndarray:
    """Return boolean mask over EPISODE_DIM where median mean triangularity is missing or below min_median"""
    da_upper = ds["triangularity_upper"].transpose(EPISODE_DIM, TIME_DIM)
    da_lower = ds["triangularity_lower"].transpose(EPISODE_DIM, TIME_DIM)
    delta_mean = 0.5 * (da_upper.values + da_lower.values)
    mask_finite = np.isfinite(delta_mean)
    has_finite = mask_finite.any(axis=1)
    mask_below = np.ones(delta_mean.shape[0], dtype=bool)
    if has_finite.any():
        median_delta = np.nanmedian(delta_mean[has_finite], axis=1)
        mask_below[has_finite] = median_delta < min_median
    return mask_below


def _compute_hazard_values(ds_surviving: xr.Dataset) -> np.ndarray:
    """Compute PTPS hazard values over EPISODE_DIM for surviving shots"""
    ds_scalars = ds_surviving[["energy_mhd", "ip"]].load()
    ds_working = convert_to_working_units(ds_scalars)
    ds_hazard = add_hazard(ds_working)
    return ds_hazard["hazard"].values


def _shots_below_hazard_by_order(
    shots_surviving: np.ndarray,
    hazard_values: np.ndarray,
    ref_shot: int,
    direction: Literal["newer", "older"],
) -> np.ndarray:
    """Return boolean mask over surviving shots on one side of ref_shot with PTPS hazard below ref_shot"""
    matches_ref = np.flatnonzero(shots_surviving == ref_shot)
    if matches_ref.size == 0:
        raise ValueError(f"Hazard reference shot {ref_shot} is absent from the surviving shots")
    idx_ref = int(matches_ref[0])
    ref_hazard = float(hazard_values[idx_ref])
    if not np.isfinite(ref_hazard):
        raise ValueError(f"Hazard reference shot {ref_shot} has a non-finite hazard")

    if direction == "newer":
        mask_side = shots_surviving > ref_shot
    elif direction == "older":
        mask_side = shots_surviving < ref_shot
    else:
        raise ValueError(f"Unsupported hazard comparison direction: {direction}")
    mask_lower = hazard_values < ref_hazard
    return mask_side & mask_lower


def apply_shot_exclusions(
    ds: xr.Dataset,
    exclusions: DeviceShotExclusions,
) -> tuple[xr.Dataset, dict[str, list[int]]]:
    """Drop shots matching the configured exclusions and return the filtered dataset with dropped shots per rule"""
    shots = ds[EPISODE_DIM].values
    n_shots = shots.size
    mask_keep = np.ones(n_shots, dtype=bool)
    dropped_by_rule: dict[str, list[int]] = {}

    if exclusions.excluded_shots:
        mask_explicit = np.isin(shots, exclusions.excluded_shots)
        shots_explicit = shots[mask_explicit].tolist()
        if shots_explicit:
            dropped_by_rule["excluded_shots"] = shots_explicit
        mask_keep &= ~mask_explicit

    for signal_name, ceiling_si in exclusions.max_signal_si:
        mask_exceeds = _shots_exceeding_ceiling(ds, signal_name, ceiling_si)
        shots_exceeds = shots[mask_exceeds].tolist()
        if shots_exceeds:
            dropped_by_rule[f"max_{signal_name}"] = shots_exceeds
        mask_keep &= ~mask_exceeds

    min_tri = exclusions.min_median_triangularity
    if min_tri is not None:
        mask_low_tri = _shots_below_median_triangularity(ds, min_tri)
        shots_low_tri = shots[mask_low_tri].tolist()
        if shots_low_tri:
            dropped_by_rule["min_median_triangularity"] = shots_low_tri
        mask_keep &= ~mask_low_tri

    ds_after_static = ds.isel({EPISODE_DIM: mask_keep})

    ref_newer = exclusions.drop_newer_below_hazard_shot
    ref_older = exclusions.drop_older_below_hazard_shot
    has_hazard_rule = ref_newer is not None or ref_older is not None
    if has_hazard_rule and ds_after_static.sizes[EPISODE_DIM] > 0:
        shots_surviving = ds_after_static[EPISODE_DIM].values
        hazard_values = _compute_hazard_values(ds_after_static)
        mask_drop_hazard = np.zeros(shots_surviving.size, dtype=bool)
        if ref_newer is not None:
            mask_newer_low = _shots_below_hazard_by_order(shots_surviving, hazard_values, ref_newer, "newer")
            shots_newer_low = shots_surviving[mask_newer_low].tolist()
            if shots_newer_low:
                dropped_by_rule[f"newer_below_hazard_{ref_newer}"] = shots_newer_low
            mask_drop_hazard |= mask_newer_low
        if ref_older is not None:
            mask_older_low = _shots_below_hazard_by_order(shots_surviving, hazard_values, ref_older, "older")
            shots_older_low = shots_surviving[mask_older_low].tolist()
            if shots_older_low:
                dropped_by_rule[f"older_below_hazard_{ref_older}"] = shots_older_low
            mask_drop_hazard |= mask_older_low
        mask_keep_after_hazard = ~mask_drop_hazard
        ds_filtered = ds_after_static.isel({EPISODE_DIM: mask_keep_after_hazard})
    else:
        ds_filtered = ds_after_static

    return ds_filtered, dropped_by_rule
