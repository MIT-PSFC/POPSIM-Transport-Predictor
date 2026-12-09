"""Case metrics shared by every study.

Each study's ANALYSIS_METRICS_MODULE scores the test timeslices of one case result file
and exports two names:
    METRIC_NAMES: the per-timeslice metrics it scores
    compute_case_timeslice_metrics(result_ds): a StagedTimesliceMetrics subclass holding them
Everything else lives here:
the per-timeslice records read off a result file (staged_result_records),
the nearest-time join back to the device datasets, the shot-stage labels, the per-stage aggregation,
the metric items (RESULT_METRIC_ITEMS), their per-case caches, and the collected metrics of a whole study.
Every metric keeps one value per seed (orchestration.seed_results),
and the per-stage aggregation reduces each case score to its best seed's, the seed mean and the seed std.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from typing import Any, ClassVar

import numpy as np
import xarray as xr
from loguru import logger

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.orchestration.seed_results import (
    BEST_SEED_ATTR,
    SEED_DIM,
    seed_statistics,
)
from transport_study.orchestration.stages import STAGE_AGG_NAMES, segment_stages
from transport_study.orchestration.study import (
    STAGE_ITEM,
    Study,
    real_timeslice_mask,
    write_netcdf_atomic,
)
from transport_study.signals import POWER_ADDITIONAL_MW

# Joined dataset timeslice must be within this of the result timeslice.
# Timebases are 1 kHz, so anything beyond half a sample is a bad join.
TIME_JOIN_TOLERANCE_S = 6e-4

# Result variable every test suite writes, 1 diverged, 0 not, and NaN without a target
DIVERGED_VAR = "error_diverged_ts"

# The StagedTimesliceMetrics fields every staged_result_records call fills
RECORD_FIELDS = ("shot", "ds_source", "time", "stage", "aux_heated", "seeds", "best_seed")


@dataclass
class StagedTimesliceMetrics:
    """Long-form per-timeslice metrics of one case, one record per valid test timeslice.

    Subclasses add one (records, seeds) array per metric, named METRIC_PREFIX + metric name,
    one column per seed in seeds.
    """

    METRIC_PREFIX: ClassVar[str]

    shot: np.ndarray
    ds_source: np.ndarray
    time: np.ndarray
    stage: np.ndarray
    aux_heated: np.ndarray
    seeds: np.ndarray
    best_seed: int

    @classmethod
    def from_records(cls, records: dict, metric_names: tuple[str, ...], **extra_fields):
        """The metrics of staged_result_records, metric_names becoming the METRIC_PREFIX fields."""
        base_fields = {name: records[name] for name in RECORD_FIELDS}
        metric_fields = {f"{cls.METRIC_PREFIX}{name}": records[name] for name in metric_names}
        return cls(**base_fields, **metric_fields, **extra_fields)

    def __len__(self) -> int:
        return len(self.shot)

    def stage_mask(self, stage: str) -> np.ndarray:
        if stage == "all":
            return np.ones(len(self), dtype=bool)
        if stage == "flattop_ohmic":
            return (self.stage == "flattop") & ~self.aux_heated
        if stage == "flattop_aux":
            return (self.stage == "flattop") & self.aux_heated
        return self.stage == stage

    def metric(self, name: str) -> np.ndarray:
        """One metric of every record of every seed, (records, seeds)."""
        return getattr(self, f"{self.METRIC_PREFIX}{name}")

    def best(self, name: str) -> np.ndarray:
        """One metric of every record of the best seed, the one whose predictions the case reports plot."""
        best_column = int(np.flatnonzero(self.seeds == self.best_seed)[0])
        return self.metric(name)[:, best_column]


def nearest_time_positions(dataset_time: np.ndarray, result_times: np.ndarray, shot, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Join result timeslices to a shot of a device dataset by nearest time.

    Returns the mask of result_times that joined within TIME_JOIN_TOLERANCE_S
    and the dataset positions of the joined ones.
    """
    dataset_positions = np.flatnonzero(np.isfinite(dataset_time))
    if len(dataset_positions) == 0:
        logger.warning(f"Shot {shot} has no finite times in the {device} dataset, skipping")
        return np.zeros(len(result_times), dtype=bool), np.array([], dtype=int)
    dataset_times_finite = dataset_time[dataset_positions]
    order = np.argsort(dataset_times_finite)
    sorted_times = dataset_times_finite[order]
    sorted_positions = dataset_positions[order]

    insert = np.searchsorted(sorted_times, result_times)
    insert = np.clip(insert, 1, len(sorted_times) - 1)
    left, right = sorted_times[insert - 1], sorted_times[insert]
    pick_right = np.abs(right - result_times) < np.abs(result_times - left)
    nearest_sorted = np.where(pick_right, insert, insert - 1)
    mask_joined = np.abs(sorted_times[nearest_sorted] - result_times) <= TIME_JOIN_TOLERANCE_S
    if not mask_joined.all():
        logger.warning(f"Shot {shot}: {np.sum(~mask_joined)} result timeslices had no dataset time within tolerance, dropping them")
    return mask_joined, sorted_positions[nearest_sorted[mask_joined]]


def shot_stages(shot_ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """segment_stages labels over every timeslice of one shot of a working-unit device dataset."""
    p_aux_MW = np.nan_to_num(shot_ds[POWER_ADDITIONAL_MW].values, nan=0.0)
    return segment_stages(shot_ds["ip_MA"].values, p_aux_MW)


def concat_records(chunks: list, dtype=None) -> np.ndarray:
    """Concatenated per-shot record arrays, an empty array of dtype (float by default) without any."""
    if not chunks:
        return np.array([], dtype=dtype if dtype is not None else float)
    return np.concatenate(chunks)


def staged_result_records(result_ds: xr.Dataset, device_dataset: Callable[[str], xr.Dataset], metric_vars: dict[str, str]) -> dict:
    """Per-timeslice records of one case result file, the shared part of the compute_case_timeslice_metrics of every study.

    device_dataset(device) is a working-unit device dataset with ip_MA, the auxiliary power and time,
    each result timeslice is joined to it by (shot, nearest time) for its stage label.
    metric_vars maps each metric name to the result variable it reads, NaN when a result file lacks it.
    A record is a timeslice that advances its shot's clock (the padded rollout tail would weight the shot end
    hundreds of times) and has a target, read off the best seed's DIVERGED_VAR.
    A diverged timeslice therefore stays a record, NaN in the errors and 1 in the diverged flag.

    Returns the RECORD_FIELDS, result_time_idx / device_time_idx (positions in the result file and the device dataset)
    and one (records, seeds) array per metric name.
    """
    seeds = result_ds[SEED_DIM].values
    best_seed = int(result_ds.attrs[BEST_SEED_ATTR])
    record_names = ("shot", "ds_source", "time", "stage", "aux_heated", "result_time_idx", "device_time_idx")
    chunks: dict[str, list] = {name: [] for name in (*record_names, *metric_vars)}

    for shot_pos, shot in enumerate(result_ds[EPISODE_DIM].values):
        shot_res = result_ds.isel({EPISODE_DIM: shot_pos})
        device = str(shot_res["ds_source"].values)
        device_ds = device_dataset(device)
        if shot not in device_ds[EPISODE_DIM].values:
            logger.warning(f"Shot {shot} not found in dataset for device {device}, skipping")
            continue
        shot_device = device_ds.sel({EPISODE_DIM: shot})

        res_time = shot_res[TIME_COORD].values
        diverged_best = shot_res[DIVERGED_VAR].sel({SEED_DIM: best_seed}).values
        mask_valid = real_timeslice_mask(shot_res[TIME_COORD]).values & np.isfinite(diverged_best)
        result_idxs = np.flatnonzero(mask_valid)
        if len(result_idxs) == 0:
            continue

        mask_joined, device_idxs = nearest_time_positions(shot_device[TIME_COORD].values, res_time[result_idxs], shot, device)
        result_idxs = result_idxs[mask_joined]
        if len(result_idxs) == 0:
            continue

        # Stage labels over the full shot, then picked at the joined timeslices
        stage_full, aux_full = shot_stages(shot_device)

        n = len(result_idxs)
        chunks["shot"].append(np.full(n, shot))
        chunks["ds_source"].append(np.full(n, device, dtype=object))
        chunks["time"].append(res_time[result_idxs])
        chunks["stage"].append(stage_full[device_idxs])
        chunks["aux_heated"].append(aux_full[device_idxs])
        chunks["result_time_idx"].append(result_idxs)
        chunks["device_time_idx"].append(device_idxs)
        for name, var in metric_vars.items():
            if var in shot_res:
                values = shot_res[var].transpose(TIME_DIM, SEED_DIM).values[result_idxs]
            else:
                values = np.full((n, len(seeds)), np.nan)
            chunks[name].append(values)

    records = {
        "shot": concat_records(chunks["shot"]),
        "ds_source": concat_records(chunks["ds_source"], dtype=object).astype(str),
        "time": concat_records(chunks["time"]),
        "stage": concat_records(chunks["stage"], dtype=object).astype(str),
        "aux_heated": concat_records(chunks["aux_heated"], dtype=bool),
        "result_time_idx": concat_records(chunks["result_time_idx"], dtype=int),
        "device_time_idx": concat_records(chunks["device_time_idx"], dtype=int),
        "seeds": seeds,
        "best_seed": best_seed,
    }
    for name in metric_vars:
        records[name] = np.concatenate(chunks[name]) if chunks[name] else np.full((0, len(seeds)), np.nan)
    return records


def aggregate_case_metrics(ts_metrics: StagedTimesliceMetrics, metric_names: tuple[str, ...]) -> xr.Dataset:
    """Reduce one case's per-timeslice metrics to per-stage statistics.

    Each stat (mean / std / med / count over the finite values of a stage's records) is computed per seed,
    one case score per seed,
    then reduced by seed_statistics to <metric>_<stat> (the seed mean), <metric>_<stat>_best and <metric>_<stat>_seed_std.
    Dims: stage (STAGE_AGG_NAMES).
    collect_metrics attaches the case-identifying coords, it knows the case_idx.
    """
    n_seeds = len(ts_metrics.seeds)
    per_seed_vars = {}
    for metric in metric_names:
        values = ts_metrics.metric(metric)
        stats = {stat: np.full((len(STAGE_AGG_NAMES), n_seeds), np.nan) for stat in ("mean", "std", "med", "count")}
        for stage_pos, stage in enumerate(STAGE_AGG_NAMES):
            stage_values = values[ts_metrics.stage_mask(stage)]
            for seed_pos in range(n_seeds):
                seed_values = stage_values[:, seed_pos]
                seed_values = seed_values[np.isfinite(seed_values)]
                stats["count"][stage_pos, seed_pos] = len(seed_values)
                if len(seed_values):
                    stats["mean"][stage_pos, seed_pos] = np.mean(seed_values)
                    stats["std"][stage_pos, seed_pos] = np.std(seed_values)
                    stats["med"][stage_pos, seed_pos] = np.median(seed_values)
        for stat, per_seed_values in stats.items():
            per_seed_vars[f"{metric}_{stat}"] = (("stage", SEED_DIM), per_seed_values)

    per_seed = xr.Dataset(per_seed_vars, coords={"stage": list(STAGE_AGG_NAMES), SEED_DIM: ts_metrics.seeds})
    return seed_statistics(per_seed, ts_metrics.best_seed)


def case_timeslice_metrics(study: Study, result_ds: xr.Dataset) -> StagedTimesliceMetrics:
    """Score the test timeslices of one case result file with the ANALYSIS_METRICS_MODULE of the study"""
    metrics_module = import_module(study.ANALYSIS_METRICS_MODULE)
    return metrics_module.compute_case_timeslice_metrics(result_ds)


def _stage_metrics(study: Study, case, ts_metrics: StagedTimesliceMetrics) -> xr.Dataset:
    """Per-stage statistics of every metric the study scores, the stage item (aggregate_case_metrics)"""
    metric_names = import_module(study.ANALYSIS_METRICS_MODULE).METRIC_NAMES
    return aggregate_case_metrics(ts_metrics, metric_names)


# A metric item is one dataset per case, computed alone and cached in a separate file (Study.metric_item_path),
# so an item added after a study trained is computed without retraining and without touching the other caches.
# Each item here reads the result file of the case: a function of (study, case, the per-timeslice scores of the result file),
# called by the analysis job of the case (case_analysis.compute_case_analysis) with at least one scored timeslice.
RESULT_METRIC_ITEMS: dict[str, Callable[[Study, Any, StagedTimesliceMetrics], xr.Dataset]] = {
    STAGE_ITEM: _stage_metrics,
}


def compute_missing_metric_items(study: Study, case, item_names: tuple[str, ...], ts_metrics: StagedTimesliceMetrics) -> None:
    """Compute and cache the metric items of one case that no cache holds yet (Study.cached_metric_item_path).

    ts_metrics are the per-timeslice scores of the result file of the case.
    Without a scored timeslice every missing item caches an empty dataset, so the work is not retried.
    """
    for item_name in item_names:
        if study.cached_metric_item_path(case, item_name) is not None:
            continue
        if len(ts_metrics) == 0:
            logger.warning(f"No valid test timeslices for case {case}, caching an empty {item_name} item")
            item_ds = xr.Dataset()
        else:
            compute_item = RESULT_METRIC_ITEMS[item_name]
            item_ds = compute_item(study, case, ts_metrics)
            logger.info(f"Computed the {item_name} item of case {case} ({len(ts_metrics)} timeslices)")
        write_netcdf_atomic(item_ds, study.metric_item_path(case, item_name))


def collect_metrics(study: Study, item_name: str) -> xr.Dataset:
    """One metric item of every case of the grid that holds it, written to Study.collected_metrics_path.

    Dims: case_idx and those of the item (stage for the stage item, see aggregate_case_metrics),
    case-identifying coords along case_idx as in collect_results.
    Reads the caches alone and computes nothing (case_analysis.compute_case_analysis fills them).
    The combined dataset is rebuilt and written on every call,
    so a partial file from an interrupted run never masks newly finished cases,
    and the file is deleted when no case holds the item.
    """
    collected_path = study.collected_metrics_path(item_name)
    results = []
    for case_idx, case in enumerate(study.cases):
        cache_path = study.cached_metric_item_path(case, item_name)
        if cache_path is None:
            continue
        case_ds = xr.load_dataset(cache_path)
        if not case_ds.data_vars:
            continue
        results.append(case_ds.assign_coords(study.case_coords(case_idx, case)))

    if not results:
        logger.warning(f"No case holds a {item_name} item with a scored timeslice, the collected {item_name} metrics are empty")
        collected_path.unlink(missing_ok=True)
        return xr.Dataset()

    # coords="different" stacks the per-case scalar coords (model_type, ...).
    # compat is pinned, the xarray default is changing to "override", which coords="different" rejects.
    metrics_ds = xr.concat(results, dim="case_idx", coords="different", compat="equals")
    write_netcdf_atomic(metrics_ds, collected_path)
    logger.info(f"Saved the collected {item_name} metrics to {collected_path}")
    return metrics_ds
