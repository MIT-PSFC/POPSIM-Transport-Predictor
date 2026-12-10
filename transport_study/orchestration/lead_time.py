"""Windows of the lead-time metric.

A window restarts a model at a measured timeslice of a test shot and rolls it out over the steps that follow,
so every later measured timeslice inside the window scores the rollout at its lead time from the restart.
The windows are cut from the whole-shot samples of a test dataloader and carry what popsim attaches to a training segment:
the measured steps before the start as the history, and epsilon-padded times past the end of the shot.

The evaluation runs the model of every seed on the windows, a batch at a time,
and scores each pair of a start and a later measured timeslice beside persistence, the measurement at the start held over the window.
Only the sums of each window in each lead-time bin are kept (lead_time_window_sums),
which binned_lead_time_metrics reduces to the means over the pairs of each stage.
"""

from collections.abc import Callable

import numpy as np
import xarray as xr
from popsim.ml._types import TrainingMetadata
from popsim.ml.dataloading import (
    DEFAULT_HISTORY_DIM,
    HISTORY_VALID_VAR,
    HISTORY_VAR_SUFFIX,
    SEGMENT_INDEX_LEVEL,
    DataLoader,
    XarrayPreppedDataset,
    sample_history_variables,
)
from popsim.ml.eval import run_evals
from popsim.ml.utils import pad_time_with_epsilon_xr
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.config import config
from transport_study.modules.trb_utils import SEGMENT_LENGTH_TRAIN
from transport_study.orchestration.seed_results import SEED_DIM, seed_statistics
from transport_study.orchestration.study import real_timeslice_mask

# Steps of one window, twice the training segment, so the longest lead time is twice the horizon a model trained on
WINDOW_STEPS = 2 * SEGMENT_LENGTH_TRAIN

# Length of a training segment [ms], the rollout the models trained on
TRAINING_SEGMENT_MS = 1e3 * UNIFORM_TIMEBASE_DT * SEGMENT_LENGTH_TRAIN

# Per-window coordinate, the position of the start along the time axis of the whole-shot sample of its shot
WINDOW_START_COORD = "window_start_position"

_WINDOW_DIM = "window"

# Edges of the lead-time bins [ms].
# A bin holds the pairs whose lead time is at or above its low edge and below its high edge,
# so a pair under the first edge is in no bin, and the last edge is the window
LEAD_BIN_EDGES_MS = (20, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400)
# Dim of the lead-time bins, its coordinate the low edge of each bin [ms], beside the high edges in LEAD_BIN_HIGH_COORD
LEAD_BIN_DIM = "lead_bin"
LEAD_BIN_HIGH_COORD = "lead_bin_high_ms"

# Windows of one evaluated batch.
# Every batch is full, so a model compiles one shape, and 256 transport windows hold about 0.4 [GB]
WINDOWS_PER_BATCH = 256


def whole_shot_samples(test_dl: DataLoader) -> xr.Dataset:
    """Whole-shot samples of a test dataloader on a positional sample dim, every variable held as a numpy array.

    The levels of the sample index (the segment index and the shot) become plain coordinates.
    xarray cannot index a JAX-backed variable with an array of positions, and the loader holds some.
    """
    sample_dim = test_dl.metadata.sample_dim
    ds_loaded = test_dl.ds.load()
    ds_samples = ds_loaded.reset_index(sample_dim)
    numpy_coords = {}
    numpy_data_vars = {}
    for name, variable in ds_samples.variables.items():
        if name in ds_samples.indexes:
            continue
        numpy_values = np.asarray(variable.data)
        if name in ds_samples.coords:
            numpy_coords[name] = (variable.dims, numpy_values)
        else:
            numpy_data_vars[name] = (variable.dims, numpy_values)
    ds_numpy = ds_samples.assign(numpy_data_vars)
    return ds_numpy.assign_coords(numpy_coords)


def _measured_timeslice_mask(ds_samples: xr.Dataset, metadata: TrainingMetadata, fresh_var: str) -> xr.DataArray:
    """True on (sample, time) where a timeslice is a step of its shot and fresh_var is 1.

    The padded tail of a sample repeats the last timeslice, fresh_var included, and is no step of the shot.
    """
    time_dep_metadata = metadata.time_dep_metadata
    mask_real = real_timeslice_mask(ds_samples[time_dep_metadata.time_coord], time_dep_metadata.time_dim)
    mask_fresh = ds_samples[fresh_var] == 1
    mask_measured = mask_real & mask_fresh
    return mask_measured.transpose(metadata.sample_dim, time_dep_metadata.time_dim)


def window_starts(
    ds_shots: xr.Dataset, metadata: TrainingMetadata, fresh_var: str, window_steps: int, min_start_spacing_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample positions and time positions of the window starts of whole-shot samples, in shot order then time order.

    A start is a measured timeslice (a step of its shot where fresh_var is 1)
    with a later measured timeslice inside its window, without one the window would score nothing,
    at least min_start_spacing_steps after the start before it in its shot.
    """
    mask_measured = _measured_timeslice_mask(ds_shots, metadata, fresh_var).values
    n_times = mask_measured.shape[1]
    measured_counts = np.cumsum(mask_measured, axis=1)
    sample_positions = []
    start_positions = []
    for sample_position, mask_measured_shot in enumerate(mask_measured):
        last_start_position = -min_start_spacing_steps
        measured_positions = np.flatnonzero(mask_measured_shot)
        for start_position in measured_positions.tolist():
            if start_position - last_start_position < min_start_spacing_steps:
                continue
            window_last_position = min(start_position + window_steps - 1, n_times - 1)
            n_measured_after_start = (
                measured_counts[sample_position, window_last_position] - measured_counts[sample_position, start_position]
            )
            if n_measured_after_start > 0:
                last_start_position = start_position
                sample_positions.append(sample_position)
                start_positions.append(start_position)
    return np.array(sample_positions, dtype=int), np.array(start_positions, dtype=int)


def _cut_windows(
    ds_shots: xr.Dataset, metadata: TrainingMetadata, sample_positions: np.ndarray, start_positions: np.ndarray, window_steps: int
) -> xr.Dataset:
    """Cut one window of window_steps timeslices per start out of whole-shot samples, as samples a popsim dataloader takes.

    Window k holds the timeslices of sample sample_positions[k] from time position start_positions[k] on.
    popsim seeds the state of a sample from its first timeslice, so the model restarts from the measurement at the start.
    The history variables of the loader are those of the start: the steps of the shot before it,
    the first step repeated and marked invalid where the shot has no earlier one, as popsim attaches them to a training segment.
    A window that reaches past the end of its shot holds the forward-filled tail of the whole-shot sample,
    and one that reaches past the end of the time axis repeats the last timeslice.
    Both are padding by the rule of popsim (every padded time one time epsilon after the time before it),
    so the model holds its state there and real_timeslice_mask drops those timeslices.
    popsim moves the first time of every sample one time epsilon later, so the first time of a window is moved as that of a segment is,
    and twice at the first step of a shot, where the whole-shot sample holds a moved time already.
    The samples are keyed by a plain integer index and carry the shot and WINDOW_START_COORD.
    """
    time_dep_metadata = metadata.time_dep_metadata
    sample_dim, time_coord, time_dim = metadata.sample_dim, time_dep_metadata.time_coord, time_dep_metadata.time_dim
    n_times = ds_shots.sizes[time_dim]
    window_offsets = np.arange(window_steps)
    time_positions = start_positions[:, None] + window_offsets[None, :]
    time_positions_clipped = np.minimum(time_positions, n_times - 1)

    sample_indexer = xr.DataArray(sample_positions, dims=_WINDOW_DIM)
    time_indexer = xr.DataArray(time_positions_clipped, dims=(_WINDOW_DIM, time_dim))
    # The history of a whole-shot sample is that of the first step of its shot
    ds_shots_timeslices = ds_shots.drop_vars(time_dep_metadata.history_vars)
    ds_windows = ds_shots_timeslices.isel({sample_dim: sample_indexer, time_dim: time_indexer})
    ds_windows = ds_windows.rename({_WINDOW_DIM: sample_dim})
    ds_windows = ds_windows.drop_vars(SEGMENT_INDEX_LEVEL)

    # Repeated times past the end of the time axis become strictly increasing.
    # Of the times before them only the first of each window changes, by one time epsilon
    time_windows = ds_windows[time_coord].reset_coords(drop=True)
    time_padded = pad_time_with_epsilon_xr(time_windows, time_dim)
    time_padded_ordered = time_padded.transpose(sample_dim, time_dim)
    time_padded_values = np.asarray(time_padded_ordered.values)
    if time_padded_values.dtype != time_windows.dtype:
        # The padding is only read as padding in the dtype it was made in
        raise TypeError(f"Padding the window times changed their dtype from {time_windows.dtype} to {time_padded_values.dtype}")

    history_var_names = [name.removesuffix(HISTORY_VAR_SUFFIX) for name in time_dep_metadata.history_vars if name != HISTORY_VALID_VAR]
    history_variables = {}
    if history_var_names:
        history_variables = sample_history_variables(
            ds_episodes=ds_shots,
            history_vars=history_var_names,
            history_length=ds_shots.sizes[DEFAULT_HISTORY_DIM],
            episode_dim=sample_dim,
            time_dim=time_dim,
            sample_episode_positions=sample_positions,
            sample_start_positions=start_positions,
        )
    ds_windows = ds_windows.assign(history_variables)

    n_windows = len(start_positions)
    window_coords = {
        time_coord: ((sample_dim, time_dim), time_padded_values),
        sample_dim: np.arange(n_windows),
        WINDOW_START_COORD: (sample_dim, start_positions),
    }
    ds_windows = ds_windows.assign_coords(window_coords)
    return ds_windows.transpose(sample_dim, time_dim, ...)


def _scored_timeslice_mask(ds_windows: xr.Dataset, metadata: TrainingMetadata, fresh_var: str) -> xr.DataArray:
    """True on (sample, time) at the timeslices that score the rollout of each window: measured, and after the start.

    A scored timeslice and the start of its window are one pair of measured timeslices of a shot,
    and the time between them is the lead time of the prediction.
    """
    time_dim = metadata.time_dep_metadata.time_dim
    mask_measured = _measured_timeslice_mask(ds_windows, metadata, fresh_var)
    window_offsets = np.arange(ds_windows.sizes[time_dim])
    time_positions = xr.DataArray(window_offsets, dims=time_dim)
    mask_after_start = time_positions > 0
    return mask_measured & mask_after_start


def sample_devices(ds_samples: xr.Dataset, metadata: TrainingMetadata) -> xr.DataArray:
    """Device name of every sample on the sample dim, read from the ds_source_idx the timeslices of a sample carry"""
    sample_dim, time_dim = metadata.sample_dim, metadata.time_dep_metadata.time_dim
    source_idx = ds_samples["ds_source_idx"]
    source_idx_per_sample = source_idx.isel({time_dim: 0}) if time_dim in source_idx.dims else source_idx
    source_idx_values = np.broadcast_to(source_idx_per_sample.values, (ds_samples.sizes[sample_dim],))
    device_by_idx = {idx: device for device, idx in config.ds_source_to_idx.items()}
    devices = np.array([device_by_idx[int(idx)] for idx in source_idx_values], dtype=object)
    return xr.DataArray(devices, dims=sample_dim, coords={sample_dim: ds_samples[sample_dim].values})


def _held_start_predictions(ds_windows: xr.Dataset, signals: tuple[str, ...], metadata: TrainingMetadata) -> dict[str, xr.DataArray]:
    """Persistence prediction of each signal: the measurement at the start of every window, held over the window"""
    sample_dim, time_dim = metadata.sample_dim, metadata.time_dep_metadata.time_dim
    predictions = {}
    for signal in signals:
        measured = ds_windows[signal].transpose(sample_dim, time_dim, ...)
        measured_values = np.asarray(measured.values)
        start_values = measured_values[:, :1]
        held_values = np.broadcast_to(start_values, measured_values.shape)
        predictions[signal] = measured.copy(data=held_values)
    return predictions


def _lead_bin_positions(window_steps: int, lead_bin_edges_ms: tuple[int, ...]) -> np.ndarray:
    """Position of the lead-time bin of every timeslice of a window, -1 where the lead time is in no bin.

    The timeslice at position k of a window is k steps of the uniform timebase after the start.
    """
    step_ms = 1e3 * UNIFORM_TIMEBASE_DT
    edges_ms = np.array(lead_bin_edges_ms)
    edges_steps_exact = edges_ms / step_ms
    edges_steps = np.rint(edges_steps_exact).astype(int)
    lead_steps = np.arange(window_steps)
    bin_positions = np.searchsorted(edges_steps, lead_steps, side="right") - 1
    n_bins = len(lead_bin_edges_ms) - 1
    mask_binned = (bin_positions >= 0) & (bin_positions < n_bins)
    return np.where(mask_binned, bin_positions, -1)


def _window_bin_sums(values: np.ndarray, mask_scored: np.ndarray, bin_positions: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum and count of the finite values at the scored timeslices of every window in each of n_bins lead-time bins.

    values and mask_scored are on (windows, timeslices), bin_positions the _lead_bin_positions of the timeslices.
    Returns two (windows, bins) arrays.
    """
    bin_idxs = np.arange(n_bins)
    mask_bin_membership = bin_positions[:, None] == bin_idxs[None, :]
    bin_membership = mask_bin_membership.astype(float)
    mask_counted = mask_scored & np.isfinite(values)
    values_counted = np.where(mask_counted, values, 0.0)
    counts = mask_counted.astype(float)
    return values_counted @ bin_membership, counts @ bin_membership


def lead_time_window_sums(
    seed_models: dict[int, object],
    ds_shots: xr.Dataset,
    metadata: TrainingMetadata,
    sample_positions: np.ndarray,
    start_positions: np.ndarray,
    prediction_vars: dict[str, str],
    score_predictions: Callable[[dict[str, xr.DataArray], xr.Dataset], xr.Dataset],
    fresh_var: str,
    window_steps: int,
    lead_bin_edges_ms: tuple[int, ...],
    windows_per_batch: int,
) -> xr.Dataset:
    """Roll the model of every seed out over every window and sum the scores of each window in each lead-time bin.

    seed_models maps each seed to the model popsim evaluates (Trainer.eval_model).
    prediction_vars maps each scored signal to the output variable predicting it,
    and score_predictions(predictions, ds_windows) scores the predictions of the signals against the windows:
    a dataset with score and diverged (1 diverged, 0 not, NaN without a target) on (sample, time).
    Persistence is scored by the same function, on the measurement at the start of each window held over the window.
    The windows are cut and evaluated a batch of windows_per_batch at a time,
    a short last batch filled with repeats of its last window, which are left out of the sums.

    Returns, on (window, LEAD_BIN_DIM), with SEED_DIM for the model:
        - score_sum, score_count: the finite scores of the model (a diverged rollout scores NaN)
        - diverged_sum, diverged_count: the diverged flags of the model
        - persistence_sum, persistence_count: the finite scores of persistence
        - pair_count: the scored timeslices, each a pair with the start of its window
        - lead_ms_sum: their lead times [ms]
    """
    sample_dim, time_dim = metadata.sample_dim, metadata.time_dep_metadata.time_dim
    seeds = list(seed_models)
    n_windows = len(start_positions)
    n_bins = len(lead_bin_edges_ms) - 1
    bin_positions = _lead_bin_positions(window_steps, lead_bin_edges_ms)
    lead_times_ms = 1e3 * UNIFORM_TIMEBASE_DT * np.arange(window_steps)
    signals = tuple(prediction_vars)

    seed_shape = (n_windows, n_bins, len(seeds))
    window_shape = (n_windows, n_bins)
    sums = {name: np.zeros(seed_shape) for name in ("score_sum", "score_count", "diverged_sum", "diverged_count")}
    sums |= {name: np.zeros(window_shape) for name in ("persistence_sum", "persistence_count", "pair_count", "lead_ms_sum")}

    for batch_start in range(0, n_windows, windows_per_batch):
        batch_stop = min(batch_start + windows_per_batch, n_windows)
        n_batch_windows = batch_stop - batch_start
        batch_rows = slice(batch_start, batch_stop)
        window_idxs = np.arange(batch_start, batch_stop)
        fill_idxs = np.full(windows_per_batch - n_batch_windows, batch_stop - 1)
        batch_idxs = np.concatenate([window_idxs, fill_idxs])
        ds_windows = _cut_windows(ds_shots, metadata, sample_positions[batch_idxs], start_positions[batch_idxs], window_steps)

        mask_scored_windows = _scored_timeslice_mask(ds_windows, metadata, fresh_var).transpose(sample_dim, time_dim)
        mask_scored = mask_scored_windows.values[:n_batch_windows]
        lead_times_windows = np.broadcast_to(lead_times_ms, mask_scored.shape)
        lead_sums = _window_bin_sums(lead_times_windows, mask_scored, bin_positions, n_bins)
        sums["lead_ms_sum"][batch_rows], sums["pair_count"][batch_rows] = lead_sums

        held_predictions = _held_start_predictions(ds_windows, signals, metadata)
        persistence_scores = score_predictions(held_predictions, ds_windows)
        persistence_values = persistence_scores["score"].transpose(sample_dim, time_dim).values[:n_batch_windows]
        persistence_sums = _window_bin_sums(persistence_values, mask_scored, bin_positions, n_bins)
        sums["persistence_sum"][batch_rows], sums["persistence_count"][batch_rows] = persistence_sums

        windows_dataset = XarrayPreppedDataset(ds_windows, metadata)
        windows_dl = DataLoader(windows_dataset, batch_size=windows_per_batch, shuffle=False)
        for seed_position, model in enumerate(seed_models.values()):
            output_ds = run_evals(model, windows_dl).output_ds
            model_predictions = {signal: output_ds[output_var] for signal, output_var in prediction_vars.items()}
            model_scores = score_predictions(model_predictions, ds_windows)
            for name in ("score", "diverged"):
                model_values = model_scores[name].transpose(sample_dim, time_dim).values[:n_batch_windows]
                value_sums, value_counts = _window_bin_sums(model_values, mask_scored, bin_positions, n_bins)
                sums[f"{name}_sum"][batch_rows, :, seed_position] = value_sums
                sums[f"{name}_count"][batch_rows, :, seed_position] = value_counts

    data_vars = {}
    for name, values in sums.items():
        dims = (_WINDOW_DIM, LEAD_BIN_DIM, SEED_DIM) if values.ndim == 3 else (_WINDOW_DIM, LEAD_BIN_DIM)
        data_vars[name] = (dims, values)
    coords = {
        LEAD_BIN_DIM: list(lead_bin_edges_ms[:-1]),
        LEAD_BIN_HIGH_COORD: (LEAD_BIN_DIM, list(lead_bin_edges_ms[1:])),
        SEED_DIM: seeds,
    }
    return xr.Dataset(data_vars, coords=coords)


def binned_lead_time_metrics(ds_window_sums: xr.Dataset, window_stage_masks: dict[str, np.ndarray], best_seed: int) -> xr.Dataset:
    """Lead-time metrics of the windows of each stage: the means over every pair of a lead-time bin.

    ds_window_sums are the sums of lead_time_window_sums,
    and window_stage_masks maps each stage to the mask of the windows counted in it.
    Dims: stage and LEAD_BIN_DIM. A bin of a stage without a pair holds NaN beside a pair_count of 0.
        - score_mean and diverged_mean: the mean score and the diverged fraction of the model,
          one value per seed reduced by seed_statistics (the seed mean, _best, and _seed_std)
        - persistence_mean: the mean score of persistence, the same for every seed
        - pair_count and lead_ms_mean: the pairs and their mean lead time [ms]
    """
    stages = list(window_stage_masks)
    stage_mask_rows = [window_stage_masks[stage] for stage in stages]
    stage_membership = np.stack(stage_mask_rows).astype(float)

    stage_sums = {}
    for name, window_sums in ds_window_sums.data_vars.items():
        stage_values = np.tensordot(stage_membership, window_sums.values, axes=1)
        stage_sums[name] = xr.DataArray(stage_values, dims=("stage", *window_sums.dims[1:]))
    stage_coords = {"stage": stages, **{name: ds_window_sums[name] for name in (LEAD_BIN_DIM, LEAD_BIN_HIGH_COORD, SEED_DIM)}}
    ds_stage_sums = xr.Dataset(stage_sums, coords=stage_coords)

    # A count of 0 divides to NaN
    means = {}
    for name, count_name in (
        ("score", "score_count"),
        ("diverged", "diverged_count"),
        ("persistence", "persistence_count"),
        ("lead_ms", "pair_count"),
    ):
        counts = ds_stage_sums[count_name]
        counts_positive = counts.where(counts > 0)
        means[f"{name}_mean"] = ds_stage_sums[f"{name}_sum"] / counts_positive
    per_seed = xr.Dataset({"score_mean": means["score_mean"], "diverged_mean": means["diverged_mean"]})
    metrics_ds = seed_statistics(per_seed, best_seed)
    metrics_ds["persistence_mean"] = means["persistence_mean"]
    metrics_ds["pair_count"] = ds_stage_sums["pair_count"]
    metrics_ds["lead_ms_mean"] = means["lead_ms_mean"]
    return metrics_ds
