"""Builds one device's study store from its transport-validation-datasets store.

transport-validation-datasets (TVD) builds every device:
C-Mod and MAST up to a published store, TCV and DIII-D up to an internal one.
Each holds the shared schema, IMAS names in SI units on (shot, time_idx[, rho_tor_norm]) with time on (shot, time_idx),
already filtered and fitted, one contiguous 1 kHz segment per shot padded with NaN to the longest shot,
and the internal one also carries the raw readings and the equilibrium.
The build here is a lazy xarray pass: it selects the shared schema's signals (store_schema.STORE_SIGNALS),
trims each shot to its usable window from the first fresh equilibrium through the last fresh profile,
applies any study-side shot exclusions (shot_exclusions.DEVICE_SHOT_EXCLUSIONS),
cuts the time axis back to the longest shot and rechunks into ds.zarr.
General shot quality is the TVD store's responsibility,
and the studies convert units and take the ip and b0 magnitudes on load (signals.convert_to_working_units).
"""

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import dask.array as dask_array
import numpy as np
import xarray as xr
from loguru import logger
from transport_validation_datasets.dataset_utils import (
    episode_chunk_specs,
    write_rechunked_store,
)
from transport_validation_datasets.store_schema import STORE_SIGNALS

from transport_study import EPISODE_DIM, SEGMENT_LENGTH_TRAIN, TIME_COORD, TIME_DIM
from transport_study.datasets.plotting import (
    ds_profile_plot,
    ds_profile_time_plot,
    ds_summary_report,
    variable_stats,
)
from transport_study.datasets.shot_exclusions import (
    DEVICE_SHOT_EXCLUSIONS,
    DeviceShotExclusions,
    apply_shot_exclusions,
)

if TYPE_CHECKING:
    from collections.abc import Callable

# The study store's name under final_ds_dir, <name>.zarr
STUDY_STORE_NAME = "ds"
# The TVD fit mode whose stores hold one contiguous segment per shot, the windowed modes do not
CONTIGUOUS_FIT_MODE = "sample"
# Target chunk size of every variable in the written store
MB_PER_CHUNK = 100


def _trim_array_block(
    block: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    n_time_out: int,
) -> np.ndarray:
    """Left-align each episode slice [start, start + length) along axis 1 and NaN-pad to n_time_out"""
    out_shape = (block.shape[0], n_time_out, *block.shape[2:])
    result = np.full(out_shape, np.nan, dtype=block.dtype)
    starts_flat = starts.ravel()
    lengths_flat = lengths.ravel()
    for idx_shot in range(block.shape[0]):
        start = int(starts_flat[idx_shot])
        length = int(lengths_flat[idx_shot])
        if length > 0:
            result[idx_shot, :length] = block[idx_shot, start : start + length]
    return result


def _trim_data_array(
    da: xr.DataArray,
    starts: np.ndarray,
    lengths: np.ndarray,
    n_time_out: int,
) -> xr.DataArray:
    """Left-align and NaN-pad one floating DataArray carrying EPISODE_DIM and TIME_DIM"""
    if not np.issubdtype(da.dtype, np.floating):
        raise ValueError(f"Variable {da.name!r} has non-floating dtype {da.dtype}, cannot NaN-pad")
    trailing_dims = [dim for dim in da.dims if dim not in (EPISODE_DIM, TIME_DIM)]
    ordered_dims = (EPISODE_DIM, TIME_DIM, *trailing_dims)
    da_ordered = da.transpose(*ordered_dims)
    if da_ordered.chunks is not None:
        da_single_time = da_ordered.chunk({TIME_DIM: -1})
        data_dask = da_single_time.data
        episode_chunks = data_dask.chunks[0]
        trailing_ones = (1,) * (da_ordered.ndim - 1)
        param_shape = (starts.size, *trailing_ones)
        param_chunks = (episode_chunks, *trailing_ones)
        starts_shaped = starts.reshape(param_shape)
        lengths_shaped = lengths.reshape(param_shape)
        starts_dask = dask_array.from_array(starts_shaped, chunks=param_chunks)
        lengths_dask = dask_array.from_array(lengths_shaped, chunks=param_chunks)
        out_chunks = (episode_chunks, (n_time_out,), *data_dask.chunks[2:])
        trimmed_data = dask_array.map_blocks(
            _trim_array_block,
            data_dask,
            starts_dask,
            lengths_dask,
            n_time_out=n_time_out,
            chunks=out_chunks,
            dtype=data_dask.dtype,
        )
    else:
        trimmed_data = _trim_array_block(da_ordered.values, starts, lengths, n_time_out)
    coords_out = {name: coord for name, coord in da_ordered.coords.items() if TIME_DIM not in coord.dims}
    da_trimmed = xr.DataArray(trimmed_data, dims=ordered_dims, coords=coords_out, attrs=dict(da.attrs))
    return da_trimmed.transpose(*da.dims)


def trim_to_usable_window(
    ds: xr.Dataset,
    min_steps: int = SEGMENT_LENGTH_TRAIN,
) -> tuple[xr.Dataset, list[int]]:
    """Keep each shot from its first fresh equilibrium through its last fresh profile, left-aligned on TIME_DIM

    Drop shots that lack a fresh equilibrium, lack a fresh profile,
    or keep fewer than min_steps steps between their first fresh equilibrium and last fresh profile,
    returning the trimmed dataset and the list of dropped shot numbers.
    """
    if min_steps < 1:
        raise ValueError(f"min_steps must be at least 1, got {min_steps}")
    shots = ds[EPISODE_DIM].values
    n_time = ds.sizes[TIME_DIM]
    if n_time == 0 or shots.size == 0:
        return ds.isel({EPISODE_DIM: slice(0, 0)}), shots.tolist()

    da_fresh_eq = ds["fresh_equilibrium"].transpose(EPISODE_DIM, TIME_DIM)
    da_fresh_prof = ds["fresh_profile"].transpose(EPISODE_DIM, TIME_DIM)
    fresh_eq = da_fresh_eq.values
    fresh_prof = da_fresh_prof.values
    mask_fresh_eq = fresh_eq == 1
    mask_fresh_prof = fresh_prof == 1
    has_fresh_eq = mask_fresh_eq.any(axis=1)
    has_fresh_prof = mask_fresh_prof.any(axis=1)
    idx_first_eq = np.argmax(mask_fresh_eq, axis=1)
    mask_fresh_prof_rev = mask_fresh_prof[:, ::-1]
    idx_last_prof = n_time - 1 - np.argmax(mask_fresh_prof_rev, axis=1)
    raw_lengths = idx_last_prof - idx_first_eq + 1
    mask_usable = has_fresh_eq & has_fresh_prof & (raw_lengths >= min_steps)

    dropped_shots = shots[~mask_usable].tolist()
    if not mask_usable.any():
        return ds.isel({EPISODE_DIM: slice(0, 0)}), dropped_shots

    ds_kept = ds.isel({EPISODE_DIM: mask_usable})
    starts = idx_first_eq[mask_usable].astype(np.intp)
    ends = idx_last_prof[mask_usable].astype(np.intp)
    lengths = ends - starts + 1
    max_length = lengths.max()
    n_time_out = int(max_length)

    mask_finite_eq = np.isfinite(fresh_eq)
    steps_before = mask_finite_eq.sum()
    n_steps_before = int(steps_before)
    steps_after = lengths.sum()
    n_steps_after = int(steps_after)
    frac_cut = 1.0 - n_steps_after / n_steps_before if n_steps_before > 0 else 0.0
    logger.info(f"Usable-window trim kept {n_steps_after} of {n_steps_before} timeslices ({100.0 * frac_cut:.2f}% trimmed)")

    trimmed_vars = {}
    for name, da in ds_kept.data_vars.items():
        if TIME_DIM in da.dims and EPISODE_DIM not in da.dims:
            raise ValueError(f"Data variable {name!r} carries {TIME_DIM} without {EPISODE_DIM}, cannot trim per shot")
        if EPISODE_DIM in da.dims and TIME_DIM in da.dims:
            trimmed_vars[name] = _trim_data_array(da, starts, lengths, n_time_out)
        else:
            trimmed_vars[name] = da

    coords_out = {}
    for name, coord in ds_kept.coords.items():
        if name == TIME_DIM:
            time_ordinals = np.arange(n_time_out, dtype=coord.dtype)
            coords_out[TIME_DIM] = (TIME_DIM, time_ordinals)
        elif TIME_DIM in coord.dims:
            if EPISODE_DIM not in coord.dims:
                raise ValueError(f"Coordinate {name!r} carries {TIME_DIM} without {EPISODE_DIM}, cannot trim per shot")
            coords_out[name] = _trim_data_array(coord, starts, lengths, n_time_out)
        else:
            coords_out[name] = coord

    ds_trimmed = xr.Dataset(trimmed_vars, coords=coords_out, attrs=dict(ds_kept.attrs))
    return ds_trimmed, dropped_shots


class StoreWorkflow:
    """One device's study store, built from a TVD published or internal store."""

    def __init__(
        self,
        ds_name: str,
        data_assembly_dir: Path | str,
        source_store_path: Path | str,
        max_num_shots: int | None = None,
        device: str | None = None,
        exclusions: DeviceShotExclusions | None = None,
        min_usable_steps: int = SEGMENT_LENGTH_TRAIN,
    ):
        """
        Parameters
        ----------
        ds_name : str
            Name of the dataset, the directory under data_assembly_dir the store is written to
        data_assembly_dir : Path | str
            Directory the store is written under
        source_store_path : Path | str
            The TVD Zarr store to read, <ds>_published.zarr or <ds>_internal.zarr
        max_num_shots : int | None
            Maximum number of shots to process (for testing). If None, process all shots.
        device : str | None
            Device key used to look up DEVICE_SHOT_EXCLUSIONS when exclusions is None
        exclusions : DeviceShotExclusions | None
            Explicit study-side shot exclusion rules, overriding DEVICE_SHOT_EXCLUSIONS
        min_usable_steps : int
            Minimum kept length in 1 ms steps after usable-window trimming
        """
        self.ds_name = ds_name
        self.data_assembly_dir = Path(data_assembly_dir)
        self.source_store_path = Path(source_store_path)
        self.max_num_shots = max_num_shots
        self.device = device
        self.min_usable_steps = min_usable_steps
        if exclusions is not None:
            self.exclusions: DeviceShotExclusions | None = exclusions
        elif device is not None:
            if device not in DEVICE_SHOT_EXCLUSIONS:
                known = sorted(DEVICE_SHOT_EXCLUSIONS)
                raise ValueError(f"Unknown device {device!r} for shot exclusions, expected one of {known}")
            self.exclusions = DEVICE_SHOT_EXCLUSIONS[device]
        else:
            self.exclusions = None
        dataset_dir_name = "dataset_full" if max_num_shots is None else f"dataset_{max_num_shots}"
        self.final_ds_dir = self.data_assembly_dir / ds_name / dataset_dir_name

    @property
    def study_store_path(self) -> Path:
        """Path of the Zarr store this workflow writes."""
        return self.final_ds_dir / f"{STUDY_STORE_NAME}.zarr"

    @property
    def partial_store_path(self) -> Path:
        """Where the store is written before it is complete, so a crashed run leaves nothing at study_store_path."""
        return self.final_ds_dir / f"{STUDY_STORE_NAME}.partial.zarr"

    def select_source(self) -> xr.Dataset:
        """Select study signals and times, trim to the usable fresh window, apply exclusions, and cut padding"""
        ds_store = xr.open_zarr(self.source_store_path)
        fit_mode = ds_store.attrs.get("fit_mode")
        if fit_mode != CONTIGUOUS_FIT_MODE:
            raise ValueError(
                f"{self.source_store_path} has fit_mode {fit_mode!r}, only {CONTIGUOUS_FIT_MODE!r} stores are one contiguous segment per shot"
            )
        ds_selected = ds_store[[*STORE_SIGNALS, TIME_COORD]]
        # time is written as a data variable, the store writer keeps only the index coordinates in memory.
        # The source encoding would still list it as a coordinate on read-back, so it goes
        if TIME_COORD in ds_selected.coords:
            ds_selected = ds_selected.reset_coords(TIME_COORD)
        for variable in ds_selected.variables.values():
            variable.encoding.pop("coordinates", None)

        n_shots_before_trim = ds_selected.sizes[EPISODE_DIM]
        ds_selected, dropped_unusable = trim_to_usable_window(ds_selected, min_steps=self.min_usable_steps)
        if dropped_unusable:
            logger.info(
                f"Usable-window trim dropped {len(dropped_unusable)} of {n_shots_before_trim} shots "
                f"shorter than {self.min_usable_steps} steps or without a [first fresh_equilibrium, last fresh_profile] segment: "
                f"{dropped_unusable}"
            )
        if ds_selected.sizes[EPISODE_DIM] == 0:
            raise ValueError(f"No shots remain in {self.source_store_path} after usable-window trim")

        if self.exclusions is not None:
            n_before = ds_selected.sizes[EPISODE_DIM]
            ds_selected, dropped_by_rule = apply_shot_exclusions(ds_selected, self.exclusions)
            n_after = ds_selected.sizes[EPISODE_DIM]
            if dropped_by_rule:
                logger.info(f"Study-side shot exclusions kept {n_after} of {n_before} shots")
                for rule_name, dropped_shots in dropped_by_rule.items():
                    logger.info(f"  {rule_name}: dropped {len(dropped_shots)} shots {dropped_shots}")
            if n_after == 0:
                raise ValueError(f"No shots remain in {self.source_store_path} after study-side exclusions")
        ds_selected = ds_selected.isel({EPISODE_DIM: slice(0, self.max_num_shots)})
        if ds_selected.sizes[EPISODE_DIM] == 0:
            raise ValueError(f"No shots selected from {self.source_store_path} (max_num_shots={self.max_num_shots})")
        # Every shot is padded with NaN times to the longest shot of the source store
        mask_time_present = ds_selected[TIME_COORD].notnull()
        shot_lengths = mask_time_present.sum(TIME_DIM)
        max_shot_length = shot_lengths.max()
        n_time_longest = int(max_shot_length)
        return ds_selected.isel({TIME_DIM: slice(0, n_time_longest)})

    def write_store(self, ds_selected: xr.Dataset) -> None:
        """Write the selection to the partial store, check its shot count, then move it into place."""
        if self.partial_store_path.exists():
            logger.warning(f"Removing the partial store of an earlier run at {self.partial_store_path}")
            shutil.rmtree(self.partial_store_path)
        chunk_specs = episode_chunk_specs(ds_selected, EPISODE_DIM, mb_per_chunk=MB_PER_CHUNK)
        write_rechunked_store(ds_selected, self.partial_store_path, EPISODE_DIM, chunk_specs)
        n_shots_source = ds_selected.sizes[EPISODE_DIM]
        n_shots_written = xr.open_zarr(self.partial_store_path).sizes[EPISODE_DIM]
        if n_shots_written != n_shots_source:
            raise RuntimeError(f"Wrote {n_shots_written} shots to {self.partial_store_path}, the source selection has {n_shots_source}")
        self.partial_store_path.rename(self.study_store_path)

    def log_ds_details(self, ds: xr.Dataset):
        logger.info(f"Final dataset dimensions: {ds.dims}")
        logger.info(f"Final dataset variables: {list(ds.data_vars)}")
        # The extreme shot of every variable points at outliers the processing let through
        for name, stats in variable_stats(ds).items():
            logger.info(f"Stats for {name}")
            logger.info(f"  Max is {stats['max']:.6g} at shot {stats['shot_max']}")
            logger.info(f"  Min is {stats['min']:.6g} at shot {stats['shot_min']}")
            logger.info(f"  Mean is {stats['mean']:.6g}")
            logger.info(f"  Std is {stats['std']:.6g}")

    def plot_store(self) -> None:
        """Diagnostic plots of the written store, each logged with its traceback when it fails."""
        plots: list[tuple[Callable[..., None], Path, str]] = [
            (ds_profile_time_plot, self.final_ds_dir / "time_traces", f"{self.ds_name.upper()} Dataset Time Traces"),
            (ds_profile_plot, self.final_ds_dir / "profile_traces", f"{self.ds_name.upper()} Dataset Profile Traces"),
            (ds_summary_report, self.final_ds_dir / "summary_report.pdf", f"{self.ds_name.upper()} Dataset"),
        ]
        for plot_fn, out_path, title in plots:
            try:
                plot_fn(self.study_store_path, out_path, title=title)
            except Exception:
                logger.opt(exception=True).error(f"{plot_fn.__name__} failed for {self.study_store_path}")

    def run_processed_data_workflow(self):
        """Build the study store, then log and plot it."""
        if self.study_store_path.exists():
            logger.info(f"Dataset already exists at {self.study_store_path}, skipping processing.")
            return

        ds_selected = self.select_source()
        logger.info(f"Writing {ds_selected.sizes[EPISODE_DIM]} shots of {self.source_store_path} to {self.study_store_path}")
        self.final_ds_dir.mkdir(parents=True, exist_ok=True)
        self.write_store(ds_selected)
        logger.info(f"Saved the study store to {self.study_store_path}")

        ds = xr.open_zarr(self.study_store_path)
        self.log_ds_details(ds)
        self.plot_store()
