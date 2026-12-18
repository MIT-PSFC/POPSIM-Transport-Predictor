"""Stage-resolved metrics of power balance transfer study results (its ANALYSIS_METRICS_MODULE, see orchestration.case_metrics).

The result files carry per-timeslice absolute and relative errors (error_abs_ts / error_rel_ts)
and the diverged flag (error_diverged_ts) of every seed,
not where in the discharge each timeslice sits.
Each result timeslice is joined back to its device dataset by (shot, nearest time)
to pick up ip_MA and the auxiliary power for the shot-stage labels,
and the neutral beam and electron cyclotron powers for the shot subsets.
The stage means of the diverged metric are the fraction of timeslices whose prediction diverged
(non-finite or beyond trb_utils.DIVERGED_SCALAR_LIMIT), which the error metrics skip.

The per-shot errors in the result files are raw time integrals, so longer shots score worse at equal instantaneous error.
shot_time_averaged removes that duration confound and is what the case reports rank shots by.

The lead-time item (orchestration.case_metrics) restarts a case at fresh equilibrium timeslices of its test shots,
at most one per LEAD_TIME_START_SPACING_STEPS,
and scores the absolute stored energy error [MJ] of the rollout at every later one inside the window of LEAD_TIME_WINDOW_STEPS (orchestration.lead_time).
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import ClassVar

import numpy as np
import xarray as xr

from transport_study import TIME_COORD
from transport_study.config import config
from transport_study.modules.power_balance.models import MODEL_TYPES
from transport_study.modules.trb_utils import (
    SEGMENT_LENGTH_TRAIN,
    scalar_timeslice_errors,
)
from transport_study.orchestration.case_metrics import (
    DIVERGED_VAR,
    StagedTimesliceMetrics,
    staged_result_records,
)
from transport_study.orchestration.shot_subsets import SUBSET_POWERS_MW
from transport_study.signals import (
    POWER_ADDITIONAL_MW,
    convert_to_working_units,
    store_signals_for,
)

METRIC_NAMES = ("abs", "rel", "diverged")
METRIC_VARS = {"abs": "error_abs_ts", "rel": "error_rel_ts", "diverged": DIVERGED_VAR}
# What the stage labels and the heating flags of the shot subsets read
STAGE_SIGNALS = ["ip_MA", POWER_ADDITIONAL_MW, *SUBSET_POWERS_MW.values(), TIME_COORD]

# The lead-time item: the models that roll the stored energy out, never the p_oh and p_rad components
LEAD_TIME_MODEL_TYPES = MODEL_TYPES
# A window restarts at a timeslice with a new equilibrium reconstruction, which scores the stored energy
LEAD_TIME_FRESH_VAR = "fresh_equilibrium"
# The reconstructions come every step on some devices, one start per 20 [ms] keeps the windows of a test set in the tens of thousands
LEAD_TIME_START_SPACING_STEPS = 20
# Steps of one window, five training segments.
# The default segment of the long horizon method is as long, so its cases are scored up to the horizon they trained on
LEAD_TIME_WINDOW_STEPS = 5 * SEGMENT_LENGTH_TRAIN
# Edges of the lead-time bins [ms], the last one the window.
# A bin is at most 40 [ms] wide up to twice the training segment, and 100 [ms] wide past it
LEAD_TIME_BIN_EDGES_MS = (20, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 500, 600, 700, 800, 900, 1000)
LEAD_TIME_PREDICTION_VARS = {"energy_mhd_MJ": "output.energy_mhd_MJ_pred"}
LEAD_TIME_SCORE_LABEL = "Stored energy error [MJ]"


@cache
def load_stage_dataset(device: str) -> xr.Dataset:
    """Device dataset with only the signals the stage labels and the shot subsets need (STAGE_SIGNALS)"""
    ds_path = Path(config.dataset_paths[device])
    ds_store = xr.open_dataset(ds_path)
    store_signals = store_signals_for(STAGE_SIGNALS)
    ds_store_selected = ds_store[store_signals]
    ds = convert_to_working_units(ds_store_selected)
    return ds[STAGE_SIGNALS].load()


@dataclass
class CaseTimesliceMetrics(StagedTimesliceMetrics):
    """Valid test timeslices are clock-advancing (not a padded repeat of the final timeslice)
    with a target, joined to the device dataset."""

    METRIC_PREFIX: ClassVar[str] = "err_"

    err_abs: np.ndarray
    err_rel: np.ndarray
    err_diverged: np.ndarray


def compute_case_timeslice_metrics(result_ds: xr.Dataset) -> CaseTimesliceMetrics:
    """Stage-label every valid test timeslice of one case result file."""
    records = staged_result_records(result_ds, load_stage_dataset, METRIC_VARS)
    return CaseTimesliceMetrics.from_records(records, METRIC_NAMES)


def lead_time_scores(predictions: dict[str, xr.DataArray], ds_windows: xr.Dataset, metadata, loss_config: dict) -> xr.Dataset:
    """Absolute error [MJ] and diverged flag of the stored energy predicted over lead-time windows (trb_utils.scalar_timeslice_errors)"""
    ds_errors = scalar_timeslice_errors(predictions["energy_mhd_MJ"], ds_windows["energy_mhd_MJ"], "energy_mhd_MJ")
    return xr.Dataset({"score": ds_errors["error_abs_ts"], "diverged": ds_errors["error_diverged_ts"]})


def shot_time_averaged(ts_metrics: StagedTimesliceMetrics, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-shot time average of one metric of the best seed, the duration-free shot ranking metric.

    Returns:
        (shots, averages, n_ts): unique shots with the mean of the metric over each shot's finite timeslices,
        and how many timeslices contributed. Shots without one get NaN.
    """
    values = ts_metrics.best(name)
    shots = np.unique(ts_metrics.shot)
    averages = np.full(len(shots), np.nan)
    n_ts = np.zeros(len(shots), dtype=int)
    for i, shot in enumerate(shots):
        shot_values = values[ts_metrics.shot == shot]
        finite_values = shot_values[np.isfinite(shot_values)]
        n_ts[i] = len(finite_values)
        if n_ts[i] > 0:
            averages[i] = float(np.mean(finite_values))
    return shots, averages, n_ts
