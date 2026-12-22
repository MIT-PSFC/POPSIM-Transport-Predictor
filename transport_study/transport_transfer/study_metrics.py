"""Stage-resolved metrics of transport transfer study results (its ANALYSIS_METRICS_MODULE, see orchestration.case_metrics).

The cases are scored the way their checkpoints were selected:
combined is the validation chi per fresh test timeslice (value chi + gradient_weight x gradient chi, summed over ne and Te,
written by the shared profile test suite as error_chi_ts), value and grad its two parts.
The power balance metrics ride along, abs and rel the plain profile errors and diverged the non-finite rollout flag.
Stale (forward-filled) timeslices are NaN in every error and still count in diverged, as in the validation penalty.
The power_balance / p_oh / p_rad prereq cases write scalar result files without chi, which reads as NaN.

The lead-time item (orchestration.case_metrics) restarts a case at the fresh profile timeslices of its test shots
and scores the same chi of the rollout at every later one inside the window of LEAD_TIME_WINDOW_STEPS.
"""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from transport_study.modules.profile_predictor.trb import (
    profile_on_radial_dim,
    profile_timeslice_errors,
)
from transport_study.modules.transport_predictor.models import MODEL_TYPES
from transport_study.modules.trb_utils import SEGMENT_LENGTH_TRAIN
from transport_study.orchestration.case_metrics import staged_result_records
from transport_study.orchestration.lead_time import sample_devices
from transport_study.power_balance_transfer import (
    study_metrics as power_balance_metrics,
)

METRIC_NAMES = ("combined", "value", "grad", *power_balance_metrics.METRIC_NAMES)
METRIC_VARS = {
    "combined": "error_chi_ts",
    "value": "error_chi_value_ts",
    "grad": "error_chi_grad_ts",
    **power_balance_metrics.METRIC_VARS,
}


# The lead-time item: the models of the case grid, never the power_balance / profile / p_oh / p_rad prereq types
LEAD_TIME_MODEL_TYPES = MODEL_TYPES
# A window restarts at a timeslice with a new profile measurement, and every one with a later measurement inside its window is a start
LEAD_TIME_FRESH_VAR = "fresh_profile"
LEAD_TIME_START_SPACING_STEPS = 1
# Steps of one window, twice the base training segment.
# The longest lead time is then twice the horizon a model trained on, under every horizon method but long
LEAD_TIME_WINDOW_STEPS = 2 * SEGMENT_LENGTH_TRAIN
# Edges of the lead-time bins [ms], the last one the window
LEAD_TIME_BIN_EDGES_MS = (20, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400)
LEAD_TIME_PREDICTION_VARS = {"n_e_1e20": "output.ne", "t_e_keV": "output.te"}
LEAD_TIME_SCORE_LABEL = "Chi (value + gradient)"


@dataclass
class CaseTimesliceMetrics(power_balance_metrics.CaseTimesliceMetrics):
    """The power balance metrics plus the chi of the validation loss, so the power balance report helpers apply."""

    err_combined: np.ndarray
    err_value: np.ndarray
    err_grad: np.ndarray


def compute_case_timeslice_metrics(result_ds: xr.Dataset) -> CaseTimesliceMetrics:
    """Stage-label every valid test timeslice of one case result file."""
    # Looked up at call time, the stage dataset is the power balance one
    records = staged_result_records(result_ds, power_balance_metrics.load_stage_dataset, METRIC_VARS)
    return CaseTimesliceMetrics.from_records(records, METRIC_NAMES)


def lead_time_scores(predictions: dict[str, xr.DataArray], ds_windows: xr.Dataset, metadata, loss_config: dict) -> xr.Dataset:
    """Validation chi and diverged flag of the profiles predicted over lead-time windows (profile_timeslice_errors)"""
    radial_predictions = {channel: profile_on_radial_dim(prediction, ds_windows[channel]) for channel, prediction in predictions.items()}
    window_devices = sample_devices(ds_windows, metadata)
    ds_errors = profile_timeslice_errors(radial_predictions, ds_windows, window_devices, loss_config, fresh_only=True)
    return xr.Dataset({"score": ds_errors["error_chi_ts"], "diverged": ds_errors["error_diverged_ts"]})
