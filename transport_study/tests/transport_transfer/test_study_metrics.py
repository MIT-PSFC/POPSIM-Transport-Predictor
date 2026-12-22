"""Lead-time scores of the transport study: the validation chi of predicted windows.

The windows are samples on (sample, time, rho) as a dataloader holds them,
and the same predictions arranged as whole shots go through the test suite of the study, which writes the chi of every timeslice.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from transport_study import EPISODE_DIM, RADIAL_DIM, TIME_COORD, TIME_DIM
from transport_study.config import StudyConfig, load_config
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.modules.trb_utils import CHI_ERROR_VARS, GRAD_RHO_MAX
from transport_study.orchestration.lead_time import _held_start_predictions
from transport_study.transport_transfer.study_metrics import (
    LEAD_TIME_PREDICTION_VARS,
    lead_time_scores,
)

RHO = np.linspace(0.0, 1.0, 11)
SHOTS = [101, 102, 103]
DEVICES = ["cmod", "mast", "mast"]
N_TIME = 6
SAMPLE_DIM = "sample"
WINDOW_TIME_DIM = f"{TIME_DIM}_input"
ERROR_VARS = [error_var for channel_error_vars in CHI_ERROR_VARS.values() for error_var in channel_error_vars]
# A different floor for every device and error bar, so a floor of the wrong device changes the chi
LOSS_CONFIG = {
    "gradient_weight": 0.3,
    "chi_sigma_floors": {
        "cmod": {error_var: 0.01 * (position + 1) for position, error_var in enumerate(ERROR_VARS)},
        "mast": {error_var: 0.05 * (position + 1) for position, error_var in enumerate(ERROR_VARS)},
    },
}
METADATA = SimpleNamespace(sample_dim=SAMPLE_DIM, time_dep_metadata=SimpleNamespace(time_dim=WINDOW_TIME_DIM))


def _load_devices_config() -> None:
    """Global config naming the devices of DEVICES, whose ds_source_idx the windows carry"""
    dataset_paths = {device: Path(f"path/to/{device}") for device in sorted(set(DEVICES))}
    load_config(StudyConfig(study_name="test-transport-lead-time", dataset_paths=dataset_paths, target_device="mast"))


def _measured_shots(rng: np.random.Generator) -> xr.Dataset:
    """Measured profiles of SHOTS on (shot, time, rho) with their error bars and gradients, some timeslices stale"""
    shape = (len(SHOTS), N_TIME, RHO.size)
    dims_profile = (EPISODE_DIM, TIME_DIM, RADIAL_DIM)
    dims_time = (EPISODE_DIM, TIME_DIM)
    data_vars = {
        "n_e_1e20": (dims_profile, rng.uniform(0.5, 2.0, shape)),
        "t_e_keV": (dims_profile, rng.uniform(0.5, 4.0, shape)),
        "n_e_1e20_gradient": (dims_profile, rng.normal(0.0, 2.0, shape)),
        "t_e_keV_gradient": (dims_profile, rng.normal(0.0, 3.0, shape)),
        **{error_var: (dims_profile, rng.uniform(0.0, 0.2, shape)) for error_var in ERROR_VARS},
        "fresh_profile": (dims_time, np.tile([1.0, 1.0, 0.0, 1.0, 0.0, 1.0], (len(SHOTS), 1))),
    }
    times = np.tile(1e-3 * np.arange(N_TIME), (len(SHOTS), 1))
    coords = {EPISODE_DIM: SHOTS, TIME_DIM: np.arange(N_TIME), RADIAL_DIM: RHO, TIME_COORD: (dims_time, times)}
    ds = xr.Dataset(data_vars, coords=coords)
    return ds.assign_coords(ds_source=(EPISODE_DIM, DEVICES))


def _as_windows(ds_shots: xr.Dataset) -> xr.Dataset:
    """Return the shots as the samples of a time-dependent dataloader: a positional sample dim, its time dim, and ds_source_idx"""
    device_idxs = {"cmod": 0, "mast": 1}
    source_idx = np.array([[device_idxs[device]] * N_TIME for device in DEVICES])
    ds_windows = ds_shots.drop_vars("ds_source").rename({EPISODE_DIM: SAMPLE_DIM, TIME_DIM: WINDOW_TIME_DIM})
    ds_windows = ds_windows.assign_coords({SAMPLE_DIM: np.arange(len(SHOTS))})
    return ds_windows.assign(ds_source_idx=((SAMPLE_DIM, WINDOW_TIME_DIM), source_idx))


def test_window_chi_equals_whole_shot_suite_chi():
    """Predictions scored as windows give the chi and the diverged flag the test suite writes for them as whole shots.

    One profile holds a NaN and another a value beyond the diverged limit.
    """
    _load_devices_config()
    rng = np.random.default_rng(0)
    ds_shots = _measured_shots(rng)
    ne_pred = ds_shots["n_e_1e20"].values + rng.normal(0.0, 0.2, ds_shots["n_e_1e20"].shape)
    te_pred = ds_shots["t_e_keV"].values + rng.normal(0.0, 0.4, ds_shots["t_e_keV"].shape)
    ne_pred[0, 1, 3] = np.nan
    te_pred[1, 3, 5] = 1e6

    # The whole-shot suite reads the samples of popsim, stacked over (shot, time)
    stack = {"sample": (EPISODE_DIM, TIME_DIM)}
    dims_output = (EPISODE_DIM, TIME_DIM, "output_extra_dim_0")
    output_coords = {name: ds_shots[name] for name in (EPISODE_DIM, TIME_DIM, TIME_COORD)}
    output_shots = xr.Dataset({"output.ne": (dims_output, ne_pred), "output.te": (dims_output, te_pred)}, coords=output_coords)
    eval_data = SimpleNamespace(input_ds=ds_shots.stack(stack), output_ds=output_shots.stack(stack))
    suite_config = {"result_path": "unused", "loss_config": LOSS_CONFIG}
    ds_suite = TransportPredictorTRB.get_test_eval_suite(suite_config)["study_results"](eval_data)

    ds_windows = _as_windows(ds_shots)
    dims_window_output = (SAMPLE_DIM, WINDOW_TIME_DIM, "output_extra_dim_0")
    window_predictions = {
        "n_e_1e20": xr.DataArray(ne_pred, dims=dims_window_output),
        "t_e_keV": xr.DataArray(te_pred, dims=dims_window_output),
    }
    ds_scores = lead_time_scores(window_predictions, ds_windows, METADATA, LOSS_CONFIG)

    suite_chi = ds_suite["error_chi_ts"].transpose(EPISODE_DIM, TIME_DIM).values
    suite_diverged = ds_suite["error_diverged_ts"].transpose(EPISODE_DIM, TIME_DIM).values
    window_chi = ds_scores["score"].transpose(SAMPLE_DIM, WINDOW_TIME_DIM).values
    window_diverged = ds_scores["diverged"].transpose(SAMPLE_DIM, WINDOW_TIME_DIM).values
    # Stale and diverged timeslices are NaN in both
    assert np.isfinite(suite_chi).sum() == 3 * 4 - 2
    np.testing.assert_allclose(window_chi, suite_chi, rtol=1e-10)
    np.testing.assert_array_equal(window_diverged, suite_diverged)
    assert window_diverged.sum() == 2


def test_persistence_scores_zero_at_start_and_profile_change_after():
    """Persistence holds the profile of the start: chi 0 at the start, and the chi of the change of the profile after it"""
    _load_devices_config()
    shape = (len(SHOTS), N_TIME, RHO.size)
    # Linear profiles that grow by a tenth of the first one every step, without error bars, so the floor is the error bar
    growth = 1.0 + 0.1 * np.arange(N_TIME)[None, :, None]
    profile_shape = 1.0 - 0.5 * RHO
    ds_shots = _measured_shots(np.random.default_rng(0))
    profile_dims = ds_shots["n_e_1e20"].dims
    zeros = np.zeros(shape)
    ds_shots = ds_shots.assign(
        {
            "n_e_1e20": (profile_dims, np.broadcast_to(2.0 * profile_shape * growth, shape)),
            "t_e_keV": (profile_dims, np.broadcast_to(4.0 * profile_shape * growth, shape)),
            "n_e_1e20_gradient": (profile_dims, np.broadcast_to(-1.0 * growth, shape)),
            "t_e_keV_gradient": (profile_dims, np.broadcast_to(-2.0 * growth, shape)),
            **dict.fromkeys(ERROR_VARS, (profile_dims, zeros)),
            "fresh_profile": ((EPISODE_DIM, TIME_DIM), np.ones(shape[:2])),
        }
    )
    ds_windows = _as_windows(ds_shots)

    held_predictions = _held_start_predictions(ds_windows, tuple(LEAD_TIME_PREDICTION_VARS), METADATA)
    ds_scores = lead_time_scores(held_predictions, ds_windows, METADATA, LOSS_CONFIG)

    scores = ds_scores["score"].transpose(SAMPLE_DIM, WINDOW_TIME_DIM).values
    np.testing.assert_allclose(scores[:, 0], 0.0, atol=1e-9)
    # In units of the peak of the profile k steps later, the held profile is the fraction 0.1 k / (1 + 0.1 k) of the profile shape below it,
    # and its gradient is that fraction of the peak-normalized gradient 0.5 less steep, in both channels
    steps = np.arange(N_TIME)
    missing_fraction = 0.1 * steps / (1.0 + 0.1 * steps)
    value_integral = np.trapezoid(profile_shape, x=RHO)
    rho_mid = 0.5 * (RHO[:-1] + RHO[1:])
    gradient_integral = np.trapezoid((rho_mid < GRAD_RHO_MAX) * 0.5, x=rho_mid)
    for sample_position, device in enumerate(DEVICES):
        floors = LOSS_CONFIG["chi_sigma_floors"][device]
        value_chi = value_integral * (1.0 / floors["n_e_1e20_latent_error"] + 1.0 / floors["t_e_keV_latent_error"])
        gradient_chi = gradient_integral * (1.0 / floors["n_e_1e20_gradient_error"] + 1.0 / floors["t_e_keV_gradient_error"])
        expected = missing_fraction * (value_chi + LOSS_CONFIG["gradient_weight"] * gradient_chi)
        np.testing.assert_allclose(scores[sample_position], expected, rtol=1e-5, atol=1e-9)
