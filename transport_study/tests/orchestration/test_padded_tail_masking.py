"""The padded rollout tail stays out of the analysis metrics.

The time-dep rollout batches pad every shot to a common length by repeating its final timeslice,
each padded time one time_epsilon after the time before it (popsim pad_time_with_epsilon), never NaN.
Unmasked, those repeats would weight the per-timeslice stats and the stage-resolved time averages toward the final error of each shot.
"""

import numpy as np
import pytest
import xarray as xr

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.config import StudyConfig, load_config
from transport_study.modules.trb_utils import (
    integrate_error_over_time,
    real_timeslice_mask,
)
from transport_study.orchestration.study import write_netcdf_atomic
from transport_study.power_balance_transfer.study_metrics import (
    compute_case_timeslice_metrics,
    load_stage_dataset,
    shot_time_averaged,
)
from transport_study.tests.datasets.synthetic_store import DT, SHOT_LENGTHS, T_START
from transport_study.tests.orchestration.padded_results import (
    padded_result,
    popsim_padded_time,
)
from transport_study.tests.stubs import StubCase


def test_real_timeslice_mask_drops_padded_tails():
    """The mask keeps exactly the timeslices popsim steps the model to"""
    time_real = T_START + DT * np.arange(3)
    time_2d = xr.DataArray(
        [
            T_START + DT * np.arange(5),
            # The tail of the popsim loaders, early in a shot and 10 s into one, where time_epsilon is 8 times larger
            popsim_padded_time(time_real, n_pad_repeats=2),
            popsim_padded_time(10.0 + time_real, n_pad_repeats=2),
            # Repeats of the final time itself
            [*time_real, time_real[-1], time_real[-1]],
            # Steps far below the sample period that still advance time, the model steps on them
            T_START + 1e-9 * np.arange(5),
            # A time-independent result pads with NaN
            [*time_real[:2], np.nan, np.nan, np.nan],
        ],
        dims=(EPISODE_DIM, TIME_DIM),
    )

    mask_real = real_timeslice_mask(time_2d)

    expected = [
        [True, True, True, True, True],
        [True, True, True, False, False],
        [True, True, True, False, False],
        [True, True, True, False, False],
        [True, True, True, True, True],
        [True, True, False, False, False],
    ]
    np.testing.assert_array_equal(mask_real.values, expected)


def test_shot_time_integral_unchanged_by_padding():
    """The repeats advance time by one epsilon each, so the per-shot integrals need no masking"""
    errors_real = np.array([1.0, 2.0, 3.0])
    time_real = np.array([0.0, 1e-3, 2e-3])
    ds_padded = padded_result(errors_real, time_real, shot=101)
    ds_unpadded = padded_result(errors_real, time_real, shot=101).isel({TIME_DIM: slice(0, errors_real.size)})

    integral_padded = integrate_error_over_time(ds_padded["error_abs_ts"].squeeze("seed"), ds_padded[TIME_COORD])
    integral_unpadded = integrate_error_over_time(ds_unpadded["error_abs_ts"].squeeze("seed"), ds_unpadded[TIME_COORD])

    np.testing.assert_allclose(integral_padded.values, integral_unpadded.values)


def test_collected_timeslice_stats_ignore_padded_tail(make_stub_study):
    """collect_results summarizes only the real timeslices, the outlier final one counting once."""
    case = StubCase(name="case.a")
    study = make_stub_study([case])
    errors_real = np.array([1.0, 2.0, 3.0, 10.0])
    time_real = 1e-3 * np.arange(errors_real.size)
    write_netcdf_atomic(padded_result(errors_real, time_real, shot=101), study.result_path(case))

    summary = study.collect_results().isel(case_idx=0)

    assert float(summary["err_abs_ts_mean"]) == pytest.approx(errors_real.mean())
    assert float(summary["err_abs_ts_med"]) == pytest.approx(np.median(errors_real))
    assert float(summary["err_abs_ts_max"]) == pytest.approx(errors_real.max())


def test_collected_diverged_fractions_over_real_timeslices_and_shots(make_stub_study):
    """One diverged timeslice of one of two shots is a quarter of the scored timeslices and half of the shots"""
    case = StubCase(name="case.a")
    study = make_stub_study([case])
    time_real = 1e-3 * np.arange(3)
    diverged_shot = padded_result(np.ones(3), time_real, shot=101)
    kept_shot = padded_result(np.ones(3), time_real, shot=102)
    time_idx = xr.DataArray(np.arange(diverged_shot.sizes[TIME_DIM]), dims=TIME_DIM)
    # The last real timeslice diverged, so its padded repeats hold the flag too
    diverged_shot["error_diverged_ts"] = diverged_shot["error_diverged_ts"].where(time_idx < 2, 1.0)
    # A timeslice without a target holds no flag, two of the six real ones here
    kept_shot["error_diverged_ts"] = kept_shot["error_diverged_ts"].where(time_idx < 1)
    result_ds = xr.concat([diverged_shot, kept_shot], dim=EPISODE_DIM, data_vars="all", combine_attrs="override")
    write_netcdf_atomic(result_ds, study.result_path(case))

    summary = study.collect_results().isel(case_idx=0)

    assert float(summary["diverged_ts_mean"]) == pytest.approx(1 / 4)
    assert float(summary["diverged_shot_mean"]) == pytest.approx(1 / 2)


def test_stage_metrics_count_each_real_timeslice_once(synthetic_device_stores):
    """One record per real timeslice, so the time average is free of the padded repeats of the outlier final error."""
    load_config(StudyConfig(study_name="test-padded-tail", dataset_paths=synthetic_device_stores, target_device="mast"))
    # The store path is per session, a cached dataset of an earlier one would not join
    load_stage_dataset.cache_clear()
    shot = next(iter(SHOT_LENGTHS))
    errors_real = np.array([1.0, 1.0, 1.0, 1.0, 9.0])
    time_real = T_START + DT * np.arange(errors_real.size)

    ts_metrics = compute_case_timeslice_metrics(padded_result(errors_real, time_real, shot))
    _shots, avg_abs, n_ts = shot_time_averaged(ts_metrics, "abs")

    assert len(ts_metrics.shot) == errors_real.size
    assert n_ts.tolist() == [errors_real.size]
    assert avg_abs[0] == pytest.approx(errors_real.mean())
