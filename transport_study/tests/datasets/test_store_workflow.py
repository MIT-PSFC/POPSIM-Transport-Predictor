"""Tests for the study store build from a transport-validation-datasets store.

StoreWorkflow is what every device's study dataset is built from,
so the store it writes must hold exactly the study signals whatever else the source store carries.
These build a tiny store in the internal layout and run the real build on it.
"""

import numpy as np
import pytest
import xarray as xr
from loguru import logger
from transport_validation_datasets.store_schema import STORE_SIGNAL_ATTRS, STORE_SIGNALS

from transport_study.datasets import workflow as workflow_module
from transport_study.datasets.shot_exclusions import DeviceShotExclusions
from transport_study.datasets.workflow import StoreWorkflow, trim_to_usable_window
from transport_study.orchestration.organize_data import check_uniform_timebase
from transport_study.tests.datasets.synthetic_store import (
    DT,
    SHOT_LENGTHS,
    T_START,
    write_synthetic_store,
)


@pytest.fixture(scope="module")
def built_store(tmp_path_factory):
    """The source store, the study store built from it, and the workflow that built it."""
    tmp = tmp_path_factory.mktemp("internal_store")
    ds_source = write_synthetic_store(tmp / "internal.zarr")
    workflow = StoreWorkflow(
        ds_name="tcv_test",
        data_assembly_dir=tmp,
        source_store_path=tmp / "internal.zarr",
        min_usable_steps=1,
    )
    workflow.run_processed_data_workflow()
    ds_built = xr.open_zarr(workflow.study_store_path).load()
    return ds_source, ds_built, workflow


def test_store_holds_exactly_the_study_signals(built_store):
    """Every schema signal with its SI unit plus time, nothing the source store carries beyond them."""
    _, ds_built, _ = built_store

    assert set(ds_built.data_vars) == {*STORE_SIGNALS, "time"}
    assert set(ds_built.dims) == {"shot", "time_idx", "rho_tor_norm"}
    for name in STORE_SIGNALS:
        assert ds_built[name].attrs["units"] == STORE_SIGNAL_ATTRS[name]["units"], name


def test_every_shot_kept_and_padding_trimmed(built_store):
    """No culls here, the time axis is cut back to the longest shot, and no partial store is left behind."""
    _, ds_built, workflow = built_store

    assert sorted(ds_built["shot"].values.tolist()) == sorted(SHOT_LENGTHS)
    assert ds_built.sizes["time_idx"] == max(SHOT_LENGTHS.values())
    for shot, n_valid in SHOT_LENGTHS.items():
        assert int(ds_built["time"].sel(shot=shot).notnull().sum()) == n_valid
    assert not workflow.partial_store_path.exists()


def test_signals_pass_through_unchanged(built_store):
    """Signed ip and the profiles are copied as stored, the magnitudes are taken on load."""
    ds_source, ds_built, _ = built_store

    for name in ["ip", "b0", "t_e", "n_e_gradient_error"]:
        for shot, n_valid in SHOT_LENGTHS.items():
            built = ds_built[name].sel(shot=shot).isel(time_idx=slice(0, n_valid)).values
            source = ds_source[name].sel(shot=shot).isel(time_idx=slice(0, n_valid)).values
            np.testing.assert_array_equal(built, source)


def test_windowed_store_is_refused(tmp_path):
    """Only the sample fit mode is one contiguous segment per shot."""
    write_synthetic_store(tmp_path / "windowed.zarr", fit_mode="window_average")
    workflow = StoreWorkflow(ds_name="windowed", data_assembly_dir=tmp_path, source_store_path=tmp_path / "windowed.zarr")

    with pytest.raises(ValueError, match="fit_mode"):
        workflow.run_processed_data_workflow()
    assert not workflow.study_store_path.exists()


def test_plot_errors_are_logged_with_traceback(built_store, monkeypatch):
    """A failing plot does not stop the build and its traceback reaches the log."""
    _, _, workflow = built_store

    def failing_report(*args, **kwargs):
        raise RuntimeError("no pdf today")

    monkeypatch.setattr(workflow_module, "ds_summary_report", failing_report)
    records = []
    sink_id = logger.add(lambda message: records.append(message.record), level="ERROR")
    try:
        workflow.plot_store()
    finally:
        logger.remove(sink_id)

    failures = [record for record in records if "failing_report" in record["message"]]
    assert len(failures) == 1
    assert failures[0]["exception"] is not None
    assert "no pdf today" in str(failures[0]["exception"].value)


def test_trim_to_usable_window_left_aligns_and_drops_empty():
    """Keep [first fresh_equilibrium, last fresh_profile] left-aligned on time_idx, dropping unusable shots"""
    n_time = 10
    n_rho = 3
    shots = np.array([10, 20, 30, 40, 50])
    step_indices = np.arange(n_time, dtype=np.float32)
    time_1d = T_START + step_indices * DT
    times = np.tile(time_1d, (shots.size, 1))
    fresh_eq = np.zeros((shots.size, n_time), dtype=np.float32)
    fresh_prof = np.zeros((shots.size, n_time), dtype=np.float32)
    # Shot 10: first_eq=2, last_prof=6 -> kept length 5 (times 2..6)
    fresh_eq[0, [2, 5]] = 1.0
    fresh_prof[0, [3, 6]] = 1.0
    # Shot 20: first_eq=0, last_prof=3 -> kept length 4 (times 0..3)
    fresh_eq[1, [0, 2]] = 1.0
    fresh_prof[1, [1, 3]] = 1.0
    # Shot 30: last_prof (2) < first_eq (5) -> dropped
    fresh_eq[2, 5] = 1.0
    fresh_prof[2, 2] = 1.0
    # Shot 40: no fresh_profile -> dropped
    fresh_eq[3, 1] = 1.0
    # Shot 50: no fresh_equilibrium -> dropped
    fresh_prof[4, 4] = 1.0

    te_base = step_indices[None, :, None]
    te = np.broadcast_to(te_base, (shots.size, n_time, n_rho)).copy()
    rho_grid = np.linspace(0.0, 1.0, n_rho)
    r0_values = np.full(shots.size, 0.66, dtype=np.float32)
    ds = xr.Dataset(
        {
            "time": (("shot", "time_idx"), times),
            "fresh_equilibrium": (("shot", "time_idx"), fresh_eq),
            "fresh_profile": (("shot", "time_idx"), fresh_prof),
            "t_e": (("shot", "time_idx", "rho_tor_norm"), te),
            "r0": (("shot",), r0_values),
        },
        coords={"shot": shots, "rho_tor_norm": rho_grid},
    ).chunk({"shot": 2, "time_idx": 5})

    ds_trimmed, dropped = trim_to_usable_window(ds, min_steps=1)
    ds_loaded = ds_trimmed.compute()

    assert dropped == [30, 40, 50]
    assert ds_loaded["shot"].values.tolist() == [10, 20]
    assert ds_loaded.sizes["time_idx"] == 5
    assert ds_loaded["t_e"].dtype == np.float32
    expected_times_10 = T_START + np.arange(2, 7, dtype=np.float32) * DT
    expected_times_20 = T_START + np.arange(0, 4, dtype=np.float32) * DT
    np.testing.assert_allclose(ds_loaded["time"].sel(shot=10).values, expected_times_10)
    np.testing.assert_allclose(ds_loaded["time"].sel(shot=20).values[:4], expected_times_20)
    assert np.isnan(ds_loaded["time"].sel(shot=20).values[4])
    np.testing.assert_allclose(ds_loaded["t_e"].sel(shot=10).values[:, 0], [2.0, 3.0, 4.0, 5.0, 6.0])
    assert np.all(np.isnan(ds_loaded["t_e"].sel(shot=20).values[4]))
    assert ds_loaded["r0"].dims == ("shot",)
    check_uniform_timebase(ds_loaded)

    ds_min5, dropped_min5 = trim_to_usable_window(ds, min_steps=5)
    assert dropped_min5 == [20, 30, 40, 50]
    assert ds_min5["shot"].values.tolist() == [10]


def test_store_workflow_trims_tail_before_hazard_exclusion(tmp_path):
    """Hazard exclusion evaluates on the trimmed usable window, not on trailing held-profile steps"""
    source_path = tmp_path / "tail_hazard.zarr"
    ds_source = write_synthetic_store(source_path).load()
    shots = ds_source["shot"].values
    # Shot 0 keeps all 50 steps, shot 1 (reference) keeps 30 steps, and shot 2 (newest)
    # spikes energy_mhd only in trailing held steps after index 10 so its trimmed hazard sits below shot 1
    fresh_eq = np.zeros_like(ds_source["fresh_equilibrium"].values)
    fresh_prof = np.zeros_like(ds_source["fresh_profile"].values)
    fresh_eq[:, 0] = 1.0
    fresh_prof[0, 49] = 1.0
    fresh_prof[1, 29] = 1.0
    fresh_prof[2, 9] = 1.0
    energy = ds_source["energy_mhd"].values.copy()
    energy[2, :10] = 1e4
    energy[2, 10:40] = 1e7
    ip = ds_source["ip"].values.copy()
    ip[2, :10] = 1e5
    ip[2, 10:40] = 5e6
    ds_modified = ds_source.assign(
        fresh_equilibrium=(("shot", "time_idx"), fresh_eq),
        fresh_profile=(("shot", "time_idx"), fresh_prof),
        energy_mhd=(("shot", "time_idx"), energy),
        ip=(("shot", "time_idx"), ip),
    )
    source_trimmed_path = tmp_path / "tail_hazard_mod.zarr"
    ds_modified.to_zarr(source_trimmed_path, mode="w")

    ref_shot = int(shots[1])
    exclusions = DeviceShotExclusions(drop_newer_below_hazard_shot=ref_shot)
    workflow = StoreWorkflow(
        ds_name="trim_hazard",
        data_assembly_dir=tmp_path,
        source_store_path=source_trimmed_path,
        exclusions=exclusions,
        min_usable_steps=1,
    )
    workflow.run_processed_data_workflow()
    ds_built = xr.open_zarr(workflow.study_store_path).load()

    # Shot 2 (newest) is dropped because its hazard inside [0, 9] is below ref_shot despite the tail spike
    assert ds_built["shot"].values.tolist() == [int(shots[0]), ref_shot]
    check_uniform_timebase(ds_built)
