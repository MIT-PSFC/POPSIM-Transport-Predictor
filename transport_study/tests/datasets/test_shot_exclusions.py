"""Tests for study-side shot exclusion rules in StoreWorkflow"""

import numpy as np
import pytest
import xarray as xr

from transport_study.datasets.shot_exclusions import (
    DeviceShotExclusions,
    apply_shot_exclusions,
)
from transport_study.datasets.workflow import StoreWorkflow
from transport_study.tests.datasets.synthetic_store import (
    SHOT_LENGTHS,
    write_synthetic_store,
)


def _hazard_test_dataset() -> xr.Dataset:
    """Build a 5-shot SI dataset spanning shot numbers and hazards around reference shot 200"""
    shots = np.array([100, 150, 200, 250, 300], dtype=int)
    n_shots = shots.size
    n_t = 20
    # Amplitudes chosen so hazard(100) < hazard(250) < hazard(200) < hazard(150) < hazard(300)
    scales = np.array([0.3, 0.8, 0.5, 0.4, 1.0], dtype=np.float32)[:, None]
    ones = np.ones((n_shots, n_t), dtype=np.float32)
    time_1d = np.arange(n_t, dtype=np.float32) * 1e-3 + 0.1
    time = np.broadcast_to(time_1d, (n_shots, n_t)).copy()
    power_ec = np.zeros((n_shots, n_t), dtype=np.float32)
    power_lh = np.zeros((n_shots, n_t), dtype=np.float32)
    return xr.Dataset(
        {
            "ip": (("shot", "time_idx"), 1e6 * scales * ones),
            "energy_mhd": (("shot", "time_idx"), 1e6 * scales * ones),
            "power_ec": (("shot", "time_idx"), power_ec),
            "power_lh": (("shot", "time_idx"), power_lh),
            "time": (("shot", "time_idx"), time),
        },
        coords={"shot": shots},
    )


def test_excluded_shots_dropped():
    """Explicitly listed shots are dropped and recorded"""
    ds = _hazard_test_dataset()
    exclusions = DeviceShotExclusions(excluded_shots=(150, 999))

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [100, 200, 250, 300]
    assert dropped == {"excluded_shots": [150]}


def test_max_signal_si_drops_shots_above_threshold():
    """Any shot with a finite sample strictly above a signal ceiling is dropped"""
    ds = _hazard_test_dataset()
    ds["power_ec"].values[1, 5] = 7e6
    ds["power_ec"].values[2, 5] = 6e6
    ds["power_lh"].values[3, 10] = 1.0
    ds["power_lh"].values[4, 10] = np.nan
    exclusions = DeviceShotExclusions(max_signal_si=(("power_ec", 6e6), ("power_lh", 0.0)))

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [100, 200, 300]
    assert dropped == {"max_power_ec": [150], "max_power_lh": [250]}


def test_newer_below_hazard_shot_dropped_while_older_and_higher_kept():
    """Only shots with shot number above the reference and hazard below it are dropped"""
    ds = _hazard_test_dataset()
    exclusions = DeviceShotExclusions(drop_newer_below_hazard_shot=200)

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [100, 150, 200, 300]
    assert dropped == {"newer_below_hazard_200": [250]}


def test_older_below_hazard_shot_dropped_while_newer_and_higher_kept():
    """Only shots with shot number below the reference and hazard below it are dropped"""
    ds = _hazard_test_dataset()
    exclusions = DeviceShotExclusions(drop_older_below_hazard_shot=200)

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [150, 200, 250, 300]
    assert dropped == {"older_below_hazard_200": [100]}


def test_newer_and_older_below_hazard_shots_combined():
    """Combining newer and older below-hazard rules drops low-hazard shots on both sides"""
    ds = _hazard_test_dataset()
    exclusions = DeviceShotExclusions(
        drop_newer_below_hazard_shot=200,
        drop_older_below_hazard_shot=200,
    )

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [150, 200, 300]
    assert dropped == {
        "newer_below_hazard_200": [250],
        "older_below_hazard_200": [100],
    }


@pytest.mark.parametrize(
    "field_name",
    ["drop_newer_below_hazard_shot", "drop_older_below_hazard_shot"],
)
def test_missing_hazard_reference_shot_raises(field_name):
    """A missing hazard reference shot raises ValueError instead of silently keeping all shots"""
    ds = _hazard_test_dataset()
    exclusions = DeviceShotExclusions(**{field_name: 999})

    with pytest.raises(ValueError, match="999"):
        apply_shot_exclusions(ds, exclusions)


def test_store_workflow_applies_exclusions_and_trims_time_axis(tmp_path):
    """StoreWorkflow drops excluded shots and trims time_idx to the longest surviving shot"""
    source_path = tmp_path / "internal.zarr"
    write_synthetic_store(source_path)
    longest_shot = max(SHOT_LENGTHS, key=lambda shot: SHOT_LENGTHS[shot])
    remaining_lengths = [length for shot, length in SHOT_LENGTHS.items() if shot != longest_shot]
    exclusions = DeviceShotExclusions(excluded_shots=(longest_shot,))

    workflow = StoreWorkflow(
        ds_name="d3d_test",
        data_assembly_dir=tmp_path,
        source_store_path=source_path,
        exclusions=exclusions,
        min_usable_steps=1,
    )
    workflow.run_processed_data_workflow()
    ds_built = xr.open_zarr(workflow.study_store_path).load()

    expected_shots = sorted(shot for shot in SHOT_LENGTHS if shot != longest_shot)
    assert ds_built["shot"].values.tolist() == expected_shots
    assert ds_built.sizes["time_idx"] == max(remaining_lengths)


def test_min_median_triangularity_drops_negative_near_zero_and_missing():
    """Shots with median mean triangularity below the floor or all-NaN are dropped"""
    ds = _hazard_test_dataset()
    n_shots = ds.sizes["shot"]
    n_t = ds.sizes["time_idx"]
    delta_u = np.array([-0.3, 0.02, 0.1, 0.5, np.nan], dtype=np.float32)[:, None]
    delta_l = np.array([0.05, 0.04, 0.1, 0.4, np.nan], dtype=np.float32)[:, None]
    ones = np.ones((n_shots, n_t), dtype=np.float32)
    ds = ds.assign(
        triangularity_upper=(("shot", "time_idx"), delta_u * ones),
        triangularity_lower=(("shot", "time_idx"), delta_l * ones),
    )
    exclusions = DeviceShotExclusions(min_median_triangularity=0.1)

    ds_filtered, dropped = apply_shot_exclusions(ds, exclusions)

    assert ds_filtered["shot"].values.tolist() == [200, 250]
    assert dropped == {"min_median_triangularity": [100, 150, 300]}
