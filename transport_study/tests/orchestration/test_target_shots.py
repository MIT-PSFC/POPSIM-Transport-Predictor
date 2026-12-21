"""The target shot split: the test set and training pool around the pivot shot, and the orders training shots are added in."""

import numpy as np
import pytest
import xarray as xr

from transport_study import EPISODE_DIM
from transport_study.orchestration.target_shots import (
    TARGET_SHOT_ORDERS,
    TargetSplit,
    footprint_mmd,
    spanning_picks,
    target_shot_roles,
    target_shot_split,
    training_shot_picks,
)
from transport_study.tests.orchestration.fake_target import fake_pivot, fake_target, load_split_config

TEST_SIDES = ("older", "newer", "any")
SHOTS = np.array([101, 102, 103, 104, 105, 106])
HAZARD = np.array([0.5, 0.9, 0.1, 0.7, 0.3, 0.8])
# Around 104 at hazard 0.7
ROLES_BY_SIDE = {
    "older": {101: "dropped", 102: "test", 103: "dropped", 104: "test", 105: "pool", 106: "dropped"},
    "newer": {101: "pool", 102: "dropped", 103: "pool", 104: "test", 105: "dropped", 106: "test"},
    "any": {101: "pool", 102: "test", 103: "pool", 104: "test", 105: "pool", 106: "test"},
}


@pytest.mark.parametrize("target_test_side", TEST_SIDES)
def test_roles_around_pivot(target_test_side):
    load_split_config(104, target_test_side)
    roles = target_shot_roles(SHOTS, HAZARD)
    assert dict(zip(SHOTS.tolist(), roles.tolist(), strict=True)) == ROLES_BY_SIDE[target_test_side]


def test_pivot_missing_from_loaded_data_raises():
    load_split_config(999, "older")
    with pytest.raises(ValueError, match="999"):
        target_shot_roles(SHOTS, HAZARD)


@pytest.mark.parametrize("target_shot_order", TARGET_SHOT_ORDERS)
@pytest.mark.parametrize("target_test_side", TEST_SIDES)
def test_every_order_picks_pool_shots_alone(target_shot_order, target_test_side):
    ds_target = fake_target(n_shots=24, n_times=20, seed=0)
    pivot_shot = fake_pivot(ds_target, target_test_side)
    load_split_config(pivot_shot, target_test_side)
    roles = target_shot_roles(ds_target[EPISODE_DIM].values, ds_target["hazard"].values)
    pool_shots = set(ds_target[EPISODE_DIM].values[roles == "pool"].tolist())
    test_shots_expected = set(ds_target[EPISODE_DIM].values[roles == "test"].tolist())
    for num_target_shots in range(len(pool_shots) + 1):
        target_split = TargetSplit(num_target_shots, target_shot_order)
        train_shots, test_shots = target_shot_split(ds_target, target_split)
        assert len(set(train_shots.tolist())) == num_target_shots
        assert set(train_shots.tolist()) <= pool_shots
        assert set(test_shots.tolist()) == test_shots_expected


def test_sorted_orders_take_pool_ends():
    ds_pool = xr.Dataset({"hazard": (EPISODE_DIM, np.array([0.4, 0.1, 0.5, 0.3]))}, coords={EPISODE_DIM: np.array([5, 3, 9, 1])})
    picks_by_order = {
        order: training_shot_picks(ds_pool, 2, order).tolist()
        for order in ("ascending", "descending", "chronological", "inverse-chronological")
    }
    assert picks_by_order == {
        "ascending": [1, 3],
        "descending": [2, 0],
        "chronological": [3, 1],
        "inverse-chronological": [2, 0],
    }


def test_spanning_picks_typical_shot_then_extremes():
    """Five shots whose footprints sit along a line at -2, -1, 0, 1 and 2.

    One shot is the middle one, two are the ends, three add the middle back, nested from two up.
    """
    centers = np.array([1.0, -2.0, 2.0, 0.0, -1.0])
    jitter = np.linspace(-0.05, 0.05, 8)
    footprints = [np.stack([center + jitter, jitter], axis=-1) for center in centers]
    mmd = footprint_mmd(footprints)

    picks_by_count = {n: spanning_picks(mmd, n) for n in (1, 2, 3)}
    assert centers[picks_by_count[1]].tolist() == [0.0]
    assert sorted(centers[picks_by_count[2]].tolist()) == [-2.0, 2.0]
    assert sorted(centers[picks_by_count[3]].tolist()) == [-2.0, 0.0, 2.0]
    assert set(picks_by_count[2].tolist()) <= set(picks_by_count[3].tolist())
