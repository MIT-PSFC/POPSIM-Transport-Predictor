"""A fake power balance view of a target device and the config of its split, for the target split and figure tests"""

from pathlib import Path

import numpy as np
import xarray as xr

from transport_study import EPISODE_DIM, TIME_DIM
from transport_study.config import StudyConfig, load_config
from transport_study.orchestration.target_shots import SPAN_SIGNALS

# Where in shot order the pivot of the fake target sits for each test side
FAKE_PIVOT_POSITION = {"older": 0.35, "newer": 0.65, "any": 0.5}
# The hazard quantile the pivot of the fake target is placed at
FAKE_PIVOT_HAZARD_QUANTILE = 0.7


def load_split_config(pivot_shot: int, target_test_side: str):
    """Load a config whose target device is a fake one, split around pivot_shot"""
    load_config(
        StudyConfig(
            study_name="test-target-shots",
            dataset_paths={"fake": Path("path/to/fake.zarr")},
            target_device="fake",
            target_pivot_shot=pivot_shot,
            target_test_side=target_test_side,
        )
    )


def fake_target(n_shots: int, n_times: int, seed: int) -> xr.Dataset:
    """Build a power balance view of a fake target, its shot numbers spread over 30000 and its hazard unrelated to them.

    Each signal holds one level per shot with a little noise over time, so the footprints of two shots differ.
    """
    rng = np.random.default_rng(seed)
    shot_offsets = rng.choice(30_000, size=n_shots, replace=False)
    shots = 180_000 + np.sort(shot_offsets)
    data_vars = {}
    for name in SPAN_SIGNALS:
        shot_level = rng.lognormal(0.0, 0.5, (n_shots, 1))
        time_noise = rng.normal(1.0, 0.05, (n_shots, n_times))
        data_vars[name] = ((EPISODE_DIM, TIME_DIM), shot_level * time_noise)
    ds = xr.Dataset(data_vars, coords={EPISODE_DIM: shots})
    ds["energy_mhd_MJ_p95"] = ds["energy_mhd_MJ"].quantile(0.95, dim=TIME_DIM).drop_vars("quantile")
    ds["hazard"] = (EPISODE_DIM, rng.uniform(0.2, 1.0, n_shots))
    return ds


def fake_pivot(ds: xr.Dataset, target_test_side: str) -> int:
    """Place the pivot of a fake target at FAKE_PIVOT_POSITION in shot order and at FAKE_PIVOT_HAZARD_QUANTILE in hazard"""
    pivot_idx = int(FAKE_PIVOT_POSITION[target_test_side] * ds.sizes[EPISODE_DIM])
    hazard = ds["hazard"].values.copy()
    hazard[pivot_idx] = np.quantile(hazard, FAKE_PIVOT_HAZARD_QUANTILE)
    ds["hazard"] = (EPISODE_DIM, hazard)
    return int(ds[EPISODE_DIM].values[pivot_idx])
