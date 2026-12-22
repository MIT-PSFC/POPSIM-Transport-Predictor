"""Independent samples of a study, the counts the model sizes are set from"""

import numpy as np
import pytest
import xarray as xr

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.config import StudyConfig, load_config
from transport_study.orchestration.model_sizing import (
    CONFINEMENT_TIME_S,
    independent_sample_table,
    valid_shot_durations_s,
)
from transport_study.tests.datasets.synthetic_store import (
    DT,
    SHOT_LENGTHS,
    TWO_TEST_SHOT_SPLIT,
)


def test_shot_duration_spans_first_to_last_complete_timeslice():
    """A gap within a shot counts, incomplete ends and a shot without a complete timeslice do not"""
    num_steps = 10
    energy = np.ones((3, num_steps))
    profile = np.ones((3, num_steps, 4))
    # Shot 1 misses its first step in one signal, one radius of its last step in the other, and a step in between
    energy[0, 0] = np.nan
    energy[0, 5] = np.nan
    profile[0, -1, 2] = np.nan
    # Shot 2 has no timeslice where both signals are finite
    energy[1, :5] = np.nan
    profile[1, 5:, 0] = np.nan
    time_s = np.broadcast_to(np.arange(num_steps) * DT, (3, num_steps))
    ds = xr.Dataset(
        {
            "energy": ((EPISODE_DIM, TIME_DIM), energy),
            "profile": ((EPISODE_DIM, TIME_DIM, "rho"), profile),
            "hazard": ((EPISODE_DIM,), np.full(3, np.nan)),
        },
        coords={TIME_COORD: ((EPISODE_DIM, TIME_DIM), time_s)},
    )
    durations_s = valid_shot_durations_s(ds)
    np.testing.assert_allclose(durations_s, [8 * DT, 10 * DT])


@pytest.mark.parametrize("study_type", ["power_balance_transfer", "transport_transfer"])
def test_every_source_shot_and_target_pool_alone_counted(synthetic_device_stores, study_type):
    """Two of the three target shots are test shots, so only the first listed one is in the pool"""
    study_config = StudyConfig(
        study_name="test-model-sizing",
        dataset_paths=synthetic_device_stores,
        target_device="mast",
        **TWO_TEST_SHOT_SPLIT,
    )
    load_config(study_config)
    shot_steps = list(SHOT_LENGTHS.values())
    samples_source = sum(shot_steps) * DT / CONFINEMENT_TIME_S["cmod"]
    samples_target = shot_steps[0] * DT / CONFINEMENT_TIME_S["mast"]

    table = independent_sample_table(study_type)

    assert table["shots"].tolist() == [3, 1, 4]
    np.testing.assert_allclose(table["independent_samples"], [samples_source, samples_target, samples_source + samples_target], rtol=1e-4)
