"""Heating flag of a shot: the threshold and the duration that decide its subsets"""

import numpy as np

from transport_study.orchestration.shot_subsets import (
    HEATED_SHOT_MIN_STEPS,
    shot_heated,
)
from transport_study.orchestration.stages import AUX_SIGNIFICANT_MW

N_STEPS = 200


def _power_with_heated_steps(n_heated_steps: int, power_mw: float) -> np.ndarray:
    """Power of a shot, power_mw on n_heated_steps grid times spread over the shot and 0 elsewhere"""
    power = np.zeros(N_STEPS)
    heated_idx = 3 * np.arange(n_heated_steps)
    power[heated_idx] = power_mw
    return power


def test_shot_heated_from_minimum_duration_added_over_shot():
    power_too_short = _power_with_heated_steps(HEATED_SHOT_MIN_STEPS - 1, power_mw=1.0)
    power_long_enough = _power_with_heated_steps(HEATED_SHOT_MIN_STEPS, power_mw=1.0)

    assert not shot_heated(power_too_short)
    assert shot_heated(power_long_enough)


def test_power_at_threshold_or_nan_not_heating():
    power_at_threshold = np.full(N_STEPS, AUX_SIGNIFICANT_MW)
    power_nan_padded = _power_with_heated_steps(HEATED_SHOT_MIN_STEPS - 1, power_mw=1.0)
    power_nan_padded[150:] = np.nan

    assert not shot_heated(power_at_threshold)
    assert not shot_heated(power_nan_padded)
