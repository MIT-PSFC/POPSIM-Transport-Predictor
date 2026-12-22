"""Subsets of the scored shots every study reports its metrics over, and the devices the scored shots of a case are of.

A shot is in a subset by how it was heated (neutral beams, electron cyclotron waves, both, or neither)
or by its age: a modern shot is newer than every shot of the training pool of its device.
The heating of a shot is read off its whole stored time series, not off the scored timeslices alone.
"""

import numpy as np
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.orchestration.stages import AUX_SIGNIFICANT_MW
from transport_study.signals import WORKING_UNIT_CONVERSIONS

# A shot has a heating system when its power is above AUX_SIGNIFICANT_MW for at least this long, added up over the shot
HEATED_SHOT_MIN_DURATION_S = 0.02
HEATED_SHOT_MIN_STEPS = round(HEATED_SHOT_MIN_DURATION_S / UNIFORM_TIMEBASE_DT)

# The heating flag of a shot and the working-unit power it is read from (shot_heated)
SUBSET_POWERS_MW = {
    "has_nbi": WORKING_UNIT_CONVERSIONS["power_nbi"][0],
    "has_ecrf": WORKING_UNIT_CONVERSIONS["power_ec"][0],
}

# The subsets every study reports, "all" every scored shot
SUBSET_NAMES = ("all", "ecrf", "nbi", "ecrf_and_nbi", "no_ecrf_no_nbi", "ecrf_no_nbi", "nbi_no_ecrf", "modern")


def scored_on_source_mask(training_data: np.ndarray, domain_adaptation: np.ndarray) -> np.ndarray:
    """Return which cases are scored on held-out shots of their source devices, from the case coords of the collected results

    A case that trains on source devices without adaptation is, every other case is scored on the test shots of the target.
    The two scores are of different shots, so they are not comparable.
    """
    return (np.asarray(training_data) != "exnihilo") & (np.asarray(domain_adaptation) == "none")


def shot_heated(power_mw: np.ndarray) -> bool:
    """Whether one heating system ran in a shot, from its power on every grid time of the shot.

    The grid times above AUX_SIGNIFICANT_MW need not be contiguous, and a NaN power counts as none.
    """
    power_filled_mw = np.nan_to_num(power_mw, nan=0.0)
    mask_significant = power_filled_mw > AUX_SIGNIFICANT_MW
    n_significant_steps = int(mask_significant.sum())
    return n_significant_steps >= HEATED_SHOT_MIN_STEPS


def subset_masks(has_nbi: np.ndarray, has_ecrf: np.ndarray, modern: np.ndarray) -> dict[str, np.ndarray]:
    """Membership of every SUBSET_NAMES subset, from three boolean flags of the same shape"""
    return {
        "all": np.ones(has_nbi.shape, dtype=bool),
        "ecrf": has_ecrf,
        "nbi": has_nbi,
        "ecrf_and_nbi": has_ecrf & has_nbi,
        "no_ecrf_no_nbi": ~has_ecrf & ~has_nbi,
        "ecrf_no_nbi": has_ecrf & ~has_nbi,
        "nbi_no_ecrf": has_nbi & ~has_ecrf,
        "modern": modern,
    }
