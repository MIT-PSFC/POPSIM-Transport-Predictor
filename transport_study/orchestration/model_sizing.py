"""Count the independent samples of each study, the numbers its model sizes are set from

A shot holds one independent sample per energy confinement time of its device,
since a plasma forgets its earlier state over about that time.
The count of a study covers the most data one of its cases trains on:
every shot of the source devices and the training pool of the target device.
It is the INDEPENDENT_SAMPLES constant of the study, which the parameter budgets follow from (study.TARGET_VALUES_PER_PARAMETER).

Count again after a change of a device store or of the target pivot, on a compute node, with the stores in PTPS_DATASET_PATHS:

    python -m transport_study.orchestration.model_sizing --target_device=d3d --target_pivot_shot=187053
"""

from typing import Literal

import fire
import numpy as np
import pandas as pd
import xarray as xr
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.config import StudyConfig, config, load_config, source_devices
from transport_study.orchestration.organize_data import (
    device_training_pool_shots,
    get_ds,
)
from transport_study.power_balance_transfer.power_balance_study import (
    POWER_BALANCE_INDEPENDENT_SAMPLES,
    PowerBalanceStudy,
)
from transport_study.profile_transfer.profile_study import (
    PROFILE_INDEPENDENT_SAMPLES,
    ProfileStudy,
)
from transport_study.transport_transfer.transport_transfer_study import (
    TRANSPORT_INDEPENDENT_SAMPLES,
    TransportStudy,
)

# Typical energy confinement time of each device [s].
# Sources are doi 10.13182/FST07-A1422 for C-Mod, doi 10.1088/0029-5515/45/8/023 for MAST, arXiv 2509.04279 for DIII-D,
# and the paper "Stability and energy confinement of highly elongated plasmas in TCV" for TCV
CONFINEMENT_TIME_S = {"cmod": 0.040, "mast": 0.030, "tcv": 0.020, "d3d": 0.100}

# The constant each study holds, keyed by study type
STUDY_INDEPENDENT_SAMPLES = {
    PowerBalanceStudy.STUDY_TYPE: POWER_BALANCE_INDEPENDENT_SAMPLES,
    ProfileStudy.STUDY_TYPE: PROFILE_INDEPENDENT_SAMPLES,
    TransportStudy.STUDY_TYPE: TRANSPORT_INDEPENDENT_SAMPLES,
}


def valid_shot_durations_s(ds: xr.Dataset) -> np.ndarray:
    """Time from the first to the last complete timeslice of each shot, both included, without the shots that have none

    A timeslice is complete where no time-dependent variable is NaN, a profile at no radius.
    """
    da_mask_complete = xr.ones_like(ds[TIME_COORD], dtype=bool)
    for da_signal in ds.data_vars.values():
        if TIME_DIM not in da_signal.dims:
            continue
        da_mask_present = da_signal.notnull()
        radial_dims = [dim for dim in da_signal.dims if dim not in (EPISODE_DIM, TIME_DIM)]
        da_mask_signal_complete = da_mask_present.all(radial_dims)
        da_mask_complete = da_mask_complete & da_mask_signal_complete
    da_time_complete = ds[TIME_COORD].where(da_mask_complete)
    da_time_start = da_time_complete.min(TIME_DIM)
    da_time_end = da_time_complete.max(TIME_DIM)
    durations_s = (da_time_end - da_time_start + UNIFORM_TIMEBASE_DT).values
    return durations_s[np.isfinite(durations_s)]


def independent_sample_table(study_type: str) -> pd.DataFrame:
    """Shots, duration, and independent samples of each device in the largest training set of a study, and their total"""
    target_device = config.target_device
    sources = source_devices(config.dataset_paths, target_device)
    rows = {}
    for device in [*sources, target_device]:
        ds_device = get_ds(device, study_type)
        if device == target_device:
            pool_shots = device_training_pool_shots(device)
            mask_pool = np.isin(ds_device[EPISODE_DIM].values, pool_shots)
            ds_device = ds_device.isel({EPISODE_DIM: mask_pool})
        durations_s = valid_shot_durations_s(ds_device)
        duration_s = durations_s.sum()
        rows[device] = {
            "shots": durations_s.size,
            "duration_s": duration_s,
            "independent_samples": duration_s / CONFINEMENT_TIME_S[device],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.loc["total"] = table.sum()
    return table


def print_independent_samples(
    target_device: str, target_pivot_shot: int, target_test_side: Literal["older", "newer", "any"] = "older"
) -> None:
    """Print the independent samples of every study beside the constant it holds"""
    sizing_config = StudyConfig(
        study_name="model-sizing",
        target_device=target_device,
        target_pivot_shot=target_pivot_shot,
        target_test_side=target_test_side,
    )
    load_config(sizing_config)
    for study_type, samples_in_code in STUDY_INDEPENDENT_SAMPLES.items():
        table = independent_sample_table(study_type)
        samples_counted = round(table.loc["total", "independent_samples"])
        print(f"\n{study_type}: {samples_counted} independent samples, {samples_in_code} in the code")
        table_rounded = table.round(1)
        print(table_rounded.to_string())


if __name__ == "__main__":
    fire.Fire(print_independent_samples)
