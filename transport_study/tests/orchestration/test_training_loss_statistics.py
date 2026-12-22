"""The statistics the training losses read come from a case's own training shots (Study.training_loss_statistics).

The target device's held-out test shots must never enter them.
The weights of a weighted case give each device its share of the timeslices the loss counts.
"""

import numpy as np
import pytest
import xarray as xr

from transport_study import EPISODE_DIM, TIME_COORD, TIME_DIM
from transport_study.config import load_config
from transport_study.modules.trb_utils import training_counts
from transport_study.orchestration.organize_data import get_ds
from transport_study.orchestration.study import Study
from transport_study.orchestration.target_shots import TargetSplit, target_shot_split
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import TWO_TEST_SHOT_SPLIT


def test_target_scale_comes_from_its_training_shot_alone(synthetic_device_stores, tmp_path):
    # The two highest-hazard mast shots are the test set, the third is the one training shot of a targ_1 case
    study = PowerBalanceStudy(
        PowerBalanceStudy.Config(
            study_name="test-training-loss-statistics",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            **TWO_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            domain_adaptation_methods=("addition",),
            model_types=("dd-mlp",),
            data_normalization_methods=("dimensionless-fgw",),
            num_target_shots_options=(1,),
        )
    )
    case = next(case for case in study.cases if case.domain_adaptation == "addition")
    dataloader_config = study.model_train_spec(case, study.base_dataloader_config(case)).dataloader_config

    scales = study.training_loss_statistics(dataloader_config)["residual_scales"]

    ds_target = get_ds("mast", "power_balance_transfer")
    target_split = TargetSplit.from_dataloader_config(dataloader_config)
    train_shots, test_shots = target_shot_split(ds_target, target_split)
    energy_by_shot = ds_target["energy_mhd_MJ"].max("time_idx")
    train_energy = float(energy_by_shot.sel({EPISODE_DIM: train_shots}).item())
    test_energies = energy_by_shot.sel({EPISODE_DIM: test_shots}).values
    # Every synthetic shot holds one stored energy, and the test shots hold larger ones
    assert np.isclose(scales["mast"]["energy_mhd_MJ"], train_energy)
    assert (test_energies > train_energy).all()
    assert set(scales) == {"cmod", "mast"}


def _training_part(device: str, times: list[list[float]], fresh_equilibrium: list[list[float]]) -> xr.Dataset:
    """Build a training part of one device, NaN times past the end of a shot"""
    dims = (EPISODE_DIM, TIME_DIM)
    return xr.Dataset({"ds_source": device, "fresh_equilibrium": (dims, fresh_equilibrium)}, coords={TIME_COORD: (dims, times)})


def test_training_counts_skip_padding_and_held_reconstructions():
    long_shot, short_shot = [0.0, 0.1, 0.2, 0.3], [0.0, 0.1, np.nan, np.nan]
    power_balance_parts = [
        _training_part("mast", [long_shot, short_shot], [[1.0, 0.0, 1.0, 0.0], [1.0, 0.0, np.nan, np.nan]]),
        _training_part("mast", [long_shot], [[1.0, 1.0, 1.0, 1.0]]),
        _training_part("d3d", [short_shot], [[1.0, 1.0, np.nan, np.nan]]),
    ]
    profile_parts = [_training_part("mast", [short_shot, short_shot, long_shot], [[1.0] * 4] * 3)]
    profile_parts.append(_training_part("d3d", [short_shot], [[1.0] * 4]))

    counts = training_counts(power_balance_parts, profile_parts)

    assert counts["mast"] == {"shots": 3, "fresh_profile": 8, "every_timeslice": 10, "fresh_equilibrium": 7}
    assert counts["d3d"] == {"shots": 1, "fresh_profile": 2, "every_timeslice": 2, "fresh_equilibrium": 2}


@pytest.mark.parametrize(("target_shots", "target_share"), [(1, 0.1414), (10, 0.2513), (137, 0.4775), (500, 0.5)])
def test_weights_give_target_its_share_of_counted_timeslices(tmp_path, target_shots, target_share):
    """Weighted sum over the counted timeslices splits as the shares, whatever the length of the shots of a device"""
    dataset_paths = {device: tmp_path / device for device in ("cmod", "mast", "d3d")}
    load_config(
        PowerBalanceStudy.Config(
            study_name="test-weights",
            working_dir_base=tmp_path,
            dataset_paths=dataset_paths,
            target_device="d3d",
            target_pivot_shot=1,
            training_datasets=("cmod_mast",),
        )
    )
    counts = {
        "cmod": {"shots": 802, "fresh_profile": 40_000},
        "mast": {"shots": 1696, "fresh_profile": 90_000},
        "d3d": {"shots": target_shots, "fresh_profile": 130 * target_shots},
    }
    shares = Study.weighted_device_shares(counts)
    weights = Study.make_weighted_device_weights(shares, counts, "fresh_profile")

    loss_by_device = {device: weight * counts[device]["fresh_profile"] for device, weight in weights.items()}
    total_timeslices = sum(device_counts["fresh_profile"] for device_counts in counts.values())
    assert sum(loss_by_device.values()) == pytest.approx(total_timeslices)
    assert loss_by_device["d3d"] / total_timeslices == pytest.approx(target_share, abs=1e-4)
    assert loss_by_device["cmod"] == pytest.approx(loss_by_device["mast"])
