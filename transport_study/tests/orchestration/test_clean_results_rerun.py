"""A run after clean_results writes the results of a trained study again from its kept checkpoints, without training.

A small power balance study trains on the synthetic stores: a sciml-taue-nn case with its p_oh and p_rad prereqs, 2 seeds each.
Its results are then cleaned as run_study does with clean_results, and the same serial pass runs again.
"""

import numpy as np
import popsim.ml.launch
import pytest
import xarray as xr

import transport_study.orchestration.study as study_module
from transport_study.orchestration.seed_results import (
    EPOCH_DIM,
    SEED_BEST_EPOCH_VAR,
    SEED_VAL_LOSS_VAR,
)
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT
from transport_study.tests.serial_runs import run_case_seeds
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs


def _model_file_mtimes(study: PowerBalanceStudy) -> dict[str, int]:
    """Modification time of every file below the model dir of the study, by path"""
    return {str(path): path.stat().st_mtime_ns for path in study.model_dir.rglob("*") if path.is_file()}


@pytest.mark.slow
def test_rerun_after_clean_results_reproduces_results_without_training(synthetic_device_stores, tmp_path, monkeypatch):
    """Results written again after clean_results match the results of the training run

    Before the clean:
    - p_oh, p_rad, and sciml-taue-nn are trained with 2 seeds each and merged
    - each model dir holds the best checkpoint and the history file of each seed, and the copy of the best
    - the validation history of every seed is in the case result, its lowest loss that of the best checkpoint of the seed, at its epoch

    After the clean, the same pass:
    1. calls the training launcher for no seed
    2. writes no file below the model dir
    3. writes a result file per case that matches the first within float tolerance, the best seed and the best epochs included
    """
    study_config = PowerBalanceStudy.Config(
        study_name="test-clean-results-rerun",
        working_dir_base=tmp_path,
        dataset_paths=synthetic_device_stores,
        target_device="mast",
        **ONE_TEST_SHOT_SPLIT,
        debug=True,
        training_datasets=("cmod",),
        model_types=("sciml-taue-nn",),
        data_normalization_methods=("dimensionless-fgw",),
        domain_adaptation_methods=("none",),
        num_target_shots_options=(0,),
    )
    study = PowerBalanceStudy(study_config)
    # The synthetic shots are shorter than the training segments of the study
    base_dataloader_config = study.base_dataloader_config

    def short_segment_dataloader_config(case):
        dataloader_config = base_dataloader_config(case)
        return {**dataloader_config, "segment_length_train": 20, "segment_overlap_train": 10}

    monkeypatch.setattr(study, "base_dataloader_config", short_segment_dataloader_config)
    write_hyperparam_tuned_configs(study)
    case = next(case for case in study.cases if case.model_type == "sciml-taue-nn")
    trained_cases = [*case.prereqs, case]

    run_case_seeds(study, case)
    results_trained = {}
    for trained_case in trained_cases:
        result_path = study.result_path(trained_case)
        results_trained[str(trained_case)] = xr.load_dataset(result_path)
    for result_trained in results_trained.values():
        val_loss_history = result_trained["val_loss_history"]
        lowest_val_losses = val_loss_history.min(EPOCH_DIM)
        lowest_val_loss_epochs = val_loss_history.idxmin(EPOCH_DIM)
        np.testing.assert_allclose(lowest_val_losses.values, result_trained[SEED_VAL_LOSS_VAR].values)
        np.testing.assert_array_equal(lowest_val_loss_epochs.values, result_trained[SEED_BEST_EPOCH_VAR].values)
    model_mtimes_trained = _model_file_mtimes(study)

    PowerBalanceStudy.clean_working_dir(study_config, clean_results=True)
    study.result_dir.mkdir(parents=True, exist_ok=True)

    def refuse_training(train_config, logger=None):
        raise AssertionError("a seed of a merged case was trained")

    # 1. The serial launcher and the one a job script calls both refuse
    monkeypatch.setattr(study_module, "launch_train", refuse_training)
    monkeypatch.setattr(popsim.ml.launch, "launch_train", refuse_training)
    run_case_seeds(study, case)

    # 2. The checkpoints and tuned configs are the files the training run left
    model_mtimes_rerun = _model_file_mtimes(study)
    assert model_mtimes_rerun == model_mtimes_trained
    # 3. Every case has its result again
    for trained_case in trained_cases:
        result_path = study.result_path(trained_case)
        result_rerun = xr.load_dataset(result_path)
        result_trained = results_trained[str(trained_case)]
        assert result_rerun.attrs == result_trained.attrs
        xr.testing.assert_allclose(result_rerun, result_trained, rtol=1e-5, atol=1e-8)
