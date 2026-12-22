"""The pretrain twin every transfer case fine-tunes from (Study.Case.transfer_pretrain_case).

The cases without a stat stage share one twin, the addition case at 0 target shots.
A fitted stat stage keeps one transfer_pretrain twin per num_target_shots, its statistics are fitted on historic + n target shots.
"""

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pytest
import xarray as xr
from popsim.ml.launch import resolve_transition_frac

from transport_study import EPISODE_DIM
from transport_study.config import config
from transport_study.modules.normalization import (
    EMBEDDING_FEATURE_SET,
    FITTED_STAT_STAGES,
    GLOBAL_STAT_STAGES,
    STAT_STAGES,
)
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.orchestration.organize_data import (
    TrainingData,
    get_train_test_datasets,
    get_transfer_pretrain_datasets,
)
from transport_study.orchestration.target_shots import BASE_TARGET_SHOT_ORDER, TARGET_SHOT_ORDERS, TargetSplit
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs


def _study(store_paths: dict, working_dir_base, num_target_shots_options: tuple[int, ...], **config_overrides) -> PowerBalanceStudy:
    """cmod the source and mast the target, the highest-hazard of the 3 synthetic target shots held out for testing"""
    return PowerBalanceStudy(
        PowerBalanceStudy.Config(
            study_name="test-transfer-pretrain-twin",
            working_dir_base=working_dir_base,
            dataset_paths=store_paths,
            target_device="mast",
            **ONE_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            domain_adaptation_methods=("none", "transfer"),
            model_types=("dd-mlp", "sciml-taue-nn"),
            data_normalization_methods=("dimensionless-fgw",),
            stat_normalization_methods=("none", "coral"),
            num_target_shots_options=num_target_shots_options,
            **config_overrides,
        )
    )


@pytest.fixture
def study(synthetic_device_stores, tmp_path) -> PowerBalanceStudy:
    """One target test shot, so 2 target shots remain for training."""
    return _study(synthetic_device_stores, tmp_path, num_target_shots_options=(1, 2))


def _case(**overrides) -> PowerBalanceStudy.Case:
    kwargs: dict[str, Any] = {
        "model_type": "dd-mlp",
        "training_data": "cmod",
        "data_normalization": "dimensionless-fgw",
        "stat_normalization": "none",
        "domain_adaptation": "transfer",
        # The mlp has no submodules, its freeze axis is pinned to the hyperparam value
        "freeze_submodules": False,
        "num_target_shots": 1,
    }
    kwargs.update(overrides)
    return PowerBalanceStudy.Case(**kwargs)


@pytest.mark.parametrize("stat_normalization", STAT_STAGES)
def test_twin_target_shots_follow_stat_stage(study, stat_normalization):
    twins = [_case(stat_normalization=stat_normalization, num_target_shots=n).transfer_pretrain_case() for n in (1, 2)]

    if stat_normalization in FITTED_STAT_STAGES:
        assert all(twin.domain_adaptation == "transfer_pretrain" for twin in twins)
        assert [twin.num_target_shots for twin in twins] == [1, 2]
    else:
        assert twins[0] == twins[1]
        assert (twins[0].domain_adaptation, twins[0].num_target_shots) == ("addition", 0)


def test_case_grid_holds_one_twin_without_stat_stage_per_combination(study):
    twin_counts = Counter(
        (case.model_type, case.stat_normalization, case.domain_adaptation)
        for case in study.cases
        if case.domain_adaptation in ("addition", "transfer_pretrain")
    )

    # Both shot counts share the twin without a stat stage, coral has one per shot count
    mlp_twin_counts = {key: count for key, count in twin_counts.items() if key[0] == "dd-mlp"}
    assert mlp_twin_counts == {("dd-mlp", "none", "addition"): 1, ("dd-mlp", "coral", "transfer_pretrain"): 2}


@pytest.mark.parametrize(
    ("domain_adaptation", "stat_normalization", "impossible"),
    [
        # Nothing to finetune on
        ("transfer", "none", True),
        # Transfer pretrain needs at least one target shot of data to fit a stat stage
        ("transfer_pretrain", "coral", True),
        # Without a stat stage to fit it repeats the addition case at 0 target shots
        ("transfer_pretrain", "none", True),
        ("addition", "none", False),
        # A fitted stat stage needs at least one target shot
        ("weighted", "zscore-local", True),
        ("addition", "zscore-local", True),
        ("weighted", "impute-local", True),
        ("weighted", "coral", True),
        # A global stage gives the target the statistics of the sources
        ("weighted", "zscore-global", False),
        ("addition", "impute-global", False),
        # Without a stat stage a case works with zero target shots
        ("weighted", "none", False),
        ("addition", "none", False),
        # A da None case never sees the target
        (None, "zscore-local", False),
        # CORAL without target shots is the identity, the case without a stat stage
        (None, "coral", True),
    ],
)
def test_zero_target_shot_impossibility(study, domain_adaptation, stat_normalization, impossible):
    case = _case(domain_adaptation=domain_adaptation, stat_normalization=stat_normalization, num_target_shots=0)
    assert case.is_impossible() == impossible


def test_grid_keeps_coral_hyperparam_case(synthetic_device_stores, tmp_path):
    """The source-only hyperparam case is the identity under CORAL, and every other case is built on it"""
    study = _study(synthetic_device_stores, tmp_path, num_target_shots_options=(1,), hyperparam_stat_normalization="coral")
    source_only_coral_cases = [case for case in study.cases if case.domain_adaptation is None and case.stat_normalization == "coral"]
    assert source_only_coral_cases
    assert all(case.is_hyperparam_case() for case in source_only_coral_cases)
    assert any(case.domain_adaptation == "transfer" for case in study.cases)


@pytest.mark.parametrize(
    ("stat_normalization", "impossible"),
    [
        # CORAL on the target alone is the identity, the case without a stat stage
        ("coral", True),
        # A z-score of the target alone is well-posed, and the global one is the same
        ("zscore-local", False),
        ("zscore-global", True),
        ("impute-local", False),
        ("impute-global", True),
        ("none", False),
    ],
)
def test_exnihilo_impossibility(study, stat_normalization, impossible):
    case = _case(training_data="exnihilo", domain_adaptation=None, stat_normalization=stat_normalization, num_target_shots=1)
    assert case.is_impossible() == impossible


@pytest.mark.parametrize("domain_adaptation", ["transfer", "transfer_pretrain", "weighted", "addition"])
def test_global_stage_drops_transfer_and_its_twin_alone(study, domain_adaptation):
    for stat_normalization in GLOBAL_STAT_STAGES:
        case = _case(domain_adaptation=domain_adaptation, stat_normalization=stat_normalization)
        assert case.is_impossible() == domain_adaptation.startswith("transfer")


@pytest.mark.parametrize(
    ("domain_adaptation", "num_target_shots", "impossible"),
    [
        ("weighted", 0, True),
        ("addition", 0, True),
        ("addition", 1, False),
        ("transfer_pretrain", 1, True),
        ("transfer", 1, True),
        (None, 0, False),
    ],
)
def test_embedding_case_needs_target_shots_from_start_of_training(study, domain_adaptation, num_target_shots, impossible):
    case = _case(data_normalization=EMBEDDING_FEATURE_SET, domain_adaptation=domain_adaptation, num_target_shots=num_target_shots)
    assert case.is_impossible() == impossible


def test_finetune_restores_twin_and_scales_lr0_by_historic_batches(synthetic_device_stores, tmp_path, monkeypatch):
    """The transfer case starts from its twin's checkpoint, the twin itself from scratch on the untouched schedule.

    The finetune trains at lr0 / sqrt(the batches per epoch of the historic training set, its twin's) on the tuned schedule,
    the twin and the exnihilo case at the tuned lr0.
    """
    study = _study(synthetic_device_stores, tmp_path, num_target_shots_options=(1,))
    # The synthetic shots are shorter than the study's training segments, and a batch of 2 gives the historic set more than one batch
    base_dataloader_config = study.base_dataloader_config
    monkeypatch.setattr(
        study,
        "base_dataloader_config",
        lambda case: {**base_dataloader_config(case), "segment_length_train": 20, "segment_overlap_train": 10, "batch_size": 2},
    )
    write_hyperparam_tuned_configs(study)
    case = _case()
    twin = case.transfer_pretrain_case()
    exnihilo_case = _case(training_data="exnihilo", domain_adaptation=None)

    finetune_config = study.make_train_config(case)
    twin_config = study.make_train_config(twin)
    exnihilo_config = study.make_train_config(exnihilo_case)

    assert finetune_config.model_init_config["transfer_checkpoint"] == str(study.trained_model_dir(twin))
    assert not twin_config.model_init_config.get("transfer_checkpoint")
    base_optimizer_config = study.base_optimizer_config()
    assert twin_config.optimizer_config == base_optimizer_config
    assert exnihilo_config.optimizer_config == base_optimizer_config
    _, historic_train_dl, _, _ = PowerBalanceTRB.get_dataloaders(twin_config.dataloader_config)
    batches_per_epoch = len(historic_train_dl)
    assert batches_per_epoch > 1
    base_lr0 = base_optimizer_config["lr0"]
    assert finetune_config.optimizer_config["lr0"] == pytest.approx(base_lr0 / np.sqrt(batches_per_epoch))
    # Every other optimizer setting, the schedule's among them, stays tuned
    assert {**finetune_config.optimizer_config, "lr0": base_lr0} == base_optimizer_config


def test_target_only_stage_trains_longer_on_production_decay(synthetic_device_stores, tmp_path):
    """An exnihilo case trains target_only_max_epochs with target_only_patience, its learning rate decaying as a max_epochs run does.

    The transfer pretrain twin trains max_epochs with patience on the tuned transition_frac, like every case outside the target-only stage.
    """
    study = _study(
        synthetic_device_stores,
        tmp_path,
        num_target_shots_options=(1,),
        max_epochs=120,
        patience=10,
        target_only_max_epochs=480,
        target_only_patience=160,
    )
    # A tuned schedule, its decay a fraction of the run, in place of the base config's absolute transition_steps,
    # as the mlp hyperparam case's tuned config, the one every mlp case merges
    optimizer_config_tuned = {key: value for key, value in study.base_optimizer_config().items() if key != "transition_steps"}
    optimizer_config_tuned["transition_frac"] = 0.5
    hyperparam_case = _case().get_hyperparam_prereq()
    tuned_config = study.make_train_config(hyperparam_case).model_copy(update={"optimizer_config": optimizer_config_tuned})
    study.write_tuned_config(hyperparam_case, tuned_config)

    exnihilo_config = study.make_train_config(_case(training_data="exnihilo", domain_adaptation=None))
    twin_config = study.make_train_config(_case().transfer_pretrain_case())

    assert (exnihilo_config.max_epochs, exnihilo_config.patience) == (480, 160)
    assert (twin_config.max_epochs, twin_config.patience) == (120, 10)
    assert twin_config.optimizer_config == optimizer_config_tuned
    steps_per_epoch = 3
    exnihilo_schedule = resolve_transition_frac(exnihilo_config.optimizer_config, steps_per_epoch, exnihilo_config.max_epochs)
    twin_schedule = resolve_transition_frac(twin_config.optimizer_config, steps_per_epoch, twin_config.max_epochs)
    assert exnihilo_schedule == twin_schedule


def test_both_twins_train_on_same_historic_shots(study):
    """The addition case at 0 target shots trains and tests on the shots of a transfer_pretrain case, whatever its target shots"""
    training_data = TrainingData(sources=["cmod"])
    study_type = "power_balance_transfer"
    addition_split = TargetSplit(num_target_shots=0)
    pretrain_split = TargetSplit(num_target_shots=2)
    addition_parts, addition_test_ds = get_train_test_datasets(training_data, "addition", addition_split, study_type)
    pretrain_parts, _, pretrain_test_ds = get_transfer_pretrain_datasets(training_data, pretrain_split, study_type)

    addition_parts_filled = [part for part in addition_parts if part.sizes[EPISODE_DIM] > 0]
    assert len(addition_parts_filled) == len(pretrain_parts)
    for addition_part, pretrain_part in zip(addition_parts_filled, pretrain_parts, strict=True):
        assert np.atleast_1d(addition_part["ds_source"].values).tolist() == ["cmod"]
        xr.testing.assert_equal(addition_part, pretrain_part)
    xr.testing.assert_equal(addition_test_ds, pretrain_test_ds)


def test_orders_share_case_on_whole_pool(synthetic_device_stores, tmp_path):
    """Every order picks the same shots at 0 shots and at the whole pool of 2, so the grid holds those cases once"""
    study = _study(synthetic_device_stores, tmp_path, num_target_shots_options=(0, 1, 2), target_shot_orders=TARGET_SHOT_ORDERS)

    orders_by_count = defaultdict(set)
    for case in study.cases:
        orders_by_count[case.num_target_shots].add(case.target_shot_order)
    assert orders_by_count == {0: {BASE_TARGET_SHOT_ORDER}, 1: set(TARGET_SHOT_ORDERS), 2: {BASE_TARGET_SHOT_ORDER}}
    assert study.base_order_shot_counts == {0, 2}


def test_submodule_twins_follow_parent(study):
    """A sciml-taue-nn twin restores the p_oh / p_rad twins, pinned to the hyperparam freeze value"""
    twin = _case(model_type="sciml-taue-nn", num_target_shots=2).transfer_pretrain_case()

    submodule_twins = [prereq for prereq in twin.prereqs if prereq.model_type in ("p_oh", "p_rad")]

    assert sorted(prereq.model_type for prereq in submodule_twins) == ["p_oh", "p_rad"]
    for prereq in submodule_twins:
        assert (prereq.domain_adaptation, prereq.num_target_shots) == ("addition", 0)
        assert prereq.freeze_submodules == config.hyperparam_freeze_submodules
