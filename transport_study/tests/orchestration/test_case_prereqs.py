"""Prereq chains the base Case builds through pinned replaces, under both hyperparam multiobjective values."""

from itertools import product

import pytest

from transport_study.config import reset_config
from transport_study.modules.normalization import (
    EMBEDDING_FEATURE_SET,
    FEATURE_SETS,
    GLOBAL_STAT_STAGES,
    STAT_STAGES,
)
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

DATASET_PATHS = {"cmod-low": "path/to/cmod_low.nc", "cmod-high": "path/to/cmod_high.nc"}


def _study(study_cls, tmp_path, **overrides):
    defaults = dict(
        study_name="test_case_prereqs",
        dataset_paths=dict(DATASET_PATHS),
        target_device="cmod-high",
        working_dir_base=tmp_path,
        training_datasets=("cmod-low",),
        data_normalization_methods=("dimensionless-fgw",),
        domain_adaptation_methods=("weighted",),
        num_target_shots_options=(1,),
        target_pivot_shot=1,
    )
    reset_config()
    return study_cls(study_cls.Config(**{**defaults, **overrides}))


@pytest.mark.parametrize("hyperparam_multiobjective", [False, True])
def test_multiobjective_anchor_prereqs_are_the_hyperparam_submodule_cases(tmp_path, hyperparam_multiobjective):
    """A multiobjective transformer depends on the hyperparam p_oh / p_rad cases, whose own flag the pin may set True.

    With hyperparam_multiobjective True the submodule prereqs carry multiobjective True too,
    and must not look for anchor prereqs of their own.
    """
    study = _study(
        PowerBalanceStudy,
        tmp_path,
        model_types=("dd-transformer",),
        multiobjective_options=(True,),
        hyperparam_multiobjective=hyperparam_multiobjective,
    )
    case = next(case for case in study.cases if case.model_type == "dd-transformer" and case.multiobjective)
    anchor_prereqs = sorted(str(prereq) for prereq in case.prereqs if prereq.model_type in ("p_oh", "p_rad"))
    assert len(anchor_prereqs) == 2
    for prereq in case.prereqs:
        if prereq.model_type in ("p_oh", "p_rad"):
            assert prereq.is_hyperparam_case()
            assert prereq.prereqs is None


@pytest.mark.parametrize("hyperparam_multiobjective", [False, True])
def test_transport_multiobjective_prereqs_terminate(tmp_path, hyperparam_multiobjective):
    study = _study(
        TransportStudy,
        tmp_path,
        model_types=("dd-transformer",),
        multiobjective_options=(True,),
        hyperparam_multiobjective=hyperparam_multiobjective,
    )
    case = next(case for case in study.cases if case.model_type == "dd-transformer" and case.multiobjective)
    anchor_types = sorted(prereq.model_type for prereq in case.prereqs if prereq.model_type in ("power_balance", "p_oh"))
    assert anchor_types == ["p_oh", "power_balance"]
    power_balance = next(prereq for prereq in case.prereqs if prereq.model_type == "power_balance")
    assert power_balance.is_hyperparam_case()
    assert sorted(prereq.model_type for prereq in power_balance.prereqs) == ["p_oh", "p_rad"]


def test_a_case_spelled_off_its_pinned_axes_is_rejected(tmp_path):
    """An mlp has no submodules to freeze, so a frozen mlp is not a case the grid could hold."""
    study = _study(PowerBalanceStudy, tmp_path, model_types=("dd-mlp",), multiobjective_options=(False,))
    mlp_case = next(case for case in study.cases if case.model_type == "dd-mlp")
    with pytest.raises(ValueError, match="freeze_submodules"):
        mlp_case.replace(freeze_submodules=not mlp_case.freeze_submodules)
    assert mlp_case.replace_pinned(freeze_submodules=not mlp_case.freeze_submodules) == mlp_case


# Study class and its model type built on submodule cases, or without any in the profile study
@pytest.mark.parametrize(("study_cls", "model_type"), [(ProfileStudy, "sciml-shape-pca"), (TransportStudy, "sciml-taue-shape")])
def test_grid_under_every_set_and_stage(tmp_path, study_cls, model_type):
    """Check which combinations of a feature set and a stat stage train, on a grid with every one of both

    A global stage and the embedding set have no transfer case and no twin.
    Under every other stage a transfer case trains, its prereqs among the cases of the study.
    """
    study = _study(
        study_cls,
        tmp_path,
        model_types=(model_type,),
        data_normalization_methods=FEATURE_SETS,
        stat_normalization_methods=STAT_STAGES,
        domain_adaptation_methods=(None, "weighted", "transfer"),
        num_target_shots_options=(0, 3),
    )
    transfer_combinations = {
        (case.data_normalization, case.stat_normalization)
        for case in study.cases
        if case.model_type == model_type and case.domain_adaptation == "transfer"
    }
    sets_with_transfer = [feature_set for feature_set in FEATURE_SETS if feature_set != EMBEDDING_FEATURE_SET]
    stages_with_transfer = [stat_stage for stat_stage in STAT_STAGES if stat_stage not in GLOBAL_STAT_STAGES]
    assert transfer_combinations == set(product(sets_with_transfer, stages_with_transfer))

    # The grid does not list addition, so an addition case is the twin of the transfer cases without a stat stage
    twins = [case for case in study.cases if case.domain_adaptation in ("addition", "transfer_pretrain")]
    assert {(twin.data_normalization, twin.stat_normalization) for twin in twins} == transfer_combinations
    unseen_target_cases = [case for case in study.cases if case.domain_adaptation == "weighted" and case.num_target_shots == 0]
    assert {case.stat_normalization for case in unseen_target_cases} == {"none", *GLOBAL_STAT_STAGES}
    assert EMBEDDING_FEATURE_SET not in {case.data_normalization for case in unseen_target_cases}
    for case in study.cases:
        assert set(case.prereqs or ()) <= set(study.cases), case
