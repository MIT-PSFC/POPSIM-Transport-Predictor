"""Literal case-name regression tests for the profile study.

str(case) names checkpoint dirs, result files, tuned-config paths, wandb
projects, and SLURM job names, so its format must never drift. The parser in
restore_predictor must invert it exactly.
"""

from pathlib import Path

import pytest

from transport_study.config import load_config
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.profile_transfer.restore_predictor import (
    checkpoint_to_profile_case,
)


@pytest.fixture
def loaded_config():
    return load_config(
        ProfileStudy.Config(
            study_name="test-case-naming",
            dataset_paths={"cmod-low1": Path("path/to/cmod_low1.nc"), "cmod-high": Path("path/to/cmod_high.nc")},
            target_device="cmod-high",
            target_pivot_shot=1,
            training_datasets=("cmod-low1",),
        )
    )


def _case(**overrides):
    kwargs = {
        "model_type": "sciml-shape-pca",
        "training_data": "cmod-low1",
        "domain_adaptation": None,
        "freeze_shapes": True,
        "num_target_shots": 0,
    }
    kwargs.update(overrides)
    return ProfileStudy.Case(**kwargs)


def test_source_trained_case_name(loaded_config):
    assert str(_case()) == "case.sciml-shape-pca.td_cmod-low1.norm_dimensionless-fgw.freeze_True.geom_circular"


def test_exnihilo_case_name(loaded_config):
    case = _case(model_type="dd-mlp", training_data="exnihilo", num_target_shots=7)
    assert str(case) == "case.dd-mlp.td_exnihilo.norm_dimensionless-fgw.freeze_True.geom_circular.targ_7"


def test_domain_adaptation_case_name(loaded_config):
    case = _case(model_type="sciml-torax-gyrobohm", domain_adaptation="addition", num_target_shots=10)
    assert str(case) == "case.sciml-torax-gyrobohm.td_cmod-low1.norm_dimensionless-fgw.freeze_True.geom_circular.targ_10.da_addition"


def test_weighted_case_name(loaded_config):
    case = _case(stat_normalization="coral", domain_adaptation="weighted", num_target_shots=3)
    assert str(case) == "case.sciml-shape-pca.td_cmod-low1.norm_dimensionless-fgw.stat_coral.freeze_True.geom_circular.targ_3.da_weighted"


def test_model_size_case_name(loaded_config):
    # The base size leaves no token, every other size follows the geom_ token
    case = _case(domain_adaptation="weighted", num_target_shots=3, model_size="smallest")
    assert (
        str(case) == "case.sciml-shape-pca.td_cmod-low1.norm_dimensionless-fgw.freeze_True.geom_circular.size_smallest.targ_3.da_weighted"
    )


def test_target_shot_order_case_name(loaded_config):
    case = _case(model_type="dd-mlp", training_data="exnihilo", num_target_shots=7, target_shot_order="descending")
    assert str(case) == "case.dd-mlp.td_exnihilo.norm_dimensionless-fgw.freeze_True.geom_circular.targ_7.order_descending"


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"model_type": "dd-mlp", "training_data": "exnihilo", "num_target_shots": 7},
        {"model_type": "sciml-torax-gyrobohm", "domain_adaptation": "transfer", "num_target_shots": 3},
        {"stat_normalization": "coral", "domain_adaptation": "weighted", "num_target_shots": 3},
        {"model_type": "sciml-torax-qlknn", "geometry_builder": "miller", "domain_adaptation": "addition", "num_target_shots": 1},
        # Unfrozen shapes leave no freeze token
        {"freeze_shapes": False},
        {"freeze_shapes": False, "domain_adaptation": "transfer", "num_target_shots": 3},
        {"domain_adaptation": "weighted", "num_target_shots": 3, "target_shot_order": "spanning"},
        {"model_type": "dd-mlp", "training_data": "exnihilo", "num_target_shots": 7, "target_shot_order": "descending"},
        {"model_size": "max"},
        {"data_normalization": "engineering", "stat_normalization": "impute-local", "freeze_shapes": False},
        {
            "model_type": "dd-randomfeature",
            "domain_adaptation": "weighted",
            "num_target_shots": 3,
            "target_shot_order": "spanning",
            "model_size": "half",
        },
    ],
)
def test_checkpoint_parser_round_trip(loaded_config, overrides):
    case = _case(**overrides)
    parsed = checkpoint_to_profile_case(f"/checkpoints/{case}")
    assert str(parsed) == str(case)
    assert parsed == case
