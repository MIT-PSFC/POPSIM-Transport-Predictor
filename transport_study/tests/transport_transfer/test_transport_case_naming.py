"""Literal case-name regression tests for the transport transfer study.

str(case) names checkpoint dirs, result files, tuned-config paths, wandb projects, and SLURM job names,
so its format must never drift.
"""

from pathlib import Path

import pytest

from transport_study.config import load_config
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

# Horizon tokens of every hyperparam case with a state
HYPERPARAM_HORIZON_TOKENS = ".hz_gtf.blend_0.25.coin_0.25"


@pytest.fixture
def loaded_config():
    return load_config(
        TransportStudy.Config(
            study_name="test-transport-case-naming",
            dataset_paths={"cmod-low1": Path("path/to/cmod_low1.nc"), "cmod-high": Path("path/to/cmod_high.nc")},
            target_device="cmod-high",
            target_pivot_shot=1,
            training_datasets=("cmod-low1",),
        )
    )


def _case(**overrides):
    kwargs = {
        "model_type": "sciml-taue-shape",
        "training_data": "cmod-low1",
        "domain_adaptation": None,
        "freeze_submodules": True,
        "num_target_shots": 0,
    }
    kwargs.update(overrides)
    return TransportStudy.Case(**kwargs)


def test_source_trained_case_name(loaded_config):
    # The circular default and the stage none leave no token
    assert str(_case()) == "case.sciml-taue-shape.td_cmod-low1.norm_dimensionless-fgw.freeze_True"


def test_stat_stage_reaches_every_prereq(loaded_config):
    """Submodules of a sciml-taue-shape case train under its feature set and stat stage, its hyperparam case under the tuned ones"""
    case = _case(data_normalization="engineering", stat_normalization="impute-local", domain_adaptation="weighted", num_target_shots=3)
    assert str(case) == "case.sciml-taue-shape.td_cmod-low1.norm_engineering.stat_impute-local.freeze_True.targ_3.da_weighted"
    tail = "td_cmod-low1.norm_engineering.stat_impute-local.targ_3.da_weighted"
    assert {str(prereq) for prereq in case.prereqs} == {
        f"case.sciml-taue-shape.td_cmod-low1.norm_dimensionless-fgw{HYPERPARAM_HORIZON_TOKENS}",
        f"case.power_balance.{tail}",
        f"case.profile.{tail}",
    }
    power_balance_case = next(prereq for prereq in case.prereqs if prereq.model_type == "power_balance")
    assert {f"case.p_oh.{tail}", f"case.p_rad.{tail}"} <= {str(prereq) for prereq in power_balance_case.prereqs}


def test_exnihilo_case_name(loaded_config):
    # Only sciml-taue-shape has submodules to freeze, every other type sits at the unfrozen hyperparam value with no token
    case = _case(model_type="dd-transformer", training_data="exnihilo", freeze_submodules=False, num_target_shots=5)
    assert str(case) == "case.dd-transformer.td_exnihilo.norm_dimensionless-fgw.targ_5"


def test_domain_adaptation_case_name(loaded_config):
    case = _case(domain_adaptation="transfer", num_target_shots=3)
    assert str(case) == "case.sciml-taue-shape.td_cmod-low1.norm_dimensionless-fgw.freeze_True.targ_3.da_transfer"


@pytest.mark.parametrize(("geometry_builder", "suffix"), [("circular", ""), ("miller", ".geom_miller")])
def test_torax_geometry_token(loaded_config, geometry_builder, suffix):
    """Name the miller geometry with its token and leave the circular default suppressed"""
    case = _case(model_type="sciml-torax-gyrobohm", freeze_submodules=False, geometry_builder=geometry_builder)
    assert str(case) == f"case.sciml-torax-gyrobohm.td_cmod-low1.norm_dimensionless-fgw{suffix}"


def test_submodule_prereq_case_names(loaded_config):
    """sciml-taue-shape needs a power_balance and a profile case, and the power_balance case needs p_oh and p_rad.

    Submodule cases sit at the unfrozen hyperparam default, so their names carry no freeze token.
    """
    prereq_names = {str(prereq) for prereq in _case().prereqs}
    assert {"case.power_balance.td_cmod-low1.norm_dimensionless-fgw", "case.profile.td_cmod-low1.norm_dimensionless-fgw"} <= prereq_names

    power_balance_case = next(prereq for prereq in _case().prereqs if prereq.model_type == "power_balance")
    power_balance_prereq_names = {str(prereq) for prereq in power_balance_case.prereqs}
    assert {"case.p_oh.td_cmod-low1.norm_dimensionless-fgw", "case.p_rad.td_cmod-low1.norm_dimensionless-fgw"} <= power_balance_prereq_names


def test_target_shot_order_reaches_every_prereq(loaded_config):
    """A sciml-taue-shape case's power_balance and profile prereqs, and their p_oh and p_rad, train on the same target shots."""
    case = _case(domain_adaptation="weighted", num_target_shots=3, target_shot_order="spanning")
    assert str(case) == "case.sciml-taue-shape.td_cmod-low1.norm_dimensionless-fgw.freeze_True.targ_3.order_spanning.da_weighted"

    prereq_names = {str(prereq) for prereq in case.prereqs}
    assert "case.power_balance.td_cmod-low1.norm_dimensionless-fgw.targ_3.order_spanning.da_weighted" in prereq_names
    assert "case.profile.td_cmod-low1.norm_dimensionless-fgw.targ_3.order_spanning.da_weighted" in prereq_names
    power_balance_case = next(prereq for prereq in case.prereqs if prereq.model_type == "power_balance")
    power_balance_prereq_names = {str(prereq) for prereq in power_balance_case.prereqs}
    assert "case.p_oh.td_cmod-low1.norm_dimensionless-fgw.targ_3.order_spanning.da_weighted" in power_balance_prereq_names


def test_non_torax_rejects_miller_geometry(loaded_config):
    """An axis a model type ignores must hold its pinned value, a case spelled otherwise names no grid case"""
    with pytest.raises(ValueError, match=r"dd-transformer ignores .*geometry_builder"):
        _case(model_type="dd-transformer", freeze_submodules=False, geometry_builder="miller")


def test_cases_are_hashable_and_set_stable(loaded_config):
    assert _case() in {_case()}
    assert hash(_case()) == hash(_case())


@pytest.mark.parametrize("model_type", ["dd-transformer", "sciml-torax-gyrobohm"])
def test_multiobjective_case_name_and_shared_sweep(loaded_config, model_type):
    """A multiobjective case carries mo_True and tunes on the plain case's sweep."""
    case = _case(model_type=model_type, freeze_submodules=False, domain_adaptation="weighted", num_target_shots=3, multiobjective=True)
    assert str(case) == f"case.{model_type}.td_cmod-low1.norm_dimensionless-fgw.mo_True.targ_3.da_weighted"
    assert str(case.prereqs[0]) == f"case.{model_type}.td_cmod-low1.norm_dimensionless-fgw{HYPERPARAM_HORIZON_TOKENS}"


def test_sciml_rejects_multiobjective(loaded_config):
    # sciml-taue-shape always anchors its submodules, the axis does not apply to it
    with pytest.raises(ValueError, match=r"sciml-taue-shape ignores .*multiobjective"):
        _case(multiobjective=True)


@pytest.mark.parametrize("model_type", ["dd-reservoir", "dd-cnn"])
def test_plain_data_driven_case_names_and_no_multiobjective(loaded_config, model_type):
    """Name a reservoir or CNN case with no token of an axis it ignores, and refuse a multiobjective one"""
    case = _case(model_type=model_type, freeze_submodules=False, domain_adaptation="weighted", num_target_shots=3)
    assert str(case) == f"case.{model_type}.td_cmod-low1.norm_dimensionless-fgw.targ_3.da_weighted"
    assert str(case.prereqs[0]) == f"case.{model_type}.td_cmod-low1.norm_dimensionless-fgw{HYPERPARAM_HORIZON_TOKENS}"
    exnihilo_case = _case(model_type=model_type, training_data="exnihilo", freeze_submodules=False, num_target_shots=5)
    assert str(exnihilo_case) == f"case.{model_type}.td_exnihilo.norm_dimensionless-fgw.targ_5"
    with pytest.raises(ValueError, match=rf"{model_type} ignores .*multiobjective"):
        _case(model_type=model_type, freeze_submodules=False, multiobjective=True)


def test_model_size_case_name_and_sized_sciml_prereqs(loaded_config):
    case = _case(model_type="dd-transformer", freeze_submodules=False, domain_adaptation="weighted", num_target_shots=3, model_size="half")
    assert str(case) == "case.dd-transformer.td_cmod-low1.norm_dimensionless-fgw.size_half.targ_3.da_weighted"
    # sciml-taue-shape composes its prereqs' nets, so they and the power balance's p_oh / p_rad take its size
    sciml_case = _case(freeze_submodules=False, model_size="max")
    prereq_sizes = {prereq.model_type: prereq.model_size for prereq in sciml_case.prereqs if not prereq.is_hyperparam_case()}
    assert prereq_sizes == {"power_balance": "max", "profile": "max"}
    power_balance_prereq = next(prereq for prereq in sciml_case.prereqs if prereq.model_type == "power_balance")
    assert [prereq.model_size for prereq in power_balance_prereq.prereqs if prereq.model_type in ("p_oh", "p_rad")] == ["max", "max"]


def test_horizon_method_reaches_power_balance_prereq_alone(loaded_config):
    """The power_balance prereq of a gtf case trains under gtf, while profile, p_oh, and p_rad carry no state and keep the data method"""
    horizon_axes = {"horizon_method": "gtf", "gtf_alpha_blend": 0.25, "gtf_alpha_coin": 0.25}
    case = _case(freeze_submodules=False, domain_adaptation="weighted", num_target_shots=3, **horizon_axes)
    tail = "td_cmod-low1.norm_dimensionless-fgw"
    assert str(case) == f"case.sciml-taue-shape.{tail}.hz_gtf.blend_0.25.coin_0.25.targ_3.da_weighted"
    power_balance_case, profile_case = case.submodule_prereqs()
    assert str(power_balance_case) == f"case.power_balance.{tail}.hz_gtf.blend_0.25.coin_0.25.targ_3.da_weighted"
    assert str(profile_case) == f"case.profile.{tail}.targ_3.da_weighted"
    assert [str(prereq) for prereq in power_balance_case.submodule_prereqs()] == [
        f"case.p_oh.{tail}.targ_3.da_weighted",
        f"case.p_rad.{tail}.targ_3.da_weighted",
    ]
    # Every horizon method tunes on one sweep
    noise_case = case.replace(horizon_method="noise", gtf_alpha_blend=1.0, gtf_alpha_coin=0.0)
    assert noise_case.get_hyperparam_prereq() == case.get_hyperparam_prereq()
