"""Literal case-name regression tests.

str(case) names checkpoint dirs, result files, tuned-config paths, wandb
projects, and SLURM job names, so its format must never drift.
"""

from pathlib import Path

import pytest

from transport_study.config import load_config
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy


@pytest.fixture
def loaded_config():
    return load_config(
        PowerBalanceStudy.Config(
            study_name="test-case-naming",
            dataset_paths={"cmod-low1": Path("path/to/cmod_low1.nc"), "cmod-high": Path("path/to/cmod_high.nc")},
            target_device="cmod-high",
            target_test_set_size=5,
            training_datasets=("cmod-low1",),
        )
    )


def _case(**overrides):
    kwargs = {
        "model_type": "sciml-taue-nn",
        "training_data": "cmod-low1",
        "data_normalization": "normalized-fgw",
        "stat_normalization": "coral",
        "domain_adaptation": None,
        "freeze_submodules": True,
        "num_target_shots": 0,
    }
    kwargs.update(overrides)
    return PowerBalanceStudy.Case(**kwargs)


def test_source_trained_case_name(loaded_config):
    assert str(_case()) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.freeze_True"


def test_exnihilo_case_name(loaded_config):
    # Unfrozen is the default, so it leaves no freeze token
    case = _case(
        model_type="dd-mlp",
        training_data="exnihilo",
        data_normalization="engineering",
        stat_normalization="none",
        freeze_submodules=False,
        num_target_shots=5,
    )
    assert str(case) == "case.dd-mlp.td_exnihilo.norm_engineering.targ_5"


def test_domain_adaptation_case_name(loaded_config):
    case = _case(domain_adaptation="transfer", num_target_shots=3)
    assert str(case) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.freeze_True.targ_3.da_transfer"


def test_target_shot_order_case_name(loaded_config):
    # The base (ascending) order leaves no token, every other order follows targ_
    case = _case(domain_adaptation="transfer", num_target_shots=3, target_shot_order="spanning")
    assert str(case) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.freeze_True.targ_3.order_spanning.da_transfer"


def test_cases_are_hashable_and_set_stable(loaded_config):
    assert _case() in {_case()}
    assert hash(_case()) == hash(_case())


def test_multiobjective_case_name_and_shared_sweep(loaded_config):
    """A multiobjective transformer carries mo_True and tunes on the plain transformer's sweep."""
    case = _case(
        model_type="dd-transformer",
        stat_normalization="none",
        freeze_submodules=False,
        domain_adaptation="weighted",
        num_target_shots=3,
        multiobjective=True,
    )
    assert str(case) == "case.dd-transformer.td_cmod-low1.norm_normalized-fgw.mo_True.targ_3.da_weighted"
    assert str(case.prereqs[0]) == "case.dd-transformer.td_cmod-low1.norm_normalized-fgw"


def test_sciml_rejects_multiobjective(loaded_config):
    # The sciml types anchor their submodules regardless, the axis does not apply to them
    with pytest.raises(ValueError, match=r"sciml-taue-nn ignores .*multiobjective"):
        _case(multiobjective=True)


def test_no_dedicated_p_rad_case_name_shared_sweep_and_prereqs(loaded_config):
    """A case without a dedicated P_rad carries prad_False, tunes on the sweep of the case with one, and restores no p_rad"""
    case = _case(freeze_submodules=False, domain_adaptation="weighted", num_target_shots=3, dedicated_p_rad=False)
    assert str(case) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.prad_False.targ_3.da_weighted"
    dedicated_case = case.replace(dedicated_p_rad=True)
    assert str(dedicated_case) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.targ_3.da_weighted"
    assert case.get_hyperparam_prereq() == dedicated_case.get_hyperparam_prereq()
    # The p_oh prereq is the one the case with a dedicated P_rad restores, so a child study borrows it
    assert [str(prereq) for prereq in case.submodule_prereqs()] == [
        "case.p_oh.td_cmod-low1.norm_normalized-fgw.stat_coral.targ_3.da_weighted"
    ]
    assert case.submodule_prereqs()[0] == dedicated_case.submodule_prereqs()[0]
    assert [prereq.model_type for prereq in dedicated_case.submodule_prereqs()] == ["p_oh", "p_rad"]
    # Its pretrain twin goes without a P_rad too, a restore needs the same structure
    transfer_case = case.replace(domain_adaptation="transfer")
    assert (
        str(transfer_case.transfer_pretrain_case())
        == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.prad_False.targ_3.da_transfer_pretrain"
    )


def test_model_size_case_name_shared_sweep_and_prereq_sizes(loaded_config):
    """A max-size case carries size_max and tunes on the plain case's sweep.
    Its p_oh / p_rad prereqs and its pretrain twin take its size, so the whole model is sized.
    """
    case = _case(freeze_submodules=False, domain_adaptation="transfer", num_target_shots=3, model_size="max")
    assert str(case) == "case.sciml-taue-nn.td_cmod-low1.norm_normalized-fgw.stat_coral.size_max.targ_3.da_transfer"
    plain_case = case.replace(model_size="default")
    assert case.get_hyperparam_prereq() == plain_case.get_hyperparam_prereq()
    submodule_prereqs = [prereq for prereq in case.prereqs if prereq.model_type in ("p_oh", "p_rad")]
    assert [str(prereq) for prereq in submodule_prereqs] == [
        "case.p_oh.td_cmod-low1.norm_normalized-fgw.stat_coral.size_max.targ_3.da_transfer",
        "case.p_rad.td_cmod-low1.norm_normalized-fgw.stat_coral.size_max.targ_3.da_transfer",
    ]
    assert case.transfer_pretrain_case().model_size == "max"


def test_scalinglaw_sizes_through_its_submodules(loaded_config):
    # The scaling law sizes no network, its p_oh and p_rad submodules do
    case = _case(model_type="sciml-taue-scalinglaw", freeze_submodules=False, model_size="half")
    assert [prereq.model_size for prereq in case.prereqs if prereq.model_type in ("p_oh", "p_rad")] == ["half", "half"]


def test_metal_feature_set_case_name(loaded_config):
    # A wall-flag set is one data_normalization value, and no stat stage leaves no token
    case = _case(model_type="dd-mlp", data_normalization="normalized-debye-metal", stat_normalization="none", freeze_submodules=False)
    assert str(case) == "case.dd-mlp.td_cmod-low1.norm_normalized-debye-metal"
