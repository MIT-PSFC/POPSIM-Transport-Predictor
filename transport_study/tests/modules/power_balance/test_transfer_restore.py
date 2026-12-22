"""A power balance transfer case keeps the p_oh / p_rad submodules of its own prereq cases (PowerBalanceTRB.model_init).

The finetune restores the whole env from the checkpoint of its pretrain twin,
which carries the pretrain's submodules, then puts back the submodules its p_oh / p_rad prereqs trained.
A case without a dedicated P_rad has no p_rad prereq, and its module holds no P_rad submodule.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from popsim.ml.checkpointing import (
    TrainState,
    create_default_checkpoint_manager,
    save_train_state,
)

from transport_study.modules.power_balance.p_oh.trb import OhmicPowerTRB
from transport_study.modules.power_balance.p_rad.trb import RadiatedPowerTRB
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.modules.trb_utils import CHECKPOINT_FORMAT, submodule_config_dict
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs

SUBMODULE_TRBS = {"p_oh_predictor": OhmicPowerTRB, "p_rad_predictor": RadiatedPowerTRB}


def _shifted(model, offset: float):
    """model with every float leaf shifted by offset, standing in for trained weights."""
    return jax.tree.map(lambda leaf: leaf + offset if eqx.is_inexact_array(leaf) else leaf, model)


def _save(model, checkpoint_dir) -> None:
    manager = create_default_checkpoint_manager(checkpoint_dir, checkpoint_format=CHECKPOINT_FORMAT)
    save_train_state(TrainState(step=1, epoch=1, model=model, opt_state={"dummy": jnp.zeros(1)}), manager, loss=0.0)


def _float_leaves(model) -> list[np.ndarray]:
    return [np.asarray(leaf) for leaf in jax.tree.leaves(eqx.filter(model, eqx.is_inexact_array))]


@pytest.mark.parametrize("dedicated_p_rad", [True, False], ids=["dedicated_p_rad", "no_dedicated_p_rad"])
def test_transfer_restores_pretrain_then_its_own_submodules(dedicated_p_rad, synthetic_device_stores, tmp_path, monkeypatch):
    study = PowerBalanceStudy(
        PowerBalanceStudy.Config(
            study_name="test-transfer-restore",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            **ONE_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            model_types=("sciml-taue-nn",),
            data_normalization_methods=("dimensionless-fgw",),
            domain_adaptation_methods=("none", "transfer"),
            num_target_shots_options=(1,),
            dedicated_p_rad_options=(dedicated_p_rad,),
        )
    )
    # The synthetic shots are shorter than the study's training segments
    base_dataloader_config = study.base_dataloader_config
    monkeypatch.setattr(
        study,
        "base_dataloader_config",
        lambda case: {**base_dataloader_config(case), "segment_length_train": 20, "segment_overlap_train": 10},
    )
    write_hyperparam_tuned_configs(study)
    case = next(case for case in study.cases if case.domain_adaptation == "transfer" and case.model_type == "sciml-taue-nn")
    train_config = study.make_train_config(case)
    _, train_dl, _, _ = PowerBalanceTRB.get_dataloaders(train_config.dataloader_config)

    # The prereq submodules as trained, their own transfer restore is not under test here
    expected_names = ["p_oh_predictor", "p_rad_predictor"] if dedicated_p_rad else ["p_oh_predictor"]
    assert list(train_config.model_init_config["submodules"]) == expected_names
    submodule_configs, trained_submodules = {}, {}
    for offset, name in enumerate(expected_names, start=1):
        submodule_trb = SUBMODULE_TRBS[name]
        submodule_config = submodule_config_dict(train_config.model_init_config["submodules"][name])
        submodule_config["model_init_config"] = {**submodule_config["model_init_config"], "transfer_checkpoint": None}
        submodule_config["checkpoint_dir"] = str(tmp_path / name)
        trained_submodules[name] = _shifted(submodule_trb.model_init(train_dl, submodule_config["model_init_config"]), float(offset))
        _save(trained_submodules[name], submodule_config["checkpoint_dir"])
        submodule_configs[name] = submodule_config
    model_init_config = {**train_config.model_init_config, "submodules": submodule_configs}

    # A pretrain whose submodules differ from the prereq ones
    pretrain_env = PowerBalanceTRB.model_init(train_dl, {**model_init_config, "transfer_checkpoint": None})
    pretrained_env = _shifted(pretrain_env, 100.0)
    _save(pretrained_env, tmp_path / "pretrain")

    finetune_env = PowerBalanceTRB.model_init(train_dl, {**model_init_config, "transfer_checkpoint": str(tmp_path / "pretrain")})

    if not dedicated_p_rad:
        assert finetune_env.module.p_rad_predictor is None
    for name, trained_submodule in trained_submodules.items():
        for restored, trained in zip(_float_leaves(getattr(finetune_env.module, name)), _float_leaves(trained_submodule), strict=True):
            np.testing.assert_array_equal(restored, trained)
    for restored, pretrained in zip(
        _float_leaves(finetune_env.module.taue_predictor), _float_leaves(pretrained_env.module.taue_predictor), strict=True
    ):
        np.testing.assert_array_equal(restored, pretrained)
