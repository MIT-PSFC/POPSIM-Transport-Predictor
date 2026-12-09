"""model_init of every TrainRunBuilder on the base config of a sweep, which holds a width fit entry in place of the widths"""

import equinox as eqx
import jax
import pytest
from popsim.ml import TrainConfig

from transport_study.modules.model_types import WIDTH_FIT_KEY
from transport_study.modules.power_balance.p_oh.trb import OhmicPowerTRB
from transport_study.modules.power_balance.trb import PowerBalanceTRB
from transport_study.modules.profile_predictor.trb import ProfilePredictorTRB
from transport_study.modules.transport_predictor.trb import TransportPredictorTRB
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

# The synthetic shots are shorter than the training segments of the studies
SEGMENT_LENGTH = 20
SEGMENT_OVERLAP = 10

# (study, model type of the study, TrainRunBuilder, model type the builder builds, TrainRunBuilder of its dataloaders)
BUILDER_CASES = [
    (PowerBalanceStudy, "dd-mlp", PowerBalanceTRB, "dd-mlp", PowerBalanceTRB),
    (PowerBalanceStudy, "sciml-taue-nn", OhmicPowerTRB, "p_oh", PowerBalanceTRB),
    (ProfileStudy, "dd-mlp", ProfilePredictorTRB, "dd-mlp", ProfilePredictorTRB),
    (TransportStudy, "dd-cnn", TransportPredictorTRB, "dd-cnn", TransportPredictorTRB),
]


def _array_shapes(module) -> list[tuple[int, ...]]:
    arrays = eqx.filter(module, eqx.is_array)
    return [leaf.shape for leaf in jax.tree.leaves(arrays)]


@pytest.mark.parametrize(
    ("study_cls", "study_model_type", "train_run_builder", "built_model_type", "dataloader_builder"),
    BUILDER_CASES,
    ids=[f"{study_cls.STUDY_TYPE}-{built_model_type}" for study_cls, _, _, built_model_type, _ in BUILDER_CASES],
)
def test_model_init_builds_production_architecture_from_sweep_base_config(
    study_cls, study_model_type, train_run_builder, built_model_type, dataloader_builder, synthetic_device_stores, make_synthetic_study
):
    """A sweep trial is built from a config without widths, and gets the arrays of the case trained from that config as the tuned one"""
    study = make_synthetic_study(study_cls, synthetic_device_stores, study_model_type, "addition", SEGMENT_LENGTH, SEGMENT_OVERLAP)
    hyperparam_case = next(case for case in study.cases if case.is_hyperparam_case() and case.model_type == built_model_type)
    # The fixture wrote the base config of every sweep as its tuned config, as skip_tuning does
    sweep_base_config = TrainConfig.load(str(study.tuned_config_path(hyperparam_case)))
    assert WIDTH_FIT_KEY in sweep_base_config.model_init_config
    production_config = study.make_train_config(hyperparam_case)
    assert WIDTH_FIT_KEY not in production_config.model_init_config

    _, train_dl, _, _ = dataloader_builder.get_dataloaders(production_config.dataloader_config)
    trial_module = train_run_builder.model_init(train_dl, sweep_base_config.model_init_config)
    production_module = train_run_builder.model_init(train_dl, production_config.model_init_config)
    assert _array_shapes(trial_module) == _array_shapes(production_module)
