"""Model sizes of the case axis: the parameter counts and widths of the budget sizes, and the size wiring of a study"""

import itertools

import pytest
from popsim.ml import TrainConfig

from transport_study.modules.model_types import NN_INIT_DEFAULTS
from transport_study.modules.power_balance.models import (
    COMPONENT_CLASS_BY_TYPE,
    COMPONENT_MODEL_TYPES,
    MODEL_CLASS_BY_TYPE,
)
from transport_study.modules.power_balance.models import (
    MODEL_TYPES as POWER_BALANCE_MODEL_TYPES,
)
from transport_study.modules.profile_predictor.models import (
    MODEL_TYPES as PROFILE_MODEL_TYPES,
)
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASS_BY_TYPE as TRANSPORT_CLASS_BY_TYPE,
)
from transport_study.modules.trb_utils import submodule_config_dict
from transport_study.orchestration.study import (
    PARAMETER_COUNT_MULTIPLES,
    TARGET_VALUES_PER_PARAMETER,
    ModelTrainSpec,
    model_size_updates,
)
from transport_study.power_balance_transfer.power_balance_study import (
    POWER_BALANCE_TARGET_VALUES,
    SCALAR_SUBMODULE_TARGET_VALUES,
    PowerBalanceStudy,
    power_balance_train_spec,
    scalar_submodule_train_spec,
)
from transport_study.profile_transfer.profile_study import profile_train_spec
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs
from transport_study.transport_transfer.transport_transfer_study import (
    TRANSPORT_TARGET_VALUES,
)

# The default size of every model type trains within this fraction of its parameter budget, as do the sizes the wiring tests build.
# The widest miss is the power balance transformer, whose count rises by a fifth from one d_model step to the next
BUDGET_TOLERANCE = 0.1

# The synthetic shots are shorter than the training segments of the study
SHORT_LOADERS = {"segment_length_train": 20, "segment_overlap_train": 10}


def _model_train_specs() -> dict[str, ModelTrainSpec]:
    """Spec of every model type of the three studies, each at the plain value of every case axis"""
    specs = {}
    for model_type in POWER_BALANCE_MODEL_TYPES:
        # The count of a model with submodules reads which submodules it holds, never their configs
        submodule_configs = (
            dict.fromkeys(("p_oh_predictor", "p_rad_predictor")) if MODEL_CLASS_BY_TYPE[model_type].TAKES_SUBMODULES else None
        )
        specs[f"power_balance-{model_type}"] = power_balance_train_spec(model_type, {}, "physics", None, False, False, submodule_configs)
    for model_type in COMPONENT_MODEL_TYPES:
        specs[f"power_balance-{model_type}"] = scalar_submodule_train_spec(model_type, {}, "physics", None)
    for model_type in PROFILE_MODEL_TYPES:
        specs[f"profile-{model_type}"] = profile_train_spec(model_type, {}, "physics", None, False, "circular")
    for model_type, model_class in TRANSPORT_CLASS_BY_TYPE.items():
        # The transport study builds its specs on a study instance, a class reads only these entries to count its parameters
        model_init_config = {"model_type": model_type, **model_class.model_init_defaults(model_type), "multiobjective": False}
        specs[f"transport-{model_type}"] = ModelTrainSpec("", {}, model_init_config, model_class, TRANSPORT_TARGET_VALUES)
    return specs


MODEL_TRAIN_SPECS = _model_train_specs()


SIZED_SPEC_NAMES = [spec_name for spec_name, spec in MODEL_TRAIN_SPECS.items() if spec.model_class.WIDTH_HYPERPARAMETERS]


@pytest.mark.parametrize("spec_name", SIZED_SPEC_NAMES)
def test_default_size_near_budget_and_smaller_size_has_fewer_parameters_and_no_wider_layer(spec_name):
    """Default size of every model type trains about its budget, and each smaller budget size has fewer parameters and no width above the larger size"""
    spec = MODEL_TRAIN_SPECS[spec_name]
    model_type = spec.model_init_config["model_type"]
    default_parameter_count = spec.target_value_count / TARGET_VALUES_PER_PARAMETER
    sizes_descending = sorted(PARAMETER_COUNT_MULTIPLES, key=PARAMETER_COUNT_MULTIPLES.__getitem__, reverse=True)
    size_widths = {}
    size_parameter_counts = {}
    for model_size in sizes_descending:
        size_updates = model_size_updates(model_size, spec.model_class, spec.model_init_config, default_parameter_count, {})
        assert set(size_updates) == set(spec.model_class.WIDTH_HYPERPARAMETERS)
        sizing_config = {**spec.model_init_config, **spec.model_class.SIZING_CASE_AXES, **size_updates}
        size_widths[model_size] = size_updates
        size_parameter_counts[model_size] = spec.model_class.trainable_parameter_count(model_type, sizing_config)
    assert size_parameter_counts["default"] == pytest.approx(default_parameter_count, rel=BUDGET_TOLERANCE)
    for size_larger, size_smaller in itertools.pairwise(sizes_descending):
        assert size_parameter_counts[size_smaller] < size_parameter_counts[size_larger], (size_larger, size_smaller)
        for width_name in spec.model_class.WIDTH_HYPERPARAMETERS:
            assert size_widths[size_smaller][width_name] <= size_widths[size_larger][width_name], (size_larger, size_smaller, width_name)


def test_size_too_small_to_differ_from_next_larger_size_raises():
    """Widths at the bottom of a sweep grid scale down to one architecture from half on, which would train twice under two case names"""
    spec = MODEL_TRAIN_SPECS["power_balance-dd-transformer"]
    model_init_config = {**spec.model_init_config, "nn_width": 4, "d_model": 4, "history_len": 5}
    sizing_config = {**model_init_config, **spec.model_class.SIZING_CASE_AXES}
    tuned_parameter_count = spec.model_class.trainable_parameter_count("dd-transformer", sizing_config)
    widths_half = model_size_updates("half", spec.model_class, model_init_config, tuned_parameter_count, {})
    assert widths_half == {"nn_width": 1, "d_model": 4}
    with pytest.raises(ValueError, match="'quarter' and 'half' of dd-transformer are one architecture"):
        model_size_updates("quarter", spec.model_class, model_init_config, tuned_parameter_count, {})


def _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch, **config_fields) -> PowerBalanceStudy:
    """sciml-taue-nn on cmod with mast as the target, at the default and the half size"""
    study = PowerBalanceStudy(
        PowerBalanceStudy.Config(
            study_name="test-model-size",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            target_test_set_size=1,
            training_datasets=("cmod",),
            model_types=("sciml-taue-nn",),
            data_normalization_methods=("physics",),
            domain_adaptation_methods=("none", "addition"),
            num_target_shots_options=(0, 1),
            model_sizes=("default", "half"),
            **config_fields,
        )
    )
    base_dataloader_config = study.base_dataloader_config
    monkeypatch.setattr(study, "base_dataloader_config", lambda case: {**base_dataloader_config(case), **SHORT_LOADERS})
    return study


def _parameter_count(model_init_config: dict) -> int:
    model_type = model_init_config["model_type"]
    model_class = {**COMPONENT_CLASS_BY_TYPE, "sciml-taue-nn": MODEL_TRAIN_SPECS["power_balance-sciml-taue-nn"].model_class}[model_type]
    return model_class.trainable_parameter_count(model_type, model_init_config)


def test_study_sizes_every_case_and_its_submodules_whatever_sweep_tuned(synthetic_device_stores, tmp_path, monkeypatch):
    """Without sweep_model_size the hyperparam case, its sweep, and every case of a size train one architecture

    A width in the tuned config changes nothing.
    The network of a case and its p_oh and p_rad submodules together train the budget of a model without submodules,
    each submodule a quarter of it.
    """
    study = _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch)
    hyperparam_case = next(case for case in study.cases if case.is_hyperparam_case() and case.model_type == "sciml-taue-nn")
    model_budget = POWER_BALANCE_TARGET_VALUES / TARGET_VALUES_PER_PARAMETER
    submodule_budget = SCALAR_SUBMODULE_TARGET_VALUES / TARGET_VALUES_PER_PARAMETER
    default_budget = model_budget - 2 * submodule_budget

    # skip_tuning writes the base config every sweep trial starts from
    write_hyperparam_tuned_configs(study)
    tuned_config = TrainConfig.load(str(study.tuned_config_path(hyperparam_case)))
    model_init_untuned = tuned_config.model_init_config
    assert model_init_untuned["nn_width"] != NN_INIT_DEFAULTS["nn_width"]
    assert _parameter_count(model_init_untuned) == pytest.approx(default_budget, rel=BUDGET_TOLERANCE)

    tuned_narrow = tuned_config.model_copy(update={"model_init_config": {**model_init_untuned, "nn_width": 3}})
    study.write_tuned_config(hyperparam_case, tuned_narrow)

    addition_cases = {
        case.model_size: case for case in study.cases if case.domain_adaptation == "addition" and case.model_type == "sciml-taue-nn"
    }
    assert set(addition_cases) == {"default", "half"}
    for model_size, parameter_count_multiple in (("default", 1.0), ("half", 0.5)):
        model_init_config = study.make_train_config(addition_cases[model_size]).model_init_config
        network_count = _parameter_count(model_init_config)
        assert network_count == pytest.approx(parameter_count_multiple * default_budget, rel=BUDGET_TOLERANCE)
        assert set(model_init_config["submodules"]) == {"p_oh_predictor", "p_rad_predictor"}
        submodule_counts = []
        for submodule_config in model_init_config["submodules"].values():
            submodule_model_init = submodule_config_dict(submodule_config)["model_init_config"]
            submodule_count = _parameter_count(submodule_model_init)
            assert submodule_count == pytest.approx(parameter_count_multiple * submodule_budget, rel=BUDGET_TOLERANCE)
            submodule_counts.append(submodule_count)
        model_count = network_count + sum(submodule_counts)
        assert model_count == pytest.approx(parameter_count_multiple * model_budget, rel=BUDGET_TOLERANCE)
    assert study.make_train_config(addition_cases["default"]).model_init_config["nn_width"] == model_init_untuned["nn_width"]


def test_swept_model_size_keeps_tuned_default_and_scales_its_widths(synthetic_device_stores, tmp_path, monkeypatch):
    """With sweep_model_size the default size is the tuned architecture, and the half size halves the tuned parameter count at the tuned depth"""
    study = _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch, sweep_model_size=True)
    hyperparam_case = next(case for case in study.cases if case.is_hyperparam_case() and case.model_type == "sciml-taue-nn")
    write_hyperparam_tuned_configs(study)
    tuned_config = TrainConfig.load(str(study.tuned_config_path(hyperparam_case)))
    # The base config of a study that sweeps the size is not sized
    assert tuned_config.model_init_config["nn_width"] == NN_INIT_DEFAULTS["nn_width"]
    tuned_size = {"nn_width": 40, "nn_depth": 3}
    tuned_sized = tuned_config.model_copy(update={"model_init_config": {**tuned_config.model_init_config, **tuned_size}})
    study.write_tuned_config(hyperparam_case, tuned_sized)

    addition_cases = {
        case.model_size: case for case in study.cases if case.domain_adaptation == "addition" and case.model_type == "sciml-taue-nn"
    }
    model_init_default = study.make_train_config(addition_cases["default"]).model_init_config
    assert {name: model_init_default[name] for name in tuned_size} == tuned_size
    model_init_half = study.make_train_config(addition_cases["half"]).model_init_config
    assert model_init_half["nn_depth"] == 3
    tuned_parameter_count = _parameter_count(model_init_default)
    assert _parameter_count(model_init_half) == pytest.approx(0.5 * tuned_parameter_count, rel=BUDGET_TOLERANCE)
