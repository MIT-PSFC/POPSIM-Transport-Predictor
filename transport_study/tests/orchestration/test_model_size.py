"""Model sizes of the case axis: the parameter counts and widths of the sizes, and the size wiring of a study"""

import itertools

import pytest
from popsim.ml import TrainConfig

from transport_study.modules.model_types import (
    NN_INIT_DEFAULTS,
    WIDTH_FIT_KEY,
    config_with_fitted_widths,
)
from transport_study.modules.power_balance.models import (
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
from transport_study.modules.trb_utils import FRESH_PROFILE, submodule_config_dict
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
from transport_study.profile_transfer.profile_study import (
    ProfileStudy,
    profile_train_spec,
)
from transport_study.tests.datasets.synthetic_store import ONE_TEST_SHOT_SPLIT
from transport_study.tests.tuned_configs import write_hyperparam_tuned_configs
from transport_study.transport_transfer.transport_transfer_study import (
    TRANSPORT_TARGET_VALUES,
    TransportStudy,
)

# The default size of every model type trains within this fraction of its parameter budget, as do the sizes the wiring tests build
BUDGET_TOLERANCE = 0.05

# The synthetic shots are shorter than the training segments of the study
SHORT_LOADERS = {"segment_length_train": 20, "segment_overlap_train": 10}


def _model_train_specs() -> dict[str, ModelTrainSpec]:
    """Spec of every model type, each at the plain value of every case axis, keyed by the study type and the model type"""
    specs = {}
    for model_type in POWER_BALANCE_MODEL_TYPES:
        # The count of a model with submodules reads which submodules it holds, never their configs
        submodule_configs = (
            dict.fromkeys(("p_oh_predictor", "p_rad_predictor")) if MODEL_CLASS_BY_TYPE[model_type].TAKES_SUBMODULES else None
        )
        spec = power_balance_train_spec(model_type, {}, "dimensionless-fgw", "none", None, False, False, submodule_configs)
        specs[f"{PowerBalanceStudy.STUDY_TYPE}-{model_type}"] = spec
    for model_type in COMPONENT_MODEL_TYPES:
        specs[f"{PowerBalanceStudy.STUDY_TYPE}-{model_type}"] = scalar_submodule_train_spec(
            model_type, {}, "dimensionless-fgw", "none", None
        )
    for model_type in PROFILE_MODEL_TYPES:
        specs[f"{ProfileStudy.STUDY_TYPE}-{model_type}"] = profile_train_spec(
            model_type, {}, "dimensionless-fgw", "none", None, False, "circular"
        )
    for model_type, model_class in TRANSPORT_CLASS_BY_TYPE.items():
        # The transport study builds its specs on a study instance, a class reads only these entries to count its parameters
        case_axes = {"data_normalization": "dimensionless-fgw", "multiobjective": False}
        model_init_config = {"model_type": model_type, **model_class.model_init_defaults(model_type), **case_axes}
        specs[f"{TransportStudy.STUDY_TYPE}-{model_type}"] = ModelTrainSpec(
            "", {}, model_init_config, model_class, TRANSPORT_TARGET_VALUES, FRESH_PROFILE
        )
    return specs


MODEL_TRAIN_SPECS = _model_train_specs()

STUDY_BY_TYPE = {study.STUDY_TYPE: study for study in (PowerBalanceStudy, ProfileStudy, TransportStudy)}


def _model_init_grid_combinations(spec_name: str) -> list[dict]:
    """Every combination of the model init grids in the sweep yaml of a model type"""
    study_type, model_type = spec_name.split("-", 1)
    model_init_parameters = STUDY_BY_TYPE[study_type].sweep_model_init_parameters(model_type)
    grids = {name: parameter["values"] for name, parameter in model_init_parameters.items() if "values" in parameter}
    combinations = []
    for grid_values in itertools.product(*grids.values()):
        named_values = zip(grids, grid_values, strict=True)
        combinations.append(dict(named_values))
    return combinations


SIZED_SPEC_NAMES = [spec_name for spec_name, spec in MODEL_TRAIN_SPECS.items() if spec.model_class.WIDTH_HYPERPARAMETERS]


@pytest.mark.parametrize("spec_name", SIZED_SPEC_NAMES)
def test_default_size_holds_budget_and_sizes_fall_without_wider_layer_at_every_swept_combination(spec_name):
    """Sizes fitted from the widths of the class at every depth, history length, and shape count in the sweep yaml of a model type

    The default size trains about its budget at each of them,
    and each smaller size has fewer parameters, no width above the larger size, and no width below its floor.
    """
    spec = MODEL_TRAIN_SPECS[spec_name]
    model_class = spec.model_class
    model_type = spec.model_init_config["model_type"]
    default_parameter_count = spec.target_value_count / TARGET_VALUES_PER_PARAMETER
    sizes_descending = sorted(PARAMETER_COUNT_MULTIPLES, key=PARAMETER_COUNT_MULTIPLES.__getitem__, reverse=True)
    for swept_entries in _model_init_grid_combinations(spec_name):
        model_init_config = {**spec.model_init_config, **swept_entries}
        size_widths = {}
        size_parameter_counts = {}
        for model_size in sizes_descending:
            size_updates = model_size_updates(model_size, model_class, model_init_config, default_parameter_count)
            assert set(size_updates) == set(model_class.WIDTH_HYPERPARAMETERS)
            for width_name, width_floor in model_class.WIDTH_FLOORS.items():
                assert size_updates[width_name] >= width_floor, (swept_entries, model_size, width_name)
            sizing_config = {**model_init_config, **model_class.SIZING_CASE_AXES, **size_updates}
            size_widths[model_size] = size_updates
            size_parameter_counts[model_size] = model_class.trainable_parameter_count(model_type, sizing_config)
        assert size_parameter_counts["default"] == pytest.approx(default_parameter_count, rel=BUDGET_TOLERANCE), swept_entries
        for size_larger, size_smaller in itertools.pairwise(sizes_descending):
            assert size_parameter_counts[size_smaller] < size_parameter_counts[size_larger], (swept_entries, size_larger, size_smaller)
            for width_name in model_class.WIDTH_HYPERPARAMETERS:
                width_smaller = size_widths[size_smaller][width_name]
                width_larger = size_widths[size_larger][width_name]
                assert width_smaller <= width_larger, (swept_entries, size_larger, size_smaller, width_name)


def test_two_sizes_at_width_floors_raise_as_one_architecture():
    """Two sizes whose budgets are both at or below the count at the width floors would train one architecture under two case names"""
    spec = MODEL_TRAIN_SPECS["power_balance_transfer-dd-transformer"]
    model_class = spec.model_class
    floor_config = {**spec.model_init_config, **model_class.SIZING_CASE_AXES, **model_class.WIDTH_FLOORS}
    floor_parameter_count = model_class.trainable_parameter_count("dd-transformer", floor_config)
    # The budget of the quarter size is the count at the floors, so the eighth size has no narrower architecture
    default_parameter_count = 4.0 * floor_parameter_count
    widths_half = model_size_updates("half", model_class, spec.model_init_config, default_parameter_count)
    widths_quarter = model_size_updates("quarter", model_class, spec.model_init_config, default_parameter_count)
    assert widths_quarter == model_class.WIDTH_FLOORS
    assert widths_half != widths_quarter
    with pytest.raises(ValueError, match="'eighth' and 'quarter' of dd-transformer are one architecture"):
        model_size_updates("eighth", model_class, spec.model_init_config, default_parameter_count)


def _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch, model_type: str) -> PowerBalanceStudy:
    """One model type on cmod with mast as the target, at the default and the half size"""
    study = PowerBalanceStudy(
        PowerBalanceStudy.Config(
            study_name="test-model-size",
            working_dir_base=tmp_path,
            dataset_paths=synthetic_device_stores,
            target_device="mast",
            **ONE_TEST_SHOT_SPLIT,
            training_datasets=("cmod",),
            model_types=(model_type,),
            data_normalization_methods=("dimensionless-fgw",),
            domain_adaptation_methods=("none", "addition"),
            num_target_shots_options=(0, 1),
            model_sizes=("default", "half"),
        )
    )
    base_dataloader_config = study.base_dataloader_config
    monkeypatch.setattr(study, "base_dataloader_config", lambda case: {**base_dataloader_config(case), **SHORT_LOADERS})
    return study


def _parameter_count(model_init_config: dict) -> int:
    model_type = model_init_config["model_type"]
    model_class = MODEL_TRAIN_SPECS[f"{PowerBalanceStudy.STUDY_TYPE}-{model_type}"].model_class
    return model_class.trainable_parameter_count(model_type, model_init_config)


def test_study_fits_every_case_and_its_submodules_to_budget_at_tuned_depth(synthetic_device_stores, tmp_path, monkeypatch):
    """A case trains the parameter count of its size at the depth its sweep tuned, each submodule at the depth of its sweep

    The widths narrow as the tuned depth grows, and a width in a tuned config changes nothing.
    The network of a case and its p_oh and p_rad submodules together train the budget of a model without submodules,
    each submodule a quarter of it.
    """
    study = _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch, "sciml-taue-nn")
    hyperparam_cases = {case.model_type: case for case in study.cases if case.is_hyperparam_case()}
    model_budget = POWER_BALANCE_TARGET_VALUES / TARGET_VALUES_PER_PARAMETER
    submodule_budget = SCALAR_SUBMODULE_TARGET_VALUES / TARGET_VALUES_PER_PARAMETER
    default_budget = model_budget - 2 * submodule_budget

    # skip_tuning writes the base config, the depth of the class
    write_hyperparam_tuned_configs(study)
    addition_cases = {
        case.model_size: case for case in study.cases if case.domain_adaptation == "addition" and case.model_type == "sciml-taue-nn"
    }
    assert set(addition_cases) == {"default", "half"}
    model_init_shallow = study.make_train_config(addition_cases["default"]).model_init_config
    assert model_init_shallow["nn_depth"] == NN_INIT_DEFAULTS["nn_depth"]
    assert _parameter_count(model_init_shallow) == pytest.approx(default_budget, rel=BUDGET_TOLERANCE)

    tuned_depths = {"sciml-taue-nn": 4, "p_oh": 3, "p_rad": 4}
    for model_type, tuned_depth in tuned_depths.items():
        hyperparam_case = hyperparam_cases[model_type]
        tuned_config = TrainConfig.load(str(study.tuned_config_path(hyperparam_case)))
        model_init_tuned = {**tuned_config.model_init_config, "nn_depth": tuned_depth, "nn_width": 3}
        study.write_tuned_config(hyperparam_case, tuned_config.model_copy(update={"model_init_config": model_init_tuned}))

    for model_size, parameter_count_multiple in (("default", 1.0), ("half", 0.5)):
        model_init_config = study.make_train_config(addition_cases[model_size]).model_init_config
        assert model_init_config["nn_depth"] == tuned_depths["sciml-taue-nn"]
        network_count = _parameter_count(model_init_config)
        assert network_count == pytest.approx(parameter_count_multiple * default_budget, rel=BUDGET_TOLERANCE)
        assert set(model_init_config["submodules"]) == {"p_oh_predictor", "p_rad_predictor"}
        submodule_counts = []
        for submodule_config in model_init_config["submodules"].values():
            submodule_model_init = submodule_config_dict(submodule_config)["model_init_config"]
            assert submodule_model_init["nn_depth"] == tuned_depths[submodule_model_init["model_type"]]
            submodule_count = _parameter_count(submodule_model_init)
            assert submodule_count == pytest.approx(parameter_count_multiple * submodule_budget, rel=BUDGET_TOLERANCE)
            submodule_counts.append(submodule_count)
        model_count = network_count + sum(submodule_counts)
        assert model_count == pytest.approx(parameter_count_multiple * model_budget, rel=BUDGET_TOLERANCE)
    model_init_deep = study.make_train_config(addition_cases["default"]).model_init_config
    assert model_init_deep["nn_width"] < model_init_shallow["nn_width"]


def test_widths_fitted_at_entries_of_sweep_trial_equal_those_of_its_tuned_config(synthetic_device_stores, tmp_path, monkeypatch):
    """The widths fitted to the budget at the entries wandb picked for a trial are those the config of that trial gives as the tuned one

    The config of a hyperparam case without a tuned config, the base of every trial of its sweep, holds the width fit entry and no width.
    """
    study = _power_balance_study(synthetic_device_stores, tmp_path, monkeypatch, "dd-transformer")
    hyperparam_case = next(case for case in study.cases if case.is_hyperparam_case())
    model_class = MODEL_TRAIN_SPECS["power_balance_transfer-dd-transformer"].model_class
    sweep_base_config = study.make_train_config(hyperparam_case)
    assert WIDTH_FIT_KEY in sweep_base_config.model_init_config
    assert not set(model_class.WIDTH_HYPERPARAMETERS) & set(sweep_base_config.model_init_config)

    # The config of a trial is the base with the swept entries wandb picked, here the deepest head on the longest history
    trial_model_init = {**sweep_base_config.model_init_config, "nn_depth": 4, "history_len": 50}
    trial_built_config = config_with_fitted_widths(model_class, trial_model_init)
    default_budget = POWER_BALANCE_TARGET_VALUES / TARGET_VALUES_PER_PARAMETER
    assert _parameter_count(trial_built_config) == pytest.approx(default_budget, rel=BUDGET_TOLERANCE)

    trial_config = sweep_base_config.model_copy(update={"model_init_config": trial_model_init})
    study.write_tuned_config(hyperparam_case, trial_config)
    production_model_init = study.make_train_config(hyperparam_case).model_init_config
    assert production_model_init == trial_built_config
