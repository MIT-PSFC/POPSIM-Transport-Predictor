"""Validate every study's wandb sweep configs against the parts of the sweep
schema wandb enforces server-side, so a malformed file fails fast here instead
of failing wandb.sweep at study runtime.
"""

import itertools
from pathlib import Path

import pytest
from popsim.ml.train_config import load_dict
from transport_validation_datasets.machine.generic import UNIFORM_TIMEBASE_DT

from transport_study.config import load_config
from transport_study.modules.attention_block import (
    D_MODEL_MULTIPLE,
    history_buffer_len,
)
from transport_study.modules.model_types import SIZE_HYPERPARAMETERS
from transport_study.modules.power_balance.models import (
    COMPONENT_CLASS_BY_TYPE,
)
from transport_study.modules.power_balance.models import (
    MODEL_CLASS_BY_TYPE as POWER_BALANCE_CLASS_BY_TYPE,
)
from transport_study.modules.profile_predictor.models import (
    MODEL_CLASS_BY_TYPE as PROFILE_CLASS_BY_TYPE,
)
from transport_study.modules.profile_predictor.module import N_NN_INPUTS
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASS_BY_TYPE as TRANSPORT_CLASS_BY_TYPE,
)
from transport_study.modules.trb_utils import HISTORY_LENGTH, OPTIMIZER_CONFIG_KEYS
from transport_study.power_balance_transfer.power_balance_study import PowerBalanceStudy
from transport_study.profile_transfer.profile_study import ProfileStudy
from transport_study.transport_transfer.transport_transfer_study import TransportStudy

STUDIES = (ProfileStudy, PowerBalanceStudy, TransportStudy)

# The orchestration ranks sweep runs by the logged history of this exact key
SWEEP_METRIC_NAME = "val/loss.mean"

# A distribution spec must carry its bounds alongside the distribution name
DISTRIBUTION_KEYS = {"distribution", "min", "max"}

# The optimizer_config keys a trial's optimizer reads and a sweep may vary.
# popsim turns transition_frac into transition_steps before the optimizer is built (launch.resolve_transition_frac).
# The warmup keys are the locked study fields lr_warmup_steps and lr_warmup_start_frac (Study.base_optimizer_config),
# which a swept value would override
SWEEPABLE_OPTIMIZER_KEYS = {*OPTIMIZER_CONFIG_KEYS, "transition_frac"} - {"warmup_steps", "warmup_start_frac"}

SWEEP_CONFIG_PATHS = [(study, path) for study in STUDIES for path in sorted(Path(study.SWEEP_CONFIG_DIR).glob("*.yaml"))]

# Class of every model type with a sweep yaml, and the trainable parameters every architecture of its sweep stays within:
# two decades of size, up to 4 times the default parameter budget of the family (2 times for the p_oh and p_rad components)
MODEL_CLASSES_BY_STUDY = {
    PowerBalanceStudy: {**POWER_BALANCE_CLASS_BY_TYPE, **COMPONENT_CLASS_BY_TYPE},
    ProfileStudy: PROFILE_CLASS_BY_TYPE,
    TransportStudy: TRANSPORT_CLASS_BY_TYPE,
}
PARAMETER_COUNT_BOUNDS = {PowerBalanceStudy: (125, 20_000), ProfileStudy: (1_000, 200_000), TransportStudy: (1_000, 200_000)}
COMPONENT_PARAMETER_COUNT_BOUNDS = (125, 10_000)


def load_study_config(study, **overrides):
    """A loaded config of the study over placeholder stores, the pseudo-type routing reads its variant fields."""
    defaults = dict(
        study_name="test_sweep_configs",
        dataset_paths={"cmod-low": "path/to/cmod_low.nc", "cmod-high": "path/to/cmod_high.nc"},
        target_device="cmod-high",
        training_datasets=("cmod-low",),
        target_test_set_size=1,
    )
    return load_config(study.Config(**{**defaults, **overrides}))


def check_parameter(name: str, spec: dict, path: Path):
    """Recursively assert one parameter spec is exactly one of the legal shapes."""
    if "parameters" in spec:
        for sub_name, sub_spec in spec["parameters"].items():
            check_parameter(f"{name}.{sub_name}", sub_spec, path)
        return
    if "values" in spec:
        assert isinstance(spec["values"], list), f"{path.name}: {name} 'values' must be a list, got {spec['values']!r}"
        assert spec["values"], f"{path.name}: {name} 'values' must be non-empty"
    elif "distribution" in spec:
        assert set(spec) >= DISTRIBUTION_KEYS, f"{path.name}: {name} distribution spec missing min/max: {spec!r}"
    elif "value" not in spec:
        pytest.fail(f"{path.name}: {name} has no value/values/distribution: {spec!r}")


@pytest.mark.parametrize("study", STUDIES, ids=lambda s: s.STUDY_TYPE)
def test_every_model_type_has_a_sweep_config(study):
    """Every model type a case can take must resolve to a sweep config to tune with."""
    load_study_config(study)
    for model_type in study.Case.VALID_MODEL_TYPES:
        assert study.sweep_config(model_type)["parameters"], model_type


@pytest.mark.parametrize("study", STUDIES, ids=lambda s: s.STUDY_TYPE)
def test_no_sweep_config_for_unknown_model_type(study):
    """A stray yaml whose stem is not a model type would never be loaded."""
    present = {path.stem for path in Path(study.SWEEP_CONFIG_DIR).glob("*.yaml")}
    unknown = present - set(study.Case.VALID_MODEL_TYPES)
    assert not unknown, f"{study.__name__}: sweep configs for unknown model types {sorted(unknown)}"


def test_transport_pseudo_types_sweep_with_the_owning_studys_yaml():
    """A sciml-taue-shape prereq tunes exactly as the owning study's case of the configured variant would."""
    load_study_config(TransportStudy, power_balance_model_type="sciml-taue-scalinglaw", profile_model_type="sciml-shape-kmeans")
    assert TransportStudy.sweep_config("power_balance") == PowerBalanceStudy.sweep_config("sciml-taue-scalinglaw")
    assert TransportStudy.sweep_config("p_oh") == PowerBalanceStudy.sweep_config("p_oh")
    assert TransportStudy.sweep_config("profile") == ProfileStudy.sweep_config("sciml-shape-kmeans")
    transport_transformer = load_dict(str(Path(TransportStudy.SWEEP_CONFIG_DIR) / "dd-transformer.yaml"))
    assert TransportStudy.sweep_config("dd-transformer") == transport_transformer


@pytest.mark.parametrize(("study", "path"), SWEEP_CONFIG_PATHS, ids=[f"{s.STUDY_TYPE}-{p.stem}" for s, p in SWEEP_CONFIG_PATHS])
def test_sweep_config_is_valid(study, path):
    # load_dict is what launch_sweep uses, so a file it cannot parse fails here
    cfg = load_dict(str(path))

    assert cfg["method"] in ("bayes", "grid", "random")
    assert cfg["metric"]["name"] == SWEEP_METRIC_NAME
    assert cfg["metric"]["goal"] == "minimize"

    assert cfg.get("parameters"), f"{path.name}: no parameters"
    # The loader config is never swept, the tuned merge takes none of it and the transfer lr0 is measured on the base loaders
    assert "dataloader_config" not in cfg["parameters"], f"{path.name}: sweeps must not change the training loader"
    for name, spec in cfg["parameters"].items():
        check_parameter(name, spec, path)


@pytest.mark.parametrize(("study", "path"), SWEEP_CONFIG_PATHS, ids=[f"{s.STUDY_TYPE}-{p.stem}" for s, p in SWEEP_CONFIG_PATHS])
def test_swept_optimizer_keys_reach_the_optimizer(study, path):
    """wandb merges any swept key into the trial config, so a key the optimizer never reads would be silently ignored."""
    cfg = load_dict(str(path))
    optimizer_parameters = cfg["parameters"].get("optimizer_config", {}).get("parameters", {})
    unread_keys = set(optimizer_parameters) - SWEEPABLE_OPTIMIZER_KEYS
    assert not unread_keys, f"{path.name}: the optimizer never reads, or the study locks, {sorted(unread_keys)}"


def test_swept_history_buffer_within_dataloader_history():
    """A buffer longer than the history the dataloaders attach raises when the env seeds it"""
    longest_buffer_lens = {}
    for study, path in SWEEP_CONFIG_PATHS:
        cfg = load_dict(str(path))
        model_init_parameters = cfg["parameters"].get("model_init_config", {}).get("parameters", {})
        if "history_len" in model_init_parameters:
            largest_history_len = max(model_init_parameters["history_len"]["values"])
            largest_history_stride = max(model_init_parameters["history_stride"]["values"])
            longest_buffer_lens[f"{study.STUDY_TYPE}-{path.stem}"] = history_buffer_len(largest_history_len, largest_history_stride)
    assert longest_buffer_lens, "no sweep varies history_len"
    sweeps_beyond_history = {sweep: longest for sweep, longest in longest_buffer_lens.items() if longest > HISTORY_LENGTH}
    assert not sweeps_beyond_history, f"history buffer longer than HISTORY_LENGTH = {HISTORY_LENGTH}: {sweeps_beyond_history}"


def test_swept_reservoir_memory_within_dataloader_history():
    """A reservoir warmed on the attached history is driven over at least two of its memory times, and its spectral radius is below 1"""
    history_duration_ms = 1e3 * UNIFORM_TIMEBASE_DT * HISTORY_LENGTH
    reservoir_sweeps = []
    for _, path in SWEEP_CONFIG_PATHS:
        cfg = load_dict(str(path))
        model_init_parameters = cfg["parameters"].get("model_init_config", {}).get("parameters", {})
        if "memory_time_ms" in model_init_parameters:
            reservoir_sweeps.append(path.stem)
            assert model_init_parameters["memory_time_ms"]["max"] <= history_duration_ms / 2, path.name
            assert model_init_parameters["spectral_radius"]["max"] < 1.0, path.name
    assert reservoir_sweeps, "no sweep varies memory_time_ms"


@pytest.mark.parametrize("sweep_model_size", [False, True])
@pytest.mark.parametrize("study", STUDIES, ids=lambda s: s.STUDY_TYPE)
def test_size_hyperparameters_swept_only_when_study_sweeps_model_size(study, sweep_model_size):
    """A launched sweep varies no size hyperparameter unless sweep_model_size, and every other entry of the yaml either way"""
    load_study_config(study, sweep_model_size=sweep_model_size)
    for model_type in study.Case.VALID_MODEL_TYPES:
        sweep_config_yaml = study.sweep_config(model_type)
        sweep_config_launched = study.launched_sweep_config(model_type)
        if sweep_model_size:
            assert sweep_config_launched == sweep_config_yaml, model_type
            continue
        parameters_yaml = sweep_config_yaml["parameters"].get("model_init_config", {}).get("parameters", {})
        names_kept = [name for name in parameters_yaml if name not in SIZE_HYPERPARAMETERS]
        parameters_launched = sweep_config_launched["parameters"].get("model_init_config", {}).get("parameters", {})
        assert list(parameters_launched) == names_kept, model_type
        # wandb rejects a nested parameter block without an entry
        assert ("model_init_config" in sweep_config_launched["parameters"]) == bool(names_kept), model_type
        other_blocks_yaml = {name: block for name, block in sweep_config_yaml["parameters"].items() if name != "model_init_config"}
        other_blocks_launched = {name: block for name, block in sweep_config_launched["parameters"].items() if name != "model_init_config"}
        assert other_blocks_launched == other_blocks_yaml, model_type


@pytest.mark.parametrize(("study", "path"), SWEEP_CONFIG_PATHS, ids=[f"{s.STUDY_TYPE}-{p.stem}" for s, p in SWEEP_CONFIG_PATHS])
def test_every_swept_architecture_within_parameter_bounds(study, path):
    """Every combination of the model init grids of a sweep trains a parameter count inside the bounds of its family"""
    model_type = path.stem
    model_class = MODEL_CLASSES_BY_STUDY[study][model_type]
    cfg = load_dict(str(path))
    model_init_parameters = cfg["parameters"].get("model_init_config", {}).get("parameters", {})
    grids = {name: parameter["values"] for name, parameter in model_init_parameters.items() if "values" in parameter}
    if not set(grids) & set(SIZE_HYPERPARAMETERS):
        assert not model_class.WIDTH_HYPERPARAMETERS, f"{path.name}: the sweep varies no width of {model_class.__name__}"
        return
    class_defaults = model_class.model_init_defaults(model_type) if model_type not in COMPONENT_CLASS_BY_TYPE else {}
    # The case axes that add trainable parameters at their largest: the power heads and the trained shapes
    largest_case_axes = {"multiobjective": True, "freeze_shapes": False}
    count_lower, count_upper = COMPONENT_PARAMETER_COUNT_BOUNDS if model_type in COMPONENT_CLASS_BY_TYPE else PARAMETER_COUNT_BOUNDS[study]
    for grid_values in itertools.product(*grids.values()):
        swept_entries = dict(zip(grids, grid_values, strict=True))
        model_init_largest = {"in_size": N_NN_INPUTS, **class_defaults, **largest_case_axes, **swept_entries}
        model_init_smallest = {**model_init_largest, **model_class.SIZING_CASE_AXES}
        assert model_class.trainable_parameter_count(model_type, model_init_smallest) >= count_lower, swept_entries
        assert model_class.trainable_parameter_count(model_type, model_init_largest) <= count_upper, swept_entries


def test_swept_transformer_widths_divisible_by_every_swept_head_count():
    """A sized d_model is a multiple of D_MODEL_MULTIPLE, which every swept num_heads has to divide, as it does every swept d_model"""
    transformer_sweeps = []
    for _, path in SWEEP_CONFIG_PATHS:
        cfg = load_dict(str(path))
        model_init_parameters = cfg["parameters"].get("model_init_config", {}).get("parameters", {})
        if "num_heads" in model_init_parameters:
            transformer_sweeps.append(path.stem)
            for num_heads in model_init_parameters["num_heads"]["values"]:
                assert D_MODEL_MULTIPLE % num_heads == 0, path.name
            for d_model in model_init_parameters["d_model"]["values"]:
                assert d_model % D_MODEL_MULTIPLE == 0, path.name
    assert transformer_sweeps, "no sweep varies num_heads"
