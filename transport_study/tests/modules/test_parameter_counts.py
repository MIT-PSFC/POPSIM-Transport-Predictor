"""Trainable parameter count of every model class against the module its init builds"""

import equinox as eqx
import jax
import pytest

from transport_study.config import RHO_GRID
from transport_study.modules.normalization import make_normalizer
from transport_study.modules.power_balance.models import (
    COMPONENT_CLASSES,
)
from transport_study.modules.power_balance.models import (
    MODEL_CLASSES as POWER_BALANCE_CLASSES,
)
from transport_study.modules.power_balance.p_oh.module import OhmicPower
from transport_study.modules.power_balance.p_rad.module import RadiatedPower
from transport_study.modules.power_balance.sciml_taue import FREEZABLE_SUBMODULES
from transport_study.modules.profile_predictor.models import (
    MODEL_CLASSES as PROFILE_CLASSES,
)
from transport_study.modules.profile_predictor.sciml_torax import (
    ProfilePredictorSciMLTorax,
)
from transport_study.modules.transport_predictor.models import (
    MODEL_CLASSES as TRANSPORT_CLASSES,
)
from transport_study.modules.transport_predictor.sciml_taue_shape import (
    TransportPredictorSciMLTaueShape,
)
from transport_study.modules.transport_predictor.sciml_torax import (
    TransportPredictorSciMLTorax,
)
from transport_study.modules.transport_predictor.sciml_torax_gyrobohm import (
    TransportPredictorSciMLToraxGyroBohm,
)

# Every size differs from the others, so a count that mixes two of them up fails
NETWORK_SIZES = {
    "nn_width": 5,
    "nn_depth": 3,
    "d_model": 8,
    "num_heads": 2,
    "history_len": 6,
    "history_stride": 1,
    "reservoir_size": 7,
    "conv_channels": 10,
    "bottleneck_size": 4,
    "n_shapes": 9,
}
TORAX_CLASSES = (ProfilePredictorSciMLTorax, TransportPredictorSciMLTorax, TransportPredictorSciMLToraxGyroBohm)
# A feature set of each kind: the published scaling laws, converted laws of 8 factors, and converted laws of 7 factors
# The last one also trains a device embedding, which no count holds
COUNTED_FEATURE_SETS = ("engineering", "dimensionless-fgw", "dimensionless-embedding")


def _leaf_count(leaves) -> int:
    arrays = eqx.filter(leaves, eqx.is_inexact_array)
    return sum(leaf.size for leaf in jax.tree.leaves(arrays))


def _sized_model_init_config(model_class, model_type: str, case_axes: dict) -> dict:
    defaults = model_class.model_init_defaults(model_type)
    sizes = {name: value for name, value in NETWORK_SIZES.items() if name in defaults}
    return {**defaults, **sizes, **case_axes}


@pytest.mark.parametrize("feature_set", COUNTED_FEATURE_SETS)
@pytest.mark.parametrize("multiobjective", [False, True])
@pytest.mark.parametrize("model_class", POWER_BALANCE_CLASSES)
def test_power_balance_count_equals_trained_leaves_of_built_model(model_class, multiobjective, feature_set):
    """Count the leaves a model trains with its submodules frozen, the multiobjective heads included"""
    if multiobjective and not model_class.MULTIOBJECTIVE_SIGNALS:
        pytest.skip("no multiobjective case of this class")
    small_config = {"nn_width": 2, "nn_depth": 1, "prng_seed": 0}
    normalizer = make_normalizer("power_balance", feature_set, "none", None, ("cmod",), target_idx=0, prng_seed=0)
    submodules = None
    if model_class.TAKES_SUBMODULES:
        p_oh = OhmicPower.init("p_oh", small_config, normalizer)
        p_rad = RadiatedPower.init("p_rad", small_config, normalizer)
        submodules = (p_oh, p_rad)
    for model_type in model_class.MODEL_TYPES:
        case_axes = {"multiobjective": multiobjective, "data_normalization": feature_set}
        model_init_config = _sized_model_init_config(model_class, model_type, case_axes)
        module = model_class.init(model_type, model_init_config, normalizer, submodules)
        trained_leaves = module.trainable_leaves(False, list(FREEZABLE_SUBMODULES))
        embedding_count = _leaf_count(normalizer.trainable_leaves())
        assert (embedding_count > 0) == (feature_set == "dimensionless-embedding")
        trainable_count = model_class.trainable_parameter_count(model_type, model_init_config)
        leaf_count = _leaf_count(trained_leaves)
        assert trainable_count == leaf_count - embedding_count


@pytest.mark.parametrize("feature_set", COUNTED_FEATURE_SETS)
@pytest.mark.parametrize("component_class", COMPONENT_CLASSES)
def test_component_count_equals_network_of_built_model(component_class, feature_set):
    (model_type,) = component_class.MODEL_TYPES
    model_init_config = {
        "nn_width": NETWORK_SIZES["nn_width"],
        "nn_depth": NETWORK_SIZES["nn_depth"],
        "prng_seed": 0,
        "data_normalization": feature_set,
    }
    normalizer = make_normalizer("power_balance", feature_set, "none", None, ("cmod",), target_idx=0, prng_seed=0)
    module = component_class.init(model_type, model_init_config, normalizer)
    trainable_count = component_class.trainable_parameter_count(model_type, model_init_config)
    leaf_count = _leaf_count(module.nn)
    assert trainable_count == leaf_count


@pytest.mark.parametrize("feature_set", COUNTED_FEATURE_SETS)
@pytest.mark.parametrize("freeze_shapes", [True, False])
@pytest.mark.parametrize("model_class", [model_class for model_class in PROFILE_CLASSES if model_class not in TORAX_CLASSES])
def test_profile_count_equals_trained_leaves_of_built_model(model_class, freeze_shapes, feature_set):
    """Count the leaves a model trains, the shape points included in a case that does not freeze them"""
    if not freeze_shapes and not model_class.HAS_SHAPES:
        pytest.skip("no shapes to train in this class")
    normalizer = make_normalizer("profile", feature_set, "none", None, ("cmod",), target_idx=0, prng_seed=0)
    for model_type in model_class.MODEL_TYPES:
        case_axes = {"freeze_shapes": freeze_shapes, "data_normalization": feature_set}
        model_init_config = _sized_model_init_config(model_class, model_type, case_axes)
        module = model_class.init(model_type, model_init_config, RHO_GRID, normalizer, None)
        trained_leaves = module.trainable_leaves(False, model_init_config)
        embedding_count = _leaf_count(normalizer.trainable_leaves())
        trainable_count = model_class.trainable_parameter_count(model_type, model_init_config)
        leaf_count = _leaf_count(trained_leaves)
        assert trainable_count == leaf_count - embedding_count


@pytest.mark.parametrize("feature_set", COUNTED_FEATURE_SETS)
@pytest.mark.parametrize("multiobjective", [False, True])
@pytest.mark.parametrize(
    "model_class",
    [model_class for model_class in TRANSPORT_CLASSES if model_class not in (*TORAX_CLASSES, TransportPredictorSciMLTaueShape)],
)
def test_transport_count_equals_trained_leaves_of_built_model(model_class, multiobjective, feature_set):
    if multiobjective and not model_class.MULTIOBJECTIVE_SIGNALS:
        pytest.skip("no multiobjective case of this class")
    normalizer = make_normalizer("transport", feature_set, "none", None, ("cmod",), target_idx=0, prng_seed=0)
    for model_type in model_class.MODEL_TYPES:
        case_axes = {"multiobjective": multiobjective, "data_normalization": feature_set}
        model_init_config = _sized_model_init_config(model_class, model_type, case_axes)
        module = model_class.init(model_type, model_init_config, RHO_GRID, normalizer, None)
        trained_leaves = module.trainable_leaves(False, [])
        embedding_count = _leaf_count(normalizer.trainable_leaves())
        trainable_count = model_class.trainable_parameter_count(model_type, model_init_config)
        leaf_count = _leaf_count(trained_leaves)
        assert trainable_count == leaf_count - embedding_count


@pytest.mark.slow
@pytest.mark.parametrize("model_class", TORAX_CLASSES)
def test_torax_count_equals_trained_leaves_of_built_model(model_class):
    """Build the first model type of each TORAX class"""
    model_type = next(iter(model_class.MODEL_TYPES))
    feature_set = "dimensionless-fgw"
    model_family = "transport"
    trainable_argument: dict | list = []
    if model_class is ProfilePredictorSciMLTorax:
        model_family = "profile"
        trainable_argument = {}
    normalizer = make_normalizer(model_family, feature_set, "none", None, ("cmod",), target_idx=0, prng_seed=0)
    case_axes = {"geometry_builder": "circular", "data_normalization": feature_set}
    model_init_config = _sized_model_init_config(model_class, model_type, case_axes)
    module = model_class.init(model_type, model_init_config, RHO_GRID, normalizer, None)
    trained_leaves = module.trainable_leaves(False, trainable_argument)
    trainable_count = model_class.trainable_parameter_count(model_type, model_init_config)
    leaf_count = _leaf_count(trained_leaves)
    assert trainable_count == leaf_count
