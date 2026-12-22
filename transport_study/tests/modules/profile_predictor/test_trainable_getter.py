"""Which profile predictor leaves a case trains (ProfilePredictorTRB.get_trainable_getter)."""

import jax
import pytest

from transport_study.config import RHO_GRID
from transport_study.modules.normalization import InputNormalizer, make_normalizer
from transport_study.modules.profile_predictor.dd_mlp import ProfilePredictorMLP
from transport_study.modules.profile_predictor.dd_randomfeature import (
    ProfilePredictorRandomFeature,
)
from transport_study.modules.profile_predictor.sciml_shape import (
    ProfilePredictorSciMLShape,
)
from transport_study.modules.profile_predictor.trb import ProfilePredictorTRB

# The model classes with one network and their model init configs, small
MODEL_CLASSES = {"dd-mlp": ProfilePredictorMLP, "dd-randomfeature": ProfilePredictorRandomFeature}
MODEL_INIT_CONFIGS = {
    "dd-mlp": {"nn_width": 4, "nn_depth": 2, "prng_seed": 0},
    "dd-randomfeature": {**ProfilePredictorRandomFeature.model_init_defaults("dd-randomfeature"), "reservoir_size": 16, "prng_seed": 0},
}


def _normalizer(feature_set: str) -> InputNormalizer:
    return make_normalizer("profile", feature_set, "none", None, ("cmod", "mast"), target_idx=1, prng_seed=0)


@pytest.mark.parametrize("model_type", list(MODEL_CLASSES))
def test_device_embedding_trains_beside_network(model_type):
    """Train the network and the device embedding, never the other leaves of the normalizer or the reservoir"""
    normalizer = _normalizer("dimensionless-embedding")
    module = MODEL_CLASSES[model_type].init(model_type, MODEL_INIT_CONFIGS[model_type], RHO_GRID, normalizer, None)
    get_trainable = ProfilePredictorTRB.get_trainable_getter({"model_type": model_type, "domain_adaptation": None})

    trainable = get_trainable(module)

    embedding_leaves = normalizer.trainable_leaves()
    assert embedding_leaves
    expected_leaves = [*jax.tree.leaves(module.nn), *embedding_leaves]
    assert {id(leaf) for leaf in jax.tree.leaves(trainable)} == {id(leaf) for leaf in expected_leaves}


@pytest.mark.parametrize("model_type", list(MODEL_CLASSES))
def test_transfer_trains_only_the_last_layer(model_type):
    """The reservoir weights and the normalizer statistics restored from the pretrain stay frozen, as do the earlier layers."""
    normalizer = _normalizer("dimensionless-fgw")
    module = MODEL_CLASSES[model_type].init(model_type, MODEL_INIT_CONFIGS[model_type], RHO_GRID, normalizer, None)
    get_trainable = ProfilePredictorTRB.get_trainable_getter({"model_type": model_type, "domain_adaptation": "transfer"})

    trainable = get_trainable(module)

    last_layer_ids = {id(leaf) for leaf in jax.tree.leaves(module.nn.layers[-1])}
    assert {id(leaf) for leaf in trainable} == last_layer_ids


@pytest.mark.parametrize("freeze_shapes", [True, False])
def test_shape_init_trains_the_network_and_unfrozen_shape_points(freeze_shapes):
    """The network always trains and the shape points only with freeze_shapes off,
    never the rho grid a shape is interpolated on or the normalizer statistics."""
    model_init_config = {"n_shapes": 2, "nn_width": 4, "nn_depth": 2, "prng_seed": 0}
    normalizer = _normalizer("dimensionless-fgw")
    module = ProfilePredictorSciMLShape.init("sciml-shape-kmeans", model_init_config, RHO_GRID, normalizer, None)
    get_trainable = ProfilePredictorTRB.get_trainable_getter(
        {"model_type": "sciml-shape-kmeans", "domain_adaptation": None, "freeze_shapes": freeze_shapes}
    )

    trainable_ids = {id(leaf) for leaf in get_trainable(module)}

    shapes = (*module.te_shapes, *module.ne_shapes)
    expected_leaves = jax.tree.leaves(module.nn)
    if not freeze_shapes:
        expected_leaves += [shape.coeffs for shape in shapes]
    assert trainable_ids == {id(leaf) for leaf in expected_leaves}
    grid_ids = {id(shape.basis.grid) for shape in shapes}
    assert not trainable_ids & grid_ids
