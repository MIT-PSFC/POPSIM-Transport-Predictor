"""Tests of the transport CNN: the start from persistence, and the gradients and the trainable selection of every layer"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from transport_study import RADIAL_DIM
from transport_study.modules.transport_predictor.module import TransportPredictorEnv
from transport_study.tests.modules.transport_predictor.synthetic_plasma import (
    N_RHO,
    NE0,
    TE0,
    fresh_cnn,
    make_inputs,
    make_observations,
    with_random_head,
)


def test_fresh_cnn_holds_measured_profile():
    module = fresh_cnn()
    # Every seeded point above MIN_PROFILE, where the leaky floor is the identity
    ne0 = NE0 + 0.1
    te0 = TE0 + 0.1
    obs = make_observations(n_e_1e20=(RADIAL_DIM, ne0), t_e_keV=(RADIAL_DIM, te0))
    state = TransportPredictorEnv(module=module, domain_adaptation=None).create_state(obs, obs)
    np.testing.assert_array_equal(np.asarray(state.profiles), np.concatenate([ne0, te0]))
    next_state, output = module(state, make_inputs())
    np.testing.assert_array_equal(np.asarray(next_state.profiles), np.asarray(state.profiles))
    np.testing.assert_array_equal(np.asarray(output.ne), np.asarray(state.profiles[:N_RHO]))
    np.testing.assert_array_equal(np.asarray(output.te), np.asarray(state.profiles[N_RHO:]))


def test_encoding_reads_every_profile_point():
    """Every ne and te point of the grid, the edge included, moves the encoding"""
    module = fresh_cnn()
    profile_channels = jnp.stack([NE0 + 0.1, TE0 + 0.1]) / 2.0
    encoding_jacobian = jax.jacfwd(module.encoded_profiles)(profile_channels)
    assert encoding_jacobian.shape[1:] == (2, N_RHO)
    sensitivity = np.abs(np.asarray(encoding_jacobian)).max(axis=0)
    assert np.all(sensitivity > 0)


def test_rollout_gradients_reach_every_trained_layer():
    """Through a rollout every layer has a finite gradient that is not zero, and the trainable selection is those layers

    The selection holds no normalizer leaf, and a transfer finetune trains the last layer of the head alone.
    """
    module = with_random_head(fresh_cnn())
    env = TransportPredictorEnv(module=module, domain_adaptation=None)
    obs = make_observations(n_e_1e20=(RADIAL_DIM, NE0 + 0.1), t_e_keV=(RADIAL_DIM, TE0 + 0.1))
    state_start = env.create_state(obs, obs)
    inputs = make_inputs()

    def rolled_out_profile_sum(module_differentiated):
        state = state_start
        for _ in range(4):
            state, _ = module_differentiated(state, inputs)
        return jnp.sum(state.profiles)

    grads = eqx.filter_grad(rolled_out_profile_sum)(module)
    for grad_leaf in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(grad_leaf)))
    layers_differentiated = (*grads.conv_blocks, grads.bottleneck, *grads.head.layers)
    for layer_grads in layers_differentiated:
        assert np.any(np.asarray(layer_grads.weight) != 0)

    selection = env.get_trainable()
    selection_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(selection)}
    float_arrays = eqx.filter(module, eqx.is_inexact_array)
    float_array_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(float_arrays)}
    normalizer_arrays = eqx.filter(module.normalizer, eqx.is_array)
    normalizer_ids = {id(leaf) for leaf in jax.tree_util.tree_leaves(normalizer_arrays)}
    assert len(normalizer_ids) > 0
    assert selection_ids == float_array_ids - normalizer_ids

    selection_transfer = TransportPredictorEnv(module=module, domain_adaptation="transfer").get_trainable()
    last_layer = module.head.layers[-1]
    assert {id(leaf) for leaf in selection_transfer} == {id(last_layer.weight), id(last_layer.bias)}
