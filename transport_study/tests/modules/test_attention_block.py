"""Tests of the attention block the two transformers share: its key mask and its residual stream"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from transport_study.modules.attention_block import AttentionBlock

D_MODEL = 8
N_TOKENS = 5


@pytest.fixture(scope="module")
def block() -> AttentionBlock:
    key = jax.random.PRNGKey(0)
    return AttentionBlock(D_MODEL, 2, key)


@pytest.fixture(scope="module")
def tokens():
    key = jax.random.PRNGKey(1)
    return jax.random.normal(key, (N_TOKENS, D_MODEL))


def test_masked_token_reaches_no_output_and_no_gradient(block, tokens):
    mask_valid = jnp.array([False, True, False, True, True])
    latent = block(tokens, mask_valid)

    # Other values in the masked rows, the valid rows untouched
    tokens_changed = jnp.where(mask_valid[:, jnp.newaxis], tokens, 10.0 * tokens + 3.0)
    latent_changed = block(tokens_changed, mask_valid)
    np.testing.assert_array_equal(np.asarray(latent_changed), np.asarray(latent))

    # (d_model, n_tokens, d_model) sensitivity of the latent to every token
    latent_jacobian = jax.jacrev(block)(tokens, mask_valid)
    token_sensitivity = np.abs(np.asarray(latent_jacobian)).max(axis=(0, 2))
    np.testing.assert_array_equal(token_sensitivity[~np.asarray(mask_valid)], 0.0)
    assert np.all(token_sensitivity[np.asarray(mask_valid)] > 0)


def test_single_valid_token_equals_one_token_history(block, tokens):
    mask_newest_only = jnp.arange(N_TOKENS) == N_TOKENS - 1
    latent_masked = block(tokens, mask_newest_only)
    latent_one_token = block(tokens[-1:], jnp.array([True]))
    np.testing.assert_allclose(np.asarray(latent_masked), np.asarray(latent_one_token), rtol=1e-12)


def test_all_valid_mask_equals_unmasked_attention(block, tokens):
    """An all-valid mask gives the latent of the same block with unmasked attention

    The block is written out here, so this pins the mask alone and not the layout of the block.
    """
    mask_all_valid = jnp.ones(N_TOKENS, dtype=bool)
    latent = block(tokens, mask_all_valid)

    tokens_normed = jax.vmap(block.norm_attention)(tokens)
    attention_out = block.attention(tokens_normed[-1:], tokens_normed, tokens_normed)[0]
    stream = tokens[-1] + attention_out
    stream_normed = block.norm_feedforward(stream)
    latent_expected = stream + block.feedforward(stream_normed)
    np.testing.assert_array_equal(np.asarray(latent), np.asarray(latent_expected))


def test_gradients_finite_with_one_valid_token(block, tokens):
    """A softmax over the newest token alone leaves every layer of the block a finite gradient"""
    mask_newest_only = jnp.arange(N_TOKENS) == N_TOKENS - 1

    def latent_sum(block_differentiated: AttentionBlock):
        latent = block_differentiated(tokens, mask_newest_only)
        return jnp.sum(latent)

    grads = eqx.filter_grad(latent_sum)(block)
    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert len(grad_leaves) > 0
    for grad_leaf in grad_leaves:
        assert np.all(np.isfinite(np.asarray(grad_leaf)))
    # The value path of the attention and the feed-forward both carry the newest token
    assert np.any(np.asarray(grads.attention.value_proj.weight) != 0)
    assert np.any(np.asarray(grads.feedforward.layers[0].weight) != 0)
