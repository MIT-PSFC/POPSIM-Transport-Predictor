"""Attention block and strided history buffer of the power balance and transport transformers

The history row helpers also serve the warm-up of the transport reservoir.
"""

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, PRNGKeyArray
from popsim.ml.dataloading import HISTORY_VAR_SUFFIX

from transport_study.modules.model_types import mlp_parameter_count

# The AttentionBlock fields holding its LayerNorms.
# Their gains and biases train but take no weight decay, a pull toward zero would shrink every normalized token
LAYER_NORM_FIELDS = ("norm_attention", "norm_feedforward")
# Every swept num_heads divides a d_model on this multiple, so a model size sets d_model before the sweep picks the heads
D_MODEL_MULTIPLE = 4
# Smallest d_model a model size gives a transformer: every swept num_heads (at most 4) keeps 2 dimensions per attention head.
# Also the smallest width of the MLP head, which is then no narrower than the latent it reads
TRANSFORMER_WIDTH_FLOOR = 8


def history_buffer_len(history_len: int, history_stride: int) -> int:
    """Rows a buffer holds so that every history_stride-th row, the newest included, makes history_len tokens"""
    if history_len < 1 or history_stride < 1:
        raise ValueError(f"history_len and history_stride must be at least 1, got {history_len} and {history_stride}")
    return (history_len - 1) * history_stride + 1


def shifted_buffer(buffer: Array, newest_row: ArrayLike) -> Array:
    """Return the buffer without its oldest row and with newest_row appended, most recent last"""
    newest_rows = jnp.asarray(newest_row, dtype=buffer.dtype)[jnp.newaxis]
    return jnp.concatenate([buffer[1:], newest_rows], axis=0)


def last_history_rows(observations: Mapping[str, Any], history_var: str, num_rows: int) -> Array:
    """Return the num_rows most recent rows of a history variable the dataloader attached to a sample, most recent last

    observations: the variables the env seeds a state from, each an xarray DataArray
    Raises when the dataloader holds fewer rows than the model takes.
    """
    # asarray: eager callers hand numpy-backed data
    history = jnp.asarray(observations[history_var].data)
    num_rows_held = history.shape[0]
    if num_rows_held < num_rows:
        raise ValueError(f"The dataloader holds {num_rows_held} steps of {history_var}, the model needs {num_rows}.")
    return history[num_rows_held - num_rows :]


def input_history_rows(observations: Mapping[str, Any], input_vars: tuple[str, ...], num_rows: int) -> dict[str, ArrayLike]:
    """Return the num_rows most recent measured rows of every input variable before a sample, keyed by the input variable

    The device of the sample is repeated on every row as ds_source_idx, so the rows build the Inputs of a model family.
    """
    input_rows: dict[str, ArrayLike] = {}
    for input_var in input_vars:
        input_rows[input_var] = last_history_rows(observations, f"{input_var}{HISTORY_VAR_SUFFIX}", num_rows)
    ds_source_idx = jnp.asarray(observations["ds_source_idx"].data)
    input_rows["ds_source_idx"] = jnp.broadcast_to(ds_source_idx, (num_rows,))
    return input_rows


class AttentionBlock(eqx.Module):
    """One pre-LayerNorm transformer block, read at the newest token of a history

    The newest token is the residual stream, so the current step reaches the head without attention.
    It attends over the valid tokens, itself included: a masked token gets a weight of exactly 0.
    A feed-forward sublayer of width 2 d_model follows, with its residual.
    No LayerNorm follows the block: the stream reaches the head with its scale,
    which the transport head needs to size a profile change in physical units.
    """

    norm_attention: eqx.nn.LayerNorm
    attention: eqx.nn.MultiheadAttention
    norm_feedforward: eqx.nn.LayerNorm
    feedforward: eqx.nn.MLP

    @staticmethod
    def parameter_count(d_model: int) -> int:
        """Count the parameters of a block of width d_model: two LayerNorms, four attention projections without bias, and the feed-forward"""
        layer_norms = 2 * 2 * d_model
        attention = 4 * d_model**2
        feedforward = mlp_parameter_count(d_model, d_model, 2 * d_model, depth=1)
        return layer_norms + attention + feedforward

    def __init__(self, d_model: int, num_heads: int, key: PRNGKeyArray):
        if d_model % num_heads != 0:
            # The attention would project onto num_heads x (d_model // num_heads) dimensions, fewer than d_model
            raise ValueError(f"d_model {d_model} is not a multiple of num_heads {num_heads}")
        key_attention, key_feedforward = jax.random.split(key)
        self.norm_attention = eqx.nn.LayerNorm(d_model)
        self.attention = eqx.nn.MultiheadAttention(num_heads=num_heads, query_size=d_model, key=key_attention)
        self.norm_feedforward = eqx.nn.LayerNorm(d_model)
        self.feedforward = eqx.nn.MLP(
            in_size=d_model, out_size=d_model, width_size=2 * d_model, depth=1, activation=jax.nn.gelu, key=key_feedforward
        )

    def __call__(self, tokens: Array, mask_valid: Array) -> Array:
        """Latent of the newest token

        tokens: (n_tokens, d_model), most recent last
        mask_valid: (n_tokens,) bool, False on the tokens the attention never reads.
            The newest token must be valid: with every token masked the attention reads them all alike.
            A masked token still has to hold finite values, its weight of 0 would not remove a NaN.
        """
        tokens_normed = jax.vmap(self.norm_attention)(tokens)
        query = tokens_normed[-1:, :]
        attention_out = self.attention(query, tokens_normed, tokens_normed, mask=mask_valid[jnp.newaxis, :])[0]
        stream = tokens[-1] + attention_out
        stream_normed = self.norm_feedforward(stream)
        feedforward_out = self.feedforward(stream_normed)
        return stream + feedforward_out
