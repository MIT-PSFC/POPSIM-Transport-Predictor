"""Tests of the fixed random weights of the reservoir models"""

import jax
import numpy as np

from transport_study.modules.reservoir_weights import (
    scaled_to_spectral_radius,
    sparse_rows,
)


def test_sparse_rows_scaled_to_spectral_radius():
    """Every row keeps its number of entries unchanged, and the scaled weights have the spectral radius asked for"""
    key = jax.random.PRNGKey(0)
    key_weights, key_sparse = jax.random.split(key)
    num_rows, num_nonzero = 40, 10
    weights_dense = jax.random.normal(key_weights, (num_rows, num_rows))
    weights_sparse = sparse_rows(key_sparse, weights_dense, num_nonzero)
    mask_kept = np.asarray(weights_sparse) != 0
    np.testing.assert_array_equal(mask_kept.sum(axis=1), num_nonzero)
    np.testing.assert_array_equal(np.asarray(weights_sparse)[mask_kept], np.asarray(weights_dense)[mask_kept])
    # The kept columns differ from row to row
    assert len({tuple(row) for row in mask_kept}) > 1

    weights_scaled = scaled_to_spectral_radius(weights_sparse, 0.7)
    eigenvalues = np.linalg.eigvals(np.asarray(weights_scaled))
    largest_magnitude = np.max(np.abs(eigenvalues))
    # The module reads the magnitude from matrix products, the eigenvalue solve here is the independent check
    np.testing.assert_allclose(largest_magnitude, 0.7, rtol=1e-7)
    np.testing.assert_array_equal(np.asarray(weights_scaled) != 0, mask_kept)


def test_sparse_rows_keeps_short_row_whole():
    key = jax.random.PRNGKey(1)
    weights_dense = jax.random.normal(key, (6, 4))
    weights_sparse = sparse_rows(key, weights_dense, 10)
    np.testing.assert_array_equal(np.asarray(weights_sparse), np.asarray(weights_dense))
