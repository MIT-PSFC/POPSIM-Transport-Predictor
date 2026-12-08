"""Fixed random weights of the reservoir models: the spectral radius scaling and the sparse rows"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

# Squarings of the weights in _largest_eigenvalue_magnitude, which reads the growth of the weights to the power 2^30
NUM_SQUARINGS = 30


def _largest_eigenvalue_magnitude(weights: Array) -> Array:
    """Largest eigenvalue magnitude of square weights, from matrix products alone

    The norm of weights^n grows as the largest eigenvalue magnitude to the power n (Gelfand),
    so the n-th root of that norm at n = 2^NUM_SQUARINGS is the magnitude,
    within a relative 1e-8 on the reservoir weights in float64, the precision of popsim.
    Each squaring is normalized, and the logs of the norms add up to the log of the root.
    No eigenvalue solve runs: numpy's is OpenBLAS, whose thread pool can deadlock on a node under core contention.
    """
    norm = jnp.linalg.norm(weights)
    power_normalized = weights / norm
    log_magnitude = jnp.log(norm)
    for squaring in range(1, NUM_SQUARINGS + 1):
        power_squared = power_normalized @ power_normalized
        norm = jnp.linalg.norm(power_squared)
        power_normalized = power_squared / norm
        log_norm = jnp.log(norm)
        log_magnitude = log_magnitude + log_norm / 2**squaring
    return jnp.exp(log_magnitude)


def scaled_to_spectral_radius(weights: Array, spectral_radius: float) -> Array:
    """Return square recurrent weights rescaled so that their largest eigenvalue magnitude is spectral_radius

    A radius below 1 is the standard echo state heuristic for fading memory of the initial state,
    though only a largest singular value below 1 guarantees a contracting update.
    """
    largest_magnitude = _largest_eigenvalue_magnitude(weights)
    return weights * (spectral_radius / largest_magnitude)


def sparse_rows(key: PRNGKeyArray, weights: Array, num_nonzero: int) -> Array:
    """Return the weights with all but num_nonzero entries of every row set to 0, the kept columns drawn at random per row

    A row shorter than num_nonzero is kept whole.
    """
    column_noise = jax.random.uniform(key, weights.shape)
    column_order = jnp.argsort(column_noise, axis=1)
    column_ranks = jnp.argsort(column_order, axis=1)
    mask_kept = column_ranks < num_nonzero
    return jnp.where(mask_kept, weights, 0.0)
