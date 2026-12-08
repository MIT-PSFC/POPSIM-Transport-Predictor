"""Fixed random weights of the reservoir models: the spectral radius scaling and the sparse rows"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray


def scaled_to_spectral_radius(weights: Array, spectral_radius: float) -> Array:
    """Return square recurrent weights rescaled so that their largest eigenvalue magnitude is spectral_radius

    A radius below 1 is the standard echo state heuristic for fading memory of the initial state,
    though only a largest singular value below 1 guarantees a contracting update.
    The eigenvalues are computed with numpy at init, a general eigenvalue solve is host-side anyway.
    """
    weights_host = np.asarray(weights)
    eigenvalues = np.linalg.eigvals(weights_host)
    eigenvalue_magnitudes = np.abs(eigenvalues)
    largest_magnitude = float(np.max(eigenvalue_magnitudes))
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
