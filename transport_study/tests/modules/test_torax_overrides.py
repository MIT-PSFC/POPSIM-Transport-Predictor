"""Tests of the TORAX replacements against a dense solve, and of a solver step that has to call them"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from torax import experimental as torax_experimental
from torax._src.tridiagonal import BlockTriDiagonal

from transport_study.modules import torax_overrides
from transport_study.modules.torax_common import make_step_fn_and_grid

# torax_overrides holds the Thomas algorithm of TORAX, the TORAX module holds its replacement
from transport_study.modules.torax_overrides import (
    block_tridiagonal_solve,
    cyclic_reduction_solve,
    thomas_solve,
)
from transport_study.modules.transport_predictor.train_configs import (
    make_transport_torax_config,
)


def _coupled_diffusion_system(n_cells: int, n_channels: int, storage: float) -> tuple[BlockTriDiagonal, jax.Array]:
    """Build the matrix and right-hand side of an implicit diffusion step whose channels are all coupled

    The conductances span four decades over the cells.
    A small storage term leaves the matrix nearly singular, as a long step does.
    No block is symmetric, so a solve that misses a transpose of one gives a wrong gradient.
    """
    rng = np.random.default_rng(0)
    conductance = 10.0 ** rng.uniform(-1, 3, (n_cells + 1, n_channels))
    # No flux through the axis
    conductance[0] = 0.0
    channel_eye = np.eye(n_channels)
    # Share of each channel in the flux of every other one
    cross_share_lower = channel_eye + rng.uniform(-0.1, 0.1, (n_cells - 1, n_channels, n_channels))
    cross_share_upper = channel_eye + rng.uniform(-0.1, 0.1, (n_cells - 1, n_channels, n_channels))
    lower = -conductance[1:-1, :, None] * cross_share_lower
    upper = -conductance[1:-1, :, None] * cross_share_upper
    diagonal_entries = storage * rng.uniform(0.5, 1.5, (n_cells, n_channels)) + conductance[:-1] + conductance[1:]
    exchange = storage * rng.uniform(-0.2, 0.2, (n_cells, n_channels, n_channels))
    diagonal = diagonal_entries[..., None] * channel_eye + exchange
    rhs = rng.normal(size=(n_cells, n_channels))
    lower, diagonal, upper, rhs = (jnp.array(values) for values in (lower, diagonal, upper, rhs))
    return BlockTriDiagonal(lower=lower, diagonal=diagonal, upper=upper), rhs


def _dense_solve(matrix: BlockTriDiagonal, rhs: jax.Array) -> jax.Array:
    matrix_dense = matrix.to_dense()
    solution_flat = jnp.linalg.solve(matrix_dense, rhs.ravel())
    return solution_flat.reshape(rhs.shape)


# The profile relaxation solves 4 channels, the transport step 3, both on 50 cells
@pytest.mark.parametrize("n_cells, n_channels, storage", [(50, 3, 1.0), (50, 4, 1.0), (64, 3, 1.0), (25, 3, 1.0), (50, 3, 1e-2)])
@pytest.mark.parametrize("solve_blocks", [thomas_solve, cyclic_reduction_solve])
def test_block_solve_and_gradient_match_dense_solve(solve_blocks, n_cells, n_channels, storage, monkeypatch):
    # The tests run on a CPU, which takes the Thomas algorithm
    monkeypatch.setattr(torax_overrides, "thomas_solve", solve_blocks)
    matrix, rhs = _coupled_diffusion_system(n_cells, n_channels, storage)
    # The training batches the solve over samples
    sample_scales = jnp.array([1.0, 2.0])
    matrix_batch, rhs_batch = jax.vmap(lambda scale: (jax.tree.map(lambda blocks: scale * blocks, matrix), scale**2 * rhs))(sample_scales)

    def solution_and_gradients(solve):
        def scalar_of_solution(matrix, rhs):
            solution = solve(matrix, rhs)
            solution_sines = jnp.sin(solution)
            return jnp.sum(solution_sines), solution

        gradient_fn = jax.grad(scalar_of_solution, argnums=(0, 1), has_aux=True)
        gradient_batch_fn = jax.vmap(gradient_fn)
        gradients, solutions = gradient_batch_fn(matrix_batch, rhs_batch)
        gradient_leaves = jax.tree.leaves(gradients)
        return [solutions, *gradient_leaves]

    results = solution_and_gradients(block_tridiagonal_solve)
    results_dense = solution_and_gradients(_dense_solve)
    for values, values_dense in zip(results, results_dense, strict=True):
        value_scale = np.abs(values_dense).max()
        np.testing.assert_allclose(values, values_dense, rtol=0, atol=1e-8 * value_scale)


def test_solver_step_calls_replacements(monkeypatch):
    solve_shapes = []

    def recorded_solve(matrix, rhs):
        solve_shapes.append(rhs.shape)
        return thomas_solve(matrix, rhs)

    monkeypatch.setattr(torax_overrides, "thomas_solve", recorded_solve)
    torax_config = make_transport_torax_config("gyrobohm")
    step_fn, face_centers, _ = make_step_fn_and_grid(torax_config, "gyrobohm")
    sim_state, post_processed = torax_experimental.get_initial_state_and_post_processed_outputs(step_fn)
    # A step an earlier test traced would come from the cache without calling the solve
    jax.clear_caches()
    trace_step = jax.make_jaxpr(lambda state: step_fn(state, post_processed)[0])
    step_jaxpr = trace_step(sim_state)

    # One solve of T_i, T_e, and n_e per fixed-point iteration beside the first pass, each traced apart
    n_passes = 1 + torax_config["solver"]["n_fixed_point_iterations"]
    assert solve_shapes == [(len(face_centers) - 1, 3)] * n_passes
    # A jitted function would be a named call within the step
    step_text = str(step_jaxpr)
    for function_name in ("theta_method_matrix_equation", "calculate_all_transport_coeffs", "finalize_outputs"):
        assert f"name={function_name}" not in step_text
    assert "name=fixed_point_method" in step_text
