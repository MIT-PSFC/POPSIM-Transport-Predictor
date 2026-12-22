"""Replacements of TORAX functions that give the same results in less time

They are written for the exact TORAX version pinned in pyproject.toml, whose modules look the functions up by name at every trace.
A GPU runs a rollout as a long sequence of small kernels, so its time depends on how many kernels a solver step launches
and hardly on the batch size.
Three places of a TORAX step launch most of them:

- `thomas_solve` eliminates the radial cells one after the other, twice per solve,
  and inverts the block of every cell with a library call.
  `block_tridiagonal_solve` works on every cell at once.
- Three functions of the step are marked for late inlining,
  so XLA fuses none of their operations and runs each as a kernel.
  Without their jit wrapper they are traced into the step.
- `fixed_point` runs a fixed number of iterations as a loop,
  whose reverse pass stores and reads back every intermediate value one array at a time.
  `unrolled_fixed_point` writes the iterations out.
"""

import inspect
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jaxtyping import PyTree
from torax._src import tridiagonal
from torax._src.fvm import residual_and_loss
from torax._src.jax_utils.matrix_inverse import inv
from torax._src.orchestration import step_function_processing
from torax._src.solver import jax_fixed_point
from torax._src.transport_model import transport_coefficients_builder
from torax._src.tridiagonal import BlockTriDiagonal, thomas_solve

# Functions TORAX marks for late inlining, by the module that holds them
_LATE_INLINED_FUNCTIONS = (
    (residual_and_loss, "theta_method_matrix_equation"),
    (transport_coefficients_builder, "calculate_all_transport_coeffs"),
    (step_function_processing, "finalize_outputs"),
)


def _block_product(a: jax.Array, b: jax.Array) -> jax.Array:
    """Return a @ b written as a sum of products, which XLA fuses with the operations around it, unlike a matmul"""
    products = a[..., :, :, None] * b[..., None, :, :]
    return jnp.sum(products, axis=-2)


def _shifted_blocks(blocks: jax.Array, shift: int) -> jax.Array:
    """Return blocks[i + shift] at every position i of the first axis, zero past either end"""
    n_blocks = blocks.shape[0]
    pad_block = [(0, 0)] * (blocks.ndim - 1)
    if shift > 0:
        return jnp.pad(blocks[shift:], [(0, shift), *pad_block])
    return jnp.pad(blocks[: n_blocks + shift], [(-shift, 0), *pad_block])


def cyclic_reduction_solve(matrix: BlockTriDiagonal, rhs: jax.Array) -> jax.Array:
    """Solve matrix @ x = rhs by parallel cyclic reduction, rhs and x of shape (num_blocks, block_size)

    A sweep eliminates the two neighbors of every row at once and couples the row to those at twice the distance.
    After log2(num_blocks) sweeps no row has a neighbor left, and each is solved alone.
    Like the Thomas algorithm it does not pivot between blocks, which an implicit diffusion step does not need.
    """
    pad_block = [(0, 0), (0, 0)]
    diagonal = matrix.diagonal
    lower = jnp.pad(matrix.lower, [(1, 0), *pad_block])
    upper = jnp.pad(matrix.upper, [(0, 1), *pad_block])
    rhs_column = rhs[..., None]
    distance = 1
    while distance < matrix.num_blocks:
        diagonal_inverse = inv(diagonal, implementation="cramer")
        lower_scaled = _block_product(diagonal_inverse, lower)
        upper_scaled = _block_product(diagonal_inverse, upper)
        rhs_scaled = _block_product(diagonal_inverse, rhs_column)

        lower_of_previous = _shifted_blocks(lower_scaled, -distance)
        upper_of_previous = _shifted_blocks(upper_scaled, -distance)
        rhs_of_previous = _shifted_blocks(rhs_scaled, -distance)
        lower_of_next = _shifted_blocks(lower_scaled, distance)
        upper_of_next = _shifted_blocks(upper_scaled, distance)
        rhs_of_next = _shifted_blocks(rhs_scaled, distance)

        diagonal_change_previous = _block_product(lower, upper_of_previous)
        diagonal_change_next = _block_product(upper, lower_of_next)
        rhs_change_previous = _block_product(lower, rhs_of_previous)
        rhs_change_next = _block_product(upper, rhs_of_next)
        lower_two_away = _block_product(lower, lower_of_previous)
        upper_two_away = _block_product(upper, upper_of_next)

        diagonal = diagonal - diagonal_change_previous - diagonal_change_next
        rhs_column = rhs_column - rhs_change_previous - rhs_change_next
        lower = -lower_two_away
        upper = -upper_two_away
        distance *= 2
    diagonal_inverse = inv(diagonal, implementation="cramer")
    solution_column = _block_product(diagonal_inverse, rhs_column)
    return solution_column[..., 0]


def _transposed(matrix: BlockTriDiagonal) -> BlockTriDiagonal:
    """Return the transpose of a block tridiagonal matrix"""
    return BlockTriDiagonal(
        lower=jnp.swapaxes(matrix.upper, -1, -2),
        diagonal=jnp.swapaxes(matrix.diagonal, -1, -2),
        upper=jnp.swapaxes(matrix.lower, -1, -2),
    )


def block_tridiagonal_solve(block_tridiag: BlockTriDiagonal, rhs: jax.Array) -> jax.Array:
    """Solve block_tridiag @ x = rhs, by cyclic reduction on a GPU and by the Thomas algorithm of TORAX on a CPU

    Cyclic reduction does log2(num_blocks) times the work of the Thomas algorithm in far fewer kernels,
    so a CPU, which launches none, is about twice as fast with the Thomas algorithm.
    The reverse pass solves the transposed system once instead of going back through the elimination.
    """
    solve_blocks = thomas_solve if jax.default_backend() == "cpu" else cyclic_reduction_solve
    matrix = jax.lax.stop_gradient(block_tridiag)
    matrix_transposed = _transposed(matrix)
    return jax.lax.custom_linear_solve(
        block_tridiag.matvec,
        rhs,
        solve=lambda _, right_side: solve_blocks(matrix, right_side),
        transpose_solve=lambda _, right_side: solve_blocks(matrix_transposed, right_side),
    )


def unrolled_fixed_point(
    func: Callable,
    x0: PyTree,
    *,
    maxiter: int,
    atol: float,
    rtol: float,
    termination_criterion: str,
    use_backtracking: bool,
    sufficient_decrease: float,
    step_size_reduction_factor: float,
) -> PyTree:
    """Return x0 after maxiter applications of func, the iterations written out in place of a loop

    The keywords are those TORAX passes, the tolerances and the backtracking settings have no effect.
    """
    if termination_criterion != "max_iterations" or use_backtracking:
        raise ValueError(
            "The study runs a fixed number of fixed-point iterations: "
            "fixed_point_termination_criterion 'max_iterations' and fixed_point_use_backtracking False"
        )
    x = x0
    for _ in range(maxiter):
        x = func(x)
    return x


def install_torax_overrides() -> None:
    """Put the replacements in the TORAX modules that call them, for every TORAX simulation of the process"""
    tridiagonal.thomas_solve = block_tridiagonal_solve
    jax_fixed_point.fixed_point = unrolled_fixed_point
    for module, function_name in _LATE_INLINED_FUNCTIONS:
        function = getattr(module, function_name)
        function_without_jit = inspect.unwrap(function)
        setattr(module, function_name, function_without_jit)
