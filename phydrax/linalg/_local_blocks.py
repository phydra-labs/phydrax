#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from .._validation import finite_real_scalar


LocalBlockFactorizationKind = Literal["lu", "weighted-cholesky"]


class LocalBlockFactorization(StrictModule):
    """Immutable batched factorization of equal-sized local blocks."""

    factors: Array
    pivots: Array
    metric_sqrt: Array
    failed_blocks: Array
    kind: LocalBlockFactorizationKind = eqx.field(static=True)
    num_blocks: int = eqx.field(static=True)
    block_size: int = eqx.field(static=True)

    def __init__(
        self,
        factors: Array,
        pivots: Array,
        metric_sqrt: Array,
        failed_blocks: Array,
        /,
        *,
        kind: LocalBlockFactorizationKind,
    ) -> None:
        self.factors = factors
        self.pivots = pivots
        self.metric_sqrt = metric_sqrt
        self.failed_blocks = failed_blocks
        self.kind = kind
        self.num_blocks = factors.shape[0]
        self.block_size = factors.shape[1]


class LocalBlockSolveResult(StrictModule):
    """Per-block solution and failure evidence for one local factorization."""

    value: Array
    failed_blocks: Array


def prepare_local_block_factorization(
    blocks: ArrayLike,
    /,
    *,
    positive_definite: bool = False,
    metric_weights: ArrayLike | None = None,
    relative_pivot_tolerance: float | None = None,
) -> LocalBlockFactorization:
    """Factor square local blocks; zero cutoff admits every finite nonzero pivot."""
    matrices = jnp.asarray(blocks)
    if matrices.ndim != 3 or matrices.shape[1] != matrices.shape[2]:
        raise ValueError("Local block factorization requires square blocks.")
    if any(size < 1 for size in matrices.shape):
        raise ValueError("Local block dimensions must be positive.")
    if not jnp.issubdtype(matrices.dtype, jnp.inexact):
        matrices = matrices.astype("float64")
    num_blocks, block_size, _ = matrices.shape
    real_dtype = jnp.empty((), dtype=matrices.dtype).real.dtype
    epsilon = jnp.finfo(real_dtype).eps
    relative = (
        epsilon * block_size
        if relative_pivot_tolerance is None
        else finite_real_scalar(relative_pivot_tolerance, "relative_pivot_tolerance")
    )
    if relative < 0.0:
        raise ValueError("relative_pivot_tolerance must be nonnegative.")
    finite = jnp.all(jnp.isfinite(matrices), axis=(-2, -1))

    if positive_definite:
        weights = (
            jnp.ones((num_blocks, block_size), dtype=real_dtype)
            if metric_weights is None
            else jnp.asarray(metric_weights, dtype=real_dtype)
        )
        if weights.shape != (num_blocks, block_size):
            raise ValueError("metric_weights must match the grouped local block layout.")
        valid_weights = jnp.all(jnp.isfinite(weights) & (weights > 0.0), axis=-1)
        metric_sqrt = jnp.sqrt(weights)
        transformed = metric_sqrt[:, :, None] * matrices / metric_sqrt[:, None, :]
        symmetry_error = jnp.max(
            jnp.abs(transformed - jnp.conj(jnp.swapaxes(transformed, -1, -2))),
            axis=(-2, -1),
        )
        scale = jnp.max(jnp.abs(transformed), axis=(-2, -1))
        symmetry_tolerance = epsilon * block_size * scale
        minimum_diagonal = jnp.sqrt(relative * scale)
        factors = jnp.linalg.cholesky(transformed)
        factor_diagonal = jnp.real(jnp.diagonal(factors, axis1=-2, axis2=-1))
        failed = (
            ~finite
            | ~valid_weights
            | (symmetry_error > symmetry_tolerance)
            | jnp.any(~jnp.isfinite(factors), axis=(-2, -1))
            | jnp.any(factor_diagonal <= minimum_diagonal[:, None], axis=-1)
        )
        pivots = jnp.zeros((num_blocks, block_size), dtype=jnp.int32)
        return LocalBlockFactorization(
            factors,
            pivots,
            metric_sqrt,
            failed,
            kind="weighted-cholesky",
        )

    tolerance = relative * jnp.max(jnp.abs(matrices), axis=(-2, -1))
    factors, pivots = jsp.linalg.lu_factor(matrices)
    factor_diagonal = jnp.diagonal(factors, axis1=-2, axis2=-1)
    failed = (
        ~finite
        | jnp.any(~jnp.isfinite(factors), axis=(-2, -1))
        | jnp.any(jnp.abs(factor_diagonal) <= tolerance[:, None], axis=-1)
    )
    return LocalBlockFactorization(
        factors,
        pivots,
        jnp.ones((num_blocks, block_size), dtype=real_dtype),
        failed,
        kind="lu",
    )


def solve_local_blocks_detailed(
    factorization: LocalBlockFactorization,
    right_hand_side: ArrayLike,
    /,
) -> LocalBlockSolveResult:
    """Apply one factorization while retaining independent block failures."""
    if not isinstance(factorization, LocalBlockFactorization):
        raise TypeError("factorization must be a LocalBlockFactorization.")
    rhs = jnp.asarray(right_hand_side)
    expected_prefix = (factorization.num_blocks, factorization.block_size)
    if rhs.shape[:2] != expected_prefix:
        raise ValueError(
            f"right_hand_side must begin with shape {expected_prefix}; got {rhs.shape}."
        )
    trailing_shape = rhs.shape[2:]
    columns = rhs.reshape(expected_prefix + (-1,))

    if factorization.kind == "lu":
        solution = jsp.linalg.lu_solve(
            (factorization.factors, factorization.pivots),
            columns,
        )
    else:
        weighted = columns * factorization.metric_sqrt[:, :, None]
        intermediate = jsp.linalg.solve_triangular(
            factorization.factors,
            weighted,
            lower=True,
        )
        transformed_solution = jsp.linalg.solve_triangular(
            jnp.conj(jnp.swapaxes(factorization.factors, -1, -2)),
            intermediate,
            lower=False,
        )
        solution = transformed_solution / factorization.metric_sqrt[:, :, None]

    failed_blocks = factorization.failed_blocks | jnp.any(
        ~jnp.isfinite(solution), axis=(1, 2)
    )
    solution = jnp.where(
        failed_blocks[:, None, None],
        jnp.zeros((), dtype=solution.dtype),
        solution,
    )
    return LocalBlockSolveResult(
        value=solution.reshape(expected_prefix + trailing_shape),
        failed_blocks=failed_blocks,
    )


def solve_local_blocks(
    factorization: LocalBlockFactorization,
    right_hand_side: ArrayLike,
    /,
) -> tuple[Array, Array]:
    """Apply one local factorization and return the solution and failure flag."""
    detailed = solve_local_blocks_detailed(factorization, right_hand_side)
    failed = jnp.any(detailed.failed_blocks)
    solution = jnp.where(
        failed,
        jnp.zeros((), dtype=detailed.value.dtype),
        detailed.value,
    )
    return solution, failed


def _portable_positive_definite_solve(
    matrix: Array,
    right_hand_side: Array,
    /,
) -> tuple[Array, Array]:
    """Batched Cholesky solve expressed only with portable array primitives."""
    batch_size, dimension, _ = matrix.shape
    row_indices = jnp.arange(dimension)
    factor = jnp.zeros_like(matrix)
    failed = jnp.zeros((batch_size,), dtype=jnp.bool_)

    def factor_step(index: Array, state: tuple[Array, Array]) -> tuple[Array, Array]:
        current, current_failed = state
        selector = jax.nn.one_hot(index, dimension, dtype=matrix.dtype)
        diagonal_selector = selector[:, None] * selector[None, :]
        row = jnp.sum(current * selector[None, :, None], axis=1)
        matrix_diagonal = jnp.sum(matrix * diagonal_selector[None, :, :], axis=(-2, -1))
        diagonal_residual = matrix_diagonal - jnp.sum(row * row, axis=-1)
        valid = jnp.isfinite(diagonal_residual) & (diagonal_residual > 0.0)
        diagonal = jnp.sqrt(jnp.where(valid, diagonal_residual, 1.0))
        current = (
            current * (1.0 - diagonal_selector[None, :, :])
            + diagonal[:, None, None] * diagonal_selector[None, :, :]
        )
        pivot_row = jnp.sum(current * selector[None, :, None], axis=1)
        products = jnp.sum(current * pivot_row[:, None, :], axis=-1)
        matrix_column = jnp.sum(matrix * selector[None, None, :], axis=-1)
        column = (matrix_column - products) / diagonal[:, None]
        current_column = jnp.sum(current * selector[None, None, :], axis=-1)
        updated_column = jnp.where(
            row_indices[None, :] > index,
            column,
            current_column,
        )
        current = (
            current * (1.0 - selector[None, None, :])
            + updated_column[:, :, None] * selector[None, None, :]
        )
        return current, current_failed | ~valid

    factor, failed = jax.lax.fori_loop(
        0,
        dimension,
        factor_step,
        (factor, failed),
    )
    forward = jnp.zeros_like(right_hand_side)

    def forward_step(index: Array, current: Array) -> Array:
        selector = jax.nn.one_hot(index, dimension, dtype=matrix.dtype)
        factor_row = jnp.sum(factor * selector[None, :, None], axis=1)
        rhs_value = jnp.sum(right_hand_side * selector[None, :], axis=-1)
        diagonal = jnp.sum(factor_row * selector[None, :], axis=-1)
        value = (rhs_value - jnp.sum(factor_row * current, axis=-1)) / diagonal
        return current * (1.0 - selector[None, :]) + value[:, None] * selector[None, :]

    forward = jax.lax.fori_loop(0, dimension, forward_step, forward)
    solution = jnp.zeros_like(right_hand_side)

    def backward_step(offset: Array, current: Array) -> Array:
        index = dimension - 1 - offset
        selector = jax.nn.one_hot(index, dimension, dtype=matrix.dtype)
        factor_column = jnp.sum(factor * selector[None, None, :], axis=-1)
        rhs_value = jnp.sum(forward * selector[None, :], axis=-1)
        diagonal = jnp.sum(factor_column * selector[None, :], axis=-1)
        value = (rhs_value - jnp.sum(factor_column * current, axis=-1)) / diagonal
        return current * (1.0 - selector[None, :]) + value[:, None] * selector[None, :]

    solution = jax.lax.fori_loop(0, dimension, backward_step, solution)
    failed |= jnp.any(~jnp.isfinite(factor), axis=(-2, -1)) | jnp.any(
        ~jnp.isfinite(solution), axis=-1
    )
    return jnp.where(failed[:, None], 0.0, solution), failed


__all__ = [
    "LocalBlockFactorization",
    "LocalBlockFactorizationKind",
    "LocalBlockSolveResult",
    "prepare_local_block_factorization",
    "solve_local_blocks",
    "solve_local_blocks_detailed",
]
