#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import functools
import operator
from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ._norm import _safe_sqrt


_LOCAL_EXTENT = 8


class SmallLinearSolvePlan(StrictModule, NonTrainableState):
    dimension: int = eqx.field(static=True)
    singular_tolerance: float = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    refinement_iterations: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        /,
        *,
        singular_tolerance: float = 1e-12,
        maximum_condition: float = 1e12,
        refinement_iterations: int = 1,
    ) -> None:
        dimension_ = int(dimension)
        if dimension_ < 1 or dimension_ > _LOCAL_EXTENT:
            raise ValueError(
                f"SmallLinearSolvePlan supports dimensions 1 through {_LOCAL_EXTENT}."
            )
        if singular_tolerance <= 0.0 or maximum_condition <= 1.0:
            raise ValueError("Small linear solve tolerances are invalid.")
        if refinement_iterations < 0:
            raise ValueError("refinement_iterations must be non-negative.")
        self.dimension = dimension_
        self.singular_tolerance = float(singular_tolerance)
        self.maximum_condition = float(maximum_condition)
        self.refinement_iterations = int(refinement_iterations)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "small-linear-solve-plan",
                "dimension": dimension_,
                "singular_tolerance": singular_tolerance,
                "maximum_condition": maximum_condition,
                "refinement_iterations": refinement_iterations,
            }
        )


class SmallLinearSolveResult(StrictModule):
    value: Array
    determinant: Array
    rank: Array
    condition_estimate: Array
    residual_norm: Array
    refinement_iterations: Array
    successful: Array
    status: Array


def _local_fold(
    value: Array,
    combine: Callable[[Array, Array], Array],
    reduce: Callable[..., Array],
    /,
) -> Array:
    """Fold the trailing axis left to right when its static extent is local.

    Matrix axes are bounded by the plan dimension, so their folds unroll into
    elementwise algebra that XLA fuses with the surrounding solve and its
    derivatives. Only caller-sized right-hand-side column axes wider than the
    local bound use the generic reduction.
    """
    extent = value.shape[-1]
    if not 0 < extent <= _LOCAL_EXTENT:
        return reduce(value, axis=-1)
    return functools.reduce(combine, [value[..., index] for index in range(extent)])


def _local_sum(value: Array, /) -> Array:
    return _local_fold(value, operator.add, jnp.sum)


def _local_all(value: Array, /) -> Array:
    return _local_fold(value, jnp.logical_and, jnp.all)


def _local_max(value: Array, /) -> Array:
    return _local_fold(value, jnp.maximum, jnp.max)


def _local_min(value: Array, /) -> Array:
    return _local_fold(value, jnp.minimum, jnp.min)


def _local_product(left: Array, right: Array, /) -> Array:
    """Multiply batched bounded matrices by an unrolled sum over the inner index."""
    return functools.reduce(
        operator.add,
        [
            left[..., :, inner, None] * right[..., None, inner, :]
            for inner in range(left.shape[-1])
        ],
    )


def _safe_abs_small(value: Array, /) -> Array:
    """Value-identical magnitude with finite zero-derivative for complex zeros."""
    zero = jnp.asarray(0.0, dtype=value.dtype)
    one = jnp.asarray(1.0, dtype=value.dtype)
    real_zero = jnp.asarray(0.0, dtype=value.real.dtype)
    nonzero = value != zero
    return jnp.where(nonzero, jnp.abs(jnp.where(nonzero, value, one)), real_zero)


def _safe_pivot_divisor(pivot: Array, tolerance: Array, /) -> Array:
    """Clamp finite sub-tolerance pivots to 1 while propagating nonfinite pivots."""
    one = jnp.asarray(1.0, dtype=pivot.dtype)
    small_finite = jnp.isfinite(pivot) & (_safe_abs_small(pivot) <= tolerance)
    return jnp.where(small_finite, one, pivot)


def _matrix_scale(matrix: Array, /) -> Array:
    """Return the safe max-entry scale with its original differentiation path."""
    scale = _local_max(_local_max(_safe_abs_small(matrix)))
    real_zero = jnp.asarray(0.0, dtype=matrix.real.dtype)
    real_one = jnp.asarray(1.0, dtype=matrix.real.dtype)
    return jnp.where(scale > real_zero, scale, real_one).astype(matrix.dtype)


def _lu_factor_small(
    matrix: Array,
    /,
    *,
    tolerance: ArrayLike = 0.0,
) -> tuple[Array, Array, Array, Array]:
    """Factor small (1..8) square batches with unrolled partial pivoting.

    Returns ``(factors, permutation, determinant, minimum_pivot)`` where
    ``permutation`` has shape ``(*batch, m)`` of ``int32`` row indices such that
    ``matrix[..., permutation, :] == L @ U``.
    """
    dimension = matrix.shape[-1]
    if matrix.ndim < 2 or matrix.shape[-2] != dimension:
        raise ValueError("Small LU factorization requires square matrices.")
    if not 1 <= dimension <= _LOCAL_EXTENT:
        raise ValueError(
            f"Small LU factorization supports dimensions 1 through {_LOCAL_EXTENT}."
        )
    factors = matrix
    batch_shape = matrix.shape[:-2]
    dtype = matrix.dtype
    real_dtype = matrix.real.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    real_one = jnp.asarray(1.0, dtype=real_dtype)
    tol = jnp.asarray(tolerance, dtype=real_dtype)

    row_grid = jnp.broadcast_to(
        jnp.arange(dimension, dtype=jnp.int32),
        batch_shape + (dimension,),
    )
    permutation = row_grid
    parity = jnp.ones(batch_shape, dtype=real_dtype)

    for column in range(dimension - 1):
        # First maximal magnitude wins and a NaN candidate is maximal, as in argmax.
        column_magnitudes = _safe_abs_small(factors[..., column:, column])
        pivot = jnp.argmax(column_magnitudes, axis=-1).astype(jnp.int32) + jnp.asarray(
            column, dtype=jnp.int32
        )

        row_col = factors[..., column, :]
        row_piv = row_col
        perm_col = permutation[..., column]
        perm_piv = perm_col
        for row in range(column + 1, dimension):
            hit = pivot == jnp.asarray(row, dtype=jnp.int32)
            row_piv = jnp.where(hit[..., None], factors[..., row, :], row_piv)
            perm_piv = jnp.where(hit, permutation[..., row], perm_piv)

        is_col = row_grid == jnp.asarray(column, dtype=jnp.int32)
        is_piv = row_grid == pivot[..., None]
        factors = jnp.where(
            is_col[..., None],
            row_piv[..., None, :],
            jnp.where(is_piv[..., None], row_col[..., None, :], factors),
        )
        permutation = jnp.where(
            is_col,
            perm_piv[..., None],
            jnp.where(is_piv, perm_col[..., None], permutation),
        )
        parity = parity * jnp.where(
            pivot == jnp.asarray(column, dtype=jnp.int32), real_one, -real_one
        )

        pivot_value = factors[..., column, column]
        safe_pivot = _safe_pivot_divisor(pivot_value, tol)
        multipliers = factors[..., :, column] / safe_pivot[..., None]
        active_rows = row_grid > jnp.asarray(column, dtype=jnp.int32)
        multipliers = jnp.where(active_rows, multipliers, zero)
        update = multipliers[..., :, None] * factors[..., None, column, :]
        active_trailing = active_rows[..., :, None] & active_rows[..., None, :]
        factors = factors - jnp.where(active_trailing, update, zero)
        multiplier_entries = active_rows[..., :, None] & is_col[..., None, :]
        factors = jnp.where(multiplier_entries, multipliers[..., :, None], factors)

    diagonal = [factors[..., index, index] for index in range(dimension)]
    determinant = parity.astype(dtype) * functools.reduce(operator.mul, diagonal)
    minimum_pivot = _local_min(
        jnp.stack([_safe_abs_small(entry) for entry in diagonal], axis=-1)
    )
    return factors, permutation, determinant, minimum_pivot


def _lu_solve_small(
    factors: Array,
    permutation: Array,
    right: Array,
    /,
    *,
    tolerance: ArrayLike = 0.0,
) -> Array:
    """Solve ``A X = R`` from unrolled small LU factors (``P A = L U``)."""
    dimension = factors.shape[-1]
    tol = jnp.asarray(tolerance, dtype=factors.real.dtype)
    # Apply P without XLA gather ops so unrolled small solves fuse cleanly.
    permuted_rows: list[Array] = []
    for row in range(dimension):
        source_index = permutation[..., row]
        selected = right[..., 0, :]
        for src in range(1, dimension):
            selected = jnp.where(
                (source_index == jnp.asarray(src, dtype=jnp.int32))[..., None],
                right[..., src, :],
                selected,
            )
        permuted_rows.append(selected)
    lower_solution: list[Array] = [permuted_rows[0]]
    for row in range(1, dimension):
        contribution = functools.reduce(
            operator.add,
            [
                factors[..., row, column, None] * lower_solution[column]
                for column in range(row)
            ],
        )
        lower_solution.append(permuted_rows[row] - contribution)

    zero = jnp.zeros_like(permuted_rows[0])
    solution: list[Array] = [zero] * dimension
    for row in range(dimension - 1, -1, -1):
        rhs_row = lower_solution[row]
        if row < dimension - 1:
            contribution = functools.reduce(
                operator.add,
                [
                    factors[..., row, column, None] * solution[column]
                    for column in range(row + 1, dimension)
                ],
            )
            rhs_row = rhs_row - contribution
        safe_pivot = _safe_pivot_divisor(factors[..., row, row], tol)
        solution[row] = rhs_row / safe_pivot[..., None]
    return jnp.stack(solution, axis=-2)


def _lu_solve_transpose_small(
    factors: Array,
    permutation: Array,
    right: Array,
    /,
    *,
    conjugate: bool = True,
    tolerance: ArrayLike = 0.0,
) -> Array:
    """Solve ``A^H Y = G`` (or ``A^T Y = G`` when ``conjugate=False``) from LU factors.

    Since ``P A = L U`` and ``P`` is real orthogonal, ``A^H = U^H L^H P``.
    """
    dimension = factors.shape[-1]
    batch_shape = factors.shape[:-2]
    tol = jnp.asarray(tolerance, dtype=factors.real.dtype)
    effective = jnp.conj(factors) if conjugate else factors

    # Forward solve: U^H w = g (or U^T w = g).
    intermediate: list[Array] = []
    for row in range(dimension):
        rhs_row = right[..., row, :]
        if row > 0:
            contribution = functools.reduce(
                operator.add,
                [
                    effective[..., column, row, None] * intermediate[column]
                    for column in range(row)
                ],
            )
            rhs_row = rhs_row - contribution
        safe_pivot = _safe_pivot_divisor(effective[..., row, row], tol)
        intermediate.append(rhs_row / safe_pivot[..., None])

    # Backward solve: L^H z = w (or L^T z = w), unit upper triangular.
    zero = jnp.zeros_like(right[..., 0, :])
    permuted_solution: list[Array] = [zero] * dimension
    for row in range(dimension - 1, -1, -1):
        rhs_row = intermediate[row]
        if row < dimension - 1:
            contribution = functools.reduce(
                operator.add,
                [
                    effective[..., column, row, None] * permuted_solution[column]
                    for column in range(row + 1, dimension)
                ],
            )
            rhs_row = rhs_row - contribution
        permuted_solution[row] = rhs_row

    stacked = jnp.stack(permuted_solution, axis=-2)
    # Apply P^T without scatter atomics: y[..., permutation[..., i], :] = stacked[..., i, :].
    row_grid = jnp.broadcast_to(
        jnp.arange(dimension, dtype=jnp.int32),
        batch_shape + (dimension,),
    )[..., None]
    result = jnp.zeros_like(stacked)
    for row in range(dimension):
        mask = row_grid == permutation[..., row : row + 1, None]
        result = jnp.where(mask, stacked[..., row : row + 1, :], result)
    return result


def _factor_small_lu_batch(
    matrix: Array,
    tolerance: ArrayLike = 1.0e-14,
    /,
) -> tuple[Array, Array, Array]:
    """Factor a batch of small (1..8) square matrices for direct or tridiagonal solves.

    Returns ``(factors, permutation, minimum_pivot)`` with AD-safe pivot clamping.
    """
    factors, permutation, _, minimum_pivot = _lu_factor_small(
        matrix,
        tolerance=tolerance,
    )
    return factors, permutation, minimum_pivot


def _solve_small_lu_batch(
    factors: Array,
    permutation: Array,
    rhs: Array,
    /,
    *,
    adjoint: bool = False,
    tolerance: ArrayLike = 0.0,
) -> Array:
    """Solve ``A x = b`` or ``A^H y = g`` for batched 1..8 LU factors.

    Accepts vector RHS ``(*batch, m)`` or multi-RHS ``(*batch, m, k)``.
    """
    batch_shape = factors.shape[:-2]
    dimension = factors.shape[-1]
    if factors.ndim < 2 or factors.shape[-2] != dimension:
        raise ValueError("Small LU factors must end in equal square axes.")
    if not 1 <= dimension <= _LOCAL_EXTENT:
        raise ValueError(f"Small LU solve supports dimensions 1 through {_LOCAL_EXTENT}.")
    if permutation.shape != batch_shape + (dimension,):
        raise ValueError("Small LU permutation shape is incompatible with factors.")
    vector_rhs = rhs.shape == batch_shape + (dimension,)
    if vector_rhs:
        right = rhs[..., None]
    elif rhs.ndim == len(batch_shape) + 2 and rhs.shape[:-1] == batch_shape + (
        dimension,
    ):
        right = rhs
    else:
        raise ValueError("Small LU right-hand side shape is incompatible with factors.")
    result_dtype = np.result_type(factors.dtype, right.dtype)
    factors_ = factors.astype(result_dtype)
    right_ = right.astype(result_dtype)
    solution = (
        _lu_solve_transpose_small(
            factors_,
            permutation,
            right_,
            conjugate=True,
            tolerance=tolerance,
        )
        if adjoint
        else _lu_solve_small(
            factors_,
            permutation,
            right_,
            tolerance=tolerance,
        )
    )
    return solution[..., 0] if vector_rhs else solution


def _cross(left: Array, right: Array, /) -> Array:
    """Batched 3-vector cross product with the ``jnp.cross`` term order."""
    l0, l1, l2 = (left[..., index] for index in range(3))
    r0, r1, r2 = (right[..., index] for index in range(3))
    return jnp.stack((l1 * r2 - l2 * r1, l2 * r0 - l0 * r2, l0 * r1 - l1 * r0), axis=-1)


def _cofactor_rows(matrix: Array, /) -> tuple[Array, Array, Array]:
    first = matrix[..., 0, :]
    second = matrix[..., 1, :]
    third = matrix[..., 2, :]
    return (
        _cross(second, third),
        _cross(third, first),
        _cross(first, second),
    )


def _determinant_three(matrix: Array, cofactor: Array, /) -> Array:
    return _local_sum(matrix[..., 0, :] * cofactor)


def _determinant_two(matrix: Array, /) -> Array:
    return matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] * matrix[..., 1, 0]


def _inverse(matrix: Array, dimension: int, /) -> tuple[Array, Array]:
    zero = jnp.asarray(0.0, dtype=matrix.dtype)
    one = jnp.asarray(1.0, dtype=matrix.dtype)
    if dimension == 1:
        determinant = matrix[..., 0, 0]
        inverse = (one / jnp.where(determinant != zero, determinant, one))[
            ..., None, None
        ]
        return inverse, determinant
    if dimension == 2:
        a = matrix[..., 0, 0]
        b = matrix[..., 0, 1]
        c = matrix[..., 1, 0]
        d = matrix[..., 1, 1]
        determinant = _determinant_two(matrix)
        adjugate = jnp.stack((d, -b, -c, a), axis=-1).reshape(matrix.shape)
        return adjugate / jnp.where(determinant != zero, determinant, one)[
            ..., None, None
        ], determinant
    cofactor_rows = _cofactor_rows(matrix)
    determinant = _determinant_three(matrix, cofactor_rows[0])
    # Stacking cofactor rows as columns forms the adjugate without a transpose.
    inverse = (
        jnp.stack(cofactor_rows, axis=-1)
        / jnp.where(determinant != zero, determinant, one)[..., None, None]
    )
    return inverse, determinant


def determinant_small_linear(
    plan: SmallLinearSolvePlan,
    matrix: ArrayLike,
    /,
) -> Array:
    """Evaluate a scaled batched determinant for one-to-eight dimensional matrices."""
    if not isinstance(plan, SmallLinearSolvePlan):
        raise TypeError("plan must be a SmallLinearSolvePlan.")
    value = jnp.asarray(matrix)
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        value = value.astype(jnp.float64)
    dimension = plan.dimension
    if value.shape[-2:] != (dimension, dimension):
        raise ValueError("Small matrix shape does not match the plan dimension.")
    safe_scale = _matrix_scale(value)
    scaled = value / safe_scale[..., None, None]
    if dimension == 1:
        determinant = scaled[..., 0, 0]
    elif dimension == 2:
        determinant = _determinant_two(scaled)
    elif dimension == 3:
        determinant = _determinant_three(scaled, _cofactor_rows(scaled)[0])
    else:
        _, _, determinant, _ = _lu_factor_small(scaled)
    return determinant * safe_scale**dimension


def solve_small_linear(
    plan: SmallLinearSolvePlan,
    matrix: ArrayLike,
    right_hand_side: ArrayLike,
    /,
) -> SmallLinearSolveResult:
    matrix_ = jnp.asarray(matrix)
    if not jnp.issubdtype(matrix_.dtype, jnp.inexact):
        matrix_ = matrix_.astype(jnp.float64)
    right = jnp.asarray(right_hand_side)
    dtype = np.result_type(matrix_.dtype, right.dtype)
    matrix_, right = matrix_.astype(dtype), right.astype(dtype)
    dimension = plan.dimension
    if matrix_.shape[-2:] != (dimension, dimension):
        raise ValueError("Small matrix shape does not match the plan dimension.")
    vector_rhs = right.shape == matrix_.shape[:-1]
    if vector_rhs:
        right = right[..., :, None]
    if right.shape[:-2] != matrix_.shape[:-2] or right.shape[-2] != dimension:
        raise ValueError("Small linear right-hand side shape is incompatible.")
    field_scale = _matrix_scale(matrix_)
    scaled_matrix = matrix_ / field_scale[..., None, None]
    use_lu = dimension >= 4
    factors: Array | None = None
    permutation: Array | None = None
    minimum_pivot: Array | None = None
    if use_lu:
        factors, permutation, scaled_determinant, minimum_pivot = _lu_factor_small(
            scaled_matrix
        )
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=matrix_.dtype),
            matrix_.shape,
        )
        scaled_inverse = _lu_solve_small(factors, permutation, identity)
        inverse = scaled_inverse / field_scale[..., None, None]
        value = _lu_solve_small(
            factors,
            permutation,
            right / field_scale[..., None, None],
        )
    else:
        scaled_inverse, scaled_determinant = _inverse(scaled_matrix, dimension)
        inverse = scaled_inverse / field_scale[..., None, None]
        value = _local_product(inverse, right)
    determinant = scaled_determinant * field_scale**dimension
    dtype_tolerance = float(dimension) * jnp.finfo(matrix_.real.dtype).eps
    singular_tolerance = jnp.maximum(
        jnp.asarray(plan.singular_tolerance, dtype=matrix_.real.dtype),
        jnp.asarray(dtype_tolerance, dtype=matrix_.real.dtype),
    )
    if minimum_pivot is not None:
        nonsingular = minimum_pivot > singular_tolerance
    else:
        nonsingular = _safe_abs_small(scaled_determinant) > singular_tolerance
    refinement_count = jnp.zeros(determinant.shape, dtype=jnp.int32)
    for _ in range(plan.refinement_iterations):
        residual = right - _local_product(matrix_, value)
        if factors is not None and permutation is not None:
            correction = _lu_solve_small(
                factors,
                permutation,
                residual / field_scale[..., None, None],
            )
        else:
            correction = _local_product(inverse, residual)
        candidate = value + correction
        candidate_residual = right - _local_product(matrix_, candidate)
        residual_size = _local_sum(_local_sum(jnp.real(residual * jnp.conj(residual))))
        candidate_size = _local_sum(
            _local_sum(jnp.real(candidate_residual * jnp.conj(candidate_residual)))
        )
        apply = (
            nonsingular
            & _local_all(_local_all(jnp.isfinite(correction)))
            & (candidate_size < residual_size)
        )
        value = jnp.where(apply[..., None, None], candidate, value)
        refinement_count = refinement_count + apply.astype(jnp.int32)
    residual = right - _local_product(matrix_, value)
    residual_sq = _local_sum(_local_sum(jnp.real(residual * jnp.conj(residual))))
    residual_norm = _safe_sqrt(residual_sq)
    matrix_norm = _local_max(_local_sum(_safe_abs_small(matrix_)))
    inverse_norm = _local_max(_local_sum(_safe_abs_small(inverse)))
    condition = matrix_norm * inverse_norm
    finite = (
        _local_all(_local_all(jnp.isfinite(matrix_)))
        & _local_all(_local_all(jnp.isfinite(right)))
        & _local_all(_local_all(jnp.isfinite(value)))
    )
    successful = nonsingular & finite & (condition <= plan.maximum_condition)
    rank = jnp.where(
        successful,
        jnp.asarray(dimension, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    status = jnp.where(
        successful,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.where(
            nonsingular,
            jnp.asarray(2, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        ),
    )
    value = jnp.where(
        successful[..., None, None],
        value,
        jnp.asarray(0.0, dtype=value.dtype),
    )
    if vector_rhs:
        value = value[..., 0]
    return SmallLinearSolveResult(
        value,
        determinant,
        rank,
        condition,
        residual_norm,
        refinement_count,
        successful,
        status,
    )


def inverse_small_linear(
    plan: SmallLinearSolvePlan,
    matrix: ArrayLike,
    /,
) -> SmallLinearSolveResult:
    """Materialize a batched 1x1 through 8x8 inverse with solve evidence."""
    value = jnp.asarray(matrix)
    dimension = plan.dimension
    if value.shape[-2:] != (dimension, dimension):
        raise ValueError("Small matrix shape does not match the plan dimension.")
    identity = jnp.broadcast_to(jnp.eye(dimension, dtype=value.dtype), value.shape)
    return solve_small_linear(plan, value, identity)


__all__ = [
    "SmallLinearSolvePlan",
    "SmallLinearSolveResult",
    "determinant_small_linear",
    "inverse_small_linear",
    "solve_small_linear",
]
