#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..ein import contract
from ..typing import parse
from ._norm import _safe_sqrt
from ._small_batched import (
    _factor_small_lu_batch,
    _LOCAL_EXTENT,
    _safe_abs_small,
    _solve_small_lu_batch,
)


TridiagonalLineMethod: TypeAlias = Literal["cyclic-reduction", "thomas"]


def _promoted_inexact_dtype(*dtypes: jnp.dtype) -> jnp.dtype:
    """Return canonical promoted inexact dtype without triggering strict-JAX errors."""
    dtype = jax.dtypes.canonicalize_dtype(np.result_type(*dtypes))
    if not jnp.issubdtype(dtype, jnp.inexact):
        return jax.dtypes.canonicalize_dtype(jnp.dtype(jnp.float64))
    return dtype


def _validate_pivot_tolerance(
    pivot_tolerance: float | ArrayLike, real_dtype: jnp.dtype, /
) -> Array:
    if isinstance(pivot_tolerance, bool):
        raise TypeError("pivot_tolerance must be real numeric.")
    tolerance_value = jnp.asarray(pivot_tolerance)
    if not jnp.issubdtype(tolerance_value.dtype, jnp.number) or jnp.issubdtype(
        tolerance_value.dtype,
        jnp.complexfloating,
    ):
        raise TypeError("pivot_tolerance must be real numeric.")
    tolerance = tolerance_value.astype(real_dtype)
    if tolerance.shape != ():
        raise ValueError("pivot_tolerance must be scalar.")
    invalid_tolerance = ~jnp.isfinite(tolerance) | (
        tolerance < jnp.asarray(0.0, dtype=real_dtype)
    )
    if isinstance(invalid_tolerance, jax_core.Tracer):
        return eqx.error_if(
            tolerance,
            invalid_tolerance,
            "pivot_tolerance must be finite and non-negative.",
        )
    if bool(invalid_tolerance):
        raise ValueError("pivot_tolerance must be finite and non-negative.")
    return tolerance


def _interleave_even_odd(even: Array, odd: Array, length: int, /) -> Array:
    """Interleave ``even`` (indices 0, 2, ...) and ``odd`` (indices 1, 3, ...)."""
    trailing = even.shape[1:]
    if length % 2 == 0:
        return jnp.stack((even, odd), axis=1).reshape((length, *trailing))
    paired = jnp.stack((even[:-1], odd), axis=1).reshape((length - 1, *trailing))
    return jnp.concatenate((paired, even[-1:]), axis=0)


def _solve_scalar_thomas(
    a: Array,
    b: Array,
    c: Array,
    d: Array,
    tolerance: Array,
    /,
) -> tuple[Array, Array]:
    one = jnp.asarray(1.0, dtype=b.dtype)
    first_pivot = b[0]
    first_safe = jnp.where(
        jnp.isfinite(first_pivot) & (_safe_abs_small(first_pivot) <= tolerance),
        one,
        first_pivot,
    )
    first_c = c[0] / first_safe
    first_d = d[0] / first_safe

    def forward(
        carry: tuple[Array, Array, Array],
        row: tuple[Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array]]:
        previous_c, previous_d, minimum = carry
        a_row, b_row, c_row, d_row = row
        pivot = b_row - a_row * previous_c
        safe = jnp.where(
            jnp.isfinite(pivot) & (_safe_abs_small(pivot) <= tolerance),
            one,
            pivot,
        )
        modified_c = c_row / safe
        modified_d = (d_row - a_row * previous_d) / safe
        minimum = jnp.minimum(minimum, jnp.min(_safe_abs_small(pivot)))
        return (modified_c, modified_d, minimum), (modified_c, modified_d)

    initial_minimum = jnp.min(_safe_abs_small(first_pivot))
    (_, _, minimum_pivot), (tail_c, tail_d) = jax.lax.scan(
        forward,
        (first_c, first_d, initial_minimum),
        (a[1:], b[1:], c[1:], d[1:]),
    )
    modified_c = jnp.concatenate((first_c[None], tail_c), axis=0)
    modified_d = jnp.concatenate((first_d[None], tail_d), axis=0)

    def backward(next_value: Array, row: tuple[Array, Array]) -> tuple[Array, Array]:
        c_row, d_row = row
        value = d_row - c_row * next_value
        return value, value

    last = modified_d[-1]
    _, reversed_values = jax.lax.scan(
        backward,
        last,
        (modified_c[:-1][::-1], modified_d[:-1][::-1]),
    )
    return jnp.concatenate((reversed_values[::-1], last[None]), axis=0), minimum_pivot


def _solve_scalar_cyclic_reduction(
    a: Array,
    b: Array,
    c: Array,
    d: Array,
    tolerance: Array,
    /,
) -> tuple[Array, Array]:
    dtype = b.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    batch_shape = b.shape[1:]
    a_curr = a.at[0].set(zero)
    b_curr = b
    c_curr = c.at[-1].set(zero)
    d_curr = d
    minimum_pivot = jnp.asarray(jnp.inf, dtype=b.real.dtype)

    levels: list[tuple[Array, Array, Array, int]] = []
    while b_curr.shape[0] > 1:
        length = b_curr.shape[0]
        n_o = length // 2
        a_e, b_e, c_e, d_e = a_curr[0::2], b_curr[0::2], c_curr[0::2], d_curr[0::2]
        a_o, b_o, c_o, d_o = a_curr[1::2], b_curr[1::2], c_curr[1::2], d_curr[1::2]
        minimum_pivot = jnp.minimum(minimum_pivot, jnp.min(_safe_abs_small(b_e)))
        safe_be = jnp.where(
            jnp.isfinite(b_e) & (_safe_abs_small(b_e) <= tolerance),
            one,
            b_e,
        )
        w_l = a_e / safe_be
        w_r = c_e / safe_be
        z_e = d_e / safe_be
        levels.append((w_l, w_r, z_e, length))

        a_next = -a_o * w_l[:n_o]
        b_next = b_o - a_o * w_r[:n_o]
        d_next = d_o - a_o * z_e[:n_o]
        if length % 2 == 1:
            b_next = b_next - c_o * w_l[1:]
            c_next = -c_o * w_r[1:]
            d_next = d_next - c_o * z_e[1:]
        elif n_o > 1:
            b_next = b_next.at[:-1].add(-c_o[:-1] * w_l[1:])
            d_next = d_next.at[:-1].add(-c_o[:-1] * z_e[1:])
            c_next = jnp.concatenate(
                (-c_o[:-1] * w_r[1:], jnp.zeros((1, *batch_shape), dtype=dtype)),
                axis=0,
            )
        else:
            c_next = jnp.zeros((1, *batch_shape), dtype=dtype)
        a_curr, b_curr, c_curr, d_curr = a_next, b_next, c_next, d_next

    minimum_pivot = jnp.minimum(minimum_pivot, jnp.min(_safe_abs_small(b_curr)))
    safe_root = jnp.where(
        jnp.isfinite(b_curr) & (_safe_abs_small(b_curr) <= tolerance),
        one,
        b_curr,
    )
    x_curr = d_curr / safe_root

    zero_slice = jnp.zeros((1, *batch_shape), dtype=dtype)
    for w_l, w_r, z_e, length in reversed(levels):
        if length % 2 == 1:
            x_o_left = jnp.concatenate((zero_slice, x_curr), axis=0)
            x_o_right = jnp.concatenate((x_curr, zero_slice), axis=0)
        else:
            x_o_left = jnp.concatenate((zero_slice, x_curr[:-1]), axis=0)
            x_o_right = x_curr
        x_e = z_e - w_l * x_o_left - w_r * x_o_right
        x_curr = _interleave_even_odd(x_e, x_curr, length)

    return x_curr, minimum_pivot


class TridiagonalLineSolveResult(StrictModule):
    """Batched tridiagonal line solution with residual and pivot evidence."""

    value: Array
    residual_norm: Array
    minimum_pivot: Array
    finite: Array
    nonsingular: Array
    successful: Array


def solve_tridiagonal_lines(
    lower: ArrayLike,
    diagonal: ArrayLike,
    upper: ArrayLike,
    rhs: ArrayLike,
    axis: int = -1,
    /,
    *,
    method: TridiagonalLineMethod = "thomas",
    pivot_tolerance: float = 1.0e-14,
) -> TridiagonalLineSolveResult:
    """Solve independent tridiagonal systems along ``axis`` without host loops."""
    method_ = parse(method, TridiagonalLineMethod, "method")
    lower_raw = jnp.asarray(lower)
    diagonal_raw = jnp.asarray(diagonal)
    upper_raw = jnp.asarray(upper)
    rhs_raw = jnp.asarray(rhs)
    dtype = _promoted_inexact_dtype(
        lower_raw.dtype,
        diagonal_raw.dtype,
        upper_raw.dtype,
        rhs_raw.dtype,
    )
    lower_ = lower_raw.astype(dtype)
    diagonal_ = diagonal_raw.astype(dtype)
    upper_ = upper_raw.astype(dtype)
    rhs_ = rhs_raw.astype(dtype)
    if not (lower_.shape == diagonal_.shape == upper_.shape == rhs_.shape):
        raise ValueError("Tridiagonal line coefficients and RHS must share one shape.")
    if lower_.ndim == 0:
        raise ValueError("Tridiagonal line systems require at least one axis.")
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an exact integer.")
    axis_ = axis + lower_.ndim if axis < 0 else axis
    if not 0 <= axis_ < lower_.ndim:
        raise ValueError(
            f"axis {axis} is out of bounds for array of dimension {lower_.ndim}."
        )
    if lower_.shape[axis_] < 1:
        raise ValueError("Tridiagonal line length must be positive.")
    a = jnp.moveaxis(lower_, axis_, 0)
    b = jnp.moveaxis(diagonal_, axis_, 0)
    c = jnp.moveaxis(upper_, axis_, 0)
    d = jnp.moveaxis(rhs_, axis_, 0)
    tolerance = _validate_pivot_tolerance(pivot_tolerance, b.real.dtype)

    match method_:
        case "thomas":
            moved_value, minimum_pivot = _solve_scalar_thomas(a, b, c, d, tolerance)
        case "cyclic-reduction":
            moved_value, minimum_pivot = _solve_scalar_cyclic_reduction(
                a, b, c, d, tolerance
            )
        case _:
            assert_never(method_)

    value = jnp.moveaxis(moved_value, 0, axis_)
    rolled_lower = jnp.roll(value, 1, axis=axis_)
    rolled_upper = jnp.roll(value, -1, axis=axis_)
    zero = jnp.asarray(0.0, dtype=value.dtype)
    lower_term = lower_ * rolled_lower
    upper_term = upper_ * rolled_upper
    lower_location: list[slice | int] = [slice(None)] * value.ndim
    upper_location: list[slice | int] = [slice(None)] * value.ndim
    lower_location[axis_] = 0
    upper_location[axis_] = value.shape[axis_] - 1
    lower_term = lower_term.at[tuple(lower_location)].set(zero)
    upper_term = upper_term.at[tuple(upper_location)].set(zero)
    residual = lower_term + diagonal_ * value + upper_term - rhs_
    residual_norm = _safe_sqrt(jnp.real(jnp.vdot(residual, residual)))
    finite = (
        jnp.all(jnp.isfinite(value))
        & jnp.isfinite(residual_norm)
        & jnp.isfinite(minimum_pivot)
    )
    nonsingular = minimum_pivot > tolerance
    return TridiagonalLineSolveResult(
        value=value,
        residual_norm=residual_norm,
        minimum_pivot=minimum_pivot,
        finite=finite,
        nonsingular=nonsingular,
        successful=finite & nonsingular,
    )


def _block_lu_factor(
    blocks: Array,
    tolerance: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Factor batched square blocks using unrolled LU (m <= 8) or LAPACK LU."""
    block_size = blocks.shape[-1]
    if block_size <= _LOCAL_EXTENT:
        return _factor_small_lu_batch(blocks, tolerance)
    factors, pivots = jsp.linalg.lu_factor(blocks)
    diagonal = jnp.diagonal(factors, axis1=-2, axis2=-1)
    minimum_pivot = jnp.min(_safe_abs_small(diagonal), axis=-1)
    return factors, pivots, minimum_pivot


def _block_lu_solve(
    factors: Array,
    permutation: Array,
    rhs: Array,
    /,
    *,
    adjoint: bool,
    tolerance: Array,
) -> Array:
    """Solve batched ``A X = R`` or ``A^H Y = G`` for vector or matrix RHS."""
    block_size = factors.shape[-1]
    if block_size <= _LOCAL_EXTENT:
        return _solve_small_lu_batch(
            factors,
            permutation,
            rhs,
            adjoint=adjoint,
            tolerance=tolerance,
        )
    trans = 2 if adjoint else 0
    vector_rhs = rhs.ndim == factors.ndim - 1
    result_dtype = _promoted_inexact_dtype(factors.dtype, rhs.dtype)
    factors_ = factors.astype(result_dtype)
    diag_indices = jnp.arange(block_size, dtype=jnp.int32)
    diag = factors_[..., diag_indices, diag_indices]
    one = jnp.asarray(1.0, dtype=result_dtype)
    tol = jnp.asarray(tolerance, dtype=factors_.real.dtype)
    small_finite = jnp.isfinite(diag) & (_safe_abs_small(diag) <= tol)
    factors_ = factors_.at[..., diag_indices, diag_indices].set(
        jnp.where(small_finite, one, diag)
    )
    right = (rhs[..., None] if vector_rhs else rhs).astype(result_dtype)
    solution = jsp.linalg.lu_solve((factors_, permutation), right, trans=trans)
    return solution[..., 0] if vector_rhs else solution


@final
class _BlockCRLevel(StrictModule, NonTrainableState):
    """Per-level LDU cyclic-reduction factors supporting primal and adjoint solves."""

    de_factors: Array
    de_permutation: Array
    l_even: Array
    u_even: Array
    l_odd: Array
    u_odd: Array
    length: int = eqx.field(static=True)


@final
class BlockTridiagonalFactor(StrictModule, NonTrainableState):
    """Factored block-tridiagonal lines supporting exact primal and adjoint solves."""

    cr_levels: tuple[_BlockCRLevel, ...]
    root_factors: Array | None
    root_permutation: Array | None
    thomas_factors: Array | None
    thomas_permutation: Array | None
    thomas_lower: Array | None
    thomas_gain: Array | None
    pivot_tolerance: Array
    minimum_pivot: Array
    finite: Array
    nonsingular: Array
    successful: Array
    line_length: int = eqx.field(static=True)
    block_size: int = eqx.field(static=True)
    axis: int = eqx.field(static=True)
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    method: TridiagonalLineMethod = eqx.field(static=True)


@final
class BlockTridiagonalLineSolveResult(StrictModule):
    """Batched block-tridiagonal line solution with residual and pivot evidence."""

    value: Array
    residual_norm: Array
    minimum_pivot: Array
    finite: Array
    nonsingular: Array
    successful: Array


def _normalize_block_tridiagonal_inputs(
    lower: ArrayLike,
    diagonal: ArrayLike,
    upper: ArrayLike,
    axis: int,
    /,
) -> tuple[Array, Array, Array, int, tuple[int, ...]]:
    lower_raw = jnp.asarray(lower)
    diagonal_raw = jnp.asarray(diagonal)
    upper_raw = jnp.asarray(upper)
    if not (lower_raw.shape == diagonal_raw.shape == upper_raw.shape):
        raise ValueError(
            "Block-tridiagonal lower, diagonal, and upper blocks must share one shape."
        )
    if lower_raw.ndim < 3:
        raise ValueError(
            "Block-tridiagonal inputs require at least 3 axes (..., L, m, m)."
        )
    if lower_raw.shape[-2] != lower_raw.shape[-1] or lower_raw.shape[-1] < 1:
        raise ValueError(
            "Block-tridiagonal trailing axes must be nonempty square blocks."
        )
    ndim = lower_raw.ndim
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("axis must be an exact integer.")
    axis_ = axis + ndim if axis < 0 else axis
    if not 0 <= axis_ < ndim - 2:
        raise ValueError(
            "Block-tridiagonal line axis must lie outside the trailing (m, m) block axes."
        )
    if lower_raw.shape[axis_] < 1:
        raise ValueError("Block-tridiagonal line length must be positive.")
    dtype = _promoted_inexact_dtype(lower_raw.dtype, diagonal_raw.dtype, upper_raw.dtype)
    lower_ = jnp.moveaxis(lower_raw.astype(dtype), axis_, 0)
    diagonal_ = jnp.moveaxis(diagonal_raw.astype(dtype), axis_, 0)
    upper_ = jnp.moveaxis(upper_raw.astype(dtype), axis_, 0)
    zero = jnp.asarray(0.0, dtype=dtype)
    lower_ = lower_.at[0].set(zero)
    upper_ = upper_.at[-1].set(zero)
    batch_shape = lower_raw.shape[:axis_] + lower_raw.shape[axis_ + 1 : ndim - 2]
    return lower_, diagonal_, upper_, axis_, batch_shape


def _factor_block_cr(
    lower: Array,
    diagonal: Array,
    upper: Array,
    tolerance: Array,
    axis: int,
    batch_shape: tuple[int, ...],
    /,
) -> BlockTridiagonalFactor:
    dtype = diagonal.dtype
    line_length = diagonal.shape[0]
    block_size = diagonal.shape[-1]
    l_curr, d_curr, u_curr = lower, diagonal, upper
    minimum_pivot = jnp.asarray(jnp.inf, dtype=diagonal.real.dtype)
    finite = (
        jnp.all(jnp.isfinite(lower))
        & jnp.all(jnp.isfinite(diagonal))
        & jnp.all(jnp.isfinite(upper))
    )
    levels: list[_BlockCRLevel] = []

    while d_curr.shape[0] > 1:
        length = d_curr.shape[0]
        n_o = length // 2
        l_e, d_e, u_e = l_curr[0::2], d_curr[0::2], u_curr[0::2]
        l_o, d_o, u_o = l_curr[1::2], d_curr[1::2], u_curr[1::2]
        de_factors, de_perm, de_min = _block_lu_factor(d_e, tolerance)
        minimum_pivot = jnp.minimum(minimum_pivot, jnp.min(de_min))
        finite = finite & jnp.all(jnp.isfinite(de_factors))
        levels.append(
            _BlockCRLevel(
                de_factors=de_factors,
                de_permutation=de_perm,
                l_even=l_e,
                u_even=u_e,
                l_odd=l_o,
                u_odd=u_o,
                length=length,
            )
        )
        lu_packed = jnp.concatenate((l_e, u_e), axis=-1)
        solved_packed = _block_lu_solve(
            de_factors,
            de_perm,
            lu_packed,
            adjoint=False,
            tolerance=tolerance,
        )
        w_l = solved_packed[..., :block_size]
        w_r = solved_packed[..., block_size:]

        l_next = -contract("...ij,...jk->...ik", l_o, w_l[:n_o])
        d_next = d_o - contract("...ij,...jk->...ik", l_o, w_r[:n_o])
        if length % 2 == 1:
            d_next = d_next - contract("...ij,...jk->...ik", u_o, w_l[1:])
            u_next = -contract("...ij,...jk->...ik", u_o, w_r[1:])
        elif n_o > 1:
            d_next = d_next.at[:-1].add(
                -contract("...ij,...jk->...ik", u_o[:-1], w_l[1:])
            )
            u_head = -contract("...ij,...jk->...ik", u_o[:-1], w_r[1:])
            u_next = jnp.concatenate(
                (
                    u_head,
                    jnp.zeros(
                        (1, *batch_shape, block_size, block_size),
                        dtype=dtype,
                    ),
                ),
                axis=0,
            )
        else:
            u_next = jnp.zeros((1, *batch_shape, block_size, block_size), dtype=dtype)
        l_curr, d_curr, u_curr = l_next, d_next, u_next

    root_factors, root_perm, root_min = _block_lu_factor(d_curr, tolerance)
    minimum_pivot = jnp.minimum(minimum_pivot, jnp.min(root_min))
    finite = finite & jnp.all(jnp.isfinite(root_factors)) & jnp.isfinite(minimum_pivot)
    nonsingular = minimum_pivot > tolerance
    return BlockTridiagonalFactor(
        cr_levels=tuple(levels),
        root_factors=root_factors,
        root_permutation=root_perm,
        thomas_factors=None,
        thomas_permutation=None,
        thomas_lower=None,
        thomas_gain=None,
        pivot_tolerance=tolerance,
        minimum_pivot=minimum_pivot,
        finite=finite,
        nonsingular=nonsingular,
        successful=finite & nonsingular,
        line_length=line_length,
        block_size=block_size,
        axis=axis,
        batch_shape=batch_shape,
        method="cyclic-reduction",
    )


def _factor_block_thomas(
    lower: Array,
    diagonal: Array,
    upper: Array,
    tolerance: Array,
    axis: int,
    batch_shape: tuple[int, ...],
    /,
) -> BlockTridiagonalFactor:
    line_length = diagonal.shape[0]
    block_size = diagonal.shape[-1]
    first_factors, first_perm, first_min = _block_lu_factor(diagonal[0], tolerance)
    first_gain = _block_lu_solve(
        first_factors,
        first_perm,
        upper[0],
        adjoint=False,
        tolerance=tolerance,
    )
    initial_min = jnp.min(first_min)
    initial_finite = (
        jnp.all(jnp.isfinite(lower))
        & jnp.all(jnp.isfinite(diagonal))
        & jnp.all(jnp.isfinite(upper))
        & jnp.all(jnp.isfinite(first_factors))
    )

    def forward(
        carry: tuple[Array, Array, Array],
        row: tuple[Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array]]:
        prev_gain, min_piv, is_finite = carry
        l_row, d_row, u_row = row
        pivot_block = d_row - contract("...ij,...jk->...ik", l_row, prev_gain)
        factors, perm, row_min = _block_lu_factor(pivot_block, tolerance)
        gain = _block_lu_solve(
            factors,
            perm,
            u_row,
            adjoint=False,
            tolerance=tolerance,
        )
        next_min = jnp.minimum(min_piv, jnp.min(row_min))
        next_finite = is_finite & jnp.all(jnp.isfinite(factors))
        return (gain, next_min, next_finite), (factors, perm, gain)

    (_, minimum_pivot, finite), (tail_factors, tail_perm, tail_gain) = jax.lax.scan(
        forward,
        (first_gain, initial_min, initial_finite),
        (lower[1:], diagonal[1:], upper[1:]),
    )
    all_factors = jnp.concatenate((first_factors[None], tail_factors), axis=0)
    all_perm = jnp.concatenate((first_perm[None], tail_perm), axis=0)
    all_gain = jnp.concatenate((first_gain[None], tail_gain), axis=0)
    finite = finite & jnp.isfinite(minimum_pivot)
    nonsingular = minimum_pivot > tolerance
    return BlockTridiagonalFactor(
        cr_levels=(),
        root_factors=None,
        root_permutation=None,
        thomas_factors=all_factors,
        thomas_permutation=all_perm,
        thomas_lower=lower,
        thomas_gain=all_gain,
        pivot_tolerance=tolerance,
        minimum_pivot=minimum_pivot,
        finite=finite,
        nonsingular=nonsingular,
        successful=finite & nonsingular,
        line_length=line_length,
        block_size=block_size,
        axis=axis,
        batch_shape=batch_shape,
        method="thomas",
    )


def factor_block_tridiagonal(
    lower: ArrayLike,
    diagonal: ArrayLike,
    upper: ArrayLike,
    /,
    *,
    axis: int = -3,
    method: TridiagonalLineMethod = "cyclic-reduction",
    pivot_tolerance: float = 1.0e-14,
) -> BlockTridiagonalFactor:
    """Factor independent block-tridiagonal lines for primal and exact adjoint solves."""
    method_ = parse(method, TridiagonalLineMethod, "method")
    lower_, diagonal_, upper_, axis_, batch_shape = _normalize_block_tridiagonal_inputs(
        lower,
        diagonal,
        upper,
        axis,
    )
    tolerance = _validate_pivot_tolerance(pivot_tolerance, diagonal_.real.dtype)
    match method_:
        case "cyclic-reduction":
            return _factor_block_cr(
                lower_, diagonal_, upper_, tolerance, axis_, batch_shape
            )
        case "thomas":
            return _factor_block_thomas(
                lower_, diagonal_, upper_, tolerance, axis_, batch_shape
            )
        case _:
            assert_never(method_)


def _solve_block_cr_primal(factor: BlockTridiagonalFactor, rhs: Array, /) -> Array:
    tolerance = factor.pivot_tolerance
    dtype = rhs.dtype
    zero_slice = jnp.zeros((1, *factor.batch_shape, factor.block_size), dtype=dtype)
    even_rhs_stack: list[Array] = []
    b_curr = rhs

    for level in factor.cr_levels:
        n_o = level.length // 2
        b_e = b_curr[0::2]
        b_o = b_curr[1::2]
        even_rhs_stack.append(b_e)
        z_e = _block_lu_solve(
            level.de_factors,
            level.de_permutation,
            b_e,
            adjoint=False,
            tolerance=tolerance,
        )
        b_next = b_o - contract("...ij,...j->...i", level.l_odd.astype(dtype), z_e[:n_o])
        if level.length % 2 == 1:
            b_next = b_next - contract(
                "...ij,...j->...i", level.u_odd.astype(dtype), z_e[1:]
            )
        elif n_o > 1:
            b_next = b_next.at[:-1].add(
                -contract("...ij,...j->...i", level.u_odd[:-1].astype(dtype), z_e[1:])
            )
        b_curr = b_next

    if factor.root_factors is None or factor.root_permutation is None:
        raise RuntimeError("Invalid cyclic-reduction BlockTridiagonalFactor state.")
    x_curr = _block_lu_solve(
        factor.root_factors,
        factor.root_permutation,
        b_curr,
        adjoint=False,
        tolerance=tolerance,
    )

    for level, b_e in zip(
        reversed(factor.cr_levels), reversed(even_rhs_stack), strict=True
    ):
        if level.length % 2 == 1:
            x_o_left = jnp.concatenate((zero_slice, x_curr), axis=0)
            x_o_right = jnp.concatenate((x_curr, zero_slice), axis=0)
        else:
            x_o_left = jnp.concatenate((zero_slice, x_curr[:-1]), axis=0)
            x_o_right = x_curr
        rhs_e = (
            b_e
            - contract("...ij,...j->...i", level.l_even.astype(dtype), x_o_left)
            - contract("...ij,...j->...i", level.u_even.astype(dtype), x_o_right)
        )
        x_e = _block_lu_solve(
            level.de_factors,
            level.de_permutation,
            rhs_e,
            adjoint=False,
            tolerance=tolerance,
        )
        x_curr = _interleave_even_odd(x_e, x_curr, level.length)

    return x_curr


def _solve_block_cr_adjoint(factor: BlockTridiagonalFactor, rhs: Array, /) -> Array:
    tolerance = factor.pivot_tolerance
    dtype = rhs.dtype
    zero_slice = jnp.zeros((1, *factor.batch_shape, factor.block_size), dtype=dtype)
    even_rhs_stack: list[Array] = []
    g_curr = rhs

    # A = [[I, 0], [L_oe D_e^-1, I]] [[D_e, 0], [0, S]] [[I, D_e^-1 U_eo], [0, I]]
    # => A^H = [[I, 0], [U_eo^H D_e^-H, I]] [[D_e^H, 0], [0, S^H]] [[I, D_e^-H L_oe^H], [0, I]].
    for level in factor.cr_levels:
        n_o = level.length // 2
        g_e = g_curr[0::2]
        g_o = g_curr[1::2]
        even_rhs_stack.append(g_e)
        z_e = _block_lu_solve(
            level.de_factors,
            level.de_permutation,
            g_e,
            adjoint=True,
            tolerance=tolerance,
        )
        g_next = g_o - contract(
            "...ji,...j->...i",
            jnp.conj(level.u_even[:n_o]).astype(dtype),
            z_e[:n_o],
        )
        if level.length % 2 == 1:
            g_next = g_next - contract(
                "...ji,...j->...i",
                jnp.conj(level.l_even[1:]).astype(dtype),
                z_e[1:],
            )
        elif n_o > 1:
            g_next = g_next.at[:-1].add(
                -contract(
                    "...ji,...j->...i",
                    jnp.conj(level.l_even[1:]).astype(dtype),
                    z_e[1:],
                )
            )
        g_curr = g_next

    if factor.root_factors is None or factor.root_permutation is None:
        raise RuntimeError("Invalid cyclic-reduction BlockTridiagonalFactor state.")
    y_curr = _block_lu_solve(
        factor.root_factors,
        factor.root_permutation,
        g_curr,
        adjoint=True,
        tolerance=tolerance,
    )

    for level, g_e in zip(
        reversed(factor.cr_levels), reversed(even_rhs_stack), strict=True
    ):
        n_o = level.length // 2
        left_contrib = contract(
            "...ji,...j->...i", jnp.conj(level.l_odd).astype(dtype), y_curr
        )
        if level.length % 2 == 1:
            rhs_e = g_e - jnp.concatenate((left_contrib, zero_slice), axis=0)
            right_contrib = contract(
                "...ji,...j->...i", jnp.conj(level.u_odd).astype(dtype), y_curr
            )
            rhs_e = rhs_e - jnp.concatenate((zero_slice, right_contrib), axis=0)
        else:
            rhs_e = g_e - left_contrib
            if n_o > 1:
                right_contrib = contract(
                    "...ji,...j->...i",
                    jnp.conj(level.u_odd[:-1]).astype(dtype),
                    y_curr[:-1],
                )
                rhs_e = rhs_e.at[1:].add(-right_contrib)
        y_e = _block_lu_solve(
            level.de_factors,
            level.de_permutation,
            rhs_e,
            adjoint=True,
            tolerance=tolerance,
        )
        y_curr = _interleave_even_odd(y_e, y_curr, level.length)

    return y_curr


def _solve_block_thomas(
    factor: BlockTridiagonalFactor,
    rhs: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    if (
        factor.thomas_factors is None
        or factor.thomas_permutation is None
        or factor.thomas_lower is None
        or factor.thomas_gain is None
    ):
        raise RuntimeError("Invalid Thomas BlockTridiagonalFactor state.")
    factors = factor.thomas_factors
    perm = factor.thomas_permutation
    lower = factor.thomas_lower.astype(rhs.dtype)
    gain = factor.thomas_gain.astype(rhs.dtype)
    tolerance = factor.pivot_tolerance

    if not adjoint:
        first_w = _block_lu_solve(
            factors[0], perm[0], rhs[0], adjoint=False, tolerance=tolerance
        )

        def primal_forward(
            prev_w: Array,
            row: tuple[Array, Array, Array, Array],
        ) -> tuple[Array, Array]:
            l_row, f_row, p_row, b_row = row
            rhs_row = b_row - contract("...ij,...j->...i", l_row, prev_w)
            w_row = _block_lu_solve(
                f_row, p_row, rhs_row, adjoint=False, tolerance=tolerance
            )
            return w_row, w_row

        _, tail_w = jax.lax.scan(
            primal_forward,
            first_w,
            (lower[1:], factors[1:], perm[1:], rhs[1:]),
        )
        all_w = jnp.concatenate((first_w[None], tail_w), axis=0)

        def primal_backward(
            next_x: Array,
            row: tuple[Array, Array],
        ) -> tuple[Array, Array]:
            g_row, w_row = row
            x_row = w_row - contract("...ij,...j->...i", g_row, next_x)
            return x_row, x_row

        last_x = all_w[-1]
        _, rev_x = jax.lax.scan(
            primal_backward,
            last_x,
            (gain[:-1][::-1], all_w[:-1][::-1]),
        )
        return jnp.concatenate((rev_x[::-1], last_x[None]), axis=0)

    # Adjoint Block LDU: A^H = (I + G^H) P^H (I + P^-H L_sub^H).
    first_u = rhs[0]

    def adjoint_forward(
        prev_u: Array,
        row: tuple[Array, Array],
    ) -> tuple[Array, Array]:
        prev_g, g_row = row
        u_row = g_row - contract("...ji,...j->...i", jnp.conj(prev_g), prev_u)
        return u_row, u_row

    _, tail_u = jax.lax.scan(adjoint_forward, first_u, (gain[:-1], rhs[1:]))
    all_u = jnp.concatenate((first_u[None], tail_u), axis=0)

    last_y = _block_lu_solve(
        factors[-1], perm[-1], all_u[-1], adjoint=True, tolerance=tolerance
    )

    def adjoint_backward(
        next_y: Array,
        row: tuple[Array, Array, Array, Array],
    ) -> tuple[Array, Array]:
        f_row, p_row, next_l, u_row = row
        rhs_row = u_row - contract("...ji,...j->...i", jnp.conj(next_l), next_y)
        y_row = _block_lu_solve(f_row, p_row, rhs_row, adjoint=True, tolerance=tolerance)
        return y_row, y_row

    _, rev_y = jax.lax.scan(
        adjoint_backward,
        last_y,
        (
            factors[:-1][::-1],
            perm[:-1][::-1],
            lower[1:][::-1],
            all_u[:-1][::-1],
        ),
    )
    return jnp.concatenate((rev_y[::-1], last_y[None]), axis=0)


def _block_tridiagonal_matvec(
    lower: Array,
    diagonal: Array,
    upper: Array,
    vector: Array,
    /,
    *,
    adjoint: bool,
) -> Array:
    """Apply block-tridiagonal operator (line axis 0) or its Hermitian adjoint."""
    length = diagonal.shape[0]
    if not adjoint:
        result = contract("...ij,...j->...i", diagonal, vector)
        if length > 1:
            result = result.at[1:].add(
                contract("...ij,...j->...i", lower[1:], vector[:-1])
            )
            result = result.at[:-1].add(
                contract("...ij,...j->...i", upper[:-1], vector[1:])
            )
        return result
    result = contract("...ji,...j->...i", jnp.conj(diagonal), vector)
    if length > 1:
        result = result.at[1:].add(
            contract("...ji,...j->...i", jnp.conj(upper[:-1]), vector[:-1])
        )
        result = result.at[:-1].add(
            contract("...ji,...j->...i", jnp.conj(lower[1:]), vector[1:])
        )
    return result


def _compute_block_tridiagonal_residual(
    factor: BlockTridiagonalFactor,
    solved_moved: Array,
    rhs_moved: Array,
    blocks: tuple[ArrayLike, ArrayLike, ArrayLike] | None,
    /,
    *,
    adjoint: bool,
) -> Array:
    if blocks is None:
        raise ValueError(
            "compute_residual=True requires blocks=(lower, diagonal, upper)."
        )
    lower_m, diag_m, upper_m, axis_m, batch_m = _normalize_block_tridiagonal_inputs(
        blocks[0],
        blocks[1],
        blocks[2],
        factor.axis,
    )
    if (
        axis_m != factor.axis
        or batch_m != factor.batch_shape
        or diag_m.shape[0] != factor.line_length
        or diag_m.shape[-1] != factor.block_size
    ):
        raise ValueError("Supplied blocks do not match factor shape.")
    dtype = rhs_moved.dtype
    applied = _block_tridiagonal_matvec(
        lower_m.astype(dtype),
        diag_m.astype(dtype),
        upper_m.astype(dtype),
        solved_moved,
        adjoint=adjoint,
    )
    residual = applied - rhs_moved
    return _safe_sqrt(jnp.real(jnp.vdot(residual, residual)))


def solve_factored_block_tridiagonal(
    factor: BlockTridiagonalFactor,
    rhs: ArrayLike,
    /,
    *,
    adjoint: bool = False,
    compute_residual: bool = False,
    blocks: tuple[ArrayLike, ArrayLike, ArrayLike] | None = None,
) -> BlockTridiagonalLineSolveResult:
    """Solve factored block-tridiagonal lines for ``A x = b`` or ``A^H y = g``."""
    if not isinstance(factor, BlockTridiagonalFactor):
        raise TypeError("factor must be a BlockTridiagonalFactor.")
    rhs_raw = jnp.asarray(rhs)
    expected_ndim = len(factor.batch_shape) + 2
    expected_shape = (
        factor.batch_shape[: factor.axis]
        + (factor.line_length,)
        + factor.batch_shape[factor.axis :]
        + (factor.block_size,)
    )
    if rhs_raw.ndim != expected_ndim or rhs_raw.shape != expected_shape:
        raise ValueError(
            f"Block-tridiagonal RHS shape must be {expected_shape}; got {rhs_raw.shape}."
        )
    factor_array = (
        factor.root_factors
        if factor.method == "cyclic-reduction"
        else factor.thomas_factors
    )
    if factor_array is None:
        raise RuntimeError("Invalid BlockTridiagonalFactor state.")
    dtype = _promoted_inexact_dtype(factor_array.dtype, rhs_raw.dtype)
    rhs_moved = jnp.moveaxis(rhs_raw.astype(dtype), factor.axis, 0)

    match factor.method:
        case "cyclic-reduction":
            solved_moved = (
                _solve_block_cr_adjoint(factor, rhs_moved)
                if adjoint
                else _solve_block_cr_primal(factor, rhs_moved)
            )
        case "thomas":
            solved_moved = _solve_block_thomas(factor, rhs_moved, adjoint=adjoint)
        case _:
            assert_never(factor.method)

    value = jnp.moveaxis(solved_moved, 0, factor.axis)
    finite = (
        factor.finite & jnp.all(jnp.isfinite(rhs_moved)) & jnp.all(jnp.isfinite(value))
    )
    if compute_residual:
        residual_norm = _compute_block_tridiagonal_residual(
            factor,
            solved_moved,
            rhs_moved,
            blocks,
            adjoint=adjoint,
        )
        finite = finite & jnp.isfinite(residual_norm)
    else:
        residual_norm = jnp.asarray(jnp.nan, dtype=value.real.dtype)

    nonsingular = factor.nonsingular
    return BlockTridiagonalLineSolveResult(
        value=value,
        residual_norm=residual_norm,
        minimum_pivot=factor.minimum_pivot,
        finite=finite,
        nonsingular=nonsingular,
        successful=factor.successful & finite & nonsingular,
    )


def solve_block_tridiagonal_lines(
    lower: ArrayLike,
    diagonal: ArrayLike,
    upper: ArrayLike,
    rhs: ArrayLike,
    /,
    *,
    axis: int = -3,
    method: TridiagonalLineMethod = "cyclic-reduction",
    pivot_tolerance: float = 1.0e-14,
    adjoint: bool = False,
) -> BlockTridiagonalLineSolveResult:
    """Factor and solve independent block-tridiagonal lines with exact residual evidence."""
    factor = factor_block_tridiagonal(
        lower,
        diagonal,
        upper,
        axis=axis,
        method=method,
        pivot_tolerance=pivot_tolerance,
    )
    return solve_factored_block_tridiagonal(
        factor,
        rhs,
        adjoint=adjoint,
        compute_residual=True,
        blocks=(lower, diagonal, upper),
    )


__all__ = [
    "BlockTridiagonalFactor",
    "BlockTridiagonalLineSolveResult",
    "TridiagonalLineMethod",
    "TridiagonalLineSolveResult",
    "factor_block_tridiagonal",
    "solve_block_tridiagonal_lines",
    "solve_factored_block_tridiagonal",
    "solve_tridiagonal_lines",
]
