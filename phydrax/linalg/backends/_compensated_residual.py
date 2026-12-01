#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import assert_never, TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import Array

from .._operators import (
    AbstractLinearOperator,
    AdjointLinearOperator,
    DenseLinearOperator,
    DiagonalLinearOperator,
    IdentityLinearOperator,
    ScaledLinearOperator,
    TransposeLinearOperator,
)
from .._properties import LinearCapabilityError
from .._refinement import ResidualAccumulationMode
from .._spaces import (
    _has_diagonal_pairing,
    _has_euclidean_pairing,
    AbstractVectorSpace,
)
from .._sparse_contract import AbstractSparseLinearOperator
from .._structured_operators import (
    BandedLinearOperator,
    TridiagonalLinearOperator,
    TwoSidedScaledLinearOperator,
)


if TYPE_CHECKING:
    from ...sparse._linear import _RowGatherLayout, SparseCoordinateOperator


def two_sum(left: Array, right: Array, /) -> tuple[Array, Array]:
    """Knuth error-free floating-point sum ``left + right = total + error``."""
    total = jax.lax.optimization_barrier(left + right)
    b_virtual = jax.lax.optimization_barrier(total - left)
    a_virtual = jax.lax.optimization_barrier(total - b_virtual)
    error = (left - a_virtual) + (right - b_virtual)
    return total, error


def _two_sum_value(left: Array, right: Array, /) -> tuple[Array, Array]:
    """Error-free sum supporting both real and complex arrays."""
    if jnp.issubdtype(left.dtype, jnp.complexfloating):
        rh, re = two_sum(jnp.real(left), jnp.real(right))
        ih, ie = two_sum(jnp.imag(left), jnp.imag(right))
        return jax.lax.complex(rh, ih), jax.lax.complex(re, ie)
    return two_sum(left, right)


def _split_constants(dtype: jnp.dtype, /) -> tuple[Array, Array, Array, Array]:
    """Return ``(splitter, split_limit, down_scale, up_scale)`` for Veltkamp split."""
    if dtype == jnp.dtype(jnp.float64):
        return (
            jnp.asarray((1 << 27) + 1, dtype=dtype),
            jnp.asarray(math.ldexp(1.0, 995), dtype=dtype),
            jnp.asarray(math.ldexp(1.0, -28), dtype=dtype),
            jnp.asarray(math.ldexp(1.0, 28), dtype=dtype),
        )
    return (
        jnp.asarray((1 << 12) + 1, dtype=dtype),
        jnp.asarray(math.ldexp(1.0, 114), dtype=dtype),
        jnp.asarray(math.ldexp(1.0, -13), dtype=dtype),
        jnp.asarray(math.ldexp(1.0, 13), dtype=dtype),
    )


def _two_prod_real(left: Array, right: Array, /) -> tuple[Array, Array]:
    """Overflow-safe error-free real product ``left * right = product + error``."""
    dtype = left.dtype
    if dtype not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        product = left * right
        return product, jnp.zeros_like(product)
    splitter, split_limit, down_scale, up_scale = _split_constants(dtype)
    zero = jnp.zeros((), dtype=dtype)
    scale_l = jnp.abs(left) >= split_limit
    scale_r = jnp.abs(right) >= split_limit
    left_s = jnp.where(scale_l, left * down_scale, left)
    right_s = jnp.where(scale_r, right * down_scale, right)
    prod_s = jax.lax.optimization_barrier(left_s * right_s)
    c_left = jax.lax.optimization_barrier(splitter * left_s)
    left_hi = jax.lax.optimization_barrier(c_left - (c_left - left_s))
    left_lo = left_s - left_hi
    c_right = jax.lax.optimization_barrier(splitter * right_s)
    right_hi = jax.lax.optimization_barrier(c_right - (c_right - right_s))
    right_lo = right_s - right_hi
    err_s = (
        (left_hi * right_hi - prod_s) + left_hi * right_lo + left_lo * right_hi
    ) + left_lo * right_lo
    product = jax.lax.optimization_barrier(left * right)
    scale_both = scale_l & scale_r
    scale_one = scale_l ^ scale_r
    rescaled_err = jnp.where(
        scale_both,
        (err_s * up_scale) * up_scale,
        jnp.where(scale_one, err_s * up_scale, err_s),
    )
    finite_zero = (
        jnp.isfinite(left) & jnp.isfinite(right) & ((left == zero) | (right == zero))
    )
    error = jnp.where(finite_zero, zero, rescaled_err)
    return product, error


def _accum_real_term(
    high: Array,
    correction: Array,
    term: Array,
    term_error: Array,
    /,
) -> tuple[Array, Array]:
    next_high, add_error = two_sum(high, term)
    return next_high, correction + (add_error + term_error)


def _accum_product(
    high: Array,
    correction: Array,
    left: Array,
    right: Array,
    /,
) -> tuple[Array, Array]:
    """Update twofold sum ``(high, correction)`` with ``left * right``."""
    if jnp.issubdtype(high.dtype, jnp.complexfloating):
        lr, li = jnp.real(left), jnp.imag(left)
        rr, ri = jnp.real(right), jnp.imag(right)
        p_rr, e_rr = _two_prod_real(lr, rr)
        p_ii, e_ii = _two_prod_real(-li, ri)
        p_ri, e_ri = _two_prod_real(lr, ri)
        p_ir, e_ir = _two_prod_real(li, rr)
        rh, rc = _accum_real_term(jnp.real(high), jnp.real(correction), p_rr, e_rr)
        rh, rc = _accum_real_term(rh, rc, p_ii, e_ii)
        ih, ic = _accum_real_term(jnp.imag(high), jnp.imag(correction), p_ri, e_ri)
        ih, ic = _accum_real_term(ih, ic, p_ir, e_ir)
        return jax.lax.complex(rh, ih), jax.lax.complex(rc, ic)
    product, error = _two_prod_real(left, right)
    return _accum_real_term(high, correction, product, error)


def _accum_twofold_product(
    high: Array,
    correction: Array,
    coeff: Array,
    x_hi: Array,
    x_lo: Array,
    /,
) -> tuple[Array, Array]:
    """Accumulate ``coeff * (x_hi + x_lo)`` into ``(high, correction)``."""
    next_hi, next_co = _accum_product(high, correction, coeff, x_hi)
    return next_hi, next_co + coeff * x_lo


def _twofold_scale(scale: Array, x_hi: Array, x_lo: Array, /) -> tuple[Array, Array]:
    """Multiply twofold ``(x_hi, x_lo)`` by exact ``scale`` in twofold precision."""
    zeros = jnp.zeros_like(x_hi)
    p_hi, p_lo = _accum_product(zeros, zeros, scale, x_hi)
    return _two_sum_value(p_hi, p_lo + scale * x_lo)


def _twofold_mul_pair(
    a_hi: Array,
    a_lo: Array,
    b_hi: Array,
    b_lo: Array,
    /,
) -> tuple[Array, Array]:
    """Multiply twofold ``(a_hi, a_lo)`` by twofold ``(b_hi, b_lo)``."""
    zeros = jnp.zeros_like(b_hi)
    p_hi, p_lo = _accum_product(zeros, zeros, a_hi, b_hi)
    return _two_sum_value(p_hi, p_lo + a_hi * b_lo + a_lo * b_hi)


def _twofold_reciprocal_real(weights: Array, /) -> tuple[Array, Array]:
    """Compute twofold reciprocal ``(inv_hi, inv_lo)`` of positive real ``weights``."""
    dtype = weights.dtype
    one = jnp.ones((), dtype=dtype)
    inv_hi = jnp.reciprocal(weights)
    prod, err = _two_prod_real(inv_hi, weights)
    inv_lo = inv_hi * ((one - prod) - err)
    return two_sum(inv_hi, inv_lo)


def _pairing_diagonal_weights(
    space: AbstractVectorSpace,
    dtype: jnp.dtype,
    /,
) -> Array | None:
    """Return positive diagonal metric weights in ``dtype``, or ``None`` if Euclidean."""
    if _has_euclidean_pairing(space):
        return None
    if not _has_diagonal_pairing(space):
        raise LinearCapabilityError(
            "Compensated or float64 adjoint residuals require Euclidean or diagonal pairings."
        )
    coord_dtype = jnp.empty((), dtype=dtype).real.dtype
    space_dtype = space.flatten(space.zeros()).dtype
    ones = jnp.ones((space.size,), dtype=space_dtype)
    raw = space.flatten(space.riesz(space.unflatten(ones)))
    return jnp.real(raw).astype(coord_dtype).astype(dtype)


def _twofold_apply_diagonal_pairing(
    space: AbstractVectorSpace,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    inverse: bool,
) -> tuple[Array, Array]:
    """Apply diagonal pairing ``G`` (or ``G^{-1}``) to twofold coordinate columns."""
    weights = _pairing_diagonal_weights(space, x_hi.dtype)
    if weights is None:
        return x_hi, x_lo
    col_shape = (1,) * (x_hi.ndim - 2) + (space.size, 1)
    if not inverse:
        return _twofold_scale(weights.reshape(col_shape), x_hi, x_lo)
    inv_hi_real, inv_lo_real = _twofold_reciprocal_real(jnp.real(weights))
    inv_hi = inv_hi_real.astype(x_hi.dtype).reshape(col_shape)
    inv_lo = inv_lo_real.astype(x_hi.dtype).reshape(col_shape)
    return _twofold_mul_pair(inv_hi, inv_lo, x_hi, x_lo)


def _float64_apply_diagonal_pairing(
    space: AbstractVectorSpace,
    coordinates_hi: Array,
    /,
    *,
    inverse: bool,
) -> Array:
    """Apply diagonal pairing ``G`` (or ``G^{-1}``) in promoted ``hi_dtype``."""
    weights = _pairing_diagonal_weights(space, coordinates_hi.dtype)
    if weights is None:
        return coordinates_hi
    weight_col = weights.reshape((1,) * (coordinates_hi.ndim - 2) + (space.size, 1))
    if inverse:
        return coordinates_hi / weight_col
    return weight_col * coordinates_hi


def _supports_explicit_operator(
    operator: AbstractLinearOperator,
    /,
    *,
    adjoint: bool = False,
) -> bool:
    if adjoint and not (
        _has_diagonal_pairing(operator.source) and _has_diagonal_pairing(operator.target)
    ):
        return False
    if isinstance(
        operator,
        (
            DenseLinearOperator,
            DiagonalLinearOperator,
            IdentityLinearOperator,
            TridiagonalLinearOperator,
            BandedLinearOperator,
            AbstractSparseLinearOperator,
        ),
    ):
        return True
    if isinstance(operator, AdjointLinearOperator):
        inner = operator.operator
        if not (
            _has_diagonal_pairing(inner.source) and _has_diagonal_pairing(inner.target)
        ):
            return False
        return _supports_explicit_operator(inner)
    if isinstance(
        operator,
        (
            TransposeLinearOperator,
            ScaledLinearOperator,
            TwoSidedScaledLinearOperator,
        ),
    ):
        return _supports_explicit_operator(operator.operator)
    return False


def supports_compensated_residual(
    operator: AbstractLinearOperator,
    /,
    *,
    adjoint: bool = False,
) -> bool:
    """Return whether ``operator`` admits exact compensated ``b - A x`` evaluation."""
    return _supports_explicit_operator(operator, adjoint=adjoint)


def supports_float64_residual(
    operator: AbstractLinearOperator,
    /,
    *,
    adjoint: bool = False,
) -> bool:
    """Return whether ``operator`` admits promoted float64/complex128 ``b - A x``."""
    return _supports_explicit_operator(operator, adjoint=adjoint)


def _oriented_dense_matrix(
    matrix: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    oriented = jnp.swapaxes(matrix, -1, -2) if transpose else matrix
    return jnp.conj(oriented) if conjugate else oriented


def _sparse_coo_entries(
    operator: AbstractSparseLinearOperator,
    /,
) -> tuple[Array, Array, Array, int, int, bool]:
    """Return ``(rows, cols, values, num_rows, num_cols, sorted_by_row)``."""
    from ...sparse._linear import SparseCoordinateOperator, SparseLinearMap
    from ...sparse._relation import _relation_traced

    if (
        isinstance(operator, (SparseCoordinateOperator, SparseLinearMap))
        and not (
            isinstance(operator, SparseCoordinateOperator)
            and operator._storage_plan is not None
        )
        and _relation_traced(operator.relation)
    ):
        edge, coefficients = operator._edge_form()
        zero_val = jnp.zeros((), dtype=coefficients.dtype)
        values = jnp.where(edge.valid, coefficients, zero_val)
        zero_idx = jnp.zeros((), dtype=edge.target_indices.dtype)
        rows = jnp.where(edge.valid, edge.target_indices, zero_idx)
        cols = jnp.where(edge.valid, edge.source_indices, zero_idx)
        return rows, cols, values, edge.target_size, edge.source_size, False

    storage = operator.sparse_storage()
    num_rows, num_cols = storage.shape
    if storage.nnz == 0 or num_rows == 0 or num_cols == 0:
        empty_idx = jnp.zeros((0,), dtype=storage.indices.dtype)
        empty_val = jnp.zeros(storage.batch_shape + (0,), dtype=storage.values.dtype)
        return empty_idx, empty_idx, empty_val, num_rows, num_cols, True
    row_ids = jnp.repeat(
        jnp.arange(num_rows, dtype=storage.indices.dtype),
        jnp.diff(storage.indptr),
        total_repeat_length=storage.nnz,
    )
    return row_ids, storage.indices, storage.values, num_rows, num_cols, True


def _compensated_dense_apply(
    matrix: Array,
    x_hi: Array,
    x_lo: Array,
    /,
) -> tuple[Array, Array]:
    """Compute ``matrix @ (x_hi + x_lo)`` in twofold precision."""
    n_rows = matrix.shape[-2]
    n_cols = matrix.shape[-1]
    out_shape = x_hi.shape[:-2] + (n_rows, x_hi.shape[-1])
    zeros = jnp.zeros(out_shape, dtype=x_hi.dtype)
    if n_rows == 0 or n_cols == 0:
        return zeros, zeros

    def step(
        col_index: Array,
        carry: tuple[Array, Array],
    ) -> tuple[Array, Array]:
        a_hi, a_lo = carry
        a_col = matrix[..., :, col_index][..., :, None]
        x_row_hi = x_hi[..., col_index, :][..., None, :]
        x_row_lo = x_lo[..., col_index, :][..., None, :]
        return _accum_twofold_product(a_hi, a_lo, a_col, x_row_hi, x_row_lo)

    return jax.lax.fori_loop(0, n_cols, step, (zeros, zeros))


def _compensated_diagonal_apply(
    diagonal: Array,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    conjugate: bool,
) -> tuple[Array, Array]:
    d = (jnp.conj(diagonal) if conjugate else diagonal)[..., :, None]
    zeros = jnp.zeros_like(x_hi)
    return _accum_twofold_product(zeros, zeros, d, x_hi, x_lo)


def _compensated_tridiagonal_apply(
    operator: TridiagonalLinearOperator,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    lower = operator.lower
    diag = operator.diagonal
    upper = operator.upper
    if transpose:
        lower, upper = upper, lower
    if conjugate:
        lower = jnp.conj(lower)
        diag = jnp.conj(diag)
        upper = jnp.conj(upper)
    zeros = jnp.zeros_like(x_hi)
    a_hi, a_lo = _accum_twofold_product(zeros, zeros, diag[..., :, None], x_hi, x_lo)
    n = x_hi.shape[-2]
    if n > 1:
        pad_sub = ((0, 0),) * (x_hi.ndim - 2) + ((1, 0), (0, 0))
        sub_x_hi = jnp.pad(x_hi[..., :-1, :], pad_sub)
        sub_x_lo = jnp.pad(x_lo[..., :-1, :], pad_sub)
        sub_d = jnp.pad(lower, ((0, 0),) * (lower.ndim - 1) + ((1, 0),))[..., :, None]
        a_hi, a_lo = _accum_twofold_product(a_hi, a_lo, sub_d, sub_x_hi, sub_x_lo)
        pad_sup = ((0, 0),) * (x_hi.ndim - 2) + ((0, 1), (0, 0))
        sup_x_hi = jnp.pad(x_hi[..., 1:, :], pad_sup)
        sup_x_lo = jnp.pad(x_lo[..., 1:, :], pad_sup)
        sup_d = jnp.pad(upper, ((0, 0),) * (upper.ndim - 1) + ((0, 1),))[..., :, None]
        a_hi, a_lo = _accum_twofold_product(a_hi, a_lo, sup_d, sup_x_hi, sup_x_lo)
    return a_hi, a_lo


def _banded_offset_slices(
    entry: Array,
    x_hi: Array,
    x_lo: Array,
    eff_offset: int,
    n: int,
    /,
    *,
    transpose: bool,
) -> tuple[Array, Array, Array]:
    """Align band entries and input vectors for one active diagonal offset."""
    if eff_offset == 0:
        return entry[..., :, None], x_hi, x_lo
    if eff_offset > 0:
        pad_x = ((0, 0),) * (x_hi.ndim - 2) + ((0, eff_offset), (0, 0))
        raw = entry[..., : n - eff_offset] if transpose else entry[..., eff_offset:]
        coeff = jnp.pad(raw, ((0, 0),) * (raw.ndim - 1) + ((0, eff_offset),))[
            ..., :, None
        ]
        return (
            coeff,
            jnp.pad(x_hi[..., eff_offset:, :], pad_x),
            jnp.pad(x_lo[..., eff_offset:, :], pad_x),
        )
    shift = -eff_offset
    pad_x = ((0, 0),) * (x_hi.ndim - 2) + ((shift, 0), (0, 0))
    raw = entry[..., shift:] if transpose else entry[..., : n - shift]
    coeff = jnp.pad(raw, ((0, 0),) * (raw.ndim - 1) + ((shift, 0),))[..., :, None]
    return (
        coeff,
        jnp.pad(x_hi[..., : n - shift, :], pad_x),
        jnp.pad(x_lo[..., : n - shift, :], pad_x),
    )


def _compensated_banded_apply(
    operator: BandedLinearOperator,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    n = x_hi.shape[-2]
    zeros = jnp.zeros_like(x_hi)
    if n == 0:
        return zeros, zeros
    bands = operator.bands
    lower_bw = operator.lower_bandwidth
    upper_bw = operator.upper_bandwidth
    a_hi = zeros
    a_lo = zeros
    for offset in range(-lower_bw, upper_bw + 1):
        eff_offset = -offset if transpose else offset
        if abs(eff_offset) >= n:
            continue
        band_row = upper_bw - offset
        entry = bands[..., band_row, :]
        if conjugate:
            entry = jnp.conj(entry)
        coeff, shifted_hi, shifted_lo = _banded_offset_slices(
            entry, x_hi, x_lo, eff_offset, n, transpose=transpose
        )
        a_hi, a_lo = _accum_twofold_product(a_hi, a_lo, coeff, shifted_hi, shifted_lo)
    return a_hi, a_lo


def _compensated_row_gather_apply(
    operator: SparseCoordinateOperator,
    layout: _RowGatherLayout,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    """Row-parallel ``O(max_degree)`` twofold SpMV over host-prepared ELL layout."""
    out_size = operator.source.size if transpose else operator.target.size
    batch_shape = x_hi.shape[:-2]
    k = x_hi.shape[-1]
    out_zeros = jnp.zeros(batch_shape + (out_size, k), dtype=x_hi.dtype)
    width = layout.routes.shape[0]
    if width == 0 or out_size == 0:
        return out_zeros, out_zeros
    coeffs = operator.coefficients.astype(x_hi.dtype)
    if conjugate:
        coeffs = jnp.conj(coeffs)
    fibers = operator.block_shape
    if fibers is None:
        flat_coeffs = coeffs.reshape((-1,))

        def scalar_slot(slot: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            a_hi, a_lo = carry
            routes = layout.routes[slot]
            inputs = layout.inputs[slot]
            valid = routes < layout.route_count
            gathered = jnp.where(
                valid,
                jnp.take(flat_coeffs, routes, axis=0, mode="fill", fill_value=0),
                jnp.zeros((), dtype=flat_coeffs.dtype),
            )
            src_hi = jnp.take(x_hi, inputs, axis=-2)
            src_lo = jnp.take(x_lo, inputs, axis=-2)
            weight_col = gathered.reshape((1,) * len(batch_shape) + (out_size, 1))
            return _accum_twofold_product(a_hi, a_lo, weight_col, src_hi, src_lo)

        return jax.lax.fori_loop(0, width, scalar_slot, (out_zeros, out_zeros))

    target_fiber, source_fiber = fibers
    in_fiber = target_fiber if transpose else source_fiber
    out_fiber = source_fiber if transpose else target_fiber
    out_cells = layout.routes.shape[1]
    flat_blocks = coeffs.reshape((-1, target_fiber, source_fiber))
    x_hi_cells = x_hi.reshape(batch_shape + (-1, in_fiber, k))
    x_lo_cells = x_lo.reshape(batch_shape + (-1, in_fiber, k))
    cell_zeros = jnp.zeros(batch_shape + (out_cells, out_fiber, k), dtype=x_hi.dtype)

    def block_slot(slot: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        a_hi, a_lo = carry
        routes = layout.routes[slot]
        inputs = layout.inputs[slot]
        valid = routes < layout.route_count
        gathered = jnp.take(flat_blocks, routes, axis=0, mode="fill", fill_value=0)
        gathered = jnp.where(
            valid[:, None, None], gathered, jnp.zeros((), dtype=flat_blocks.dtype)
        )
        src_hi = jnp.take(x_hi_cells, inputs, axis=-3)
        src_lo = jnp.take(x_lo_cells, inputs, axis=-3)
        for fiber_idx in range(in_fiber):
            weight = gathered[:, fiber_idx, :] if transpose else gathered[:, :, fiber_idx]
            weight_col = weight.reshape(
                (1,) * len(batch_shape) + (out_cells, out_fiber, 1)
            )
            a_hi, a_lo = _accum_twofold_product(
                a_hi,
                a_lo,
                weight_col,
                src_hi[..., fiber_idx, :][..., None, :],
                src_lo[..., fiber_idx, :][..., None, :],
            )
        return a_hi, a_lo

    res_hi, res_lo = jax.lax.fori_loop(0, width, block_slot, (cell_zeros, cell_zeros))
    return (
        res_hi.reshape(batch_shape + (out_size, k)),
        res_lo.reshape(batch_shape + (out_size, k)),
    )


def _compensated_segmented_coo_apply(
    rows: Array,
    cols: Array,
    values: Array,
    num_rows: int,
    num_cols: int,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
    sorted_by_row: bool,
) -> tuple[Array, Array]:
    """Parallel ``O(log nnz)`` segmented twofold reduction for arbitrary COO/CSR."""
    out_size = num_cols if transpose else num_rows
    in_size = num_rows if transpose else num_cols
    batch_shape = x_hi.shape[:-2]
    k = x_hi.shape[-1]
    out_zeros = jnp.zeros(batch_shape + (out_size, k), dtype=x_hi.dtype)
    nnz = rows.shape[0]
    if out_size == 0 or in_size == 0 or nnz == 0:
        return out_zeros, out_zeros
    vals = values.astype(x_hi.dtype)
    if conjugate:
        vals = jnp.conj(vals)
    if transpose:
        dst, src = cols, rows
        needs_sort = True
    else:
        dst, src = rows, cols
        needs_sort = not sorted_by_row
    if needs_sort:
        order = jnp.argsort(dst, stable=True)
        dst = dst[order]
        src = src[order]
        vals = vals[..., order]
    src_hi = jnp.take(x_hi, src, axis=-2)
    src_lo = jnp.take(x_lo, src, axis=-2)
    edge_zeros = jnp.zeros(batch_shape + (nnz, k), dtype=x_hi.dtype)
    val_prefix = (1,) * (len(batch_shape) - (vals.ndim - 1)) + vals.shape[:-1]
    vals_col = vals.reshape(val_prefix + (nnz, 1))
    prod_hi, prod_lo = _accum_twofold_product(
        edge_zeros, edge_zeros, vals_col, src_hi, src_lo
    )
    dst_scan = dst.reshape((1,) * len(batch_shape) + (nnz, 1))

    def combine(
        left: tuple[Array, Array, Array],
        right: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        l_seg, l_hi, l_lo = left
        r_seg, r_hi, r_lo = right
        same = l_seg == r_seg
        s_hi, s_err = _two_sum_value(l_hi, r_hi)
        renorm_hi, renorm_lo = _two_sum_value(s_hi, l_lo + r_lo + s_err)
        return (
            r_seg,
            jnp.where(same, renorm_hi, r_hi),
            jnp.where(same, renorm_lo, r_lo),
        )

    _, scan_hi, scan_lo = jax.lax.associative_scan(
        combine,
        (dst_scan, prod_hi, prod_lo),
        axis=prod_hi.ndim - 2,
    )
    is_end = jnp.concatenate((dst[:-1] != dst[1:], jnp.asarray((True,), dtype=jnp.bool_)))
    end_mask = is_end.reshape((1,) * len(batch_shape) + (nnz, 1))
    seg_hi = jnp.where(end_mask, scan_hi, edge_zeros)
    seg_lo = jnp.where(end_mask, scan_lo, edge_zeros)
    out_hi = out_zeros.at[..., dst, :].add(seg_hi)
    out_lo = out_zeros.at[..., dst, :].add(seg_lo)
    return out_hi, out_lo


def _compensated_sparse_apply(
    operator: AbstractSparseLinearOperator,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    from ...sparse._linear import SparseCoordinateOperator

    if isinstance(operator, SparseCoordinateOperator):
        layout = operator._source_gather if transpose else operator._target_gather
        if layout is not None:
            return _compensated_row_gather_apply(
                operator,
                layout,
                x_hi,
                x_lo,
                transpose=transpose,
                conjugate=conjugate,
            )
    rows, cols, values, num_rows, num_cols, sorted_by_row = _sparse_coo_entries(operator)
    return _compensated_segmented_coo_apply(
        rows,
        cols,
        values,
        num_rows,
        num_cols,
        x_hi,
        x_lo,
        transpose=transpose,
        conjugate=conjugate,
        sorted_by_row=sorted_by_row,
    )


def _compensated_adjoint_wrapper_apply(
    operator: AdjointLinearOperator,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    """Apply ``(G_U^{-1} B^H G_V)`` under coordinate ``(transpose, conjugate)``."""
    inner = operator.operator
    if transpose:
        in_hi, in_lo = _twofold_apply_diagonal_pairing(
            inner.source, x_hi, x_lo, inverse=True
        )
        out_hi, out_lo = _compensated_apply_twofold(
            inner, in_hi, in_lo, transpose=False, conjugate=not conjugate
        )
        return _twofold_apply_diagonal_pairing(
            inner.target, out_hi, out_lo, inverse=False
        )
    in_hi, in_lo = _twofold_apply_diagonal_pairing(
        inner.target, x_hi, x_lo, inverse=False
    )
    out_hi, out_lo = _compensated_apply_twofold(
        inner, in_hi, in_lo, transpose=True, conjugate=not conjugate
    )
    return _twofold_apply_diagonal_pairing(inner.source, out_hi, out_lo, inverse=True)


def _compensated_apply_twofold(
    operator: AbstractLinearOperator,
    x_hi: Array,
    x_lo: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> tuple[Array, Array]:
    """Evaluate coordinate action of ``operator`` on twofold ``(x_hi, x_lo)``."""
    if isinstance(operator, IdentityLinearOperator):
        return x_hi, x_lo
    if isinstance(operator, DenseLinearOperator):
        matrix = _oriented_dense_matrix(
            operator.matrix, transpose=transpose, conjugate=conjugate
        )
        return _compensated_dense_apply(matrix, x_hi, x_lo)
    if isinstance(operator, DiagonalLinearOperator):
        return _compensated_diagonal_apply(
            operator.diagonal, x_hi, x_lo, conjugate=conjugate
        )
    if isinstance(operator, TridiagonalLinearOperator):
        return _compensated_tridiagonal_apply(
            operator, x_hi, x_lo, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, BandedLinearOperator):
        return _compensated_banded_apply(
            operator, x_hi, x_lo, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, AbstractSparseLinearOperator):
        return _compensated_sparse_apply(
            operator, x_hi, x_lo, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, TransposeLinearOperator):
        return _compensated_apply_twofold(
            operator.operator,
            x_hi,
            x_lo,
            transpose=not transpose,
            conjugate=conjugate,
        )
    if isinstance(operator, AdjointLinearOperator):
        return _compensated_adjoint_wrapper_apply(
            operator, x_hi, x_lo, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, ScaledLinearOperator):
        scalar = (jnp.conj(operator.scalar) if conjugate else operator.scalar).astype(
            x_hi.dtype
        )
        out_hi, out_lo = _compensated_apply_twofold(
            operator.operator, x_hi, x_lo, transpose=transpose, conjugate=conjugate
        )
        return _twofold_scale(scalar, out_hi, out_lo)
    if isinstance(operator, TwoSidedScaledLinearOperator):
        left = operator.left_scale
        right = operator.right_scale
        if transpose:
            left, right = right, left
        if conjugate:
            left = jnp.conj(left)
            right = jnp.conj(right)
        in_hi, in_lo = _twofold_scale(right.astype(x_hi.dtype)[..., :, None], x_hi, x_lo)
        out_hi, out_lo = _compensated_apply_twofold(
            operator.operator, in_hi, in_lo, transpose=transpose, conjugate=conjugate
        )
        return _twofold_scale(left.astype(x_hi.dtype)[..., :, None], out_hi, out_lo)
    raise TypeError(
        f"Compensated residual evaluation does not support {type(operator).__name__}."
    )


def _float64_tridiagonal_apply(
    operator: TridiagonalLinearOperator,
    coordinates_hi: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    hi_dtype = coordinates_hi.dtype
    lower = operator.lower.astype(hi_dtype)
    diag = operator.diagonal.astype(hi_dtype)
    upper = operator.upper.astype(hi_dtype)
    if transpose:
        lower, upper = upper, lower
    if conjugate:
        lower, diag, upper = jnp.conj(lower), jnp.conj(diag), jnp.conj(upper)
    result = diag[..., :, None] * coordinates_hi
    n = coordinates_hi.shape[-2]
    if n > 1:
        result = result.at[..., 1:, :].add(
            lower[..., :, None] * coordinates_hi[..., :-1, :]
        )
        result = result.at[..., :-1, :].add(
            upper[..., :, None] * coordinates_hi[..., 1:, :]
        )
    return result


def _float64_banded_offset_update(
    result: Array,
    entry: Array,
    coordinates_hi: Array,
    eff_offset: int,
    n: int,
    /,
    *,
    transpose: bool,
) -> Array:
    if eff_offset == 0:
        return result + entry[..., :, None] * coordinates_hi
    if eff_offset > 0:
        raw = entry[..., : n - eff_offset] if transpose else entry[..., eff_offset:]
        return result.at[..., : n - eff_offset, :].add(
            raw[..., :, None] * coordinates_hi[..., eff_offset:, :]
        )
    shift = -eff_offset
    raw = entry[..., shift:] if transpose else entry[..., : n - shift]
    return result.at[..., shift:, :].add(
        raw[..., :, None] * coordinates_hi[..., : n - shift, :]
    )


def _float64_banded_apply(
    operator: BandedLinearOperator,
    coordinates_hi: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    hi_dtype = coordinates_hi.dtype
    n = coordinates_hi.shape[-2]
    result = jnp.zeros_like(coordinates_hi)
    if n == 0:
        return result
    bands = operator.bands.astype(hi_dtype)
    lower_bw = operator.lower_bandwidth
    upper_bw = operator.upper_bandwidth
    for offset in range(-lower_bw, upper_bw + 1):
        eff_offset = -offset if transpose else offset
        if abs(eff_offset) >= n:
            continue
        band_row = upper_bw - offset
        entry = bands[..., band_row, :]
        if conjugate:
            entry = jnp.conj(entry)
        result = _float64_banded_offset_update(
            result, entry, coordinates_hi, eff_offset, n, transpose=transpose
        )
    return result


def _float64_sparse_apply(
    operator: AbstractSparseLinearOperator,
    coordinates_hi: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    hi_dtype = coordinates_hi.dtype
    rows, cols, values, num_rows, num_cols, _ = _sparse_coo_entries(operator)
    out_size = num_cols if transpose else num_rows
    in_size = num_rows if transpose else num_cols
    out_shape = coordinates_hi.shape[:-2] + (out_size, coordinates_hi.shape[-1])
    if out_size == 0 or in_size == 0 or rows.shape[0] == 0:
        return jnp.zeros(out_shape, dtype=hi_dtype)
    vals = values.astype(hi_dtype)
    if conjugate:
        vals = jnp.conj(vals)
    src, dst = (rows, cols) if transpose else (cols, rows)
    batch_ndim = coordinates_hi.ndim - 2
    val_prefix = (1,) * (batch_ndim - (vals.ndim - 1)) + vals.shape[:-1]
    vals_col = vals.reshape(val_prefix + (rows.shape[0], 1))
    products = vals_col * jnp.take(coordinates_hi, src, axis=-2)
    if coordinates_hi.ndim == 2:
        return jax.ops.segment_sum(products, dst, num_segments=out_size)
    flat_prod = products.reshape((-1,) + products.shape[-2:])
    summed = jax.vmap(lambda p: jax.ops.segment_sum(p, dst, num_segments=out_size))(
        flat_prod
    )
    return summed.reshape(out_shape)


def _float64_adjoint_wrapper_apply(
    operator: AdjointLinearOperator,
    coordinates_hi: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    inner = operator.operator
    if transpose:
        scaled_in = _float64_apply_diagonal_pairing(
            inner.source, coordinates_hi, inverse=True
        )
        inner_out = _float64_apply_dispatch(
            inner, scaled_in, transpose=False, conjugate=not conjugate
        )
        return _float64_apply_diagonal_pairing(inner.target, inner_out, inverse=False)
    scaled_in = _float64_apply_diagonal_pairing(
        inner.target, coordinates_hi, inverse=False
    )
    inner_out = _float64_apply_dispatch(
        inner, scaled_in, transpose=True, conjugate=not conjugate
    )
    return _float64_apply_diagonal_pairing(inner.source, inner_out, inverse=True)


def _float64_apply_dispatch(
    operator: AbstractLinearOperator,
    coordinates_hi: Array,
    /,
    *,
    transpose: bool,
    conjugate: bool,
) -> Array:
    hi_dtype = coordinates_hi.dtype
    if isinstance(operator, IdentityLinearOperator):
        return coordinates_hi
    if isinstance(operator, DenseLinearOperator):
        matrix = _oriented_dense_matrix(
            operator.matrix.astype(hi_dtype), transpose=transpose, conjugate=conjugate
        )
        return jnp.matmul(matrix, coordinates_hi)
    if isinstance(operator, DiagonalLinearOperator):
        d = (jnp.conj(operator.diagonal) if conjugate else operator.diagonal).astype(
            hi_dtype
        )
        return d[..., :, None] * coordinates_hi
    if isinstance(operator, TridiagonalLinearOperator):
        return _float64_tridiagonal_apply(
            operator, coordinates_hi, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, BandedLinearOperator):
        return _float64_banded_apply(
            operator, coordinates_hi, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, AbstractSparseLinearOperator):
        return _float64_sparse_apply(
            operator, coordinates_hi, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, TransposeLinearOperator):
        return _float64_apply_dispatch(
            operator.operator,
            coordinates_hi,
            transpose=not transpose,
            conjugate=conjugate,
        )
    if isinstance(operator, AdjointLinearOperator):
        return _float64_adjoint_wrapper_apply(
            operator, coordinates_hi, transpose=transpose, conjugate=conjugate
        )
    if isinstance(operator, ScaledLinearOperator):
        scalar = (jnp.conj(operator.scalar) if conjugate else operator.scalar).astype(
            hi_dtype
        )
        return scalar * _float64_apply_dispatch(
            operator.operator,
            coordinates_hi,
            transpose=transpose,
            conjugate=conjugate,
        )
    if isinstance(operator, TwoSidedScaledLinearOperator):
        left = operator.left_scale.astype(hi_dtype)
        right = operator.right_scale.astype(hi_dtype)
        if transpose:
            left, right = right, left
        if conjugate:
            left, right = jnp.conj(left), jnp.conj(right)
        inner = _float64_apply_dispatch(
            operator.operator,
            right[..., :, None] * coordinates_hi,
            transpose=transpose,
            conjugate=conjugate,
        )
        return left[..., :, None] * inner
    raise TypeError(
        f"Promoted float64 residual evaluation does not support {type(operator).__name__}."
    )


def compute_residual_columns(
    operator: AbstractLinearOperator,
    coordinates: Array,
    rhs: Array,
    /,
    *,
    mode: ResidualAccumulationMode,
    transpose: bool = False,
    adjoint: bool = False,
) -> tuple[Array, Array]:
    """Compute ``(rhs - A x, A x)`` for coordinate columns under ``mode``."""
    match mode:
        case "coordinate":
            if adjoint:
                applied = operator.adjoint_mv_block(coordinates)
            elif transpose:
                applied = operator.transpose_mv_block(coordinates)
            else:
                applied = operator.mv_block(coordinates)
            return rhs - applied, applied
        case "compensated":
            x_hi = coordinates
            x_lo = jnp.zeros_like(coordinates)
            if adjoint:
                x_hi, x_lo = _twofold_apply_diagonal_pairing(
                    operator.target, x_hi, x_lo, inverse=False
                )
                app_hi, app_lo = _compensated_apply_twofold(
                    operator, x_hi, x_lo, transpose=True, conjugate=True
                )
                app_hi, app_lo = _twofold_apply_diagonal_pairing(
                    operator.source, app_hi, app_lo, inverse=True
                )
            else:
                app_hi, app_lo = _compensated_apply_twofold(
                    operator, x_hi, x_lo, transpose=transpose, conjugate=False
                )
            applied, app_err = _two_sum_value(app_hi, app_lo)
            res_hi, res_err = _two_sum_value(rhs, -applied)
            return res_hi + (res_err - app_err), applied
        case "float64":
            hi_dtype = jnp.dtype(
                jnp.complex128
                if jnp.issubdtype(rhs.dtype, jnp.complexfloating)
                else jnp.float64
            )
            coords_hi = coordinates.astype(hi_dtype)
            if adjoint:
                coords_hi = _float64_apply_diagonal_pairing(
                    operator.target, coords_hi, inverse=False
                )
                applied_hi = _float64_apply_dispatch(
                    operator, coords_hi, transpose=True, conjugate=True
                )
                applied_hi = _float64_apply_diagonal_pairing(
                    operator.source, applied_hi, inverse=True
                )
            else:
                applied_hi = _float64_apply_dispatch(
                    operator, coords_hi, transpose=transpose, conjugate=False
                )
            residual_hi = rhs.astype(hi_dtype) - applied_hi
            return residual_hi.astype(rhs.dtype), applied_hi.astype(rhs.dtype)
        case _:
            assert_never(mode)


__all__ = [
    "compute_residual_columns",
    "supports_compensated_residual",
    "supports_float64_residual",
]
