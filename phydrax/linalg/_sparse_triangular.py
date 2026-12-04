#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import dataclasses
from enum import IntEnum
from functools import partial
from hashlib import sha256
from math import isfinite, prod
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax._src import dispatch
from jax._src.core import ShapedArray
from jax.extend import core as jex_core
from jax.interpreters import batching, mlir
from jax.typing import ArrayLike, DTypeLike

from .._compute._sparse import (
    ffi_sparse_trsv,
    sparse_cpu_available,
    sparse_cpu_ffi_available,
    sparse_triangular_levels,
)
from .._dtype_names import (
    accumulation_dtype_for,
    canonical_dtype,
    format_embeds,
    join_precision_dtype,
    precision_dtype_name,
    strictly_narrower,
)
from .._strict import StrictModule
from ..typing import checked, parse
from ._sparse_contract import AbstractSparseLinearOperator, SparseStorage


SparseTriangle: TypeAlias = Literal["lower", "upper"]

# Wavefront blocking model, in units of one gathered CSR entry per right-hand
# side. On CPU one sequential fori step (loop, slicing, and scatter) costs
# about 1.4 us and one gathered entry about 5 ns, measured on 13-neighbor 2-D
# clouds with n = 64k: a one-row step versus 86-row level blocks. Blocks trade
# that overhead against padded rows. The working-set cap bounds one step's
# gather to ``block_rows * row_width`` entries per right-hand side, and the
# padding cap bounds resident schedule rows to twice the matrix size per
# orientation.
_LEVEL_STEP_OVERHEAD_ENTRIES = 256
_MAX_LEVEL_STEP_ENTRIES = 1 << 16
_MAX_LEVEL_PADDING = 2


class SparseTriangularStatus(IntEnum):
    SUCCESS = 0
    ZERO_PIVOT = 1
    NONFINITE = 2


class SparseTriangularAnalysis(StrictModule):
    """Host symbolic analysis and fixed-shape level schedules for one CSR pattern.

    Each orientation's ``level_schedule`` lists its rows by dependency level,
    then row index, packed into fixed-width blocks whose rows share one level;
    padding slots hold ``shape[0]``. A solve runs one sequential step per block.
    """

    indices: Array
    indptr: Array
    row_indices: Array
    diagonal_positions: Array
    row_levels: Array
    level_schedule: Array
    transpose_indices: Array
    transpose_indptr: Array
    transpose_row_indices: Array
    transpose_value_positions: Array
    transpose_diagonal_positions: Array
    transpose_row_levels: Array
    transpose_level_schedule: Array
    shape: tuple[int, int] = eqx.field(static=True)
    triangle: SparseTriangle = eqx.field(static=True)
    unit_diagonal: bool = eqx.field(static=True)
    number_levels: int = eqx.field(static=True)
    transpose_number_levels: int = eqx.field(static=True)
    row_width: int = eqx.field(static=True)
    transpose_row_width: int = eqx.field(static=True)
    pattern_id: str = eqx.field(static=True)


class SparseTriangularSolveDiagnostics(StrictModule):
    """Pivot and schedule evidence for one staged triangular solve."""

    minimum_pivot: Array
    finite: Array
    level_count: Array
    right_hand_sides: Array


class SparseTriangularSolveResult(StrictModule):
    """Coordinate solution with explicit triangular failure status."""

    value: Array
    status: Array
    diagnostics: SparseTriangularSolveDiagnostics

    @property
    def success(self) -> Array:
        return self.status == int(SparseTriangularStatus.SUCCESS)


class SparseTriangularFactor(StrictModule):
    """Reusable symbolic triangular schedule paired with refreshable values."""

    analysis: SparseTriangularAnalysis
    values: Array
    pivot_tolerance: float = eqx.field(static=True)
    factor_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        analysis: SparseTriangularAnalysis,
        values: ArrayLike,
        /,
        *,
        pivot_tolerance: float = 0.0,
        factor_id: str | None = None,
    ) -> None:
        values_ = jnp.asarray(values)
        if values_.shape != analysis.indices.shape:
            raise ValueError("Triangular values must match the analyzed CSR pattern.")
        if not jnp.issubdtype(values_.dtype, jnp.inexact):
            raise TypeError("Triangular values must use an inexact dtype.")
        tolerance = float(pivot_tolerance)
        if not isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("pivot_tolerance must be finite and non-negative.")
        self.analysis = analysis
        self.values = values_
        self.pivot_tolerance = tolerance
        self.factor_id = (
            f"triangular/{analysis.pattern_id}" if factor_id is None else str(factor_id)
        )
        if not self.factor_id:
            raise ValueError("factor_id must be non-empty.")

    def solve(
        self,
        right_hand_side: ArrayLike,
        /,
        *,
        transpose: bool = False,
        adjoint: bool = False,
    ) -> SparseTriangularSolveResult:
        return solve_sparse_triangular(
            self.analysis,
            self.values,
            right_hand_side,
            pivot_tolerance=self.pivot_tolerance,
            transpose=transpose,
            adjoint=adjoint,
        )


def _storage(value: AbstractSparseLinearOperator | SparseStorage, /) -> SparseStorage:
    if isinstance(value, AbstractSparseLinearOperator):
        return value.sparse_storage()
    if isinstance(value, SparseStorage):
        return value
    raise TypeError("Expected AbstractSparseLinearOperator or SparseStorage.")


def _validated_host_bounds(storage: SparseStorage, /) -> tuple[np.ndarray, np.ndarray]:
    if storage.shape[0] != storage.shape[1]:
        raise ValueError("Sparse triangular analysis requires a square pattern.")
    indices = np.asarray(storage.indices, dtype=np.int64)
    indptr = np.asarray(storage.indptr, dtype=np.int64)
    if indptr[0] != 0 or indptr[-1] != indices.size:
        raise ValueError("CSR indptr endpoints are inconsistent with the index vector.")
    if np.any(indptr[1:] < indptr[:-1]):
        raise ValueError("CSR indptr must be nondecreasing.")
    if np.any(indices < 0) or np.any(indices >= storage.shape[1]):
        raise ValueError("CSR column index is out of range.")
    return indices, indptr


def _validated_host_pattern(storage: SparseStorage, /) -> tuple[np.ndarray, np.ndarray]:
    indices, indptr = _validated_host_bounds(storage)
    for row in range(storage.shape[0]):
        columns = indices[indptr[row] : indptr[row + 1]]
        if columns.size > 1 and np.any(columns[1:] <= columns[:-1]):
            raise ValueError(
                "Sparse triangular analysis requires sorted, duplicate-free rows."
            )
    return indices, indptr


def _levels(
    indices: np.ndarray,
    indptr: np.ndarray,
    triangle: SparseTriangle,
    /,
) -> np.ndarray:
    size = indptr.size - 1
    levels = np.zeros(size, dtype=np.int32)
    order = range(size) if triangle == "lower" else range(size - 1, -1, -1)
    for row in order:
        columns = indices[indptr[row] : indptr[row + 1]]
        dependencies = (
            columns[columns < row] if triangle == "lower" else columns[columns > row]
        )
        levels[row] = (
            0 if dependencies.size == 0 else 1 + int(np.max(levels[dependencies]))
        )
    return levels


def _orientation_analysis(
    indices: np.ndarray,
    indptr: np.ndarray,
    triangle: SparseTriangle,
    unit_diagonal: bool,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    size = indptr.size - 1
    diagonal = np.full(size, -1, dtype=np.int64)
    for row in range(size):
        start, stop = indptr[row], indptr[row + 1]
        columns = indices[start:stop]
        outside = columns > row if triangle == "lower" else columns < row
        if np.any(outside):
            raise ValueError(
                f"CSR pattern contains entries outside its {triangle} triangle."
            )
        hits = np.flatnonzero(columns == row)
        if hits.size:
            diagonal[row] = start + int(hits[0])
        elif not unit_diagonal:
            raise ValueError(f"Non-unit triangular row {row} has no diagonal entry.")
    return diagonal, _levels(indices, indptr, triangle)


def _analysis_storage_bytes(size: int, nnz: int, index_itemsize: int, /) -> int:
    """Upper bound on one analysis' resident arrays for ``size`` rows, ``nnz`` entries.

    Five index arrays per entry, then per orientation the row pointers,
    diagonal positions, int32 levels, and at most ``_MAX_LEVEL_PADDING * size``
    scheduled slots.
    """
    per_orientation = (size + 1) + size + _MAX_LEVEL_PADDING * size
    return (
        index_itemsize * (5 * nnz + 2 * per_orientation)
        + 2 * size * np.dtype(np.int32).itemsize
    )


def _level_schedule(levels: np.ndarray, row_width: int, /) -> np.ndarray:
    """Pack same-level rows into the cheapest admissible fixed block width.

    Rows of one level are mutually independent, so a block substitutes them
    together. Single-row blocks are always admissible and reproduce the
    row-sequential step count when every level holds one row.
    """
    size = levels.size
    if size == 0:
        return np.zeros((0, 1), dtype=np.int64)
    counts = np.bincount(levels)
    largest = int(counts.max())
    width = max(row_width, 1)
    candidates = sorted({1 << power for power in range(largest.bit_length())} | {largest})
    best_cost, block, steps = size * (_LEVEL_STEP_OVERHEAD_ENTRIES + width), 1, size
    for candidate in candidates[1:]:
        candidate_steps = int(np.sum(-(-counts // candidate)))
        if (
            candidate * width > _MAX_LEVEL_STEP_ENTRIES
            or candidate_steps * candidate > _MAX_LEVEL_PADDING * size
        ):
            continue
        cost = candidate_steps * (_LEVEL_STEP_OVERHEAD_ENTRIES + candidate * width)
        if cost < best_cost:
            best_cost, block, steps = cost, candidate, candidate_steps
    order = np.argsort(levels, kind="stable")
    ordered_levels = levels[order]
    level_starts = np.concatenate(([0], np.cumsum(counts)))
    block_starts = np.concatenate(([0], np.cumsum(-(-counts // block))))
    rank = np.arange(size) - level_starts[ordered_levels]
    schedule = np.full((steps, block), size, dtype=np.int64)
    schedule[block_starts[ordered_levels] + rank // block, rank % block] = order
    return schedule


def analyze_sparse_triangular(
    operator_or_storage: AbstractSparseLinearOperator | SparseStorage,
    /,
    *,
    triangle: SparseTriangle,
    unit_diagonal: bool = False,
) -> SparseTriangularAnalysis:
    """Analyze one immutable CSR triangular pattern on the host."""
    triangle = parse(triangle, SparseTriangle, "triangle")
    storage = _storage(operator_or_storage)
    size = storage.shape[0]
    index_dtype = storage.indices.dtype
    unit_diag = bool(unit_diagonal)
    if sparse_cpu_available():
        indices, indptr = _validated_host_bounds(storage)
        native = sparse_triangular_levels(
            size, indptr, indices, is_upper=(triangle == "upper"), unit_diagonal=unit_diag
        )
        if native.validation_error == 1:
            raise ValueError(
                f"CSR pattern contains entries outside its {triangle} triangle."
            )
        if native.validation_error == 2:
            raise ValueError(
                f"Non-unit triangular row {native.validation_row} has no diagonal entry."
            )
        if native.validation_error == 3:
            raise ValueError(
                "Sparse triangular analysis requires sorted, duplicate-free rows."
            )
        pattern_bytes = b"|".join(
            (
                np.asarray(storage.shape, dtype=np.int64).tobytes(),
                indices.tobytes(),
                indptr.tobytes(),
                triangle.encode(),
                str(unit_diag).encode(),
            )
        )
        return SparseTriangularAnalysis(
            indices=jnp.asarray(indices, dtype=index_dtype),
            indptr=jnp.asarray(indptr, dtype=index_dtype),
            row_indices=jnp.asarray(native.row_indices, dtype=index_dtype),
            diagonal_positions=jnp.asarray(native.diagonal_positions, dtype=index_dtype),
            row_levels=jnp.asarray(native.row_levels, dtype=jnp.int32),
            level_schedule=jnp.asarray(native.level_schedule, dtype=index_dtype),
            transpose_indices=jnp.asarray(native.transpose_indices, dtype=index_dtype),
            transpose_indptr=jnp.asarray(native.transpose_indptr, dtype=index_dtype),
            transpose_row_indices=jnp.asarray(
                native.transpose_row_indices, dtype=index_dtype
            ),
            transpose_value_positions=jnp.asarray(
                native.transpose_value_positions, dtype=index_dtype
            ),
            transpose_diagonal_positions=jnp.asarray(
                native.transpose_diagonal_positions, dtype=index_dtype
            ),
            transpose_row_levels=jnp.asarray(
                native.transpose_row_levels, dtype=jnp.int32
            ),
            transpose_level_schedule=jnp.asarray(
                native.transpose_level_schedule, dtype=index_dtype
            ),
            shape=storage.shape,
            triangle=triangle,
            unit_diagonal=unit_diag,
            number_levels=native.number_levels,
            transpose_number_levels=native.transpose_number_levels,
            row_width=native.row_width,
            transpose_row_width=native.transpose_row_width,
            pattern_id=sha256(pattern_bytes).hexdigest(),
        )
    indices, indptr = _validated_host_pattern(storage)
    diagonal, levels = _orientation_analysis(indices, indptr, triangle, unit_diag)
    rows = np.repeat(np.arange(size, dtype=np.int64), np.diff(indptr))
    transpose_rows = indices
    order = np.lexsort((rows, transpose_rows))
    transpose_indices = rows[order]
    transpose_positions = np.arange(indices.size, dtype=np.int64)[order]
    transpose_counts = np.bincount(transpose_rows, minlength=size)
    transpose_indptr = np.concatenate(([0], np.cumsum(transpose_counts))).astype(np.int64)
    transpose_triangle: SparseTriangle = "upper" if triangle == "lower" else "lower"
    transpose_diagonal, transpose_levels = _orientation_analysis(
        transpose_indices,
        transpose_indptr,
        transpose_triangle,
        unit_diag,
    )
    row_width = int(np.max(np.diff(indptr), initial=0))
    transpose_row_width = int(np.max(transpose_counts, initial=0))
    pattern_bytes = b"|".join(
        (
            np.asarray(storage.shape, dtype=np.int64).tobytes(),
            indices.tobytes(),
            indptr.tobytes(),
            triangle.encode(),
            str(unit_diag).encode(),
        )
    )
    return SparseTriangularAnalysis(
        indices=jnp.asarray(indices, dtype=index_dtype),
        indptr=jnp.asarray(indptr, dtype=index_dtype),
        row_indices=jnp.asarray(rows, dtype=index_dtype),
        diagonal_positions=jnp.asarray(diagonal, dtype=index_dtype),
        row_levels=jnp.asarray(levels, dtype=jnp.int32),
        level_schedule=jnp.asarray(_level_schedule(levels, row_width), dtype=index_dtype),
        transpose_indices=jnp.asarray(transpose_indices, dtype=index_dtype),
        transpose_indptr=jnp.asarray(transpose_indptr, dtype=index_dtype),
        transpose_row_indices=jnp.asarray(
            np.repeat(np.arange(size, dtype=np.int64), transpose_counts),
            dtype=index_dtype,
        ),
        transpose_value_positions=jnp.asarray(transpose_positions, dtype=index_dtype),
        transpose_diagonal_positions=jnp.asarray(transpose_diagonal, dtype=index_dtype),
        transpose_row_levels=jnp.asarray(transpose_levels, dtype=jnp.int32),
        transpose_level_schedule=jnp.asarray(
            _level_schedule(transpose_levels, transpose_row_width),
            dtype=index_dtype,
        ),
        shape=storage.shape,
        triangle=triangle,
        unit_diagonal=unit_diag,
        number_levels=int(levels.max(initial=-1)) + 1,
        transpose_number_levels=int(transpose_levels.max(initial=-1)) + 1,
        row_width=row_width,
        transpose_row_width=transpose_row_width,
        pattern_id=sha256(pattern_bytes).hexdigest(),
    )


def _resolve_triangular_accumulation_dtype(
    storage_dtype: np.dtype,
    rhs_dtype: np.dtype,
    accumulation_dtype: DTypeLike | None,
    /,
) -> tuple[np.dtype, np.dtype]:
    """Resolve and validate accumulation and output dtypes for one triangular solve."""
    if not jnp.issubdtype(storage_dtype, jnp.inexact):
        raise TypeError("values must use an inexact dtype.")
    if not jnp.issubdtype(rhs_dtype, jnp.inexact):
        raise TypeError("right_hand_side must use an inexact dtype.")
    if jnp.issubdtype(storage_dtype, jnp.complexfloating) != jnp.issubdtype(
        rhs_dtype, jnp.complexfloating
    ):
        raise TypeError(
            "Sparse triangular values and right_hand_side must share real or complex "
            f"kind; got {storage_dtype.name} and {rhs_dtype.name}."
        )
    output_dtype = canonical_dtype(join_precision_dtype(storage_dtype, rhs_dtype))
    if accumulation_dtype is None:
        return canonical_dtype(accumulation_dtype_for(output_dtype)), output_dtype
    accum_name = precision_dtype_name(accumulation_dtype)
    accum_dtype = canonical_dtype(accum_name)
    if strictly_narrower(accum_dtype, "float32"):
        raise ValueError(f"accumulation_dtype {accum_name!r} requires float32 or wider.")
    if not (
        format_embeds(storage_dtype, accum_dtype)
        and format_embeds(rhs_dtype, accum_dtype)
    ):
        raise ValueError(
            f"accumulation_dtype {accum_name!r} must embed both values dtype "
            f"{storage_dtype.name!r} and right_hand_side dtype {rhs_dtype.name!r}."
        )
    return accum_dtype, output_dtype


def _oriented_triangular_view(
    analysis: SparseTriangularAnalysis,
    values: Array,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, int, int]:
    if transpose or adjoint:
        oriented = values[analysis.transpose_value_positions]
        indices = analysis.transpose_indices
        indptr = analysis.transpose_indptr
        rows = analysis.transpose_row_indices
        diagonal_positions = analysis.transpose_diagonal_positions
        schedule = analysis.transpose_level_schedule
        number_levels = analysis.transpose_number_levels
        row_width = analysis.transpose_row_width
    else:
        oriented = values
        indices = analysis.indices
        indptr = analysis.indptr
        rows = analysis.row_indices
        diagonal_positions = analysis.diagonal_positions
        schedule = analysis.level_schedule
        number_levels = analysis.number_levels
        row_width = analysis.row_width
    if adjoint:
        oriented = jnp.conj(oriented)
    return (
        indices,
        indptr,
        rows,
        oriented,
        diagonal_positions,
        schedule,
        number_levels,
        row_width,
    )


_NATIVE_TRSV_DTYPES = frozenset(
    (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    )
)


def _is_cpu_target(*arrays: Array) -> bool:
    """Whether the current solve targets a CPU JAX device."""
    for array in arrays:
        if isinstance(array, jax_core.Tracer):
            continue
        devices = array.devices()
        if devices:
            return all(device.platform == "cpu" for device in devices)
    return jax.default_backend() == "cpu"


def _cusparse_precond_available() -> bool:
    """Whether the native CUDA cuSPARSE preconditioner component is available."""
    from .._cuda_native import cuda_component_status

    available, _, _, _ = cuda_component_status("cusparse_precond")
    return available


def _sparse_trsv_abstract(
    indptr: ShapedArray,
    indices: ShapedArray,
    off_values: ShapedArray,
    safe_diagonal: ShapedArray,
    diag_positions: ShapedArray,
    schedule: ShapedArray,
    rhs: ShapedArray,
    /,
    *,
    size: int,
    is_upper: bool,
    unit_diagonal: bool,
    row_width: int,
) -> tuple[ShapedArray, ShapedArray]:
    del (
        indptr,
        indices,
        off_values,
        safe_diagonal,
        diag_positions,
        schedule,
        size,
        is_upper,
        unit_diagonal,
        row_width,
    )
    return ShapedArray(rhs.shape, rhs.dtype), ShapedArray(
        rhs.shape[:-2], jnp.dtype(jnp.int32)
    )


def _trsv_jax_body(
    indptr: Array,
    indices: Array,
    off_values: Array,
    safe_diagonal: Array,
    diag_positions: Array,
    schedule: Array,
    rhs: Array,
    /,
    *,
    size: int,
    is_upper: bool,
    unit_diagonal: bool,
    row_width: int,
) -> tuple[Array, Array]:
    del diag_positions, is_upper, unit_diagonal
    status = jnp.zeros(rhs.shape[:-2], dtype=jnp.int32)
    if size == 0 or rhs.shape[-1] == 0:
        return jnp.zeros_like(rhs), status
    if rhs.ndim == 2:
        return _substitute_triangular_levels(
            indices,
            indptr,
            off_values,
            safe_diagonal,
            schedule,
            row_width,
            rhs,
            rhs.dtype,
        ), status
    batch_shape = rhs.shape[:-2]
    batch_count = prod(batch_shape)
    if batch_count == 0:
        return jnp.zeros_like(rhs), status
    nnz = off_values.shape[-1]
    flat_off = jnp.broadcast_to(off_values, batch_shape + (nnz,)).reshape(
        (batch_count, nnz)
    )
    flat_diag = jnp.broadcast_to(safe_diagonal, batch_shape + (size,)).reshape(
        (batch_count, size)
    )
    flat_rhs = rhs.reshape((batch_count, size, rhs.shape[-1]))
    sol = jax.vmap(
        lambda off, diag, b: _substitute_triangular_levels(
            indices, indptr, off, diag, schedule, row_width, b, b.dtype
        )
    )(flat_off, flat_diag, flat_rhs)
    return sol.reshape(rhs.shape), status


def _trsv_cpu_body(
    indptr: Array,
    indices: Array,
    off_values: Array,
    safe_diagonal: Array,
    diag_positions: Array,
    schedule: Array,
    rhs: Array,
    /,
    *,
    size: int,
    is_upper: bool,
    unit_diagonal: bool,
    row_width: int,
) -> tuple[Array, Array]:
    if size == 0 or rhs.shape[-1] == 0:
        return jnp.zeros_like(rhs), jnp.zeros(rhs.shape[:-2], dtype=jnp.int32)
    if sparse_cpu_ffi_available() and np.dtype(rhs.dtype) in _NATIVE_TRSV_DTYPES:
        return ffi_sparse_trsv(
            size=size,
            is_upper=is_upper,
            indptr=indptr,
            indices=indices,
            off_values=off_values,
            safe_diagonal=safe_diagonal,
            rhs=rhs,
        ), jnp.zeros(rhs.shape[:-2], dtype=jnp.int32)
    return _trsv_jax_body(
        indptr,
        indices,
        off_values,
        safe_diagonal,
        diag_positions,
        schedule,
        rhs,
        size=size,
        is_upper=is_upper,
        unit_diagonal=unit_diagonal,
        row_width=row_width,
    )


def _trsv_cuda_body(
    indptr: Array,
    indices: Array,
    off_values: Array,
    safe_diagonal: Array,
    diag_positions: Array,
    schedule: Array,
    rhs: Array,
    /,
    *,
    size: int,
    is_upper: bool,
    unit_diagonal: bool,
    row_width: int,
) -> tuple[Array, Array]:
    if size == 0 or rhs.shape[-1] == 0:
        return jnp.zeros_like(rhs), jnp.zeros(rhs.shape[:-2], dtype=jnp.int32)
    batch_shape = rhs.shape[:-2]
    batch_count = prod(batch_shape) if batch_shape else 1
    if batch_count == 0:
        return jnp.zeros_like(rhs), jnp.zeros(batch_shape, dtype=jnp.int32)
    nnz = indices.shape[0]
    max_i32 = np.iinfo(np.int32).max
    if (
        _cusparse_precond_available()
        and np.dtype(rhs.dtype) in _NATIVE_TRSV_DTYPES
        and indptr.dtype == jnp.dtype(jnp.int32)
        and indices.dtype == jnp.dtype(jnp.int32)
        and size <= max_i32
        and nnz <= max_i32
    ):
        from .._cuda_native import cuda_partition_key
        from .backends import _cusparse_precond_ffi as cusparse_ffi

        if batch_count == 1:
            off_1d = off_values.reshape((nnz,))
            csr_values = (
                off_1d
                if unit_diagonal
                else off_1d.at[diag_positions].set(safe_diagonal.reshape((size,)))
            )
            rhs_in = rhs.reshape((size, rhs.shape[-1])).T
        else:
            off_2d = jnp.broadcast_to(off_values, batch_shape + (nnz,)).reshape(
                (batch_count, nnz)
            )
            if unit_diagonal:
                csr_values = off_2d
            else:
                diag_2d = jnp.broadcast_to(safe_diagonal, batch_shape + (size,)).reshape(
                    (batch_count, size)
                )
                csr_values = off_2d.at[:, diag_positions].set(diag_2d)
            rhs_in = jnp.moveaxis(rhs.reshape((batch_count, size, rhs.shape[-1])), -1, 0)
        triangle: SparseTriangle = "upper" if is_upper else "lower"
        token = cusparse_ffi.analyze(
            csr_values,
            indptr,
            indices,
            partition=cuda_partition_key("cusparse_precond_trsv"),
            capacity=64,
            mode="triangular",
            triangle=triangle,
            unit_diagonal=unit_diagonal,
        )
        factored = cusparse_ffi.factorize(token, csr_values, pivot_tolerance=0.0)

        # This primitive's caller already owns AD and per-RHS finite evidence.
        # Only matrix/native status may be shared across folded vmapped RHS lanes.
        def solve_lane(
            lane: cusparse_ffi.CusparsePrecondToken, b: Array
        ) -> tuple[Array, Array]:
            x, (native_status, _) = cusparse_ffi._solve_raw(
                lane, b, op="non_transpose", pivot_tolerance=0.0
            )
            return x, jnp.where(lane.status != 0, lane.status, native_status)

        if batch_count == 1:
            sol_t, native_status = solve_lane(factored, rhs_in)
        else:
            sol_t, native_status = jax.vmap(solve_lane, in_axes=(0, 1), out_axes=(1, 0))(
                factored, rhs_in
            )
        sol_t, id_after = jax.lax.optimization_barrier((sol_t, factored.id))
        cusparse_ffi.release(dataclasses.replace(factored, id=id_after))
        if batch_count == 1:
            return sol_t.T.reshape(rhs.shape), native_status.reshape(batch_shape)
        return jnp.moveaxis(sol_t, 0, -1).reshape(rhs.shape), native_status.reshape(
            batch_shape
        )
    return _trsv_jax_body(
        indptr,
        indices,
        off_values,
        safe_diagonal,
        diag_positions,
        schedule,
        rhs,
        size=size,
        is_upper=is_upper,
        unit_diagonal=unit_diagonal,
        row_width=row_width,
    )


_sparse_trsv_p = jex_core.Primitive("phydrax_sparse_trsv")
_sparse_trsv_p.multiple_results = True
_sparse_trsv_p.def_impl(partial(dispatch.apply_primitive, _sparse_trsv_p))
_sparse_trsv_p.def_abstract_eval(_sparse_trsv_abstract)
mlir.register_lowering(
    _sparse_trsv_p,
    mlir.lower_fun(_trsv_jax_body, multiple_results=True),
)
mlir.register_lowering(
    _sparse_trsv_p,
    mlir.lower_fun(_trsv_cpu_body, multiple_results=True),
    platform="cpu",
)
mlir.register_lowering(
    _sparse_trsv_p,
    mlir.lower_fun(_trsv_cuda_body, multiple_results=True),
    platform="cuda",
)


def _sparse_trsv_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    **params: Any,
) -> tuple[tuple[Array, Array], tuple[int | None, int | None]]:
    indptr, indices, off_values, safe_diagonal, diag_positions, schedule, rhs = operands
    b_indptr, b_indices, b_off, b_diag, b_dpos, b_sched, b_rhs = axes
    if all(axis is None for axis in axes):
        value, status = _sparse_trsv_p.bind(*operands, **params)
        return (value, status), (None, None)
    if (
        b_indptr is not None
        or b_indices is not None
        or b_dpos is not None
        or b_sched is not None
    ):
        out = jax.vmap(
            lambda *xs: _trsv_jax_body(*xs, **params),
            in_axes=axes,
        )(*operands)
        return out, (0, 0)
    if b_off is None and b_diag is None and b_rhs is not None:
        moved_rhs = jnp.moveaxis(rhs, b_rhs, -1)
        folded_rhs = moved_rhs.reshape(
            moved_rhs.shape[:-2] + (moved_rhs.shape[-2] * moved_rhs.shape[-1],)
        )
        out_folded, status = _sparse_trsv_p.bind(
            indptr,
            indices,
            off_values,
            safe_diagonal,
            diag_positions,
            schedule,
            folded_rhs,
            **params,
        )
        out = jnp.moveaxis(out_folded.reshape(moved_rhs.shape), -1, 0)
        return (out, status), (0, None)
    axis_size = next(
        operand.shape[axis]
        for operand, axis in (
            (off_values, b_off),
            (safe_diagonal, b_diag),
            (rhs, b_rhs),
        )
        if axis is not None
    )
    off_b = (
        jnp.moveaxis(off_values, b_off, 0)
        if b_off is not None
        else jnp.broadcast_to(off_values[None], (axis_size, *off_values.shape))
    )
    diag_b = (
        jnp.moveaxis(safe_diagonal, b_diag, 0)
        if b_diag is not None
        else jnp.broadcast_to(safe_diagonal[None], (axis_size, *safe_diagonal.shape))
    )
    rhs_b = (
        jnp.moveaxis(rhs, b_rhs, 0)
        if b_rhs is not None
        else jnp.broadcast_to(rhs[None], (axis_size, *rhs.shape))
    )
    value, status = _sparse_trsv_p.bind(
        indptr,
        indices,
        off_b,
        diag_b,
        diag_positions,
        schedule,
        rhs_b,
        **params,
    )
    return (value, status), (0, 0)


batching.primitive_batchers[_sparse_trsv_p] = _sparse_trsv_batch


def _substitute_triangular_dispatched(
    analysis: SparseTriangularAnalysis,
    raw_values: Array,
    safe_diagonal: Array,
    rhs_accum: Array,
    accum_dtype: np.dtype,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> tuple[Array, Array]:
    """Platform-dispatched CSR triangular solve (CPU/CUDA/JAX) with arbitrary-order AD."""
    size = analysis.shape[0]
    if size == 0 or rhs_accum.shape[1] == 0:
        return jnp.zeros_like(rhs_accum), jnp.int32(SparseTriangularStatus.SUCCESS)
    base_values = jnp.conj(raw_values) if adjoint else raw_values
    zero_storage = jnp.zeros((), dtype=raw_values.dtype)
    raw_off = jnp.where(
        analysis.indices != analysis.row_indices, base_values, zero_storage
    ).astype(accum_dtype)
    trans_off = raw_off[analysis.transpose_value_positions]
    if transpose or adjoint:
        fwd_indptr = analysis.transpose_indptr
        fwd_indices = analysis.transpose_indices
        fwd_rows = analysis.transpose_row_indices
        fwd_off = trans_off
        fwd_diag_pos = analysis.transpose_diagonal_positions
        fwd_schedule = analysis.transpose_level_schedule
        fwd_row_width = analysis.transpose_row_width
        fwd_upper = analysis.triangle == "lower"
        tr_indptr = analysis.indptr
        tr_indices = analysis.indices
        tr_off = raw_off
        tr_diag_pos = analysis.diagonal_positions
        tr_schedule = analysis.level_schedule
        tr_row_width = analysis.row_width
        tr_upper = analysis.triangle == "upper"
    else:
        fwd_indptr = analysis.indptr
        fwd_indices = analysis.indices
        fwd_rows = analysis.row_indices
        fwd_off = raw_off
        fwd_diag_pos = analysis.diagonal_positions
        fwd_schedule = analysis.level_schedule
        fwd_row_width = analysis.row_width
        fwd_upper = analysis.triangle == "upper"
        tr_indptr = analysis.transpose_indptr
        tr_indices = analysis.transpose_indices
        tr_off = trans_off
        tr_diag_pos = analysis.transpose_diagonal_positions
        tr_schedule = analysis.transpose_level_schedule
        tr_row_width = analysis.transpose_row_width
        tr_upper = analysis.triangle == "lower"

    def matvec(x: Array) -> Array:
        diag_term = safe_diagonal[:, None] * x
        if fwd_off.size == 0:
            return diag_term
        off_term = jax.ops.segment_sum(
            fwd_off[:, None] * x[fwd_indices], fwd_rows, num_segments=size
        )
        return diag_term + off_term

    def solve_fwd(_matvec: object, b: Array) -> tuple[Array, Array]:
        value, status = _sparse_trsv_p.bind(
            fwd_indptr,
            fwd_indices,
            fwd_off,
            safe_diagonal,
            fwd_diag_pos,
            fwd_schedule,
            b,
            size=size,
            is_upper=fwd_upper,
            unit_diagonal=analysis.unit_diagonal,
            row_width=fwd_row_width,
        )
        return value, status

    def solve_t(_matvec: object, b: Array) -> tuple[Array, Array]:
        value, status = _sparse_trsv_p.bind(
            tr_indptr,
            tr_indices,
            tr_off,
            safe_diagonal,
            tr_diag_pos,
            tr_schedule,
            b,
            size=size,
            is_upper=tr_upper,
            unit_diagonal=analysis.unit_diagonal,
            row_width=tr_row_width,
        )
        return value, status

    return jax.lax.custom_linear_solve(
        matvec,
        rhs_accum,
        solve=solve_fwd,
        transpose_solve=solve_t,
        has_aux=True,
    )


def _substitute_triangular_levels(
    indices: Array,
    indptr: Array,
    off_values: Array,
    safe_diagonal: Array,
    schedule: Array,
    row_width: int,
    rhs_accum: Array,
    accum_dtype: np.dtype,
    /,
) -> Array:
    if schedule.shape[0] == 0:
        return jnp.zeros_like(rhs_accum)
    # Padding slots address one extra row with an empty CSR span, zero
    # right-hand side, and unit pivot; it absorbs their writes and is dropped.
    padded_indptr = jnp.concatenate((indptr, indptr[-1:]))
    padded_rhs = jnp.concatenate(
        (rhs_accum, jnp.zeros((1, rhs_accum.shape[1]), dtype=accum_dtype))
    )
    padded_diagonal = jnp.concatenate((safe_diagonal, jnp.ones((1,), dtype=accum_dtype)))
    initial = jnp.zeros_like(padded_rhs)
    offsets = jnp.arange(row_width, dtype=indptr.dtype)[:, None]
    zero_accum = jnp.zeros((), dtype=accum_dtype)

    def solve_block(step: Array, solution: Array) -> Array:
        block = schedule[step]
        entry_positions = padded_indptr[block][None, :] + offsets
        valid = entry_positions < padded_indptr[block + 1][None, :]
        safe_positions = jnp.where(valid, entry_positions, 0)
        columns = indices[safe_positions]
        products = (
            off_values[safe_positions].astype(accum_dtype)[..., None] * solution[columns]
        )
        row_sum = jnp.sum(jnp.where(valid[..., None], products, zero_accum), axis=0)
        candidate = (padded_rhs[block] - row_sum) / padded_diagonal[block][:, None]
        return solution.at[block].set(candidate)

    return jax.lax.fori_loop(0, schedule.shape[0], solve_block, initial)[:-1]


def solve_sparse_triangular(
    analysis: SparseTriangularAnalysis,
    values: ArrayLike,
    right_hand_side: ArrayLike,
    /,
    *,
    pivot_tolerance: float = 0.0,
    transpose: bool = False,
    adjoint: bool = False,
    accumulation_dtype: DTypeLike | None = None,
) -> SparseTriangularSolveResult:
    """Substitute one level-scheduled block of independent rows per step.

    Each row reduces its fixed-capacity CSR entries in stored column order, so
    the block width chosen by the analysis never changes the arithmetic.
    """
    if not isinstance(analysis, SparseTriangularAnalysis):
        raise TypeError("analysis must be SparseTriangularAnalysis.")
    tolerance = float(pivot_tolerance)
    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("pivot_tolerance must be finite and non-negative.")
    values_ = jnp.asarray(values)
    if values_.shape != analysis.indices.shape:
        raise ValueError("values must match the analyzed CSR nonzero pattern.")
    rhs = jnp.asarray(right_hand_side)
    vector_input = rhs.ndim == 1
    if vector_input:
        rhs = rhs[:, None]
    if rhs.ndim != 2 or rhs.shape[0] != analysis.shape[0]:
        raise ValueError("right_hand_side must have shape (n,) or (n, k).")
    storage_dtype = values_.dtype
    accum_dtype, output_dtype = _resolve_triangular_accumulation_dtype(
        storage_dtype, rhs.dtype, accumulation_dtype
    )
    raw_values = values_
    (
        indices,
        indptr,
        rows,
        values_,
        diagonal_positions,
        schedule,
        number_levels,
        row_width,
    ) = _oriented_triangular_view(analysis, values_, transpose=transpose, adjoint=adjoint)
    safe_diagonal_positions = jnp.maximum(diagonal_positions, 0)
    diagonal = (
        jnp.ones((analysis.shape[0],), dtype=storage_dtype)
        if analysis.unit_diagonal
        else values_[safe_diagonal_positions]
    )
    accum_real_dtype = np.dtype(jnp.finfo(accum_dtype).dtype)
    diagonal_abs = jnp.abs(diagonal).astype(accum_real_dtype)
    tolerance_value = jnp.asarray(tolerance, dtype=accum_real_dtype)
    valid_pivot = jnp.isfinite(diagonal) & (diagonal_abs > tolerance_value)
    safe_diagonal = jnp.where(
        valid_pivot,
        diagonal.astype(accum_dtype),
        jnp.ones((analysis.shape[0],), dtype=accum_dtype),
    )
    rhs_accum = rhs.astype(accum_dtype)
    if accum_dtype in _NATIVE_TRSV_DTYPES and (
        sparse_cpu_ffi_available() or _cusparse_precond_available()
    ):
        solution_accum, solver_status = _substitute_triangular_dispatched(
            analysis,
            raw_values,
            safe_diagonal,
            rhs_accum,
            accum_dtype,
            transpose=transpose,
            adjoint=adjoint,
        )
    else:
        solver_status = jnp.int32(SparseTriangularStatus.SUCCESS)
        entry_positions = jnp.arange(values_.size, dtype=diagonal_positions.dtype)
        off_diagonal = (
            jnp.ones(values_.shape, dtype=jnp.bool_)
            if analysis.unit_diagonal
            else entry_positions != safe_diagonal_positions[rows]
        )
        off_values = jnp.where(off_diagonal, values_, jnp.zeros((), dtype=storage_dtype))
        solution_accum = _substitute_triangular_levels(
            indices,
            indptr,
            off_values,
            safe_diagonal,
            schedule,
            row_width,
            rhs_accum,
            accum_dtype,
        )
    solution = solution_accum.astype(output_dtype)
    finite = (
        jnp.all(jnp.isfinite(solution_accum))
        & jnp.all(jnp.isfinite(solution))
        & jnp.all(jnp.isfinite(values_))
        & jnp.all(jnp.isfinite(rhs))
    )
    zero_pivot = jnp.all(jnp.isfinite(diagonal)) & jnp.any(
        diagonal_abs <= tolerance_value
    )
    status = jnp.where(
        ~finite,
        int(SparseTriangularStatus.NONFINITE),
        jnp.where(
            zero_pivot,
            int(SparseTriangularStatus.ZERO_PIVOT),
            solver_status,
        ),
    ).astype(jnp.int32)
    minimum_pivot = (
        jnp.asarray(jnp.inf, dtype=diagonal.real.dtype)
        if analysis.shape[0] == 0
        else jnp.min(jnp.abs(diagonal))
    )
    result_value = solution[:, 0] if vector_input else solution
    return SparseTriangularSolveResult(
        value=result_value,
        status=status,
        diagnostics=SparseTriangularSolveDiagnostics(
            minimum_pivot=minimum_pivot,
            finite=finite,
            level_count=jnp.asarray(number_levels, dtype=jnp.int32),
            right_hand_sides=jnp.asarray(rhs.shape[1], dtype=jnp.int32),
        ),
    )


__all__ = [
    "SparseTriangle",
    "SparseTriangularAnalysis",
    "SparseTriangularFactor",
    "SparseTriangularSolveDiagnostics",
    "SparseTriangularSolveResult",
    "SparseTriangularStatus",
    "analyze_sparse_triangular",
    "solve_sparse_triangular",
]
