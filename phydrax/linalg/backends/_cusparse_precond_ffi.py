#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""JAX FFI wrapper for the native CUDA cuSPARSE preconditioner/triangular component."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import lru_cache
from math import isfinite, prod
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.custom_batching import custom_vmap, sequential_vmap

from ..._cuda_native import (
    load_cuda_component,
    release_cuda_entries,
    release_cuda_partition,
)
from ..._strict import StrictModule
from ...typing import parse
from .._sparse_contract import SparseStorage
from .._sparse_factorizations import (
    SparseFactorizationPolicy,
    SparseFactorizationStatus,
)
from .._sparse_triangular import SparseTriangle, SparseTriangularStatus


type CusparsePrecondMode = Literal["ilu0", "ic0", "triangular"]
type CusparseSolveOp = Literal["non_transpose", "transpose", "conjugate_transpose"]
type Config = tuple[int, int, int, int, int]
type Analyze = Callable[[Array, Array, Array], tuple[Array, Array]]
type Factor = Callable[[Array, Array, Array, Array], tuple[Array, Array, Array, Array]]
type Solve = Callable[[Array, Array, Array, Array, Array], tuple[Array, Array, Array]]

_SUPPORTED_DTYPES = (
    jnp.dtype(jnp.float32),
    jnp.dtype(jnp.float64),
    jnp.dtype(jnp.complex64),
    jnp.dtype(jnp.complex128),
)


@final
class CusparsePrecondToken(StrictModule):
    """A rebuildable, immutable cuSPARSE preconditioner or triangular solve state.

    ``id`` is a bounded native memo hint. ``values`` always retains the original
    matrix values so LRU eviction can rebuild ILU(0)/IC(0) factors transparently;
    ``factor_values`` holds the most recent factorized values (or triangular
    values in triangular mode).
    """

    id: Array
    values: Array
    factor_values: Array
    offsets: Array
    columns: Array
    status: Array
    native_rebuilds: Array
    phase: Literal["analyzed", "factorized"] = eqx.field(static=True)
    mode: CusparsePrecondMode = eqx.field(static=True)
    triangle: SparseTriangle = eqx.field(static=True)
    unit_diagonal: bool = eqx.field(static=True)
    dtype: np.dtype = eqx.field(static=True)
    n: int = eqx.field(static=True)
    nnz: int = eqx.field(static=True)
    config: Config = eqx.field(static=True)


def _mode_code(mode: CusparsePrecondMode, /) -> int:
    match mode:
        case "ilu0":
            return 0
        case "ic0":
            return 1
        case "triangular":
            return 2
        case _ as unreachable:
            assert_never(unreachable)


def _triangle_code(triangle: SparseTriangle, /) -> int:
    match triangle:
        case "lower":
            return 0
        case "upper":
            return 1
        case _ as unreachable:
            assert_never(unreachable)


def _op_code(op: CusparseSolveOp, /) -> int:
    match op:
        case "non_transpose":
            return 0
        case "transpose":
            return 1
        case "conjugate_transpose":
            return 2
        case _ as unreachable:
            assert_never(unreachable)


def _suffix(dtype: np.dtype, /) -> str:
    if dtype == jnp.dtype(jnp.float32):
        return "f32"
    if dtype == jnp.dtype(jnp.float64):
        return "f64"
    if dtype == jnp.dtype(jnp.complex64):
        return "c64"
    if dtype == jnp.dtype(jnp.complex128):
        return "c128"
    raise ValueError(
        f"cuSPARSE precond supports float32/float64/complex64/complex128, not {dtype}."
    )


def cusparse_precond_admits(
    storage: SparseStorage,
    /,
    *,
    policy: SparseFactorizationPolicy | None = None,
    mode: CusparsePrecondMode | None = None,
    fill_level: int | None = 0,
    drop_tolerance: float = 0.0,
    maximum_fill_per_row: int | None = None,
    allow_pivot_replacement: bool = False,
    pivot_tolerance: float = 0.0,
    diagonal_shift: float = 0.0,
) -> bool:
    """Return whether ``storage`` (and optional policy) is admitted by cuSPARSE.

    Enforces sorted canonical square 32-bit CSR (`int32`) with values in
    ``float32``/``float64``/``complex64``/``complex128``. For incomplete
    factorization modes (`ilu0`/`ic0` or whenever ``policy`` is supplied),
    additionally enforces ``fill_level == 0``, ``drop_tolerance == 0.0``,
    ``maximum_fill_per_row is None``, ``allow_pivot_replacement == False``,
    ``pivot_tolerance == 0.0``, and ``diagonal_shift == 0.0``.
    """
    if not isinstance(storage, SparseStorage):
        raise TypeError("storage must be a SparseStorage.")
    if policy is not None and not isinstance(policy, SparseFactorizationPolicy):
        raise TypeError("policy must be a SparseFactorizationPolicy or None.")
    parsed_mode = None if mode is None else parse(mode, CusparsePrecondMode, "mode")
    if (
        storage.format != "csr"
        or not storage.canonical
        or not storage.sorted_indices
        or storage.index_width != 32
        or storage.indices.dtype != jnp.dtype(jnp.int32)
        or storage.indptr.dtype != jnp.dtype(jnp.int32)
        or storage.values.dtype not in _SUPPORTED_DTYPES
        or storage.shape[0] != storage.shape[1]
        or storage.shape[0] < 1
    ):
        return False
    batch_size = prod(storage.batch_shape) if storage.batch_shape else 1
    max_i32 = np.iinfo(np.int32).max
    if (
        batch_size < 1
        or storage.shape[0] * batch_size > max_i32
        or storage.nnz * batch_size > max_i32
    ):
        return False
    if parsed_mode == "triangular":
        if policy is not None:
            return False
        tol = float(pivot_tolerance)
        return isfinite(tol) and tol >= 0.0
    if policy is not None:
        if parsed_mode == "ic0" and policy.kind == "lu":
            return False
        if parsed_mode == "ilu0" and policy.kind == "cholesky":
            return False
        return (
            policy.fill_level == 0
            and policy.drop_tolerance == 0.0
            and policy.maximum_fill_per_row is None
            and not policy.allow_pivot_replacement
            and policy.pivot_tolerance == 0.0
            and policy.diagonal_shift == 0.0
        )
    return (
        fill_level == 0
        and drop_tolerance == 0.0
        and maximum_fill_per_row is None
        and not allow_pivot_replacement
        and pivot_tolerance == 0.0
        and diagonal_shift == 0.0
    )


def _attributes(config: Config, /) -> dict[str, np.int64]:
    return {
        key: np.int64(value)
        for key, value in zip(
            ("partition", "capacity", "mode", "triangle", "unit_diagonal"),
            config,
            strict=True,
        )
    }


def _structure_fingerprint(offsets: Array, columns: Array, /) -> Array:
    off_weights = jnp.arange(offsets.shape[0], dtype=jnp.uint32) * jnp.uint32(
        2654435761
    ) + jnp.uint32(0x9E3779B9)
    col_weights = jnp.arange(columns.shape[0], dtype=jnp.uint32) * jnp.uint32(
        2246822519
    ) + jnp.uint32(0x85EBCA6B)
    return jnp.stack(
        (
            jnp.sum(
                (offsets.astype(jnp.uint32) + jnp.uint32(1)) * off_weights,
                dtype=jnp.uint32,
            ),
            jnp.sum(
                (columns.astype(jnp.uint32) + jnp.uint32(1)) * col_weights,
                dtype=jnp.uint32,
            ),
        )
    )


def _count_spec() -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct((1,), jnp.int32)


def _call(
    operation: str,
    dtype: np.dtype,
    results: tuple[jax.ShapeDtypeStruct, ...],
    operands: tuple[Array, ...],
    config: Config,
    /,
    *,
    effect: bool,
    batch: int | None = None,
    op_code: int | None = None,
) -> tuple[Array, ...]:
    # Loading is deliberately before ffi_call construction, including tracing.
    load_cuda_component("cusparse_precond")
    attributes = _attributes(config)
    if batch is not None:
        attributes["batch"] = np.int64(batch)
    if op_code is not None:
        attributes["op"] = np.int64(op_code)
    return tuple(
        jax.ffi.ffi_call(
            f"phydrax_cusparse_precond_{operation}_{_suffix(dtype)}",
            results,
            has_side_effect=effect,
        )(*operands, **attributes)
    )


def _triangular_pivot_guard(
    offsets: Array,
    columns: Array,
    values: Array,
    /,
    *,
    unit_diagonal: bool,
    pivot_tolerance: float,
) -> tuple[Array, Array]:
    """Return ``(safe_values, zero_pivot)`` for triangular SpSV without div-by-zero."""
    if unit_diagonal:
        return values, jnp.asarray(False, dtype=jnp.bool_)
    n = offsets.shape[0] - 1
    nnz = columns.shape[0]
    if nnz == 0:
        return values, jnp.asarray(n > 0, dtype=jnp.bool_)
    rows = jnp.repeat(
        jnp.arange(n, dtype=jnp.int32),
        jnp.diff(offsets),
        total_repeat_length=nnz,
    )
    is_diag = rows == columns
    diag_counts = jnp.zeros((n,), dtype=jnp.int32).at[rows].add(is_diag.astype(jnp.int32))
    missing_diag = jnp.any(diag_counts == jnp.int32(0))
    real_dtype = np.dtype(jnp.finfo(values.dtype).dtype)
    tol = jnp.asarray(pivot_tolerance, dtype=real_dtype)
    diag_mag = jnp.abs(values)
    bad_diag = is_diag & ((~jnp.isfinite(values)) | (diag_mag <= tol))
    zero_pivot = missing_diag | jnp.any(
        is_diag & jnp.isfinite(values) & (diag_mag <= tol)
    )
    safe_values = jnp.where(bad_diag, jnp.ones((), dtype=values.dtype), values)
    return safe_values, zero_pivot


@lru_cache(maxsize=256)
def _make_analyze(config: Config) -> Analyze:
    @sequential_vmap
    def analyze_id(values: Array, offsets: Array, columns: Array) -> tuple[Array, Array]:
        fingerprint = _structure_fingerprint(offsets, columns)
        token_id, status = _call(
            "analyze",
            values.dtype,
            (_count_spec(), _count_spec()),
            (values, offsets, columns, fingerprint),
            config,
            effect=True,
            batch=1,
        )
        return token_id, status

    return analyze_id


@lru_cache(maxsize=256)
def _make_factor(config: Config) -> Factor:
    @sequential_vmap
    def factor_id(
        token_id: Array, offsets: Array, columns: Array, values: Array
    ) -> tuple[Array, Array, Array, Array]:
        fingerprint = _structure_fingerprint(offsets, columns)
        out_id, factor_values, status, rebuilt = _call(
            "factor",
            values.dtype,
            (
                _count_spec(),
                jax.ShapeDtypeStruct(values.shape, values.dtype),
                _count_spec(),
                _count_spec(),
            ),
            (token_id, offsets, columns, fingerprint, values),
            config,
            effect=True,
        )
        return out_id, factor_values, status, rebuilt

    return factor_id


@lru_cache(maxsize=256)
def _make_solve(config: Config, op_code: int) -> Solve:
    @custom_vmap
    def solve_id(
        token_id: Array, offsets: Array, columns: Array, values: Array, rhs: Array
    ) -> tuple[Array, Array, Array]:
        fingerprint = _structure_fingerprint(offsets, columns)
        value, status, rebuilt = _call(
            "solve",
            values.dtype,
            (
                jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                _count_spec(),
                _count_spec(),
            ),
            (token_id, offsets, columns, fingerprint, values, rhs),
            config,
            effect=False,
            op_code=op_code,
        )
        return value, status, rebuilt

    @solve_id.def_vmap
    def rule(
        axis_size: int,
        batched: tuple[bool, ...],
        token_id: Array,
        offsets: Array,
        columns: Array,
        values: Array,
        rhs: Array,
    ) -> tuple[tuple[Array, Array, Array], tuple[bool, bool, bool]]:
        rhs = rhs if batched[4] else jnp.broadcast_to(rhs, (axis_size,) + rhs.shape)
        if not batched[0]:
            if batched[3] or batched[1] or batched[2]:
                raise ValueError(
                    "cuSPARSE precond solve refuses an unbatched token with batched "
                    "values or pattern; vmap(analyze) first."
                )
            value, status, rebuilt = solve_id(token_id, offsets, columns, values, rhs)
            return (value, status, rebuilt), (True, False, False)

        # cuSPARSE reports one pivot/status per matrix. Combining distinct
        # factors into a block diagonal system would erase healthy lanes.
        def solve_lane(i: Array) -> tuple[Array, Array, Array]:
            return solve_id(
                token_id[i],
                offsets[i] if batched[1] else offsets,
                columns[i] if batched[2] else columns,
                values[i] if batched[3] else values,
                rhs[i],
            )

        return lax.map(solve_lane, jnp.arange(axis_size, dtype=jnp.int32)), (
            True,
            True,
            True,
        )

    return solve_id


@lru_cache(maxsize=256)
def _make_analyze_ad(
    config: Config,
    mode: CusparsePrecondMode,
    triangle: SparseTriangle,
    unit_diagonal: bool,
) -> Callable[[Array, Array, Array], CusparsePrecondToken]:
    @jax.custom_jvp
    def analyze_ad(values: Array, offsets: Array, columns: Array) -> CusparsePrecondToken:
        n, nnz = offsets.shape[-1] - 1, columns.shape[-1]
        token_id, status = _make_analyze(config)(values, offsets, columns)
        return CusparsePrecondToken(
            id=token_id,
            values=values,
            factor_values=values,
            offsets=offsets,
            columns=columns,
            status=status,
            native_rebuilds=jnp.zeros_like(token_id),
            phase="analyzed",
            mode=mode,
            triangle=triangle,
            unit_diagonal=unit_diagonal,
            dtype=values.dtype,
            n=n,
            nnz=nnz,
            config=config,
        )

    @analyze_ad.defjvp
    def rule(
        primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]
    ) -> tuple[CusparsePrecondToken, CusparsePrecondToken]:
        token = analyze_ad(*primals)
        factor_tangent = (
            tangents[0] if mode == "triangular" else jnp.zeros_like(tangents[0])
        )
        tangent = dataclasses.replace(
            token,
            values=tangents[0],
            factor_values=factor_tangent,
            id=np.zeros(token.id.shape, jax.dtypes.float0),
            offsets=np.zeros(token.offsets.shape, jax.dtypes.float0),
            columns=np.zeros(token.columns.shape, jax.dtypes.float0),
            status=np.zeros(token.status.shape, jax.dtypes.float0),
            native_rebuilds=np.zeros(token.native_rebuilds.shape, jax.dtypes.float0),
        )
        return token, tangent

    return analyze_ad


def analyze(
    values: Array,
    offsets: Array,
    columns: Array,
    /,
    *,
    partition: int,
    capacity: int,
    mode: CusparsePrecondMode = "ilu0",
    triangle: SparseTriangle = "lower",
    unit_diagonal: bool = False,
) -> CusparsePrecondToken:
    """Perform symbolic analysis for ILU(0), IC(0), or triangular SpSV."""
    mode = parse(mode, CusparsePrecondMode, "mode")
    triangle = parse(triangle, SparseTriangle, "triangle")
    if not isinstance(unit_diagonal, bool):
        raise TypeError("unit_diagonal must be a bool.")
    if type(partition) is not int or partition <= 0:
        raise ValueError("cuSPARSE precond partition must be a positive integer.")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("cuSPARSE precond capacity must be a positive integer.")
    if mode in ("ilu0", "ic0") and (triangle != "lower" or unit_diagonal):
        raise ValueError(
            "cuSPARSE precond ILU(0)/IC(0) require triangle='lower' and unit_diagonal=False."
        )
    if values.ndim < 1 or offsets.ndim < 1 or columns.ndim < 1:
        raise ValueError(
            "cuSPARSE precond values, offsets, and columns must be at least 1D."
        )
    if offsets.dtype != jnp.int32 or columns.dtype != jnp.int32:
        raise ValueError("cuSPARSE precond offsets and columns must have int32 dtype.")
    if offsets.shape[-1] < 2:
        raise ValueError(
            "cuSPARSE precond offsets must have trailing length >= 2 (n >= 1)."
        )
    if values.shape[-1] != columns.shape[-1]:
        raise ValueError(
            "cuSPARSE precond values and columns must agree on trailing nnz length."
        )
    batch_shape = values.shape[:-1]
    if (offsets.ndim > 1 and offsets.shape[:-1] != batch_shape) or (
        columns.ndim > 1 and columns.shape[:-1] != batch_shape
    ):
        raise ValueError(
            "cuSPARSE precond offsets and columns batch shapes must be empty or match values."
        )
    n = offsets.shape[-1] - 1
    nnz = columns.shape[-1]
    batch_size = prod(batch_shape) if batch_shape else 1
    max_i32 = np.iinfo(np.int32).max
    if batch_size < 1 or n > max_i32 or nnz > max_i32:
        raise ValueError(
            "cuSPARSE precond CSR dimensions must fit int32 and batches must be nonempty."
        )
    _suffix(values.dtype)
    load_cuda_component("cusparse_precond")
    config: Config = (
        partition,
        capacity,
        _mode_code(mode),
        _triangle_code(triangle),
        1 if unit_diagonal else 0,
    )
    analyze_lane = _make_analyze_ad(config, mode, triangle, unit_diagonal)
    axes = (0, 0 if offsets.ndim > 1 else None, 0 if columns.ndim > 1 else None)
    for _ in batch_shape:
        analyze_lane = jax.vmap(analyze_lane, in_axes=axes)
    return analyze_lane(values, offsets, columns)


def _require_factorized(token: CusparsePrecondToken, operation: str, /) -> None:
    if token.phase != "factorized":
        raise ValueError(
            f"cuSPARSE precond {operation} requires a factorized token; call factorize first."
        )


def _nonfinite_status(mode: CusparsePrecondMode, /) -> int:
    if mode == "triangular":
        return SparseTriangularStatus.NONFINITE.value
    return SparseFactorizationStatus.NONFINITE.value


def _zero_pivot_status(mode: CusparsePrecondMode, /) -> int:
    match mode:
        case "triangular":
            return SparseTriangularStatus.ZERO_PIVOT.value
        case "ic0":
            return SparseFactorizationStatus.NONPOSITIVE_PIVOT.value
        case "ilu0":
            return SparseFactorizationStatus.ZERO_PIVOT.value
        case _ as unreachable:
            assert_never(unreachable)


@lru_cache(maxsize=256)
def _make_factor_ad(
    mode: CusparsePrecondMode, pivot_tolerance: float
) -> Callable[[CusparsePrecondToken, Array], CusparsePrecondToken]:
    @jax.custom_jvp
    def factor_ad(token: CusparsePrecondToken, values: Array) -> CusparsePrecondToken:
        factor_fn = _make_factor(token.config)
        if mode == "triangular":
            safe_values, tri_zero = _triangular_pivot_guard(
                token.offsets,
                token.columns,
                values,
                unit_diagonal=token.unit_diagonal,
                pivot_tolerance=pivot_tolerance,
            )
        else:
            safe_values = values
            tri_zero = jnp.asarray(False, dtype=jnp.bool_)
        token_id, factor_values, raw_status, rebuilt = factor_fn(
            token.id, token.offsets, token.columns, safe_values
        )
        input_finite = jnp.all(jnp.isfinite(values))
        output_finite = jnp.all(jnp.isfinite(factor_values))
        nonfinite_code = jnp.asarray(_nonfinite_status(mode), dtype=jnp.int32)
        zero_code = jnp.asarray(_zero_pivot_status(mode), dtype=jnp.int32)
        zero = jnp.int32(0)
        status = jnp.where(
            ~input_finite,
            nonfinite_code,
            jnp.where(
                raw_status != zero,
                raw_status,
                jnp.where(
                    tri_zero,
                    zero_code,
                    jnp.where(~output_finite, nonfinite_code, zero),
                ),
            ),
        ).astype(jnp.int32)
        return dataclasses.replace(
            token,
            id=token_id,
            values=values,
            factor_values=factor_values,
            status=status,
            native_rebuilds=rebuilt,
            phase="factorized",
        )

    @factor_ad.defjvp
    def rule(
        primals: tuple[CusparsePrecondToken, Array],
        tangents: tuple[CusparsePrecondToken, Array],
    ) -> tuple[CusparsePrecondToken, CusparsePrecondToken]:
        out = factor_ad(*primals)
        factor_tangent = (
            tangents[1] if mode == "triangular" else jnp.zeros_like(tangents[1])
        )
        return out, dataclasses.replace(
            tangents[0],
            values=tangents[1],
            factor_values=factor_tangent,
            phase="factorized",
            status=np.zeros(out.status.shape, jax.dtypes.float0),
            native_rebuilds=np.zeros(out.native_rebuilds.shape, jax.dtypes.float0),
        )

    return factor_ad


def factorize(
    token: CusparsePrecondToken,
    values: Array,
    /,
    *,
    pivot_tolerance: float = 0.0,
) -> CusparsePrecondToken:
    """Compute numeric ILU(0)/IC(0) factors or bind triangular values.

    In ``"triangular"`` mode, tangents propagate through the bound matrix
    values. In ``"ilu0"`` and ``"ic0"`` modes, the computed incomplete factors
    are treated as fixed preconditioner constants (zero factor tangent /
    ``stop_gradient`` semantics) rather than differentiating the incomplete
    factorization itself.
    """
    if not isinstance(token, CusparsePrecondToken):
        raise TypeError("token must be a CusparsePrecondToken.")
    tolerance = float(pivot_tolerance)
    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("pivot_tolerance must be finite and non-negative.")
    if token.mode != "triangular" and tolerance != 0.0:
        raise ValueError("cuSPARSE precond ILU(0)/IC(0) require pivot_tolerance == 0.0.")
    if values.dtype != token.dtype or values.shape != token.values.shape:
        raise ValueError(
            "cuSPARSE precond numeric values must match the token dtype and shape."
        )
    factor_lane = _make_factor_ad(token.mode, tolerance)
    for _ in token.id.shape[:-1]:
        factor_lane = jax.vmap(factor_lane)
    return factor_lane(token, values)


def _csr_triangular_matvec(
    offsets: Array,
    columns: Array,
    values: Array,
    vec: Array,
    /,
    *,
    triangle: SparseTriangle,
    unit_diagonal: bool,
    op: CusparseSolveOp,
) -> Array:
    """Apply ``op(T) @ vec`` for a CSR triangular matrix ``T``."""
    n_total = offsets.shape[0] - 1
    nnz_total = columns.shape[0]
    if nnz_total == 0:
        return vec if unit_diagonal else jnp.zeros_like(vec)
    rows = jnp.repeat(
        jnp.arange(n_total, dtype=jnp.int32),
        jnp.diff(offsets),
        total_repeat_length=nnz_total,
    )
    if triangle == "lower":
        mask = (columns < rows) if unit_diagonal else (columns <= rows)
    else:
        mask = (columns > rows) if unit_diagonal else (columns >= rows)
    active = jnp.where(mask, values, jnp.zeros((), dtype=values.dtype))
    active = active.reshape((1,) * (vec.ndim - 1) + (nnz_total,))
    match op:
        case "non_transpose":
            out = (
                jnp.zeros_like(vec)
                .at[..., rows]
                .add(active * jnp.take(vec, columns, axis=-1))
            )
        case "transpose":
            out = (
                jnp.zeros_like(vec)
                .at[..., columns]
                .add(active * jnp.take(vec, rows, axis=-1))
            )
        case "conjugate_transpose":
            out = (
                jnp.zeros_like(vec)
                .at[..., columns]
                .add(jnp.conj(active) * jnp.take(vec, rows, axis=-1))
            )
        case _ as unreachable:
            assert_never(unreachable)
    if unit_diagonal:
        out = out + vec
    return out


def _matvec(token: CusparsePrecondToken, vec: Array, op: CusparseSolveOp, /) -> Array:
    """Apply the exact linear operator inverted by ``solve(token, rhs, op=op)``."""
    offsets, columns = token.offsets, token.columns
    match token.mode:
        case "triangular":
            return _csr_triangular_matvec(
                offsets,
                columns,
                token.values.reshape(-1),
                vec,
                triangle=token.triangle,
                unit_diagonal=token.unit_diagonal,
                op=op,
            )
        case "ilu0":
            factors = token.factor_values.reshape(-1)
            match op:
                case "non_transpose":
                    ux = _csr_triangular_matvec(
                        offsets,
                        columns,
                        factors,
                        vec,
                        triangle="upper",
                        unit_diagonal=False,
                        op="non_transpose",
                    )
                    return _csr_triangular_matvec(
                        offsets,
                        columns,
                        factors,
                        ux,
                        triangle="lower",
                        unit_diagonal=True,
                        op="non_transpose",
                    )
                case "transpose" | "conjugate_transpose":
                    lx = _csr_triangular_matvec(
                        offsets,
                        columns,
                        factors,
                        vec,
                        triangle="lower",
                        unit_diagonal=True,
                        op=op,
                    )
                    return _csr_triangular_matvec(
                        offsets,
                        columns,
                        factors,
                        lx,
                        triangle="upper",
                        unit_diagonal=False,
                        op=op,
                    )
                case _ as unreachable:
                    assert_never(unreachable)
        case "ic0":
            factors = token.factor_values.reshape(-1)
            is_complex = jnp.issubdtype(token.dtype, jnp.complexfloating)
            if op == "transpose" and is_complex:
                # (L L^H)^T x = conj(L (L^H conj(x))).
                conj_vec = jnp.conj(vec)
                lh_x = _csr_triangular_matvec(
                    offsets,
                    columns,
                    factors,
                    conj_vec,
                    triangle="lower",
                    unit_diagonal=False,
                    op="conjugate_transpose",
                )
                l_lh_x = _csr_triangular_matvec(
                    offsets,
                    columns,
                    factors,
                    lh_x,
                    triangle="lower",
                    unit_diagonal=False,
                    op="non_transpose",
                )
                return jnp.conj(l_lh_x)
            lh_x = _csr_triangular_matvec(
                offsets,
                columns,
                factors,
                vec,
                triangle="lower",
                unit_diagonal=False,
                op="conjugate_transpose",
            )
            return _csr_triangular_matvec(
                offsets,
                columns,
                factors,
                lh_x,
                triangle="lower",
                unit_diagonal=False,
                op="non_transpose",
            )
        case _ as unreachable:
            assert_never(unreachable)


def _solve_raw(
    token: CusparsePrecondToken,
    rhs: Array,
    /,
    *,
    op: CusparseSolveOp,
    pivot_tolerance: float,
) -> tuple[Array, tuple[Array, Array]]:
    if rhs.size == 0:
        status = jnp.zeros_like(token.status)
        return jnp.zeros_like(rhs), (status, status)
    solve_id = _make_solve(token.config, _op_code(op))
    if token.mode == "triangular":
        safe_values, _ = _triangular_pivot_guard(
            token.offsets,
            token.columns,
            token.values,
            unit_diagonal=token.unit_diagonal,
            pivot_tolerance=pivot_tolerance,
        )
    else:
        safe_values = token.values
    value, status, rebuilt = solve_id(
        token.id, token.offsets, token.columns, safe_values, rhs
    )
    return value, (status, rebuilt)


def _solve_oriented(
    token: CusparsePrecondToken,
    rhs: Array,
    /,
    *,
    op: CusparseSolveOp,
    pivot_tolerance: float,
) -> tuple[Array, tuple[Array, Array]]:
    is_complex = jnp.issubdtype(token.dtype, jnp.complexfloating)
    if token.mode == "ic0":
        if op == "transpose" and is_complex:
            solution, aux = _solve_raw(
                token, jnp.conj(rhs), op="non_transpose", pivot_tolerance=pivot_tolerance
            )
            return jnp.conj(solution), aux
        return _solve_raw(token, rhs, op="non_transpose", pivot_tolerance=pivot_tolerance)
    return _solve_raw(token, rhs, op=op, pivot_tolerance=pivot_tolerance)


def _solve_algebraic_transpose(
    token: CusparsePrecondToken,
    rhs: Array,
    /,
    *,
    op: CusparseSolveOp,
    pivot_tolerance: float,
) -> tuple[Array, tuple[Array, Array]]:
    """Solve ``M^T x = rhs`` for the linear operator ``M`` inverted by ``op``."""
    is_complex = jnp.issubdtype(token.dtype, jnp.complexfloating)
    if token.mode == "ic0":
        # M = L L^H (op in non_transpose/conjugate_transpose) -> M^T = conj(L L^H).
        # M = (L L^H)^T (op == transpose) -> M^T = L L^H.
        if op == "transpose" or not is_complex:
            return _solve_raw(
                token, rhs, op="non_transpose", pivot_tolerance=pivot_tolerance
            )
        solution, aux = _solve_raw(
            token, jnp.conj(rhs), op="non_transpose", pivot_tolerance=pivot_tolerance
        )
        return jnp.conj(solution), aux
    match op:
        case "non_transpose":
            return _solve_raw(token, rhs, op="transpose", pivot_tolerance=pivot_tolerance)
        case "transpose":
            return _solve_raw(
                token, rhs, op="non_transpose", pivot_tolerance=pivot_tolerance
            )
        case "conjugate_transpose":
            if is_complex:
                solution, aux = _solve_raw(
                    token,
                    jnp.conj(rhs),
                    op="non_transpose",
                    pivot_tolerance=pivot_tolerance,
                )
                return jnp.conj(solution), aux
            return _solve_raw(
                token, rhs, op="non_transpose", pivot_tolerance=pivot_tolerance
            )
        case _ as unreachable:
            assert_never(unreachable)


def solve(
    token: CusparsePrecondToken,
    rhs: Array,
    /,
    *,
    op: CusparseSolveOp = "non_transpose",
    pivot_tolerance: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Solve with a factorized cuSPARSE preconditioner or triangular factor.

    Uses ``jax.lax.custom_linear_solve`` so forward-mode and reverse-mode
    derivatives reuse the cuSPARSE triangular solves without refactoring.
    In ``"triangular"`` mode, derivatives are exact with respect to both the
    matrix values and ``rhs``. In ``"ilu0"`` and ``"ic0"`` modes, derivatives
    are exact with respect to ``rhs`` while treating the incomplete factors as
    fixed preconditioner constants (``stop_gradient`` on the factor values
    rather than differentiating the incomplete factorization itself).
    Returns ``(solution, status, native_rebuilds)``.
    """
    if not isinstance(token, CusparsePrecondToken):
        raise TypeError("token must be a CusparsePrecondToken.")
    _require_factorized(token, "solve")
    op = parse(op, CusparseSolveOp, "op")
    tolerance = float(pivot_tolerance)
    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("pivot_tolerance must be finite and non-negative.")
    if token.mode != "triangular" and tolerance != 0.0:
        raise ValueError("cuSPARSE precond ILU(0)/IC(0) require pivot_tolerance == 0.0.")
    if rhs.ndim == 0 or rhs.dtype != token.dtype or rhs.shape[-1] != token.n:
        raise ValueError(
            "cuSPARSE precond rhs must match the token dtype and trailing dimension."
        )
    batch_shape = token.id.shape[:-1]
    if batch_shape:
        axis = rhs.ndim - len(batch_shape) - 1
        if axis < 0 or rhs.shape[axis:-1] != batch_shape:
            raise ValueError(
                f"cuSPARSE precond batch solve expects trailing shape {(*batch_shape, token.n)}, got {rhs.shape}."
            )
        return jax.vmap(
            lambda lane, b: solve(lane, b, op=op, pivot_tolerance=tolerance),
            in_axes=(0, axis),
            out_axes=(axis, 0, 0),
        )(token, rhs)

    stopped = lax.stop_gradient(token)

    def matvec(value: Array) -> Array:
        return _matvec(token, value, op)

    def solve_fn(
        _matvec: Callable[[Array], Array], value: Array
    ) -> tuple[Array, tuple[Array, Array]]:
        return _solve_oriented(stopped, value, op=op, pivot_tolerance=tolerance)

    def transpose_solve_fn(
        _matvec: Callable[[Array], Array], value: Array
    ) -> tuple[Array, tuple[Array, Array]]:
        return _solve_algebraic_transpose(
            stopped, value, op=op, pivot_tolerance=tolerance
        )

    solution, (raw_status, rebuilt) = lax.custom_linear_solve(
        matvec,
        rhs,
        solve_fn,
        transpose_solve_fn,
        has_aux=True,
    )

    if token.mode == "triangular":
        offsets, columns = token.offsets, token.columns
        _, tri_zero = _triangular_pivot_guard(
            offsets,
            columns,
            token.values.reshape(-1),
            unit_diagonal=token.unit_diagonal,
            pivot_tolerance=tolerance,
        )
    else:
        tri_zero = jnp.asarray(False, dtype=jnp.bool_)

    input_finite = jnp.all(jnp.isfinite(token.values)) & jnp.all(jnp.isfinite(rhs))
    output_finite = jnp.all(jnp.isfinite(token.factor_values)) & jnp.all(
        jnp.isfinite(solution)
    )
    nonfinite_code = jnp.asarray(_nonfinite_status(token.mode), dtype=jnp.int32)
    zero_code = jnp.asarray(_zero_pivot_status(token.mode), dtype=jnp.int32)
    zero = jnp.int32(0)
    token_status = token.status.reshape(-1)[:1]
    prior_status = jnp.where(token_status != zero, token_status, raw_status)
    status = jnp.where(
        ~input_finite,
        nonfinite_code,
        jnp.where(
            prior_status != zero,
            prior_status,
            jnp.where(
                tri_zero,
                zero_code,
                jnp.where(~output_finite, nonfinite_code, zero),
            ),
        ),
    ).astype(jnp.int32)
    return solution, status, rebuilt


def release(token: CusparsePrecondToken, /) -> bool | Array:
    """Release a native cuSPARSE entry (host eager or traced FFI)."""
    if not isinstance(token, CusparsePrecondToken):
        raise TypeError("token must be a CusparsePrecondToken.")
    ids = token.id.reshape(-1)
    if isinstance(token.id, jax_core.Tracer):
        load_cuda_component("cusparse_precond")
        return (
            jax.ffi.ffi_call(
                "phydrax_cusparse_precond_release",
                _count_spec(),
                has_side_effect=True,
                vmap_method="broadcast_all",
            )(
                ids,
                partition=np.int64(token.config[0]),
                release_partition=np.int64(0),
            )[0]
            > 0
        )
    return release_cuda_entries("cusparse_precond", token.config[0], ids) > 0


def release_partition(partition: int, /) -> int:
    """Drain dispatch and release all resident memos in ``partition``."""
    return release_cuda_partition("cusparse_precond", partition)


__all__ = [
    "CusparsePrecondMode",
    "CusparsePrecondToken",
    "CusparseSolveOp",
    "analyze",
    "cusparse_precond_admits",
    "factorize",
    "release",
    "release_partition",
    "solve",
]
