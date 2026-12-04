#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 1 TDA reduction, complexes, and diagram distances."""

from __future__ import annotations

import ctypes
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeLibrary,
    ComputeStatus,
    register_signatures,
)


_F64 = ctypes.c_double
_U8 = ctypes.c_uint8


class _TdaReductionStats(ctypes.Structure):
    """Mirror of ``struct phx_tda_reduction_stats`` in ``phx_graph_tda.h``."""

    _fields_ = (
        ("operations", _I64),
        ("peak_entries", _I64),
        ("representative_entries", _I64),
        ("reduced_nnz", _I64),
        ("transform_nnz", _I64),
        ("pivot_count", _I64),
        ("zero_count", _I64),
        ("exceeded_limit", _I32),
    )


class _TdaComplexSummary(ctypes.Structure):
    """Mirror of ``struct phx_tda_complex_summary`` in ``phx_graph_tda.h``."""

    _fields_ = (
        ("max_found_dim", _I32),
        ("total_simplices", _I64),
        ("total_vertices_packed", _I64),
    )


_TDA_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_tda_reduce_columns": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I64,
            _I32,
            _I32,
            _P,
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            ctypes.POINTER(_TdaReductionStats),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_tda_reduction_copy": (
        _I32,
        (_P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_tda_reduction_free": (None, (_P,)),
    "phx_compute_tda_h0_union_find": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I64),
        ),
    ),
    "phx_compute_tda_morse_cancel_unit": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I32,
            _I32,
            _I64,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_tda_morse_copy": (_I32, (_P, _P, _P, _P)),
    "phx_compute_tda_morse_free": (None, (_P,)),
    "phx_compute_tda_fp_matmul_inv": (
        _I32,
        (_I32, _I64, _I64, _I64, _P, _P, _I64, _P),
    ),
    "phx_compute_tda_fp_rank": (
        _I32,
        (_I64, _I64, _P, _I64, ctypes.POINTER(_I64), _P, _P),
    ),
    "phx_compute_tda_rips_simplices": (
        _I32,
        (
            _I64,
            _I32,
            _P,
            _F64,
            _I32,
            _I64,
            _F64,
            ctypes.POINTER(_TdaComplexSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_tda_cech_simplices": (
        _I32,
        (
            _I64,
            _I32,
            _P,
            _F64,
            _I32,
            _I64,
            _F64,
            ctypes.POINTER(_TdaComplexSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_tda_complex_copy": (_I32, (_P, _P, _P, _P)),
    "phx_compute_tda_complex_free": (None, (_P,)),
    "phx_compute_tda_bottleneck_distance": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_F64),
            _P,
            ctypes.POINTER(_U8),
        ),
    ),
    "phx_compute_tda_wasserstein_distance": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            ctypes.POINTER(_F64),
            _P,
            ctypes.POINTER(_U8),
        ),
    ),
}

register_signatures(_TDA_SIGNATURES)


def _fn(library: ComputeLibrary, name: str, /) -> Any:
    """Resolve a TDA C ABI symbol, lazily binding if the library predated import."""
    functions: Any = library._functions
    existing = functions.get(name)
    if existing is not None:
        return existing
    restype, argtypes = _TDA_SIGNATURES[name]
    function: Any = library._library[name]
    function.restype = restype
    function.argtypes = argtypes
    functions[name] = function
    return function


def tda_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the TDA ABI."""
    if not compute_available():
        return False
    library = _load_library()
    # ctypes reports an unresolved C symbol only as AttributeError.
    try:
        _fn(library, "phx_compute_tda_reduce_columns")
    except AttributeError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


class TdaReductionOutput(NamedTuple):
    """Host arrays and resource counters returned by native column reduction."""

    status: ComputeStatus
    operations: int
    peak_entries: int
    representative_entries: int
    exceeded_limit: int
    pivot_count: int
    zero_count: int
    reduced_offsets: npt.NDArray[np.int64] | None
    reduced_rows: npt.NDArray[np.int32] | None
    reduced_vals: npt.NDArray[np.int64] | None
    transform_offsets: npt.NDArray[np.int64] | None
    transform_rows: npt.NDArray[np.int32] | None
    transform_vals: npt.NDArray[np.int64] | None
    pivot_rows: npt.NDArray[np.int32] | None
    pivot_cols: npt.NDArray[np.int32] | None
    zero_cols: npt.NDArray[np.int32] | None


def tda_reduce_columns(
    num_rows: int,
    num_cols: int,
    col_offsets: npt.NDArray[np.int64],
    row_indices: npt.NDArray[np.int32],
    values: npt.NDArray[np.int64],
    modulus: int,
    *,
    track_transformations: bool,
    use_clearing: bool = False,
    col_degrees: npt.NDArray[np.int32] | None = None,
    max_operations: int,
    max_reduction_entries: int,
    max_representative_entries: int,
    initial_operations: int = 0,
    initial_peak_entries: int = 0,
    initial_representative_entries: int = 0,
    rank_only: bool = False,
) -> TdaReductionOutput:
    """Execute native sparse column reduction over F_p."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(col_offsets, dtype=np.int64)
    rows_c = np.ascontiguousarray(row_indices, dtype=np.int32)
    vals_c = np.ascontiguousarray(values, dtype=np.int64)
    deg_c = (
        None
        if col_degrees is None
        else np.ascontiguousarray(col_degrees, dtype=np.int32)
    )

    stats = _TdaReductionStats()
    handle = _P(0)
    handle_arg = None if rank_only else ctypes.byref(handle)

    raw_status = _fn(library, "phx_compute_tda_reduce_columns")(
        num_rows,
        num_cols,
        offsets_c.ctypes.data,
        _ptr(rows_c),
        _ptr(vals_c),
        modulus,
        1 if track_transformations else 0,
        1 if use_clearing else 0,
        0 if deg_c is None else _ptr(deg_c),
        max_operations,
        max_reduction_entries,
        max_representative_entries,
        initial_operations,
        initial_peak_entries,
        initial_representative_entries,
        ctypes.byref(stats),
        handle_arg,
    )
    status = ComputeStatus(raw_status)
    if status is ComputeStatus.CAPACITY_EXCEEDED:
        if handle.value:
            _fn(library, "phx_compute_tda_reduction_free")(handle)
        return TdaReductionOutput(
            status=status,
            operations=stats.operations,
            peak_entries=stats.peak_entries,
            representative_entries=stats.representative_entries,
            exceeded_limit=stats.exceeded_limit,
            pivot_count=stats.pivot_count,
            zero_count=stats.zero_count,
            reduced_offsets=None,
            reduced_rows=None,
            reduced_vals=None,
            transform_offsets=None,
            transform_rows=None,
            transform_vals=None,
            pivot_rows=None,
            pivot_cols=None,
            zero_cols=None,
        )
    if status is not ComputeStatus.OK:
        if handle.value:
            _fn(library, "phx_compute_tda_reduction_free")(handle)
        _raise_for_call(raw_status, "tda_reduce_columns")

    if rank_only:
        return TdaReductionOutput(
            status=status,
            operations=stats.operations,
            peak_entries=stats.peak_entries,
            representative_entries=stats.representative_entries,
            exceeded_limit=0,
            pivot_count=stats.pivot_count,
            zero_count=stats.zero_count,
            reduced_offsets=None,
            reduced_rows=None,
            reduced_vals=None,
            transform_offsets=None,
            transform_rows=None,
            transform_vals=None,
            pivot_rows=None,
            pivot_cols=None,
            zero_cols=None,
        )

    try:
        r_offsets = np.empty((num_cols + 1,), dtype=np.int64)
        r_rows = np.empty((stats.reduced_nnz,), dtype=np.int32)
        r_vals = np.empty((stats.reduced_nnz,), dtype=np.int64)
        t_offsets = (
            np.empty((num_cols + 1,), dtype=np.int64) if track_transformations else None
        )
        t_rows = (
            np.empty((stats.transform_nnz,), dtype=np.int32)
            if track_transformations
            else None
        )
        t_vals = (
            np.empty((stats.transform_nnz,), dtype=np.int64)
            if track_transformations
            else None
        )
        p_rows = np.empty((stats.pivot_count,), dtype=np.int32)
        p_cols = np.empty((stats.pivot_count,), dtype=np.int32)
        z_cols = np.empty((stats.zero_count,), dtype=np.int32)

        copy_status = _fn(library, "phx_compute_tda_reduction_copy")(
            handle,
            r_offsets.ctypes.data,
            _ptr(r_rows),
            _ptr(r_vals),
            0 if t_offsets is None else t_offsets.ctypes.data,
            0 if t_rows is None else _ptr(t_rows),
            0 if t_vals is None else _ptr(t_vals),
            _ptr(p_rows),
            _ptr(p_cols),
            _ptr(z_cols),
        )
        _raise_for_call(copy_status, "tda_reduction_copy")
    finally:
        if handle.value:
            _fn(library, "phx_compute_tda_reduction_free")(handle)

    return TdaReductionOutput(
        status=status,
        operations=stats.operations,
        peak_entries=stats.peak_entries,
        representative_entries=stats.representative_entries,
        exceeded_limit=0,
        pivot_count=stats.pivot_count,
        zero_count=stats.zero_count,
        reduced_offsets=r_offsets,
        reduced_rows=r_rows,
        reduced_vals=r_vals,
        transform_offsets=t_offsets,
        transform_rows=t_rows,
        transform_vals=t_vals,
        pivot_rows=p_rows,
        pivot_cols=p_cols,
        zero_cols=z_cols,
    )


def tda_h0_union_find(
    ambient_to_compact_v: npt.NDArray[np.int32],
    vertex_values: npt.NDArray[np.float64],
    canonical_vertex_values: npt.NDArray[np.float64],
    vertex_entities: npt.NDArray[np.int64],
    edge_values: npt.NDArray[np.float64],
    edge_entities: npt.NDArray[np.int64],
    incidence_vertices: npt.NDArray[np.int32],
    incidence_edges: npt.NDArray[np.int32],
    order_degrees: npt.NDArray[np.int32],
    order_ambient: npt.NDArray[np.int32],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.bool_],
]:
    """Compute exact Elder-rule H0 intervals via native union-find."""
    library = _load_library()
    inv_c = np.ascontiguousarray(ambient_to_compact_v, dtype=np.int32)
    vv_c = np.ascontiguousarray(vertex_values, dtype=np.float64)
    cv_c = np.ascontiguousarray(canonical_vertex_values, dtype=np.float64)
    ve_c = np.ascontiguousarray(vertex_entities, dtype=np.int64)
    ev_c = np.ascontiguousarray(edge_values, dtype=np.float64)
    ee_c = np.ascontiguousarray(edge_entities, dtype=np.int64)
    iv_c = np.ascontiguousarray(incidence_vertices, dtype=np.int32)
    ie_c = np.ascontiguousarray(incidence_edges, dtype=np.int32)
    od_c = np.ascontiguousarray(order_degrees, dtype=np.int32)
    oa_c = np.ascontiguousarray(order_ambient, dtype=np.int32)

    nv = vv_c.shape[0]
    births = np.empty((nv,), dtype=np.float64)
    deaths = np.empty((nv,), dtype=np.float64)
    birth_ent = np.empty((nv,), dtype=np.int64)
    death_ent = np.empty((nv,), dtype=np.int64)
    finite_u8 = np.empty((nv,), dtype=np.uint8)
    out_count = _I64(0)

    status = _fn(library, "phx_compute_tda_h0_union_find")(
        nv,
        inv_c.shape[0],
        ev_c.shape[0],
        _ptr(inv_c),
        _ptr(vv_c),
        _ptr(cv_c),
        _ptr(ve_c),
        _ptr(ev_c),
        _ptr(ee_c),
        iv_c.shape[0],
        _ptr(iv_c),
        _ptr(ie_c),
        od_c.shape[0],
        _ptr(od_c),
        _ptr(oa_c),
        _ptr(births),
        _ptr(deaths),
        _ptr(birth_ent),
        _ptr(death_ent),
        _ptr(finite_u8),
        ctypes.byref(out_count),
    )
    _raise_for_call(status, "tda_h0_union_find")
    count = out_count.value
    return (
        births[:count],
        deaths[:count],
        birth_ent[:count],
        death_ent[:count],
        finite_u8[:count].astype(np.bool_),
    )


def tda_morse_cancel_unit(
    num_rows: int,
    num_cols: int,
    rows: npt.NDArray[np.int32],
    cols: npt.NDArray[np.int32],
    vals: npt.NDArray[np.int64],
    lower_cell: int,
    upper_cell: int,
    max_entries: int,
) -> tuple[
    ComputeStatus,
    int,
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int64],
]:
    """Run overflow-checked sparse integral Schur complement for Morse cancellation."""
    library = _load_library()
    rows_c = np.ascontiguousarray(rows, dtype=np.int32)
    cols_c = np.ascontiguousarray(cols, dtype=np.int32)
    vals_c = np.ascontiguousarray(vals, dtype=np.int64)
    pivot = _I64(0)
    out_nnz = _I64(0)
    handle = _P(0)

    raw_status = _fn(library, "phx_compute_tda_morse_cancel_unit")(
        num_rows,
        num_cols,
        rows_c.shape[0],
        _ptr(rows_c),
        _ptr(cols_c),
        _ptr(vals_c),
        lower_cell,
        upper_cell,
        max_entries,
        ctypes.byref(pivot),
        ctypes.byref(out_nnz),
        ctypes.byref(handle),
    )
    status = ComputeStatus(raw_status)
    empty_i32 = np.empty((0,), dtype=np.int32)
    empty_i64 = np.empty((0,), dtype=np.int64)
    if status in (
        ComputeStatus.RANGE_ERROR,
        ComputeStatus.INVALID_INPUT,
        ComputeStatus.CAPACITY_EXCEEDED,
    ):
        if handle.value:
            _fn(library, "phx_compute_tda_morse_free")(handle)
        return status, 0, empty_i32, empty_i32, empty_i64
    if status is not ComputeStatus.OK:
        if handle.value:
            _fn(library, "phx_compute_tda_morse_free")(handle)
        _raise_for_call(raw_status, "tda_morse_cancel_unit")

    try:
        nnz = out_nnz.value
        out_r = np.empty((nnz,), dtype=np.int32)
        out_c = np.empty((nnz,), dtype=np.int32)
        out_v = np.empty((nnz,), dtype=np.int64)
        copy_status = _fn(library, "phx_compute_tda_morse_copy")(
            handle, _ptr(out_r), _ptr(out_c), _ptr(out_v)
        )
        _raise_for_call(copy_status, "tda_morse_copy")
    finally:
        if handle.value:
            _fn(library, "phx_compute_tda_morse_free")(handle)
    return status, pivot.value, out_r, out_c, out_v


def tda_fp_matmul(
    left: npt.NDArray[np.int64],
    right: npt.NDArray[np.int64],
    modulus: int,
) -> npt.NDArray[np.int64]:
    """Compute dense ``(left @ right) % modulus`` over F_p."""
    library = _load_library()
    a = np.ascontiguousarray(left, dtype=np.int64)
    b = np.ascontiguousarray(right, dtype=np.int64)
    m, k = a.shape
    _, n = b.shape
    out = np.empty((m, n), dtype=np.int64)
    status = _fn(library, "phx_compute_tda_fp_matmul_inv")(
        0, m, k, n, _ptr(a), _ptr(b), modulus, _ptr(out)
    )
    _raise_for_call(status, "tda_fp_matmul")
    return out


def tda_fp_inverse(
    matrix: npt.NDArray[np.int64],
    modulus: int,
) -> tuple[ComputeStatus, npt.NDArray[np.int64]]:
    """Compute Gauss-Jordan inverse over F_p; reports DEGENERATE_INPUT if singular."""
    library = _load_library()
    a = np.ascontiguousarray(matrix, dtype=np.int64)
    n = a.shape[0]
    out = np.empty((n, n), dtype=np.int64)
    raw_status = _fn(library, "phx_compute_tda_fp_matmul_inv")(
        1, n, n, n, _ptr(a), 0, modulus, _ptr(out)
    )
    status = ComputeStatus(raw_status)
    if status is ComputeStatus.DEGENERATE_INPUT:
        return status, out
    _raise_for_call(raw_status, "tda_fp_inverse")
    return status, out


def tda_fp_rank(
    matrix: npt.NDArray[np.int64],
    modulus: int,
    *,
    return_rref: bool = False,
) -> tuple[int, npt.NDArray[np.int64] | None, npt.NDArray[np.int32] | None]:
    """Compute exact rank (and optionally RREF + pivot columns) over F_p."""
    library = _load_library()
    a = np.ascontiguousarray(matrix, dtype=np.int64)
    rows, cols = a.shape
    out_rank = _I64(0)
    rref = np.empty((rows, cols), dtype=np.int64) if return_rref else None
    pivots = np.empty((min(rows, cols),), dtype=np.int32) if return_rref else None
    status = _fn(library, "phx_compute_tda_fp_rank")(
        rows,
        cols,
        _ptr(a),
        modulus,
        ctypes.byref(out_rank),
        0 if rref is None else _ptr(rref),
        0 if pivots is None else _ptr(pivots),
    )
    _raise_for_call(status, "tda_fp_rank")
    rank = out_rank.value
    return rank, rref, (None if pivots is None else pivots[:rank])


def _tda_complex_call(
    symbol: str,
    points: npt.NDArray[np.float64],
    radius: float,
    maximum_dimension: int,
    maximum_simplices: int,
    predicate_tolerance: float,
) -> tuple[ComputeStatus, tuple[npt.NDArray[np.int32], ...], npt.NDArray[np.float64]]:
    library = _load_library()
    cloud = np.ascontiguousarray(points, dtype=np.float64)
    summary = _TdaComplexSummary()
    handle = _P(0)
    raw_status = _fn(library, symbol)(
        cloud.shape[0],
        cloud.shape[1],
        _ptr(cloud),
        radius,
        maximum_dimension,
        maximum_simplices,
        predicate_tolerance,
        ctypes.byref(summary),
        ctypes.byref(handle),
    )
    status = ComputeStatus(raw_status)
    empty_margins = np.empty((0,), dtype=np.float64)
    if status in (
        ComputeStatus.UNRESOLVED,
        ComputeStatus.CAPACITY_EXCEEDED,
        ComputeStatus.DEGENERATE_INPUT,
        ComputeStatus.INVALID_INPUT,
    ):
        if handle.value:
            _fn(library, "phx_compute_tda_complex_free")(handle)
        return status, (), empty_margins
    if status is not ComputeStatus.OK:
        if handle.value:
            _fn(library, "phx_compute_tda_complex_free")(handle)
        _raise_for_call(raw_status, symbol)

    try:
        if summary.max_found_dim < 0:
            return status, (), empty_margins
        nlevels = summary.max_found_dim + 1
        counts = np.empty((nlevels,), dtype=np.int64)
        packed = np.empty((summary.total_vertices_packed,), dtype=np.int32)
        margins = np.empty((summary.total_simplices,), dtype=np.float64)
        copy_status = _fn(library, "phx_compute_tda_complex_copy")(
            handle, _ptr(counts), _ptr(packed), _ptr(margins)
        )
        _raise_for_call(copy_status, "tda_complex_copy")
    finally:
        if handle.value:
            _fn(library, "phx_compute_tda_complex_free")(handle)

    levels: list[npt.NDArray[np.int32]] = []
    offset = 0
    for degree in range(nlevels):
        count = int(counts[degree])
        width = degree + 1
        end = offset + count * width
        levels.append(packed[offset:end].reshape((count, width)))
        offset = end
    return status, tuple(levels), margins


def tda_rips_simplices(
    points: npt.NDArray[np.float64],
    radius: float,
    maximum_dimension: int,
    maximum_simplices: int,
    predicate_tolerance: float,
) -> tuple[ComputeStatus, tuple[npt.NDArray[np.int32], ...], npt.NDArray[np.float64]]:
    """Build exact tolerance-checked Vietoris-Rips simplices via clique expansion."""
    return _tda_complex_call(
        "phx_compute_tda_rips_simplices",
        points,
        radius,
        maximum_dimension,
        maximum_simplices,
        predicate_tolerance,
    )


def tda_cech_simplices(
    points: npt.NDArray[np.float64],
    radius: float,
    maximum_dimension: int,
    maximum_simplices: int,
    predicate_tolerance: float,
) -> tuple[ComputeStatus, tuple[npt.NDArray[np.int32], ...], npt.NDArray[np.float64]]:
    """Build exact tolerance-checked Cech simplices via native miniball evaluation."""
    return _tda_complex_call(
        "phx_compute_tda_cech_simplices",
        points,
        radius,
        maximum_dimension,
        maximum_simplices,
        predicate_tolerance,
    )


def tda_bottleneck_distance(
    source_degrees: npt.NDArray[np.int32],
    source_births: npt.NDArray[np.float64],
    source_deaths: npt.NDArray[np.float64],
    source_finite: npt.NDArray[np.bool_],
    target_degrees: npt.NDArray[np.int32],
    target_births: npt.NDArray[np.float64],
    target_deaths: npt.NDArray[np.float64],
    target_finite: npt.NDArray[np.bool_],
) -> tuple[float, npt.NDArray[np.int32], bool]:
    """Compute exact bottleneck distance and augmented assignment in native C++."""
    library = _load_library()
    sd = np.ascontiguousarray(source_degrees, dtype=np.int32)
    sb = np.ascontiguousarray(source_births, dtype=np.float64)
    sde = np.ascontiguousarray(source_deaths, dtype=np.float64)
    sf = np.ascontiguousarray(source_finite, dtype=np.uint8)
    td = np.ascontiguousarray(target_degrees, dtype=np.int32)
    tb = np.ascontiguousarray(target_births, dtype=np.float64)
    tde = np.ascontiguousarray(target_deaths, dtype=np.float64)
    tf = np.ascontiguousarray(target_finite, dtype=np.uint8)

    total = sd.shape[0] + td.shape[0]
    assignment = np.empty((total,), dtype=np.int32)
    out_dist = _F64(0.0)
    out_valid = _U8(0)
    status = _fn(library, "phx_compute_tda_bottleneck_distance")(
        sd.shape[0],
        _ptr(sd),
        _ptr(sb),
        _ptr(sde),
        _ptr(sf),
        td.shape[0],
        _ptr(td),
        _ptr(tb),
        _ptr(tde),
        _ptr(tf),
        ctypes.byref(out_dist),
        _ptr(assignment),
        ctypes.byref(out_valid),
    )
    _raise_for_call(status, "tda_bottleneck_distance")
    return out_dist.value, assignment, bool(out_valid.value)


def tda_wasserstein_distance(
    source_degrees: npt.NDArray[np.int32],
    source_births: npt.NDArray[np.float64],
    source_deaths: npt.NDArray[np.float64],
    source_finite: npt.NDArray[np.bool_],
    target_degrees: npt.NDArray[np.int32],
    target_births: npt.NDArray[np.float64],
    target_deaths: npt.NDArray[np.float64],
    target_finite: npt.NDArray[np.bool_],
    *,
    order: float,
    ground_order: float,
) -> tuple[float, npt.NDArray[np.int32], bool]:
    """Compute exact Wasserstein distance and augmented assignment via native LAPJV."""
    library = _load_library()
    sd = np.ascontiguousarray(source_degrees, dtype=np.int32)
    sb = np.ascontiguousarray(source_births, dtype=np.float64)
    sde = np.ascontiguousarray(source_deaths, dtype=np.float64)
    sf = np.ascontiguousarray(source_finite, dtype=np.uint8)
    td = np.ascontiguousarray(target_degrees, dtype=np.int32)
    tb = np.ascontiguousarray(target_births, dtype=np.float64)
    tde = np.ascontiguousarray(target_deaths, dtype=np.float64)
    tf = np.ascontiguousarray(target_finite, dtype=np.uint8)

    total = sd.shape[0] + td.shape[0]
    assignment = np.empty((total,), dtype=np.int32)
    out_dist = _F64(0.0)
    out_valid = _U8(0)
    status = _fn(library, "phx_compute_tda_wasserstein_distance")(
        sd.shape[0],
        _ptr(sd),
        _ptr(sb),
        _ptr(sde),
        _ptr(sf),
        td.shape[0],
        _ptr(td),
        _ptr(tb),
        _ptr(tde),
        _ptr(tf),
        order,
        ground_order,
        ctypes.byref(out_dist),
        _ptr(assignment),
        ctypes.byref(out_valid),
    )
    _raise_for_call(status, "tda_wasserstein_distance")
    return out_dist.value, assignment, bool(out_valid.value)


__all__ = [
    "TdaReductionOutput",
    "tda_bottleneck_distance",
    "tda_cech_simplices",
    "tda_compute_available",
    "tda_fp_inverse",
    "tda_fp_matmul",
    "tda_fp_rank",
    "tda_h0_union_find",
    "tda_morse_cancel_unit",
    "tda_reduce_columns",
    "tda_rips_simplices",
    "tda_wasserstein_distance",
]
