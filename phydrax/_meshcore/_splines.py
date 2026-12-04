#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host bindings for native B-Spline Bezier extraction and ASTS2D T-Spline kernels."""

from __future__ import annotations

import ctypes
import sys
import threading
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from ._runtime import (
    _data_pointer,
    _I32,
    _I64,
    _load_library,
    _P,
    meshcore_available,
    MeshcoreStatus,
    MeshcoreUnavailableError,
)


_WORD_LIMBS_SEQUENCE = (4, 8, 16)


class _TSplineExtension(ctypes.Structure):
    _fields_ = (
        ("junction_vertex_id", _I32),
        ("axis", _I32),
        ("missing_direction", _I32),
        ("backward_crossings", _I32),
        ("forward_crossings", _I32),
        ("segment", _I64 * 4),
    )


_SIGNATURES_MAP: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_mc_bspline_bezier_extract_f64": (
        _I32,
        (_I64, _I64, _I32, _P, _P, _I64, _P, _P, _P),
    ),
    "phx_mc_bspline_bezier_extract_interval": (
        _I32,
        (_I64, _I64, _I32, _P, _P, _P, _I64, _P, _P, _P, _P),
    ),
    "phx_mc_bspline_span_extract_exact": (
        _I32,
        (_I32, _I32, _P, _P, _P, _P),
    ),
    "phx_mc_bspline_basis_extract_exact": (
        _I32,
        (_I64, _I32, _I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_bernstein_product_1d_exact": (
        _I32,
        (_I32, _I32, _I32, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_bernstein_product_2d_exact": (
        _I32,
        (_I32, _I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_tspline_junction_extensions": (
        _I32,
        (_I64, _P, _I64, _P, _P, _P, _I64, _P, _P, _P),
    ),
    "phx_mc_tspline_verify_trace_continuity": (
        _I32,
        (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_tspline_piece_jacobian_bounds": (
        _I32,
        (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_tspline_solve_local_transfer": (
        _I32,
        (_I32, _I32, _I32, _I32, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
}

_SYMBOL_CACHE_LOCK = threading.Lock()
_SYMBOL_CACHE: dict[tuple[str, str, str], Any] = {}


def _is_available() -> bool:
    package = sys.modules.get("phydrax._meshcore")
    if package is not None:
        override = getattr(package, "meshcore_available", None)
        if callable(override) and override is not meshcore_available:
            return bool(override())
    return meshcore_available()


def _resolve_symbol(name: str, /) -> Any:
    if not _is_available():
        return None
    try:
        library = _load_library()
    except MeshcoreUnavailableError:
        return None
    cache_key = (str(library.path), library.build_hash, name)
    with _SYMBOL_CACHE_LOCK:
        if cache_key in _SYMBOL_CACHE:
            return _SYMBOL_CACHE[cache_key]
        restype, argtypes = _SIGNATURES_MAP[name]
        try:
            function = library._library[name]
        except AttributeError:
            function = None
        if function is not None:
            function.restype = restype
            function.argtypes = argtypes
        _SYMBOL_CACHE[cache_key] = function
        return function


def _select_starting_limbs(values: Sequence[Fraction], /) -> tuple[int, ...]:
    max_bits = 1
    for value in values:
        nb = value.numerator.bit_length()
        db = value.denominator.bit_length()
        if nb > max_bits:
            max_bits = nb
        if db > max_bits:
            max_bits = db
    return tuple(limbs for limbs in _WORD_LIMBS_SEQUENCE if max_bits < 64 * limbs - 2)


def _pack_fractions(
    values: Sequence[Fraction], word_limbs: int, /
) -> tuple[np.ndarray, np.ndarray] | None:
    byte_width = 8 * word_limbs
    count = len(values)
    num_buf = bytearray(count * byte_width)
    den_buf = bytearray(count * byte_width)
    for index, value in enumerate(values):
        offset = index * byte_width
        try:
            num_buf[offset : offset + byte_width] = value.numerator.to_bytes(
                byte_width, "little", signed=True
            )
            den_buf[offset : offset + byte_width] = value.denominator.to_bytes(
                byte_width, "little", signed=True
            )
        except OverflowError:
            return None
    return (
        np.frombuffer(num_buf, dtype=np.uint8),
        np.frombuffer(den_buf, dtype=np.uint8),
    )


def _unpack_fractions(
    num_arr: np.ndarray, den_arr: np.ndarray, count: int, word_limbs: int, /
) -> tuple[Fraction, ...]:
    if count == 0:
        return ()
    byte_width = 8 * word_limbs
    num_mv = memoryview(num_arr).cast("B")
    den_mv = memoryview(den_arr).cast("B")
    out: list[Fraction] = []
    for index in range(count):
        offset = index * byte_width
        num = int.from_bytes(num_mv[offset : offset + byte_width], "little", signed=True)
        den = int.from_bytes(den_mv[offset : offset + byte_width], "little", signed=True)
        out.append(Fraction(num, den))
    return tuple(out)


def bspline_bezier_extract_f64(
    knots: np.ndarray, controls: np.ndarray, degree: int, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native binary64 Boehm knot-insertion Bezier extraction along axis 0."""
    fn = _resolve_symbol("phx_mc_bspline_bezier_extract_f64")
    if fn is None:
        return None
    knots_c = np.ascontiguousarray(knots, dtype=np.float64).reshape(-1)
    controls_c = np.ascontiguousarray(controls, dtype=np.float64)
    control_count = controls_c.shape[0]
    trailing_shape = controls_c.shape[1:]
    trailing_width = int(np.prod(trailing_shape)) if trailing_shape else 1
    flat_controls = controls_c.reshape((control_count, trailing_width))

    max_spans = max(1, control_count)
    out_span_count = np.zeros((1,), dtype=np.int64)
    out_pieces = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
    out_bounds = np.empty((max_spans, 2), dtype=np.float64)
    status = int(
        fn(
            control_count,
            trailing_width,
            degree,
            _data_pointer(knots_c),
            _data_pointer(flat_controls),
            max_spans,
            _data_pointer(out_span_count),
            _data_pointer(out_pieces),
            _data_pointer(out_bounds),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_spans = int(out_span_count[0])
        out_pieces = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
        out_bounds = np.empty((max_spans, 2), dtype=np.float64)
        status = int(
            fn(
                control_count,
                trailing_width,
                degree,
                _data_pointer(knots_c),
                _data_pointer(flat_controls),
                max_spans,
                _data_pointer(out_span_count),
                _data_pointer(out_pieces),
                _data_pointer(out_bounds),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    spans = int(out_span_count[0])
    pieces = out_pieces[:spans].reshape((spans, degree + 1, *trailing_shape))
    return pieces, out_bounds[:spans]


def bspline_bezier_extract_interval(
    knots: np.ndarray,
    controls_lower: np.ndarray,
    controls_upper: np.ndarray,
    degree: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Native outward-rounded interval Boehm knot-insertion Bezier extraction."""
    fn = _resolve_symbol("phx_mc_bspline_bezier_extract_interval")
    if fn is None:
        return None
    knots_c = np.ascontiguousarray(knots, dtype=np.float64).reshape(-1)
    lo_c = np.ascontiguousarray(controls_lower, dtype=np.float64)
    hi_c = np.ascontiguousarray(controls_upper, dtype=np.float64)
    control_count = lo_c.shape[0]
    trailing_shape = lo_c.shape[1:]
    trailing_width = int(np.prod(trailing_shape)) if trailing_shape else 1
    flat_lo = lo_c.reshape((control_count, trailing_width))
    flat_hi = hi_c.reshape((control_count, trailing_width))

    max_spans = max(1, control_count)
    out_span_count = np.zeros((1,), dtype=np.int64)
    out_lo = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
    out_hi = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
    out_bounds = np.empty((max_spans, 2), dtype=np.float64)
    status = int(
        fn(
            control_count,
            trailing_width,
            degree,
            _data_pointer(knots_c),
            _data_pointer(flat_lo),
            _data_pointer(flat_hi),
            max_spans,
            _data_pointer(out_span_count),
            _data_pointer(out_lo),
            _data_pointer(out_hi),
            _data_pointer(out_bounds),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_spans = int(out_span_count[0])
        out_lo = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
        out_hi = np.empty((max_spans, degree + 1, trailing_width), dtype=np.float64)
        out_bounds = np.empty((max_spans, 2), dtype=np.float64)
        status = int(
            fn(
                control_count,
                trailing_width,
                degree,
                _data_pointer(knots_c),
                _data_pointer(flat_lo),
                _data_pointer(flat_hi),
                max_spans,
                _data_pointer(out_span_count),
                _data_pointer(out_lo),
                _data_pointer(out_hi),
                _data_pointer(out_bounds),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    spans = int(out_span_count[0])
    pieces_lo = out_lo[:spans].reshape((spans, degree + 1, *trailing_shape))
    pieces_hi = out_hi[:spans].reshape((spans, degree + 1, *trailing_shape))
    return pieces_lo, pieces_hi, out_bounds[:spans]


def bspline_span_extract_exact(
    local_knots: Sequence[Fraction], degree: int, /
) -> tuple[tuple[Fraction, ...], ...] | None:
    """Native checked wide-integer exact univariate span extraction matrix."""
    fn = _resolve_symbol("phx_mc_bspline_span_extract_exact")
    if fn is None:
        return None
    count = (degree + 1) * (degree + 1)
    for limbs in _select_starting_limbs(local_knots):
        packed = _pack_fractions(local_knots, limbs)
        if packed is None:
            continue
        lk_num, lk_den = packed
        byte_width = 8 * limbs
        out_num = np.empty((count * byte_width,), dtype=np.uint8)
        out_den = np.empty((count * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                degree,
                limbs,
                _data_pointer(lk_num),
                _data_pointer(lk_den),
                _data_pointer(out_num),
                _data_pointer(out_den),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        flat = _unpack_fractions(out_num, out_den, count, limbs)
        width = degree + 1
        return tuple(flat[row * width : (row + 1) * width] for row in range(width))
    return None


def bspline_basis_extract_exact(
    knots: Sequence[Fraction],
    degree: int,
    basis_index: int,
    lower: Fraction,
    upper: Fraction,
    /,
) -> tuple[Fraction, ...] | None:
    """Native checked wide-integer exact single-basis Bezier extraction."""
    fn = _resolve_symbol("phx_mc_bspline_basis_extract_exact")
    if fn is None:
        return None
    all_inputs = (*knots, lower, upper)
    count = degree + 1
    for limbs in _select_starting_limbs(all_inputs):
        packed_knots = _pack_fractions(knots, limbs)
        packed_lo = _pack_fractions((lower,), limbs)
        packed_hi = _pack_fractions((upper,), limbs)
        if packed_knots is None or packed_lo is None or packed_hi is None:
            continue
        k_num, k_den = packed_knots
        lo_num, lo_den = packed_lo
        hi_num, hi_den = packed_hi
        byte_width = 8 * limbs
        out_num = np.empty((count * byte_width,), dtype=np.uint8)
        out_den = np.empty((count * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                len(knots),
                degree,
                basis_index,
                limbs,
                _data_pointer(k_num),
                _data_pointer(k_den),
                _data_pointer(lo_num),
                _data_pointer(lo_den),
                _data_pointer(hi_num),
                _data_pointer(hi_den),
                _data_pointer(out_num),
                _data_pointer(out_den),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        return _unpack_fractions(out_num, out_den, count, limbs)
    return None


def bernstein_product_1d_exact(
    left: Sequence[Fraction], right: Sequence[Fraction], /
) -> tuple[Fraction, ...] | None:
    """Native checked wide-integer exact 1D Bernstein product."""
    fn = _resolve_symbol("phx_mc_bernstein_product_1d_exact")
    if fn is None:
        return None
    left_degree = len(left) - 1
    right_degree = len(right) - 1
    if left_degree < 0 or right_degree < 0:
        return None
    out_count = left_degree + right_degree + 1
    all_inputs = (*left, *right)
    for limbs in _select_starting_limbs(all_inputs):
        p_left = _pack_fractions(left, limbs)
        p_right = _pack_fractions(right, limbs)
        if p_left is None or p_right is None:
            continue
        byte_width = 8 * limbs
        out_num = np.empty((out_count * byte_width,), dtype=np.uint8)
        out_den = np.empty((out_count * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                left_degree,
                right_degree,
                limbs,
                _data_pointer(p_left[0]),
                _data_pointer(p_left[1]),
                _data_pointer(p_right[0]),
                _data_pointer(p_right[1]),
                _data_pointer(out_num),
                _data_pointer(out_den),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        return _unpack_fractions(out_num, out_den, out_count, limbs)
    return None


def bernstein_product_2d_exact(
    left: Sequence[Sequence[Fraction]], right: Sequence[Sequence[Fraction]], /
) -> tuple[tuple[Fraction, ...], ...] | None:
    """Native checked wide-integer exact 2D tensor Bernstein product."""
    fn = _resolve_symbol("phx_mc_bernstein_product_2d_exact")
    if fn is None:
        return None
    if not left or not left[0] or not right or not right[0]:
        return None
    lu, lv = len(left) - 1, len(left[0]) - 1
    ru, rv = len(right) - 1, len(right[0]) - 1
    flat_left = [value for row in left for value in row]
    flat_right = [value for row in right for value in row]
    out_u = lu + ru + 1
    out_v = lv + rv + 1
    out_count = out_u * out_v
    all_inputs = (*flat_left, *flat_right)
    for limbs in _select_starting_limbs(all_inputs):
        p_left = _pack_fractions(flat_left, limbs)
        p_right = _pack_fractions(flat_right, limbs)
        if p_left is None or p_right is None:
            continue
        byte_width = 8 * limbs
        out_num = np.empty((out_count * byte_width,), dtype=np.uint8)
        out_den = np.empty((out_count * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                lu,
                lv,
                ru,
                rv,
                limbs,
                _data_pointer(p_left[0]),
                _data_pointer(p_left[1]),
                _data_pointer(p_right[0]),
                _data_pointer(p_right[1]),
                _data_pointer(out_num),
                _data_pointer(out_den),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        flat = _unpack_fractions(out_num, out_den, out_count, limbs)
        return tuple(flat[row * out_v : (row + 1) * out_v] for row in range(out_u))
    return None


def tspline_junction_extensions(
    vertex_uv: np.ndarray,
    edge_verts: np.ndarray,
    edge_axis: np.ndarray,
    domain_uv: np.ndarray,
    /,
) -> (
    tuple[
        tuple[tuple[int, int, int, int, int, tuple[int, int, int, int]], ...],
        bool,
    ]
    | None
):
    """Native T-junction ray marching and ASTS closed-segment non-intersection test."""
    fn = _resolve_symbol("phx_mc_tspline_junction_extensions")
    if fn is None:
        return None
    verts_c = np.ascontiguousarray(vertex_uv, dtype=np.int64)
    edges_c = np.ascontiguousarray(edge_verts, dtype=np.int32)
    axis_c = np.ascontiguousarray(edge_axis, dtype=np.uint8)
    domain_c = np.ascontiguousarray(domain_uv, dtype=np.int64)
    vertex_count = verts_c.shape[0]
    edge_count = edges_c.shape[0]

    max_ext = max(1, vertex_count)
    out_count = np.zeros((1,), dtype=np.int64)
    out_suitable = np.zeros((1,), dtype=np.int32)
    ext_buf = (_TSplineExtension * max_ext)()
    status = int(
        fn(
            vertex_count,
            _data_pointer(verts_c),
            edge_count,
            _data_pointer(edges_c),
            _data_pointer(axis_c),
            _data_pointer(domain_c),
            max_ext,
            _data_pointer(out_count),
            ctypes.addressof(ext_buf),
            _data_pointer(out_suitable),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_ext = int(out_count[0])
        ext_buf = (_TSplineExtension * max_ext)()
        status = int(
            fn(
                vertex_count,
                _data_pointer(verts_c),
                edge_count,
                _data_pointer(edges_c),
                _data_pointer(axis_c),
                _data_pointer(domain_c),
                max_ext,
                _data_pointer(out_count),
                ctypes.addressof(ext_buf),
                _data_pointer(out_suitable),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    count = int(out_count[0])
    records = tuple(
        (
            int(ext_buf[i].junction_vertex_id),
            int(ext_buf[i].axis),
            int(ext_buf[i].missing_direction),
            int(ext_buf[i].backward_crossings),
            int(ext_buf[i].forward_crossings),
            (
                int(ext_buf[i].segment[0]),
                int(ext_buf[i].segment[1]),
                int(ext_buf[i].segment[2]),
                int(ext_buf[i].segment[3]),
            ),
        )
        for i in range(count)
    )
    return records, bool(out_suitable[0])


def tspline_verify_trace_continuity(
    piece_bounds: Sequence[tuple[Fraction, Fraction, Fraction, Fraction]],
    piece_row_offsets: Sequence[int],
    anchor_rows: Sequence[int],
    ops_flat: Sequence[Fraction],
    continuity_order: int,
    /,
) -> bool | None:
    """Native checked wide-integer exact cross-piece C^k trace continuity check."""
    fn = _resolve_symbol("phx_mc_tspline_verify_trace_continuity")
    if fn is None:
        return None
    piece_count = len(piece_bounds)
    flat_bounds = [value for bounds in piece_bounds for value in bounds]
    offsets_c = np.ascontiguousarray(piece_row_offsets, dtype=np.int64)
    anchors_c = np.ascontiguousarray(anchor_rows, dtype=np.int32)
    out_cont = np.zeros((1,), dtype=np.int32)

    all_inputs = (*flat_bounds, *ops_flat)
    for limbs in _select_starting_limbs(all_inputs):
        p_bounds = _pack_fractions(flat_bounds, limbs)
        p_ops = _pack_fractions(ops_flat, limbs)
        if p_bounds is None or p_ops is None:
            continue
        status = int(
            fn(
                piece_count,
                continuity_order,
                limbs,
                _data_pointer(p_bounds[0]),
                _data_pointer(p_bounds[1]),
                _data_pointer(offsets_c),
                _data_pointer(anchors_c),
                _data_pointer(p_ops[0]),
                _data_pointer(p_ops[1]),
                _data_pointer(out_cont),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        return bool(out_cont[0])
    return None


def tspline_piece_jacobian_bounds(
    homogeneous_flat: Sequence[Fraction],
    piece_widths_flat: Sequence[Fraction],
    piece_count: int,
    ambient_dim: int,
    /,
) -> (
    tuple[
        bool,
        tuple[bool, ...],
        tuple[Fraction, ...],
        tuple[tuple[Fraction, Fraction], ...],
    ]
    | None
):
    """Native checked wide-integer piece denominator and rational derivative bounds."""
    fn = _resolve_symbol("phx_mc_tspline_piece_jacobian_bounds")
    if fn is None:
        return None
    deriv_count = piece_count * ambient_dim * 2
    all_inputs = (*homogeneous_flat, *piece_widths_flat)
    for limbs in _select_starting_limbs(all_inputs):
        p_hom = _pack_fractions(homogeneous_flat, limbs)
        p_widths = _pack_fractions(piece_widths_flat, limbs)
        if p_hom is None or p_widths is None:
            continue
        byte_width = 8 * limbs
        out_denom_pos = np.zeros((1,), dtype=np.int32)
        out_valid = np.zeros((piece_count,), dtype=np.uint8)
        out_dlo_n = np.zeros((piece_count * byte_width,), dtype=np.uint8)
        out_dlo_d = np.zeros((piece_count * byte_width,), dtype=np.uint8)
        out_lo_n = np.zeros((deriv_count * byte_width,), dtype=np.uint8)
        out_lo_d = np.zeros((deriv_count * byte_width,), dtype=np.uint8)
        out_hi_n = np.zeros((deriv_count * byte_width,), dtype=np.uint8)
        out_hi_d = np.zeros((deriv_count * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                piece_count,
                ambient_dim,
                limbs,
                _data_pointer(p_hom[0]),
                _data_pointer(p_hom[1]),
                _data_pointer(p_widths[0]),
                _data_pointer(p_widths[1]),
                _data_pointer(out_denom_pos),
                _data_pointer(out_valid),
                _data_pointer(out_dlo_n),
                _data_pointer(out_dlo_d),
                _data_pointer(out_lo_n),
                _data_pointer(out_lo_d),
                _data_pointer(out_hi_n),
                _data_pointer(out_hi_d),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        valid_flags = tuple(bool(v) for v in out_valid)
        denom_lowers = _unpack_fractions(out_dlo_n, out_dlo_d, piece_count, limbs)
        # Only unpack valid pieces' derivative slots to avoid zero denominators on invalid pieces.
        deriv_pairs: list[tuple[Fraction, Fraction]] = []
        lo_mv_n = memoryview(out_lo_n).cast("B")
        lo_mv_d = memoryview(out_lo_d).cast("B")
        hi_mv_n = memoryview(out_hi_n).cast("B")
        hi_mv_d = memoryview(out_hi_d).cast("B")
        for p in range(piece_count):
            if not valid_flags[p]:
                for _ in range(ambient_dim * 2):
                    deriv_pairs.append((Fraction(0), Fraction(0)))
                continue
            base = p * ambient_dim * 2
            for k in range(ambient_dim * 2):
                off = (base + k) * byte_width
                lo_n = int.from_bytes(
                    lo_mv_n[off : off + byte_width], "little", signed=True
                )
                lo_d = int.from_bytes(
                    lo_mv_d[off : off + byte_width], "little", signed=True
                )
                hi_n = int.from_bytes(
                    hi_mv_n[off : off + byte_width], "little", signed=True
                )
                hi_d = int.from_bytes(
                    hi_mv_d[off : off + byte_width], "little", signed=True
                )
                deriv_pairs.append((Fraction(lo_n, lo_d), Fraction(hi_n, hi_d)))
        return (
            bool(out_denom_pos[0]),
            valid_flags,
            denom_lowers,
            tuple(deriv_pairs),
        )
    return None


def tspline_solve_local_transfer(
    a_flat: Sequence[Fraction],
    b_flat: Sequence[Fraction],
    rows: int,
    cols: int,
    rhs_count: int,
    /,
) -> tuple[int, bool, tuple[tuple[Fraction, ...], ...] | None] | None:
    """Native checked wide-integer exact local dense solve A X = B."""
    fn = _resolve_symbol("phx_mc_tspline_solve_local_transfer")
    if fn is None:
        return None
    out_count = cols * rhs_count
    all_inputs = (*a_flat, *b_flat)
    for limbs in _select_starting_limbs(all_inputs):
        p_a = _pack_fractions(a_flat, limbs)
        p_b = _pack_fractions(b_flat, limbs)
        if p_a is None or p_b is None:
            continue
        byte_width = 8 * limbs
        out_rank = np.zeros((1,), dtype=np.int32)
        out_consistent = np.zeros((1,), dtype=np.int32)
        out_x_n = np.zeros((max(1, out_count) * byte_width,), dtype=np.uint8)
        out_x_d = np.zeros((max(1, out_count) * byte_width,), dtype=np.uint8)
        status = int(
            fn(
                rows,
                cols,
                rhs_count,
                limbs,
                _data_pointer(p_a[0]),
                _data_pointer(p_a[1]),
                _data_pointer(p_b[0]),
                _data_pointer(p_b[1]),
                _data_pointer(out_rank),
                _data_pointer(out_consistent),
                _data_pointer(out_x_n),
                _data_pointer(out_x_d),
            )
        )
        if status == MeshcoreStatus.RANGE_ERROR:
            continue
        if status != MeshcoreStatus.OK:
            return None
        rank = int(out_rank[0])
        consistent = bool(out_consistent[0])
        if rank == cols and consistent:
            flat_x = _unpack_fractions(out_x_n, out_x_d, out_count, limbs)
            solutions = tuple(
                flat_x[row * rhs_count : (row + 1) * rhs_count] for row in range(cols)
            )
            return rank, True, solutions
        return rank, consistent, None
    return None
