#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host bindings for filtered directed-interval algebraic certification and checked wide-integer SNF."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _nonnegative_capacity,
    _P,
    _raise_for_call,
    meshcore_available,
    MeshcoreStatus,
    MeshcoreUnavailableError,
    register_signatures,
)


_INT64_MAX = int(np.iinfo(np.int64).max)


CERT_UNDECIDED = 0
CERT_TRUE = 1
CERT_FALSE = 2

SNF_LIMIT_NONE = 0
SNF_LIMIT_OPERATIONS = 1
SNF_LIMIT_ENTRIES = 2
SNF_LIMIT_BITS = 3

_WORD_LIMBS_SEQUENCE = (4, 8, 16)


class _SnfWorkLimits(ctypes.Structure):
    _fields_ = (
        ("max_entries", _I64),
        ("max_operations", _I64),
        ("max_bits", _I64),
        ("initial_operations", _I64),
        ("initial_peak_bits", _I64),
        ("initial_peak_dense_entries", _I64),
        ("initial_trace_entries", _I64),
    )


class _SnfWorkStats(ctypes.Structure):
    _fields_ = (
        ("operations", _I64),
        ("peak_bits", _I64),
        ("peak_dense_entries", _I64),
        ("trace_entries", _I64),
        ("limit_hit", _I32),
    )


_SIGNATURES_MAP: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_mc_algebraic_poly_eval_interval": (
        _I32,
        (
            _I32,
            _I32,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_algebraic_smale_alpha_cert": (
        _I32,
        (_I32, _I64, _P, _P, _P, _P, _P, _P, _I32, _P, _P, _P, _P, _P),
    ),
    "phx_mc_algebraic_krawczyk_cert": (
        _I32,
        (_I32, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_algebraic_continuation_tube": (
        _I32,
        (
            _I32,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I32,
            _F64,
            _F64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_exact_integer_snf": (
        _I32,
        (
            _I64,
            _I64,
            _I32,
            _P,
            _I32,
            _I32,
            _I32,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_exact_integer_matmul": (
        _I32,
        (_I64, _I64, _I64, _I32, _P, _P, _P, _P, _P),
    ),
}

register_signatures(_SIGNATURES_MAP)


def _resolve_symbol(name: str, /) -> Any:
    if not meshcore_available():
        return None
    try:
        library = _load_library()
    except MeshcoreUnavailableError:
        return None
    return library[name]


def _checked_work_limits(
    work_limits: tuple[int, int, int, int, int, int, int] | None, /
) -> _SnfWorkLimits | None:
    if work_limits is None:
        return None
    if len(work_limits) != 7:
        raise ValueError("work_limits must be a 7-tuple of nonnegative integers.")
    checked = tuple(
        _nonnegative_capacity(value, f"work_limits[{index}]", _INT64_MAX)
        for index, value in enumerate(work_limits)
    )
    return _SnfWorkLimits(*checked)


def algebraic_poly_eval_interval(
    equation_count: int,
    variable_count: int,
    equation_indices: np.ndarray,
    exponents: np.ndarray,
    coeff_lower: np.ndarray,
    coeff_upper: np.ndarray,
    value_lower: np.ndarray,
    value_upper: np.ndarray,
    /,
    *,
    deriv_lower: np.ndarray | None = None,
    deriv_upper: np.ndarray | None = None,
    compute_jacobian: bool = False,
    compute_hessian: bool = False,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]
    | None
):
    """Evaluate a sparse polynomial system and optional Jacobian/Hessian in binary64 intervals."""
    fn = _resolve_symbol("phx_mc_algebraic_poly_eval_interval")
    if fn is None:
        return None
    eq_count = _int32_argument(equation_count, "equation_count")
    var_count = _int32_argument(variable_count, "variable_count")
    eq_idx = _native_integer_array(
        equation_indices, "equation_indices", np.dtype(np.int32)
    )
    exp_arr = _native_integer_array(exponents, "exponents", np.dtype(np.int32))
    c_lo = np.ascontiguousarray(coeff_lower, dtype=np.float64)
    c_hi = np.ascontiguousarray(coeff_upper, dtype=np.float64)
    v_lo = np.ascontiguousarray(value_lower, dtype=np.float64)
    v_hi = np.ascontiguousarray(value_upper, dtype=np.float64)
    d_lo = (
        None
        if deriv_lower is None
        else np.ascontiguousarray(deriv_lower, dtype=np.float64)
    )
    d_hi = (
        None
        if deriv_upper is None
        else np.ascontiguousarray(deriv_upper, dtype=np.float64)
    )
    out_v_lo = np.empty((eq_count,), dtype=np.float64)
    out_v_hi = np.empty((eq_count,), dtype=np.float64)
    out_j_lo = (
        np.empty((eq_count, var_count), dtype=np.float64)
        if compute_jacobian and d_lo is not None
        else None
    )
    out_j_hi = (
        np.empty((eq_count, var_count), dtype=np.float64)
        if compute_jacobian and d_lo is not None
        else None
    )
    out_h_lo = (
        np.empty((eq_count, var_count, var_count), dtype=np.float64)
        if compute_hessian and d_lo is not None
        else None
    )
    out_h_hi = (
        np.empty((eq_count, var_count, var_count), dtype=np.float64)
        if compute_hessian and d_lo is not None
        else None
    )
    status = int(
        fn(
            eq_count,
            var_count,
            eq_idx.shape[0],
            _data_pointer(eq_idx),
            _data_pointer(exp_arr),
            _data_pointer(c_lo),
            _data_pointer(c_hi),
            _data_pointer(v_lo),
            _data_pointer(v_hi),
            _data_pointer(d_lo),
            _data_pointer(d_hi),
            out_v_lo.ctypes.data,
            out_v_hi.ctypes.data,
            _data_pointer(out_j_lo),
            _data_pointer(out_j_hi),
            _data_pointer(out_h_lo),
            _data_pointer(out_h_hi),
        )
    )
    _raise_for_call(status, "algebraic_poly_eval_interval")
    return out_v_lo, out_v_hi, out_j_lo, out_j_hi, out_h_lo, out_h_hi


def algebraic_smale_alpha_cert(
    dimension: int,
    equation_indices: np.ndarray,
    exponents: np.ndarray,
    coefficients: np.ndarray,
    point: np.ndarray,
    /,
) -> tuple[int, float, dict[int, float]] | None:
    """Run filtered directed-interval Smale alpha certification natively."""
    fn = _resolve_symbol("phx_mc_algebraic_smale_alpha_cert")
    if fn is None:
        return None
    dim = _int32_argument(dimension, "dimension")
    eq_idx = _native_integer_array(
        equation_indices, "equation_indices", np.dtype(np.int32)
    )
    exp_arr = _native_integer_array(exponents, "exponents", np.dtype(np.int32))
    is_complex_coeff = np.iscomplexobj(coefficients)
    is_complex_point = np.iscomplexobj(point)
    c_re = np.ascontiguousarray(np.real(coefficients), dtype=np.float64)
    c_im = (
        np.ascontiguousarray(np.imag(coefficients), dtype=np.float64)
        if is_complex_coeff
        else None
    )
    p_re = np.ascontiguousarray(np.real(point), dtype=np.float64)
    p_im = (
        np.ascontiguousarray(np.imag(point), dtype=np.float64)
        if is_complex_point
        else None
    )
    gamma_capacity = 16
    while True:
        decision = _I32(CERT_UNDECIDED)
        beta_sq = _F64(float("inf"))
        gamma_count = _I32(0)
        out_orders = np.empty((gamma_capacity,), dtype=np.int32)
        out_gammas = np.empty((gamma_capacity,), dtype=np.float64)
        status = int(
            fn(
                dim,
                eq_idx.shape[0],
                _data_pointer(eq_idx),
                _data_pointer(exp_arr),
                _data_pointer(c_re),
                _data_pointer(c_im),
                p_re.ctypes.data,
                _data_pointer(p_im),
                gamma_capacity,
                ctypes.byref(decision),
                ctypes.byref(beta_sq),
                ctypes.byref(gamma_count),
                out_orders.ctypes.data,
                out_gammas.ctypes.data,
            )
        )
        if status == int(MeshcoreStatus.CAPACITY_EXCEEDED):
            needed = int(gamma_count.value)
            if needed <= gamma_capacity:
                return None
            gamma_capacity = needed
            continue
        if status == int(MeshcoreStatus.NONFINITE_INPUT):
            return None
        _raise_for_call(status, "algebraic_smale_alpha_cert")
        count = int(gamma_count.value)
        gamma_uppers = {int(out_orders[i]): float(out_gammas[i]) for i in range(count)}
        return int(decision.value), float(beta_sq.value), gamma_uppers


def algebraic_krawczyk_cert(
    dimension: int,
    equation_indices: np.ndarray,
    exponents: np.ndarray,
    coefficients: np.ndarray,
    center: np.ndarray,
    radius: np.ndarray,
    /,
    *,
    preconditioner: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Run filtered directed-interval Krawczyk certification natively."""
    fn = _resolve_symbol("phx_mc_algebraic_krawczyk_cert")
    if fn is None:
        return None
    dim = _int32_argument(dimension, "dimension")
    eq_idx = _native_integer_array(
        equation_indices, "equation_indices", np.dtype(np.int32)
    )
    exp_arr = _native_integer_array(exponents, "exponents", np.dtype(np.int32))
    coeff = np.ascontiguousarray(coefficients, dtype=np.float64)
    center_ = np.ascontiguousarray(center, dtype=np.float64)
    radius_ = np.ascontiguousarray(radius, dtype=np.float64)
    precond = (
        None
        if preconditioner is None
        else np.ascontiguousarray(preconditioner, dtype=np.float64)
    )
    decision = _I32(CERT_UNDECIDED)
    img_lo = np.empty((dim,), dtype=np.float64)
    img_hi = np.empty((dim,), dtype=np.float64)
    status = int(
        fn(
            dim,
            eq_idx.shape[0],
            _data_pointer(eq_idx),
            _data_pointer(exp_arr),
            _data_pointer(coeff),
            center_.ctypes.data,
            radius_.ctypes.data,
            _data_pointer(precond),
            ctypes.byref(decision),
            img_lo.ctypes.data,
            img_hi.ctypes.data,
        )
    )
    if status == int(MeshcoreStatus.NONFINITE_INPUT):
        return None
    _raise_for_call(status, "algebraic_krawczyk_cert")
    return int(decision.value), img_lo, img_hi


def algebraic_continuation_tube(
    equation_count: int,
    equation_indices: np.ndarray,
    exponents: np.ndarray,
    coeff_lower: np.ndarray,
    coeff_upper: np.ndarray,
    unknown_columns: np.ndarray,
    param_column: int,
    param_lower: float,
    param_upper: float,
    box_lower: np.ndarray,
    box_upper: np.ndarray,
    precond_lower: np.ndarray,
    precond_upper: np.ndarray,
    /,
    *,
    center_lower: np.ndarray | None = None,
    center_upper: np.ndarray | None = None,
    radius_lower: np.ndarray | None = None,
    radius_upper: np.ndarray | None = None,
    weight_lower: np.ndarray | None = None,
    weight_upper: np.ndarray | None = None,
) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
    """Run directed-interval continuation tube screening natively."""
    fn = _resolve_symbol("phx_mc_algebraic_continuation_tube")
    if fn is None:
        return None
    eq_count = _int32_argument(equation_count, "equation_count")
    p_col = _int32_argument(param_column, "param_column")
    eq_idx = _native_integer_array(
        equation_indices, "equation_indices", np.dtype(np.int32)
    )
    exp_arr = _native_integer_array(exponents, "exponents", np.dtype(np.int32))
    c_lo = np.ascontiguousarray(coeff_lower, dtype=np.float64)
    c_hi = np.ascontiguousarray(coeff_upper, dtype=np.float64)
    u_cols = _native_integer_array(unknown_columns, "unknown_columns", np.dtype(np.int32))
    b_lo = np.ascontiguousarray(box_lower, dtype=np.float64)
    b_hi = np.ascontiguousarray(box_upper, dtype=np.float64)
    p_lo = np.ascontiguousarray(precond_lower, dtype=np.float64)
    p_hi = np.ascontiguousarray(precond_upper, dtype=np.float64)
    enclosure_inputs = (
        center_lower,
        center_upper,
        radius_lower,
        radius_upper,
        weight_lower,
        weight_upper,
    )
    has_any = any(item is not None for item in enclosure_inputs)
    has_all = all(item is not None for item in enclosure_inputs)
    if has_any and not has_all:
        raise ValueError(
            "center_lower, center_upper, radius_lower, radius_upper, weight_lower, "
            "and weight_upper must be either all provided or all None."
        )
    ctr_lo = (
        None
        if center_lower is None
        else np.ascontiguousarray(center_lower, dtype=np.float64)
    )
    ctr_hi = (
        None
        if center_upper is None
        else np.ascontiguousarray(center_upper, dtype=np.float64)
    )
    rad_lo = (
        None
        if radius_lower is None
        else np.ascontiguousarray(radius_lower, dtype=np.float64)
    )
    rad_hi = (
        None
        if radius_upper is None
        else np.ascontiguousarray(radius_upper, dtype=np.float64)
    )
    w_lo = (
        None
        if weight_lower is None
        else np.ascontiguousarray(weight_lower, dtype=np.float64)
    )
    w_hi = (
        None
        if weight_upper is None
        else np.ascontiguousarray(weight_upper, dtype=np.float64)
    )
    if has_all:
        for name, arr in (
            ("center_lower", ctr_lo),
            ("center_upper", ctr_hi),
            ("radius_lower", rad_lo),
            ("radius_upper", rad_hi),
            ("weight_lower", w_lo),
            ("weight_upper", w_hi),
        ):
            if arr is None or arr.shape != (eq_count,):
                raise ValueError(f"{name} must have shape ({eq_count},).")
    decision = _I32(CERT_UNDECIDED)
    theta_lo = _F64(0.0)
    theta_hi = _F64(float("inf"))
    img_lo = np.empty((eq_count,), dtype=np.float64)
    img_hi = np.empty((eq_count,), dtype=np.float64)
    status = int(
        fn(
            eq_count,
            eq_idx.shape[0],
            _data_pointer(eq_idx),
            _data_pointer(exp_arr),
            _data_pointer(c_lo),
            _data_pointer(c_hi),
            u_cols.ctypes.data,
            p_col,
            param_lower,
            param_upper,
            b_lo.ctypes.data,
            b_hi.ctypes.data,
            _data_pointer(ctr_lo),
            _data_pointer(ctr_hi),
            _data_pointer(rad_lo),
            _data_pointer(rad_hi),
            _data_pointer(w_lo),
            _data_pointer(w_hi),
            p_lo.ctypes.data,
            p_hi.ctypes.data,
            ctypes.byref(decision),
            ctypes.byref(theta_lo),
            ctypes.byref(theta_hi),
            img_lo.ctypes.data,
            img_hi.ctypes.data,
        )
    )
    if status == int(MeshcoreStatus.NONFINITE_INPUT):
        return None
    _raise_for_call(status, "algebraic_continuation_tube")
    return (
        int(decision.value),
        float(theta_lo.value),
        float(theta_hi.value),
        img_lo,
        img_hi,
    )


# ------------------------------------------- checked wide_integer SNF & matmul


@dataclass(frozen=True, slots=True)
class NativeSnfStats:
    operations: int
    peak_bits: int
    peak_dense_entries: int
    trace_entries: int
    limit_hit: int


@dataclass(frozen=True, slots=True)
class NativeSnfResult:
    diagonal: np.ndarray | None
    left: np.ndarray | None
    right: np.ndarray | None
    left_inverse: np.ndarray | None
    right_inverse: np.ndarray | None
    rank: int
    trace: tuple[tuple[int, int, int, int], ...]
    stats: NativeSnfStats


def _pack_wide_ints(values: Sequence[int], word_limbs: int, /) -> np.ndarray | None:
    word_bytes = 8 * word_limbs
    max_bits = 64 * word_limbs - 2
    out = np.empty((len(values), word_bytes), dtype=np.uint8)
    if not values:
        return out
    raw = memoryview(out).cast("B")
    for idx, value in enumerate(values):
        ival = int(value)
        if ival.bit_length() > max_bits:
            return None
        encoded = ival.to_bytes(word_bytes, byteorder="little", signed=True)
        start = idx * word_bytes
        raw[start : start + word_bytes] = encoded
    return out


def _unpack_wide_matrix(
    buf: np.ndarray, rows: int, cols: int, word_limbs: int, /
) -> np.ndarray:
    word_bytes = 8 * word_limbs
    result = np.empty((rows, cols), dtype=object)
    if rows == 0 or cols == 0:
        return result
    raw = memoryview(buf).cast("B")
    idx = 0
    for r in range(rows):
        for c in range(cols):
            start = idx * word_bytes
            result[r, c] = int.from_bytes(
                raw[start : start + word_bytes], byteorder="little", signed=True
            )
            idx += 1
    return result


def _unpack_wide_list(buf: np.ndarray, count: int, word_limbs: int, /) -> list[int]:
    if count == 0:
        return []
    word_bytes = 8 * word_limbs
    raw = memoryview(buf).cast("B")
    return [
        int.from_bytes(
            raw[idx * word_bytes : (idx + 1) * word_bytes],
            byteorder="little",
            signed=True,
        )
        for idx in range(count)
    ]


def _choose_start_limb_index(max_bits: int, /) -> int | None:
    for idx, limbs in enumerate(_WORD_LIMBS_SEQUENCE):
        if max_bits <= 64 * limbs - 16:
            return idx
    return None


def exact_integer_snf(
    values: np.ndarray,
    /,
    *,
    left_inverse: bool = False,
    right_inverse: bool = False,
    record: bool = False,
    replay: Sequence[tuple[int, int, int, int]] | None = None,
    work_limits: tuple[int, int, int, int, int, int, int] | None = None,
) -> NativeSnfResult | None:
    """Compute or replay exact Smith Normal Form via checked wide integers.

    Returns ``None`` when meshcore is unavailable or when exact intermediates
    overflow the widest bounded limb width (1024 bits), signalling the caller
    to escalate cleanly to Python arbitrary-precision integers.
    """
    fn = _resolve_symbol("phx_mc_exact_integer_snf")
    if fn is None:
        return None
    rows, cols = values.shape
    flat_inputs = [int(v) for v in values.flat]
    max_bits = max((v.bit_length() for v in flat_inputs), default=0)
    if replay is not None:
        for _, _, _, factor in replay:
            max_bits = max(max_bits, int(factor).bit_length())
    start_idx = _choose_start_limb_index(max_bits)
    if start_idx is None:
        return None

    limits_struct = _checked_work_limits(work_limits)
    limits_ptr = 0 if limits_struct is None else ctypes.addressof(limits_struct)

    replay_count = -1 if replay is None else len(replay)
    replay_meta_arr = (
        np.ascontiguousarray(
            [
                (
                    _int32_argument(op[0], "replay kind"),
                    _int32_argument(op[1], "replay target"),
                    _int32_argument(op[2], "replay source"),
                )
                for op in replay
            ],
            dtype=np.int32,
        ).reshape((-1, 3))
        if replay is not None and replay_count > 0
        else None
    )

    for limbs in _WORD_LIMBS_SEQUENCE[start_idx:]:
        word_bytes = 8 * limbs
        input_buf = _pack_wide_ints(flat_inputs, limbs)
        if input_buf is None:
            continue
        replay_fac_buf = (
            _pack_wide_ints([int(op[3]) for op in replay], limbs)
            if replay is not None and replay_count > 0
            else None
        )
        if replay is not None and replay_count > 0 and replay_fac_buf is None:
            continue

        trace_capacity = max(64, 8 * (rows + cols)) if record else 0
        while True:
            diag_buf = np.empty((rows * cols, word_bytes), dtype=np.uint8)
            left_buf = np.empty((rows * rows, word_bytes), dtype=np.uint8)
            right_buf = np.empty((cols * cols, word_bytes), dtype=np.uint8)
            left_inv_buf = (
                np.empty((rows * rows, word_bytes), dtype=np.uint8)
                if left_inverse
                else None
            )
            right_inv_buf = (
                np.empty((cols * cols, word_bytes), dtype=np.uint8)
                if right_inverse
                else None
            )
            trace_meta_buf = (
                np.empty((trace_capacity, 3), dtype=np.int32) if record else None
            )
            trace_fac_buf = (
                np.empty((trace_capacity, word_bytes), dtype=np.uint8) if record else None
            )
            out_rank = _I64(0)
            out_trace_count = _I64(0)
            stats_struct = _SnfWorkStats(0, 0, 0, 0, SNF_LIMIT_NONE)
            status = int(
                fn(
                    rows,
                    cols,
                    limbs,
                    _data_pointer(input_buf),
                    1 if left_inverse else 0,
                    1 if right_inverse else 0,
                    1 if record else 0,
                    replay_count,
                    _data_pointer(replay_meta_arr),
                    _data_pointer(replay_fac_buf),
                    limits_ptr,
                    _data_pointer(diag_buf),
                    _data_pointer(left_buf),
                    _data_pointer(right_buf),
                    _data_pointer(left_inv_buf),
                    _data_pointer(right_inv_buf),
                    ctypes.byref(out_rank),
                    trace_capacity,
                    ctypes.byref(out_trace_count),
                    _data_pointer(trace_meta_buf),
                    _data_pointer(trace_fac_buf),
                    ctypes.byref(stats_struct),
                )
            )
            stats = NativeSnfStats(
                operations=int(stats_struct.operations),
                peak_bits=int(stats_struct.peak_bits),
                peak_dense_entries=int(stats_struct.peak_dense_entries),
                trace_entries=int(stats_struct.trace_entries),
                limit_hit=int(stats_struct.limit_hit),
            )
            if status == int(MeshcoreStatus.RANGE_ERROR):
                break  # try next wider limb count
            if status == int(MeshcoreStatus.CAPACITY_EXCEEDED):
                if stats.limit_hit != SNF_LIMIT_NONE:
                    return NativeSnfResult(None, None, None, None, None, 0, (), stats)
                needed = int(out_trace_count.value)
                if needed <= trace_capacity:
                    return None
                trace_capacity = needed
                continue
            if status == int(MeshcoreStatus.INVALID_INPUT):
                raise ValueError(
                    "Elementary Smith operations did not produce Smith form."
                )
            _raise_for_call(status, "exact_integer_snf")
            trace_len = int(out_trace_count.value) if record else 0
            trace_ops: tuple[tuple[int, int, int, int], ...] = ()
            if (
                record
                and trace_len > 0
                and trace_meta_buf is not None
                and trace_fac_buf is not None
            ):
                factors = _unpack_wide_list(trace_fac_buf, trace_len, limbs)
                trace_ops = tuple(
                    (
                        int(trace_meta_buf[i, 0]),
                        int(trace_meta_buf[i, 1]),
                        int(trace_meta_buf[i, 2]),
                        factors[i],
                    )
                    for i in range(trace_len)
                )
            return NativeSnfResult(
                diagonal=_unpack_wide_matrix(diag_buf, rows, cols, limbs),
                left=_unpack_wide_matrix(left_buf, rows, rows, limbs),
                right=_unpack_wide_matrix(right_buf, cols, cols, limbs),
                left_inverse=(
                    None
                    if left_inv_buf is None
                    else _unpack_wide_matrix(left_inv_buf, rows, rows, limbs)
                ),
                right_inverse=(
                    None
                    if right_inv_buf is None
                    else _unpack_wide_matrix(right_inv_buf, cols, cols, limbs)
                ),
                rank=int(out_rank.value),
                trace=trace_ops,
                stats=stats,
            )
    return None


def exact_integer_matmul(
    left: np.ndarray,
    right: np.ndarray,
    /,
    *,
    work_limits: tuple[int, int, int, int, int, int, int] | None = None,
) -> tuple[np.ndarray | None, NativeSnfStats] | None:
    """Compute exact integer matrix product C = A @ B via checked wide integers."""
    fn = _resolve_symbol("phx_mc_exact_integer_matmul")
    if fn is None:
        return None
    rows, inner = left.shape
    cols = right.shape[1]
    left_vals = [int(v) for v in left.flat]
    right_vals = [int(v) for v in right.flat]
    max_bits = max(
        max((v.bit_length() for v in left_vals), default=0),
        max((v.bit_length() for v in right_vals), default=0),
    )
    start_idx = _choose_start_limb_index(max_bits)
    if start_idx is None:
        return None

    limits_struct = _checked_work_limits(work_limits)
    limits_ptr = 0 if limits_struct is None else ctypes.addressof(limits_struct)

    for limbs in _WORD_LIMBS_SEQUENCE[start_idx:]:
        word_bytes = 8 * limbs
        left_buf = _pack_wide_ints(left_vals, limbs)
        right_buf = _pack_wide_ints(right_vals, limbs)
        if left_buf is None or right_buf is None:
            continue
        out_buf = np.empty((rows * cols, word_bytes), dtype=np.uint8)
        stats_struct = _SnfWorkStats(0, 0, 0, 0, SNF_LIMIT_NONE)
        status = int(
            fn(
                rows,
                inner,
                cols,
                limbs,
                _data_pointer(left_buf),
                _data_pointer(right_buf),
                limits_ptr,
                _data_pointer(out_buf),
                ctypes.byref(stats_struct),
            )
        )
        stats = NativeSnfStats(
            operations=int(stats_struct.operations),
            peak_bits=int(stats_struct.peak_bits),
            peak_dense_entries=int(stats_struct.peak_dense_entries),
            trace_entries=int(stats_struct.trace_entries),
            limit_hit=int(stats_struct.limit_hit),
        )
        if status == int(MeshcoreStatus.RANGE_ERROR):
            continue
        if status == int(MeshcoreStatus.CAPACITY_EXCEEDED):
            if stats.limit_hit != SNF_LIMIT_NONE:
                return None, stats
            return None
        _raise_for_call(status, "exact_integer_matmul")
        return _unpack_wide_matrix(out_buf, rows, cols, limbs), stats
    return None
