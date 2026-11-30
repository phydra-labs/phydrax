#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Symmetry-aware, Cholesky-preserving, reverse-recomputed N-D spline tables."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial
from typing import assert_never, final, Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax import Array
from jax.typing import ArrayLike

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    guard_derivative_validity,
    reason_bits_where,
)
from .._dtype_names import inexact_result_type
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, integer
from ..typing import (
    AnyShape,
    as_host_array,
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    HostFloat64,
    Int32,
    parse,
    VariadicDim,
)
from ._types import InterpolationResourcePolicy


type AxisInterpolationScheme = Literal[
    "linear",
    "cubic-catmull-rom",
    "cubic-natural",
    "log-linear",
    "log-cubic",
]
type AxisSymmetryMode = Literal["none", "even", "odd", "periodic"]
type TableValueStructure = Literal["unstructured", "cholesky-spd"]
type _BoundaryConditionKind = Literal["none", "even", "odd"]


class _KnotDim(Dim):
    """Number of source knots along one spline axis."""


class _QueryDims(VariadicDim):
    """Leading query dimensions of one located axis or table evaluation."""


class _StencilDim(Dim):
    """Local stencil width along one spline axis."""


def _is_log_scheme(scheme: AxisInterpolationScheme, /) -> bool:
    match scheme:
        case "linear" | "cubic-catmull-rom" | "cubic-natural":
            return False
        case "log-linear" | "log-cubic":
            return True
        case _:
            assert_never(scheme)


def _stencil_width(scheme: AxisInterpolationScheme, /) -> int:
    match scheme:
        case "linear" | "log-linear":
            return 2
        case "cubic-catmull-rom" | "cubic-natural" | "log-cubic":
            return 4
        case _:
            assert_never(scheme)


def _padded_value_extent(node_count: int, scheme: AxisInterpolationScheme, /) -> int:
    match scheme:
        case "linear" | "log-linear":
            return node_count
        case "cubic-catmull-rom" | "cubic-natural" | "log-cubic":
            return node_count + 2
        case _:
            assert_never(scheme)


def _validate_readable_bounds(
    readable_bounds: tuple[float, float] | None,
    knot_lo: float,
    knot_hi: float,
    /,
) -> tuple[float, float]:
    if readable_bounds is None:
        return (knot_lo, knot_hi)
    if not isinstance(readable_bounds, tuple) or len(readable_bounds) != 2:
        raise TypeError("readable_bounds must be a (lower, upper) tuple or None.")
    lo = finite_real_scalar(readable_bounds[0], "readable_bounds[0]")
    hi = finite_real_scalar(readable_bounds[1], "readable_bounds[1]")
    if not lo < hi:
        raise ValueError(f"readable_bounds must satisfy lower < upper; got ({lo}, {hi}).")
    if lo < knot_lo or hi > knot_hi:
        raise ValueError(
            f"readable_bounds ({lo}, {hi}) must lie within [{knot_lo}, {knot_hi}]."
        )
    return (lo, hi)


def _validate_float32_representable(values: np.ndarray, name: str, /) -> None:
    finfo32 = np.finfo(np.float32)
    max_f32 = float(finfo32.max)
    min_normal_f32 = float(finfo32.tiny)
    abs_values = np.abs(values)
    if np.any(abs_values > max_f32):
        raise ValueError(
            f"{name} exceeds float32 finite range (max {max_f32:.3e}); "
            "disable store_float32_values or rescale the table."
        )
    nonzero = values != 0.0
    if np.any(nonzero & (abs_values < min_normal_f32)):
        raise ValueError(
            f"{name} contains nonzero magnitudes below float32 normal minimum "
            f"({min_normal_f32:.3e}) that would flush to subnormal or zero; "
            "disable store_float32_values or rescale the table."
        )
    casted = values.astype(np.float32)
    if np.any(~np.isfinite(casted)) or np.any(nonzero & (casted == 0.0)):
        raise ValueError(
            f"{name} overflows or flushes nonzero entries to zero in float32."
        )


def _validate_parity_mask(
    mask: ConvertibleToArray | None,
    ndim: int,
    value_shape: tuple[int, ...],
    name: str,
    /,
) -> np.ndarray | None:
    if mask is None:
        return None
    expected_shape = (ndim, *value_shape)
    array = as_host_array(mask, HostFloat64[AnyShape], name)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {array.shape}.")
    if not np.all(np.isfinite(array)) or not np.all((array == 1.0) | (array == -1.0)):
        raise ValueError(f"{name} must contain only +1.0 or -1.0 entries.")
    frozen = np.array(array, dtype=np.float64, copy=True)
    frozen.setflags(write=False)
    return frozen


def _pack_cholesky_spd(values: np.ndarray, dim: int, /) -> np.ndarray:
    grid_shape = values.shape[:-2]
    scale = max(1.0, float(np.max(np.abs(values)))) if values.size else 1.0
    asym = float(np.max(np.abs(values - np.swapaxes(values, -1, -2))))
    if asym > 1e-10 * scale:
        raise ValueError(
            "Spline table values must be symmetric on every knot when "
            f"value_structure='cholesky-spd'; max asymmetry was {asym:.3e}."
        )
    sym = 0.5 * (values + np.swapaxes(values, -1, -2))
    try:
        lower = scipy.linalg.cholesky(sym, lower=True, check_finite=False)
    except scipy.linalg.LinAlgError as exc:
        raise ValueError(
            "Spline table values must be symmetric positive definite on every knot "
            "when value_structure='cholesky-spd'."
        ) from exc
    diag_idx = np.arange(dim, dtype=np.intp)
    diag = lower[..., diag_idx, diag_idx]
    if not np.all(np.isfinite(lower)) or not np.all(diag > 0.0):
        raise ValueError(
            "Spline table values must be strictly symmetric positive definite "
            "on every knot when value_structure='cholesky-spd'."
        )
    tril_rows, tril_cols = np.tril_indices(dim)
    packed = np.array(lower[..., tril_rows, tril_cols], dtype=np.float64, copy=True)
    diag_mask = tril_rows == tril_cols
    packed[..., diag_mask] = np.log(packed[..., diag_mask])
    if not np.all(np.isfinite(packed)):
        raise ValueError("Packed log-Cholesky factors must be finite on every knot.")
    return packed.reshape((*grid_shape, tril_rows.size))


def _effective_axis_parity(
    symmetry: AxisSymmetryMode,
    mask: np.ndarray | None,
    axis: int,
    value_shape: tuple[int, ...],
    /,
) -> np.ndarray | None:
    match symmetry:
        case "none":
            return None
        case "even" | "periodic":
            if mask is not None:
                return mask[axis]
            return np.ones(value_shape, dtype=np.float64)
        case "odd":
            if mask is not None:
                return mask[axis]
            return -np.ones(value_shape, dtype=np.float64)
        case _:
            assert_never(symmetry)


def _validate_axis_parities(
    axes: tuple[SplineAxisSpec, ...],
    lower_parity: np.ndarray | None,
    upper_parity: np.ndarray | None,
    value_shape: tuple[int, ...],
    value_structure: TableValueStructure,
    /,
) -> None:
    for axis, spec in enumerate(axes):
        p_lo = _effective_axis_parity(
            spec.lower_symmetry, lower_parity, axis, value_shape
        )
        p_hi = _effective_axis_parity(
            spec.upper_symmetry, upper_parity, axis, value_shape
        )
        if (
            spec.lower_symmetry == "periodic"
            and p_lo is not None
            and p_hi is not None
            and not np.array_equal(p_lo, p_hi)
        ):
            raise ValueError(
                f"Periodic axis {axis} requires matching lower_parity and upper_parity."
            )
        if value_structure == "cholesky-spd":
            for end_name, matrix in (("lower", p_lo), ("upper", p_hi)):
                if matrix is None:
                    continue
                if matrix[0, 0] != 1.0 or not np.array_equal(
                    matrix, np.outer(matrix[0], matrix[0])
                ):
                    raise ValueError(
                        f"cholesky-spd {end_name} parity on axis {axis} must be a "
                        "rank-1 sign conjugation P[i, j] = s[i] * s[j] with "
                        "+1.0 diagonal entries."
                    )


def _validate_plan_resources(
    axes: tuple[SplineAxisSpec, ...],
    stored_value_shape: tuple[int, ...],
    store_float32_values: bool,
    resources: InterpolationResourcePolicy,
    /,
) -> None:
    padded_grid = tuple(
        _padded_value_extent(axis.knots.size, axis.scheme) for axis in axes
    )
    max_int32 = int(np.iinfo(np.int32).max)
    if any(size > max_int32 for size in padded_grid):
        raise ValueError("Spline table axis size exceeds int32 gather index limits.")
    stencil_corners = math.prod(_stencil_width(axis.scheme) for axis in axes)
    if stencil_corners > resources.maximum_routes:
        raise ValueError(
            "Spline table per-query stencil exceeds maximum_routes: "
            f"required {stencil_corners}, allowed {resources.maximum_routes}."
        )
    payload_count = math.prod(stored_value_shape) if stored_value_shape else 1
    itemsize = 4 if store_float32_values else 8
    stored_bytes = math.prod(padded_grid) * payload_count * itemsize
    if stored_bytes > resources.maximum_weight_bytes:
        raise ValueError(
            "Spline table storage exceeds maximum_weight_bytes: "
            f"required {stored_bytes}, allowed {resources.maximum_weight_bytes}."
        )


def _padded_axis_knots(
    u: np.ndarray,
    lower: AxisSymmetryMode,
    upper: AxisSymmetryMode,
    /,
) -> np.ndarray:
    n = u.size
    m = n - 1
    period = float(u[-1] - u[0])

    def _periodic_knot(index: int, /) -> float:
        q, r = divmod(index, m)
        return float(u[r]) + q * period

    match lower:
        case "periodic":
            left = np.asarray((_periodic_knot(-2), _periodic_knot(-1)), dtype=np.float64)
        case "even" | "odd" | "none":
            u_m1 = 2.0 * float(u[0]) - float(u[1])
            u_m2 = (
                2.0 * float(u[0]) - float(u[2])
                if n >= 3
                else float(u[0]) - 2.0 * (float(u[1]) - float(u[0]))
            )
            left = np.asarray((u_m2, u_m1), dtype=np.float64)
        case _:
            assert_never(lower)

    match upper:
        case "periodic":
            right = np.asarray(
                (_periodic_knot(n), _periodic_knot(n + 1)), dtype=np.float64
            )
        case "even" | "odd" | "none":
            u_p1 = 2.0 * float(u[-1]) - float(u[-2])
            u_p2 = (
                2.0 * float(u[-1]) - float(u[-3])
                if n >= 3
                else float(u[-1]) + 2.0 * (float(u[-1]) - float(u[-2]))
            )
            right = np.asarray((u_p1, u_p2), dtype=np.float64)
        case _:
            assert_never(upper)

    return np.concatenate((left, u, right))


def _bspline_basis_host(
    pk: np.ndarray, cell: int, u: float, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t0, t1, t2, t3, t4, t5 = (float(pk[cell + offset]) for offset in range(6))
    d23 = t3 - t2
    n01 = (t3 - u) / d23
    n11 = (u - t2) / d23

    d13 = t3 - t1
    d24 = t4 - t2
    n02 = ((t3 - u) / d13) * n01
    n12 = ((u - t1) / d13) * n01 + ((t4 - u) / d24) * n11
    n22 = ((u - t2) / d24) * n11

    d03 = t3 - t0
    d14 = t4 - t1
    d25 = t5 - t2
    w = np.asarray(
        (
            ((t3 - u) / d03) * n02,
            ((u - t0) / d03) * n02 + ((t4 - u) / d14) * n12,
            ((u - t1) / d14) * n12 + ((t5 - u) / d25) * n22,
            ((u - t2) / d25) * n22,
        ),
        dtype=np.float64,
    )
    dw = np.asarray(
        (
            -3.0 * n02 / d03,
            3.0 * (n02 / d03 - n12 / d14),
            3.0 * (n12 / d14 - n22 / d25),
            3.0 * n22 / d25,
        ),
        dtype=np.float64,
    )
    q0 = n01 / d13
    q1 = n11 / d24
    d2w = np.asarray(
        (
            6.0 * q0 / d03,
            6.0 * (-q0 / d03 - (q0 - q1) / d14),
            6.0 * ((q0 - q1) / d14 - q1 / d25),
            6.0 * q1 / d25,
        ),
        dtype=np.float64,
    )
    r0 = 1.0 / (d23 * d13)
    r1 = 1.0 / (d23 * d24)
    d3w = np.asarray(
        (
            -6.0 * r0 / d03,
            6.0 * (r0 / d03 + (r0 + r1) / d14),
            6.0 * (-(r0 + r1) / d14 - r1 / d25),
            6.0 * r1 / d25,
        ),
        dtype=np.float64,
    )
    return w, dw, d2w, d3w


def _lagrange_extrapolate(
    u_nodes: np.ndarray, y_nodes: np.ndarray, u_target: float, /
) -> np.ndarray:
    count = u_nodes.size
    weights = np.ones((count,), dtype=np.float64)
    for j in range(count):
        uj = float(u_nodes[j])
        for k in range(count):
            if k != j:
                uk = float(u_nodes[k])
                weights[j] *= (u_target - uk) / (uj - uk)
    return np.tensordot(weights, y_nodes, axes=([0], [0]))[None, ...]


def _pad_catmull_rom_axis(
    u: np.ndarray,
    pk: np.ndarray,
    y: np.ndarray,
    spec: SplineAxisSpec,
    p_lo: np.ndarray | None,
    p_hi: np.ndarray | None,
    /,
) -> np.ndarray:
    n = u.size
    match spec.lower_symmetry:
        case "none":
            src_count = min(n, 4)
            y_lo = _lagrange_extrapolate(u[:src_count], y[:src_count], float(pk[1]))
        case "even" | "odd":
            if p_lo is None:
                raise ValueError("Symmetric axis requires resolved lower parity.")
            y_lo = p_lo[None, None, :] * y[1:2]
        case "periodic":
            if p_lo is None:
                raise ValueError("Periodic axis requires resolved lower parity.")
            q, r = divmod(-1, n - 1)
            sign = p_lo if abs(q) % 2 == 1 else np.ones_like(p_lo)
            y_lo = sign[None, None, :] * y[r : r + 1]
        case _:
            assert_never(spec.lower_symmetry)

    match spec.upper_symmetry:
        case "none":
            src_count = min(n, 4)
            y_hi = _lagrange_extrapolate(
                u[n - src_count :], y[n - src_count :], float(pk[n + 2])
            )
        case "even" | "odd":
            if p_hi is None:
                raise ValueError("Symmetric axis requires resolved upper parity.")
            y_hi = p_hi[None, None, :] * y[n - 2 : n - 1]
        case "periodic":
            if p_hi is None:
                raise ValueError("Periodic axis requires resolved upper parity.")
            q, r = divmod(n, n - 1)
            sign = p_hi if abs(q) % 2 == 1 else np.ones_like(p_hi)
            y_hi = sign[None, None, :] * y[r : r + 1]
        case _:
            assert_never(spec.upper_symmetry)

    return np.concatenate((y_lo, y, y_hi), axis=0)


def _set_banded_row(
    ab: np.ndarray, upper_bw: int, row: int, start_col: int, values: np.ndarray, /
) -> None:
    for offset in range(values.size):
        col = start_col + offset
        band_row = upper_bw + row - col
        if 0 <= band_row < ab.shape[0]:
            ab[band_row, col] += float(values[offset])


def _set_bspline_lower_bc(
    ab: np.ndarray,
    bw: int,
    u: np.ndarray,
    pk: np.ndarray,
    low_kind: _BoundaryConditionKind,
    high_kind: _BoundaryConditionKind,
    /,
) -> None:
    n = u.size
    _, dw_lo, d2w_lo, d3w_lo = _bspline_basis_host(pk, 0, float(u[0]))
    match low_kind:
        case "even":
            _set_banded_row(ab, bw, 0, 0, dw_lo[:3])
        case "odd":
            _set_banded_row(ab, bw, 0, 0, d2w_lo[:3])
        case "none":
            if n >= 4 or (n == 3 and high_kind != "none"):
                _, _, _, d3_l = _bspline_basis_host(pk, 0, float(u[1]))
                _, _, _, d3_r = _bspline_basis_host(pk, 1, float(u[1]))
                _set_banded_row(ab, bw, 0, 0, d3_l)
                _set_banded_row(ab, bw, 0, 1, -d3_r)
            elif n == 3 or high_kind != "none":
                _set_banded_row(ab, bw, 0, 0, d3w_lo)
            else:
                _set_banded_row(ab, bw, 0, 0, d2w_lo[:3])
        case _:
            assert_never(low_kind)


def _set_bspline_upper_bc(
    ab: np.ndarray,
    bw: int,
    u: np.ndarray,
    pk: np.ndarray,
    low_kind: _BoundaryConditionKind,
    high_kind: _BoundaryConditionKind,
    /,
) -> None:
    n = u.size
    last_row = n + 1
    _, dw_hi, d2w_hi, d3w_hi = _bspline_basis_host(pk, n - 2, float(u[-1]))
    match high_kind:
        case "even":
            _set_banded_row(ab, bw, last_row, n - 1, dw_hi[1:])
        case "odd":
            _set_banded_row(ab, bw, last_row, n - 1, d2w_hi[1:])
        case "none":
            if n >= 4 or (n == 3 and low_kind != "none"):
                _, _, _, d3_l = _bspline_basis_host(pk, n - 3, float(u[n - 2]))
                _, _, _, d3_r = _bspline_basis_host(pk, n - 2, float(u[n - 2]))
                _set_banded_row(ab, bw, last_row, n - 3, d3_l)
                _set_banded_row(ab, bw, last_row, n - 2, -d3_r)
            elif n == 3:
                _set_banded_row(ab, bw, last_row, 1, d3w_hi)
            elif low_kind == "none":
                _set_banded_row(ab, bw, last_row, 1, d2w_hi[1:])
            else:
                _set_banded_row(ab, bw, last_row, 0, d3w_hi)
        case _:
            assert_never(high_kind)


def _assemble_bspline_banded(
    u: np.ndarray,
    pk: np.ndarray,
    low_kind: _BoundaryConditionKind,
    high_kind: _BoundaryConditionKind,
    /,
) -> np.ndarray:
    n = u.size
    size = n + 2
    bw = 4
    ab = np.zeros((2 * bw + 1, size), dtype=np.float64)

    for i in range(n):
        cell = min(i, n - 2)
        wi, _, _, _ = _bspline_basis_host(pk, cell, float(u[i]))
        _set_banded_row(ab, bw, i + 1, cell, wi)

    _set_bspline_lower_bc(ab, bw, u, pk, low_kind, high_kind)
    _set_bspline_upper_bc(ab, bw, u, pk, low_kind, high_kind)
    return ab


def _solve_bspline_periodic_group(
    u: np.ndarray,
    pk: np.ndarray,
    rhs_y: np.ndarray,
    parity: float,
    /,
) -> np.ndarray:
    n = u.size
    size = n + 2
    bw = 2
    ab = np.zeros((2 * bw + 1, size), dtype=np.float64)
    for i in range(n):
        cell = min(i, n - 2)
        wi, _, _, _ = _bspline_basis_host(pk, cell, float(u[i]))
        _set_banded_row(ab, bw, i + 1, cell, wi)

    _, dw_lo, d2w_lo, _ = _bspline_basis_host(pk, 0, float(u[0]))
    _, dw_hi, d2w_hi, _ = _bspline_basis_host(pk, n - 2, float(u[-1]))
    _set_banded_row(ab, bw, 0, 0, dw_lo[:3])
    _set_banded_row(ab, bw, size - 1, n - 1, d2w_hi[1:])

    vt = np.zeros((2, size), dtype=np.float64)
    vt[0, n - 1 : n + 2] = -parity * dw_hi[1:]
    vt[1, 0:3] = d2w_lo[:3]
    vt[1, n - 1 : n + 2] += (-parity - 1.0) * d2w_hi[1:]

    rhs = np.zeros((size, rhs_y.shape[1] + 2), dtype=np.float64)
    rhs[1 : n + 1, : rhs_y.shape[1]] = rhs_y
    rhs[0, rhs_y.shape[1]] = 1.0
    rhs[size - 1, rhs_y.shape[1] + 1] = 1.0

    zw = scipy.linalg.solve_banded((bw, bw), ab, rhs, check_finite=False)
    z = zw[:, : rhs_y.shape[1]]
    w = zw[:, rhs_y.shape[1] :]
    schur = np.eye(2, dtype=np.float64) + vt @ w
    gamma = scipy.linalg.solve(schur, vt @ z, check_finite=False)
    return z - w @ gamma


def _solve_bspline_axis(
    u: np.ndarray,
    pk: np.ndarray,
    y: np.ndarray,
    spec: SplineAxisSpec,
    p_lo: np.ndarray | None,
    p_hi: np.ndarray | None,
    /,
) -> np.ndarray:
    n, other_count, payload_count = y.shape
    out = np.empty((n + 2, other_count, payload_count), dtype=np.float64)

    if spec.lower_symmetry == "periodic":
        if p_lo is None:
            raise ValueError("Periodic axis requires resolved lower parity.")
        for sign in (1.0, -1.0):
            indices = np.flatnonzero(p_lo == sign)
            if indices.size == 0:
                continue
            rhs_y = y[:, :, indices].reshape((n, other_count * indices.size))
            sol = _solve_bspline_periodic_group(u, pk, rhs_y, sign)
            out[:, :, indices] = sol.reshape((n + 2, other_count, indices.size))
        return out

    groups: dict[tuple[_BoundaryConditionKind, _BoundaryConditionKind], list[int]] = {}
    for comp in range(payload_count):
        low_kind: _BoundaryConditionKind = (
            "none"
            if spec.lower_symmetry == "none" or p_lo is None
            else ("even" if float(p_lo[comp]) > 0.0 else "odd")
        )
        high_kind: _BoundaryConditionKind = (
            "none"
            if spec.upper_symmetry == "none" or p_hi is None
            else ("even" if float(p_hi[comp]) > 0.0 else "odd")
        )
        groups.setdefault((low_kind, high_kind), []).append(comp)

    for (low_kind, high_kind), comp_list in groups.items():
        indices = np.asarray(comp_list, dtype=np.intp)
        ab = _assemble_bspline_banded(u, pk, low_kind, high_kind)
        rhs = np.zeros((n + 2, other_count * indices.size), dtype=np.float64)
        rhs[1 : n + 1, :] = y[:, :, indices].reshape((n, other_count * indices.size))
        sol = scipy.linalg.solve_banded((4, 4), ab, rhs, check_finite=False)
        out[:, :, indices] = sol.reshape((n + 2, other_count, indices.size))
    return out


def _prepare_axis_values(
    work: np.ndarray,
    axis: int,
    spec: SplineAxisSpec,
    lower_p: np.ndarray | None,
    upper_p: np.ndarray | None,
    stored_value_shape: tuple[int, ...],
    /,
) -> tuple[np.ndarray, np.ndarray]:
    u = np.log(spec.knots) if _is_log_scheme(spec.scheme) else spec.knots
    match spec.scheme:
        case "linear" | "log-linear":
            return work, u
        case "cubic-catmull-rom" | "cubic-natural" | "log-cubic":
            pass
        case _:
            assert_never(spec.scheme)

    pk = _padded_axis_knots(u, spec.lower_symmetry, spec.upper_symmetry)
    payload_ndim = len(stored_value_shape)
    payload_count = math.prod(stored_value_shape) if stored_value_shape else 1
    p_lo_raw = _effective_axis_parity(
        spec.lower_symmetry, lower_p, axis, stored_value_shape
    )
    p_hi_raw = _effective_axis_parity(
        spec.upper_symmetry, upper_p, axis, stored_value_shape
    )
    p_lo = None if p_lo_raw is None else p_lo_raw.reshape((payload_count,))
    p_hi = None if p_hi_raw is None else p_hi_raw.reshape((payload_count,))

    moved = np.moveaxis(work, axis, 0)
    other_grid_shape = (
        moved.shape[1 : moved.ndim - payload_ndim] if payload_ndim else moved.shape[1:]
    )
    other_count = math.prod(other_grid_shape) if other_grid_shape else 1
    reshaped = moved.reshape((u.size, other_count, payload_count))

    match spec.scheme:
        case "cubic-catmull-rom":
            transformed = _pad_catmull_rom_axis(u, pk, reshaped, spec, p_lo, p_hi)
        case "cubic-natural" | "log-cubic":
            transformed = _solve_bspline_axis(u, pk, reshaped, spec, p_lo, p_hi)
        case _:
            assert_never(spec.scheme)

    restored = transformed.reshape((u.size + 2, *other_grid_shape, *stored_value_shape))
    return np.moveaxis(restored, 0, axis), pk


def _linear_basis_jax(
    pk: Array, u: Array, node_count: int, /
) -> tuple[Array, Array, Array]:
    cell = jax.lax.stop_gradient(
        jnp.clip(jnp.searchsorted(pk, u, side="right") - 1, 0, node_count - 2).astype(
            jnp.int32
        )
    )
    u0 = pk[cell]
    u1 = pk[cell + 1]
    h = u1 - u0
    t = (u - u0) / h
    one = jnp.asarray(1.0, dtype=u.dtype)
    inv_h = one / h
    indices = jnp.stack((cell, cell + 1), axis=-1)
    weights = jnp.stack((one - t, t), axis=-1)
    dweights_u = jnp.stack((-inv_h, inv_h), axis=-1)
    return indices, weights, dweights_u


def _catmull_rom_basis_jax(
    pk: Array, u: Array, node_count: int, /
) -> tuple[Array, Array, Array]:
    base_u = pk[2 : 2 + node_count]
    cell = jax.lax.stop_gradient(
        jnp.clip(jnp.searchsorted(base_u, u, side="right") - 1, 0, node_count - 2).astype(
            jnp.int32
        )
    )
    u_m1 = pk[cell + 1]
    u_0 = pk[cell + 2]
    u_1 = pk[cell + 3]
    u_2 = pk[cell + 4]

    h_m1 = u_0 - u_m1
    h_0 = u_1 - u_0
    h_1 = u_2 - u_1
    t = (u - u_0) / h_0
    t2 = t * t
    t3 = t2 * t

    one = jnp.asarray(1.0, dtype=u.dtype)
    two = jnp.asarray(2.0, dtype=u.dtype)
    three = jnp.asarray(3.0, dtype=u.dtype)
    four = jnp.asarray(4.0, dtype=u.dtype)
    six = jnp.asarray(6.0, dtype=u.dtype)

    h00 = two * t3 - three * t2 + one
    h10 = t3 - two * t2 + t
    h01 = -two * t3 + three * t2
    h11 = t3 - t2

    dh00 = six * t2 - six * t
    dh10 = three * t2 - four * t + one
    dh01 = -six * t2 + six * t
    dh11 = three * t2 - two * t

    alpha_m1 = (h_0 * h_0) / (h_m1 * (h_m1 + h_0))
    alpha_1 = h_m1 / (h_m1 + h_0)
    beta_0 = h_1 / (h_0 + h_1)
    beta_2 = (h_0 * h_0) / (h_1 * (h_0 + h_1))

    w0 = -alpha_m1 * h10
    w1 = h00 + (alpha_m1 - alpha_1) * h10 - beta_0 * h11
    w2 = h01 + alpha_1 * h10 + (beta_0 - beta_2) * h11
    w3 = beta_2 * h11

    inv_h0 = one / h_0
    dw0 = (-alpha_m1 * dh10) * inv_h0
    dw1 = (dh00 + (alpha_m1 - alpha_1) * dh10 - beta_0 * dh11) * inv_h0
    dw2 = (dh01 + alpha_1 * dh10 + (beta_0 - beta_2) * dh11) * inv_h0
    dw3 = (beta_2 * dh11) * inv_h0

    indices = jnp.stack((cell, cell + 1, cell + 2, cell + 3), axis=-1)
    weights = jnp.stack((w0, w1, w2, w3), axis=-1)
    dweights_u = jnp.stack((dw0, dw1, dw2, dw3), axis=-1)
    return indices, weights, dweights_u


def _bspline_basis_jax(
    pk: Array, u: Array, node_count: int, /
) -> tuple[Array, Array, Array]:
    base_u = pk[2 : 2 + node_count]
    cell = jax.lax.stop_gradient(
        jnp.clip(jnp.searchsorted(base_u, u, side="right") - 1, 0, node_count - 2).astype(
            jnp.int32
        )
    )
    t0 = pk[cell]
    t1 = pk[cell + 1]
    t2 = pk[cell + 2]
    t3 = pk[cell + 3]
    t4 = pk[cell + 4]
    t5 = pk[cell + 5]

    d23 = t3 - t2
    n01 = (t3 - u) / d23
    n11 = (u - t2) / d23

    d13 = t3 - t1
    d24 = t4 - t2
    n02 = ((t3 - u) / d13) * n01
    n12 = ((u - t1) / d13) * n01 + ((t4 - u) / d24) * n11
    n22 = ((u - t2) / d24) * n11

    d03 = t3 - t0
    d14 = t4 - t1
    d25 = t5 - t2
    w0 = ((t3 - u) / d03) * n02
    w1 = ((u - t0) / d03) * n02 + ((t4 - u) / d14) * n12
    w2 = ((u - t1) / d14) * n12 + ((t5 - u) / d25) * n22
    w3 = ((u - t2) / d25) * n22

    three = jnp.asarray(3.0, dtype=u.dtype)
    q0 = n02 / d03
    q1 = n12 / d14
    q2 = n22 / d25
    dw0 = -three * q0
    dw1 = three * (q0 - q1)
    dw2 = three * (q1 - q2)
    dw3 = three * q2

    indices = jnp.stack((cell, cell + 1, cell + 2, cell + 3), axis=-1)
    weights = jnp.stack((w0, w1, w2, w3), axis=-1)
    dweights_u = jnp.stack((dw0, dw1, dw2, dw3), axis=-1)
    return indices, weights, dweights_u


def _evaluation_dtype(
    stored_dtype: jnp.dtype, locations: tuple[SplineAxisLocation, ...], /
) -> jnp.dtype:
    dtypes = (stored_dtype, *(loc.weights.dtype for loc in locations))
    if any(dtype == jnp.float64 for dtype in dtypes):
        return jnp.dtype(jnp.float64)
    return jnp.dtype(jnp.float32)


def _align_leading(array: Array, target_ndim: int, trailing_ndim: int, /) -> Array:
    current_leading = array.ndim - trailing_ndim
    pad = target_ndim - current_leading
    if pad == 0:
        return array
    return array.reshape((1,) * pad + array.shape)


def _contract_materialized(
    stored_values: Array,
    indices: tuple[Array, ...],
    weights: tuple[Array, ...],
    broadcast_shape: tuple[int, ...],
    eval_dtype: jnp.dtype,
    /,
) -> Array:
    ndim = len(indices)
    b_ndim = len(broadcast_shape)
    stored_value_ndim = stored_values.ndim - ndim

    gather_indices = tuple(
        idx.reshape(
            idx.shape[:-1] + (1,) * axis + (idx.shape[-1],) + (1,) * (ndim - 1 - axis)
        )
        for axis, idx in enumerate(indices)
    )
    current = stored_values[gather_indices].astype(eval_dtype)
    for axis, w in enumerate(weights):
        remaining_stencils = ndim - 1 - axis
        w_expanded = w.reshape(w.shape + (1,) * (remaining_stencils + stored_value_ndim))
        current = jnp.sum(current * w_expanded, axis=b_ndim)
    return current


@partial(
    jax.checkpoint,
    static_argnums=(3, 4),
    policy=jax.checkpoint_policies.nothing_saveable,
)
def _contract_recomputed(
    stored_values: Array,
    indices: tuple[Array, ...],
    weights: tuple[Array, ...],
    broadcast_shape: tuple[int, ...],
    eval_dtype: jnp.dtype,
    /,
) -> Array:
    ndim = len(indices)
    stored_value_shape = stored_values.shape[ndim:]
    stored_value_ndim = len(stored_value_shape)
    widths = tuple(idx.shape[-1] for idx in indices)
    corner_count = math.prod(widths)
    corner_offsets = jnp.asarray(
        np.indices(widths, dtype=np.int32).reshape((ndim, corner_count)).T,
        dtype=jnp.int32,
    )

    @partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
    def _accumulate_corner(acc: Array, corner: Array, /) -> tuple[Array, None]:
        gather_indices = tuple(indices[axis][..., corner[axis]] for axis in range(ndim))
        gathered = stored_values[gather_indices].astype(eval_dtype)
        weight = weights[0][..., corner[0]]
        for axis in range(1, ndim):
            weight = weight * weights[axis][..., corner[axis]]
        expanded_weight = weight.reshape(weight.shape + (1,) * stored_value_ndim)
        return acc + gathered * expanded_weight, None

    init = jnp.zeros(broadcast_shape + stored_value_shape, dtype=eval_dtype)
    result, _ = jax.lax.scan(_accumulate_corner, init, corner_offsets)
    return result


def _unpack_cholesky_spd(packed: Array, dim: int, /) -> Array:
    tril_rows_np, tril_cols_np = np.tril_indices(dim)
    tril_rows = jnp.asarray(tril_rows_np, dtype=jnp.int32)
    tril_cols = jnp.asarray(tril_cols_np, dtype=jnp.int32)
    diag_mask = jnp.asarray(tril_rows_np == tril_cols_np, dtype=jnp.bool_)
    leading_shape = packed.shape[:-1]
    diag_mask_aligned = diag_mask.reshape((1,) * len(leading_shape) + (packed.shape[-1],))
    entries = jnp.where(diag_mask_aligned, jnp.exp(packed), packed)
    lower = jnp.zeros(leading_shape + (dim, dim), dtype=packed.dtype)
    lower = lower.at[..., tril_rows, tril_cols].set(entries)
    product = jnp.matmul(
        lower,
        jnp.swapaxes(lower, -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    )
    half = jnp.asarray(0.5, dtype=packed.dtype)
    return half * (product + jnp.swapaxes(product, -1, -2))


@final
class SplineAxisSpec(StrictModule, NonTrainableState):
    """Static specification of one rectilinear spline-table axis.

    `knots` is a strictly increasing finite 1-D float64 host array. Log-space
    schemes (`"log-linear"`, `"log-cubic"`) require strictly positive knots and
    interpolate in ``u = log(x)`` with exact ``du/dx = 1/x`` chain-rule
    derivatives.
    """

    __strict_contract__ = True

    knots: HostFloat64[_KnotDim]
    scheme: AxisInterpolationScheme = eqx.field(static=True)
    lower_symmetry: AxisSymmetryMode = eqx.field(static=True)
    upper_symmetry: AxisSymmetryMode = eqx.field(static=True)
    readable_bounds: tuple[float, float] = eqx.field(static=True)

    def __init__(
        self,
        knots: ConvertibleToArray,
        *,
        scheme: AxisInterpolationScheme = "cubic-catmull-rom",
        lower_symmetry: AxisSymmetryMode = "none",
        upper_symmetry: AxisSymmetryMode = "none",
        readable_bounds: tuple[float, float] | None = None,
    ) -> None:
        scheme_ = parse(scheme, AxisInterpolationScheme, "scheme")
        lower_ = parse(lower_symmetry, AxisSymmetryMode, "lower_symmetry")
        upper_ = parse(upper_symmetry, AxisSymmetryMode, "upper_symmetry")
        if (lower_ == "periodic") != (upper_ == "periodic"):
            raise ValueError(
                "Periodic symmetry must be enabled at both ends of a spline axis."
            )
        knots_host = as_host_array(knots, HostFloat64[_KnotDim], "knots")
        if knots_host.size < 2:
            raise ValueError("SplineAxisSpec requires at least 2 knots.")
        if not np.all(np.isfinite(knots_host)):
            raise ValueError("SplineAxisSpec knots must be finite.")
        if np.any(np.diff(knots_host) <= 0.0):
            raise ValueError("SplineAxisSpec knots must be strictly increasing.")
        if _is_log_scheme(scheme_) and float(knots_host[0]) <= 0.0:
            raise ValueError(
                f"SplineAxisSpec scheme {scheme_!r} requires strictly positive knots."
            )
        bounds = _validate_readable_bounds(
            readable_bounds, float(knots_host[0]), float(knots_host[-1])
        )
        frozen_knots = np.array(knots_host, dtype=np.float64, copy=True)
        frozen_knots.setflags(write=False)
        self.knots = frozen_knots
        self.scheme = scheme_
        self.lower_symmetry = lower_
        self.upper_symmetry = upper_
        self.readable_bounds = bounds

    @property
    def node_count(self) -> int:
        """Number of unpadded knots on this axis."""
        return self.knots.size

    @property
    def stencil_width(self) -> int:
        """Local stencil width (2 for linear schemes, 4 for cubic schemes)."""
        return _stencil_width(self.scheme)


@final
class SplineAxisLocation(StrictModule):
    """Pre-broadcast per-axis search result for tensor-product spline evaluation."""

    __strict_contract__ = True

    axis: int = eqx.field(static=True)
    indices: Int32[_QueryDims, _StencilDim]
    weights: Float[_QueryDims, _StencilDim]
    dweights: Float[_QueryDims, _StencilDim]
    in_bounds: Bool[_QueryDims]
    query_shape: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        axis: int,
        indices: Int32[_QueryDims, _StencilDim],
        weights: Float[_QueryDims, _StencilDim],
        dweights: Float[_QueryDims, _StencilDim],
        in_bounds: Bool[_QueryDims],
        query_shape: tuple[int, ...],
    ) -> None:
        axis_ = integer(axis, "axis")
        if axis_ < 0:
            raise ValueError("SplineAxisLocation axis must be nonnegative.")
        shape_ = tuple(integer(size, "query_shape") for size in query_shape)
        if shape_ != in_bounds.shape:
            raise ValueError(
                f"query_shape {shape_} must match in_bounds shape {in_bounds.shape}."
            )
        if weights.dtype != dweights.dtype:
            raise TypeError("weights and dweights must share one floating dtype.")
        self.axis = axis_
        self.indices = indices
        self.weights = weights
        self.dweights = dweights
        self.in_bounds = in_bounds
        self.query_shape = shape_


@final
class SplineTableEvaluation(StrictModule):
    """Evaluated N-D spline-table values and admissibility evidence."""

    __strict_contract__ = True

    values: Float[AnyShape]
    in_bounds: Bool[_QueryDims]
    finite: Bool[_QueryDims]
    admissibility: AdmissibilityHeader

    @checked
    def __init__(
        self,
        values: Float[AnyShape],
        in_bounds: Bool[_QueryDims],
        finite: Bool[_QueryDims],
        admissibility: AdmissibilityHeader,
    ) -> None:
        if values.shape[: in_bounds.ndim] != in_bounds.shape:
            raise ValueError(
                "Evaluated spline values must lead with the query shape "
                f"{in_bounds.shape}; got {values.shape}."
            )
        if admissibility.eligible.shape != in_bounds.shape:
            raise ValueError(
                "Admissibility header shape must match the query shape "
                f"{in_bounds.shape}; got {admissibility.eligible.shape}."
            )
        self.values = values
        self.in_bounds = in_bounds
        self.finite = finite
        self.admissibility = admissibility


def _guard_oob_spline_values(
    values: Array,
    in_bounds: Array,
    coord_arrays: tuple[Array, ...],
    value_shape: tuple[int, ...],
    /,
) -> Array:
    """Poison out-of-bounds query derivatives per query without poisoning in-bounds siblings."""
    broadcast_shape = in_bounds.shape
    coord_deps = tuple(
        jnp.broadcast_to(coord, broadcast_shape)
        for coord in coord_arrays
        if eqx.is_inexact_array(coord)
    )
    message = "Spline table derivative is invalid outside readable bounds."
    if broadcast_shape == ():
        guarded_scalar: Array = guard_derivative_validity(
            values,
            in_bounds,
            dependencies=coord_deps,
            failure="status",
            message=message,
        )
        return guarded_scalar

    num_queries = math.prod(broadcast_shape)
    flat_values = values.reshape((num_queries, *value_shape))
    flat_in_bounds = in_bounds.reshape((num_queries,))
    flat_deps = tuple(dep.reshape((num_queries,)) for dep in coord_deps)

    def _guard_one(val: Array, valid: Array, deps: tuple[Array, ...]) -> Array:
        guarded: Array = guard_derivative_validity(
            val,
            valid,
            dependencies=deps,
            failure="status",
            message=message,
        )
        return guarded

    guarded_flat = jax.vmap(_guard_one)(flat_values, flat_in_bounds, flat_deps)
    return guarded_flat.reshape(values.shape)


@final
class PreparedSplineAxis(StrictModule, NonTrainableState):
    """All-static runtime axis metadata for a prepared spline table."""

    scheme: AxisInterpolationScheme = eqx.field(static=True)
    lower_symmetry: AxisSymmetryMode = eqx.field(static=True)
    upper_symmetry: AxisSymmetryMode = eqx.field(static=True)
    readable_bounds: tuple[float, float] = eqx.field(static=True)
    node_count: int = eqx.field(static=True)
    stencil_width: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        scheme: AxisInterpolationScheme,
        lower_symmetry: AxisSymmetryMode,
        upper_symmetry: AxisSymmetryMode,
        readable_bounds: tuple[float, float],
        node_count: int,
        stencil_width: int | None = None,
    ) -> None:
        scheme_ = parse(scheme, AxisInterpolationScheme, "scheme")
        lower_ = parse(lower_symmetry, AxisSymmetryMode, "lower_symmetry")
        upper_ = parse(upper_symmetry, AxisSymmetryMode, "upper_symmetry")
        if (lower_ == "periodic") != (upper_ == "periodic"):
            raise ValueError(
                "Periodic symmetry must be enabled at both ends of a spline axis."
            )
        if not isinstance(readable_bounds, tuple) or len(readable_bounds) != 2:
            raise TypeError("readable_bounds must be a (lower, upper) tuple.")
        lo = finite_real_scalar(readable_bounds[0], "readable_bounds[0]")
        hi = finite_real_scalar(readable_bounds[1], "readable_bounds[1]")
        if not lo < hi:
            raise ValueError(
                f"readable_bounds must satisfy lower < upper; got ({lo}, {hi})."
            )
        if _is_log_scheme(scheme_) and lo <= 0.0:
            raise ValueError(
                f"PreparedSplineAxis scheme {scheme_!r} requires positive readable_bounds."
            )
        count_ = integer(node_count, "node_count")
        if count_ < 2:
            raise ValueError("PreparedSplineAxis requires node_count >= 2.")
        expected_width = _stencil_width(scheme_)
        width_ = (
            expected_width
            if stencil_width is None
            else integer(stencil_width, "stencil_width")
        )
        if width_ != expected_width:
            raise ValueError(
                f"PreparedSplineAxis stencil_width must be {expected_width} for "
                f"scheme {scheme_!r}; got {width_}."
            )
        self.scheme = scheme_
        self.lower_symmetry = lower_
        self.upper_symmetry = upper_
        self.readable_bounds = (lo, hi)
        self.node_count = count_
        self.stencil_width = width_

    @classmethod
    def from_spec(cls, spec: SplineAxisSpec, /) -> Self:
        """Build static prepared axis metadata from a host ``SplineAxisSpec``."""
        if not isinstance(spec, SplineAxisSpec):
            raise TypeError("spec must be a SplineAxisSpec.")
        return cls(
            scheme=spec.scheme,
            lower_symmetry=spec.lower_symmetry,
            upper_symmetry=spec.upper_symmetry,
            readable_bounds=spec.readable_bounds,
            node_count=spec.node_count,
            stencil_width=spec.stencil_width,
        )


@final
class PreparedSplineTable(StrictModule, NonTrainableState):
    """Prepared mirror-padded N-D spline table ready for JAX evaluation.

    Cubic axes carry two ghost knots past each end in working coordinates (log
    space for ``log-*`` schemes). ``cubic-catmull-rom`` stores mirror-padded
    table values with a strictly local ``C^1`` nonuniform 4-point stencil;
    ``cubic-natural`` and ``log-cubic`` store pre-solved ``C^2`` cubic B-spline
    control points that reproduce polynomials of degree at most 3 on arbitrary
    grids. ``value_structure="cholesky-spd"`` stores packed log-Cholesky factors
    and reconstructs ``L @ L.T`` at ``Precision.HIGHEST`` so every off-knot
    evaluation remains symmetric positive definite.
    """

    __strict_contract__ = True

    padded_knots: tuple[Array, ...]
    stored_values: Float[AnyShape]
    axes: tuple[PreparedSplineAxis, ...] = eqx.field(static=True)
    value_shape: tuple[int, ...] = eqx.field(static=True)
    value_structure: TableValueStructure = eqx.field(static=True)
    recomputed_in_reverse: bool = eqx.field(static=True)
    resources: InterpolationResourcePolicy = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        padded_knots: Sequence[Array],
        stored_values: Float[AnyShape],
        axes: Sequence[PreparedSplineAxis],
        value_shape: tuple[int, ...],
        value_structure: TableValueStructure,
        recomputed_in_reverse: bool,
        resources: InterpolationResourcePolicy,
        plan_id: str,
    ) -> None:
        axes_tuple = tuple(axes)
        knots_tuple = tuple(padded_knots)
        if not axes_tuple or len(knots_tuple) != len(axes_tuple):
            raise ValueError(
                "PreparedSplineTable requires one padded knot vector per axis."
            )
        if any(not isinstance(axis, PreparedSplineAxis) for axis in axes_tuple):
            raise TypeError("axes must contain only PreparedSplineAxis instances.")
        if any(not isinstance(knots, jax.Array) for knots in knots_tuple):
            raise TypeError("padded_knots must contain only JAX arrays.")
        structure = parse(value_structure, TableValueStructure, "value_structure")
        if not isinstance(recomputed_in_reverse, bool):
            raise TypeError("recomputed_in_reverse must be a bool.")
        self.padded_knots = knots_tuple
        self.stored_values = stored_values
        self.axes = axes_tuple
        self.value_shape = tuple(value_shape)
        self.value_structure = structure
        self.recomputed_in_reverse = recomputed_in_reverse
        self.resources = resources
        self.plan_id = plan_id

    @property
    def ndim(self) -> int:
        """Number of grid axes in this table."""
        return len(self.axes)

    def locate_axis(self, axis: int, coordinates: ArrayLike, /) -> SplineAxisLocation:
        """Locate query coordinates along one axis and compute basis weights."""
        axis_value = integer(axis, "axis")
        ndim = len(self.axes)
        if axis_value < -ndim or axis_value >= ndim:
            raise ValueError(
                f"Spline axis {axis_value} is out of bounds for {ndim}-D table."
            )
        axis_idx = axis_value % ndim
        raw = jnp.asarray(coordinates)
        if jnp.issubdtype(raw.dtype, jnp.complexfloating) or not jnp.issubdtype(
            raw.dtype, jnp.number
        ):
            raise TypeError("Spline query coordinates must be real-valued.")
        coord_dtype = inexact_result_type(raw.dtype)
        coord = raw.astype(coord_dtype)

        spec = self.axes[axis_idx]
        lo = jnp.asarray(spec.readable_bounds[0], dtype=coord_dtype)
        hi = jnp.asarray(spec.readable_bounds[1], dtype=coord_dtype)
        in_bounds = jnp.isfinite(coord) & (coord >= lo) & (coord <= hi)
        safe_coord = jnp.where(in_bounds, coord, lo)

        is_log = _is_log_scheme(spec.scheme)
        u = jnp.log(safe_coord) if is_log else safe_coord
        pk = self.padded_knots[axis_idx].astype(coord_dtype)
        node_count = spec.node_count

        match spec.scheme:
            case "linear" | "log-linear":
                indices, weights, dweights_u = _linear_basis_jax(pk, u, node_count)
            case "cubic-catmull-rom":
                indices, weights, dweights_u = _catmull_rom_basis_jax(pk, u, node_count)
            case "cubic-natural" | "log-cubic":
                indices, weights, dweights_u = _bspline_basis_jax(pk, u, node_count)
            case _:
                assert_never(spec.scheme)

        dweights = dweights_u / safe_coord[..., None] if is_log else dweights_u
        return SplineAxisLocation(
            axis=axis_idx,
            indices=indices,
            weights=weights,
            dweights=dweights,
            in_bounds=in_bounds,
            query_shape=coord.shape,
        )

    def _validate_eval_resources(
        self,
        locations: tuple[SplineAxisLocation, ...],
        broadcast_shape: tuple[int, ...],
        eval_dtype: jnp.dtype,
        /,
    ) -> None:
        query_count = math.prod(broadcast_shape) if broadcast_shape else 1
        stencil_corners = math.prod(spec.stencil_width for spec in self.axes)
        route_count = query_count * stencil_corners
        if route_count > self.resources.maximum_routes:
            raise ValueError(
                "Spline table evaluation exceeds maximum_routes: "
                f"required {route_count}, allowed {self.resources.maximum_routes}."
            )
        if self.recomputed_in_reverse:
            index_bytes = sum(
                loc.indices.size * loc.indices.dtype.itemsize for loc in locations
            )
            weight_bytes = sum(
                (loc.weights.size + loc.dweights.size) * loc.weights.dtype.itemsize
                for loc in locations
            )
        else:
            index_bytes = route_count * len(self.axes) * jnp.dtype(jnp.int32).itemsize
            stored_payload = math.prod(self.stored_values.shape[len(self.axes) :])
            weight_bytes = route_count * stored_payload * jnp.dtype(eval_dtype).itemsize
        if index_bytes > self.resources.maximum_index_bytes:
            raise ValueError(
                "Spline table evaluation exceeds maximum_index_bytes: "
                f"required {index_bytes}, allowed {self.resources.maximum_index_bytes}."
            )
        if weight_bytes > self.resources.maximum_weight_bytes:
            raise ValueError(
                "Spline table evaluation exceeds maximum_weight_bytes: "
                f"required {weight_bytes}, "
                f"allowed {self.resources.maximum_weight_bytes}."
            )

    def evaluate_located(
        self, locations: Sequence[SplineAxisLocation], /
    ) -> SplineTableEvaluation:
        """Evaluate the tensor-product table from pre-broadcast axis locations."""
        locs = tuple(locations)
        ndim = len(self.axes)
        if len(locs) != ndim:
            raise ValueError(
                f"Expected {ndim} SplineAxisLocation entries; got {len(locs)}."
            )
        if any(not isinstance(loc, SplineAxisLocation) for loc in locs):
            raise TypeError("Every location must be a SplineAxisLocation.")
        for axis, (loc, spec) in enumerate(zip(locs, self.axes, strict=True)):
            if loc.axis != axis:
                raise ValueError(
                    f"Location at position {axis} belongs to axis {loc.axis}."
                )
            if loc.indices.shape[-1] != spec.stencil_width:
                raise ValueError(
                    f"Axis {axis} expects stencil width {spec.stencil_width}; "
                    f"got {loc.indices.shape[-1]}."
                )

        broadcast_shape = jnp.broadcast_shapes(*(loc.query_shape for loc in locs))
        b_ndim = len(broadcast_shape)
        eval_dtype = _evaluation_dtype(self.stored_values.dtype, locs)
        self._validate_eval_resources(locs, broadcast_shape, eval_dtype)

        aligned_indices = tuple(_align_leading(loc.indices, b_ndim, 1) for loc in locs)
        aligned_weights = tuple(
            _align_leading(loc.weights, b_ndim, 1).astype(eval_dtype) for loc in locs
        )
        in_bounds = jnp.broadcast_to(
            _align_leading(locs[0].in_bounds, b_ndim, 0), broadcast_shape
        )
        for loc in locs[1:]:
            in_bounds = in_bounds & _align_leading(loc.in_bounds, b_ndim, 0)

        if self.recomputed_in_reverse:
            raw = _contract_recomputed(
                self.stored_values,
                aligned_indices,
                aligned_weights,
                broadcast_shape,
                eval_dtype,
            )
        else:
            raw = _contract_materialized(
                self.stored_values,
                aligned_indices,
                aligned_weights,
                broadcast_shape,
                eval_dtype,
            )

        match self.value_structure:
            case "unstructured":
                reconstructed = raw
            case "cholesky-spd":
                reconstructed = _unpack_cholesky_spd(raw, self.value_shape[0])
            case _:
                assert_never(self.value_structure)

        val_ndim = len(self.value_shape)
        mask = in_bounds.reshape(broadcast_shape + (1,) * val_ndim)
        nan_value = jnp.asarray(jnp.nan, dtype=reconstructed.dtype)
        values = jnp.where(mask, reconstructed, nan_value)

        finite = (
            jnp.isfinite(values)
            if val_ndim == 0
            else jnp.all(
                jnp.isfinite(values), axis=tuple(range(b_ndim, b_ndim + val_ndim))
            )
        )
        margin = jnp.where(
            in_bounds & finite,
            jnp.zeros(broadcast_shape, dtype=eval_dtype),
            jnp.where(
                in_bounds,
                jnp.full(broadcast_shape, -jnp.inf, dtype=eval_dtype),
                jnp.full(broadcast_shape, -1.0, dtype=eval_dtype),
            ),
        )
        reasons = reason_bits_where(in_bounds, AdmissibilityReason.OUTSIDE_SUPPORT)
        reasons = reasons | reason_bits_where(
            finite | ~in_bounds, AdmissibilityReason.NONFINITE
        )
        admissibility = AdmissibilityHeader(
            margin,
            reasons,
            f"spline-table:{self.plan_id}",
            self.plan_id,
        )
        return SplineTableEvaluation(values, in_bounds, finite, admissibility)

    def evaluate(self, coordinates: Sequence[ArrayLike], /) -> SplineTableEvaluation:
        """Locate all axes and evaluate the table."""
        if isinstance(coordinates, (jax.Array, np.ndarray, str, bytes)):
            raise TypeError(
                "coordinates must be a sequence of per-axis coordinate arrays."
            )
        coords = tuple(coordinates)
        if len(coords) != len(self.axes):
            raise ValueError(
                f"Expected {len(self.axes)} coordinate arrays; got {len(coords)}."
            )
        coord_arrays = tuple(jnp.asarray(coord) for coord in coords)
        locations = tuple(
            self.locate_axis(axis, coord) for axis, coord in enumerate(coord_arrays)
        )
        evaluation = self.evaluate_located(locations)
        guarded_values = _guard_oob_spline_values(
            evaluation.values,
            evaluation.in_bounds,
            coord_arrays,
            self.value_shape,
        )
        return SplineTableEvaluation(
            guarded_values,
            evaluation.in_bounds,
            evaluation.finite,
            evaluation.admissibility,
        )


def _validate_plan_axes(axes: Sequence[SplineAxisSpec], /) -> tuple[SplineAxisSpec, ...]:
    axes_tuple = tuple(axes)
    if not axes_tuple:
        raise ValueError("SplineTablePlan requires at least one axis.")
    if any(not isinstance(axis, SplineAxisSpec) for axis in axes_tuple):
        raise TypeError("axes must contain only SplineAxisSpec instances.")
    return axes_tuple


def _preview_stored_values(
    values_host: np.ndarray,
    ndim: int,
    value_shape: tuple[int, ...],
    structure: TableValueStructure,
    /,
) -> tuple[np.ndarray, tuple[int, ...]]:
    match structure:
        case "unstructured":
            return values_host, value_shape
        case "cholesky-spd":
            if (
                len(value_shape) != 2
                or value_shape[0] != value_shape[1]
                or value_shape[0] < 1
            ):
                raise ValueError(
                    "value_structure='cholesky-spd' requires value_shape == (d, d) "
                    f"with d >= 1; got {value_shape}."
                )
            packed = _pack_cholesky_spd(values_host, value_shape[0])
            return packed, packed.shape[ndim:]
        case _:
            assert_never(structure)


def _spline_table_plan_id(
    axes_tuple: tuple[SplineAxisSpec, ...],
    frozen_values: np.ndarray,
    lower_mask: np.ndarray | None,
    upper_mask: np.ndarray | None,
    structure: TableValueStructure,
    store_float32_values: bool,
    recomputed_in_reverse: bool,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "spline-table-plan",
            "axes": tuple(
                {
                    "knots": axis.knots,
                    "scheme": axis.scheme,
                    "lower_symmetry": axis.lower_symmetry,
                    "upper_symmetry": axis.upper_symmetry,
                    "readable_bounds": axis.readable_bounds,
                }
                for axis in axes_tuple
            ),
            "values": frozen_values,
            "lower_parity": lower_mask,
            "upper_parity": upper_mask,
            "value_structure": structure,
            "store_float32_values": store_float32_values,
            "recomputed_in_reverse": recomputed_in_reverse,
        }
    )


@final
class SplineTablePlan(StrictModule, NonTrainableState):
    """Host-validated plan for a symmetry-aware N-D spline table."""

    __strict_contract__ = True

    axes: tuple[SplineAxisSpec, ...]
    values: HostFloat64[AnyShape]
    lower_parity: HostFloat64[AnyShape] | None
    upper_parity: HostFloat64[AnyShape] | None
    value_shape: tuple[int, ...] = eqx.field(static=True)
    value_structure: TableValueStructure = eqx.field(static=True)
    store_float32_values: bool = eqx.field(static=True)
    recomputed_in_reverse: bool = eqx.field(static=True)
    resources: InterpolationResourcePolicy = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        axes: Sequence[SplineAxisSpec],
        values: ConvertibleToArray,
        *,
        lower_parity: ConvertibleToArray | None = None,
        upper_parity: ConvertibleToArray | None = None,
        value_structure: TableValueStructure = "unstructured",
        store_float32_values: bool = False,
        recomputed_in_reverse: bool = True,
        resources: InterpolationResourcePolicy = InterpolationResourcePolicy(),
    ) -> None:
        axes_tuple = _validate_plan_axes(axes)
        structure = parse(value_structure, TableValueStructure, "value_structure")
        if not isinstance(store_float32_values, bool):
            raise TypeError("store_float32_values must be a bool.")
        if not isinstance(recomputed_in_reverse, bool):
            raise TypeError("recomputed_in_reverse must be a bool.")

        values_host = as_host_array(values, HostFloat64[AnyShape], "values")
        ndim = len(axes_tuple)
        grid_shape = tuple(axis.knots.size for axis in axes_tuple)
        if values_host.ndim < ndim or values_host.shape[:ndim] != grid_shape:
            raise ValueError(
                f"values must lead with grid shape {grid_shape}; got {values_host.shape}."
            )
        if not np.all(np.isfinite(values_host)):
            raise ValueError("Spline table values must be finite.")
        value_shape = values_host.shape[ndim:]

        lower_mask = _validate_parity_mask(
            lower_parity, ndim, value_shape, "lower_parity"
        )
        upper_mask = _validate_parity_mask(
            upper_parity, ndim, value_shape, "upper_parity"
        )
        packed_preview, stored_value_shape = _preview_stored_values(
            values_host, ndim, value_shape, structure
        )
        _validate_axis_parities(
            axes_tuple, lower_mask, upper_mask, value_shape, structure
        )
        _validate_plan_resources(
            axes_tuple, stored_value_shape, store_float32_values, resources
        )
        if store_float32_values:
            _validate_float32_representable(packed_preview, "Spline table values")

        frozen_values = np.array(values_host, dtype=np.float64, copy=True)
        frozen_values.setflags(write=False)

        self.axes = axes_tuple
        self.values = frozen_values
        self.lower_parity = lower_mask
        self.upper_parity = upper_mask
        self.value_shape = value_shape
        self.value_structure = structure
        self.store_float32_values = store_float32_values
        self.recomputed_in_reverse = recomputed_in_reverse
        self.resources = resources
        self.plan_id = _spline_table_plan_id(
            axes_tuple,
            frozen_values,
            lower_mask,
            upper_mask,
            structure,
            store_float32_values,
            recomputed_in_reverse,
        )

    def prepare(self) -> PreparedSplineTable:
        """Pad knots, pre-solve cubic axes on host, and stage device arrays."""
        ndim = len(self.axes)
        match self.value_structure:
            case "unstructured":
                work = np.array(self.values, dtype=np.float64, copy=True)
                stored_value_shape = self.value_shape
                lower_p = self.lower_parity
                upper_p = self.upper_parity
            case "cholesky-spd":
                dim = self.value_shape[0]
                work = _pack_cholesky_spd(self.values, dim)
                stored_value_shape = work.shape[ndim:]
                tril_rows, tril_cols = np.tril_indices(dim)
                lower_p = (
                    None
                    if self.lower_parity is None
                    else self.lower_parity[:, tril_rows, tril_cols]
                )
                upper_p = (
                    None
                    if self.upper_parity is None
                    else self.upper_parity[:, tril_rows, tril_cols]
                )
            case _:
                assert_never(self.value_structure)

        padded_knots_host: list[np.ndarray] = []
        for axis, spec in enumerate(self.axes):
            work, pk = _prepare_axis_values(
                work, axis, spec, lower_p, upper_p, stored_value_shape
            )
            padded_knots_host.append(pk)

        if not np.all(np.isfinite(work)):
            raise ValueError("Prepared spline table coefficients must be finite.")
        if self.store_float32_values:
            _validate_float32_representable(work, "Prepared spline table values")
            stored_values = jnp.asarray(work.astype(np.float32), dtype=jnp.float32)
        else:
            stored_values = jnp.asarray(work, dtype=jnp.float64)

        padded_knots = tuple(
            jnp.asarray(pk, dtype=jnp.float64) for pk in padded_knots_host
        )
        prepared_axes = tuple(PreparedSplineAxis.from_spec(spec) for spec in self.axes)
        return PreparedSplineTable(
            padded_knots=padded_knots,
            stored_values=stored_values,
            axes=prepared_axes,
            value_shape=self.value_shape,
            value_structure=self.value_structure,
            recomputed_in_reverse=self.recomputed_in_reverse,
            resources=self.resources,
            plan_id=self.plan_id,
        )


__all__ = [
    "AxisInterpolationScheme",
    "AxisSymmetryMode",
    "PreparedSplineAxis",
    "PreparedSplineTable",
    "SplineAxisLocation",
    "SplineAxisSpec",
    "SplineTableEvaluation",
    "SplineTablePlan",
    "TableValueStructure",
]
