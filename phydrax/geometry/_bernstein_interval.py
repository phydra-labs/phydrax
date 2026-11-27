#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Shared outward-rounded interval and exact Bernstein polynomial algebra.

Provides one canonical substrate for 1D/2D directed-rounding binary64 interval
arithmetic, Bernstein degree elevation, de Casteljau subdivision, Rump-verified
1D/2D Bernstein multiplication and cross products, and exact rational Bernstein
to power conversions used across B-Rep and multipatch surface certification.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .._meshcore import cad_iv_bernstein_mul_2d, meshcore_available
from ._rational import fraction_down, fraction_up


type IntervalScalar = tuple[float, float]
type IntervalVec3 = tuple[np.ndarray, np.ndarray]

_FLOAT64_EPS = float(np.finfo(np.float64).eps)
_FLOAT64_UNIT = 0.5 * _FLOAT64_EPS
_FLOAT64_TINY = float(np.finfo(np.float64).tiny)


# ---------------------------------------------------------------------------
# Outward-rounded scalar interval arithmetic


def siv_add(a: IntervalScalar, b: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar interval addition."""
    return (
        math.nextafter(a[0] + b[0], -math.inf),
        math.nextafter(a[1] + b[1], math.inf),
    )


def siv_sub(a: IntervalScalar, b: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar interval subtraction."""
    return (
        math.nextafter(a[0] - b[1], -math.inf),
        math.nextafter(a[1] - b[0], math.inf),
    )


def siv_mul(a: IntervalScalar, b: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar interval multiplication."""
    p0 = a[0] * b[0]
    p1 = a[0] * b[1]
    p2 = a[1] * b[0]
    p3 = a[1] * b[1]
    return (
        math.nextafter(min(p0, p1, p2, p3), -math.inf),
        math.nextafter(max(p0, p1, p2, p3), math.inf),
    )


def siv_div(a: IntervalScalar, b: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar interval division for a denominator excluding zero."""
    if b[0] <= 0.0 <= b[1]:
        return (-math.inf, math.inf)
    inv = (
        math.nextafter(1.0 / b[1], -math.inf),
        math.nextafter(1.0 / b[0], math.inf),
    )
    return siv_mul(a, inv)


def siv_div_pos(num: IntervalScalar, den: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar interval division assuming a strictly positive denominator."""
    if den[0] <= 0.0:
        return (-math.inf, math.inf)
    inv = (
        math.nextafter(1.0 / den[1], -math.inf),
        math.nextafter(1.0 / den[0], math.inf),
    )
    return siv_mul(num, inv)


def siv_sqrt_nonneg(a: IntervalScalar, /) -> IntervalScalar:
    """Outward-rounded scalar square root clipped to nonnegative inputs."""
    lo = 0.0 if a[0] <= 0.0 else math.nextafter(math.sqrt(a[0]), -math.inf)
    hi = 0.0 if a[1] <= 0.0 else math.nextafter(math.sqrt(a[1]), math.inf)
    return max(0.0, lo), hi


# ---------------------------------------------------------------------------
# Outward-rounded array interval arithmetic


def iv_add(
    a_lo: np.ndarray | float,
    a_hi: np.ndarray | float,
    b_lo: np.ndarray | float,
    b_hi: np.ndarray | float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded array interval addition."""
    a_l = np.asarray(a_lo, dtype=np.float64)
    a_h = np.asarray(a_hi, dtype=np.float64)
    b_l = np.asarray(b_lo, dtype=np.float64)
    b_h = np.asarray(b_hi, dtype=np.float64)
    return np.nextafter(a_l + b_l, -np.inf), np.nextafter(a_h + b_h, np.inf)


def iv_sub(
    a_lo: np.ndarray | float,
    a_hi: np.ndarray | float,
    b_lo: np.ndarray | float,
    b_hi: np.ndarray | float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded array interval subtraction."""
    a_l = np.asarray(a_lo, dtype=np.float64)
    a_h = np.asarray(a_hi, dtype=np.float64)
    b_l = np.asarray(b_lo, dtype=np.float64)
    b_h = np.asarray(b_hi, dtype=np.float64)
    return np.nextafter(a_l - b_h, -np.inf), np.nextafter(a_h - b_l, np.inf)


def iv_mul(
    a_lo: np.ndarray | float,
    a_hi: np.ndarray | float,
    b_lo: np.ndarray | float,
    b_hi: np.ndarray | float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded array interval multiplication."""
    a_l = np.asarray(a_lo, dtype=np.float64)
    a_h = np.asarray(a_hi, dtype=np.float64)
    b_l = np.asarray(b_lo, dtype=np.float64)
    b_h = np.asarray(b_hi, dtype=np.float64)
    p1 = a_l * b_l
    p2 = a_l * b_h
    p3 = a_h * b_l
    p4 = a_h * b_h
    lo = np.minimum(np.minimum(p1, p2), np.minimum(p3, p4))
    hi = np.maximum(np.maximum(p1, p2), np.maximum(p3, p4))
    return np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf)


def iv_sum(
    lo_arr: np.ndarray, hi_arr: np.ndarray, axis: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded reduction sum along ``axis`` using Higham error bounds."""
    count = lo_arr.shape[axis]
    sum_lo = np.sum(lo_arr, axis=axis)
    sum_hi = np.sum(hi_arr, axis=axis)
    if count <= 1:
        return (
            np.asarray(sum_lo, dtype=np.float64),
            np.asarray(sum_hi, dtype=np.float64),
        )
    mag = np.sum(np.maximum(np.abs(lo_arr), np.abs(hi_arr)), axis=axis)
    error = (2.0 * count * _FLOAT64_EPS) * mag + count * _FLOAT64_TINY
    return (
        np.nextafter(sum_lo - error, -np.inf),
        np.nextafter(sum_hi + error, np.inf),
    )


def iv_vector_norm_upper(lo: np.ndarray, hi: np.ndarray, /) -> np.ndarray:
    """Outward-rounded upper bound on Euclidean norm along the last 3-vector axis."""
    mag = np.maximum(np.abs(lo), np.abs(hi))
    sq0 = np.nextafter(mag[..., 0] * mag[..., 0], np.inf)
    sq1 = np.nextafter(mag[..., 1] * mag[..., 1], np.inf)
    sq2 = np.nextafter(mag[..., 2] * mag[..., 2], np.inf)
    sum_sq = np.nextafter(np.nextafter(sq0 + sq1, np.inf) + sq2, np.inf)
    return np.nextafter(np.sqrt(sum_sq), np.inf)


def iv_box_norm_lower_3(lo: np.ndarray, hi: np.ndarray, /) -> float:
    """Certified lower bound on ``inf ||V||_2`` over a Bernstein/box array ``(..., 3)``."""
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return 0.0
    mid = 0.5 * (lo + hi)
    axes = tuple(range(mid.ndim - 1))
    mean_v = np.mean(mid, axis=axes) if axes else mid
    lb = 0.0
    n_hi = float(iv_vector_norm_upper(mean_v, mean_v))
    if math.isfinite(n_hi) and n_hi > 0.0:
        direction = (mean_v / n_hi) * (1.0 - 4.0 * _FLOAT64_EPS)
        if float(iv_vector_norm_upper(direction, direction)) > 1.0:
            direction = direction * (1.0 - 8.0 * _FLOAT64_EPS)
        if float(iv_vector_norm_upper(direction, direction)) <= 1.0:
            prod_lo = np.nextafter(
                np.where(direction >= 0.0, direction * lo, direction * hi), -np.inf
            )
            dot_lo, _ = iv_sum(prod_lo, prod_lo, -1)
            val = float(np.min(dot_lo))
            if math.isfinite(val):
                lb = max(lb, val)
    for comp in range(3):
        lb = max(lb, float(np.min(lo[..., comp])), float(-np.max(hi[..., comp])))
    return max(0.0, lb)


# ---------------------------------------------------------------------------
# Outward-rounded 3D interval vector arithmetic


def iv_vec3_const(vec: np.ndarray, /) -> IntervalVec3:
    """Lift a finite binary64 3-vector to a point interval 3-vector."""
    arr = np.asarray(vec, dtype=np.float64)
    return arr.copy(), arr.copy()


def iv_vec3_from_fractions(
    bounds: Sequence[tuple[Fraction, Fraction]], /
) -> IntervalVec3:
    """Convert exact rational component intervals to outward-rounded binary64 3-vectors."""
    lo = np.asarray(tuple(fraction_down(b[0]) for b in bounds), dtype=np.float64)
    hi = np.asarray(tuple(fraction_up(b[1]) for b in bounds), dtype=np.float64)
    return lo, hi


def iv_vec3_add(a: IntervalVec3, b: IntervalVec3, /) -> IntervalVec3:
    """Outward-rounded 3-vector interval addition."""
    return (
        np.nextafter(a[0] + b[0], -np.inf),
        np.nextafter(a[1] + b[1], np.inf),
    )


def iv_vec3_sub(a: IntervalVec3, b: IntervalVec3, /) -> IntervalVec3:
    """Outward-rounded 3-vector interval subtraction."""
    return (
        np.nextafter(a[0] - b[1], -np.inf),
        np.nextafter(a[1] - b[0], np.inf),
    )


def iv_vec3_scale(scalar: IntervalScalar, vec: IntervalVec3, /) -> IntervalVec3:
    """Outward-rounded product of a scalar interval and a 3-vector interval."""
    return iv_mul(scalar[0], scalar[1], vec[0], vec[1])


def iv_vec3_dot(a: IntervalVec3, b: IntervalVec3, /) -> IntervalScalar:
    """Outward-rounded dot product of two 3-vector intervals."""
    acc: IntervalScalar = (0.0, 0.0)
    for ax in range(3):
        acc = siv_add(
            acc,
            siv_mul(
                (float(a[0][ax]), float(a[1][ax])),
                (float(b[0][ax]), float(b[1][ax])),
            ),
        )
    return acc


def iv_vec3_cross(a: IntervalVec3, b: IntervalVec3, /) -> IntervalVec3:
    """Outward-rounded cross product of two 3-vector intervals."""
    lo = np.empty((3,), dtype=np.float64)
    hi = np.empty((3,), dtype=np.float64)
    for ax, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
        p1 = siv_mul(
            (float(a[0][i]), float(a[1][i])),
            (float(b[0][j]), float(b[1][j])),
        )
        p2 = siv_mul(
            (float(a[0][j]), float(a[1][j])),
            (float(b[0][i]), float(b[1][i])),
        )
        lo[ax], hi[ax] = siv_sub(p1, p2)
    return lo, hi


def iv_vec3_norm_sq(a: IntervalVec3, /) -> IntervalScalar:
    """Outward-rounded squared Euclidean norm of a 3-vector interval."""
    acc: IntervalScalar = (0.0, 0.0)
    for ax in range(3):
        c0, c1 = float(a[0][ax]), float(a[1][ax])
        if c0 <= 0.0 <= c1:
            sq_lo = 0.0
            sq_hi = max(c0 * c0, c1 * c1)
        else:
            sq_lo = min(c0 * c0, c1 * c1)
            sq_hi = max(c0 * c0, c1 * c1)
        acc = siv_add(
            acc,
            (
                max(0.0, math.nextafter(sq_lo, -math.inf)),
                math.nextafter(sq_hi, math.inf),
            ),
        )
    return max(0.0, acc[0]), acc[1]


def iv_vec3_norm_upper(a: IntervalVec3, /) -> float:
    """Outward-rounded upper bound on the Euclidean norm of a 3-vector interval."""
    return siv_sqrt_nonneg(iv_vec3_norm_sq(a))[1]


def iv_vec3_norm_lower(a: IntervalVec3, /) -> float:
    """Outward-rounded lower bound on the Euclidean norm of a 3-vector interval."""
    return siv_sqrt_nonneg(iv_vec3_norm_sq(a))[0]


# ---------------------------------------------------------------------------
# Cached binomial and Bernstein transformation tables


@lru_cache(maxsize=64)
def binomial_row_f64(degree: int, /) -> np.ndarray:
    """Cached float64 binomial row ``[C(degree, 0), ..., C(degree, degree)]``."""
    arr = np.asarray(
        [math.comb(degree, idx) for idx in range(degree + 1)], dtype=np.float64
    )
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=64)
def binomial_weight_bounds(
    left_degree: int, right_degree: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Directed binary64 enclosures of ``C(p,i)*C(q,j)/C(p+q,i+j)``."""
    total = left_degree + right_degree
    w_lo = np.zeros((total + 1, left_degree + 1, right_degree + 1), dtype=np.float64)
    w_hi = np.zeros((total + 1, left_degree + 1, right_degree + 1), dtype=np.float64)
    for i in range(left_degree + 1):
        for j in range(right_degree + 1):
            num = math.comb(left_degree, i) * math.comb(right_degree, j)
            den = math.comb(total, i + j)
            ratio = Fraction(num, den)
            w_lo[i + j, i, j] = fraction_down(ratio)
            w_hi[i + j, i, j] = fraction_up(ratio)
    w_lo.setflags(write=False)
    w_hi.setflags(write=False)
    return w_lo, w_hi


@lru_cache(maxsize=64)
def _elevation_weight_bounds(
    from_degree: int, to_degree: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Directed binary64 enclosures of the degree-elevation matrix."""
    delta = to_degree - from_degree
    w_lo = np.zeros((to_degree + 1, from_degree + 1), dtype=np.float64)
    w_hi = np.zeros((to_degree + 1, from_degree + 1), dtype=np.float64)
    for row in range(to_degree + 1):
        denom = math.comb(to_degree, row)
        start = max(0, row - delta)
        stop = min(from_degree, row)
        for col in range(start, stop + 1):
            num = math.comb(from_degree, col) * math.comb(delta, row - col)
            ratio = Fraction(num, denom)
            w_lo[row, col] = fraction_down(ratio)
            w_hi[row, col] = fraction_up(ratio)
    w_lo.setflags(write=False)
    w_hi.setflags(write=False)
    return w_lo, w_hi


@lru_cache(maxsize=64)
def bernstein_elevation_matrix(from_degree: int, to_degree: int, /) -> np.ndarray:
    """Float64 Bernstein degree-elevation matrix of shape ``(to_degree+1, from_degree+1)``."""
    delta = to_degree - from_degree
    if delta < 0:
        raise ValueError("to_degree must be at least from_degree.")
    mat = np.zeros((to_degree + 1, from_degree + 1), dtype=np.float64)
    for row in range(to_degree + 1):
        denom = math.comb(to_degree, row)
        for col in range(max(0, row - delta), min(from_degree, row) + 1):
            mat[row, col] = (
                math.comb(from_degree, col) * math.comb(delta, row - col)
            ) / denom
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=64)
def bernstein_split_half_matrices(degree: int, /) -> tuple[np.ndarray, np.ndarray]:
    """De Casteljau midpoint subdivision matrices ``(left, right)`` of shape ``(d+1, d+1)``."""
    left = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    right = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for row in range(degree + 1):
        scale_left = 0.5**row
        for col in range(row + 1):
            left[row, col] = math.comb(row, col) * scale_left
        scale_right = 0.5 ** (degree - row)
        for col in range(row, degree + 1):
            right[row, col] = math.comb(degree - row, col - row) * scale_right
    left.setflags(write=False)
    right.setflags(write=False)
    return left, right


@lru_cache(maxsize=64)
def bernstein_derivative_matrix(degree: int, /) -> np.ndarray:
    """Derivative operator from degree ``d`` to degree ``d-1`` Bernstein basis."""
    if degree < 1:
        raise ValueError("Bernstein derivative requires degree >= 1.")
    mat = np.zeros((degree, degree + 1), dtype=np.float64)
    scale = float(degree)
    for idx in range(degree):
        mat[idx, idx] = -scale
        mat[idx, idx + 1] = scale
    mat.setflags(write=False)
    return mat


def bernstein_basis_values(degree: int, t: float, /) -> np.ndarray:
    """Evaluate all ``degree + 1`` Bernstein basis polynomials at ``t`` in ``[0, 1]``."""
    om = 1.0 - t
    coeffs = binomial_row_f64(degree)
    powers_t = np.asarray([t**idx for idx in range(degree + 1)], dtype=np.float64)
    powers_om = np.asarray(
        [om ** (degree - idx) for idx in range(degree + 1)], dtype=np.float64
    )
    return coeffs * powers_t * powers_om


@lru_cache(maxsize=128)
def _conv1d_reduction_matrix(m1: int, m2: int, /) -> np.ndarray:
    """Exact binary 0/1 reduction matrix mapping flattened ``(m1, m2)`` to ``(m1+m2-1,)``."""
    mat = np.zeros((m1 + m2 - 1, m1 * m2), dtype=np.float64)
    for i in range(m1):
        for j in range(m2):
            mat[i + j, i * m2 + j] = 1.0
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=128)
def _bernstein_2d_scales(
    pu1: int, pv1: int, pu2: int, pv2: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached binomial scaling grids and directed inverse output scales for 2D product."""
    cu1 = binomial_row_f64(pu1)
    cv1 = binomial_row_f64(pv1)
    cu2 = binomial_row_f64(pu2)
    cv2 = binomial_row_f64(pv2)
    cu_o = binomial_row_f64(pu1 + pu2)
    cv_o = binomial_row_f64(pv1 + pv2)
    sc1 = (cu1[:, None] * cv1[None, :])[:, :, None]
    sc2 = (cu2[:, None] * cv2[None, :])[:, :, None]
    sc_out = (cu_o[:, None] * cv_o[None, :])[:, :, None]
    inv_lo = np.nextafter(1.0 / sc_out, -np.inf)
    inv_hi = np.nextafter(1.0 / sc_out, np.inf)
    for arr in (sc1, sc2, inv_lo, inv_hi):
        arr.setflags(write=False)
    return sc1, sc2, inv_lo, inv_hi


def _conv2d_fast(x: np.ndarray, y: np.ndarray, /) -> np.ndarray:
    """Vectorized 2D discrete convolution of ``(m1, n1, T)`` and ``(m2, n2, T)``."""
    m1, n1, t_dim = x.shape
    m2, n2, _ = y.shape
    mu = m1 + m2 - 1
    nv = n1 + n2 - 1
    if m1 * m2 <= 256 and n1 * n2 <= 256:
        mat_u = _conv1d_reduction_matrix(m1, m2)
        mat_v = _conv1d_reduction_matrix(n1, n2)
        prod = x[:, None, :, None, :] * y[None, :, None, :, :]
        if t_dim == 1:
            mat = prod.reshape((m1 * m2, n1 * n2))
            return ((mat_u @ mat) @ mat_v.T)[:, :, None]
        stage = (mat_u @ prod.reshape((m1 * m2, n1 * n2 * t_dim))).reshape(
            (mu, n1 * n2, t_dim)
        )
        stage_t = np.swapaxes(stage, 1, 2).reshape((mu * t_dim, n1 * n2))
        out_t = (stage_t @ mat_v.T).reshape((mu, t_dim, nv))
        return np.swapaxes(out_t, 1, 2)
    out = np.zeros((mu, nv, t_dim), dtype=np.float64)
    if m1 * n1 <= m2 * n2:
        for i in range(m1):
            for j in range(n1):
                out[i : i + m2, j : j + n2, :] += x[i, j, :][None, None, :] * y
    else:
        for i in range(m2):
            for j in range(n2):
                out[i : i + m1, j : j + n1, :] += x * y[i, j, :][None, None, :]
    return out


# ---------------------------------------------------------------------------
# Outward-rounded 1D and 2D Bernstein polynomial operations


def iv_split_half_axis0(
    lo: np.ndarray, hi: np.ndarray, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Outward-rounded de Casteljau midpoint subdivision along axis 0."""
    degree = lo.shape[0] - 1
    left_lo = [lo[0]]
    left_hi = [hi[0]]
    right_lo = [lo[-1]]
    right_hi = [hi[-1]]
    cur_lo, cur_hi = lo, hi
    for _ in range(degree):
        cur_lo = np.nextafter(0.5 * (cur_lo[:-1] + cur_lo[1:]), -np.inf)
        cur_hi = np.nextafter(0.5 * (cur_hi[:-1] + cur_hi[1:]), np.inf)
        left_lo.append(cur_lo[0])
        left_hi.append(cur_hi[0])
        right_lo.append(cur_lo[-1])
        right_hi.append(cur_hi[-1])
    return (
        (np.stack(left_lo, axis=0), np.stack(left_hi, axis=0)),
        (np.stack(right_lo[::-1], axis=0), np.stack(right_hi[::-1], axis=0)),
    )


def iv_split_bezier_2d(
    lo: np.ndarray, hi: np.ndarray, axis: int, /
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Outward-rounded de Casteljau midpoint subdivision along axis 0 or 1."""
    if axis == 0:
        return iv_split_half_axis0(lo, hi)
    (a_lo, a_hi), (b_lo, b_hi) = iv_split_half_axis0(
        np.swapaxes(lo, 0, 1), np.swapaxes(hi, 0, 1)
    )
    return (
        (np.swapaxes(a_lo, 0, 1), np.swapaxes(a_hi, 0, 1)),
        (np.swapaxes(b_lo, 0, 1), np.swapaxes(b_hi, 0, 1)),
    )


def iv_elevate_1d(
    lo: np.ndarray, hi: np.ndarray, to_degree: int, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein degree elevation along axis 0."""
    from_degree = lo.shape[0] - 1
    if from_degree == to_degree:
        return lo, hi
    if to_degree < from_degree:
        raise ValueError("to_degree must be at least current degree.")
    w_lo, w_hi = _elevation_weight_bounds(from_degree, to_degree)
    tail = lo.shape[1:]
    lo_flat = lo.reshape((from_degree + 1, -1))
    hi_flat = hi.reshape((from_degree + 1, -1))
    pl, ph = iv_mul(
        w_lo[:, :, None],
        w_hi[:, :, None],
        lo_flat[None, :, :],
        hi_flat[None, :, :],
    )
    out_lo, out_hi = iv_sum(pl, ph, 1)
    return out_lo.reshape((to_degree + 1, *tail)), out_hi.reshape((to_degree + 1, *tail))


def iv_bernstein_mul_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein polynomial product along axis 0."""
    d1 = a_lo.shape[0] - 1
    d2 = b_lo.shape[0] - 1
    total = d1 + d2
    tail = np.broadcast_shapes(a_lo.shape[1:], b_lo.shape[1:])
    a_l = np.broadcast_to(a_lo, (d1 + 1, *tail))
    a_h = np.broadcast_to(a_hi, (d1 + 1, *tail))
    b_l = np.broadcast_to(b_lo, (d2 + 1, *tail))
    b_h = np.broadcast_to(b_hi, (d2 + 1, *tail))
    w_lo, w_hi = binomial_weight_bounds(d1, d2)
    out_lo = np.empty((total + 1, *tail), dtype=np.float64)
    out_hi = np.empty((total + 1, *tail), dtype=np.float64)
    for k in range(total + 1):
        i_start = max(0, k - d2)
        i_stop = min(d1, k)
        idx_i = np.arange(i_start, i_stop + 1)
        idx_j = k - idx_i
        pl, ph = iv_mul(a_l[idx_i], a_h[idx_i], b_l[idx_j], b_h[idx_j])
        shape_w = (idx_i.shape[0],) + (1,) * len(tail)
        wl, wh = iv_mul(
            w_lo[k, idx_i, idx_j].reshape(shape_w),
            w_hi[k, idx_i, idx_j].reshape(shape_w),
            pl,
            ph,
        )
        out_lo[k], out_hi[k] = iv_sum(wl, wh, 0)
    return out_lo, out_hi


def iv_bernstein_cross_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein cross product of 3-vector polynomials."""
    comps_lo: list[np.ndarray] = []
    comps_hi: list[np.ndarray] = []
    for c1, c2 in ((1, 2), (2, 0), (0, 1)):
        p1_lo, p1_hi = iv_bernstein_mul_1d(
            a_lo[..., c1], a_hi[..., c1], b_lo[..., c2], b_hi[..., c2]
        )
        p2_lo, p2_hi = iv_bernstein_mul_1d(
            a_lo[..., c2], a_hi[..., c2], b_lo[..., c1], b_hi[..., c1]
        )
        dl, dh = iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)
        comps_lo.append(dl)
        comps_hi.append(dh)
    return np.stack(comps_lo, axis=-1), np.stack(comps_hi, axis=-1)


def iv_bernstein_dot_1d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Outward-rounded 1D Bernstein dot product of 3-vector polynomials."""
    terms_lo: list[np.ndarray] = []
    terms_hi: list[np.ndarray] = []
    for comp in range(3):
        pl, ph = iv_bernstein_mul_1d(
            a_lo[..., comp], a_hi[..., comp], b_lo[..., comp], b_hi[..., comp]
        )
        terms_lo.append(pl)
        terms_hi.append(ph)
    return iv_sum(np.stack(terms_lo, axis=0), np.stack(terms_hi, axis=0), 0)


def iv_bernstein_mul_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Rump-verified outward-rounded 2D Bernstein product along axes (0, 1)."""
    pu1, pv1 = a_lo.shape[0] - 1, a_lo.shape[1] - 1
    pu2, pv2 = b_lo.shape[0] - 1, b_lo.shape[1] - 1
    pu = pu1 + pu2
    pv = pv1 + pv2
    tail = np.broadcast_shapes(a_lo.shape[2:], b_lo.shape[2:])
    a_lo_b = np.broadcast_to(a_lo, (pu1 + 1, pv1 + 1, *tail)).reshape(
        (pu1 + 1, pv1 + 1, -1)
    )
    a_hi_b = np.broadcast_to(a_hi, (pu1 + 1, pv1 + 1, *tail)).reshape(
        (pu1 + 1, pv1 + 1, -1)
    )
    b_lo_b = np.broadcast_to(b_lo, (pu2 + 1, pv2 + 1, *tail)).reshape(
        (pu2 + 1, pv2 + 1, -1)
    )
    b_hi_b = np.broadcast_to(b_hi, (pu2 + 1, pv2 + 1, *tail)).reshape(
        (pu2 + 1, pv2 + 1, -1)
    )
    if not (
        np.all(np.isfinite(a_lo_b))
        and np.all(np.isfinite(a_hi_b))
        and np.all(np.isfinite(b_lo_b))
        and np.all(np.isfinite(b_hi_b))
    ):
        shape = (pu + 1, pv + 1, *tail)
        return (
            np.full(shape, -np.inf, dtype=np.float64),
            np.full(shape, np.inf, dtype=np.float64),
        )
    if meshcore_available():
        out_lo, out_hi = cad_iv_bernstein_mul_2d(a_lo_b, a_hi_b, b_lo_b, b_hi_b)
        return out_lo.reshape((pu + 1, pv + 1, *tail)), out_hi.reshape(
            (pu + 1, pv + 1, *tail)
        )

    m_a = 0.5 * (a_lo_b + a_hi_b)
    r_a = np.nextafter(np.maximum(m_a - a_lo_b, a_hi_b - m_a), np.inf)
    m_b = 0.5 * (b_lo_b + b_hi_b)
    r_b = np.nextafter(np.maximum(m_b - b_lo_b, b_hi_b - m_b), np.inf)

    sc1, sc2, inv_lo, inv_hi = _bernstein_2d_scales(pu1, pv1, pu2, pv2)
    ma_s = sc1 * m_a
    ra_s = sc1 * r_a
    mb_s = sc2 * m_b
    rb_s = sc2 * r_b
    abs_ma = np.abs(ma_s)
    abs_mb = np.abs(mb_s)

    mid_conv = _conv2d_fast(ma_s, mb_s)
    abs_conv = _conv2d_fast(abs_ma, abs_mb)
    rad_conv = (
        _conv2d_fast(abs_ma, rb_s) + _conv2d_fast(ra_s, abs_mb) + _conv2d_fast(ra_s, rb_s)
    )
    k_terms = (pu1 + 1) * (pu2 + 1) + (pv1 + 1) * (pv2 + 1) + 8
    gamma_k = (k_terms * _FLOAT64_UNIT) / (1.0 - k_terms * _FLOAT64_UNIT)
    rad_tot = np.nextafter(
        (1.0 + 4.0 * gamma_k) * rad_conv
        + 2.0 * gamma_k * abs_conv
        + k_terms * _FLOAT64_TINY,
        np.inf,
    )
    raw_lo = np.nextafter(mid_conv - rad_tot, -np.inf)
    raw_hi = np.nextafter(mid_conv + rad_tot, np.inf)
    out_lo, out_hi = iv_mul(raw_lo, raw_hi, inv_lo, inv_hi)
    return out_lo.reshape((pu + 1, pv + 1, *tail)), out_hi.reshape(
        (pu + 1, pv + 1, *tail)
    )


def iv_bernstein_cross_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized outward-rounded 2D Bernstein cross product of ``(pu+1, pv+1, 3)`` nets."""
    a_c1_lo = np.stack((a_lo[:, :, 1], a_lo[:, :, 2], a_lo[:, :, 0]), axis=-1)
    a_c1_hi = np.stack((a_hi[:, :, 1], a_hi[:, :, 2], a_hi[:, :, 0]), axis=-1)
    b_c2_lo = np.stack((b_lo[:, :, 2], b_lo[:, :, 0], b_lo[:, :, 1]), axis=-1)
    b_c2_hi = np.stack((b_hi[:, :, 2], b_hi[:, :, 0], b_hi[:, :, 1]), axis=-1)
    a_c2_lo = np.stack((a_lo[:, :, 2], a_lo[:, :, 0], a_lo[:, :, 1]), axis=-1)
    a_c2_hi = np.stack((a_hi[:, :, 2], a_hi[:, :, 0], a_hi[:, :, 1]), axis=-1)
    b_c1_lo = np.stack((b_lo[:, :, 1], b_lo[:, :, 2], b_lo[:, :, 0]), axis=-1)
    b_c1_hi = np.stack((b_hi[:, :, 1], b_hi[:, :, 2], b_hi[:, :, 0]), axis=-1)
    p1_lo, p1_hi = iv_bernstein_mul_2d(a_c1_lo, a_c1_hi, b_c2_lo, b_c2_hi)
    p2_lo, p2_hi = iv_bernstein_mul_2d(a_c2_lo, a_c2_hi, b_c1_lo, b_c1_hi)
    return iv_sub(p1_lo, p1_hi, p2_lo, p2_hi)


def iv_bernstein_dot_2d(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized outward-rounded 2D Bernstein dot product of ``(pu+1, pv+1, 3)`` nets."""
    prod_lo, prod_hi = iv_bernstein_mul_2d(a_lo, a_hi, b_lo, b_hi)
    return iv_sum(prod_lo, prod_hi, -1)


# ---------------------------------------------------------------------------
# Exact rational 1D Bernstein and power-basis conversions


def exact_trim_poly(poly: Sequence[Fraction], /) -> tuple[Fraction, ...]:
    """Strip trailing exact zero coefficients, retaining at least ``(Fraction(0),)``."""
    values = list(poly)
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    return tuple(values) if values else (Fraction(0),)


def exact_bernstein_to_power(coefficients: Sequence[Fraction], /) -> tuple[Fraction, ...]:
    """Convert exact 1D Bernstein coefficients on ``[0, 1]`` to monomial power basis."""
    degree = len(coefficients) - 1
    power = [Fraction(0)] * (degree + 1)
    for index, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        c_di = math.comb(degree, index)
        for exponent in range(index, degree + 1):
            sign = -1 if (exponent - index) & 1 else 1
            power[exponent] += (
                coefficient * c_di * math.comb(degree - index, exponent - index) * sign
            )
    return exact_trim_poly(power)


def exact_power_to_bernstein(
    poly: Sequence[Fraction], degree: int, /
) -> tuple[Fraction, ...]:
    """Convert exact monomial power coefficients to degree-``degree`` Bernstein basis."""
    if len(poly) - 1 > degree:
        raise ValueError("Bernstein degree must cover the polynomial degree.")
    max_src = len(poly) - 1
    return tuple(
        sum(
            (
                poly[index] * Fraction(math.comb(target, index), math.comb(degree, index))
                for index in range(min(target, max_src) + 1)
            ),
            Fraction(0),
        )
        for target in range(degree + 1)
    )


def exact_bernstein_bisect(
    coefficients: Sequence[Fraction], /
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """Exact de Casteljau midpoint subdivision of a 1D Bernstein polynomial."""
    left = [coefficients[0]]
    right = [coefficients[-1]]
    row = list(coefficients)
    while len(row) > 1:
        row = [(row[index] + row[index + 1]) / 2 for index in range(len(row) - 1)]
        left.append(row[0])
        right.append(row[-1])
    return tuple(left), tuple(reversed(right))


__all__ = [
    "IntervalScalar",
    "IntervalVec3",
    "bernstein_basis_values",
    "bernstein_derivative_matrix",
    "bernstein_elevation_matrix",
    "bernstein_split_half_matrices",
    "binomial_row_f64",
    "binomial_weight_bounds",
    "exact_bernstein_bisect",
    "exact_bernstein_to_power",
    "exact_power_to_bernstein",
    "exact_trim_poly",
    "iv_add",
    "iv_bernstein_cross_1d",
    "iv_bernstein_cross_2d",
    "iv_bernstein_dot_1d",
    "iv_bernstein_dot_2d",
    "iv_bernstein_mul_1d",
    "iv_bernstein_mul_2d",
    "iv_box_norm_lower_3",
    "iv_elevate_1d",
    "iv_mul",
    "iv_split_bezier_2d",
    "iv_split_half_axis0",
    "iv_sub",
    "iv_sum",
    "iv_vec3_add",
    "iv_vec3_const",
    "iv_vec3_cross",
    "iv_vec3_dot",
    "iv_vec3_from_fractions",
    "iv_vec3_norm_lower",
    "iv_vec3_norm_sq",
    "iv_vec3_norm_upper",
    "iv_vec3_scale",
    "iv_vec3_sub",
    "iv_vector_norm_upper",
    "siv_add",
    "siv_div",
    "siv_div_pos",
    "siv_mul",
    "siv_sqrt_nonneg",
    "siv_sub",
]
