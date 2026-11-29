#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Shared exact rational 3D/2D vector, Cayley SO(3), and planar polygon helpers.

Consolidates exact rational vector operations (delegating to
``phydrax.geometry._rational``), exact SO(3, Q) Cayley rational rotation
projection, and binary64/exact 2D polygon area, point-in-polygon, and interior
overlap predicates across B-Rep modeling modules.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np

from .._rational import (
    rational_cross,
    rational_dot,
    rational_signed_area2,
    rational_sub,
    rational_vector,
)


type Vec2F = tuple[Fraction, Fraction]
type Vec3F = tuple[Fraction, Fraction, Fraction]
type Mat3F = tuple[Vec3F, Vec3F, Vec3F]

_ZERO_F = Fraction(0)
_ONE_F = Fraction(1)


# ---------------------------------------------------------------------------
# Exact rational 3D vector helpers


def vec3_add(a: Vec3F, b: Vec3F, /) -> Vec3F:
    """Exact componentwise sum of two rational 3-vectors."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec3_sub(a: Vec3F, b: Vec3F, /) -> Vec3F:
    """Exact componentwise difference of two rational 3-vectors."""
    return rational_sub(a, b)


def vec3_scale(factor: Fraction, vector: Vec3F, /) -> Vec3F:
    """Exact scalar multiple of a rational 3-vector."""
    return (factor * vector[0], factor * vector[1], factor * vector[2])


def vec3_dot(a: Vec3F, b: Vec3F, /) -> Fraction:
    """Exact dot product of two rational 3-vectors."""
    return rational_dot(a, b)


def vec3_cross(a: Vec3F, b: Vec3F, /) -> Vec3F:
    """Exact cross product of two rational 3-vectors."""
    return rational_cross(a, b)


def vec3_from_f64(values: np.ndarray, /) -> Vec3F:
    """Lift a finite binary64 3-vector to an exact rational 3-tuple."""
    arr = np.asarray(values, dtype=np.float64).reshape((3,))
    exact = rational_vector((float(arr[0]), float(arr[1]), float(arr[2])))
    return exact[0], exact[1], exact[2]


def vec3_to_f64(vector: Vec3F, /) -> np.ndarray:
    """Convert a rational 3-tuple to a float64 NumPy array."""
    return np.asarray(
        (float(vector[0]), float(vector[1]), float(vector[2])), dtype=np.float64
    )


def fraction_sqrt_exact(value: Fraction, /) -> Fraction | None:
    """Return the exact rational square root if ``value`` is a perfect square, else ``None``."""
    if value < 0:
        return None
    num_root = math.isqrt(value.numerator)
    den_root = math.isqrt(value.denominator)
    if (
        num_root * num_root == value.numerator
        and den_root * den_root == value.denominator
    ):
        return Fraction(num_root, den_root)
    return None


def plane_basis_from_normal(normal: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-handed unit tangent basis ``(e1, e2)`` orthogonal to ``normal``."""
    n = np.asarray(normal, dtype=np.float64).reshape((3,))
    n_len = float(np.linalg.norm(n))
    if n_len <= 0.0:
        raise ValueError("plane_basis_from_normal requires a nonzero normal.")
    n_unit = n / n_len
    ref = (
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        if abs(float(n_unit[0])) < 0.9
        else np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    )
    e1 = ref - float(np.dot(ref, n_unit)) * n_unit
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(n_unit, e1)
    return e1, e2


# ---------------------------------------------------------------------------
# Exact rational rotations in SO(2, Q) and SO(3, Q)


def rational_unit_angle(
    angle: float, /, *, max_denominator: int = 10**9
) -> tuple[Fraction, Fraction]:
    """Exact rational ``(cos, sin)`` on the unit circle matching ``angle``."""
    reduced = math.atan2(math.sin(angle), math.cos(angle))
    if abs(reduced) <= 1.0e-15:
        return _ONE_F, _ZERO_F
    if abs(abs(reduced) - math.pi) <= 1.0e-15:
        return Fraction(-1), _ZERO_F
    if abs(reduced - 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, _ONE_F
    if abs(reduced + 0.5 * math.pi) <= 1.0e-15:
        return _ZERO_F, Fraction(-1)
    if abs(reduced) > 0.5 * math.pi:
        shifted = reduced - math.pi if reduced > 0.0 else reduced + math.pi
        c_s, s_s = rational_unit_angle(shifted, max_denominator=max_denominator)
        return -c_s, -s_s
    half_tan = math.tan(0.5 * reduced)
    t_ex = Fraction.from_float(half_tan).limit_denominator(max_denominator)
    denom = _ONE_F + t_ex * t_ex
    return (_ONE_F - t_ex * t_ex) / denom, (2 * t_ex) / denom


def cayley_rational_rotation(
    matrix: np.ndarray,
    /,
    *,
    max_denominator: int = 10**12,
    as_columns: bool = False,
) -> Mat3F:
    """Project an SO(3) binary64 matrix to an exact rational matrix in SO(3, Q).

    Returns row vectors by default, or column vectors when ``as_columns=True``.
    """
    flips = (
        np.diag((1.0, 1.0, 1.0)),
        np.diag((1.0, -1.0, -1.0)),
        np.diag((-1.0, 1.0, -1.0)),
        np.diag((-1.0, -1.0, 1.0)),
    )
    best = max(flips, key=lambda diag: float(np.trace(diag @ matrix)))
    r_mat = best @ matrix
    eye = np.eye(3, dtype=np.float64)
    skew = np.linalg.solve(eye + r_mat, eye - r_mat)
    skew = 0.5 * (skew - skew.T)
    ax = Fraction.from_float(float(skew[2, 1])).limit_denominator(max_denominator)
    ay = Fraction.from_float(float(skew[0, 2])).limit_denominator(max_denominator)
    az = Fraction.from_float(float(skew[1, 0])).limit_denominator(max_denominator)
    denom = _ONE_F + ax * ax + ay * ay + az * az
    q_rows: Mat3F = (
        (
            (_ONE_F + ax * ax - ay * ay - az * az) / denom,
            (2 * (ax * ay + az)) / denom,
            (2 * (ax * az - ay)) / denom,
        ),
        (
            (2 * (ax * ay - az)) / denom,
            (_ONE_F - ax * ax + ay * ay - az * az) / denom,
            (2 * (ay * az + ax)) / denom,
        ),
        (
            (2 * (ax * az + ay)) / denom,
            (2 * (ay * az - ax)) / denom,
            (_ONE_F - ax * ax - ay * ay + az * az) / denom,
        ),
    )
    signs = (
        Fraction(int(best[0, 0])),
        Fraction(int(best[1, 1])),
        Fraction(int(best[2, 2])),
    )
    rows: Mat3F = (
        (signs[0] * q_rows[0][0], signs[0] * q_rows[0][1], signs[0] * q_rows[0][2]),
        (signs[1] * q_rows[1][0], signs[1] * q_rows[1][1], signs[1] * q_rows[1][2]),
        (signs[2] * q_rows[2][0], signs[2] * q_rows[2][1], signs[2] * q_rows[2][2]),
    )
    if not as_columns:
        return rows
    return (
        (rows[0][0], rows[1][0], rows[2][0]),
        (rows[0][1], rows[1][1], rows[2][1]),
        (rows[0][2], rows[1][2], rows[2][2]),
    )


# ---------------------------------------------------------------------------
# 2D polygon area and point-in-polygon helpers


def signed_area2_exact(points: Sequence[Vec2F], /) -> Fraction:
    """Return twice the exact signed area of a planar polygon."""
    return rational_signed_area2(points)


def signed_area2_f64(points: np.ndarray, /) -> float:
    """Return twice the binary64 signed area of a planar polygon ``(N, 2)``."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        return 0.0
    nxt = np.roll(pts, -1, axis=0)
    return float(np.sum(pts[:, 0] * nxt[:, 1] - pts[:, 1] * nxt[:, 0]))


def point_in_polygon_f64(
    point: np.ndarray | tuple[float, float],
    polygon: np.ndarray,
    /,
    *,
    boundary_tol: float = 1.0e-12,
    include_boundary: bool = False,
) -> bool:
    """Ray-casting planar point-in-polygon test in binary64."""
    px = float(point[0])
    py = float(point[1])
    poly = np.asarray(polygon, dtype=np.float64)
    n = poly.shape[0]
    if n < 3:
        return False
    inside = False
    tol_sq = boundary_tol * boundary_tol
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        dx, dy = x2 - x1, y2 - y1
        seg_sq = dx * dx + dy * dy
        if seg_sq > 0.0:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_sq))
            ex, ey = px - (x1 + t * dx), py - (y1 + t * dy)
            if ex * ex + ey * ey <= tol_sq:
                return include_boundary
        if (y1 > py) != (y2 > py):
            x_cross = x1 + (py - y1) * dx / dy
            if px < x_cross:
                inside = not inside
    return inside


def point_on_segment_exact(point: Vec2F, start: Vec2F, end: Vec2F, /) -> bool:
    """Exact collinearity and bounding-box test for a 2D point on a closed segment."""
    px, py = point
    x1, y1 = start
    x2, y2 = end
    if (x2 - x1) * (py - y1) != (y2 - y1) * (px - x1):
        return False
    return min(x1, x2) <= px <= max(x1, x2) and min(y1, y2) <= py <= max(y1, y2)


def point_in_polygon_exact(
    point: Vec2F,
    polygon: Sequence[Vec2F],
    /,
    *,
    include_boundary: bool = True,
) -> bool:
    """Exact rational ray-casting point-in-polygon test."""
    n = len(polygon)
    if n < 3:
        return False
    px, py = point
    inside = False
    for i in range(n):
        a = polygon[i]
        b = polygon[(i + 1) % n]
        if point_on_segment_exact(point, a, b):
            return include_boundary
        ax, ay = a
        bx, by = b
        if (ay > py) != (by > py):
            x_cross = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < x_cross:
                inside = not inside
    return inside


__all__ = [
    "Mat3F",
    "Vec2F",
    "Vec3F",
    "cayley_rational_rotation",
    "fraction_sqrt_exact",
    "plane_basis_from_normal",
    "point_in_polygon_exact",
    "point_in_polygon_f64",
    "point_on_segment_exact",
    "rational_unit_angle",
    "signed_area2_exact",
    "signed_area2_f64",
    "vec3_add",
    "vec3_cross",
    "vec3_dot",
    "vec3_from_f64",
    "vec3_scale",
    "vec3_sub",
    "vec3_to_f64",
]
