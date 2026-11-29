#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""STEP direction intent and directed affine-pose enclosures."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from ..geometry._rational import (
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
    rational_vector,
    RationalVector,
)
from ..geometry.brep._exact import square_root_interval
from ._cad import refuse


def _product_interval(
    first: tuple[Fraction, Fraction], second: tuple[Fraction, Fraction], /
) -> tuple[Fraction, Fraction]:
    products = tuple(a * b for a in first for b in second)
    return min(products), max(products)


def _canonical_unit_axis(vector: np.ndarray, /) -> tuple[int, float] | None:
    """Return ``(axis_index, sign)`` when ``vector`` is an exact signed basis axis."""
    v0, v1, v2 = float(vector[0]), float(vector[1]), float(vector[2])
    if v1 == 0.0 and v2 == 0.0 and (v0 == 1.0 or v0 == -1.0):
        return 0, v0
    if v0 == 0.0 and v2 == 0.0 and (v1 == 1.0 or v1 == -1.0):
        return 1, v1
    if v0 == 0.0 and v1 == 0.0 and (v2 == 1.0 or v2 == -1.0):
        return 2, v2
    return None


def _normalized(
    vector: RationalVector, label: str, /
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Enclose normalization after rational rescaling prevents overflow."""
    scale = max(abs(value) for value in vector)
    if scale == 0:
        raise refuse(
            "unsupported-entity",
            label,
            "Placement directions must be nonzero; got a degenerate frame.",
        )
    scaled = tuple(value / scale for value in vector)
    dot_sq = rational_dot(scaled, scaled)
    if dot_sq == 1:
        return tuple((value, value) for value in scaled)
    lo, hi = square_root_interval(dot_sq)
    if lo <= 0.0 or not np.isfinite(hi):
        raise refuse(
            "unsupported-entity",
            label,
            "Placement direction normalization must be certified; got unresolved bounds.",
        )
    denominator = (Fraction(lo), Fraction(hi))
    return tuple(
        (
            min(value / denominator[0], value / denominator[1]),
            max(value / denominator[0], value / denominator[1]),
        )
        for value in scaled
    )


def _fill_translation(
    matrix: np.ndarray,
    envelope: np.ndarray,
    translation: np.ndarray,
    translation_scale: Fraction | None,
    label: str,
    /,
) -> None:
    if translation_scale is None or translation_scale == 1:
        for row in range(3):
            val = float(translation[row])
            matrix[row, 3] = val
            envelope[0, row, 3] = val
            envelope[1, row, 3] = val
        return
    for row in range(3):
        exact_translation = Fraction(float(translation[row])) * translation_scale
        lo = fraction_down(exact_translation)
        hi = fraction_up(exact_translation)
        represented = float(exact_translation)
        if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(represented)):
            raise refuse(
                "malformed",
                label,
                "Scaled placement origin must remain finite in binary64.",
            )
        matrix[row, 3] = represented
        envelope[0, row, 3] = lo
        envelope[1, row, 3] = hi


def source_frame(
    first_axis: np.ndarray,
    third_axis: np.ndarray,
    translation: np.ndarray,
    label: str,
    /,
    *,
    second_axis: np.ndarray | None = None,
    translation_scale: Fraction | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Enclose the proper frame defined by source direction projection."""
    values = (first_axis, third_axis, translation)
    if any(value.shape != (3,) or not np.all(np.isfinite(value)) for value in values):
        raise refuse(
            "malformed",
            label,
            "Placement directions and origin must be finite three-vectors; got invalid values.",
        )
    if translation_scale is not None and translation_scale <= 0:
        raise refuse(
            "units",
            label,
            "Placement translation scale must be strictly positive.",
        )
    if second_axis is not None and (
        second_axis.shape != (3,) or not np.all(np.isfinite(second_axis))
    ):
        raise refuse(
            "malformed",
            label,
            "Placement second direction must be a finite three-vector; got invalid values.",
        )

    # Fast exact path for canonical signed coordinate-axis orthogonal frames.
    c_first = _canonical_unit_axis(first_axis)
    c_third = _canonical_unit_axis(third_axis)
    if c_first is not None and c_third is not None and c_first[0] != c_third[0]:
        i_x, s_x = c_first
        i_z, s_z = c_third
        y_vec = np.cross(third_axis, first_axis)
        if second_axis is None or float(second_axis @ y_vec) > 0.0:
            matrix = np.zeros((3, 4), dtype=np.float64)
            matrix[i_x, 0] = s_x
            matrix[:, 1] = y_vec
            matrix[i_z, 2] = s_z
            envelope = np.empty((2, 3, 4), dtype=np.float64)
            envelope[0, :, :3] = matrix[:, :3]
            envelope[1, :, :3] = matrix[:, :3]
            _fill_translation(matrix, envelope, translation, translation_scale, label)
            return matrix, envelope

    first, third = rational_vector(first_axis), rational_vector(third_axis)
    transverse = rational_cross(third, first)
    if second_axis is not None:
        if rational_dot(rational_vector(second_axis), transverse) <= 0:
            raise refuse(
                "unsupported-entity",
                label,
                "Placement directions must define a proper frame; got reflection or degeneracy.",
            )
    projected = rational_cross(transverse, third)
    x, z = _normalized(projected, label), _normalized(third, label)
    y = []
    for axis in range(3):
        following, preceding = (axis + 1) % 3, (axis + 2) % 3
        positive = _product_interval(z[following], x[preceding])
        negative = _product_interval(z[preceding], x[following])
        y.append((positive[0] - negative[1], positive[1] - negative[0]))
    envelope = np.empty((2, 3, 4), dtype=np.float64)
    matrix = np.empty((3, 4), dtype=np.float64)
    for row in range(3):
        for column, interval in enumerate((x[row], y[row], z[row])):
            envelope[0, row, column] = fraction_down(interval[0])
            envelope[1, row, column] = fraction_up(interval[1])
            matrix[row, column] = float(sum(interval, Fraction(0)) / 2)
    _fill_translation(matrix, envelope, translation, translation_scale, label)
    return matrix, envelope


def compose_enclosures(outer: np.ndarray, inner: np.ndarray, /) -> np.ndarray:
    """Enclose affine composition without rounding any rational intermediate."""
    result = np.empty((2, 3, 4), dtype=np.float64)
    for row in range(3):
        for column in range(4):
            low, high = Fraction(0), Fraction(0)
            for axis in range(3):
                term = _product_interval(
                    (
                        Fraction(float(outer[0, row, axis])),
                        Fraction(float(outer[1, row, axis])),
                    ),
                    (
                        Fraction(float(inner[0, axis, column])),
                        Fraction(float(inner[1, axis, column])),
                    ),
                )
                low += term[0]
                high += term[1]
            if column == 3:
                low += Fraction(float(outer[0, row, 3]))
                high += Fraction(float(outer[1, row, 3]))
            result[0, row, column], result[1, row, column] = (
                fraction_down(low),
                fraction_up(high),
            )
    return result


def inverse_enclosure(envelope: np.ndarray, /) -> np.ndarray:
    """Enclose inverse source pose using the source rotation transpose."""
    transpose = np.zeros((2, 3, 4), dtype=np.float64)
    transpose[:, :, :3] = envelope[:, :, :3].transpose((0, 2, 1))
    shift = np.zeros((2, 3, 4), dtype=np.float64)
    shift[:, :, :3] = np.eye(3, dtype=np.float64)
    shift[0, :, 3], shift[1, :, 3] = -envelope[1, :, 3], -envelope[0, :, 3]
    return compose_enclosures(transpose, shift)


def pose_deviation_bounds(
    matrix: np.ndarray, envelope: np.ndarray, /
) -> tuple[float, float]:
    """Bound rotation operator and translation errors by enclosed Euclidean norms."""
    entries = pose_entry_error_bounds(matrix, envelope)
    rotation_squared = sum(
        (Fraction(float(value)) ** 2 for value in entries[:, :3].flat),
        Fraction(0),
    )
    translation_squared = sum(
        (Fraction(float(value)) ** 2 for value in entries[:, 3]),
        Fraction(0),
    )
    return square_root_interval(rotation_squared)[1], square_root_interval(
        translation_squared
    )[1]


def pose_entry_error_bounds(matrix: np.ndarray, envelope: np.ndarray, /) -> np.ndarray:
    """Enclose each source affine coefficient's absolute represented error."""
    result = np.empty((3, 4), dtype=np.float64)
    for row in range(3):
        for column in range(4):
            value = Fraction(float(matrix[row, column]))
            error = max(
                abs(value - Fraction(float(envelope[0, row, column]))),
                abs(value - Fraction(float(envelope[1, row, column]))),
            )
            result[row, column] = fraction_up(error)
    return result
