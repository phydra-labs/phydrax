#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Directed distance bounds from triangles to a triangle surface."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .._bvh import BVHBuildPolicy, host_tree_arrays, prepare_bvh
from .._bvh_native import triangle_nearest
from .._meshcore import point_triangle_distances
from ._rational import (
    binary64_norm_lower,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
)


# A piece splits while its bound exceeds the running lower bound by this
# relative margin and it is larger than _FINEST of its original triangle.
_SPLIT_MARGIN = 1.0 / 16.0
_FINEST = 1.0 / 64.0
_SHRINK_FACTOR = 0.75

type _ExactPoint = tuple[Fraction, Fraction, Fraction]
type _ExactTriangle = tuple[_ExactPoint, _ExactPoint, _ExactPoint]


def _diameters(triangles: np.ndarray, /) -> np.ndarray:
    edges = triangles - np.roll(triangles, 1, axis=1)
    return np.max(np.linalg.norm(edges, axis=-1), axis=-1)


def _exact_difference(first: _ExactPoint, second: _ExactPoint, /) -> _ExactPoint:
    return (first[0] - second[0], first[1] - second[1], first[2] - second[2])


def _rational_triangle(corners: np.ndarray, /) -> _ExactTriangle:
    return (
        (
            Fraction(float(corners[0, 0])),
            Fraction(float(corners[0, 1])),
            Fraction(float(corners[0, 2])),
        ),
        (
            Fraction(float(corners[1, 0])),
            Fraction(float(corners[1, 1])),
            Fraction(float(corners[1, 2])),
        ),
        (
            Fraction(float(corners[2, 0])),
            Fraction(float(corners[2, 1])),
            Fraction(float(corners[2, 2])),
        ),
    )


def _exact_point_triangle_distance_squared(
    query: _ExactPoint, triangle: _ExactTriangle, /
) -> Fraction:
    """Exact rational squared Euclidean distance from ``query`` to closed ``triangle``."""
    a, b, c = triangle
    edge_ab = _exact_difference(b, a)
    edge_ac = _exact_difference(c, a)
    normal = rational_cross(edge_ab, edge_ac)
    normal_sq = rational_dot(normal, normal)
    if normal_sq > 0:
        qa = _exact_difference(query, a)
        qb = _exact_difference(query, b)
        qc = _exact_difference(query, c)
        edge_bc = _exact_difference(c, b)
        edge_ca = _exact_difference(a, c)
        if (
            rational_dot(rational_cross(edge_ab, qa), normal) >= 0
            and rational_dot(rational_cross(edge_bc, qb), normal) >= 0
            and rational_dot(rational_cross(edge_ca, qc), normal) >= 0
        ):
            height = rational_dot(qa, normal)
            return (height * height) / normal_sq
    best: Fraction | None = None
    for start, end in ((a, b), (b, c), (c, a)):
        edge = _exact_difference(end, start)
        edge_sq = rational_dot(edge, edge)
        delta = _exact_difference(query, start)
        if edge_sq == 0:
            candidate = rational_dot(delta, delta)
        else:
            parameter = rational_dot(delta, edge) / edge_sq
            if parameter < 0:
                parameter = Fraction(0)
            elif parameter > 1:
                parameter = Fraction(1)
            residual = (
                delta[0] - parameter * edge[0],
                delta[1] - parameter * edge[1],
                delta[2] - parameter * edge[2],
            )
            candidate = rational_dot(residual, residual)
        if best is None or candidate < best:
            best = candidate
    return Fraction(0) if best is None else best


def _fraction_sqrt_down(value: Fraction, /) -> float:
    if value <= 0:
        return 0.0
    root = math.sqrt(fraction_down(value))
    if not math.isfinite(root):
        return root
    while root > 0.0 and Fraction(root) * Fraction(root) > value:
        root = math.nextafter(root, 0.0)
    return root


def _certified_centroid_surface_lower(
    piece: np.ndarray,
    hint_face: int,
    surface: np.ndarray,
    face_min: np.ndarray,
    face_max: np.ndarray,
    current_lower: float,
    /,
) -> float:
    """Certified binary64 lower bound of ``dist(centroid(piece), S)``."""
    query: _ExactPoint = (
        (
            Fraction(float(piece[0, 0]))
            + Fraction(float(piece[1, 0]))
            + Fraction(float(piece[2, 0]))
        )
        / 3,
        (
            Fraction(float(piece[0, 1]))
            + Fraction(float(piece[1, 1]))
            + Fraction(float(piece[2, 1]))
        )
        / 3,
        (
            Fraction(float(piece[0, 2]))
            + Fraction(float(piece[1, 2]))
            + Fraction(float(piece[2, 2]))
        )
        / 3,
    )
    best_sq = _exact_point_triangle_distance_squared(
        query, _rational_triangle(surface[hint_face])
    )
    if best_sq == 0 or _fraction_sqrt_down(best_sq) <= current_lower:
        return 0.0
    query_low = np.asarray(
        (fraction_down(query[0]), fraction_down(query[1]), fraction_down(query[2])),
        dtype=np.float64,
    )
    query_high = np.asarray(
        (fraction_up(query[0]), fraction_up(query[1]), fraction_up(query[2])),
        dtype=np.float64,
    )
    dx_low = np.maximum(
        0.0,
        np.maximum(
            np.nextafter(face_min - query_high, -np.inf),
            np.nextafter(query_low - face_max, -np.inf),
        ),
    )
    aabb_lower = binary64_norm_lower(dx_low)
    limit = math.nextafter(math.sqrt(fraction_up(best_sq)), math.inf)
    candidates = np.flatnonzero(aabb_lower <= limit)
    order = candidates[np.argsort(aabb_lower[candidates], kind="stable")]
    for face_index in order.tolist():
        if face_index == hint_face:
            continue
        if aabb_lower[face_index] > limit:
            break
        distance_sq = _exact_point_triangle_distance_squared(
            query, _rational_triangle(surface[face_index])
        )
        if distance_sq < best_sq:
            best_sq = distance_sq
            if best_sq == 0 or _fraction_sqrt_down(best_sq) <= current_lower:
                return 0.0
            limit = math.nextafter(math.sqrt(fraction_up(best_sq)), math.inf)
    return _fraction_sqrt_down(best_sq)


def directed_distance_bounds(
    triangles: np.ndarray, vertices: np.ndarray, faces: np.ndarray, /
) -> tuple[float, float]:
    """Binary64 bounds of ``sup_x dist(x, S)`` over ``triangles`` (n, 3, 3).

    ``S`` is the surface ``vertices[faces]``. The distance to one triangle is
    convex, so over a piece it peaks at a corner: the largest corner distance
    to the triangle of ``S`` nearest the piece's centroid bounds the piece
    from above, and the exact centroid's certified distance to ``S`` bounds
    the supremum from below without trusting approximate native Gram scores.
    A piece splits into four while its bound exceeds the running lower bound
    by more than 1/16, it is larger than 1/64 of its triangle, and binary64
    subdivision strictly shrinks all four children; otherwise its conservative
    parent upper bound is retained.
    """
    pieces = np.asarray(triangles, dtype=np.float64)
    points = np.asarray(vertices, dtype=np.float64)
    rows = np.asarray(faces, dtype=np.int32)
    if pieces.shape[0] == 0:
        return 0.0, 0.0
    surface = points[rows]
    face_min = np.min(surface, axis=1)
    face_max = np.max(surface, axis=1)
    tree = host_tree_arrays(
        prepare_bvh(
            face_min,
            face_max,
            policy=BVHBuildPolicy(leaf_size=8),
            dtype=np.float64,
        )
    )
    finest = _FINEST * _diameters(pieces)
    lower = 0.0
    upper = 0.0
    while pieces.shape[0]:
        nearest = triangle_nearest(tree, points, rows, np.mean(pieces, axis=1), k=1)
        approx_lower = np.sqrt(np.maximum(nearest.distance_squared[:, 0], 0.0))
        improved = np.flatnonzero(approx_lower > lower)
        if improved.size:
            order = improved[np.argsort(approx_lower[improved])[::-1]]
            for row in order.tolist():
                if approx_lower[row] <= lower:
                    break
                certified = _certified_centroid_surface_lower(
                    pieces[row],
                    int(nearest.faces[row, 0]),
                    surface,
                    face_min,
                    face_max,
                    lower,
                )
                if certified > lower:
                    lower = certified
        corners = point_triangle_distances(
            pieces.reshape((-1, 3)), np.repeat(surface[nearest.faces[:, 0]], 3, axis=0)
        )
        bounds = np.max(corners.reshape((-1, 3)), axis=1)
        diameters = _diameters(pieces)
        done = (bounds <= lower * (1.0 + _SPLIT_MARGIN)) | (diameters <= finest)
        if np.any(done):
            upper = max(upper, float(np.max(bounds[done])))
        rest = pieces[~done]
        if rest.shape[0] == 0:
            break
        rest_bounds = bounds[~done]
        rest_diameters = diameters[~done]
        rest_finest = finest[~done]
        first, second, third = rest[:, 0], rest[:, 1], rest[:, 2]
        near = 0.5 * first + 0.5 * second
        middle = 0.5 * second + 0.5 * third
        far = 0.5 * third + 0.5 * first
        child_groups = (
            np.stack((first, near, far), axis=1),
            np.stack((near, second, middle), axis=1),
            np.stack((far, middle, third), axis=1),
            np.stack((near, middle, far), axis=1),
        )
        max_child_diameter = np.maximum.reduce(
            tuple(_diameters(group) for group in child_groups)
        )
        shrunk = np.isfinite(max_child_diameter) & (
            max_child_diameter < _SHRINK_FACTOR * rest_diameters
        )
        if np.any(~shrunk):
            upper = max(upper, float(np.max(rest_bounds[~shrunk])))
        if not np.any(shrunk):
            break
        pieces = np.concatenate(tuple(group[shrunk] for group in child_groups), axis=0)
        finest = np.tile(rest_finest[shrunk], 4)
    return lower, upper


__all__ = ["directed_distance_bounds"]
