#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Directed distance bounds from triangles to a triangle surface."""

from __future__ import annotations

import heapq
import math
from fractions import Fraction

import numpy as np

from .._bvh import BVHBuildPolicy, host_tree_arrays, prepare_bvh
from .._bvh_native import (
    bvh_exact_triangle_distance_bounds,
    EXACT_DIST_TRIANGLE_CENTROIDS,
    triangle_nearest,
)
from .._meshcore import meshcore_available, MeshcoreStatus, point_triangle_distances
from ._rational import (
    binary64_norm_lower,
    fraction_down,
    fraction_up,
    rational_cross,
    rational_dot,
    rational_point3,
    rational_sub,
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


def _rational_triangle(corners: np.ndarray, /) -> _ExactTriangle:
    return (
        rational_point3(corners[0]),
        rational_point3(corners[1]),
        rational_point3(corners[2]),
    )


def _exact_point_triangle_distance_squared(
    query: _ExactPoint, triangle: _ExactTriangle, /
) -> Fraction:
    """Exact rational squared Euclidean distance from ``query`` to closed ``triangle``."""
    a, b, c = triangle
    edge_ab = rational_sub(b, a)
    edge_ac = rational_sub(c, a)
    normal = rational_cross(edge_ab, edge_ac)
    normal_sq = rational_dot(normal, normal)
    if normal_sq > 0:
        qa = rational_sub(query, a)
        qb = rational_sub(query, b)
        qc = rational_sub(query, c)
        edge_bc = rational_sub(c, b)
        edge_ca = rational_sub(a, c)
        if (
            rational_dot(rational_cross(edge_ab, qa), normal) >= 0
            and rational_dot(rational_cross(edge_bc, qb), normal) >= 0
            and rational_dot(rational_cross(edge_ca, qc), normal) >= 0
        ):
            height = rational_dot(qa, normal)
            return (height * height) / normal_sq
    best: Fraction | None = None
    for start, end in ((a, b), (b, c), (c, a)):
        edge = rational_sub(end, start)
        edge_sq = rational_dot(edge, edge)
        delta = rational_sub(query, start)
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


def _aabb_distance_lower(
    box_min: np.ndarray,
    box_max: np.ndarray,
    query_low: np.ndarray,
    query_high: np.ndarray,
    /,
) -> np.ndarray:
    """Certified binary64 lower bound of distance from ``[query_low, query_high]`` to boxes."""
    dx_low = np.maximum(
        0.0,
        np.maximum(
            np.nextafter(box_min - query_high, -np.inf),
            np.nextafter(query_low - box_max, -np.inf),
        ),
    )
    return binary64_norm_lower(dx_low)


def _certified_centroid_surface_lower(
    piece: np.ndarray,
    hint_face: int,
    surface: np.ndarray,
    tree: tuple[np.ndarray, ...],
    current_lower: float,
    /,
) -> float:
    """Certified binary64 lower bound of ``dist(centroid(piece), S)`` via BVH pruning."""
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
    limit = math.nextafter(math.sqrt(fraction_up(best_sq)), math.inf)
    bbox_min, bbox_max, left, right, leaf_id, leaf_items, item_min, item_max = tree
    root_lower = float(
        _aabb_distance_lower(bbox_min[0], bbox_max[0], query_low, query_high)
    )
    if root_lower > limit:
        return _fraction_sqrt_down(best_sq)
    heap: list[tuple[float, int]] = [(root_lower, 0)]
    while heap:
        node_lower, node = heapq.heappop(heap)
        if node_lower > limit:
            break
        leaf = int(leaf_id[node])
        if leaf >= 0:
            raw_items = leaf_items[leaf]
            items = raw_items[raw_items >= 0]
            if not items.size:
                continue
            item_lower = _aabb_distance_lower(
                item_min[items], item_max[items], query_low, query_high
            )
            keep = np.flatnonzero(item_lower <= limit)
            if not keep.size:
                continue
            order = keep[np.argsort(item_lower[keep], kind="stable")]
            for position in order.tolist():
                if float(item_lower[position]) > limit:
                    break
                face_index = int(items[position])
                if face_index == hint_face:
                    continue
                distance_sq = _exact_point_triangle_distance_squared(
                    query, _rational_triangle(surface[face_index])
                )
                if distance_sq < best_sq:
                    best_sq = distance_sq
                    if best_sq == 0 or _fraction_sqrt_down(best_sq) <= current_lower:
                        return 0.0
                    limit = math.nextafter(math.sqrt(fraction_up(best_sq)), math.inf)
        else:
            children = np.asarray((int(left[node]), int(right[node])), dtype=np.int64)
            child_lowers = _aabb_distance_lower(
                bbox_min[children], bbox_max[children], query_low, query_high
            )
            for child, child_lower in zip(
                children.tolist(), child_lowers.tolist(), strict=True
            ):
                if child >= 0 and child_lower <= limit:
                    heapq.heappush(heap, (child_lower, child))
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
            if (
                meshcore_available()
                and np.all(np.isfinite(points))
                and np.all(np.isfinite(pieces))
            ):
                first_row = int(order[0])
                first_bounds = bvh_exact_triangle_distance_bounds(
                    tree,
                    points,
                    rows,
                    pieces[first_row : first_row + 1],
                    query_mode=EXACT_DIST_TRIANGLE_CENTROIDS,
                    hint_faces=nearest.faces[first_row : first_row + 1, 0],
                    cutoff_lower=np.asarray((lower,), dtype=np.float64),
                )
                if int(first_bounds.item_status[0]) == int(MeshcoreStatus.OK):
                    certified = float(first_bounds.lower[0])
                else:
                    certified = _certified_centroid_surface_lower(
                        pieces[first_row],
                        int(nearest.faces[first_row, 0]),
                        surface,
                        tree,
                        lower,
                    )
                if certified > lower:
                    lower = certified
                if order.size > 1:
                    rem = order[1:]
                    rem = rem[approx_lower[rem] > lower]
                    if rem.size:
                        cutoff = np.full((rem.size,), lower, dtype=np.float64)
                        batch = bvh_exact_triangle_distance_bounds(
                            tree,
                            points,
                            rows,
                            pieces[rem],
                            query_mode=EXACT_DIST_TRIANGLE_CENTROIDS,
                            hint_faces=nearest.faces[rem, 0],
                            cutoff_lower=cutoff,
                        )
                        ok = batch.item_status == int(MeshcoreStatus.OK)
                        if np.any(ok):
                            best_ok = float(np.max(batch.lower[ok]))
                            if best_ok > lower:
                                lower = best_ok
                        for idx in np.flatnonzero(~ok).tolist():
                            row = int(rem[idx])
                            if approx_lower[row] <= lower:
                                continue
                            certified = _certified_centroid_surface_lower(
                                pieces[row],
                                int(nearest.faces[row, 0]),
                                surface,
                                tree,
                                lower,
                            )
                            if certified > lower:
                                lower = certified
            else:
                for row in order.tolist():
                    if approx_lower[row] <= lower:
                        break
                    certified = _certified_centroid_surface_lower(
                        pieces[row],
                        int(nearest.faces[row, 0]),
                        surface,
                        tree,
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
