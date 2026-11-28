#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact welded triangle-pair intersection predicates."""

from __future__ import annotations

from typing import Any

import numpy as np

from .._geometry_predicates import (
    orient2d,
    orient3d,
    PredicateMode,
    resolve_host_predicate_mode,
    segment_intersections_2d,
    SegmentIntersectionStatus,
)
from .._meshcore import (
    IntersectionClass,
    MeshcoreStatus,
    triangle_intersection_classes,
)


def _signs(result: Any) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(result.signs, dtype=np.int8), np.asarray(
        result.certain, dtype=np.bool_
    )


# Meshcore adaptive predicates are used when available; the exact dyadic host
# route resolves filtered-uncertain signs otherwise.
def _orient3d(a: Any, b: Any, c: Any, d: Any, /) -> tuple[np.ndarray, np.ndarray]:
    mode = resolve_host_predicate_mode(PredicateMode.EXACT)
    return _signs(orient3d(a, b, c, d, mode=mode))


def _orient2d(a: Any, b: Any, c: Any, /) -> tuple[np.ndarray, np.ndarray]:
    mode = resolve_host_predicate_mode(PredicateMode.EXACT)
    return _signs(orient2d(a, b, c, mode=mode))


def _segment_crosses_triangle(
    segment: Any, triangle: Any, /
) -> tuple[np.ndarray, np.ndarray]:
    """Closed segment/triangle contact for segments not lying in the plane."""

    a, b = segment
    p, q, r = triangle
    signs, certainties = _orient3d(
        np.concatenate((p, p, a, a, a)),
        np.concatenate((q, q, b, b, b)),
        np.concatenate((r, r, p, q, r)),
        np.concatenate((a, b, q, r, p)),
    )
    side_a, side_b, first, second, third = signs.reshape((5, -1))
    certain_a, certain_b, certain_1, certain_2, certain_3 = certainties.reshape((5, -1))
    edges = np.stack((first, second, third), axis=1).astype(np.int16)
    straddles = (side_a.astype(np.int16) * side_b <= 0) & ~((side_a == 0) & (side_b == 0))
    inside = np.all(edges >= 0, axis=1) | np.all(edges <= 0, axis=1)
    known = np.stack((certain_1, certain_2, certain_3), axis=1)
    plane_known = certain_a & certain_b
    # A certified plane miss, or two certified opposite edge signs, decides the
    # contact whatever the remaining signs are.
    missed = plane_known & (side_a.astype(np.int16) * side_b > 0)
    separated = np.any(known & (edges > 0), axis=1) & np.any(known & (edges < 0), axis=1)
    certain = plane_known & (missed | separated | np.all(known, axis=1))
    return straddles & inside, certain


def _projection_axes(triangles: np.ndarray, /) -> np.ndarray:
    """Choose the existing projection unless its exact orientation is zero."""

    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    dropped = np.argmax(np.abs(normal), axis=1)
    axes = np.asarray(((1, 2), (0, 2), (0, 1)), dtype=np.int64)
    selected = axes[dropped]
    sign, known = _orient2d(
        _project(triangles[:, 0], selected),
        _project(triangles[:, 1], selected),
        _project(triangles[:, 2], selected),
    )
    remaining = known & (sign == 0)
    for candidate in axes:
        rows = np.flatnonzero(remaining)
        if rows.size == 0:
            break
        projection = np.broadcast_to(candidate, (rows.size, 2))
        sign, known = _orient2d(
            _project(triangles[rows, 0], projection),
            _project(triangles[rows, 1], projection),
            _project(triangles[rows, 2], projection),
        )
        valid = known & (sign != 0)
        selected[rows[valid]] = candidate
        remaining[rows[valid]] = False
    return selected


def _project(points: np.ndarray, axes: np.ndarray, /) -> np.ndarray:
    return np.take_along_axis(points, axes, axis=1)


def _inside_triangle_2d(point: Any, triangle: Any, /, *, strict: bool) -> Any:
    p, q, r = triangle
    signs, certainties = _orient2d(
        np.concatenate((p, q, r)),
        np.concatenate((q, r, p)),
        np.tile(point, (3, 1)),
    )
    stacked = signs.reshape((3, -1)).T.astype(np.int16)
    known = certainties.reshape((3, -1)).T
    # Two certified opposite signs (or, for strict containment, one certified
    # zero) place the point outside whatever the unresolved signs are.
    outside = np.any(known & (stacked > 0), axis=1) & np.any(
        known & (stacked < 0), axis=1
    )
    if strict:
        inside = np.all(stacked > 0, axis=1) | np.all(stacked < 0, axis=1)
        outside |= np.any(known & (stacked == 0), axis=1)
    else:
        inside = np.all(stacked >= 0, axis=1) | np.all(stacked <= 0, axis=1)
    certain = np.all(known, axis=1) | outside
    return inside & ~outside, certain


def _coplanar_overlap(
    first: np.ndarray, second: np.ndarray, shared: np.ndarray, /
) -> Any:
    """Closed coplanar triangle overlap away from shared vertices.

    Pairs sharing a vertex are reordered so that it sits at local index zero of
    both triangles; contact at that vertex is then not an intersection.
    """

    axes = _projection_axes(first)
    one = np.stack([_project(first[:, index], axes) for index in range(3)], axis=1)
    two = np.stack([_project(second[:, index], axes) for index in range(3)], axis=1)
    hit = np.zeros(first.shape[0], dtype=np.bool_)
    certain = np.ones(first.shape[0], dtype=np.bool_)
    touching = shared == 0
    mode = resolve_host_predicate_mode(PredicateMode.EXACT)
    for index in range(3):
        for other in range(3):
            adjacent = (index == 0 or (index + 1) % 3 == 0) and (
                other == 0 or (other + 1) % 3 == 0
            )
            status = np.asarray(
                segment_intersections_2d(
                    one[:, index],
                    one[:, (index + 1) % 3],
                    two[:, other],
                    two[:, (other + 1) % 3],
                    mode=mode,
                ).status
            )
            # Edges through the shared vertex meet there by construction; only
            # contact beyond it is an intersection.
            beyond_shared = (status == SegmentIntersectionStatus.PROPER_CROSSING) | (
                status == SegmentIntersectionStatus.COLLINEAR_OVERLAP
            )
            contact = status != SegmentIntersectionStatus.DISJOINT
            hit |= np.where(touching | (not adjacent), contact, beyond_shared)
            certain &= status != SegmentIntersectionStatus.UNCERTAIN
    points = np.concatenate(
        tuple(one[:, index] for index in range(3))
        + tuple(two[:, index] for index in range(3))
    )
    targets = tuple(
        np.concatenate((np.tile(two[:, axis], (3, 1)), np.tile(one[:, axis], (3, 1))))
        for axis in range(3)
    )
    inside, known = _inside_triangle_2d(points, targets, strict=True)
    hit |= np.any(inside.reshape((6, -1)), axis=0)
    certain &= np.all(known.reshape((6, -1)), axis=0)
    return hit, certain


def _triangle_pairs_intersect(
    points: np.ndarray, first: np.ndarray, second: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Intersection of triangle pairs beyond their shared (welded) vertices."""

    shared_mask = first[:, :, None] == second[:, None, :]
    shared = np.sum(shared_mask, axis=(1, 2))
    hit = np.zeros(first.shape[0], dtype=np.bool_)
    certain = np.ones(first.shape[0], dtype=np.bool_)
    # Rotate both triangles so a shared vertex (if any) is local vertex zero.
    first_rotation = np.argmax(np.any(shared_mask, axis=2), axis=1)
    second_rotation = np.argmax(np.any(shared_mask, axis=1), axis=1)
    rotate = np.stack([np.arange(3) + offset for offset in range(3)]) % 3
    one = np.take_along_axis(first, rotate[first_rotation], axis=1)
    two = np.take_along_axis(second, rotate[second_rotation], axis=1)
    one = np.where((shared == 0)[:, None], first, one)
    two = np.where((shared == 0)[:, None], second, two)
    tri_one = points[one]
    tri_two = points[two]
    plane_signs, plane_certainties = _orient3d(
        np.tile(tri_one[:, 0], (3, 1)),
        np.tile(tri_one[:, 1], (3, 1)),
        np.tile(tri_one[:, 2], (3, 1)),
        np.concatenate((tri_two[:, 0], tri_two[:, 1], tri_two[:, 2])),
    )
    coplanar = np.all(plane_signs.reshape((3, -1)) == 0, axis=0)
    plane_known = np.all(plane_certainties.reshape((3, -1)), axis=0)
    certain &= plane_known

    edge_share = shared == 2
    if np.any(edge_share):
        rows = np.flatnonzero(edge_share)
        # Two shared vertices: after rotation vertex 0 is shared; the other
        # shared vertex is found in each triangle and the free vertices compared.
        tri = points[first[rows]]
        other = points[second[rows]]
        free_first = ~np.any(shared_mask[rows], axis=2)
        free_second = ~np.any(shared_mask[rows], axis=1)
        common = first[rows][np.any(shared_mask[rows], axis=2)].reshape(-1, 2)
        a = points[common[:, 0]]
        b = points[common[:, 1]]
        c = tri[free_first]
        d = other[free_second]
        axes = _projection_axes(tri)
        side, side_known = _orient2d(
            np.tile(_project(a, axes), (2, 1)),
            np.tile(_project(b, axes), (2, 1)),
            np.concatenate((_project(c, axes), _project(d, axes))),
        )
        side_c, side_d = side.reshape((2, -1))
        known_c, known_d = side_known.reshape((2, -1))
        folded = coplanar[rows] & (side_c == side_d) & (side_c != 0)
        hit[rows] = folded
        certain[rows] &= known_c & known_d
    general = shared <= 1
    if np.any(general & coplanar):
        rows = np.flatnonzero(general & coplanar)
        overlap, known = _coplanar_overlap(tri_one[rows], tri_two[rows], shared[rows])
        hit[rows] = overlap
        certain[rows] &= known
    crossing_rows = np.flatnonzero(general & ~coplanar)
    if crossing_rows.size:
        a = tri_one[crossing_rows]
        b = tri_two[crossing_rows]
        all_rows = np.arange(crossing_rows.size)
        disjoint_rows = np.flatnonzero(shared[crossing_rows] == 0)
        parts = tuple(
            (source, target, index, all_rows if index == 1 else disjoint_rows)
            for source, target in ((a, b), (b, a))
            for index in range(3)
        )
        begin = np.concatenate([source[rows, index] for source, _, index, rows in parts])
        end = np.concatenate(
            [source[rows, (index + 1) % 3] for source, _, index, rows in parts]
        )
        result, certain_ = _segment_crosses_triangle(
            (begin, end),
            tuple(
                np.concatenate([target[rows, axis] for _, target, _, rows in parts])
                for axis in range(3)
            ),
        )
        owners = np.concatenate([rows for _, _, _, rows in parts])
        contact = np.zeros(crossing_rows.size, dtype=np.bool_)
        known = np.ones(crossing_rows.size, dtype=np.bool_)
        np.logical_or.at(contact, owners, result)
        np.logical_and.at(known, owners, certain_)
        hit[crossing_rows] = contact
        certain[crossing_rows] &= known
    unresolved = np.flatnonzero(~certain)
    if unresolved.size:
        disjoint = _projected_disjoint(
            points,
            first[unresolved],
            second[unresolved],
            tri_one[unresolved],
            tri_two[unresolved],
            shared[unresolved],
        )
        hit[unresolved[disjoint]] = False
        certain[unresolved[disjoint]] = True
    return hit, certain


def _native_triangle_pairs_intersect(
    points: np.ndarray, first: np.ndarray, second: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Classify contacts in input order, retaining the host route for failed rows."""
    classes, status = triangle_intersection_classes(
        points[first], points[second], first_ids=first, second_ids=second
    )
    shared = np.sum(first[:, :, None] == second[:, None, :], axis=(1, 2))
    # The host audit excludes coincident triangles with all three IDs shared.
    hit = (classes > IntersectionClass.SHARED_EDGE) & (shared != 3)
    certain = status == MeshcoreStatus.OK
    failed = np.flatnonzero(~certain)
    if failed.size:
        hit[failed], certain[failed] = _triangle_pairs_intersect(
            points, first[failed], second[failed]
        )
    return hit, certain


def _projected_disjoint(
    points: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    tri_one: np.ndarray,
    tri_two: np.ndarray,
    shared: np.ndarray,
    /,
) -> np.ndarray:
    """Certified disjointness beyond shared features from one coordinate projection.

    On a coordinate plane where both triangles project nondegenerately each
    triangle is a graph, so projections meeting only at shared features imply
    3D intersection only there, whatever the exact coplanarity. This decides
    near-coplanar pairs (flat sheets) left unresolved by filtered 3D signs.
    """
    axes = _projection_axes(tri_one)
    projected_one = np.stack([_project(tri_one[:, index], axes) for index in range(3)], 1)
    projected_two = np.stack([_project(tri_two[:, index], axes) for index in range(3)], 1)
    sign_one, known_one = _orient2d(
        projected_one[:, 0], projected_one[:, 1], projected_one[:, 2]
    )
    sign_two, known_two = _orient2d(
        projected_two[:, 0], projected_two[:, 1], projected_two[:, 2]
    )
    graphs = known_one & known_two & (sign_one != 0) & (sign_two != 0)
    disjoint = np.zeros(first.shape[0], dtype=np.bool_)
    general = np.flatnonzero(graphs & (shared <= 1))
    if general.size:
        overlap, known = _coplanar_overlap(
            tri_one[general], tri_two[general], shared[general]
        )
        disjoint[general] = known & ~overlap
    edge_rows = np.flatnonzero(graphs & (shared == 2))
    if edge_rows.size:
        shared_mask = first[edge_rows][:, :, None] == second[edge_rows][:, None, :]
        common = first[edge_rows][np.any(shared_mask, axis=2)].reshape(-1, 2)
        free_one = points[first[edge_rows][~np.any(shared_mask, axis=2)]]
        free_two = points[second[edge_rows][~np.any(shared_mask, axis=1)]]
        local_axes = axes[edge_rows]
        start = _project(points[common[:, 0]], local_axes)
        stop = _project(points[common[:, 1]], local_axes)
        side_one, known_side_one = _orient2d(start, stop, _project(free_one, local_axes))
        side_two, known_side_two = _orient2d(start, stop, _project(free_two, local_axes))
        opposite = side_one.astype(np.int16) * side_two < 0
        disjoint[edge_rows] = known_side_one & known_side_two & opposite
    return disjoint


__all__ = [
    "_native_triangle_pairs_intersect",
    "_orient3d",
    "_triangle_pairs_intersect",
]
