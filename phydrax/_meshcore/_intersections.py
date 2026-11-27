#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact polygon, tetrahedron, box clipping, triangle contacts, and planar partitions."""

from __future__ import annotations

import ctypes
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from ._runtime import (
    _I32,
    _I64,
    _index_array,
    _load_library,
    _native_integer_array,
    _nonnegative_capacity,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    MeshcoreError,
    MeshcoreStatus,
    register_signatures,
)


class IntersectionClass(IntEnum):
    """Exact contact class of two native triangle or segment features."""

    DISJOINT = 0
    SHARED_VERTEX = 1
    SHARED_EDGE = 2
    TOUCHING = 3
    CROSSING = 4
    COPLANAR_OVERLAP = 5
    COINCIDENT = 6


class _ReferenceTetrahedronClipRequest(ctypes.Structure):
    _fields_ = (
        ("words", _P),
        ("word_count", _I64),
        ("offsets", _P),
        ("signs", _P),
        ("plane_count", _I32),
        ("result", _P),
    )


class _ArrangeTetrahedraExactRequest(ctypes.Structure):
    _fields_ = (
        ("point_count", _I64),
        ("plane_count", _I64),
        ("tetrahedron_count", _I64),
        ("job_count", _I64),
        ("cut_count", _I64),
        ("point_word_count", _I64),
        ("plane_word_count", _I64),
        ("point_words", _P),
        ("point_offsets", _P),
        ("point_signs", _P),
        ("plane_words", _P),
        ("plane_offsets", _P),
        ("plane_signs", _P),
        ("tetrahedra", _P),
        ("tetrahedron_planes", _P),
        ("parents", _P),
        ("cut_offsets", _P),
        ("cut_planes", _P),
        ("result", _P),
    )


def _counted_polygons(
    vertices: object, counts: object, name: str, /
) -> tuple[np.ndarray, np.ndarray]:
    array = _real_array(vertices, name)
    if array.ndim != 3 or array.shape[2] != 2:
        raise ValueError(f"{name} must have shape (n, k, 2).")
    if array.shape[1] > np.iinfo(np.int32).max:
        raise OverflowError(f"{name} vertex stride exceeds the native int32 extent.")
    count_array = _index_array(counts, f"{name} counts")
    if count_array.shape != array.shape[:1]:
        raise ValueError(f"{name} counts must have shape (n,).")
    if np.any(count_array < 0) or np.any(count_array > array.shape[1]):
        raise ValueError(f"{name} counts must lie in [0, {array.shape[1]}].")
    return array, np.ascontiguousarray(count_array, dtype=np.int32)


def polygon_intersection_moments(
    first_vertices: object,
    first_counts: object,
    second_vertices: object,
    second_counts: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exactly classified intersection moments of convex polygon pairs.

    Polygons are ``(n, k, 2)`` padded vertex arrays with per-row counts, in either
    orientation.  Returns ``(area (n,), first_moment (n, 2), status (n,))`` where
    ``first_moment`` is the integral of ``x`` over the intersection and ``status``
    holds :class:`MeshcoreStatus` item codes (empty and contact overlaps are ``OK``
    with zero area).
    """

    library = _load_library()
    first, first_count = _counted_polygons(first_vertices, first_counts, "first_vertices")
    second, second_count = _counted_polygons(
        second_vertices, second_counts, "second_vertices"
    )
    if first.shape[0] != second.shape[0]:
        raise ValueError("first and second polygon batches must have equal length.")
    count = first.shape[0]
    area = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 2), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_polygon_intersection_moments"](
        count,
        first.shape[1],
        first.ctypes.data,
        first_count.ctypes.data,
        second.shape[1],
        second.ctypes.data,
        second_count.ctypes.data,
        area.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "polygon_intersection_moments")
    return area, moment, status


def polygon_intersection_simplices(
    first_vertices: object,
    first_counts: object,
    second_vertices: object,
    second_counts: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convex polygon-pair intersections as triangle partitions plus moments.

    The returned simplex storage uses the proven ``k_first + k_second`` upper
    bound; ``simplex_counts`` selects each item's occupied prefix.
    """

    library = _load_library()
    first, first_count = _counted_polygons(first_vertices, first_counts, "first_vertices")
    second, second_count = _counted_polygons(
        second_vertices, second_counts, "second_vertices"
    )
    if first.shape[0] != second.shape[0]:
        raise ValueError("first and second polygon batches must have equal length.")
    capacity = first.shape[1] + second.shape[1]
    if capacity > np.iinfo(np.int32).max:
        raise OverflowError(
            "polygon intersection output extent exceeds native int32 range."
        )
    count = first.shape[0]
    simplices = np.zeros((count, capacity, 3, 2), dtype=np.float64)
    simplex_counts = np.zeros((count,), dtype=np.int32)
    area = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 2), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_polygon_intersection_simplices"](
        count,
        first.shape[1],
        first.ctypes.data,
        first_count.ctypes.data,
        second.shape[1],
        second.ctypes.data,
        second_count.ctypes.data,
        capacity,
        simplices.ctypes.data,
        simplex_counts.ctypes.data,
        area.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "polygon_intersection_simplices")
    return simplices, simplex_counts, area, moment, status


def _tetrahedra(value: object, name: str, /) -> np.ndarray:
    array = _real_array(value, name)
    if array.ndim != 3 or array.shape[1:] != (4, 3):
        raise ValueError(f"{name} must have shape (n, 4, 3).")
    return array


def tetrahedron_intersection_moments(
    first: object, second: object, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exactly classified intersection moments of tetrahedron pairs ``(n, 4, 3)``."""

    library = _load_library()
    first_array = _tetrahedra(first, "first")
    second_array = _tetrahedra(second, "second")
    if first_array.shape[0] != second_array.shape[0]:
        raise ValueError("first and second tetrahedron batches must have equal length.")
    count = first_array.shape[0]
    volume = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 3), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_tetrahedron_intersection_moments"](
        count,
        first_array.ctypes.data,
        second_array.ctypes.data,
        volume.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "tetrahedron_intersection_moments")
    return volume, moment, status


def tetrahedron_intersection_quadratic_moments(
    first: object, second: object, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symbolic tetrahedron intersections through the full second moment."""
    library = _load_library()
    first_array = _tetrahedra(first, "first")
    second_array = _tetrahedra(second, "second")
    if first_array.shape[0] != second_array.shape[0]:
        raise ValueError("first and second tetrahedron batches must have equal length.")
    count = first_array.shape[0]
    volume = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 3), dtype=np.float64)
    second_moment = np.zeros((count, 3, 3), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_tetrahedron_intersection_quadratic_moments"](
        count,
        first_array.ctypes.data,
        second_array.ctypes.data,
        volume.ctypes.data,
        moment.ctypes.data,
        second_moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "tetrahedron_intersection_quadratic_moments")
    return volume, moment, second_moment, status


def tetrahedron_intersection_simplices(
    first: object, second: object, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tetrahedron-pair intersections as simplex partitions plus their moments."""

    library = _load_library()
    first_array = _tetrahedra(first, "first")
    second_array = _tetrahedra(second, "second")
    if first_array.shape[0] != second_array.shape[0]:
        raise ValueError("first and second tetrahedron batches must have equal length.")
    capacity = 20
    count = first_array.shape[0]
    simplices = np.zeros((count, capacity, 4, 3), dtype=np.float64)
    simplex_counts = np.zeros((count,), dtype=np.int32)
    volume = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 3), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_tetrahedron_intersection_simplices"](
        count,
        first_array.ctypes.data,
        second_array.ctypes.data,
        capacity,
        simplices.ctypes.data,
        simplex_counts.ctypes.data,
        volume.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "tetrahedron_intersection_simplices")
    return simplices, simplex_counts, volume, moment, status


def _halfspaces(
    normals: object, offsets: object, plane_counts: object, width: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal_array = _real_array(normals, "normals")
    if normal_array.ndim != 3 or normal_array.shape[2] != width:
        raise ValueError(f"normals must have shape (n, m, {width}).")
    if normal_array.shape[1] > np.iinfo(np.int32).max:
        raise OverflowError("plane_capacity exceeds the native int32 input stride.")
    offset_array = _real_array(offsets, "offsets")
    if offset_array.shape != normal_array.shape[:2]:
        raise ValueError("offsets must have shape (n, m).")
    count_array = _index_array(plane_counts, "plane_counts")
    if count_array.shape != normal_array.shape[:1]:
        raise ValueError("plane_counts must have shape (n,).")
    if np.any(count_array < 0) or np.any(count_array > normal_array.shape[1]):
        raise ValueError(f"plane_counts must lie in [0, {normal_array.shape[1]}].")
    return normal_array, offset_array, np.ascontiguousarray(count_array, dtype=np.int32)


def polyhedron_clip_moments(
    normals: object,
    offsets: object,
    plane_counts: object,
    tetrahedra: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moments of convex halfspace polyhedra intersected with tetrahedra."""

    library = _load_library()
    normal_array, offset_array, count_array = _halfspaces(
        normals, offsets, plane_counts, 3
    )
    tetrahedron_array = _tetrahedra(tetrahedra, "tetrahedra")
    if tetrahedron_array.shape[0] != normal_array.shape[0]:
        raise ValueError("halfspace and tetrahedron batches must have equal length.")
    count = normal_array.shape[0]
    volume = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 3), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_polyhedron_clip_moments"](
        count,
        normal_array.shape[1],
        normal_array.ctypes.data,
        offset_array.ctypes.data,
        count_array.ctypes.data,
        tetrahedron_array.ctypes.data,
        volume.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "polyhedron_clip_moments")
    return volume, moment, status


def _box(lower: object, upper: object, width: int, /) -> tuple[np.ndarray, np.ndarray]:
    lower_array = _real_array(lower, "box_lower")
    upper_array = _real_array(upper, "box_upper")
    if lower_array.shape != (width,) or upper_array.shape != (width,):
        raise ValueError(f"box bounds must have shape ({width},).")
    if not np.all(lower_array < upper_array):
        raise ValueError("box_lower must be strictly below box_upper.")
    return lower_array, upper_array


def clip_box_halfplanes(
    box_lower: object,
    box_upper: object,
    normals: object,
    offsets: object,
    plane_counts: object,
    /,
) -> tuple[np.ndarray, ...]:
    """Clip a 2D box by each item's convex halfplane set."""

    library = _load_library()
    lower, upper = _box(box_lower, box_upper, 2)
    normal_array, offset_array, count_array = _halfspaces(
        normals, offsets, plane_counts, 2
    )
    capacity = normal_array.shape[1] + 4
    if capacity > np.iinfo(np.int32).max:
        raise OverflowError("clipped polygon extent exceeds native int32 range.")
    count = normal_array.shape[0]
    vertices = np.zeros((count, capacity, 2), dtype=np.float64)
    labels = np.zeros((count, capacity), dtype=np.int32)
    vertex_counts = np.zeros((count,), dtype=np.int32)
    area = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 2), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_clip_box_halfplanes"](
        count,
        lower.ctypes.data,
        upper.ctypes.data,
        normal_array.shape[1],
        normal_array.ctypes.data,
        offset_array.ctypes.data,
        count_array.ctypes.data,
        capacity,
        vertices.ctypes.data,
        labels.ctypes.data,
        vertex_counts.ctypes.data,
        area.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "clip_box_halfplanes")
    return vertices, labels, vertex_counts, area, moment, status


def clip_box_halfspaces(
    box_lower: object,
    box_upper: object,
    normals: object,
    offsets: object,
    plane_counts: object,
    /,
) -> tuple[np.ndarray, ...]:
    """Clip a 3D box by each item's convex halfspace set."""

    library = _load_library()
    lower, upper = _box(box_lower, box_upper, 3)
    normal_array, offset_array, count_array = _halfspaces(
        normals, offsets, plane_counts, 3
    )
    faces_bound = normal_array.shape[1] + 6
    vertices_bound = 2 * faces_bound - 4
    face_vertex_bound = 2 * (vertices_bound + faces_bound - 2)
    maximum = np.iinfo(np.int32).max
    if max(faces_bound, vertices_bound, face_vertex_bound) > maximum:
        raise OverflowError("clipped polyhedron extent exceeds native int32 range.")
    count = normal_array.shape[0]
    vertices = np.zeros((count, vertices_bound, 3), dtype=np.float64)
    vertex_counts = np.zeros((count,), dtype=np.int32)
    face_offsets = np.zeros((count, faces_bound + 1), dtype=np.int32)
    face_labels = np.zeros((count, faces_bound), dtype=np.int32)
    face_vertices = np.zeros((count, face_vertex_bound), dtype=np.int32)
    face_counts = np.zeros((count,), dtype=np.int32)
    volume = np.zeros((count,), dtype=np.float64)
    moment = np.zeros((count, 3), dtype=np.float64)
    status = np.zeros((count,), dtype=np.int32)
    call = library["phx_mc_clip_box_halfspaces"](
        count,
        lower.ctypes.data,
        upper.ctypes.data,
        normal_array.shape[1],
        normal_array.ctypes.data,
        offset_array.ctypes.data,
        count_array.ctypes.data,
        vertices_bound,
        faces_bound,
        face_vertex_bound,
        vertices.ctypes.data,
        vertex_counts.ctypes.data,
        face_offsets.ctypes.data,
        face_labels.ctypes.data,
        face_vertices.ctypes.data,
        face_counts.ctypes.data,
        volume.ctypes.data,
        moment.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "clip_box_halfspaces")
    return (
        vertices,
        vertex_counts,
        face_offsets,
        face_labels,
        face_vertices,
        face_counts,
        volume,
        moment,
        status,
    )


class ContactIntersections(NamedTuple):
    classes: np.ndarray
    point_counts: np.ndarray
    points: np.ndarray
    point_bounds: np.ndarray
    point_features: np.ndarray
    status: np.ndarray


class NativeReferenceTriangleClip(NamedTuple):
    vertex_count: int
    supporting_planes: np.ndarray
    edge_labels: np.ndarray


class NativeReferenceTetrahedronClip(NamedTuple):
    supporting_planes: np.ndarray
    vertex_incident_offsets: np.ndarray
    vertex_incident_planes: np.ndarray
    face_offsets: np.ndarray
    face_planes: np.ndarray
    face_vertices: np.ndarray


class NativeTetrahedraArrangement(NamedTuple):
    vertex_words: np.ndarray
    vertex_word_offsets: np.ndarray
    vertex_signs: np.ndarray
    vertex_input_index: np.ndarray
    job_face_offsets: np.ndarray
    face_offsets: np.ndarray
    face_vertices: np.ndarray
    face_planes: np.ndarray


def _contact_simplices(value: object, name: str, width: int, /) -> np.ndarray:
    array = _real_array(value, name)
    if array.ndim != 3 or array.shape[1:] != (width, 3):
        raise ValueError(f"{name} must have shape (n, {width}, 3).")
    return array


def _contact_ids(
    value: object | None, name: str, count: int, width: int, /
) -> np.ndarray | None:
    if value is None:
        return None
    identifiers = _native_integer_array(value, name, np.dtype(np.int64))
    if identifiers.shape != (count, width):
        raise ValueError(f"{name} must have shape ({count}, {width}).")
    ordered = np.sort(identifiers, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError(f"{name} must contain distinct IDs within each simplex.")
    return identifiers


def triangle_intersection_classes(
    first: object,
    second: object,
    /,
    *,
    first_ids: object | None = None,
    second_ids: object | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify triangle contacts without constructing intersection vertices."""

    first_array = _contact_simplices(first, "first", 3)
    second_array = _contact_simplices(second, "second", 3)
    if first_array.shape[0] != second_array.shape[0]:
        raise ValueError("first and second triangle batches must have equal length.")
    count = first_array.shape[0]
    first_identifiers = _contact_ids(first_ids, "first_ids", count, 3)
    second_identifiers = _contact_ids(second_ids, "second_ids", count, 3)
    if (first_identifiers is None) != (second_identifiers is None):
        raise ValueError("first_ids and second_ids must be supplied together.")
    classes = np.full((count,), -1, dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    library = _load_library()
    call = library["phx_mc_triangle_intersections"](
        count,
        0,
        first_array.ctypes.data,
        second_array.ctypes.data,
        None if first_identifiers is None else first_identifiers.ctypes.data,
        None if second_identifiers is None else second_identifiers.ctypes.data,
        classes.ctypes.data,
        None,
        None,
        None,
        None,
        status.ctypes.data,
    )
    _raise_for_call(call, "triangle_intersections")
    return classes, status


def triangle_intersections(
    first: object,
    second: object,
    /,
    *,
    first_ids: object | None = None,
    second_ids: object | None = None,
) -> ContactIntersections:
    """Return triangle contact classes and bounded construction witnesses."""

    first_array = _contact_simplices(first, "first", 3)
    second_array = _contact_simplices(second, "second", 3)
    if first_array.shape[0] != second_array.shape[0]:
        raise ValueError("first and second triangle batches must have equal length.")
    count = first_array.shape[0]
    first_identifiers = _contact_ids(first_ids, "first_ids", count, 3)
    second_identifiers = _contact_ids(second_ids, "second_ids", count, 3)
    if (first_identifiers is None) != (second_identifiers is None):
        raise ValueError("first_ids and second_ids must be supplied together.")
    classes = np.full((count,), -1, dtype=np.int8)
    point_counts = np.zeros((count,), dtype=np.int32)
    points = np.zeros((count, 6, 3), dtype=np.float64)
    bounds = np.zeros((count, 6), dtype=np.float64)
    features = np.full((count, 6, 2), -1, dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    library = _load_library()
    call = library["phx_mc_triangle_intersections"](
        count,
        6,
        first_array.ctypes.data,
        second_array.ctypes.data,
        None if first_identifiers is None else first_identifiers.ctypes.data,
        None if second_identifiers is None else second_identifiers.ctypes.data,
        classes.ctypes.data,
        point_counts.ctypes.data,
        points.ctypes.data,
        bounds.ctypes.data,
        features.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "triangle_intersections")
    return ContactIntersections(classes, point_counts, points, bounds, features, status)


def segment_triangle_intersections(
    segments: object,
    triangles: object,
    /,
    *,
    segment_ids: object | None = None,
    triangle_ids: object | None = None,
) -> ContactIntersections:
    """Return segment/triangle contacts and construction witnesses."""

    segment_array = _contact_simplices(segments, "segments", 2)
    triangle_array = _contact_simplices(triangles, "triangles", 3)
    if segment_array.shape[0] != triangle_array.shape[0]:
        raise ValueError("segment and triangle batches must have equal length.")
    count = segment_array.shape[0]
    segment_identifiers = _contact_ids(segment_ids, "segment_ids", count, 2)
    triangle_identifiers = _contact_ids(triangle_ids, "triangle_ids", count, 3)
    if (segment_identifiers is None) != (triangle_identifiers is None):
        raise ValueError("segment_ids and triangle_ids must be supplied together.")
    classes = np.full((count,), -1, dtype=np.int8)
    point_counts = np.zeros((count,), dtype=np.int32)
    points = np.zeros((count, 2, 3), dtype=np.float64)
    bounds = np.zeros((count, 2), dtype=np.float64)
    features = np.full((count, 2, 2), -1, dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    library = _load_library()
    call = library["phx_mc_segment_triangle_intersections"](
        count,
        2,
        segment_array.ctypes.data,
        triangle_array.ctypes.data,
        None if segment_identifiers is None else segment_identifiers.ctypes.data,
        None if triangle_identifiers is None else triangle_identifiers.ctypes.data,
        classes.ctypes.data,
        point_counts.ctypes.data,
        points.ctypes.data,
        bounds.ctypes.data,
        features.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "segment_triangle_intersections")
    return ContactIntersections(classes, point_counts, points, bounds, features, status)


def point_triangle_locations(
    points: object, triangles: object, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify points relative to closed triangles in 3D."""

    point_array = _points(points, "points", 3)
    triangle_array = _contact_simplices(triangles, "triangles", 3)
    if point_array.shape[0] != triangle_array.shape[0]:
        raise ValueError("points and triangles must have equal length.")
    count = point_array.shape[0]
    sides = np.zeros((count,), dtype=np.int8)
    features = np.full((count,), -1, dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    library = _load_library()
    call = library["phx_mc_point_triangle_locations"](
        count,
        point_array.ctypes.data,
        triangle_array.ctypes.data,
        sides.ctypes.data,
        features.ctypes.data,
        status.ctypes.data,
    )
    _raise_for_call(call, "point_triangle_locations")
    return sides, features, status


def point_triangle_distances(points: object, triangles: object, /) -> np.ndarray:
    """Return specified distances for paired points and closed triangles.

    Each result is the maximum of the fixed-order candidate distance and the
    point-to-triangle-box distance. The candidate considers the three edges
    and, when the normal resolves the face, its perpendicular projection.
    Results are approximate; collinear or nearly collinear triangles, very
    distant queries, and arithmetic underflow can reduce accuracy. For finite
    inputs outside the native exact-coordinate domain (nonzero magnitudes
    between 2**-120 and 2**120), only the computed box lower bound is assured.
    Nonfinite inputs or computed candidate/box distances are refused; the
    contiguous point and triangle input buffers must not overlap.
    """
    point_array = _points(points, "points", 3)
    triangle_array = _contact_simplices(triangles, "triangles", 3)
    if point_array.shape[0] != triangle_array.shape[0]:
        raise ValueError("points and triangles must have equal length.")
    distances = np.empty((point_array.shape[0],), dtype=np.float64)
    library = _load_library()
    call = library["phx_mc_point_triangle_distances"](
        point_array.shape[0],
        point_array.ctypes.data,
        triangle_array.ctypes.data,
        distances.ctypes.data,
    )
    _raise_for_call(
        call,
        "point_triangle_distances",
        contracts={MeshcoreStatus.RANGE_ERROR: "computed distance is nonfinite"},
    )
    return distances


def point_triangle_nearest_distances(points: object, triangles: object, /) -> np.ndarray:
    """Least ``point_triangle_distances`` value of every point over all triangles.

    Equal to the exhaustive minimum (a box tree skips only subtrees whose box
    distance exceeds the best value found).
    """
    point_array = _points(points, "points", 3)
    triangle_array = _contact_simplices(triangles, "triangles", 3)
    if triangle_array.shape[0] < 1:
        raise ValueError("triangles must be nonempty.")
    distances = np.empty((point_array.shape[0],), dtype=np.float64)
    call = _load_library()["phx_mc_point_triangle_nearest_distances"](
        point_array.shape[0],
        point_array.ctypes.data,
        triangle_array.shape[0],
        triangle_array.ctypes.data,
        distances.ctypes.data,
    )
    _raise_for_call(
        call,
        "point_triangle_nearest_distances",
        contracts={MeshcoreStatus.RANGE_ERROR: "computed distance is nonfinite"},
    )
    return distances


def _exact_scalar_bank(
    words: object, offsets: object, signs: object, scalar_count: int, name: str, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    word_bank = _native_integer_array(words, f"{name}_words", np.dtype(np.uint32))
    offset_bank = _native_integer_array(offsets, f"{name}_offsets", np.dtype(np.int64))
    sign_bank = _native_integer_array(signs, f"{name}_signs", np.dtype(np.int8))
    if (
        word_bank.ndim != 1
        or offset_bank.shape != (scalar_count + 1,)
        or sign_bank.shape != (scalar_count,)
    ):
        raise ValueError(f"{name} exact scalar banks have inconsistent extents.")
    return word_bank, offset_bank, sign_bank


def clip_reference_triangle_exact(
    words: object, offsets: object, signs: object, vertex_capacity: int, /
) -> NativeReferenceTriangleClip:
    """Clip the exact reference triangle and retain source-plane witnesses."""

    word_bank, offset_bank, sign_bank = _exact_scalar_bank(
        words, offsets, signs, 18, "triangle_planes"
    )
    capacity = _nonnegative_capacity(
        vertex_capacity, "vertex_capacity", int(np.iinfo(np.int32).max)
    )
    supporting_planes = np.empty((capacity, 2), dtype=np.int32)
    edge_labels = np.empty((capacity,), dtype=np.int32)
    vertex_count = np.zeros((1,), dtype=np.int32)
    library = _load_library()
    status = library["phx_mc_clip_reference_triangle_exact"](
        word_bank.ctypes.data,
        word_bank.size,
        offset_bank.ctypes.data,
        sign_bank.ctypes.data,
        capacity,
        supporting_planes.ctypes.data,
        edge_labels.ctypes.data,
        vertex_count.ctypes.data,
    )
    _raise_for_call(status, "clip_reference_triangle_exact")
    count = int(vertex_count[0])
    if count < 0 or count > capacity:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "clip_reference_triangle_exact: invalid vertex count",
        )
    return NativeReferenceTriangleClip(
        count, supporting_planes[:count], edge_labels[:count]
    )


def clip_reference_tetrahedron_exact(
    words: object, offsets: object, signs: object, /
) -> NativeReferenceTetrahedronClip:
    """Clip an exact reference tetrahedron, returning plane and face witnesses."""

    sign_rows = _native_integer_array(signs, "plane_signs", np.dtype(np.int8))
    if sign_rows.ndim != 2 or sign_rows.shape[1] != 4:
        raise ValueError("plane_signs must have shape (plane_count, 4).")
    plane_count = sign_rows.shape[0]
    if plane_count > np.iinfo(np.int32).max:
        raise OverflowError("plane_count exceeds the native index range.")
    word_bank, offset_bank, sign_bank = _exact_scalar_bank(
        words, offsets, sign_rows.reshape(-1), 4 * plane_count, "plane"
    )
    library = _load_library()
    handle = ctypes.c_void_p()
    request = _ReferenceTetrahedronClipRequest(
        word_bank.ctypes.data,
        word_bank.size,
        offset_bank.ctypes.data,
        sign_bank.ctypes.data,
        plane_count,
        ctypes.addressof(handle),
    )
    status = library["phx_mc_clip_reference_tetrahedron_exact"](ctypes.byref(request))
    if status != MeshcoreStatus.OK:
        if handle.value:
            library["phx_mc_reference_tetrahedron_clip_free"](handle)
        _raise_for_call(status, "clip_reference_tetrahedron_exact")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "clip_reference_tetrahedron_exact: missing result",
        )
    try:
        sizes = np.empty((4,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_reference_tetrahedron_clip_sizes"](handle, sizes.ctypes.data),
            "reference_tetrahedron_clip_sizes",
        )
        if np.any(sizes < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "reference_tetrahedron_clip_sizes: negative result extent",
            )
        vertex_count, face_count, face_entry_count, incident_count = map(int, sizes)
        result = NativeReferenceTetrahedronClip(
            np.empty((vertex_count, 3), dtype=np.int32),
            np.empty((vertex_count + 1,), dtype=np.int32),
            np.empty((incident_count,), dtype=np.int32),
            np.empty((face_count + 1,), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
            np.empty((face_entry_count,), dtype=np.int32),
        )
        _raise_for_call(
            library["phx_mc_reference_tetrahedron_clip_export"](
                handle,
                vertex_count,
                result.supporting_planes.ctypes.data,
                vertex_count + 1,
                result.vertex_incident_offsets.ctypes.data,
                incident_count,
                result.vertex_incident_planes.ctypes.data,
                face_count + 1,
                result.face_offsets.ctypes.data,
                face_count,
                result.face_planes.ctypes.data,
                face_entry_count,
                result.face_vertices.ctypes.data,
            ),
            "reference_tetrahedron_clip_export",
        )
        return result
    finally:
        library["phx_mc_reference_tetrahedron_clip_free"](handle)


def arrange_tetrahedra_exact(
    point_words: object,
    point_offsets: object,
    point_signs: object,
    plane_words: object,
    plane_offsets: object,
    plane_signs: object,
    tetrahedra: object,
    tetrahedron_planes: object,
    parents: object,
    cut_offsets: object,
    cut_planes: object,
    /,
) -> NativeTetrahedraArrangement:
    """Arrange exact tetrahedra using signed one-based plane references.

    Plane rows have a positive first nonzero spatial coefficient. Positive
    references retain the row's ``<= 0`` halfspace; negative references reverse
    it. Negative parents encode source tetrahedron ``i`` as ``-i-1``.
    """

    point_sign_rows = _native_integer_array(point_signs, "point_signs", np.dtype(np.int8))
    plane_sign_rows = _native_integer_array(plane_signs, "plane_signs", np.dtype(np.int8))
    if point_sign_rows.ndim != 2 or point_sign_rows.shape[1] != 4:
        raise ValueError("point_signs must have shape (point_count, 4).")
    if plane_sign_rows.ndim != 2 or plane_sign_rows.shape[1] != 4:
        raise ValueError("plane_signs must have shape (plane_count, 4).")
    point_count, plane_count = point_sign_rows.shape[0], plane_sign_rows.shape[0]
    point_word_bank, point_offset_bank, point_sign_bank = _exact_scalar_bank(
        point_words,
        point_offsets,
        point_sign_rows.reshape(-1),
        4 * point_count,
        "point",
    )
    plane_word_bank, plane_offset_bank, plane_sign_bank = _exact_scalar_bank(
        plane_words,
        plane_offsets,
        plane_sign_rows.reshape(-1),
        4 * plane_count,
        "plane",
    )
    tet_bank = _native_integer_array(tetrahedra, "tetrahedra", np.dtype(np.int32))
    tet_plane_bank = _native_integer_array(
        tetrahedron_planes, "tetrahedron_planes", np.dtype(np.int32)
    )
    parent_bank = _native_integer_array(parents, "parents", np.dtype(np.int32))
    cut_offset_bank = _native_integer_array(
        cut_offsets, "cut_offsets", np.dtype(np.int64)
    )
    cut_plane_bank = _native_integer_array(cut_planes, "cut_planes", np.dtype(np.int32))
    if (
        tet_bank.ndim != 2
        or tet_bank.shape[1] != 4
        or tet_plane_bank.shape != tet_bank.shape
        or parent_bank.ndim != 1
        or cut_offset_bank.shape != (parent_bank.size + 1,)
        or cut_plane_bank.ndim != 1
    ):
        raise ValueError("tetrahedron jobs have inconsistent topology extents.")
    request = _ArrangeTetrahedraExactRequest(
        point_count,
        plane_count,
        tet_bank.shape[0],
        parent_bank.size,
        cut_plane_bank.size,
        point_word_bank.size,
        plane_word_bank.size,
        point_word_bank.ctypes.data,
        point_offset_bank.ctypes.data,
        point_sign_bank.ctypes.data,
        plane_word_bank.ctypes.data,
        plane_offset_bank.ctypes.data,
        plane_sign_bank.ctypes.data,
        tet_bank.ctypes.data,
        tet_plane_bank.ctypes.data,
        parent_bank.ctypes.data,
        cut_offset_bank.ctypes.data,
        cut_plane_bank.ctypes.data,
        0,
    )
    library = _load_library()
    handle = ctypes.c_void_p()
    request.result = ctypes.addressof(handle)
    status = library["phx_mc_arrange_tetrahedra_exact"](ctypes.byref(request))
    if status != MeshcoreStatus.OK:
        if handle.value:
            library["phx_mc_tetrahedra_arrangement_free"](handle)
        _raise_for_call(status, "arrange_tetrahedra_exact")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "arrange_tetrahedra_exact: missing result",
        )
    try:
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_tetrahedra_arrangement_sizes"](handle, sizes.ctypes.data),
            "tetrahedra_arrangement_sizes",
        )
        if np.any(sizes < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "tetrahedra_arrangement_sizes: negative result extent",
            )
        vertex_count, word_count, job_count, face_count, face_entry_count = map(
            int, sizes
        )
        result = NativeTetrahedraArrangement(
            np.empty((word_count,), dtype=np.uint32),
            np.empty((4 * vertex_count + 1,), dtype=np.int64),
            np.empty((vertex_count, 4), dtype=np.int8),
            np.empty((vertex_count,), dtype=np.int32),
            np.empty((job_count + 1,), dtype=np.int64),
            np.empty((face_count + 1,), dtype=np.int64),
            np.empty((face_entry_count,), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
        )
        _raise_for_call(
            library["phx_mc_tetrahedra_arrangement_export"](
                handle,
                vertex_count,
                word_count,
                job_count + 1,
                face_count + 1,
                face_count,
                face_entry_count,
                result.vertex_words.ctypes.data,
                result.vertex_word_offsets.ctypes.data,
                result.vertex_signs.ctypes.data,
                result.vertex_input_index.ctypes.data,
                result.job_face_offsets.ctypes.data,
                result.face_offsets.ctypes.data,
                result.face_vertices.ctypes.data,
                result.face_planes.ctypes.data,
            ),
            "tetrahedra_arrangement_export",
        )
        return result
    finally:
        library["phx_mc_tetrahedra_arrangement_free"](handle)


def planar_partition(
    target_count: int,
    declared_count: int,
    words: np.ndarray,
    offsets: np.ndarray,
    signs: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    /,
) -> tuple[int, int, int]:
    """Decide a partition; the native entry verifies every supplied box exactly."""
    words = np.ascontiguousarray(words, dtype=np.uint32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    signs = np.ascontiguousarray(signs, dtype=np.int8)
    lower = np.ascontiguousarray(lower, dtype=np.float64)
    upper = np.ascontiguousarray(upper, dtype=np.float64)
    count = target_count + declared_count
    if (
        target_count < 0
        or declared_count < 0
        or words.ndim != 1
        or offsets.shape != (6 * count + 2,)
        or signs.shape != (6 * count,)
        or lower.shape != (count, 2)
        or upper.shape != (count, 2)
    ):
        raise ValueError("Planar partition arrays have incompatible shapes.")
    verdict = _I32()
    first = _I64()
    second = _I64()
    status = _load_library()["phx_mc_planar_partition"](
        target_count,
        declared_count,
        words.size,
        words.ctypes.data,
        offsets.ctypes.data,
        signs.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
        ctypes.byref(verdict),
        ctypes.byref(first),
        ctypes.byref(second),
    )
    _raise_for_call(status, "planar_partition")
    return verdict.value, first.value, second.value


register_signatures(
    {
        "phx_mc_polygon_intersection_moments": (
            _I32,
            (_I64, _I32, _P, _P, _I32, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tetrahedron_intersection_moments": (
            _I32,
            (_I64, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tetrahedron_intersection_quadratic_moments": (
            _I32,
            (_I64, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_polygon_intersection_simplices": (
            _I32,
            (_I64, _I32, _P, _P, _I32, _P, _P, _I32, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tetrahedron_intersection_simplices": (
            _I32,
            (_I64, _P, _P, _I32, _P, _P, _P, _P, _P),
        ),
        "phx_mc_polyhedron_clip_moments": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_clip_box_halfplanes": (
            _I32,
            (_I64, _P, _P, _I32, _P, _P, _P, _I32, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_clip_box_halfspaces": (
            _I32,
            (
                _I64,
                _P,
                _P,
                _I32,
                _P,
                _P,
                _P,
                _I32,
                _I32,
                _I32,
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
        "phx_mc_triangle_intersections": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_segment_triangle_intersections": (
            _I32,
            (_I64, _I32, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_point_triangle_locations": (_I32, (_I64, _P, _P, _P, _P, _P)),
        "phx_mc_point_triangle_distances": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_point_triangle_nearest_distances": (_I32, (_I64, _P, _I64, _P, _P)),
        "phx_mc_clip_reference_triangle_exact": (
            _I32,
            (_P, _I64, _P, _P, _I32, _P, _P, _P),
        ),
        "phx_mc_clip_reference_tetrahedron_exact": (
            _I32,
            (ctypes.POINTER(_ReferenceTetrahedronClipRequest),),
        ),
        "phx_mc_reference_tetrahedron_clip_sizes": (_I32, (_P, _P)),
        "phx_mc_reference_tetrahedron_clip_export": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _P, _I64, _P, _I64, _P),
        ),
        "phx_mc_reference_tetrahedron_clip_free": (None, (_P,)),
        "phx_mc_arrange_tetrahedra_exact": (
            _I32,
            (ctypes.POINTER(_ArrangeTetrahedraExactRequest),),
        ),
        "phx_mc_tetrahedra_arrangement_sizes": (_I32, (_P, _P)),
        "phx_mc_tetrahedra_arrangement_export": (
            _I32,
            (_P, _I64, _I64, _I64, _I64, _I64, _I64, *(_P,) * 8),
        ),
        "phx_mc_tetrahedra_arrangement_free": (None, (_P,)),
        "phx_mc_planar_partition": (
            _I32,
            (_I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
    }
)
