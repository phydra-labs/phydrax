#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Delaunay, regular, constrained, power-cell, Voronoi, prism, hex, and overset kernels."""

from __future__ import annotations

import ctypes
import weakref
from enum import IntEnum
from typing import final, NamedTuple

import numpy as np

from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _index_array,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _nonnegative_capacity,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)


class PowerCellFailureReason(IntEnum):
    """Scientific failure location category for native restricted power cells."""

    NONE = 0
    DEGENERATE_VERTEX = 1
    MISSING_PIECE = 2
    INCONSISTENT_FACE = 3
    INVALID_DOMAIN = 4
    CLIP_FAILURE = 5
    SEED_FAILURE = 6
    IMAGE_SOURCE_DOMAIN = 7
    OUTPUT_COUNT_OVERFLOW = 8


class RestrictedPowerFailure(MeshcoreError):
    """Scientific refusal of restricted power-cell construction."""

    def __init__(
        self,
        status: MeshcoreStatus,
        reason: PowerCellFailureReason,
        site: int,
        tet: int,
        clip_status: MeshcoreStatus,
        /,
        *,
        failed_image_coordinate: int = -1,
        failed_component: int = -1,
    ) -> None:
        super().__init__(
            status,
            "restricted power-cell construction failed "
            f"({reason.name}; site={site}; tetrahedron={tet}; clip={clip_status.name})",
        )
        self.reason = reason
        self.site = site
        self.tet = tet
        self.clip_status = clip_status
        self.failed_image_coordinate = failed_image_coordinate
        self.failed_component = failed_component


class _RestrictedPowerCellsRequest(ctypes.Structure):
    _fields_ = (
        ("site_count", _I64),
        ("sites", _P),
        ("weights", _P),
        ("neighbor_offsets", _P),
        ("neighbors", _P),
        ("split_sites", _P),
        ("point_count", _I64),
        ("points", _P),
        ("tet_count", _I64),
        ("tets", _P),
        ("tet_regions", _P),
        ("tet_face_facets", _P),
        ("result", _P),
    )


class _OversetParts(ctypes.Structure):
    _fields_ = (
        ("part_count", _I32),
        ("vertex_offsets", _P),
        ("vertices", _P),
        ("cell_offsets", _P),
        ("cells", _P),
        ("cell_ids", _P),
        ("cell_excluded", _P),
        ("face_offsets", _P),
        ("faces", _P),
        ("face_roles", _P),
        ("priorities", _P),
        ("name_ranks", _P),
        ("fringe_layers", _I32),
        ("donor_priority", _I32),
        ("fringe_donors", _I32),
        ("prove", _I32),
    )


class _OversetResult(ctypes.Structure):
    _fields_ = (
        ("vertex_status", _P),
        ("fringe_layer", _P),
        ("wall_contact", _P),
        ("protected_conflict", _P),
        ("cell_status", _P),
        ("ambiguous", _P),
        ("donor_status", _P),
        ("donor_cell", _P),
        ("donor_reference", _P),
        ("donor_residual", _P),
        ("donor_measure", _P),
        ("candidate_parts", _P),
        ("stats", _P),
    )


class _PrismLayersRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_count", _I64),
        ("vertices", _P),
        ("triangle_count", _I64),
        ("triangles", _P),
        ("layer_count", _I32),
        ("heights", _P),
        ("feature_angle_degrees", _F64),
        ("minimum_scale", _F64),
        ("prove", _I32),
        ("source_normals", _P),
        ("source_shape_operators", _P),
    )


class _PrismLayersResult(ctypes.Structure):
    _fields_ = (
        ("points", _P),
        ("prisms", _P),
        ("displacement", _P),
        ("scale", _P),
        ("vertex_kind", _P),
        ("stats", _P),
    )


class _ConformingVoronoiRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_count", _I64),
        ("vertices", _P),
        ("triangle_count", _I64),
        ("triangles", _P),
        ("triangle_regions", _P),
        ("triangle_facets", _P),
        ("size", _F64),
        ("feature_angle_degrees", _F64),
        ("prove", _I32),
        ("result", ctypes.POINTER(ctypes.c_void_p)),
    )


class _ConformingVoronoiArrays(ctypes.Structure):
    _fields_ = (
        ("vertices", _P),
        ("vertex_triangles", _P),
        ("face_offsets", _P),
        ("face_vertices", _P),
        ("face_cells", _P),
        ("face_facets", _P),
        ("cell_seeds", _P),
        ("cell_regions", _P),
        ("cell_volumes", _P),
        ("cell_centroids", _P),
        ("seeds", _P),
        ("seed_regions", _P),
        ("stats", _P),
        ("exact_offsets", _P),
        ("exact_values", _P),
    )


class _HexDominantRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_count", _I64),
        ("vertices", _P),
        ("triangle_count", _I64),
        ("triangles", _P),
        ("triangle_facets", _P),
        ("core_size", _F64),
        ("boundary_size", _F64),
        ("feature_angle_degrees", _F64),
        ("layer_count", _I32),
        ("layer_thicknesses", _P),
        ("layer_minimum_thickness_fraction", _F64),
        ("prove", _I32),
        ("result", ctypes.POINTER(ctypes.c_void_p)),
    )


class _HexDominantArrays(ctypes.Structure):
    _fields_ = (
        ("points", _P),
        ("face_offsets", _P),
        ("face_vertices", _P),
        ("face_owner", _P),
        ("face_neighbor", _P),
        ("face_facets", _P),
        ("cell_kinds", _P),
        ("cell_roles", _P),
        ("cell_vertex_offsets", _P),
        ("cell_vertices", _P),
        ("vertex_triangles", _P),
        ("vertex_kinds", _P),
        ("stats", _P),
    )


class _RestrictedPowerCellsExactRequest(ctypes.Structure):
    _fields_ = (
        ("original_site_count", _I64),
        ("original_sites", _P),
        ("original_weights", _P),
        ("image_count", _I64),
        ("image_site_owners", _P),
        ("image_coordinate_offsets", _P),
        ("component_count", _I64),
        ("image_coordinate_components", _P),
        ("neighbor_offsets", _P),
        ("neighbors", _P),
        ("split_sites", _P),
        ("point_count", _I64),
        ("points", _P),
        ("tet_count", _I64),
        ("tets", _P),
        ("tet_regions", _P),
        ("tet_face_facets", _P),
        ("result", _P),
        ("failed_image_coordinate", _P),
        ("failed_component", _P),
        ("selected_site_count", _I64),
        ("selected_sites", _P),
    )


class OversetAssembly(NamedTuple):
    """Per-vertex and per-cell records of ``overset_assemble`` (global rows)."""

    vertex_status: np.ndarray
    fringe_layer: np.ndarray
    wall_contact: np.ndarray
    protected_conflict: np.ndarray
    cell_status: np.ndarray
    ambiguous: np.ndarray
    donor_status: np.ndarray
    donor_cell: np.ndarray
    donor_reference: np.ndarray
    donor_residual: np.ndarray
    donor_measure: np.ndarray
    candidate_parts: np.ndarray
    # Seconds of hole map, cut cells, fringe, donor index, coverage, donor
    # construction, certification and total; then hole vertices, receptors,
    # orphans, rejected candidates, located candidates, ambiguous cells,
    # fringe donors and shared-face donors.
    stats: np.ndarray


def overset_assemble(
    vertex_offsets: object,
    vertices: object,
    cell_offsets: object,
    cells: object,
    cell_ids: object,
    cell_excluded: object,
    face_offsets: object,
    faces: object,
    face_roles: object,
    priorities: object,
    name_ranks: object,
    /,
    *,
    fringe_layers: int,
    donor_priority: int,
    fringe_donors: bool,
    prove: bool,
) -> OversetAssembly:
    """Assemble overset blanking and certified donors of 3D tet/hex parts.

    Rows follow ``phx_mc_overset_assemble``: world-frame vertices, cells as
    rows of eight global vertex indices (tetrahedra padded with -1), exterior
    faces as rows of four (triangles padded with -1) with roles 0 other,
    1 wall, 2 receptor boundary.
    """

    vertex_bounds = _native_integer_array(
        vertex_offsets, "vertex_offsets", np.dtype(np.int64)
    )
    points = _points(vertices, "vertices", 3)
    cell_bounds = _native_integer_array(cell_offsets, "cell_offsets", np.dtype(np.int64))
    cell_rows = _native_integer_array(cells, "cells", np.dtype(np.int32))
    identifiers = _native_integer_array(cell_ids, "cell_ids", np.dtype(np.int64))
    excluded = np.ascontiguousarray(cell_excluded, dtype=np.uint8)
    face_bounds = _native_integer_array(face_offsets, "face_offsets", np.dtype(np.int64))
    face_rows = _native_integer_array(faces, "faces", np.dtype(np.int32))
    roles = np.ascontiguousarray(face_roles, dtype=np.uint8)
    part_priorities = _native_integer_array(priorities, "priorities", np.dtype(np.int32))
    ranks = _native_integer_array(name_ranks, "name_ranks", np.dtype(np.int32))
    part_count = part_priorities.shape[0]
    vertex_count, cell_count, face_count = (
        points.shape[0],
        cell_rows.shape[0],
        face_rows.shape[0],
    )
    if (
        part_priorities.ndim != 1
        or ranks.shape != part_priorities.shape
        or any(
            bounds.shape != (part_count + 1,)
            for bounds in (vertex_bounds, cell_bounds, face_bounds)
        )
        or cell_rows.shape != (cell_count, 8)
        or face_rows.shape != (face_count, 4)
        or identifiers.shape != (cell_count,)
        or excluded.shape != (cell_count,)
        or roles.shape != (face_count,)
        or int(vertex_bounds[-1]) != vertex_count
        or int(cell_bounds[-1]) != cell_count
        or int(face_bounds[-1]) != face_count
    ):
        raise ValueError("Overset part arrays have inconsistent shapes or offsets.")
    for name, value in (
        ("fringe_layers", fringe_layers),
        ("donor_priority", donor_priority),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")
    if not isinstance(prove, bool) or not isinstance(fringe_donors, bool):
        raise TypeError("prove and fringe_donors must be bools.")
    result = OversetAssembly(
        np.empty((vertex_count,), dtype=np.int8),
        np.empty((vertex_count,), dtype=np.int32),
        np.empty((vertex_count,), dtype=np.uint8),
        np.empty((vertex_count,), dtype=np.uint8),
        np.empty((cell_count,), dtype=np.int8),
        np.empty((cell_count,), dtype=np.uint8),
        np.empty((vertex_count,), dtype=np.int32),
        np.empty((vertex_count,), dtype=np.int64),
        np.empty((vertex_count, 3), dtype=np.float64),
        np.empty((vertex_count,), dtype=np.float64),
        np.empty((vertex_count,), dtype=np.float64),
        np.empty((vertex_count,), dtype=np.int32),
        np.empty((16,), dtype=np.float64),
    )
    parts = _OversetParts(
        part_count=part_count,
        vertex_offsets=vertex_bounds.ctypes.data,
        vertices=points.ctypes.data,
        cell_offsets=cell_bounds.ctypes.data,
        cells=cell_rows.ctypes.data,
        cell_ids=identifiers.ctypes.data,
        cell_excluded=excluded.ctypes.data,
        face_offsets=face_bounds.ctypes.data,
        faces=face_rows.ctypes.data,
        face_roles=roles.ctypes.data,
        priorities=part_priorities.ctypes.data,
        name_ranks=ranks.ctypes.data,
        fringe_layers=_int32_argument(fringe_layers, "fringe_layers"),
        donor_priority=_int32_argument(donor_priority, "donor_priority"),
        fringe_donors=1 if fringe_donors else 0,
        prove=1 if prove else 0,
    )
    outputs = _OversetResult(*(array.ctypes.data for array in result))
    status = _load_library()["phx_mc_overset_assemble"](
        ctypes.byref(parts), ctypes.byref(outputs)
    )
    _raise_for_call(status, "overset_assemble")
    return result


class PrismLayers(NamedTuple):
    """Levels, prisms and evidence of ``prism_layers``.

    ``points`` holds level ``k`` of wall vertex ``v`` at row ``k * n + v``
    (level 0 is the wall bitwise); ``prisms`` holds layer ``k`` of triangle
    ``t`` at row ``k * m + t`` as bottom ``(a, b, c)`` then the tops over them.
    ``status`` is OK, or UNRESOLVED when a failure remained at the minimum
    scale (the arrays then hold the last construction).
    """

    status: MeshcoreStatus
    points: np.ndarray
    prisms: np.ndarray
    displacement: np.ndarray
    scale: np.ndarray
    vertex_kind: np.ndarray
    # Seconds of topology, jets, directions, relaxation, construction,
    # certification and total; then ridge vertices, corner vertices, relaxed
    # vertices, thinned vertices, thinned ridge/corner vertices, minimum
    # scale, repair rounds, invalid prisms, top-level contacts (-1 without
    # prove), certified, minimum float corner ratio, feature edges and
    # relaxation updates and the failures detected over every repair round.
    stats: np.ndarray


def prism_layers(
    vertices: object,
    triangles: object,
    heights: object,
    /,
    *,
    feature_angle_degrees: float,
    minimum_scale: float,
    prove: bool,
    source_normals: object | None = None,
    source_shape_operators: object | None = None,
) -> PrismLayers:
    """Grow prism layers from a closed oriented triangle wall.

    Rows follow ``phx_mc_prism_layers``: triangles oriented so their normals
    point into the layer domain, ``heights`` the increasing cumulative level
    heights. ``source_normals`` (m, 3, 3) and ``source_shape_operators``
    (m, 3, 6), given together, are the per-corner source-surface frames
    (unit normal into the layer domain, or zero where the chart is singular;
    shape-operator entries xx, xy, xz, yy, yz, zz) from which the levels are
    measured; without them the kernel fits the surface through the vertices.
    """

    points = _points(vertices, "vertices", 3)
    rows = _native_integer_array(triangles, "triangles", np.dtype(np.int32))
    levels = np.ascontiguousarray(heights, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 3 or levels.ndim != 1 or levels.size < 1:
        raise ValueError("prism_layers takes (m, 3) triangles and a heights vector.")
    if not isinstance(prove, bool):
        raise TypeError("prove must be a bool.")
    for name, value in (
        ("feature_angle_degrees", feature_angle_degrees),
        ("minimum_scale", minimum_scale),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise TypeError(f"{name} must be a real number.")
    vertex_count, triangle_count = points.shape[0], rows.shape[0]
    if (source_normals is None) != (source_shape_operators is None):
        raise ValueError(
            "source_normals and source_shape_operators are given together or not at all."
        )
    frames = None
    if source_normals is not None:
        frames = (
            _real_array(source_normals, "source_normals"),
            _real_array(source_shape_operators, "source_shape_operators"),
        )
        if frames[0].shape != (triangle_count, 3, 3) or frames[1].shape != (
            triangle_count,
            3,
            6,
        ):
            raise ValueError(
                "source frames take (m, 3, 3) normals and (m, 3, 6) shape operators."
            )
    layer_count = levels.shape[0]
    arrays = (
        np.empty(((layer_count + 1) * vertex_count, 3), dtype=np.float64),
        np.empty((layer_count * triangle_count, 6), dtype=np.int32),
        np.empty((vertex_count, 3), dtype=np.float64),
        np.empty((vertex_count,), dtype=np.float64),
        np.empty((vertex_count,), dtype=np.uint8),
        np.empty((21,), dtype=np.float64),
    )
    request = _PrismLayersRequest(
        vertex_count=vertex_count,
        vertices=points.ctypes.data,
        triangle_count=triangle_count,
        triangles=rows.ctypes.data,
        layer_count=_int32_argument(layer_count, "layer_count"),
        heights=levels.ctypes.data,
        feature_angle_degrees=float(feature_angle_degrees),
        minimum_scale=float(minimum_scale),
        prove=1 if prove else 0,
        source_normals=None if frames is None else frames[0].ctypes.data,
        source_shape_operators=None if frames is None else frames[1].ctypes.data,
    )
    outputs = _PrismLayersResult(*(array.ctypes.data for array in arrays))
    status = _load_library()["phx_mc_prism_layers"](
        ctypes.byref(request), ctypes.byref(outputs)
    )
    if status != MeshcoreStatus.UNRESOLVED:
        _raise_for_call(
            status,
            "prism_layers",
            contracts={
                MeshcoreStatus.INVALID_INPUT: "the wall must be a closed, "
                "consistently oriented triangle manifold using every vertex.",
                MeshcoreStatus.DEGENERATE_INPUT: "a wall triangle has zero area.",
            },
        )
    return PrismLayers(MeshcoreStatus(status), *arrays)


class ConformingVoronoi(NamedTuple):
    """Cells of ``conforming_voronoi``: Voronoi cells of conforming seeds.

    Face ``f`` is the counterclockwise loop
    ``face_vertices[face_offsets[f]:face_offsets[f + 1]]`` whose normal points
    out of cell ``face_cells[f, 0]`` into ``face_cells[f, 1]`` (``-1`` on the
    exterior); ``face_facets[f]`` is the source facet of a boundary or
    interface face and ``-1`` otherwise. ``vertex_triangles[v]`` is the
    nearest input triangle of a vertex on a boundary or interface face, ``-1``
    otherwise. ``seeds`` holds every seed (interior seeds first) and
    ``seed_regions`` their regions (``-1``: exterior ghost); cell ``c`` is the
    Voronoi cell of ``seeds[cell_seeds[c]]`` in the diagram of all seeds.
    Vertex ``v`` is exact: ``x_k = N_k / D`` with ``N_0, N_1, N_2, D`` the
    expansions ``exact_values[exact_offsets[4 v + k]:exact_offsets[4 v + k + 1]]``
    (sums of their components); ``vertices`` holds the nearest binary64
    values. ``status`` is OK, or UNRESOLVED when a cell leaks after the
    repairs or certification failed (the arrays then hold the last
    construction). ``stats`` follows ``phx_mc_conforming_voronoi``.
    """

    status: MeshcoreStatus
    vertices: np.ndarray
    vertex_triangles: np.ndarray
    face_offsets: np.ndarray
    face_vertices: np.ndarray
    face_cells: np.ndarray
    face_facets: np.ndarray
    cell_seeds: np.ndarray
    cell_regions: np.ndarray
    cell_volumes: np.ndarray
    cell_centroids: np.ndarray
    seeds: np.ndarray
    seed_regions: np.ndarray
    # Seconds of seeding, Delaunay, cells, publication, certification and
    # total; seeds, interior seeds, ghosts, lattice seeds, cells, boundary
    # cells, boundary faces, faces, repair rounds, certified (1/0, -1 without
    # prove), open cell edges and local Delaunay violations (-1 without
    # prove), signed relative volume error, largest boundary vertex distance /
    # size, certified boundary distance bound / size (-1 without prove),
    # feature edges, size, surface spacing, exact boundary (1/0) and a bound
    # of the absolute relative volume error.
    stats: np.ndarray
    exact_offsets: np.ndarray
    exact_values: np.ndarray


def conforming_voronoi(
    vertices: object,
    triangles: object,
    triangle_regions: object,
    triangle_facets: object,
    /,
    *,
    size: float,
    feature_angle_degrees: float,
    prove: bool,
) -> ConformingVoronoi:
    """Conforming Voronoi cells of a triangulated solid for the cell size ``size``.

    Rows follow ``phx_mc_conforming_voronoi``: triangle ``t`` separates region
    ``triangle_regions[t, 0]`` in front (along its normal) from
    ``triangle_regions[t, 1]`` behind, ``-1`` the exterior.
    """

    points = _points(vertices, "vertices", 3)
    rows = _native_integer_array(triangles, "triangles", np.dtype(np.int32))
    sides = _native_integer_array(
        triangle_regions, "triangle_regions", np.dtype(np.int32)
    )
    facets = _native_integer_array(triangle_facets, "triangle_facets", np.dtype(np.int32))
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or sides.shape != (rows.shape[0], 2)
        or facets.shape != (rows.shape[0],)
    ):
        raise ValueError(
            "conforming_voronoi takes (m, 3) triangles, (m, 2) regions and (m,) facets."
        )
    if not isinstance(prove, bool):
        raise TypeError("prove must be a bool.")
    for name, value in (("size", size), ("feature_angle_degrees", feature_angle_degrees)):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise TypeError(f"{name} must be a real number.")
    handle = ctypes.c_void_p()
    request = _ConformingVoronoiRequest(
        vertex_count=points.shape[0],
        vertices=points.ctypes.data,
        triangle_count=rows.shape[0],
        triangles=rows.ctypes.data,
        triangle_regions=sides.ctypes.data,
        triangle_facets=facets.ctypes.data,
        size=float(size),
        feature_angle_degrees=float(feature_angle_degrees),
        prove=1 if prove else 0,
        result=ctypes.pointer(handle),
    )
    library = _load_library()
    status = library["phx_mc_conforming_voronoi"](ctypes.byref(request))
    if not handle.value:
        _raise_for_call(
            status,
            "conforming_voronoi",
            contracts={
                MeshcoreStatus.DEGENERATE_INPUT: "a zero-area triangle.",
                MeshcoreStatus.UNRESOLVED: "no seed lies in the solid.",
            },
        )
        raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, "missing Voronoi result")
    try:
        sizes = np.empty((6,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_conforming_voronoi_sizes"](handle, sizes.ctypes.data),
            "conforming_voronoi_sizes",
        )
        vertex_count, face_count, entry_count, cell_count, seed_count, exact_count = (
            int(value) for value in sizes
        )
        arrays = (
            np.empty((vertex_count, 3), dtype=np.float64),
            np.empty((vertex_count,), dtype=np.int32),
            np.empty((face_count + 1,), dtype=np.int64),
            np.empty((entry_count,), dtype=np.int32),
            np.empty((face_count, 2), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
            np.empty((cell_count,), dtype=np.int32),
            np.empty((cell_count,), dtype=np.int32),
            np.empty((cell_count,), dtype=np.float64),
            np.empty((cell_count, 3), dtype=np.float64),
            np.empty((seed_count, 3), dtype=np.float64),
            np.empty((seed_count,), dtype=np.int32),
            np.empty((26,), dtype=np.float64),
            np.empty((4 * vertex_count + 1,), dtype=np.int64),
            np.empty((exact_count,), dtype=np.float64),
        )
        outputs = _ConformingVoronoiArrays(*(array.ctypes.data for array in arrays))
        _raise_for_call(
            library["phx_mc_conforming_voronoi_export"](handle, ctypes.byref(outputs)),
            "conforming_voronoi_export",
        )
    finally:
        library["phx_mc_conforming_voronoi_free"](handle)
    return ConformingVoronoi(MeshcoreStatus(status), *arrays)


@final
class _HexDominantProof:
    """Own the immutable native face bank for deferred verification."""

    __slots__ = ("_handle", "_library")

    def __init__(self, library: MeshcoreLibrary, handle: ctypes.c_void_p, /) -> None:
        self._library = library
        self._handle = handle
        weakref.finalize(handle, library["phx_mc_hex_dominant_free"], handle.value)

    def uncertified_cells(self, /) -> int:
        failed = _I64()
        status = self._library["phx_mc_hex_dominant_certify"](
            self._handle, ctypes.addressof(failed)
        )
        if status != MeshcoreStatus.UNRESOLVED:
            _raise_for_call(status, "hex_dominant_certify")
        return failed.value


class HexDominant(NamedTuple):
    """Face-based mixed mesh of ``hex_dominant``.

    Face ``f`` is the loop ``face_vertices[face_offsets[f]:face_offsets[f + 1]]``
    oriented out of ``face_owner[f]``; ``face_neighbor[f]`` is ``-1`` on the
    boundary, where ``face_facets[f]`` is the facet of the input triangle
    nearest the face (``-1`` inside). ``cell_kinds``: 0 hexahedron (its eight
    vertices ``cell_vertices[cell_vertex_offsets[c]:cell_vertex_offsets[c + 1]]``
    in the reference order), 1 polyhedron (no vertex list). ``cell_roles``: 0
    core, 1 projection layer, 2 boundary layer. ``vertex_triangles`` is the
    nearest input triangle of a wall vertex (``-1`` elsewhere);
    ``vertex_kinds``: 0 interior, 1 patch, 2 feature curve, 3 corner, 4 layer.
    ``status`` is OK, or UNRESOLVED when a cell failed certification (the
    arrays then hold the construction).
    """

    status: MeshcoreStatus
    points: np.ndarray
    face_offsets: np.ndarray
    face_vertices: np.ndarray
    face_owner: np.ndarray
    face_neighbor: np.ndarray
    face_facets: np.ndarray
    cell_kinds: np.ndarray
    cell_roles: np.ndarray
    cell_vertex_offsets: np.ndarray
    cell_vertices: np.ndarray
    vertex_triangles: np.ndarray
    vertex_kinds: np.ndarray
    # Seconds of the whole call, surface, octree and core, faces, projection,
    # smoothing and layers, certification; cells, hexahedra, polyhedra,
    # certified hexahedra, layer cells, staircase faces, feature edges,
    # patches, largest wall vertex distance, largest sampled boundary
    # distance, manifold removals, partition flips, curve vertices, corner
    # vertices, undone smoothing moves, certified (1/0, -1 without prove),
    # uncertified cells, hexahedra published as polyhedra, octree levels.
    stats: np.ndarray
    proof: _HexDominantProof | None = None


def hex_dominant(
    vertices: object,
    triangles: object,
    triangle_facets: object,
    /,
    *,
    core_size: float,
    boundary_size: float,
    feature_angle_degrees: float,
    layer_thicknesses: object,
    layer_minimum_thickness_fraction: float,
    prove: bool,
    parallelism: int = 1,
) -> HexDominant:
    """Hex-dominant mesh of a closed outward-oriented triangle surface.

    Rows follow ``phx_mc_hex_dominant_build``: ``core_size`` is
    ``boundary_size`` times a power of two; ``layer_thicknesses`` (possibly
    empty) are the hexahedral layer thicknesses from the wall outward, and a
    smoothing tilt of a layer column keeps each of its layer cells at least
    ``layer_minimum_thickness_fraction`` (in ``(0, 1]``) of its thickness.
    ``parallelism`` caps workers for independent face and cell geometry.
    """

    points = _points(vertices, "vertices", 3)
    rows = _native_integer_array(triangles, "triangles", np.dtype(np.int32))
    facets = _native_integer_array(triangle_facets, "triangle_facets", np.dtype(np.int32))
    layers = np.ascontiguousarray(layer_thicknesses, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or facets.shape != (rows.shape[0],)
        or layers.ndim != 1
    ):
        raise ValueError(
            "hex_dominant takes (m, 3) triangles, (m,) facets and a thickness vector."
        )
    if not isinstance(prove, bool):
        raise TypeError("prove must be a bool.")
    for name, value in (
        ("core_size", core_size),
        ("boundary_size", boundary_size),
        ("feature_angle_degrees", feature_angle_degrees),
        ("layer_minimum_thickness_fraction", layer_minimum_thickness_fraction),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise TypeError(f"{name} must be a real number.")
    handle = ctypes.c_void_p()
    request = _HexDominantRequest(
        vertex_count=points.shape[0],
        vertices=points.ctypes.data,
        triangle_count=rows.shape[0],
        triangles=rows.ctypes.data,
        triangle_facets=facets.ctypes.data,
        core_size=float(core_size),
        boundary_size=float(boundary_size),
        feature_angle_degrees=float(feature_angle_degrees),
        layer_count=_int32_argument(layers.shape[0], "layer_count"),
        layer_thicknesses=layers.ctypes.data,
        layer_minimum_thickness_fraction=float(layer_minimum_thickness_fraction),
        prove=1 if prove else 0,
        result=ctypes.pointer(handle),
    )
    library = _load_library()
    workers = _int32_argument(parallelism, "parallelism")
    status = library["phx_mc_hex_dominant_build"](ctypes.byref(request), workers)
    if not handle.value:
        _raise_for_call(
            status,
            "hex_dominant",
            contracts={
                MeshcoreStatus.INVALID_INPUT: "the surface must be a closed, "
                "consistently outward-oriented triangle manifold using every vertex.",
                MeshcoreStatus.DEGENERATE_INPUT: "a surface triangle has zero area.",
            },
        )
        raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, "missing hex-dominant result")
    proof = None
    try:
        sizes = np.empty((5,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_hex_dominant_sizes"](handle, sizes.ctypes.data),
            "hex_dominant_sizes",
        )
        point_count, face_count, entry_count, cell_count, cell_entry_count = (
            int(value) for value in sizes
        )
        arrays = (
            np.empty((point_count, 3), dtype=np.float64),
            np.empty((face_count + 1,), dtype=np.int64),
            np.empty((entry_count,), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
            np.empty((face_count,), dtype=np.int32),
            np.empty((cell_count,), dtype=np.uint8),
            np.empty((cell_count,), dtype=np.uint8),
            np.empty((cell_count + 1,), dtype=np.int64),
            np.empty((cell_entry_count,), dtype=np.int32),
            np.empty((point_count,), dtype=np.int32),
            np.empty((point_count,), dtype=np.uint8),
            np.empty((28,), dtype=np.float64),
        )
        outputs = _HexDominantArrays(*(array.ctypes.data for array in arrays))
        _raise_for_call(
            library["phx_mc_hex_dominant_export"](handle, ctypes.byref(outputs)),
            "hex_dominant_export",
        )
        if not prove and status == MeshcoreStatus.OK:
            proof = _HexDominantProof(library, handle)
    finally:
        if proof is None:
            library["phx_mc_hex_dominant_free"](handle)
    return HexDominant(MeshcoreStatus(status), *arrays, proof)


def _mesh_shape(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, /
) -> tuple[int, int, int, int]:
    shape = (ctypes.c_int64 * 4)()
    _raise_for_call(library["phx_mc_mesh_shape"](handle, shape), "mesh_shape")
    dimension, point_count, cell_count, input_count = shape
    index_limit = np.iinfo(np.int32).max
    if (
        dimension not in (2, 3)
        or not 0 <= point_count < index_limit
        or cell_count < 0
        or not 0 <= input_count < index_limit
    ):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "mesh handle reported invalid output sizes"
        )
    return dimension, point_count, cell_count, input_count


def _read_mesh(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, /
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    # The native handle is released even when a copy fails. Every array is
    # written in full by the copy, so it is allocated uninitialized.
    try:
        dimension, point_count, cell_count, input_count = _mesh_shape(library, handle)
        points = np.empty((point_count, dimension), dtype=np.float64)
        cells = np.empty((cell_count, dimension + 1), dtype=np.int32)
        vertex_map = np.empty((input_count,), dtype=np.int32)
        cell_segments = np.empty((cell_count, 3), dtype=np.int32)
        constraint_sources = np.empty((point_count,), dtype=np.int32)
        constraint_parents = np.empty((point_count, 2), dtype=np.int32)
        constraint_ratios = np.empty((point_count,), dtype=np.float64)
        _raise_for_call(
            library["phx_mc_mesh_copy_all"](
                handle,
                point_count,
                cell_count,
                input_count,
                points.ctypes.data,
                cells.ctypes.data,
                vertex_map.ctypes.data,
                cell_segments.ctypes.data,
                constraint_sources.ctypes.data,
                constraint_parents.ctypes.data,
                constraint_ratios.ctypes.data,
            ),
            "mesh_copy_all",
        )
    finally:
        library["phx_mc_mesh_free"](handle)
    return (
        points,
        cells,
        vertex_map,
        cell_segments,
        constraint_sources,
        constraint_parents,
        constraint_ratios,
    )


def _triangulate(
    name: str,
    points: object,
    weights: object | None,
    width: int,
    trailing: tuple[int, ...] = (),
    /,
) -> tuple[np.ndarray, np.ndarray]:
    library = _load_library()
    point_array = _points(points, "points", width)
    count = point_array.shape[0]
    if name == "phx_mc_delaunay_2d" and count <= 4096:
        # A planar triangulation has at most 2n - 5 finite triangles.
        # Bound the speculative buffer to 96 KiB; larger calls allocate
        # only after native construction knows the exact count.
        capacity = max(0, 2 * count - 5)
        cells = np.empty((capacity, 3), dtype=np.int32)
        vertex_map = np.empty((count,), dtype=np.int32)
        written = ctypes.c_int64()
        status = library["phx_mc_delaunay_2d_into"](
            count,
            point_array.ctypes.data,
            capacity,
            cells.ctypes.data,
            vertex_map.ctypes.data,
            ctypes.addressof(written),
        )
        if status != MeshcoreStatus.OK:
            _raise_for_call(status, "delaunay_2d")
        return cells[: written.value], vertex_map
    handle = ctypes.c_void_p()
    if weights is None:
        status = library[name](
            count, point_array.ctypes.data, ctypes.addressof(handle), *trailing
        )
    else:
        weight_array = _real_array(weights, "weights")
        if weight_array.shape != (count,):
            raise ValueError("weights must have shape (n,).")
        status = library[name](
            count,
            point_array.ctypes.data,
            weight_array.ctypes.data,
            ctypes.addressof(handle),
            *trailing,
        )
    operation = name.removeprefix("phx_mc_")
    if status != MeshcoreStatus.OK:
        if (
            name == "phx_mc_regular_3d_bounded"
            and status == MeshcoreStatus.CAPACITY_EXCEEDED
        ):
            raise MeshcoreError(
                MeshcoreStatus.CAPACITY_EXCEEDED,
                f"{operation}: finite tetrahedron count exceeds max_tetrahedra={trailing[0]}.",
            )
        _raise_for_call(status, operation)
    if not handle.value:
        raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, f"{operation}: missing mesh")
    try:
        dimension, _, cell_count, input_count = _mesh_shape(library, handle)
        cells = np.empty((cell_count, dimension + 1), dtype=np.int32)
        vertex_map = np.empty((input_count,), dtype=np.int32)
        _raise_for_call(
            library["phx_mc_mesh_copy_cells"](handle, cell_count, cells.ctypes.data),
            "mesh_copy_cells",
        )
        _raise_for_call(
            library["phx_mc_mesh_copy_vertex_map"](
                handle, input_count, vertex_map.ctypes.data
            ),
            "mesh_copy_vertex_map",
        )
    finally:
        library["phx_mc_mesh_free"](handle)
    return cells, vertex_map


def delaunay_2d(points: object, /) -> tuple[np.ndarray, np.ndarray]:
    """Exact Delaunay triangulation of ``(n, 2)`` points.

    Returns ``(triangles (T, 3) int32, vertex_map (n,) int32)``; triangles are
    counterclockwise, canonically ordered, and cocircular ties are resolved by
    index-ordered symbolic perturbation. ``vertex_map`` sends duplicates to
    their smallest identical index.
    """

    return _triangulate("phx_mc_delaunay_2d", points, None, 2)


def delaunay_3d(points: object, /, *, parallelism: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Delaunay tetrahedralization of ``(n, 3)`` points.

    Returns positively oriented, canonically ordered tetrahedra and the input
    vertex map. ``parallelism`` workers insert in rounds of conflict-free
    cavities; the result does not depend on it.
    """

    return _triangulate("phx_mc_delaunay_3d", points, None, 3, (parallelism,))


def regular_2d(points: object, weights: object, /) -> tuple[np.ndarray, np.ndarray]:
    """Exact regular (weighted Delaunay) triangulation; redundant points map to -1."""

    return _triangulate("phx_mc_regular_2d", points, weights, 2)


def regular_3d(
    points: object,
    weights: object,
    /,
    *,
    parallelism: int,
    max_tetrahedra: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact regular (weighted Delaunay) tetrahedralization; redundant points map to -1.

    ``parallelism`` workers insert in rounds; the result does not depend on it.
    A finite-cell limit requires serial insertion and refuses the first
    intermediate triangulation that exceeds it.
    """

    if max_tetrahedra is not None:
        if parallelism != 1:
            raise ValueError("A finite tetrahedron limit requires parallelism=1.")
        limit = _nonnegative_capacity(
            max_tetrahedra, "max_tetrahedra", np.iinfo(np.int64).max
        )
        return _triangulate("phx_mc_regular_3d_bounded", points, weights, 3, (limit,))
    return _triangulate("phx_mc_regular_3d", points, weights, 3, (parallelism,))


class RestrictedDelaunayCriteria(NamedTuple):
    """Refinement targets of `implicit_restricted_delaunay`.

    Restricted facets are refined while their longest edge exceeds
    ``facet_edge``, their circumcenter lies farther than ``facet_distance``
    from their surface Delaunay ball center, or their smallest angle is below
    ``facet_angle_degrees`` (at most 30). Inside cells are refined while their
    circumradius exceeds ``cell_size`` or their radius-edge ratio exceeds
    ``radius_edge_bound`` (None: no ratio target); cells then below the ratio,
    ``minimum_dihedral_degrees`` or ``minimum_relative_determinant`` go through
    the fixed-boundary quality improvement. Box roots closer than
    ``seed_spacing * facet_edge`` to an earlier seed are left to refinement.
    """

    facet_edge: float
    facet_distance: float
    facet_angle_degrees: float
    cell_size: float
    radius_edge_bound: float | None
    minimum_dihedral_degrees: float
    minimum_relative_determinant: float
    seed_spacing: float


class RestrictedImplicitVolume(NamedTuple):
    """Tetrahedra of ``{f <= 0}`` by restricted Delaunay refinement (construction only).

    ``points`` rows are the vertices, ``cells`` positive tetrahedra and
    ``boundary_faces`` the outward boundary triangles. The construction report:
    refinement ``insertions``, surface ``repair_rounds``, whether the
    restricted surface matched the requested topology, the box roots no
    surface vertex covers, the facets still violating the criteria because
    the separation bound refused their refinement point, and the cells the
    quality improvement left unmet. ``status`` is ``UNRESOLVED`` when the
    separation bound stopped or refused the refinement, or an inside cell
    reached the far box; the arrays are then the proposal reached.
    """

    points: np.ndarray
    cells: np.ndarray
    boundary_faces: np.ndarray
    insertions: int
    repair_rounds: int
    topology_matched: bool
    uncovered_roots: int
    refused_facets: int
    unmet_cells: int
    status: MeshcoreStatus


def implicit_restricted_delaunay(
    instructions: np.ndarray,
    indices: np.ndarray,
    parameters: np.ndarray,
    seed_lower: np.ndarray,
    seed_upper: np.ndarray,
    output_entry: int,
    guards: np.ndarray,
    lower: object,
    upper: object,
    criteria: RestrictedDelaunayCriteria,
    components: int,
    euler_characteristic: int,
    extra_seeds: object,
    /,
) -> RestrictedImplicitVolume:
    """Restricted Delaunay meshing of an interval program's solid ``{f <= 0}``.

    ``instructions``, ``indices`` and ``parameters`` are a validated native
    interval program with three inputs; ``seed_lower`` and ``seed_upper`` its
    interval workspace templates, ``output_entry`` the workspace entry of f
    and ``guards`` the workspace entries whose lower bound must be ``>= 0``
    (the program's domain guards: a box on which one may fail is kept by the
    seed cover). The box ``[lower, upper]`` contains the zero set, whose restricted
    surface should have ``components`` edge-connected components and Euler
    characteristic ``euler_characteristic``. ``extra_seeds`` ``(n, 3)`` are
    points near the zero set added to the box-tree seeds. The result is a
    proposal: it is certified afterwards.
    """
    instruction_array = _native_integer_array(
        instructions, "instructions", np.dtype(np.int64)
    )
    index_array = _native_integer_array(indices, "indices", np.dtype(np.int64))
    parameter_array = _real_array(parameters, "parameters")
    seed_lo_array = _real_array(seed_lower, "seed_lower")
    seed_hi_array = _real_array(seed_upper, "seed_upper")
    if instruction_array.ndim != 2 or instruction_array.shape[1] != 8:
        raise ValueError("instructions must have shape (rows, 8).")
    if index_array.ndim != 1 or parameter_array.ndim != 1:
        raise ValueError("indices and parameters must be one-dimensional.")
    if seed_lo_array.ndim != 1 or seed_hi_array.shape != seed_lo_array.shape:
        raise ValueError(
            "seed_lower and seed_upper must be equal-shaped one-dimensional arrays."
        )
    if isinstance(output_entry, bool) or not isinstance(output_entry, (int, np.integer)):
        raise TypeError("output_entry must be an integer.")
    lower_array = _real_array(lower, "lower")
    upper_array = _real_array(upper, "upper")
    if lower_array.shape != (3,) or upper_array.shape != (3,):
        raise ValueError("lower and upper must have shape (3,).")
    guard_array = np.ascontiguousarray(
        _native_integer_array(guards, "guards", np.dtype(np.int64))
    )
    if guard_array.ndim != 1:
        raise ValueError("guards must be one-dimensional.")
    seeds = _real_array(extra_seeds, "extra_seeds")
    if seeds.ndim != 2 or seeds.shape[1] != 3:
        raise ValueError("extra_seeds must have shape (n, 3).")
    values = np.asarray(
        (
            criteria.facet_edge,
            criteria.facet_distance,
            criteria.facet_angle_degrees,
            criteria.cell_size,
            0.0 if criteria.radius_edge_bound is None else criteria.radius_edge_bound,
            criteria.minimum_dihedral_degrees,
            criteria.minimum_relative_determinant,
            criteria.seed_spacing,
        ),
        dtype=np.float64,
    )
    topology = np.asarray((components, euler_characteristic), dtype=np.int64)
    library = _load_library()
    handle = ctypes.c_void_p()
    status = MeshcoreStatus(
        library["phx_mc_implicit_restricted_delaunay"](
            _data_pointer(instruction_array),
            instruction_array.shape[0],
            _data_pointer(index_array),
            index_array.size,
            _data_pointer(parameter_array),
            parameter_array.size,
            _data_pointer(seed_lo_array),
            _data_pointer(seed_hi_array),
            seed_lo_array.size,
            int(output_entry),
            _data_pointer(guard_array),
            guard_array.size,
            lower_array.ctypes.data,
            upper_array.ctypes.data,
            values.ctypes.data,
            topology.ctypes.data,
            seeds.shape[0],
            _data_pointer(seeds),
            ctypes.addressof(handle),
        )
    )
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "implicit_restricted_delaunay")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "implicit_restricted_delaunay: missing volume"
        )
    # The native handle is released even when a copy fails.
    try:
        sizes = np.zeros((3,), dtype=np.int64)
        report = np.zeros((6,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_restricted_volume_sizes"](
                handle, sizes.ctypes.data, report.ctypes.data
            ),
            "restricted_volume_sizes",
        )
        points = np.empty((int(sizes[0]), 3), dtype=np.float64)
        cells = np.empty((int(sizes[1]), 4), dtype=np.int32)
        faces = np.empty((int(sizes[2]), 3), dtype=np.int32)
        _raise_for_call(
            library["phx_mc_restricted_volume_copy"](
                handle, points.ctypes.data, cells.ctypes.data, faces.ctypes.data
            ),
            "restricted_volume_copy",
        )
    finally:
        library["phx_mc_restricted_volume_free"](handle)
    return RestrictedImplicitVolume(
        points,
        cells,
        faces,
        int(report[0]),
        int(report[1]),
        bool(report[2]),
        int(report[3]),
        int(report[4]),
        int(report[5]),
        status,
    )


class RestrictedPowerCells(NamedTuple):
    """Restricted power cells, piece ancestry, and vertex construction witnesses."""

    vertices: np.ndarray
    face_offsets: np.ndarray
    face_vertices: np.ndarray
    face_cells: np.ndarray
    face_facets: np.ndarray
    cell_sites: np.ndarray
    cell_regions: np.ndarray
    cell_volumes: np.ndarray
    cell_moments: np.ndarray
    cell_second_moments: np.ndarray
    piece_sites: np.ndarray
    piece_tets: np.ndarray
    piece_cells: np.ndarray
    piece_volumes: np.ndarray
    piece_moments: np.ndarray
    vertex_carriers: np.ndarray
    vertex_site_offsets: np.ndarray
    vertex_sites: np.ndarray
    face_remote_sites: np.ndarray
    face_remote_tets: np.ndarray


def _restricted_tetrahedra(
    points: object,
    tetrahedra: object,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = _points(points, "points", 3)
    cells = _native_integer_array(tetrahedra, "tetrahedra", np.dtype(np.int32))
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or np.any(cells < 0)
        or np.any(cells >= coordinates.shape[0])
    ):
        raise ValueError("tetrahedra must contain valid four-vertex point indices.")
    return coordinates, cells


def restricted_centers_3d(
    points: object,
    tetrahedra: object,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return outward circumcenter intervals and per-tetrahedron statuses."""
    coordinates, cells = _restricted_tetrahedra(points, tetrahedra)
    bounds = np.empty((cells.shape[0], 2, 3), dtype=np.float64)
    item_status = np.empty((cells.shape[0],), dtype=np.int32)
    if cells.shape[0] == 0:
        return bounds, item_status
    status = _load_library()["phx_mc_restricted_centers_3d"](
        coordinates.shape[0],
        coordinates.ctypes.data,
        cells.shape[0],
        cells.ctypes.data,
        bounds.ctypes.data,
        item_status.ctypes.data,
    )
    _raise_for_call(status, "restricted_centers_3d")
    return bounds, item_status


class ConstrainedDelaunay2D(NamedTuple):
    """Constrained triangulation and per-vertex source-edge construction witnesses."""

    points: np.ndarray
    triangles: np.ndarray
    cell_segments: np.ndarray
    constraint_sources: np.ndarray
    constraint_parents: np.ndarray
    constraint_ratios: np.ndarray
    status: MeshcoreStatus


def constrained_delaunay_2d(
    points: object,
    segments: object,
    /,
    *,
    holes: object | None = None,
    keep_convex_hull: bool = False,
    min_angle: float = 0.0,
    max_area: float = float("inf"),
) -> ConstrainedDelaunay2D:
    """Constrained Delaunay triangulation with source-edge ancestry.

    ``segments`` are ``(m, 2)`` point indices. ``min_angle`` (degrees,
    ``[0, 60)``) and ``max_area`` are physical mesh criteria. A finite
    numerical obstruction returns ``UNRESOLVED`` with a valid conforming mesh.
    Every constrained Steiner point carries its input source segment, parent
    edge endpoints, and split ratio.
    """

    library = _load_library()
    point_array = _points(points, "points", 2)
    segment_array = _index_array(segments, "segments")
    if segment_array.ndim != 2 or segment_array.shape[1] != 2:
        raise ValueError("segments must have shape (m, 2).")
    if np.any(segment_array < 0) or np.any(segment_array >= point_array.shape[0]):
        raise ValueError("segments reference a missing point.")
    segment_int = np.ascontiguousarray(segment_array, dtype=np.int32)
    hole_array = (
        np.zeros((0, 2), dtype=np.float64)
        if holes is None
        else _points(holes, "holes", 2)
    )
    if not isinstance(keep_convex_hull, bool):
        raise TypeError("keep_convex_hull must be a bool.")
    angle = float(min_angle)
    area = float(max_area)
    if not (0.0 <= angle < 60.0):
        raise ValueError("min_angle must lie in [0, 60) degrees.")
    if not area > 0.0:
        raise ValueError("max_area must be positive (inf disables the bound).")
    handle = ctypes.c_void_p()
    status = library["phx_mc_constrained_delaunay_2d"](
        point_array.shape[0],
        point_array.ctypes.data,
        segment_int.shape[0],
        segment_int.ctypes.data,
        hole_array.shape[0],
        hole_array.ctypes.data,
        1 if keep_convex_hull else 0,
        angle,
        area,
        ctypes.addressof(handle),
    )
    code = MeshcoreStatus(status)
    if code not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "constrained_delaunay_2d")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "constrained_delaunay_2d: missing mesh"
        )
    (
        mesh_points,
        cells,
        _,
        cell_segments,
        constraint_sources,
        constraint_parents,
        constraint_ratios,
    ) = _read_mesh(library, handle)
    return ConstrainedDelaunay2D(
        mesh_points,
        cells,
        cell_segments,
        constraint_sources,
        constraint_parents,
        constraint_ratios,
        code,
    )


def _power_domain_arrays(
    points: object,
    tets: object,
    tet_regions: object,
    tet_face_facets: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    domain = _points(points, "points", 3)
    tetrahedra = _native_integer_array(tets, "tets", np.dtype(np.int32))
    regions = _native_integer_array(tet_regions, "tet_regions", np.dtype(np.int32))
    facets = _native_integer_array(tet_face_facets, "tet_face_facets", np.dtype(np.int32))
    if (
        tetrahedra.ndim != 2
        or tetrahedra.shape[1] != 4
        or regions.shape != (tetrahedra.shape[0],)
        or facets.shape != tetrahedra.shape
        or np.any(tetrahedra < 0)
        or np.any(tetrahedra >= domain.shape[0])
    ):
        raise ValueError(
            "tets, tet_regions, and tet_face_facets must align with domain points."
        )
    return domain, tetrahedra, regions, facets


def _power_graph_arrays(
    site_count: int,
    neighbor_offsets: object,
    neighbors: object,
    split_sites: object,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = _native_integer_array(
        neighbor_offsets, "neighbor_offsets", np.dtype(np.int64)
    )
    adjacent = _native_integer_array(neighbors, "neighbors", np.dtype(np.int32))
    split_values = _index_array(split_sites, "split_sites")
    if (
        offsets.shape != (site_count + 1,)
        or adjacent.ndim != 1
        or offsets[0] != 0
        or offsets[-1] != adjacent.size
        or np.any(offsets[1:] < offsets[:-1])
        or np.any(adjacent < 0)
        or np.any(adjacent >= site_count)
    ):
        raise ValueError("neighbor_offsets and neighbors must define site-indexed CSR.")
    if split_values.shape != (site_count,) or np.any(
        (split_values != 0) & (split_values != 1)
    ):
        raise ValueError("split_sites must contain one zero-or-one flag per site.")
    return offsets, adjacent, np.ascontiguousarray(split_values, dtype=np.int8)


def _copy_restricted_power_cells(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, /
) -> RestrictedPowerCells:
    sizes = np.empty((5,), dtype=np.int64)
    _raise_for_call(
        library["phx_mc_power_cells_sizes"](handle, sizes.ctypes.data),
        "power_cells_sizes",
    )
    if np.any(sizes < 0):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "negative power-cell output size"
        )
    vertices_count, faces_count, entries_count, cells_count, pieces_count = sizes
    witness_count = library["phx_mc_power_cells_site_witness_size"](handle)
    if witness_count < 0:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "negative power-cell witness size"
        )
    result = RestrictedPowerCells(
        np.empty((vertices_count, 3), dtype=np.float64),
        np.empty((faces_count + 1,), dtype=np.int64),
        np.empty((entries_count,), dtype=np.int32),
        np.empty((faces_count, 2), dtype=np.int32),
        np.empty((faces_count,), dtype=np.int32),
        np.empty((cells_count,), dtype=np.int32),
        np.empty((cells_count,), dtype=np.int32),
        np.empty((cells_count,), dtype=np.float64),
        np.empty((cells_count, 3), dtype=np.float64),
        np.empty((cells_count,), dtype=np.float64),
        np.empty((pieces_count,), dtype=np.int32),
        np.empty((pieces_count,), dtype=np.int32),
        np.empty((pieces_count,), dtype=np.int32),
        np.empty((pieces_count,), dtype=np.float64),
        np.empty((pieces_count, 3), dtype=np.float64),
        np.empty((vertices_count, 4), dtype=np.int32),
        np.empty((vertices_count + 1,), dtype=np.int64),
        np.empty((witness_count,), dtype=np.int32),
        np.empty((faces_count,), dtype=np.int32),
        np.empty((faces_count,), dtype=np.int32),
    )
    _raise_for_call(
        library["phx_mc_power_cells_export"](
            handle,
            vertices_count,
            faces_count + 1,
            faces_count,
            entries_count,
            cells_count,
            pieces_count,
            result.vertices.ctypes.data,
            result.face_offsets.ctypes.data,
            result.face_vertices.ctypes.data,
            result.face_cells.ctypes.data,
            result.face_facets.ctypes.data,
            result.cell_sites.ctypes.data,
            result.cell_regions.ctypes.data,
            result.cell_volumes.ctypes.data,
            result.cell_moments.ctypes.data,
            result.cell_second_moments.ctypes.data,
            result.piece_sites.ctypes.data,
            result.piece_tets.ctypes.data,
            result.piece_cells.ctypes.data,
            result.piece_volumes.ctypes.data,
            result.piece_moments.ctypes.data,
        ),
        "power_cells_export",
    )
    _raise_for_call(
        library["phx_mc_power_cells_export_vertex_carriers"](
            handle, vertices_count, result.vertex_carriers.ctypes.data
        ),
        "power_cells_export_vertex_carriers",
    )
    _raise_for_call(
        library["phx_mc_power_cells_export_vertex_sites"](
            handle,
            vertices_count + 1,
            vertices_count,
            witness_count,
            result.vertex_site_offsets.ctypes.data,
            result.vertex_sites.ctypes.data,
        ),
        "power_cells_export_vertex_sites",
    )
    _raise_for_call(
        library["phx_mc_power_cells_export_face_remotes"](
            handle,
            faces_count,
            result.face_remote_sites.ctypes.data,
            result.face_remote_tets.ctypes.data,
        ),
        "power_cells_export_face_remotes",
    )
    return result


def _finish_restricted_power_cells(
    library: MeshcoreLibrary,
    handle: ctypes.c_void_p,
    status: int,
    /,
    *,
    failed_image_coordinate: int = -1,
    failed_component: int = -1,
) -> RestrictedPowerCells:
    code = MeshcoreStatus(status)
    if not handle.value:
        if failed_image_coordinate >= 0 or failed_component >= 0:
            raise RestrictedPowerFailure(
                code,
                PowerCellFailureReason.IMAGE_SOURCE_DOMAIN,
                -1,
                -1,
                code,
                failed_image_coordinate=failed_image_coordinate,
                failed_component=failed_component,
            )
        _raise_for_call(status, "restricted_power_cells")
        raise MeshcoreError(MeshcoreStatus.INTERNAL_ERROR, "missing power-cell result")
    try:
        if code != MeshcoreStatus.OK:
            reason = np.zeros((1,), dtype=np.int64)
            site = np.zeros((1,), dtype=np.int64)
            tet = np.zeros((1,), dtype=np.int64)
            clip_status = np.zeros((1,), dtype=np.int32)
            _raise_for_call(
                library["phx_mc_power_cells_failure"](
                    handle,
                    reason.ctypes.data,
                    site.ctypes.data,
                    tet.ctypes.data,
                    clip_status.ctypes.data,
                ),
                "power_cells_failure",
            )
            failure_reason = PowerCellFailureReason(int(reason[0]))
            if failure_reason is PowerCellFailureReason.NONE:
                _raise_for_call(status, "restricted_power_cells")
            raise RestrictedPowerFailure(
                code,
                failure_reason,
                int(site[0]),
                int(tet[0]),
                MeshcoreStatus(int(clip_status[0])),
                failed_image_coordinate=failed_image_coordinate,
                failed_component=failed_component,
            )
        return _copy_restricted_power_cells(library, handle)
    finally:
        library["phx_mc_power_cells_free"](handle)


def restricted_power_cells(
    sites: object,
    weights: object,
    neighbor_offsets: object,
    neighbors: object,
    split_sites: object,
    points: object,
    tets: object,
    tet_regions: object,
    tet_face_facets: object,
    /,
) -> RestrictedPowerCells:
    """Restrict weighted cells to a conforming tetrahedral domain."""

    site_array = _points(sites, "sites", 3)
    weight_array = _real_array(weights, "weights")
    if (
        site_array.shape[0] == 0
        or weight_array.shape != (site_array.shape[0],)
        or not np.all(np.isfinite(weight_array))
    ):
        raise ValueError("weights must be a finite vector with one value per site.")
    offsets, adjacent, flags = _power_graph_arrays(
        site_array.shape[0], neighbor_offsets, neighbors, split_sites
    )
    domain, tetrahedra, regions, facets = _power_domain_arrays(
        points, tets, tet_regions, tet_face_facets
    )
    library = _load_library()
    handle = ctypes.c_void_p()
    request = _RestrictedPowerCellsRequest(
        site_count=site_array.shape[0],
        sites=site_array.ctypes.data,
        weights=weight_array.ctypes.data,
        neighbor_offsets=offsets.ctypes.data,
        neighbors=adjacent.ctypes.data,
        split_sites=flags.ctypes.data,
        point_count=domain.shape[0],
        points=domain.ctypes.data,
        tet_count=tetrahedra.shape[0],
        tets=tetrahedra.ctypes.data,
        tet_regions=regions.ctypes.data,
        tet_face_facets=facets.ctypes.data,
        result=ctypes.addressof(handle),
    )
    status = library["phx_mc_restricted_power_cells"](ctypes.byref(request))
    return _finish_restricted_power_cells(library, handle, status)


def restricted_power_cells_exact(
    sites: object,
    weights: object,
    image_site_owners: object,
    image_coordinate_offsets: object,
    image_coordinate_components: object,
    neighbor_offsets: object,
    neighbors: object,
    split_sites: object,
    points: object,
    tets: object,
    tet_regions: object,
    tet_face_facets: object,
    /,
    *,
    selected_sites: object | None = None,
) -> RestrictedPowerCells:
    """Restrict exact prepared power images without publishing rounded images."""

    site_array = _points(sites, "sites", 3)
    weight_array = _real_array(weights, "weights")
    owners = _native_integer_array(
        image_site_owners, "image_site_owners", np.dtype(np.int32)
    )
    coordinate_offsets = _native_integer_array(
        image_coordinate_offsets, "image_coordinate_offsets", np.dtype(np.int64)
    )
    components = _real_array(image_coordinate_components, "image_coordinate_components")
    if (
        site_array.shape[0] == 0
        or weight_array.shape != (site_array.shape[0],)
        or not np.all(np.isfinite(weight_array))
        or owners.ndim != 1
        or owners.size == 0
        or np.any(owners < 0)
        or np.any(owners >= site_array.shape[0])
        or components.ndim != 1
        or not np.all(np.isfinite(components))
        or coordinate_offsets.shape != (3 * owners.size + 1,)
        or coordinate_offsets[0] != 0
        or coordinate_offsets[-1] != components.size
        or np.any(coordinate_offsets[1:] < coordinate_offsets[:-1])
    ):
        raise ValueError(
            "exact power image owners and coordinate expansion arrays are misaligned."
        )
    offsets, adjacent, flags = _power_graph_arrays(
        owners.size, neighbor_offsets, neighbors, split_sites
    )
    domain, tetrahedra, regions, facets = _power_domain_arrays(
        points, tets, tet_regions, tet_face_facets
    )
    selection = None
    if selected_sites is not None:
        selection = _native_integer_array(
            selected_sites, "selected_sites", np.dtype(np.int32)
        )
        if (
            selection.ndim != 1
            or np.any(selection < 0)
            or np.any(selection >= owners.size)
            or np.unique(selection).size != selection.size
        ):
            raise ValueError("selected_sites must contain distinct valid image IDs.")
        selection = np.ascontiguousarray(np.sort(selection))
    failed_coordinate = np.full((1,), -1, dtype=np.int64)
    failed_component = np.full((1,), -1, dtype=np.int64)
    library = _load_library()
    handle = ctypes.c_void_p()
    request = _RestrictedPowerCellsExactRequest(
        original_site_count=site_array.shape[0],
        original_sites=site_array.ctypes.data,
        original_weights=weight_array.ctypes.data,
        image_count=owners.size,
        image_site_owners=owners.ctypes.data,
        image_coordinate_offsets=coordinate_offsets.ctypes.data,
        component_count=components.size,
        image_coordinate_components=components.ctypes.data,
        neighbor_offsets=offsets.ctypes.data,
        neighbors=adjacent.ctypes.data,
        split_sites=flags.ctypes.data,
        point_count=domain.shape[0],
        points=domain.ctypes.data,
        tet_count=tetrahedra.shape[0],
        tets=tetrahedra.ctypes.data,
        tet_regions=regions.ctypes.data,
        tet_face_facets=facets.ctypes.data,
        result=ctypes.addressof(handle),
        failed_image_coordinate=failed_coordinate.ctypes.data,
        failed_component=failed_component.ctypes.data,
        selected_site_count=-1 if selection is None else selection.size,
        selected_sites=None if selection is None else selection.ctypes.data,
    )
    status = library["phx_mc_restricted_power_cells_exact"](ctypes.byref(request))
    return _finish_restricted_power_cells(
        library,
        handle,
        status,
        failed_image_coordinate=int(failed_coordinate[0]),
        failed_component=int(failed_component[0]),
    )


register_signatures(
    {
        "phx_mc_implicit_restricted_delaunay": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _I64,
                _P,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
            ),
        ),
        "phx_mc_restricted_volume_sizes": (_I32, (_P, _P, _P)),
        "phx_mc_restricted_volume_copy": (_I32, (_P, _P, _P, _P)),
        "phx_mc_restricted_volume_free": (None, (_P,)),
        "phx_mc_overset_assemble": (
            _I32,
            (ctypes.POINTER(_OversetParts), ctypes.POINTER(_OversetResult)),
        ),
        "phx_mc_prism_layers": (
            _I32,
            (ctypes.POINTER(_PrismLayersRequest), ctypes.POINTER(_PrismLayersResult)),
        ),
        "phx_mc_conforming_voronoi": (_I32, (ctypes.POINTER(_ConformingVoronoiRequest),)),
        "phx_mc_conforming_voronoi_sizes": (_I32, (_P, _P)),
        "phx_mc_conforming_voronoi_export": (
            _I32,
            (_P, ctypes.POINTER(_ConformingVoronoiArrays)),
        ),
        "phx_mc_conforming_voronoi_free": (None, (_P,)),
        "phx_mc_hex_dominant_build": (_I32, (ctypes.POINTER(_HexDominantRequest), _I32)),
        "phx_mc_hex_dominant_sizes": (_I32, (_P, _P)),
        "phx_mc_hex_dominant_export": (_I32, (_P, ctypes.POINTER(_HexDominantArrays))),
        "phx_mc_hex_dominant_certify": (_I32, (_P, _P)),
        "phx_mc_hex_dominant_free": (None, (_P,)),
        "phx_mc_restricted_power_cells": (
            _I32,
            (ctypes.POINTER(_RestrictedPowerCellsRequest),),
        ),
        "phx_mc_restricted_power_cells_exact": (
            _I32,
            (ctypes.POINTER(_RestrictedPowerCellsExactRequest),),
        ),
        "phx_mc_power_cells_sizes": (_I32, (_P, _P)),
        "phx_mc_power_cells_export": (
            _I32,
            (_P, _I64, _I64, _I64, _I64, _I64, _I64, *(_P,) * 15),
        ),
        "phx_mc_power_cells_site_witness_size": (_I64, (_P,)),
        "phx_mc_power_cells_export_vertex_sites": (
            _I32,
            (_P, _I64, _I64, _I64, _P, _P),
        ),
        "phx_mc_power_cells_export_vertex_carriers": (_I32, (_P, _I64, _P)),
        "phx_mc_power_cells_export_face_remotes": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_power_cells_failure": (_I32, (_P, _P, _P, _P, _P)),
        "phx_mc_power_cells_free": (None, (_P,)),
        "phx_mc_restricted_centers_3d": (_I32, (_I64, _P, _I64, _P, _P, _P)),
        "phx_mc_delaunay_2d": (_I32, (_I64, _P, _P)),
        "phx_mc_delaunay_2d_into": (_I32, (_I64, _P, _I64, _P, _P, _P)),
        "phx_mc_regular_2d": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_delaunay_3d": (_I32, (_I64, _P, _P, _I32)),
        "phx_mc_regular_3d": (_I32, (_I64, _P, _P, _P, _I32)),
        "phx_mc_regular_3d_bounded": (_I32, (_I64, _P, _P, _P, _I64)),
        "phx_mc_constrained_delaunay_2d": (
            _I32,
            (_I64, _P, _I64, _P, _I64, _P, _I32, _F64, _F64, _P),
        ),
        "phx_mc_mesh_dimension": (_I32, (_P,)),
        "phx_mc_mesh_point_count": (_I64, (_P,)),
        "phx_mc_mesh_cell_count": (_I64, (_P,)),
        "phx_mc_mesh_input_point_count": (_I64, (_P,)),
        "phx_mc_mesh_copy_points": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_cells": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_vertex_map": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_cell_segments": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_constraint_sources": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_constraint_parents": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_copy_constraint_ratios": (_I32, (_P, _I64, _P)),
        "phx_mc_mesh_shape": (_I32, (_P, _P)),
        "phx_mc_mesh_copy_all": (
            _I32,
            (_P, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_mesh_free": (None, (_P,)),
    }
)
