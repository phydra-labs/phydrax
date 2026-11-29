#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Mixed element templates, duals, mesh entities, welding, and polyhedral contacts."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from enum import IntEnum
from typing import NamedTuple

import numpy as np

from ._predicates import _tetrahedral_mesh
from ._runtime import (
    _F64,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _nonnegative_capacity,
    _P,
    _raise_for_call,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
    register_signatures,
)


class MixedElementKind(IntEnum):
    TETRAHEDRON = 0
    HEXAHEDRON = 1
    PRISM = 2
    PYRAMID = 3
    QUADRILATERAL = 4


class MixedTemplateCounts(NamedTuple):
    template_count: int
    child_count: int
    corner_count: int


class _TetrahedraVerdict(ctypes.Structure):
    _fields_ = (
        ("status", _I32),
        ("boundary_faces", _I64),
        ("boundary_shells", _I64),
        ("outside_domain_points", _I64),
        ("first_outside_domain_point", _I64),
        ("nonpositive_cells", _I64),
        ("first_nonpositive_cell", _I64),
        ("nonmanifold_faces", _I64),
        ("first_nonmanifold_cell", _I64),
        ("nonmanifold_boundary_edges", _I64),
        ("first_nonmanifold_boundary_cell", _I64),
        ("boundary_contacts", _I64),
        ("first_contact_cell", _I64),
        ("second_contact_cell", _I64),
        ("misnested_shells", _I64),
        ("first_misnested_shell_cell", _I64),
        ("unresolved_shells", _I64),
        ("first_unresolved_shell_cell", _I64),
    )


class _VolumeVerdict(ctypes.Structure):
    _fields_ = (
        ("certified", _I32),
        ("outside_domain_points", _I64),
        ("first_outside_domain_point", _I64),
        ("nonpositive_cells", _I64),
        ("first_nonpositive_cell", _I64),
        ("nonmanifold_faces", _I64),
        ("first_nonmanifold_cell", _I64),
        ("boundary_faces", _I64),
        ("unmatched_boundary_faces", _I64),
        ("first_unmatched_cell", _I64),
        ("unmatched_surface_triangles", _I64),
        ("first_unmatched_surface_triangle", _I64),
        ("region_mismatches", _I64),
        ("first_region_mismatch_cell", _I64),
    )


def _mixed_template_counts(
    library: MeshcoreLibrary, kind: int, axial: int, index: int, /
) -> MixedTemplateCounts:
    counts = np.empty((3,), dtype=np.int32)
    _raise_for_call(
        library["phx_mc_mixed_template_counts"](kind, axial, index, counts.ctypes.data),
        "mixed_template_counts",
    )
    if np.any(counts <= 0):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "mixed_template_counts: invalid successful result",
        )
    return MixedTemplateCounts(*(int(value) for value in counts))


def mixed_template_counts(
    kind: int | MixedElementKind, axial: int | bool, index: int, /
) -> MixedTemplateCounts:
    """Return the template-family, child, and corner counts for one topology."""

    kind_value = _int32_argument(kind, "kind")
    axial_value = (
        int(axial) if isinstance(axial, bool) else _int32_argument(axial, "axial")
    )
    index_value = _int32_argument(index, "index")
    return _mixed_template_counts(_load_library(), kind_value, axial_value, index_value)


def mixed_template(
    kind: int | MixedElementKind, axial: int | bool, index: int, /
) -> np.ndarray:
    """Return an orientation-preserving reference-cell partition."""

    kind_value = _int32_argument(kind, "kind")
    axial_value = (
        int(axial) if isinstance(axial, bool) else _int32_argument(axial, "axial")
    )
    index_value = _int32_argument(index, "index")
    library = _load_library()
    counts = _mixed_template_counts(library, kind_value, axial_value, index_value)
    references = np.empty((counts.child_count, counts.corner_count, 3), dtype=np.float64)
    _raise_for_call(
        library["phx_mc_mixed_template"](
            kind_value, axial_value, index_value, references.size, references.ctypes.data
        ),
        "mixed_template",
    )
    return references


def tetrahedron_dual_hexes(nodes: object, vertex_count: int, /) -> np.ndarray:
    """Return the four barycentric dual hexahedra of each tetrahedron.

    ``nodes`` has shape ``(tetrahedra, 15)`` and contains each positive
    tetrahedron's four vertices, six shared edge-centroid IDs, four shared
    face-centroid IDs, and cell-centroid ID. IDs index the complete coordinate
    bank, whose row count is ``vertex_count``.
    """

    node_array = _native_integer_array(nodes, "nodes", np.dtype(np.int64))
    if node_array.ndim != 2 or node_array.shape[1] != 15:
        raise ValueError("nodes must have shape (tetrahedra, 15).")
    count = node_array.shape[0]
    if count > np.iinfo(np.int64).max // 4:
        raise OverflowError("tetrahedron_dual_hexes output row count overflows int64.")
    vertex_extent = _nonnegative_capacity(
        vertex_count, "vertex_count", int(np.iinfo(np.int64).max)
    )
    if node_array.size and (
        np.any(node_array < 0) or np.any(node_array >= vertex_extent)
    ):
        raise ValueError("nodes contain a vertex ID outside vertex_count.")
    hexes = np.empty((4 * count, 8), dtype=np.int64)
    library = _load_library()
    _raise_for_call(
        library["phx_mc_tetrahedron_dual_hexes"](
            count,
            vertex_extent,
            node_array.ctypes.data,
            4 * count,
            hexes.ctypes.data,
        ),
        "tetrahedron_dual_hexes",
    )
    return hexes


def triangle_dual_quads(nodes: object, vertex_count: int, /) -> np.ndarray:
    """Return the three barycentric dual quadrilaterals of each triangle.

    ``nodes`` has shape ``(triangles, 7)`` and contains the triangle vertices,
    shared edge-centroid IDs in (01, 12, 20) order, and its center ID. All IDs
    index the complete coordinate bank, whose row count is ``vertex_count``.
    """

    node_array = _native_integer_array(nodes, "nodes", np.dtype(np.int64))
    if node_array.ndim != 2 or node_array.shape[1] != 7:
        raise ValueError("nodes must have shape (triangles, 7).")
    count = node_array.shape[0]
    max_triangles = np.iinfo(np.intp).max // (12 * np.dtype(np.int64).itemsize)
    if count > max_triangles:
        raise OverflowError(
            "triangle_dual_quads output extent exceeds addressable storage."
        )
    vertex_extent = _nonnegative_capacity(
        vertex_count, "vertex_count", int(np.iinfo(np.int64).max)
    )
    if node_array.size and (
        np.any(node_array < 0) or np.any(node_array >= vertex_extent)
    ):
        raise ValueError("nodes contain a vertex ID outside vertex_count.")
    quads = np.empty((3 * count, 4), dtype=np.int64)
    library = _load_library()
    _raise_for_call(
        library["phx_mc_triangle_dual_quads"](
            count,
            vertex_extent,
            node_array.ctypes.data,
            3 * count,
            quads.ctypes.data,
        ),
        "triangle_dual_quads",
    )
    return quads


class VerdictStatus(IntEnum):
    """Outcome of an exact native certificate."""

    CERTIFIED = 0
    VIOLATED = 1
    UNRESOLVED = 2


class TetrahedraVerdict(NamedTuple):
    """Exact global-embedding certificate of affine tetrahedra.

    Violations: ``nonpositive_cells``, ``nonmanifold_faces`` (a face in more
    than two cells, or two with equal induced orientation), ``boundary_contacts``
    (pairs of boundary triangles meeting beyond a shared vertex or edge; the
    cells owning the smallest pair) and ``misnested_shells`` (a boundary shell
    with winding number other than 0 in front of it). Outside the theorem
    (unresolved): ``outside_domain_points``, ``nonmanifold_boundary_edges``
    (edge uses) and ``unresolved_shells``. Each ``first_*`` names the smallest
    offending row, or -1.
    """

    status: VerdictStatus
    boundary_faces: int
    boundary_shells: int
    outside_domain_points: int
    first_outside_domain_point: int
    nonpositive_cells: int
    first_nonpositive_cell: int
    nonmanifold_faces: int
    first_nonmanifold_cell: int
    nonmanifold_boundary_edges: int
    first_nonmanifold_boundary_cell: int
    boundary_contacts: int
    first_contact_cell: int
    second_contact_cell: int
    misnested_shells: int
    first_misnested_shell_cell: int
    unresolved_shells: int
    first_unresolved_shell_cell: int


def verify_tetrahedra(points: object, cells: object, /) -> TetrahedraVerdict:
    """Certify that positive ``(m, 4)`` cells tile the solid their boundary bounds.

    Exact on the stored binary64 coordinates (theorem in the native
    ``verify_volume.cpp``): positive cells, faces paired with opposite
    orientations, an embedded edge-manifold boundary whose shells have winding
    number 0 in front and 1 behind.
    """
    point_array, cell_array = _tetrahedral_mesh(points, cells)
    verdict = _TetrahedraVerdict()
    status = _load_library()["phx_mc_verify_tetrahedra"](
        point_array.shape[0],
        point_array.ctypes.data,
        cell_array.shape[0],
        cell_array.ctypes.data,
        ctypes.addressof(verdict),
    )
    _raise_for_call(status, "verify_tetrahedra")
    return TetrahedraVerdict(
        status=VerdictStatus(verdict.status),
        boundary_faces=verdict.boundary_faces,
        boundary_shells=verdict.boundary_shells,
        outside_domain_points=verdict.outside_domain_points,
        first_outside_domain_point=verdict.first_outside_domain_point,
        nonpositive_cells=verdict.nonpositive_cells,
        first_nonpositive_cell=verdict.first_nonpositive_cell,
        nonmanifold_faces=verdict.nonmanifold_faces,
        first_nonmanifold_cell=verdict.first_nonmanifold_cell,
        nonmanifold_boundary_edges=verdict.nonmanifold_boundary_edges,
        first_nonmanifold_boundary_cell=verdict.first_nonmanifold_boundary_cell,
        boundary_contacts=verdict.boundary_contacts,
        first_contact_cell=verdict.first_contact_cell,
        second_contact_cell=verdict.second_contact_cell,
        misnested_shells=verdict.misnested_shells,
        first_misnested_shell_cell=verdict.first_misnested_shell_cell,
        unresolved_shells=verdict.unresolved_shells,
        first_unresolved_shell_cell=verdict.first_unresolved_shell_cell,
    )


class VolumeVerdict(NamedTuple):
    """Exact region coverage of a declared oriented surface by labeled tetrahedra.

    ``certified`` holds when every failure count is zero; each ``first_*``
    names the smallest offending cell, point or surface triangle, or is -1.
    """

    certified: bool
    outside_domain_points: int
    first_outside_domain_point: int
    nonpositive_cells: int
    first_nonpositive_cell: int
    nonmanifold_faces: int
    first_nonmanifold_cell: int
    boundary_faces: int
    unmatched_boundary_faces: int
    first_unmatched_cell: int
    unmatched_surface_triangles: int
    first_unmatched_surface_triangle: int
    region_mismatches: int
    first_region_mismatch_cell: int


def verify_volume(
    points: object,
    cells: object,
    surface: object,
    /,
    *,
    cell_regions: object | None = None,
    surface_regions: object | None = None,
) -> VolumeVerdict:
    """Certify labeled ``(m, 4)`` cells against declared ``(f, 3)`` surface triangles.

    Exact on the stored binary64 coordinates: every cell positively oriented,
    every face shared by at most two cells with opposite orientations, every
    boundary face and every face between regions a declared triangle with the
    cells' regions on its sides, and every declared triangle a mesh face. A
    triangle's normal points from ``surface_regions[:, 0]`` into
    ``surface_regions[:, 1]`` (-1: exterior). Without labels every cell is
    region 0 and every triangle its outward boundary ``(0, -1)``. With the
    mesh globally embedded (``verify_tetrahedra``), each region's cells tile
    exactly the solid its declared boundary bounds.
    """
    point_array, cell_array = _tetrahedral_mesh(points, cells)
    surface_array = _native_integer_array(surface, "surface", np.dtype(np.int32))
    if surface_array.ndim != 2 or surface_array.shape[1] != 3:
        raise ValueError("surface must have shape (f, 3).")
    regions = (
        None
        if cell_regions is None
        else _native_integer_array(cell_regions, "cell_regions", np.dtype(np.int32))
    )
    if regions is not None and regions.shape != (cell_array.shape[0],):
        raise ValueError("cell_regions must have shape (m,).")
    sides = (
        None
        if surface_regions is None
        else _native_integer_array(surface_regions, "surface_regions", np.dtype(np.int32))
    )
    if sides is not None and sides.shape != (surface_array.shape[0], 2):
        raise ValueError("surface_regions must have shape (f, 2).")
    verdict = _VolumeVerdict()
    status = _load_library()["phx_mc_verify_volume"](
        point_array.shape[0],
        point_array.ctypes.data,
        cell_array.shape[0],
        cell_array.ctypes.data,
        None if regions is None else regions.ctypes.data,
        surface_array.shape[0],
        surface_array.ctypes.data,
        None if sides is None else sides.ctypes.data,
        ctypes.addressof(verdict),
    )
    _raise_for_call(status, "verify_volume")
    return VolumeVerdict(
        certified=verdict.certified == 1,
        outside_domain_points=verdict.outside_domain_points,
        first_outside_domain_point=verdict.first_outside_domain_point,
        nonpositive_cells=verdict.nonpositive_cells,
        first_nonpositive_cell=verdict.first_nonpositive_cell,
        nonmanifold_faces=verdict.nonmanifold_faces,
        first_nonmanifold_cell=verdict.first_nonmanifold_cell,
        boundary_faces=verdict.boundary_faces,
        unmatched_boundary_faces=verdict.unmatched_boundary_faces,
        first_unmatched_cell=verdict.first_unmatched_cell,
        unmatched_surface_triangles=verdict.unmatched_surface_triangles,
        first_unmatched_surface_triangle=verdict.first_unmatched_surface_triangle,
        region_mismatches=verdict.region_mismatches,
        first_region_mismatch_cell=verdict.first_region_mismatch_cell,
    )


class TetMeshEntities(NamedTuple):
    """Sorted unique edges and faces of a tetrahedral mesh with their routes.

    ``edges`` ``(e, 2)`` and ``faces`` ``(f, 3)`` are the distinct increasing
    vertex rows in lexicographic order; ``cell_edges`` ``(m, 6)`` and
    ``cell_faces`` ``(m, 4)`` route each cell's local edges and faces in
    combination order; ``face_edges`` ``(f, 3)`` routes each face's edges
    opposite its vertices in turn. ``incidence_orders`` sort each degree's
    flat face routes (simplex-major; a cell's faces opposite its stably sorted
    vertices) stably by face row. All int32.
    """

    edges: np.ndarray
    faces: np.ndarray
    cell_edges: np.ndarray
    cell_faces: np.ndarray
    face_edges: np.ndarray
    incidence_orders: tuple[np.ndarray, np.ndarray, np.ndarray]


def tet_mesh_entities(cells: object, vertex_count: int, /) -> TetMeshEntities:
    """Sorted unique edges and faces of ``(m, 4)`` tetrahedra and their routes."""
    cell_array = _native_integer_array(cells, "cells", np.dtype(np.int32))
    if cell_array.ndim != 2 or cell_array.shape[1] != 4:
        raise ValueError("cells must have shape (m, 4).")
    count = cell_array.shape[0]
    edges = np.empty((6 * count, 2), dtype=np.int32)
    faces = np.empty((4 * count, 3), dtype=np.int32)
    face_edges = np.empty((4 * count, 3), dtype=np.int32)
    cell_edges = np.empty((count, 6), dtype=np.int32)
    cell_faces = np.empty((count, 4), dtype=np.int32)
    vertex_edge_order = np.empty((12 * count,), dtype=np.int32)
    edge_face_order = np.empty((12 * count,), dtype=np.int32)
    face_cell_order = np.empty((4 * count,), dtype=np.int32)
    edge_count = ctypes.c_int64()
    face_count = ctypes.c_int64()
    status = _load_library()["phx_mc_tet_mesh_entities"](
        int(vertex_count),
        count,
        cell_array.ctypes.data,
        edges.ctypes.data,
        ctypes.byref(edge_count),
        faces.ctypes.data,
        ctypes.byref(face_count),
        cell_edges.ctypes.data,
        cell_faces.ctypes.data,
        face_edges.ctypes.data,
        vertex_edge_order.ctypes.data,
        edge_face_order.ctypes.data,
        face_cell_order.ctypes.data,
    )
    _raise_for_call(status, "tet_mesh_entities")
    edge_total = edge_count.value
    face_total = face_count.value
    return TetMeshEntities(
        edges[:edge_total].copy(),
        faces[:face_total].copy(),
        cell_edges,
        cell_faces,
        face_edges[:face_total].copy(),
        (
            vertex_edge_order[: 2 * edge_total].copy(),
            edge_face_order[: 3 * face_total].copy(),
            face_cell_order,
        ),
    )


class PolyhedralMeshEntities(NamedTuple):
    """Oriented entities of standard polyhedral cells, first-appearance numbered.

    ``loop_faces`` and ``loop_signs`` route every cell-major face loop to its
    face and orientation; ``face_owner_loops`` and ``face_neighbor_loops``
    (``-1`` when unshared) are each face's first and second loop;
    ``face_vertex_offsets`` / ``face_vertex_values`` hold the canonical face
    loops; ``edges`` ``(e, 2)`` are increasing vertex pairs routed by
    ``face_edge_values`` per face side, ``edge_first_sides`` their first
    side; ``face_order`` and ``edge_order`` sort the faces and edges by
    increasing vertex rows. All int32.
    """

    loop_faces: np.ndarray
    loop_signs: np.ndarray
    face_owner_loops: np.ndarray
    face_neighbor_loops: np.ndarray
    face_vertex_offsets: np.ndarray
    face_vertex_values: np.ndarray
    edges: np.ndarray
    edge_first_sides: np.ndarray
    face_edge_values: np.ndarray
    face_order: np.ndarray
    edge_order: np.ndarray


# Face loops and summed loop sizes of tetrahedra, pyramids, prisms, hexahedra.
_POLYHEDRAL_KIND_LOOPS = np.asarray((4, 5, 5, 6), dtype=np.int64)


_POLYHEDRAL_KIND_SIDES = np.asarray((12, 16, 18, 24), dtype=np.int64)


def polyhedral_mesh_entities(
    cell_kinds: object, cells: object, vertex_count: int, /
) -> PolyhedralMeshEntities | None:
    """Entities of standard cells (kinds 0..3: tetrahedron, pyramid, prism,
    hexahedron; ``cells`` their packed vertex rows), or ``None`` for a cell
    set the generic construction rejects."""
    kinds = _native_integer_array(cell_kinds, "cell_kinds", np.dtype(np.int32))
    values = _native_integer_array(cells, "cells", np.dtype(np.int32))
    if kinds.ndim != 1 or values.ndim != 1:
        raise ValueError("cell_kinds and cells must be rank one.")
    if np.any((kinds < 0) | (kinds > 3)):
        raise ValueError("cell_kinds must lie in 0..3.")
    if values.size != int(np.sum(np.asarray((4, 5, 6, 8))[kinds])):
        raise ValueError("cells must pack one vertex row per cell kind.")
    count = kinds.size
    loops = int(np.sum(_POLYHEDRAL_KIND_LOOPS[kinds]))
    sides = int(np.sum(_POLYHEDRAL_KIND_SIDES[kinds]))
    loop_faces = np.empty((loops,), dtype=np.int32)
    loop_signs = np.empty((loops,), dtype=np.int32)
    owners = np.empty((loops,), dtype=np.int32)
    neighbors = np.empty((loops,), dtype=np.int32)
    face_offsets = np.empty((loops + 1,), dtype=np.int32)
    face_values = np.empty((sides,), dtype=np.int32)
    edges = np.empty((sides, 2), dtype=np.int32)
    edge_first_sides = np.empty((sides,), dtype=np.int32)
    face_edges = np.empty((sides,), dtype=np.int32)
    face_order = np.empty((loops,), dtype=np.int32)
    edge_order = np.empty((sides,), dtype=np.int32)
    face_count = ctypes.c_int64()
    edge_count = ctypes.c_int64()
    status = _load_library()["phx_mc_polyhedral_mesh_entities"](
        int(vertex_count),
        count,
        kinds.ctypes.data,
        values.ctypes.data,
        loop_faces.ctypes.data,
        loop_signs.ctypes.data,
        ctypes.byref(face_count),
        owners.ctypes.data,
        neighbors.ctypes.data,
        face_offsets.ctypes.data,
        face_values.ctypes.data,
        ctypes.byref(edge_count),
        edges.ctypes.data,
        edge_first_sides.ctypes.data,
        face_edges.ctypes.data,
        face_order.ctypes.data,
        edge_order.ctypes.data,
    )
    if status == MeshcoreStatus.INVALID_INPUT:
        return None
    _raise_for_call(status, "polyhedral_mesh_entities")
    faces = face_count.value
    edge_total = edge_count.value
    entries = int(face_offsets[faces])
    return PolyhedralMeshEntities(
        loop_faces,
        loop_signs,
        owners[:faces].copy(),
        neighbors[:faces].copy(),
        face_offsets[: faces + 1].copy(),
        face_values[:entries].copy(),
        edges[:edge_total].copy(),
        edge_first_sides[:edge_total].copy(),
        face_edges[:entries].copy(),
        face_order[:faces].copy(),
        edge_order[:edge_total].copy(),
    )


class PackedPolyhedralMeshEntities(NamedTuple):
    """Oriented entities of arbitrary packed polyhedral cells, first-appearance numbered."""

    loop_faces: np.ndarray
    loop_signs: np.ndarray
    face_owner_loops: np.ndarray
    face_neighbor_loops: np.ndarray
    face_vertex_offsets: np.ndarray
    face_vertex_values: np.ndarray
    cell_vertex_offsets: np.ndarray
    cell_vertex_values: np.ndarray
    edges: np.ndarray
    edge_first_sides: np.ndarray
    face_edge_values: np.ndarray
    face_order: np.ndarray
    edge_order: np.ndarray


def packed_cell_vertex_counts(
    cell_face_counts: object,
    loop_lengths: object,
    loop_values: object,
    vertex_count: int,
    /,
) -> np.ndarray | None:
    """Distinct vertex count per cell for packed polyhedral face loops, or ``None``."""
    counts = _native_integer_array(
        cell_face_counts, "cell_face_counts", np.dtype(np.int64)
    )
    lengths = _native_integer_array(loop_lengths, "loop_lengths", np.dtype(np.int64))
    values = _native_integer_array(loop_values, "loop_values", np.dtype(np.int32))
    if counts.ndim != 1 or lengths.ndim != 1 or values.ndim != 1:
        raise ValueError("Packed polyhedral loop arrays must be rank one.")
    output = np.empty((counts.size,), dtype=np.int64)
    status = _load_library()["phx_mc_packed_cell_vertex_counts"](
        int(vertex_count),
        counts.size,
        counts.ctypes.data,
        lengths.size,
        lengths.ctypes.data,
        values.size,
        values.ctypes.data,
        output.ctypes.data,
    )
    if status == MeshcoreStatus.INVALID_INPUT:
        return None
    _raise_for_call(status, "packed_cell_vertex_counts")
    return output


def packed_polyhedral_mesh_entities(
    cell_face_counts: object,
    loop_lengths: object,
    loop_values: object,
    vertex_count: int,
    /,
) -> PackedPolyhedralMeshEntities | None:
    """Oriented entities of arbitrary packed polyhedral cells, or ``None`` if invalid."""
    counts = _native_integer_array(
        cell_face_counts, "cell_face_counts", np.dtype(np.int64)
    )
    lengths = _native_integer_array(loop_lengths, "loop_lengths", np.dtype(np.int64))
    values = _native_integer_array(loop_values, "loop_values", np.dtype(np.int32))
    if counts.ndim != 1 or lengths.ndim != 1 or values.ndim != 1:
        raise ValueError("Packed polyhedral loop arrays must be rank one.")
    cell_count = counts.size
    loop_count = lengths.size
    entry_count = values.size
    if cell_count == 0 or loop_count == 0 or entry_count == 0 or vertex_count <= 0:
        return None
    loop_faces = np.empty((loop_count,), dtype=np.int32)
    loop_signs = np.empty((loop_count,), dtype=np.int32)
    owners = np.empty((loop_count,), dtype=np.int32)
    neighbors = np.empty((loop_count,), dtype=np.int32)
    face_offsets = np.empty((loop_count + 1,), dtype=np.int32)
    face_values = np.empty((entry_count,), dtype=np.int32)
    cell_vertex_offsets = np.empty((cell_count + 1,), dtype=np.int32)
    cell_vertex_values = np.empty((entry_count,), dtype=np.int32)
    edges = np.empty((entry_count, 2), dtype=np.int32)
    edge_first_sides = np.empty((entry_count,), dtype=np.int32)
    face_edges = np.empty((entry_count,), dtype=np.int32)
    face_order = np.empty((loop_count,), dtype=np.int32)
    edge_order = np.empty((entry_count,), dtype=np.int32)
    face_count = ctypes.c_int64()
    edge_count = ctypes.c_int64()
    status = _load_library()["phx_mc_packed_polyhedral_mesh_entities"](
        int(vertex_count),
        cell_count,
        counts.ctypes.data,
        loop_count,
        lengths.ctypes.data,
        entry_count,
        values.ctypes.data,
        loop_faces.ctypes.data,
        loop_signs.ctypes.data,
        ctypes.byref(face_count),
        owners.ctypes.data,
        neighbors.ctypes.data,
        face_offsets.ctypes.data,
        face_values.ctypes.data,
        cell_vertex_offsets.ctypes.data,
        cell_vertex_values.ctypes.data,
        ctypes.byref(edge_count),
        edges.ctypes.data,
        edge_first_sides.ctypes.data,
        face_edges.ctypes.data,
        face_order.ctypes.data,
        edge_order.ctypes.data,
    )
    if status == MeshcoreStatus.INVALID_INPUT:
        return None
    _raise_for_call(status, "packed_polyhedral_mesh_entities")
    faces = face_count.value
    edge_total = edge_count.value
    face_entries = int(face_offsets[faces])
    cell_entries = int(cell_vertex_offsets[cell_count])
    return PackedPolyhedralMeshEntities(
        loop_faces,
        loop_signs,
        owners[:faces].copy(),
        neighbors[:faces].copy(),
        face_offsets[: faces + 1].copy(),
        face_values[:face_entries].copy(),
        cell_vertex_offsets,
        cell_vertex_values[:cell_entries].copy(),
        edges[:edge_total].copy(),
        edge_first_sides[:edge_total].copy(),
        face_edges[:face_entries].copy(),
        face_order[:faces].copy(),
        edge_order[:edge_total].copy(),
    )


def incidence_order(
    lower: object, upper: object, signs: object, lower_count: int, upper_count: int, /
) -> np.ndarray:
    """Stable order of routes sorting their ``(lower, upper, sign)`` rows.

    ``lower`` and ``upper`` are dense entity ranks below ``lower_count`` and
    ``upper_count``; ``signs`` are ±1. Linear time.
    """
    lower_array = _native_integer_array(lower, "lower", np.dtype(np.int32))
    upper_array = _native_integer_array(upper, "upper", np.dtype(np.int32))
    sign_array = _native_integer_array(signs, "signs", np.dtype(np.int8))
    count = lower_array.size
    if (
        lower_array.ndim != 1
        or upper_array.shape != lower_array.shape
        or sign_array.shape != lower_array.shape
    ):
        raise ValueError("lower, upper and signs must be equal rank-one arrays.")
    order = np.empty((count,), dtype=np.int32)
    status = _load_library()["phx_mc_incidence_order"](
        int(lower_count),
        int(upper_count),
        count,
        lower_array.ctypes.data,
        upper_array.ctypes.data,
        sign_array.ctypes.data,
        order.ctypes.data,
    )
    _raise_for_call(status, "incidence_order")
    return order


def welded_topology(
    dimension: int,
    key_count: int,
    cells: np.ndarray,
    audited_cells: int,
    facets: np.ndarray,
    facet_cells: np.ndarray,
    facet_signs: np.ndarray,
    audited_facets: int,
    audited_facet_width: int,
    edges: np.ndarray,
    edge_cells: np.ndarray,
    scope: np.ndarray | None,
    /,
    *,
    embedded: bool,
    check_manifold: bool,
    check_watertight: bool,
    parallelism: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Combinatorial welded-topology counts of one star complex.

    The first ``audited_cells`` cells and ``audited_facets`` facets are the
    audited mesh. Returns ``counts`` (collapsed cells, duplicate cells,
    nonmanifold facets, inconsistent facets, open boundary, nonmanifold
    vertices, nonmanifold edges) and the audited boundary-occurrence mask, as
    ``phx_mc_welded_topology`` documents.
    """
    cell_array = np.ascontiguousarray(cells, dtype=np.int64)
    facet_array = np.ascontiguousarray(facets, dtype=np.int64)
    facet_cell_array = np.ascontiguousarray(facet_cells, dtype=np.int64)
    sign_array = np.ascontiguousarray(facet_signs, dtype=np.int8)
    edge_array = np.ascontiguousarray(edges, dtype=np.int64)
    edge_cell_array = np.ascontiguousarray(edge_cells, dtype=np.int64)
    scope_array = (
        None if scope is None else np.ascontiguousarray(scope, dtype=np.int64).reshape(-1)
    )
    if (
        cell_array.ndim != 2
        or facet_array.ndim != 2
        or facet_cell_array.shape != (facet_array.shape[0],)
        or sign_array.shape != (facet_array.shape[0],)
        or edge_array.ndim != 2
        or edge_array.shape[1] != 2
        or edge_cell_array.shape != (edge_array.shape[0],)
    ):
        raise ValueError("Welded topology requires padded cell, facet and edge rows.")
    counts = np.zeros((7,), dtype=np.int64)
    boundary = np.zeros((audited_facets,), dtype=np.int8)
    status = _load_library()["phx_mc_welded_topology"](
        dimension,
        int(embedded),
        int(check_manifold),
        int(check_watertight),
        key_count,
        cell_array.shape[0],
        audited_cells,
        cell_array.shape[1],
        cell_array.ctypes.data,
        facet_array.shape[0],
        audited_facets,
        facet_array.shape[1],
        audited_facet_width,
        facet_array.ctypes.data,
        facet_cell_array.ctypes.data,
        sign_array.ctypes.data,
        edge_array.shape[0],
        edge_array.ctypes.data,
        edge_cell_array.ctypes.data,
        -1 if scope_array is None else scope_array.size,
        None if scope_array is None else scope_array.ctypes.data,
        counts.ctypes.data,
        boundary.ctypes.data,
        parallelism,
    )
    _raise_for_call(
        status,
        "welded_topology",
        contracts={
            MeshcoreStatus.INVALID_INPUT: (
                "Welded star links reference unknown incidences."
            )
        },
    )
    return counts, boundary.astype(np.bool_)


def _integer_word_bank(
    values: Sequence[int], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Little-endian 32-bit magnitude words, offsets and signs of integers."""
    counts = np.asarray(
        [(abs(value).bit_length() + 31) // 32 for value in values], dtype=np.int64
    )
    offsets = np.zeros((counts.size + 1,), dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    payload = b"".join(
        abs(value).to_bytes(4 * int(count), "little")
        for value, count in zip(values, counts.tolist(), strict=True)
    )
    words = np.frombuffer(payload, dtype="<u4").astype(np.uint32)
    signs = np.asarray([-1 if value < 0 else 1 for value in values], dtype=np.int8)
    return offsets, np.ascontiguousarray(words), signs


def polyhedral_star_validity(
    point_offsets: np.ndarray,
    integers: Sequence[int],
    cell_face_offsets: np.ndarray,
    face_vertex_offsets: np.ndarray,
    face_vertex_values: np.ndarray,
    star_offsets: np.ndarray,
    stars: np.ndarray,
    floor: float,
    /,
    *,
    parallelism: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact star validity of polyhedra (``phx_mc_polyhedral_star_validity``).

    ``integers`` holds every cell's integer point rows ``X = L x`` (three per
    point, cells in order) followed by each cell's common denominator ``L``;
    ``stars`` rows are ``(local face, first point, second point)``. Returns
    ``(decided, status, lower, upper)`` per cell, equal to the rational
    polyhedral star proof where decided.
    """
    point_offset_array = np.ascontiguousarray(point_offsets, dtype=np.int64)
    cell_faces = np.ascontiguousarray(cell_face_offsets, dtype=np.int64)
    face_offsets = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    face_values = np.ascontiguousarray(face_vertex_values, dtype=np.int64)
    star_offset_array = np.ascontiguousarray(star_offsets, dtype=np.int64)
    star_array = np.ascontiguousarray(stars, dtype=np.int64)
    if (
        point_offset_array.ndim != 1
        or point_offset_array.size < 1
        or cell_faces.shape != point_offset_array.shape
        or star_offset_array.shape != point_offset_array.shape
        or face_offsets.ndim != 1
        or face_offsets.size < 1
        or star_array.ndim != 2
        or star_array.shape[1] != 3
        or len(integers) != 3 * int(point_offset_array[-1]) + point_offset_array.size - 1
    ):
        raise ValueError("Polyhedral star validity requires CSR cells, faces and stars.")
    word_offsets, words, signs = _integer_word_bank(integers)
    count = point_offset_array.size - 1
    decided = np.zeros((count,), dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    lower = np.zeros((count,), dtype=np.float64)
    upper = np.zeros((count,), dtype=np.float64)
    result = _load_library()["phx_mc_polyhedral_star_validity"](
        count,
        point_offset_array.ctypes.data,
        word_offsets.ctypes.data,
        words.ctypes.data,
        signs.ctypes.data,
        cell_faces.ctypes.data,
        face_offsets.ctypes.data,
        face_values.ctypes.data,
        star_offset_array.ctypes.data,
        star_array.ctypes.data,
        float(floor),
        decided.ctypes.data,
        status.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
        parallelism,
    )
    _raise_for_call(result, "polyhedral_star_validity")
    return decided.astype(np.bool_), status, lower, upper


def polyhedral_star_decomposition(
    point_offsets: np.ndarray,
    integers: Sequence[int],
    face_integers: Sequence[int],
    cell_face_offsets: np.ndarray,
    face_vertex_offsets: np.ndarray,
    face_vertex_values: np.ndarray,
    /,
    *,
    parallelism: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact star decompositions of linear polytopes.

    ``integers`` holds every cell's integer point rows ``X = L x`` (three per
    point, cells in order) followed by each cell's ``L``; ``face_integers``
    every face-loop entry's row over its own face's common denominator.
    Returns ``(codes, face_reversed, triangle_offsets, triangle_counts,
    triangles)`` of ``phx_mc_polyhedral_star_decomposition``: per cell 0
    (decomposed), -1 (undecided) or the first refusal code; per face its
    outward reversal; per cell the ``triangle_counts`` rows ``(face, i, j, k)``
    from ``triangle_offsets`` of its oriented face triangles, local index -1
    being the face's exact vertex average (a fan apex).
    """
    point_offset_array = np.ascontiguousarray(point_offsets, dtype=np.int64)
    cell_faces = np.ascontiguousarray(cell_face_offsets, dtype=np.int64)
    face_offsets = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    face_values = np.ascontiguousarray(face_vertex_values, dtype=np.int64)
    if (
        point_offset_array.ndim != 1
        or point_offset_array.size < 1
        or cell_faces.shape != point_offset_array.shape
        or face_offsets.ndim != 1
        or face_offsets.size < 1
        or len(integers) != 3 * int(point_offset_array[-1]) + point_offset_array.size - 1
        or len(face_integers) != 3 * int(face_offsets[-1])
    ):
        raise ValueError("Polyhedral star decomposition requires CSR cells and faces.")
    word_offsets, words, signs = _integer_word_bank(integers)
    face_word_offsets, face_words, face_signs = _integer_word_bank(face_integers)
    count = point_offset_array.size - 1
    # A face has at most as many triangles as vertices (its fan).
    triangle_offsets = np.ascontiguousarray(face_offsets[cell_faces])
    codes = np.zeros((count,), dtype=np.int32)
    face_reversed = np.zeros((face_offsets.size - 1,), dtype=np.int8)
    triangles = np.zeros((int(triangle_offsets[-1]), 4), dtype=np.int32)
    triangle_counts = np.zeros((count,), dtype=np.int64)
    result = _load_library()["phx_mc_polyhedral_star_decomposition"](
        count,
        point_offset_array.ctypes.data,
        word_offsets.ctypes.data,
        words.ctypes.data,
        signs.ctypes.data,
        face_word_offsets.ctypes.data,
        face_words.ctypes.data,
        face_signs.ctypes.data,
        cell_faces.ctypes.data,
        face_offsets.ctypes.data,
        face_values.ctypes.data,
        triangle_offsets.ctypes.data,
        codes.ctypes.data,
        face_reversed.ctypes.data,
        triangles.ctypes.data,
        triangle_counts.ctypes.data,
        parallelism,
    )
    _raise_for_call(result, "polyhedral_star_decomposition")
    return (
        codes,
        face_reversed.astype(np.bool_),
        triangle_offsets,
        triangle_counts,
        triangles,
    )


def face_triangulation(
    face_vertex_offsets: np.ndarray, face_integers: Sequence[int], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact ear-clipping triangulations of planar face loops.

    ``face_integers`` holds every loop entry's integer row over its own face's
    common denominator. Returns ``(codes, triangle_offsets, triangles)`` of
    ``phx_mc_face_triangulation``: per face 0 or its polygon refusal code, and
    rows ``[triangle_offsets[f], triangle_offsets[f + 1])`` of local loop
    index triples (``-1`` on refusal), those of ``triangulate_planar_polygon``.
    """
    offsets = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    if (
        offsets.ndim != 1
        or offsets.size < 1
        or offsets[0] != 0
        or np.any(np.diff(offsets) < 0)
        or len(face_integers) != 3 * int(offsets[-1])
    ):
        raise ValueError("Face triangulation requires CSR face loops and integer rows.")
    word_offsets, words, signs = _integer_word_bank(face_integers)
    count = offsets.size - 1
    triangle_offsets = np.zeros((offsets.size,), dtype=np.int64)
    np.cumsum(np.maximum(np.diff(offsets) - 2, 0), out=triangle_offsets[1:])
    codes = np.zeros((count,), dtype=np.int32)
    triangles = np.zeros((int(triangle_offsets[-1]), 3), dtype=np.int32)
    result = _load_library()["phx_mc_face_triangulation"](
        count,
        offsets.ctypes.data,
        word_offsets.ctypes.data,
        words.ctypes.data,
        signs.ctypes.data,
        codes.ctypes.data,
        triangles.ctypes.data,
    )
    _raise_for_call(result, "face_triangulation")
    return codes, triangle_offsets, triangles


class PolyhedralContactBank(NamedTuple):
    """Prepared operands of ``phx_mc_polyhedral_declared_contacts``."""

    point_count: int
    point_word_offsets: np.ndarray
    point_words: np.ndarray
    point_signs: np.ndarray
    point_lower: np.ndarray
    point_upper: np.ndarray
    tet_points: np.ndarray
    cell_tet_offsets: np.ndarray
    cell_corner_offsets: np.ndarray
    corner_points: np.ndarray
    corner_vertices: np.ndarray
    row_word_offsets: np.ndarray
    row_words: np.ndarray
    row_signs: np.ndarray
    cell_face_offsets: np.ndarray
    face_offsets: np.ndarray
    face_corners: np.ndarray


def polyhedral_contact_bank(
    point_integers: Sequence[int],
    point_lower: np.ndarray,
    point_upper: np.ndarray,
    tet_points: np.ndarray,
    cell_tet_offsets: np.ndarray,
    cell_corner_offsets: np.ndarray,
    corner_points: np.ndarray,
    corner_vertices: np.ndarray,
    corner_integers: Sequence[int],
    cell_face_offsets: np.ndarray,
    face_offsets: np.ndarray,
    face_corners: np.ndarray,
    /,
) -> PolyhedralContactBank:
    """Prepare star-decomposed cells for ``polyhedral_declared_contacts``.

    ``point_integers`` holds the homogeneous integer row ``(X, W)`` of every
    exact point ``X / W`` (``W > 0``), whose outward binary64 enclosures are
    ``point_lower`` and ``point_upper``. Cell ``c`` owns the tetrahedra
    ``[cell_tet_offsets[c], cell_tet_offsets[c + 1])`` of ``tet_points``
    (four point indices each) and the corners ``[cell_corner_offsets[c],
    cell_corner_offsets[c + 1])``: their point indices, mesh vertex
    identifiers and integer rows (``corner_integers``: three per corner, cells
    in order, then each cell's positive common denominator). Its face loops are
    the local corner indices of faces ``[cell_face_offsets[c],
    cell_face_offsets[c + 1])`` in ``face_offsets`` CSR. Every corner coordinate
    is a ``Fraction``. A cell without tetrahedra is never proved.
    """
    point_word_offsets, point_words, point_signs = _integer_word_bank(point_integers)
    row_word_offsets, row_words, row_signs = _integer_word_bank(corner_integers)
    corner_offsets = np.ascontiguousarray(cell_corner_offsets, dtype=np.int64)
    lower = np.ascontiguousarray(point_lower, dtype=np.float64)
    if (
        lower.ndim != 2
        or lower.shape[1] != 3
        or lower.shape != np.shape(point_upper)
        or len(point_integers) != 4 * lower.shape[0]
        or len(corner_integers) != 3 * int(corner_offsets[-1]) + corner_offsets.size - 1
    ):
        raise ValueError(
            "Polyhedral contacts require four integers and an enclosure per point."
        )
    return PolyhedralContactBank(
        lower.shape[0],
        point_word_offsets,
        point_words,
        point_signs,
        lower,
        np.ascontiguousarray(point_upper, dtype=np.float64),
        np.ascontiguousarray(tet_points, dtype=np.int64),
        np.ascontiguousarray(cell_tet_offsets, dtype=np.int64),
        corner_offsets,
        np.ascontiguousarray(corner_points, dtype=np.int64),
        np.ascontiguousarray(corner_vertices, dtype=np.int64),
        row_word_offsets,
        row_words,
        row_signs,
        np.ascontiguousarray(cell_face_offsets, dtype=np.int64),
        np.ascontiguousarray(face_offsets, dtype=np.int64),
        np.ascontiguousarray(face_corners, dtype=np.int64),
    )


def polyhedral_declared_contacts(
    bank: PolyhedralContactBank,
    first: np.ndarray,
    second: np.ndarray,
    /,
    *,
    parallelism: int,
) -> np.ndarray:
    """Pairs of ``bank`` cells whose every tetrahedron contact is proved to
    lie in one convex piece of their declared shared stratum
    (``phx_mc_polyhedral_declared_contacts``); ``False`` decides nothing."""
    pairs = np.ascontiguousarray(
        np.stack(
            (np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)),
            axis=1,
        )
    )
    declared = np.zeros((pairs.shape[0],), dtype=np.int8)
    result = _load_library()["phx_mc_polyhedral_declared_contacts"](
        bank.point_count,
        bank.point_word_offsets.ctypes.data,
        bank.point_words.ctypes.data,
        bank.point_signs.ctypes.data,
        bank.point_lower.ctypes.data,
        bank.point_upper.ctypes.data,
        bank.tet_points.ctypes.data,
        bank.cell_tet_offsets.size - 1,
        bank.cell_tet_offsets.ctypes.data,
        bank.cell_corner_offsets.ctypes.data,
        bank.corner_points.ctypes.data,
        bank.corner_vertices.ctypes.data,
        bank.row_word_offsets.ctypes.data,
        bank.row_words.ctypes.data,
        bank.row_signs.ctypes.data,
        bank.cell_face_offsets.ctypes.data,
        bank.face_offsets.ctypes.data,
        bank.face_corners.ctypes.data,
        pairs.shape[0],
        pairs.ctypes.data,
        declared.ctypes.data,
        parallelism,
    )
    _raise_for_call(result, "polyhedral_declared_contacts")
    return declared.astype(np.bool_)


register_signatures(
    {
        "phx_mc_verify_tetrahedra": (_I32, (_I64, _P, _I64, _P, _P)),
        "phx_mc_verify_volume": (_I32, (_I64, _P, _I64, _P, _P, _I64, _P, _P, _P)),
        "phx_mc_tet_mesh_entities": (
            _I32,
            (_I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_polyhedral_mesh_entities": (
            _I32,
            (_I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_packed_cell_vertex_counts": (
            _I32,
            (_I64, _I64, _P, _I64, _P, _I64, _P, _P),
        ),
        "phx_mc_packed_polyhedral_mesh_entities": (
            _I32,
            (
                _I64,
                _I64,
                _P,
                _I64,
                _P,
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
                _P,
                _P,
            ),
        ),
        "phx_mc_incidence_order": (_I32, (_I64, _I64, _I64, _P, _P, _P, _P)),
        "phx_mc_welded_topology": (
            _I32,
            (
                _I32,
                _I32,
                _I32,
                _I32,
                _I64,
                _I64,
                _I64,
                _I64,
                _P,
                _I64,
                _I64,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _P,
                _I32,
            ),
        ),
        "phx_mc_polyhedral_star_validity": (
            _I32,
            (_I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _F64, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_polyhedral_star_decomposition": (
            _I32,
            (_I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _I32),
        ),
        "phx_mc_face_triangulation": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_polyhedral_declared_contacts": (
            _I32,
            (
                _I64,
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
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I32,
            ),
        ),
        "phx_mc_tetrahedron_dual_hexes": (_I32, (_I64, _I64, _P, _I64, _P)),
        "phx_mc_triangle_dual_quads": (_I32, (_I64, _I64, _P, _I64, _P)),
        "phx_mc_mixed_template_counts": (_I32, (_I32, _I32, _I32, _P)),
        "phx_mc_mixed_template": (_I32, (_I32, _I32, _I32, _I64, _P)),
    }
)
