#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Periodic triangulations, support queries, refinement, and periodic tet-mesh codecs."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .._validation import canonical_identifier
from ._runtime import (
    _F64,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    _require_tet_mesh_global_ids,
    _tet_mesh_identity_pointer,
    _tet_mesh_pointer,
    _tet_mesh_uint64,
    _U64,
    MeshcoreError,
    MeshcoreStatus,
    register_signatures,
)
from ._surface import _PERIODIC_RANGE_CONTRACT


class _PeriodicRefinementInput(ctypes.Structure):
    _fields_ = (
        ("point_count", _I64),
        ("points", _P),
        ("lattice", _P),
        ("inverse", _P),
        ("cell_count", _I64),
        ("vertices", _P),
        ("shifts", _P),
        ("control_count", _I64),
        ("controls", _P),
        ("statistic_count", _I64),
        ("quantiles", _P),
        ("absolute_tolerance", _F64),
        ("relative_tolerance", _F64),
        ("protected_edge_count", _I64),
        ("protected_edges", _P),
    )


class _PeriodicLocalDelaunayRequest(ctypes.Structure):
    _fields_ = (
        ("dimension", _I32),
        ("point_count", _I64),
        ("points", _P),
        ("fractional", _P),
        ("point_global_ids", _P),
        ("point_owner_ranks", _P),
        ("local_owner_rank", _I32),
        ("lattice", _P),
        ("inverse", _P),
        ("initial_margin", _F64),
        ("result", _P),
    )


class _PeriodicSupportQueryRequest(ctypes.Structure):
    _fields_ = (
        ("dimension", _I32),
        ("cell_count", _I64),
        ("cell_vertex_points", _P),
        ("cell_vertex_global_ids", _P),
        ("cell_vertex_shifts", _P),
        ("point_count", _I64),
        ("points", _P),
        ("point_global_ids", _P),
        ("lattice", _P),
        ("candidate_revision", _U64),
        ("result", _P),
    )


class _TetPeriodicVertexMember(ctypes.Structure):
    _fields_ = (
        ("vertex_id", _U64),
        ("winding", _I64 * 3),
        ("representative_to_member", _F64 * 12),
    )


class _TetPeriodicOrbit(ctypes.Structure):
    _fields_ = (
        ("id", _U64),
        ("representative_vertex_id", _U64),
        ("member_offset", _I64),
        ("member_count", _I64),
    )


class _TetPeriodicQuotientCell(ctypes.Structure):
    _fields_ = (
        ("orbit_id", _U64),
        ("id", _U64),
        ("representative_vertices", _U64 * 4),
        ("winding", _I64 * 12),
        ("region", _I32),
        ("lifted_cell_offset", _I64),
        ("lifted_cell_count", _I64),
    )


class _TetPeriodicEntityOrbitMap(ctypes.Structure):
    _fields_ = (
        ("dimension", _I32),
        ("arity", _I32),
        ("rank", _I32),
        ("lifted_offset", _I64),
        ("lifted_count", _I64),
        ("quotient_offset", _I64),
        ("quotient_count", _I64),
        ("winding_offset", _I64),
        ("corner_permutation_offset", _I64),
        ("representative_offset", _I64),
    )


class _TetPeriodicIdentityMapView(ctypes.Structure):
    _fields_ = (
        ("identity_bound", _I32),
        ("source_mesh_id", _P),
        ("source_mesh_id_length", _I64),
        ("source_topology_id", _P),
        ("source_topology_id_length", _I64),
        ("lifted_topology_id", _P),
        ("lifted_topology_id_length", _I64),
        ("periodic_topology_id", _P),
        ("periodic_topology_id_length", _I64),
        ("cell_entity_set_id", _P),
        ("cell_entity_set_id_length", _I64),
        ("edge_entity_set_id", _P),
        ("edge_entity_set_id_length", _I64),
        ("entity_map_count", _I64),
        ("entity_maps", _P),
        ("entity_lifted_count", _I64),
        ("entity_lifted_ids", _P),
        ("entity_lifted_to_quotient", _P),
        ("entity_orientation_signs", _P),
        ("entity_quotient_count", _I64),
        ("entity_quotient_ids", _P),
        ("entity_winding_count", _I64),
        ("entity_winding_shifts", _P),
        ("entity_corner_count", _I64),
        ("entity_corner_permutations", _P),
        ("entity_representative_count", _I64),
        ("entity_representative_rows", _P),
    )


class _TetPeriodicStateView(ctypes.Structure):
    _fields_ = (
        ("identity_map", _TetPeriodicIdentityMapView),
        ("periodic_orbit_count", _I64),
        ("periodic_orbits", _P),
        ("periodic_member_count", _I64),
        ("periodic_members", _P),
        ("periodic_quotient_cell_count", _I64),
        ("periodic_quotient_cells", _P),
        ("periodic_quotient_lifted_count", _I64),
        ("periodic_quotient_lifted_cell_ids", _P),
    )


class _TetPeriodicEditView(ctypes.Structure):
    _fields_ = (
        ("periodic_member_count", _I64),
        ("periodic_members", _P),
        ("removed_periodic_orbit_count", _I64),
        ("removed_periodic_orbit_ids", _P),
        ("replacement_periodic_orbit_count", _I64),
        ("replacement_periodic_orbits", _P),
        ("replacement_periodic_member_count", _I64),
        ("replacement_periodic_members", _P),
        ("removed_quotient_cell_count", _I64),
        ("removed_quotient_cell_ids", _P),
        ("replacement_quotient_cell_count", _I64),
        ("replacement_quotient_cells", _P),
        ("replacement_quotient_lifted_count", _I64),
        ("replacement_quotient_lifted_cell_ids", _P),
        ("target_identity_map", _P),
    )


class TetMeshPeriodicEntityOrbitMap(NamedTuple):
    dimension: int
    arity: int
    rank: int
    lifted_entity_ids: np.ndarray
    quotient_entity_ids: np.ndarray
    lifted_to_quotient: np.ndarray
    orientation_signs: np.ndarray
    winding_shifts: np.ndarray
    corner_permutations: np.ndarray
    representative_lifted_rows: np.ndarray


class TetMeshPeriodicIdentityMap(NamedTuple):
    source_mesh_id: str
    source_topology_id: str
    lifted_topology_id: str
    periodic_topology_id: str
    cell_entity_set_id: str
    edge_entity_set_id: str
    entity_maps: tuple[TetMeshPeriodicEntityOrbitMap, ...]


class TetMeshPeriodicMember(NamedTuple):
    vertex_id: int
    winding: np.ndarray
    representative_to_member: np.ndarray


class TetMeshPeriodicOrbit(NamedTuple):
    orbit_id: int
    representative_vertex_id: int
    members: tuple[TetMeshPeriodicMember, ...]


class TetMeshPeriodicQuotientCell(NamedTuple):
    orbit_id: int
    cell_id: int
    representative_vertices: np.ndarray
    winding: np.ndarray
    region: int
    lifted_cell_ids: np.ndarray


class TetMeshPeriodicState(NamedTuple):
    identity_map: TetMeshPeriodicIdentityMap
    orbits: tuple[TetMeshPeriodicOrbit, ...]
    quotient_cells: tuple[TetMeshPeriodicQuotientCell, ...]


@dataclass(frozen=True, slots=True)
class TetMeshPeriodicEdit:
    periodic_members: tuple[TetMeshPeriodicMember, ...]
    removed_periodic_orbit_ids: object
    replacement_periodic_orbits: tuple[TetMeshPeriodicOrbit, ...]
    removed_quotient_cell_ids: object
    replacement_quotient_cells: tuple[TetMeshPeriodicQuotientCell, ...]
    target_identity_map: TetMeshPeriodicIdentityMap


class TetMeshPeriodicSnapshot(NamedTuple):
    identity_map: TetMeshPeriodicIdentityMap
    orbits: tuple[TetMeshPeriodicOrbit, ...]
    quotient_cells: tuple[TetMeshPeriodicQuotientCell, ...]


class PeriodicTriangulation(NamedTuple):
    cells: np.ndarray
    shifts: np.ndarray


class PeriodicLocalTriangulation(NamedTuple):
    """Owner-local periodic cells, exact support bounds, and stable identities."""

    vertices: np.ndarray
    shifts: np.ndarray
    cell_ids: np.ndarray
    cell_key_ids: np.ndarray
    cell_key_relative_shifts: np.ndarray
    cell_owner_ranks: np.ndarray
    support_cell_mask: np.ndarray
    support_fractional_lower: np.ndarray
    support_fractional_upper: np.ndarray
    certified_margin: float
    has_owned_sites: bool
    owner_fractional_lower: np.ndarray | None
    owner_fractional_upper: np.ndarray | None


class PeriodicSupportHits(NamedTuple):
    """Exact remote point images inside or cospherical with requested cells."""

    cell_rows: np.ndarray
    point_global_ids: np.ndarray
    image_shifts: np.ndarray
    predicate_signs: np.ndarray
    candidate_revision: int


class PeriodicRefinementResult(NamedTuple):
    status: MeshcoreStatus
    points: np.ndarray
    cells: np.ndarray
    shifts: np.ndarray


def periodic_delaunay(
    points: object,
    fractional: object,
    lattice: object,
    inverse: object,
    /,
    *,
    initial_margin: float = 1.0,
) -> PeriodicTriangulation:
    """Build a complete native periodic Delaunay quotient and its image shifts."""

    point_array = _real_array(points, "points")
    if point_array.ndim != 2 or point_array.shape[1] not in (2, 3):
        raise ValueError("points must have shape (n, 2) or (n, 3).")
    dimension = point_array.shape[1]
    fractional_array = _real_array(fractional, "fractional")
    lattice_array = _real_array(lattice, "lattice")
    inverse_array = _real_array(inverse, "inverse")
    if (
        fractional_array.shape != point_array.shape
        or lattice_array.shape != (dimension, dimension)
        or inverse_array.shape != (dimension, dimension)
    ):
        raise ValueError(
            "periodic points, fractional coordinates, and lattice arrays are misaligned."
        )
    margin = float(initial_margin)
    if not np.isfinite(margin) or margin <= 0.0:
        raise ValueError("initial_margin must be finite and positive.")
    library = _load_library()
    handle = ctypes.c_void_p()
    status = library["phx_mc_periodic_delaunay"](
        dimension,
        point_array.shape[0],
        point_array.ctypes.data,
        fractional_array.ctypes.data,
        lattice_array.ctypes.data,
        inverse_array.ctypes.data,
        margin,
        ctypes.addressof(handle),
    )
    if status != MeshcoreStatus.OK:
        _raise_for_call(
            status,
            "periodic_delaunay",
            contracts={MeshcoreStatus.RANGE_ERROR: _PERIODIC_RANGE_CONTRACT},
        )
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "periodic_delaunay: missing handle"
        )
    try:
        cell_count = library["phx_mc_periodic_cell_count"](handle)
        if cell_count < 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative periodic cell count"
            )
        cells = np.empty((cell_count, dimension + 1), dtype=np.int32)
        shifts = np.empty((cell_count, dimension + 1, dimension), dtype=np.int32)
        _raise_for_call(
            library["phx_mc_periodic_copy_cells"](
                handle, cell_count, cells.ctypes.data, shifts.ctypes.data
            ),
            "periodic_copy_cells",
        )
        return PeriodicTriangulation(cells, shifts)
    finally:
        library["phx_mc_periodic_free"](handle)


def periodic_delaunay_local(
    points: object,
    fractional: object,
    point_global_ids: object,
    point_owner_ranks: object,
    local_owner_rank: int,
    lattice: object,
    inverse: object,
    /,
    *,
    initial_margin: float = 1.0,
) -> PeriodicLocalTriangulation:
    """Triangulate an owner's source/ghost bank with canonical cell identities."""

    point_array = _real_array(points, "points")
    if point_array.ndim != 2 or point_array.shape[1] not in (2, 3):
        raise ValueError("points must have shape (n, 2) or (n, 3).")
    dimension = point_array.shape[1]
    fractional_array = _points(fractional, "fractional", dimension)
    lattice_array = _real_array(lattice, "lattice")
    inverse_array = _real_array(inverse, "inverse")
    if (
        fractional_array.shape != point_array.shape
        or lattice_array.shape != (dimension, dimension)
        or inverse_array.shape != (dimension, dimension)
    ):
        raise ValueError(
            "periodic local point, fractional, and lattice arrays are misaligned."
        )
    point_ids = _native_integer_array(
        point_global_ids, "point_global_ids", np.dtype(np.int64)
    )
    point_owners = _native_integer_array(
        point_owner_ranks, "point_owner_ranks", np.dtype(np.int32)
    )
    if point_ids.shape != (point_array.shape[0],) or point_owners.shape != (
        point_array.shape[0],
    ):
        raise ValueError(
            "periodic local point identities and owners must align with points."
        )
    if np.any(point_ids < 0) or np.any(point_owners < 0):
        raise ValueError(
            "periodic local point identities and owners must be nonnegative."
        )
    if isinstance(local_owner_rank, (bool, np.bool_)) or not isinstance(
        local_owner_rank, (int, np.integer)
    ):
        raise TypeError("local_owner_rank must be an integer excluding bool.")
    owner_rank = int(local_owner_rank)
    if owner_rank < 0:
        raise ValueError("local_owner_rank must be nonnegative.")
    if owner_rank > np.iinfo(np.int32).max:
        raise OverflowError("local_owner_rank exceeds the native int32 range.")
    margin = float(initial_margin)
    if not np.isfinite(margin) or margin <= 0.0:
        raise ValueError("initial_margin must be finite and positive.")

    library = _load_library()
    handle = ctypes.c_void_p()
    request = _PeriodicLocalDelaunayRequest(
        dimension=dimension,
        point_count=point_array.shape[0],
        points=point_array.ctypes.data,
        fractional=fractional_array.ctypes.data,
        point_global_ids=point_ids.ctypes.data,
        point_owner_ranks=point_owners.ctypes.data,
        local_owner_rank=owner_rank,
        lattice=lattice_array.ctypes.data,
        inverse=inverse_array.ctypes.data,
        initial_margin=margin,
        result=ctypes.addressof(handle),
    )
    status = library["phx_mc_periodic_delaunay_local"](ctypes.byref(request))
    if status != MeshcoreStatus.OK:
        _raise_for_call(status, "periodic_delaunay_local")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "periodic_delaunay_local: missing handle"
        )
    try:
        cell_count = np.zeros((1,), dtype=np.int64)
        certified_margin = np.zeros((1,), dtype=np.float64)
        _raise_for_call(
            library["phx_mc_periodic_local_delaunay_sizes"](
                handle, cell_count.ctypes.data, certified_margin.ctypes.data
            ),
            "periodic_local_delaunay_sizes",
        )
        count = int(cell_count[0])
        if count < 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative periodic local cell count"
            )
        has_owned_sites = np.zeros((1,), dtype=np.int8)
        owner_lower = np.empty((dimension,), dtype=np.float64)
        owner_upper = np.empty((dimension,), dtype=np.float64)
        _raise_for_call(
            library["phx_mc_periodic_local_delaunay_owner_bounds"](
                handle,
                has_owned_sites.ctypes.data,
                owner_lower.ctypes.data,
                owner_upper.ctypes.data,
            ),
            "periodic_local_delaunay_owner_bounds",
        )
        if has_owned_sites[0] not in (0, 1):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "periodic_local_delaunay_owner_bounds: invalid ownership flag",
            )
        arity = dimension + 1
        vertices = np.empty((count, arity), dtype=np.int32)
        shifts = np.empty((count, arity, dimension), dtype=np.int32)
        cell_ids = np.empty((count,), dtype=np.int64)
        cell_key_ids = np.empty((count, arity), dtype=np.int64)
        cell_key_relative_shifts = np.empty((count, arity, dimension), dtype=np.int32)
        cell_owner_ranks = np.empty((count,), dtype=np.int32)
        support_cell_mask = np.empty((count,), dtype=np.int8)
        support_lower = np.empty((count, dimension), dtype=np.float64)
        support_upper = np.empty((count, dimension), dtype=np.float64)
        _raise_for_call(
            library["phx_mc_periodic_local_delaunay_copy"](
                handle,
                count,
                vertices.ctypes.data,
                shifts.ctypes.data,
                cell_ids.ctypes.data,
                cell_key_ids.ctypes.data,
                cell_key_relative_shifts.ctypes.data,
                cell_owner_ranks.ctypes.data,
                support_cell_mask.ctypes.data,
                support_lower.ctypes.data,
                support_upper.ctypes.data,
            ),
            "periodic_local_delaunay_copy",
        )
        has_owned = bool(has_owned_sites[0])
        return PeriodicLocalTriangulation(
            vertices,
            shifts,
            cell_ids,
            cell_key_ids,
            cell_key_relative_shifts,
            cell_owner_ranks,
            support_cell_mask,
            support_lower,
            support_upper,
            float(certified_margin[0]),
            has_owned,
            owner_lower if has_owned else None,
            owner_upper if has_owned else None,
        )
    finally:
        library["phx_mc_periodic_local_delaunay_free"](handle)


def periodic_owner_support_query(
    cell_vertex_points: object,
    cell_vertex_global_ids: object,
    cell_vertex_shifts: object,
    remote_owned_points: object,
    remote_owned_ids: object,
    lattice: object,
    candidate_revision: int,
    /,
) -> PeriodicSupportHits:
    """Return every exact in-sphere remote image for owner-local candidate cells."""

    cell_points = _real_array(cell_vertex_points, "cell_vertex_points")
    if (
        cell_points.ndim != 3
        or cell_points.shape[2] not in (2, 3)
        or cell_points.shape[1] != cell_points.shape[2] + 1
    ):
        raise ValueError(
            "cell_vertex_points must have shape (c, d + 1, d) for d in (2, 3)."
        )
    dimension = cell_points.shape[2]
    cell_ids = _native_integer_array(
        cell_vertex_global_ids, "cell_vertex_global_ids", np.dtype(np.int64)
    )
    cell_shifts = _native_integer_array(
        cell_vertex_shifts, "cell_vertex_shifts", np.dtype(np.int32)
    )
    if cell_ids.shape != cell_points.shape[:2] or cell_shifts.shape != cell_points.shape:
        raise ValueError("candidate identities and image shifts must align with cells.")
    if np.any(cell_ids < 0):
        raise ValueError("cell_vertex_global_ids must be nonnegative.")
    remote_points = _points(remote_owned_points, "remote_owned_points", dimension)
    remote_ids = _native_integer_array(
        remote_owned_ids, "remote_owned_ids", np.dtype(np.int64)
    )
    if remote_ids.shape != (remote_points.shape[0],):
        raise ValueError("remote_owned_ids must align with remote_owned_points.")
    if np.any(remote_ids < 0):
        raise ValueError("remote_owned_ids must be nonnegative.")
    lattice_array = _real_array(lattice, "lattice")
    if lattice_array.shape != (dimension, dimension):
        raise ValueError("lattice must have shape (d, d).")
    if isinstance(candidate_revision, (bool, np.bool_)) or not isinstance(
        candidate_revision, (int, np.integer)
    ):
        raise TypeError("candidate_revision must be an integer excluding bool.")
    revision = int(candidate_revision)
    if revision < 0 or revision > np.iinfo(np.uint64).max:
        raise OverflowError("candidate_revision must fit in uint64.")

    library = _load_library()
    handle = ctypes.c_void_p()
    request = _PeriodicSupportQueryRequest(
        dimension=dimension,
        cell_count=cell_points.shape[0],
        cell_vertex_points=cell_points.ctypes.data,
        cell_vertex_global_ids=cell_ids.ctypes.data,
        cell_vertex_shifts=cell_shifts.ctypes.data,
        point_count=remote_points.shape[0],
        points=remote_points.ctypes.data,
        point_global_ids=remote_ids.ctypes.data,
        lattice=lattice_array.ctypes.data,
        candidate_revision=revision,
        result=ctypes.addressof(handle),
    )
    status = library["phx_mc_periodic_owner_support_query"](ctypes.byref(request))
    if status != MeshcoreStatus.OK:
        _raise_for_call(status, "periodic_owner_support_query")
    if not handle.value:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "periodic_owner_support_query: missing handle"
        )
    try:
        hit_count = np.zeros((1,), dtype=np.int64)
        echoed_revision = np.zeros((1,), dtype=np.uint64)
        _raise_for_call(
            library["phx_mc_periodic_support_query_sizes"](
                handle, hit_count.ctypes.data, echoed_revision.ctypes.data
            ),
            "periodic_support_query_sizes",
        )
        count = int(hit_count[0])
        if count < 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative periodic support-hit count"
            )
        if int(echoed_revision[0]) != revision:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "periodic_owner_support_query: candidate revision mismatch",
            )
        cell_rows = np.empty((count,), dtype=np.int64)
        point_ids = np.empty((count,), dtype=np.int64)
        image_shifts = np.empty((count, dimension), dtype=np.int32)
        predicate_signs = np.empty((count,), dtype=np.int8)
        _raise_for_call(
            library["phx_mc_periodic_support_query_copy_hits"](
                handle,
                count,
                cell_rows.ctypes.data,
                point_ids.ctypes.data,
                image_shifts.ctypes.data,
                predicate_signs.ctypes.data,
            ),
            "periodic_support_query_copy_hits",
        )
        return PeriodicSupportHits(
            cell_rows, point_ids, image_shifts, predicate_signs, revision
        )
    finally:
        library["phx_mc_periodic_support_query_free"](handle)


def periodic_refine_2d(
    points: object,
    lattice: object,
    inverse: object,
    vertices: object,
    shifts: object,
    controls: object,
    quantiles: object,
    protected_edges: object,
    absolute_tolerance: float,
    relative_tolerance: float,
    /,
) -> PeriodicRefinementResult:
    """Refine a 2D periodic quotient to its declared metric and rank criteria."""

    point_array = _points(points, "points", 2)
    lattice_array = _real_array(lattice, "lattice")
    inverse_array = _real_array(inverse, "inverse")
    if lattice_array.shape != (2, 2) or inverse_array.shape != (2, 2):
        raise ValueError("lattice and inverse must have shape (2, 2).")
    cell_vertices = _native_integer_array(vertices, "vertices", np.dtype(np.int32))
    if cell_vertices.ndim != 2 or cell_vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (n_cells, 3).")
    cell_shifts = _native_integer_array(shifts, "shifts", np.dtype(np.int32))
    if cell_shifts.shape != (cell_vertices.shape[0], 3, 2):
        raise ValueError("shifts must have shape (n_cells, 3, 2).")
    control_array = _real_array(controls, "controls")
    if control_array.ndim != 2 or control_array.shape[1] != 5:
        raise ValueError("controls must have shape (n_controls, 5).")
    quantile_array = _real_array(quantiles, "quantiles")
    if quantile_array.ndim != 1:
        raise ValueError("quantiles must be one-dimensional.")
    protected = _native_integer_array(
        protected_edges, "protected_edges", np.dtype(np.int32)
    )
    if protected.ndim != 2 or protected.shape[1] != 4:
        raise ValueError("protected_edges must have shape (n_edges, 4).")
    absolute = float(absolute_tolerance)
    relative = float(relative_tolerance)
    if not (
        np.isfinite(absolute)
        and np.isfinite(relative)
        and absolute >= 0.0
        and relative >= 0.0
    ):
        raise ValueError("periodic tolerances must be finite and nonnegative.")
    request = _PeriodicRefinementInput(
        point_count=point_array.shape[0],
        points=point_array.ctypes.data,
        lattice=lattice_array.ctypes.data,
        inverse=inverse_array.ctypes.data,
        cell_count=cell_vertices.shape[0],
        vertices=cell_vertices.ctypes.data,
        shifts=cell_shifts.ctypes.data,
        control_count=control_array.shape[0],
        controls=control_array.ctypes.data,
        statistic_count=quantile_array.shape[0],
        quantiles=quantile_array.ctypes.data,
        absolute_tolerance=absolute,
        relative_tolerance=relative,
        protected_edge_count=protected.shape[0],
        protected_edges=protected.ctypes.data,
    )
    library = _load_library()
    handle = ctypes.c_void_p()
    status = MeshcoreStatus(
        library["phx_mc_periodic_refine_2d"](
            ctypes.byref(request), ctypes.addressof(handle)
        )
    )
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(
            status,
            "periodic_refine_2d",
            contracts={MeshcoreStatus.RANGE_ERROR: _PERIODIC_RANGE_CONTRACT},
        )
    if not handle.value:
        raise MeshcoreError(
            status if status != MeshcoreStatus.OK else MeshcoreStatus.INTERNAL_ERROR,
            "periodic_refine_2d: missing result handle",
        )
    try:
        sizes = np.empty((2,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_periodic_refinement_sizes"](handle, sizes.ctypes.data),
            "periodic_refinement_sizes",
        )
        if np.any(sizes < 0):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "negative periodic refinement size"
            )
        point_count, cell_count = sizes
        out_points = np.empty((point_count, 2), dtype=np.float64)
        out_cells = np.empty((cell_count, 3), dtype=np.int32)
        out_shifts = np.empty((cell_count, 3, 2), dtype=np.int32)
        _raise_for_call(
            library["phx_mc_periodic_refinement_copy_points"](
                handle, point_count, out_points.ctypes.data
            ),
            "periodic_refinement_copy_points",
        )
        _raise_for_call(
            library["phx_mc_periodic_refinement_copy_cells"](
                handle, cell_count, out_cells.ctypes.data, out_shifts.ctypes.data
            ),
            "periodic_refinement_copy_cells",
        )
        return PeriodicRefinementResult(status, out_points, out_cells, out_shifts)
    finally:
        library["phx_mc_periodic_refinement_free"](handle)


class _TetPeriodicPayload(NamedTuple):
    view: _TetPeriodicStateView | _TetPeriodicEditView
    keepalive: tuple[object, ...]


def _periodic_integer_bank(
    values: object, name: str, dtype: np.dtype, shape: tuple[int, ...], /
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.shape != shape or raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an integer array with shape {shape}.")
    if dtype.kind == "i" and raw.dtype.kind == "u" and raw.size:
        if np.any(raw > np.iinfo(dtype).max):
            raise OverflowError(f"{name} exceeds {dtype}.")
    if dtype.kind == "i" and raw.dtype.kind == "i" and raw.size:
        if np.any(raw < np.iinfo(dtype).min) or np.any(raw > np.iinfo(dtype).max):
            raise OverflowError(f"{name} exceeds {dtype}.")
    result = np.ascontiguousarray(raw, dtype=dtype)
    result.setflags(write=False)
    return result


def _periodic_float_bank(
    values: object, name: str, shape: tuple[int, ...], /
) -> np.ndarray:
    raw = np.asarray(values)
    if raw.shape != shape or raw.dtype.kind not in "fiu":
        raise TypeError(f"{name} must be a real array with shape {shape}.")
    result = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values.")
    result.setflags(write=False)
    return result


def _periodic_identity_view(
    identity_map: TetMeshPeriodicIdentityMap, /
) -> tuple[_TetPeriodicIdentityMapView, tuple[object, ...]]:
    if not isinstance(identity_map, TetMeshPeriodicIdentityMap):
        raise TypeError("identity_map must be a TetMeshPeriodicIdentityMap.")
    identity_names = (
        "source_mesh_id",
        "source_topology_id",
        "lifted_topology_id",
        "periodic_topology_id",
        "cell_entity_set_id",
        "edge_entity_set_id",
    )
    texts = tuple(
        canonical_identifier(getattr(identity_map, name), name) for name in identity_names
    )
    encoded = tuple(text.encode("utf-8", "strict") for text in texts)
    buffers = tuple(ctypes.create_string_buffer(value) for value in encoded)
    maps = identity_map.entity_maps
    if not isinstance(maps, tuple) or len(maps) != 4:
        raise ValueError(
            "Periodic identity maps must contain exactly dimensions 0 through 3."
        )
    descriptors = (_TetPeriodicEntityOrbitMap * 4)()
    lifted_ids_rows: list[np.ndarray] = []
    quotient_ids_rows: list[np.ndarray] = []
    lifted_to_quotient_rows: list[np.ndarray] = []
    orientation_rows: list[np.ndarray] = []
    winding_rows: list[np.ndarray] = []
    corner_rows: list[np.ndarray] = []
    representative_rows: list[np.ndarray] = []
    lifted_offset = quotient_offset = winding_offset = corner_offset = (
        representative_offset
    ) = 0
    for dimension, mapping in enumerate(maps):
        if not isinstance(mapping, TetMeshPeriodicEntityOrbitMap):
            raise TypeError(
                "entity_maps must contain TetMeshPeriodicEntityOrbitMap records."
            )
        if mapping.dimension != dimension:
            raise ValueError(
                "Periodic entity maps must be ordered by intrinsic dimension."
            )
        arity = _int32_argument(mapping.arity, "periodic entity arity")
        rank = _int32_argument(mapping.rank, "periodic rank")
        if arity <= 0 or rank < 0 or rank > 3:
            raise ValueError(
                "Periodic entity arity and rank are outside their native range."
            )
        lifted_raw = np.asarray(mapping.lifted_entity_ids)
        quotient_raw = np.asarray(mapping.quotient_entity_ids)
        if lifted_raw.ndim != 1 or quotient_raw.ndim != 1:
            raise ValueError("Periodic entity global IDs must be one-dimensional banks.")
        lifted_ids = _require_tet_mesh_global_ids(
            lifted_raw, lifted_raw.size, f"entity_maps[{dimension}].lifted_entity_ids"
        )
        quotient_ids = _require_tet_mesh_global_ids(
            quotient_raw,
            quotient_raw.size,
            f"entity_maps[{dimension}].quotient_entity_ids",
        )
        lifted_count, quotient_count = lifted_ids.size, quotient_ids.size
        lifted_to = _periodic_integer_bank(
            mapping.lifted_to_quotient,
            f"entity_maps[{dimension}].lifted_to_quotient",
            np.dtype(np.int32),
            (lifted_count,),
        )
        orientations = _periodic_integer_bank(
            mapping.orientation_signs,
            f"entity_maps[{dimension}].orientation_signs",
            np.dtype(np.int32),
            (lifted_count,),
        )
        winding = _periodic_integer_bank(
            mapping.winding_shifts,
            f"entity_maps[{dimension}].winding_shifts",
            np.dtype(np.int64),
            (lifted_count, rank),
        )
        corners = _periodic_integer_bank(
            mapping.corner_permutations,
            f"entity_maps[{dimension}].corner_permutations",
            np.dtype(np.int32),
            (lifted_count, arity),
        )
        representatives = _periodic_integer_bank(
            mapping.representative_lifted_rows,
            f"entity_maps[{dimension}].representative_lifted_rows",
            np.dtype(np.int32),
            (quotient_count,),
        )
        if (
            (
                lifted_count
                and (np.any(lifted_to < 0) or np.any(lifted_to >= quotient_count))
            )
            or np.any(~np.isin(orientations, (-1, 1)))
            or np.any(representatives < 0)
            or np.any(representatives >= lifted_count)
            or (
                quotient_count
                and not np.array_equal(
                    lifted_to[representatives], np.arange(quotient_count)
                )
            )
        ):
            raise ValueError(
                "Periodic entity orbit indices, orientations, or representatives are invalid."
            )
        if lifted_count:
            expected_corners = np.arange(arity, dtype=np.int32)
            if any(not np.array_equal(np.sort(row), expected_corners) for row in corners):
                raise ValueError("Periodic entity corner rows must be true permutations.")
        descriptor = descriptors[dimension]
        descriptor.dimension = dimension
        descriptor.arity = arity
        descriptor.rank = rank
        descriptor.lifted_offset = lifted_offset
        descriptor.lifted_count = lifted_count
        descriptor.quotient_offset = quotient_offset
        descriptor.quotient_count = quotient_count
        descriptor.winding_offset = winding_offset
        descriptor.corner_permutation_offset = corner_offset
        descriptor.representative_offset = representative_offset
        lifted_ids_rows.append(lifted_ids)
        quotient_ids_rows.append(quotient_ids)
        lifted_to_quotient_rows.append(lifted_to)
        orientation_rows.append(orientations)
        winding_rows.append(winding.reshape(-1))
        corner_rows.append(corners.reshape(-1))
        representative_rows.append(representatives)
        lifted_offset += lifted_count
        quotient_offset += quotient_count
        winding_offset += winding.size
        corner_offset += corners.size
        representative_offset += quotient_count

    def concatenate(rows: list[np.ndarray], dtype: np.dtype) -> np.ndarray:
        result = np.concatenate(rows) if rows else np.empty((0,), dtype=dtype)
        return np.ascontiguousarray(result, dtype=dtype)

    lifted_ids = concatenate(lifted_ids_rows, np.dtype(np.uint64))
    quotient_ids = concatenate(quotient_ids_rows, np.dtype(np.uint64))
    lifted_to = concatenate(lifted_to_quotient_rows, np.dtype(np.int32))
    orientations = concatenate(orientation_rows, np.dtype(np.int32))
    windings = concatenate(winding_rows, np.dtype(np.int64))
    corners = concatenate(corner_rows, np.dtype(np.int32))
    representatives = concatenate(representative_rows, np.dtype(np.int32))
    view = _TetPeriodicIdentityMapView()
    view.identity_bound = 1
    for name, data, buffer in zip(identity_names, encoded, buffers, strict=True):
        setattr(view, name, _tet_mesh_identity_pointer(1, buffer))
        setattr(view, f"{name}_length", len(data))
    view.entity_map_count = len(maps)
    view.entity_maps = ctypes.cast(descriptors, _P)
    view.entity_lifted_count = lifted_ids.size
    view.entity_lifted_ids = _tet_mesh_pointer(lifted_ids)
    view.entity_lifted_to_quotient = _tet_mesh_pointer(lifted_to)
    view.entity_orientation_signs = _tet_mesh_pointer(orientations)
    view.entity_quotient_count = quotient_ids.size
    view.entity_quotient_ids = _tet_mesh_pointer(quotient_ids)
    view.entity_winding_count = windings.size
    view.entity_winding_shifts = _tet_mesh_pointer(windings)
    view.entity_corner_count = corners.size
    view.entity_corner_permutations = _tet_mesh_pointer(corners)
    view.entity_representative_count = representatives.size
    view.entity_representative_rows = _tet_mesh_pointer(representatives)
    keepalive = (
        *buffers,
        descriptors,
        *lifted_ids_rows,
        *quotient_ids_rows,
        *lifted_to_quotient_rows,
        *orientation_rows,
        *winding_rows,
        *corner_rows,
        *representative_rows,
        lifted_ids,
        quotient_ids,
        lifted_to,
        orientations,
        windings,
        corners,
        representatives,
    )
    return view, keepalive


def _tet_mesh_periodic_state_payload(
    state: TetMeshPeriodicState, /
) -> _TetPeriodicPayload:
    if not isinstance(state, TetMeshPeriodicState):
        raise TypeError("periodic_state must be a TetMeshPeriodicState.")
    identity_view, identity_keepalive = _periodic_identity_view(state.identity_map)
    orbit_ids: set[int] = set()
    members: list[TetMeshPeriodicMember] = []
    orbit_descriptors = (_TetPeriodicOrbit * len(state.orbits))()
    for row, orbit in enumerate(state.orbits):
        if not isinstance(orbit, TetMeshPeriodicOrbit) or not orbit.members:
            raise ValueError("Periodic orbits require retained member rows.")
        orbit_id = _tet_mesh_uint64(orbit.orbit_id, "periodic orbit ID")
        representative = _tet_mesh_uint64(
            orbit.representative_vertex_id, "periodic representative vertex ID"
        )
        if orbit_id in orbit_ids:
            raise ValueError("Periodic orbit IDs must be unique.")
        orbit_ids.add(orbit_id)
        descriptor = orbit_descriptors[row]
        descriptor.id = orbit_id
        descriptor.representative_vertex_id = representative
        descriptor.member_offset = len(members)
        descriptor.member_count = len(orbit.members)
        local_ids: list[int] = []
        for member in orbit.members:
            if not isinstance(member, TetMeshPeriodicMember):
                raise TypeError(
                    "Periodic orbit members must be TetMeshPeriodicMember records."
                )
            local_ids.append(
                _tet_mesh_uint64(member.vertex_id, "periodic member vertex ID")
            )
            _periodic_integer_bank(
                member.winding, "periodic member winding", np.dtype(np.int64), (3,)
            )
            _periodic_float_bank(
                member.representative_to_member, "periodic member isometry", (3, 4)
            )
            members.append(member)
        local_id_set = set(local_ids)
        if len(local_id_set) != len(local_ids) or representative not in local_id_set:
            raise ValueError(
                "Periodic orbit members must uniquely contain the representative vertex."
            )
    member_descriptors = (_TetPeriodicVertexMember * len(members))()
    for row, member in enumerate(members):
        member_descriptors[row].vertex_id = _tet_mesh_uint64(
            member.vertex_id, "periodic member vertex ID"
        )
        winding = _periodic_integer_bank(
            member.winding, "periodic member winding", np.dtype(np.int64), (3,)
        )
        transform = _periodic_float_bank(
            member.representative_to_member, "periodic member isometry", (3, 4)
        )
        for axis, value in enumerate(winding.tolist()):
            member_descriptors[row].winding[axis] = int(value)
        for index, value in enumerate(transform.reshape(-1).tolist()):
            member_descriptors[row].representative_to_member[index] = float(value)

    quotient_ids: set[int] = set()
    lifted_ids: list[int] = []
    seen_lifted_ids: set[int] = set()
    lifted_offset = 0
    quotient_descriptors = (_TetPeriodicQuotientCell * len(state.quotient_cells))()
    for row, cell in enumerate(state.quotient_cells):
        if (
            not isinstance(cell, TetMeshPeriodicQuotientCell)
            or not cell.lifted_cell_ids.size
        ):
            raise ValueError(
                "Periodic quotient cells require retained lifted-cell ancestry."
            )
        orbit_id = _tet_mesh_uint64(cell.orbit_id, "periodic quotient group ID")
        cell_id = _tet_mesh_uint64(cell.cell_id, "periodic quotient cell ID")
        if cell_id in quotient_ids:
            raise ValueError("Periodic quotient cell IDs must be unique.")
        quotient_ids.add(cell_id)
        vertices = _require_tet_mesh_global_ids(
            cell.representative_vertices, 4, "periodic representative cell vertices"
        )
        winding = _periodic_integer_bank(
            cell.winding, "periodic quotient cell winding", np.dtype(np.int64), (4, 3)
        )
        lifted = np.asarray(cell.lifted_cell_ids)
        if lifted.ndim != 1:
            raise TypeError("periodic quotient lifted_cell_ids must be one-dimensional.")
        lifted_bank = _require_tet_mesh_global_ids(
            lifted, lifted.size, "periodic quotient lifted cell IDs"
        )
        cell_lifted = [int(value) for value in lifted_bank.tolist()]
        if not seen_lifted_ids.isdisjoint(cell_lifted):
            raise ValueError(
                "A lifted periodic cell may belong to only one quotient cell."
            )
        seen_lifted_ids.update(cell_lifted)
        lifted_ids.extend(cell_lifted)
        descriptor = quotient_descriptors[row]
        descriptor.orbit_id = orbit_id
        descriptor.id = cell_id
        for index, value in enumerate(vertices.tolist()):
            descriptor.representative_vertices[index] = int(value)
        for index, value in enumerate(winding.reshape(-1).tolist()):
            descriptor.winding[index] = int(value)
        descriptor.region = _int32_argument(cell.region, "periodic quotient region")
        descriptor.lifted_cell_offset = lifted_offset
        descriptor.lifted_cell_count = lifted_bank.size
        lifted_offset += lifted_bank.size

    cell_map = state.identity_map.entity_maps[3]
    if quotient_ids != {
        int(value) for value in np.asarray(cell_map.quotient_entity_ids).tolist()
    }:
        raise ValueError(
            "Periodic quotient-cell IDs must match the dimension-3 entity orbit map."
        )
    map_row_by_id = {
        int(identifier): row
        for row, identifier in enumerate(
            np.asarray(cell_map.quotient_entity_ids).tolist()
        )
    }
    if any(
        _tet_mesh_uint64(cell.orbit_id, "periodic quotient group ID") not in map_row_by_id
        for cell in state.quotient_cells
    ):
        raise ValueError(
            "Periodic quotient grouping IDs must belong to the dim-3 quotient entity bank."
        )
    mapped_lifted = np.asarray(cell_map.lifted_entity_ids, dtype=np.uint64)
    lifted_to_quotient = np.asarray(cell_map.lifted_to_quotient, dtype=np.int64)
    expected_lifted_by_qrow: dict[int, set[int]] = {}
    for lifted_val, qrow_val in zip(
        mapped_lifted.tolist(), lifted_to_quotient.tolist(), strict=True
    ):
        expected_lifted_by_qrow.setdefault(int(qrow_val), set()).add(int(lifted_val))
    for cell in state.quotient_cells:
        qrow = map_row_by_id[_tet_mesh_uint64(cell.cell_id, "periodic quotient cell ID")]
        expected_lifted = expected_lifted_by_qrow.get(qrow, set())
        actual_lifted = {
            int(value) for value in np.asarray(cell.lifted_cell_ids).tolist()
        }
        if expected_lifted != actual_lifted:
            raise ValueError(
                "Periodic dimension-3 entity map must exactly cover each quotient cell's lifted members."
            )

    lifted_bank = np.ascontiguousarray(lifted_ids, dtype=np.uint64)
    lifted_bank.setflags(write=False)
    view = _TetPeriodicStateView()
    view.identity_map = identity_view
    view.periodic_orbit_count = len(state.orbits)
    view.periodic_orbits = ctypes.cast(orbit_descriptors, _P) if state.orbits else None
    view.periodic_member_count = len(members)
    view.periodic_members = ctypes.cast(member_descriptors, _P) if members else None
    view.periodic_quotient_cell_count = len(state.quotient_cells)
    view.periodic_quotient_cells = (
        ctypes.cast(quotient_descriptors, _P) if state.quotient_cells else None
    )
    view.periodic_quotient_lifted_count = lifted_bank.size
    view.periodic_quotient_lifted_cell_ids = _tet_mesh_pointer(lifted_bank)
    return _TetPeriodicPayload(
        view,
        (
            *identity_keepalive,
            orbit_descriptors,
            member_descriptors,
            quotient_descriptors,
            lifted_bank,
        ),
    )


def _replacement_periodic_orbit_payload(
    replacement_orbits: tuple[TetMeshPeriodicOrbit, ...],
    /,
) -> tuple[
    ctypes.Array[_TetPeriodicOrbit], ctypes.Array[_TetPeriodicVertexMember], list[object]
]:
    """Pack replacement orbits and the member ranges they own."""
    if not isinstance(replacement_orbits, tuple):
        raise TypeError("replacement_periodic_orbits must be a tuple.")
    replacement_orbit_descriptors = (_TetPeriodicOrbit * len(replacement_orbits))()
    replacement_orbit_members: list[TetMeshPeriodicMember] = []
    replacement_orbit_ids: set[int] = set()
    for row, orbit in enumerate(replacement_orbits):
        if not isinstance(orbit, TetMeshPeriodicOrbit) or not orbit.members:
            raise ValueError("Replacement periodic orbits require retained members.")
        orbit_id_value = _tet_mesh_uint64(orbit.orbit_id, "replacement periodic orbit ID")
        representative = _tet_mesh_uint64(
            orbit.representative_vertex_id,
            "replacement periodic representative vertex ID",
        )
        if (
            orbit_id_value == np.iinfo(np.uint64).max
            or orbit_id_value in replacement_orbit_ids
        ):
            raise ValueError(
                "Replacement periodic orbit IDs must be unique and nonreserved."
            )
        replacement_orbit_ids.add(orbit_id_value)
        local_member_ids = tuple(
            _tet_mesh_uint64(member.vertex_id, "replacement periodic member vertex ID")
            for member in orbit.members
        )
        local_member_id_set = set(local_member_ids)
        if (
            len(local_member_id_set) != len(local_member_ids)
            or representative not in local_member_id_set
        ):
            raise ValueError(
                "Replacement periodic members must uniquely contain their representative."
            )
        descriptor = replacement_orbit_descriptors[row]
        descriptor.id = orbit_id_value
        descriptor.representative_vertex_id = representative
        descriptor.member_offset = len(replacement_orbit_members)
        descriptor.member_count = len(orbit.members)
        replacement_orbit_members.extend(orbit.members)
    replacement_member_descriptors = (
        _TetPeriodicVertexMember * len(replacement_orbit_members)
    )()
    replacement_member_keepalive: list[object] = []
    for row, member in enumerate(replacement_orbit_members):
        replacement_member_descriptors[row].vertex_id = _tet_mesh_uint64(
            member.vertex_id, "replacement periodic member vertex ID"
        )
        member_winding = _periodic_integer_bank(
            member.winding,
            "replacement periodic member winding",
            np.dtype(np.int64),
            (3,),
        )
        member_isometry = _periodic_float_bank(
            member.representative_to_member,
            "replacement periodic member isometry",
            (3, 4),
        )
        for index, value in enumerate(member_winding.tolist()):
            replacement_member_descriptors[row].winding[index] = int(value)
        for index, value in enumerate(member_isometry.reshape(-1).tolist()):
            replacement_member_descriptors[row].representative_to_member[index] = float(
                value
            )
        replacement_member_keepalive.extend((member_winding, member_isometry))
    return (
        replacement_orbit_descriptors,
        replacement_member_descriptors,
        replacement_member_keepalive,
    )


def _replacement_periodic_cell_payload(
    replacement_cells: tuple[TetMeshPeriodicQuotientCell, ...],
    target_cell_map: TetMeshPeriodicEntityOrbitMap,
    target_cell_id_rows: dict[int, int],
    member_keepalive: list[object],
    /,
) -> tuple[ctypes.Array[_TetPeriodicQuotientCell], np.ndarray]:
    """Bind replacement cell descriptors to exact target lifted ancestry."""
    if not isinstance(replacement_cells, tuple):
        raise TypeError("replacement_quotient_cells must be a tuple.")
    replacement_cell_descriptors = (_TetPeriodicQuotientCell * len(replacement_cells))()
    replacement_lifted_ids: list[int] = []
    seen_replacement_lifted: set[int] = set()
    replacement_cell_ids: set[int] = set()
    target_expected_by_qrow: dict[int, set[int]] = {}
    if replacement_cells:
        target_lifted_arr = np.asarray(target_cell_map.lifted_entity_ids)
        target_to_q = np.asarray(target_cell_map.lifted_to_quotient)
        for lifted_val, qrow_val in zip(
            target_lifted_arr.tolist(), target_to_q.tolist(), strict=True
        ):
            target_expected_by_qrow.setdefault(int(qrow_val), set()).add(int(lifted_val))
    for row, cell in enumerate(replacement_cells):
        if (
            not isinstance(cell, TetMeshPeriodicQuotientCell)
            or not cell.lifted_cell_ids.size
        ):
            raise ValueError("Replacement quotient cells require lifted-cell ancestry.")
        orbit = _tet_mesh_uint64(cell.orbit_id, "replacement quotient orbit ID")
        identifier = _tet_mesh_uint64(cell.cell_id, "replacement quotient cell ID")
        if (
            orbit == np.iinfo(np.uint64).max
            or orbit not in target_cell_id_rows
            or identifier == np.iinfo(np.uint64).max
            or identifier in replacement_cell_ids
            or identifier not in target_cell_id_rows
        ):
            raise ValueError(
                "Replacement quotient group and cell IDs must belong to the target dim-3 entity bank."
            )
        replacement_cell_ids.add(identifier)
        vertices = _require_tet_mesh_global_ids(
            cell.representative_vertices, 4, "replacement representative cell vertices"
        )
        cell_winding = _periodic_integer_bank(
            cell.winding, "replacement quotient cell winding", np.dtype(np.int64), (4, 3)
        )
        lifted_raw = np.asarray(cell.lifted_cell_ids)
        if lifted_raw.ndim != 1:
            raise TypeError(
                "replacement quotient lifted-cell IDs must be one-dimensional."
            )
        lifted = _require_tet_mesh_global_ids(
            lifted_raw, lifted_raw.size, "replacement quotient lifted-cell IDs"
        )
        lifted_values = [int(value) for value in lifted.tolist()]
        if not seen_replacement_lifted.isdisjoint(lifted_values):
            raise ValueError(
                "Replacement lifted cells must belong to exactly one quotient cell."
            )
        target_row = target_cell_id_rows[identifier]
        expected_lifted = target_expected_by_qrow.get(target_row, set())
        if expected_lifted != set(lifted_values):
            raise ValueError(
                "Replacement quotient cell ancestry must match the target dim-3 map."
            )
        lifted_offset = len(replacement_lifted_ids)
        seen_replacement_lifted.update(lifted_values)
        replacement_lifted_ids.extend(lifted_values)
        descriptor = replacement_cell_descriptors[row]
        descriptor.orbit_id = orbit
        descriptor.id = identifier
        for index, value in enumerate(vertices.tolist()):
            descriptor.representative_vertices[index] = int(value)
        for index, value in enumerate(cell_winding.reshape(-1).tolist()):
            descriptor.winding[index] = int(value)
        descriptor.region = _int32_argument(cell.region, "replacement quotient region")
        descriptor.lifted_cell_offset = lifted_offset
        descriptor.lifted_cell_count = lifted.size
        member_keepalive.extend((vertices, cell_winding, lifted))
    replacement_lifted_bank = np.ascontiguousarray(
        replacement_lifted_ids, dtype=np.uint64
    )
    replacement_lifted_bank.setflags(write=False)
    return replacement_cell_descriptors, replacement_lifted_bank


def _tet_mesh_periodic_edit_payload(edit: TetMeshPeriodicEdit, /) -> _TetPeriodicPayload:
    if not isinstance(edit, TetMeshPeriodicEdit):
        raise TypeError("periodic must be a TetMeshPeriodicEdit.")
    if not isinstance(edit.target_identity_map, TetMeshPeriodicIdentityMap):
        raise TypeError("target_identity_map must be a TetMeshPeriodicIdentityMap.")
    target_identity, identity_keepalive = _periodic_identity_view(
        edit.target_identity_map
    )
    target_cell_map = edit.target_identity_map.entity_maps[3]
    target_cell_quotient_ids = np.asarray(
        target_cell_map.quotient_entity_ids, dtype=np.uint64
    )
    target_cell_id_rows = {
        int(identifier): row
        for row, identifier in enumerate(target_cell_quotient_ids.tolist())
    }
    removed_orbits_raw = np.asarray(edit.removed_periodic_orbit_ids)
    if removed_orbits_raw.ndim != 1:
        raise TypeError("removed_periodic_orbit_ids must be a one-dimensional bank.")
    removed_orbits = _require_tet_mesh_global_ids(
        removed_orbits_raw, removed_orbits_raw.size, "removed_periodic_orbit_ids"
    )
    removed_cells_raw = np.asarray(edit.removed_quotient_cell_ids)
    if removed_cells_raw.ndim != 1:
        raise TypeError("removed_quotient_cell_ids must be a one-dimensional bank.")
    removed_cells = _require_tet_mesh_global_ids(
        removed_cells_raw, removed_cells_raw.size, "removed_quotient_cell_ids"
    )
    if not isinstance(edit.periodic_members, tuple):
        raise TypeError("periodic_members must be a tuple of exact member records.")
    members = edit.periodic_members
    member_descriptors = (_TetPeriodicVertexMember * len(members))()
    member_keepalive: list[object] = []
    for row, member in enumerate(members):
        if not isinstance(member, TetMeshPeriodicMember):
            raise TypeError(
                "periodic_members must contain TetMeshPeriodicMember records."
            )
        member_descriptors[row].vertex_id = _tet_mesh_uint64(
            member.vertex_id, "periodic member vertex ID"
        )
        member_winding = _periodic_integer_bank(
            member.winding, "periodic member winding", np.dtype(np.int64), (3,)
        )
        member_isometry = _periodic_float_bank(
            member.representative_to_member, "periodic member isometry", (3, 4)
        )
        for index, value in enumerate(member_winding.tolist()):
            member_descriptors[row].winding[index] = int(value)
        for index, value in enumerate(member_isometry.reshape(-1).tolist()):
            member_descriptors[row].representative_to_member[index] = float(value)
        member_keepalive.extend((member_winding, member_isometry))

    (
        replacement_orbit_descriptors,
        replacement_member_descriptors,
        replacement_member_keepalive,
    ) = _replacement_periodic_orbit_payload(edit.replacement_periodic_orbits)
    replacement_cell_descriptors, replacement_lifted_bank = (
        _replacement_periodic_cell_payload(
            edit.replacement_quotient_cells,
            target_cell_map,
            target_cell_id_rows,
            member_keepalive,
        )
    )
    view = _TetPeriodicEditView()
    view.periodic_member_count = len(members)
    view.periodic_members = ctypes.cast(member_descriptors, _P) if members else None
    view.removed_periodic_orbit_count = removed_orbits.size
    view.removed_periodic_orbit_ids = _tet_mesh_pointer(removed_orbits)
    view.replacement_periodic_orbit_count = len(replacement_orbit_descriptors)
    view.replacement_periodic_orbits = (
        ctypes.cast(replacement_orbit_descriptors, _P)
        if replacement_orbit_descriptors
        else None
    )
    view.replacement_periodic_member_count = len(replacement_member_descriptors)
    view.replacement_periodic_members = (
        ctypes.cast(replacement_member_descriptors, _P)
        if replacement_member_descriptors
        else None
    )
    view.removed_quotient_cell_count = removed_cells.size
    view.removed_quotient_cell_ids = _tet_mesh_pointer(removed_cells)
    view.replacement_quotient_cell_count = len(replacement_cell_descriptors)
    view.replacement_quotient_cells = (
        ctypes.cast(replacement_cell_descriptors, _P)
        if replacement_cell_descriptors
        else None
    )
    view.replacement_quotient_lifted_count = replacement_lifted_bank.size
    view.replacement_quotient_lifted_cell_ids = _tet_mesh_pointer(replacement_lifted_bank)
    view.target_identity_map = ctypes.cast(ctypes.pointer(target_identity), _P)
    return _TetPeriodicPayload(
        view,
        (
            *identity_keepalive,
            removed_orbits,
            removed_cells,
            member_descriptors,
            *member_keepalive,
            replacement_orbit_descriptors,
            replacement_member_descriptors,
            *replacement_member_keepalive,
            replacement_cell_descriptors,
            replacement_lifted_bank,
            target_identity,
        ),
    )


def _periodic_entity_maps_from_buffers(
    entity_map_descriptors: ctypes.Array[_TetPeriodicEntityOrbitMap],
    entity_lifted_ids: np.ndarray,
    entity_quotient_ids: np.ndarray,
    entity_lifted_to_quotient: np.ndarray,
    entity_orientation_signs: np.ndarray,
    entity_winding_shifts: np.ndarray,
    entity_corner_permutations: np.ndarray,
    entity_representative_rows: np.ndarray,
    /,
) -> tuple[TetMeshPeriodicEntityOrbitMap, ...]:
    """Decode the four dimension-ordered maps and exhaust their flat banks."""
    entity_maps: list[TetMeshPeriodicEntityOrbitMap] = []
    lifted_cursor = quotient_cursor = winding_cursor = corner_cursor = (
        representative_cursor
    ) = 0
    for dimension, descriptor in enumerate(entity_map_descriptors):
        arity = int(descriptor.arity)
        rank = int(descriptor.rank)
        lifted_offset = int(descriptor.lifted_offset)
        lifted_count = int(descriptor.lifted_count)
        quotient_offset = int(descriptor.quotient_offset)
        quotient_count = int(descriptor.quotient_count)
        winding_offset = int(descriptor.winding_offset)
        corner_offset = int(descriptor.corner_permutation_offset)
        representative_offset = int(descriptor.representative_offset)
        if (
            int(descriptor.dimension) != dimension
            or arity <= 0
            or rank < 0
            or rank > 3
            or min(lifted_count, quotient_count) < 0
            or (
                lifted_offset,
                quotient_offset,
                winding_offset,
                corner_offset,
                representative_offset,
            )
            != (
                lifted_cursor,
                quotient_cursor,
                winding_cursor,
                corner_cursor,
                representative_cursor,
            )
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic entity-map descriptor"
            )
        lifted = _require_tet_mesh_global_ids(
            entity_lifted_ids[lifted_offset : lifted_offset + lifted_count],
            lifted_count,
            f"periodic entity map {dimension} lifted IDs",
        )
        quotient = _require_tet_mesh_global_ids(
            entity_quotient_ids[quotient_offset : quotient_offset + quotient_count],
            quotient_count,
            f"periodic entity map {dimension} quotient IDs",
        )
        lifted_to = _periodic_integer_bank(
            entity_lifted_to_quotient[lifted_offset : lifted_offset + lifted_count],
            f"periodic entity map {dimension} lifted-to-quotient rows",
            np.dtype(np.int32),
            (lifted_count,),
        )
        orientations = _periodic_integer_bank(
            entity_orientation_signs[lifted_offset : lifted_offset + lifted_count],
            f"periodic entity map {dimension} orientation signs",
            np.dtype(np.int32),
            (lifted_count,),
        )
        winding = _periodic_integer_bank(
            entity_winding_shifts[
                winding_offset : winding_offset + lifted_count * rank
            ].reshape((lifted_count, rank)),
            f"periodic entity map {dimension} winding shifts",
            np.dtype(np.int64),
            (lifted_count, rank),
        )
        corners = _periodic_integer_bank(
            entity_corner_permutations[
                corner_offset : corner_offset + lifted_count * arity
            ].reshape((lifted_count, arity)),
            f"periodic entity map {dimension} corner permutations",
            np.dtype(np.int32),
            (lifted_count, arity),
        )
        representatives = _periodic_integer_bank(
            entity_representative_rows[
                representative_offset : representative_offset + quotient_count
            ],
            f"periodic entity map {dimension} representatives",
            np.dtype(np.int32),
            (quotient_count,),
        )
        if (
            (
                lifted_count
                and (np.any(lifted_to < 0) or np.any(lifted_to >= quotient_count))
            )
            or np.any(~np.isin(orientations, (-1, 1)))
            or (
                quotient_count
                and (
                    np.any(representatives < 0) or np.any(representatives >= lifted_count)
                )
            )
            or (
                quotient_count
                and not np.array_equal(
                    lifted_to[representatives], np.arange(quotient_count)
                )
            )
            or any(
                not np.array_equal(np.sort(row), np.arange(arity, dtype=np.int32))
                for row in corners
            )
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic entity-map rows"
            )
        entity_maps.append(
            TetMeshPeriodicEntityOrbitMap(
                dimension,
                arity,
                rank,
                lifted,
                quotient,
                lifted_to,
                orientations,
                winding,
                corners,
                representatives,
            )
        )
        lifted_cursor += lifted_count
        quotient_cursor += quotient_count
        winding_cursor += lifted_count * rank
        corner_cursor += lifted_count * arity
        representative_cursor += quotient_count
    if (
        lifted_cursor,
        quotient_cursor,
        winding_cursor,
        corner_cursor,
        representative_cursor,
    ) != (
        entity_lifted_ids.size,
        entity_quotient_ids.size,
        entity_winding_shifts.size,
        entity_corner_permutations.size,
        entity_representative_rows.size,
    ):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "periodic entity-map banks are not exhausted"
        )
    return tuple(entity_maps)


def _periodic_vertex_orbits_from_buffers(
    orbit_descriptors: ctypes.Array[_TetPeriodicOrbit],
    member_descriptors: ctypes.Array[_TetPeriodicVertexMember],
    /,
) -> tuple[TetMeshPeriodicOrbit, ...]:
    """Decode each vertex orbit and validate exclusive ownership of members."""
    members_seen = np.zeros((len(member_descriptors),), dtype=np.bool_)
    seen_vertex_ids: set[int] = set()
    orbits: list[TetMeshPeriodicOrbit] = []
    seen_orbit_ids: set[int] = set()
    for descriptor in orbit_descriptors:
        orbit_id = _tet_mesh_uint64(descriptor.id, "periodic orbit ID")
        representative_id = _tet_mesh_uint64(
            descriptor.representative_vertex_id,
            "periodic representative vertex ID",
        )
        offset, count = int(descriptor.member_offset), int(descriptor.member_count)
        if (
            orbit_id == np.iinfo(np.uint64).max
            or orbit_id in seen_orbit_ids
            or count <= 0
            or offset < 0
            or offset + count > len(member_descriptors)
            or np.any(members_seen[offset : offset + count])
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic vertex orbit descriptor"
            )
        seen_orbit_ids.add(orbit_id)
        members_seen[offset : offset + count] = True
        members: list[TetMeshPeriodicMember] = []
        member_ids: set[int] = set()
        for member_descriptor in member_descriptors[offset : offset + count]:
            vertex_id = _tet_mesh_uint64(
                member_descriptor.vertex_id, "periodic member vertex ID"
            )
            if (
                vertex_id == np.iinfo(np.uint64).max
                or vertex_id in seen_vertex_ids
                or vertex_id in member_ids
            ):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "periodic vertex belongs to multiple orbits",
                )
            member_ids.add(vertex_id)
            winding = _periodic_integer_bank(
                np.asarray(member_descriptor.winding, dtype=np.int64),
                "periodic member winding",
                np.dtype(np.int64),
                (3,),
            )
            isometry = _periodic_float_bank(
                np.asarray(
                    member_descriptor.representative_to_member, dtype=np.float64
                ).reshape((3, 4)),
                "periodic member isometry",
                (3, 4),
            )
            members.append(TetMeshPeriodicMember(vertex_id, winding, isometry))
        if representative_id not in member_ids:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "periodic orbit omits its representative vertex",
            )
        seen_vertex_ids.update(member_ids)
        orbits.append(TetMeshPeriodicOrbit(orbit_id, representative_id, tuple(members)))
    if members_seen.size and not np.all(members_seen):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "periodic vertex orbit bank is not exhausted"
        )
    return tuple(orbits)


def _periodic_quotient_cells_from_buffers(
    quotient_descriptors: ctypes.Array[_TetPeriodicQuotientCell],
    quotient_lifted_ids: np.ndarray,
    dim3_map: TetMeshPeriodicEntityOrbitMap,
    /,
) -> tuple[TetMeshPeriodicQuotientCell, ...]:
    """Reconstruct cells and check full coverage of the dim-3 identity map."""
    quotient_seen = np.zeros((quotient_lifted_ids.size,), dtype=np.bool_)
    quotient_cells: list[TetMeshPeriodicQuotientCell] = []
    seen_qcell_ids: set[int] = set()
    qrow_by_id = {
        int(identifier): row
        for row, identifier in enumerate(dim3_map.quotient_entity_ids.tolist())
    }
    for descriptor in quotient_descriptors:
        group_id = _tet_mesh_uint64(descriptor.orbit_id, "periodic quotient group ID")
        cell_id = _tet_mesh_uint64(descriptor.id, "periodic quotient cell ID")
        offset, count = (
            int(descriptor.lifted_cell_offset),
            int(descriptor.lifted_cell_count),
        )
        if (
            group_id == np.iinfo(np.uint64).max
            or cell_id == np.iinfo(np.uint64).max
            or cell_id in seen_qcell_ids
            or cell_id not in qrow_by_id
            or group_id not in qrow_by_id
            or count <= 0
            or offset < 0
            or offset + count > quotient_lifted_ids.size
            or np.any(quotient_seen[offset : offset + count])
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic quotient-cell descriptor"
            )
        seen_qcell_ids.add(cell_id)
        quotient_seen[offset : offset + count] = True
        vertices = _require_tet_mesh_global_ids(
            np.asarray(descriptor.representative_vertices, dtype=np.uint64),
            4,
            "periodic quotient representative vertices",
        )
        lifted = _require_tet_mesh_global_ids(
            quotient_lifted_ids[offset : offset + count],
            count,
            "periodic quotient lifted cell IDs",
        )
        winding = _periodic_integer_bank(
            np.asarray(descriptor.winding, dtype=np.int64).reshape((4, 3)),
            "periodic quotient winding",
            np.dtype(np.int64),
            (4, 3),
        )
        quotient_cells.append(
            TetMeshPeriodicQuotientCell(
                group_id,
                cell_id,
                vertices,
                winding,
                int(descriptor.region),
                lifted,
            )
        )
        qrow = qrow_by_id[cell_id]
        expected_lifted = set(
            int(value)
            for value in dim3_map.lifted_entity_ids[
                dim3_map.lifted_to_quotient == qrow
            ].tolist()
        )
        if expected_lifted != set(int(value) for value in lifted.tolist()):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "periodic dim-3 map does not match quotient-cell lifted ancestry",
            )
    if quotient_seen.size and not np.all(quotient_seen):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "periodic quotient lifted-cell bank is not exhausted",
        )
    if seen_qcell_ids != set(qrow_by_id):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR,
            "periodic quotient cells do not cover the dim-3 entity map",
        )
    return tuple(quotient_cells)


def _periodic_snapshot_from_buffers(
    identity_strings: tuple[str, str, str, str, str, str] | None,
    orbit_descriptors: ctypes.Array[_TetPeriodicOrbit],
    member_descriptors: ctypes.Array[_TetPeriodicVertexMember],
    quotient_descriptors: ctypes.Array[_TetPeriodicQuotientCell],
    quotient_lifted_ids: np.ndarray,
    entity_map_descriptors: ctypes.Array[_TetPeriodicEntityOrbitMap],
    entity_lifted_ids: np.ndarray,
    entity_quotient_ids: np.ndarray,
    entity_lifted_to_quotient: np.ndarray,
    entity_orientation_signs: np.ndarray,
    entity_winding_shifts: np.ndarray,
    entity_corner_permutations: np.ndarray,
    entity_representative_rows: np.ndarray,
    /,
) -> TetMeshPeriodicSnapshot | None:
    descriptor_banks = (
        orbit_descriptors,
        member_descriptors,
        quotient_descriptors,
        entity_map_descriptors,
    )
    array_banks = (
        quotient_lifted_ids,
        entity_lifted_ids,
        entity_quotient_ids,
        entity_lifted_to_quotient,
        entity_orientation_signs,
        entity_winding_shifts,
        entity_corner_permutations,
        entity_representative_rows,
    )
    if identity_strings is None:
        if any(len(bank) for bank in descriptor_banks) or any(
            bank.size for bank in array_banks
        ):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "unbound periodic identity has nonempty snapshot banks",
            )
        return None
    if len(identity_strings) != 6 or len(entity_map_descriptors) != 4:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, "invalid periodic identity map extent"
        )
    source_mesh_id = canonical_identifier(identity_strings[0], "source_mesh_id")
    source_topology_id = canonical_identifier(identity_strings[1], "source_topology_id")
    lifted_topology_id = canonical_identifier(identity_strings[2], "lifted_topology_id")
    periodic_topology_id = canonical_identifier(
        identity_strings[3], "periodic_topology_id"
    )
    cell_entity_set_id = canonical_identifier(identity_strings[4], "cell_entity_set_id")
    edge_entity_set_id = canonical_identifier(identity_strings[5], "edge_entity_set_id")
    entity_maps = _periodic_entity_maps_from_buffers(
        entity_map_descriptors,
        entity_lifted_ids,
        entity_quotient_ids,
        entity_lifted_to_quotient,
        entity_orientation_signs,
        entity_winding_shifts,
        entity_corner_permutations,
        entity_representative_rows,
    )
    identity_map = TetMeshPeriodicIdentityMap(
        source_mesh_id,
        source_topology_id,
        lifted_topology_id,
        periodic_topology_id,
        cell_entity_set_id,
        edge_entity_set_id,
        entity_maps,
    )

    orbits = _periodic_vertex_orbits_from_buffers(orbit_descriptors, member_descriptors)
    quotient_cells = _periodic_quotient_cells_from_buffers(
        quotient_descriptors, quotient_lifted_ids, entity_maps[3]
    )
    return TetMeshPeriodicSnapshot(identity_map, orbits, quotient_cells)


register_signatures(
    {
        "phx_mc_periodic_delaunay": (_I32, (_I32, _I64, _P, _P, _P, _P, _F64, _P)),
        "phx_mc_periodic_cell_count": (_I64, (_P,)),
        "phx_mc_periodic_copy_cells": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_periodic_free": (None, (_P,)),
        "phx_mc_periodic_delaunay_local": (
            _I32,
            (ctypes.POINTER(_PeriodicLocalDelaunayRequest),),
        ),
        "phx_mc_periodic_local_delaunay_sizes": (_I32, (_P, _P, _P)),
        "phx_mc_periodic_local_delaunay_copy": (
            _I32,
            (_P, _I64, *(_P,) * 9),
        ),
        "phx_mc_periodic_local_delaunay_owner_bounds": (
            _I32,
            (_P, _P, _P, _P),
        ),
        "phx_mc_periodic_local_delaunay_free": (None, (_P,)),
        "phx_mc_periodic_owner_support_query": (
            _I32,
            (ctypes.POINTER(_PeriodicSupportQueryRequest),),
        ),
        "phx_mc_periodic_support_query_sizes": (_I32, (_P, _P, _P)),
        "phx_mc_periodic_support_query_copy_hits": (
            _I32,
            (_P, _I64, _P, _P, _P, _P),
        ),
        "phx_mc_periodic_support_query_free": (None, (_P,)),
        "phx_mc_periodic_refine_2d": (
            _I32,
            (ctypes.POINTER(_PeriodicRefinementInput), _P),
        ),
        "phx_mc_periodic_refinement_sizes": (_I32, (_P, _P)),
        "phx_mc_periodic_refinement_copy_points": (_I32, (_P, _I64, _P)),
        "phx_mc_periodic_refinement_copy_cells": (_I32, (_P, _I64, _P, _P)),
        "phx_mc_periodic_refinement_free": (None, (_P,)),
    }
)
