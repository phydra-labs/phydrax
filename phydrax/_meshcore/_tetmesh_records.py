#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tetrahedral mesh records, ctypes request structs, and array preparation helpers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, final, NamedTuple

import numpy as np

from .._validation import finite_real_scalar
from ._interval import (
    _interval_box_program,
    _IntervalBoxProgram,
    IntervalBoxProgram,
    IntervalBranchProgram,
)
from ._periodic import TetMeshPeriodicEdit, TetMeshPeriodicSnapshot
from ._runtime import (
    _F64,
    _I32,
    _I64,
    _int32_argument,
    _native_integer_array,
    _P,
    _points,
    _raise_for_call,
    _tet_mesh_identity_pointer,
    _tet_mesh_pointer,
    _U64,
    MeshcoreError,
    MeshcoreLibrary,
    MeshcoreStatus,
)


PHX_MC_TET_MESH_SNAPSHOT_SIZES = 19
DEFAULT_RING_WORKSPACE_BYTES = 64 * 1024 * 1024


class _TetMeshImplicitFacetRefusal(ctypes.Structure):
    _fields_ = (
        ("refused", _I32),
        ("generation", _U64),
        ("facet_id", _U64),
        ("facet_source", _I32),
        ("orientation", _I32),
        ("vertex_ids", _U64 * 3),
        ("points", _F64 * 9),
        ("transversality_refusals", _I64),
        ("distance_refusals", _I64),
        ("status", _I32),
        ("has_distance_barycentric", _I32),
        ("distance_barycentric", _F64 * 3),
    )


class _TetImplicitSource(ctypes.Structure):
    _fields_ = (
        ("value", _IntervalBoxProgram),
        ("gradient", _IntervalBoxProgram),
        ("value_events", _P),
        ("value_event_count", _I64),
        ("groups", _P),
        ("group_count", _I64),
        ("tolerance", _F64),
        ("orientation", _I32),
        ("source_id", _P),
        ("source_id_length", _I64),
        ("source_revision", _P),
        ("source_revision_length", _I64),
        ("binding_id", _P),
        ("binding_id_length", _I64),
        ("frame_id", _P),
        ("frame_id_length", _I64),
        ("transversality_refusals", _I64),
        ("distance_refusals", _I64),
    )


class _TetPlaneRefusal(ctypes.Structure):
    _fields_ = (
        ("refused", _I32),
        ("face_row", _I32),
        ("vertex", _I64),
        ("parameters", ctypes.c_double * 2),
        ("deviation", ctypes.c_double),
        ("tolerance", ctypes.c_double),
    )


class _TetMeshCreateRequest(ctypes.Structure):
    _fields_ = (
        ("point_count", _I64),
        ("points", _P),
        ("vertex_ids", _P),
        ("tetrahedron_count", _I64),
        ("tetrahedra", _P),
        ("tetrahedron_regions", _P),
        ("cell_ids", _P),
        ("face_count", _I64),
        ("faces", _P),
        ("face_sources", _P),
        ("face_orientations", _P),
        ("facet_ids", _P),
        ("segment_count", _I64),
        ("segments", _P),
        ("segment_sources", _P),
        ("segment_ids", _P),
        ("protection_radii", _P),
        ("protected_vertices", _P),
        ("initial_vertex_sizes", _P),
        ("source_point_count", _I64),
        ("source_points", _P),
        ("source_face_count", _I64),
        ("source_faces", _P),
        ("source_face_groups", _P),
        ("source_face_ids", _P),
        ("source_face_tolerances", _P),
        ("source_segment_count", _I64),
        ("source_segments", _P),
        ("source_segment_groups", _P),
        ("source_segment_ids", _P),
        ("source_segment_tolerances", _P),
        ("source_face_planes", _P),
        ("source_face_plane_tolerances", _P),
        ("witness_strata", _P),
        ("witness_entities", _P),
        ("witness_parameters", _P),
        ("witness_deviations", _P),
        ("boundary_policy", _I32),
        ("identity_bound", _I32),
        ("source_id", _P),
        ("source_id_length", _I64),
        ("source_revision", _P),
        ("source_revision_length", _I64),
        ("source_map_id", _P),
        ("source_map_id_length", _I64),
        ("frame_id", _P),
        ("frame_id_length", _I64),
        ("periodic_state", _P),
        ("plane_refusal", _P),
        ("result", _P),
    )


class _TetMeshSnapshotRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_capacity", _I64),
        ("cell_capacity", _I64),
        ("facet_capacity", _I64),
        ("segment_capacity", _I64),
        ("source_point_capacity", _I64),
        ("source_face_capacity", _I64),
        ("source_segment_capacity", _I64),
        ("periodic_orbit_capacity", _I64),
        ("periodic_member_capacity", _I64),
        ("periodic_quotient_cell_capacity", _I64),
        ("periodic_quotient_lifted_capacity", _I64),
        ("periodic_entity_map_capacity", _I64),
        ("periodic_entity_lifted_capacity", _I64),
        ("periodic_entity_quotient_capacity", _I64),
        ("periodic_entity_winding_capacity", _I64),
        ("periodic_entity_corner_capacity", _I64),
        ("periodic_entity_representative_capacity", _I64),
        ("vertex_ancestry_capacity", _I64),
        ("cell_ancestor_capacity", _I64),
        ("vertex_ids", _P),
        ("points", _P),
        ("vertex_size_targets", _P),
        ("witness_strata", _P),
        ("witness_entities", _P),
        ("witness_parameters", _P),
        ("witness_deviations", _P),
        ("vertex_dimensions", _P),
        ("protection_radii", _P),
        ("protected_vertices", _P),
        ("vertex_edge_witness_present", _P),
        ("vertex_edge_witness_endpoints", _P),
        ("vertex_edge_parameters", _P),
        ("vertex_ancestry_offsets", _P),
        ("vertex_ancestor_ids", _P),
        ("vertex_ancestor_winding", _P),
        ("vertex_ancestry_weights", _P),
        ("periodic_orbits", _P),
        ("periodic_members", _P),
        ("periodic_quotient_cells", _P),
        ("periodic_quotient_lifted_cell_ids", _P),
        ("periodic_entity_maps", _P),
        ("periodic_entity_lifted_ids", _P),
        ("periodic_entity_quotient_ids", _P),
        ("periodic_entity_lifted_to_quotient", _P),
        ("periodic_entity_orientation_signs", _P),
        ("periodic_entity_winding_shifts", _P),
        ("periodic_entity_corner_permutations", _P),
        ("periodic_entity_representative_rows", _P),
        ("cell_ancestry_offsets", _P),
        ("cell_ancestor_ids", _P),
        ("cell_ancestry_edit_kinds", _P),
        ("cell_ids", _P),
        ("cell_vertex_rows", _P),
        ("cell_regions", _P),
        ("cell_size_targets", _P),
        ("facet_ids", _P),
        ("facet_vertex_rows", _P),
        ("facet_sources", _P),
        ("facet_orientations", _P),
        ("protected_facets", _P),
        ("segment_ids", _P),
        ("segment_vertex_rows", _P),
        ("segment_sources", _P),
        ("protected_segments", _P),
        ("source_points", _P),
        ("source_faces", _P),
        ("source_face_groups", _P),
        ("source_face_ids", _P),
        ("source_face_tolerances", _P),
        ("source_segments", _P),
        ("source_segment_groups", _P),
        ("source_segment_tolerances", _P),
        ("source_segment_ids", _P),
        ("source_face_planes", _P),
        ("source_face_plane_tolerances", _P),
        ("generation", _P),
    )


class _TetMeshEditRequest(ctypes.Structure):
    _fields_ = (
        ("expected_generation", _U64),
        ("identity_bound", _I32),
        ("source_id", _P),
        ("source_id_length", _I64),
        ("source_revision", _P),
        ("source_revision_length", _I64),
        ("source_map_id", _P),
        ("source_map_id_length", _I64),
        ("frame_id", _P),
        ("frame_id_length", _I64),
        ("periodic", _P),
        ("kind", _I32),
        ("collapse_pair_count", _I64),
        ("collapse_removed_ids", _P),
        ("collapse_survivor_ids", _P),
        ("split_edge_count", _I64),
        ("split_edges", _P),
        ("removed_vertex_count", _I64),
        ("removed_vertex_ids", _P),
        ("removed_cell_count", _I64),
        ("removed_cell_ids", _P),
        ("changed_vertex_count", _I64),
        ("changed_vertex_ids", _P),
        ("changed_vertex_points", _P),
        ("changed_witness_strata", _P),
        ("changed_witness_entities", _P),
        ("changed_witness_parameters", _P),
        ("changed_witness_deviations", _P),
        ("changed_protection_radii", _P),
        ("changed_protected_vertices", _P),
        ("changed_edge_witness_present", _P),
        ("changed_edge_witness_endpoints", _P),
        ("changed_edge_parameters", _P),
        ("changed_vertex_ancestry_count", _I64),
        ("changed_vertex_ancestry_offsets", _P),
        ("changed_vertex_ancestor_ids", _P),
        ("changed_vertex_ancestor_winding", _P),
        ("changed_vertex_ancestry_weights", _P),
        ("replacement_cell_count", _I64),
        ("replacement_cell_ids", _P),
        ("replacement_cell_vertices", _P),
        ("replacement_cell_facet_sources", _P),
        ("replacement_regions", _P),
        ("removed_facet_count", _I64),
        ("replacement_cell_ancestry_count", _I64),
        ("replacement_cell_ancestry_offsets", _P),
        ("replacement_cell_ancestor_ids", _P),
        ("removed_facet_ids", _P),
        ("replacement_facet_count", _I64),
        ("replacement_facet_ids", _P),
        ("replacement_facet_vertices", _P),
        ("replacement_facet_sources", _P),
        ("replacement_facet_orientations", _P),
        ("replacement_protected_facets", _P),
        ("removed_segment_count", _I64),
        ("removed_segment_ids", _P),
        ("replacement_segment_count", _I64),
        ("replacement_segment_ids", _P),
        ("replacement_segment_vertices", _P),
        ("replacement_segment_sources", _P),
        ("replacement_protected_segments", _P),
    )


class _MetricAdaptRequest(ctypes.Structure):
    _fields_ = (
        ("source_count", _I64),
        ("source_points", _P),
        ("source_metrics", _P),
        ("source_logarithms", _P),
        ("source_vertex_ids", _P),
        ("source_cell_count", _I64),
        ("source_cells", _P),
        ("vertex_count", _I64),
        ("vertex_ids", _P),
        ("stencil_offsets", _P),
        ("stencil_rows", _P),
        ("stencil_weights", _P),
        ("vertex_target_ids", _P),
        ("cell_count", _I64),
        ("cell_ids", _P),
        ("cell_blocks", _P),
        ("cell_target_ids", _P),
        ("ancestry_offsets", _P),
        ("ancestry_ids", _P),
        ("ancestry_kinds", _P),
        ("protected_edge_count", _I64),
        ("protected_edges", _P),
        ("next_vertex_id", _U64),
        ("next_cell_id", _U64),
        ("next_target_vertex", _U64),
        ("next_target_cell", _U64),
        ("lower", ctypes.c_double),
        ("topology_operations", _I32),
        ("relocation", _I32),
        ("exact_source", _P),
    )


class _MetricAdaptationOutput(ctypes.Structure):
    _fields_ = (
        ("status", _P),
        ("passes", _P),
        ("counters", _P),
        ("vertex_ids", _P),
        ("vertex_target_ids", _P),
        ("stencil_offsets", _P),
        ("stencil_rows", _P),
        ("stencil_weights", _P),
        ("metrics", _P),
        ("cell_ids", _P),
        ("cell_target_ids", _P),
        ("cell_blocks", _P),
        ("ancestry_offsets", _P),
        ("ancestry_ids", _P),
        ("ancestry_kinds", _P),
        ("cell_relocated", _P),
        ("vertex_relation_sources", _P),
        ("vertex_relation_targets", _P),
        ("vertex_relation_kinds", _P),
        ("unrepresentable_edges", _P),
    )


class TetMeshEditKind(IntEnum):
    SPLIT = 0
    COLLAPSE = 1
    FLIP23 = 2
    FLIP32 = 3
    RECONNECT = 4
    RELOCATE = 5
    REFINE_CELL = 6
    RETRIANGULATE = 7


class TetMeshEditStatus(IntEnum):
    APPLIED = 0
    REJECTED_TOPOLOGY = 1
    REJECTED_PROTECTED = 2
    INVALID_GEOMETRY = 3
    UNCERTAIN_PREDICATE = 4
    STALE_GENERATION = 5
    ALLOCATION_FAILURE = 6
    INDEX_OVERFLOW = 7
    WORKSPACE_REFUSED = 8


class TetMeshSourceComplex(NamedTuple):
    """Persistent source banks whose witnesses index canonical rows.

    Stratum 1 entities index ``segments``; strata 2 and 3 entities index
    ``faces``. ``face_planes`` declares an exact plane per face row (origin,
    first axis, second axis; an all-NaN row is undeclared; every row of a face
    group declares the same plane or none) with ``face_plane_tolerances``. A
    stratum-3 witness is the point ``origin + s * first_axis + t * second_axis``
    of its row's declared plane, ``(s, t)`` its parameters.
    """

    points: np.ndarray
    faces: np.ndarray
    face_group_rows: np.ndarray
    face_tolerances: np.ndarray
    segments: np.ndarray
    segment_group_rows: np.ndarray
    segment_tolerances: np.ndarray
    witness_strata: np.ndarray
    witness_entities: np.ndarray
    witness_parameters: np.ndarray
    face_ids: np.ndarray
    segment_ids: np.ndarray
    face_planes: np.ndarray
    face_plane_tolerances: np.ndarray


class TetMeshIdentity(NamedTuple):
    generation: int
    identity_bound: bool
    source_id: str
    source_revision: str
    source_map_id: str
    frame_id: str


class TetMeshImplicitFacetRefusal(NamedTuple):
    """Actual implicit-facet predicate refusal for the latest edit attempt."""

    identity: TetMeshIdentity
    facet_id: int
    facet_source: int
    orientation: int
    vertex_ids: np.ndarray
    points: np.ndarray
    transversality_refusals: int
    distance_refusals: int
    status: TetMeshEditStatus
    distance_barycentric: np.ndarray | None


class TetMeshArrays(NamedTuple):
    points: np.ndarray
    vertex_size_targets: np.ndarray
    tetrahedra: np.ndarray
    tetrahedron_regions: np.ndarray
    cell_size_targets: np.ndarray
    faces: np.ndarray
    face_sources: np.ndarray
    segments: np.ndarray
    segment_sources: np.ndarray
    vertex_dimensions: np.ndarray
    protection_radii: np.ndarray
    protected_vertices: np.ndarray
    vertex_edge_witness_present: np.ndarray
    vertex_edge_witness_endpoints: np.ndarray
    vertex_edge_parameters: np.ndarray
    vertex_ids: np.ndarray
    cell_ids: np.ndarray
    facet_ids: np.ndarray
    facet_orientations: np.ndarray
    protected_facets: np.ndarray
    segment_ids: np.ndarray
    protected_segments: np.ndarray
    source_points: np.ndarray
    source_faces: np.ndarray
    source_face_group_rows: np.ndarray
    source_face_ids: np.ndarray
    source_face_tolerances: np.ndarray
    source_segments: np.ndarray
    source_segment_group_rows: np.ndarray
    source_segment_ids: np.ndarray
    source_segment_tolerances: np.ndarray
    source_face_planes: np.ndarray
    source_face_plane_tolerances: np.ndarray
    witness_strata: np.ndarray
    witness_entities: np.ndarray
    witness_parameters: np.ndarray
    witness_deviations: np.ndarray
    generation: int
    identity_bound: bool
    source_id: str
    source_revision: str
    source_map_id: str
    frame_id: str
    vertex_ancestry_offsets: np.ndarray
    vertex_ancestor_ids: np.ndarray
    vertex_ancestor_winding: np.ndarray
    vertex_ancestry_weights: np.ndarray
    cell_ancestry_offsets: np.ndarray
    cell_ancestor_ids: np.ndarray
    cell_ancestry_edit_kinds: np.ndarray
    periodic: TetMeshPeriodicSnapshot | None
    implicit_source: TetMeshImplicitSnapshot | None


class TetMeshSourceEvidence(NamedTuple):
    requested_bound: float
    achieved_bound: float
    witness_strata: np.ndarray
    witness_entities: np.ndarray
    witness_parameters: np.ndarray
    witness_deviations: np.ndarray


class TetMeshPlaneRecords(NamedTuple):
    """One row per (vertex, declared face group) incidence of the constrained facets.

    ``face_rows`` is the group's first source face row, ``parameters`` the
    correctly rounded parameters of the carrier's orthogonal projection onto
    the declared plane, ``deviations`` an outward bound of its distance to it.
    """

    vertex_ids: np.ndarray
    face_rows: np.ndarray
    parameters: np.ndarray
    deviations: np.ndarray


class TetMeshPlaneRefusal(MeshcoreError):
    """A boundary vertex refused its facet's declared exact plane.

    The plane neither meets the closed rounding box of the vertex carrier nor
    lies within the declared tolerance of it: ``vertex`` is the input vertex
    row, ``face_row`` the plane's source face row, ``parameters`` and
    ``deviation`` the carrier's record on the plane.
    """

    def __init__(
        self,
        status: MeshcoreStatus,
        vertex: int,
        face_row: int,
        parameters: tuple[float, float],
        deviation: float,
        tolerance: float,
        /,
    ) -> None:
        super().__init__(
            status,
            f"declared plane of source face row {face_row} refused vertex {vertex} "
            f"(deviation {deviation!r} > tolerance {tolerance!r})",
        )
        self.vertex = vertex
        self.face_row = face_row
        self.parameters = parameters
        self.deviation = deviation
        self.tolerance = tolerance


class TetMeshUnmetReason(IntEnum):
    # Refinement: the circumcenter lies beyond a fixed face. Improvement: a
    # radius-edge residual on a constrained face whose own triangle already
    # exceeds the bound, so no tetrahedron on that face can meet it.
    FIXED_BOUNDARY = 0
    PROTECTED = 1
    NONREPRESENTABLE = 2
    REFUSED = 3
    NO_IMPROVEMENT = 4
    # Conforming refinement left the cell: the boundary split it required lies
    # in the protected region of an acute input feature (segments, or a segment
    # and a facet, meeting below 90 degrees, or facets meeting at a dihedral
    # angle below 90 degrees through the domain).
    INPUT_ANGLE = 5


# Apex vertex ID of an unmet row without INPUT_ANGLE evidence.
TET_MESH_UNMET_NO_APEX = np.iinfo(np.uint64).max


# Facet ID of an unmet row without a forcing constrained facet.
TET_MESH_UNMET_NO_FACET = np.iinfo(np.uint64).max


class TetMeshUnmet(NamedTuple):
    cell_ids: np.ndarray
    criteria: np.ndarray
    reasons: np.ndarray
    values: np.ndarray
    # INPUT_ANGLE rows: the acute feature's apex vertex ID (a ridge's first
    # endpoint) and angle in degrees; TET_MESH_UNMET_NO_APEX and NaN otherwise.
    apex_vertex_ids: np.ndarray
    apex_angles: np.ndarray
    # Improvement FIXED_BOUNDARY radius-edge rows: the constrained facet whose
    # own triangle radius-edge ratio (at most the cell's) exceeds the bound;
    # TET_MESH_UNMET_NO_FACET and NaN otherwise.
    facet_ids: np.ndarray
    facet_ratios: np.ndarray


class TetMeshQuality(NamedTuple):
    """Read-only final quality residuals bound to a mesh source and generation."""

    identity: TetMeshIdentity
    cell_ids: np.ndarray
    criteria: np.ndarray
    reasons: np.ndarray
    values: np.ndarray


class TetMeshCandidateQuality(NamedTuple):
    """Quality of a separate candidate, bound to its payload and native history."""

    historical_identity: TetMeshIdentity
    candidate_id: str
    cell_ids: np.ndarray
    criteria: np.ndarray
    reasons: np.ndarray
    values: np.ndarray


class TetMeshRun(NamedTuple):
    edit_status: TetMeshEditStatus
    status: MeshcoreStatus
    inserted_vertices: int
    collapsed_vertices: int
    relocated_vertices: int
    unmet_cells: int
    # Improvement scores are floored to multiples of this quantum (2^-20), the
    # acceptance grid that bounds accepted edits; None for refinement runs.
    score_quantum: float | None = None
    required_ring_workspace_bytes: int = 0
    max_ring_workspace_bytes: int | None = None

    def require_ring_budget(self) -> None:
        if self.edit_status is TetMeshEditStatus.WORKSPACE_REFUSED:
            raise MeshcoreError(
                self.status,
                f"Edge-ring reconnection requires {self.required_ring_workspace_bytes} bytes; budget {self.max_ring_workspace_bytes}.",
            )


@dataclass(frozen=True, slots=True)
class TetMeshEdit:
    kind: TetMeshEditKind
    expected_generation: int
    source_id: str | None = None
    source_revision: str | None = None
    source_map_id: str | None = None
    frame_id: str | None = None
    collapse_pairs: object | None = None
    split_edges: object | None = None
    removed_vertex_ids: object | None = None
    removed_cell_ids: object | None = None
    changed_vertex_ids: object | None = None
    changed_vertex_points: object | None = None
    changed_witness_strata: object | None = None
    changed_witness_entities: object | None = None
    changed_witness_parameters: object | None = None
    changed_witness_deviations: object | None = None
    changed_protection_radii: object | None = None
    changed_protected_vertices: object | None = None
    changed_edge_witness_present: object | None = None
    changed_edge_witness_endpoints: object | None = None
    changed_edge_parameters: object | None = None
    changed_vertex_ancestry_offsets: object | None = None
    changed_vertex_ancestor_ids: object | None = None
    changed_vertex_ancestor_winding: object | None = None
    changed_vertex_ancestry_weights: object | None = None
    replacement_cell_ancestry_offsets: object | None = None
    replacement_cell_ancestor_ids: object | None = None
    replacement_cell_ids: object | None = None
    replacement_cell_vertices: object | None = None
    replacement_cell_facet_sources: object | None = None
    replacement_regions: object | None = None
    removed_facet_ids: object | None = None
    replacement_facet_ids: object | None = None
    replacement_facet_vertices: object | None = None
    replacement_facet_sources: object | None = None
    replacement_facet_orientations: object | None = None
    replacement_protected_facets: object | None = None
    removed_segment_ids: object | None = None
    replacement_segment_ids: object | None = None
    replacement_segment_vertices: object | None = None
    replacement_segment_sources: object | None = None
    replacement_protected_segments: object | None = None
    periodic: TetMeshPeriodicEdit | None = None


class TetMeshImplicitSource(NamedTuple):
    """Source-bound native interval programs and exterior facet group rows.

    ``value`` carries f's branch-evidence events: every enclosure a facet
    admission reads is over a box on which they report f continuous (else the
    facet is refused), and transversality also requires f smooth there.
    """

    value: IntervalBranchProgram
    gradient: IntervalBoxProgram
    group_rows: np.ndarray
    tolerance: float
    orientation: int
    source_id: str
    source_revision: str
    binding_id: str
    frame_id: str


class TetMeshImplicitSnapshot(NamedTuple):
    source: TetMeshImplicitSource
    transversality_refusals: int
    distance_refusals: int


def _tet_implicit_source_payload(
    source: TetMeshImplicitSource, /
) -> tuple[_TetImplicitSource, tuple[object, ...]]:
    if not isinstance(source, TetMeshImplicitSource):
        raise TypeError("implicit_source must be TetMeshImplicitSource.")
    if not isinstance(source.value, IntervalBranchProgram):
        raise TypeError("implicit_source.value must be IntervalBranchProgram.")
    value, value_banks = _interval_box_program(
        source.value.program, 1, "implicit_source.value.program"
    )
    events = np.ascontiguousarray(
        _native_integer_array(
            source.value.events, "implicit_source.value.events", np.dtype(np.int64)
        )
    )
    if events.ndim != 2 or events.shape[1] != 6:
        raise ValueError("implicit_source.value.events must have shape (rows, 6).")
    gradient, gradient_banks = _interval_box_program(
        source.gradient, 3, "implicit_source.gradient"
    )
    groups = _native_integer_array(
        source.group_rows, "implicit_source.group_rows", np.dtype(np.int32)
    )
    if (
        groups.ndim != 1
        or groups.size == 0
        or np.any(groups < 0)
        or np.unique(groups).size != groups.size
    ):
        raise ValueError(
            "Implicit source group rows must be distinct nonnegative integers."
        )
    tolerance = float(source.tolerance)
    orientation = _int32_argument(source.orientation, "implicit_source.orientation")
    if not np.isfinite(tolerance) or tolerance <= 0 or orientation not in (-1, 0, 1):
        raise ValueError("Implicit source tolerance or orientation is invalid.")
    bound, encoded, buffers = _tet_mesh_identity_payload(
        source.source_id, source.source_revision, source.binding_id, source.frame_id
    )
    if not bound or any(not item for item in encoded):
        raise ValueError("Implicit source identity and frame must be nonempty.")
    view = _TetImplicitSource(
        value,
        gradient,
        events.ctypes.data,
        events.shape[0],
        _tet_mesh_pointer(groups),
        groups.size,
        tolerance,
        orientation,
        _tet_mesh_identity_pointer(bound, buffers[0]),
        len(encoded[0]),
        _tet_mesh_identity_pointer(bound, buffers[1]),
        len(encoded[1]),
        _tet_mesh_identity_pointer(bound, buffers[2]),
        len(encoded[2]),
        _tet_mesh_identity_pointer(bound, buffers[3]),
        len(encoded[3]),
        0,
        0,
    )
    return view, (*value_banks, *gradient_banks, events, groups, *buffers)


def _tet_implicit_source_snapshot(
    library: MeshcoreLibrary, handle: ctypes.c_void_p, /
) -> TetMeshImplicitSnapshot | None:
    view = _TetImplicitSource()
    _raise_for_call(
        library["phx_mc_tet_mesh_implicit_source"](handle, ctypes.byref(view)),
        "tet_mesh_implicit_source",
    )
    if view.group_count == 0:
        return None

    def copy_bank(pointer: int | None, length: int, dtype: np.dtype[Any]) -> np.ndarray:
        if length < 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid implicit source bank"
            )
        if length:
            if not pointer:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "invalid implicit source bank"
                )
            ctype = np.ctypeslib.as_ctypes_type(dtype)
            result = np.ctypeslib.as_array(
                ctypes.cast(pointer, ctypes.POINTER(ctype)), shape=(length,)
            ).copy()
        else:
            result = np.empty(0, dtype=dtype)
        result.setflags(write=False)
        return result

    def copy_program(program: _IntervalBoxProgram) -> IntervalBoxProgram:
        integer, real = np.dtype(np.int64), np.dtype(np.float64)
        return IntervalBoxProgram(
            copy_bank(
                program.instructions, 8 * program.instruction_count, integer
            ).reshape(-1, 8),
            copy_bank(program.indices, program.index_count, integer),
            copy_bank(program.parameters, program.parameter_count, real),
            copy_bank(program.workspace_lower, program.workspace_size, real),
            copy_bank(program.workspace_upper, program.workspace_size, real),
            copy_bank(program.outputs, program.output_count, integer),
            copy_bank(program.guards, program.guard_count, integer),
        )

    def text(pointer: int | None, length: int) -> str:
        if not pointer or length <= 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid implicit source identity"
            )
        return ctypes.string_at(pointer, length).decode("utf-8", "strict")

    source = TetMeshImplicitSource(
        IntervalBranchProgram(
            copy_program(view.value),
            copy_bank(
                view.value_events, 6 * view.value_event_count, np.dtype(np.int64)
            ).reshape(-1, 6),
        ),
        copy_program(view.gradient),
        copy_bank(view.groups, view.group_count, np.dtype(np.int32)),
        float(view.tolerance),
        int(view.orientation),
        text(view.source_id, view.source_id_length),
        text(view.source_revision, view.source_revision_length),
        text(view.binding_id, view.binding_id_length),
        text(view.frame_id, view.frame_id_length),
    )
    return TetMeshImplicitSnapshot(
        source, int(view.transversality_refusals), int(view.distance_refusals)
    )


def _tet_mesh_rows(
    value: object, name: str, width: int, dtype: np.dtype, /
) -> np.ndarray:
    array = _native_integer_array(value, name, dtype)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}).")
    return array


def _tet_mesh_vector(value: object, name: str, dtype: np.dtype, /) -> np.ndarray:
    array = _native_integer_array(value, name, dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return array


def _tet_mesh_identity_payload(
    source_id: str | None,
    source_revision: str | None,
    source_map_id: str | None,
    frame_id: str | None,
    /,
) -> tuple[
    int,
    tuple[bytes, bytes, bytes, bytes],
    tuple[
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
    ],
]:
    values = (source_id, source_revision, source_map_id, frame_id)
    if all(value is None for value in values):
        return 0, (b"", b"", b"", b""), (None, None, None, None)
    if any(value is None for value in values):
        raise ValueError("TetMesh identity fields must be supplied together.")
    encoded: list[bytes] = []
    for value, name in zip(
        values,
        ("source_id", "source_revision", "source_map_id", "frame_id"),
        strict=True,
    ):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string.")
        try:
            data = value.encode("utf-8", "strict")
        except UnicodeEncodeError as error:
            raise ValueError(f"{name} must contain valid UTF-8 scalar values.") from error
        if len(data) > np.iinfo(np.int64).max:
            raise OverflowError(f"{name} exceeds the native UTF-8 length range.")
        encoded.append(data)
    if not any(encoded):
        return 0, (b"", b"", b"", b""), (None, None, None, None)
    if not encoded[1] or not encoded[3]:
        raise ValueError(
            "Bound TetMesh identity requires nonempty source_revision and frame_id."
        )
    payload = (encoded[0], encoded[1], encoded[2], encoded[3])
    buffers = (
        ctypes.create_string_buffer(payload[0]),
        ctypes.create_string_buffer(payload[1]),
        ctypes.create_string_buffer(payload[2]),
        ctypes.create_string_buffer(payload[3]),
    )
    return 1, payload, buffers


def _tet_mesh_identity_arguments(
    identity_bound: int,
    encoded: tuple[bytes, bytes, bytes, bytes],
    buffers: tuple[
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
    ],
    /,
) -> tuple[object, ...]:
    return tuple(
        argument
        for data, buffer in zip(encoded, buffers, strict=True)
        for argument in (_tet_mesh_identity_pointer(identity_bound, buffer), len(data))
    )


def _tet_mesh_protected_mask(values: object | None, count: int, /) -> np.ndarray | None:
    if values is None:
        return None
    raw = np.asarray(values)
    if raw.shape != (count,) or raw.dtype.kind not in "biu":
        raise TypeError(
            "protected_vertices must be a boolean or integer vector matching points."
        )
    if np.any((raw != 0) & (raw != 1)):
        raise ValueError("protected_vertices must contain only 0 or 1.")
    result = np.ascontiguousarray(raw, dtype=np.int8)
    result.setflags(write=False)
    return result


def _source_group_labels(
    groups: np.ndarray, labels: np.ndarray, values: np.ndarray, kind: str, /
) -> np.ndarray:
    """``values`` (source group rows) as their group's source ID (int64).

    ``groups`` and ``labels`` give each source row's group and source ID; a
    group carries one source ID. A value naming no group is kept.
    """
    result = values.astype(np.int64)
    if groups.size == 0 or np.array_equal(groups, labels):
        # Every group is labeled by its own row: the map is the identity.
        return result
    # Groups are source rows (nonnegative and below the row count), so a
    # dense table maps them; any row whose label differs from its group's
    # table entry (whichever row wrote it) proves a group with two labels.
    if groups.min() < 0:
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, f"a {kind} source group row is negative"
        )
    span = int(groups.max()) + 1
    present = np.zeros((span,), dtype=np.bool_)
    present[groups] = True
    table = np.empty((span,), dtype=labels.dtype)
    table[groups] = labels
    if np.any(labels != table[groups]):
        raise MeshcoreError(
            MeshcoreStatus.INTERNAL_ERROR, f"one {kind} group has multiple source IDs"
        )
    named = (values >= 0) & (values < span)
    named[named] = present[values[named]]
    result[named] = table[values[named]]
    return result


# The flat banks of a TetMesh snapshot: request field, dtype, row shape, the
# PHX_MC_TET_MESH_SNAPSHOT_SIZES entry counting its rows, the extra rows (an
# offsets bank closes its last row) and the bytes per row.
_TET_SNAPSHOT_BANKS: tuple[
    tuple[str, np.dtype[Any], tuple[int, ...], int, int, int], ...
] = tuple(
    (
        name,
        np.dtype(dtype),
        shape,
        count,
        extra,
        np.dtype(dtype).itemsize * int(np.prod(shape)),
    )
    for name, dtype, shape, count, extra in (
        ("vertex_ids", np.uint64, (), 0, 0),
        ("points", np.float64, (3,), 0, 0),
        ("vertex_size_targets", np.float64, (), 0, 0),
        ("witness_strata", np.int8, (), 0, 0),
        ("witness_entities", np.int32, (), 0, 0),
        ("witness_parameters", np.float64, (2,), 0, 0),
        ("witness_deviations", np.float64, (), 0, 0),
        ("vertex_dimensions", np.int8, (), 0, 0),
        ("protection_radii", np.float64, (), 0, 0),
        ("protected_vertices", np.int8, (), 0, 0),
        ("vertex_edge_witness_present", np.int8, (), 0, 0),
        ("vertex_edge_witness_endpoints", np.uint64, (2,), 0, 0),
        ("vertex_edge_parameters", np.float64, (), 0, 0),
        ("vertex_ancestry_offsets", np.int64, (), 0, 1),
        ("vertex_ancestor_ids", np.uint64, (), 17, 0),
        ("vertex_ancestor_winding", np.int64, (3,), 17, 0),
        ("vertex_ancestry_weights", np.float64, (), 17, 0),
        ("cell_ancestry_offsets", np.int64, (), 1, 1),
        ("cell_ancestor_ids", np.uint64, (), 18, 0),
        ("cell_ancestry_edit_kinds", np.int32, (), 1, 0),
        ("cell_ids", np.uint64, (), 1, 0),
        ("cell_vertex_rows", np.int64, (4,), 1, 0),
        ("cell_regions", np.int32, (), 1, 0),
        ("cell_size_targets", np.float64, (), 1, 0),
        ("facet_ids", np.uint64, (), 2, 0),
        ("facet_vertex_rows", np.int64, (3,), 2, 0),
        ("facet_sources", np.int32, (), 2, 0),
        ("facet_orientations", np.int8, (), 2, 0),
        ("protected_facets", np.int8, (), 2, 0),
        ("segment_ids", np.uint64, (), 3, 0),
        ("segment_vertex_rows", np.int64, (2,), 3, 0),
        ("segment_sources", np.int32, (), 3, 0),
        ("protected_segments", np.int8, (), 3, 0),
        ("source_points", np.float64, (3,), 4, 0),
        ("source_faces", np.int32, (3,), 5, 0),
        ("source_face_groups", np.int32, (), 5, 0),
        ("source_face_ids", np.int64, (), 5, 0),
        ("source_face_tolerances", np.float64, (), 5, 0),
        ("source_segments", np.int32, (2,), 6, 0),
        ("source_segment_groups", np.int32, (), 6, 0),
        ("source_segment_ids", np.int64, (), 6, 0),
        ("source_segment_tolerances", np.float64, (), 6, 0),
        ("source_face_planes", np.float64, (3, 3), 5, 0),
        ("source_face_plane_tolerances", np.float64, (), 5, 0),
        ("periodic_quotient_lifted_cell_ids", np.uint64, (), 10, 0),
        ("periodic_entity_lifted_ids", np.uint64, (), 12, 0),
        ("periodic_entity_quotient_ids", np.uint64, (), 13, 0),
        ("periodic_entity_lifted_to_quotient", np.int32, (), 12, 0),
        ("periodic_entity_orientation_signs", np.int32, (), 12, 0),
        ("periodic_entity_winding_shifts", np.int64, (), 14, 0),
        ("periodic_entity_corner_permutations", np.int32, (), 15, 0),
        ("periodic_entity_representative_rows", np.int32, (), 16, 0),
    )
)


def _source_id_bank(ids: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """The sorted distinct source IDs and each row's index into them (int32)."""
    if ids.size == 0 or not np.all(ids[1:] >= ids[:-1]):
        bank, rows = np.unique(ids, return_inverse=True)
        return bank, rows.astype(np.int32)
    # Already sorted: a row opens a new ID where it differs from its predecessor.
    opens = np.empty(ids.shape, dtype=np.bool_)
    opens[0] = True
    np.not_equal(ids[1:], ids[:-1], out=opens[1:])
    rows = np.cumsum(opens, dtype=np.int32)
    rows -= 1
    return ids[opens], rows


def _tet_radius_target(value: float | None, /) -> float | None:
    """Validate the optional target before its native zero encoding."""
    if value is None:
        return None
    radius = finite_real_scalar(value, "radius_edge_bound")
    if radius <= 0.0:
        raise ValueError("radius_edge_bound must be positive or None.")
    return radius


def relocated_tet_mesh_arrays(
    arrays: TetMeshArrays,
    vertex_ids: object,
    vertex_rows: object,
    points: object,
    implicit_refusals: tuple[int, int] | None,
    /,
) -> TetMeshArrays:
    """Return the arrays of a mesh after one applied in-place relocation.

    ``arrays`` is the complete snapshot taken before
    :meth:`TetMesh3D.apply_relocation` applied the relocation of ``vertex_ids``
    (snapshot rows ``vertex_rows``) to ``points``, and ``implicit_refusals``
    the live refusal counters after it. The result equals
    :meth:`TetMesh3D.arrays` of the edited mesh: the relocation writes each
    moved vertex's point, clears its source witness and edge parameter,
    erases its ancestry row and advances the generation, and changes no other
    bank. Unchanged banks are shared with ``arrays``.
    """
    moved_ids = _tet_mesh_vector(vertex_ids, "vertex_ids", np.dtype(np.uint64))
    rows = _tet_mesh_vector(vertex_rows, "vertex_rows", np.dtype(np.int64))
    targets = _points(points, "points", 3)
    if rows.shape != moved_ids.shape or targets.shape[0] != rows.size:
        raise ValueError("vertex_rows and points must hold one row per moved vertex.")
    if (
        np.any(rows < 0)
        or np.any(rows >= arrays.vertex_ids.shape[0])
        or not np.array_equal(arrays.vertex_ids[rows], moved_ids)
    ):
        raise ValueError("vertex_rows must be the snapshot rows of vertex_ids.")
    if np.any(arrays.witness_strata[rows] != 0):
        raise ValueError("An in-place relocation moves no source-witness vertex.")
    implicit = arrays.implicit_source
    if (implicit is None) != (implicit_refusals is None):
        raise ValueError(
            "implicit_refusals must be given exactly for an implicit-source mesh."
        )
    if implicit is not None and implicit_refusals is not None:
        implicit = implicit._replace(
            transversality_refusals=implicit_refusals[0],
            distance_refusals=implicit_refusals[1],
        )

    def written(bank: np.ndarray, value: float | np.ndarray) -> np.ndarray:
        # Most moved vertices already hold the cleared record: share the bank
        # when the written rows are bit-identical (a signed zero is not).
        current = bank[rows]
        replacement = np.broadcast_to(np.asarray(value, dtype=bank.dtype), current.shape)
        if current.tobytes() == replacement.tobytes():
            return bank
        result = bank.copy()
        result[rows] = replacement
        return result

    offsets = arrays.vertex_ancestry_offsets
    ancestor_ids = arrays.vertex_ancestor_ids
    ancestor_winding = arrays.vertex_ancestor_winding
    ancestry_weights = arrays.vertex_ancestry_weights
    counts = np.diff(offsets)
    if np.any(counts[rows] != 0):
        erased = np.zeros(counts.shape, dtype=np.bool_)
        erased[rows] = True
        retained = ~np.repeat(erased, counts)
        offsets = np.zeros(offsets.shape, dtype=offsets.dtype)
        np.cumsum(np.where(erased, 0, counts), out=offsets[1:])
        ancestor_ids = ancestor_ids[retained]
        ancestor_winding = ancestor_winding[retained]
        ancestry_weights = ancestry_weights[retained]
    return arrays._replace(
        points=written(arrays.points, targets),
        witness_entities=written(arrays.witness_entities, -1),
        witness_parameters=written(arrays.witness_parameters, 0.0),
        witness_deviations=written(arrays.witness_deviations, 0.0),
        vertex_edge_witness_present=written(arrays.vertex_edge_witness_present, 0),
        vertex_edge_witness_endpoints=written(arrays.vertex_edge_witness_endpoints, 0),
        vertex_edge_parameters=written(arrays.vertex_edge_parameters, 0.0),
        generation=arrays.generation + 1,
        vertex_ancestry_offsets=offsets,
        vertex_ancestor_ids=ancestor_ids,
        vertex_ancestor_winding=ancestor_winding,
        vertex_ancestry_weights=ancestry_weights,
        implicit_source=implicit,
    )


@final
@dataclass(frozen=True, slots=True)
class _MetricClosedMeasurements:
    edge_count: int
    region: int
    minimum_length: float
    maximum_length: float
    minimum_metric_quality: float
    total_region_volume: float


@final
@dataclass(frozen=True, slots=True)
class TetMeshMetricAdaptation:
    """Result of :meth:`TetMesh3D.metric_adapt` (ascending native IDs).

    ``status`` is 0 complete, 1 stalled, 2 numerical stop; ``counters`` the
    splits, collapses, flips 2-3, flips 3-2, ring reconnections, relocations,
    topology/protection/uncertainty/invalidity refusals, and whole-volume
    retriangulations, in that order.
    Per live vertex: native and target ID, stencil (CSR over source rows,
    binary64 weights) and tensor. Per live cell: native and target ID, block,
    source-cell ancestry (CSR) with its ``EntityLineageKind`` value and whether
    a relocation changed it. ``vertex_relations`` are (source target ID,
    target ID) rows with their kinds for collapsed and relocated source
    vertices and ``unrepresentable_edges`` the long edges without an exact
    split point (target vertex ID pairs).
    ``closed_measurements`` is present only for a completed whole-box
    retessellation and holds measurements of exactly that committed mesh.
    """

    status: int
    passes: int
    counters: np.ndarray
    vertex_ids: np.ndarray
    vertex_target_ids: np.ndarray
    stencil_offsets: np.ndarray
    stencil_rows: np.ndarray
    stencil_weights: np.ndarray
    metrics: np.ndarray
    cell_ids: np.ndarray
    cell_target_ids: np.ndarray
    cell_blocks: np.ndarray
    ancestry_offsets: np.ndarray
    ancestry_ids: np.ndarray
    ancestry_kinds: np.ndarray
    cell_relocated: np.ndarray
    vertex_relations: np.ndarray
    vertex_relation_kinds: np.ndarray
    unrepresentable_edges: np.ndarray
    closed_measurements: _MetricClosedMeasurements | None = None
