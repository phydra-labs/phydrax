#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Managed native 3D tetrahedral mesh handle (TetMesh3D)."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Sequence
from fractions import Fraction
from typing import final, NamedTuple

import numpy as np

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._validation import finite_real_scalar
from ._metric import MetricSource
from ._periodic import (
    _periodic_float_bank,
    _periodic_snapshot_from_buffers,
    _tet_mesh_periodic_edit_payload,
    _tet_mesh_periodic_state_payload,
    _TetPeriodicEntityOrbitMap,
    _TetPeriodicOrbit,
    _TetPeriodicPayload,
    _TetPeriodicQuotientCell,
    _TetPeriodicVertexMember,
    TetMeshPeriodicState,
)
from ._plc import NativePlcRecovery, PlcBoundaryPolicy, PlcRecovery3D
from ._runtime import (
    _F64,
    _I32,
    _I64,
    _index_array,
    _int32_argument,
    _INTP_MAX,
    _load_library,
    _native_integer_array,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    _tet_mesh_global_ids,
    _tet_mesh_identity_pointer,
    _tet_mesh_pointer,
    _tet_mesh_uint64,
    _U64,
    MeshcoreError,
    MeshcoreStatus,
    register_signatures,
)
from ._tetmesh_records import (
    _MetricAdaptationOutput,
    _MetricAdaptRequest,
    _MetricClosedMeasurements,
    _source_group_labels,
    _source_id_bank,
    _tet_implicit_source_payload,
    _tet_implicit_source_snapshot,
    _tet_mesh_identity_arguments,
    _tet_mesh_identity_payload,
    _tet_mesh_protected_mask,
    _tet_mesh_rows,
    _tet_mesh_vector,
    _tet_radius_target,
    _TET_SNAPSHOT_BANKS,
    _TetImplicitSource,
    _TetMeshCreateRequest,
    _TetMeshEditRequest,
    _TetMeshImplicitFacetRefusal,
    _TetMeshSnapshotRequest,
    _TetPlaneRefusal,
    DEFAULT_RING_WORKSPACE_BYTES,
    PHX_MC_TET_MESH_SNAPSHOT_SIZES,
    TetMeshArrays,
    TetMeshCandidateQuality,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
    TetMeshIdentity,
    TetMeshImplicitFacetRefusal,
    TetMeshImplicitSnapshot,
    TetMeshImplicitSource,
    TetMeshMetricAdaptation,
    TetMeshPlaneRecords,
    TetMeshPlaneRefusal,
    TetMeshQuality,
    TetMeshRun,
    TetMeshSourceComplex,
    TetMeshSourceEvidence,
    TetMeshUnmet,
)


class _TetCreatePrimaryBanks(NamedTuple):
    metric: np.ndarray | None
    points: np.ndarray
    tetrahedra: np.ndarray
    faces: np.ndarray
    segments: np.ndarray
    vertex_ids: np.ndarray | None
    cell_ids: np.ndarray | None
    facet_ids: np.ndarray | None
    segment_ids: np.ndarray | None
    protected_mask: np.ndarray | None
    regions: np.ndarray | None
    face_values: np.ndarray
    face_orientations: np.ndarray | None
    segment_values: np.ndarray


class _TetEditVertexChanges(NamedTuple):
    changed_ids: np.ndarray
    changed_points: np.ndarray | None
    changed_strata: np.ndarray | None
    changed_entities: np.ndarray | None
    changed_parameters: np.ndarray | None
    changed_deviations: np.ndarray | None
    changed_radii: np.ndarray | None
    changed_protected: np.ndarray | None
    edge_witness_present: np.ndarray | None
    edge_witness_endpoints: np.ndarray | None
    edge_parameters: np.ndarray | None
    ancestry_offsets: np.ndarray | None
    ancestor_ids: np.ndarray | None
    ancestor_winding: np.ndarray | None
    ancestry_weights: np.ndarray | None


class _TetEditCellChanges(NamedTuple):
    replacement_cells: np.ndarray
    replacement_cell_ids: np.ndarray
    replacement_cell_sources: np.ndarray | None
    replacement_regions: np.ndarray | None
    ancestry_offsets: np.ndarray | None
    ancestor_ids: np.ndarray | None


class _TetEditBoundaryChanges(NamedTuple):
    removed_facets: np.ndarray
    replacement_facet_ids: np.ndarray
    replacement_facets: np.ndarray
    replacement_facet_sources: np.ndarray
    replacement_facet_orientations: np.ndarray | None
    replacement_protected_facets: np.ndarray | None
    removed_segments: np.ndarray
    replacement_segment_ids: np.ndarray
    replacement_segments: np.ndarray
    replacement_segment_sources: np.ndarray
    replacement_protected_segments: np.ndarray | None


def _validate_tet_create_primary_banks(
    points: object,
    tetrahedra: object,
    tetrahedron_regions: object,
    faces: object,
    face_sources: object,
    segments: object,
    segment_sources: object,
    /,
    *,
    protected_vertices: object | None,
    vertex_ids: object | None,
    cell_ids: object | None,
    facet_ids: object | None,
    face_orientations: object | None,
    segment_ids: object | None,
    affine_metric: object | None,
) -> _TetCreatePrimaryBanks:
    """Validate core mesh topology, IDs, regions, orientations, and metric."""
    metric_array = (
        None
        if affine_metric is None
        else _periodic_float_bank(affine_metric, "affine_metric", (3, 3))
    )
    point_array = _points(points, "points", 3)
    tet_array = _tet_mesh_rows(tetrahedra, "tetrahedra", 4, np.dtype(np.int32))
    face_array = _tet_mesh_rows(faces, "faces", 3, np.dtype(np.int32))
    segment_array = _tet_mesh_rows(segments, "segments", 2, np.dtype(np.int32))
    vertex_id_bank = _tet_mesh_global_ids(vertex_ids, point_array.shape[0], "vertex_ids")
    cell_id_bank = _tet_mesh_global_ids(cell_ids, tet_array.shape[0], "cell_ids")
    facet_id_bank = _tet_mesh_global_ids(facet_ids, face_array.shape[0], "facet_ids")
    segment_id_bank = _tet_mesh_global_ids(
        segment_ids, segment_array.shape[0], "segment_ids"
    )
    protected_mask = _tet_mesh_protected_mask(protected_vertices, point_array.shape[0])
    if tet_array.shape[0] == 0:
        raise ValueError("tetrahedra must contain at least one cell.")
    if tetrahedron_regions is None:
        region_array = None
    else:
        region_array = _tet_mesh_vector(
            tetrahedron_regions, "tetrahedron_regions", np.dtype(np.int32)
        )
        if region_array.shape != (tet_array.shape[0],):
            raise ValueError("tetrahedron_regions must have one label per tetrahedron.")
    face_values = _index_array(face_sources, "face_sources")
    face_orientation_bank = (
        None
        if face_orientations is None
        else _native_integer_array(
            face_orientations, "face_orientations", np.dtype(np.int8)
        )
    )
    if face_orientation_bank is not None and (
        face_orientation_bank.shape != (face_array.shape[0],)
        or np.any(np.abs(face_orientation_bank) != 1)
    ):
        raise ValueError(
            "face_orientations must contain one signed orientation per face."
        )
    segment_values = _index_array(segment_sources, "segment_sources")
    if face_values.shape != (face_array.shape[0],):
        raise ValueError("face_sources must have one label per constrained face.")
    if segment_values.shape != (segment_array.shape[0],):
        raise ValueError("segment_sources must have one label per constrained segment.")
    return _TetCreatePrimaryBanks(
        metric_array,
        point_array,
        tet_array,
        face_array,
        segment_array,
        vertex_id_bank,
        cell_id_bank,
        facet_id_bank,
        segment_id_bank,
        protected_mask,
        region_array,
        face_values,
        face_orientation_bank,
        segment_values,
    )


def _validate_tet_create_source_complex(
    source: TetMeshSourceComplex | None,
    point_count: int,
    face_values: np.ndarray,
    segment_values: np.ndarray,
    /,
) -> tuple[dict[str, np.ndarray | None], np.ndarray, np.ndarray]:
    """Validate optional source complex banks and map constraint source IDs to rows."""
    source_banks: dict[str, np.ndarray | None] = {
        name: None
        for name in (
            "points",
            "faces",
            "face_groups",
            "face_ids",
            "face_tolerances",
            "segments",
            "segment_groups",
            "segment_ids",
            "segment_tolerances",
            "witness_strata",
            "witness_entities",
            "witness_parameters",
            "face_planes",
            "face_plane_tolerances",
        )
    }
    if source is None:
        face_source_array = _native_integer_array(
            face_values, "face_sources", np.dtype(np.int32)
        )
        segment_source_array = _native_integer_array(
            segment_values, "segment_sources", np.dtype(np.int32)
        )
        return source_banks, face_source_array, segment_source_array

    if not isinstance(source, TetMeshSourceComplex):
        raise TypeError("source must be a TetMeshSourceComplex or None.")
    source_points = _points(source.points, "source.points", 3)
    source_faces = _tet_mesh_rows(source.faces, "source.faces", 3, np.dtype(np.int32))
    source_segments = _tet_mesh_rows(
        source.segments, "source.segments", 2, np.dtype(np.int32)
    )
    face_groups = _tet_mesh_vector(
        source.face_group_rows, "source.face_group_rows", np.dtype(np.int32)
    )
    segment_groups = _tet_mesh_vector(
        source.segment_group_rows, "source.segment_group_rows", np.dtype(np.int32)
    )
    face_ids = _tet_mesh_vector(source.face_ids, "source.face_ids", np.dtype(np.int64))
    segment_ids = _tet_mesh_vector(
        source.segment_ids, "source.segment_ids", np.dtype(np.int64)
    )
    face_tolerances = _real_array(source.face_tolerances, "source.face_tolerances")
    segment_tolerances = _real_array(
        source.segment_tolerances, "source.segment_tolerances"
    )
    strata = _native_integer_array(
        source.witness_strata, "source.witness_strata", np.dtype(np.int8)
    )
    entities = _native_integer_array(
        source.witness_entities, "source.witness_entities", np.dtype(np.int32)
    )
    parameters = _real_array(source.witness_parameters, "source.witness_parameters")
    face_planes = _real_array(source.face_planes, "source.face_planes")
    face_plane_tolerances = _real_array(
        source.face_plane_tolerances, "source.face_plane_tolerances"
    )
    if (
        face_groups.shape != (source_faces.shape[0],)
        or face_tolerances.shape != (source_faces.shape[0],)
        or face_planes.shape != (source_faces.shape[0], 3, 3)
        or face_plane_tolerances.shape != (source_faces.shape[0],)
        or segment_groups.shape != (source_segments.shape[0],)
        or segment_tolerances.shape != (source_segments.shape[0],)
        or strata.shape != (point_count,)
        or entities.shape != (point_count,)
        or parameters.shape != (point_count, 2)
    ):
        raise ValueError("source banks and witness rows must align with the mesh input.")
    if (
        np.any(face_ids[1:] <= face_ids[:-1])
        or np.any(segment_ids[1:] <= segment_ids[:-1])
        or np.any(face_groups < 0)
        or np.any(face_groups >= face_ids.size)
        or np.any(segment_groups < 0)
        or np.any(segment_groups >= segment_ids.size)
        or not np.all(np.isfinite(face_tolerances))
        or np.any(face_tolerances < 0.0)
        or not np.all(np.isfinite(segment_tolerances))
        or np.any(segment_tolerances < 0.0)
    ):
        raise ValueError("source identity rows and deviation bounds are invalid.")
    face_labels = _native_integer_array(face_values, "face_sources", np.dtype(np.int64))
    segment_labels = _native_integer_array(
        segment_values, "segment_sources", np.dtype(np.int64)
    )
    face_source_rows = np.searchsorted(face_ids, face_labels)
    segment_source_rows = np.searchsorted(segment_ids, segment_labels)
    if (
        np.any(face_source_rows >= face_ids.size)
        or np.any(segment_source_rows >= segment_ids.size)
        or np.any(face_ids[face_source_rows] != face_labels)
        or np.any(segment_ids[segment_source_rows] != segment_labels)
    ):
        raise ValueError("mesh constraints reference an undeclared source identity.")
    face_source_array = np.ascontiguousarray(face_source_rows, dtype=np.int32)
    segment_source_array = np.ascontiguousarray(segment_source_rows, dtype=np.int32)
    source_banks = {
        "points": source_points,
        "faces": source_faces,
        "face_groups": face_groups,
        "face_ids": np.ascontiguousarray(face_ids[face_groups], dtype=np.int64),
        "face_tolerances": face_tolerances,
        "segments": source_segments,
        "segment_groups": segment_groups,
        "segment_ids": np.ascontiguousarray(segment_ids[segment_groups], dtype=np.int64),
        "segment_tolerances": segment_tolerances,
        "witness_strata": strata,
        "witness_entities": entities,
        "witness_parameters": parameters,
        "face_planes": face_planes,
        "face_plane_tolerances": face_plane_tolerances,
    }
    return source_banks, face_source_array, segment_source_array


def _build_tet_create_request(
    primary: _TetCreatePrimaryBanks,
    source_banks: dict[str, np.ndarray | None],
    face_source_array: np.ndarray,
    segment_source_array: np.ndarray,
    protection: np.ndarray | None,
    initial_sizes: np.ndarray | None,
    policy: int,
    identity_bound: int,
    identity_bytes: tuple[bytes, bytes, bytes, bytes],
    identity_buffers: tuple[
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
        ctypes.Array[ctypes.c_char] | None,
    ],
    periodic_payload: _TetPeriodicPayload | None,
    refusal: _TetPlaneRefusal,
    handle: ctypes.c_void_p,
    /,
) -> _TetMeshCreateRequest:
    """Populate the C creation request struct from validated mesh/source banks."""
    request = _TetMeshCreateRequest()
    request.point_count = primary.points.shape[0]
    request.points = _tet_mesh_pointer(primary.points)
    request.vertex_ids = _tet_mesh_pointer(primary.vertex_ids)
    request.tetrahedron_count = primary.tetrahedra.shape[0]
    request.tetrahedra = _tet_mesh_pointer(primary.tetrahedra)
    request.tetrahedron_regions = _tet_mesh_pointer(primary.regions)
    request.cell_ids = _tet_mesh_pointer(primary.cell_ids)
    request.face_count = primary.faces.shape[0]
    request.faces = _tet_mesh_pointer(primary.faces)
    request.face_sources = _tet_mesh_pointer(face_source_array)
    request.face_orientations = _tet_mesh_pointer(primary.face_orientations)
    request.facet_ids = _tet_mesh_pointer(primary.facet_ids)
    request.segment_count = primary.segments.shape[0]
    request.segments = _tet_mesh_pointer(primary.segments)
    request.segment_sources = _tet_mesh_pointer(segment_source_array)
    request.segment_ids = _tet_mesh_pointer(primary.segment_ids)
    request.protection_radii = _tet_mesh_pointer(protection)
    request.protected_vertices = _tet_mesh_pointer(primary.protected_mask)
    request.initial_vertex_sizes = _tet_mesh_pointer(initial_sizes)
    request.source_point_count = (
        0 if source_banks["points"] is None else source_banks["points"].shape[0]
    )
    request.source_points = _tet_mesh_pointer(source_banks["points"])
    request.source_face_count = (
        0 if source_banks["faces"] is None else source_banks["faces"].shape[0]
    )
    request.source_faces = _tet_mesh_pointer(source_banks["faces"])
    request.source_face_groups = _tet_mesh_pointer(source_banks["face_groups"])
    request.source_face_ids = _tet_mesh_pointer(source_banks["face_ids"])
    request.source_face_tolerances = _tet_mesh_pointer(source_banks["face_tolerances"])
    request.source_segment_count = (
        0 if source_banks["segments"] is None else source_banks["segments"].shape[0]
    )
    request.source_segments = _tet_mesh_pointer(source_banks["segments"])
    request.source_segment_groups = _tet_mesh_pointer(source_banks["segment_groups"])
    request.source_segment_ids = _tet_mesh_pointer(source_banks["segment_ids"])
    request.source_segment_tolerances = _tet_mesh_pointer(
        source_banks["segment_tolerances"]
    )
    request.source_face_planes = _tet_mesh_pointer(source_banks["face_planes"])
    request.source_face_plane_tolerances = _tet_mesh_pointer(
        source_banks["face_plane_tolerances"]
    )
    request.witness_strata = _tet_mesh_pointer(source_banks["witness_strata"])
    request.witness_entities = _tet_mesh_pointer(source_banks["witness_entities"])
    request.witness_parameters = _tet_mesh_pointer(source_banks["witness_parameters"])
    request.witness_deviations = None
    request.boundary_policy = policy
    request.identity_bound = identity_bound
    request.source_id = _tet_mesh_identity_pointer(identity_bound, identity_buffers[0])
    request.source_id_length = len(identity_bytes[0])
    request.source_revision = _tet_mesh_identity_pointer(
        identity_bound, identity_buffers[1]
    )
    request.source_revision_length = len(identity_bytes[1])
    request.source_map_id = _tet_mesh_identity_pointer(
        identity_bound, identity_buffers[2]
    )
    request.source_map_id_length = len(identity_bytes[2])
    request.frame_id = _tet_mesh_identity_pointer(identity_bound, identity_buffers[3])
    request.frame_id_length = len(identity_bytes[3])
    request.periodic_state = (
        None
        if periodic_payload is None
        else ctypes.cast(ctypes.pointer(periodic_payload.view), _P)
    )
    request.plane_refusal = ctypes.addressof(refusal)
    request.result = ctypes.addressof(handle)
    return request


def _tet_edit_optional_rows(
    value: object | None, name: str, width: int, dtype: np.dtype, /
) -> np.ndarray:
    return _tet_mesh_rows(
        np.empty((0, width), dtype=dtype) if value is None else value,
        name,
        width,
        dtype,
    )


def _tet_edit_optional_vector(
    value: object | None, name: str, dtype: np.dtype, /
) -> np.ndarray:
    return _tet_mesh_vector(
        np.empty((0,), dtype=dtype) if value is None else value, name, dtype
    )


def _validate_edit_ancestry_csr(
    offsets_value: object | None,
    ancestor_ids_value: object | None,
    winding_value: object | None,
    weights_value: object | None,
    parent_count: int,
    name: str,
    /,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    supplied = (offsets_value, ancestor_ids_value, winding_value, weights_value)
    if all(value is None for value in supplied):
        return None, None, None, None
    if any(value is None for value in supplied):
        raise ValueError(
            f"{name} offsets, IDs, winding, and weights must be supplied together."
        )
    offsets = _native_integer_array(offsets_value, f"{name}_offsets", np.dtype(np.int64))
    raw_ids = np.asarray(ancestor_ids_value)
    if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu":
        raise TypeError(f"{name}_ancestor_ids must be a one-dimensional integer array.")
    if raw_ids.dtype.kind == "i" and np.any(raw_ids < 0):
        raise ValueError(f"{name}_ancestor_ids must be nonnegative.")
    ancestor_ids = _native_integer_array(
        raw_ids, f"{name}_ancestor_ids", np.dtype(np.uint64)
    )
    if np.any(ancestor_ids == np.iinfo(np.uint64).max):
        raise ValueError(f"{name}_ancestor_ids must not contain the reserved sentinel.")
    winding = _native_integer_array(
        winding_value, f"{name}_ancestor_winding", np.dtype(np.int64)
    )
    weights = _real_array(weights_value, f"{name}_ancestry_weights")
    if (
        offsets.shape != (parent_count + 1,)
        or offsets.size == 0
        or offsets[0] != 0
        or offsets[-1] != ancestor_ids.size
        or np.any(np.diff(offsets) < 0)
        or winding.shape != (ancestor_ids.size, 3)
        or weights.shape != (ancestor_ids.size,)
    ):
        raise ValueError(f"{name} ancestry arrays must form aligned CSR rows.")
    return offsets, ancestor_ids, winding, weights


def _validate_tet_edit_vertex_changes(
    edit: TetMeshEdit, split_edges: np.ndarray, /
) -> _TetEditVertexChanges:
    """Validate changed vertices, witnesses, edge witnesses, and vertex ancestry."""
    changed_ids = _tet_edit_optional_vector(
        edit.changed_vertex_ids, "changed_vertex_ids", np.dtype(np.uint64)
    )
    changed_points = (
        None
        if edit.changed_vertex_points is None
        else _points(edit.changed_vertex_points, "changed_vertex_points", 3)
    )
    if (changed_points is None) != (changed_ids.size == 0) or (
        changed_points is not None and changed_points.shape[0] != changed_ids.size
    ):
        raise ValueError(
            "changed_vertex_ids and changed_vertex_points must have matching rows."
        )
    changed_strata = (
        None
        if edit.changed_witness_strata is None
        else _native_integer_array(
            edit.changed_witness_strata, "changed_witness_strata", np.dtype(np.int8)
        )
    )
    changed_entities = (
        None
        if edit.changed_witness_entities is None
        else _native_integer_array(
            edit.changed_witness_entities,
            "changed_witness_entities",
            np.dtype(np.int32),
        )
    )
    changed_parameters = (
        None
        if edit.changed_witness_parameters is None
        else _real_array(edit.changed_witness_parameters, "changed_witness_parameters")
    )
    changed_deviations = (
        None
        if edit.changed_witness_deviations is None
        else _real_array(edit.changed_witness_deviations, "changed_witness_deviations")
    )
    changed_radii = (
        None
        if edit.changed_protection_radii is None
        else _real_array(edit.changed_protection_radii, "changed_protection_radii")
    )
    changed_protected = (
        None
        if edit.changed_protected_vertices is None
        else _native_integer_array(
            edit.changed_protected_vertices,
            "changed_protected_vertices",
            np.dtype(np.int8),
        )
    )
    edge_witness_values = (
        edit.changed_edge_witness_present,
        edit.changed_edge_witness_endpoints,
        edit.changed_edge_parameters,
    )
    if all(value is None for value in edge_witness_values):
        edge_witness_present = edge_witness_endpoints = edge_parameters = None
    elif any(value is None for value in edge_witness_values):
        raise ValueError(
            "Changed edge witness presence, endpoints, and parameters must be supplied together."
        )
    else:
        raw_present = np.asarray(edit.changed_edge_witness_present)
        if raw_present.dtype.kind == "b":
            raw_present = raw_present.astype(np.int8)
        edge_witness_present = _native_integer_array(
            raw_present, "changed_edge_witness_present", np.dtype(np.int8)
        )
        edge_witness_endpoints = _tet_mesh_rows(
            edit.changed_edge_witness_endpoints,
            "changed_edge_witness_endpoints",
            2,
            np.dtype(np.uint64),
        )
        edge_parameters = _real_array(
            edit.changed_edge_parameters, "changed_edge_parameters"
        )
        if (
            edge_witness_present.shape != (changed_ids.size,)
            or edge_witness_endpoints.shape != (changed_ids.size, 2)
            or edge_parameters.shape != (changed_ids.size,)
            or np.any(~np.isin(edge_witness_present, (0, 1)))
        ):
            raise ValueError(
                "Changed edge witness arrays must align with changed vertices."
            )
        witnessed = np.flatnonzero(edge_witness_present)
        if witnessed.size:
            witnessed_edges = edge_witness_endpoints[witnessed]
            if (
                np.any(witnessed_edges[:, 0] == witnessed_edges[:, 1])
                or np.any(edge_parameters[witnessed] <= 0.0)
                or np.any(edge_parameters[witnessed] >= 1.0)
            ):
                raise ValueError(
                    "Changed edge witnesses require distinct endpoints and parameters in (0, 1)."
                )
            declared_edges = {
                tuple(int(value) for value in row) for row in split_edges.tolist()
            }
            if any(
                tuple(int(value) for value in row) not in declared_edges
                for row in witnessed_edges.tolist()
            ):
                raise ValueError(
                    "Changed edge witnesses must match a declared split-edge orientation."
                )
    for name, value in (
        ("changed_witness_strata", changed_strata),
        ("changed_witness_entities", changed_entities),
        ("changed_witness_deviations", changed_deviations),
        ("changed_protection_radii", changed_radii),
        ("changed_protected_vertices", changed_protected),
    ):
        if value is not None and value.shape != (changed_ids.size,):
            raise ValueError(f"{name} must have one value per changed vertex.")
    if changed_parameters is not None and changed_parameters.shape != (
        changed_ids.size,
        2,
    ):
        raise ValueError("changed_witness_parameters must have shape (n, 2).")
    (
        changed_ancestry_offsets,
        changed_ancestor_ids,
        changed_ancestor_winding,
        changed_ancestry_weights,
    ) = _validate_edit_ancestry_csr(
        edit.changed_vertex_ancestry_offsets,
        edit.changed_vertex_ancestor_ids,
        edit.changed_vertex_ancestor_winding,
        edit.changed_vertex_ancestry_weights,
        changed_ids.size,
        "changed_vertex_ancestry",
    )
    return _TetEditVertexChanges(
        changed_ids,
        changed_points,
        changed_strata,
        changed_entities,
        changed_parameters,
        changed_deviations,
        changed_radii,
        changed_protected,
        edge_witness_present,
        edge_witness_endpoints,
        edge_parameters,
        changed_ancestry_offsets,
        changed_ancestor_ids,
        changed_ancestor_winding,
        changed_ancestry_weights,
    )


def _validate_tet_edit_cell_changes(edit: TetMeshEdit, /) -> _TetEditCellChanges:
    """Validate replacement cells, facet sources, regions, and cell ancestry."""
    replacement_cells = _tet_edit_optional_rows(
        edit.replacement_cell_vertices,
        "replacement_cell_vertices",
        4,
        np.dtype(np.uint64),
    )
    replacement_cell_ids = _tet_edit_optional_vector(
        edit.replacement_cell_ids, "replacement_cell_ids", np.dtype(np.uint64)
    )
    if replacement_cell_ids.shape != (replacement_cells.shape[0],):
        raise ValueError("replacement_cell_ids must match replacement_cell_vertices.")
    replacement_cell_sources = (
        None
        if edit.replacement_cell_facet_sources is None
        else _tet_mesh_rows(
            edit.replacement_cell_facet_sources,
            "replacement_cell_facet_sources",
            4,
            np.dtype(np.int32),
        )
    )
    if (
        replacement_cell_sources is not None
        and replacement_cell_sources.shape != replacement_cells.shape
    ):
        raise ValueError("replacement_cell_facet_sources must match replacement cells.")
    replacement_regions = (
        None
        if edit.replacement_regions is None
        else _tet_edit_optional_vector(
            edit.replacement_regions, "replacement_regions", np.dtype(np.int32)
        )
    )
    if (
        replacement_regions is not None
        and replacement_regions.shape != replacement_cell_ids.shape
    ):
        raise ValueError("replacement_regions must match replacement cells.")
    replacement_ancestry_values = (
        edit.replacement_cell_ancestry_offsets,
        edit.replacement_cell_ancestor_ids,
    )
    if all(value is None for value in replacement_ancestry_values):
        replacement_ancestry_offsets = replacement_ancestor_ids = None
    elif any(value is None for value in replacement_ancestry_values):
        raise ValueError(
            "Replacement cell ancestry offsets and IDs must be supplied together."
        )
    else:
        replacement_ancestry_offsets = _native_integer_array(
            edit.replacement_cell_ancestry_offsets,
            "replacement_cell_ancestry_offsets",
            np.dtype(np.int64),
        )
        raw_ancestor_ids = np.asarray(edit.replacement_cell_ancestor_ids)
        if raw_ancestor_ids.ndim != 1 or raw_ancestor_ids.dtype.kind not in "iu":
            raise TypeError(
                "replacement_cell_ancestor_ids must be a one-dimensional integer array."
            )
        if raw_ancestor_ids.dtype.kind == "i" and np.any(raw_ancestor_ids < 0):
            raise ValueError("replacement_cell_ancestor_ids must be nonnegative.")
        replacement_ancestor_ids = _native_integer_array(
            raw_ancestor_ids, "replacement_cell_ancestor_ids", np.dtype(np.uint64)
        )
        if (
            np.any(replacement_ancestor_ids == np.iinfo(np.uint64).max)
            or replacement_ancestry_offsets.shape != (replacement_cell_ids.size + 1,)
            or replacement_ancestry_offsets.size == 0
            or replacement_ancestry_offsets[0] != 0
            or replacement_ancestry_offsets[-1] != replacement_ancestor_ids.size
            or np.any(np.diff(replacement_ancestry_offsets) < 0)
        ):
            raise ValueError(
                "Replacement cell ancestry arrays must form aligned CSR rows."
            )
    return _TetEditCellChanges(
        replacement_cells,
        replacement_cell_ids,
        replacement_cell_sources,
        replacement_regions,
        replacement_ancestry_offsets,
        replacement_ancestor_ids,
    )


def _validate_tet_edit_boundary_changes(edit: TetMeshEdit, /) -> _TetEditBoundaryChanges:
    """Validate removed and replacement constrained facets and segments."""
    removed_facets = _tet_edit_optional_vector(
        edit.removed_facet_ids, "removed_facet_ids", np.dtype(np.uint64)
    )
    replacement_facet_ids = _tet_edit_optional_vector(
        edit.replacement_facet_ids, "replacement_facet_ids", np.dtype(np.uint64)
    )
    replacement_facets = _tet_edit_optional_rows(
        edit.replacement_facet_vertices,
        "replacement_facet_vertices",
        3,
        np.dtype(np.uint64),
    )
    replacement_facet_sources = _tet_edit_optional_vector(
        edit.replacement_facet_sources,
        "replacement_facet_sources",
        np.dtype(np.int32),
    )
    replacement_facet_orientations = (
        None
        if edit.replacement_facet_orientations is None
        else _native_integer_array(
            edit.replacement_facet_orientations,
            "replacement_facet_orientations",
            np.dtype(np.int8),
        )
    )
    replacement_protected_facets = (
        None
        if edit.replacement_protected_facets is None
        else _native_integer_array(
            edit.replacement_protected_facets,
            "replacement_protected_facets",
            np.dtype(np.int8),
        )
    )
    if not (
        replacement_facet_ids.size
        == replacement_facets.shape[0]
        == replacement_facet_sources.size
    ):
        raise ValueError("replacement facet arrays must have matching row counts.")
    for name, value in (
        ("replacement_facet_orientations", replacement_facet_orientations),
        ("replacement_protected_facets", replacement_protected_facets),
    ):
        if value is not None and value.shape != replacement_facet_ids.shape:
            raise ValueError(f"{name} must match replacement facets.")
    removed_segments = _tet_edit_optional_vector(
        edit.removed_segment_ids, "removed_segment_ids", np.dtype(np.uint64)
    )
    replacement_segment_ids = _tet_edit_optional_vector(
        edit.replacement_segment_ids, "replacement_segment_ids", np.dtype(np.uint64)
    )
    replacement_segments = _tet_edit_optional_rows(
        edit.replacement_segment_vertices,
        "replacement_segment_vertices",
        2,
        np.dtype(np.uint64),
    )
    replacement_segment_sources = _tet_edit_optional_vector(
        edit.replacement_segment_sources,
        "replacement_segment_sources",
        np.dtype(np.int32),
    )
    replacement_protected_segments = (
        None
        if edit.replacement_protected_segments is None
        else _native_integer_array(
            edit.replacement_protected_segments,
            "replacement_protected_segments",
            np.dtype(np.int8),
        )
    )
    if not (
        replacement_segment_ids.size
        == replacement_segments.shape[0]
        == replacement_segment_sources.size
    ):
        raise ValueError("replacement segment arrays must have matching row counts.")
    if (
        replacement_protected_segments is not None
        and replacement_protected_segments.shape != replacement_segment_ids.shape
    ):
        raise ValueError(
            "replacement_protected_segments must match replacement segments."
        )
    return _TetEditBoundaryChanges(
        removed_facets,
        replacement_facet_ids,
        replacement_facets,
        replacement_facet_sources,
        replacement_facet_orientations,
        replacement_protected_facets,
        removed_segments,
        replacement_segment_ids,
        replacement_segments,
        replacement_segment_sources,
        replacement_protected_segments,
    )


def _allocate_tet_snapshot_buffers(
    counts: list[int], /
) -> tuple[
    _TetMeshSnapshotRequest,
    np.ndarray,
    dict[str, np.ndarray],
    ctypes.Array[_TetPeriodicOrbit],
    ctypes.Array[_TetPeriodicVertexMember],
    ctypes.Array[_TetPeriodicQuotientCell],
    ctypes.Array[_TetPeriodicEntityOrbitMap],
]:
    """Allocate the single aligned snapshot buffer and bind request pointers."""
    extents = []
    total = 0
    for _name, _dtype, _shape, count, extra, row_bytes in _TET_SNAPSHOT_BANKS:
        rows = counts[count] + extra
        extents.append((rows, total))
        total += (rows * row_bytes + 7) & ~7
    buffer = np.empty((total,), dtype=np.uint8)
    address = buffer.ctypes.data
    request = _TetMeshSnapshotRequest(*counts)
    banks: dict[str, np.ndarray] = {}
    for (name, dtype, shape, _count, _extra, _row_bytes), (rows, offset) in zip(
        _TET_SNAPSHOT_BANKS, extents, strict=True
    ):
        banks[name] = np.ndarray((rows, *shape), dtype, buffer, offset)
        if rows:
            setattr(request, name, address + offset)
    periodic_orbits = (_TetPeriodicOrbit * counts[7])()
    periodic_members = (_TetPeriodicVertexMember * counts[8])()
    periodic_quotient_cells = (_TetPeriodicQuotientCell * counts[9])()
    periodic_entity_maps = (_TetPeriodicEntityOrbitMap * counts[11])()
    if counts[7]:
        request.periodic_orbits = ctypes.cast(periodic_orbits, _P)
    if counts[8]:
        request.periodic_members = ctypes.cast(periodic_members, _P)
    if counts[9]:
        request.periodic_quotient_cells = ctypes.cast(periodic_quotient_cells, _P)
    if counts[11]:
        request.periodic_entity_maps = ctypes.cast(periodic_entity_maps, _P)
    return (
        request,
        buffer,
        banks,
        periodic_orbits,
        periodic_members,
        periodic_quotient_cells,
        periodic_entity_maps,
    )


@final
class TetMesh3D:
    """Owned native tetrahedral mesh with atomic edits and checked snapshots.

    ``affine_metric``, when supplied, is the finite nonsingular 3×3
    index-to-world linear map. It is bound before source validation; points
    and source witnesses stay in index coordinates, while size targets,
    tolerances and quality are measured in world units. Translation does
    not affect the metric. Reflections are accepted.
    """

    def __init__(
        self,
        points: object,
        tetrahedra: object,
        tetrahedron_regions: object,
        faces: object,
        face_sources: object,
        segments: object,
        segment_sources: object,
        /,
        *,
        boundary_policy: PlcBoundaryPolicy | int = PlcBoundaryPolicy.FIXED,
        protection_radii: object | None = None,
        protected_vertices: object | None = None,
        initial_vertex_sizes: object | None = None,
        vertex_ids: object | None = None,
        cell_ids: object | None = None,
        facet_ids: object | None = None,
        face_orientations: object | None = None,
        segment_ids: object | None = None,
        source: TetMeshSourceComplex | None = None,
        implicit_source: TetMeshImplicitSource | None = None,
        source_id: str | None = None,
        source_revision: str | None = None,
        source_map_id: str | None = None,
        frame_id: str | None = None,
        periodic_state: TetMeshPeriodicState | None = None,
        affine_metric: object | None = None,
    ) -> None:
        self._create(
            points,
            tetrahedra,
            tetrahedron_regions,
            faces,
            face_sources,
            segments,
            segment_sources,
            None,
            False,
            boundary_policy=boundary_policy,
            protection_radii=protection_radii,
            protected_vertices=protected_vertices,
            initial_vertex_sizes=initial_vertex_sizes,
            vertex_ids=vertex_ids,
            cell_ids=cell_ids,
            facet_ids=facet_ids,
            face_orientations=face_orientations,
            segment_ids=segment_ids,
            source=source,
            implicit_source=implicit_source,
            source_id=source_id,
            source_revision=source_revision,
            source_map_id=source_map_id,
            frame_id=frame_id,
            periodic_state=periodic_state,
            affine_metric=affine_metric,
        )

    @classmethod
    def from_recovery(
        cls,
        recovery: PlcRecovery3D,
        /,
        *,
        face_sources: object | None = None,
        segment_sources: object | None = None,
        boundary_policy: PlcBoundaryPolicy | int = PlcBoundaryPolicy.FIXED,
        protected_vertices: object | None = None,
        initial_vertex_sizes: object | None = None,
        vertex_ids: object | None = None,
        cell_ids: object | None = None,
        facet_ids: object | None = None,
        segment_ids: object | None = None,
        source: TetMeshSourceComplex | None = None,
        source_id: str | None = None,
        source_revision: str | None = None,
        source_map_id: str | None = None,
        frame_id: str | None = None,
        affine_metric: object | None = None,
        validate: bool = False,
    ) -> TetMesh3D:
        """The mesh of a successful PLC recovery, adopted from its native result.

        The state is the one the constructor builds from the recovery's
        points, tetrahedra, regions, faces, face orientations, segments and
        protection radii, with ``face_sources`` and ``segment_sources``
        (default: the recovery's) and the other arguments as there. Unless
        ``validate``, what recovery proved is adopted rather than proved
        again: its cell adjacency and, without an explicit ``source``, the
        coverage of the constrained faces and segments by their source rows
        (the mesh is then its own source bank). A recovery without a native
        result (assembled from arrays) is refused, as is a failed one.
        """
        if not isinstance(recovery, PlcRecovery3D):
            raise TypeError("recovery must be a PlcRecovery3D.")
        if recovery.native is None:
            raise ValueError(
                "The recovery holds no native result to adopt; construct the mesh from its arrays."
            )
        mesh = cls.__new__(cls)
        mesh._create(
            recovery.points,
            recovery.tetrahedra,
            recovery.tetrahedron_regions,
            recovery.faces,
            recovery.face_sources if face_sources is None else face_sources,
            recovery.segments,
            recovery.segment_sources if segment_sources is None else segment_sources,
            recovery.native,
            validate,
            boundary_policy=boundary_policy,
            protection_radii=recovery.protection_radii,
            protected_vertices=protected_vertices,
            initial_vertex_sizes=initial_vertex_sizes,
            vertex_ids=vertex_ids,
            cell_ids=cell_ids,
            facet_ids=facet_ids,
            face_orientations=recovery.face_orientations,
            segment_ids=segment_ids,
            source=source,
            implicit_source=None,
            source_id=source_id,
            source_revision=source_revision,
            source_map_id=source_map_id,
            frame_id=frame_id,
            periodic_state=None,
            affine_metric=affine_metric,
        )
        return mesh

    def _create(
        self,
        points: object,
        tetrahedra: object,
        tetrahedron_regions: object,
        faces: object,
        face_sources: object,
        segments: object,
        segment_sources: object,
        recovery: NativePlcRecovery | None,
        validate: bool,
        /,
        *,
        boundary_policy: PlcBoundaryPolicy | int,
        protection_radii: object | None,
        protected_vertices: object | None,
        initial_vertex_sizes: object | None,
        vertex_ids: object | None,
        cell_ids: object | None,
        facet_ids: object | None,
        face_orientations: object | None,
        segment_ids: object | None,
        source: TetMeshSourceComplex | None,
        implicit_source: TetMeshImplicitSource | None,
        source_id: str | None,
        source_revision: str | None,
        source_map_id: str | None,
        frame_id: str | None,
        periodic_state: TetMeshPeriodicState | None,
        affine_metric: object | None,
    ) -> None:
        # `recovery`: the banks are adopted from this native recovery, whose
        # exported arrays these are (from_recovery).
        primary = _validate_tet_create_primary_banks(
            points,
            tetrahedra,
            tetrahedron_regions,
            faces,
            face_sources,
            segments,
            segment_sources,
            protected_vertices=protected_vertices,
            vertex_ids=vertex_ids,
            cell_ids=cell_ids,
            facet_ids=facet_ids,
            face_orientations=face_orientations,
            segment_ids=segment_ids,
            affine_metric=affine_metric,
        )
        source_banks, face_source_array, segment_source_array = (
            _validate_tet_create_source_complex(
                source,
                primary.points.shape[0],
                primary.face_values,
                primary.segment_values,
            )
        )
        if protection_radii is None:
            protection = None
        else:
            protection = _real_array(protection_radii, "protection_radii")
            if (
                protection.shape != (primary.points.shape[0],)
                or not np.all(np.isfinite(protection))
                or np.any(protection < 0.0)
            ):
                raise ValueError(
                    "protection_radii must be finite, nonnegative, and match points."
                )
        initial_sizes = (
            None
            if initial_vertex_sizes is None
            else _real_array(initial_vertex_sizes, "initial_vertex_sizes")
        )
        if initial_sizes is not None and (
            initial_sizes.shape != (primary.points.shape[0],)
            or np.any(~np.isfinite(initial_sizes))
            or np.any(initial_sizes < 0.0)
        ):
            raise ValueError(
                "initial_vertex_sizes must be finite, nonnegative, and match points."
            )
        policy = _int32_argument(boundary_policy, "boundary_policy")
        if policy not in (
            int(PlcBoundaryPolicy.FIXED),
            int(PlcBoundaryPolicy.CONFORMING),
        ):
            raise ValueError("boundary_policy must be fixed or conforming.")
        identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
            source_id, source_revision, source_map_id, frame_id
        )
        periodic_payload = (
            None
            if periodic_state is None
            else _tet_mesh_periodic_state_payload(periodic_state)
        )
        implicit_payload = None
        if implicit_source is not None:
            if primary.metric is not None or periodic_state is not None:
                raise ValueError(
                    "Implicit tetra sources do not support affine or periodic state."
                )
            implicit_payload = _tet_implicit_source_payload(implicit_source)
            if not identity_bound or (
                implicit_source.source_id,
                implicit_source.source_revision,
                implicit_source.binding_id,
                implicit_source.frame_id,
            ) != (source_id, source_revision, source_map_id, frame_id):
                raise ValueError(
                    "Implicit tetra source must match the bound source identity and frame."
                )
        library = _load_library()
        handle = ctypes.c_void_p()
        refusal = _TetPlaneRefusal()
        request = _build_tet_create_request(
            primary,
            source_banks,
            face_source_array,
            segment_source_array,
            protection,
            initial_sizes,
            policy,
            identity_bound,
            identity_bytes,
            identity_buffers,
            periodic_payload,
            refusal,
            handle,
        )
        if recovery is not None:
            # The recovery's banks are adopted natively; the exported arrays
            # above only fixed the counts and validated the request's rows.
            request.points = None
            request.tetrahedra = None
            request.tetrahedron_regions = None
            request.faces = None
            request.face_orientations = None
            request.segments = None
            request.protection_radii = None
            status = library["phx_mc_tet_mesh_create_from_plc"](
                recovery._handle,
                ctypes.byref(request),
                None if primary.metric is None else _tet_mesh_pointer(primary.metric),
                1 if validate else 0,
            )
        elif implicit_payload is None:
            status = library["phx_mc_tet_mesh_create_with_affine_metric"](
                ctypes.byref(request),
                None if primary.metric is None else _tet_mesh_pointer(primary.metric),
            )
        else:
            implicit_view, _implicit_banks = implicit_payload
            status = library["phx_mc_tet_mesh_create_with_implicit"](
                ctypes.byref(request), ctypes.byref(implicit_view)
            )
        if refusal.refused:
            raise TetMeshPlaneRefusal(
                MeshcoreStatus(status),
                refusal.vertex,
                refusal.face_row,
                (refusal.parameters[0], refusal.parameters[1]),
                refusal.deviation,
                refusal.tolerance,
            )
        _raise_for_call(status, "tet_mesh_create")
        if not handle.value:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "tet_mesh_create returned no handle"
            )
        self._library = library
        self._handle = handle
        self._lock = threading.RLock()
        self._closed = False

    def bind_implicit_source(self, source: TetMeshImplicitSource, /) -> None:
        """Bind validated interval authority to existing exterior source groups."""
        view, _banks = _tet_implicit_source_payload(source)
        with self._lock:
            _raise_for_call(
                self._library["phx_mc_tet_mesh_bind_implicit"](
                    self._live(), ctypes.byref(view)
                ),
                "tet_mesh_bind_implicit",
            )

    def protect_facet_group_rows(self, sources: object, /) -> None:
        """Fix native source group rows and their incident edges.

        With a source complex, rows index its sorted ``face_ids`` bank, not
        the source entity IDs themselves.
        """
        values = _tet_mesh_vector(sources, "sources", np.dtype(np.int32))
        if np.any(values < 0):
            raise ValueError("Protected facet source groups must be nonnegative.")
        with self._lock:
            _raise_for_call(
                self._library["phx_mc_tet_mesh_protect_facet_sources"](
                    self._live(), values.size, _tet_mesh_pointer(values)
                ),
                "tet_mesh_protect_facet_sources",
            )

    def _live(self, /) -> ctypes.c_void_p:
        if self._closed or not self._handle.value:
            raise RuntimeError("TetMesh3D is closed.")
        return self._handle

    def _identity(self, /) -> TetMeshIdentity:
        generation = _U64()
        bound = _I32()
        lengths = (_I64 * 4)()
        base = ctypes.addressof(lengths)
        _raise_for_call(
            self._library["phx_mc_tet_mesh_identity_sizes"](
                self._live(),
                ctypes.addressof(generation),
                ctypes.addressof(bound),
                base,
                base + 8,
                base + 16,
                base + 24,
            ),
            "tet_mesh_identity_sizes",
        )
        if bound.value not in (0, 1):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid TetMesh identity-bound status"
            )
        byte_lengths = tuple(lengths)
        if min(byte_lengths) < 0 or max(byte_lengths) >= _INTP_MAX:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid TetMesh identity byte length"
            )
        if not bound.value:
            if any(byte_lengths):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "unbound TetMesh identity has nonempty strings",
                )
            return TetMeshIdentity(int(generation.value), False, "", "", "", "")
        if byte_lengths[1] == 0 or byte_lengths[3] == 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "bound TetMesh identity omits revision or frame",
            )
        buffers = tuple(
            ctypes.create_string_buffer(max(length + 1, 1)) for length in byte_lengths
        )
        arguments = tuple(
            value
            for length, buffer in zip(byte_lengths, buffers, strict=True)
            for value in (length + 1, ctypes.cast(buffer, _P))
        )
        _raise_for_call(
            self._library["phx_mc_tet_mesh_identity"](self._live(), *arguments),
            "tet_mesh_identity",
        )
        try:
            decoded = tuple(
                ctypes.string_at(buffer, length).decode("utf-8", "strict")
                for buffer, length in zip(buffers, byte_lengths, strict=True)
            )
        except UnicodeDecodeError as error:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "native TetMesh identity is not valid UTF-8",
            ) from error
        return TetMeshIdentity(int(generation.value), True, *decoded)

    def _periodic_identity_strings(self, /) -> tuple[str, str, str, str, str, str] | None:
        bound = _I32()
        lengths = (_I64 * 6)()
        base = ctypes.addressof(lengths)
        _raise_for_call(
            self._library["phx_mc_tet_mesh_periodic_identity_sizes"](
                self._live(),
                ctypes.addressof(bound),
                *range(base, base + 48, 8),
            ),
            "tet_mesh_periodic_identity_sizes",
        )
        if bound.value not in (0, 1):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic identity-bound status"
            )
        byte_lengths = tuple(lengths)
        if min(byte_lengths) < 0 or max(byte_lengths) >= _INTP_MAX:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR, "invalid periodic identity byte length"
            )
        if not bound.value:
            if any(byte_lengths):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "unbound periodic identity has nonempty strings",
                )
            return None
        if any(value == 0 for value in byte_lengths):
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "bound periodic identity omits a required identifier",
            )
        buffers = tuple(
            ctypes.create_string_buffer(length + 1) for length in byte_lengths
        )
        arguments = tuple(
            value
            for length, buffer in zip(byte_lengths, buffers, strict=True)
            for value in (length + 1, ctypes.cast(buffer, _P))
        )
        _raise_for_call(
            self._library["phx_mc_tet_mesh_periodic_identity"](self._live(), *arguments),
            "tet_mesh_periodic_identity",
        )
        try:
            decoded = tuple(
                ctypes.string_at(buffer, length).decode("utf-8", "strict")
                for buffer, length in zip(buffers, byte_lengths, strict=True)
            )
            return (
                decoded[0],
                decoded[1],
                decoded[2],
                decoded[3],
                decoded[4],
                decoded[5],
            )
        except UnicodeDecodeError as error:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "native periodic TetMesh identity is not valid UTF-8",
            ) from error

    @property
    def identity(self) -> TetMeshIdentity:
        with self._lock:
            return self._identity()

    @property
    def implicit_facet_refusal(self) -> TetMeshImplicitFacetRefusal | None:
        with self._lock:
            record = _TetMeshImplicitFacetRefusal()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_implicit_facet_refusal"](
                    self._live(), ctypes.byref(record)
                ),
                "tet_mesh_implicit_facet_refusal",
            )
            if not record.refused:
                return None
            identity = self._identity()
            if identity.generation != record.generation:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "implicit facet refusal identity changed",
                )
            return TetMeshImplicitFacetRefusal(
                identity,
                int(record.facet_id),
                int(record.facet_source),
                int(record.orientation),
                np.array(record.vertex_ids, dtype=np.uint64),
                np.array(record.points, dtype=np.float64).reshape(3, 3),
                int(record.transversality_refusals),
                int(record.distance_refusals),
                TetMeshEditStatus(record.status),
                (
                    np.array(record.distance_barycentric, dtype=np.float64)
                    if record.has_distance_barycentric
                    else None
                ),
            )

    @property
    def generation(self) -> int:
        return self.identity.generation

    @property
    def identity_bound(self) -> bool:
        return self.identity.identity_bound

    @property
    def source_id(self) -> str:
        return self.identity.source_id

    @property
    def source_revision(self) -> str:
        return self.identity.source_revision

    @property
    def source_map_id(self) -> str:
        return self.identity.source_map_id

    @property
    def frame_id(self) -> str:
        return self.identity.frame_id

    @property
    def implicit_source(self) -> TetMeshImplicitSnapshot | None:
        """Return the owned implicit programs, source binding, and refusal counts."""
        with self._lock:
            return _tet_implicit_source_snapshot(self._library, self._live())

    @property
    def implicit_refusals(self) -> tuple[int, int] | None:
        """Return transversality and distance refusals without copying programs."""
        with self._lock:
            view = _TetImplicitSource()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_implicit_source"](
                    self._live(), ctypes.byref(view)
                ),
                "tet_mesh_implicit_source",
            )
            if view.group_count == 0:
                return None
            return int(view.transversality_refusals), int(view.distance_refusals)

    def arrays(self) -> TetMeshArrays:
        """Copy the complete live mesh and its owned source banks."""

        with self._lock:
            sizes = np.empty((PHX_MC_TET_MESH_SNAPSHOT_SIZES,), dtype=np.int64)
            _raise_for_call(
                self._library["phx_mc_tet_mesh_snapshot_sizes"](
                    self._live(), sizes.ctypes.data
                ),
                "tet_mesh_snapshot_sizes",
            )
            counts = sizes.tolist()
            if min(counts) < 0:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "negative tetrahedral snapshot size"
                )
            # One buffer holds every flat bank (in 8-byte aligned slices); the
            # returned banks are views of it.
            (
                request,
                _buffer,
                b,
                periodic_orbits,
                periodic_members,
                periodic_quotient_cells,
                periodic_entity_maps,
            ) = _allocate_tet_snapshot_buffers(counts)
            generation = _U64()
            request.generation = ctypes.addressof(generation)
            _raise_for_call(
                self._library["phx_mc_tet_mesh_snapshot"](
                    self._live(), ctypes.byref(request)
                ),
                "tet_mesh_snapshot",
            )
            identity = self._identity()
            if identity.generation != int(generation.value):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "TetMesh identity generation changed during snapshot.",
                )
            periodic_snapshot = _periodic_snapshot_from_buffers(
                self._periodic_identity_strings(),
                periodic_orbits,
                periodic_members,
                periodic_quotient_cells,
                b["periodic_quotient_lifted_cell_ids"],
                periodic_entity_maps,
                b["periodic_entity_lifted_ids"],
                b["periodic_entity_quotient_ids"],
                b["periodic_entity_lifted_to_quotient"],
                b["periodic_entity_orientation_signs"],
                b["periodic_entity_winding_shifts"],
                b["periodic_entity_corner_permutations"],
                b["periodic_entity_representative_rows"],
            )
            vertex_size_targets = b["vertex_size_targets"]
            # NaN fails both comparisons.
            if not np.all((vertex_size_targets >= 0.0) & (vertex_size_targets < np.inf)):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "invalid TetMesh vertex size targets"
                )
            vertex_ancestry_offsets = b["vertex_ancestry_offsets"]
            cell_ancestry_offsets = b["cell_ancestry_offsets"]
            if (
                vertex_ancestry_offsets[0] != 0
                or vertex_ancestry_offsets[-1] != counts[17]
                or np.any(vertex_ancestry_offsets[1:] < vertex_ancestry_offsets[:-1])
                or not np.all(np.isfinite(b["vertex_ancestry_weights"]))
                or cell_ancestry_offsets[0] != 0
                or cell_ancestry_offsets[-1] != counts[18]
            ):
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "invalid TetMesh ancestry snapshot extents",
                )
            # Native writes cells, facets and segments in ID order with their
            # corners as vertex rows, and every cell's size target and lineage.
            source_face_ids = b["source_face_ids"]
            source_segment_ids = b["source_segment_ids"]
            face_id_bank, face_group_rows = _source_id_bank(source_face_ids)
            segment_id_bank, segment_group_rows = _source_id_bank(source_segment_ids)
            vertex_size_targets.setflags(write=False)
            b["cell_size_targets"].setflags(write=False)
            return TetMeshArrays(
                b["points"],
                vertex_size_targets,
                b["cell_vertex_rows"],
                b["cell_regions"],
                b["cell_size_targets"],
                b["facet_vertex_rows"],
                _source_group_labels(
                    b["source_face_groups"], source_face_ids, b["facet_sources"], "face"
                ),
                b["segment_vertex_rows"],
                _source_group_labels(
                    b["source_segment_groups"],
                    source_segment_ids,
                    b["segment_sources"],
                    "segment",
                ),
                b["vertex_dimensions"],
                b["protection_radii"],
                b["protected_vertices"],
                b["vertex_edge_witness_present"],
                b["vertex_edge_witness_endpoints"],
                b["vertex_edge_parameters"],
                b["vertex_ids"],
                b["cell_ids"],
                b["facet_ids"],
                b["facet_orientations"],
                b["protected_facets"],
                b["segment_ids"],
                b["protected_segments"],
                b["source_points"],
                b["source_faces"],
                face_group_rows,
                face_id_bank,
                b["source_face_tolerances"],
                b["source_segments"],
                segment_group_rows,
                segment_id_bank,
                b["source_segment_tolerances"],
                b["source_face_planes"],
                b["source_face_plane_tolerances"],
                b["witness_strata"],
                b["witness_entities"],
                b["witness_parameters"],
                b["witness_deviations"],
                identity.generation,
                identity.identity_bound,
                identity.source_id,
                identity.source_revision,
                identity.source_map_id,
                identity.frame_id,
                vertex_ancestry_offsets,
                b["vertex_ancestor_ids"],
                b["vertex_ancestor_winding"],
                b["vertex_ancestry_weights"],
                cell_ancestry_offsets,
                b["cell_ancestor_ids"],
                b["cell_ancestry_edit_kinds"],
                periodic_snapshot,
                _tet_implicit_source_snapshot(self._library, self._live()),
            )

    def source_evidence(self) -> TetMeshSourceEvidence:
        arrays = self.arrays()
        bounds = np.concatenate(
            (arrays.source_face_tolerances, arrays.source_segment_tolerances)
        )
        requested = float(np.max(bounds)) if bounds.size else 0.0
        achieved = (
            float(np.max(arrays.witness_deviations))
            if arrays.witness_deviations.size
            else 0.0
        )
        return TetMeshSourceEvidence(
            requested,
            achieved,
            arrays.witness_strata,
            arrays.witness_entities,
            arrays.witness_parameters,
            arrays.witness_deviations,
        )

    def evaluate_quality(
        self,
        *,
        radius_edge_bound: float | None,
        min_dihedral_degrees: float,
        minimum_relative_determinant: float = 0.0,
    ) -> TetMeshQuality:
        """Evaluate current cells; ``None`` omits only the radius-edge target."""
        radius_edge = _tet_radius_target(radius_edge_bound)
        angle = finite_real_scalar(min_dihedral_degrees, "min_dihedral_degrees")
        determinant = finite_real_scalar(
            minimum_relative_determinant, "minimum_relative_determinant"
        )
        with self._lock:
            identity = self._identity()
            count = _I64()
            evaluate = self._library["phx_mc_tet_mesh_evaluate_quality"]
            arguments = (
                self._live(),
                identity.generation,
                0.0 if radius_edge is None else radius_edge,
                angle,
                determinant,
            )
            _raise_for_call(
                evaluate(*arguments, 0, ctypes.addressof(count), None, None, None, None),
                "tet_mesh_evaluate_quality",
            )
            if count.value < 0:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "negative tetrahedral quality count"
                )
            row_count = int(count.value)
            cells = np.empty((row_count,), dtype=np.uint64)
            criteria = np.empty((row_count,), dtype=np.int32)
            reasons = np.empty((row_count,), dtype=np.int32)
            values = np.empty((row_count,), dtype=np.float64)
            if row_count:
                _raise_for_call(
                    evaluate(
                        *arguments,
                        row_count,
                        ctypes.addressof(count),
                        _tet_mesh_pointer(cells),
                        _tet_mesh_pointer(criteria),
                        _tet_mesh_pointer(reasons),
                        _tet_mesh_pointer(values),
                    ),
                    "tet_mesh_evaluate_quality",
                )
                if count.value != row_count:
                    raise MeshcoreError(
                        MeshcoreStatus.INTERNAL_ERROR,
                        "tetrahedral quality count changed during evaluation",
                    )
            return TetMeshQuality(identity, cells, criteria, reasons, values)

    def evaluate_candidate_quality(
        self,
        points: object,
        /,
        *,
        vertex_ids: object,
        radius_edge_bound: float | None,
        min_dihedral_degrees: float,
        minimum_relative_determinant: float = 0.0,
    ) -> TetMeshCandidateQuality:
        """Assess a candidate; ``None`` omits only the radius-edge target."""
        candidate = _points(points, "points", 3).copy()
        if not np.all(np.isfinite(candidate)):
            raise ValueError("Candidate points must be finite.")
        candidate_ids = _tet_mesh_vector(
            vertex_ids, "vertex_ids", np.dtype(np.uint64)
        ).copy()
        radius_edge = _tet_radius_target(radius_edge_bound)
        angle = finite_real_scalar(min_dihedral_degrees, "min_dihedral_degrees")
        determinant = finite_real_scalar(
            minimum_relative_determinant, "minimum_relative_determinant"
        )
        with self._lock:
            identity = self._identity()
            snapshot = self.arrays()
            if candidate.shape != snapshot.points.shape:
                raise ValueError(
                    "Candidate points must align with the live snapshot vertices."
                )
            if not np.array_equal(candidate_ids, snapshot.vertex_ids):
                raise ValueError(
                    "Candidate vertex IDs must match the live snapshot order exactly."
                )
            candidate_id = canonical_fingerprint(
                {
                    "kind": "native-tet-quality-candidate",
                    "history": tuple(identity),
                    "vertices": array_tree_fingerprint(snapshot.vertex_ids),
                    "points": array_tree_fingerprint(candidate),
                    "radius_edge_bound": radius_edge,
                    "minimum_dihedral_degrees": angle,
                    "minimum_relative_determinant": determinant,
                }
            )
            count = _I64()
            evaluate = self._library["phx_mc_tet_mesh_evaluate_candidate_quality"]
            arguments = (
                self._live(),
                identity.generation,
                candidate.shape[0],
                _tet_mesh_pointer(candidate),
                0.0 if radius_edge is None else radius_edge,
                angle,
                determinant,
            )
            _raise_for_call(
                evaluate(*arguments, 0, ctypes.addressof(count), None, None, None, None),
                "tet_mesh_evaluate_candidate_quality",
            )
            if count.value < 0:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "negative candidate quality count"
                )
            row_count = int(count.value)
            cells = np.empty((row_count,), dtype=np.uint64)
            criteria = np.empty((row_count,), dtype=np.int32)
            reasons = np.empty((row_count,), dtype=np.int32)
            values = np.empty((row_count,), dtype=np.float64)
            if row_count:
                _raise_for_call(
                    evaluate(
                        *arguments,
                        row_count,
                        ctypes.addressof(count),
                        _tet_mesh_pointer(cells),
                        _tet_mesh_pointer(criteria),
                        _tet_mesh_pointer(reasons),
                        _tet_mesh_pointer(values),
                    ),
                    "tet_mesh_evaluate_candidate_quality",
                )
                if count.value != row_count:
                    raise MeshcoreError(
                        MeshcoreStatus.INTERNAL_ERROR,
                        "candidate quality count changed during evaluation",
                    )
            return TetMeshCandidateQuality(
                identity, candidate_id, cells, criteria, reasons, values
            )

    def unmet(self) -> TetMeshUnmet:
        """Copy the live mesh's numerical criteria that remain unmet."""

        with self._lock:
            count = _I64()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_unmet_count"](
                    self._live(), ctypes.addressof(count)
                ),
                "tet_mesh_unmet_count",
            )
            if count.value < 0:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR, "negative tetrahedral unmet count"
                )
            row_count = int(count.value)
            tetrahedra = np.empty((row_count,), dtype=np.uint64)
            criteria = np.empty((row_count,), dtype=np.int32)
            reasons = np.empty((row_count,), dtype=np.int32)
            values = np.empty((row_count,), dtype=np.float64)
            apex_vertex_ids = np.empty((row_count,), dtype=np.uint64)
            apex_angles = np.empty((row_count,), dtype=np.float64)
            facet_ids = np.empty((row_count,), dtype=np.uint64)
            facet_ratios = np.empty((row_count,), dtype=np.float64)
            _raise_for_call(
                self._library["phx_mc_tet_mesh_unmet"](
                    self._live(),
                    row_count,
                    _tet_mesh_pointer(tetrahedra),
                    _tet_mesh_pointer(criteria),
                    _tet_mesh_pointer(reasons),
                    _tet_mesh_pointer(values),
                    _tet_mesh_pointer(apex_vertex_ids),
                    _tet_mesh_pointer(apex_angles),
                    _tet_mesh_pointer(facet_ids),
                    _tet_mesh_pointer(facet_ratios),
                ),
                "tet_mesh_unmet",
            )
            return TetMeshUnmet(
                tetrahedra,
                criteria,
                reasons,
                values,
                apex_vertex_ids,
                apex_angles,
                facet_ids,
                facet_ratios,
            )

    def plane_records(self) -> TetMeshPlaneRecords:
        """Copy the live mesh's vertex records on declared facet planes."""

        with self._lock:
            count = _I64()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_plane_record_count"](
                    self._live(), ctypes.addressof(count)
                ),
                "tet_mesh_plane_record_count",
            )
            if count.value < 0:
                raise MeshcoreError(
                    MeshcoreStatus.INTERNAL_ERROR,
                    "negative tetrahedral plane record count",
                )
            row_count = int(count.value)
            vertex_ids = np.empty((row_count,), dtype=np.uint64)
            face_rows = np.empty((row_count,), dtype=np.int32)
            parameters = np.empty((row_count, 2), dtype=np.float64)
            deviations = np.empty((row_count,), dtype=np.float64)
            _raise_for_call(
                self._library["phx_mc_tet_mesh_plane_records"](
                    self._live(),
                    row_count,
                    _tet_mesh_pointer(vertex_ids),
                    _tet_mesh_pointer(face_rows),
                    _tet_mesh_pointer(parameters),
                    _tet_mesh_pointer(deviations),
                ),
                "tet_mesh_plane_records",
            )
            return TetMeshPlaneRecords(vertex_ids, face_rows, parameters, deviations)

    def probe_relocations(
        self,
        expected_generation: int,
        vertex_offsets: object,
        vertex_ids: object,
        points: object,
        cell_offsets: object,
        cell_ids: object,
        *,
        source_id: str | None = None,
        source_revision: str | None = None,
        source_map_id: str | None = None,
        frame_id: str | None = None,
    ) -> tuple[TetMeshEditStatus | None, ...]:
        """Probe independent relocations against the live mesh without editing it.

        Group ``g`` moves ``vertex_ids[vertex_offsets[g]:vertex_offsets[g + 1]]``
        to the matching rows of ``points`` and declares the star cells
        ``cell_ids[cell_offsets[g]:cell_offsets[g + 1]]``. Entry ``g`` of the
        result is the status with which :meth:`apply_edit` would refuse that
        relocation alone (unchanged witnesses and protection, cleared edge
        parameter, no ancestry), or ``None`` when it may apply or the native
        probe does not decide it. A decided refusal advances the implicit
        refusal counters exactly as the refused edit would. The source identity
        is the one the edit would name: all four fields, or none for an
        unbound mesh.
        """
        generation = _tet_mesh_uint64(expected_generation, "expected_generation")
        vertex_starts = _tet_mesh_vector(
            vertex_offsets, "vertex_offsets", np.dtype(np.int64)
        )
        cell_starts = _tet_mesh_vector(cell_offsets, "cell_offsets", np.dtype(np.int64))
        moved_ids = _tet_mesh_vector(vertex_ids, "vertex_ids", np.dtype(np.uint64))
        star_ids = _tet_mesh_vector(cell_ids, "cell_ids", np.dtype(np.uint64))
        targets = np.ascontiguousarray(_points(points, "points", 3))
        if vertex_starts.size == 0 or vertex_starts.size != cell_starts.size:
            raise ValueError(
                "vertex_offsets and cell_offsets must hold one more entry than groups."
            )
        for starts, size, name in (
            (vertex_starts, moved_ids.size, "vertex_offsets"),
            (cell_starts, star_ids.size, "cell_offsets"),
        ):
            if starts[0] != 0 or starts[-1] != size or np.any(np.diff(starts) < 0):
                raise ValueError(
                    f"{name} must start at zero, not decrease and end at the bank size."
                )
        if targets.shape[0] != moved_ids.size:
            raise ValueError("points must hold one row per moved vertex.")
        if not np.all(np.isfinite(targets)):
            raise ValueError("Relocation points must be finite.")
        group_count = vertex_starts.size - 1
        decided = np.zeros((group_count,), dtype=np.int32)
        statuses = np.zeros((group_count,), dtype=np.int32)
        identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
            source_id, source_revision, source_map_id, frame_id
        )
        with self._lock:
            _raise_for_call(
                self._library["phx_mc_tet_mesh_probe_relocations"](
                    self._live(),
                    generation,
                    identity_bound,
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[0]),
                    len(identity_bytes[0]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[1]),
                    len(identity_bytes[1]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[2]),
                    len(identity_bytes[2]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[3]),
                    len(identity_bytes[3]),
                    group_count,
                    _tet_mesh_pointer(vertex_starts),
                    _tet_mesh_pointer(moved_ids),
                    _tet_mesh_pointer(targets),
                    _tet_mesh_pointer(cell_starts),
                    _tet_mesh_pointer(star_ids),
                    _tet_mesh_pointer(decided),
                    _tet_mesh_pointer(statuses),
                ),
                "tet_mesh_probe_relocations",
            )
        return tuple(
            TetMeshEditStatus(status) if refused else None
            for refused, status in zip(decided.tolist(), statuses.tolist(), strict=True)
        )

    def apply_relocation(
        self,
        expected_generation: int,
        vertex_ids: object,
        points: object,
        cell_ids: object,
        *,
        source_id: str | None = None,
        source_revision: str | None = None,
        source_map_id: str | None = None,
        frame_id: str | None = None,
    ) -> TetMeshEditStatus | None:
        """Apply one relocation to the live mesh in place.

        The relocation moves ``vertex_ids`` together to the matching rows of
        ``points`` and declares the star cells ``cell_ids``; it is the edit of
        one :meth:`probe_relocations` group. The result is the status
        :meth:`apply_edit` would return for it: ``APPLIED`` after the moved
        vertices' points, witnesses, edge parameters and ancestry are written
        and the generation advanced (see :func:`relocated_tet_mesh_arrays`),
        or a refusal that changes no mesh state. ``None`` means the mesh is
        periodic or has exhausted its generations: nothing changed, and
        :meth:`apply_edit` decides the relocation.
        """
        generation = _tet_mesh_uint64(expected_generation, "expected_generation")
        moved_ids = _tet_mesh_vector(vertex_ids, "vertex_ids", np.dtype(np.uint64))
        star_ids = _tet_mesh_vector(cell_ids, "cell_ids", np.dtype(np.uint64))
        targets = np.ascontiguousarray(_points(points, "points", 3))
        if targets.shape[0] != moved_ids.size:
            raise ValueError("points must hold one row per moved vertex.")
        if not np.all(np.isfinite(targets)):
            raise ValueError("Relocation points must be finite.")
        decided = _I32(0)
        edit_status = _I32(0)
        identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
            source_id, source_revision, source_map_id, frame_id
        )
        with self._lock:
            _raise_for_call(
                self._library["phx_mc_tet_mesh_apply_relocation"](
                    self._live(),
                    generation,
                    identity_bound,
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[0]),
                    len(identity_bytes[0]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[1]),
                    len(identity_bytes[1]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[2]),
                    len(identity_bytes[2]),
                    _tet_mesh_identity_pointer(identity_bound, identity_buffers[3]),
                    len(identity_bytes[3]),
                    moved_ids.size,
                    _tet_mesh_pointer(moved_ids),
                    _tet_mesh_pointer(targets),
                    star_ids.size,
                    _tet_mesh_pointer(star_ids),
                    ctypes.byref(decided),
                    ctypes.byref(edit_status),
                ),
                "tet_mesh_apply_relocation",
            )
        return TetMeshEditStatus(edit_status.value) if decided.value else None

    def metric_adapt(
        self,
        expected_generation: int,
        *,
        source_points: np.ndarray,
        source_metrics: np.ndarray,
        source_logarithms: np.ndarray,
        source_vertex_ids: np.ndarray,
        source_cells: np.ndarray,
        vertex_ids: np.ndarray,
        stencil_offsets: np.ndarray,
        stencil_rows: np.ndarray,
        stencil_weights: np.ndarray,
        vertex_target_ids: np.ndarray,
        cell_ids: np.ndarray,
        cell_blocks: np.ndarray,
        cell_target_ids: np.ndarray,
        ancestry_offsets: np.ndarray,
        ancestry_ids: np.ndarray,
        ancestry_kinds: np.ndarray,
        protected_edges: np.ndarray,
        next_ids: tuple[int, int, int, int],
        lower: float,
        topology_operations: bool,
        relocation: bool,
        source_id: str | None = None,
        source_revision: str | None = None,
        source_map_id: str | None = None,
        frame_id: str | None = None,
        exact_source_points: Sequence[Sequence[Fraction]] | None = None,
    ) -> TetMeshMetricAdaptation:
        """Adapt this mesh in place toward unit metric edge length.

        The source is the exact P1 complex (binary64 points, SPD tensors and
        their logarithms, target vertex IDs); every live vertex and cell
        (ascending native ID) carries its stencil, target ID, block and
        source-cell ancestry; ``next_ids`` are fresh native vertex, native
        cell, target vertex and target cell IDs. A fatal commit status
        (stale state, allocation, identifier range) raises.
        ``exact_source_points`` supplies the authored P1 vertex bank when it
        differs from its binary64 realization in ``source_points``.
        """
        generation = _tet_mesh_uint64(expected_generation, "expected_generation")
        banks = (
            np.ascontiguousarray(source_points, dtype=np.float64).reshape((-1, 3)),
            np.ascontiguousarray(source_metrics, dtype=np.float64).reshape((-1, 3, 3)),
            np.ascontiguousarray(source_logarithms, dtype=np.float64).reshape((-1, 3, 3)),
            _tet_mesh_vector(source_vertex_ids, "source_vertex_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(vertex_ids, "vertex_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(stencil_offsets, "stencil_offsets", np.dtype(np.int64)),
            _tet_mesh_vector(stencil_rows, "stencil_rows", np.dtype(np.int32)),
            np.ascontiguousarray(stencil_weights, dtype=np.float64).reshape((-1,)),
            _tet_mesh_vector(vertex_target_ids, "vertex_target_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(cell_ids, "cell_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(cell_blocks, "cell_blocks", np.dtype(np.int32)),
            _tet_mesh_vector(cell_target_ids, "cell_target_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(ancestry_offsets, "ancestry_offsets", np.dtype(np.int64)),
            _tet_mesh_vector(ancestry_ids, "ancestry_ids", np.dtype(np.uint64)),
            _tet_mesh_vector(ancestry_kinds, "ancestry_kinds", np.dtype(np.int32)),
            np.ascontiguousarray(protected_edges, dtype=np.uint64).reshape((-1, 2)),
            np.ascontiguousarray(source_cells, dtype=np.int64).reshape((-1, 4)),
        )
        sources = banks[3].size
        if (
            banks[0].shape[0] != sources
            or banks[1].shape[0] != sources
            or banks[2].shape[0] != sources
        ):
            raise ValueError("The source banks must hold one row per source vertex.")
        vertices, cells = banks[4].size, banks[9].size
        if banks[8].size != vertices:
            raise ValueError("vertex_target_ids must hold one entry per vertex.")
        if any(banks[index].size != cells for index in (10, 11, 14)):
            raise ValueError(
                "cell_blocks, cell_target_ids and ancestry_kinds must hold one entry per cell."
            )
        # The native request has owner counts and raw pointers, not the
        # lengths of the Python buffers. Check every extent before the call.
        for offsets, owners, counts, name in (
            (banks[5], vertices, (banks[6].size, banks[7].size), "stencil_offsets"),
            (banks[12], cells, (banks[13].size,), "ancestry_offsets"),
        ):
            if offsets.size != owners + 1:
                raise ValueError(f"{name} must hold one more entry than its owners.")
            if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
                raise ValueError(f"{name} must start at zero and be nondecreasing.")
            if any(offsets[-1] != count for count in counts):
                raise ValueError(f"{name} must end at the length of each values bank.")
        exact_source = None
        if exact_source_points is not None:
            exact_source = MetricSource(
                banks[0], exact_source_points, banks[16], banks[1], banks[2]
            )
        try:
            if exact_source is not None and exact_source._library is not self._library:
                raise ValueError(
                    "The authored source and mesh must use the same meshcore library."
                )
            request = _MetricAdaptRequest(
                sources,
                banks[0].ctypes.data,
                banks[1].ctypes.data,
                banks[2].ctypes.data,
                banks[3].ctypes.data,
                banks[16].shape[0],
                banks[16].ctypes.data,
                vertices,
                banks[4].ctypes.data,
                banks[5].ctypes.data,
                banks[6].ctypes.data,
                banks[7].ctypes.data,
                banks[8].ctypes.data,
                cells,
                banks[9].ctypes.data,
                banks[10].ctypes.data,
                banks[11].ctypes.data,
                banks[12].ctypes.data,
                banks[13].ctypes.data,
                banks[14].ctypes.data,
                banks[15].shape[0],
                banks[15].ctypes.data,
                *(_tet_mesh_uint64(value, "next_ids") for value in next_ids),
                lower,
                topology_operations,
                relocation,
                None if exact_source is None else exact_source._handle,
            )
            edit_status = _I32(0)
            handle = _P()
            identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
                source_id, source_revision, source_map_id, frame_id
            )
            try:
                with self._lock:
                    _raise_for_call(
                        self._library["phx_mc_tet_mesh_metric_adapt"](
                            self._live(),
                            generation,
                            identity_bound,
                            _tet_mesh_identity_pointer(
                                identity_bound, identity_buffers[0]
                            ),
                            len(identity_bytes[0]),
                            _tet_mesh_identity_pointer(
                                identity_bound, identity_buffers[1]
                            ),
                            len(identity_bytes[1]),
                            _tet_mesh_identity_pointer(
                                identity_bound, identity_buffers[2]
                            ),
                            len(identity_bytes[2]),
                            _tet_mesh_identity_pointer(
                                identity_bound, identity_buffers[3]
                            ),
                            len(identity_bytes[3]),
                            ctypes.byref(request),
                            ctypes.byref(edit_status),
                            ctypes.byref(handle),
                        ),
                        "tet_mesh_metric_adapt",
                    )
                status = TetMeshEditStatus(edit_status.value)
                if status is not TetMeshEditStatus.APPLIED or not handle.value:
                    raise RuntimeError(
                        f"Native metric adaptation failed with {status.name}."
                    )
                return self._metric_adaptation(handle)
            finally:
                if handle.value:
                    self._library["phx_mc_metric_adaptation_free"](handle)
        finally:
            if exact_source is not None:
                exact_source.close()

    def _metric_adaptation(self, handle: ctypes.c_void_p, /) -> TetMeshMetricAdaptation:
        sizes = np.zeros(6, dtype=np.int64)
        _raise_for_call(
            self._library["phx_mc_metric_adaptation_sizes"](handle, sizes.ctypes.data),
            "metric_adaptation_sizes",
        )
        vertices, terms, cells, ancestors, relations, unrepresentable = sizes.tolist()
        status = np.zeros(1, dtype=np.int32)
        passes = np.zeros(1, dtype=np.int64)
        counters = np.empty(11, dtype=np.int64)
        out = {
            "vertex_ids": np.zeros(vertices, dtype=np.uint64),
            "vertex_target_ids": np.zeros(vertices, dtype=np.uint64),
            "stencil_offsets": np.zeros(vertices + 1, dtype=np.int64),
            "stencil_rows": np.zeros(terms, dtype=np.int32),
            "stencil_weights": np.zeros(terms, dtype=np.float64),
            "metrics": np.zeros((vertices, 3, 3), dtype=np.float64),
            "cell_ids": np.zeros(cells, dtype=np.uint64),
            "cell_target_ids": np.zeros(cells, dtype=np.uint64),
            "cell_blocks": np.zeros(cells, dtype=np.int32),
            "ancestry_offsets": np.zeros(cells + 1, dtype=np.int64),
            "ancestry_ids": np.zeros(ancestors, dtype=np.uint64),
            "ancestry_kinds": np.zeros(cells, dtype=np.int32),
            "cell_relocated": np.zeros(cells, dtype=np.int8),
            "vertex_relation_sources": np.zeros(relations, dtype=np.uint64),
            "vertex_relation_targets": np.zeros(relations, dtype=np.uint64),
            "vertex_relation_kinds": np.zeros(relations, dtype=np.int32),
            "unrepresentable_edges": np.zeros((unrepresentable, 2), dtype=np.uint64),
        }
        banks = _MetricAdaptationOutput(
            status.ctypes.data,
            passes.ctypes.data,
            counters.ctypes.data,
            *(array.ctypes.data for array in out.values()),
        )
        _raise_for_call(
            self._library["phx_mc_metric_adaptation_export"](
                handle, ctypes.byref(banks), counters.size
            ),
            "metric_adaptation_export",
        )
        edge_count = _I64()
        region = _I32()
        values = (_F64 * 4)()
        _raise_for_call(
            self._library["phx_mc_metric_adaptation_closed_measurements"](
                handle, ctypes.byref(edge_count), ctypes.byref(region), values
            ),
            "metric_adaptation_closed_measurements",
        )
        if edge_count.value < 0:
            raise MeshcoreError(
                MeshcoreStatus.INTERNAL_ERROR,
                "metric_adaptation_closed_measurements: negative edge count",
            )
        closed_measurements = (
            _MetricClosedMeasurements(edge_count.value, region.value, *values)
            if edge_count.value
            else None
        )
        return TetMeshMetricAdaptation(
            int(status[0]),
            int(passes[0]),
            counters,
            out["vertex_ids"],
            out["vertex_target_ids"],
            out["stencil_offsets"],
            out["stencil_rows"],
            out["stencil_weights"],
            out["metrics"],
            out["cell_ids"],
            out["cell_target_ids"],
            out["cell_blocks"],
            out["ancestry_offsets"],
            out["ancestry_ids"],
            out["ancestry_kinds"],
            out["cell_relocated"],
            np.stack(
                (out["vertex_relation_sources"], out["vertex_relation_targets"]), axis=1
            ),
            out["vertex_relation_kinds"],
            out["unrepresentable_edges"],
            closed_measurements,
        )

    def apply_edit(self, edit: TetMeshEdit) -> TetMeshEditStatus:
        with self._lock:
            _raise_for_call(
                self._library["phx_mc_tet_mesh_clear_implicit_facet_refusal"](
                    self._live()
                ),
                "tet_mesh_clear_implicit_facet_refusal",
            )
        if not isinstance(edit, TetMeshEdit):
            raise TypeError("edit must be a TetMeshEdit.")
        generation = _tet_mesh_uint64(edit.expected_generation, "expected_generation")
        kind = TetMeshEditKind(edit.kind)
        collapse_pairs = _tet_edit_optional_rows(
            edit.collapse_pairs, "collapse_pairs", 2, np.dtype(np.uint64)
        )
        split_edges = _tet_edit_optional_rows(
            edit.split_edges, "split_edges", 2, np.dtype(np.uint64)
        )
        # Each pair names its own removed vertex and survivor: the C request
        # takes them as two dense columns of ``collapse_pairs``.
        collapse_pair_removed = np.ascontiguousarray(
            collapse_pairs[:, 0], dtype=np.uint64
        )
        collapse_survivors = np.ascontiguousarray(collapse_pairs[:, 1], dtype=np.uint64)
        collapse_removed = (
            collapse_pair_removed
            if edit.removed_vertex_ids is None
            else _tet_mesh_vector(
                edit.removed_vertex_ids, "removed_vertex_ids", np.dtype(np.uint64)
            )
        )
        removed_cells = _tet_edit_optional_vector(
            edit.removed_cell_ids, "removed_cell_ids", np.dtype(np.uint64)
        )
        vtx = _validate_tet_edit_vertex_changes(edit, split_edges)
        cells = _validate_tet_edit_cell_changes(edit)
        bdy = _validate_tet_edit_boundary_changes(edit)
        periodic_payload = (
            None
            if edit.periodic is None
            else _tet_mesh_periodic_edit_payload(edit.periodic)
        )
        request = _TetMeshEditRequest()
        request.expected_generation = generation
        request.kind = int(kind)
        pointer_banks = (
            ("collapse_pair_count", collapse_pairs),
            ("collapse_removed_ids", collapse_pair_removed),
            ("collapse_survivor_ids", collapse_survivors),
            ("split_edge_count", split_edges),
            ("split_edges", split_edges),
            ("removed_vertex_count", collapse_removed),
            ("removed_vertex_ids", collapse_removed),
            ("removed_cell_count", removed_cells),
            ("removed_cell_ids", removed_cells),
            ("changed_vertex_count", vtx.changed_ids),
            ("changed_vertex_ids", vtx.changed_ids),
            ("changed_vertex_points", vtx.changed_points),
            ("changed_witness_strata", vtx.changed_strata),
            ("changed_witness_entities", vtx.changed_entities),
            ("changed_witness_parameters", vtx.changed_parameters),
            ("changed_witness_deviations", vtx.changed_deviations),
            ("changed_protection_radii", vtx.changed_radii),
            ("changed_protected_vertices", vtx.changed_protected),
            ("changed_edge_witness_present", vtx.edge_witness_present),
            ("changed_edge_witness_endpoints", vtx.edge_witness_endpoints),
            ("changed_edge_parameters", vtx.edge_parameters),
            ("changed_vertex_ancestry_offsets", vtx.ancestry_offsets),
            ("changed_vertex_ancestor_ids", vtx.ancestor_ids),
            ("changed_vertex_ancestor_winding", vtx.ancestor_winding),
            ("changed_vertex_ancestry_weights", vtx.ancestry_weights),
            ("replacement_cell_count", cells.replacement_cell_ids),
            ("replacement_cell_ids", cells.replacement_cell_ids),
            ("replacement_cell_vertices", cells.replacement_cells),
            ("replacement_cell_facet_sources", cells.replacement_cell_sources),
            ("replacement_regions", cells.replacement_regions),
            ("removed_facet_count", bdy.removed_facets),
            ("replacement_cell_ancestry_offsets", cells.ancestry_offsets),
            ("replacement_cell_ancestor_ids", cells.ancestor_ids),
            ("removed_facet_ids", bdy.removed_facets),
            ("replacement_facet_count", bdy.replacement_facet_ids),
            ("replacement_facet_ids", bdy.replacement_facet_ids),
            ("replacement_facet_vertices", bdy.replacement_facets),
            ("replacement_facet_sources", bdy.replacement_facet_sources),
            ("replacement_facet_orientations", bdy.replacement_facet_orientations),
            ("replacement_protected_facets", bdy.replacement_protected_facets),
            ("removed_segment_count", bdy.removed_segments),
            ("removed_segment_ids", bdy.removed_segments),
            ("replacement_segment_count", bdy.replacement_segment_ids),
            ("replacement_segment_ids", bdy.replacement_segment_ids),
            ("replacement_segment_vertices", bdy.replacement_segments),
            ("replacement_segment_sources", bdy.replacement_segment_sources),
            ("replacement_protected_segments", bdy.replacement_protected_segments),
        )
        request.changed_vertex_ancestry_count = (
            0 if vtx.ancestor_ids is None else vtx.ancestor_ids.size
        )
        request.replacement_cell_ancestry_count = (
            0 if cells.ancestor_ids is None else cells.ancestor_ids.size
        )
        for name, value in pointer_banks:
            if name.endswith("_count"):
                setattr(request, name, 0 if value is None else value.shape[0])
            else:
                setattr(request, name, _tet_mesh_pointer(value))
        with self._lock:
            identity = self._identity()
            requested_identity = (
                edit.source_id,
                edit.source_revision,
                edit.source_map_id,
                edit.frame_id,
            )
            if all(value is None for value in requested_identity):
                requested_identity = (
                    identity.source_id if identity.identity_bound else None,
                    identity.source_revision if identity.identity_bound else None,
                    identity.source_map_id if identity.identity_bound else None,
                    identity.frame_id if identity.identity_bound else None,
                )
            identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
                *requested_identity
            )
            request.identity_bound = identity_bound
            request.source_id = _tet_mesh_identity_pointer(
                identity_bound, identity_buffers[0]
            )
            request.source_id_length = len(identity_bytes[0])
            request.source_revision = _tet_mesh_identity_pointer(
                identity_bound, identity_buffers[1]
            )
            request.source_revision_length = len(identity_bytes[1])
            request.source_map_id = _tet_mesh_identity_pointer(
                identity_bound, identity_buffers[2]
            )
            request.source_map_id_length = len(identity_bytes[2])
            request.frame_id = _tet_mesh_identity_pointer(
                identity_bound, identity_buffers[3]
            )
            request.frame_id_length = len(identity_bytes[3])
            request.periodic = (
                None
                if periodic_payload is None
                else ctypes.cast(ctypes.pointer(periodic_payload.view), _P)
            )
            # A refusal the exact local probe decides needs no staged commit.
            decided = _I32()
            edit_status = _I32()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_probe_edit"](
                    self._live(),
                    ctypes.byref(request),
                    ctypes.addressof(decided),
                    ctypes.addressof(edit_status),
                ),
                "tet_mesh_probe_edit",
            )
            if decided.value:
                return TetMeshEditStatus(edit_status.value)
            _raise_for_call(
                self._library["phx_mc_tet_mesh_apply_edit"](
                    self._live(), ctypes.byref(request), ctypes.addressof(edit_status)
                ),
                "tet_mesh_apply_edit",
            )
            return TetMeshEditStatus(edit_status.value)

    def _vertex_size_array(self, sizes: object | None) -> np.ndarray:
        """Validated per-vertex size targets (snapshot order); empty for None."""
        if sizes is None:
            return np.empty((0,), dtype=np.float64)
        size_array = _real_array(sizes, "sizes")
        expected = np.empty((PHX_MC_TET_MESH_SNAPSHOT_SIZES,), dtype=np.int64)
        _raise_for_call(
            self._library["phx_mc_tet_mesh_snapshot_sizes"](
                self._live(), expected.ctypes.data
            ),
            "tet_mesh_snapshot_sizes",
        )
        if size_array.shape != (int(expected[0]),):
            raise ValueError("sizes must have one value per current mesh vertex.")
        return size_array

    def refine(
        self, *, radius_edge_bound: float | None, sizes: object | None = None
    ) -> TetMeshRun:
        """Circumcenter refinement to the radius-edge bound and size targets.

        ``radius_edge_bound=None`` requests no radius-edge target.

        ``sizes`` (one circumradius target per current vertex, 0 for none) becomes
        the mesh's retained size field; ``None`` keeps the retained field. On a
        fixed boundary with a target at every vertex, the interior is first
        seeded with the body-centered cubic lattice whose cells meet the
        smallest target (where the target is within 2 % of it, at least half a
        lattice spacing from the boundary), then refined as above.
        """
        from .._exact_kernels import exact_kernel_parallelism

        radius_edge = _tet_radius_target(radius_edge_bound)
        with self._lock:
            identity = self._identity()
            identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
                identity.source_id if identity.identity_bound else None,
                identity.source_revision if identity.identity_bound else None,
                identity.source_map_id if identity.identity_bound else None,
                identity.frame_id if identity.identity_bound else None,
            )
            size_array = self._vertex_size_array(sizes)
            edit_status, run_status = _I32(), _I32()
            inserted, unmet = _I64(), _I64()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_refine_circumcenters"](
                    self._live(),
                    identity.generation,
                    identity_bound,
                    *_tet_mesh_identity_arguments(
                        identity_bound, identity_bytes, identity_buffers
                    ),
                    0.0 if radius_edge is None else radius_edge,
                    size_array.size,
                    _tet_mesh_pointer(size_array),
                    ctypes.addressof(edit_status),
                    ctypes.addressof(run_status),
                    ctypes.addressof(inserted),
                    ctypes.addressof(unmet),
                    exact_kernel_parallelism(),
                ),
                "tet_mesh_refine_circumcenters",
            )
            return TetMeshRun(
                TetMeshEditStatus(edit_status.value),
                MeshcoreStatus(run_status.value),
                int(inserted.value),
                0,
                0,
                int(unmet.value),
            )

    def improve(
        self,
        *,
        radius_edge_bound: float | None,
        min_dihedral_degrees: float,
        minimum_relative_determinant: float = 0.0,
        sizes: object | None = None,
        boundary_collapse_quality: bool = False,
        original_vertex_ids: object | None = None,
        max_ring_workspace_bytes: int = DEFAULT_RING_WORKSPACE_BYTES,
    ) -> TetMeshRun:
        """Quality improvement gated by the determinant floor and the size field.

        The determinant floor is ``minimum_relative_determinant`` or 2^-22,
        whichever is larger: below 2^-22 a cell's binary64 metric determinant
        det(E^T E) cannot be certified positive, so such cells are repaired
        (or reported) whatever floor is requested. No edit creates a cell whose
        circumradius exceeds its size target by more than the largest excess
        among the cells it removes (none where they were within target), except
        one removing a degenerate cell. ``sizes`` follows :meth:`refine`
        (``None`` keeps the retained field, e.g. refinement's). The run reports
        its score quantum. ``radius_edge_bound=None`` requests no radius-edge target.
        """
        if (
            type(max_ring_workspace_bytes) is not int
            or not 0 < max_ring_workspace_bytes < 2**64
        ):
            raise ValueError("max_ring_workspace_bytes must be a positive uint64 count.")
        radius_edge = _tet_radius_target(radius_edge_bound)
        minimum_angle = finite_real_scalar(min_dihedral_degrees, "min_dihedral_degrees")
        determinant_floor = finite_real_scalar(
            minimum_relative_determinant, "minimum_relative_determinant"
        )
        if not isinstance(boundary_collapse_quality, bool):
            raise TypeError("boundary_collapse_quality must be bool.")
        anchors = _tet_mesh_vector(
            np.empty((0,), dtype=np.uint64)
            if original_vertex_ids is None
            else original_vertex_ids,
            "original_vertex_ids",
            np.dtype(np.uint64),
        )
        if boundary_collapse_quality != bool(anchors.size):
            raise ValueError(
                "Boundary collapse quality requires exactly one nonempty original vertex bank."
            )
        with self._lock:
            identity = self._identity()
            identity_bound, identity_bytes, identity_buffers = _tet_mesh_identity_payload(
                identity.source_id if identity.identity_bound else None,
                identity.source_revision if identity.identity_bound else None,
                identity.source_map_id if identity.identity_bound else None,
                identity.frame_id if identity.identity_bound else None,
            )
            size_array = self._vertex_size_array(sizes)
            edit_status, run_status = _I32(), _I32()
            inserted, collapsed, relocated, unmet = _I64(), _I64(), _I64(), _I64()
            score_quantum = _F64()
            required_ring_workspace = _U64()
            _raise_for_call(
                self._library["phx_mc_tet_mesh_improve_bounded"](
                    self._live(),
                    identity.generation,
                    identity_bound,
                    *_tet_mesh_identity_arguments(
                        identity_bound, identity_bytes, identity_buffers
                    ),
                    0.0 if radius_edge is None else radius_edge,
                    minimum_angle,
                    determinant_floor,
                    int(boundary_collapse_quality),
                    anchors.size,
                    _tet_mesh_pointer(anchors),
                    size_array.size,
                    _tet_mesh_pointer(size_array),
                    max_ring_workspace_bytes,
                    ctypes.addressof(required_ring_workspace),
                    ctypes.addressof(edit_status),
                    ctypes.addressof(run_status),
                    ctypes.addressof(inserted),
                    ctypes.addressof(collapsed),
                    ctypes.addressof(relocated),
                    ctypes.addressof(unmet),
                    ctypes.addressof(score_quantum),
                ),
                "tet_mesh_improve_quality",
            )
            return TetMeshRun(
                TetMeshEditStatus(edit_status.value),
                MeshcoreStatus(run_status.value),
                int(inserted.value),
                int(collapsed.value),
                int(relocated.value),
                int(unmet.value),
                float(score_quantum.value),
                required_ring_workspace.value,
                max_ring_workspace_bytes,
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._library["phx_mc_tet_mesh_free"](self._handle)
                self._handle = ctypes.c_void_p()
                self._closed = True

    def __enter__(self) -> TetMesh3D:
        self._live()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def __del__(self) -> None:
        library = getattr(self, "_library", None)
        handle = getattr(self, "_handle", None)
        closed = getattr(self, "_closed", True)
        if not closed and library is not None and handle is not None and handle.value:
            self._handle = ctypes.c_void_p()
            self._closed = True
            try:
                library["phx_mc_tet_mesh_free"](handle)
            except BaseException:
                pass


register_signatures(
    {
        "phx_mc_tet_mesh_create": (
            _I32,
            (ctypes.POINTER(_TetMeshCreateRequest),),
        ),
        "phx_mc_tet_mesh_create_with_affine_metric": (
            _I32,
            (ctypes.POINTER(_TetMeshCreateRequest), _P),
        ),
        "phx_mc_tet_mesh_create_with_implicit": (
            _I32,
            (ctypes.POINTER(_TetMeshCreateRequest), ctypes.POINTER(_TetImplicitSource)),
        ),
        "phx_mc_tet_mesh_create_from_plc": (
            _I32,
            (_P, ctypes.POINTER(_TetMeshCreateRequest), _P, _I32),
        ),
        "phx_mc_tet_mesh_bind_implicit": (_I32, (_P, ctypes.POINTER(_TetImplicitSource))),
        "phx_mc_tet_mesh_implicit_source": (
            _I32,
            (_P, ctypes.POINTER(_TetImplicitSource)),
        ),
        "phx_mc_tet_mesh_protect_facet_sources": (_I32, (_P, _I64, _P)),
        "phx_mc_tet_mesh_snapshot_sizes": (_I32, (_P, _P)),
        "phx_mc_tet_mesh_identity_sizes": (_I32, (_P, _P, _P, _P, _P, _P, _P)),
        "phx_mc_tet_mesh_periodic_identity_sizes": (
            _I32,
            (_P, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tet_mesh_periodic_identity": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _P, _I64, _P, _I64, _P),
        ),
        "phx_mc_tet_mesh_identity": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I64, _P, _I64, _P),
        ),
        "phx_mc_tet_mesh_unmet_count": (_I32, (_P, _P)),
        "phx_mc_tet_mesh_unmet": (_I32, (_P, _I64, _P, _P, _P, _P, _P, _P, _P, _P)),
        "phx_mc_tet_mesh_evaluate_quality": (
            _I32,
            (_P, _U64, _F64, _F64, _F64, _I64, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tet_mesh_evaluate_candidate_quality": (
            _I32,
            (_P, _U64, _I64, _P, _F64, _F64, _F64, _I64, _P, _P, _P, _P, _P),
        ),
        "phx_mc_tet_mesh_plane_record_count": (_I32, (_P, _P)),
        "phx_mc_tet_mesh_plane_records": (_I32, (_P, _I64, _P, _P, _P, _P)),
        "phx_mc_tet_mesh_snapshot": (
            _I32,
            (_P, ctypes.POINTER(_TetMeshSnapshotRequest)),
        ),
        "phx_mc_tet_mesh_apply_edit": (
            _I32,
            (_P, ctypes.POINTER(_TetMeshEditRequest), _P),
        ),
        "phx_mc_tet_mesh_probe_edit": (
            _I32,
            (_P, ctypes.POINTER(_TetMeshEditRequest), _P, _P),
        ),
        "phx_mc_tet_mesh_probe_relocations": (
            _I32,
            (
                _P,
                _U64,
                _I32,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
            ),
        ),
        "phx_mc_tet_mesh_apply_relocation": (
            _I32,
            (
                _P,
                _U64,
                _I32,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                ctypes.POINTER(_I32),
                ctypes.POINTER(_I32),
            ),
        ),
        "phx_mc_tet_mesh_metric_adapt": (
            _I32,
            (
                _P,
                _U64,
                _I32,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                ctypes.POINTER(_MetricAdaptRequest),
                ctypes.POINTER(_I32),
                ctypes.POINTER(_P),
            ),
        ),
        "phx_mc_metric_adaptation_sizes": (_I32, (_P, _P)),
        "phx_mc_metric_adaptation_export": (
            _I32,
            (_P, ctypes.POINTER(_MetricAdaptationOutput), _I64),
        ),
        "phx_mc_metric_adaptation_closed_measurements": (
            _I32,
            (_P, ctypes.POINTER(_I64), ctypes.POINTER(_I32), ctypes.POINTER(_F64)),
        ),
        "phx_mc_metric_adaptation_free": (None, (_P,)),
        "phx_mc_tet_mesh_implicit_facet_refusal": (
            _I32,
            (_P, ctypes.POINTER(_TetMeshImplicitFacetRefusal)),
        ),
        "phx_mc_tet_mesh_clear_implicit_facet_refusal": (_I32, (_P,)),
        "phx_mc_tet_mesh_refine_circumcenters": (
            _I32,
            (
                _P,
                _U64,
                _I32,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _F64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I32,
            ),
        ),
        "phx_mc_tet_mesh_improve_bounded": (
            _I32,
            (
                _P,
                _U64,
                _I32,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _F64,
                _F64,
                _F64,
                _I32,
                _I64,
                _P,
                _I64,
                _P,
                _U64,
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
        "phx_mc_tet_mesh_free": (None, (_P,)),
    }
)
