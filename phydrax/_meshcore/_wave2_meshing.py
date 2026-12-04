#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host ctypes bindings for Wave 2A-4 native meshing, curved location, cut-cell, and implicit kernels."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    meshcore_available,
    MeshcoreStatus,
    MeshcoreUnavailableError,
    register_signatures,
)


# ---------------------------------------------------------------------------
# C ABI Structure definitions matching native/meshcore/include/phx_mesh_wave2.h
# ---------------------------------------------------------------------------


class _MetricAdapt2DRequest(ctypes.Structure):
    _fields_ = [
        ("vertex_count", _I64),
        ("points", _P),
        ("metrics", _P),
        ("vertex_ids", _P),
        ("fixed_vertices", _P),
        ("cell_count", _I64),
        ("cells", _P),
        ("cell_ids", _P),
        ("cell_classes", _P),
        ("edge_count", _I64),
        ("edges", _P),
        ("edge_classes", _P),
        ("protected_edges", _P),
        ("orbit_keys", _P),
        ("next_vertex_id", _I64),
        ("next_cell_id", _I64),
        ("topology_operations", _I32),
        ("relocation", _I32),
        ("max_passes", _I32),
        ("lower_length", _F64),
        ("upper_length", _F64),
    ]


class _MetricAdapt2DResult(ctypes.Structure):
    _fields_ = [
        ("vertex_capacity", _I64),
        ("cell_capacity", _I64),
        ("stencil_capacity", _I64),
        ("ancestry_capacity", _I64),
        ("vertex_count", _I64),
        ("cell_count", _I64),
        ("stencil_entry_count", _I64),
        ("ancestry_entry_count", _I64),
        ("points", _P),
        ("metrics", _P),
        ("vertex_ids", _P),
        ("stencil_offsets", _P),
        ("stencil_source_rows", _P),
        ("stencil_weights", _P),
        ("cells", _P),
        ("cell_ids", _P),
        ("cell_classes", _P),
        ("cell_lineage_ranks", _P),
        ("ancestry_offsets", _P),
        ("ancestry_source_ids", _P),
        ("counts", _I64 * 11),
        ("measures", _F64 * 4),
    ]


class _PrismLayersExtRequest(ctypes.Structure):
    _fields_ = [
        ("vertex_count", _I64),
        ("vertices", _P),
        ("face_count", _I64),
        ("faces", _P),
        ("face_arity", _P),
        ("face_grow", _P),
        ("layer_count", _I32),
        ("heights", _P),
        ("feature_angle_degrees", _F64),
        ("minimum_scale", _F64),
        ("reduction_factor", _F64),
        ("smoothing_iterations", _I32),
        ("collision_policy", _I32),
        ("corner_policy", _I32),
        ("prove", _I32),
        ("obstacle_vertex_count", _I64),
        ("obstacle_vertices", _P),
        ("obstacle_tri_count", _I64),
        ("obstacle_triangles", _P),
        ("vertex_orbits", _P),
        ("column_directions", _P),
        ("source_normals", _P),
        ("source_shape_operators", _P),
    ]


class _PrismLayersExtResult(ctypes.Structure):
    _fields_ = [
        ("column_capacity", _I64),
        ("column_count", _I64),
        ("points", _P),
        ("column_vertex", _P),
        ("displacement", _P),
        ("scale", _P),
        ("active_layers", _P),
        ("vertex_kind", _P),
        ("stats", _P),
    ]


class _Overset2DParts(ctypes.Structure):
    _fields_ = [
        ("part_count", _I32),
        ("vertex_offsets", _P),
        ("vertices", _P),
        ("cell_offsets", _P),
        ("cells", _P),
        ("cell_ids", _P),
        ("cell_excluded", _P),
        ("edge_offsets", _P),
        ("edges", _P),
        ("edge_roles", _P),
        ("priorities", _P),
        ("name_ranks", _P),
        ("fringe_layers", _I32),
        ("donor_priority", _I32),
        ("fringe_donors", _I32),
        ("prove", _I32),
    ]


class _Overset2DResult(ctypes.Structure):
    _fields_ = [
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
    ]


class _OversetPolyParts(ctypes.Structure):
    _fields_ = [
        ("part_count", _I32),
        ("vertex_offsets", _P),
        ("vertices", _P),
        ("cell_offsets", _P),
        ("cell_ids", _P),
        ("cell_excluded", _P),
        ("cell_face_offsets", _P),
        ("cell_faces", _P),
        ("cell_face_orient", _P),
        ("total_face_count", _I64),
        ("face_vertex_offsets", _P),
        ("face_vertices", _P),
        ("ext_face_offsets", _P),
        ("ext_face_indices", _P),
        ("ext_face_roles", _P),
        ("priorities", _P),
        ("name_ranks", _P),
        ("fringe_layers", _I32),
        ("donor_priority", _I32),
        ("fringe_donors", _I32),
        ("prove", _I32),
    ]


class _OversetPolyResult(ctypes.Structure):
    _fields_ = [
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
    ]


class _AmrCutCellOutput(ctypes.Structure):
    _fields_ = [
        ("component_capacity", _I64),
        ("vertex_capacity", _I64),
        ("face_capacity", _I64),
        ("face_vertex_capacity", _I64),
        ("simplex_capacity", _I64),
        ("component_count", _I64),
        ("vertex_count", _I64),
        ("face_count", _I64),
        ("face_vertex_count", _I64),
        ("simplex_count", _I64),
        ("full_measure", _F64),
        ("fluid_measure", _F64),
        ("vertex_is_cut", _P),
        ("vertex_grid_keys", _P),
        ("vertex_edge_frac", _P),
        ("vertex_points", _P),
        ("vertex_references", _P),
        ("vertex_body_tags", _P),
        ("comp_measures", _P),
        ("comp_centroids", _P),
        ("comp_face_offsets", _P),
        ("comp_simplex_offsets", _P),
        ("face_vertex_offsets", _P),
        ("face_vertices", _P),
        ("face_kinds", _P),
        ("face_axes", _P),
        ("face_sides", _P),
        ("face_body_tags", _P),
        ("simplex_points", _P),
    ]


class _ExactPlaneClipOutput(ctypes.Structure):
    _fields_ = [
        ("vertex_capacity", _I64),
        ("face_capacity", _I64),
        ("face_vertex_capacity", _I64),
        ("word_limbs", _I32),
        ("vertex_count", _I64),
        ("face_count", _I64),
        ("face_vertex_count", _I64),
        ("coord_num", _P),
        ("coord_den", _P),
        ("coord_f64", _P),
        ("active_plane_mask", _P),
        ("face_plane_index", _P),
        ("face_offsets", _P),
        ("face_vertices", _P),
    ]


class _FractureVoronoiOutput(ctypes.Structure):
    _fields_ = [
        ("cell_capacity", _I64),
        ("vertex_capacity", _I64),
        ("face_capacity", _I64),
        ("fv_capacity", _I64),
        ("cell_count", _I64),
        ("vertex_count", _I64),
        ("face_count", _I64),
        ("fv_count", _I64),
        ("cell_vertex_offsets", _P),
        ("cell_face_offsets", _P),
        ("vertices", _P),
        ("face_vertex_offsets", _P),
        ("face_vertices", _P),
        ("face_normals", _P),
    ]


class _BvhTreeView(ctypes.Structure):
    _fields_ = [
        ("node_count", _I64),
        ("leaf_count", _I64),
        ("leaf_width", _I64),
        ("item_count", _I64),
        ("node_min", _P),
        ("node_max", _P),
        ("node_size", _P),
        ("left", _P),
        ("right", _P),
        ("leaf", _P),
        ("leaf_items", _P),
        ("item_min", _P),
        ("item_max", _P),
    ]


class _MappedLocateRequest(ctypes.Structure):
    _fields_ = [
        ("tree", _P),
        ("ref_dim", _I32),
        ("ambient_dim", _I32),
        ("cell_kind", _I32),
        ("cell_count", _I64),
        ("cell_mask", _P),
        ("cell_poly_valid", _P),
        ("term_offsets", _P),
        ("term_exponents", _P),
        ("term_coeffs", _P),
        ("query_count", _I64),
        ("query_points", _P),
        ("residual_tolerance", _F64),
        ("reference_tolerance", _F64),
        ("parameter_resolution", _F64),
        ("max_subdivisions", _I32),
        ("parallelism", _I32),
    ]


class _MappedLocateOutput(ctypes.Structure):
    _fields_ = [
        ("pair_capacity", _I64),
        ("pair_count", _I64),
        ("pair_points", _P),
        ("pair_cells", _P),
        ("pair_status", _P),
        ("pair_reference", _P),
        ("pair_enclosure_lower", _P),
        ("pair_enclosure_upper", _P),
        ("pair_residual", _P),
        ("pair_condition", _P),
        ("pair_steps", _P),
        ("pair_selected_rows", _P),
    ]


class _ImplicitOctreeRequest(ctypes.Structure):
    _fields_ = [
        ("instructions", _P),
        ("instruction_count", _I64),
        ("indices", _P),
        ("index_count", _I64),
        ("parameters", _P),
        ("parameter_count", _I64),
        ("seeds_lower", _P),
        ("seeds_upper", _P),
        ("workspace_size", _I64),
        ("value_output_idx", _I64),
        ("grad_output_indices", _P),
        ("domain_lower", _F64 * 3),
        ("domain_upper", _F64 * 3),
        ("target_level", _I32),
        ("parallelism", _I32),
    ]


class _ImplicitOctreeOutput(ctypes.Structure):
    _fields_ = [
        ("leaf_capacity", _I64),
        ("surface_capacity", _I64),
        ("leaf_count", _I64),
        ("surface_count", _I64),
        ("deepest_level", _I32),
        ("status_flags", _I32),
        ("leaf_levels", _P),
        ("leaf_indices", _P),
        ("leaf_boxes", _P),
        ("leaf_value_lower", _P),
        ("leaf_value_upper", _P),
        ("leaf_grad_lower", _P),
        ("leaf_grad_upper", _P),
        ("surface_rows", _P),
    ]


# ---------------------------------------------------------------------------
# Signature registration + lazy symbol resolver
# ---------------------------------------------------------------------------

_SIGNATURES_MAP: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_mc_metric2d_edge_lengths": (_I32, (_I64, _P, _P, _I64, _P, _P)),
    "phx_mc_metric2d_log_euclidean_mean": (_I32, (_I64, _I64, _P, _P, _P)),
    "phx_mc_metric2d_pullback": (_I32, (_I64, _P, _P, _P, _P)),
    "phx_mc_metric2d_triangle_quality": (_I32, (_I64, _P, _P)),
    "phx_mc_metric2d_locate": (
        _I32,
        (_I64, _P, _I64, _P, _P, _I64, _P, _F64, _P, _P, _P),
    ),
    "phx_mc_surface_physical_angle_flips": (
        _I32,
        (_I64, _P, _P, _I64, _P, _I64, _P, _P, _P, _F64, _F64, _P),
    ),
    "phx_mc_metric2d_adapt": (_I32, (_P, _P)),
    "phx_mc_mixed_close_templates": (
        _I32,
        (_I64, _P, _P, _P, _I64, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_prism_layers_extended": (_I32, (_P, _P)),
    "phx_mc_prism_certify_tri_collisions": (
        _I32,
        (_I64, _P, _I64, _I64, _I64, _P, _P, _P, _I32, _P, _P),
    ),
    "phx_mc_overset_assemble_2d": (_I32, (_P, _P)),
    "phx_mc_overset_assemble_polyhedral": (_I32, (_P, _P)),
    "phx_mc_clip_simplices_batch": (
        _I32,
        (_I32, _I64, _P, _P, _P, _F64, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_amr_cut_cell_2d": (
        _I32,
        (_P, _I64, _P, _P, _F64, _P, _P, _P, _P, _P),
    ),
    "phx_mc_amr_cut_cell_3d": (
        _I32,
        (_P, _I64, _P, _P, _F64, _P, _P, _P, _P, _P),
    ),
    "phx_mc_iga_uv_classify_polygon": (_I32, (_I64, _P, _I64, _P, _F64, _P)),
    "phx_mc_iga_uv_loops_intersect": (_I32, (_I64, _P, _I64, _P, _F64, _P)),
    "phx_mc_iga_uv_clip_polygons_box": (
        _I32,
        (_I64, _P, _P, _I64, _P, _I64, _P, _P, _P),
    ),
    "phx_mc_clip_tet_halfspaces_exact": (
        _I32,
        (_P, _P, _I32, _I32, _P, _P, _P, _P, _P),
    ),
    "phx_mc_fracture_clip_cell_plane": (
        _I32,
        (
            _I64,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            _I64,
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
    "phx_mc_fracture_clip_voronoi_cells": (
        _I32,
        (_I64, _P, _I64, _P, _P, _P, _I64, _P, _F64, _F64, _P),
    ),
    "phx_mc_fracture_coplanar_interfaces": (
        _I32,
        (
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            _F64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_mapped_locate_polynomial": (_I32, (_P, _P)),
    "phx_mc_mapped_eval_jacobians": (
        _I32,
        (_I32, _I32, _I64, _P, _P, _P, _I64, _P, _P, _P),
    ),
    "phx_mc_implicit_octree_subdivide": (_I32, (_P, _P)),
    "phx_mc_implicit_bisect_edges": (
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
            _I64,
            _P,
            _P,
            _F64,
            _I64,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_implicit_exact_ear_clip": (
        _I32,
        (_I64, _P, _I64, _P, _P, _I64, _P, _P, _P, _P),
    ),
    "phx_mc_implicit_certify_triangles": (_I32, (_I64, _P, _P, _P, _P, _P)),
    "phx_mc_implicit_contour_cells": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
}

register_signatures(_SIGNATURES_MAP)


def _resolve_symbol(name: str, /) -> Any:
    if not meshcore_available():
        return None
    try:
        library = _load_library()
    except MeshcoreUnavailableError:
        return None
    try:
        return library[name]
    except KeyError:
        return None


def _check_status_or_escalate(status: int, operation: str, /) -> bool:
    """Return True on OK, False on documented domain escalation, else raise."""
    if status == MeshcoreStatus.OK:
        return True
    if status in (MeshcoreStatus.RANGE_ERROR, MeshcoreStatus.UNRESOLVED):
        return False
    _raise_for_call(status, operation)
    return False


# ---------------------------------------------------------------------------
# 1. Anisotropic 2D metric adaptation, surface pullback & mixed closure
# ---------------------------------------------------------------------------


def metric2d_edge_lengths(
    points: NDArray[np.float64],
    metrics: NDArray[np.float64],
    edges: NDArray[np.int64],
    /,
) -> NDArray[np.float64] | None:
    fn = _resolve_symbol("phx_mc_metric2d_edge_lengths")
    if fn is None:
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64)
    met = np.ascontiguousarray(metrics, dtype=np.float64).reshape((-1, 4))
    edg = np.ascontiguousarray(edges, dtype=np.int64).reshape((-1, 2))
    out = np.empty((edg.shape[0],), dtype=np.float64)
    if edg.shape[0] == 0:
        return out
    status = int(
        fn(
            pts.shape[0],
            _data_pointer(pts),
            _data_pointer(met),
            edg.shape[0],
            _data_pointer(edg),
            _data_pointer(out),
        )
    )
    if not _check_status_or_escalate(status, "metric2d_edge_lengths"):
        return None
    return out


def metric2d_log_euclidean_mean(
    tensors: NDArray[np.float64],
    weights: NDArray[np.float64],
    /,
) -> NDArray[np.float64] | None:
    fn = _resolve_symbol("phx_mc_metric2d_log_euclidean_mean")
    if fn is None:
        return None
    tens = np.ascontiguousarray(tensors, dtype=np.float64)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if tens.ndim == 3 and tens.shape[1:] == (2, 2):
        tens = tens.reshape((1, tens.shape[0], 4))
        w = w.reshape((1, -1))
        squeeze = True
    else:
        tens = tens.reshape((tens.shape[0], tens.shape[1], 4))
        w = w.reshape((tens.shape[0], tens.shape[1]))
        squeeze = False
    out = np.empty((tens.shape[0], 2, 2), dtype=np.float64)
    if tens.shape[0] == 0:
        return out[0] if squeeze else out
    status = int(
        fn(
            tens.shape[0],
            tens.shape[1],
            _data_pointer(tens),
            _data_pointer(w),
            _data_pointer(out),
        )
    )
    if not _check_status_or_escalate(status, "metric2d_log_euclidean_mean"):
        return None
    return out[0] if squeeze else out


def metric2d_pullback(
    jacobians: NDArray[np.float64],
    physical_metrics: NDArray[np.float64],
    /,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]] | None:
    fn = _resolve_symbol("phx_mc_metric2d_pullback")
    if fn is None:
        return None
    jac = np.ascontiguousarray(jacobians, dtype=np.float64).reshape((-1, 3, 2))
    met = np.ascontiguousarray(physical_metrics, dtype=np.float64).reshape((-1, 3, 3))
    count = jac.shape[0]
    out = np.empty((count, 2, 2), dtype=np.float64)
    spd = np.empty((count,), dtype=np.uint8)
    if count == 0:
        return out, spd.astype(np.bool_)
    status = int(
        fn(
            count,
            _data_pointer(jac),
            _data_pointer(met),
            _data_pointer(out),
            _data_pointer(spd),
        )
    )
    if not _check_status_or_escalate(status, "metric2d_pullback"):
        return None
    return out, spd.astype(np.bool_)


def metric2d_triangle_quality(
    edge_lengths: NDArray[np.float64], /
) -> NDArray[np.float64] | None:
    fn = _resolve_symbol("phx_mc_metric2d_triangle_quality")
    if fn is None:
        return None
    lens = np.ascontiguousarray(edge_lengths, dtype=np.float64).reshape((-1, 3))
    out = np.empty((lens.shape[0],), dtype=np.float64)
    if lens.shape[0] == 0:
        return out
    status = int(fn(lens.shape[0], _data_pointer(lens), _data_pointer(out)))
    if not _check_status_or_escalate(status, "metric2d_triangle_quality"):
        return None
    return out


def metric2d_locate(
    source_points: NDArray[np.float64],
    source_cells: NDArray[np.int64],
    source_cell_ids: NDArray[np.int64],
    query_points: NDArray[np.float64],
    tolerance: float,
    /,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.bool_]] | None:
    fn = _resolve_symbol("phx_mc_metric2d_locate")
    if fn is None:
        return None
    spts = np.ascontiguousarray(source_points, dtype=np.float64).reshape((-1, 2))
    scells = np.ascontiguousarray(source_cells, dtype=np.int64).reshape((-1, 3))
    sids = np.ascontiguousarray(source_cell_ids, dtype=np.int64).reshape((-1,))
    qpts = np.ascontiguousarray(query_points, dtype=np.float64).reshape((-1, 2))
    count = qpts.shape[0]
    out_cells = np.empty((count,), dtype=np.int64)
    out_weights = np.empty((count, 3), dtype=np.float64)
    out_loc = np.empty((count,), dtype=np.uint8)
    if count == 0:
        return out_cells, out_weights, out_loc.astype(np.bool_)
    status = int(
        fn(
            spts.shape[0],
            _data_pointer(spts),
            scells.shape[0],
            _data_pointer(scells),
            _data_pointer(sids),
            count,
            _data_pointer(qpts),
            float(tolerance),
            _data_pointer(out_cells),
            _data_pointer(out_weights),
            _data_pointer(out_loc),
        )
    )
    if not _check_status_or_escalate(status, "metric2d_locate"):
        return None
    return out_cells, out_weights, out_loc.astype(np.bool_)


def surface_physical_angle_flips(
    uv_points: NDArray[np.float64],
    physical_points: NDArray[np.float64],
    triangles: NDArray[np.int64],
    protected_edges: NDArray[np.int64] | None,
    cell_roots: NDArray[np.int64] | None,
    locked_vertices: NDArray[np.uint8] | None,
    minimum_angle_degrees: float,
    angle_gain_degrees: float,
    /,
) -> tuple[NDArray[np.int64], int] | None:
    fn = _resolve_symbol("phx_mc_surface_physical_angle_flips")
    if fn is None:
        return None
    uv = np.ascontiguousarray(uv_points, dtype=np.float64).reshape((-1, 2))
    p3 = np.ascontiguousarray(physical_points, dtype=np.float64).reshape((-1, 3))
    tris = np.array(triangles, dtype=np.int64, order="C", copy=True).reshape((-1, 3))
    prot = (
        np.ascontiguousarray(protected_edges, dtype=np.int64).reshape((-1, 2))
        if protected_edges is not None and protected_edges.size
        else None
    )
    roots = (
        np.ascontiguousarray(cell_roots, dtype=np.int64).reshape((-1,))
        if cell_roots is not None
        else None
    )
    locked = (
        np.ascontiguousarray(locked_vertices, dtype=np.uint8).reshape((-1,))
        if locked_vertices is not None
        else None
    )
    out_flips = _I64(0)
    status = int(
        fn(
            uv.shape[0],
            _data_pointer(uv),
            _data_pointer(p3),
            tris.shape[0],
            _data_pointer(tris),
            0 if prot is None else prot.shape[0],
            _data_pointer(prot),
            _data_pointer(roots),
            _data_pointer(locked),
            float(minimum_angle_degrees),
            float(angle_gain_degrees),
            ctypes.addressof(out_flips),
        )
    )
    if not _check_status_or_escalate(status, "surface_physical_angle_flips"):
        return None
    return tris, int(out_flips.value)


@dataclass(frozen=True, slots=True)
class NativeMetricAdapt2DOutput:
    points: NDArray[np.float64]
    metrics: NDArray[np.float64]
    vertex_ids: NDArray[np.int64]
    stencil_offsets: NDArray[np.int64]
    stencil_source_rows: NDArray[np.int64]
    stencil_weights: NDArray[np.float64]
    cells: NDArray[np.int64]
    cell_ids: NDArray[np.int64]
    cell_classes: NDArray[np.int64]
    cell_lineage_ranks: NDArray[np.int32]
    ancestry_offsets: NDArray[np.int64]
    ancestry_source_ids: NDArray[np.int64]
    counts: tuple[int, ...]
    measures: tuple[float, ...]


def metric2d_adapt(
    points: NDArray[np.float64],
    metrics: NDArray[np.float64],
    vertex_ids: NDArray[np.int64],
    fixed_vertices: NDArray[np.uint8],
    cells: NDArray[np.int64],
    cell_ids: NDArray[np.int64],
    cell_classes: NDArray[np.int64],
    edges: NDArray[np.int64],
    edge_classes: NDArray[np.int64],
    protected_edges: NDArray[np.uint8],
    *,
    orbit_keys: NDArray[np.int64] | None = None,
    next_vertex_id: int,
    next_cell_id: int,
    topology_operations: bool = True,
    relocation: bool = True,
    max_passes: int = 64,
    lower_length: float = 1.0 / np.sqrt(2.0),
    upper_length: float = float(np.sqrt(2.0)),
) -> NativeMetricAdapt2DOutput | None:
    fn = _resolve_symbol("phx_mc_metric2d_adapt")
    if fn is None:
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape((-1, 2))
    met = np.ascontiguousarray(metrics, dtype=np.float64).reshape((-1, 4))
    vids = np.ascontiguousarray(vertex_ids, dtype=np.int64).reshape((-1,))
    fixed = np.ascontiguousarray(fixed_vertices, dtype=np.uint8).reshape((-1,))
    cl = np.ascontiguousarray(cells, dtype=np.int64).reshape((-1, 3))
    cids = np.ascontiguousarray(cell_ids, dtype=np.int64).reshape((-1,))
    ccls = np.ascontiguousarray(cell_classes, dtype=np.int64).reshape((-1,))
    edg = np.ascontiguousarray(edges, dtype=np.int64).reshape((-1, 2))
    ecls = np.ascontiguousarray(edge_classes, dtype=np.int64).reshape((-1,))
    eprot = np.ascontiguousarray(protected_edges, dtype=np.uint8).reshape((-1,))
    orbits = (
        np.ascontiguousarray(orbit_keys, dtype=np.int64).reshape((-1,))
        if orbit_keys is not None
        else None
    )
    req = _MetricAdapt2DRequest(
        pts.shape[0],
        _data_pointer(pts),
        _data_pointer(met),
        _data_pointer(vids),
        _data_pointer(fixed),
        cl.shape[0],
        _data_pointer(cl),
        _data_pointer(cids),
        _data_pointer(ccls),
        edg.shape[0],
        _data_pointer(edg),
        _data_pointer(ecls),
        _data_pointer(eprot),
        _data_pointer(orbits),
        next_vertex_id,
        next_cell_id,
        1 if topology_operations else 0,
        1 if relocation else 0,
        max_passes,
        float(lower_length),
        float(upper_length),
    )
    res = _MetricAdapt2DResult()
    status = int(fn(ctypes.addressof(req), ctypes.addressof(res)))
    if not _check_status_or_escalate(status, "metric2d_adapt"):
        return None
    vc = int(res.vertex_count)
    cc = int(res.cell_count)
    sc = int(res.stencil_entry_count)
    ac = int(res.ancestry_entry_count)
    out_pts = np.empty((vc, 2), dtype=np.float64)
    out_met = np.empty((vc, 2, 2), dtype=np.float64)
    out_vids = np.empty((vc,), dtype=np.int64)
    soff = np.empty((vc + 1,), dtype=np.int64)
    srows = np.empty((sc,), dtype=np.int64)
    sw = np.empty((sc,), dtype=np.float64)
    out_cells = np.empty((cc, 3), dtype=np.int64)
    out_cids = np.empty((cc,), dtype=np.int64)
    out_ccls = np.empty((cc,), dtype=np.int64)
    out_rank = np.empty((cc,), dtype=np.int32)
    aoff = np.empty((cc + 1,), dtype=np.int64)
    asrc = np.empty((ac,), dtype=np.int64)
    res.vertex_capacity = vc
    res.cell_capacity = cc
    res.stencil_capacity = sc
    res.ancestry_capacity = ac
    res.points = _data_pointer(out_pts)
    res.metrics = _data_pointer(out_met)
    res.vertex_ids = _data_pointer(out_vids)
    res.stencil_offsets = _data_pointer(soff)
    res.stencil_source_rows = _data_pointer(srows)
    res.stencil_weights = _data_pointer(sw)
    res.cells = _data_pointer(out_cells)
    res.cell_ids = _data_pointer(out_cids)
    res.cell_classes = _data_pointer(out_ccls)
    res.cell_lineage_ranks = _data_pointer(out_rank)
    res.ancestry_offsets = _data_pointer(aoff)
    res.ancestry_source_ids = _data_pointer(asrc)
    status2 = int(fn(ctypes.addressof(req), ctypes.addressof(res)))
    if not _check_status_or_escalate(status2, "metric2d_adapt"):
        return None
    return NativeMetricAdapt2DOutput(
        out_pts,
        out_met,
        out_vids,
        soff,
        srows,
        sw,
        out_cells,
        out_cids,
        out_ccls,
        out_rank,
        aoff,
        asrc,
        tuple(int(res.counts[i]) for i in range(11)),
        tuple(float(res.measures[i]) for i in range(4)),
    )


def mixed_close_templates(
    cell_ids: NDArray[np.int64],
    domain_offsets: NDArray[np.int64],
    domain_is_identity: NDArray[np.int32],
    iface_left: NDArray[np.int64],
    iface_right: NDArray[np.int64],
    left_sig_offsets: NDArray[np.int64],
    left_sig_ids: NDArray[np.int64],
    right_sig_offsets: NDArray[np.int64],
    right_sig_ids: NDArray[np.int64],
    /,
) -> tuple[bool, NDArray[np.int32], int] | None:
    fn = _resolve_symbol("phx_mc_mixed_close_templates")
    if fn is None:
        return None
    cids = np.ascontiguousarray(cell_ids, dtype=np.int64).reshape((-1,))
    doff = np.ascontiguousarray(domain_offsets, dtype=np.int64).reshape((-1,))
    dident = np.ascontiguousarray(domain_is_identity, dtype=np.int32).reshape((-1,))
    il = np.ascontiguousarray(iface_left, dtype=np.int64).reshape((-1,))
    ir = np.ascontiguousarray(iface_right, dtype=np.int64).reshape((-1,))
    lso = np.ascontiguousarray(left_sig_offsets, dtype=np.int64).reshape((-1,))
    lsi = np.ascontiguousarray(left_sig_ids, dtype=np.int64).reshape((-1,))
    rso = np.ascontiguousarray(right_sig_offsets, dtype=np.int64).reshape((-1,))
    rsi = np.ascontiguousarray(right_sig_ids, dtype=np.int64).reshape((-1,))
    chosen = np.full((cids.shape[0],), -1, dtype=np.int32)
    steps = _I64(0)
    status = int(
        fn(
            cids.shape[0],
            _data_pointer(cids),
            _data_pointer(doff),
            _data_pointer(dident),
            il.shape[0],
            _data_pointer(il),
            _data_pointer(ir),
            _data_pointer(lso),
            _data_pointer(lsi),
            _data_pointer(rso),
            _data_pointer(rsi),
            _data_pointer(chosen),
            ctypes.addressof(steps),
        )
    )
    if status == MeshcoreStatus.OK:
        return True, chosen, int(steps.value)
    if status == MeshcoreStatus.UNRESOLVED:
        return False, chosen, int(steps.value)
    if status == MeshcoreStatus.RANGE_ERROR:
        return None
    _raise_for_call(status, "mixed_close_templates")
    return None


# ---------------------------------------------------------------------------
# 2. Extended prism layers & BVH collision certification
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativePrismLayersExtOutput:
    status: int
    points: NDArray[np.float64]
    column_vertex: NDArray[np.int32]
    displacement: NDArray[np.float64]
    scale: NDArray[np.float64]
    active_layers: NDArray[np.int32]
    vertex_kind: NDArray[np.uint8]
    stats: NDArray[np.float64]


def prism_layers_extended(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int32],
    face_arity: NDArray[np.uint8],
    face_grow: NDArray[np.uint8],
    heights: NDArray[np.float64],
    *,
    feature_angle_degrees: float = 30.0,
    minimum_scale: float = 0.05,
    reduction_factor: float = 0.8,
    smoothing_iterations: int = 0,
    collision_policy: int = 1,
    corner_policy: int = 0,
    prove: bool = True,
    obstacle_vertices: NDArray[np.float64] | None = None,
    obstacle_triangles: NDArray[np.int32] | None = None,
    vertex_orbits: NDArray[np.int32] | None = None,
    column_directions: NDArray[np.float64] | None = None,
    source_normals: NDArray[np.float64] | None = None,
    source_shape_operators: NDArray[np.float64] | None = None,
) -> NativePrismLayersExtOutput | None:
    fn = _resolve_symbol("phx_mc_prism_layers_extended")
    if fn is None:
        return None
    verts = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 3))
    f = np.ascontiguousarray(faces, dtype=np.int32).reshape((-1, 4))
    arity = np.ascontiguousarray(face_arity, dtype=np.uint8).reshape((-1,))
    fgrow = np.ascontiguousarray(face_grow, dtype=np.uint8).reshape((-1,))
    h = np.ascontiguousarray(heights, dtype=np.float64).reshape((-1,))
    obs_v = (
        np.ascontiguousarray(obstacle_vertices, dtype=np.float64).reshape((-1, 3))
        if obstacle_vertices is not None and obstacle_vertices.size
        else None
    )
    obs_t = (
        np.ascontiguousarray(obstacle_triangles, dtype=np.int32).reshape((-1, 3))
        if obstacle_triangles is not None and obstacle_triangles.size
        else None
    )
    orbits = (
        np.ascontiguousarray(vertex_orbits, dtype=np.int32).reshape((-1,))
        if vertex_orbits is not None
        else None
    )
    cdirs = (
        np.ascontiguousarray(column_directions, dtype=np.float64).reshape((-1, 3))
        if column_directions is not None
        else None
    )
    snorm = (
        np.ascontiguousarray(source_normals, dtype=np.float64).reshape((-1, 3))
        if source_normals is not None
        else None
    )
    sshape = (
        np.ascontiguousarray(source_shape_operators, dtype=np.float64).reshape((-1, 6))
        if source_shape_operators is not None
        else None
    )
    req = _PrismLayersExtRequest(
        verts.shape[0],
        _data_pointer(verts),
        f.shape[0],
        _data_pointer(f),
        _data_pointer(arity),
        _data_pointer(fgrow),
        h.shape[0],
        _data_pointer(h),
        float(feature_angle_degrees),
        float(minimum_scale),
        float(reduction_factor),
        smoothing_iterations,
        collision_policy,
        corner_policy,
        1 if prove else 0,
        0 if obs_v is None else obs_v.shape[0],
        _data_pointer(obs_v),
        0 if obs_t is None else obs_t.shape[0],
        _data_pointer(obs_t),
        _data_pointer(orbits),
        _data_pointer(cdirs),
        _data_pointer(snorm),
        _data_pointer(sshape),
    )
    res = _PrismLayersExtResult()
    status = int(fn(ctypes.addressof(req), ctypes.addressof(res)))
    if status == MeshcoreStatus.RANGE_ERROR:
        return None
    if status not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status, "prism_layers_extended")
    cols = int(res.column_count)
    out_pts = np.empty((h.shape[0] + 1, cols, 3), dtype=np.float64)
    cvert = np.empty((cols,), dtype=np.int32)
    disp = np.empty((cols, 3), dtype=np.float64)
    scale = np.empty((cols,), dtype=np.float64)
    active = np.empty((cols,), dtype=np.int32)
    vkind = np.empty((cols,), dtype=np.uint8)
    stats = np.zeros((21,), dtype=np.float64)
    res.column_capacity = cols
    res.points = _data_pointer(out_pts)
    res.column_vertex = _data_pointer(cvert)
    res.displacement = _data_pointer(disp)
    res.scale = _data_pointer(scale)
    res.active_layers = _data_pointer(active)
    res.vertex_kind = _data_pointer(vkind)
    res.stats = _data_pointer(stats)
    status2 = int(fn(ctypes.addressof(req), ctypes.addressof(res)))
    if status2 == MeshcoreStatus.RANGE_ERROR:
        return None
    if status2 not in (MeshcoreStatus.OK, MeshcoreStatus.UNRESOLVED):
        _raise_for_call(status2, "prism_layers_extended")
    return NativePrismLayersExtOutput(
        status2, out_pts, cvert, disp, scale, active, vkind, stats
    )


def prism_certify_tri_collisions(
    points: NDArray[np.float64],
    new_tri_count: int,
    fixed_start: int,
    triangles: NDArray[np.int32],
    warped_mask: NDArray[np.uint8],
    side_mask: NDArray[np.uint8],
    *,
    parallelism: int = 1,
) -> tuple[NDArray[np.bool_], int] | None:
    fn = _resolve_symbol("phx_mc_prism_certify_tri_collisions")
    if fn is None:
        return None
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape((-1, 3))
    tris = np.ascontiguousarray(triangles, dtype=np.int32).reshape((-1, 3))
    warped = np.ascontiguousarray(warped_mask, dtype=np.uint8).reshape((-1,))
    side = np.ascontiguousarray(side_mask, dtype=np.uint8).reshape((-1,))
    out_bad = np.zeros((new_tri_count,), dtype=np.uint8)
    out_hits = _I64(0)
    status = int(
        fn(
            pts.shape[0],
            _data_pointer(pts),
            new_tri_count,
            tris.shape[0],
            fixed_start,
            _data_pointer(tris),
            _data_pointer(warped),
            _data_pointer(side),
            parallelism,
            _data_pointer(out_bad),
            ctypes.addressof(out_hits),
        )
    )
    if not _check_status_or_escalate(status, "prism_certify_tri_collisions"):
        return None
    return out_bad.astype(np.bool_), int(out_hits.value)


# ---------------------------------------------------------------------------
# 3. Extended overset assembly (2D & 3D polyhedral)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeOversetOutput:
    vertex_status: NDArray[np.int8]
    fringe_layer: NDArray[np.int32]
    wall_contact: NDArray[np.bool_]
    protected_conflict: NDArray[np.bool_]
    cell_status: NDArray[np.int8]
    ambiguous: NDArray[np.bool_]
    donor_status: NDArray[np.int32]
    donor_cell: NDArray[np.int64]
    donor_reference: NDArray[np.float64]
    donor_residual: NDArray[np.float64]
    donor_measure: NDArray[np.float64]
    candidate_parts: NDArray[np.int32]
    stats: NDArray[np.float64]


def overset_assemble_2d(
    vertex_offsets: NDArray[np.int64],
    vertices: NDArray[np.float64],
    cell_offsets: NDArray[np.int64],
    cells: NDArray[np.int32],
    cell_ids: NDArray[np.int64],
    cell_excluded: NDArray[np.uint8],
    edge_offsets: NDArray[np.int64],
    edges: NDArray[np.int32],
    edge_roles: NDArray[np.uint8],
    priorities: NDArray[np.int32],
    name_ranks: NDArray[np.int32],
    *,
    fringe_layers: int,
    donor_priority: int,
    fringe_donors: bool,
    prove: bool,
) -> NativeOversetOutput | None:
    fn = _resolve_symbol("phx_mc_overset_assemble_2d")
    if fn is None:
        return None
    voff = np.ascontiguousarray(vertex_offsets, dtype=np.int64).reshape((-1,))
    pts = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 2))
    coff = np.ascontiguousarray(cell_offsets, dtype=np.int64).reshape((-1,))
    cl = np.ascontiguousarray(cells, dtype=np.int32).reshape((-1, 4))
    cids = np.ascontiguousarray(cell_ids, dtype=np.int64).reshape((-1,))
    excl = np.ascontiguousarray(cell_excluded, dtype=np.uint8).reshape((-1,))
    eoff = np.ascontiguousarray(edge_offsets, dtype=np.int64).reshape((-1,))
    edg = np.ascontiguousarray(edges, dtype=np.int32).reshape((-1, 2))
    eroles = np.ascontiguousarray(edge_roles, dtype=np.uint8).reshape((-1,))
    prios = np.ascontiguousarray(priorities, dtype=np.int32).reshape((-1,))
    ranks = np.ascontiguousarray(name_ranks, dtype=np.int32).reshape((-1,))
    nv = pts.shape[0]
    nc = cl.shape[0]
    vstat = np.zeros((nv,), dtype=np.int8)
    flayer = np.zeros((nv,), dtype=np.int32)
    wcont = np.zeros((nv,), dtype=np.uint8)
    pconf = np.zeros((nv,), dtype=np.uint8)
    cstat = np.zeros((nc,), dtype=np.int8)
    amb = np.zeros((nc,), dtype=np.uint8)
    dstat = np.zeros((nv,), dtype=np.int32)
    dcell = np.full((nv,), -1, dtype=np.int64)
    dref = np.zeros((nv, 2), dtype=np.float64)
    dres = np.zeros((nv,), dtype=np.float64)
    dmeas = np.zeros((nv,), dtype=np.float64)
    cparts = np.zeros((nv,), dtype=np.int32)
    stats = np.zeros((16,), dtype=np.float64)

    parts_s = _Overset2DParts(
        prios.shape[0],
        _data_pointer(voff),
        _data_pointer(pts),
        _data_pointer(coff),
        _data_pointer(cl),
        _data_pointer(cids),
        _data_pointer(excl),
        _data_pointer(eoff),
        _data_pointer(edg),
        _data_pointer(eroles),
        _data_pointer(prios),
        _data_pointer(ranks),
        fringe_layers,
        donor_priority,
        1 if fringe_donors else 0,
        1 if prove else 0,
    )
    res_s = _Overset2DResult(
        _data_pointer(vstat),
        _data_pointer(flayer),
        _data_pointer(wcont),
        _data_pointer(pconf),
        _data_pointer(cstat),
        _data_pointer(amb),
        _data_pointer(dstat),
        _data_pointer(dcell),
        _data_pointer(dref),
        _data_pointer(dres),
        _data_pointer(dmeas),
        _data_pointer(cparts),
        _data_pointer(stats),
    )
    status = int(fn(ctypes.addressof(parts_s), ctypes.addressof(res_s)))
    if not _check_status_or_escalate(status, "overset_assemble_2d"):
        return None
    return NativeOversetOutput(
        vstat,
        flayer,
        wcont.astype(np.bool_),
        pconf.astype(np.bool_),
        cstat,
        amb.astype(np.bool_),
        dstat,
        dcell,
        dref,
        dres,
        dmeas,
        cparts,
        stats,
    )


def overset_assemble_polyhedral(
    vertex_offsets: NDArray[np.int64],
    vertices: NDArray[np.float64],
    cell_offsets: NDArray[np.int64],
    cell_ids: NDArray[np.int64],
    cell_excluded: NDArray[np.uint8],
    cell_face_offsets: NDArray[np.int64],
    cell_faces: NDArray[np.int32],
    cell_face_orient: NDArray[np.uint8],
    total_face_count: int,
    face_vertex_offsets: NDArray[np.int64],
    face_vertices: NDArray[np.int32],
    ext_face_offsets: NDArray[np.int64],
    ext_face_indices: NDArray[np.int32],
    ext_face_roles: NDArray[np.uint8],
    priorities: NDArray[np.int32],
    name_ranks: NDArray[np.int32],
    *,
    fringe_layers: int,
    donor_priority: int,
    fringe_donors: bool,
    prove: bool,
) -> NativeOversetOutput | None:
    fn = _resolve_symbol("phx_mc_overset_assemble_polyhedral")
    if fn is None:
        return None
    voff = np.ascontiguousarray(vertex_offsets, dtype=np.int64).reshape((-1,))
    pts = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 3))
    coff = np.ascontiguousarray(cell_offsets, dtype=np.int64).reshape((-1,))
    cids = np.ascontiguousarray(cell_ids, dtype=np.int64).reshape((-1,))
    excl = np.ascontiguousarray(cell_excluded, dtype=np.uint8).reshape((-1,))
    cfoff = np.ascontiguousarray(cell_face_offsets, dtype=np.int64).reshape((-1,))
    cfaces = np.ascontiguousarray(cell_faces, dtype=np.int32).reshape((-1,))
    corient = np.ascontiguousarray(cell_face_orient, dtype=np.uint8).reshape((-1,))
    fvoff = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64).reshape((-1,))
    fverts = np.ascontiguousarray(face_vertices, dtype=np.int32).reshape((-1,))
    efoff = np.ascontiguousarray(ext_face_offsets, dtype=np.int64).reshape((-1,))
    efidx = np.ascontiguousarray(ext_face_indices, dtype=np.int32).reshape((-1,))
    efroles = np.ascontiguousarray(ext_face_roles, dtype=np.uint8).reshape((-1,))
    prios = np.ascontiguousarray(priorities, dtype=np.int32).reshape((-1,))
    ranks = np.ascontiguousarray(name_ranks, dtype=np.int32).reshape((-1,))
    nv = pts.shape[0]
    nc = cids.shape[0]
    vstat = np.zeros((nv,), dtype=np.int8)
    flayer = np.zeros((nv,), dtype=np.int32)
    wcont = np.zeros((nv,), dtype=np.uint8)
    pconf = np.zeros((nv,), dtype=np.uint8)
    cstat = np.zeros((nc,), dtype=np.int8)
    amb = np.zeros((nc,), dtype=np.uint8)
    dstat = np.zeros((nv,), dtype=np.int32)
    dcell = np.full((nv,), -1, dtype=np.int64)
    dref = np.zeros((nv, 3), dtype=np.float64)
    dres = np.zeros((nv,), dtype=np.float64)
    dmeas = np.zeros((nv,), dtype=np.float64)
    cparts = np.zeros((nv,), dtype=np.int32)
    stats = np.zeros((16,), dtype=np.float64)

    parts_s = _OversetPolyParts(
        prios.shape[0],
        _data_pointer(voff),
        _data_pointer(pts),
        _data_pointer(coff),
        _data_pointer(cids),
        _data_pointer(excl),
        _data_pointer(cfoff),
        _data_pointer(cfaces),
        _data_pointer(corient),
        total_face_count,
        _data_pointer(fvoff),
        _data_pointer(fverts),
        _data_pointer(efoff),
        _data_pointer(efidx),
        _data_pointer(efroles),
        _data_pointer(prios),
        _data_pointer(ranks),
        fringe_layers,
        donor_priority,
        1 if fringe_donors else 0,
        1 if prove else 0,
    )
    res_s = _OversetPolyResult(
        _data_pointer(vstat),
        _data_pointer(flayer),
        _data_pointer(wcont),
        _data_pointer(pconf),
        _data_pointer(cstat),
        _data_pointer(amb),
        _data_pointer(dstat),
        _data_pointer(dcell),
        _data_pointer(dref),
        _data_pointer(dres),
        _data_pointer(dmeas),
        _data_pointer(cparts),
        _data_pointer(stats),
    )
    status = int(fn(ctypes.addressof(parts_s), ctypes.addressof(res_s)))
    if not _check_status_or_escalate(status, "overset_assemble_polyhedral"):
        return None
    return NativeOversetOutput(
        vstat,
        flayer,
        wcont.astype(np.bool_),
        pconf.astype(np.bool_),
        cstat,
        amb.astype(np.bool_),
        dstat,
        dcell,
        dref,
        dres,
        dmeas,
        cparts,
        stats,
    )


# ---------------------------------------------------------------------------
# 4. Cut-cell, simplex, AMR, IGA, exact tet-halfspace & fracture clipping
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeSimplexClipBatch:
    vol_counts: NDArray[np.int32]
    surf_counts: NDArray[np.int32]
    fully_inside: NDArray[np.bool_]
    vol_simplices: NDArray[np.float64]
    surf_simplices: NDArray[np.float64]
    surf_normals: NDArray[np.float64]
    volumes: NDArray[np.float64]
    surface_areas: NDArray[np.float64]
    item_status: NDArray[np.int32]


def clip_simplices_batch(
    dim: int,
    ref_verts: NDArray[np.float64],
    phys_verts: NDArray[np.float64],
    phi: NDArray[np.float64],
    predicate_tolerance: float,
    /,
) -> NativeSimplexClipBatch | None:
    fn = _resolve_symbol("phx_mc_clip_simplices_batch")
    if fn is None or dim not in (2, 3):
        return None
    rv = np.ascontiguousarray(ref_verts, dtype=np.float64).reshape((-1, dim + 1, dim))
    pv = np.ascontiguousarray(phys_verts, dtype=np.float64).reshape((-1, dim + 1, dim))
    ph = np.ascontiguousarray(phi, dtype=np.float64).reshape((-1, dim + 1))
    count = rv.shape[0]
    max_vol = 2 if dim == 2 else 3
    max_surf = 1 if dim == 2 else 2
    vol_counts = np.zeros((count,), dtype=np.int32)
    surf_counts = np.zeros((count,), dtype=np.int32)
    fully_in = np.zeros((count,), dtype=np.uint8)
    vol_simps = np.zeros((count, max_vol, dim + 1, dim), dtype=np.float64)
    surf_simps = np.zeros((count, max_surf, dim, dim), dtype=np.float64)
    surf_norms = np.zeros((count, max_surf, dim), dtype=np.float64)
    vols = np.zeros((count,), dtype=np.float64)
    sareas = np.zeros((count,), dtype=np.float64)
    istatus = np.zeros((count,), dtype=np.int32)
    if count == 0:
        return NativeSimplexClipBatch(
            vol_counts,
            surf_counts,
            fully_in.astype(np.bool_),
            vol_simps,
            surf_simps,
            surf_norms,
            vols,
            sareas,
            istatus,
        )
    status = int(
        fn(
            dim,
            count,
            _data_pointer(rv),
            _data_pointer(pv),
            _data_pointer(ph),
            float(predicate_tolerance),
            _data_pointer(vol_counts),
            _data_pointer(surf_counts),
            _data_pointer(fully_in),
            _data_pointer(vol_simps),
            _data_pointer(surf_simps),
            _data_pointer(surf_norms),
            _data_pointer(vols),
            _data_pointer(sareas),
            _data_pointer(istatus),
        )
    )
    if not _check_status_or_escalate(status, "clip_simplices_batch"):
        return None
    return NativeSimplexClipBatch(
        vol_counts,
        surf_counts,
        fully_in.astype(np.bool_),
        vol_simps,
        surf_simps,
        surf_norms,
        vols,
        sareas,
        istatus,
    )


@dataclass(frozen=True, slots=True)
class NativeAmrCutCellOutput:
    full_measure: float
    fluid_measure: float
    vertex_is_cut: NDArray[np.bool_]
    vertex_grid_keys: NDArray[np.int64]
    vertex_edge_frac: NDArray[np.float64]
    vertex_points: NDArray[np.float64]
    vertex_references: NDArray[np.float64]
    vertex_body_tags: NDArray[np.int32]
    comp_measures: NDArray[np.float64]
    comp_centroids: NDArray[np.float64]
    comp_face_offsets: NDArray[np.int64]
    comp_simplex_offsets: NDArray[np.int64]
    face_vertex_offsets: NDArray[np.int64]
    face_vertices: NDArray[np.int32]
    face_kinds: NDArray[np.int32]
    face_axes: NDArray[np.int32]
    face_sides: NDArray[np.int32]
    face_body_tags: NDArray[np.int32]
    simplex_points: NDArray[np.float64]


def _amr_cut_cell_common(
    dim: int,
    symbol: str,
    cell_coord: NDArray[np.int64],
    divisions: int,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    tolerance: float,
    references: NDArray[np.float64],
    physical: NDArray[np.float64],
    phi: NDArray[np.float64],
    body_tags: NDArray[np.int32],
) -> NativeAmrCutCellOutput | None:
    fn = _resolve_symbol(symbol)
    if fn is None:
        return None
    cc = np.ascontiguousarray(cell_coord, dtype=np.int64).reshape((dim,))
    lo = np.ascontiguousarray(lower, dtype=np.float64).reshape((dim,))
    hi = np.ascontiguousarray(upper, dtype=np.float64).reshape((dim,))
    refs = np.ascontiguousarray(references, dtype=np.float64)
    phys = np.ascontiguousarray(physical, dtype=np.float64)
    ph = np.ascontiguousarray(phi, dtype=np.float64)
    tags = np.ascontiguousarray(body_tags, dtype=np.int32)
    out = _AmrCutCellOutput()
    status = int(
        fn(
            _data_pointer(cc),
            divisions,
            _data_pointer(lo),
            _data_pointer(hi),
            float(tolerance),
            _data_pointer(refs),
            _data_pointer(phys),
            _data_pointer(ph),
            _data_pointer(tags),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status, symbol):
        return None
    ccnt = int(out.component_count)
    vcnt = int(out.vertex_count)
    fcnt = int(out.face_count)
    fvcnt = int(out.face_vertex_count)
    scnt = int(out.simplex_count)
    v_cut = np.empty((vcnt,), dtype=np.uint8)
    v_keys = np.empty((vcnt, 6), dtype=np.int64)
    v_frac = np.empty((vcnt,), dtype=np.float64)
    v_pts = np.empty((vcnt, dim), dtype=np.float64)
    v_refs = np.empty((vcnt, dim), dtype=np.float64)
    v_tags = np.empty((vcnt,), dtype=np.int32)
    c_meas = np.empty((ccnt,), dtype=np.float64)
    c_cent = np.empty((ccnt, dim), dtype=np.float64)
    c_foff = np.zeros((ccnt + 1,), dtype=np.int64)
    c_soff = np.zeros((ccnt + 1,), dtype=np.int64)
    fv_off = np.zeros((fcnt + 1,), dtype=np.int64)
    f_verts = np.empty((fvcnt,), dtype=np.int32)
    f_kinds = np.empty((fcnt,), dtype=np.int32)
    f_axes = np.empty((fcnt,), dtype=np.int32)
    f_sides = np.empty((fcnt,), dtype=np.int32)
    f_tags = np.empty((fcnt,), dtype=np.int32)
    s_pts = np.empty((scnt, dim + 1, dim), dtype=np.float64)
    if ccnt == 0:
        return NativeAmrCutCellOutput(
            float(out.full_measure),
            float(out.fluid_measure),
            v_cut.astype(np.bool_),
            v_keys,
            v_frac,
            v_pts,
            v_refs,
            v_tags,
            c_meas,
            c_cent,
            c_foff,
            c_soff,
            fv_off,
            f_verts,
            f_kinds,
            f_axes,
            f_sides,
            f_tags,
            s_pts,
        )

    out.component_capacity = ccnt
    out.vertex_capacity = vcnt
    out.face_capacity = fcnt
    out.face_vertex_capacity = fvcnt
    out.simplex_capacity = scnt
    out.vertex_is_cut = _data_pointer(v_cut)
    out.vertex_grid_keys = _data_pointer(v_keys)
    out.vertex_edge_frac = _data_pointer(v_frac)
    out.vertex_points = _data_pointer(v_pts)
    out.vertex_references = _data_pointer(v_refs)
    out.vertex_body_tags = _data_pointer(v_tags)
    out.comp_measures = _data_pointer(c_meas)
    out.comp_centroids = _data_pointer(c_cent)
    out.comp_face_offsets = _data_pointer(c_foff)
    out.comp_simplex_offsets = _data_pointer(c_soff)
    out.face_vertex_offsets = _data_pointer(fv_off)
    out.face_vertices = _data_pointer(f_verts)
    out.face_kinds = _data_pointer(f_kinds)
    out.face_axes = _data_pointer(f_axes)
    out.face_sides = _data_pointer(f_sides)
    out.face_body_tags = _data_pointer(f_tags)
    out.simplex_points = _data_pointer(s_pts)
    status2 = int(
        fn(
            _data_pointer(cc),
            divisions,
            _data_pointer(lo),
            _data_pointer(hi),
            float(tolerance),
            _data_pointer(refs),
            _data_pointer(phys),
            _data_pointer(ph),
            _data_pointer(tags),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status2, symbol):
        return None
    return NativeAmrCutCellOutput(
        float(out.full_measure),
        float(out.fluid_measure),
        v_cut.astype(np.bool_),
        v_keys,
        v_frac,
        v_pts,
        v_refs,
        v_tags,
        c_meas,
        c_cent,
        c_foff,
        c_soff,
        fv_off,
        f_verts,
        f_kinds,
        f_axes,
        f_sides,
        f_tags,
        s_pts,
    )


def amr_cut_cell_2d(
    cell_coord: NDArray[np.int64],
    divisions: int,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    tolerance: float,
    references: NDArray[np.float64],
    physical: NDArray[np.float64],
    phi: NDArray[np.float64],
    body_tags: NDArray[np.int32],
    /,
) -> NativeAmrCutCellOutput | None:
    return _amr_cut_cell_common(
        2,
        "phx_mc_amr_cut_cell_2d",
        cell_coord,
        divisions,
        lower,
        upper,
        tolerance,
        references,
        physical,
        phi,
        body_tags,
    )


def amr_cut_cell_3d(
    cell_coord: NDArray[np.int64],
    divisions: int,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    tolerance: float,
    references: NDArray[np.float64],
    physical: NDArray[np.float64],
    phi: NDArray[np.float64],
    body_tags: NDArray[np.int32],
    /,
) -> NativeAmrCutCellOutput | None:
    return _amr_cut_cell_common(
        3,
        "phx_mc_amr_cut_cell_3d",
        cell_coord,
        divisions,
        lower,
        upper,
        tolerance,
        references,
        physical,
        phi,
        body_tags,
    )


def iga_uv_classify_polygon(
    poly_vertices: NDArray[np.float64],
    points: NDArray[np.float64],
    tolerance: float,
    /,
) -> NDArray[np.int8] | None:
    fn = _resolve_symbol("phx_mc_iga_uv_classify_polygon")
    if fn is None:
        return None
    poly = np.ascontiguousarray(poly_vertices, dtype=np.float64).reshape((-1, 2))
    pts = np.ascontiguousarray(points, dtype=np.float64).reshape((-1, 2))
    labels = np.empty((pts.shape[0],), dtype=np.int8)
    if pts.shape[0] == 0:
        return labels
    status = int(
        fn(
            poly.shape[0],
            _data_pointer(poly),
            pts.shape[0],
            _data_pointer(pts),
            float(tolerance),
            _data_pointer(labels),
        )
    )
    if not _check_status_or_escalate(status, "iga_uv_classify_polygon"):
        return None
    return labels


def iga_uv_loops_intersect(
    loop_a: NDArray[np.float64],
    loop_b: NDArray[np.float64] | None,
    tolerance: float,
    /,
) -> bool | None:
    fn = _resolve_symbol("phx_mc_iga_uv_loops_intersect")
    if fn is None:
        return None
    la = np.ascontiguousarray(loop_a, dtype=np.float64).reshape((-1, 2))
    lb = (
        np.ascontiguousarray(loop_b, dtype=np.float64).reshape((-1, 2))
        if loop_b is not None and loop_b.size
        else None
    )
    out = ctypes.c_uint8(0)
    status = int(
        fn(
            la.shape[0],
            _data_pointer(la),
            0 if lb is None else lb.shape[0],
            _data_pointer(lb),
            float(tolerance),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status, "iga_uv_loops_intersect"):
        return None
    return bool(out.value)


def iga_uv_clip_polygons_box(
    loop_offsets: NDArray[np.int64],
    loop_vertices: NDArray[np.float64],
    box_bounds: NDArray[np.float64],
    /,
) -> tuple[NDArray[np.int64], NDArray[np.float64]] | None:
    fn = _resolve_symbol("phx_mc_iga_uv_clip_polygons_box")
    if fn is None:
        return None
    loff = np.ascontiguousarray(loop_offsets, dtype=np.int64).reshape((-1,))
    lverts = np.ascontiguousarray(loop_vertices, dtype=np.float64).reshape((-1, 2))
    boxes = np.ascontiguousarray(box_bounds, dtype=np.float64).reshape((-1, 4))
    loop_count = loff.shape[0] - 1
    box_count = boxes.shape[0]
    out_off = np.empty((box_count * loop_count + 1,), dtype=np.int64)
    total = _I64(0)
    status = int(
        fn(
            loop_count,
            _data_pointer(loff),
            _data_pointer(lverts),
            box_count,
            _data_pointer(boxes),
            0,
            _data_pointer(out_off),
            0,
            ctypes.addressof(total),
        )
    )
    if not _check_status_or_escalate(status, "iga_uv_clip_polygons_box"):
        return None
    tot = int(total.value)
    out_verts = np.empty((tot, 2), dtype=np.float64)
    if tot == 0:
        return out_off, out_verts
    status2 = int(
        fn(
            loop_count,
            _data_pointer(loff),
            _data_pointer(lverts),
            box_count,
            _data_pointer(boxes),
            tot,
            _data_pointer(out_off),
            _data_pointer(out_verts),
            ctypes.addressof(total),
        )
    )
    if not _check_status_or_escalate(status2, "iga_uv_clip_polygons_box"):
        return None
    return out_off, out_verts


def _choose_word_limbs(values: Sequence[int], /) -> int | None:
    max_bits = 1
    for val in values:
        bits = val.bit_length() + 1
        if bits > max_bits:
            max_bits = bits
    for limbs in (4, 8, 16, 32, 64):
        if max_bits <= limbs * 64:
            return limbs
    return None


def _pack_signed_words(values: Sequence[int], limbs: int, /) -> NDArray[np.uint8]:
    width = limbs * 8
    buf = bytearray(len(values) * width)
    for idx, val in enumerate(values):
        raw = val.to_bytes(width, "little", signed=True)
        start = idx * width
        buf[start : start + width] = raw
    return np.frombuffer(bytes(buf), dtype=np.uint8).copy()


def _unpack_fraction_coords(
    num_buf: NDArray[np.uint8], den_buf: NDArray[np.uint8], count: int, limbs: int, /
) -> tuple[tuple[Fraction, Fraction, Fraction], ...]:
    width = limbs * 8
    nb = num_buf.tobytes()
    db = den_buf.tobytes()
    result: list[tuple[Fraction, Fraction, Fraction]] = []
    for v in range(count):
        coords: list[Fraction] = []
        for a in range(3):
            off = (v * 3 + a) * width
            num = int.from_bytes(nb[off : off + width], "little", signed=True)
            den = int.from_bytes(db[off : off + width], "little", signed=True)
            coords.append(Fraction(num, den))
        result.append((coords[0], coords[1], coords[2]))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class NativeExactPlaneClipOutput:
    vertices: tuple[tuple[Fraction, Fraction, Fraction], ...]
    vertices_f64: NDArray[np.float64]
    active_plane_mask: NDArray[np.uint64]
    face_plane_index: NDArray[np.int32]
    face_offsets: NDArray[np.int64]
    face_vertices: NDArray[np.int32]


def clip_tet_halfspaces_exact(
    tet_vertices: Sequence[tuple[Fraction, Fraction, Fraction]],
    plane_normals: Sequence[tuple[Fraction, Fraction, Fraction]],
    plane_rhs: Sequence[Fraction],
    /,
) -> NativeExactPlaneClipOutput | None:
    fn = _resolve_symbol("phx_mc_clip_tet_halfspaces_exact")
    if fn is None:
        return None
    if len(tet_vertices) != 4:
        raise ValueError(
            "clip_tet_halfspaces_exact requires exactly 4 tetrahedron vertices."
        )
    if len(plane_normals) != len(plane_rhs):
        raise ValueError("plane_normals and plane_rhs must have matching lengths.")
    tet_nums: list[int] = []
    tet_dens: list[int] = []
    for pt in tet_vertices:
        for val in pt:
            tet_nums.append(val.numerator)
            tet_dens.append(val.denominator)
    pn_nums: list[int] = []
    pn_dens: list[int] = []
    for normal in plane_normals:
        for val in normal:
            pn_nums.append(val.numerator)
            pn_dens.append(val.denominator)
    pr_nums = [val.numerator for val in plane_rhs]
    pr_dens = [val.denominator for val in plane_rhs]
    limbs = _choose_word_limbs(
        [*tet_nums, *tet_dens, *pn_nums, *pn_dens, *pr_nums, *pr_dens]
    )
    if limbs is None:
        return None
    tet_n_arr = _pack_signed_words(tet_nums, limbs)
    tet_d_arr = _pack_signed_words(tet_dens, limbs)
    pn_n_arr = _pack_signed_words(pn_nums, limbs)
    pn_d_arr = _pack_signed_words(pn_dens, limbs)
    pr_n_arr = _pack_signed_words(pr_nums, limbs)
    pr_d_arr = _pack_signed_words(pr_dens, limbs)

    out = _ExactPlaneClipOutput()
    status = int(
        fn(
            _data_pointer(tet_n_arr),
            _data_pointer(tet_d_arr),
            limbs,
            len(plane_normals),
            _data_pointer(pn_n_arr),
            _data_pointer(pn_d_arr),
            _data_pointer(pr_n_arr),
            _data_pointer(pr_d_arr),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status, "clip_tet_halfspaces_exact"):
        return None
    vc = int(out.vertex_count)
    fc = int(out.face_count)
    fvc = int(out.face_vertex_count)
    out_limbs = int(out.word_limbs)
    if vc == 0 or fc == 0:
        return NativeExactPlaneClipOutput(
            (),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=np.uint64),
            np.empty((0,), dtype=np.int32),
            np.zeros((1,), dtype=np.int64),
            np.empty((0,), dtype=np.int32),
        )
    cn = np.empty((vc * 3 * out_limbs * 8,), dtype=np.uint8)
    cd = np.empty((vc * 3 * out_limbs * 8,), dtype=np.uint8)
    cf = np.empty((vc, 3), dtype=np.float64)
    am = np.empty((vc,), dtype=np.uint64)
    fpi = np.empty((fc,), dtype=np.int32)
    foff = np.empty((fc + 1,), dtype=np.int64)
    fv = np.empty((fvc,), dtype=np.int32)
    out.vertex_capacity = vc
    out.face_capacity = fc
    out.face_vertex_capacity = fvc
    out.coord_num = _data_pointer(cn)
    out.coord_den = _data_pointer(cd)
    out.coord_f64 = _data_pointer(cf)
    out.active_plane_mask = _data_pointer(am)
    out.face_plane_index = _data_pointer(fpi)
    out.face_offsets = _data_pointer(foff)
    out.face_vertices = _data_pointer(fv)
    status2 = int(
        fn(
            _data_pointer(tet_n_arr),
            _data_pointer(tet_d_arr),
            limbs,
            len(plane_normals),
            _data_pointer(pn_n_arr),
            _data_pointer(pn_d_arr),
            _data_pointer(pr_n_arr),
            _data_pointer(pr_d_arr),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status2, "clip_tet_halfspaces_exact"):
        return None
    return NativeExactPlaneClipOutput(
        _unpack_fraction_coords(cn, cd, vc, out_limbs), cf, am, fpi, foff, fv
    )


def fracture_clip_cell_plane(
    vertices: NDArray[np.float64],
    face_offsets: NDArray[np.int64],
    face_vertices: NDArray[np.int32],
    face_normals: NDArray[np.float64],
    plane_normal: NDArray[np.float64],
    plane_offset: float,
    plane_tol: float,
    /,
) -> (
    tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int32], NDArray[np.float64]]
    | None
):
    fn = _resolve_symbol("phx_mc_fracture_clip_cell_plane")
    if fn is None:
        return None
    verts = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 3))
    foff = np.ascontiguousarray(face_offsets, dtype=np.int64).reshape((-1,))
    fv = np.ascontiguousarray(face_vertices, dtype=np.int32).reshape((-1,))
    fnorm = np.ascontiguousarray(face_normals, dtype=np.float64).reshape((-1, 3))
    pnorm = np.ascontiguousarray(plane_normal, dtype=np.float64).reshape((3,))
    ovc = _I64(0)
    ofc = _I64(0)
    ofvc = _I64(0)
    status = int(
        fn(
            verts.shape[0],
            _data_pointer(verts),
            fnorm.shape[0],
            _data_pointer(foff),
            _data_pointer(fv),
            _data_pointer(fnorm),
            _data_pointer(pnorm),
            float(plane_offset),
            float(plane_tol),
            0,
            0,
            0,
            ctypes.addressof(ovc),
            ctypes.addressof(ofc),
            ctypes.addressof(ofvc),
            0,
            0,
            0,
            0,
        )
    )
    if not _check_status_or_escalate(status, "fracture_clip_cell_plane"):
        return None
    vc = int(ovc.value)
    fc = int(ofc.value)
    fvc = int(ofvc.value)
    if fc == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.zeros((1,), dtype=np.int64),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 3), dtype=np.float64),
        )
    out_v = np.empty((vc, 3), dtype=np.float64)
    out_foff = np.empty((fc + 1,), dtype=np.int64)
    out_fv = np.empty((fvc,), dtype=np.int32)
    out_fn = np.empty((fc, 3), dtype=np.float64)
    status2 = int(
        fn(
            verts.shape[0],
            _data_pointer(verts),
            fnorm.shape[0],
            _data_pointer(foff),
            _data_pointer(fv),
            _data_pointer(fnorm),
            _data_pointer(pnorm),
            float(plane_offset),
            float(plane_tol),
            vc,
            fc,
            fvc,
            ctypes.addressof(ovc),
            ctypes.addressof(ofc),
            ctypes.addressof(ofvc),
            _data_pointer(out_v),
            _data_pointer(out_foff),
            _data_pointer(out_fv),
            _data_pointer(out_fn),
        )
    )
    if not _check_status_or_escalate(status2, "fracture_clip_cell_plane"):
        return None
    return out_v, out_foff, out_fv, out_fn


@dataclass(frozen=True, slots=True)
class NativeFractureVoronoiOutput:
    cell_vertex_offsets: NDArray[np.int64]
    cell_face_offsets: NDArray[np.int64]
    vertices: NDArray[np.float64]
    face_vertex_offsets: NDArray[np.int64]
    face_vertices: NDArray[np.int32]
    face_normals: NDArray[np.float64]


def fracture_clip_voronoi_cells(
    shell_vertices: NDArray[np.float64],
    shell_face_offsets: NDArray[np.int64],
    shell_face_vertices: NDArray[np.int32],
    shell_face_normals: NDArray[np.float64],
    sites: NDArray[np.float64],
    plane_tol: float,
    min_volume: float,
    /,
) -> NativeFractureVoronoiOutput | None:
    fn = _resolve_symbol("phx_mc_fracture_clip_voronoi_cells")
    if fn is None:
        return None
    sv = np.ascontiguousarray(shell_vertices, dtype=np.float64).reshape((-1, 3))
    sfo = np.ascontiguousarray(shell_face_offsets, dtype=np.int64).reshape((-1,))
    sfv = np.ascontiguousarray(shell_face_vertices, dtype=np.int32).reshape((-1,))
    sfn = np.ascontiguousarray(shell_face_normals, dtype=np.float64).reshape((-1, 3))
    st = np.ascontiguousarray(sites, dtype=np.float64).reshape((-1, 3))
    out = _FractureVoronoiOutput()
    status = int(
        fn(
            sv.shape[0],
            _data_pointer(sv),
            sfn.shape[0],
            _data_pointer(sfo),
            _data_pointer(sfv),
            _data_pointer(sfn),
            st.shape[0],
            _data_pointer(st),
            float(plane_tol),
            float(min_volume),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status, "fracture_clip_voronoi_cells"):
        return None
    cc = int(out.cell_count)
    vc = int(out.vertex_count)
    fc = int(out.face_count)
    fvc = int(out.fv_count)
    cvo = np.zeros((cc + 1,), dtype=np.int64)
    cfo = np.zeros((cc + 1,), dtype=np.int64)
    vv = np.empty((vc, 3), dtype=np.float64)
    fvo = np.zeros((fc + 1,), dtype=np.int64)
    fv = np.empty((fvc,), dtype=np.int32)
    fnorm = np.empty((fc, 3), dtype=np.float64)
    if cc == 0:
        return NativeFractureVoronoiOutput(cvo, cfo, vv, fvo, fv, fnorm)
    out.cell_capacity = cc
    out.vertex_capacity = vc
    out.face_capacity = fc
    out.fv_capacity = fvc
    out.cell_vertex_offsets = _data_pointer(cvo)
    out.cell_face_offsets = _data_pointer(cfo)
    out.vertices = _data_pointer(vv)
    out.face_vertex_offsets = _data_pointer(fvo)
    out.face_vertices = _data_pointer(fv)
    out.face_normals = _data_pointer(fnorm)
    status2 = int(
        fn(
            sv.shape[0],
            _data_pointer(sv),
            sfn.shape[0],
            _data_pointer(sfo),
            _data_pointer(sfv),
            _data_pointer(sfn),
            st.shape[0],
            _data_pointer(st),
            float(plane_tol),
            float(min_volume),
            ctypes.addressof(out),
        )
    )
    if not _check_status_or_escalate(status2, "fracture_clip_voronoi_cells"):
        return None
    return NativeFractureVoronoiOutput(cvo, cfo, vv, fvo, fv, fnorm)


def fracture_coplanar_interfaces(
    cell_vertex_offsets: NDArray[np.int64],
    vertices: NDArray[np.float64],
    cell_face_offsets: NDArray[np.int64],
    face_vertex_offsets: NDArray[np.int64],
    face_vertices: NDArray[np.int32],
    face_normals: NDArray[np.float64],
    centroids: NDArray[np.float64],
    normal_tol: float,
    plane_tol: float,
    area_tol: float,
    /,
) -> (
    tuple[
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]
    | None
):
    fn = _resolve_symbol("phx_mc_fracture_coplanar_interfaces")
    if fn is None:
        return None
    cvo = np.ascontiguousarray(cell_vertex_offsets, dtype=np.int64).reshape((-1,))
    vv = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 3))
    cfo = np.ascontiguousarray(cell_face_offsets, dtype=np.int64).reshape((-1,))
    fvo = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64).reshape((-1,))
    fv = np.ascontiguousarray(face_vertices, dtype=np.int32).reshape((-1,))
    fnorm = np.ascontiguousarray(face_normals, dtype=np.float64).reshape((-1, 3))
    cent = np.ascontiguousarray(centroids, dtype=np.float64).reshape((-1, 3))
    cell_count = cvo.shape[0] - 1
    bond_count = _I64(0)
    status = int(
        fn(
            cell_count,
            _data_pointer(cvo),
            _data_pointer(vv),
            _data_pointer(cfo),
            _data_pointer(fvo),
            _data_pointer(fv),
            _data_pointer(fnorm),
            _data_pointer(cent),
            float(normal_tol),
            float(plane_tol),
            float(area_tol),
            0,
            ctypes.addressof(bond_count),
            0,
            0,
            0,
            0,
            0,
        )
    )
    if not _check_status_or_escalate(status, "fracture_coplanar_interfaces"):
        return None
    bc = int(bond_count.value)
    left = np.empty((bc,), dtype=np.int32)
    right = np.empty((bc,), dtype=np.int32)
    areas = np.empty((bc,), dtype=np.float64)
    normals = np.empty((bc, 3), dtype=np.float64)
    bcent = np.empty((bc, 3), dtype=np.float64)
    if bc == 0:
        return left, right, areas, normals, bcent
    status2 = int(
        fn(
            cell_count,
            _data_pointer(cvo),
            _data_pointer(vv),
            _data_pointer(cfo),
            _data_pointer(fvo),
            _data_pointer(fv),
            _data_pointer(fnorm),
            _data_pointer(cent),
            float(normal_tol),
            float(plane_tol),
            float(area_tol),
            bc,
            ctypes.addressof(bond_count),
            _data_pointer(left),
            _data_pointer(right),
            _data_pointer(areas),
            _data_pointer(normals),
            _data_pointer(bcent),
        )
    )
    if not _check_status_or_escalate(status2, "fracture_coplanar_interfaces"):
        return None
    return left, right, areas, normals, bcent


# ---------------------------------------------------------------------------
# 5. Batched curved-cell polynomial inverse locator
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeMappedLocateOutput:
    pair_points: NDArray[np.int64]
    pair_cells: NDArray[np.int32]
    pair_status: NDArray[np.int32]
    pair_reference: NDArray[np.float64]
    pair_enclosure_lower: NDArray[np.float64]
    pair_enclosure_upper: NDArray[np.float64]
    pair_residual: NDArray[np.float64]
    pair_condition: NDArray[np.float64]
    pair_steps: NDArray[np.int32]
    pair_selected_rows: NDArray[np.int32]


def mapped_locate_polynomial(
    node_min: NDArray[np.float64],
    node_max: NDArray[np.float64],
    left: NDArray[np.int64],
    right: NDArray[np.int64],
    leaf: NDArray[np.int64],
    leaf_items: NDArray[np.int64],
    item_min: NDArray[np.float64],
    item_max: NDArray[np.float64],
    *,
    ref_dim: int,
    ambient_dim: int,
    cell_kind: int,
    cell_mask: NDArray[np.uint8] | None,
    cell_poly_valid: NDArray[np.uint8] | None,
    term_offsets: NDArray[np.int64],
    term_exponents: NDArray[np.int32],
    term_coeffs: NDArray[np.float64],
    query_points: NDArray[np.float64],
    residual_tolerance: float,
    reference_tolerance: float,
    parameter_resolution: float,
    max_subdivisions: int = 512,
    parallelism: int = 1,
) -> NativeMappedLocateOutput | None:
    fn = _resolve_symbol("phx_mc_mapped_locate_polynomial")
    if fn is None:
        return None
    nmin = np.ascontiguousarray(node_min, dtype=np.float64).reshape((-1, ambient_dim))
    nmax = np.ascontiguousarray(node_max, dtype=np.float64).reshape((-1, ambient_dim))
    lft = np.ascontiguousarray(left, dtype=np.int64).reshape((-1,))
    rgt = np.ascontiguousarray(right, dtype=np.int64).reshape((-1,))
    lf = np.ascontiguousarray(leaf, dtype=np.int64).reshape((-1,))
    litems = np.ascontiguousarray(leaf_items, dtype=np.int64)
    imin = np.ascontiguousarray(item_min, dtype=np.float64).reshape((-1, ambient_dim))
    imax = np.ascontiguousarray(item_max, dtype=np.float64).reshape((-1, ambient_dim))
    mask = (
        np.ascontiguousarray(cell_mask, dtype=np.uint8).reshape((-1,))
        if cell_mask is not None
        else None
    )
    pvalid = (
        np.ascontiguousarray(cell_poly_valid, dtype=np.uint8).reshape((-1,))
        if cell_poly_valid is not None
        else None
    )
    toff = np.ascontiguousarray(term_offsets, dtype=np.int64).reshape((-1,))
    texp = np.ascontiguousarray(term_exponents, dtype=np.int32).reshape((-1, ref_dim))
    tcoef = np.ascontiguousarray(term_coeffs, dtype=np.float64).reshape((-1,))
    qpts = np.ascontiguousarray(query_points, dtype=np.float64).reshape((-1, ambient_dim))
    tree = _BvhTreeView(
        nmin.shape[0],
        litems.shape[0],
        litems.shape[1] if litems.ndim == 2 else 0,
        imin.shape[0],
        _data_pointer(nmin),
        _data_pointer(nmax),
        0,
        _data_pointer(lft),
        _data_pointer(rgt),
        _data_pointer(lf),
        _data_pointer(litems),
        _data_pointer(imin),
        _data_pointer(imax),
    )
    req = _MappedLocateRequest(
        ctypes.addressof(tree),
        ref_dim,
        ambient_dim,
        cell_kind,
        imin.shape[0],
        _data_pointer(mask),
        _data_pointer(pvalid),
        _data_pointer(toff),
        _data_pointer(texp),
        _data_pointer(tcoef),
        qpts.shape[0],
        _data_pointer(qpts),
        float(residual_tolerance),
        float(reference_tolerance),
        float(parameter_resolution),
        max_subdivisions,
        parallelism,
    )
    out = _MappedLocateOutput()
    status = int(fn(ctypes.addressof(req), ctypes.addressof(out)))
    if not _check_status_or_escalate(status, "mapped_locate_polynomial"):
        return None
    pc = int(out.pair_count)
    p_pts = np.empty((pc,), dtype=np.int64)
    p_cells = np.empty((pc,), dtype=np.int32)
    p_stat = np.empty((pc,), dtype=np.int32)
    p_ref = np.empty((pc, ref_dim), dtype=np.float64)
    p_elo = np.empty((pc, ref_dim), dtype=np.float64)
    p_ehi = np.empty((pc, ref_dim), dtype=np.float64)
    p_res = np.empty((pc,), dtype=np.float64)
    p_cond = np.empty((pc,), dtype=np.float64)
    p_steps = np.empty((pc,), dtype=np.int32)
    p_srows = np.empty((pc, ref_dim), dtype=np.int32)
    if pc == 0:
        return NativeMappedLocateOutput(
            p_pts, p_cells, p_stat, p_ref, p_elo, p_ehi, p_res, p_cond, p_steps, p_srows
        )
    out.pair_capacity = pc
    out.pair_points = _data_pointer(p_pts)
    out.pair_cells = _data_pointer(p_cells)
    out.pair_status = _data_pointer(p_stat)
    out.pair_reference = _data_pointer(p_ref)
    out.pair_enclosure_lower = _data_pointer(p_elo)
    out.pair_enclosure_upper = _data_pointer(p_ehi)
    out.pair_residual = _data_pointer(p_res)
    out.pair_condition = _data_pointer(p_cond)
    out.pair_steps = _data_pointer(p_steps)
    out.pair_selected_rows = _data_pointer(p_srows)
    status2 = int(fn(ctypes.addressof(req), ctypes.addressof(out)))
    if not _check_status_or_escalate(status2, "mapped_locate_polynomial"):
        return None
    return NativeMappedLocateOutput(
        p_pts, p_cells, p_stat, p_ref, p_elo, p_ehi, p_res, p_cond, p_steps, p_srows
    )


def mapped_eval_jacobians(
    ref_dim: int,
    ambient_dim: int,
    cell_count: int,
    term_offsets: NDArray[np.int64],
    term_exponents: NDArray[np.int32],
    term_coeffs: NDArray[np.float64],
    cell_indices: NDArray[np.int64],
    reference_points: NDArray[np.float64],
    /,
) -> NDArray[np.float64] | None:
    fn = _resolve_symbol("phx_mc_mapped_eval_jacobians")
    if fn is None:
        return None
    toff = np.ascontiguousarray(term_offsets, dtype=np.int64).reshape((-1,))
    texp = np.ascontiguousarray(term_exponents, dtype=np.int32).reshape((-1, ref_dim))
    tcoef = np.ascontiguousarray(term_coeffs, dtype=np.float64).reshape((-1,))
    cidx = np.ascontiguousarray(cell_indices, dtype=np.int64).reshape((-1,))
    rpts = np.ascontiguousarray(reference_points, dtype=np.float64).reshape((-1, ref_dim))
    out = np.empty((cidx.shape[0], ambient_dim, ref_dim), dtype=np.float64)
    if cidx.shape[0] == 0:
        return out
    status = int(
        fn(
            ref_dim,
            ambient_dim,
            cell_count,
            _data_pointer(toff),
            _data_pointer(texp),
            _data_pointer(tcoef),
            cidx.shape[0],
            _data_pointer(cidx),
            _data_pointer(rpts),
            _data_pointer(out),
        )
    )
    if not _check_status_or_escalate(status, "mapped_eval_jacobians"):
        return None
    return out


# ---------------------------------------------------------------------------
# 6. Adaptive implicit discovery, bisection, exact ear-clipping & contouring
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeImplicitOctreeOutput:
    leaf_levels: NDArray[np.int32]
    leaf_indices: NDArray[np.int64]
    leaf_boxes: NDArray[np.float64]
    leaf_value_lower: NDArray[np.float64]
    leaf_value_upper: NDArray[np.float64]
    leaf_grad_lower: NDArray[np.float64] | None
    leaf_grad_upper: NDArray[np.float64] | None
    surface_rows: NDArray[np.int64]
    deepest_level: int
    status_flags: int


def implicit_octree_subdivide(
    instructions: NDArray[np.int64],
    indices: NDArray[np.int64],
    parameters: NDArray[np.float64],
    seeds_lower: NDArray[np.float64],
    seeds_upper: NDArray[np.float64] | None,
    workspace_size: int,
    value_output_idx: int,
    domain_lower: NDArray[np.float64],
    domain_upper: NDArray[np.float64],
    target_level: int,
    *,
    grad_output_indices: NDArray[np.int64] | None = None,
    parallelism: int = 1,
) -> NativeImplicitOctreeOutput | None:
    fn = _resolve_symbol("phx_mc_implicit_octree_subdivide")
    if fn is None:
        return None
    inst = np.ascontiguousarray(instructions, dtype=np.int64).reshape((-1, 8))
    idx = np.ascontiguousarray(indices, dtype=np.int64).reshape((-1,))
    par = np.ascontiguousarray(parameters, dtype=np.float64).reshape((-1,))
    slo = np.ascontiguousarray(seeds_lower, dtype=np.float64).reshape((workspace_size,))
    shi = (
        np.ascontiguousarray(seeds_upper, dtype=np.float64).reshape((workspace_size,))
        if seeds_upper is not None
        else slo
    )
    gidx = (
        np.ascontiguousarray(grad_output_indices, dtype=np.int64).reshape((3,))
        if grad_output_indices is not None
        else None
    )
    dlo = np.asarray(domain_lower, dtype=np.float64).reshape((3,))
    dhi = np.asarray(domain_upper, dtype=np.float64).reshape((3,))
    req = _ImplicitOctreeRequest(
        _data_pointer(inst),
        inst.shape[0],
        _data_pointer(idx),
        idx.shape[0],
        _data_pointer(par),
        par.shape[0],
        _data_pointer(slo),
        _data_pointer(shi),
        workspace_size,
        value_output_idx,
        _data_pointer(gidx),
        (_F64 * 3)(float(dlo[0]), float(dlo[1]), float(dlo[2])),
        (_F64 * 3)(float(dhi[0]), float(dhi[1]), float(dhi[2])),
        target_level,
        parallelism,
    )
    out = _ImplicitOctreeOutput()
    status = int(fn(ctypes.addressof(req), ctypes.addressof(out)))
    if not _check_status_or_escalate(status, "implicit_octree_subdivide"):
        return None
    lc = int(out.leaf_count)
    sc = int(out.surface_count)
    levels = np.empty((lc,), dtype=np.int32)
    lindices = np.empty((lc, 3), dtype=np.int64)
    boxes = np.empty((lc, 2, 3), dtype=np.float64)
    vlo = np.empty((lc,), dtype=np.float64)
    vhi = np.empty((lc,), dtype=np.float64)
    glo = np.empty((lc, 3), dtype=np.float64) if gidx is not None else None
    ghi = np.empty((lc, 3), dtype=np.float64) if gidx is not None else None
    srows = np.empty((sc,), dtype=np.int64)
    out.leaf_capacity = lc
    out.surface_capacity = sc
    out.leaf_levels = _data_pointer(levels)
    out.leaf_indices = _data_pointer(lindices)
    out.leaf_boxes = _data_pointer(boxes)
    out.leaf_value_lower = _data_pointer(vlo)
    out.leaf_value_upper = _data_pointer(vhi)
    out.leaf_grad_lower = _data_pointer(glo)
    out.leaf_grad_upper = _data_pointer(ghi)
    out.surface_rows = _data_pointer(srows)
    status2 = int(fn(ctypes.addressof(req), ctypes.addressof(out)))
    if not _check_status_or_escalate(status2, "implicit_octree_subdivide"):
        return None
    return NativeImplicitOctreeOutput(
        levels,
        lindices,
        boxes,
        vlo,
        vhi,
        glo,
        ghi,
        srows,
        int(out.deepest_level),
        int(out.status_flags),
    )


def implicit_bisect_edges(
    instructions: NDArray[np.int64],
    indices: NDArray[np.int64],
    parameters: NDArray[np.float64],
    seeds_lower: NDArray[np.float64],
    seeds_upper: NDArray[np.float64] | None,
    workspace_size: int,
    value_output_idx: int,
    endpoint_bounds: NDArray[np.float64],
    endpoint_signs: NDArray[np.int8],
    tolerance: float,
    issue_representability: int,
    issue_physical_resolution: int,
    *,
    parallelism: int = 1,
) -> (
    tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.int8],
    ]
    | None
):
    fn = _resolve_symbol("phx_mc_implicit_bisect_edges")
    if fn is None:
        return None
    inst = np.ascontiguousarray(instructions, dtype=np.int64).reshape((-1, 8))
    idx = np.ascontiguousarray(indices, dtype=np.int64).reshape((-1,))
    par = np.ascontiguousarray(parameters, dtype=np.float64).reshape((-1,))
    slo = np.ascontiguousarray(seeds_lower, dtype=np.float64).reshape((workspace_size,))
    shi = (
        np.ascontiguousarray(seeds_upper, dtype=np.float64).reshape((workspace_size,))
        if seeds_upper is not None
        else slo
    )
    ep = np.ascontiguousarray(endpoint_bounds, dtype=np.float64).reshape((-1, 2, 3))
    sg = np.ascontiguousarray(endpoint_signs, dtype=np.int8).reshape((-1, 2))
    count = ep.shape[0]
    out_pts = np.empty((count, 3), dtype=np.float64)
    out_errs = np.empty((count,), dtype=np.float64)
    out_iss = np.zeros((count,), dtype=np.int64)
    out_brk = np.empty((count, 2, 3), dtype=np.float64)
    out_sgn = np.empty((count, 2), dtype=np.int8)
    if count == 0:
        return out_pts, out_errs, out_iss, out_brk, out_sgn
    status = int(
        fn(
            _data_pointer(inst),
            inst.shape[0],
            _data_pointer(idx),
            idx.shape[0],
            _data_pointer(par),
            par.shape[0],
            _data_pointer(slo),
            _data_pointer(shi),
            workspace_size,
            value_output_idx,
            count,
            _data_pointer(ep),
            _data_pointer(sg),
            float(tolerance),
            issue_representability,
            issue_physical_resolution,
            parallelism,
            _data_pointer(out_pts),
            _data_pointer(out_errs),
            _data_pointer(out_iss),
            _data_pointer(out_brk),
            _data_pointer(out_sgn),
        )
    )
    if not _check_status_or_escalate(status, "implicit_bisect_edges"):
        return None
    return out_pts, out_errs, out_iss, out_brk, out_sgn


def implicit_exact_ear_clip(
    vertices: NDArray[np.float64],
    cycle_offsets: NDArray[np.int64],
    cycle_vertices: NDArray[np.int64],
    /,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]] | None:
    fn = _resolve_symbol("phx_mc_implicit_exact_ear_clip")
    if fn is None:
        return None
    verts = np.ascontiguousarray(vertices, dtype=np.float64).reshape((-1, 3))
    coff = np.ascontiguousarray(cycle_offsets, dtype=np.int64).reshape((-1,))
    cverts = np.ascontiguousarray(cycle_vertices, dtype=np.int64).reshape((-1,))
    cc = coff.shape[0] - 1
    toff = np.empty((cc + 1,), dtype=np.int64)
    valid = np.empty((cc,), dtype=np.uint8)
    total = _I64(0)
    status = int(
        fn(
            verts.shape[0],
            _data_pointer(verts),
            cc,
            _data_pointer(coff),
            _data_pointer(cverts),
            0,
            _data_pointer(toff),
            0,
            _data_pointer(valid),
            ctypes.addressof(total),
        )
    )
    if not _check_status_or_escalate(status, "implicit_exact_ear_clip"):
        return None
    tot = int(total.value)
    tris = np.empty((tot, 3), dtype=np.int64)
    if tot == 0:
        return toff, tris, valid.astype(np.bool_)
    status2 = int(
        fn(
            verts.shape[0],
            _data_pointer(verts),
            cc,
            _data_pointer(coff),
            _data_pointer(cverts),
            tot,
            _data_pointer(toff),
            _data_pointer(tris),
            _data_pointer(valid),
            ctypes.addressof(total),
        )
    )
    if not _check_status_or_escalate(status2, "implicit_exact_ear_clip"):
        return None
    return toff, tris, valid.astype(np.bool_)


def implicit_certify_triangles(
    corners: NDArray[np.float64],
    root_errors: NDArray[np.float64] | None,
    gradients: NDArray[np.float64] | None,
    /,
    *,
    need_certified: bool = True,
    need_widest: bool = True,
) -> tuple[NDArray[np.bool_] | None, NDArray[np.int64] | None] | None:
    fn = _resolve_symbol("phx_mc_implicit_certify_triangles")
    if fn is None:
        return None
    c = np.ascontiguousarray(corners, dtype=np.float64).reshape((-1, 3, 3))
    count = c.shape[0]
    errs = (
        np.ascontiguousarray(root_errors, dtype=np.float64).reshape((-1, 3))
        if need_certified and root_errors is not None
        else None
    )
    grads = (
        np.ascontiguousarray(gradients, dtype=np.float64).reshape((-1, 3))
        if need_certified and gradients is not None
        else None
    )
    out_cert = np.empty((count,), dtype=np.uint8) if need_certified else None
    out_widest = np.empty((count,), dtype=np.int64) if need_widest else None
    if count == 0:
        return (
            None if out_cert is None else out_cert.astype(np.bool_),
            out_widest,
        )
    status = int(
        fn(
            count,
            _data_pointer(c),
            _data_pointer(errs),
            _data_pointer(grads),
            _data_pointer(out_cert),
            _data_pointer(out_widest),
        )
    )
    if not _check_status_or_escalate(status, "implicit_certify_triangles"):
        return None
    return (
        None if out_cert is None else out_cert.astype(np.bool_),
        out_widest,
    )


def implicit_contour_cells(
    cell_signs: NDArray[np.int8],
    cell_values: NDArray[np.float64],
    cell_boxes: NDArray[np.float64],
    cell_roots: NDArray[np.int64],
    cell_face_center_signs: NDArray[np.int8],
    root_vertices: NDArray[np.int64],
    root_points: NDArray[np.float64],
    root_errors: NDArray[np.float64],
    root_issues: NDArray[np.int64],
    root_order_keys: NDArray[np.int64],
    issue_bits: tuple[int, int, int, int],
    /,
) -> tuple[NDArray[np.int8], NDArray[np.int64], NDArray[np.int64]] | None:
    fn = _resolve_symbol("phx_mc_implicit_contour_cells")
    if fn is None:
        return None
    cs = np.ascontiguousarray(cell_signs, dtype=np.int8).reshape((-1, 8))
    cv = np.ascontiguousarray(cell_values, dtype=np.float64).reshape((-1, 8))
    cb = np.ascontiguousarray(cell_boxes, dtype=np.float64).reshape((-1, 6))
    cr = np.ascontiguousarray(cell_roots, dtype=np.int64).reshape((-1, 12))
    cfcs = np.ascontiguousarray(cell_face_center_signs, dtype=np.int8).reshape((-1, 6))
    rv = np.ascontiguousarray(root_vertices, dtype=np.int64).reshape((-1,))
    rp = np.ascontiguousarray(root_points, dtype=np.float64).reshape((-1, 3))
    re = np.ascontiguousarray(root_errors, dtype=np.float64).reshape((-1,))
    ri = np.ascontiguousarray(root_issues, dtype=np.int64).reshape((-1,))
    rk = np.ascontiguousarray(root_order_keys, dtype=np.int64).reshape((-1,))
    ibits = np.asarray(issue_bits, dtype=np.int64).reshape((4,))
    count = cs.shape[0]
    out_cnt = np.zeros((count,), dtype=np.int8)
    out_tris = np.zeros((count, 10, 3), dtype=np.int64)
    out_iss = np.zeros((count,), dtype=np.int64)
    if count == 0:
        return out_cnt, out_tris, out_iss
    status = int(
        fn(
            count,
            rv.shape[0],
            _data_pointer(cs),
            _data_pointer(cv),
            _data_pointer(cb),
            _data_pointer(cr),
            _data_pointer(cfcs),
            _data_pointer(rv),
            _data_pointer(rp),
            _data_pointer(re),
            _data_pointer(ri),
            _data_pointer(rk),
            _data_pointer(ibits),
            _data_pointer(out_cnt),
            _data_pointer(out_tris),
            _data_pointer(out_iss),
        )
    )
    if not _check_status_or_escalate(status, "implicit_contour_cells"):
        return None
    return out_cnt, out_tris, out_iss


__all__ = [
    "NativeAmrCutCellOutput",
    "NativeExactPlaneClipOutput",
    "NativeFractureVoronoiOutput",
    "NativeImplicitOctreeOutput",
    "NativeMappedLocateOutput",
    "NativeMetricAdapt2DOutput",
    "NativeOversetOutput",
    "NativePrismLayersExtOutput",
    "NativeSimplexClipBatch",
    "amr_cut_cell_2d",
    "amr_cut_cell_3d",
    "clip_simplices_batch",
    "clip_tet_halfspaces_exact",
    "fracture_clip_cell_plane",
    "fracture_clip_voronoi_cells",
    "fracture_coplanar_interfaces",
    "iga_uv_classify_polygon",
    "iga_uv_clip_polygons_box",
    "iga_uv_loops_intersect",
    "implicit_bisect_edges",
    "implicit_certify_triangles",
    "implicit_contour_cells",
    "implicit_exact_ear_clip",
    "implicit_octree_subdivide",
    "mapped_eval_jacobians",
    "mapped_locate_polynomial",
    "metric2d_adapt",
    "metric2d_edge_lengths",
    "metric2d_locate",
    "metric2d_log_euclidean_mean",
    "metric2d_pullback",
    "metric2d_triangle_quality",
    "mixed_close_templates",
    "overset_assemble_2d",
    "overset_assemble_polyhedral",
    "prism_certify_tri_collisions",
    "prism_layers_extended",
    "surface_physical_angle_flips",
]
