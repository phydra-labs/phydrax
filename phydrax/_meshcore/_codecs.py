#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional ctypes bindings for native mesh, CAD BRep-text, NanoVDB, and Urban GIS codecs."""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, assert_never

import numpy as np

from ._runtime import (
    _F64,
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    _U64,
    MeshcoreLibrary,
    MeshcoreStatus,
    MeshcoreUnavailableError,
)


_U32 = ctypes.c_uint32
_U8 = ctypes.c_uint8
_I8 = ctypes.c_int8


class MeshIoErrorKind(IntEnum):
    """Domain error classification returned by native mesh/CAD/voxel/GIS codecs."""

    NONE = 0
    MALFORMED = 1
    LIMIT = 2
    INVALID_FORMAT = 3
    DANGLING_REF = 4
    CYCLIC_REF = 5
    DEGENERATE = 6


class MeshIoDType(IntEnum):
    """Scalar element dtype codes shared by native PLY and VTK codecs."""

    INT8 = 0
    UINT8 = 1
    INT16 = 2
    UINT16 = 3
    INT32 = 4
    UINT32 = 5
    INT64 = 6
    UINT64 = 7
    FLOAT32 = 8
    FLOAT64 = 9


class SurfaceCellKind(IntEnum):
    """Cell kind codes emitted by native STL/OBJ/OFF/PLY decoders."""

    VERTEX = 0
    LINE = 1
    TRIANGLE = 2
    QUAD = 3
    POLYGON = 4


class NanoVdbGridType(IntEnum):
    """NanoVDB GridType discriminators supported by the native encoder."""

    FLOAT32 = 1
    FLOAT64 = 2
    VEC3F = 6


class NanoVdbChecksumMode(IntEnum):
    """NanoVDB IEEE CRC32 modes supported by the native encoder."""

    NONE = 0
    PARTIAL = 1
    FULL = 2


# ---------------------------------------------------------------------------
# C ABI structures & NumPy structured dtypes
# ---------------------------------------------------------------------------


class _BrepTextSummary(ctypes.Structure):
    _fields_ = [
        ("version", _I32),
        ("error_kind", _I32),
        ("error_byte_offset", _I64),
        ("derived_polygon3d", _I64),
        ("derived_polygon_on_tri", _I64),
        ("derived_triangulations", _I64),
        ("location_count", _I64),
        ("location_factor_count", _I64),
        ("curve2d_count", _I64),
        ("curve3d_count", _I64),
        ("swept_curve_count", _I64),
        ("curve_wrapper_count", _I64),
        ("surface_count", _I64),
        ("surface_wrapper_count", _I64),
        ("real_arena_count", _I64),
        ("int_arena_count", _I64),
        ("tshape_count", _I64),
        ("rep_count", _I64),
        ("child_count", _I64),
        ("root_orientation", _I32),
        ("reserved0", _I32),
        ("root_number", _I64),
        ("root_location", _I64),
        ("error_entity_length", _I64),
        ("error_message_length", _I64),
    ]


class _BrepTextExportArrays(ctypes.Structure):
    _fields_ = [
        ("location_capacity", _I64),
        ("locations", _P),
        ("location_factor_capacity", _I64),
        ("location_factors", _P),
        ("curve2d_capacity", _I64),
        ("curves2d", _P),
        ("curve3d_capacity", _I64),
        ("curves3d", _P),
        ("swept_curve_capacity", _I64),
        ("swept_curves", _P),
        ("curve_wrapper_capacity", _I64),
        ("curve_wrappers", _P),
        ("surface_capacity", _I64),
        ("surfaces", _P),
        ("surface_wrapper_capacity", _I64),
        ("surface_wrappers", _P),
        ("real_arena_capacity", _I64),
        ("real_arena", _P),
        ("int_arena_capacity", _I64),
        ("int_arena", _P),
        ("tshape_capacity", _I64),
        ("tshapes", _P),
        ("rep_capacity", _I64),
        ("reps", _P),
        ("child_capacity", _I64),
        ("children", _P),
    ]


class _BrepTextSerializeRequest(ctypes.Structure):
    _fields_ = [
        ("version", _I32),
        ("root_orientation", _I32),
        ("root_record_index", _I64),
        ("root_location", _I64),
        ("location_count", _I64),
        ("location_offsets", _P),
        ("location_bytes", _P),
        ("curve2d_count", _I64),
        ("curve2d_offsets", _P),
        ("curve2d_bytes", _P),
        ("curve3d_count", _I64),
        ("curve3d_offsets", _P),
        ("curve3d_bytes", _P),
        ("surface_count", _I64),
        ("surface_offsets", _P),
        ("surface_bytes", _P),
        ("record_count", _I64),
        ("record_kinds", _P),
        ("record_geom_offsets", _P),
        ("record_geom_bytes", _P),
        ("record_flags_7", _P),
        ("record_child_offsets", _P),
        ("child_orientations", _P),
        ("child_record_indices", _P),
        ("child_locations", _P),
    ]


BREP_LOCATION_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("reserved", np.int32),
        ("factor_offset", np.int64),
        ("factor_count", np.int64),
        ("matrix", np.float64, (12,)),
    ],
    align=True,
)
BREP_LOC_FACTOR_DTYPE = np.dtype(
    [("factor_index", np.int64), ("power", np.int64)],
    align=True,
)
BREP_CURVE_WRAPPER_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("has_direction", np.int32),
        ("param0", np.float64),
        ("param1", np.float64),
        ("direction", np.float64, (3,)),
    ],
    align=True,
)
BREP_CURVE_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("dimension", np.int32),
        ("rational", np.int32),
        ("periodic", np.int32),
        ("degree", np.int32),
        ("pole_count", np.int32),
        ("knot_count", np.int32),
        ("reserved", np.int32),
        ("wrapper_offset", np.int64),
        ("wrapper_count", np.int64),
        ("real_offset", np.int64),
        ("real_count", np.int64),
        ("int_offset", np.int64),
        ("int_count", np.int64),
    ],
    align=True,
)
BREP_SURFACE_WRAPPER_DTYPE = np.dtype(
    [("kind", np.int32), ("reserved", np.int32), ("params", np.float64, (4,))],
    align=True,
)
BREP_SURFACE_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("u_rational", np.int32),
        ("v_rational", np.int32),
        ("u_periodic", np.int32),
        ("v_periodic", np.int32),
        ("u_degree", np.int32),
        ("v_degree", np.int32),
        ("u_poles", np.int32),
        ("v_poles", np.int32),
        ("u_knots", np.int32),
        ("v_knots", np.int32),
        ("swept_curve_index", np.int32),
        ("wrapper_offset", np.int64),
        ("wrapper_count", np.int64),
        ("real_offset", np.int64),
        ("real_count", np.int64),
        ("int_offset", np.int64),
        ("int_count", np.int64),
    ],
    align=True,
)
BREP_REP_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("reserved", np.int32),
        ("curve", np.int64),
        ("second", np.int64),
        ("surface", np.int64),
        ("location", np.int64),
        ("first", np.float64),
        ("last", np.float64),
    ],
    align=True,
)
BREP_REF_DTYPE = np.dtype(
    [
        ("orientation", np.int32),
        ("reserved", np.int32),
        ("number", np.int64),
        ("location", np.int64),
    ],
    align=True,
)
BREP_TSHAPE_DTYPE = np.dtype(
    [
        ("kind", np.int32),
        ("has_tolerance", np.int32),
        ("has_point", np.int32),
        ("same_parameter", np.int32),
        ("same_range", np.int32),
        ("degenerated", np.int32),
        ("number", np.int64),
        ("tolerance", np.float64),
        ("point", np.float64, (3,)),
        ("surface", np.int64),
        ("surface_location", np.int64),
        ("rep_offset", np.int64),
        ("rep_count", np.int64),
        ("child_offset", np.int64),
        ("child_count", np.int64),
    ],
    align=True,
)


class _OfSummary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("format_kind", _I32),
        ("point_count", _I64),
        ("face_count", _I64),
        ("total_face_vertices", _I64),
        ("label_count", _I64),
        ("patch_count", _I64),
        ("kv_count", _I64),
        ("string_bytes", _I64),
        ("error_message_length", _I64),
    ]


OF_PATCH_DTYPE = np.dtype(
    [
        ("name_offset", np.int64),
        ("name_length", np.int64),
        ("type_offset", np.int64),
        ("type_length", np.int64),
        ("neighbour_offset", np.int64),
        ("neighbour_length", np.int64),
        ("n_faces", np.int64),
        ("start_face", np.int64),
        ("extra_offset", np.int64),
        ("extra_count", np.int64),
    ],
    align=True,
)
OF_KV_DTYPE = np.dtype(
    [
        ("key_offset", np.int64),
        ("key_length", np.int64),
        ("val_offset", np.int64),
        ("val_length", np.int64),
    ],
    align=True,
)


class _GmshSummary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("reserved", _I32),
        ("node_count", _I64),
        ("param_block_count", _I64),
        ("total_param_nodes", _I64),
        ("total_param_values", _I64),
        ("elem_block_count", _I64),
        ("total_elems", _I64),
        ("total_elem_nodes", _I64),
        ("entity_count", _I64),
        ("total_phys_tags", _I64),
        ("total_bnd_tags", _I64),
        ("error_message_length", _I64),
    ]


GMSH_PARAM_BLOCK_DTYPE = np.dtype(
    [
        ("entity_dim", np.int32),
        ("entity_tag", np.int32),
        ("param_dim", np.int32),
        ("reserved", np.int32),
        ("node_offset", np.int64),
        ("node_count", np.int64),
        ("value_offset", np.int64),
    ],
    align=True,
)
GMSH_ELEM_BLOCK_DTYPE = np.dtype(
    [
        ("entity_dim", np.int32),
        ("entity_tag", np.int32),
        ("phys_tag", np.int32),
        ("elem_type", np.int32),
        ("node_count_per_elem", np.int32),
        ("reserved", np.int32),
        ("elem_offset", np.int64),
        ("elem_count", np.int64),
        ("node_offset", np.int64),
    ],
    align=True,
)
GMSH_ENTITY_DTYPE = np.dtype(
    [
        ("dimension", np.int32),
        ("tag", np.int32),
        ("bounds_min", np.float64, (3,)),
        ("bounds_max", np.float64, (3,)),
        ("phys_offset", np.int64),
        ("phys_count", np.int64),
        ("bnd_offset", np.int64),
        ("bnd_count", np.int64),
    ],
    align=True,
)


class _SurfaceIoSummary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("point_is_f32", _I32),
        ("point_count", _I64),
        ("block_count", _I64),
        ("total_cell_indices", _I64),
        ("group_count", _I64),
        ("total_group_entries", _I64),
        ("group_name_bytes", _I64),
        ("solid_name_length", _I64),
        ("scalar_column_count", _I64),
        ("scalar_value_count", _I64),
        ("error_message_length", _I64),
    ]


SURF_BLOCK_DTYPE = np.dtype(
    [
        ("cell_kind", np.int32),
        ("width", np.int32),
        ("cell_count", np.int64),
        ("index_offset", np.int64),
        ("global_cell_start", np.int64),
    ],
    align=True,
)
SURF_GROUP_DTYPE = np.dtype(
    [
        ("name_offset", np.int64),
        ("name_length", np.int64),
        ("entry_offset", np.int64),
        ("entry_count", np.int64),
    ],
    align=True,
)


class _VtkPolySummary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("reserved", _I32),
        ("cell_count", _I64),
        ("total_faces", _I64),
        ("total_face_vertices", _I64),
        ("total_unique_vertices", _I64),
        ("error_message_length", _I64),
    ]


class _NanoVdbHeaderInfo(ctypes.Structure):
    _fields_ = [
        ("magic", _U64),
        ("version_major", _U32),
        ("version_minor", _U32),
        ("version_patch", _U32),
        ("grid_count", _U32),
        ("codec", _U32),
        ("grid_type", _U32),
        ("grid_class", _U32),
        ("checksum_valid", _I32),
        ("grid_size", _U64),
        ("file_size", _U64),
        ("voxel_count", _U64),
        ("leaf_count", _U32),
        ("lower_count", _U32),
        ("upper_count", _U32),
        ("root_tile_count", _U32),
        ("voxel_size", _F64 * 3),
        ("origin", _F64 * 3),
        ("index_bbox_min", _I32 * 3),
        ("index_bbox_max", _I32 * 3),
        ("world_bbox_min", _F64 * 3),
        ("world_bbox_max", _F64 * 3),
        ("checksum", _U64),
        ("grid_buffer_offset", _I64),
        ("name_length", _I64),
    ]


class _UrbanLod2Summary(ctypes.Structure):
    _fields_ = [
        ("error_kind", _I32),
        ("reserved", _I32),
        ("vertex_count", _I64),
        ("triangle_count", _I64),
        ("error_message_length", _I64),
    ]


# ---------------------------------------------------------------------------
# Lazy symbol table (does NOT register into _runtime._SIGNATURES so older
# wheels without Wave 2B symbols continue to load and fall back cleanly).
# ---------------------------------------------------------------------------

_CODEC_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    # Layer 1: BRep text
    "phx_mc_brep_text_parse": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_brep_text_error_detail": (_I32, (_P, _I64, _P, _I64, _P)),
    "phx_mc_brep_text_export": (_I32, (_P, _P)),
    "phx_mc_brep_text_analyze_topology": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_brep_text_free": (None, (_P,)),
    "phx_mc_brep_text_serialize": (_I32, (_P, _P)),
    "phx_mc_brep_text_bytes_size": (_I64, (_P,)),
    "phx_mc_brep_text_bytes_copy": (_I32, (_P, _I64, _P)),
    "phx_mc_brep_text_bytes_free": (None, (_P,)),
    # Layer 2: shared byte buffer
    "phx_mc_io_bytes_size": (_I64, (_P,)),
    "phx_mc_io_bytes_copy": (_I32, (_P, _I64, _P)),
    "phx_mc_io_bytes_free": (None, (_P,)),
    # Layer 2: polyhedral & facet lookup
    "phx_mc_orient_polyhedra_batch": (_I32, (_I64, _P, _I64, _P, _I64, _P, _P, _P, _P)),
    "phx_mc_polyhedra_signed_volumes6": (_I32, (_I64, _P, _I64, _P, _I64, _P, _P, _P)),
    "phx_mc_facet_lookup_match": (
        _I32,
        (_I32, _I64, _P, _P, _P, _I64, _P, _P, _I64, _P, _P),
    ),
    # Layer 2: OpenFOAM
    "phx_mc_of_parse_points": (_I32, (_P, _I64, _I64, _P, _P)),
    "phx_mc_of_parse_faces": (_I32, (_P, _I64, _I64, _P, _P)),
    "phx_mc_of_parse_label_list": (_I32, (_P, _I64, _I64, _I32, _P, _P)),
    "phx_mc_of_parse_boundary": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_of_export_points": (_I32, (_P, _I64, _P)),
    "phx_mc_of_export_faces": (_I32, (_P, _I64, _P, _I64, _P)),
    "phx_mc_of_export_labels": (_I32, (_P, _I64, _P)),
    "phx_mc_of_export_boundary": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_of_error_message": (_I32, (_P, _I64, _P)),
    "phx_mc_of_free": (None, (_P,)),
    "phx_mc_of_encode_ascii_points": (_I32, (_I64, _P, _P)),
    "phx_mc_of_encode_ascii_faces": (_I32, (_I64, _P, _P, _P)),
    "phx_mc_of_encode_ascii_labels": (_I32, (_I64, _P, _P)),
    # Layer 2: Gmsh
    "phx_mc_gmsh_parse_nodes_msh4": (_I32, (_P, _I64, _I32, _I32, _I64, _P, _P)),
    "phx_mc_gmsh_parse_nodes_msh2": (_I32, (_P, _I64, _I32, _I32, _I64, _P, _P)),
    "phx_mc_gmsh_parse_elements_msh4": (_I32, (_P, _I64, _I32, _I32, _I64, _P, _P)),
    "phx_mc_gmsh_parse_elements_msh2": (_I32, (_P, _I64, _I32, _I32, _I64, _P, _P)),
    "phx_mc_gmsh_parse_entities_msh4": (_I32, (_P, _I64, _I32, _I32, _P, _P)),
    "phx_mc_gmsh_export_nodes": (_I32, (_P, _I64, _P, _P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_gmsh_export_elements": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_gmsh_export_entities": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_gmsh_error_message": (_I32, (_P, _I64, _P)),
    "phx_mc_gmsh_free": (None, (_P,)),
    # Layer 2: Surface formats
    "phx_mc_stl_decode_ascii": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_stl_deduplicate_f32": (_I32, (_I64, _P, _P, _P)),
    "phx_mc_stl_encode_ascii": (_I32, (_I64, _P, _I64, _P, _P)),
    "phx_mc_obj_decode": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_obj_encode": (_I32, (_I64, _P, _I64, _P, _P, _P, _I64, _P, _P, _P, _P)),
    "phx_mc_off_decode": (_I32, (_P, _I64, _P, _P)),
    "phx_mc_off_encode": (_I32, (_I64, _P, _I64, _P, _P, _P)),
    "phx_mc_ply_decode_faces": (
        _I32,
        (_P, _I64, _I64, _I32, _I32, _I64, _I32, _P, _P, _P, _I32, _P, _P, _P),
    ),
    "phx_mc_ply_decode_ascii_vertices": (_I32, (_P, _I64, _I64, _I64, _I32, _P, _P)),
    "phx_mc_surface_io_export": (
        _I32,
        (
            _P,
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _I64,
            _P,
            _I64,
            _P,
            _I64,
            _P,
            _I64,
            _P,
            _I64,
            _P,
            _I64,
            _P,
        ),
    ),
    "phx_mc_surface_io_error_message": (_I32, (_P, _I64, _P)),
    "phx_mc_surface_io_free": (None, (_P,)),
    # Layer 2: VTK
    "phx_mc_vtk_split_legacy_cells": (_I32, (_I64, _I64, _P, _I64, _P, _P, _P)),
    "phx_mc_vtk_parse_ascii_array": (_I32, (_P, _I64, _I64, _I64, _I32, _P, _P)),
    "phx_mc_vtk_format_ascii_array": (_I32, (_I64, _I32, _P, _P)),
    "phx_mc_vtk_decode_polyhedron_streams": (
        _I32,
        (_I64, _P, _P, _I64, _I64, _P, _I32, _P, _P),
    ),
    "phx_mc_vtk_poly_export": (_I32, (_P, _I64, _P, _P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_vtk_poly_error_message": (_I32, (_P, _I64, _P)),
    "phx_mc_vtk_poly_free": (None, (_P,)),
    "phx_mc_vtk_encode_polyhedron_streams": (_I32, (_I64, _P, _P, _P, _I64, _P, _P, _P)),
    # Layer 2: NanoVDB
    "phx_mc_nanovdb_encode": (
        _I32,
        (_P, _I64, _U32, _U32, _I32, _P, _P, _P, _I64, _P, _P, _I64, _P, _I64, _P),
    ),
    "phx_mc_nanovdb_decode_header": (_I32, (_P, _I64, _P, _I64, _P, _I64, _P)),
    "phx_mc_nanovdb_sample_voxels": (_I32, (_P, _I64, _I64, _P, _P, _P, _I64, _P)),
    # Layer 2: Urban GIS
    "phx_mc_urban_prune_polygon_corners": (_I32, (_I64, _P, _F64, _F64, _I64, _P, _P)),
    "phx_mc_urban_ear_clip_2d": (_I32, (_I64, _P, _I64, _P, _P)),
    "phx_mc_urban_triangulate_lod2": (_I32, (_I64, _P, _P, _F64, _P, _P)),
    "phx_mc_urban_lod2_export": (_I32, (_P, _I64, _P, _I64, _P, _P)),
    "phx_mc_urban_lod2_error_message": (_I32, (_P, _I64, _P)),
    "phx_mc_urban_lod2_free": (None, (_P,)),
}

_SYMBOL_CACHE_LOCK = threading.Lock()
_SYMBOL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def _resolve_symbols(*names: str) -> tuple[Any, ...] | None:
    """Resolve optional Wave 2B C ABI symbols from the active meshcore library."""
    try:
        library: MeshcoreLibrary = _load_library()
    except MeshcoreUnavailableError:
        return None
    cache_key = (str(library.path), library.build_hash)
    with _SYMBOL_CACHE_LOCK:
        table = _SYMBOL_CACHE.get(cache_key)
        if table is None:
            if len(_SYMBOL_CACHE) >= 8:
                _SYMBOL_CACHE.clear()
            table = {}
            _SYMBOL_CACHE[cache_key] = table
        resolved: list[Any] = []
        cdll = library._library
        for name in names:
            if name in table:
                fn = table[name]
            else:
                restype, argtypes = _CODEC_SIGNATURES[name]
                # ctypes reports a missing symbol only as AttributeError.
                try:
                    fn = cdll[name]
                except AttributeError:
                    fn = None
                if fn is not None:
                    fn.restype = restype
                    fn.argtypes = argtypes
                table[name] = fn
            if fn is None:
                return None
            resolved.append(fn)
    return tuple(resolved)


def mesh_io_available(symbol: str = "phx_mc_orient_polyhedra_batch") -> bool:
    """Return True if the active native meshcore library exports ``symbol``."""
    return _resolve_symbols(symbol) is not None


def _ptr(array: np.ndarray | None) -> int:
    if array is None or array.size == 0:
        return 0
    return array.ctypes.data


def _bytes_view(payload: bytes | bytearray | memoryview) -> tuple[np.ndarray, int, int]:
    """Return a contiguous uint8 view keeping ``payload`` pinned during C calls."""
    view = np.frombuffer(payload, dtype=np.uint8)
    if not view.flags.c_contiguous:
        view = np.ascontiguousarray(view, dtype=np.uint8)
    return view, _ptr(view), view.size


def _take_io_bytes(
    handle: ctypes.c_void_p,
    fn_size: Callable[[ctypes.c_void_p], int],
    fn_copy: Callable[[ctypes.c_void_p, int, int], int],
    fn_free: Callable[[ctypes.c_void_p], None],
) -> bytes:
    """Copy a native byte buffer into Python ``bytes`` and release the handle."""
    try:
        size = int(fn_size(handle))
        if size <= 0:
            return b""
        buf = ctypes.create_string_buffer(size)
        status = fn_copy(handle, size, ctypes.addressof(buf))
        _raise_for_call(status, "io_bytes_copy")
        return buf.raw
    finally:
        if handle.value:
            fn_free(handle)


def _check_parse_status(status: int, operation: str) -> None:
    """Allow OK or INVALID_INPUT when a handle carries structured domain error details."""
    if status not in (int(MeshcoreStatus.OK), int(MeshcoreStatus.INVALID_INPUT)):
        _raise_for_call(status, operation)


def _read_error_message(
    handle: ctypes.c_void_p,
    length: int,
    fn_msg: Callable[[ctypes.c_void_p, int, int], int],
) -> str:
    if length <= 0:
        return ""
    buf = ctypes.create_string_buffer(length + 1)
    status = fn_msg(handle, length + 1, ctypes.addressof(buf))
    if status != 0:
        return ""
    return buf.raw[:length].decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Polyhedral orientation & canonical facet lookup
# ---------------------------------------------------------------------------


def orient_polyhedra_batch(
    coordinates: np.ndarray,
    cell_face_offsets: np.ndarray,
    face_vertex_offsets: np.ndarray,
    face_vertices: np.ndarray,
    *,
    return_oriented_vertices: bool = True,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Orient a batch of polyhedra outward via edge-BFS + signed volume."""
    fns = _resolve_symbols("phx_mc_orient_polyhedra_batch")
    if fns is None:
        return None
    (fn_orient,) = fns
    coords = np.ascontiguousarray(coordinates, dtype=np.float64)
    cfo = np.ascontiguousarray(cell_face_offsets, dtype=np.int64)
    fvo = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    fv = np.ascontiguousarray(face_vertices, dtype=np.int32)
    cell_count = cfo.shape[0] - 1
    face_count = fvo.shape[0] - 1
    out_flips = np.empty((face_count,), dtype=np.int8)
    out_oriented = (
        np.empty((fv.shape[0],), dtype=np.int32) if return_oriented_vertices else None
    )
    status = fn_orient(
        coords.shape[0],
        _ptr(coords),
        cell_count,
        _ptr(cfo),
        face_count,
        _ptr(fvo),
        _ptr(fv),
        _ptr(out_flips),
        _ptr(out_oriented),
    )
    _raise_for_call(status, "orient_polyhedra_batch")
    return out_flips, out_oriented


def polyhedra_signed_volumes6(
    coordinates: np.ndarray,
    cell_face_offsets: np.ndarray,
    face_vertex_offsets: np.ndarray,
    face_vertices: np.ndarray,
) -> np.ndarray | None:
    """Compute 6x signed volume relative to unique-vertex centroid for each cell."""
    fns = _resolve_symbols("phx_mc_polyhedra_signed_volumes6")
    if fns is None:
        return None
    (fn_vols,) = fns
    coords = np.ascontiguousarray(coordinates, dtype=np.float64)
    cfo = np.ascontiguousarray(cell_face_offsets, dtype=np.int64)
    fvo = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    fv = np.ascontiguousarray(face_vertices, dtype=np.int32)
    cell_count = cfo.shape[0] - 1
    face_count = fvo.shape[0] - 1
    out_vols = np.empty((cell_count,), dtype=np.float64)
    status = fn_vols(
        coords.shape[0],
        _ptr(coords),
        cell_count,
        _ptr(cfo),
        face_count,
        _ptr(fvo),
        _ptr(fv),
        _ptr(out_vols),
    )
    _raise_for_call(status, "polyhedra_signed_volumes6")
    return out_vols


def facet_lookup_match(
    mode: int,
    haystack_offsets: np.ndarray,
    haystack_vertices: np.ndarray,
    haystack_ids: np.ndarray,
    query_offsets: np.ndarray,
    query_vertices: np.ndarray,
    *,
    not_found_id: int = -1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Match query facets against haystack facets using native flat-hash lookup."""
    fns = _resolve_symbols("phx_mc_facet_lookup_match")
    if fns is None:
        return None
    (fn_match,) = fns
    h_off = np.ascontiguousarray(haystack_offsets, dtype=np.int64)
    h_vert = np.ascontiguousarray(haystack_vertices, dtype=np.int32)
    h_ids = np.ascontiguousarray(haystack_ids, dtype=np.int64)
    q_off = np.ascontiguousarray(query_offsets, dtype=np.int64)
    q_vert = np.ascontiguousarray(query_vertices, dtype=np.int32)
    h_count = h_off.shape[0] - 1
    q_count = q_off.shape[0] - 1
    out_ids = np.empty((q_count,), dtype=np.int64)
    out_rows = np.empty((q_count,), dtype=np.int64)
    status = fn_match(
        mode,
        h_count,
        _ptr(h_off),
        _ptr(h_vert),
        _ptr(h_ids),
        q_count,
        _ptr(q_off),
        _ptr(q_vert),
        not_found_id,
        _ptr(out_ids),
        _ptr(out_rows),
    )
    _raise_for_call(status, "facet_lookup_match")
    return out_ids, out_rows


# ---------------------------------------------------------------------------
# OpenFOAM polyMesh codecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeOfPointsResult:
    error_kind: MeshIoErrorKind
    error_message: str
    format_kind: int
    points: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeOfFacesResult:
    error_kind: MeshIoErrorKind
    error_message: str
    format_kind: int
    face_offsets: np.ndarray
    face_vertices: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeOfLabelsResult:
    error_kind: MeshIoErrorKind
    error_message: str
    format_kind: int
    labels: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeOfBoundaryPatch:
    name: str
    patch_type: str
    neighbour_patch: str | None
    n_faces: int
    start_face: int
    extra_entries: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class NativeOfBoundaryResult:
    error_kind: MeshIoErrorKind
    error_message: str
    format_kind: int
    patches: tuple[NativeOfBoundaryPatch, ...]


def openfoam_parse_points(
    raw: bytes | bytearray | memoryview,
    max_vertices: int,
) -> NativeOfPointsResult | None:
    """Parse an OpenFOAM ``points`` file natively."""
    fns = _resolve_symbols(
        "phx_mc_of_parse_points",
        "phx_mc_of_export_points",
        "phx_mc_of_error_message",
        "phx_mc_of_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _OfSummary()
    status = fn_parse(
        ptr, length, max_vertices, ctypes.byref(handle), ctypes.byref(summary)
    )
    _ = pin
    try:
        _check_parse_status(status, "of_parse_points")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeOfPointsResult(
                err_kind, msg, summary.format_kind, np.empty((0, 3), dtype=np.float64)
            )
        points = np.empty((summary.point_count, 3), dtype=np.float64)
        exp_status = fn_export(handle, summary.point_count, _ptr(points))
        _raise_for_call(exp_status, "of_export_points")
        return NativeOfPointsResult(err_kind, "", summary.format_kind, points)
    finally:
        if handle.value:
            fn_free(handle)


def openfoam_parse_faces(
    raw: bytes | bytearray | memoryview,
    max_faces: int,
) -> NativeOfFacesResult | None:
    """Parse an OpenFOAM ``faces`` file natively into CSR arrays."""
    fns = _resolve_symbols(
        "phx_mc_of_parse_faces",
        "phx_mc_of_export_faces",
        "phx_mc_of_error_message",
        "phx_mc_of_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _OfSummary()
    status = fn_parse(ptr, length, max_faces, ctypes.byref(handle), ctypes.byref(summary))
    _ = pin
    try:
        _check_parse_status(status, "of_parse_faces")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeOfFacesResult(
                err_kind,
                msg,
                summary.format_kind,
                np.zeros((1,), dtype=np.int64),
                np.empty((0,), dtype=np.int32),
            )
        offsets = np.empty((summary.face_count + 1,), dtype=np.int64)
        vertices = np.empty((summary.total_face_vertices,), dtype=np.int32)
        exp_status = fn_export(
            handle,
            offsets.shape[0],
            _ptr(offsets),
            vertices.shape[0],
            _ptr(vertices),
        )
        _raise_for_call(exp_status, "of_export_faces")
        return NativeOfFacesResult(err_kind, "", summary.format_kind, offsets, vertices)
    finally:
        if handle.value:
            fn_free(handle)


def openfoam_parse_label_list(
    raw: bytes | bytearray | memoryview,
    max_count: int,
    *,
    allow_empty: bool = False,
) -> NativeOfLabelsResult | None:
    """Parse an OpenFOAM ``owner`` or ``neighbour`` labelList natively."""
    fns = _resolve_symbols(
        "phx_mc_of_parse_label_list",
        "phx_mc_of_export_labels",
        "phx_mc_of_error_message",
        "phx_mc_of_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _OfSummary()
    status = fn_parse(
        ptr,
        length,
        max_count,
        1 if allow_empty else 0,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    _ = pin
    try:
        _check_parse_status(status, "of_parse_label_list")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeOfLabelsResult(
                err_kind, msg, summary.format_kind, np.empty((0,), dtype=np.int32)
            )
        labels = np.empty((summary.label_count,), dtype=np.int32)
        exp_status = fn_export(handle, summary.label_count, _ptr(labels))
        _raise_for_call(exp_status, "of_export_labels")
        return NativeOfLabelsResult(err_kind, "", summary.format_kind, labels)
    finally:
        if handle.value:
            fn_free(handle)


def openfoam_parse_boundary(
    raw: bytes | bytearray | memoryview,
) -> NativeOfBoundaryResult | None:
    """Parse an OpenFOAM ``boundary`` dictionary natively."""
    fns = _resolve_symbols(
        "phx_mc_of_parse_boundary",
        "phx_mc_of_export_boundary",
        "phx_mc_of_error_message",
        "phx_mc_of_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _OfSummary()
    status = fn_parse(ptr, length, ctypes.byref(handle), ctypes.byref(summary))
    _ = pin
    try:
        _check_parse_status(status, "of_parse_boundary")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeOfBoundaryResult(err_kind, msg, summary.format_kind, ())
        patches_arr = np.empty((summary.patch_count,), dtype=OF_PATCH_DTYPE)
        kvs_arr = np.empty((summary.kv_count,), dtype=OF_KV_DTYPE)
        str_buf = ctypes.create_string_buffer(max(summary.string_bytes, 1))
        exp_status = fn_export(
            handle,
            summary.patch_count,
            _ptr(patches_arr),
            summary.kv_count,
            _ptr(kvs_arr),
            summary.string_bytes,
            ctypes.addressof(str_buf) if summary.string_bytes > 0 else 0,
        )
        _raise_for_call(exp_status, "of_export_boundary")
        pool = str_buf.raw[: summary.string_bytes]
        parsed_patches: list[NativeOfBoundaryPatch] = []
        for i in range(summary.patch_count):
            row = patches_arr[i]
            n_off = int(row["name_offset"])
            n_len = int(row["name_length"])
            t_off = int(row["type_offset"])
            t_len = int(row["type_length"])
            nb_off = int(row["neighbour_offset"])
            nb_len = int(row["neighbour_length"])
            e_off = int(row["extra_offset"])
            e_cnt = int(row["extra_count"])
            extras = tuple(
                (
                    pool[
                        int(kvs_arr[e_off + j]["key_offset"]) : int(
                            kvs_arr[e_off + j]["key_offset"]
                        )
                        + int(kvs_arr[e_off + j]["key_length"])
                    ].decode("utf-8"),
                    pool[
                        int(kvs_arr[e_off + j]["val_offset"]) : int(
                            kvs_arr[e_off + j]["val_offset"]
                        )
                        + int(kvs_arr[e_off + j]["val_length"])
                    ].decode("utf-8"),
                )
                for j in range(e_cnt)
            )
            parsed_patches.append(
                NativeOfBoundaryPatch(
                    name=pool[n_off : n_off + n_len].decode("utf-8"),
                    patch_type=pool[t_off : t_off + t_len].decode("utf-8"),
                    neighbour_patch=(
                        None
                        if nb_len < 0
                        else pool[nb_off : nb_off + nb_len].decode("utf-8")
                    ),
                    n_faces=int(row["n_faces"]),
                    start_face=int(row["start_face"]),
                    extra_entries=extras,
                )
            )
        return NativeOfBoundaryResult(
            err_kind, "", summary.format_kind, tuple(parsed_patches)
        )
    finally:
        if handle.value:
            fn_free(handle)


def openfoam_encode_ascii_points(points: np.ndarray) -> bytes | None:
    """Encode an OpenFOAM ASCII ``points`` file natively."""
    fns = _resolve_symbols(
        "phx_mc_of_encode_ascii_points",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    pts = np.ascontiguousarray(points, dtype=np.float64)
    handle = ctypes.c_void_p(0)
    status = fn_enc(pts.shape[0], _ptr(pts), ctypes.byref(handle))
    _raise_for_call(status, "of_encode_ascii_points")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def openfoam_encode_ascii_faces(
    face_offsets: np.ndarray,
    face_vertices: np.ndarray,
) -> bytes | None:
    """Encode an OpenFOAM ASCII ``faces`` file natively."""
    fns = _resolve_symbols(
        "phx_mc_of_encode_ascii_faces",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    off = np.ascontiguousarray(face_offsets, dtype=np.int64)
    verts = np.ascontiguousarray(face_vertices, dtype=np.int32)
    handle = ctypes.c_void_p(0)
    status = fn_enc(off.shape[0] - 1, _ptr(off), _ptr(verts), ctypes.byref(handle))
    _raise_for_call(status, "of_encode_ascii_faces")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def openfoam_encode_ascii_labels(labels: np.ndarray) -> bytes | None:
    """Encode an OpenFOAM ASCII ``owner``/``neighbour`` labelList natively."""
    fns = _resolve_symbols(
        "phx_mc_of_encode_ascii_labels",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    arr = np.ascontiguousarray(labels, dtype=np.int32)
    handle = ctypes.c_void_p(0)
    status = fn_enc(arr.shape[0], _ptr(arr), ctypes.byref(handle))
    _raise_for_call(status, "of_encode_ascii_labels")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


# ---------------------------------------------------------------------------
# Gmsh MSH 4.1 & MSH 2.2 codecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeGmshNodesResult:
    error_kind: MeshIoErrorKind
    error_message: str
    node_tags: np.ndarray
    coords: np.ndarray
    param_blocks: np.ndarray
    param_node_tags: np.ndarray
    param_values: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeGmshElementsResult:
    error_kind: MeshIoErrorKind
    error_message: str
    blocks: np.ndarray
    elem_tags: np.ndarray
    elem_nodes: np.ndarray


@dataclass(frozen=True, slots=True)
class NativeGmshEntitiesResult:
    error_kind: MeshIoErrorKind
    error_message: str
    entities: np.ndarray
    phys_tags: np.ndarray
    bnd_tags: np.ndarray


def _gmsh_parse_nodes(
    symbol: str,
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_vertices: int,
) -> NativeGmshNodesResult | None:
    fns = _resolve_symbols(
        symbol,
        "phx_mc_gmsh_export_nodes",
        "phx_mc_gmsh_error_message",
        "phx_mc_gmsh_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _GmshSummary()
    status = fn_parse(
        ptr,
        length,
        1 if binary else 0,
        1 if big_endian else 0,
        max_vertices,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    _ = pin
    try:
        _check_parse_status(status, symbol)
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeGmshNodesResult(
                err_kind,
                msg,
                np.empty((0,), dtype=np.int64),
                np.empty((0, 3), dtype=np.float64),
                np.empty((0,), dtype=GMSH_PARAM_BLOCK_DTYPE),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float64),
            )
        tags = np.empty((summary.node_count,), dtype=np.int64)
        coords = np.empty((summary.node_count, 3), dtype=np.float64)
        pblocks = np.empty((summary.param_block_count,), dtype=GMSH_PARAM_BLOCK_DTYPE)
        ptags = np.empty((summary.total_param_nodes,), dtype=np.int64)
        pvals = np.empty((summary.total_param_values,), dtype=np.float64)
        exp_status = fn_export(
            handle,
            summary.node_count,
            _ptr(tags),
            _ptr(coords),
            summary.param_block_count,
            _ptr(pblocks),
            summary.total_param_nodes,
            _ptr(ptags),
            summary.total_param_values,
            _ptr(pvals),
        )
        _raise_for_call(exp_status, "gmsh_export_nodes")
        return NativeGmshNodesResult(err_kind, "", tags, coords, pblocks, ptags, pvals)
    finally:
        if handle.value:
            fn_free(handle)


def gmsh_parse_nodes_msh4(
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_vertices: int,
) -> NativeGmshNodesResult | None:
    """Parse Gmsh MSH 4.1 ``$Nodes`` section natively."""
    return _gmsh_parse_nodes(
        "phx_mc_gmsh_parse_nodes_msh4",
        raw,
        binary=binary,
        big_endian=big_endian,
        max_vertices=max_vertices,
    )


def gmsh_parse_nodes_msh2(
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_vertices: int,
) -> NativeGmshNodesResult | None:
    """Parse Gmsh MSH 2.2 ``$Nodes`` section natively."""
    return _gmsh_parse_nodes(
        "phx_mc_gmsh_parse_nodes_msh2",
        raw,
        binary=binary,
        big_endian=big_endian,
        max_vertices=max_vertices,
    )


def _gmsh_parse_elements(
    symbol: str,
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_elems: int,
) -> NativeGmshElementsResult | None:
    fns = _resolve_symbols(
        symbol,
        "phx_mc_gmsh_export_elements",
        "phx_mc_gmsh_error_message",
        "phx_mc_gmsh_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _GmshSummary()
    status = fn_parse(
        ptr,
        length,
        1 if binary else 0,
        1 if big_endian else 0,
        max_elems,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    _ = pin
    try:
        _check_parse_status(status, symbol)
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeGmshElementsResult(
                err_kind,
                msg,
                np.empty((0,), dtype=GMSH_ELEM_BLOCK_DTYPE),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
            )
        blocks = np.empty((summary.elem_block_count,), dtype=GMSH_ELEM_BLOCK_DTYPE)
        etags = np.empty((summary.total_elems,), dtype=np.int64)
        enodes = np.empty((summary.total_elem_nodes,), dtype=np.int64)
        exp_status = fn_export(
            handle,
            summary.elem_block_count,
            _ptr(blocks),
            summary.total_elems,
            _ptr(etags),
            summary.total_elem_nodes,
            _ptr(enodes),
        )
        _raise_for_call(exp_status, "gmsh_export_elements")
        return NativeGmshElementsResult(err_kind, "", blocks, etags, enodes)
    finally:
        if handle.value:
            fn_free(handle)


def gmsh_parse_elements_msh4(
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_elems: int,
) -> NativeGmshElementsResult | None:
    """Parse Gmsh MSH 4.1 ``$Elements`` section natively."""
    return _gmsh_parse_elements(
        "phx_mc_gmsh_parse_elements_msh4",
        raw,
        binary=binary,
        big_endian=big_endian,
        max_elems=max_elems,
    )


def gmsh_parse_elements_msh2(
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
    max_elems: int,
) -> NativeGmshElementsResult | None:
    """Parse Gmsh MSH 2.2 ``$Elements`` section natively."""
    return _gmsh_parse_elements(
        "phx_mc_gmsh_parse_elements_msh2",
        raw,
        binary=binary,
        big_endian=big_endian,
        max_elems=max_elems,
    )


def gmsh_parse_entities_msh4(
    raw: bytes | bytearray | memoryview,
    *,
    binary: bool,
    big_endian: bool,
) -> NativeGmshEntitiesResult | None:
    """Parse Gmsh MSH 4.1 ``$Entities`` section natively."""
    fns = _resolve_symbols(
        "phx_mc_gmsh_parse_entities_msh4",
        "phx_mc_gmsh_export_entities",
        "phx_mc_gmsh_error_message",
        "phx_mc_gmsh_free",
    )
    if fns is None:
        return None
    fn_parse, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _GmshSummary()
    status = fn_parse(
        ptr,
        length,
        1 if binary else 0,
        1 if big_endian else 0,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    _ = pin
    try:
        _check_parse_status(status, "gmsh_parse_entities_msh4")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeGmshEntitiesResult(
                err_kind,
                msg,
                np.empty((0,), dtype=GMSH_ENTITY_DTYPE),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        entities = np.empty((summary.entity_count,), dtype=GMSH_ENTITY_DTYPE)
        phys = np.empty((summary.total_phys_tags,), dtype=np.int32)
        bnd = np.empty((summary.total_bnd_tags,), dtype=np.int32)
        exp_status = fn_export(
            handle,
            summary.entity_count,
            _ptr(entities),
            summary.total_phys_tags,
            _ptr(phys),
            summary.total_bnd_tags,
            _ptr(bnd),
        )
        _raise_for_call(exp_status, "gmsh_export_entities")
        return NativeGmshEntitiesResult(err_kind, "", entities, phys, bnd)
    finally:
        if handle.value:
            fn_free(handle)


# ---------------------------------------------------------------------------
# Surface format codecs (STL, Wavefront OBJ, Geomview OFF, Stanford PLY)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeSurfaceIoResult:
    error_kind: MeshIoErrorKind
    error_message: str
    points: np.ndarray
    blocks: np.ndarray
    cell_indices: np.ndarray
    groups: tuple[tuple[str, np.ndarray], ...]
    solid_name: str
    scalars: np.ndarray


def _export_surface_result(
    handle: ctypes.c_void_p,
    summary: _SurfaceIoSummary,
    fn_export: Callable[..., int],
    fn_err: Callable[[ctypes.c_void_p, int, int], int],
) -> NativeSurfaceIoResult:
    err_kind = MeshIoErrorKind(summary.error_kind)
    if err_kind is not MeshIoErrorKind.NONE:
        msg = _read_error_message(handle, summary.error_message_length, fn_err)
        return NativeSurfaceIoResult(
            err_kind,
            msg,
            np.empty((0, 3), dtype=np.float64),
            np.empty((0,), dtype=SURF_BLOCK_DTYPE),
            np.empty((0,), dtype=np.int64),
            (),
            "",
            np.empty((0, 0), dtype=np.float64),
        )
    points_f64 = (
        np.empty((summary.point_count, 3), dtype=np.float64)
        if summary.point_is_f32 == 0
        else None
    )
    points_f32 = (
        np.empty((summary.point_count, 3), dtype=np.float32)
        if summary.point_is_f32 != 0
        else None
    )
    blocks = np.empty((summary.block_count,), dtype=SURF_BLOCK_DTYPE)
    cell_indices = np.empty((summary.total_cell_indices,), dtype=np.int64)
    groups_arr = np.empty((summary.group_count,), dtype=SURF_GROUP_DTYPE)
    group_entries = np.empty((summary.total_group_entries, 2), dtype=np.int64)
    gnames_buf = ctypes.create_string_buffer(max(summary.group_name_bytes, 1))
    solid_buf = ctypes.create_string_buffer(max(summary.solid_name_length, 1))
    scalar_total = summary.scalar_column_count * summary.scalar_value_count
    scalars = np.empty((scalar_total,), dtype=np.float64)
    exp_status = fn_export(
        handle,
        summary.point_count,
        _ptr(points_f64),
        _ptr(points_f32),
        summary.block_count,
        _ptr(blocks),
        summary.total_cell_indices,
        _ptr(cell_indices),
        summary.group_count,
        _ptr(groups_arr),
        summary.total_group_entries,
        _ptr(group_entries),
        summary.group_name_bytes,
        ctypes.addressof(gnames_buf) if summary.group_name_bytes > 0 else 0,
        summary.solid_name_length,
        ctypes.addressof(solid_buf) if summary.solid_name_length > 0 else 0,
        scalar_total,
        _ptr(scalars),
    )
    _raise_for_call(exp_status, "surface_io_export")
    gname_bytes = gnames_buf.raw[: summary.group_name_bytes]
    groups_out: list[tuple[str, np.ndarray]] = []
    for i in range(summary.group_count):
        row = groups_arr[i]
        n_off = int(row["name_offset"])
        n_len = int(row["name_length"])
        e_off = int(row["entry_offset"])
        e_cnt = int(row["entry_count"])
        groups_out.append(
            (
                gname_bytes[n_off : n_off + n_len].decode("utf-8"),
                group_entries[e_off : e_off + e_cnt].copy(),
            )
        )
    solid_name = solid_buf.raw[: summary.solid_name_length].decode("utf-8")
    scalars_2d = (
        scalars.reshape((summary.scalar_column_count, summary.scalar_value_count))
        if summary.scalar_column_count > 0
        else np.empty((0, 0), dtype=np.float64)
    )
    points_out = points_f32 if points_f32 is not None else points_f64
    if points_out is None:
        points_out = np.empty((0, 3), dtype=np.float64)
    return NativeSurfaceIoResult(
        err_kind,
        "",
        points_out,
        blocks,
        cell_indices,
        tuple(groups_out),
        solid_name,
        scalars_2d,
    )


def _decode_surface_bytes(
    symbol: str,
    raw: bytes | bytearray | memoryview,
) -> NativeSurfaceIoResult | None:
    fns = _resolve_symbols(
        symbol,
        "phx_mc_surface_io_export",
        "phx_mc_surface_io_error_message",
        "phx_mc_surface_io_free",
    )
    if fns is None:
        return None
    fn_dec, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _SurfaceIoSummary()
    status = fn_dec(ptr, length, ctypes.byref(handle), ctypes.byref(summary))
    _ = pin
    try:
        _check_parse_status(status, symbol)
        return _export_surface_result(handle, summary, fn_export, fn_err)
    finally:
        if handle.value:
            fn_free(handle)


def stl_decode_ascii(raw: bytes | bytearray | memoryview) -> NativeSurfaceIoResult | None:
    """Decode ASCII STL bytes natively with vertex deduplication."""
    return _decode_surface_bytes("phx_mc_stl_decode_ascii", raw)


def stl_deduplicate_f32(raw_vertices_f32: np.ndarray) -> NativeSurfaceIoResult | None:
    """Deduplicate raw binary STL float32 triangle vertices natively."""
    fns = _resolve_symbols(
        "phx_mc_stl_deduplicate_f32",
        "phx_mc_surface_io_export",
        "phx_mc_surface_io_error_message",
        "phx_mc_surface_io_free",
    )
    if fns is None:
        return None
    fn_dedup, fn_export, fn_err, fn_free = fns
    raw = np.ascontiguousarray(raw_vertices_f32, dtype=np.float32)
    tri_count = raw.shape[0]
    handle = ctypes.c_void_p(0)
    summary = _SurfaceIoSummary()
    status = fn_dedup(tri_count, _ptr(raw), ctypes.byref(handle), ctypes.byref(summary))
    try:
        _check_parse_status(status, "stl_deduplicate_f32")
        return _export_surface_result(handle, summary, fn_export, fn_err)
    finally:
        if handle.value:
            fn_free(handle)


def stl_encode_ascii(points: np.ndarray, triangles: np.ndarray) -> bytes | None:
    """Encode triangles as ASCII STL bytes natively."""
    fns = _resolve_symbols(
        "phx_mc_stl_encode_ascii",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    pts = np.ascontiguousarray(points, dtype=np.float64)
    tris = np.ascontiguousarray(triangles, dtype=np.int64)
    handle = ctypes.c_void_p(0)
    status = fn_enc(
        pts.shape[0], _ptr(pts), tris.shape[0], _ptr(tris), ctypes.byref(handle)
    )
    _raise_for_call(status, "stl_encode_ascii")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def obj_decode(raw: bytes | bytearray | memoryview) -> NativeSurfaceIoResult | None:
    """Decode Wavefront OBJ bytes natively."""
    return _decode_surface_bytes("phx_mc_obj_decode", raw)


def obj_encode(
    points: np.ndarray,
    cell_prefixes: np.ndarray,
    cell_offsets: np.ndarray,
    cell_vertices: np.ndarray,
    group_line_cell_idx: np.ndarray,
    group_lines: Sequence[bytes],
) -> bytes | None:
    """Encode Wavefront OBJ bytes natively."""
    fns = _resolve_symbols(
        "phx_mc_obj_encode",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    pts = np.ascontiguousarray(points, dtype=np.float64)
    prefixes = np.ascontiguousarray(cell_prefixes, dtype=np.int32)
    offsets = np.ascontiguousarray(cell_offsets, dtype=np.int64)
    verts = np.ascontiguousarray(cell_vertices, dtype=np.int64)
    gidx = np.ascontiguousarray(group_line_cell_idx, dtype=np.int64)
    goff_list = [0]
    for item in group_lines:
        goff_list.append(goff_list[-1] + len(item))
    goff = np.asarray(goff_list, dtype=np.int64)
    gbytes = b"".join(group_lines)
    gpin, gptr, _ = _bytes_view(gbytes)
    handle = ctypes.c_void_p(0)
    status = fn_enc(
        pts.shape[0],
        _ptr(pts),
        prefixes.shape[0],
        _ptr(prefixes),
        _ptr(offsets),
        _ptr(verts),
        gidx.shape[0],
        _ptr(gidx),
        _ptr(goff),
        gptr,
        ctypes.byref(handle),
    )
    _ = gpin
    _raise_for_call(status, "obj_encode")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def off_decode(raw: bytes | bytearray | memoryview) -> NativeSurfaceIoResult | None:
    """Decode Geomview OFF bytes natively."""
    return _decode_surface_bytes("phx_mc_off_decode", raw)


def off_encode(
    points: np.ndarray,
    face_offsets: np.ndarray,
    face_vertices: np.ndarray,
) -> bytes | None:
    """Encode Geomview OFF bytes natively."""
    fns = _resolve_symbols(
        "phx_mc_off_encode",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    pts = np.ascontiguousarray(points, dtype=np.float64)
    off = np.ascontiguousarray(face_offsets, dtype=np.int64)
    verts = np.ascontiguousarray(face_vertices, dtype=np.int64)
    handle = ctypes.c_void_p(0)
    status = fn_enc(
        pts.shape[0],
        _ptr(pts),
        off.shape[0] - 1,
        _ptr(off),
        _ptr(verts),
        ctypes.byref(handle),
    )
    _raise_for_call(status, "off_encode")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def ply_decode_faces(
    raw: bytes | bytearray | memoryview,
    start_offset: int,
    *,
    binary: bool,
    big_endian: bool,
    face_count: int,
    prop_kinds: Sequence[int],
    prop_type1: Sequence[int],
    prop_type2: Sequence[int],
    target_list_prop: int,
) -> tuple[NativeSurfaceIoResult, int] | None:
    """Decode PLY binary or ASCII face element streams natively."""
    fns = _resolve_symbols(
        "phx_mc_ply_decode_faces",
        "phx_mc_surface_io_export",
        "phx_mc_surface_io_error_message",
        "phx_mc_surface_io_free",
    )
    if fns is None:
        return None
    fn_dec, fn_export, fn_err, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    pk = np.ascontiguousarray(prop_kinds, dtype=np.int32)
    pt1 = np.ascontiguousarray(prop_type1, dtype=np.int32)
    pt2 = np.ascontiguousarray(prop_type2, dtype=np.int32)
    handle = ctypes.c_void_p(0)
    summary = _SurfaceIoSummary()
    next_offset = _I64(start_offset)
    status = fn_dec(
        ptr,
        length,
        start_offset,
        1 if binary else 0,
        1 if big_endian else 0,
        face_count,
        pk.shape[0],
        _ptr(pk),
        _ptr(pt1),
        _ptr(pt2),
        target_list_prop,
        ctypes.byref(handle),
        ctypes.byref(summary),
        ctypes.byref(next_offset),
    )
    _ = pin
    try:
        _check_parse_status(status, "ply_decode_faces")
        result = _export_surface_result(handle, summary, fn_export, fn_err)
        return result, int(next_offset.value)
    finally:
        if handle.value:
            fn_free(handle)


def ply_decode_ascii_vertices(
    raw: bytes | bytearray | memoryview,
    start_offset: int,
    vertex_count: int,
    col_count: int,
) -> tuple[np.ndarray, int] | None:
    """Decode PLY ASCII vertex table into float64 (vertex_count, col_count) array."""
    fns = _resolve_symbols("phx_mc_ply_decode_ascii_vertices")
    if fns is None:
        return None
    (fn_dec,) = fns
    pin, ptr, length = _bytes_view(raw)
    out = np.empty((vertex_count, col_count), dtype=np.float64)
    next_offset = _I64(start_offset)
    status = fn_dec(
        ptr,
        length,
        start_offset,
        vertex_count,
        col_count,
        _ptr(out),
        ctypes.byref(next_offset),
    )
    _ = pin
    _raise_for_call(status, "ply_decode_ascii_vertices")
    return out, int(next_offset.value)


# ---------------------------------------------------------------------------
# VTK Legacy 4.2 & Polyhedron Face Stream codecs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeVtkPolyResult:
    error_kind: MeshIoErrorKind
    error_message: str
    cell_face_offsets: np.ndarray
    cell_unique_offsets: np.ndarray
    face_vertex_offsets: np.ndarray
    face_vertices: np.ndarray
    unique_vertices: np.ndarray


def vtk_split_legacy_cells(
    n_entries: int,
    raw_cells: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Split VTK legacy CELLS array into (connectivity, end_offsets) natively."""
    fns = _resolve_symbols("phx_mc_vtk_split_legacy_cells")
    if fns is None:
        return None
    (fn_split,) = fns
    raw = np.ascontiguousarray(raw_cells, dtype=np.int64)
    conn_cap = max(raw.shape[0] - n_entries, 0)
    out_conn = np.empty((conn_cap,), dtype=np.int64)
    out_offsets = np.empty((n_entries,), dtype=np.int64)
    conn_count = _I64(0)
    status = fn_split(
        n_entries,
        raw.shape[0],
        _ptr(raw),
        conn_cap,
        _ptr(out_conn),
        _ptr(out_offsets),
        ctypes.byref(conn_count),
    )
    _raise_for_call(status, "vtk_split_legacy_cells")
    return out_conn[: int(conn_count.value)], out_offsets


def vtk_parse_ascii_array(
    raw: bytes | bytearray | memoryview,
    start_offset: int,
    count: int,
    dtype_code: MeshIoDType,
    np_dtype: np.dtype[Any],
) -> tuple[np.ndarray, int] | None:
    """Parse ``count`` whitespace-delimited numeric tokens natively."""
    fns = _resolve_symbols("phx_mc_vtk_parse_ascii_array")
    if fns is None:
        return None
    (fn_parse,) = fns
    pin, ptr, length = _bytes_view(raw)
    out = np.empty((count,), dtype=np_dtype)
    next_offset = _I64(start_offset)
    status = fn_parse(
        ptr,
        length,
        start_offset,
        count,
        int(dtype_code),
        _ptr(out),
        ctypes.byref(next_offset),
    )
    _ = pin
    _raise_for_call(status, "vtk_parse_ascii_array")
    return out, int(next_offset.value)


def vtk_format_ascii_array(
    values: np.ndarray,
    dtype_code: MeshIoDType,
) -> bytes | None:
    """Format a flat numeric array as space-separated ASCII tokens natively."""
    fns = _resolve_symbols(
        "phx_mc_vtk_format_ascii_array",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_fmt, fn_sz, fn_cp, fn_free = fns
    arr = np.ascontiguousarray(values).reshape((-1,))
    handle = ctypes.c_void_p(0)
    status = fn_fmt(arr.shape[0], int(dtype_code), _ptr(arr), ctypes.byref(handle))
    _raise_for_call(status, "vtk_format_ascii_array")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def vtk_decode_polyhedron_streams(
    stream_offsets: np.ndarray,
    stream_data: np.ndarray,
    *,
    point_offset: int = 0,
    point_remap: np.ndarray | None = None,
    strict_min_faces: bool = True,
) -> NativeVtkPolyResult | None:
    """Decode VTK/VTKHDF polyhedron face streams into CSR loops and unique vertices."""
    fns = _resolve_symbols(
        "phx_mc_vtk_decode_polyhedron_streams",
        "phx_mc_vtk_poly_export",
        "phx_mc_vtk_poly_error_message",
        "phx_mc_vtk_poly_free",
    )
    if fns is None:
        return None
    fn_dec, fn_export, fn_err, fn_free = fns
    soff = np.ascontiguousarray(stream_offsets, dtype=np.int64)
    sdata = np.ascontiguousarray(stream_data, dtype=np.int64)
    remap = (
        np.ascontiguousarray(point_remap, dtype=np.int64)
        if point_remap is not None
        else None
    )
    cell_count = soff.shape[0] - 1
    handle = ctypes.c_void_p(0)
    summary = _VtkPolySummary()
    status = fn_dec(
        cell_count,
        _ptr(soff),
        _ptr(sdata),
        point_offset,
        remap.shape[0] if remap is not None else 0,
        _ptr(remap),
        1 if strict_min_faces else 0,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    try:
        _check_parse_status(status, "vtk_decode_polyhedron_streams")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeVtkPolyResult(
                err_kind,
                msg,
                np.zeros((1,), dtype=np.int64),
                np.zeros((1,), dtype=np.int64),
                np.zeros((1,), dtype=np.int64),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int64),
            )
        cfo = np.empty((summary.cell_count + 1,), dtype=np.int64)
        cuo = np.empty((summary.cell_count + 1,), dtype=np.int64)
        fvo = np.empty((summary.total_faces + 1,), dtype=np.int64)
        fv = np.empty((summary.total_face_vertices,), dtype=np.int32)
        uv = np.empty((summary.total_unique_vertices,), dtype=np.int64)
        exp_status = fn_export(
            handle,
            summary.cell_count,
            _ptr(cfo),
            _ptr(cuo),
            summary.total_faces,
            _ptr(fvo),
            summary.total_face_vertices,
            _ptr(fv),
            summary.total_unique_vertices,
            _ptr(uv),
        )
        _raise_for_call(exp_status, "vtk_poly_export")
        return NativeVtkPolyResult(err_kind, "", cfo, cuo, fvo, fv, uv)
    finally:
        if handle.value:
            fn_free(handle)


def vtk_encode_polyhedron_streams(
    cell_face_offsets: np.ndarray,
    face_vertex_offsets: np.ndarray,
    face_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Encode CSR polyhedron faces into VTK/VTKHDF face stream buffers."""
    fns = _resolve_symbols("phx_mc_vtk_encode_polyhedron_streams")
    if fns is None:
        return None
    (fn_enc,) = fns
    cfo = np.ascontiguousarray(cell_face_offsets, dtype=np.int64)
    fvo = np.ascontiguousarray(face_vertex_offsets, dtype=np.int64)
    fv = np.ascontiguousarray(face_vertices, dtype=np.int64)
    cell_count = cfo.shape[0] - 1
    total_len = _I64(0)
    status = fn_enc(
        cell_count,
        _ptr(cfo),
        _ptr(fvo),
        _ptr(fv),
        0,
        0,
        0,
        ctypes.byref(total_len),
    )
    _raise_for_call(status, "vtk_encode_polyhedron_streams_size")
    out_off = np.empty((cell_count + 1,), dtype=np.int64)
    out_data = np.empty((int(total_len.value),), dtype=np.int64)
    status2 = fn_enc(
        cell_count,
        _ptr(cfo),
        _ptr(fvo),
        _ptr(fv),
        out_data.shape[0],
        _ptr(out_off),
        _ptr(out_data),
        ctypes.byref(total_len),
    )
    _raise_for_call(status2, "vtk_encode_polyhedron_streams")
    return out_off, out_data


# ---------------------------------------------------------------------------
# Layer 1: OCCT .brep Text V1 / V2 / V3 Codec
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeBrepTextParsed:
    version: int
    error_kind: MeshIoErrorKind
    error_entity: str
    error_message: str
    derived_polygon3d: int
    derived_polygon_on_tri: int
    derived_triangulations: int
    locations: np.ndarray
    location_factors: np.ndarray
    curves2d: np.ndarray
    curves3d: np.ndarray
    swept_curves: np.ndarray
    curve_wrappers: np.ndarray
    surfaces: np.ndarray
    surface_wrappers: np.ndarray
    real_arena: np.ndarray
    int_arena: np.ndarray
    tshapes: np.ndarray
    reps: np.ndarray
    children: np.ndarray
    root_orientation: int
    root_number: int
    root_location: int
    reachable: np.ndarray
    free_shape: np.ndarray


def brep_text_parse(raw: bytes | bytearray | memoryview) -> NativeBrepTextParsed | None:
    """Parse an OCCT ``.brep`` text payload natively (Layer 1 ``phx_cadcore``)."""
    fns = _resolve_symbols(
        "phx_mc_brep_text_parse",
        "phx_mc_brep_text_error_detail",
        "phx_mc_brep_text_export",
        "phx_mc_brep_text_analyze_topology",
        "phx_mc_brep_text_free",
    )
    if fns is None:
        return None
    fn_parse, fn_err, fn_export, fn_topo, fn_free = fns
    pin, ptr, length = _bytes_view(raw)
    handle = ctypes.c_void_p(0)
    summary = _BrepTextSummary()
    status = fn_parse(ptr, length, ctypes.byref(handle), ctypes.byref(summary))
    _ = pin
    try:
        _check_parse_status(status, "brep_text_parse")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            ent_buf = ctypes.create_string_buffer(max(summary.error_entity_length + 1, 1))
            msg_buf = ctypes.create_string_buffer(
                max(summary.error_message_length + 1, 1)
            )
            fn_err(
                handle,
                summary.error_entity_length + 1,
                ctypes.addressof(ent_buf),
                summary.error_message_length + 1,
                ctypes.addressof(msg_buf),
            )
            entity = ent_buf.raw[: summary.error_entity_length].decode(
                "utf-8", errors="replace"
            )
            message = msg_buf.raw[: summary.error_message_length].decode(
                "utf-8", errors="replace"
            )
            return NativeBrepTextParsed(
                version=summary.version,
                error_kind=err_kind,
                error_entity=entity,
                error_message=message,
                derived_polygon3d=0,
                derived_polygon_on_tri=0,
                derived_triangulations=0,
                locations=np.empty((0,), dtype=BREP_LOCATION_DTYPE),
                location_factors=np.empty((0,), dtype=BREP_LOC_FACTOR_DTYPE),
                curves2d=np.empty((0,), dtype=BREP_CURVE_DTYPE),
                curves3d=np.empty((0,), dtype=BREP_CURVE_DTYPE),
                swept_curves=np.empty((0,), dtype=BREP_CURVE_DTYPE),
                curve_wrappers=np.empty((0,), dtype=BREP_CURVE_WRAPPER_DTYPE),
                surfaces=np.empty((0,), dtype=BREP_SURFACE_DTYPE),
                surface_wrappers=np.empty((0,), dtype=BREP_SURFACE_WRAPPER_DTYPE),
                real_arena=np.empty((0,), dtype=np.float64),
                int_arena=np.empty((0,), dtype=np.int32),
                tshapes=np.empty((0,), dtype=BREP_TSHAPE_DTYPE),
                reps=np.empty((0,), dtype=BREP_REP_DTYPE),
                children=np.empty((0,), dtype=BREP_REF_DTYPE),
                root_orientation=0,
                root_number=0,
                root_location=0,
                reachable=np.empty((0,), dtype=np.uint8),
                free_shape=np.empty((0,), dtype=np.uint8),
            )

        locations = np.empty((summary.location_count,), dtype=BREP_LOCATION_DTYPE)
        loc_factors = np.empty(
            (summary.location_factor_count,), dtype=BREP_LOC_FACTOR_DTYPE
        )
        curves2d = np.empty((summary.curve2d_count,), dtype=BREP_CURVE_DTYPE)
        curves3d = np.empty((summary.curve3d_count,), dtype=BREP_CURVE_DTYPE)
        swept = np.empty((summary.swept_curve_count,), dtype=BREP_CURVE_DTYPE)
        cwrap = np.empty((summary.curve_wrapper_count,), dtype=BREP_CURVE_WRAPPER_DTYPE)
        surfaces = np.empty((summary.surface_count,), dtype=BREP_SURFACE_DTYPE)
        swrap = np.empty(
            (summary.surface_wrapper_count,), dtype=BREP_SURFACE_WRAPPER_DTYPE
        )
        reals = np.empty((summary.real_arena_count,), dtype=np.float64)
        ints = np.empty((summary.int_arena_count,), dtype=np.int32)
        tshapes = np.empty((summary.tshape_count,), dtype=BREP_TSHAPE_DTYPE)
        reps = np.empty((summary.rep_count,), dtype=BREP_REP_DTYPE)
        children = np.empty((summary.child_count,), dtype=BREP_REF_DTYPE)

        arrays = _BrepTextExportArrays(
            location_capacity=summary.location_count,
            locations=_ptr(locations),
            location_factor_capacity=summary.location_factor_count,
            location_factors=_ptr(loc_factors),
            curve2d_capacity=summary.curve2d_count,
            curves2d=_ptr(curves2d),
            curve3d_capacity=summary.curve3d_count,
            curves3d=_ptr(curves3d),
            swept_curve_capacity=summary.swept_curve_count,
            swept_curves=_ptr(swept),
            curve_wrapper_capacity=summary.curve_wrapper_count,
            curve_wrappers=_ptr(cwrap),
            surface_capacity=summary.surface_count,
            surfaces=_ptr(surfaces),
            surface_wrapper_capacity=summary.surface_wrapper_count,
            surface_wrappers=_ptr(swrap),
            real_arena_capacity=summary.real_arena_count,
            real_arena=_ptr(reals),
            int_arena_capacity=summary.int_arena_count,
            int_arena=_ptr(ints),
            tshape_capacity=summary.tshape_count,
            tshapes=_ptr(tshapes),
            rep_capacity=summary.rep_count,
            reps=_ptr(reps),
            child_capacity=summary.child_count,
            children=_ptr(children),
        )
        exp_status = fn_export(handle, ctypes.byref(arrays))
        _raise_for_call(exp_status, "brep_text_export")

        reachable = np.empty((summary.tshape_count,), dtype=np.uint8)
        free_shape = np.empty((summary.tshape_count,), dtype=np.uint8)
        topo_status = fn_topo(
            handle, summary.tshape_count, _ptr(reachable), _ptr(free_shape)
        )
        _raise_for_call(topo_status, "brep_text_analyze_topology")

        return NativeBrepTextParsed(
            version=summary.version,
            error_kind=err_kind,
            error_entity="",
            error_message="",
            derived_polygon3d=summary.derived_polygon3d,
            derived_polygon_on_tri=summary.derived_polygon_on_tri,
            derived_triangulations=summary.derived_triangulations,
            locations=locations,
            location_factors=loc_factors,
            curves2d=curves2d,
            curves3d=curves3d,
            swept_curves=swept,
            curve_wrappers=cwrap,
            surfaces=surfaces,
            surface_wrappers=swrap,
            real_arena=reals,
            int_arena=ints,
            tshapes=tshapes,
            reps=reps,
            children=children,
            root_orientation=summary.root_orientation,
            root_number=summary.root_number,
            root_location=summary.root_location,
            reachable=reachable,
            free_shape=free_shape,
        )
    finally:
        if handle.value:
            fn_free(handle)


def _pack_byte_bank(items: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray, int]:
    offsets = np.empty((len(items) + 1,), dtype=np.int64)
    offsets[0] = 0
    pos = 0
    for i, item in enumerate(items):
        pos += len(item)
        offsets[i + 1] = pos
    joined = b"".join(items)
    pin, ptr, _ = _bytes_view(joined)
    return offsets, pin, ptr


def brep_text_serialize(
    *,
    version: int,
    root_orientation: int,
    root_record_index: int,
    root_location: int,
    locations: Sequence[bytes],
    curves2d: Sequence[bytes],
    curves3d: Sequence[bytes],
    surfaces: Sequence[bytes],
    record_kinds: np.ndarray,
    record_geoms: Sequence[bytes],
    record_flags_7: bytes,
    record_child_offsets: np.ndarray,
    child_orientations: np.ndarray,
    child_record_indices: np.ndarray,
    child_locations: np.ndarray,
) -> bytes | None:
    """Serialize an OCCT ``.brep`` text document deterministically via Layer 1."""
    fns = _resolve_symbols(
        "phx_mc_brep_text_serialize",
        "phx_mc_brep_text_bytes_size",
        "phx_mc_brep_text_bytes_copy",
        "phx_mc_brep_text_bytes_free",
    )
    if fns is None:
        return None
    fn_ser, fn_sz, fn_cp, fn_free = fns
    loc_off, loc_pin, loc_ptr = _pack_byte_bank(locations)
    c2_off, c2_pin, c2_ptr = _pack_byte_bank(curves2d)
    c3_off, c3_pin, c3_ptr = _pack_byte_bank(curves3d)
    sf_off, sf_pin, sf_ptr = _pack_byte_bank(surfaces)
    rg_off, rg_pin, rg_ptr = _pack_byte_bank(record_geoms)
    fl_pin, fl_ptr, _ = _bytes_view(record_flags_7)

    kinds = np.ascontiguousarray(record_kinds, dtype=np.int32)
    rco = np.ascontiguousarray(record_child_offsets, dtype=np.int64)
    cori = np.ascontiguousarray(child_orientations, dtype=np.int32)
    crec = np.ascontiguousarray(child_record_indices, dtype=np.int64)
    cloc = np.ascontiguousarray(child_locations, dtype=np.int64)

    req = _BrepTextSerializeRequest(
        version=version,
        root_orientation=root_orientation,
        root_record_index=root_record_index,
        root_location=root_location,
        location_count=len(locations),
        location_offsets=_ptr(loc_off),
        location_bytes=loc_ptr,
        curve2d_count=len(curves2d),
        curve2d_offsets=_ptr(c2_off),
        curve2d_bytes=c2_ptr,
        curve3d_count=len(curves3d),
        curve3d_offsets=_ptr(c3_off),
        curve3d_bytes=c3_ptr,
        surface_count=len(surfaces),
        surface_offsets=_ptr(sf_off),
        surface_bytes=sf_ptr,
        record_count=kinds.shape[0],
        record_kinds=_ptr(kinds),
        record_geom_offsets=_ptr(rg_off),
        record_geom_bytes=rg_ptr,
        record_flags_7=fl_ptr,
        record_child_offsets=_ptr(rco),
        child_orientations=_ptr(cori),
        child_record_indices=_ptr(crec),
        child_locations=_ptr(cloc),
    )
    handle = ctypes.c_void_p(0)
    status = fn_ser(ctypes.byref(req), ctypes.byref(handle))
    _ = (loc_pin, c2_pin, c3_pin, sf_pin, rg_pin, fl_pin)
    _raise_for_call(status, "brep_text_serialize")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


# ---------------------------------------------------------------------------
# NanoVDB 5-4-3 binary tree codec
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeNanoVdbHeader:
    magic: int
    version_major: int
    version_minor: int
    version_patch: int
    grid_count: int
    codec: int
    grid_type: int
    grid_class: int
    checksum_valid: bool
    grid_size: int
    file_size: int
    voxel_count: int
    leaf_count: int
    lower_count: int
    upper_count: int
    root_tile_count: int
    voxel_size: tuple[float, float, float]
    origin: tuple[float, float, float]
    index_bbox_min: tuple[int, int, int]
    index_bbox_max: tuple[int, int, int]
    world_bbox_min: tuple[float, float, float]
    world_bbox_max: tuple[float, float, float]
    checksum: int
    grid_buffer_offset: int
    name: str


def nanovdb_encode(
    *,
    name: str,
    grid_type: NanoVdbGridType,
    grid_class: int,
    checksum_mode: NanoVdbChecksumMode,
    voxel_size: tuple[float, float, float],
    origin: tuple[float, float, float],
    background: tuple[float, float, float],
    coords_i32: np.ndarray,
    values_raw: np.ndarray,
    max_bytes: int,
) -> bytes | None:
    """Encode a 5-4-3 NanoVDB binary grid file natively."""
    fns = _resolve_symbols(
        "phx_mc_nanovdb_encode",
        "phx_mc_io_bytes_size",
        "phx_mc_io_bytes_copy",
        "phx_mc_io_bytes_free",
    )
    if fns is None:
        return None
    fn_enc, fn_sz, fn_cp, fn_free = fns
    gtype = NanoVdbGridType(grid_type)
    crc_mode = NanoVdbChecksumMode(checksum_mode)
    name_bytes = name.encode("utf-8")
    name_pin, name_ptr, name_len = _bytes_view(name_bytes)
    vs = np.ascontiguousarray(voxel_size, dtype=np.float64)
    orig = np.ascontiguousarray(origin, dtype=np.float64)
    bg = np.ascontiguousarray(background, dtype=np.float64)
    if vs.shape != (3,) or orig.shape != (3,) or bg.shape != (3,):
        raise ValueError("voxel_size, origin, and background must each have shape (3,).")
    coords = np.ascontiguousarray(coords_i32, dtype=np.int32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"coords_i32 must have shape (N, 3); got {coords.shape}.")
    vals = np.ascontiguousarray(values_raw)
    match gtype:
        case NanoVdbGridType.FLOAT32:
            expected_dtype = np.dtype(np.float32)
            expected_shape: tuple[int, ...] = (coords.shape[0],)
        case NanoVdbGridType.FLOAT64:
            expected_dtype = np.dtype(np.float64)
            expected_shape = (coords.shape[0],)
        case NanoVdbGridType.VEC3F:
            expected_dtype = np.dtype(np.float32)
            expected_shape = (coords.shape[0], 3)
        case unreachable:
            assert_never(unreachable)
    if vals.dtype != expected_dtype:
        raise ValueError(
            f"values_raw dtype must be {expected_dtype} for {gtype.name}; got {vals.dtype}."
        )
    if vals.shape != expected_shape:
        raise ValueError(
            f"values_raw shape must be {expected_shape} for {gtype.name}; got {vals.shape}."
        )
    err_buf = ctypes.create_string_buffer(512)
    handle = ctypes.c_void_p(0)
    status = fn_enc(
        name_ptr,
        name_len,
        int(gtype),
        grid_class,
        int(crc_mode),
        _ptr(vs),
        _ptr(orig),
        _ptr(bg),
        coords.shape[0],
        _ptr(coords),
        _ptr(vals),
        max_bytes,
        ctypes.byref(handle),
        512,
        ctypes.addressof(err_buf),
    )
    _ = name_pin
    if status != 0:
        err_msg = err_buf.value.decode("utf-8", errors="replace")
        if err_msg:
            raise ValueError(err_msg)
        _raise_for_call(status, "nanovdb_encode")
    return _take_io_bytes(handle, fn_sz, fn_cp, fn_free)


def nanovdb_decode_header(
    raw: bytes | bytearray | memoryview,
) -> NativeNanoVdbHeader | None:
    """Decode and verify a NanoVDB file/grid header and IEEE CRC32 natively."""
    fns = _resolve_symbols("phx_mc_nanovdb_decode_header")
    if fns is None:
        return None
    (fn_dec,) = fns
    pin, ptr, length = _bytes_view(raw)
    info = _NanoVdbHeaderInfo()
    name_buf = ctypes.create_string_buffer(256)
    err_buf = ctypes.create_string_buffer(512)
    status = fn_dec(
        ptr,
        length,
        ctypes.byref(info),
        256,
        ctypes.addressof(name_buf),
        512,
        ctypes.addressof(err_buf),
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED and info.name_length > 256:
        required = info.name_length
        name_buf = ctypes.create_string_buffer(required)
        status = fn_dec(
            ptr,
            length,
            ctypes.byref(info),
            required,
            ctypes.addressof(name_buf),
            512,
            ctypes.addressof(err_buf),
        )
    _ = pin
    if status != 0:
        err_msg = err_buf.value.decode("utf-8", errors="replace")
        if err_msg:
            raise ValueError(err_msg)
        _raise_for_call(status, "nanovdb_decode_header")
    decoded_name = name_buf.raw[: info.name_length].decode("utf-8", errors="replace")
    return NativeNanoVdbHeader(
        magic=int(info.magic),
        version_major=int(info.version_major),
        version_minor=int(info.version_minor),
        version_patch=int(info.version_patch),
        grid_count=int(info.grid_count),
        codec=int(info.codec),
        grid_type=int(info.grid_type),
        grid_class=int(info.grid_class),
        checksum_valid=bool(info.checksum_valid),
        grid_size=int(info.grid_size),
        file_size=int(info.file_size),
        voxel_count=int(info.voxel_count),
        leaf_count=int(info.leaf_count),
        lower_count=int(info.lower_count),
        upper_count=int(info.upper_count),
        root_tile_count=int(info.root_tile_count),
        voxel_size=(
            float(info.voxel_size[0]),
            float(info.voxel_size[1]),
            float(info.voxel_size[2]),
        ),
        origin=(float(info.origin[0]), float(info.origin[1]), float(info.origin[2])),
        index_bbox_min=(
            int(info.index_bbox_min[0]),
            int(info.index_bbox_min[1]),
            int(info.index_bbox_min[2]),
        ),
        index_bbox_max=(
            int(info.index_bbox_max[0]),
            int(info.index_bbox_max[1]),
            int(info.index_bbox_max[2]),
        ),
        world_bbox_min=(
            float(info.world_bbox_min[0]),
            float(info.world_bbox_min[1]),
            float(info.world_bbox_min[2]),
        ),
        world_bbox_max=(
            float(info.world_bbox_max[0]),
            float(info.world_bbox_max[1]),
            float(info.world_bbox_max[2]),
        ),
        checksum=int(info.checksum),
        grid_buffer_offset=int(info.grid_buffer_offset),
        name=decoded_name,
    )


def nanovdb_sample_voxels(
    raw: bytes | bytearray | memoryview,
    ijk_i32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Sample voxel activity and values from a NanoVDB binary buffer natively."""
    fns = _resolve_symbols("phx_mc_nanovdb_sample_voxels")
    if fns is None:
        return None
    (fn_sample,) = fns
    pin, ptr, length = _bytes_view(raw)
    queries = np.ascontiguousarray(ijk_i32, dtype=np.int32).reshape((-1, 3))
    q_count = queries.shape[0]
    out_active = np.empty((q_count,), dtype=np.uint8)
    out_values = np.empty((q_count, 3), dtype=np.float64)
    err_buf = ctypes.create_string_buffer(512)
    status = fn_sample(
        ptr,
        length,
        q_count,
        _ptr(queries),
        _ptr(out_active),
        _ptr(out_values),
        512,
        ctypes.addressof(err_buf),
    )
    _ = pin
    if status != 0:
        err_msg = err_buf.value.decode("utf-8", errors="replace")
        if err_msg:
            raise ValueError(err_msg)
        _raise_for_call(status, "nanovdb_sample_voxels")
    return out_active, out_values


# ---------------------------------------------------------------------------
# Urban GIS ear-clipping & spatial-hash LoD2 vertex welding
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NativeUrbanLod2Result:
    error_kind: MeshIoErrorKind
    error_message: str
    vertices: np.ndarray
    triangles: np.ndarray
    tri_surface_ids: np.ndarray


def urban_prune_polygon_corners(
    poly_xy: np.ndarray,
    duplicate_tol_m: float,
    collinear_tol_deg: float,
) -> np.ndarray | None:
    """Prune duplicate and collinear corners from a 2D polygon ring natively."""
    fns = _resolve_symbols("phx_mc_urban_prune_polygon_corners")
    if fns is None:
        return None
    (fn_prune,) = fns
    pts = np.ascontiguousarray(poly_xy, dtype=np.float64)
    n = pts.shape[0]
    out_xy = np.empty((n, 2), dtype=np.float64)
    out_cnt = _I64(0)
    status = fn_prune(
        n,
        _ptr(pts),
        duplicate_tol_m,
        collinear_tol_deg,
        n,
        _ptr(out_xy),
        ctypes.byref(out_cnt),
    )
    _raise_for_call(status, "urban_prune_polygon_corners")
    return out_xy[: int(out_cnt.value)]


def urban_ear_clip_2d(poly_xy: np.ndarray) -> np.ndarray | None:
    """Triangulate a simple 2D polygon via deterministic CCW ear-clipping natively."""
    fns = _resolve_symbols("phx_mc_urban_ear_clip_2d")
    if fns is None:
        return None
    (fn_clip,) = fns
    pts = np.ascontiguousarray(poly_xy, dtype=np.float64)
    n = pts.shape[0]
    tri_cap = max(n - 2, 0)
    out_tris = np.empty((tri_cap, 3), dtype=np.int32)
    out_cnt = _I64(0)
    status = fn_clip(n, _ptr(pts), tri_cap, _ptr(out_tris), ctypes.byref(out_cnt))
    _raise_for_call(status, "urban_ear_clip_2d")
    return out_tris[: int(out_cnt.value)]


def urban_triangulate_lod2(
    ring_offsets: np.ndarray,
    ring_xyz: np.ndarray,
    weld_tol: float,
) -> NativeUrbanLod2Result | None:
    """Triangulate LoD2 3D planar rings and spatially weld vertices natively."""
    fns = _resolve_symbols(
        "phx_mc_urban_triangulate_lod2",
        "phx_mc_urban_lod2_export",
        "phx_mc_urban_lod2_error_message",
        "phx_mc_urban_lod2_free",
    )
    if fns is None:
        return None
    fn_tri, fn_export, fn_err, fn_free = fns
    roff = np.ascontiguousarray(ring_offsets, dtype=np.int64)
    rxyz = np.ascontiguousarray(ring_xyz, dtype=np.float64)
    ring_count = roff.shape[0] - 1
    handle = ctypes.c_void_p(0)
    summary = _UrbanLod2Summary()
    status = fn_tri(
        ring_count,
        _ptr(roff),
        _ptr(rxyz),
        weld_tol,
        ctypes.byref(handle),
        ctypes.byref(summary),
    )
    try:
        _check_parse_status(status, "urban_triangulate_lod2")
        err_kind = MeshIoErrorKind(summary.error_kind)
        if err_kind is not MeshIoErrorKind.NONE:
            msg = _read_error_message(handle, summary.error_message_length, fn_err)
            return NativeUrbanLod2Result(
                err_kind,
                msg,
                np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        verts = np.empty((summary.vertex_count, 3), dtype=np.float64)
        tris = np.empty((summary.triangle_count, 3), dtype=np.int32)
        sids = np.empty((summary.triangle_count,), dtype=np.int32)
        exp_status = fn_export(
            handle,
            summary.vertex_count,
            _ptr(verts),
            summary.triangle_count,
            _ptr(tris),
            _ptr(sids),
        )
        _raise_for_call(exp_status, "urban_lod2_export")
        return NativeUrbanLod2Result(err_kind, "", verts, tris, sids)
    finally:
        if handle.value:
            fn_free(handle)
