#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host bindings for native multi-region surface and 3D voxel compartment kernels."""

from __future__ import annotations

import sys
import threading
from typing import Any

import numpy as np

from ._runtime import (
    _data_pointer,
    _F64,
    _I32,
    _I64,
    _load_library,
    _P,
    meshcore_available,
    MeshcoreStatus,
    MeshcoreUnavailableError,
)


_SIGNATURES_MAP: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_mc_voxel_observed_pairs": (
        _I32,
        (_I64, _I64, _I64, _P, _P, _I64, _P, _P),
    ),
    "phx_mc_voxel_compartment_extract": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _I32,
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
    "phx_mc_multiregion_freudenthal_extract": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _P,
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
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_multiregion_region_cycles": (
        _I32,
        (_I64, _I64, _I64, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_multiregion_edge_wedges": (
        _I32,
        (
            _I64,
            _I64,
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
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
    "phx_mc_multiregion_vertex_stars": (
        _I32,
        (_I64, _I64, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_multiregion_degenerate_faces": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P),
    ),
    "phx_mc_multiregion_shell_nesting": (
        _I32,
        (_I64, _I64, _I64, _I64, _P, _P, _P, _P, _P, _P),
    ),
    "phx_mc_multiregion_triangle_distances": (
        _I32,
        (_I64, _P, _P, _P, _P),
    ),
    "phx_mc_multiregion_certify_diameter": (
        _I32,
        (_I64, _P, _F64, _P, _P),
    ),
    "phx_mc_multiregion_find_neck_loops": (
        _I32,
        (_I64, _I64, _P, _P, _F64, _I64, _P, _P, _P),
    ),
    "phx_mc_multiregion_local_intersections": (
        _I32,
        (_I64, _I64, _P, _P, _I64, _P, _I64, _P, _P),
    ),
    "phx_mc_multiregion_face_aabb_query": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, _I64, _P, _I64, _P, _P),
    ),
    "phx_mc_multiregion_independent_set_2ring": (
        _I32,
        (_I64, _I64, _P, _P, _I64, _P, _P, _P),
    ),
    "phx_mc_multiregion_restore_volumes": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _F64,
            _F64,
            _P,
            _P,
            _P,
            _P,
            _P,
        ),
    ),
}

_SYMBOL_CACHE_LOCK = threading.Lock()
_SYMBOL_CACHE: dict[tuple[str, str, str], Any] = {}


def _is_available() -> bool:
    package = sys.modules.get("phydrax._meshcore")
    if package is not None:
        override = getattr(package, "meshcore_available", None)
        if callable(override) and override is not meshcore_available:
            return bool(override())
    return meshcore_available()


def _resolve_symbol(name: str, /) -> Any:
    if not _is_available():
        return None
    try:
        library = _load_library()
    except MeshcoreUnavailableError:
        return None
    cache_key = (str(library.path), library.build_hash, name)
    with _SYMBOL_CACHE_LOCK:
        if cache_key in _SYMBOL_CACHE:
            return _SYMBOL_CACHE[cache_key]
        restype, argtypes = _SIGNATURES_MAP[name]
        try:
            function = library._library[name]
        except AttributeError:
            function = None
        if function is not None:
            function.restype = restype
            function.argtypes = argtypes
        _SYMBOL_CACHE[cache_key] = function
        return function


def voxel_observed_pairs(
    compartment_code: np.ndarray, valid_mask: np.ndarray, /
) -> np.ndarray | None:
    """Native sorted unique adjacent compartment code pairs on a 3D grid."""
    fn = _resolve_symbol("phx_mc_voxel_observed_pairs")
    if fn is None:
        return None
    codes_c = np.ascontiguousarray(compartment_code, dtype=np.int32)
    valid_c = np.ascontiguousarray(valid_mask, dtype=np.uint8)
    if codes_c.ndim != 3 or valid_c.shape != codes_c.shape:
        return None
    nx, ny, nz = codes_c.shape
    max_pairs = 64
    out_count = np.zeros((1,), dtype=np.int64)
    out_pairs = np.empty((max_pairs, 2), dtype=np.int32)
    status = int(
        fn(
            nx,
            ny,
            nz,
            _data_pointer(codes_c),
            _data_pointer(valid_c),
            max_pairs,
            _data_pointer(out_count),
            _data_pointer(out_pairs),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_pairs = int(out_count[0])
        out_pairs = np.empty((max_pairs, 2), dtype=np.int32)
        status = int(
            fn(
                nx,
                ny,
                nz,
                _data_pointer(codes_c),
                _data_pointer(valid_c),
                max_pairs,
                _data_pointer(out_count),
                _data_pointer(out_pairs),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    return out_pairs[: int(out_count[0])]


def voxel_compartment_extract(
    compartment_code: np.ndarray,
    valid_mask: np.ndarray,
    interface_first_code: np.ndarray,
    interface_second_code: np.ndarray,
    reflected_world_frame: bool,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Native 3D voxel compartment surface extraction with doubled-index welding."""
    fn = _resolve_symbol("phx_mc_voxel_compartment_extract")
    if fn is None:
        return None
    codes_c = np.ascontiguousarray(compartment_code, dtype=np.int32)
    valid_c = np.ascontiguousarray(valid_mask, dtype=np.uint8)
    first_c = np.ascontiguousarray(interface_first_code, dtype=np.int32).reshape(-1)
    second_c = np.ascontiguousarray(interface_second_code, dtype=np.int32).reshape(-1)
    if codes_c.ndim != 3 or valid_c.shape != codes_c.shape:
        return None
    nx, ny, nz = codes_c.shape
    iface_count = first_c.shape[0]
    out_total_v = np.zeros((1,), dtype=np.int64)
    out_total_t = np.zeros((1,), dtype=np.int64)
    out_v_off = np.zeros((iface_count + 1,), dtype=np.int64)
    out_t_off = np.zeros((iface_count + 1,), dtype=np.int64)
    out_lower = np.zeros((max(1, iface_count),), dtype=np.int64)
    status = int(
        fn(
            nx,
            ny,
            nz,
            _data_pointer(codes_c),
            _data_pointer(valid_c),
            iface_count,
            _data_pointer(first_c),
            _data_pointer(second_c),
            1 if reflected_world_frame else 0,
            0,
            0,
            _data_pointer(out_total_v),
            _data_pointer(out_total_t),
            _data_pointer(out_v_off),
            _data_pointer(out_t_off),
            _data_pointer(out_lower),
            0,
            0,
        )
    )
    total_v = int(out_total_v[0])
    total_t = int(out_total_t[0])
    coords = np.empty((total_v, 3), dtype=np.float64)
    tris = np.empty((total_t, 3), dtype=np.int64)
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        status = int(
            fn(
                nx,
                ny,
                nz,
                _data_pointer(codes_c),
                _data_pointer(valid_c),
                iface_count,
                _data_pointer(first_c),
                _data_pointer(second_c),
                1 if reflected_world_frame else 0,
                total_v,
                total_t,
                _data_pointer(out_total_v),
                _data_pointer(out_total_t),
                _data_pointer(out_v_off),
                _data_pointer(out_t_off),
                _data_pointer(out_lower),
                _data_pointer(coords),
                _data_pointer(tris),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    return out_v_off, out_t_off, out_lower[:iface_count], coords, tris


def multiregion_freudenthal_extract(
    labels: np.ndarray,
    affine_3x4: np.ndarray,
    lattice_offset: np.ndarray,
    /,
) -> (
    tuple[
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[tuple[int, ...], ...],
    ]
    | None
):
    """Native 3D Freudenthal 6-tet multi-label marching tetrahedra and ambiguities."""
    fn = _resolve_symbol("phx_mc_multiregion_freudenthal_extract")
    if fn is None:
        return None
    labels_c = np.ascontiguousarray(labels, dtype=np.int64)
    affine_c = np.ascontiguousarray(affine_3x4, dtype=np.float64).reshape((3, 4))
    offset_c = np.ascontiguousarray(lattice_offset, dtype=np.int64).reshape((3,))
    if labels_c.ndim != 3:
        return None
    nx, ny, nz = labels_c.shape
    ambig = np.zeros((1,), dtype=np.int64)
    multi_tet = np.zeros((1,), dtype=np.int64)
    v_cnt = np.zeros((1,), dtype=np.int64)
    f_cnt = np.zeros((1,), dtype=np.int64)
    k_len = np.zeros((1,), dtype=np.int64)

    status = int(
        fn(
            nx,
            ny,
            nz,
            _data_pointer(labels_c),
            _data_pointer(affine_c),
            _data_pointer(offset_c),
            0,
            0,
            0,
            _data_pointer(ambig),
            _data_pointer(multi_tet),
            _data_pointer(v_cnt),
            _data_pointer(f_cnt),
            _data_pointer(k_len),
            0,
            0,
            0,
            0,
            0,
        )
    )
    nv = int(v_cnt[0])
    nf = int(f_cnt[0])
    nk = int(k_len[0])
    positions = np.empty((nv, 3), dtype=np.float64)
    faces = np.empty((nf, 3), dtype=np.int64)
    face_labels = np.empty((nf, 2), dtype=np.int64)
    key_offsets = np.zeros((nv + 1,), dtype=np.int64)
    key_data = np.empty((nk,), dtype=np.int64)
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        status = int(
            fn(
                nx,
                ny,
                nz,
                _data_pointer(labels_c),
                _data_pointer(affine_c),
                _data_pointer(offset_c),
                nv,
                nf,
                nk,
                _data_pointer(ambig),
                _data_pointer(multi_tet),
                _data_pointer(v_cnt),
                _data_pointer(f_cnt),
                _data_pointer(k_len),
                _data_pointer(positions),
                _data_pointer(faces),
                _data_pointer(face_labels),
                _data_pointer(key_offsets),
                _data_pointer(key_data),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    flat_keys = key_data.tolist()
    offs = key_offsets.tolist()
    source_keys = tuple(tuple(flat_keys[offs[i] : offs[i + 1]]) for i in range(nv))
    return (
        int(ambig[0]),
        int(multi_tet[0]),
        positions,
        faces,
        face_labels,
        source_keys,
    )


def multiregion_region_cycles(
    labels: np.ndarray,
    face_edges: np.ndarray,
    face_edge_signs: np.ndarray,
    region_finite: np.ndarray,
    edge_count: int,
    region_count: int,
    /,
) -> tuple[int, int] | None:
    """Native exact signed/unsigned finite-label incidence check per edge."""
    fn = _resolve_symbol("phx_mc_multiregion_region_cycles")
    if fn is None:
        return None
    labels_c = np.ascontiguousarray(labels, dtype=np.int64)
    edges_c = np.ascontiguousarray(face_edges, dtype=np.int64)
    signs_c = np.ascontiguousarray(face_edge_signs, dtype=np.int64)
    finite_c = np.ascontiguousarray(region_finite, dtype=np.uint8)
    out_inc = np.zeros((1,), dtype=np.int64)
    out_open = np.zeros((1,), dtype=np.int64)
    status = int(
        fn(
            labels_c.shape[0],
            edge_count,
            region_count,
            _data_pointer(labels_c),
            _data_pointer(edges_c),
            _data_pointer(signs_c),
            _data_pointer(finite_c),
            _data_pointer(out_inc),
            _data_pointer(out_open),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return int(out_inc[0]), int(out_open[0])


def multiregion_edge_wedges(
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    edges: np.ndarray,
    edge_faces: np.ndarray,
    edge_signs: np.ndarray,
    region_finite: np.ndarray,
    /,
) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    """Native exact wedge-label consistency and cyclic edge ordering."""
    fn = _resolve_symbol("phx_mc_multiregion_edge_wedges")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    labels_c = np.ascontiguousarray(labels, dtype=np.int64)
    edges_c = np.ascontiguousarray(edges, dtype=np.int64)
    ef_c = np.ascontiguousarray(edge_faces, dtype=np.int64)
    es_c = np.ascontiguousarray(edge_signs, dtype=np.int64)
    fin_c = np.ascontiguousarray(region_finite, dtype=np.uint8)

    edge_count = edges_c.shape[0]
    edge_width = ef_c.shape[1] if ef_c.ndim == 2 else 0
    max_links = max(1, edge_count * max(1, edge_width))
    out_inc = np.zeros((1,), dtype=np.int64)
    out_unc = np.zeros((1,), dtype=np.int64)
    out_border = np.zeros((edge_count,), dtype=np.uint8)
    out_link_cnt = np.zeros((1,), dtype=np.int64)
    out_links = np.empty((max_links, 2), dtype=np.int64)
    status = int(
        fn(
            pts_c.shape[0],
            faces_c.shape[0],
            edge_count,
            edge_width,
            fin_c.shape[0],
            _data_pointer(pts_c),
            _data_pointer(faces_c),
            _data_pointer(labels_c),
            _data_pointer(edges_c),
            _data_pointer(ef_c),
            _data_pointer(es_c),
            _data_pointer(fin_c),
            max_links,
            _data_pointer(out_inc),
            _data_pointer(out_unc),
            _data_pointer(out_border),
            _data_pointer(out_link_cnt),
            _data_pointer(out_links),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_links = int(out_link_cnt[0])
        out_links = np.empty((max_links, 2), dtype=np.int64)
        status = int(
            fn(
                pts_c.shape[0],
                faces_c.shape[0],
                edge_count,
                edge_width,
                fin_c.shape[0],
                _data_pointer(pts_c),
                _data_pointer(faces_c),
                _data_pointer(labels_c),
                _data_pointer(edges_c),
                _data_pointer(ef_c),
                _data_pointer(es_c),
                _data_pointer(fin_c),
                max_links,
                _data_pointer(out_inc),
                _data_pointer(out_unc),
                _data_pointer(out_border),
                _data_pointer(out_link_cnt),
                _data_pointer(out_links),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    return (
        int(out_inc[0]),
        int(out_unc[0]),
        out_border.astype(np.bool_),
        out_links[: int(out_link_cnt[0])],
    )


def multiregion_vertex_stars(
    faces: np.ndarray,
    labels: np.ndarray,
    edges: np.ndarray,
    edge_faces: np.ndarray,
    border: np.ndarray,
    vertex_count: int,
    region_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native singular sheet-fan and incomplete region-graph classification."""
    fn = _resolve_symbol("phx_mc_multiregion_vertex_stars")
    if fn is None:
        return None
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    labels_c = np.ascontiguousarray(labels, dtype=np.int64)
    edges_c = np.ascontiguousarray(edges, dtype=np.int64)
    ef_c = np.ascontiguousarray(edge_faces, dtype=np.int64)
    border_c = np.ascontiguousarray(border, dtype=np.uint8)
    edge_width = ef_c.shape[1] if ef_c.ndim == 2 else 0
    out_sing = np.zeros((vertex_count,), dtype=np.uint8)
    out_incomp = np.zeros((vertex_count,), dtype=np.uint8)
    status = int(
        fn(
            vertex_count,
            faces_c.shape[0],
            edges_c.shape[0],
            edge_width,
            region_count,
            _data_pointer(faces_c),
            _data_pointer(labels_c),
            _data_pointer(edges_c),
            _data_pointer(ef_c),
            _data_pointer(border_c),
            _data_pointer(out_sing),
            _data_pointer(out_incomp),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return out_sing.astype(np.bool_), out_incomp.astype(np.bool_)


def multiregion_degenerate_faces(
    points: np.ndarray, faces: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native exact 3-projection collinearity test over indexed triangles."""
    fn = _resolve_symbol("phx_mc_multiregion_degenerate_faces")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    face_count = faces_c.shape[0]
    out_deg = np.zeros((face_count,), dtype=np.uint8)
    out_cert = np.zeros((face_count,), dtype=np.uint8)
    status = int(
        fn(
            pts_c.shape[0],
            face_count,
            _data_pointer(pts_c),
            _data_pointer(faces_c),
            _data_pointer(out_deg),
            _data_pointer(out_cert),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return out_deg.astype(np.bool_), out_cert.astype(np.bool_)


def multiregion_shell_nesting(
    points: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    region_finite: np.ndarray,
    face_side_components: np.ndarray,
    edge_count: int,
    /,
) -> bool | None:
    """Native exact 3D shell-nesting winding verification."""
    fn = _resolve_symbol("phx_mc_multiregion_shell_nesting")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    labels_c = np.ascontiguousarray(labels, dtype=np.int64)
    fin_c = np.ascontiguousarray(region_finite, dtype=np.uint8)
    comps_c = np.ascontiguousarray(face_side_components, dtype=np.int64)
    out_ok = np.zeros((1,), dtype=np.int32)
    status = int(
        fn(
            pts_c.shape[0],
            faces_c.shape[0],
            edge_count,
            fin_c.shape[0],
            _data_pointer(pts_c),
            _data_pointer(faces_c),
            _data_pointer(labels_c),
            _data_pointer(fin_c),
            _data_pointer(comps_c),
            _data_pointer(out_ok),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return bool(out_ok[0])


def multiregion_triangle_distances(
    first: np.ndarray, second: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native minimum distances and roundoff bounds for 3D triangle pairs."""
    fn = _resolve_symbol("phx_mc_multiregion_triangle_distances")
    if fn is None:
        return None
    first_c = np.ascontiguousarray(first, dtype=np.float64)
    second_c = np.ascontiguousarray(second, dtype=np.float64)
    pair_count = first_c.shape[0]
    out_dist = np.empty((pair_count,), dtype=np.float64)
    out_rnd = np.empty((pair_count,), dtype=np.float64)
    status = int(
        fn(
            pair_count,
            _data_pointer(first_c),
            _data_pointer(second_c),
            _data_pointer(out_dist),
            _data_pointer(out_rnd),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return out_dist, out_rnd


def multiregion_certify_diameter(
    points: np.ndarray, limit: float, /
) -> tuple[bool, int] | None:
    """Native branch-and-bound film diameter certificate."""
    fn = _resolve_symbol("phx_mc_multiregion_certify_diameter")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    out_below = np.zeros((1,), dtype=np.int32)
    out_exam = np.zeros((1,), dtype=np.int64)
    status = int(
        fn(
            pts_c.shape[0],
            _data_pointer(pts_c),
            float(limit),
            _data_pointer(out_below),
            _data_pointer(out_exam),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return bool(out_below[0]), int(out_exam[0])


def multiregion_find_neck_loops(
    points: np.ndarray, faces: np.ndarray, max_perimeter: float, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native 3-edge non-face neck loop enumeration."""
    fn = _resolve_symbol("phx_mc_multiregion_find_neck_loops")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    max_loops = 64
    out_cnt = np.zeros((1,), dtype=np.int64)
    out_loops = np.empty((max_loops, 3), dtype=np.int64)
    out_perims = np.empty((max_loops,), dtype=np.float64)
    status = int(
        fn(
            pts_c.shape[0],
            faces_c.shape[0],
            _data_pointer(pts_c),
            _data_pointer(faces_c),
            float(max_perimeter),
            max_loops,
            _data_pointer(out_cnt),
            _data_pointer(out_loops),
            _data_pointer(out_perims),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_loops = int(out_cnt[0])
        out_loops = np.empty((max_loops, 3), dtype=np.int64)
        out_perims = np.empty((max_loops,), dtype=np.float64)
        status = int(
            fn(
                pts_c.shape[0],
                faces_c.shape[0],
                _data_pointer(pts_c),
                _data_pointer(faces_c),
                float(max_perimeter),
                max_loops,
                _data_pointer(out_cnt),
                _data_pointer(out_loops),
                _data_pointer(out_perims),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    count = int(out_cnt[0])
    return out_loops[:count], out_perims[:count]


def multiregion_local_intersections(
    points: np.ndarray, faces: np.ndarray, changed: np.ndarray, others: np.ndarray, /
) -> bool | None:
    """Native AABB-filtered exact triangle intersection check for local guards."""
    fn = _resolve_symbol("phx_mc_multiregion_local_intersections")
    if fn is None:
        return None
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    chg_c = np.ascontiguousarray(changed, dtype=np.int64).reshape(-1)
    oth_c = np.ascontiguousarray(others, dtype=np.int64).reshape(-1)
    out_hit = np.zeros((1,), dtype=np.int32)
    status = int(
        fn(
            pts_c.shape[0],
            faces_c.shape[0],
            _data_pointer(pts_c),
            _data_pointer(faces_c),
            chg_c.shape[0],
            _data_pointer(chg_c),
            oth_c.shape[0],
            _data_pointer(oth_c),
            _data_pointer(out_hit),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return bool(out_hit[0])


def multiregion_face_aabb_query(
    positions: np.ndarray,
    faces: np.ndarray,
    face_alive: np.ndarray,
    box_low: np.ndarray,
    box_high: np.ndarray,
    excluded_sorted: np.ndarray,
    /,
) -> np.ndarray | None:
    """Native outward-rounded AABB query over alive working-mesh faces."""
    fn = _resolve_symbol("phx_mc_multiregion_face_aabb_query")
    if fn is None:
        return None
    pos_c = np.ascontiguousarray(positions, dtype=np.float64)
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    alive_c = np.ascontiguousarray(face_alive, dtype=np.uint8).reshape(-1)
    lo_c = np.ascontiguousarray(box_low, dtype=np.float64).reshape((3,))
    hi_c = np.ascontiguousarray(box_high, dtype=np.float64).reshape((3,))
    excl_c = np.ascontiguousarray(excluded_sorted, dtype=np.int64).reshape(-1)

    max_out = min(256, max(1, faces_c.shape[0]))
    out_cnt = np.zeros((1,), dtype=np.int64)
    out_faces = np.empty((max_out,), dtype=np.int64)
    status = int(
        fn(
            pos_c.shape[0],
            faces_c.shape[0],
            _data_pointer(pos_c),
            _data_pointer(faces_c),
            _data_pointer(alive_c),
            _data_pointer(lo_c),
            _data_pointer(hi_c),
            excl_c.shape[0],
            _data_pointer(excl_c),
            max_out,
            _data_pointer(out_cnt),
            _data_pointer(out_faces),
        )
    )
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        max_out = int(out_cnt[0])
        out_faces = np.empty((max_out,), dtype=np.int64)
        status = int(
            fn(
                pos_c.shape[0],
                faces_c.shape[0],
                _data_pointer(pos_c),
                _data_pointer(faces_c),
                _data_pointer(alive_c),
                _data_pointer(lo_c),
                _data_pointer(hi_c),
                excl_c.shape[0],
                _data_pointer(excl_c),
                max_out,
                _data_pointer(out_cnt),
                _data_pointer(out_faces),
            )
        )
    if status != MeshcoreStatus.OK:
        return None
    return out_faces[: int(out_cnt[0])]


def multiregion_independent_set_2ring(
    vertex_count: int,
    faces: np.ndarray,
    face_alive: np.ndarray,
    prop_offsets: np.ndarray,
    prop_vertices: np.ndarray,
    /,
) -> np.ndarray | None:
    """Native greedy 2-ring independent set selection over a working mesh."""
    fn = _resolve_symbol("phx_mc_multiregion_independent_set_2ring")
    if fn is None:
        return None
    faces_c = np.ascontiguousarray(faces, dtype=np.int64)
    alive_c = np.ascontiguousarray(face_alive, dtype=np.uint8).reshape(-1)
    off_c = np.ascontiguousarray(prop_offsets, dtype=np.int64).reshape(-1)
    verts_c = np.ascontiguousarray(prop_vertices, dtype=np.int64).reshape(-1)
    prop_count = off_c.shape[0] - 1
    out_sel = np.zeros((prop_count,), dtype=np.uint8)
    status = int(
        fn(
            vertex_count,
            faces_c.shape[0],
            _data_pointer(faces_c),
            _data_pointer(alive_c),
            prop_count,
            _data_pointer(off_c),
            _data_pointer(verts_c),
            _data_pointer(out_sel),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return out_sel.astype(np.bool_)


def multiregion_restore_volumes(
    points: np.ndarray,
    new_faces: np.ndarray,
    new_labels: np.ndarray,
    region_finite: np.ndarray,
    active_regions: np.ndarray,
    reference: np.ndarray,
    base_volumes: np.ndarray,
    tolerance: float,
    volume_scale: float,
    core_free: np.ndarray,
    ring_free: np.ndarray,
    /,
) -> tuple[np.ndarray, float, bool] | None:
    """Native minimum-norm Newton + monotone line search volume restoration."""
    fn = _resolve_symbol("phx_mc_multiregion_restore_volumes")
    if fn is None:
        return None
    pts_inout = np.array(points, dtype=np.float64, order="C", copy=True)
    faces_c = np.ascontiguousarray(new_faces, dtype=np.int64)
    labels_c = np.ascontiguousarray(new_labels, dtype=np.int64)
    fin_c = np.ascontiguousarray(region_finite, dtype=np.uint8).reshape(-1)
    act_c = np.ascontiguousarray(active_regions, dtype=np.int64).reshape(-1)
    ref_c = np.ascontiguousarray(reference, dtype=np.float64).reshape((3,))
    base_c = np.ascontiguousarray(base_volumes, dtype=np.float64).reshape(-1)
    core_c = np.ascontiguousarray(core_free, dtype=np.int64).reshape(-1)
    ring_c = np.ascontiguousarray(ring_free, dtype=np.int64).reshape(-1)
    out_res = np.zeros((1,), dtype=np.float64)
    out_ok = np.zeros((1,), dtype=np.int32)
    status = int(
        fn(
            pts_inout.shape[0],
            faces_c.shape[0],
            fin_c.shape[0],
            act_c.shape[0],
            core_c.shape[0],
            ring_c.shape[0],
            _data_pointer(faces_c),
            _data_pointer(labels_c),
            _data_pointer(fin_c),
            _data_pointer(act_c),
            _data_pointer(ref_c),
            _data_pointer(base_c),
            float(tolerance),
            float(volume_scale),
            _data_pointer(core_c),
            _data_pointer(ring_c),
            _data_pointer(pts_inout),
            _data_pointer(out_res),
            _data_pointer(out_ok),
        )
    )
    if status != MeshcoreStatus.OK:
        return None
    return pts_inout, float(out_res[0]), bool(out_ok[0])
