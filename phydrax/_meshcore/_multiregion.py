#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host bindings for native multi-region surface and 3D voxel compartment kernels."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._runtime import (
    _data_pointer,
    _F64,
    _flag_array,
    _I32,
    _I64,
    _load_library,
    _native_integer_array,
    _P,
    _raise_for_call,
    _real_array,
    _validate_csr_offsets,
    meshcore_available,
    MeshcoreStatus,
    MeshcoreUnavailableError,
    register_signatures,
)


_ESCALATE_STATUSES = frozenset((MeshcoreStatus.RANGE_ERROR, MeshcoreStatus.UNRESOLVED))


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

register_signatures(_SIGNATURES_MAP)


def _resolve_symbol(name: str, /) -> Any:
    if not meshcore_available():
        return None
    try:
        library = _load_library()
    except MeshcoreUnavailableError:
        return None
    return library[name]


def _check_status(status: int, operation: str, /) -> bool:
    if status == MeshcoreStatus.OK:
        return True
    if status in _ESCALATE_STATUSES:
        return False
    _raise_for_call(status, operation)
    return False


def voxel_observed_pairs(
    compartment_code: np.ndarray, valid_mask: np.ndarray, /
) -> np.ndarray | None:
    """Native sorted unique adjacent compartment code pairs on a 3D grid."""
    fn = _resolve_symbol("phx_mc_voxel_observed_pairs")
    if fn is None:
        return None
    codes_c = _native_integer_array(
        compartment_code, "compartment_code", np.dtype(np.int32)
    )
    valid_c = _flag_array(valid_mask, "valid_mask", np.dtype(np.uint8))
    if codes_c.ndim != 3 or valid_c.shape != codes_c.shape:
        raise ValueError("compartment_code and valid_mask must be matching 3D arrays.")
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
    if not _check_status(status, "voxel_observed_pairs"):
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
    codes_c = _native_integer_array(
        compartment_code, "compartment_code", np.dtype(np.int32)
    )
    valid_c = _flag_array(valid_mask, "valid_mask", np.dtype(np.uint8))
    first_c = _native_integer_array(
        interface_first_code, "interface_first_code", np.dtype(np.int32)
    )
    second_c = _native_integer_array(
        interface_second_code, "interface_second_code", np.dtype(np.int32)
    )
    if codes_c.ndim != 3 or valid_c.shape != codes_c.shape:
        raise ValueError("compartment_code and valid_mask must be matching 3D arrays.")
    if first_c.ndim != 1 or second_c.shape != first_c.shape:
        raise ValueError(
            "interface_first_code and interface_second_code must be matching 1D arrays."
        )
    nx, ny, nz = codes_c.shape
    iface_count = first_c.shape[0]
    out_total_v = np.zeros((1,), dtype=np.int64)
    out_total_t = np.zeros((1,), dtype=np.int64)
    out_v_off = np.zeros((iface_count + 1,), dtype=np.int64)
    out_t_off = np.zeros((iface_count + 1,), dtype=np.int64)
    out_lower = np.zeros((max(1, iface_count),), dtype=np.int64)

    if iface_count == 0 or nx == 0 or ny == 0 or nz == 0:
        est_verts = 0
        est_tris = 0
    else:
        n_voxels = nx * ny * nz
        surface_est = int(round(12.0 * (n_voxels ** (2.0 / 3.0))))
        est_tris = min(max(128, surface_est), 1 << 20)
        est_verts = est_tris
    coords = np.empty((est_verts, 3), dtype=np.float64)
    tris = np.empty((est_tris, 3), dtype=np.int64)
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
            est_verts,
            est_tris,
            _data_pointer(out_total_v),
            _data_pointer(out_total_t),
            _data_pointer(out_v_off),
            _data_pointer(out_t_off),
            _data_pointer(out_lower),
            _data_pointer(coords),
            _data_pointer(tris),
        )
    )
    total_v = int(out_total_v[0])
    total_t = int(out_total_t[0])
    if status == MeshcoreStatus.CAPACITY_EXCEEDED:
        coords = np.empty((total_v, 3), dtype=np.float64)
        tris = np.empty((total_t, 3), dtype=np.int64)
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
    if not _check_status(status, "voxel_compartment_extract"):
        return None
    total_v = int(out_total_v[0])
    total_t = int(out_total_t[0])
    return out_v_off, out_t_off, out_lower[:iface_count], coords[:total_v], tris[:total_t]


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
    labels_c = _native_integer_array(labels, "labels", np.dtype(np.int64))
    affine_c = _real_array(affine_3x4, "affine_3x4")
    offset_c = _native_integer_array(lattice_offset, "lattice_offset", np.dtype(np.int64))
    if labels_c.ndim != 3:
        raise ValueError("labels must be a 3D integer array.")
    if affine_c.shape != (3, 4):
        raise ValueError("affine_3x4 must have shape (3, 4).")
    if offset_c.shape != (3,):
        raise ValueError("lattice_offset must have shape (3,).")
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
    if not _check_status(status, "multiregion_freudenthal_extract"):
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
    labels_c = _native_integer_array(labels, "labels", np.dtype(np.int64))
    edges_c = _native_integer_array(face_edges, "face_edges", np.dtype(np.int64))
    signs_c = _native_integer_array(
        face_edge_signs, "face_edge_signs", np.dtype(np.int64)
    )
    finite_c = _flag_array(region_finite, "region_finite", np.dtype(np.uint8))
    if labels_c.ndim != 2 or labels_c.shape[1] != 2:
        raise ValueError("labels must have shape (face_count, 2).")
    face_count = labels_c.shape[0]
    if edges_c.shape != (face_count, 3) or signs_c.shape != (face_count, 3):
        raise ValueError(
            "face_edges and face_edge_signs must have shape (face_count, 3)."
        )
    if finite_c.shape != (region_count,):
        raise ValueError("region_finite must have shape (region_count,).")
    out_inc = np.zeros((1,), dtype=np.int64)
    out_open = np.zeros((1,), dtype=np.int64)
    status = int(
        fn(
            face_count,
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
    if not _check_status(status, "multiregion_region_cycles"):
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
    pts_c = _real_array(points, "points")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    labels_c = _native_integer_array(labels, "labels", np.dtype(np.int64))
    edges_c = _native_integer_array(edges, "edges", np.dtype(np.int64))
    ef_c = _native_integer_array(edge_faces, "edge_faces", np.dtype(np.int64))
    es_c = _native_integer_array(edge_signs, "edge_signs", np.dtype(np.int64))
    fin_c = _flag_array(region_finite, "region_finite", np.dtype(np.uint8))

    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    face_count = faces_c.shape[0]
    if labels_c.shape != (face_count, 2):
        raise ValueError("labels must have shape (face_count, 2).")
    if edges_c.ndim != 2 or edges_c.shape[1] != 2:
        raise ValueError("edges must have shape (edge_count, 2).")
    edge_count = edges_c.shape[0]
    if ef_c.ndim != 2 or ef_c.shape[0] != edge_count or es_c.shape != ef_c.shape:
        raise ValueError(
            "edge_faces and edge_signs must have matching shape (edge_count, edge_width)."
        )
    if fin_c.ndim != 1:
        raise ValueError("region_finite must be a 1D array.")
    edge_width = ef_c.shape[1]
    max_links = max(1, edge_count * max(1, edge_width))
    out_inc = np.zeros((1,), dtype=np.int64)
    out_unc = np.zeros((1,), dtype=np.int64)
    out_border = np.zeros((edge_count,), dtype=np.uint8)
    out_link_cnt = np.zeros((1,), dtype=np.int64)
    out_links = np.empty((max_links, 2), dtype=np.int64)
    status = int(
        fn(
            pts_c.shape[0],
            face_count,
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
                face_count,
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
    if not _check_status(status, "multiregion_edge_wedges"):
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
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    labels_c = _native_integer_array(labels, "labels", np.dtype(np.int64))
    edges_c = _native_integer_array(edges, "edges", np.dtype(np.int64))
    ef_c = _native_integer_array(edge_faces, "edge_faces", np.dtype(np.int64))
    border_c = _flag_array(border, "border", np.dtype(np.uint8))
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    face_count = faces_c.shape[0]
    if labels_c.shape != (face_count, 2):
        raise ValueError("labels must have shape (face_count, 2).")
    if edges_c.ndim != 2 or edges_c.shape[1] != 2:
        raise ValueError("edges must have shape (edge_count, 2).")
    edge_count = edges_c.shape[0]
    if ef_c.ndim != 2 or ef_c.shape[0] != edge_count:
        raise ValueError("edge_faces must have shape (edge_count, edge_width).")
    if border_c.shape != (edge_count,):
        raise ValueError("border must have shape (edge_count,).")
    edge_width = ef_c.shape[1]
    out_sing = np.zeros((vertex_count,), dtype=np.uint8)
    out_incomp = np.zeros((vertex_count,), dtype=np.uint8)
    status = int(
        fn(
            vertex_count,
            face_count,
            edge_count,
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
    if not _check_status(status, "multiregion_vertex_stars"):
        return None
    return out_sing.astype(np.bool_), out_incomp.astype(np.bool_)


def multiregion_degenerate_faces(
    points: np.ndarray, faces: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native exact 3-projection collinearity test over indexed triangles."""
    fn = _resolve_symbol("phx_mc_multiregion_degenerate_faces")
    if fn is None:
        return None
    pts_c = _real_array(points, "points")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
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
    if not _check_status(status, "multiregion_degenerate_faces"):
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
    pts_c = _real_array(points, "points")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    labels_c = _native_integer_array(labels, "labels", np.dtype(np.int64))
    fin_c = _flag_array(region_finite, "region_finite", np.dtype(np.uint8))
    comps_c = _native_integer_array(
        face_side_components, "face_side_components", np.dtype(np.int64)
    )
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    face_count = faces_c.shape[0]
    if labels_c.shape != (face_count, 2):
        raise ValueError("labels must have shape (face_count, 2).")
    if fin_c.ndim != 1:
        raise ValueError("region_finite must be a 1D array.")
    if comps_c.shape not in ((face_count, 2), (2 * face_count,)):
        raise ValueError(
            "face_side_components must have shape (face_count, 2) or (2 * face_count,)."
        )
    out_ok = np.zeros((1,), dtype=np.int32)
    status = int(
        fn(
            pts_c.shape[0],
            face_count,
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
    if not _check_status(status, "multiregion_shell_nesting"):
        return None
    return bool(out_ok[0])


def multiregion_triangle_distances(
    first: np.ndarray, second: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native minimum distances and roundoff bounds for 3D triangle pairs."""
    fn = _resolve_symbol("phx_mc_multiregion_triangle_distances")
    if fn is None:
        return None
    first_c = _real_array(first, "first")
    second_c = _real_array(second, "second")
    if (
        first_c.ndim != 3
        or first_c.shape[1:] != (3, 3)
        or second_c.shape != first_c.shape
    ):
        raise ValueError("first and second must have matching shape (pair_count, 3, 3).")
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
    if not _check_status(status, "multiregion_triangle_distances"):
        return None
    return out_dist, out_rnd


def multiregion_certify_diameter(
    points: np.ndarray, limit: float, /
) -> tuple[bool, int] | None:
    """Native branch-and-bound film diameter certificate."""
    fn = _resolve_symbol("phx_mc_multiregion_certify_diameter")
    if fn is None:
        return None
    pts_c = _real_array(points, "points")
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (point_count, 3).")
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
    if not _check_status(status, "multiregion_certify_diameter"):
        return None
    return bool(out_below[0]), int(out_exam[0])


def multiregion_find_neck_loops(
    points: np.ndarray, faces: np.ndarray, max_perimeter: float, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Native 3-edge non-face neck loop enumeration."""
    fn = _resolve_symbol("phx_mc_multiregion_find_neck_loops")
    if fn is None:
        return None
    pts_c = _real_array(points, "points")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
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
    if not _check_status(status, "multiregion_find_neck_loops"):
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
    pts_c = _real_array(points, "points")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    chg_c = _native_integer_array(changed, "changed", np.dtype(np.int64))
    oth_c = _native_integer_array(others, "others", np.dtype(np.int64))
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:
        raise ValueError("points must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    if chg_c.ndim != 1 or oth_c.ndim != 1:
        raise ValueError("changed and others must be 1D index arrays.")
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
    if not _check_status(status, "multiregion_local_intersections"):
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
    pos_c = _real_array(positions, "positions")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    alive_c = _flag_array(face_alive, "face_alive", np.dtype(np.uint8))
    lo_c = _real_array(box_low, "box_low")
    hi_c = _real_array(box_high, "box_high")
    excl_c = _native_integer_array(excluded_sorted, "excluded_sorted", np.dtype(np.int64))
    if pos_c.ndim != 2 or pos_c.shape[1] != 3:
        raise ValueError("positions must have shape (vertex_count, 3).")
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    face_count = faces_c.shape[0]
    if alive_c.shape != (face_count,):
        raise ValueError("face_alive must have shape (face_count,).")
    if lo_c.shape != (3,) or hi_c.shape != (3,):
        raise ValueError("box_low and box_high must have shape (3,).")
    if excl_c.ndim != 1:
        raise ValueError("excluded_sorted must be a 1D index array.")

    max_out = min(256, max(1, face_count))
    out_cnt = np.zeros((1,), dtype=np.int64)
    out_faces = np.empty((max_out,), dtype=np.int64)
    status = int(
        fn(
            pos_c.shape[0],
            face_count,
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
                face_count,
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
    if not _check_status(status, "multiregion_face_aabb_query"):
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
    if vertex_count < 0:
        raise ValueError("vertex_count must be nonnegative.")
    faces_c = _native_integer_array(faces, "faces", np.dtype(np.int64))
    alive_c = _flag_array(face_alive, "face_alive", np.dtype(np.uint8))
    off_c = _native_integer_array(prop_offsets, "prop_offsets", np.dtype(np.int64))
    verts_c = _native_integer_array(prop_vertices, "prop_vertices", np.dtype(np.int64))
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("faces must have shape (face_count, 3).")
    face_count = faces_c.shape[0]
    if alive_c.shape != (face_count,):
        raise ValueError("face_alive must have shape (face_count,).")
    if off_c.ndim != 1 or off_c.shape[0] < 1:
        raise ValueError("prop_offsets must be a nonempty 1D CSR offset array.")
    if verts_c.ndim != 1:
        raise ValueError("prop_vertices must be a 1D index array.")
    prop_count = off_c.shape[0] - 1
    _validate_csr_offsets(off_c, prop_count, verts_c.shape[0], "prop_offsets")
    out_sel = np.zeros((prop_count,), dtype=np.uint8)
    status = int(
        fn(
            vertex_count,
            face_count,
            _data_pointer(faces_c),
            _data_pointer(alive_c),
            prop_count,
            _data_pointer(off_c),
            _data_pointer(verts_c),
            _data_pointer(out_sel),
        )
    )
    if not _check_status(status, "multiregion_independent_set_2ring"):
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
    pts_in = _real_array(points, "points")
    if pts_in.ndim != 2 or pts_in.shape[1] != 3:
        raise ValueError("points must have shape (point_count, 3).")
    pts_inout = np.array(pts_in, dtype=np.float64, order="C", copy=True)
    faces_c = _native_integer_array(new_faces, "new_faces", np.dtype(np.int64))
    labels_c = _native_integer_array(new_labels, "new_labels", np.dtype(np.int64))
    fin_c = _flag_array(region_finite, "region_finite", np.dtype(np.uint8))
    act_c = _native_integer_array(active_regions, "active_regions", np.dtype(np.int64))
    ref_c = _real_array(reference, "reference")
    base_c = _real_array(base_volumes, "base_volumes")
    core_c = _native_integer_array(core_free, "core_free", np.dtype(np.int64))
    ring_c = _native_integer_array(ring_free, "ring_free", np.dtype(np.int64))
    if faces_c.ndim != 2 or faces_c.shape[1] != 3:
        raise ValueError("new_faces must have shape (new_face_count, 3).")
    if labels_c.shape != (faces_c.shape[0], 2):
        raise ValueError("new_labels must have shape (new_face_count, 2).")
    if fin_c.ndim != 1:
        raise ValueError("region_finite must be a 1D array.")
    region_count = fin_c.shape[0]
    if base_c.shape != (region_count,):
        raise ValueError("base_volumes must have shape (region_count,).")
    if ref_c.shape != (3,):
        raise ValueError("reference must have shape (3,).")
    if act_c.ndim != 1 or core_c.ndim != 1 or ring_c.ndim != 1:
        raise ValueError("active_regions, core_free, and ring_free must be 1D arrays.")
    out_res = np.zeros((1,), dtype=np.float64)
    out_ok = np.zeros((1,), dtype=np.int32)
    status = int(
        fn(
            pts_inout.shape[0],
            faces_c.shape[0],
            region_count,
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
    if not _check_status(status, "multiregion_restore_volumes"):
        return None
    return pts_inout, float(out_res[0]), bool(out_ok[0])
