#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic host-only Voronoi and noisy-plane convex fracture authoring."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...geometry._planar_primitives import (
    intersection as exact_polygon_intersection,
    Polygon as RationalPolygon,
    signed_area2 as exact_signed_area2,
)
from ...typing import checked, ConvertibleToArray, parse
from ._bond import FixedBondGraphPlan, PreparedFixedBondGraph
from ._convex_contact import ConvexShapePlan
from ._core import ParticleDiscretization, ParticleSetPlan
from ._island_splitter import PreparedSupportGraph, SupportGraphHierarchyPlan
from ._rigid_body import PreparedRigidBodySet, RigidBodyKinematics, RigidBodySetPlan


type VoronoiSitePattern = Literal["uniform", "clustered", "radial", "sphere"]


@dataclass(slots=True)
class _ConvexCell:
    """Indexed polygonal B-rep of a closed convex 3-D polyhedron."""

    vertices: np.ndarray
    faces: list[tuple[int, ...]]
    normals: list[np.ndarray]


def box_convex_shape(
    lower: ConvertibleToArray,
    upper: ConvertibleToArray,
    /,
    *,
    material_id: int = 0,
    shape_id: str | None = None,
) -> ConvexShapePlan:
    """Construct an exact watertight outward-oriented axis-aligned box."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,):
        raise ValueError("Box lower and upper bounds must have shape (3,).")
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.any(hi <= lo):
        raise ValueError("Box bounds must be finite with upper > lower on every axis.")
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    vertices = np.asarray(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    triangles = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return ConvexShapePlan(vertices, triangles, material_id, shape_id=shape_id)


def _orthonormal_plane_basis(normal: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic right-handed basis ``(e1, e2)`` with ``e1 x e2 = normal``."""
    n = normal / float(np.linalg.norm(normal))
    anchor = (
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(n[0])) < 0.9
        else np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1 = anchor - float(np.dot(anchor, n)) * n
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(n, e1)
    return e1, e2


def _convex_cell_from_shape(shape: ConvexShapePlan, /) -> _ConvexCell:
    """Convert any validated ``ConvexShapePlan`` into an indexed polygonal cell."""
    vertices = np.asarray(shape.vertices, dtype=np.float64).copy()
    triangles = np.asarray(shape.triangles, dtype=np.int32)
    scale = max(
        float(np.max(np.linalg.norm(vertices - np.mean(vertices, axis=0), axis=-1))), 1.0
    )
    tri_normals: list[np.ndarray] = []
    tri_offsets: list[float] = []
    for tri in triangles:
        a, b, c = vertices[int(tri[0])], vertices[int(tri[1])], vertices[int(tri[2])]
        cross = np.cross(b - a, c - a)
        normal = cross / float(np.linalg.norm(cross))
        tri_normals.append(normal)
        tri_offsets.append(float(np.dot(normal, a)))

    groups: list[list[int]] = []
    group_normals: list[np.ndarray] = []
    group_offsets: list[float] = []
    for t_idx in range(triangles.shape[0]):
        n_t = tri_normals[t_idx]
        d_t = tri_offsets[t_idx]
        matched = -1
        for g_idx, (n_g, d_g) in enumerate(
            zip(group_normals, group_offsets, strict=True)
        ):
            if (
                float(np.dot(n_t, n_g)) > 1.0 - 1.0e-8
                and abs(d_t - d_g) <= 1.0e-8 * scale
            ):
                matched = g_idx
                break
        if matched >= 0:
            groups[matched].append(t_idx)
        else:
            groups.append([t_idx])
            group_normals.append(n_t)
            group_offsets.append(d_t)

    faces: list[tuple[int, ...]] = []
    normals: list[np.ndarray] = []
    for group, normal in zip(groups, group_normals, strict=True):
        directed: set[tuple[int, int]] = set()
        for t_idx in group:
            i0, i1, i2 = (
                int(triangles[t_idx, 0]),
                int(triangles[t_idx, 1]),
                int(triangles[t_idx, 2]),
            )
            directed.add((i0, i1))
            directed.add((i1, i2))
            directed.add((i2, i0))
        boundary = {edge for edge in directed if (edge[1], edge[0]) not in directed}
        next_map = {u: v for u, v in boundary}
        start = min(next_map.keys())
        cycle: list[int] = [start]
        cursor = next_map[start]
        while cursor != start:
            cycle.append(cursor)
            cursor = next_map[cursor]
        faces.append(tuple(cycle))
        normals.append(normal / float(np.linalg.norm(normal)))
    return _ConvexCell(vertices=vertices, faces=faces, normals=normals)


def _prune_cell_vertices(cell: _ConvexCell, /) -> _ConvexCell:
    """Compact vertices to only those referenced by active faces."""
    used = sorted({vid for face in cell.faces for vid in face})
    remap = {old: new for new, old in enumerate(used)}
    vertices = cell.vertices[used].copy()
    faces = [tuple(remap[vid] for vid in face) for face in cell.faces]
    return _ConvexCell(vertices=vertices, faces=faces, normals=list(cell.normals))


def _clip_face_polygon(
    face: tuple[int, ...],
    side: np.ndarray,
    cut_vertex: Callable[[int, int], int],
    /,
) -> tuple[int, ...] | None:
    """Clip one indexed face polygon against ``side <= 0``."""
    if all(int(side[v]) >= 0 for v in face):
        return None
    clipped: list[int] = []
    count = len(face)
    for idx in range(count):
        a = face[idx]
        b = face[(idx + 1) % count]
        sa = int(side[a])
        sb = int(side[b])
        if sa <= 0:
            clipped.append(a)
        if sa * sb == -1:
            clipped.append(cut_vertex(a, b))
    dedup: list[int] = []
    for vid in clipped:
        if not dedup or dedup[-1] != vid:
            dedup.append(vid)
    if len(dedup) > 1 and dedup[0] == dedup[-1]:
        dedup.pop()
    return tuple(dedup) if len(dedup) >= 3 else None


def _build_cap_cycle(faces: list[tuple[int, ...]], /) -> tuple[int, ...] | None:
    """Recover the exact CCW cap polygon from unmatched directed half-edges."""
    directed: set[tuple[int, int]] = {
        (face[idx], face[(idx + 1) % len(face)])
        for face in faces
        for idx in range(len(face))
    }
    cap_next = {v: u for u, v in directed if (v, u) not in directed}
    if len(cap_next) < 3:
        return None
    start = min(cap_next.keys())
    cap_cycle: list[int] = [start]
    cursor = cap_next[start]
    visited: set[int] = {start}
    while cursor != start:
        if cursor in visited or cursor not in cap_next:
            return None
        visited.add(cursor)
        cap_cycle.append(cursor)
        cursor = cap_next[cursor]
    if len(cap_cycle) != len(cap_next) or len(cap_cycle) < 3:
        return None
    return tuple(cap_cycle)


def _pack_convex_cell(
    cell: _ConvexCell, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a polygonal convex cell into flat CSR arrays for native clipping."""
    face_offsets = np.zeros((len(cell.faces) + 1,), dtype=np.int64)
    flat_faces: list[int] = []
    for idx, face in enumerate(cell.faces):
        flat_faces.extend(face)
        face_offsets[idx + 1] = len(flat_faces)
    return (
        np.ascontiguousarray(cell.vertices, dtype=np.float64),
        face_offsets,
        np.asarray(flat_faces, dtype=np.int32),
        np.asarray(cell.normals, dtype=np.float64).reshape((-1, 3)),
    )


def _unpack_convex_cell(
    vertices: np.ndarray,
    face_offsets: np.ndarray,
    face_vertices: np.ndarray,
    face_normals: np.ndarray,
    /,
) -> _ConvexCell:
    face_count = face_normals.shape[0]
    faces = [
        tuple(int(v) for v in face_vertices[face_offsets[i] : face_offsets[i + 1]])
        for i in range(face_count)
    ]
    normals = [face_normals[i].copy() for i in range(face_count)]
    return _ConvexCell(vertices=vertices.copy(), faces=faces, normals=normals)


def _clip_convex_cell(
    cell: _ConvexCell,
    normal: np.ndarray,
    offset: float,
    plane_tol: float,
    /,
) -> _ConvexCell | None:
    """Clip ``cell`` by half-space ``dot(normal, x) <= offset`` preserving manifoldness."""
    from ..._meshcore._wave2_meshing import fracture_clip_cell_plane

    packed_v, packed_fo, packed_fv, packed_fn = _pack_convex_cell(cell)
    native = fracture_clip_cell_plane(
        packed_v,
        packed_fo,
        packed_fv,
        packed_fn,
        np.asarray(normal, dtype=np.float64),
        float(offset),
        float(plane_tol),
    )
    if native is not None:
        out_v, out_fo, out_fv, out_fn = native
        if out_fn.shape[0] == 0:
            return None
        return _unpack_convex_cell(out_v, out_fo, out_fv, out_fn)

    n = normal / float(np.linalg.norm(normal))
    verts_arr = cell.vertices
    signed = verts_arr @ n - float(offset)
    side = np.where(signed > plane_tol, 1, np.where(signed < -plane_tol, -1, 0))

    used_indices = sorted({vid for face in cell.faces for vid in face})
    used_sides = side[used_indices]
    if np.all(used_sides <= 0):
        return cell
    if np.all(used_sides >= 0):
        return None

    verts: list[np.ndarray] = [verts_arr[i].copy() for i in range(verts_arr.shape[0])]
    edge_cut: dict[tuple[int, int], int] = {}

    def _cut_vertex(a: int, b: int) -> int:
        lo, hi = (a, b) if a < b else (b, a)
        key = (lo, hi)
        existing = edge_cut.get(key)
        if existing is not None:
            return existing
        s_lo = float(signed[lo])
        s_hi = float(signed[hi])
        t = -s_lo / (s_hi - s_lo)
        point = verts[lo] + t * (verts[hi] - verts[lo])
        point = point - (float(np.dot(n, point)) - float(offset)) * n
        vid = len(verts)
        verts.append(point)
        edge_cut[key] = vid
        return vid

    new_faces: list[tuple[int, ...]] = []
    new_normals: list[np.ndarray] = []
    for face, face_normal in zip(cell.faces, cell.normals, strict=True):
        clipped_face = _clip_face_polygon(face, side, _cut_vertex)
        if clipped_face is not None:
            new_faces.append(clipped_face)
            new_normals.append(face_normal)

    if not new_faces:
        return None
    cap_cycle = _build_cap_cycle(new_faces)
    if cap_cycle is None:
        return None

    new_faces.append(cap_cycle)
    new_normals.append(n)
    return _prune_cell_vertices(
        _ConvexCell(
            vertices=np.asarray(verts, dtype=np.float64),
            faces=new_faces,
            normals=new_normals,
        )
    )


def _cell_volume(cell: _ConvexCell, /) -> float:
    """Signed volume of a closed outward polygonal cell."""
    if not cell.faces:
        return 0.0
    ref = np.mean(cell.vertices, axis=0)
    total = 0.0
    for face in cell.faces:
        v0 = cell.vertices[face[0]] - ref
        for k in range(1, len(face) - 1):
            v1 = cell.vertices[face[k]] - ref
            v2 = cell.vertices[face[k + 1]] - ref
            total += float(np.dot(v0, np.cross(v1, v2))) / 6.0
    return total


def _cell_to_convex_shape(
    cell: _ConvexCell,
    material_id: int,
    /,
    *,
    volume_tolerance: float = 1.0e-12,
) -> ConvexShapePlan:
    """Triangulate an indexed convex polygonal cell into a validated ``ConvexShapePlan``."""
    vertices = cell.vertices
    scale = max(
        float(np.max(np.linalg.norm(vertices - np.mean(vertices, axis=0), axis=-1))), 1.0
    )
    min_tri_cross = volume_tolerance * scale * scale
    triangles: list[tuple[int, int, int]] = []
    for face in cell.faces:
        m = len(face)
        best_tris: list[tuple[int, int, int]] | None = None
        best_min_cross = -1.0
        for root in range(m):
            candidate: list[tuple[int, int, int]] = []
            min_cross = math.inf
            v_root = vertices[face[root]]
            for step in range(1, m - 1):
                i1 = face[(root + step) % m]
                i2 = face[(root + step + 1) % m]
                cross_mag = float(
                    np.linalg.norm(np.cross(vertices[i1] - v_root, vertices[i2] - v_root))
                )
                min_cross = min(min_cross, cross_mag)
                candidate.append((face[root], i1, i2))
            if min_cross > best_min_cross:
                best_min_cross = min_cross
                best_tris = candidate
            if min_cross > min_tri_cross:
                break
        if best_tris is None:
            raise ValueError("Unable to triangulate convex cell face.")
        triangles.extend(best_tris)
    tri_arr = np.asarray(triangles, dtype=np.int32)
    return ConvexShapePlan(
        vertices, tri_arr, material_id, volume_tolerance=min(volume_tolerance, 1.0e-12)
    )


def _polygon_area_and_centroid_2d(
    polygon: RationalPolygon, /
) -> tuple[float, float, float]:
    """Exact area and centroid of a counter-clockwise rational 2-D polygon."""
    area2 = exact_signed_area2(polygon)
    area = float(area2) * 0.5
    if area <= 0.0:
        return 0.0, 0.0, 0.0
    cx_num = Fraction(0)
    cy_num = Fraction(0)
    count = len(polygon)
    for idx in range(count):
        x0, y0 = polygon[idx]
        x1, y1 = polygon[(idx + 1) % count]
        cross = x0 * y1 - x1 * y0
        cx_num += (x0 + x1) * cross
        cy_num += (y0 + y1) * cross
    denom = Fraction(3) * area2
    return area, float(cx_num / denom), float(cy_num / denom)


def _project_face_to_rational_2d(
    vertices: np.ndarray,
    face: tuple[int, ...],
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    /,
    *,
    reverse: bool = False,
) -> RationalPolygon:
    """Project an indexed 3-D face polygon into exact rational 2-D plane coordinates."""
    indices = reversed(face) if reverse else face
    return tuple(
        (
            Fraction(float(np.dot(vertices[v] - origin, e1))),
            Fraction(float(np.dot(vertices[v] - origin, e2))),
        )
        for v in indices
    )


def _face_pair_overlap(
    verts_i: np.ndarray,
    face_i: tuple[int, ...],
    n_i: np.ndarray,
    d_i: float,
    verts_j: np.ndarray,
    face_j: tuple[int, ...],
    n_j: np.ndarray,
    normal_tol: float,
    pad: float,
    min_area: float,
    /,
) -> tuple[float, np.ndarray] | None:
    """Compute exact overlap area and 3-D centroid for two opposing coplanar faces."""
    if float(np.dot(n_i, n_j)) > -1.0 + normal_tol:
        return None
    p0_i = verts_i[face_i[0]]
    p0_j = verts_j[face_j[0]]
    if abs(float(np.dot(n_i, p0_j)) - d_i) > pad:
        return None
    e1, e2 = _orthonormal_plane_basis(n_i)
    poly_i = _project_face_to_rational_2d(verts_i, face_i, p0_i, e1, e2)
    # Opposing face has reversed winding in the ``n_i`` frame.
    poly_j = _project_face_to_rational_2d(verts_j, face_j, p0_i, e1, e2, reverse=True)
    overlap = exact_polygon_intersection(poly_i, poly_j)
    if len(overlap) < 3:
        return None
    area, u_c, v_c = _polygon_area_and_centroid_2d(overlap)
    if area <= min_area:
        return None
    return area, p0_i + u_c * e1 + v_c * e2


def _cell_pair_coplanar_interface(
    cell_i: _ConvexCell,
    cell_j: _ConvexCell,
    normal_tol: float,
    pad: float,
    min_area: float,
    /,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Aggregate all opposing coplanar face overlaps between two convex cells."""
    pair_area = 0.0
    pair_centroid = np.zeros((3,), dtype=np.float64)
    pair_normal = np.zeros((3,), dtype=np.float64)
    for face_i, n_i in zip(cell_i.faces, cell_i.normals, strict=True):
        d_i = float(np.dot(n_i, cell_i.vertices[face_i[0]]))
        for face_j, n_j in zip(cell_j.faces, cell_j.normals, strict=True):
            hit = _face_pair_overlap(
                cell_i.vertices,
                face_i,
                n_i,
                d_i,
                cell_j.vertices,
                face_j,
                n_j,
                normal_tol,
                pad,
                min_area,
            )
            if hit is None:
                continue
            area, center_3d = hit
            pair_area += area
            pair_centroid += area * center_3d
            pair_normal += area * n_i
    if pair_area <= min_area:
        return None
    unit_n = pair_normal / float(np.linalg.norm(pair_normal))
    return pair_area, pair_centroid / pair_area, unit_n


def _extract_coplanar_interfaces(
    cells: list[_ConvexCell],
    centroids: np.ndarray,
    /,
    *,
    normal_tol: float = 1.0e-6,
    plane_tol: float = 1.0e-7,
    area_tol: float = 1.0e-10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact coplanar opposing interface bond areas, normals, and centroids."""
    count = len(cells)
    if count < 2:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    from ..._meshcore._wave2_meshing import fracture_coplanar_interfaces

    cell_v_off = np.zeros((count + 1,), dtype=np.int64)
    cell_f_off = np.zeros((count + 1,), dtype=np.int64)
    all_verts: list[np.ndarray] = []
    all_fv: list[int] = []
    fv_off_list: list[int] = [0]
    all_fn: list[np.ndarray] = []
    for idx, cell in enumerate(cells):
        all_verts.append(np.asarray(cell.vertices, dtype=np.float64))
        cell_v_off[idx + 1] = cell_v_off[idx] + cell.vertices.shape[0]
        cell_f_off[idx + 1] = cell_f_off[idx] + len(cell.faces)
        for face, fnorm in zip(cell.faces, cell.normals, strict=True):
            all_fv.extend(face)
            fv_off_list.append(len(all_fv))
            all_fn.append(np.asarray(fnorm, dtype=np.float64))
    native = fracture_coplanar_interfaces(
        cell_v_off,
        np.concatenate(all_verts, axis=0),
        cell_f_off,
        np.asarray(fv_off_list, dtype=np.int64),
        np.asarray(all_fv, dtype=np.int32),
        np.asarray(all_fn, dtype=np.float64).reshape((-1, 3)),
        np.asarray(centroids, dtype=np.float64),
        float(normal_tol),
        float(plane_tol),
        float(area_tol),
    )
    if native is not None:
        return native

    aabbs_min = np.stack([np.min(cell.vertices, axis=0) for cell in cells], axis=0)
    aabbs_max = np.stack([np.max(cell.vertices, axis=0) for cell in cells], axis=0)
    scale = max(float(np.max(aabbs_max - aabbs_min)), 1.0)
    pad = plane_tol * scale
    min_area = area_tol * scale * scale

    left_list: list[int] = []
    right_list: list[int] = []
    area_list: list[float] = []
    normal_list: list[np.ndarray] = []
    centroid_list: list[np.ndarray] = []

    for i in range(count):
        cell_i = cells[i]
        for j in range(i + 1, count):
            if np.any(aabbs_max[i] + pad < aabbs_min[j]) or np.any(
                aabbs_max[j] + pad < aabbs_min[i]
            ):
                continue
            interface = _cell_pair_coplanar_interface(
                cell_i, cells[j], normal_tol, pad, min_area
            )
            if interface is None:
                continue
            pair_area, pair_centroid, unit_n = interface
            if float(np.dot(unit_n, centroids[j] - centroids[i])) < 0.0:
                unit_n = -unit_n
            left_list.append(i)
            right_list.append(j)
            area_list.append(pair_area)
            normal_list.append(unit_n)
            centroid_list.append(pair_centroid)

    if not left_list:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    return (
        np.asarray(left_list, dtype=np.int32),
        np.asarray(right_list, dtype=np.int32),
        np.asarray(area_list, dtype=np.float64),
        np.asarray(normal_list, dtype=np.float64),
        np.asarray(centroid_list, dtype=np.float64),
    )


def _hash_lattice_3d(ix: int, iy: int, iz: int, seed: int, /) -> float:
    """Deterministic SplitMix64 hash of 3-D integer lattice coordinates in [-1, 1]."""
    mask = 0xFFFFFFFFFFFFFFFF
    h = (
        (ix * 0x9E3779B185EBCA87)
        ^ (iy * 0xC2B2AE3D27D4EB4F)
        ^ (iz * 0x165667B19E3779F9)
        ^ (seed * 0x27D4EB2F165667C5)
    ) & mask
    h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & mask
    h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & mask
    h = (h ^ (h >> 31)) & mask
    unit = float(h >> 11) / float(1 << 53)
    return 2.0 * unit - 1.0


def _fade(t: float, /) -> tuple[float, float]:
    """Quintic smoothstep value and derivative on [0, 1]."""
    val = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    deriv = 30.0 * t * t * (t - 1.0) * (t - 1.0)
    return val, deriv


def value_noise_3d_with_gradient(
    point: np.ndarray,
    /,
    *,
    seed: int = 0,
    octaves: int = 3,
    frequency: float = 1.0,
    lacunarity: float = 2.0,
    persistence: float = 0.5,
) -> tuple[float, np.ndarray]:
    """Deterministic multi-octave C2 3-D value noise and exact analytical gradient."""
    pos = np.asarray(point, dtype=np.float64)
    total_val = 0.0
    total_grad = np.zeros((3,), dtype=np.float64)
    amp = 1.0
    freq = float(frequency)
    amp_sum = 0.0
    for octave in range(octaves):
        p = pos * freq
        ix = math.floor(float(p[0]))
        iy = math.floor(float(p[1]))
        iz = math.floor(float(p[2]))
        fx, dfx = _fade(float(p[0]) - ix)
        fy, dfy = _fade(float(p[1]) - iy)
        fz, dfz = _fade(float(p[2]) - iz)
        oct_seed = seed + octave * 7919
        c000 = _hash_lattice_3d(ix, iy, iz, oct_seed)
        c100 = _hash_lattice_3d(ix + 1, iy, iz, oct_seed)
        c010 = _hash_lattice_3d(ix, iy + 1, iz, oct_seed)
        c110 = _hash_lattice_3d(ix + 1, iy + 1, iz, oct_seed)
        c001 = _hash_lattice_3d(ix, iy, iz + 1, oct_seed)
        c101 = _hash_lattice_3d(ix + 1, iy, iz + 1, oct_seed)
        c011 = _hash_lattice_3d(ix, iy + 1, iz + 1, oct_seed)
        c111 = _hash_lattice_3d(ix + 1, iy + 1, iz + 1, oct_seed)

        wx = (1.0 - fx, fx)
        wy = (1.0 - fy, fy)
        wz = (1.0 - fz, fz)
        dwx = (-dfx, dfx)
        dwy = (-dfy, dfy)
        dwz = (-dfz, dfz)
        corners = (
            ((c000, c001), (c010, c011)),
            ((c100, c101), (c110, c111)),
        )
        val = 0.0
        gx = 0.0
        gy = 0.0
        gz = 0.0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    v = corners[a][b][c]
                    val += v * wx[a] * wy[b] * wz[c]
                    gx += v * dwx[a] * wy[b] * wz[c]
                    gy += v * wx[a] * dwy[b] * wz[c]
                    gz += v * wx[a] * wy[b] * dwz[c]
        total_val += amp * val
        total_grad += (amp * freq) * np.asarray([gx, gy, gz], dtype=np.float64)
        amp_sum += amp
        amp *= persistence
        freq *= lacunarity
    return total_val / amp_sum, total_grad / amp_sum


def _point_inside_cell(cell: _ConvexCell, point: np.ndarray, margin: float, /) -> bool:
    for face, normal in zip(cell.faces, cell.normals, strict=True):
        if float(np.dot(normal, point - cell.vertices[face[0]])) > -margin:
            return False
    return True


def _sample_unit_direction(rng: np.random.Generator, /) -> np.ndarray | None:
    direction = rng.normal(0.0, 1.0, size=(3,))
    norm = float(np.linalg.norm(direction))
    return None if norm <= 1.0e-12 else direction / norm


def _fill_clustered_sites(
    rng: np.random.Generator,
    shell_cell: _ConvexCell,
    lo: np.ndarray,
    hi: np.ndarray,
    extent: np.ndarray,
    center: np.ndarray,
    margin: float,
    plan: VoronoiFractureAuthoringPlan,
    accept: Callable[[np.ndarray], bool],
    sites: list[np.ndarray],
    /,
) -> None:
    count = plan.site_count
    n_clusters = (
        max(1, min(4, count // 3)) if plan.cluster_count is None else plan.cluster_count
    )
    cluster_centers: list[np.ndarray] = []
    attempts = 0
    while len(cluster_centers) < n_clusters and attempts < 64 * n_clusters + 50:
        attempts += 1
        pt = rng.uniform(lo, hi)
        if _point_inside_cell(shell_cell, pt, margin):
            cluster_centers.append(pt)
    if not cluster_centers:
        cluster_centers.append(center)
    sigma = plan.cluster_radius * extent
    attempts = 0
    while len(sites) < count and attempts < 128 * count + 100:
        attempts += 1
        chosen = cluster_centers[len(sites) % len(cluster_centers)]
        accept(chosen + rng.normal(0.0, sigma))


def _fill_radial_or_sphere_sites(
    rng: np.random.Generator,
    center: np.ndarray,
    max_radius: float,
    power: float,
    min_u: float,
    count: int,
    accept: Callable[[np.ndarray], bool],
    sites: list[np.ndarray],
    /,
) -> None:
    attempts = 0
    while len(sites) < count and attempts < 128 * count + 100:
        attempts += 1
        direction = _sample_unit_direction(rng)
        if direction is None:
            continue
        radius = max_radius * (float(rng.uniform(min_u, 1.0)) ** power)
        accept(center + radius * direction)


def _sample_voronoi_sites(
    shell_cell: _ConvexCell,
    plan: VoronoiFractureAuthoringPlan,
    /,
) -> np.ndarray:
    """Deterministically generate Voronoi seed sites strictly inside ``shell_cell``."""
    rng = np.random.default_rng(plan.seed)
    lo = np.min(shell_cell.vertices, axis=0)
    hi = np.max(shell_cell.vertices, axis=0)
    extent = hi - lo
    center = (
        0.5 * (lo + hi)
        if plan.impact_center is None
        else np.asarray(plan.impact_center, dtype=np.float64)
    )
    margin = 1.0e-7 * max(float(np.max(extent)), 1.0)
    min_sep = 1.0e-6 * float(np.max(extent))
    count = plan.site_count
    sites: list[np.ndarray] = []

    def _accept(pt: np.ndarray) -> bool:
        if not _point_inside_cell(shell_cell, pt, margin):
            return False
        if any(float(np.linalg.norm(pt - existing)) <= min_sep for existing in sites):
            return False
        sites.append(pt)
        return True

    match plan.pattern:
        case "uniform":
            attempts = 0
            while len(sites) < count and attempts < 64 * count + 100:
                attempts += 1
                _accept(rng.uniform(lo, hi))
        case "clustered":
            _fill_clustered_sites(
                rng, shell_cell, lo, hi, extent, center, margin, plan, _accept, sites
            )
        case "radial":
            _fill_radial_or_sphere_sites(
                rng,
                center,
                0.5 * float(np.linalg.norm(extent)),
                2.0,
                0.05,
                count,
                _accept,
                sites,
            )
        case "sphere":
            sphere_r = (
                0.45 * float(np.min(extent))
                if plan.sphere_radius is None
                else plan.sphere_radius
            )
            _fill_radial_or_sphere_sites(
                rng, center, sphere_r, 1.0 / 3.0, 0.0, count, _accept, sites
            )
        case _:
            assert_never(plan.pattern)

    fallback_attempts = 0
    while len(sites) < count and fallback_attempts < 128 * count + 200:
        fallback_attempts += 1
        _accept(rng.uniform(lo, hi))
    if len(sites) < 2:
        raise ValueError(
            "Unable to sample at least two distinct Voronoi sites inside shell."
        )
    return np.asarray(sites, dtype=np.float64)


def _transform_cell(
    cell: _ConvexCell,
    linear: np.ndarray,
    /,
) -> _ConvexCell:
    """Apply an invertible 3x3 linear transformation to a convex polygonal cell."""
    verts = cell.vertices @ linear.T
    normal_columns = np.asarray(cell.normals, dtype=linear.dtype).reshape((-1, 3)).T
    mapped = np.linalg.solve(linear.T, normal_columns).T
    normals = list(mapped / np.linalg.norm(mapped, axis=1, keepdims=True))
    return _ConvexCell(vertices=verts, faces=list(cell.faces), normals=normals)


def _validate_rotation_matrix(value: ArrayLike | None, /) -> np.ndarray:
    if value is None:
        return np.eye(3, dtype=np.float64)
    mat = np.asarray(value, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise ValueError("cell_rotation must be a finite (3, 3) rotation matrix.")
    if not np.allclose(mat.T @ mat, np.eye(3, dtype=np.float64), atol=1.0e-6):
        raise ValueError("cell_rotation must be orthogonal (R^T R = I).")
    if float(np.linalg.det(mat)) <= 0.0:
        raise ValueError("cell_rotation must have determinant +1 (proper rotation).")
    return mat


def _validate_strict_int(
    value: int,
    name: str,
    /,
    *,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _validate_material_id(material_id: int | None, default: int, /) -> int:
    if material_id is None:
        return default
    return _validate_strict_int(material_id, "material_id", minimum=0)


def _validate_finite_float(
    value: float,
    name: str,
    /,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    if min_value is not None and (
        result < min_value if min_inclusive else result <= min_value
    ):
        op = ">=" if min_inclusive else ">"
        raise ValueError(f"{name} must be {op} {min_value}.")
    if max_value is not None and (
        result > max_value if max_inclusive else result >= max_value
    ):
        op = "<=" if max_inclusive else "<"
        raise ValueError(f"{name} must be {op} {max_value}.")
    return result


def _validate_plan_id(plan_id: str | None, generated: str, /) -> str:
    identifier = generated if plan_id is None else str(plan_id)
    if not identifier:
        raise ValueError("plan_id must be nonempty.")
    return identifier


def _validate_common_material(
    density: float,
    young_modulus: float,
    shear_modulus: float,
    damping: float,
    angular_damping: float,
    ground_plane_z: float | None,
    /,
) -> tuple[float, float, float, float, float, float | None]:
    rho = _validate_finite_float(density, "density", min_value=0.0, min_inclusive=False)
    young = _validate_finite_float(
        young_modulus, "young_modulus", min_value=0.0, min_inclusive=False
    )
    shear = _validate_finite_float(
        shear_modulus, "shear_modulus", min_value=0.0, min_inclusive=False
    )
    damp = _validate_finite_float(damping, "damping", min_value=0.0)
    ang_damp = _validate_finite_float(angular_damping, "angular_damping", min_value=0.0)
    gz = (
        None
        if ground_plane_z is None
        else _validate_finite_float(ground_plane_z, "ground_plane_z")
    )
    return rho, young, shear, damp, ang_damp, gz


def _validate_voronoi_options(
    shell: ConvexShapePlan,
    site_count: int,
    pattern: VoronoiSitePattern,
    seed: int,
    cell_scale: tuple[float, float, float],
    cell_rotation: ArrayLike | None,
    cluster_count: int | None,
    cluster_radius: float,
    impact_center: tuple[float, float, float] | None,
    sphere_radius: float | None,
    material_id: int | None,
    /,
) -> tuple[
    int,
    VoronoiSitePattern,
    int,
    tuple[float, float, float],
    np.ndarray,
    int | None,
    float,
    tuple[float, float, float] | None,
    float | None,
    int,
]:
    sites = _validate_strict_int(site_count, "site_count", minimum=2)
    seed_ = _validate_strict_int(seed, "seed")
    pattern_ = parse(pattern, VoronoiSitePattern, "pattern")
    if len(cell_scale) != 3:
        raise ValueError("cell_scale must be three finite positive floats.")
    scale_t = (
        _validate_finite_float(
            cell_scale[0], "cell_scale[0]", min_value=0.0, min_inclusive=False
        ),
        _validate_finite_float(
            cell_scale[1], "cell_scale[1]", min_value=0.0, min_inclusive=False
        ),
        _validate_finite_float(
            cell_scale[2], "cell_scale[2]", min_value=0.0, min_inclusive=False
        ),
    )
    rot = _validate_rotation_matrix(cell_rotation)
    clusters = (
        None
        if cluster_count is None
        else _validate_strict_int(cluster_count, "cluster_count", minimum=1)
    )
    cr = _validate_finite_float(
        cluster_radius, "cluster_radius", min_value=0.0, min_inclusive=False
    )
    if impact_center is None:
        center_t: tuple[float, float, float] | None = None
    else:
        if len(impact_center) != 3:
            raise ValueError("impact_center must have three finite coordinates.")
        center_t = (
            _validate_finite_float(impact_center[0], "impact_center[0]"),
            _validate_finite_float(impact_center[1], "impact_center[1]"),
            _validate_finite_float(impact_center[2], "impact_center[2]"),
        )
    sr = (
        None
        if sphere_radius is None
        else _validate_finite_float(
            sphere_radius, "sphere_radius", min_value=0.0, min_inclusive=False
        )
    )
    mat_id = _validate_material_id(material_id, shell.material_id)
    return sites, pattern_, seed_, scale_t, rot, clusters, cr, center_t, sr, mat_id


def _validate_noisy_plane_options(
    shell: ConvexShapePlan,
    slices_per_axis: tuple[int, int, int],
    seed: int,
    noise_amplitude: float,
    noise_normal_tilt: float,
    noise_frequency: float,
    noise_octaves: int,
    noise_lacunarity: float,
    noise_persistence: float,
    per_chunk_noise: bool,
    material_id: int | None,
    /,
) -> tuple[
    tuple[int, int, int],
    int,
    float,
    float,
    float,
    int,
    float,
    float,
    bool,
    int,
]:
    if len(slices_per_axis) != 3:
        raise ValueError("slices_per_axis must be three nonnegative integers.")
    slices = (
        _validate_strict_int(slices_per_axis[0], "slices_per_axis[0]", minimum=0),
        _validate_strict_int(slices_per_axis[1], "slices_per_axis[1]", minimum=0),
        _validate_strict_int(slices_per_axis[2], "slices_per_axis[2]", minimum=0),
    )
    if sum(slices) < 1:
        raise ValueError("At least one slice plane is required across X, Y, Z.")
    seed_ = _validate_strict_int(seed, "seed")
    amp = _validate_finite_float(noise_amplitude, "noise_amplitude", min_value=0.0)
    tilt = _validate_finite_float(
        noise_normal_tilt,
        "noise_normal_tilt",
        min_value=0.0,
        max_value=0.5,
        max_inclusive=False,
    )
    freq = _validate_finite_float(
        noise_frequency, "noise_frequency", min_value=0.0, min_inclusive=False
    )
    octaves = _validate_strict_int(noise_octaves, "noise_octaves", minimum=1)
    lac = _validate_finite_float(
        noise_lacunarity, "noise_lacunarity", min_value=1.0, min_inclusive=False
    )
    pers = _validate_finite_float(
        noise_persistence,
        "noise_persistence",
        min_value=0.0,
        min_inclusive=False,
        max_value=1.0,
    )
    if not isinstance(per_chunk_noise, bool):
        raise TypeError("per_chunk_noise must be a bool.")
    mat_id = _validate_material_id(material_id, shell.material_id)
    return slices, seed_, amp, tilt, freq, octaves, lac, pers, per_chunk_noise, mat_id


@final
class VoronoiFractureAuthoringPlan(StrictModule, NonTrainableState):
    """Deterministic seeded half-space Voronoi fragmentation plan for a convex shell."""

    shell: ConvexShapePlan
    cell_rotation: Array
    site_count: int = eqx.field(static=True)
    pattern: VoronoiSitePattern = eqx.field(static=True)
    seed: int = eqx.field(static=True)
    cell_scale: tuple[float, float, float] = eqx.field(static=True)
    cluster_count: int | None = eqx.field(static=True)
    cluster_radius: float = eqx.field(static=True)
    impact_center: tuple[float, float, float] | None = eqx.field(static=True)
    sphere_radius: float | None = eqx.field(static=True)
    material_id: int = eqx.field(static=True)
    density: float = eqx.field(static=True)
    young_modulus: float = eqx.field(static=True)
    shear_modulus: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    angular_damping: float = eqx.field(static=True)
    ground_plane_z: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        shell: ConvexShapePlan,
        site_count: int,
        /,
        *,
        pattern: VoronoiSitePattern = "uniform",
        seed: int = 0,
        cell_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        cell_rotation: ArrayLike | None = None,
        cluster_count: int | None = None,
        cluster_radius: float = 0.2,
        impact_center: tuple[float, float, float] | None = None,
        sphere_radius: float | None = None,
        material_id: int | None = None,
        density: float = 1.0,
        young_modulus: float = 1.0e9,
        shear_modulus: float = 4.0e8,
        damping: float = 0.0,
        angular_damping: float = 0.0,
        ground_plane_z: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        (
            sites,
            pattern_,
            seed_,
            scale_t,
            rot,
            clusters,
            cr,
            center_t,
            sr,
            mat_id,
        ) = _validate_voronoi_options(
            shell,
            site_count,
            pattern,
            seed,
            cell_scale,
            cell_rotation,
            cluster_count,
            cluster_radius,
            impact_center,
            sphere_radius,
            material_id,
        )
        rho, young, shear, damp, ang_damp, gz = _validate_common_material(
            density,
            young_modulus,
            shear_modulus,
            damping,
            angular_damping,
            ground_plane_z,
        )
        generated = canonical_fingerprint(
            {
                "kind": "voronoi-fracture-authoring-plan",
                "shell": shell.shape_id,
                "site_count": sites,
                "pattern": pattern_,
                "seed": seed_,
                "cell_scale": list(scale_t),
                "cell_rotation": array_tree_fingerprint(rot),
                "cluster_count": clusters,
                "cluster_radius": cr,
                "impact_center": None if center_t is None else list(center_t),
                "sphere_radius": sr,
                "material_id": mat_id,
                "density": rho,
                "young_modulus": young,
                "shear_modulus": shear,
                "damping": damp,
                "angular_damping": ang_damp,
                "ground_plane_z": gz,
            }
        )
        identifier = _validate_plan_id(plan_id, generated)
        self.shell = shell
        self.cell_rotation = jnp.asarray(rot, dtype=jnp.float64)
        self.site_count = sites
        self.pattern = pattern_
        self.seed = seed_
        self.cell_scale = scale_t
        self.cluster_count = clusters
        self.cluster_radius = cr
        self.impact_center = center_t
        self.sphere_radius = sr
        self.material_id = mat_id
        self.density = rho
        self.young_modulus = young
        self.shear_modulus = shear
        self.damping = damp
        self.angular_damping = ang_damp
        self.ground_plane_z = gz
        self.plan_id = identifier

    def build(self) -> FractureAuthoringResult:
        """Execute host-only Voronoi cell clipping and emit lowered fracture plans."""
        return author_voronoi_fracture(self)


@final
class NoisyPlaneSliceAuthoringPlan(StrictModule, NonTrainableState):
    """Deterministic multi-axis/plane slicing plan with multi-octave 3-D value noise."""

    shell: ConvexShapePlan
    slices_per_axis: tuple[int, int, int] = eqx.field(static=True)
    seed: int = eqx.field(static=True)
    noise_amplitude: float = eqx.field(static=True)
    noise_normal_tilt: float = eqx.field(static=True)
    noise_frequency: float = eqx.field(static=True)
    noise_octaves: int = eqx.field(static=True)
    noise_lacunarity: float = eqx.field(static=True)
    noise_persistence: float = eqx.field(static=True)
    per_chunk_noise: bool = eqx.field(static=True)
    material_id: int = eqx.field(static=True)
    density: float = eqx.field(static=True)
    young_modulus: float = eqx.field(static=True)
    shear_modulus: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    angular_damping: float = eqx.field(static=True)
    ground_plane_z: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        shell: ConvexShapePlan,
        slices_per_axis: tuple[int, int, int] = (1, 1, 1),
        /,
        *,
        seed: int = 0,
        noise_amplitude: float = 0.0,
        noise_normal_tilt: float = 0.0,
        noise_frequency: float = 2.0,
        noise_octaves: int = 3,
        noise_lacunarity: float = 2.0,
        noise_persistence: float = 0.5,
        per_chunk_noise: bool = False,
        material_id: int | None = None,
        density: float = 1.0,
        young_modulus: float = 1.0e9,
        shear_modulus: float = 4.0e8,
        damping: float = 0.0,
        angular_damping: float = 0.0,
        ground_plane_z: float | None = None,
        plan_id: str | None = None,
    ) -> None:
        (
            slices,
            seed_,
            amp,
            tilt,
            freq,
            octaves,
            lac,
            pers,
            per_chunk,
            mat_id,
        ) = _validate_noisy_plane_options(
            shell,
            slices_per_axis,
            seed,
            noise_amplitude,
            noise_normal_tilt,
            noise_frequency,
            noise_octaves,
            noise_lacunarity,
            noise_persistence,
            per_chunk_noise,
            material_id,
        )
        rho, young, shear, damp, ang_damp, gz = _validate_common_material(
            density,
            young_modulus,
            shear_modulus,
            damping,
            angular_damping,
            ground_plane_z,
        )
        generated = canonical_fingerprint(
            {
                "kind": "noisy-plane-slice-authoring-plan",
                "shell": shell.shape_id,
                "slices_per_axis": list(slices),
                "seed": seed_,
                "noise_amplitude": amp,
                "noise_normal_tilt": tilt,
                "noise_frequency": freq,
                "noise_octaves": octaves,
                "noise_lacunarity": lac,
                "noise_persistence": pers,
                "per_chunk_noise": per_chunk,
                "material_id": mat_id,
                "density": rho,
                "young_modulus": young,
                "shear_modulus": shear,
                "damping": damp,
                "angular_damping": ang_damp,
                "ground_plane_z": gz,
            }
        )
        identifier = _validate_plan_id(plan_id, generated)
        self.shell = shell
        self.slices_per_axis = slices
        self.seed = seed_
        self.noise_amplitude = amp
        self.noise_normal_tilt = tilt
        self.noise_frequency = freq
        self.noise_octaves = octaves
        self.noise_lacunarity = lac
        self.noise_persistence = pers
        self.per_chunk_noise = per_chunk
        self.material_id = mat_id
        self.density = rho
        self.young_modulus = young
        self.shear_modulus = shear
        self.damping = damp
        self.angular_damping = ang_damp
        self.ground_plane_z = gz
        self.plan_id = identifier

    def build(self) -> FractureAuthoringResult:
        """Execute host-only noisy-plane slicing and emit lowered fracture plans."""
        return author_noisy_plane_fracture(self)


@final
class FractureAuthoringResult(StrictModule, NonTrainableState):
    """Authored watertight convex chunks lowered to bond and support-graph plans."""

    chunks: tuple[ConvexShapePlan, ...]
    chunk_ids: Array
    chunk_volumes: Array
    chunk_centroids: Array
    chunk_masses: Array
    chunk_inertia_com: Array
    bond_left_indices: Array
    bond_right_indices: Array
    bond_areas: Array
    bond_normals: Array
    bond_centroids: Array
    bond_graph_plan: FixedBondGraphPlan
    support_hierarchy_plan: SupportGraphHierarchyPlan
    shell_volume: Array
    volume_residual: Array
    result_id: str = eqx.field(static=True)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def bond_count(self) -> int:
        return self.bond_areas.shape[0]

    def prepare_rigid_body_system(
        self,
        *,
        fixed_mask: ArrayLike | None = None,
    ) -> tuple[
        ParticleDiscretization,
        PreparedRigidBodySet,
        RigidBodyKinematics,
        PreparedFixedBondGraph,
        PreparedSupportGraph,
    ]:
        """Lower the authored chunks directly into prepared rigid bodies, bonds, and support graph."""
        count = self.chunk_count
        particles = ParticleSetPlan(
            self.chunk_ids,
            self.chunk_masses,
            ambient_dimension=3,
        ).prepare()
        materials = jnp.asarray(
            [chunk.material_id for chunk in self.chunks], dtype=jnp.int32
        )
        bodies = RigidBodySetPlan(
            materials,
            self.chunk_inertia_com,
            fixed_mask=fixed_mask,
            name="fracture-authored-bodies",
        ).prepare(particles)
        orientation = jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)[None, :], (count, 4)
        )
        kinematics = bodies.kinematics(
            self.chunk_centroids,
            jnp.zeros((count, 3), dtype=jnp.float64),
            orientation,
            jnp.zeros((count, 3), dtype=jnp.float64),
        )
        prepared_bonds = self.bond_graph_plan.prepare(bodies)
        prepared_support = self.support_hierarchy_plan.prepare()
        return particles, bodies, kinematics, prepared_bonds, prepared_support


def _finalize_authoring_result(
    cells: list[_ConvexCell],
    shell: ConvexShapePlan,
    source_plan_id: str,
    *,
    material_id: int,
    density: float,
    young_modulus: float,
    shear_modulus: float,
    damping: float,
    angular_damping: float,
    ground_plane_z: float | None,
) -> FractureAuthoringResult:
    """Validate convex shapes, extract coplanar interfaces, and lower to plans."""
    if not cells:
        raise ValueError("Fracture authoring produced zero nondegenerate chunks.")
    shapes = tuple(_cell_to_convex_shape(cell, material_id) for cell in cells)
    count = len(shapes)
    volumes = np.asarray([float(shape.volume) for shape in shapes], dtype=np.float64)
    centroids = np.stack(
        [np.asarray(shape.center_of_mass, dtype=np.float64) for shape in shapes], axis=0
    )
    masses = density * volumes
    inertias = np.stack(
        [
            masses[i] * np.asarray(shapes[i].inertia_per_mass, dtype=np.float64)
            for i in range(count)
        ],
        axis=0,
    )
    chunk_ids = np.arange(count, dtype=np.int64)

    b_left, b_right, b_areas, b_normals, b_centroids = _extract_coplanar_interfaces(
        cells, centroids
    )
    bond_count = b_left.size
    bond_ids = np.arange(bond_count, dtype=np.int64)

    if bond_count > 0:
        com_delta = centroids[b_right] - centroids[b_left]
        com_dist = np.linalg.norm(com_delta, axis=-1)
        gauge_len = np.maximum(com_dist, np.maximum(np.sqrt(b_areas), 1.0e-6))
        rest_vector = gauge_len[:, None] * b_normals
        anchor_left = (b_centroids - 0.5 * rest_vector) - centroids[b_left]
        anchor_right = (b_centroids + 0.5 * rest_vector) - centroids[b_right]
        normal_k = young_modulus * b_areas / gauge_len
        shear_k = shear_modulus * b_areas / gauge_len
        area_inertia = (b_areas * b_areas) / (4.0 * math.pi)
        polar_inertia = (b_areas * b_areas) / (2.0 * math.pi)
        bending_k = young_modulus * area_inertia / gauge_len
        twisting_k = shear_modulus * polar_inertia / gauge_len
    else:
        rest_vector = np.empty((0, 3), dtype=np.float64)
        anchor_left = np.empty((0, 3), dtype=np.float64)
        anchor_right = np.empty((0, 3), dtype=np.float64)
        normal_k = np.empty((0,), dtype=np.float64)
        shear_k = np.empty((0,), dtype=np.float64)
        bending_k = np.empty((0,), dtype=np.float64)
        twisting_k = np.empty((0,), dtype=np.float64)
        com_dist = np.empty((0,), dtype=np.float64)

    bond_graph_plan = FixedBondGraphPlan(
        chunk_ids[b_left] if bond_count > 0 else np.empty((0,), dtype=np.int64),
        chunk_ids[b_right] if bond_count > 0 else np.empty((0,), dtype=np.int64),
        bond_ids,
        anchor_left,
        anchor_right,
        rest_vector,
        cross_section=b_areas,
        normal_stiffness=normal_k,
        shear_stiffness=shear_k,
        bending_stiffness=bending_k,
        twisting_stiffness=twisting_k,
        damping=damping,
        angular_damping=angular_damping,
    )

    # Exact-support-coverage hierarchy: root shell (0) -> support chunks (1..N) when N >= 2.
    if count >= 2:
        hier_ids = np.arange(count + 1, dtype=np.int64)
        hier_parents = np.concatenate(
            (np.asarray([-1], dtype=np.int32), np.zeros((count,), dtype=np.int32))
        )
        hier_support = np.concatenate(
            (np.asarray([False], dtype=np.bool_), np.ones((count,), dtype=np.bool_))
        )
    else:
        hier_ids = np.asarray([0], dtype=np.int64)
        hier_parents = np.asarray([-1], dtype=np.int32)
        hier_support = np.asarray([True], dtype=np.bool_)

    if ground_plane_z is None:
        world_bonded = np.zeros((count,), dtype=np.bool_)
    else:
        shell_verts = np.asarray(shell.vertices, dtype=np.float64)
        scale = max(float(np.max(np.ptp(shell_verts, axis=0))), 1.0)
        z_tol = 1.0e-6 * scale
        world_bonded = np.asarray(
            [
                float(np.min(cell.vertices[:, 2])) <= ground_plane_z + z_tol
                for cell in cells
            ],
            dtype=np.bool_,
        )

    bond_distances = (
        np.maximum(com_dist, 1.0e-6)
        if bond_count > 0
        else np.empty((0,), dtype=np.float64)
    )
    support_plan = SupportGraphHierarchyPlan(
        hier_ids,
        hier_parents,
        hier_support,
        b_left,
        b_right,
        bond_ids,
        world_bonded_mask=world_bonded,
        bond_distances=bond_distances,
    )

    shell_vol = float(shell.volume)
    vol_residual = abs(float(np.sum(volumes)) - shell_vol)
    result_id = canonical_fingerprint(
        {
            "kind": "fracture-authoring-result",
            "source_plan": source_plan_id,
            "chunks": [shape.shape_id for shape in shapes],
            "bond_graph": bond_graph_plan.plan_id,
            "support_hierarchy": support_plan.plan_id,
        }
    )
    return FractureAuthoringResult(
        chunks=shapes,
        chunk_ids=jnp.asarray(chunk_ids, dtype=jnp.int64),
        chunk_volumes=jnp.asarray(volumes, dtype=jnp.float64),
        chunk_centroids=jnp.asarray(centroids, dtype=jnp.float64),
        chunk_masses=jnp.asarray(masses, dtype=jnp.float64),
        chunk_inertia_com=jnp.asarray(inertias, dtype=jnp.float64),
        bond_left_indices=jnp.asarray(b_left, dtype=jnp.int32),
        bond_right_indices=jnp.asarray(b_right, dtype=jnp.int32),
        bond_areas=jnp.asarray(b_areas, dtype=jnp.float64),
        bond_normals=jnp.asarray(b_normals, dtype=jnp.float64),
        bond_centroids=jnp.asarray(b_centroids, dtype=jnp.float64),
        bond_graph_plan=bond_graph_plan,
        support_hierarchy_plan=support_plan,
        shell_volume=jnp.asarray(shell_vol, dtype=jnp.float64),
        volume_residual=jnp.asarray(vol_residual, dtype=jnp.float64),
        result_id=result_id,
    )


@checked
def author_voronoi_fracture(
    plan: VoronoiFractureAuthoringPlan, /
) -> FractureAuthoringResult:
    """Fragment a convex shell via seeded anisotropic half-space Voronoi clipping."""
    shell_cell = _convex_cell_from_shape(plan.shell)
    sites_world = _sample_voronoi_sites(shell_cell, plan)

    rot = np.asarray(plan.cell_rotation, dtype=np.float64)
    scale_vec = np.asarray(plan.cell_scale, dtype=np.float64)
    # Transform shell and sites into isotropic Voronoi metric: y = diag(1/scale) R^T x.
    forward_map = rot @ np.diag(scale_vec)
    inverse_map = np.diag(1.0 / scale_vec) @ rot.T
    iso_shell = _transform_cell(shell_cell, inverse_map)
    iso_sites = sites_world @ inverse_map.T

    iso_extent = np.ptp(iso_shell.vertices, axis=0)
    iso_scale = max(float(np.max(iso_extent)), 1.0)
    plane_tol = 1.0e-11 * iso_scale
    min_volume = 1.0e-11 * iso_scale**3

    world_cells: list[_ConvexCell] = []
    from ..._meshcore._wave2_meshing import fracture_clip_voronoi_cells

    sh_v, sh_fo, sh_fv, sh_fn = _pack_convex_cell(iso_shell)
    native_vor = fracture_clip_voronoi_cells(
        sh_v, sh_fo, sh_fv, sh_fn, iso_sites, plane_tol, min_volume
    )
    if native_vor is not None:
        n_out = native_vor.cell_vertex_offsets.shape[0] - 1
        for ci in range(n_out):
            v0 = native_vor.cell_vertex_offsets[ci]
            v1 = native_vor.cell_vertex_offsets[ci + 1]
            f0 = native_vor.cell_face_offsets[ci]
            f1 = native_vor.cell_face_offsets[ci + 1]
            local_fo = (
                native_vor.face_vertex_offsets[f0 : f1 + 1]
                - native_vor.face_vertex_offsets[f0]
            )
            fv_start = native_vor.face_vertex_offsets[f0]
            fv_stop = native_vor.face_vertex_offsets[f1]
            iso_cell = _unpack_convex_cell(
                native_vor.vertices[v0:v1],
                local_fo,
                native_vor.face_vertices[fv_start:fv_stop],
                native_vor.face_normals[f0:f1],
            )
            world_cells.append(_transform_cell(iso_cell, forward_map))
    else:
        num_sites = iso_sites.shape[0]
        for i in range(num_sites):
            cell: _ConvexCell | None = _ConvexCell(
                vertices=iso_shell.vertices.copy(),
                faces=list(iso_shell.faces),
                normals=[n.copy() for n in iso_shell.normals],
            )
            site_i = iso_sites[i]
            # Order neighbors by distance so nearby bisectors shrink the bounding cell early.
            diffs = iso_sites - site_i[None, :]
            dists = np.sum(diffs * diffs, axis=-1)
            order = np.argsort(dists, kind="stable")
            for j_raw in order:
                j = int(j_raw)
                if j == i or cell is None:
                    continue
                delta = iso_sites[j] - site_i
                dist = float(np.linalg.norm(delta))
                if dist <= 1.0e-12 * iso_scale:
                    continue
                normal = delta / dist
                midpoint = 0.5 * (site_i + iso_sites[j])
                offset = float(np.dot(normal, midpoint))
                # Skip bisectors that cannot intersect the current cell's vertices.
                if float(np.max(cell.vertices @ normal - offset)) <= plane_tol:
                    continue
                cell = _clip_convex_cell(cell, normal, offset, plane_tol)
            if cell is not None and _cell_volume(cell) > min_volume:
                world_cells.append(_transform_cell(cell, forward_map))

    return _finalize_authoring_result(
        world_cells,
        plan.shell,
        plan.plan_id,
        material_id=plan.material_id,
        density=plan.density,
        young_modulus=plan.young_modulus,
        shear_modulus=plan.shear_modulus,
        damping=plan.damping,
        angular_damping=plan.angular_damping,
        ground_plane_z=plan.ground_plane_z,
    )


def _perturbed_slice_plane(
    nominal_point: np.ndarray,
    nominal_normal: np.ndarray,
    sample_point: np.ndarray,
    plan: NoisyPlaneSliceAuthoringPlan,
    plane_seed: int,
    /,
) -> tuple[np.ndarray, float]:
    """Perturb a nominal slice plane with deterministic multi-octave 3-D value noise."""
    n = nominal_normal / float(np.linalg.norm(nominal_normal))
    if plan.noise_amplitude == 0.0 and plan.noise_normal_tilt == 0.0:
        return n, float(np.dot(n, nominal_point))
    noise_val, noise_grad = value_noise_3d_with_gradient(
        sample_point,
        seed=plane_seed,
        octaves=plan.noise_octaves,
        frequency=plan.noise_frequency,
        lacunarity=plan.noise_lacunarity,
        persistence=plan.noise_persistence,
    )
    shifted_point = nominal_point + (plan.noise_amplitude * noise_val) * n
    if plan.noise_normal_tilt > 0.0:
        tangential = noise_grad - float(np.dot(noise_grad, n)) * n
        t_norm = float(np.linalg.norm(tangential))
        if t_norm > 1.0e-12:
            tilted = n + (plan.noise_normal_tilt / max(t_norm, 1.0)) * tangential
            n = tilted / float(np.linalg.norm(tilted))
    return n, float(np.dot(n, shifted_point))


@checked
def author_noisy_plane_fracture(
    plan: NoisyPlaneSliceAuthoringPlan, /
) -> FractureAuthoringResult:
    """Fragment a convex shell via deterministic multi-axis noisy-plane slicing."""
    shell_cell = _convex_cell_from_shape(plan.shell)
    lo = np.min(shell_cell.vertices, axis=0)
    hi = np.max(shell_cell.vertices, axis=0)
    extent = hi - lo
    center = 0.5 * (lo + hi)
    scale = max(float(np.max(extent)), 1.0)
    plane_tol = 1.0e-11 * scale
    min_volume = 1.0e-11 * scale**3

    cells: list[_ConvexCell] = [shell_cell]
    cut_index = 0
    for axis in range(3):
        n_cuts = plan.slices_per_axis[axis]
        if n_cuts == 0:
            continue
        nominal_normal = np.zeros((3,), dtype=np.float64)
        nominal_normal[axis] = 1.0
        for cut in range(1, n_cuts + 1):
            fraction = float(cut) / float(n_cuts + 1)
            nominal_point = center.copy()
            nominal_point[axis] = float(lo[axis]) + fraction * float(extent[axis])
            plane_seed = plan.seed + 1009 * (cut_index + 1)
            cut_index += 1

            if not plan.per_chunk_noise:
                plane_n, plane_d = _perturbed_slice_plane(
                    nominal_point, nominal_normal, nominal_point, plan, plane_seed
                )
            next_cells: list[_ConvexCell] = []
            for cell in cells:
                if plan.per_chunk_noise:
                    cell_center = np.mean(cell.vertices, axis=0)
                    plane_n, plane_d = _perturbed_slice_plane(
                        nominal_point, nominal_normal, cell_center, plan, plane_seed
                    )
                neg_half = _clip_convex_cell(cell, plane_n, plane_d, plane_tol)
                pos_half = _clip_convex_cell(cell, -plane_n, -plane_d, plane_tol)
                if neg_half is not None and _cell_volume(neg_half) > min_volume:
                    next_cells.append(neg_half)
                if pos_half is not None and _cell_volume(pos_half) > min_volume:
                    next_cells.append(pos_half)
            cells = next_cells

    return _finalize_authoring_result(
        cells,
        plan.shell,
        plan.plan_id,
        material_id=plan.material_id,
        density=plan.density,
        young_modulus=plan.young_modulus,
        shear_modulus=plan.shear_modulus,
        damping=plan.damping,
        angular_damping=plan.angular_damping,
        ground_plane_z=plan.ground_plane_z,
    )


__all__ = [
    "FractureAuthoringResult",
    "NoisyPlaneSliceAuthoringPlan",
    "VoronoiFractureAuthoringPlan",
    "VoronoiSitePattern",
    "author_noisy_plane_fracture",
    "author_voronoi_fracture",
    "box_convex_shape",
    "value_noise_3d_with_gradient",
]
