#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Electromagnetic and wave-propagation surface mesh conditioning.

Audits and conditions triangular ``SurfaceModel`` geometry before ray-tracing
and wedge extraction: verifies manifoldness, open boundaries, T-junctions,
degenerate facets, consistent outward winding, signed-volume preservation, and
coplanar facet flattening/re-triangulation so flat building walls and faceted
panels do not spawn spurious diffraction creases.
"""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar
from ...typing import checked
from ._contracts import SurfaceMetadata, SurfacePreparationError
from ._model import (
    _edge_records,
    _face_components,
    _localized_signed_volume,
    _repair_orientations,
    _triangle_faces,
    SurfaceModel,
)


def _strict_bool(value: bool, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool.")
    return value


@final
class MeshConditioningPolicy(StrictModule, NonTrainableState):
    """Policy controlling wave-propagation surface auditing and conditioning."""

    coplanar_angle_tolerance_rad: float = eqx.field(static=True)
    degenerate_area_tolerance: float = eqx.field(static=True)
    contact_tolerance_m: float = eqx.field(static=True)
    enforce_manifold_shell: bool = eqx.field(static=True)
    repair_winding: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        coplanar_angle_tolerance_rad: float = 1.0e-3,
        degenerate_area_tolerance: float = 1.0e-12,
        contact_tolerance_m: float = 1.0e-4,
        enforce_manifold_shell: bool = True,
        repair_winding: bool = True,
    ) -> None:
        coplanar = finite_real_scalar(
            coplanar_angle_tolerance_rad, "coplanar_angle_tolerance_rad"
        )
        if coplanar < 0.0 or coplanar >= 0.5 * math.pi:
            raise ValueError("coplanar_angle_tolerance_rad must lie in [0, pi / 2).")
        area_tol = finite_real_scalar(
            degenerate_area_tolerance, "degenerate_area_tolerance"
        )
        if area_tol < 0.0:
            raise ValueError("degenerate_area_tolerance must be non-negative.")
        contact_tol = finite_real_scalar(contact_tolerance_m, "contact_tolerance_m")
        if contact_tol < 0.0:
            raise ValueError("contact_tolerance_m must be non-negative.")
        enforce = _strict_bool(enforce_manifold_shell, "enforce_manifold_shell")
        winding = _strict_bool(repair_winding, "repair_winding")
        self.coplanar_angle_tolerance_rad = coplanar
        self.degenerate_area_tolerance = area_tol
        self.contact_tolerance_m = contact_tol
        self.enforce_manifold_shell = enforce
        self.repair_winding = winding
        self.policy_id = canonical_fingerprint(
            {
                "kind": "mesh-conditioning-policy",
                "coplanar_angle_tolerance_rad": coplanar,
                "degenerate_area_tolerance": area_tol,
                "contact_tolerance_m": contact_tol,
                "enforce_manifold_shell": enforce,
                "repair_winding": winding,
            }
        )


@final
class MeshConditioningEvidence(StrictModule, NonTrainableState):
    """Exact topology, geometry, coplanarity, and volume conditioning evidence."""

    open_boundary_edge_count: int = eqx.field(static=True)
    nonmanifold_edge_count: int = eqx.field(static=True)
    t_junction_count: int = eqx.field(static=True)
    degenerate_triangle_count: int = eqx.field(static=True)
    merged_coplanar_region_count: int = eqx.field(static=True)
    orientation_flip_count: int = eqx.field(static=True)
    signed_volume_error: float = eqx.field(static=True)
    original_face_count: int = eqx.field(static=True)
    conditioned_face_count: int = eqx.field(static=True)
    successful: bool = eqx.field(static=True)
    issues: tuple[str, ...] = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)


def _triangle_normals_and_areas(
    points: np.ndarray, faces: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 0.0, norms, 1.0)
    unit = cross / safe[:, None]
    return unit, areas


def _count_t_junctions(
    points: np.ndarray,
    records: dict[tuple[int, int], list[tuple[int, int]]],
    tolerance: float,
    /,
) -> int:
    if tolerance <= 0.0 or not records:
        return 0
    edge_pairs = np.asarray(sorted(records.keys()), dtype=np.int32)
    a = points[edge_pairs[:, 0]]
    b = points[edge_pairs[:, 1]]
    ab = b - a
    len_sq = np.sum(ab * ab, axis=1)
    valid_edges = len_sq > (tolerance * tolerance)
    if not np.any(valid_edges):
        return 0
    edge_pairs = edge_pairs[valid_edges]
    a = a[valid_edges]
    b = b[valid_edges]
    ab = ab[valid_edges]
    len_sq = len_sq[valid_edges]
    e_min = np.minimum(a, b) - tolerance
    e_max = np.maximum(a, b) + tolerance
    tol_sq = tolerance * tolerance

    count = 0
    for v_idx in range(points.shape[0]):
        p = points[v_idx]
        in_box = np.all((p >= e_min) & (p <= e_max), axis=1)
        candidates = np.flatnonzero(in_box)
        for idx in candidates:
            u = int(edge_pairs[idx, 0])
            w = int(edge_pairs[idx, 1])
            if v_idx == u or v_idx == w:
                continue
            ap = p - a[idx]
            t = float(np.dot(ap, ab[idx]) / len_sq[idx])
            if t <= 1.0e-6 or t >= 1.0 - 1.0e-6:
                continue
            proj = a[idx] + t * ab[idx]
            diff = p - proj
            if float(np.dot(diff, diff)) <= tol_sq:
                count += 1
    return count


def _closed_signed_volume(
    points: np.ndarray,
    faces: np.ndarray,
    records: dict[tuple[int, int], list[tuple[int, int]]],
    /,
) -> float:
    components, comp_count = _face_components(faces.shape[0], records)
    comp_closed = np.ones((comp_count,), dtype=np.bool_)
    for incidents in records.values():
        if len(incidents) != 2:
            for face_idx, _ in incidents:
                comp_closed[components[face_idx]] = False
    total = 0.0
    for comp in range(comp_count):
        if comp_closed[comp]:
            total += _localized_signed_volume(points[faces[components == comp]])
    return total


def _coplanar_regions(
    faces: np.ndarray,
    normals: np.ndarray,
    records: dict[tuple[int, int], list[tuple[int, int]]],
    angle_tolerance: float,
    cell_tags: tuple[str, ...],
    /,
) -> list[list[int]]:
    cos_threshold = math.cos(angle_tolerance)
    adj: list[list[int]] = [[] for _ in range(faces.shape[0])]
    for incidents in records.values():
        if len(incidents) != 2:
            continue
        f0 = incidents[0][0]
        f1 = incidents[1][0]
        if cell_tags and cell_tags[f0] != cell_tags[f1]:
            continue
        if float(np.dot(normals[f0], normals[f1])) >= cos_threshold:
            adj[f0].append(f1)
            adj[f1].append(f0)

    visited = np.zeros((faces.shape[0],), dtype=np.bool_)
    regions: list[list[int]] = []
    for seed in range(faces.shape[0]):
        if visited[seed]:
            continue
        visited[seed] = True
        queue = [seed]
        region = [seed]
        while queue:
            cur = queue.pop()
            for nbr in adj[cur]:
                if not visited[nbr]:
                    visited[nbr] = True
                    queue.append(nbr)
                    region.append(nbr)
        region.sort()
        regions.append(region)
    return regions


def _flatten_coplanar_vertices(
    points: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    regions: list[list[int]],
    /,
) -> tuple[np.ndarray, list[tuple[np.ndarray, float]]]:
    """Project vertices onto exact region-plane intersections to remove crease noise."""
    region_planes: list[tuple[np.ndarray, float]] = []
    vertex_regions: list[set[int]] = [set() for _ in range(points.shape[0])]
    for r_idx, r_faces in enumerate(regions):
        face_arr = np.asarray(r_faces, dtype=np.int32)
        weights = areas[face_arr]
        weighted_n = np.sum(normals[face_arr] * weights[:, None], axis=0)
        n_norm = float(np.linalg.norm(weighted_n))
        unit_n = weighted_n / n_norm if n_norm > 0.0 else normals[r_faces[0]]
        centroids = np.mean(points[faces[face_arr]], axis=1)
        w_sum = float(np.sum(weights))
        centroid = (
            np.sum(centroids * weights[:, None], axis=0) / w_sum
            if w_sum > 0.0
            else centroids[0]
        )
        offset = float(np.dot(unit_n, centroid))
        region_planes.append((unit_n, offset))
        for f_idx in r_faces:
            for v_idx in faces[f_idx]:
                vertex_regions[int(v_idx)].add(r_idx)

    flattened = points.copy()
    for v_idx, incident in enumerate(vertex_regions):
        if not incident:
            continue
        ordered = sorted(incident)
        if len(ordered) == 1:
            unit_n, offset = region_planes[ordered[0]]
            residual = float(np.dot(unit_n, points[v_idx])) - offset
            flattened[v_idx] = points[v_idx] - residual * unit_n
            continue
        mat = np.stack([region_planes[r][0] for r in ordered], axis=0)
        rhs = np.asarray([region_planes[r][1] for r in ordered], dtype=np.float64)
        u_mat, s_vals, vt_mat = np.linalg.svd(mat, full_matrices=False)
        keep = s_vals > 1.0e-6
        if not np.any(keep):
            continue
        res = rhs - mat @ points[v_idx]
        coeff = (u_mat[:, keep].T @ res) / s_vals[keep]
        flattened[v_idx] = points[v_idx] + vt_mat[keep].T @ coeff
    return flattened, region_planes


def _ear_clip_polygon_2d(
    coords_2d: np.ndarray, loop_vertices: list[int], /
) -> list[tuple[int, int, int]] | None:
    """Deterministic CCW ear-clipping triangulation of a simple 2D polygon."""
    n = len(loop_vertices)
    if n < 3:
        return None
    # Verify CCW orientation of the 2D loop.
    signed_area = 0.0
    for i in range(n):
        j = (i + 1) % n
        signed_area += float(
            coords_2d[i, 0] * coords_2d[j, 1] - coords_2d[j, 0] * coords_2d[i, 1]
        )
    if signed_area <= 0.0:
        return None

    indices = list(range(n))
    triangles: list[tuple[int, int, int]] = []
    guard = n * n
    steps = 0
    while len(indices) > 3 and steps < guard:
        steps += 1
        clipped = False
        m = len(indices)
        for pos in range(m):
            i_prev = indices[(pos - 1) % m]
            i_curr = indices[pos]
            i_next = indices[(pos + 1) % m]
            a, b, c = coords_2d[i_prev], coords_2d[i_curr], coords_2d[i_next]
            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1.0e-12:
                continue
            contains_other = False
            for other in indices:
                if other in (i_prev, i_curr, i_next):
                    continue
                p = coords_2d[other]
                c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if c1 >= -1.0e-12 and c2 >= -1.0e-12 and c3 >= -1.0e-12:
                    contains_other = True
                    break
            if not contains_other:
                triangles.append(
                    (loop_vertices[i_prev], loop_vertices[i_curr], loop_vertices[i_next])
                )
                indices.pop(pos)
                clipped = True
                break
        if not clipped:
            return None
    if len(indices) != 3:
        return None
    triangles.append(
        (loop_vertices[indices[0]], loop_vertices[indices[1]], loop_vertices[indices[2]])
    )
    return triangles


def _orthonormal_basis(normal: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    ref = (
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(normal[0])) < 0.9
        else np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u = np.cross(normal, ref)
    u = u / float(np.linalg.norm(u))
    v = np.cross(normal, u)
    return u, v


def _extract_region_boundary_loop(
    faces: np.ndarray, r_faces: list[int], /
) -> list[int] | None:
    """Return the single simple CCW boundary vertex loop of a face region, or None."""
    directed_edges: dict[tuple[int, int], int] = {}
    for f_idx in r_faces:
        tri = faces[f_idx]
        for k in range(3):
            u = int(tri[k])
            v = int(tri[(k + 1) % 3])
            if (v, u) in directed_edges:
                directed_edges[(v, u)] -= 1
                if directed_edges[(v, u)] == 0:
                    del directed_edges[(v, u)]
            else:
                directed_edges[(u, v)] = directed_edges.get((u, v), 0) + 1

    if any(count != 1 for count in directed_edges.values()):
        return None
    next_vertex: dict[int, int] = {}
    for u, v in directed_edges:
        if u in next_vertex:
            return None
        next_vertex[u] = v
    if not next_vertex:
        return None
    start = min(next_vertex)
    loop: list[int] = []
    cur = start
    while True:
        loop.append(cur)
        cur = next_vertex[cur]
        if cur == start:
            break
        if len(loop) > len(next_vertex):
            return None
    return loop if len(loop) == len(next_vertex) else None


def _try_retriangulate_region(
    points: np.ndarray,
    faces: np.ndarray,
    r_faces: list[int],
    unit_n: np.ndarray,
    area_tol: float,
    /,
) -> list[tuple[int, int, int]] | None:
    """Re-triangulate a single-loop flat region if it has redundant interior vertices."""
    loop = _extract_region_boundary_loop(faces, r_faces)
    if loop is None or len(loop) - 2 >= len(r_faces):
        return None

    u_axis, v_axis = _orthonormal_basis(unit_n)
    origin = points[loop[0]]
    rel = points[np.asarray(loop, dtype=np.int32)] - origin
    coords_2d = np.stack((rel @ u_axis, rel @ v_axis), axis=1)
    clipped = _ear_clip_polygon_2d(coords_2d, loop)
    if clipped is None:
        return None
    orig_tri = points[faces[np.asarray(r_faces, dtype=np.int32)]]
    orig_area = float(
        0.5
        * np.sum(
            np.linalg.norm(
                np.cross(
                    orig_tri[:, 1] - orig_tri[:, 0], orig_tri[:, 2] - orig_tri[:, 0]
                ),
                axis=1,
            )
        )
    )
    new_faces = np.asarray(clipped, dtype=np.int32)
    new_tri = points[new_faces]
    new_areas = 0.5 * np.linalg.norm(
        np.cross(new_tri[:, 1] - new_tri[:, 0], new_tri[:, 2] - new_tri[:, 0]), axis=1
    )
    if np.any(new_areas <= area_tol):
        return None
    if abs(float(np.sum(new_areas)) - orig_area) > 1.0e-7 * max(1.0, orig_area):
        return None
    return clipped


def _compact_vertices(
    points: np.ndarray, faces: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    used = np.unique(faces.reshape((-1,)))
    remap = np.full((points.shape[0],), -1, dtype=np.int32)
    remap[used] = np.arange(used.shape[0], dtype=np.int32)
    return points[used], remap[faces]


def _build_evidence(
    *,
    open_boundary_edge_count: int,
    nonmanifold_edge_count: int,
    t_junction_count: int,
    degenerate_triangle_count: int,
    merged_coplanar_region_count: int,
    orientation_flip_count: int,
    signed_volume_error: float,
    original_face_count: int,
    conditioned_face_count: int,
    successful: bool,
    issues: list[str],
    policy_id: str,
) -> MeshConditioningEvidence:
    issues_tuple = tuple(issues)
    evidence_id = canonical_fingerprint(
        {
            "kind": "mesh-conditioning-evidence",
            "policy_id": policy_id,
            "open_boundary_edge_count": open_boundary_edge_count,
            "nonmanifold_edge_count": nonmanifold_edge_count,
            "t_junction_count": t_junction_count,
            "degenerate_triangle_count": degenerate_triangle_count,
            "merged_coplanar_region_count": merged_coplanar_region_count,
            "orientation_flip_count": orientation_flip_count,
            "signed_volume_error": signed_volume_error,
            "original_face_count": original_face_count,
            "conditioned_face_count": conditioned_face_count,
            "successful": successful,
            "issues": list(issues_tuple),
        }
    )
    return MeshConditioningEvidence(
        open_boundary_edge_count=open_boundary_edge_count,
        nonmanifold_edge_count=nonmanifold_edge_count,
        t_junction_count=t_junction_count,
        degenerate_triangle_count=degenerate_triangle_count,
        merged_coplanar_region_count=merged_coplanar_region_count,
        orientation_flip_count=orientation_flip_count,
        signed_volume_error=signed_volume_error,
        original_face_count=original_face_count,
        conditioned_face_count=conditioned_face_count,
        successful=successful,
        issues=issues_tuple,
        evidence_id=evidence_id,
    )


def _condition_arrays(
    points: np.ndarray,
    faces: np.ndarray,
    cell_tags: tuple[str, ...],
    policy: MeshConditioningPolicy,
    /,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], MeshConditioningEvidence]:
    original_face_count = faces.shape[0]
    normals, areas = _triangle_normals_and_areas(points, faces)
    keep_mask = areas > policy.degenerate_area_tolerance
    degenerate_count = int(np.sum(~keep_mask))
    if not np.any(keep_mask):
        ev = _build_evidence(
            open_boundary_edge_count=0,
            nonmanifold_edge_count=0,
            t_junction_count=0,
            degenerate_triangle_count=degenerate_count,
            merged_coplanar_region_count=0,
            orientation_flip_count=0,
            signed_volume_error=0.0,
            original_face_count=original_face_count,
            conditioned_face_count=0,
            successful=False,
            issues=["all triangles are degenerate under degenerate_area_tolerance"],
            policy_id=policy.policy_id,
        )
        return points, faces, cell_tags, ev

    work_faces = faces[keep_mask]
    work_tags = (
        tuple(
            tag for tag, keep in zip(cell_tags, keep_mask.tolist(), strict=True) if keep
        )
        if cell_tags
        else ()
    )
    records = _edge_records(work_faces)
    open_count = sum(len(inc) == 1 for inc in records.values())
    nonmanifold_count = sum(len(inc) > 2 for inc in records.values())
    t_junctions = _count_t_junctions(points, records, policy.contact_tolerance_m)

    issues: list[str] = []
    if nonmanifold_count > 0:
        issues.append(f"detected {nonmanifold_count} non-manifold edges")
    if policy.enforce_manifold_shell and open_count > 0:
        issues.append(f"detected {open_count} open boundary edges on manifold shell")
    if t_junctions > 0:
        issues.append(f"detected {t_junctions} T-junction vertex-edge incidences")

    orientation_flips = 0
    if nonmanifold_count == 0 and policy.repair_winding:
        work_faces, repair = _repair_orientations(
            points, work_faces, orient_closed_outward=True
        )
        orientation_flips = int(np.sum(repair.orientation_signs < 0))
        records = _edge_records(work_faces)

    vol_before = _closed_signed_volume(points, work_faces, records)
    normals, areas = _triangle_normals_and_areas(points, work_faces)
    regions = _coplanar_regions(
        work_faces, normals, records, policy.coplanar_angle_tolerance_rad, work_tags
    )
    merged_regions = sum(len(r) >= 2 for r in regions)
    conditioned_points, region_planes = _flatten_coplanar_vertices(
        points, work_faces, normals, areas, regions
    )

    out_faces_list: list[tuple[int, int, int]] = []
    out_tags_list: list[str] = []
    for r_idx, r_faces in enumerate(regions):
        unit_n, _offset = region_planes[r_idx]
        retri = (
            _try_retriangulate_region(
                conditioned_points,
                work_faces,
                r_faces,
                unit_n,
                policy.degenerate_area_tolerance,
            )
            if len(r_faces) >= 3
            else None
        )
        tag = work_tags[r_faces[0]] if work_tags else ""
        if retri is not None:
            out_faces_list.extend(retri)
            if work_tags:
                out_tags_list.extend([tag] * len(retri))
        else:
            for f_idx in r_faces:
                tri = work_faces[f_idx]
                out_faces_list.append((int(tri[0]), int(tri[1]), int(tri[2])))
                if work_tags:
                    out_tags_list.append(work_tags[f_idx])

    conditioned_faces = np.asarray(out_faces_list, dtype=np.int32)
    conditioned_points, conditioned_faces = _compact_vertices(
        conditioned_points, conditioned_faces
    )
    conditioned_records = _edge_records(conditioned_faces)
    vol_after = _closed_signed_volume(
        conditioned_points, conditioned_faces, conditioned_records
    )
    vol_error = abs(vol_after - vol_before)
    ev = _build_evidence(
        open_boundary_edge_count=open_count,
        nonmanifold_edge_count=nonmanifold_count,
        t_junction_count=t_junctions,
        degenerate_triangle_count=degenerate_count,
        merged_coplanar_region_count=merged_regions,
        orientation_flip_count=orientation_flips,
        signed_volume_error=vol_error,
        original_face_count=original_face_count,
        conditioned_face_count=conditioned_faces.shape[0],
        successful=(len(issues) == 0),
        issues=issues,
        policy_id=policy.policy_id,
    )
    return conditioned_points, conditioned_faces, tuple(out_tags_list), ev


@checked
def condition_triangles_for_wave_propagation(
    vertices: ArrayLike,
    triangles: ArrayLike,
    policy: MeshConditioningPolicy | None = None,
    /,
) -> tuple[np.ndarray, np.ndarray, MeshConditioningEvidence]:
    """Audit and condition a raw triangle soup before surface/wave preparation."""
    policy_ = MeshConditioningPolicy() if policy is None else policy
    pts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3:
        raise ValueError("vertices must have shape (n_vertices >= 3, 3).")
    if not np.all(np.isfinite(pts)):
        raise ValueError("vertices must be finite.")
    if (
        tris.ndim != 2
        or tris.shape[1] != 3
        or tris.shape[0] < 1
        or np.issubdtype(tris.dtype, np.bool_)
        or not np.issubdtype(tris.dtype, np.integer)
    ):
        raise ValueError("triangles must be an integer (n_triangles >= 1, 3) array.")
    if np.any(tris < 0) or np.any(tris >= pts.shape[0]):
        raise ValueError("triangles contains out-of-range vertex indices.")
    cond_pts, cond_tris, _tags, ev = _condition_arrays(
        pts, tris.astype(np.int32, copy=False), (), policy_
    )
    return cond_pts, cond_tris, ev


@checked
def condition_surface_for_wave_propagation(
    surface: SurfaceModel,
    policy: MeshConditioningPolicy | None = None,
    /,
) -> tuple[SurfaceModel, MeshConditioningEvidence]:
    """Audit and condition a ``SurfaceModel`` for high-frequency wave propagation."""
    policy_ = MeshConditioningPolicy() if policy is None else policy
    points = np.asarray(surface.mesh.coordinates, dtype=np.float64)
    faces = _triangle_faces(surface.mesh)
    cell_tags = surface.metadata.cell_tags
    conditioned_points, conditioned_faces, out_tags, ev = _condition_arrays(
        points, faces, cell_tags, policy_
    )
    if ev.nonmanifold_edge_count > 0 or ev.conditioned_face_count == 0:
        return surface, ev

    new_metadata = SurfaceMetadata(
        source_id=surface.metadata.source_id,
        source_revision=surface.metadata.source_revision,
        coordinate_contract=surface.metadata.coordinate_contract,
        provenance=(
            *surface.metadata.provenance,
            f"conditioned:wave-propagation:{policy_.policy_id[:12]}",
        ),
        cell_tags=out_tags if cell_tags else (),
    )
    try:
        conditioned_surface = SurfaceModel.from_triangles(
            conditioned_points,
            conditioned_faces,
            new_metadata,
            repair_orientation=policy_.repair_winding,
            orient_closed_outward=True,
        )
    except SurfacePreparationError as error:
        issues = [*ev.issues, str(error)]
        return surface, _build_evidence(
            open_boundary_edge_count=ev.open_boundary_edge_count,
            nonmanifold_edge_count=ev.nonmanifold_edge_count,
            t_junction_count=ev.t_junction_count,
            degenerate_triangle_count=ev.degenerate_triangle_count,
            merged_coplanar_region_count=ev.merged_coplanar_region_count,
            orientation_flip_count=ev.orientation_flip_count,
            signed_volume_error=ev.signed_volume_error,
            original_face_count=ev.original_face_count,
            conditioned_face_count=ev.conditioned_face_count,
            successful=False,
            issues=issues,
            policy_id=policy_.policy_id,
        )
    return conditioned_surface, ev


@checked
def extrude_footprint_surface(
    footprint_xy: ArrayLike,
    base_z: float,
    top_z: float,
    metadata: SurfaceMetadata,
    /,
) -> SurfaceModel:
    """Lift a 2D simple polygon footprint into a watertight outward-oriented prism."""
    poly = np.asarray(footprint_xy, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[0] < 3 or poly.shape[1] != 2:
        raise ValueError("footprint_xy must have shape (n_vertices >= 3, 2).")
    if not np.all(np.isfinite(poly)):
        raise ValueError("footprint_xy must contain finite coordinates.")
    z0 = finite_real_scalar(base_z, "base_z")
    z1 = finite_real_scalar(top_z, "top_z")
    if z1 <= z0:
        raise ValueError("top_z must be strictly greater than base_z.")

    # Ensure CCW footprint ordering in XY.
    signed_area = 0.0
    n = poly.shape[0]
    for i in range(n):
        j = (i + 1) % n
        signed_area += float(poly[i, 0] * poly[j, 1] - poly[j, 0] * poly[i, 1])
    if abs(signed_area) <= 1.0e-12:
        raise ValueError("footprint_xy must enclose positive area.")
    if signed_area < 0.0:
        poly = poly[::-1].copy()

    cap_tris = _ear_clip_polygon_2d(poly, list(range(n)))
    if cap_tris is None:
        raise ValueError("footprint_xy must be a simple non-self-intersecting polygon.")

    bottom = np.column_stack((poly, np.full((n,), z0, dtype=np.float64)))
    top = np.column_stack((poly, np.full((n,), z1, dtype=np.float64)))
    vertices = np.vstack((bottom, top))

    faces: list[tuple[int, int, int]] = []
    # Bottom cap (outward normal -z -> reversed winding).
    for a, b, c in cap_tris:
        faces.append((a, c, b))
    # Top cap (outward normal +z -> CCW winding).
    for a, b, c in cap_tris:
        faces.append((n + a, n + b, n + c))
    # Side walls (outward normals).
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j))
        faces.append((i, n + j, n + i))
    faces_arr = np.asarray(faces, dtype=np.int32)
    return SurfaceModel.from_triangles(
        vertices,
        faces_arr,
        metadata,
        repair_orientation=True,
        orient_closed_outward=True,
    )


__all__ = [
    "MeshConditioningEvidence",
    "MeshConditioningPolicy",
    "condition_surface_for_wave_propagation",
    "condition_triangles_for_wave_propagation",
    "extrude_footprint_surface",
]
