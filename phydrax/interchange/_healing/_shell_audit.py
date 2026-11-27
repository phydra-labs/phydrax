#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Curved multi-shell orientation, nesting parity, and self-intersection audit."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence

import numpy as np

from ..._meshcore import meshcore_available, NativeBrepSession
from ...geometry.brep._constructors import BRepTessellationPolicy
from ...geometry.brep._measure import brep_shell_volume_sign, BRepMeasureRefusal
from ...geometry.brep._model import BRepGeometry, BRepModel
from ...geometry.brep._patches import (
    AbstractSurfacePatch,
    ExactLineCurve,
    LineCurve,
    PlanePatch,
)
from .._cad_curves import (
    eval_curve_host,
    eval_surface_host,
    eval_surface_with_tangents_host,
)
from ._pcurve_recovery import _plane_frame_uv
from ._policy import (
    BRepHealingDefect,
    BRepHealingEntityRecord,
    BRepHealingFailure,
    BRepHealingPolicy,
)


_GL4_NODES = np.asarray(
    (
        0.069431844202973712,
        0.330009478207571867,
        0.669990521792428133,
        0.930568155797026288,
    ),
    dtype=np.float64,
)
_GL4_WEIGHTS = np.asarray(
    (
        0.173927422568726929,
        0.326072577431273071,
        0.326072577431273071,
        0.173927422568726929,
    ),
    dtype=np.float64,
)
_PROBE_RAY_DIRECTIONS: tuple[np.ndarray, ...] = tuple(
    arr / float(np.linalg.norm(arr))
    for arr in (
        np.asarray(
            (0.5773502691896257, 0.6180339887498949, 0.5335714223523482),
            dtype=np.float64,
        ),
        np.asarray(
            (-0.7310585786300049, 0.4142135623730951, 0.5421802979521984),
            dtype=np.float64,
        ),
        np.asarray(
            (0.31622776601683794, -0.816496580927726, 0.48304589153964794),
            dtype=np.float64,
        ),
    )
)

type _FaceMeshCache = dict[int, tuple[np.ndarray, np.ndarray, int]]


def _loop_uv_polyline(
    geometry: BRepGeometry, loop: Sequence[int], ranges: np.ndarray, /
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for coedge in loop:
        edge = geometry.coedge_edges[coedge]
        t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
        pcurve = geometry.pcurves[coedge]
        n_seg = 1 if isinstance(pcurve, (LineCurve, ExactLineCurve)) else 12
        ts = (
            np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
            if geometry.coedge_senses[coedge] > 0
            else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
        )
        uv = eval_curve_host(pcurve, ts).reshape((-1, 2))
        chunks.append(uv)
    return (
        np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float64)
    )


def _points_in_polygon_2d(
    xs: np.ndarray, ys: np.ndarray, poly: np.ndarray, /
) -> np.ndarray:
    """Vectorized even-odd ray-casting point-in-polygon test."""
    n = poly.shape[0]
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if n < 3 or x_arr.size == 0:
        return np.zeros(x_arr.shape, dtype=np.bool_)
    xi = poly[:, 0]
    yi = poly[:, 1]
    xj = np.roll(xi, 1)
    yj = np.roll(yi, 1)
    dy = yj - yi
    dx = xj - xi
    # Broadcast: (P, 1) against (1, N)
    xf = x_arr.reshape((-1, 1))
    yf = y_arr.reshape((-1, 1))
    yi_row = yi[None, :]
    yj_row = yj[None, :]
    straddle = (yi_row > yf) != (yj_row > yf)
    safe_dy = np.where(straddle, dy[None, :], 1.0)
    x_cross = dx[None, :] * (yf - yi_row) / safe_dy + xi[None, :]
    crossings = straddle & (xf < x_cross)
    inside = (np.sum(crossings, axis=1) & 1).astype(np.bool_)
    return inside.reshape(x_arr.shape)


def _points_inside_trimmed_uv(
    uv_pts: np.ndarray,
    outer_uv: np.ndarray,
    hole_uvs: Sequence[np.ndarray],
    /,
) -> np.ndarray:
    mask = _points_in_polygon_2d(uv_pts[:, 0], uv_pts[:, 1], outer_uv)
    for hole in hole_uvs:
        if np.any(mask):
            mask &= ~_points_in_polygon_2d(uv_pts[:, 0], uv_pts[:, 1], hole)
    return mask


def _point_in_polygon_2d(x: float, y: float, poly: np.ndarray, /) -> bool:
    return bool(
        _points_in_polygon_2d(
            np.asarray((x,), dtype=np.float64),
            np.asarray((y,), dtype=np.float64),
            poly,
        )[0]
    )


def _ear_clip_polygon_2d(poly: np.ndarray, /) -> np.ndarray:
    """Ear-clipping triangulation of a simple 2D polygon."""
    n = poly.shape[0]
    if n < 3:
        return np.zeros((0, 3), dtype=np.int32)
    area = 0.5 * float(
        np.sum(
            poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
        )
    )
    order = list(range(n)) if area >= 0.0 else list(reversed(range(n)))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = n * n + 8
    while len(order) > 3 and guard < max_iters:
        guard += 1
        clipped = False
        m = len(order)
        for k in range(m):
            i_prev = order[(k - 1) % m]
            i_curr = order[k]
            i_next = order[(k + 1) % m]
            a, b, c = poly[i_prev], poly[i_curr], poly[i_next]
            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1.0e-15:
                continue
            has_inside = False
            for other in order:
                if other in (i_prev, i_curr, i_next):
                    continue
                p = poly[other]
                c1 = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                c2 = float((c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]))
                c3 = float((a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]))
                if c1 >= -1.0e-12 and c2 >= -1.0e-12 and c3 >= -1.0e-12:
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_curr, i_next))
                order.pop(k)
                clipped = True
                break
        if not clipped:
            break
    if len(order) >= 3:
        for k in range(1, len(order) - 1):
            tris.append((order[0], order[k], order[k + 1]))
    arr = np.asarray(tris, dtype=np.int32)
    if area < 0.0 and arr.shape[0] > 0:
        arr = arr[:, ::-1].copy()
    return arr


def _sample_face_triangles(
    patch: AbstractSurfacePatch,
    geometry: BRepGeometry,
    face_idx: int,
    face_orient: int,
    /,
    *,
    grid_n: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one B-Rep face in 3D for orientation/ray-parity or mesh handoff."""
    loops = geometry.face_loops[face_idx]
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    if isinstance(patch, PlanePatch) and len(loops) == 1:
        ring_pts: list[np.ndarray] = []
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            cidx = geometry.edge_curves[edge]
            if cidx < 0:
                continue
            curve = geometry.curves[cidx]
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            n_seg = 1 if isinstance(curve, (LineCurve, ExactLineCurve)) else 12
            ts = (
                np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
                if geometry.coedge_senses[coedge] > 0
                else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
            )
            ring_pts.append(eval_curve_host(curve, ts).reshape((-1, 3)))
        if ring_pts:
            poly3 = np.concatenate(ring_pts, axis=0)
            uv, _ = _plane_frame_uv(patch, poly3)
            tris = _ear_clip_polygon_2d(uv)
            if face_orient < 0 and tris.shape[0] > 0:
                tris = tris[:, ::-1].copy()
            return poly3, tris

    outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
    hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
    if outer_uv.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    u_min, v_min = float(np.min(outer_uv[:, 0])), float(np.min(outer_uv[:, 1]))
    u_max, v_max = float(np.max(outer_uv[:, 0])), float(np.max(outer_uv[:, 1]))
    us = np.linspace(u_min, u_max, grid_n + 1, dtype=np.float64)
    vs = np.linspace(v_min, v_max, grid_n + 1, dtype=np.float64)
    u_mids = 0.5 * (us[:-1] + us[1:])
    v_mids = 0.5 * (vs[:-1] + vs[1:])
    um, vm = np.meshgrid(u_mids, v_mids, indexing="ij")
    mid_uv = np.stack((um.ravel(), vm.ravel()), axis=1)
    cell_mask = _points_inside_trimmed_uv(mid_uv, outer_uv, hole_uvs).reshape(
        (grid_n, grid_n)
    )
    if not np.any(cell_mask):
        pts_poly = eval_surface_host(patch, outer_uv).reshape((-1, 3))
        tris = _ear_clip_polygon_2d(outer_uv)
        if face_orient < 0 and tris.shape[0] > 0:
            tris = tris[:, ::-1].copy()
        return pts_poly, tris

    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_grid = np.stack((uu.ravel(), vv.ravel()), axis=1)
    pts3 = eval_surface_host(patch, uv_grid).reshape((-1, 3))
    stride = grid_n + 1
    ii, jj = np.nonzero(cell_mask)
    i00 = ii * stride + jj
    i10 = (ii + 1) * stride + jj
    i11 = (ii + 1) * stride + (jj + 1)
    i01 = ii * stride + (jj + 1)
    if face_orient >= 0:
        t1 = np.stack((i00, i10, i11), axis=1)
        t2 = np.stack((i00, i11, i01), axis=1)
    else:
        t1 = np.stack((i00, i11, i10), axis=1)
        t2 = np.stack((i00, i01, i11), axis=1)
    tris_arr = np.concatenate((t1, t2), axis=0).astype(np.int32, copy=False)
    return pts3, tris_arr


def _ray_triangle_hits(
    origin: np.ndarray,
    direction: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    /,
) -> int:
    """Count Möller–Trumbore forward ray intersections for nesting parity."""
    if triangles.shape[0] == 0:
        return 0
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction[None, :], e2)
    a = np.sum(e1 * h, axis=-1)
    valid = np.abs(a) > 1.0e-15
    if not np.any(valid):
        return 0
    inv_a = np.zeros_like(a)
    inv_a[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = inv_a * np.sum(s * h, axis=-1)
    q = np.cross(s, e1)
    v = inv_a * (q @ direction)
    t = inv_a * np.sum(e2 * q, axis=-1)
    hits = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1.0e-12)
    return int(np.sum(hits))


def _is_axis_aligned_rect(
    poly: np.ndarray, u0: float, u1: float, v0: float, v1: float, /
) -> bool:
    if poly.shape[0] != 4:
        return False
    tol = 1.0e-7 * max(1.0, abs(u1 - u0), abs(v1 - v0))
    return bool(
        np.all((np.abs(poly[:, 0] - u0) <= tol) | (np.abs(poly[:, 0] - u1) <= tol))
        and np.all((np.abs(poly[:, 1] - v0) <= tol) | (np.abs(poly[:, 1] - v1) <= tol))
    )


def _shell_signed_volume_quadrature(
    model: BRepModel,
    shell_idx: int,
    shell_orientations: Sequence[int],
    /,
) -> float:
    """Divergence-theorem signed volume of a general curved/planar shell."""
    geometry = model.geometry
    faces = geometry.shell_faces[shell_idx]
    bounds = np.asarray(model.parameter_bounds, dtype=np.float64)
    model_orients = np.asarray(model.orientation, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    ref = np.mean(np.asarray(geometry.vertex_points, dtype=np.float64), axis=0)
    total_vol = 0.0

    for face_idx, sh_sign in zip(faces, shell_orientations, strict=True):
        eff = 1 if (int(model_orients[face_idx]) * int(sh_sign)) >= 0 else -1
        patch = model.patches[face_idx]
        if isinstance(patch, PlanePatch):
            pts, tris = _sample_face_triangles(patch, geometry, face_idx, eff)
            if tris.shape[0] > 0:
                a = pts[tris[:, 0]] - ref[None, :]
                b = pts[tris[:, 1]] - ref[None, :]
                c = pts[tris[:, 2]] - ref[None, :]
                total_vol += float(np.sum(a * np.cross(b, c))) / 6.0
            continue

        loops = geometry.face_loops[face_idx]
        outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
        hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
        u0, v0 = float(bounds[face_idx, 0, 0]), float(bounds[face_idx, 0, 1])
        u1, v1 = float(bounds[face_idx, 1, 0]), float(bounds[face_idx, 1, 1])
        n_sub = 6
        hu = (u1 - u0) / n_sub
        hv = (v1 - v0) / n_sub
        u_pts = (
            u0 + (np.arange(n_sub, dtype=np.float64)[:, None] + _GL4_NODES[None, :]) * hu
        ).ravel()
        v_pts = (
            v0 + (np.arange(n_sub, dtype=np.float64)[:, None] + _GL4_NODES[None, :]) * hv
        ).ravel()
        u_w = np.tile(_GL4_WEIGHTS * hu, n_sub)
        v_w = np.tile(_GL4_WEIGHTS * hv, n_sub)
        uu, vv = np.meshgrid(u_pts, v_pts, indexing="ij")
        ww = (u_w[:, None] * v_w[None, :]).ravel()
        uv_all = np.stack((uu.ravel(), vv.ravel()), axis=1)
        if len(loops) > 1 or not _is_axis_aligned_rect(outer_uv, u0, u1, v0, v1):
            mask = _points_inside_trimmed_uv(uv_all, outer_uv, hole_uvs)
            uv_all = uv_all[mask]
            ww = ww[mask]
        if uv_all.shape[0] == 0:
            continue
        pts, d_du, d_dv = eval_surface_with_tangents_host(patch, uv_all)
        cross_n = np.cross(d_du, d_dv)
        face_flux = float(np.sum(ww * np.sum((pts - ref[None, :]) * cross_n, axis=-1)))
        total_vol += (float(eff) / 3.0) * face_flux
    return total_vol


def _shell_volume_sign_general(
    model: BRepModel,
    shell_idx: int,
    shell_orientations: Sequence[int],
    /,
) -> int:
    """Compute signed volume sign via fast host quadrature with exact fallback."""
    vol = _shell_signed_volume_quadrature(model, shell_idx, shell_orientations)
    if abs(vol) > 1.0e-12:
        return 1 if vol > 0.0 else -1
    if tuple(shell_orientations) == model.geometry.shell_orientations[shell_idx]:
        try:
            sign = brep_shell_volume_sign(model, shell_idx)
            if sign in (-1, 1):
                return sign
        except (BRepMeasureRefusal, NotImplementedError, ValueError):
            pass
    if abs(vol) <= 1.0e-15:
        return 0
    return 1 if vol > 0.0 else -1


def _point_to_segments_min_distance(pt: np.ndarray, segs: np.ndarray, /) -> float:
    """Minimum Euclidean distance from ``pt`` to 3D line segments ``(M, 2, 3)``."""
    if segs.shape[0] == 0:
        return float("inf")
    a = segs[:, 0, :]
    ab = segs[:, 1, :] - a
    ab_sq = np.sum(ab * ab, axis=-1)
    ap = pt[None, :] - a
    denom = np.where(ab_sq > 0.0, ab_sq, 1.0)
    proj = np.clip(np.sum(ap * ab, axis=-1) / denom, 0.0, 1.0)
    proj = np.where(ab_sq > 0.0, proj, 0.0)
    closest = a + proj[:, None] * ab
    dists = np.linalg.norm(pt[None, :] - closest, axis=1)
    return float(np.min(dists))


def _sample_face_interior_triangles_and_boundary(
    patch: AbstractSurfacePatch,
    geometry: BRepGeometry,
    face_idx: int,
    face_orient: int,
    /,
    *,
    grid_n: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Sample interior triangles and 3D boundary segments without protruding past trims."""
    loops = geometry.face_loops[face_idx]
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    if isinstance(patch, PlanePatch) and len(loops) == 1:
        ring_pts: list[np.ndarray] = []
        all_lines = True
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            cidx = geometry.edge_curves[edge]
            if cidx < 0:
                continue
            curve = geometry.curves[cidx]
            is_line = isinstance(curve, (LineCurve, ExactLineCurve))
            all_lines = all_lines and is_line
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            n_seg = 1 if is_line else 12
            ts = (
                np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
                if geometry.coedge_senses[coedge] > 0
                else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
            )
            ring_pts.append(eval_curve_host(curve, ts).reshape((-1, 3)))
        if ring_pts:
            poly3 = np.concatenate(ring_pts, axis=0)
            uv, _ = _plane_frame_uv(patch, poly3)
            tris = _ear_clip_polygon_2d(uv)
            if face_orient < 0 and tris.shape[0] > 0:
                tris = tris[:, ::-1].copy()
            bnd = np.stack((poly3, np.roll(poly3, -1, axis=0)), axis=1)
            seg_max = (
                float(np.max(np.linalg.norm(bnd[:, 1] - bnd[:, 0], axis=1)))
                if bnd.shape[0] > 0
                else 0.0
            )
            return poly3, tris, bnd, all_lines, 0.0 if all_lines else 0.05 * seg_max

    outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
    hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
    if outer_uv.shape[0] < 3:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            np.zeros((0, 2, 3), dtype=np.float64),
            False,
            0.0,
        )
    bnd_chunks: list[np.ndarray] = []
    for uv_loop in (outer_uv, *hole_uvs):
        if uv_loop.shape[0] >= 2:
            p3 = eval_surface_host(patch, uv_loop).reshape((-1, 3))
            bnd_chunks.append(np.stack((p3, np.roll(p3, -1, axis=0)), axis=1))
    bnd_segs = (
        np.concatenate(bnd_chunks, axis=0)
        if bnd_chunks
        else np.zeros((0, 2, 3), dtype=np.float64)
    )
    u_min, v_min = float(np.min(outer_uv[:, 0])), float(np.min(outer_uv[:, 1]))
    u_max, v_max = float(np.max(outer_uv[:, 0])), float(np.max(outer_uv[:, 1]))
    us = np.linspace(u_min, u_max, grid_n + 1, dtype=np.float64)
    vs = np.linspace(v_min, v_max, grid_n + 1, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_grid = np.stack((uu.ravel(), vv.ravel()), axis=1)
    inside_corner = _points_inside_trimmed_uv(uv_grid, outer_uv, hole_uvs).reshape(
        (grid_n + 1, grid_n + 1)
    )
    all_corners = (
        inside_corner[:-1, :-1]
        & inside_corner[1:, :-1]
        & inside_corner[1:, 1:]
        & inside_corner[:-1, 1:]
    )
    if not np.any(all_corners):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            bnd_segs,
            isinstance(patch, PlanePatch),
            0.0,
        )
    u_mids = 0.5 * (us[:-1] + us[1:])
    v_mids = 0.5 * (vs[:-1] + vs[1:])
    um, vm = np.meshgrid(u_mids, v_mids, indexing="ij")
    mid_uv = np.stack((um.ravel(), vm.ravel()), axis=1)
    inside_mid = _points_inside_trimmed_uv(mid_uv, outer_uv, hole_uvs).reshape(
        (grid_n, grid_n)
    )
    cell_mask = all_corners & inside_mid
    if not np.any(cell_mask):
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            bnd_segs,
            isinstance(patch, PlanePatch),
            0.0,
        )
    pts3 = eval_surface_host(patch, uv_grid).reshape((-1, 3))
    stride = grid_n + 1
    ii, jj = np.nonzero(cell_mask)
    i00 = ii * stride + jj
    i10 = (ii + 1) * stride + jj
    i11 = (ii + 1) * stride + (jj + 1)
    i01 = ii * stride + (jj + 1)
    max_diag = float(np.max(np.linalg.norm(pts3[i11] - pts3[i00], axis=1)))
    if face_orient >= 0:
        t1 = np.stack((i00, i10, i11), axis=1)
        t2 = np.stack((i00, i11, i01), axis=1)
    else:
        t1 = np.stack((i00, i11, i10), axis=1)
        t2 = np.stack((i00, i01, i11), axis=1)
    tris_arr = np.concatenate((t1, t2), axis=0).astype(np.int32, copy=False)
    chord_margin = 0.0 if isinstance(patch, PlanePatch) else 0.1 * max_diag
    return pts3, tris_arr, bnd_segs, isinstance(patch, PlanePatch), chord_margin


def _triangles_strictly_cross(
    verts_a: np.ndarray,
    tris_a: np.ndarray,
    bnd_a: np.ndarray,
    verts_b: np.ndarray,
    tris_b: np.ndarray,
    bnd_b: np.ndarray,
    coord_tol: float,
    interior_margin: float,
    require_away_from_a_boundary: bool,
    /,
) -> bool:
    """Detect whether any segment of ``tris_a`` pierces the strict interior of face ``b``."""
    if tris_a.shape[0] == 0 or tris_b.shape[0] == 0:
        return False
    eps = 1.0e-7
    v0 = verts_b[tris_b[:, 0]]
    v1 = verts_b[tris_b[:, 1]]
    v2 = verts_b[tris_b[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    tri_b_min = np.minimum(np.minimum(v0, v1), v2) - coord_tol
    tri_b_max = np.maximum(np.maximum(v0, v1), v2) + coord_tol

    for tri in tris_a:
        p_tri = verts_a[tri]
        t_min = np.min(p_tri, axis=0)
        t_max = np.max(p_tri, axis=0)
        cand_mask = np.all(tri_b_max >= t_min[None, :], axis=1) & np.all(
            tri_b_min <= t_max[None, :], axis=1
        )
        if not np.any(cand_mask):
            continue
        c_v0 = v0[cand_mask]
        c_e1 = e1[cand_mask]
        c_e2 = e2[cand_mask]
        for ia, ib in ((0, 1), (1, 2), (2, 0)):
            orig = p_tri[ia]
            seg = p_tri[ib] - orig
            seg_len = float(np.linalg.norm(seg))
            if seg_len <= coord_tol:
                continue
            h = np.cross(seg[None, :], c_e2)
            det = np.sum(c_e1 * h, axis=-1)
            valid = np.abs(det) > 1.0e-12 * seg_len
            if not np.any(valid):
                continue
            inv_det = np.zeros_like(det)
            inv_det[valid] = 1.0 / det[valid]
            s = orig[None, :] - c_v0
            u = inv_det * np.sum(s * h, axis=-1)
            q = np.cross(s, c_e1)
            v = inv_det * (q @ seg)
            t = inv_det * np.sum(c_e2 * q, axis=-1)
            hits = (
                valid
                & (u >= -eps)
                & (v >= -eps)
                & (u + v <= 1.0 + eps)
                & (t > eps)
                & (t < 1.0 - eps)
            )
            if np.any(hits):
                hit_pts = orig[None, :] + t[hits, None] * seg[None, :]
                for hp in hit_pts:
                    if (
                        float(np.linalg.norm(hp - p_tri[ia])) <= coord_tol
                        or float(np.linalg.norm(hp - p_tri[ib])) <= coord_tol
                    ):
                        continue
                    if _point_to_segments_min_distance(hp, bnd_b) <= interior_margin:
                        continue
                    if (
                        require_away_from_a_boundary
                        and _point_to_segments_min_distance(hp, bnd_a) <= interior_margin
                    ):
                        continue
                    return True
    return False


def _audit_shell_manifoldness(
    model: BRepModel,
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    face_labels: Sequence[str],
    originally_closed_shells: bool,
    /,
) -> None:
    geometry = model.geometry
    n_faces = len(model.patches)
    solid_shell_set = {sh for solid in geometry.solid_shells for sh in solid}
    require_closed_all = (
        policy.stitch_gapped_topology
        or policy.cap_missing_faces
        or originally_closed_shells
    )
    shell_groups: list[tuple[int, tuple[int, ...]]] = (
        [(sh_idx, faces) for sh_idx, faces in enumerate(geometry.shell_faces)]
        if geometry.shell_faces
        else [(-1, tuple(range(n_faces)))]
    )
    for sh_idx, faces in shell_groups:
        edge_inc: dict[int, int] = defaultdict(int)
        for fi in faces:
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] < 0:
                        continue
                    edge_inc[edge] += 1
        sh_label = (
            shell_labels[sh_idx]
            if 0 <= sh_idx < len(shell_labels)
            else (
                face_labels[faces[0]]
                if faces and faces[0] < len(face_labels)
                else f"shell:{sh_idx}"
            )
        )
        non_manifold = [e for e, cnt in sorted(edge_inc.items()) if cnt >= 3]
        if non_manifold:
            defect = BRepHealingDefect(
                sh_label,
                "irrecoverable-topology",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} contains {len(non_manifold)} non-manifold edge(s) "
                "with >=3 incident coedges.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)
        open_edges = [e for e, cnt in sorted(edge_inc.items()) if cnt == 1]
        if open_edges and (sh_idx in solid_shell_set or require_closed_all):
            defect = BRepHealingDefect(
                sh_label,
                "open-edge",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} is not watertight ({len(open_edges)} open boundary edge(s)).",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)


def _candidate_face_pairs(
    mins: np.ndarray,
    maxs: np.ndarray,
    has_tris: np.ndarray,
    coord_tol: float,
    /,
) -> list[tuple[int, int]]:
    n_faces = mins.shape[0]
    active = np.nonzero(has_tris)[0]
    if active.shape[0] < 2:
        return []
    if meshcore_available() and n_faces >= 16:
        bboxes = np.empty((n_faces, 6), dtype=np.float64)
        bboxes[:, :3] = mins
        bboxes[:, 3:] = maxs
        # Place empty faces far away so BVH does not pair them.
        empty_idx = np.nonzero(~has_tris)[0]
        if empty_idx.shape[0] > 0:
            bboxes[empty_idx, :3] = 1.0e100
            bboxes[empty_idx, 3:] = 1.0e100
        with NativeBrepSession.from_face_bboxes(bboxes) as bvh_session:
            pairs = bvh_session.broad_phase_pairs(tolerance=coord_tol)
        return [
            (int(fa), int(fb))
            for fa, fb in pairs.tolist()
            if fa < fb and bool(has_tris[fa]) and bool(has_tris[fb])
        ]
    out: list[tuple[int, int]] = []
    for pos_a in range(active.shape[0]):
        fa = int(active[pos_a])
        min_a = mins[fa]
        max_a = maxs[fa]
        for pos_b in range(pos_a + 1, active.shape[0]):
            fb = int(active[pos_b])
            if np.any(max_a < mins[fb] - coord_tol) or np.any(
                maxs[fb] < min_a - coord_tol
            ):
                continue
            out.append((fa, fb))
    return out


def _audit_model_shells_and_self_intersection(
    model: BRepModel,
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    face_labels: Sequence[str],
    originally_closed_shells: bool,
    /,
) -> _FaceMeshCache:
    """Refuse non-manifold edges, unexpected open shells, and strict self-intersections.

    Returns cached face meshes ``face_idx -> (pts, tris, eff_orient)`` for reuse by
    multi-shell orientation.
    """
    geometry = model.geometry
    n_faces = len(model.patches)
    if n_faces == 0:
        return {}
    _audit_shell_manifoldness(
        model, policy, shell_labels, face_labels, originally_closed_shells
    )

    model_orients = np.asarray(model.orientation, dtype=np.float64)
    coord_tol = max(1.0e-7 * max(1.0, float(model.report.curve_surface_scale)), 1.0e-9)
    face_edges: list[set[int]] = []
    face_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]] = []
    mins = np.zeros((n_faces, 3), dtype=np.float64)
    maxs = np.zeros((n_faces, 3), dtype=np.float64)
    has_tris = np.zeros((n_faces,), dtype=np.bool_)
    mesh_cache: _FaceMeshCache = {}

    for fi in range(n_faces):
        f_edges: set[int] = set()
        for loop in geometry.face_loops[fi]:
            for coedge in loop:
                f_edges.add(geometry.coedge_edges[coedge])
        face_edges.append(f_edges)
        eff = 1 if int(model_orients[fi]) >= 0 else -1
        pts, tris, bnd, is_exact_planar, chord_margin = (
            _sample_face_interior_triangles_and_boundary(
                model.patches[fi], geometry, fi, eff, grid_n=6
            )
        )
        if pts.shape[0] > 0 and tris.shape[0] > 0:
            mins[fi] = np.min(pts, axis=0)
            maxs[fi] = np.max(pts, axis=0)
            has_tris[fi] = True
            face_meshes.append((pts, tris, bnd, is_exact_planar, chord_margin))
            mesh_cache[fi] = (pts, tris, eff)
        else:
            face_meshes.append(
                (
                    np.zeros((0, 3), dtype=np.float64),
                    np.zeros((0, 3), dtype=np.int32),
                    bnd,
                    is_exact_planar,
                    chord_margin,
                )
            )

    for fa, fb in _candidate_face_pairs(mins, maxs, has_tris, coord_tol):
        pts_a, tris_a, bnd_a, exact_a, margin_a = face_meshes[fa]
        pts_b, tris_b, bnd_b, exact_b, margin_b = face_meshes[fb]
        both_exact_planar = exact_a and exact_b
        if not both_exact_planar and not face_edges[fa].isdisjoint(face_edges[fb]):
            continue
        pair_margin = max(coord_tol, margin_a, margin_b)
        if _triangles_strictly_cross(
            pts_a,
            tris_a,
            bnd_a,
            pts_b,
            tris_b,
            bnd_b,
            coord_tol,
            pair_margin,
            not both_exact_planar,
        ) or _triangles_strictly_cross(
            pts_b,
            tris_b,
            bnd_b,
            pts_a,
            tris_a,
            bnd_a,
            coord_tol,
            pair_margin,
            not both_exact_planar,
        ):
            fa_label = face_labels[fa] if fa < len(face_labels) else f"face:{fa}"
            fb_label = face_labels[fb] if fb < len(face_labels) else f"face:{fb}"
            defect = BRepHealingDefect(
                fa_label,
                "irrecoverable-topology",
                float("inf"),
                policy.max_healing_tolerance,
                f"Self-intersecting shell detected between {fa_label} and {fb_label}.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=fa_label)
    return mesh_cache


def _coorient_shell_faces(
    geometry: BRepGeometry,
    model_orients: np.ndarray,
    new_shell_orients: list[list[int]],
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    /,
) -> tuple[list[bool], bool]:
    n_shells = len(geometry.shell_faces)
    shell_closed: list[bool] = []
    changed = False
    for sh_idx in range(n_shells):
        faces = geometry.shell_faces[sh_idx]
        orients = new_shell_orients[sh_idx]
        edge_inc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for pos, fi in enumerate(faces):
            f_sign = 1 if int(model_orients[fi]) >= 0 else -1
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] < 0:
                        continue
                    edge_inc[edge].append(
                        (pos, orients[pos] * f_sign * geometry.coedge_senses[coedge])
                    )
        sh_label = (
            shell_labels[sh_idx] if sh_idx < len(shell_labels) else f"shell:{sh_idx}"
        )
        if any(len(v) >= 3 for v in edge_inc.values()):
            defect = BRepHealingDefect(
                sh_label,
                "shell-orientation-unresolved",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} contains non-manifold edges and cannot be oriented.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)
        is_closed = bool(edge_inc) and all(len(v) == 2 for v in edge_inc.values())
        shell_closed.append(is_closed)
        if not policy.orient_general_shells or not faces:
            continue
        adj: list[list[tuple[int, int]]] = [[] for _ in range(len(faces))]
        for uses in edge_inc.values():
            if len(uses) == 2 and uses[0][0] != uses[1][0]:
                p0, s0 = uses[0]
                p1, s1 = uses[1]
                rel = 1 if s0 != s1 else -1
                adj[p0].append((p1, rel))
                adj[p1].append((p0, rel))
            elif len(uses) == 2 and uses[0][0] == uses[1][0] and uses[0][1] == uses[1][1]:
                defect = BRepHealingDefect(
                    sh_label,
                    "shell-orientation-unresolved",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Shell {sh_label} has a non-orientable same-sense self-seam.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=sh_label
                )
        marks = [0] * len(faces)
        for seed in range(len(faces)):
            if marks[seed] != 0:
                continue
            marks[seed] = 1
            queue: deque[int] = deque([seed])
            comp_nodes: list[int] = []
            while queue:
                cur = queue.popleft()
                comp_nodes.append(cur)
                for nb, rel in adj[cur]:
                    expected = marks[cur] * rel
                    if marks[nb] == 0:
                        marks[nb] = expected
                        queue.append(nb)
                    elif marks[nb] != expected:
                        defect = BRepHealingDefect(
                            sh_label,
                            "shell-orientation-unresolved",
                            float("inf"),
                            policy.max_healing_tolerance,
                            f"Shell {sh_label} is non-orientable (Möbius orientation parity conflict).",
                        )
                        raise BRepHealingFailure(
                            defect.message, defects=(defect,), entity=sh_label
                        )
            pos_count = sum(1 for node in comp_nodes if marks[node] > 0)
            majority = 1 if pos_count >= len(comp_nodes) - pos_count else -1
            for node in comp_nodes:
                if marks[node] != majority:
                    orients[node] = -orients[node]
                    changed = True
    return shell_closed, changed


def _compute_shell_nesting(
    model: BRepModel,
    new_shell_orients: Sequence[Sequence[int]],
    shell_closed: Sequence[bool],
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    face_mesh_cache: _FaceMeshCache | None,
    /,
) -> tuple[list[int], dict[int, list[int]]]:
    geometry = model.geometry
    n_shells = len(geometry.shell_faces)
    depths = [0] * n_shells
    containers: dict[int, list[int]] = defaultdict(list)
    if n_shells < 2:
        return depths, containers

    model_orients = np.asarray(model.orientation, dtype=np.float64)
    shell_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    shell_sample_sets: list[list[np.ndarray]] = []
    for sh_idx in range(n_shells):
        verts_list: list[np.ndarray] = []
        tris_list: list[np.ndarray] = []
        offset = 0
        for fi, sh_s in zip(
            geometry.shell_faces[sh_idx], new_shell_orients[sh_idx], strict=True
        ):
            eff = 1 if (int(model_orients[fi]) * int(sh_s)) >= 0 else -1
            cached = face_mesh_cache.get(fi) if face_mesh_cache is not None else None
            if cached is not None and cached[1].shape[0] > 0:
                f_pts, f_tris, cached_eff = cached
                if cached_eff != eff:
                    f_tris = f_tris[:, ::-1].copy()
            else:
                f_pts, f_tris = _sample_face_triangles(
                    model.patches[fi], geometry, fi, eff, grid_n=8
                )
            if f_pts.shape[0] > 0 and f_tris.shape[0] > 0:
                verts_list.append(f_pts)
                tris_list.append(f_tris + offset)
                offset += f_pts.shape[0]
        if verts_list and tris_list:
            s_pts = np.concatenate(verts_list, axis=0)
            s_tris = np.concatenate(tris_list, axis=0)
            bmin = np.min(s_pts, axis=0)
            bmax = np.max(s_pts, axis=0)
            m = s_tris.shape[0]
            picks = sorted({0, m // 4, m // 2, (3 * m) // 4, m - 1})
            samples = [
                (s_pts[s_tris[k, 0]] + s_pts[s_tris[k, 1]] + s_pts[s_tris[k, 2]]) / 3.0
                for k in picks
            ]
            shell_meshes.append((s_pts, s_tris, bmin, bmax))
            shell_sample_sets.append(samples)
        else:
            shell_meshes.append(
                (
                    np.zeros((0, 3), dtype=np.float64),
                    np.zeros((0, 3), dtype=np.int32),
                    np.zeros(3, dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                )
            )
            shell_sample_sets.append([])

    for i in range(n_shells):
        if not shell_closed[i] or not shell_sample_sets[i]:
            continue
        _, _, bmin_i, bmax_i = shell_meshes[i]
        for j in range(n_shells):
            if i == j or not shell_closed[j]:
                continue
            pts_j, tris_j, bmin_j, bmax_j = shell_meshes[j]
            if tris_j.shape[0] == 0:
                continue
            margin = 1.0e-7 * max(1.0, float(np.linalg.norm(bmax_j - bmin_j)))
            if np.any(bmin_i < bmin_j - margin) or np.any(bmax_i > bmax_j + margin):
                continue
            inside_samples = 0
            outside_samples = 0
            for p_i in shell_sample_sets[i]:
                votes = sum(
                    1
                    for d in _PROBE_RAY_DIRECTIONS
                    if _ray_triangle_hits(p_i, d, pts_j, tris_j) % 2 == 1
                )
                if votes >= 2:
                    inside_samples += 1
                else:
                    outside_samples += 1
            if inside_samples > 0 and outside_samples > 0:
                sh_label = shell_labels[i] if i < len(shell_labels) else f"shell:{i}"
                defect = BRepHealingDefect(
                    sh_label,
                    "irrecoverable-topology",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Shell {sh_label} partially intersects shell:{j}; nesting parity is inconsistent.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=sh_label
                )
            if inside_samples == len(shell_sample_sets[i]):
                depths[i] += 1
                containers[i].append(j)
    return depths, containers


def _orient_general_shells_on_model(
    model: BRepModel,
    policy: BRepHealingPolicy,
    shell_labels: Sequence[str],
    records: list[BRepHealingEntityRecord],
    /,
    *,
    face_mesh_cache: _FaceMeshCache | None = None,
) -> tuple[BRepModel, int]:
    """Coorient faces by manifold edge-BFS and orient curved multi-shells & cavities."""
    if not (policy.orient_general_shells or policy.reverse_inverted_shells):
        return model, 0
    geometry = model.geometry
    n_shells = len(geometry.shell_faces)
    if n_shells == 0:
        return model, 0

    model_orients = np.asarray(model.orientation, dtype=np.float64)
    new_shell_orients: list[list[int]] = [
        list(orients) for orients in geometry.shell_orientations
    ]
    shell_closed, changed = _coorient_shell_faces(
        geometry, model_orients, new_shell_orients, policy, shell_labels
    )

    vol_signs: list[int] = [0] * n_shells
    for sh_idx in range(n_shells):
        if shell_closed[sh_idx]:
            vol_signs[sh_idx] = _shell_volume_sign_general(
                model, sh_idx, new_shell_orients[sh_idx]
            )
            if vol_signs[sh_idx] == 0:
                sh_label = (
                    shell_labels[sh_idx]
                    if sh_idx < len(shell_labels)
                    else f"shell:{sh_idx}"
                )
                defect = BRepHealingDefect(
                    sh_label,
                    "shell-orientation-unresolved",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Closed shell {sh_label} has zero or indeterminate signed volume.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=sh_label
                )

    depths, containers = _compute_shell_nesting(
        model, new_shell_orients, shell_closed, policy, shell_labels, face_mesh_cache
    )
    shells_flipped = 0
    for sh_idx in range(n_shells):
        if not shell_closed[sh_idx]:
            continue
        expected_sign = 1 if depths[sh_idx] % 2 == 0 else -1
        if vol_signs[sh_idx] != expected_sign:
            new_shell_orients[sh_idx] = [-s for s in new_shell_orients[sh_idx]]
            shells_flipped += 1
            changed = True
            label = (
                shell_labels[sh_idx] if sh_idx < len(shell_labels) else f"shell:{sh_idx}"
            )
            records.append(
                BRepHealingEntityRecord(
                    label,
                    f"shell:{sh_idx}",
                    "shell",
                    "shell-oriented",
                    0.0,
                    f"Flipped shell orientation (nesting depth={depths[sh_idx]}, "
                    f"expected_sign={expected_sign}).",
                )
            )

    new_solid_shells = geometry.solid_shells
    if policy.orient_general_shells and n_shells >= 2 and all(shell_closed):
        outer_shells = [s for s in range(n_shells) if depths[s] % 2 == 0]
        grouped: dict[int, list[int]] = {outer: [outer] for outer in outer_shells}
        for sh_idx in range(n_shells):
            if depths[sh_idx] % 2 == 1:
                parents = [
                    p for p in containers[sh_idx] if depths[p] == depths[sh_idx] - 1
                ]
                if len(parents) == 1 and parents[0] in grouped:
                    grouped[parents[0]].append(sh_idx)
        proposed_solids = tuple(tuple(grouped[o]) for o in outer_shells)
        if (
            proposed_solids != geometry.solid_shells
            and sum(len(g) for g in proposed_solids) == n_shells
        ):
            new_solid_shells = proposed_solids
            changed = True

    if not changed:
        return model, 0

    new_geometry = BRepGeometry(
        vertex_points=geometry.vertex_points,
        vertex_exact_points=geometry.vertex_exact_points,
        vertex_roots=geometry.vertex_roots,
        edge_endpoint_roots=geometry.edge_endpoint_roots,
        coedge_endpoint_roots=geometry.coedge_endpoint_roots,
        edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
        edge_face_gap_bounds=geometry.edge_face_gap_bounds,
        curves=geometry.curves,
        edge_curves=geometry.edge_curves,
        edge_ranges=geometry.edge_ranges,
        edge_vertices=geometry.edge_vertices,
        pcurves=geometry.pcurves,
        coedge_edges=geometry.coedge_edges,
        coedge_senses=geometry.coedge_senses,
        face_loops=geometry.face_loops,
        shell_faces=geometry.shell_faces,
        shell_orientations=tuple(tuple(row) for row in new_shell_orients),
        solid_shells=new_solid_shells,
        assembly_graph=(
            geometry.assembly_graph
            if len(new_solid_shells) == len(geometry.solid_shells)
            else None
        ),
    )
    tessellation = (
        None
        if model.tessellation is None
        else BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    )
    from ._pipeline import _assemble_healed_model

    rebuilt, _ = _assemble_healed_model(
        new_geometry,
        model.patches,
        np.asarray(model.parameter_bounds, dtype=np.float64),
        np.asarray(model.orientation, dtype=np.float64),
        model.physical_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=model.report.import_policy_id,
        curve_surface_tolerance=model.report.curve_surface_tolerance,
        curve_surface_scale=model.report.curve_surface_scale,
        tessellation=tessellation,
        max_healing_tolerance=(
            policy.max_healing_tolerance
            if policy.max_healing_tolerance > 0.0
            else model.report.curve_surface_tolerance
        ),
        certified_gaps=geometry.edge_face_gap_bounds,
        exact_certified=(geometry.edge_face_gap_bounds is None),
    )
    return rebuilt, shells_flipped
