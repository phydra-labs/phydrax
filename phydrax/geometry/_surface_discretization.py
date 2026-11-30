#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic quasi-uniform surface discretization and separated quadrature."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.spatial import ConvexHull

from .._admissibility import safe_norm
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked, parse
from ._atlas import BoundaryAtlas
from ._capabilities import GeometryCapability
from ._contracts import CompiledGeometry


type SurfaceDiscretizationMode = Literal[
    "parametric-rings",
    "quasi-uniform-voronoi",
    "separated-quadrature",
]
type _CapRadialMap = Literal["disk-v0", "hemisphere-v1"]

_TWO_PI = 2.0 * math.pi
_POLE_EPS = 1.0e-7
_DEFAULT_QUANTIZATION = 1.0e-12


def _distance_scale(points: np.ndarray, extra: np.ndarray | None = None) -> float:
    """Scale factor keeping quantized Euclidean distances well within int64 range."""
    scale = float(np.max(np.abs(points))) if points.size > 0 else 1.0
    if extra is not None and extra.size > 0:
        scale = max(scale, float(np.max(np.abs(extra))))
    return max(scale, 1.0)


def _quantize_distances(
    dist_sq: np.ndarray,
    scale: float,
    *,
    quantization_step: float = _DEFAULT_QUANTIZATION,
) -> np.ndarray:
    """Quantize Euclidean distances to deterministic int64 keys without overflow."""
    q = max(quantization_step * scale, 1.0e-30)
    dist = np.sqrt(np.maximum(dist_sq, 0.0))
    # Cap below int64 max (9.22e18) for extreme out-of-domain probes
    scaled = np.minimum(np.rint(dist / q), 4.0e18)
    return scaled.astype(np.int64)


def _pairwise_min_separation(points: np.ndarray) -> float:
    """Return minimum Euclidean separation across all distinct point pairs."""
    count = points.shape[0]
    if count < 2:
        return math.inf
    min_sq = math.inf
    block = 512
    for start in range(0, count, block):
        stop = min(start + block, count)
        chunk = points[start:stop]
        diff = chunk[:, None, :] - points[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        row_idx = np.arange(start, stop, dtype=np.int64)
        d2[np.arange(stop - start, dtype=np.int64), row_idx] = np.inf
        block_min = float(np.min(d2))
        if block_min < min_sq:
            min_sq = block_min
    return math.sqrt(max(min_sq, 0.0))


def _ring_point_count(
    ring_radius: float,
    spacing: float,
    d_min: float,
    symmetry_order: int,
) -> int:
    """Choose a symmetric ring sample count enforcing chord separation >= d_min."""
    sin_half = d_min / (2.0 * max(ring_radius, 1.0e-30))
    n_max = 1 if sin_half >= 1.0 else int(math.floor(math.pi / math.asin(sin_half)))
    n_target = max(symmetry_order, int(round(_TWO_PI * ring_radius / spacing)))
    if symmetry_order > 1:
        n_target = max(
            symmetry_order,
            int(round(n_target / symmetry_order)) * symmetry_order,
        )
    n_k = max(1, min(n_target, n_max))
    if symmetry_order > 1 and n_max >= symmetry_order:
        n_k = max(symmetry_order, (n_k // symmetry_order) * symmetry_order)
    return n_k


def _validate_cap_sample_inputs(
    radius: float,
    spacing: float,
    cap_separation_ratio: float,
    symmetry_order: int,
    /,
) -> tuple[float, float, float]:
    r_val = float(radius)
    h_val = float(spacing)
    ratio = float(cap_separation_ratio)
    if not math.isfinite(r_val) or r_val <= 0.0:
        raise ValueError("radius must be finite and positive.")
    if not math.isfinite(h_val) or h_val <= 0.0:
        raise ValueError("spacing must be finite and positive.")
    if not math.isfinite(ratio) or not (0.0 < ratio <= 1.0):
        raise ValueError("cap_separation_ratio must lie in (0, 1].")
    if (
        isinstance(symmetry_order, bool)
        or not isinstance(symmetry_order, int)
        or symmetry_order < 1
    ):
        raise ValueError("symmetry_order must be an integer >= 1.")
    return r_val, h_val, ratio


def _disk_cap_rings(
    r_val: float,
    h_val: float,
    d_min: float,
    num_rings: int,
    symmetry_order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    dr = r_val / (num_rings + 0.5)
    coords: list[tuple[float, float]] = [(0.5, 0.0)]
    weights: list[float] = [(0.5 / (num_rings + 0.5)) ** 2]
    for k in range(1, num_rings + 1):
        rk = k * dr
        area_frac = (2.0 * k) / ((num_rings + 0.5) ** 2)
        n_k = _ring_point_count(rk, h_val, d_min, symmetry_order)
        v_k = (rk / r_val) ** 2
        w_pt = area_frac / float(n_k)
        coords.extend(((j + 0.5) / float(n_k), v_k) for j in range(n_k))
        weights.extend(w_pt for _ in range(n_k))
    coords_arr = np.asarray(coords, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    return coords_arr, weights_arr / float(np.sum(weights_arr))


def _hemisphere_cap_rings(
    r_val: float,
    h_val: float,
    d_min: float,
    num_rings: int,
    symmetry_order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    d_gamma = (0.5 * math.pi) / (num_rings + 0.5)
    while num_rings > 1 and 2.0 * r_val * math.sin(0.5 * d_gamma) < d_min:
        num_rings -= 1
        d_gamma = (0.5 * math.pi) / (num_rings + 0.5)
    if 2.0 * r_val * math.sin(0.5 * d_gamma) < d_min:
        return (
            np.asarray([[0.5, 1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        )
    coords: list[tuple[float, float]] = [(0.5, 1.0)]
    weights: list[float] = [1.0 - math.cos(0.5 * d_gamma)]
    for k in range(1, num_rings + 1):
        gamma_k = k * d_gamma
        area_frac = math.cos((k - 0.5) * d_gamma) - math.cos((k + 0.5) * d_gamma)
        n_k = _ring_point_count(r_val * math.sin(gamma_k), h_val, d_min, symmetry_order)
        v_k = math.cos(gamma_k)
        w_pt = area_frac / float(n_k)
        coords.extend(((j + 0.5) / float(n_k), v_k) for j in range(n_k))
        weights.extend(w_pt for _ in range(n_k))
    coords_arr = np.asarray(coords, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    return coords_arr, weights_arr / float(np.sum(weights_arr))


def symmetric_ringed_cap_samples(
    radius: float,
    spacing: float,
    /,
    *,
    cap_separation_ratio: float = 0.3,
    symmetry_order: int = 1,
    radial_map: _CapRadialMap = "disk-v0",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate symmetry-preserving ringed cap reference samples on ``[0, 1]^2``.

    Guarantees minimum physical separation ``>= cap_separation_ratio * spacing``
    for a flat disk of radius ``radius`` (``radial_map="disk-v0"``, center at
    ``v = 0``, rim at ``v = 1`` with area-preserving ``v = (r / R)^2``) or an
    equal-area hemisphere cap of radius ``radius`` (``radial_map="hemisphere-v1"``,
    equator at ``v = 0``, pole at ``v = 1`` with ``v = cos(gamma)``).

    Returns ``(reference_coords, reference_weights)`` with shapes ``(K, 2)`` and
    ``(K,)`` whose weights sum to ``1.0``.
    """
    radial_map = parse(radial_map, _CapRadialMap, "radial_map")
    r_val, h_val, ratio = _validate_cap_sample_inputs(
        radius, spacing, cap_separation_ratio, symmetry_order
    )
    d_min = ratio * h_val
    match radial_map:
        case "disk-v0":
            arc_radius = r_val
        case "hemisphere-v1":
            arc_radius = 0.5 * math.pi * r_val
        case _:
            assert_never(radial_map)

    max_rings = int(math.floor(arc_radius / d_min - 0.5))
    if max_rings < 1:
        center_v = 0.0 if radial_map == "disk-v0" else 1.0
        return (
            np.asarray([[0.5, center_v]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
        )

    target_rings = max(1, int(round(arc_radius / h_val)))
    num_rings = max(1, min(target_rings, max_rings))
    match radial_map:
        case "disk-v0":
            return _disk_cap_rings(r_val, h_val, d_min, num_rings, symmetry_order)
        case "hemisphere-v1":
            return _hemisphere_cap_rings(r_val, h_val, d_min, num_rings, symmetry_order)
        case _:
            assert_never(radial_map)


def assign_voronoi_cells(
    quad_points: np.ndarray,
    force_points: np.ndarray,
    /,
    *,
    quantization_step: float = _DEFAULT_QUANTIZATION,
) -> np.ndarray:
    """Assign each quadrature point to its nearest force node, refusing empty cells."""
    quad_ = np.asarray(quad_points, dtype=np.float64)
    force_ = np.asarray(force_points, dtype=np.float64)
    if quad_.ndim != 2 or quad_.shape[1] != 3 or quad_.shape[0] == 0:
        raise ValueError("quad_points must be non-empty with shape (M, 3).")
    if force_.ndim != 2 or force_.shape[1] != 3 or force_.shape[0] == 0:
        raise ValueError("force_points must be non-empty with shape (N, 3).")
    if not np.all(np.isfinite(quad_)) or not np.all(np.isfinite(force_)):
        raise ValueError("Voronoi assignment requires finite point coordinates.")

    num_quad = quad_.shape[0]
    num_force = force_.shape[0]
    scale = _distance_scale(quad_, force_)

    assignments = np.empty((num_quad,), dtype=np.int32)
    block = 512
    for start in range(0, num_quad, block):
        stop = min(start + block, num_quad)
        diff = quad_[start:stop, None, :] - force_[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        q_dist = _quantize_distances(d2, scale, quantization_step=quantization_step)
        # np.argmin picks the lowest force-node index on exact quantized ties.
        assignments[start:stop] = np.argmin(q_dist, axis=-1).astype(np.int32)

    counts = np.bincount(assignments, minlength=num_force)
    empty = np.flatnonzero(counts == 0)
    if empty.size > 0:
        raise ValueError(
            f"Voronoi assignment produced {empty.size} empty cell(s); "
            f"first empty force node index is {int(empty[0])}."
        )
    return assignments


def _deterministic_fps_indices(
    points: np.ndarray,
    weights: np.ndarray,
    num_nodes: int,
    *,
    min_separation: float = 0.0,
    quantization_step: float = _DEFAULT_QUANTIZATION,
) -> np.ndarray:
    """Deterministic farthest-point sampling with quantized distance tie-breaking."""
    count = points.shape[0]
    scale = _distance_scale(points)
    min_sep_sq = min_separation * min_separation

    # Deterministic initial seed: farthest from weighted centroid with quantized tie-break.
    centroid = np.sum(weights[:, None] * points, axis=0) / float(np.sum(weights))
    d2_centroid = np.sum((points - centroid[None, :]) ** 2, axis=-1)
    q_init = _quantize_distances(d2_centroid, scale, quantization_step=quantization_step)
    first = int(np.argmax(q_init))

    selected: list[int] = [first]
    chosen_mask = np.zeros((count,), dtype=np.bool_)
    chosen_mask[first] = True
    min_d2 = np.sum((points - points[first][None, :]) ** 2, axis=-1)

    for _ in range(1, num_nodes):
        q_dist = _quantize_distances(min_d2, scale, quantization_step=quantization_step)
        q_dist[chosen_mask] = -1
        best_idx = int(np.argmax(q_dist))
        if chosen_mask[best_idx] or (
            min_sep_sq > 0.0 and float(min_d2[best_idx]) < min_sep_sq
        ):
            break
        selected.append(best_idx)
        chosen_mask[best_idx] = True
        d2_new = np.sum((points - points[best_idx][None, :]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2_new)

    return np.asarray(selected, dtype=np.int32)


def _validate_lloyd_inputs(
    candidate_points: np.ndarray,
    candidate_weights: np.ndarray,
    num_nodes: int,
    lloyd_iterations: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(candidate_points, dtype=np.float64)
    wts = np.asarray(candidate_weights, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError("candidate_points must be non-empty with shape (M, 3).")
    if wts.shape != (pts.shape[0],) or np.any(~np.isfinite(wts)) or np.any(wts <= 0.0):
        raise ValueError("candidate_weights must be finite and positive with shape (M,).")
    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 1:
        raise ValueError("num_nodes must be an integer >= 1.")
    if (
        isinstance(lloyd_iterations, bool)
        or not isinstance(lloyd_iterations, int)
        or lloyd_iterations < 0
    ):
        raise ValueError("lloyd_iterations must be a non-negative integer.")
    return pts, wts


def _pick_lloyd_cell_candidate(
    pts: np.ndarray,
    wts: np.ndarray,
    members: np.ndarray,
    next_idx: np.ndarray,
    cell_idx: int,
    occupied: set[int],
    scale: float,
    min_sep_sq: float,
    quantization_step: float,
    /,
) -> int:
    old_candidate = int(next_idx[cell_idx])
    member_w = wts[members]
    centroid = np.sum(member_w[:, None] * pts[members], axis=0) / float(np.sum(member_w))
    d2 = np.sum((pts[members] - centroid[None, :]) ** 2, axis=-1)
    q_dist = _quantize_distances(d2, scale, quantization_step=quantization_step)
    order = np.lexsort((members, q_dist))
    num_actual = next_idx.shape[0]
    for pos in order:
        cand = int(members[pos])
        if cand == old_candidate:
            return old_candidate
        if cand in occupied:
            continue
        if min_sep_sq > 0.0 and num_actual > 1:
            other_pts = pts[np.delete(next_idx, cell_idx)]
            other_d2 = np.sum((other_pts - pts[cand][None, :]) ** 2, axis=-1)
            if float(np.min(other_d2)) < min_sep_sq:
                continue
        return cand
    return old_candidate


def _lloyd_relaxation_step(
    pts: np.ndarray,
    wts: np.ndarray,
    node_idx: np.ndarray,
    assignments: np.ndarray,
    scale: float,
    min_sep_sq: float,
    quantization_step: float,
    /,
) -> tuple[np.ndarray, bool]:
    next_idx = node_idx.copy()
    occupied = {int(v) for v in node_idx}
    changed = False
    for i in range(node_idx.shape[0]):
        members = np.flatnonzero(assignments == i)
        if members.size <= 1:
            continue
        old_candidate = int(next_idx[i])
        chosen = _pick_lloyd_cell_candidate(
            pts,
            wts,
            members,
            next_idx,
            i,
            occupied,
            scale,
            min_sep_sq,
            quantization_step,
        )
        if chosen != old_candidate:
            occupied.remove(old_candidate)
            occupied.add(chosen)
            next_idx[i] = chosen
            changed = True
    return next_idx, changed


def farthest_point_lloyd_nodes(
    candidate_points: np.ndarray,
    candidate_weights: np.ndarray,
    num_nodes: int,
    /,
    *,
    lloyd_iterations: int = 8,
    min_separation: float = 0.0,
    quantization_step: float = _DEFAULT_QUANTIZATION,
) -> tuple[np.ndarray, np.ndarray]:
    """Select quasi-uniform surface nodes via deterministic FPS + weighted Lloyd relaxation.

    Returns ``(node_indices, voronoi_assignments)`` where ``node_indices`` are
    distinct indices into ``candidate_points`` and ``voronoi_assignments`` maps
    every candidate point to its nearest selected node.
    """
    pts, wts = _validate_lloyd_inputs(
        candidate_points, candidate_weights, num_nodes, lloyd_iterations
    )
    target = min(num_nodes, pts.shape[0])
    node_idx = _deterministic_fps_indices(
        pts,
        wts,
        target,
        min_separation=min_separation,
        quantization_step=quantization_step,
    )
    scale = _distance_scale(pts)
    min_sep_sq = min_separation * min_separation

    assignments = assign_voronoi_cells(
        pts, pts[node_idx], quantization_step=quantization_step
    )
    for _ in range(lloyd_iterations):
        next_idx, changed = _lloyd_relaxation_step(
            pts, wts, node_idx, assignments, scale, min_sep_sq, quantization_step
        )
        if not changed:
            break
        node_idx = next_idx
        assignments = assign_voronoi_cells(
            pts, pts[node_idx], quantization_step=quantization_step
        )

    return node_idx, assignments


def _convex_hull_member_indices(
    points: np.ndarray, member_indices: np.ndarray
) -> tuple[int, ...]:
    """Prune one point group to its exact convex hull vertex indices (rank-safe)."""
    members = np.sort(member_indices.astype(np.int64))
    count = members.shape[0]
    if count <= 3:
        return tuple(int(idx) for idx in members)
    sub = points[members]
    centered = sub - np.mean(sub, axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    s0 = float(singular[0])
    if s0 <= 1.0e-14:
        return (int(members[0]),)
    tol = 1.0e-9 * s0
    if singular.shape[0] >= 3 and float(singular[2]) > tol:
        hull = ConvexHull(sub)
        return tuple(sorted(int(members[v]) for v in hull.vertices))
    if singular.shape[0] >= 2 and float(singular[1]) > tol:
        projected_2d = centered @ vt[:2].T
        hull_2d = ConvexHull(projected_2d)
        return tuple(sorted(int(members[v]) for v in hull_2d.vertices))
    # Collinear points: retain the two extremes along the principal axis.
    coord = centered @ vt[0]
    i_min = int(np.argmin(coord))
    i_max = int(np.argmax(coord))
    return tuple(sorted({int(members[i_min]), int(members[i_max])}))


def _build_contact_groups(
    force_points: np.ndarray,
    contact_group_count: int,
    *,
    quantization_step: float = _DEFAULT_QUANTIZATION,
) -> tuple[tuple[tuple[int, ...], ...], np.ndarray]:
    """Partition force nodes by FPS seeds and prune each group via ConvexHull."""
    num_nodes = force_points.shape[0]
    num_groups = min(contact_group_count, num_nodes)
    unit_weights = np.ones((num_nodes,), dtype=np.float64)
    seed_indices = _deterministic_fps_indices(
        force_points,
        unit_weights,
        num_groups,
        quantization_step=quantization_step,
    )
    group_ids = assign_voronoi_cells(
        force_points,
        force_points[seed_indices],
        quantization_step=quantization_step,
    )
    groups: list[tuple[int, ...]] = []
    candidate_set: set[int] = set()
    for g in range(seed_indices.shape[0]):
        members = np.flatnonzero(group_ids == g)
        pruned = _convex_hull_member_indices(force_points, members)
        groups.append(pruned)
        candidate_set.update(pruned)
    candidates = np.asarray(sorted(candidate_set), dtype=np.int32)
    return tuple(groups), candidates


def _polygon_area_2d(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _detect_chart_poles(
    atlas: BoundaryAtlas, chart_index: int, /
) -> tuple[bool, bool, np.ndarray, np.ndarray]:
    """Detect geometrically collapsed v=0 / v=1 chart edges on host."""
    u_probe = np.asarray([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
    c_probe = jnp.full((8,), chart_index, dtype=jnp.int32)
    ref_both = jnp.asarray(
        np.concatenate(
            (
                np.stack((u_probe, np.zeros_like(u_probe)), axis=-1),
                np.stack((u_probe, np.ones_like(u_probe)), axis=-1),
            ),
            axis=0,
        )
    )
    pts_both = np.asarray(atlas.map(c_probe, ref_both), dtype=np.float64)
    pts_v0 = pts_both[:4]
    pts_v1 = pts_both[4:]

    diam_v0 = float(
        np.max(np.linalg.norm(pts_v0[:, None, :] - pts_v0[None, :, :], axis=-1))
    )
    diam_v1 = float(
        np.max(np.linalg.norm(pts_v1[:, None, :] - pts_v1[None, :, :], axis=-1))
    )
    span_v = float(np.mean(np.linalg.norm(pts_v1 - pts_v0, axis=-1)))
    scale = max(span_v, diam_v0, diam_v1, 1.0e-12)
    return diam_v0 < 1.0e-7 * scale, diam_v1 < 1.0e-7 * scale, pts_v0, pts_v1


def _sample_polar_chart_host(
    atlas: BoundaryAtlas,
    chart_index: int,
    pole_v0: bool,
    pole_v1: bool,
    pts_v0: np.ndarray,
    pts_v1: np.ndarray,
    spacing: float,
    cap_separation_ratio: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one untrimmed polar chart (disk cap, hemisphere cap, or closed sphere)."""
    u_ring = np.linspace(0.0, 1.0, 64, endpoint=False, dtype=np.float64)
    c_ring = jnp.full((64,), chart_index, dtype=jnp.int32)

    if pole_v0 and not pole_v1:
        rim = np.asarray(
            atlas.map(
                c_ring, jnp.asarray(np.stack((u_ring, np.ones_like(u_ring)), axis=-1))
            ),
            dtype=np.float64,
        )
        r_min = float(np.min(np.linalg.norm(rim - pts_v0[0][None, :], axis=-1)))
        return symmetric_ringed_cap_samples(
            max(r_min, 1.0e-12),
            spacing,
            cap_separation_ratio=cap_separation_ratio,
            radial_map="disk-v0",
        )

    if pole_v1 and not pole_v0:
        eq_pts = np.asarray(
            atlas.map(
                c_ring, jnp.asarray(np.stack((u_ring, np.zeros_like(u_ring)), axis=-1))
            ),
            dtype=np.float64,
        )
        chord_min = float(np.min(np.linalg.norm(eq_pts - pts_v1[0][None, :], axis=-1)))
        r_cap = chord_min / math.sqrt(2.0)
        return symmetric_ringed_cap_samples(
            max(r_cap, 1.0e-12),
            spacing,
            cap_separation_ratio=cap_separation_ratio,
            radial_map="hemisphere-v1",
        )

    eq_pts = np.asarray(
        atlas.map(
            c_ring,
            jnp.asarray(np.stack((u_ring, np.full_like(u_ring, 0.5)), axis=-1)),
        ),
        dtype=np.float64,
    )
    chord_n = float(np.min(np.linalg.norm(eq_pts - pts_v0[0][None, :], axis=-1)))
    chord_s = float(np.min(np.linalg.norm(eq_pts - pts_v1[0][None, :], axis=-1)))
    r_eff = min(chord_n, chord_s) / math.sqrt(2.0)
    north_ref, north_w = symmetric_ringed_cap_samples(
        max(r_eff, 1.0e-12),
        spacing,
        cap_separation_ratio=cap_separation_ratio,
        radial_map="hemisphere-v1",
    )
    north = np.stack((north_ref[:, 0], 0.5 * (1.0 - north_ref[:, 1])), axis=-1)
    south = np.stack((north_ref[:, 0], 0.5 * (1.0 + north_ref[:, 1])), axis=-1)
    refs = np.concatenate((north, south), axis=0)
    wts = np.concatenate((0.5 * north_w, 0.5 * north_w), axis=0)
    return refs, wts


def _sample_regular_chart_host(
    atlas: BoundaryAtlas,
    chart_index: int,
    spacing: float,
    cap_separation_ratio: float,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one regular or trimmed 2D chart via arc-length probe grids."""
    trim = atlas.trim_domains[chart_index]
    line = np.linspace(0.05, 0.95, 17, dtype=np.float64)
    fixed_vals = (0.25, 0.5, 0.75)
    probes = np.concatenate(
        [
            *[np.stack((line, np.full_like(line, f)), axis=-1) for f in fixed_vals],
            *[np.stack((np.full_like(line, f), line), axis=-1) for f in fixed_vals],
        ],
        axis=0,
    )
    c_probes = jnp.full((probes.shape[0],), chart_index, dtype=jnp.int32)
    pts_probes = np.asarray(
        atlas.map(c_probes, jnp.asarray(probes)), dtype=np.float64
    ).reshape((6, 17, 3))
    seg_lengths = (
        np.sum(np.linalg.norm(np.diff(pts_probes, axis=1), axis=-1), axis=-1) / 0.9
    )
    l_u = float(np.max(seg_lengths[:3]))
    l_v = float(np.max(seg_lengths[3:]))
    d_min = cap_separation_ratio * spacing
    nu_max = max(1, int(math.floor(l_u / max(d_min, 1.0e-12))))
    nv_max = max(1, int(math.floor(l_v / max(d_min, 1.0e-12))))
    nu = max(1, min(max(2, int(round(l_u / spacing))), nu_max))
    nv = max(1, min(max(2, int(round(l_v / spacing))), nv_max))
    if trim is not None:
        nu = max(nu, 3)
        nv = max(nv, 3)

    u_vals = (np.arange(nu, dtype=np.float64) + 0.5) / float(nu)
    v_vals = (np.arange(nv, dtype=np.float64) + 0.5) / float(nv)
    uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
    refs = np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1)
    wts = np.full((refs.shape[0],), 1.0 / float(refs.shape[0]), dtype=np.float64)

    if trim is not None:
        mask = np.asarray(
            atlas.reference_mask(
                jnp.full((refs.shape[0],), chart_index, dtype=jnp.int32),
                jnp.asarray(refs),
            ),
            dtype=np.bool_,
        )
        if not np.any(mask):
            raise ValueError(
                f"Trimmed chart {chart_index} yielded no interior sample points."
            )
        refs = refs[mask]
        wts = wts[mask]
        if trim.outer is not None:
            ref_area = _polygon_area_2d(np.asarray(trim.outer, dtype=np.float64))
            for hole in trim.holes:
                ref_area -= _polygon_area_2d(np.asarray(hole, dtype=np.float64))
            wts = wts * (ref_area / float(np.sum(wts)))
    return refs, wts


def _sample_single_chart_host(
    atlas: BoundaryAtlas,
    chart_index: int,
    spacing: float,
    cap_separation_ratio: float,
) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    """Sample one 2D boundary chart on host, returning ``(refs, wts, pole_v0, pole_v1)``."""
    pole_v0, pole_v1, pts_v0, pts_v1 = _detect_chart_poles(atlas, chart_index)
    trim = atlas.trim_domains[chart_index]
    if trim is None and (pole_v0 or pole_v1):
        refs, wts = _sample_polar_chart_host(
            atlas,
            chart_index,
            pole_v0,
            pole_v1,
            pts_v0,
            pts_v1,
            spacing,
            cap_separation_ratio,
        )
        return refs, wts, pole_v0, pole_v1
    refs, wts = _sample_regular_chart_host(
        atlas, chart_index, spacing, cap_separation_ratio
    )
    return refs, wts, pole_v0, pole_v1


def _sample_atlas_host(
    atlas: BoundaryAtlas,
    spacing: float,
    cap_separation_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[bool, ...], tuple[bool, ...]]:
    """Sample all positive-area charts of a 3D boundary atlas on host."""
    chart_list: list[np.ndarray] = []
    ref_list: list[np.ndarray] = []
    weight_list: list[np.ndarray] = []
    pole_v0_flags: list[bool] = []
    pole_v1_flags: list[bool] = []
    for chart_idx in range(atlas.num_charts):
        probe_jac = float(
            np.asarray(
                atlas.jacobian(
                    jnp.asarray([chart_idx], dtype=jnp.int32),
                    jnp.asarray([[0.25, 0.25]], dtype=jnp.float64),
                )
            )[0]
        )
        if probe_jac <= 1.0e-15:
            pole_v0_flags.append(False)
            pole_v1_flags.append(False)
            continue
        refs, wts, pole_v0, pole_v1 = _sample_single_chart_host(
            atlas, chart_idx, spacing, cap_separation_ratio
        )
        pole_v0_flags.append(pole_v0)
        pole_v1_flags.append(pole_v1)
        chart_list.append(np.full((refs.shape[0],), chart_idx, dtype=np.int32))
        ref_list.append(refs)
        weight_list.append(wts)
    if not chart_list:
        raise ValueError("BoundaryAtlas has no positive-area charts to discretize.")
    return (
        np.concatenate(chart_list, axis=0),
        np.concatenate(ref_list, axis=0),
        np.concatenate(weight_list, axis=0),
        tuple(pole_v0_flags),
        tuple(pole_v1_flags),
    )


def _pack_scan_chunks(
    quad_node_indices: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order quadrature points by Voronoi cell and pack into fixed-width scan chunks."""
    num_quad = quad_node_indices.shape[0]
    order = np.lexsort((np.arange(num_quad, dtype=np.int32), quad_node_indices))
    sorted_nodes = quad_node_indices[order]

    num_chunks = (num_quad + chunk_size - 1) // chunk_size
    padded = num_chunks * chunk_size
    chunk_quad = np.zeros((padded,), dtype=np.int32)
    chunk_quad[:num_quad] = np.arange(num_quad, dtype=np.int32)
    chunk_slots = np.full((padded,), -1, dtype=np.int32)
    chunk_slots[:num_quad] = sorted_nodes
    chunk_valid = np.zeros((padded,), dtype=np.bool_)
    chunk_valid[:num_quad] = True
    chunk_starts = np.arange(num_chunks, dtype=np.int32) * chunk_size

    return (
        order.astype(np.int32),
        chunk_quad.reshape((num_chunks, chunk_size)),
        chunk_slots.reshape((num_chunks, chunk_size)),
        chunk_starts,
        chunk_valid.reshape((num_chunks, chunk_size)),
    )


def _safe_atlas_normals(
    atlas: BoundaryAtlas,
    chart_indices: Array,
    reference_coords: Array,
    chart_pole_v0: tuple[bool, ...],
    chart_pole_v1: tuple[bool, ...],
) -> Array:
    """Evaluate smooth unit outward normals, averaging only on actual chart poles."""
    pole_v0_arr = jnp.asarray(chart_pole_v0, dtype=jnp.bool_)
    pole_v1_arr = jnp.asarray(chart_pole_v1, dtype=jnp.bool_)
    has_pole_v0 = pole_v0_arr[chart_indices]
    has_pole_v1 = pole_v1_arr[chart_indices]

    u = reference_coords[..., 0]
    v = reference_coords[..., 1]
    near_pole_v0 = has_pole_v0 & (v <= _POLE_EPS)
    near_pole_v1 = has_pole_v1 & (v >= 1.0 - _POLE_EPS)
    near_pole = near_pole_v0 | near_pole_v1

    v_safe = jnp.where(
        near_pole_v0,
        jnp.asarray(_POLE_EPS, dtype=v.dtype),
        jnp.where(near_pole_v1, jnp.asarray(1.0 - _POLE_EPS, dtype=v.dtype), v),
    )
    ref_safe = jnp.stack((u, v_safe), axis=-1)
    n_primary = atlas.frame(chart_indices, ref_safe).normal

    if not any(chart_pole_v0) and not any(chart_pole_v1):
        return n_primary

    # Opposite azimuth cancels polar tilt identically for disk/hemisphere caps.
    u_opp = jnp.mod(u + 0.5, 1.0)
    ref_opp = jnp.stack((u_opp, v_safe), axis=-1)
    n_opp = atlas.frame(chart_indices, ref_opp).normal
    n_avg = n_primary + n_opp
    avg_norm = safe_norm(n_avg, axis=-1)
    avg_valid = avg_norm > jnp.finfo(n_primary.dtype).eps
    safe_avg_norm = jnp.where(avg_valid, avg_norm, jnp.ones_like(avg_norm))
    n_pole = jnp.where(
        avg_valid[..., None],
        n_avg / safe_avg_norm[..., None],
        n_primary,
    )
    return jnp.where(near_pole[..., None], n_pole, n_primary)


@final
class EvaluatedSurfaceDiscretization(StrictModule):
    """Differentiable physical surface discretization evaluated on live geometry."""

    force_points: Array
    force_normals: Array
    cell_areas: Array
    cell_centroids: Array
    quad_points: Array
    quad_weights: Array
    quad_normals: Array
    chunk_points: Array
    chunk_weights: Array
    total_area: Array


@final
class PreparedSurfaceDiscretization(StrictModule, NonTrainableState):
    """Fixed-topology host-prepared surface discretization on a BoundaryAtlas."""

    plan: SurfaceQuadraturePlan
    source_geometry_id: str = eqx.field(static=True)
    num_force_nodes: int = eqx.field(static=True)
    num_quad_points: int = eqx.field(static=True)
    num_chunks: int = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)
    chart_pole_v0: tuple[bool, ...] = eqx.field(static=True)
    chart_pole_v1: tuple[bool, ...] = eqx.field(static=True)
    force_chart_indices: Array
    force_reference_coords: Array
    quad_chart_indices: Array
    quad_reference_coords: Array
    quad_reference_weights: Array
    quad_node_indices: Array
    chunk_quad_indices: Array
    chunk_points: Array
    chunk_slots: Array
    chunk_starts: Array
    chunk_valid: Array
    contact_groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    convex_hull_candidates: Array
    min_pair_separation: float = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def evaluate(self, geometry: CompiledGeometry, /) -> EvaluatedSurfaceDiscretization:
        """Recompute physical points, normals, cell areas, and scan chunks in pure JAX."""
        atlas = geometry.boundary_atlas
        if atlas.ambient_dimension != 3 or atlas.reference_dimension != 2:
            raise ValueError(
                "PreparedSurfaceDiscretization requires a 3D surface BoundaryAtlas."
            )
        force_points = atlas.map(self.force_chart_indices, self.force_reference_coords)
        force_normals = _safe_atlas_normals(
            atlas,
            self.force_chart_indices,
            self.force_reference_coords,
            self.chart_pole_v0,
            self.chart_pole_v1,
        )
        quad_points = atlas.map(self.quad_chart_indices, self.quad_reference_coords)
        quad_jacobian = atlas.jacobian(
            self.quad_chart_indices, self.quad_reference_coords
        )
        quad_weights = self.quad_reference_weights * quad_jacobian
        quad_normals = _safe_atlas_normals(
            atlas,
            self.quad_chart_indices,
            self.quad_reference_coords,
            self.chart_pole_v0,
            self.chart_pole_v1,
        )

        cell_areas = (
            jnp.zeros((self.num_force_nodes,), dtype=quad_weights.dtype)
            .at[self.quad_node_indices]
            .add(quad_weights)
        )
        weighted_pos = (
            jnp.zeros((self.num_force_nodes, 3), dtype=quad_points.dtype)
            .at[self.quad_node_indices]
            .add(quad_weights[:, None] * quad_points)
        )
        cell_centroids = weighted_pos / jnp.maximum(
            cell_areas[:, None], jnp.finfo(quad_weights.dtype).tiny
        )

        safe_idx = jnp.where(
            self.chunk_valid,
            self.chunk_quad_indices,
            jnp.zeros_like(self.chunk_quad_indices),
        )
        chunk_points = jnp.where(
            self.chunk_valid[..., None],
            quad_points[safe_idx],
            jnp.zeros((*self.chunk_valid.shape, 3), dtype=quad_points.dtype),
        )
        chunk_weights = jnp.where(
            self.chunk_valid,
            quad_weights[safe_idx],
            jnp.zeros(self.chunk_valid.shape, dtype=quad_weights.dtype),
        )
        total_area = jnp.sum(quad_weights)
        return EvaluatedSurfaceDiscretization(
            force_points=force_points,
            force_normals=force_normals,
            cell_areas=cell_areas,
            cell_centroids=cell_centroids,
            quad_points=quad_points,
            quad_weights=quad_weights,
            quad_normals=quad_normals,
            chunk_points=chunk_points,
            chunk_weights=chunk_weights,
            total_area=total_area,
        )


@final
class SurfaceQuadraturePlan(StrictModule, NonTrainableState):
    """Deterministic host preparation plan for quasi-uniform surface quadrature."""

    spacing: float = eqx.field(static=True)
    mode: SurfaceDiscretizationMode = eqx.field(static=True)
    quadrature_refinement: int = eqx.field(static=True)
    cap_separation_ratio: float = eqx.field(static=True)
    chunk_size: int = eqx.field(static=True)
    contact_group_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        spacing: float,
        *,
        mode: SurfaceDiscretizationMode = "separated-quadrature",
        quadrature_refinement: int = 4,
        cap_separation_ratio: float = 0.3,
        chunk_size: int = 128,
        contact_group_count: int = 16,
    ) -> None:
        spacing_ = float(spacing)
        if not math.isfinite(spacing_) or spacing_ <= 0.0:
            raise ValueError("spacing must be finite and positive.")
        mode_ = parse(mode, SurfaceDiscretizationMode, "mode")
        if (
            isinstance(quadrature_refinement, bool)
            or not isinstance(quadrature_refinement, int)
            or quadrature_refinement < 1
        ):
            raise ValueError("quadrature_refinement must be an integer >= 1.")
        ratio_ = float(cap_separation_ratio)
        if not math.isfinite(ratio_) or not (0.0 < ratio_ <= 1.0):
            raise ValueError("cap_separation_ratio must lie in (0, 1].")
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size < 1
        ):
            raise ValueError("chunk_size must be an integer >= 1.")
        if (
            isinstance(contact_group_count, bool)
            or not isinstance(contact_group_count, int)
            or contact_group_count < 1
        ):
            raise ValueError("contact_group_count must be an integer >= 1.")

        self.spacing = spacing_
        self.mode = mode_
        self.quadrature_refinement = quadrature_refinement
        self.cap_separation_ratio = ratio_
        self.chunk_size = chunk_size
        self.contact_group_count = contact_group_count
        self.plan_id = canonical_fingerprint(
            {
                "kind": "surface-quadrature-plan",
                "spacing": spacing_,
                "mode": mode_,
                "quadrature_refinement": quadrature_refinement,
                "cap_separation_ratio": ratio_,
                "chunk_size": chunk_size,
                "contact_group_count": contact_group_count,
            }
        )

    def _sample_mode_host(
        self, atlas: BoundaryAtlas, /
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[bool, ...],
        tuple[bool, ...],
    ]:
        min_sep = self.cap_separation_ratio * self.spacing
        match self.mode:
            case "parametric-rings":
                f_charts, f_refs, q_ref_w, pole_v0, pole_v1 = _sample_atlas_host(
                    atlas, self.spacing, self.cap_separation_ratio
                )
                return (
                    f_charts,
                    f_refs,
                    f_charts.copy(),
                    f_refs.copy(),
                    q_ref_w,
                    np.arange(f_charts.shape[0], dtype=np.int32),
                    pole_v0,
                    pole_v1,
                )
            case "quasi-uniform-voronoi":
                return self._sample_voronoi_host(atlas, min_sep)
            case "separated-quadrature":
                return self._sample_separated_host(atlas, min_sep)
            case _:
                assert_never(self.mode)

    def _sample_voronoi_host(
        self, atlas: BoundaryAtlas, min_sep: float, /
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[bool, ...],
        tuple[bool, ...],
    ]:
        fine_factor = max(self.quadrature_refinement, 2)
        fine_spacing = self.spacing / float(fine_factor)
        pool_c, pool_r, pool_rw, pole_v0, pole_v1 = _sample_atlas_host(
            atlas, fine_spacing, self.cap_separation_ratio
        )
        pool_pts = np.asarray(
            atlas.map(jnp.asarray(pool_c), jnp.asarray(pool_r)),
            dtype=np.float64,
        )
        pool_jac = np.asarray(
            atlas.jacobian(jnp.asarray(pool_c), jnp.asarray(pool_r)),
            dtype=np.float64,
        )
        pool_w = pool_rw * pool_jac
        total_area = float(np.sum(pool_w))
        target_n = max(
            1,
            min(
                pool_pts.shape[0],
                int(round(total_area / (self.spacing * self.spacing))),
            ),
        )
        node_idx, assignments = farthest_point_lloyd_nodes(
            pool_pts, pool_w, target_n, min_separation=min_sep
        )
        num_force = node_idx.shape[0]
        cell_areas = np.bincount(assignments, weights=pool_w, minlength=num_force)
        f_charts = pool_c[node_idx]
        f_refs = pool_r[node_idx]
        node_jac = np.maximum(pool_jac[node_idx], 1.0e-30)
        return (
            f_charts,
            f_refs,
            f_charts.copy(),
            f_refs.copy(),
            cell_areas / node_jac,
            np.arange(num_force, dtype=np.int32),
            pole_v0,
            pole_v1,
        )

    def _sample_separated_host(
        self, atlas: BoundaryAtlas, min_sep: float, /
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[bool, ...],
        tuple[bool, ...],
    ]:
        fine_spacing = (
            self.spacing / float(self.quadrature_refinement)
            if self.quadrature_refinement >= 2
            else 0.5 * self.spacing
        )
        q_charts, q_refs, q_ref_w, pole_v0, pole_v1 = _sample_atlas_host(
            atlas, fine_spacing, self.cap_separation_ratio
        )
        quad_pts = np.asarray(
            atlas.map(jnp.asarray(q_charts), jnp.asarray(q_refs)),
            dtype=np.float64,
        )
        quad_jac = np.asarray(
            atlas.jacobian(jnp.asarray(q_charts), jnp.asarray(q_refs)),
            dtype=np.float64,
        )
        quad_w = q_ref_w * quad_jac
        total_area = float(np.sum(quad_w))
        target_n = max(
            1,
            min(
                quad_pts.shape[0],
                int(round(total_area / (self.spacing * self.spacing))),
            ),
        )
        node_idx, _ = farthest_point_lloyd_nodes(
            quad_pts, quad_w, target_n, min_separation=min_sep
        )
        f_charts = q_charts[node_idx]
        f_refs = q_refs[node_idx]
        q_nodes = assign_voronoi_cells(quad_pts, quad_pts[node_idx])
        return (
            f_charts,
            f_refs,
            q_charts,
            q_refs,
            q_ref_w,
            q_nodes,
            pole_v0,
            pole_v1,
        )

    @checked
    def prepare(self, geometry: CompiledGeometry, /) -> PreparedSurfaceDiscretization:
        """Prepare deterministic surface nodes, Voronoi quadrature chunks, and contact hulls."""
        geometry.require(GeometryCapability.BOUNDARY_ATLAS)
        atlas = geometry.boundary_atlas
        if atlas.ambient_dimension != 3 or atlas.reference_dimension != 2:
            raise ValueError("SurfaceQuadraturePlan requires a 3D surface BoundaryAtlas.")

        (
            f_charts,
            f_refs,
            q_charts,
            q_refs,
            q_ref_w,
            q_nodes,
            pole_v0,
            pole_v1,
        ) = self._sample_mode_host(atlas)

        # Canonical chunk ordering by Voronoi cell
        order, chunk_quad, chunk_slots, chunk_starts, chunk_valid = _pack_scan_chunks(
            q_nodes, self.chunk_size
        )
        q_charts = q_charts[order]
        q_refs = q_refs[order]
        q_ref_w = q_ref_w[order]
        q_nodes = q_nodes[order]

        force_pts_host = np.asarray(
            atlas.map(jnp.asarray(f_charts), jnp.asarray(f_refs)),
            dtype=np.float64,
        )
        quad_pts_host = np.asarray(
            atlas.map(jnp.asarray(q_charts), jnp.asarray(q_refs)),
            dtype=np.float64,
        )
        counts = np.bincount(q_nodes, minlength=f_charts.shape[0])
        if np.any(counts == 0):
            raise ValueError("Prepared surface discretization has an empty Voronoi cell.")

        safe_idx = np.where(chunk_valid, chunk_quad, 0)
        chunk_points_host = np.where(chunk_valid[..., None], quad_pts_host[safe_idx], 0.0)
        contact_groups, hull_candidates = _build_contact_groups(
            force_pts_host, self.contact_group_count
        )
        min_pair = _pairwise_min_separation(force_pts_host)

        prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-surface-discretization",
                "plan": self.plan_id,
                "source": atlas.source_id,
                "chart_pole_v0": pole_v0,
                "chart_pole_v1": pole_v1,
                "arrays": array_tree_fingerprint(
                    (
                        f_charts,
                        f_refs,
                        q_charts,
                        q_refs,
                        q_ref_w,
                        q_nodes,
                        chunk_slots,
                        hull_candidates,
                    )
                ),
                "contact_groups": contact_groups,
            }
        )
        return PreparedSurfaceDiscretization(
            plan=self,
            source_geometry_id=atlas.source_id,
            num_force_nodes=f_charts.shape[0],
            num_quad_points=q_charts.shape[0],
            num_chunks=chunk_starts.shape[0],
            chunk_size=self.chunk_size,
            chart_pole_v0=pole_v0,
            chart_pole_v1=pole_v1,
            force_chart_indices=jnp.asarray(f_charts, dtype=jnp.int32),
            force_reference_coords=jnp.asarray(f_refs, dtype=jnp.float64),
            quad_chart_indices=jnp.asarray(q_charts, dtype=jnp.int32),
            quad_reference_coords=jnp.asarray(q_refs, dtype=jnp.float64),
            quad_reference_weights=jnp.asarray(q_ref_w, dtype=jnp.float64),
            quad_node_indices=jnp.asarray(q_nodes, dtype=jnp.int32),
            chunk_quad_indices=jnp.asarray(chunk_quad, dtype=jnp.int32),
            chunk_points=jnp.asarray(chunk_points_host, dtype=jnp.float64),
            chunk_slots=jnp.asarray(chunk_slots, dtype=jnp.int32),
            chunk_starts=jnp.asarray(chunk_starts, dtype=jnp.int32),
            chunk_valid=jnp.asarray(chunk_valid, dtype=jnp.bool_),
            contact_groups=contact_groups,
            convex_hull_candidates=jnp.asarray(hull_candidates, dtype=jnp.int32),
            min_pair_separation=min_pair,
            prepared_id=prepared_id,
        )


__all__ = [
    "EvaluatedSurfaceDiscretization",
    "PreparedSurfaceDiscretization",
    "SurfaceDiscretizationMode",
    "SurfaceQuadraturePlan",
    "assign_voronoi_cells",
    "farthest_point_lloyd_nodes",
    "symmetric_ringed_cap_samples",
]
