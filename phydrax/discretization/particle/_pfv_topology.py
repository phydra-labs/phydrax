#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic Laguerre / regular triangulation topology for 3D PFV flow.

This module owns the host-side topology epoch builder for Pore Finite Volume
(PFV) hydro-mechanical simulations. It builds exact weighted Delaunay
(Laguerre) tetrahedralizations directly on Phydrax's native ``meshcore``
predicate and triangulation kernel (``phydrax._meshcore.regular_3d``) with
deterministic canonical cell and facet ordering, supporting:

- convex-hull bounded packings (``boundary_mode="convex_hull"``),
- virtual bounding-sphere box packings (``boundary_mode="bounding_spheres"``),
- fully or partially periodic packings (``boundary_mode="periodic"``) with
  exact periodic facet pairing and per-vertex unwrapped lattice shifts.
"""

from __future__ import annotations

import math
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..._exact_kernels import exact_kernel_parallelism
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._meshcore import exact_orient3d, meshcore_available, regular_3d
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import Bool, checked, Dim, Float64, Identifier, Int32, parse, Size
from ._pairwise import ParticleBox


PFVBoundaryMode: TypeAlias = Literal["convex_hull", "bounding_spheres", "periodic"]


class PFVGrainDim(Dim):
    """Number of real grains (spheres) in a PFV topology epoch."""


class PFVCellDim(Dim):
    """Number of pore tetrahedron cells in a PFV topology epoch."""


class PFVEdgeDim(Dim):
    """Number of unique triangulation grain-pair edges in a PFV topology epoch."""


PFV_INTERIOR_FACET: int = -1
PFV_FACE_X_MIN: int = 0
PFV_FACE_X_MAX: int = 1
PFV_FACE_Y_MIN: int = 2
PFV_FACE_Y_MAX: int = 3
PFV_FACE_Z_MIN: int = 4
PFV_FACE_Z_MAX: int = 5

# Outward-oriented local vertex triples opposite vertices 0, 1, 2, 3 of a
# positively oriented tetrahedron (det[p1-p0, p2-p0, p3-p0] > 0).
_LOCAL_FACET_VERTICES: tuple[tuple[int, int, int], ...] = (
    (1, 2, 3),
    (0, 3, 2),
    (0, 1, 3),
    (0, 2, 1),
)

# All 12 even permutations of (0, 1, 2, 3), preserving positive orientation.
_EVEN_PERMUTATIONS_4: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (0, 2, 3, 1),
    (0, 3, 1, 2),
    (1, 0, 3, 2),
    (1, 2, 0, 3),
    (1, 3, 2, 0),
    (2, 0, 1, 3),
    (2, 1, 3, 0),
    (2, 3, 0, 1),
    (3, 0, 2, 1),
    (3, 1, 0, 2),
    (3, 2, 1, 0),
)


def _validate_bounds_pair(
    bounds: tuple[ArrayLike, ArrayLike],
    /,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise TypeError("bounds must be a (lower, upper) 2-tuple of 3D coordinates.")
    lower = np.asarray(bounds[0], dtype=np.float64)
    upper = np.asarray(bounds[1], dtype=np.float64)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("PFV domain bounds must each have shape (3,).")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError("PFV domain bounds must be finite.")
    if not np.all(upper > lower):
        raise ValueError("PFV domain upper bounds must strictly exceed lower bounds.")
    return (
        (float(lower[0]), float(lower[1]), float(lower[2])),
        (float(upper[0]), float(upper[1]), float(upper[2])),
    )


def _validate_positions_and_radii(
    positions: ArrayLike,
    radii: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(positions)
    rad = np.asarray(radii)
    if np.issubdtype(pos.dtype, np.bool_) or not (
        np.issubdtype(pos.dtype, np.floating) or np.issubdtype(pos.dtype, np.integer)
    ):
        raise TypeError("positions must be a real numeric array of shape (N, 3).")
    if np.issubdtype(rad.dtype, np.bool_) or not (
        np.issubdtype(rad.dtype, np.floating) or np.issubdtype(rad.dtype, np.integer)
    ):
        raise TypeError("radii must be a real numeric array of shape (N,).")
    pos_f64 = np.ascontiguousarray(pos, dtype=np.float64)
    rad_f64 = np.ascontiguousarray(rad, dtype=np.float64)
    if pos_f64.ndim != 2 or pos_f64.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3).")
    if rad_f64.ndim != 1 or rad_f64.shape[0] != pos_f64.shape[0]:
        raise ValueError("radii must have shape (N,) matching positions.")
    if pos_f64.shape[0] < 4:
        raise ValueError(
            "PFV 3D Laguerre triangulation requires at least 4 non-coplanar spheres."
        )
    if not (np.all(np.isfinite(pos_f64)) and np.all(np.isfinite(rad_f64))):
        raise ValueError("positions and radii must be finite.")
    if not np.all(rad_f64 > 0.0):
        raise ValueError("All grain radii must be strictly positive.")
    return pos_f64, rad_f64


def _default_domain_bounds(
    positions: np.ndarray,
    radii: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.min(positions - radii[:, None], axis=0)
    upper = np.max(positions + radii[:, None], axis=0)
    span = np.maximum(upper - lower, 1.0e-6)
    pad = 0.05 * span
    return (lower - pad).astype(np.float64), (upper + pad).astype(np.float64)


def _classify_face_by_normal(normal: np.ndarray, /) -> int:
    axis = int(np.argmax(np.abs(normal)))
    return 2 * axis if normal[axis] < 0.0 else 2 * axis + 1


def _canonical_positive_order(
    grain_ids: tuple[int, int, int, int],
    shifts: tuple[tuple[int, int, int], ...],
    /,
) -> tuple[tuple[int, int, int, int], tuple[tuple[int, int, int], ...]]:
    """Choose the lexicographically smallest even permutation of a positive tet."""
    best_perm = _EVEN_PERMUTATIONS_4[0]
    best_key = tuple((grain_ids[i], shifts[i]) for i in best_perm)
    for perm in _EVEN_PERMUTATIONS_4[1:]:
        candidate = tuple((grain_ids[i], shifts[i]) for i in perm)
        if candidate < best_key:
            best_key = candidate
            best_perm = perm
    ordered_grains = (
        grain_ids[best_perm[0]],
        grain_ids[best_perm[1]],
        grain_ids[best_perm[2]],
        grain_ids[best_perm[3]],
    )
    ordered_shifts = (
        shifts[best_perm[0]],
        shifts[best_perm[1]],
        shifts[best_perm[2]],
        shifts[best_perm[3]],
    )
    return ordered_grains, ordered_shifts


def _ensure_positive_tet(
    points: np.ndarray,
    grain_ids: tuple[int, int, int, int],
    shifts: tuple[tuple[int, int, int], ...],
    /,
) -> tuple[tuple[int, int, int, int], tuple[tuple[int, int, int], ...]]:
    sign = int(exact_orient3d(points[0], points[1], points[2], points[3]))
    if sign == 0:
        raise ValueError(
            "Laguerre triangulation produced a degenerate zero-volume tetrahedron."
        )
    if sign < 0:
        grain_ids = (grain_ids[0], grain_ids[1], grain_ids[3], grain_ids[2])
        shifts = (shifts[0], shifts[1], shifts[3], shifts[2])
    return _canonical_positive_order(grain_ids, shifts)


def _translation_canonical_key(
    vertices: list[tuple[int, tuple[int, int, int]]],
    /,
) -> tuple[
    tuple[tuple[int, tuple[int, int, int]], ...],
    tuple[int, int, int],
]:
    """Return translation-invariant sorted vertex signature and anchor shift."""
    min_grain = min(grain for grain, _ in vertices)
    best_key: tuple[tuple[int, tuple[int, int, int]], ...] | None = None
    best_anchor: tuple[int, int, int] = (0, 0, 0)
    for grain, anchor in vertices:
        if grain != min_grain:
            continue
        ax, ay, az = anchor
        shifted = tuple(
            sorted((g, (sx - ax, sy - ay, sz - az)) for g, (sx, sy, sz) in vertices)
        )
        if best_key is None or shifted < best_key:
            best_key = shifted
            best_anchor = anchor
    if best_key is None:
        raise RuntimeError("Empty simplex cannot be canonicalized.")
    return best_key, best_anchor


def _virtual_wall_spheres(
    lower: np.ndarray,
    upper: np.ndarray,
    scale: float,
    axes_to_bound: tuple[int, ...],
    tile_shifts: np.ndarray,
    lengths: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create far-away tangent virtual bounding spheres for non-periodic faces."""
    center = 0.5 * (lower + upper)
    span = float(np.max(upper - lower))
    rw = float(scale) * max(span, 1.0e-6)
    points_list: list[np.ndarray] = []
    face_ids_list: list[int] = []
    for axis in axes_to_bound:
        for side in (0, 1):
            base = center.copy()
            base[axis] = lower[axis] - rw if side == 0 else upper[axis] + rw
            face_id = 2 * axis + side
            for shift in tile_shifts:
                points_list.append(base + shift * lengths)
                face_ids_list.append(face_id)
    if not points_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int32),
        )
    vpts = np.asarray(points_list, dtype=np.float64)
    vweights = np.full((vpts.shape[0],), rw * rw, dtype=np.float64)
    vfaces = np.asarray(face_ids_list, dtype=np.int32)
    return vpts, vweights, vfaces


def _check_primary_vertex_map(vertex_map: np.ndarray, grain_count: int, /) -> np.ndarray:
    primary = vertex_map[:grain_count]
    redundant = primary == -1
    duplicate = (~redundant) & (primary != np.arange(grain_count, dtype=np.int32))
    if np.any(duplicate):
        raise ValueError(
            "Coincident grains with identical radii are degenerate for PFV topology."
        )
    return redundant


def _bounded_virtual_facet_map(
    tets_raw: np.ndarray,
    real_mask: np.ndarray,
    vfaces: np.ndarray,
    grain_count: int,
    /,
) -> dict[tuple[int, int, int], int]:
    """Map each real-grain boundary facet touching a virtual sphere to its face ID."""
    mapping: dict[tuple[int, int, int], int] = {}
    for ti in np.flatnonzero(~real_mask):
        tet = tets_raw[ti]
        real_verts = [int(v) for v in tet if v < grain_count]
        virt_verts = [int(v) for v in tet if v >= grain_count]
        if len(real_verts) == 3 and len(virt_verts) == 1:
            sorted_v = sorted(real_verts)
            mapping[(sorted_v[0], sorted_v[1], sorted_v[2])] = int(
                vfaces[virt_verts[0] - grain_count]
            )
    return mapping


def _pair_bounded_facets(
    positions: np.ndarray,
    tetrahedra: np.ndarray,
    virtual_facet_face: dict[tuple[int, int, int], int],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cell_count = tetrahedra.shape[0]
    facet_triples = np.empty((cell_count, 4, 3), dtype=np.int32)
    facet_map: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for ti in range(cell_count):
        tet = tetrahedra[ti]
        for k, (a, b, c) in enumerate(_LOCAL_FACET_VERTICES):
            va, vb, vc = int(tet[a]), int(tet[b]), int(tet[c])
            facet_triples[ti, k] = (va, vb, vc)
            sorted_f = sorted((va, vb, vc))
            facet_map.setdefault((sorted_f[0], sorted_f[1], sorted_f[2]), []).append(
                (ti, k)
            )

    neighbors = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)
    neighbor_local = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)
    boundary_face_id = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)

    for fkey, owners in facet_map.items():
        if len(owners) == 2:
            (t1, k1), (t2, k2) = owners
            neighbors[t1, k1] = t2
            neighbor_local[t1, k1] = k2
            neighbors[t2, k2] = t1
            neighbor_local[t2, k2] = k1
        elif len(owners) == 1:
            t1, k1 = owners[0]
            if fkey in virtual_facet_face:
                boundary_face_id[t1, k1] = virtual_facet_face[fkey]
            else:
                va, vb, vc = facet_triples[t1, k1]
                normal = np.cross(
                    positions[vb] - positions[va], positions[vc] - positions[va]
                )
                boundary_face_id[t1, k1] = _classify_face_by_normal(normal)
        else:
            raise ValueError(
                "Invalid Laguerre triangulation: facet shared by more than two cells."
            )
    return neighbors, neighbor_local, facet_triples, boundary_face_id


def _triangulate_packing(
    points: np.ndarray, weights: np.ndarray, max_tetrahedra: int | None, /
) -> tuple[np.ndarray, np.ndarray]:
    # The finite-cell budget is enforced during serial insertion, before
    # virtual-wall cells or periodic images are discarded.
    workers = exact_kernel_parallelism() if max_tetrahedra is None else 1
    return regular_3d(points, weights, parallelism=workers, max_tetrahedra=max_tetrahedra)


def _build_bounded_arrays(
    positions: np.ndarray,
    radii: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    boundary_mode: Literal["convex_hull", "bounding_spheres"],
    bounding_sphere_scale: float,
    max_tetrahedra: int | None,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    grain_count = positions.shape[0]
    zero_shift = (0, 0, 0)
    zero_shifts_4 = (zero_shift, zero_shift, zero_shift, zero_shift)

    if boundary_mode == "bounding_spheres":
        vpts, vweights, vfaces = _virtual_wall_spheres(
            lower,
            upper,
            bounding_sphere_scale,
            (0, 1, 2),
            np.zeros((1, 3), dtype=np.float64),
            upper - lower,
        )
        all_pts = np.vstack((positions, vpts))
        all_weights = np.concatenate((radii * radii, vweights))
    else:
        vfaces = np.zeros((0,), dtype=np.int32)
        all_pts = positions
        all_weights = radii * radii

    tets_raw, vertex_map = _triangulate_packing(all_pts, all_weights, max_tetrahedra)
    redundant_mask = _check_primary_vertex_map(vertex_map, grain_count)

    real_mask = np.all(tets_raw < grain_count, axis=1)
    real_indices = np.flatnonzero(real_mask)
    if real_indices.size == 0:
        raise ValueError(
            "Laguerre triangulation produced no real interior pore tetrahedra."
        )

    virtual_facet_face = (
        _bounded_virtual_facet_map(tets_raw, real_mask, vfaces, grain_count)
        if boundary_mode == "bounding_spheres"
        else {}
    )
    canonical_tets = sorted(
        _ensure_positive_tet(
            positions[tets_raw[ti]],
            (
                int(tets_raw[ti, 0]),
                int(tets_raw[ti, 1]),
                int(tets_raw[ti, 2]),
                int(tets_raw[ti, 3]),
            ),
            zero_shifts_4,
        )[0]
        for ti in real_indices
    )
    tetrahedra = np.asarray(canonical_tets, dtype=np.int32)
    neighbors, neighbor_local, facet_triples, boundary_face_id = _pair_bounded_facets(
        positions, tetrahedra, virtual_facet_face
    )
    cell_count = tetrahedra.shape[0]
    periodic_shift = np.zeros((cell_count, 4, 3), dtype=np.float64)
    vertex_shifts = np.zeros((cell_count, 4, 3), dtype=np.float64)
    return (
        tetrahedra,
        neighbors,
        neighbor_local,
        facet_triples,
        boundary_face_id,
        periodic_shift,
        vertex_shifts,
        redundant_mask,
    )


def _periodic_tiling_setup(
    positions: np.ndarray,
    radii: np.ndarray,
    periodic_box: ParticleBox,
    bounding_sphere_scale: float,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    lower = np.asarray(periodic_box.lower, dtype=np.float64)
    upper = np.asarray(periodic_box.upper, dtype=np.float64)
    lengths = upper - lower
    periodic_axes = periodic_box.periodic_axes
    grain_count = positions.shape[0]

    wrap_index = np.zeros((grain_count, 3), dtype=np.int32)
    wrapped = positions.copy()
    for axis in range(3):
        if periodic_axes[axis]:
            wrap = np.floor((positions[:, axis] - lower[axis]) / lengths[axis]).astype(
                np.int32
            )
            wrap_index[:, axis] = wrap
            wrapped[:, axis] = (
                positions[:, axis] - wrap.astype(np.float64) * lengths[axis]
            )

    ranges = [(-1, 0, 1) if p else (0,) for p in periodic_axes]
    shifts = [(0, 0, 0)] + [
        (sx, sy, sz)
        for sx in ranges[0]
        for sy in ranges[1]
        for sz in ranges[2]
        if (sx, sy, sz) != (0, 0, 0)
    ]
    shift_arr = np.asarray(shifts, dtype=np.int32)
    tile_count = shift_arr.shape[0]
    img_pts = (
        wrapped[None, :, :]
        + (shift_arr.astype(np.float64) * lengths[None, :])[:, None, :]
    ).reshape((-1, 3))
    img_weights = np.tile(radii * radii, tile_count)
    img_grain = np.tile(np.arange(grain_count, dtype=np.int32), tile_count)
    img_shift = np.repeat(shift_arr, grain_count, axis=0)
    real_image_count = img_pts.shape[0]

    non_periodic = tuple(axis for axis in range(3) if not periodic_axes[axis])
    vpts, vweights, vfaces = _virtual_wall_spheres(
        lower,
        upper,
        bounding_sphere_scale,
        non_periodic,
        shift_arr.astype(np.float64),
        lengths,
    )
    all_pts = np.vstack((img_pts, vpts)) if vpts.shape[0] > 0 else img_pts
    all_weights = (
        np.concatenate((img_weights, vweights)) if vpts.shape[0] > 0 else img_weights
    )
    return (
        all_pts,
        all_weights,
        wrapped,
        wrap_index,
        img_grain,
        img_shift,
        vfaces,
        lengths,
        real_image_count,
    )


def _extract_periodic_cells(
    tets_raw: np.ndarray,
    wrapped: np.ndarray,
    img_grain: np.ndarray,
    img_shift: np.ndarray,
    lengths: np.ndarray,
    real_image_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    kept: dict[
        tuple[tuple[int, tuple[int, int, int]], ...],
        tuple[tuple[int, int, int, int], tuple[tuple[int, int, int], ...]],
    ] = {}
    for raw in tets_raw:
        if np.any(raw >= real_image_count):
            continue
        shifts_raw = [
            (int(img_shift[v, 0]), int(img_shift[v, 1]), int(img_shift[v, 2]))
            for v in raw
        ]
        if (0, 0, 0) not in shifts_raw:
            continue
        verts = [(int(img_grain[raw[idx]]), shifts_raw[idx]) for idx in range(4)]
        key, anchor = _translation_canonical_key(verts)
        if key in kept:
            continue
        ax, ay, az = anchor
        rel_shifts = tuple((sx - ax, sy - ay, sz - az) for _, (sx, sy, sz) in verts)
        grain_ids = (verts[0][0], verts[1][0], verts[2][0], verts[3][0])
        tet_pts = (
            wrapped[np.asarray(grain_ids, dtype=np.int32)]
            + np.asarray(rel_shifts, dtype=np.float64) * lengths[None, :]
        )
        kept[key] = _ensure_positive_tet(tet_pts, grain_ids, rel_shifts)

    if not kept:
        raise ValueError(
            "Periodic Laguerre triangulation produced no valid unit-cell tetrahedra."
        )
    ordered_cells = sorted(kept.values())
    cell_count = len(ordered_cells)
    tetrahedra = np.empty((cell_count, 4), dtype=np.int32)
    rel_shift_arr = np.empty((cell_count, 4, 3), dtype=np.int32)
    for ti, (grain_ids, shifts) in enumerate(ordered_cells):
        tetrahedra[ti] = grain_ids
        rel_shift_arr[ti] = shifts
    return tetrahedra, rel_shift_arr


def _periodic_virtual_facet_map(
    tets_raw: np.ndarray,
    img_grain: np.ndarray,
    img_shift: np.ndarray,
    vfaces: np.ndarray,
    real_image_count: int,
    /,
) -> dict[tuple[tuple[int, tuple[int, int, int]], ...], int]:
    mapping: dict[tuple[tuple[int, tuple[int, int, int]], ...], int] = {}
    if vfaces.shape[0] == 0:
        return mapping
    for raw in tets_raw:
        real_v = [int(v) for v in raw if v < real_image_count]
        virt_v = [int(v) for v in raw if v >= real_image_count]
        if len(real_v) == 3 and len(virt_v) == 1:
            fverts = [
                (
                    int(img_grain[v]),
                    (
                        int(img_shift[v, 0]),
                        int(img_shift[v, 1]),
                        int(img_shift[v, 2]),
                    ),
                )
                for v in real_v
            ]
            fkey, _ = _translation_canonical_key(fverts)
            mapping[fkey] = int(vfaces[virt_v[0] - real_image_count])
    return mapping


def _pair_periodic_facets(
    wrapped: np.ndarray,
    tetrahedra: np.ndarray,
    rel_shift_arr: np.ndarray,
    lengths: np.ndarray,
    virtual_facet_face: dict[tuple[tuple[int, tuple[int, int, int]], ...], int],
    all_periodic: bool,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cell_count = tetrahedra.shape[0]
    facet_triples = np.empty((cell_count, 4, 3), dtype=np.int32)
    facet_map: dict[
        tuple[tuple[int, tuple[int, int, int]], ...],
        list[tuple[int, int, tuple[int, int, int]]],
    ] = {}
    for ti in range(cell_count):
        for k, (a, b, c) in enumerate(_LOCAL_FACET_VERTICES):
            facet_triples[ti, k] = (
                tetrahedra[ti, a],
                tetrahedra[ti, b],
                tetrahedra[ti, c],
            )
            fverts = [
                (
                    int(tetrahedra[ti, idx]),
                    (
                        int(rel_shift_arr[ti, idx, 0]),
                        int(rel_shift_arr[ti, idx, 1]),
                        int(rel_shift_arr[ti, idx, 2]),
                    ),
                )
                for idx in (a, b, c)
            ]
            fkey, fanchor = _translation_canonical_key(fverts)
            facet_map.setdefault(fkey, []).append((ti, k, fanchor))

    neighbors = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)
    neighbor_local = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)
    boundary_face_id = np.full((cell_count, 4), PFV_INTERIOR_FACET, dtype=np.int32)
    periodic_shift = np.zeros((cell_count, 4, 3), dtype=np.float64)

    for fkey, owners in facet_map.items():
        if len(owners) == 2:
            (t1, k1, a1), (t2, k2, a2) = owners
            delta = (
                np.asarray(
                    (a1[0] - a2[0], a1[1] - a2[1], a1[2] - a2[2]), dtype=np.float64
                )
                * lengths
            )
            neighbors[t1, k1] = t2
            neighbor_local[t1, k1] = k2
            periodic_shift[t1, k1] = delta
            neighbors[t2, k2] = t1
            neighbor_local[t2, k2] = k1
            periodic_shift[t2, k2] = -delta
        elif len(owners) == 1:
            if all_periodic:
                raise ValueError(
                    "Periodic Laguerre triangulation has an unpaired facet; "
                    "the periodic cell is too sparse or degenerate for 3x3x3 tiling."
                )
            t1, k1, _ = owners[0]
            if fkey in virtual_facet_face:
                boundary_face_id[t1, k1] = virtual_facet_face[fkey]
            else:
                a_loc, b_loc, c_loc = _LOCAL_FACET_VERTICES[k1]
                pa = (
                    wrapped[tetrahedra[t1, a_loc]]
                    + rel_shift_arr[t1, a_loc].astype(np.float64) * lengths
                )
                pb = (
                    wrapped[tetrahedra[t1, b_loc]]
                    + rel_shift_arr[t1, b_loc].astype(np.float64) * lengths
                )
                pc = (
                    wrapped[tetrahedra[t1, c_loc]]
                    + rel_shift_arr[t1, c_loc].astype(np.float64) * lengths
                )
                boundary_face_id[t1, k1] = _classify_face_by_normal(
                    np.cross(pb - pa, pc - pa)
                )
        else:
            raise ValueError(
                "Periodic Laguerre triangulation produced a non-manifold facet; "
                "increase packing density or periodic box size."
            )
    return neighbors, neighbor_local, facet_triples, boundary_face_id, periodic_shift


def _build_periodic_arrays(
    positions: np.ndarray,
    radii: np.ndarray,
    periodic_box: ParticleBox,
    bounding_sphere_scale: float,
    max_tetrahedra: int | None,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    grain_count = positions.shape[0]
    (
        all_pts,
        all_weights,
        wrapped,
        wrap_index,
        img_grain,
        img_shift,
        vfaces,
        lengths,
        real_image_count,
    ) = _periodic_tiling_setup(positions, radii, periodic_box, bounding_sphere_scale)
    tets_raw, vertex_map = _triangulate_packing(all_pts, all_weights, max_tetrahedra)
    redundant_mask = _check_primary_vertex_map(vertex_map, grain_count)
    virtual_facet_face = _periodic_virtual_facet_map(
        tets_raw, img_grain, img_shift, vfaces, real_image_count
    )
    tetrahedra, rel_shift_arr = _extract_periodic_cells(
        tets_raw, wrapped, img_grain, img_shift, lengths, real_image_count
    )
    (
        neighbors,
        neighbor_local,
        facet_triples,
        boundary_face_id,
        periodic_shift,
    ) = _pair_periodic_facets(
        wrapped,
        tetrahedra,
        rel_shift_arr,
        lengths,
        virtual_facet_face,
        all(periodic_box.periodic_axes),
    )
    # Shift from user's input positions[g] to each tetrahedron's local frame.
    vertex_shifts = (
        rel_shift_arr.astype(np.float64) - wrap_index[tetrahedra].astype(np.float64)
    ) * lengths[None, None, :]
    return (
        tetrahedra,
        neighbors,
        neighbor_local,
        facet_triples,
        boundary_face_id,
        periodic_shift,
        vertex_shifts,
        redundant_mask,
    )


# All 6 undirected local vertex pairs of a tetrahedron.
_LOCAL_EDGE_VERTICES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)


def _extract_unique_edges(
    tetrahedra: np.ndarray,
    vertex_shifts: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical unique triangulation edges and relative periodic shifts."""
    edge_map: dict[tuple[int, int, int, int, int], np.ndarray] = {}
    for ti in range(tetrahedra.shape[0]):
        tet = tetrahedra[ti]
        vshift = vertex_shifts[ti]
        for a, b in _LOCAL_EDGE_VERTICES:
            ga, gb = int(tet[a]), int(tet[b])
            if ga <= gb:
                delta = vshift[b] - vshift[a]
                u, v = ga, gb
            else:
                delta = vshift[a] - vshift[b]
                u, v = gb, ga
            quantized = (
                int(round(float(delta[0]) * 1.0e9)),
                int(round(float(delta[1]) * 1.0e9)),
                int(round(float(delta[2]) * 1.0e9)),
            )
            if u == v and quantized < (0, 0, 0):
                delta = -delta
                quantized = (-quantized[0], -quantized[1], -quantized[2])
            key = (u, v, quantized[0], quantized[1], quantized[2])
            if key not in edge_map:
                edge_map[key] = delta
    ordered_keys = sorted(edge_map.keys())
    edge_count = len(ordered_keys)
    edge_pairs = np.empty((edge_count, 2), dtype=np.int32)
    edge_shifts = np.empty((edge_count, 3), dtype=np.float64)
    for idx, key in enumerate(ordered_keys):
        edge_pairs[idx, 0] = key[0]
        edge_pairs[idx, 1] = key[1]
        edge_shifts[idx] = edge_map[key]
    return edge_pairs, edge_shifts


@final
class PFVTopologyEpoch(StrictModule, NonTrainableState):
    """Canonical host-built Laguerre triangulation topology epoch for PFV flow.

    All numerical arrays are deterministic, device-ready JAX arrays suitable
    for pure-JAX ``jax.jit`` / ``jax.grad`` execution in ``_pfv_flow``.
    """

    __strict_contract__ = True

    tetrahedra: Int32[PFVCellDim, Literal[4]]
    facet_neighbors: Int32[PFVCellDim, Literal[4]]
    facet_neighbor_local_index: Int32[PFVCellDim, Literal[4]]
    facet_grain_triples: Int32[PFVCellDim, Literal[4], Literal[3]]
    boundary_cell_mask: Bool[PFVCellDim]
    boundary_face_id: Int32[PFVCellDim, Literal[4]]
    periodic_facet_shift: Float64[PFVCellDim, Literal[4], Literal[3]]
    vertex_shifts: Float64[PFVCellDim, Literal[4], Literal[3]]
    edge_pairs: Int32[PFVEdgeDim, Literal[2]]
    edge_shifts: Float64[PFVEdgeDim, Literal[3]]
    redundant_grain_mask: Bool[PFVGrainDim]
    domain_lower: Float64[Literal[3]]
    domain_upper: Float64[Literal[3]]
    grain_count: Size[PFVGrainDim] = eqx.field(static=True)
    cell_count: Size[PFVCellDim] = eqx.field(static=True)
    edge_count: Size[PFVEdgeDim] = eqx.field(static=True)
    redundant_grain_count: int = eqx.field(static=True)
    boundary_mode: PFVBoundaryMode = eqx.field(static=True)
    periodic_axes: tuple[bool, bool, bool] = eqx.field(static=True)
    epoch_id: Identifier = eqx.field(static=True)


def _resolve_topology_boundary_config(
    boundary_mode: PFVBoundaryMode | None,
    bounds: tuple[ArrayLike, ArrayLike] | None,
    periodic_box: ParticleBox | None,
    /,
) -> tuple[
    PFVBoundaryMode,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
]:
    if periodic_box is not None:
        if periodic_box.ambient_dimension != 3:
            raise ValueError("PFV periodic_box must be 3-dimensional.")
        if not any(periodic_box.periodic_axes):
            raise ValueError("PFV periodic_box must declare at least one periodic axis.")
        if bounds is not None:
            raise ValueError("bounds cannot be provided together with periodic_box.")
        resolved_mode: PFVBoundaryMode = (
            "periodic"
            if boundary_mode is None
            else parse(boundary_mode, PFVBoundaryMode, "boundary_mode")
        )
        if resolved_mode != "periodic":
            raise ValueError("periodic_box requires boundary_mode='periodic' or None.")
        return resolved_mode, None, None

    resolved_mode = (
        ("bounding_spheres" if bounds is not None else "convex_hull")
        if boundary_mode is None
        else parse(boundary_mode, PFVBoundaryMode, "boundary_mode")
    )
    if resolved_mode == "periodic":
        raise ValueError("boundary_mode='periodic' requires a periodic_box.")
    if bounds is not None:
        bounds_lower, bounds_upper = _validate_bounds_pair(bounds)
        return resolved_mode, bounds_lower, bounds_upper
    return resolved_mode, None, None


@final
class PFVTopologyPlan(StrictModule, NonTrainableState):
    """Deterministic Laguerre PFV topology configuration.

    ``max_tetrahedra`` bounds the finite cells at each native insertion,
    including virtual-wall sites and periodic images, not just retained pores.
    """

    boundary_mode: PFVBoundaryMode = eqx.field(static=True)
    bounds_lower: tuple[float, float, float] | None = eqx.field(static=True)
    bounds_upper: tuple[float, float, float] | None = eqx.field(static=True)
    periodic_box: ParticleBox | None
    bounding_sphere_scale: float = eqx.field(static=True)
    max_tetrahedra: int | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        boundary_mode: PFVBoundaryMode | None = None,
        bounds: tuple[ArrayLike, ArrayLike] | None = None,
        periodic_box: ParticleBox | None = None,
        bounding_sphere_scale: float = 100.0,
        max_tetrahedra: int | None = None,
        plan_id: str | None = None,
    ) -> None:
        resolved_mode, bounds_lower, bounds_upper = _resolve_topology_boundary_config(
            boundary_mode, bounds, periodic_box
        )
        scale = float(bounding_sphere_scale)
        if not math.isfinite(scale) or scale < 5.0:
            raise ValueError("bounding_sphere_scale must be finite and at least 5.0.")

        limit: int | None
        if max_tetrahedra is None:
            limit = None
        elif isinstance(max_tetrahedra, bool) or not isinstance(
            max_tetrahedra, (int, np.integer)
        ):
            raise TypeError("max_tetrahedra must be a positive integer or None.")
        else:
            limit = int(max_tetrahedra)
            if limit < 1:
                raise ValueError("max_tetrahedra must be positive.")

        self.boundary_mode = resolved_mode
        self.bounds_lower = bounds_lower
        self.bounds_upper = bounds_upper
        self.periodic_box = periodic_box
        self.bounding_sphere_scale = scale
        self.max_tetrahedra = limit
        generated = canonical_fingerprint(
            {
                "kind": "pfv-topology-plan",
                "boundary_mode": resolved_mode,
                "bounds_lower": None if bounds_lower is None else list(bounds_lower),
                "bounds_upper": None if bounds_upper is None else list(bounds_upper),
                "periodic_box": None if periodic_box is None else periodic_box.box_id,
                "bounding_sphere_scale": scale,
                "max_tetrahedra": limit,
            }
        )
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be non-empty.")

    def build(self, positions: ArrayLike, radii: ArrayLike, /) -> PFVTopologyEpoch:
        """Build one canonical PFV topology epoch for the given sphere packing."""
        if not meshcore_available():
            raise RuntimeError(
                "Native meshcore library is unavailable; PFV Laguerre triangulation "
                "requires phydrax-meshcore."
            )
        pos, rad = _validate_positions_and_radii(positions, radii)
        grain_count = pos.shape[0]

        match self.boundary_mode:
            case "convex_hull" | "bounding_spheres":
                if self.bounds_lower is not None and self.bounds_upper is not None:
                    lower = np.asarray(self.bounds_lower, dtype=np.float64)
                    upper = np.asarray(self.bounds_upper, dtype=np.float64)
                else:
                    lower, upper = _default_domain_bounds(pos, rad)
                periodic_axes = (False, False, False)
                (
                    tetrahedra,
                    neighbors,
                    neighbor_local,
                    facet_triples,
                    boundary_face_id,
                    periodic_shift,
                    vertex_shifts,
                    redundant_mask,
                ) = _build_bounded_arrays(
                    pos,
                    rad,
                    lower,
                    upper,
                    self.boundary_mode,
                    self.bounding_sphere_scale,
                    self.max_tetrahedra,
                )
            case "periodic":
                if self.periodic_box is None:
                    raise RuntimeError(
                        "Periodic PFVTopologyPlan is missing periodic_box."
                    )
                lower = np.asarray(self.periodic_box.lower, dtype=np.float64)
                upper = np.asarray(self.periodic_box.upper, dtype=np.float64)
                px, py, pz = self.periodic_box.periodic_axes
                periodic_axes = (px, py, pz)
                (
                    tetrahedra,
                    neighbors,
                    neighbor_local,
                    facet_triples,
                    boundary_face_id,
                    periodic_shift,
                    vertex_shifts,
                    redundant_mask,
                ) = _build_periodic_arrays(
                    pos,
                    rad,
                    self.periodic_box,
                    self.bounding_sphere_scale,
                    self.max_tetrahedra,
                )
            case _:
                assert_never(self.boundary_mode)

        boundary_cell_mask = np.any(boundary_face_id >= 0, axis=-1)
        edge_pairs, edge_shifts = _extract_unique_edges(tetrahedra, vertex_shifts)
        cell_count = tetrahedra.shape[0]
        edge_count = edge_pairs.shape[0]
        redundant_count = int(np.sum(redundant_mask))
        epoch_id = canonical_fingerprint(
            {
                "kind": "pfv-topology-epoch",
                "plan_id": self.plan_id,
                "boundary_mode": self.boundary_mode,
                "periodic_axes": list(periodic_axes),
                "grain_count": grain_count,
                "cell_count": cell_count,
                "edge_count": edge_count,
                "redundant_grain_count": redundant_count,
                "arrays": array_tree_fingerprint(
                    {
                        "tetrahedra": tetrahedra,
                        "facet_neighbors": neighbors,
                        "facet_neighbor_local_index": neighbor_local,
                        "facet_grain_triples": facet_triples,
                        "boundary_face_id": boundary_face_id,
                        "periodic_facet_shift": periodic_shift,
                        "vertex_shifts": vertex_shifts,
                        "edge_pairs": edge_pairs,
                        "edge_shifts": edge_shifts,
                        "redundant_grain_mask": redundant_mask,
                        "domain_lower": lower,
                        "domain_upper": upper,
                    }
                ),
            }
        )
        return PFVTopologyEpoch(
            jnp.asarray(tetrahedra, dtype=jnp.int32),
            jnp.asarray(neighbors, dtype=jnp.int32),
            jnp.asarray(neighbor_local, dtype=jnp.int32),
            jnp.asarray(facet_triples, dtype=jnp.int32),
            jnp.asarray(boundary_cell_mask, dtype=jnp.bool_),
            jnp.asarray(boundary_face_id, dtype=jnp.int32),
            jnp.asarray(periodic_shift, dtype=jnp.float64),
            jnp.asarray(vertex_shifts, dtype=jnp.float64),
            jnp.asarray(edge_pairs, dtype=jnp.int32),
            jnp.asarray(edge_shifts, dtype=jnp.float64),
            jnp.asarray(redundant_mask, dtype=jnp.bool_),
            jnp.asarray(lower, dtype=jnp.float64),
            jnp.asarray(upper, dtype=jnp.float64),
            grain_count,
            cell_count,
            edge_count,
            redundant_count,
            self.boundary_mode,
            periodic_axes,
            epoch_id,
        )


def build_pfv_topology(
    positions: ArrayLike,
    radii: ArrayLike,
    /,
    *,
    bounds: tuple[ArrayLike, ArrayLike] | None = None,
    periodic_box: ParticleBox | None = None,
    boundary_mode: PFVBoundaryMode | None = None,
    bounding_sphere_scale: float = 100.0,
    max_tetrahedra: int | None = None,
) -> PFVTopologyEpoch:
    """Build a deterministic 3D Laguerre PFV topology epoch via native meshcore."""
    plan = PFVTopologyPlan(
        boundary_mode=boundary_mode,
        bounds=bounds,
        periodic_box=periodic_box,
        bounding_sphere_scale=bounding_sphere_scale,
        max_tetrahedra=max_tetrahedra,
    )
    return plan.build(positions, radii)


__all__ = [
    "PFV_FACE_X_MAX",
    "PFV_FACE_X_MIN",
    "PFV_FACE_Y_MAX",
    "PFV_FACE_Y_MIN",
    "PFV_FACE_Z_MAX",
    "PFV_FACE_Z_MIN",
    "PFV_INTERIOR_FACET",
    "PFVBoundaryMode",
    "PFVCellDim",
    "PFVEdgeDim",
    "PFVGrainDim",
    "PFVTopologyEpoch",
    "PFVTopologyPlan",
    "build_pfv_topology",
]
