#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pure-JAX 3D face clipping, 4-point manifold reduction, and active-edge validation.

Provides fixed-capacity contact manifold generation for Minkowski-rounded convex
cores by combining ``convex_core_proximity``, ``convex_core_contact_face``, 2D
segment/polygon clipping (Cyrus-Beck and Sutherland-Hodgman), deepest + max-area
4-point manifold reduction, and triangle-mesh active-edge / Voronoi-plane
validation eliminating internal ghost-edge snagging.
"""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._admissibility import AdmissibilityHeader, safe_norm
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar, positive_finite_float, positive_integer
from ...geometry._convex_core import convex_core_contact_face, ConvexCoreParameters
from ...geometry._gjk_epa import (
    convex_core_proximity,
    EPAPolicy,
    GJKPolicy,
)
from ...typing import checked, ConvertibleToArray
from ._distance import contact_tangent_basis


@final
class ContactManifoldClipPolicy(StrictModule, NonTrainableState):
    """Immutable fixed-capacity policy for 3D contact manifold face clipping."""

    max_polygon_vertices: int = eqx.field(static=True)
    max_manifold_points: int = eqx.field(static=True)
    speculative_distance: float = eqx.field(static=True)
    face_alignment_threshold: float = eqx.field(static=True)
    clip_tolerance: float = eqx.field(static=True)
    parallel_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_polygon_vertices: int = 16,
        max_manifold_points: int = 4,
        speculative_distance: float = 1.0e-4,
        face_alignment_threshold: float = 0.85,
        clip_tolerance: float = 1.0e-10,
        parallel_tolerance: float = 1.0e-6,
    ) -> None:
        max_poly = positive_integer(max_polygon_vertices, "max_polygon_vertices")
        if max_poly < 8:
            raise ValueError("max_polygon_vertices must be at least 8.")
        max_pts = positive_integer(max_manifold_points, "max_manifold_points")
        if max_pts != 4:
            raise ValueError(
                "max_manifold_points must be 4 for the fixed 4-point manifold."
            )
        spec_dist = finite_real_scalar(speculative_distance, "speculative_distance")
        if spec_dist < 0.0:
            raise ValueError("speculative_distance must be nonnegative.")
        align = finite_real_scalar(face_alignment_threshold, "face_alignment_threshold")
        if not 0.0 <= align <= 1.0:
            raise ValueError("face_alignment_threshold must lie in [0, 1].")
        c_tol = positive_finite_float(clip_tolerance, "clip_tolerance")
        p_tol = positive_finite_float(parallel_tolerance, "parallel_tolerance")
        self.max_polygon_vertices = max_poly
        self.max_manifold_points = max_pts
        self.speculative_distance = spec_dist
        self.face_alignment_threshold = align
        self.clip_tolerance = c_tol
        self.parallel_tolerance = p_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "contact-manifold-clip-policy",
                "max_polygon_vertices": max_poly,
                "max_manifold_points": max_pts,
                "speculative_distance": spec_dist,
                "face_alignment_threshold": align,
                "clip_tolerance": c_tol,
                "parallel_tolerance": p_tol,
            }
        )


@final
class ClippedContactManifold(StrictModule):
    """Fixed-capacity 4-point world-space contact manifold between two convex cores."""

    points_a: Array
    points_b: Array
    normal: Array
    signed_distances: Array
    active_mask: Array
    num_contacts: Array
    clipped_vertex_count: Array
    clip_overflow: Array
    proximity_admissibility: AdmissibilityHeader
    regularity_margin: Array


@final
class TriangleAdjacencyContactResult(StrictModule):
    """Validated contact normal and status after active-edge and Voronoi-plane checks."""

    corrected_normal: Array
    is_valid: Array
    was_corrected: Array
    on_edge_mask: Array
    face_normal: Array


def _cross2d(a: Array, b: Array, /) -> Array:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _clip_segment_segment_2d_core(
    a0_: Array,
    a1_: Array,
    b0_: Array,
    b1_: Array,
    /,
    *,
    parallel_tolerance: Array,
    tolerance: Array,
    collinear_tolerance: Array,
) -> tuple[Array, Array]:
    """Internal 2D segment-segment clip with explicit perpendicular collinearity gate."""
    dtype = a0_.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = tolerance
    p_tol = parallel_tolerance

    da = a1_ - a0_
    db = b1_ - b0_
    la2 = jnp.dot(da, da)
    lb2 = jnp.dot(db, db)
    valid_a = la2 > tol * tol
    valid_b = lb2 > tol * tol
    safe_la2 = jnp.where(valid_a, la2, one)

    det = _cross2d(da, db)
    is_parallel = (det * det) <= (p_tol * p_tol) * la2 * lb2

    # Parallel overlap projection onto segment A gated on perpendicular collinearity.
    w = b0_ - a0_
    t0 = jnp.dot(w, da) / safe_la2
    t1 = jnp.dot(b1_ - a0_, da) / safe_la2
    t_lo = jnp.maximum(zero, jnp.minimum(t0, t1))
    t_hi = jnp.minimum(one, jnp.maximum(t0, t1))
    len_a = jnp.sqrt(safe_la2)
    overlap_len = (t_hi - t_lo) * len_a
    collinear = jnp.abs(_cross2d(w, da)) <= collinear_tolerance * len_a
    par_two = valid_a & valid_b & collinear & (overlap_len > tol)
    par_one = valid_a & valid_b & collinear & (~par_two) & (overlap_len >= -tol)
    t_mid = jnp.clip(jnp.asarray(0.5, dtype=dtype) * (t_lo + t_hi), zero, one)
    p_par0 = a0_ + jnp.where(par_two, t_lo, t_mid) * da
    p_par1 = a0_ + t_hi * da
    par_pts = jnp.stack((p_par0, p_par1), axis=0)
    par_count = jnp.where(
        par_two,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(
            par_one, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        ),
    )

    # Non-parallel crossing intersection via 2D Cramer cross products.
    safe_det = jnp.where(jnp.abs(det) > tol * tol, det, one)
    s = _cross2d(w, db) / safe_det
    u = _cross2d(w, da) / safe_det
    cross_hit = (
        valid_a
        & valid_b
        & (s >= -tol)
        & (s <= one + tol)
        & (u >= -tol)
        & (u <= one + tol)
    )
    p_cross = a0_ + jnp.clip(s, zero, one) * da
    cross_pts = jnp.stack((p_cross, p_cross), axis=0)
    cross_count = jnp.where(
        cross_hit, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
    )

    points = jnp.where(is_parallel, par_pts, cross_pts)
    count = jnp.where(is_parallel, par_count, cross_count)
    return points, count


def clip_segment_segment_2d(
    a0: ConvertibleToArray,
    a1: ConvertibleToArray,
    b0: ConvertibleToArray,
    b1: ConvertibleToArray,
    /,
    *,
    parallel_tolerance: float = 1.0e-6,
    tolerance: float = 1.0e-10,
) -> tuple[Array, Array]:
    """Clip two 2D segments, returning ``(points_2d, count)`` with shape ``(2, 2)``.

    For collinear parallel overlapping segments, returns both overlap endpoints
    (``count == 2``).  For crossing non-parallel segments or single-endpoint
    collinear contact, returns the single intersection point (``count == 1``).
    Disjoint (including parallel non-collinear) segments return ``count == 0``.
    """
    a0_ = jnp.asarray(a0)
    dtype = a0_.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
        a0_ = a0_.astype(dtype)
    a1_ = jnp.asarray(a1, dtype=dtype)
    b0_ = jnp.asarray(b0, dtype=dtype)
    b1_ = jnp.asarray(b1, dtype=dtype)
    if a0_.shape != (2,) or a1_.shape != (2,) or b0_.shape != (2,) or b1_.shape != (2,):
        raise ValueError("clip_segment_segment_2d inputs must have shape (2,).")
    tol = jnp.asarray(tolerance, dtype=dtype)
    p_tol = jnp.asarray(parallel_tolerance, dtype=dtype)
    return _clip_segment_segment_2d_core(
        a0_,
        a1_,
        b0_,
        b1_,
        parallel_tolerance=p_tol,
        tolerance=tol,
        collinear_tolerance=tol,
    )


def _polygon_signed_area_2d(vertices: Array, count: Array, /) -> Array:
    """Twice the signed area of a padded 2D polygon of ``count`` vertices."""
    dtype = vertices.dtype
    cap = vertices.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)

    def body(i: int, acc: Array) -> Array:
        idx = jnp.asarray(i, dtype=jnp.int32)
        active = idx < count
        nxt = jnp.where(
            idx + jnp.asarray(1, dtype=jnp.int32) < count,
            idx + jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        term = _cross2d(vertices[idx], vertices[nxt])
        return acc + jnp.where(active, term, zero)

    return jax.lax.fori_loop(0, cap, body, zero)


def _deduplicate_polygon_2d(
    vertices: Array,
    count: Array,
    tol: Array,
    /,
) -> tuple[Array, Array]:
    """Remove consecutive near-duplicate vertices from a padded 2D polygon."""
    cap = vertices.shape[0]
    dtype = vertices.dtype
    tol2 = tol * tol

    def body(i: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        out, out_count = carry
        idx = jnp.asarray(i, dtype=jnp.int32)
        active = idx < count
        pt = vertices[idx]
        has_prev = out_count > jnp.asarray(0, dtype=jnp.int32)
        prev_idx = jnp.maximum(
            out_count - jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        )
        diff_prev = pt - out[prev_idx]
        distinct_prev = (~has_prev) | (jnp.dot(diff_prev, diff_prev) > tol2)
        keep = active & distinct_prev
        slot = jnp.where(keep, out_count, jnp.asarray(cap, dtype=jnp.int32))
        out = out.at[slot].set(pt, mode="drop")
        out_count = out_count + keep.astype(jnp.int32)
        return out, out_count

    dedup_verts, dedup_count = jax.lax.fori_loop(
        0,
        cap,
        body,
        (jnp.zeros((cap, 2), dtype=dtype), jnp.asarray(0, dtype=jnp.int32)),
    )
    # Drop closing duplicate if last vertex coincides with first vertex.
    last_idx = jnp.maximum(
        dedup_count - jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
    )
    wrap_diff = dedup_verts[last_idx] - dedup_verts[0]
    drop_last = (dedup_count > jnp.asarray(1, dtype=jnp.int32)) & (
        jnp.dot(wrap_diff, wrap_diff) <= tol2
    )
    final_count = dedup_count - drop_last.astype(jnp.int32)
    return dedup_verts, final_count


def clip_polygon_polygon_2d(
    subject_vertices: ConvertibleToArray,
    subject_count: ConvertibleToArray,
    clip_vertices: ConvertibleToArray,
    clip_count: ConvertibleToArray,
    /,
    *,
    max_polygon_vertices: int = 16,
    tolerance: float = 1.0e-10,
) -> tuple[Array, Array, Array]:
    """Fixed-capacity Sutherland-Hodgman clipping of ``subject`` against convex ``clip``.

    Returns ``(clipped_vertices, clipped_count, overflow)`` where
    ``clipped_vertices`` has shape ``(max_polygon_vertices, 2)``.  Both CCW and
    CW clip polygons are accepted (winding is detected from signed area).
    """
    max_v = positive_integer(max_polygon_vertices, "max_polygon_vertices")
    tol_val = positive_finite_float(tolerance, "tolerance")
    subj = jnp.asarray(subject_vertices)
    dtype = subj.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
        subj = subj.astype(dtype)
    clip = jnp.asarray(clip_vertices, dtype=dtype)
    if subj.ndim != 2 or subj.shape[1] != 2 or clip.ndim != 2 or clip.shape[1] != 2:
        raise ValueError("Polygon vertices must have shape (N, 2).")
    s_count = jnp.asarray(subject_count, dtype=jnp.int32).reshape(())
    c_count = jnp.asarray(clip_count, dtype=jnp.int32).reshape(())

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(tol_val, dtype=dtype)
    max_v_i32 = jnp.asarray(max_v, dtype=jnp.int32)

    area2 = _polygon_signed_area_2d(clip, c_count)
    side_sign = jnp.where(area2 >= zero, one, -one)

    # Seed fixed-capacity buffer with subject polygon.
    init_poly = jnp.zeros((max_v, 2), dtype=dtype)
    copy_len = min(subj.shape[0], max_v)
    init_poly = init_poly.at[:copy_len].set(subj[:copy_len])
    init_overflow = s_count > max_v_i32
    init_count = jnp.minimum(s_count, max_v_i32)

    def clip_edge_body(
        e: int,
        carry: tuple[Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        poly, p_count, overflow = carry
        e_i32 = jnp.asarray(e, dtype=jnp.int32)
        edge_active = (
            (e_i32 < c_count)
            & (c_count >= jnp.asarray(3, dtype=jnp.int32))
            & (p_count > jnp.asarray(0, dtype=jnp.int32))
        )
        e_next = jnp.where(
            e_i32 + jnp.asarray(1, dtype=jnp.int32) < c_count,
            e_i32 + jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        c0 = clip[e_i32]
        c1 = clip[e_next]
        edge_vec = c1 - c0
        edge_len = safe_norm(edge_vec, axis=-1)
        valid_edge = edge_active & (edge_len > tol)
        inward = side_sign * jnp.stack((-edge_vec[1], edge_vec[0]))
        edge_tol = tol * jnp.maximum(edge_len, one)

        def vert_body(
            i: int,
            inner: tuple[Array, Array, Array],
        ) -> tuple[Array, Array, Array]:
            nxt_poly, nxt_count, ov = inner
            i_i32 = jnp.asarray(i, dtype=jnp.int32)
            v_active = valid_edge & (i_i32 < p_count)
            i_next = jnp.where(
                i_i32 + jnp.asarray(1, dtype=jnp.int32) < p_count,
                i_i32 + jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            a = poly[i_i32]
            b = poly[i_next]
            fa = jnp.dot(a - c0, inward)
            fb = jnp.dot(b - c0, inward)
            a_in = fa >= -edge_tol
            b_in = fb >= -edge_tol

            denom = fa - fb
            safe_denom = jnp.where(
                jnp.abs(denom) > jnp.asarray(1.0e-15, dtype=dtype), denom, one
            )
            t = jnp.clip(fa / safe_denom, zero, one)
            p_int = a + t * (b - a)

            # Emit up to 2 points:
            # a_in & b_in -> [b]
            # a_in & ~b_in -> [p_int]
            # ~a_in & b_in -> [p_int, b]
            # ~a_in & ~b_in -> []
            emit1 = v_active & (a_in | b_in)
            pt1 = jnp.where(a_in & b_in, b, p_int)
            emit2 = v_active & (~a_in) & b_in

            slot1 = jnp.where(emit1 & (nxt_count < max_v_i32), nxt_count, max_v_i32)
            ov = ov | (emit1 & (nxt_count >= max_v_i32))
            nxt_poly = nxt_poly.at[slot1].set(pt1, mode="drop")
            nxt_count = nxt_count + (emit1 & (nxt_count < max_v_i32)).astype(jnp.int32)

            slot2 = jnp.where(emit2 & (nxt_count < max_v_i32), nxt_count, max_v_i32)
            ov = ov | (emit2 & (nxt_count >= max_v_i32))
            nxt_poly = nxt_poly.at[slot2].set(b, mode="drop")
            nxt_count = nxt_count + (emit2 & (nxt_count < max_v_i32)).astype(jnp.int32)
            return nxt_poly, nxt_count, ov

        new_poly, new_count, new_ov = jax.lax.fori_loop(
            0,
            max_v,
            vert_body,
            (
                jnp.zeros((max_v, 2), dtype=dtype),
                jnp.asarray(0, dtype=jnp.int32),
                overflow,
            ),
        )
        out_poly = jnp.where(valid_edge, new_poly, poly)
        out_count = jnp.where(valid_edge, new_count, p_count)
        return out_poly, out_count, new_ov

    clipped_raw, count_raw, overflow = jax.lax.fori_loop(
        0,
        clip.shape[0],
        clip_edge_body,
        (init_poly, init_count, init_overflow),
    )
    clipped, count = _deduplicate_polygon_2d(
        clipped_raw, count_raw, tol * jnp.asarray(10.0, dtype=dtype)
    )
    return clipped, count, overflow


def _clip_segment_polygon_2d(
    s0: Array,
    s1: Array,
    clip_vertices: Array,
    clip_count: Array,
    tol: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Cyrus-Beck clipping of 2D segment ``s0->s1`` against a convex polygon.

    Returns ``(params_t: (2,), count: int32, valid_mask: (2,))`` with ``t in [0, 1]``.
    """
    dtype = s0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    d = s1 - s0
    area2 = _polygon_signed_area_2d(clip_vertices, clip_count)
    side_sign = jnp.where(area2 >= zero, one, -one)

    def body(e: int, carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        t_lo, t_hi, feasible = carry
        e_i32 = jnp.asarray(e, dtype=jnp.int32)
        active = (e_i32 < clip_count) & (clip_count >= jnp.asarray(3, dtype=jnp.int32))
        e_next = jnp.where(
            e_i32 + jnp.asarray(1, dtype=jnp.int32) < clip_count,
            e_i32 + jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        c0 = clip_vertices[e_i32]
        c1 = clip_vertices[e_next]
        edge = c1 - c0
        edge_len = safe_norm(edge, axis=-1)
        valid_e = active & (edge_len > tol)
        inward = side_sign * jnp.stack((-edge[1], edge[0]))
        edge_tol = tol * jnp.maximum(edge_len, one)

        num = jnp.dot(
            c0 - s0, inward
        )  # need dot(s0 + t d - c0, inward) >= 0 <=> t * denom >= num
        denom = jnp.dot(d, inward)
        par = jnp.abs(denom) <= tol * jnp.maximum(edge_len, one)
        safe_denom = jnp.where(par, one, denom)
        t_cross = num / safe_denom

        par_outside = par & (num > edge_tol)
        entering = (~par) & (denom > zero)
        exiting = (~par) & (denom < zero)

        next_lo = jnp.where(valid_e & entering, jnp.maximum(t_lo, t_cross), t_lo)
        next_hi = jnp.where(valid_e & exiting, jnp.minimum(t_hi, t_cross), t_hi)
        next_feas = feasible & (~(valid_e & par_outside))
        return next_lo, next_hi, next_feas

    t_lo, t_hi, feasible = jax.lax.fori_loop(
        0,
        clip_vertices.shape[0],
        body,
        (zero, one, jnp.asarray(True, dtype=jnp.bool_)),
    )
    t_lo_c = jnp.clip(t_lo, zero, one)
    t_hi_c = jnp.clip(t_hi, zero, one)
    has_two = feasible & ((t_hi_c - t_lo_c) > tol)
    has_one = feasible & (~has_two) & ((t_hi - t_lo) >= -tol)
    t_mid = jnp.clip(jnp.asarray(0.5, dtype=dtype) * (t_lo_c + t_hi_c), zero, one)
    params = jnp.stack((jnp.where(has_two, t_lo_c, t_mid), t_hi_c))
    count = jnp.where(
        has_two,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(
            has_one, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        ),
    )
    mask = jnp.stack((has_two | has_one, has_two))
    return params, count, mask


def reduce_contact_manifold_4pt(
    points: ConvertibleToArray,
    depths: ConvertibleToArray,
    active_mask: ConvertibleToArray,
    normal: ConvertibleToArray | None = None,
    /,
) -> tuple[Array, Array, Array]:
    """Reduce up to ``M`` candidate contacts to at most 4 via deepest + max-area quad.

    Accepts ``points`` of shape ``(M, 3)`` (or ``(M, 2)``), penetration
    ``depths`` of shape ``(M,)`` (larger = deeper), boolean ``active_mask`` of
    shape ``(M,)``, and optional unit ``normal`` of shape ``(3,)`` (defaults to
    ``(0, 0, 1)`` for 2D inputs).

    Returns ``(selected_indices, selected_mask, count)`` of shapes ``(4,)``,
    ``(4,)``, and scalar ``int32``.
    """
    pts_raw = jnp.asarray(points)
    dtype = pts_raw.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
        pts_raw = pts_raw.astype(dtype)
    if pts_raw.ndim != 2 or pts_raw.shape[1] not in (2, 3):
        raise ValueError("points must have shape (M, 2) or (M, 3).")
    m = pts_raw.shape[0]
    if pts_raw.shape[1] == 2:
        pts = jnp.concatenate((pts_raw, jnp.zeros((m, 1), dtype=dtype)), axis=-1)
        n = (
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)
            if normal is None
            else jnp.asarray(normal, dtype=dtype)
        )
    else:
        pts = pts_raw
        if normal is None:
            raise ValueError(
                "normal is required for 3D points in reduce_contact_manifold_4pt."
            )
        n = jnp.asarray(normal, dtype=dtype)
    if n.shape != (3,):
        raise ValueError(f"normal must have shape (3,), got {n.shape}.")
    depths_ = jnp.asarray(depths, dtype=dtype)
    mask = jnp.asarray(active_mask, dtype=jnp.bool_)
    if depths_.shape != (m,) or mask.shape != (m,):
        raise ValueError("depths and active_mask must have shape (M,).")

    zero = jnp.asarray(0.0, dtype=dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
    indices = jnp.arange(m, dtype=jnp.int32)
    valid_count = jnp.sum(mask).astype(jnp.int32)

    # Compact path when valid_count <= 4.
    def compact_body(
        i: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        sel_idx, sel_mask, cur = carry
        idx_i = jnp.asarray(i, dtype=jnp.int32)
        keep = mask[idx_i] & (cur < jnp.asarray(4, dtype=jnp.int32))
        slot = jnp.where(keep, cur, jnp.asarray(4, dtype=jnp.int32))
        sel_idx = sel_idx.at[slot].set(idx_i, mode="drop")
        sel_mask = sel_mask.at[slot].set(jnp.asarray(True, dtype=jnp.bool_), mode="drop")
        cur = cur + keep.astype(jnp.int32)
        return sel_idx, sel_mask, cur

    comp_idx, comp_mask, comp_count = jax.lax.fori_loop(
        0,
        m,
        compact_body,
        (
            jnp.zeros((4,), dtype=jnp.int32),
            jnp.zeros((4,), dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )

    # Full 4-point selection when valid_count > 4.
    # 1) Deepest point i0.
    i0 = jnp.argmax(jnp.where(mask, depths_, neg_inf)).astype(jnp.int32)
    p0 = pts[i0]

    # 2) Farthest point i1 from p0 in tangent plane.
    diff0 = pts - p0[None, :]
    diff0_tan = diff0 - (diff0 @ n)[:, None] * n[None, :]
    dist2_0 = jnp.sum(diff0_tan * diff0_tan, axis=-1)
    avail1 = mask & (indices != i0)
    i1 = jnp.argmax(jnp.where(avail1, dist2_0, neg_inf)).astype(jnp.int32)
    p1 = pts[i1]

    # 3) Point i2 maximizing triangle area |(p1 - p0) x (p - p0) . n|.
    e01 = p1 - p0
    area2_signed = jnp.cross(e01[None, :], pts - p0[None, :]) @ n
    avail2 = avail1 & (indices != i1)
    i2 = jnp.argmax(jnp.where(avail2, jnp.abs(area2_signed), neg_inf)).astype(jnp.int32)
    p2 = pts[i2]

    # 4) Point i3 maximizing additional convex quad area outside CCW triangle (a, b, c).
    ccw = area2_signed[i2] >= zero
    a_pt = p0
    b_pt = jnp.where(ccw, p1, p2)
    c_pt = jnp.where(ccw, p2, p1)
    out_ab = -(jnp.cross((b_pt - a_pt)[None, :], pts - a_pt[None, :]) @ n)
    out_bc = -(jnp.cross((c_pt - b_pt)[None, :], pts - b_pt[None, :]) @ n)
    out_ca = -(jnp.cross((a_pt - c_pt)[None, :], pts - c_pt[None, :]) @ n)
    extra_area = jnp.maximum(jnp.maximum(out_ab, out_bc), jnp.maximum(out_ca, zero))
    avail3 = avail2 & (indices != i2)
    i3 = jnp.argmax(jnp.where(avail3, extra_area, neg_inf)).astype(jnp.int32)

    red_idx = jnp.stack((i0, i1, i2, i3))
    red_mask = jnp.ones((4,), dtype=jnp.bool_)
    red_count = jnp.asarray(4, dtype=jnp.int32)

    use_reduce = valid_count > jnp.asarray(4, dtype=jnp.int32)
    out_idx = jnp.where(use_reduce, red_idx, comp_idx)
    out_mask = jnp.where(use_reduce, red_mask, comp_mask)
    out_count = jnp.where(use_reduce, red_count, comp_count)
    return out_idx, out_mask, out_count


# ---------------------------------------------------------------------------
# Triangle-mesh active-edge bitmask + Voronoi-plane contact validation
# ---------------------------------------------------------------------------


def build_triangle_mesh_edge_adjacency(
    vertices: ConvertibleToArray,
    faces: ConvertibleToArray,
    /,
    *,
    flat_angle_tolerance: float = 1.0e-5,
) -> tuple[Array, Array]:
    """Host-cook ``(active_edge_masks, neighbor_normals)`` for a triangle mesh.

    For each triangle ``f`` with CCW vertices ``(v0, v1, v2)`` and edges
    ``0=(v0,v1)``, ``1=(v1,v2)``, ``2=(v2,v0)``:
    - Boundary edges (no adjacent triangle) are active (bit ``1``).
    - Convex dihedral internal edges (neighbor bends away from face normal by
      more than ``flat_angle_tolerance``) are active (bit ``1``).
    - Flat and concave internal edges are inactive (bit ``0``) to prevent ghost
      snagging across internal seams.
    """
    flat_tol = finite_real_scalar(flat_angle_tolerance, "flat_angle_tolerance")
    if flat_tol < 0.0:
        raise ValueError("flat_angle_tolerance must be nonnegative.")
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3).")
    if tris.ndim != 2 or tris.shape[1] != 3 or not np.issubdtype(tris.dtype, np.integer):
        raise ValueError("faces must be an integer array of shape (F, 3).")
    tris_i = tris.astype(np.int32, copy=False)
    num_faces = tris_i.shape[0]
    if num_faces == 0:
        return (
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((0, 3, 3), dtype=jnp.float64),
        )
    if np.any(tris_i < 0) or np.any(tris_i >= verts.shape[0]):
        raise ValueError("faces contain out-of-range vertex indices.")

    v0 = verts[tris_i[:, 0]]
    v1 = verts[tris_i[:, 1]]
    v2 = verts[tris_i[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(raw_n, axis=-1, keepdims=True)
    face_normals = np.divide(raw_n, np.where(norms > 1.0e-12, norms, 1.0))

    # Map directed edge (a, b) -> (face_index, edge_slot) for twin lookup.
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    for f_idx in range(num_faces):
        i0, i1, i2 = int(tris_i[f_idx, 0]), int(tris_i[f_idx, 1]), int(tris_i[f_idx, 2])
        directed[(i0, i1)] = (f_idx, 0)
        directed[(i1, i2)] = (f_idx, 1)
        directed[(i2, i0)] = (f_idx, 2)

    masks = np.zeros((num_faces,), dtype=np.int32)
    nbr_normals = np.repeat(face_normals[:, None, :], 3, axis=1)

    for f_idx in range(num_faces):
        tri = (int(tris_i[f_idx, 0]), int(tris_i[f_idx, 1]), int(tris_i[f_idx, 2]))
        nf = face_normals[f_idx]
        mask = 0
        for e_slot in range(3):
            a = tri[e_slot]
            b = tri[(e_slot + 1) % 3]
            twin = directed.get((b, a))
            if twin is None:
                # Open boundary edge -> active, neighbor normal defaults to face normal.
                mask |= 1 << e_slot
                nbr_normals[f_idx, e_slot] = nf
                continue
            nbr_f, _ = twin
            nn = face_normals[nbr_f]
            nbr_normals[f_idx, e_slot] = nn
            edge_dir = verts[b] - verts[a]
            outward_e = np.cross(edge_dir, nf)
            out_norm = float(np.linalg.norm(outward_e))
            if out_norm > 1.0e-12:
                outward_e = outward_e / out_norm
                # Convex dihedral iff neighbor normal tilts in the +outward_e direction.
                if float(np.dot(nn, outward_e)) > flat_tol:
                    mask |= 1 << e_slot
        masks[f_idx] = mask

    return (
        jnp.asarray(masks, dtype=jnp.int32),
        jnp.asarray(nbr_normals, dtype=jnp.float64),
    )


def validate_triangle_adjacency_contact(
    v0: ConvertibleToArray,
    v1: ConvertibleToArray,
    v2: ConvertibleToArray,
    contact_point: ConvertibleToArray,
    contact_normal: ConvertibleToArray,
    active_edge_mask: ConvertibleToArray,
    neighbor_normals: ConvertibleToArray | None = None,
    /,
    *,
    edge_tolerance: float = 1.0e-5,
    backface_cosine_threshold: float = -0.1,
) -> TriangleAdjacencyContactResult:
    """Validate and clamp a triangle contact normal using active-edge and Voronoi planes.

    ``contact_normal`` points outward from triangle ``(v0, v1, v2)`` toward the
    colliding body.  Edges ``0=(v0,v1)``, ``1=(v1,v2)``, ``2=(v2,v0)`` with bit
    ``0`` in ``active_edge_mask`` (flat or concave internal seams) forbid any
    outward normal tilt past the triangle face normal, eliminating ghost mesh
    edge snagging.  Active convex edges clamp normals that exceed the neighbor's
    Voronoi boundary back onto the convex normal wedge.
    """
    v0_ = jnp.asarray(v0)
    dtype = v0_.dtype
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
        v0_ = v0_.astype(dtype)
    v1_ = jnp.asarray(v1, dtype=dtype)
    v2_ = jnp.asarray(v2, dtype=dtype)
    pt = jnp.asarray(contact_point, dtype=dtype)
    n_raw = jnp.asarray(contact_normal, dtype=dtype)
    mask_i32 = jnp.asarray(active_edge_mask, dtype=jnp.int32).reshape(())
    if (
        v0_.shape != (3,)
        or v1_.shape != (3,)
        or v2_.shape != (3,)
        or pt.shape != (3,)
        or n_raw.shape != (3,)
    ):
        raise ValueError(
            "Triangle vertices, contact_point, and contact_normal must have shape (3,)."
        )

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    deg_tol = jnp.asarray(1.0e-12, dtype=dtype)
    e_tol = jnp.asarray(edge_tolerance, dtype=dtype)

    e01 = v1_ - v0_
    e02 = v2_ - v0_
    raw_fn = jnp.cross(e01, e02)
    fn_norm = safe_norm(raw_fn, axis=-1)
    tri_valid = fn_norm > deg_tol
    face_normal = raw_fn / jnp.where(tri_valid, fn_norm, one)

    n_in_norm = safe_norm(n_raw, axis=-1)
    n_in = jnp.where(
        n_in_norm > deg_tol,
        n_raw / jnp.where(n_in_norm > deg_tol, n_in_norm, one),
        face_normal,
    )

    if neighbor_normals is None:
        nbr_n = jnp.broadcast_to(face_normal[None, :], (3, 3))
    else:
        nbr_n = jnp.asarray(neighbor_normals, dtype=dtype)
        if nbr_n.shape != (3, 3):
            raise ValueError(
                f"neighbor_normals must have shape (3, 3), got {nbr_n.shape}."
            )

    # Exact barycentric coordinates of contact_point projected onto triangle plane.
    rel = pt - v0_
    g00 = jnp.dot(e01, e01)
    g01 = jnp.dot(e01, e02)
    g11 = jnp.dot(e02, e02)
    r0 = jnp.dot(rel, e01)
    r1 = jnp.dot(rel, e02)
    det = g00 * g11 - g01 * g01
    safe_det = jnp.where(det > deg_tol * deg_tol, det, one)
    b1 = (g11 * r0 - g01 * r1) / safe_det
    b2 = (g00 * r1 - g01 * r0) / safe_det
    b0 = one - b1 - b2
    on_edge = jnp.stack((b2 <= e_tol, b0 <= e_tol, b1 <= e_tol))

    edge_dirs = jnp.stack((v1_ - v0_, v2_ - v1_, v0_ - v2_), axis=0)
    n_cur = n_in
    for k in range(3):
        edge_active = (
            (mask_i32 >> jnp.asarray(k, dtype=jnp.int32))
            & jnp.asarray(1, dtype=jnp.int32)
        ) != jnp.asarray(0, dtype=jnp.int32)
        d_k = edge_dirs[k]
        out_raw = jnp.cross(d_k, face_normal)
        out_norm = safe_norm(out_raw, axis=-1)
        out_ok = out_norm > deg_tol
        out_e = out_raw / jnp.where(out_ok, out_norm, one)

        nk_raw = nbr_n[k]
        nk_norm = safe_norm(nk_raw, axis=-1)
        nk = nk_raw / jnp.where(nk_norm > deg_tol, nk_norm, one)
        # Convex active edge with distinct neighbor normal has a finite Voronoi bound.
        convex_nbr = jnp.dot(nk, out_e) > jnp.asarray(1.0e-6, dtype=dtype)
        vor_raw = jnp.cross(d_k, nk)
        vor_norm = safe_norm(vor_raw, axis=-1)
        vor_ok = vor_norm > deg_tol
        vor_plane = vor_raw / jnp.where(vor_ok, vor_norm, one)

        # Inactive edge (flat/concave seam): clamp dot(n, out_e) <= 0.
        proj_inactive = jnp.dot(n_cur, out_e)
        clamp_inactive = on_edge[k] & out_ok & (~edge_active) & (proj_inactive > zero)
        n_after_inact = n_cur - proj_inactive * out_e
        n_cur = jnp.where(clamp_inactive, n_after_inact, n_cur)

        # Active convex edge: clamp if normal crosses past neighbor Voronoi plane.
        proj_vor = jnp.dot(n_cur, vor_plane)
        clamp_vor = on_edge[k] & edge_active & convex_nbr & vor_ok & (proj_vor > zero)
        n_after_vor = n_cur - proj_vor * vor_plane
        n_cur = jnp.where(clamp_vor, n_after_vor, n_cur)

    cur_norm = safe_norm(n_cur, axis=-1)
    # If clamping collapsed an in-plane ghost normal to zero, snap to face_normal.
    collapsed = cur_norm <= jnp.asarray(1.0e-8, dtype=dtype)
    corrected = jnp.where(
        collapsed,
        face_normal,
        n_cur / jnp.where(collapsed, one, cur_norm),
    )
    # Prevent ghost backface flip when contact was on an inactive edge.
    any_inactive_hit = jnp.any(
        on_edge
        & jnp.stack(
            (
                (mask_i32 & jnp.asarray(1, dtype=jnp.int32))
                == jnp.asarray(0, dtype=jnp.int32),
                (
                    (mask_i32 >> jnp.asarray(1, dtype=jnp.int32))
                    & jnp.asarray(1, dtype=jnp.int32)
                )
                == jnp.asarray(0, dtype=jnp.int32),
                (
                    (mask_i32 >> jnp.asarray(2, dtype=jnp.int32))
                    & jnp.asarray(1, dtype=jnp.int32)
                )
                == jnp.asarray(0, dtype=jnp.int32),
            )
        )
    )
    flipped_inactive = any_inactive_hit & (jnp.dot(corrected, face_normal) < zero)
    corrected = jnp.where(flipped_inactive, face_normal, corrected)

    was_corrected = safe_norm(corrected - n_in, axis=-1) > jnp.asarray(
        1.0e-9, dtype=dtype
    )
    is_valid = tri_valid & (
        jnp.dot(corrected, face_normal)
        >= jnp.asarray(backface_cosine_threshold, dtype=dtype)
    )
    return TriangleAdjacencyContactResult(
        corrected_normal=corrected,
        is_valid=is_valid,
        was_corrected=was_corrected,
        on_edge_mask=on_edge,
        face_normal=face_normal,
    )


# ---------------------------------------------------------------------------
# Unified convex_core_contact_manifold (proximity + contact face + clipping + 4pt)
# ---------------------------------------------------------------------------


def _project_3d_to_2d(points_3d: Array, origin: Array, t1: Array, t2: Array, /) -> Array:
    rel = points_3d - origin[None, :]
    return jnp.stack((rel @ t1, rel @ t2), axis=-1)


def _manifold_polygon_polygon_branch(
    ref_2d: Array,
    ref_count: Array,
    ref_origin: Array,
    ref_n: Array,
    t1: Array,
    t2: Array,
    inc_2d: Array,
    inc_count: Array,
    inc_origin: Array,
    inc_n: Array,
    a_is_ref: Array,
    spec_dist: Array,
    clip_policy: ContactManifoldClipPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Polygon-vs-polygon clipping and 4-point reduction branch."""
    dtype = ref_origin.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    poly_2d, poly_raw_count, poly_overflow = clip_polygon_polygon_2d(
        inc_2d,
        inc_count,
        ref_2d,
        ref_count,
        max_polygon_vertices=clip_policy.max_polygon_vertices,
        tolerance=clip_policy.clip_tolerance,
    )
    q_ref_poly = (
        ref_origin[None, :]
        + poly_2d[:, 0:1] * t1[None, :]
        + poly_2d[:, 1:2] * t2[None, :]
    )
    denom_plane = jnp.dot(ref_n, inc_n)
    plane_ok = jnp.abs(denom_plane) > jnp.asarray(1.0e-6, dtype=dtype)
    safe_denom = jnp.where(plane_ok, denom_plane, -one)
    s_poly = -((q_ref_poly - inc_origin[None, :]) @ inc_n) / safe_denom
    p_inc_poly = q_ref_poly + s_poly[:, None] * ref_n[None, :]
    poly_slots = jnp.arange(clip_policy.max_polygon_vertices, dtype=jnp.int32)
    poly_active = (poly_slots < poly_raw_count) & plane_ok & (s_poly <= spec_dist)
    sel_idx, sel_mask, sel_count = reduce_contact_manifold_4pt(
        q_ref_poly, -s_poly, poly_active, ref_n
    )
    ref_4 = q_ref_poly[sel_idx]
    inc_4 = p_inc_poly[sel_idx]
    sd_4 = s_poly[sel_idx]
    pts_a = jnp.where(a_is_ref, ref_4, inc_4)
    pts_b = jnp.where(a_is_ref, inc_4, ref_4)
    normal = jnp.where(a_is_ref, ref_n, -ref_n)
    return (
        pts_a,
        pts_b,
        sd_4,
        sel_mask,
        sel_count,
        normal,
        poly_raw_count,
        poly_overflow,
    )


def _manifold_segment_polygon_branch(
    ref_2d: Array,
    ref_count: Array,
    ref_origin: Array,
    ref_n: Array,
    inc_2d: Array,
    inc_verts: Array,
    a_is_ref: Array,
    spec_dist: Array,
    c_tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Segment-vs-polygon Cyrus-Beck clipping branch."""
    dtype = ref_origin.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    seg_t, _, seg_poly_mask2 = _clip_segment_polygon_2d(
        inc_2d[0], inc_2d[1], ref_2d, ref_count, c_tol
    )
    inc_seg_pts = (one - seg_t)[:, None] * inc_verts[0:1] + seg_t[:, None] * inc_verts[
        1:2
    ]
    s_seg_poly = (inc_seg_pts - ref_origin[None, :]) @ ref_n
    ref_seg_pts = inc_seg_pts - s_seg_poly[:, None] * ref_n[None, :]
    sp_ok = seg_poly_mask2 & (s_seg_poly <= spec_dist)
    sp_pts_ref4 = jnp.concatenate((ref_seg_pts, jnp.zeros((2, 3), dtype=dtype)), axis=0)
    sp_pts_inc4 = jnp.concatenate((inc_seg_pts, jnp.zeros((2, 3), dtype=dtype)), axis=0)
    sp_sd4 = jnp.concatenate((s_seg_poly, jnp.zeros((2,), dtype=dtype)), axis=0)
    sp_mask4 = jnp.concatenate((sp_ok, jnp.zeros((2,), dtype=jnp.bool_)), axis=0)
    sp_sel_idx, sp_mask4, sp_count = reduce_contact_manifold_4pt(
        sp_pts_ref4, -sp_sd4, sp_mask4, ref_n
    )
    sp_ref4 = sp_pts_ref4[sp_sel_idx]
    sp_inc4 = sp_pts_inc4[sp_sel_idx]
    sp_sd4 = sp_sd4[sp_sel_idx]
    sp_pts_a = jnp.where(a_is_ref, sp_ref4, sp_inc4)
    sp_pts_b = jnp.where(a_is_ref, sp_inc4, sp_ref4)
    return sp_pts_a, sp_pts_b, sp_sd4, sp_mask4, sp_count


def _manifold_segment_segment_branch(
    verts_a: Array,
    verts_b: Array,
    pos_a: Array,
    pos_b: Array,
    normal: Array,
    spec_dist: Array,
    c_tol: Array,
    clip_policy: ContactManifoldClipPolicy,
    epa_policy: EPAPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Segment-vs-segment generator clipping branch."""
    dtype = normal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    basis_n = contact_tangent_basis(normal)
    tn1 = basis_n[:, 0]
    tn2 = basis_n[:, 1]
    origin_n = verts_a[0]
    a_seg_2d = _project_3d_to_2d(verts_a[:2], origin_n, tn1, tn2)
    b_seg_2d = _project_3d_to_2d(verts_b[:2], origin_n, tn1, tn2)
    # Allow only bounded EPA normal-discretization lateral offset between parallel 3D generators.
    sep_scale = jnp.maximum(safe_norm(pos_b - pos_a, axis=-1), one)
    gen_col_tol = jnp.maximum(
        c_tol,
        jnp.asarray(16.0 * math.sqrt(epa_policy.tolerance), dtype=dtype) * sep_scale,
    )
    ss_pts_2d, ss_raw_cnt = _clip_segment_segment_2d_core(
        a_seg_2d[0],
        a_seg_2d[1],
        b_seg_2d[0],
        b_seg_2d[1],
        parallel_tolerance=jnp.asarray(clip_policy.parallel_tolerance, dtype=dtype),
        tolerance=c_tol,
        collinear_tolerance=gen_col_tol,
    )
    da2 = a_seg_2d[1] - a_seg_2d[0]
    db2 = b_seg_2d[1] - b_seg_2d[0]
    la2 = jnp.dot(da2, da2)
    lb2 = jnp.dot(db2, db2)
    ta_ss = jnp.clip(
        ((ss_pts_2d - a_seg_2d[0:1]) @ da2) / jnp.where(la2 > c_tol * c_tol, la2, one),
        zero,
        one,
    )
    tb_ss = jnp.clip(
        ((ss_pts_2d - b_seg_2d[0:1]) @ db2) / jnp.where(lb2 > c_tol * c_tol, lb2, one),
        zero,
        one,
    )
    ss_pa2 = (one - ta_ss)[:, None] * verts_a[0:1] + ta_ss[:, None] * verts_a[1:2]
    ss_pb2 = (one - tb_ss)[:, None] * verts_b[0:1] + tb_ss[:, None] * verts_b[1:2]
    ss_sd2 = (ss_pb2 - ss_pa2) @ normal
    ss_ok2 = (jnp.arange(2, dtype=jnp.int32) < ss_raw_cnt) & (ss_sd2 <= spec_dist)
    ss_pa4 = jnp.concatenate((ss_pa2, jnp.zeros((2, 3), dtype=dtype)), axis=0)
    ss_pb4 = jnp.concatenate((ss_pb2, jnp.zeros((2, 3), dtype=dtype)), axis=0)
    ss_sd4 = jnp.concatenate((ss_sd2, jnp.zeros((2,), dtype=dtype)), axis=0)
    ss_mask4 = jnp.concatenate((ss_ok2, jnp.zeros((2,), dtype=jnp.bool_)), axis=0)
    ss_sel_idx, ss_mask4, ss_count = reduce_contact_manifold_4pt(
        ss_pa4, -ss_sd4, ss_mask4, normal
    )
    return (
        ss_pa4[ss_sel_idx],
        ss_pb4[ss_sel_idx],
        ss_sd4[ss_sel_idx],
        ss_mask4,
        ss_count,
        ss_raw_cnt,
    )


def _select_manifold_branch(
    use_poly: Array,
    use_sp: Array,
    use_ss: Array,
    poly_out: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    sp_out: tuple[Array, Array, Array, Array, Array],
    ss_out: tuple[Array, Array, Array, Array, Array, Array],
    fallback_out: tuple[Array, Array, Array, Array, Array, Array],
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Select the active clipping branch and zero inactive contact slots."""
    poly_pa, poly_pb, poly_sd, poly_m, poly_cnt, poly_n, poly_raw, poly_ov = poly_out
    sp_pa, sp_pb, sp_sd, sp_m, sp_cnt = sp_out
    ss_pa, ss_pb, ss_sd, ss_m, ss_cnt, ss_raw = ss_out
    pt1_a, pt1_b, sd1, mask1, cnt1, n = fallback_out
    zero = jnp.asarray(0.0, dtype=n.dtype)

    points_a = jnp.where(
        use_poly, poly_pa, jnp.where(use_sp, sp_pa, jnp.where(use_ss, ss_pa, pt1_a))
    )
    points_b = jnp.where(
        use_poly, poly_pb, jnp.where(use_sp, sp_pb, jnp.where(use_ss, ss_pb, pt1_b))
    )
    signed_distances = jnp.where(
        use_poly, poly_sd, jnp.where(use_sp, sp_sd, jnp.where(use_ss, ss_sd, sd1))
    )
    active_mask = jnp.where(
        use_poly, poly_m, jnp.where(use_sp, sp_m, jnp.where(use_ss, ss_m, mask1))
    )
    num_contacts = jnp.where(
        use_poly, poly_cnt, jnp.where(use_sp, sp_cnt, jnp.where(use_ss, ss_cnt, cnt1))
    )
    normal = jnp.where(use_poly, poly_n, jnp.where(use_sp, poly_n, n))
    clipped_vertex_count = jnp.where(
        use_poly, poly_raw, jnp.where(use_sp, sp_cnt, jnp.where(use_ss, ss_raw, cnt1))
    )
    clip_overflow = jnp.where(use_poly, poly_ov, jnp.asarray(False, dtype=jnp.bool_))

    points_a = jnp.where(active_mask[:, None], points_a, zero)
    points_b = jnp.where(active_mask[:, None], points_b, zero)
    signed_distances = jnp.where(active_mask, signed_distances, zero)
    return (
        points_a,
        points_b,
        normal,
        signed_distances,
        active_mask,
        num_contacts,
        clipped_vertex_count,
        clip_overflow,
    )


def _prepare_contact_faces(
    core_a: ConvexCoreParameters,
    pos_a: Array,
    rot_a: Array,
    core_b: ConvexCoreParameters,
    pos_b: Array,
    rot_b: Array,
    normal: Array,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    """Extract world contact faces, classify feature kinds, and select reference/incident."""
    verts_a_loc, count_a, norm_a_loc = convex_core_contact_face(
        core_a, rot_a.T @ normal, include_margin=True
    )
    verts_b_loc, count_b, norm_b_loc = convex_core_contact_face(
        core_b, rot_b.T @ (-normal), include_margin=True
    )
    verts_a = (verts_a_loc @ rot_a.T) + pos_a[None, :]
    verts_b = (verts_b_loc @ rot_b.T) + pos_b[None, :]
    norm_a = rot_a @ norm_a_loc
    norm_b = rot_b @ norm_b_loc

    align_a = jnp.dot(norm_a, normal)
    align_b = jnp.dot(norm_b, -normal)
    max_align = jnp.maximum(align_a, align_b)

    poly_a = count_a >= jnp.asarray(3, dtype=jnp.int32)
    poly_b = count_b >= jnp.asarray(3, dtype=jnp.int32)
    seg_a = count_a == jnp.asarray(2, dtype=jnp.int32)
    seg_b = count_b == jnp.asarray(2, dtype=jnp.int32)

    a_is_ref = jnp.where(
        poly_a & (~poly_b),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.where(
            poly_b & (~poly_a), jnp.asarray(False, dtype=jnp.bool_), align_a >= align_b
        ),
    )
    ref_verts = jnp.where(a_is_ref, verts_a, verts_b)
    ref_count = jnp.where(a_is_ref, count_a, count_b)
    ref_n = jnp.where(a_is_ref, norm_a, norm_b)
    inc_verts = jnp.where(a_is_ref, verts_b, verts_a)
    inc_count = jnp.where(a_is_ref, count_b, count_a)
    inc_n = jnp.where(a_is_ref, norm_b, norm_a)
    return (
        verts_a,
        verts_b,
        ref_verts,
        ref_count,
        ref_n,
        inc_verts,
        inc_count,
        inc_n,
        a_is_ref,
        max_align,
        poly_a,
        poly_b,
        seg_a,
        seg_b,
    )


@checked
def convex_core_contact_manifold(
    core_a: ConvexCoreParameters,
    position_a: ConvertibleToArray,
    rotation_a: ConvertibleToArray,
    core_b: ConvexCoreParameters,
    position_b: ConvertibleToArray,
    rotation_b: ConvertibleToArray,
    /,
    *,
    gjk_policy: GJKPolicy = GJKPolicy(),
    epa_policy: EPAPolicy = EPAPolicy(),
    clip_policy: ContactManifoldClipPolicy = ContactManifoldClipPolicy(),
) -> ClippedContactManifold:
    """Build a fixed-capacity 4-point contact manifold between two convex cores.

    Combines ``convex_core_proximity``, ``convex_core_contact_face``, 2D
    polygon/segment clipping, and ``reduce_contact_manifold_4pt``.
    """
    dtype = jnp.result_type(core_a.half_extents.dtype, core_b.half_extents.dtype)
    pos_a = jnp.asarray(position_a, dtype=dtype)
    rot_a = jnp.asarray(rotation_a, dtype=dtype)
    pos_b = jnp.asarray(position_b, dtype=dtype)
    rot_b = jnp.asarray(rotation_b, dtype=dtype)
    if pos_a.shape != (3,) or pos_b.shape != (3,):
        raise ValueError("Positions must have shape (3,).")
    if rot_a.shape != (3, 3) or rot_b.shape != (3, 3):
        raise ValueError("Rotations must have shape (3, 3).")

    prox = convex_core_proximity(
        core_a,
        pos_a,
        rot_a,
        core_b,
        pos_b,
        rot_b,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
    )
    spec_dist = jnp.asarray(clip_policy.speculative_distance, dtype=dtype)
    c_tol = jnp.asarray(clip_policy.clip_tolerance, dtype=dtype)
    align_thresh = jnp.asarray(clip_policy.face_alignment_threshold, dtype=dtype)
    in_range = prox.admissibility.eligible & (prox.signed_distance <= spec_dist)
    n = prox.normal

    (
        verts_a,
        verts_b,
        ref_verts,
        ref_count,
        ref_n,
        inc_verts,
        inc_count,
        inc_n,
        a_is_ref,
        max_align,
        poly_a,
        poly_b,
        seg_a,
        seg_b,
    ) = _prepare_contact_faces(core_a, pos_a, rot_a, core_b, pos_b, rot_b, n)

    basis = contact_tangent_basis(ref_n)
    t1, t2 = basis[:, 0], basis[:, 1]
    ref_origin = ref_verts[0]
    inc_origin = inc_verts[0]
    ref_2d = _project_3d_to_2d(ref_verts, ref_origin, t1, t2)
    inc_2d = _project_3d_to_2d(inc_verts, ref_origin, t1, t2)

    poly_out = _manifold_polygon_polygon_branch(
        ref_2d,
        ref_count,
        ref_origin,
        ref_n,
        t1,
        t2,
        inc_2d,
        inc_count,
        inc_origin,
        inc_n,
        a_is_ref,
        spec_dist,
        clip_policy,
    )
    sp_out = _manifold_segment_polygon_branch(
        ref_2d,
        ref_count,
        ref_origin,
        ref_n,
        inc_2d,
        inc_verts,
        a_is_ref,
        spec_dist,
        c_tol,
    )
    ss_out = _manifold_segment_segment_branch(
        verts_a,
        verts_b,
        pos_a,
        pos_b,
        n,
        spec_dist,
        c_tol,
        clip_policy,
        epa_policy,
    )
    fallback_out = (
        jnp.zeros((4, 3), dtype=dtype).at[0].set(prox.witness_a),
        jnp.zeros((4, 3), dtype=dtype).at[0].set(prox.witness_b),
        jnp.zeros((4,), dtype=dtype).at[0].set(prox.signed_distance),
        jnp.asarray((True, False, False, False), dtype=jnp.bool_) & in_range,
        in_range.astype(jnp.int32),
        n,
    )

    aligned = max_align >= align_thresh
    use_poly = (
        in_range
        & aligned
        & poly_a
        & poly_b
        & (poly_out[4] > jnp.asarray(0, dtype=jnp.int32))
    )
    use_sp = (
        in_range
        & aligned
        & ((poly_a & seg_b) | (poly_b & seg_a))
        & (sp_out[4] > jnp.asarray(0, dtype=jnp.int32))
    )
    use_ss = (
        in_range & aligned & seg_a & seg_b & (ss_out[4] > jnp.asarray(0, dtype=jnp.int32))
    )
    (
        points_a,
        points_b,
        normal,
        signed_distances,
        active_mask,
        num_contacts,
        clipped_vertex_count,
        clip_overflow,
    ) = _select_manifold_branch(
        use_poly, use_sp, use_ss, poly_out, sp_out, ss_out, fallback_out
    )

    return ClippedContactManifold(
        points_a=points_a,
        points_b=points_b,
        normal=normal,
        signed_distances=signed_distances,
        active_mask=active_mask,
        num_contacts=num_contacts,
        clipped_vertex_count=clipped_vertex_count,
        clip_overflow=clip_overflow,
        proximity_admissibility=prox.admissibility,
        regularity_margin=prox.regularity_margin,
    )


__all__ = [
    "ClippedContactManifold",
    "ContactManifoldClipPolicy",
    "TriangleAdjacencyContactResult",
    "build_triangle_mesh_edge_adjacency",
    "clip_polygon_polygon_2d",
    "clip_segment_segment_2d",
    "convex_core_contact_manifold",
    "reduce_contact_manifold_4pt",
    "validate_triangle_adjacency_contact",
]
