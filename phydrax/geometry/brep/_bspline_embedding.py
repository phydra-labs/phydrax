#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Continuous regularity and global embedding certification for B-spline patches."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, sqrt

import jax.numpy as jnp
import numpy as np

from ..._interpolation import RationalBSplineSurfaceSpan
from ...discretization._exact_algebraic_geometry import (
    coefficient_interval,
    ExactScalar,
)
from ...typing import checked
from .._bernstein_interval import (
    IntervalVec3,
    iv_vec3_const,
    iv_vec3_cross,
    iv_vec3_dot,
    iv_vec3_from_fractions,
    iv_vec3_norm_sq,
    iv_vec3_scale,
)
from .._bvh_overlap import (
    build_host_aabb_overlap_bvh,
    OverlapSearchStatus,
    query_host_aabb_overlaps,
)
from .._interval_enclosure import (
    interval_add,
    interval_multiply,
    interval_subtract,
)
from .._rational import binary64_norm, fraction_down, fraction_up
from ._patches import BSplineSurfacePatch


def _exact_scalar_to_fraction(value: ExactScalar, /) -> Fraction:
    if isinstance(value, Fraction):
        return value
    lo, hi = coefficient_interval(value, bits=128)
    return (lo + hi) / 2


# ---------------------------------------------------------------------------
# Continuous interval regularity certification (|S_u x S_v| > 0 over [0, 1]^2)


def _interval_cross_norm_lower(
    du_lo: np.ndarray,
    du_hi: np.ndarray,
    dv_lo: np.ndarray,
    dv_hi: np.ndarray,
    /,
) -> float:
    """Sound lower bound on ||S_u x S_v|| from derivative enclosures."""
    n0 = interval_subtract(
        interval_multiply((du_lo[1], du_hi[1]), (dv_lo[2], dv_hi[2])),
        interval_multiply((du_lo[2], du_hi[2]), (dv_lo[1], dv_hi[1])),
    )
    n1 = interval_subtract(
        interval_multiply((du_lo[2], du_hi[2]), (dv_lo[0], dv_hi[0])),
        interval_multiply((du_lo[0], du_hi[0]), (dv_lo[2], dv_hi[2])),
    )
    n2 = interval_subtract(
        interval_multiply((du_lo[0], du_hi[0]), (dv_lo[1], dv_hi[1])),
        interval_multiply((du_lo[1], du_hi[1]), (dv_lo[0], dv_hi[0])),
    )
    sq_lo = np.asarray(0.0, dtype=np.float64)
    for comp_lo, comp_hi in (n0, n1, n2):
        lo_f = float(comp_lo)
        hi_f = float(comp_hi)
        if lo_f > 0.0:
            term = interval_multiply(
                (np.asarray(lo_f, dtype=np.float64), np.asarray(lo_f, dtype=np.float64)),
                (np.asarray(lo_f, dtype=np.float64), np.asarray(lo_f, dtype=np.float64)),
            )[0]
            sq_lo = interval_add((sq_lo, sq_lo), (term, term))[0]
        elif hi_f < 0.0:
            term = interval_multiply(
                (np.asarray(hi_f, dtype=np.float64), np.asarray(hi_f, dtype=np.float64)),
                (np.asarray(hi_f, dtype=np.float64), np.asarray(hi_f, dtype=np.float64)),
            )[0]
            sq_lo = interval_add((sq_lo, sq_lo), (term, term))[0]
    sq_val = float(sq_lo)
    if sq_val <= 0.0:
        return 0.0
    root = sqrt(sq_val)
    return float(np.nextafter(root, -np.inf)) if root > 0.0 else 0.0


@checked
def certify_surface_regularity(
    patch: BSplineSurfacePatch,
    /,
    *,
    max_depth: int = 8,
    max_tiles: int = 2048,
) -> tuple[bool, float, str]:
    """Certify continuous regularity min |S_u x S_v| > 0 over the entire domain.

    Uses ``BSplineSurfacePatch.prepare_spans`` to enclose ``S_u`` and ``S_v``
    on each smooth rational Bernstein span with exact outward rounding and
    adaptive tile subdivision. Fails closed on cusps, folds, or zero-Jacobian loci.
    """
    spans = patch.prepare_spans()
    if not spans.spans:
        return False, 0.0, "Surface has an empty parameter domain."

    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    extent = max(1.0e-12, float(np.linalg.norm(np.ptp(ctrl.reshape((-1, 3)), axis=0))))
    zero_tol = 1.0e-12 * extent * extent

    min_jac_lower = float("inf")
    processed = 0
    for span in spans.spans:
        (raw_su0, raw_su1), (raw_sv0, raw_sv1) = span.parameter_bounds
        su0 = _exact_scalar_to_fraction(raw_su0)
        su1 = _exact_scalar_to_fraction(raw_su1)
        sv0 = _exact_scalar_to_fraction(raw_sv0)
        sv1 = _exact_scalar_to_fraction(raw_sv1)
        if su1 <= su0 or sv1 <= sv0:
            continue
        queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
            ((su0, sv0, su1, sv1, 0),)
        )
        while queue:
            if processed >= max_tiles:
                return (
                    False,
                    0.0,
                    "Regularity proof exceeded adaptive tile budget without certifying positive Jacobian.",
                )
            u0, v0, u1, v1, depth = queue.popleft()
            processed += 1
            enclosure = span.enclose(((u0, u1), (v0, v1)))
            if not enclosure.positive_denominator:
                return (
                    False,
                    0.0,
                    "Rational B-spline span denominator is not strictly positive.",
                )
            du_lo = np.asarray(
                tuple(fraction_down(bound[0]) for bound in enclosure.du_bounds),
                dtype=np.float64,
            )
            du_hi = np.asarray(
                tuple(fraction_up(bound[1]) for bound in enclosure.du_bounds),
                dtype=np.float64,
            )
            dv_lo = np.asarray(
                tuple(fraction_down(bound[0]) for bound in enclosure.dv_bounds),
                dtype=np.float64,
            )
            dv_hi = np.asarray(
                tuple(fraction_up(bound[1]) for bound in enclosure.dv_bounds),
                dtype=np.float64,
            )
            jac_lower = _interval_cross_norm_lower(du_lo, du_hi, dv_lo, dv_hi)
            if jac_lower > 0.0:
                if jac_lower < min_jac_lower:
                    min_jac_lower = jac_lower
                continue
            umid = (u0 + u1) / 2
            vmid = (v0 + v1) / 2
            mid_enc = span.enclose(((umid, umid), (vmid, vmid)))
            if not mid_enc.positive_denominator:
                return (
                    False,
                    0.0,
                    "Rational B-spline span denominator vanished at tile midpoint.",
                )
            su_mid = np.asarray(
                tuple(0.5 * (float(b[0]) + float(b[1])) for b in mid_enc.du_bounds),
                dtype=np.float64,
            )
            sv_mid = np.asarray(
                tuple(0.5 * (float(b[0]) + float(b[1])) for b in mid_enc.dv_bounds),
                dtype=np.float64,
            )
            if float(np.linalg.norm(np.cross(su_mid, sv_mid))) <= zero_tol:
                return (
                    False,
                    0.0,
                    f"Surface cusp or zero Jacobian detected near (u={float(umid):.4f}, v={float(vmid):.4f}).",
                )
            if depth >= max_depth:
                return (
                    False,
                    0.0,
                    f"Surface regularity could not be certified on tile [{float(u0):.4f}, {float(u1):.4f}] x [{float(v0):.4f}, {float(v1):.4f}].",
                )
            u_rel = float((u1 - u0) / (su1 - su0))
            v_rel = float((v1 - v0) / (sv1 - sv0))
            split_u = u_rel >= 0.5 * v_rel
            split_v = v_rel >= 0.5 * u_rel
            if split_u and split_v:
                queue.append((u0, v0, umid, vmid, depth + 1))
                queue.append((umid, v0, u1, vmid, depth + 1))
                queue.append((u0, vmid, umid, v1, depth + 1))
                queue.append((umid, vmid, u1, v1, depth + 1))
            elif split_u:
                queue.append((u0, v0, umid, v1, depth + 1))
                queue.append((umid, v0, u1, v1, depth + 1))
            else:
                queue.append((u0, v0, u1, vmid, depth + 1))
                queue.append((u0, vmid, u1, v1, depth + 1))

    if not isfinite(min_jac_lower) or min_jac_lower <= 0.0:
        return False, 0.0, "Surface regularity lower bound is not positive."
    return True, min_jac_lower, ""


# ---------------------------------------------------------------------------
# Global non-self-intersection / embedding certification for B-spline patches


@dataclass(frozen=True, slots=True)
class _EmbeddingTile:
    patch_idx: int
    span: RationalBSplineSurfaceSpan
    u0: Fraction
    u1: Fraction
    v0: Fraction
    v1: Fraction
    p_lo: np.ndarray
    p_hi: np.ndarray
    du_lo: np.ndarray
    du_hi: np.ndarray
    dv_lo: np.ndarray
    dv_hi: np.ndarray
    depth: int


def _aabb_disjoint(
    a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray, /
) -> bool:
    return bool(np.any(a_hi < b_lo) or np.any(b_hi < a_lo))


def _make_embedding_tile(
    patch_idx: int,
    span: RationalBSplineSurfaceSpan,
    u0: Fraction,
    u1: Fraction,
    v0: Fraction,
    v1: Fraction,
    depth: int,
    /,
) -> _EmbeddingTile | None:
    enc = span.enclose(((u0, u1), (v0, v1)))
    if not enc.positive_denominator:
        return None
    p_lo, p_hi = iv_vec3_from_fractions(enc.value_bounds)
    du_lo, du_hi = iv_vec3_from_fractions(enc.du_bounds)
    dv_lo, dv_hi = iv_vec3_from_fractions(enc.dv_bounds)
    return _EmbeddingTile(
        patch_idx=patch_idx,
        span=span,
        u0=u0,
        u1=u1,
        v0=v0,
        v1=v1,
        p_lo=p_lo,
        p_hi=p_hi,
        du_lo=du_lo,
        du_hi=du_hi,
        dv_lo=dv_lo,
        dv_hi=dv_hi,
        depth=depth,
    )


def _cone_separate_shared_edge(
    a_var: IntervalVec3,
    b_var: IntervalVec3,
    shared_dir: IntervalVec3,
    /,
) -> bool:
    """Certify two tiles meeting along a shared parameter edge do not cross or fold back."""
    if iv_vec3_norm_sq(shared_dir)[0] <= 0.0:
        return False
    n1 = iv_vec3_cross(a_var, shared_dir)
    n2 = iv_vec3_cross(b_var, shared_dir)
    m1 = 0.5 * (n1[0] + n1[1])
    m2 = 0.5 * (n2[0] + n2[1])
    l1 = float(binary64_norm(m1))
    l2 = float(binary64_norm(m2))
    if l1 <= 0.0 or l2 <= 0.0:
        return False
    c_vec = m1 / l1 + m2 / l2
    lc = float(binary64_norm(c_vec))
    if lc <= 1.0e-12:
        return False
    c_iv = iv_vec3_const(c_vec / lc)
    return iv_vec3_dot(c_iv, n1)[0] > 0.0 and iv_vec3_dot(c_iv, n2)[0] > 0.0


def _cone_separate_shared_corner(
    du_a: IntervalVec3,
    du_b: IntervalVec3,
    dv_a: IntervalVec3,
    dv_b: IntervalVec3,
    sgn_u: float,
    sgn_v: float,
    /,
) -> bool:
    """Certify two diagonally adjacent tiles meeting at a corner vertex stay disjoint."""
    su = (sgn_u, sgn_u)
    sv = (sgn_v, sgn_v)
    vecs = (
        iv_vec3_scale(su, du_a),
        iv_vec3_scale(su, du_b),
        iv_vec3_scale(sv, dv_a),
        iv_vec3_scale(sv, dv_b),
    )
    c_acc = np.zeros((3,), dtype=np.float64)
    for iv in vecs:
        mid = 0.5 * (iv[0] + iv[1])
        nrm = float(binary64_norm(mid))
        if nrm <= 0.0:
            return False
        c_acc = c_acc + mid / nrm
    lc = float(binary64_norm(c_acc))
    if lc <= 1.0e-12:
        return False
    c_iv = iv_vec3_const(c_acc / lc)
    return all(iv_vec3_dot(c_iv, iv)[0] > 0.0 for iv in vecs)


def _segment_triangle_hit(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    /,
) -> tuple[float, float, float] | None:
    """Return (seg_t, bary_u, bary_v) if segment p0->p1 intersects triangle (t0, t1, t2)."""
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(d, e2)
    det = float(np.dot(e1, h))
    if abs(det) <= 1.0e-14:
        return None
    inv_det = 1.0 / det
    s = p0 - t0
    u = float(np.dot(s, h)) * inv_det
    if u < -1.0e-9 or u > 1.0 + 1.0e-9:
        return None
    q = np.cross(s, e1)
    v = float(np.dot(d, q)) * inv_det
    if v < -1.0e-9 or u + v > 1.0 + 1.0e-9:
        return None
    t = float(np.dot(e2, q)) * inv_det
    if t < -1.0e-9 or t > 1.0 + 1.0e-9:
        return None
    return (
        min(1.0, max(0.0, t)),
        min(1.0, max(0.0, u)),
        min(1.0, max(0.0, v)),
    )


def _confirm_patch_crossing_newton(
    p_a: BSplineSurfacePatch,
    p_b: BSplineSurfacePatch,
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    seed: tuple[float, float, float, float],
    scale: float,
    /,
) -> bool:
    """Refine a candidate intersection seed on exact NURBS patches via Gauss-Newton."""
    ua0, ua1 = float(a.u0), float(a.u1)
    va0, va1 = float(a.v0), float(a.v1)
    ub0, ub1 = float(b.u0), float(b.u1)
    vb0, vb1 = float(b.v0), float(b.v1)
    u1, v1, u2, v2 = seed
    eps_u1 = max(1.0e-7 * (ua1 - ua0), 1.0e-10)
    eps_v1 = max(1.0e-7 * (va1 - va0), 1.0e-10)
    eps_u2 = max(1.0e-7 * (ub1 - ub0), 1.0e-10)
    eps_v2 = max(1.0e-7 * (vb1 - vb0), 1.0e-10)

    def eval_pt_jac(
        patch: BSplineSurfacePatch,
        u: float,
        v: float,
        lo_u: float,
        hi_u: float,
        lo_v: float,
        hi_v: float,
        eu: float,
        ev: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        up = min(hi_u, u + eu)
        um = max(lo_u, u - eu)
        vp = min(hi_v, v + ev)
        vm = max(lo_v, v - ev)
        uvs = jnp.asarray(((u, v), (up, v), (um, v), (u, vp), (u, vm)), dtype=jnp.float64)
        vals = np.asarray(patch.evaluate(uvs), dtype=np.float64)
        return (
            vals[0],
            (vals[1] - vals[2]) / max(up - um, 1.0e-15),
            (vals[3] - vals[4]) / max(vp - vm, 1.0e-15),
        )

    for _ in range(12):
        pa, sua, sva = eval_pt_jac(p_a, u1, v1, ua0, ua1, va0, va1, eps_u1, eps_v1)
        pb, sub, svb = eval_pt_jac(p_b, u2, v2, ub0, ub1, vb0, vb1, eps_u2, eps_v2)
        res = pa - pb
        dist = float(binary64_norm(res))
        if dist <= 1.0e-8 * scale:
            # Ensure points are not trivially the same point on the same patch.
            if a.patch_idx != b.patch_idx or abs(u1 - u2) + abs(v1 - v2) > 1.0e-6:
                return True
            return False
        jac = np.column_stack((sua, sva, -sub, -svb))
        step, *_ = np.linalg.lstsq(jac, -res, rcond=None)
        u1 = float(np.clip(u1 + float(step[0]), ua0, ua1))
        v1 = float(np.clip(v1 + float(step[1]), va0, va1))
        u2 = float(np.clip(u2 + float(step[2]), ub0, ub1))
        v2 = float(np.clip(v2 + float(step[3]), vb0, vb1))
        if float(binary64_norm(step)) <= 1.0e-12:
            break
    pa = np.asarray(
        p_a.evaluate(jnp.asarray((u1, v1), dtype=jnp.float64)), dtype=np.float64
    )
    pb = np.asarray(
        p_b.evaluate(jnp.asarray((u2, v2), dtype=jnp.float64)), dtype=np.float64
    )
    if float(binary64_norm(pa - pb)) <= 1.0e-8 * scale:
        return a.patch_idx != b.patch_idx or abs(u1 - u2) + abs(v1 - v2) > 1.0e-6
    return False


def _probe_non_adjacent_crossing(
    patches: Sequence[BSplineSurfacePatch],
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    scale: float,
    /,
) -> bool:
    """Test linearized tile triangles for interior crossing and confirm via exact Newton."""
    p_a, p_b = patches[a.patch_idx], patches[b.patch_idx]
    ua0, ua1, va0, va1 = float(a.u0), float(a.u1), float(a.v0), float(a.v1)
    ub0, ub1, vb0, vb1 = float(b.u0), float(b.u1), float(b.v0), float(b.v1)
    uv_a = jnp.asarray(
        ((ua0, va0), (ua1, va0), (ua1, va1), (ua0, va1)), dtype=jnp.float64
    )
    uv_b = jnp.asarray(
        ((ub0, vb0), (ub1, vb0), (ub1, vb1), (ub0, vb1)), dtype=jnp.float64
    )
    qa = np.asarray(p_a.evaluate(uv_a), dtype=np.float64)
    qb = np.asarray(p_b.evaluate(uv_b), dtype=np.float64)
    uv_a_list = ((ua0, va0), (ua1, va0), (ua1, va1), (ua0, va1))
    uv_b_list = ((ub0, vb0), (ub1, vb0), (ub1, vb1), (ub0, vb1))
    tris = ((0, 1, 2), (0, 2, 3))
    edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3))
    for i0, i1 in edges:
        for j0, j1, j2 in tris:
            hit = _segment_triangle_hit(qa[i0], qa[i1], qb[j0], qb[j1], qb[j2])
            if hit is not None:
                st, bu, bv = hit
                u1 = (1.0 - st) * uv_a_list[i0][0] + st * uv_a_list[i1][0]
                v1 = (1.0 - st) * uv_a_list[i0][1] + st * uv_a_list[i1][1]
                bw = 1.0 - bu - bv
                u2 = bw * uv_b_list[j0][0] + bu * uv_b_list[j1][0] + bv * uv_b_list[j2][0]
                v2 = bw * uv_b_list[j0][1] + bu * uv_b_list[j1][1] + bv * uv_b_list[j2][1]
                if _confirm_patch_crossing_newton(
                    p_a, p_b, a, b, (u1, v1, u2, v2), scale
                ):
                    return True
            hit2 = _segment_triangle_hit(qb[i0], qb[i1], qa[j0], qa[j1], qa[j2])
            if hit2 is not None:
                st, bu, bv = hit2
                u2 = (1.0 - st) * uv_b_list[i0][0] + st * uv_b_list[i1][0]
                v2 = (1.0 - st) * uv_b_list[i0][1] + st * uv_b_list[i1][1]
                bw = 1.0 - bu - bv
                u1 = bw * uv_a_list[j0][0] + bu * uv_a_list[j1][0] + bv * uv_a_list[j2][0]
                v1 = bw * uv_a_list[j0][1] + bu * uv_a_list[j1][1] + bv * uv_a_list[j2][1]
                if _confirm_patch_crossing_newton(
                    p_a, p_b, a, b, (u1, v1, u2, v2), scale
                ):
                    return True
    return False


def _split_embedding_tile(
    tile: _EmbeddingTile, /
) -> tuple[_EmbeddingTile, _EmbeddingTile] | None:
    """Bisect an embedding tile along the parameter axis with larger spatial variation."""
    du_w = float(binary64_norm(tile.du_hi - tile.du_lo)) * float(tile.u1 - tile.u0)
    dv_w = float(binary64_norm(tile.dv_hi - tile.dv_lo)) * float(tile.v1 - tile.v0)
    u_span_est = float(binary64_norm(0.5 * (tile.du_lo + tile.du_hi))) * float(
        tile.u1 - tile.u0
    )
    v_span_est = float(binary64_norm(0.5 * (tile.dv_lo + tile.dv_hi))) * float(
        tile.v1 - tile.v0
    )
    if max(du_w, u_span_est) >= max(dv_w, v_span_est):
        um = (tile.u0 + tile.u1) / 2
        t0 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, um, tile.v0, tile.v1, tile.depth + 1
        )
        t1 = _make_embedding_tile(
            tile.patch_idx, tile.span, um, tile.u1, tile.v0, tile.v1, tile.depth + 1
        )
    else:
        vm = (tile.v0 + tile.v1) / 2
        t0 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, tile.u1, tile.v0, vm, tile.depth + 1
        )
        t1 = _make_embedding_tile(
            tile.patch_idx, tile.span, tile.u0, tile.u1, vm, tile.v1, tile.depth + 1
        )
    if t0 is None or t1 is None:
        return None
    return t0, t1


def _tile_pair_adjacency(
    a: _EmbeddingTile,
    b: _EmbeddingTile,
    patch_domains: Sequence[tuple[Fraction, Fraction, Fraction, Fraction]],
    *,
    num_patches: int,
    closed_u: bool,
    closed_v: bool,
    strip_chain: bool,
) -> tuple[str, float, float]:
    """Classify topological adjacency between two tiles: (kind, sgn_u, sgn_v)."""
    if a.patch_idx == b.patch_idx:
        dom_u0, dom_u1, dom_v0, dom_v1 = patch_domains[a.patch_idx]
        # Check u-adjacency (including periodic wrap when closed_u).
        u_touch = 0
        if a.u1 == b.u0:
            u_touch = 1
        elif b.u1 == a.u0:
            u_touch = -1
        elif closed_u and a.u1 == dom_u1 and b.u0 == dom_u0:
            u_touch = 1
        elif closed_u and b.u1 == dom_u1 and a.u0 == dom_u0:
            u_touch = -1
        u_overlap = min(a.u1, b.u1) > max(a.u0, b.u0)

        v_touch = 0
        if a.v1 == b.v0:
            v_touch = 1
        elif b.v1 == a.v0:
            v_touch = -1
        elif closed_v and num_patches == 1 and a.v1 == dom_v1 and b.v0 == dom_v0:
            v_touch = 1
        elif closed_v and num_patches == 1 and b.v1 == dom_v1 and a.v0 == dom_v0:
            v_touch = -1
        v_overlap = min(a.v1, b.v1) > max(a.v0, b.v0)

        if u_touch != 0 and v_overlap:
            return "u_edge", float(u_touch), 0.0
        if v_touch != 0 and u_overlap:
            return "v_edge", 0.0, float(v_touch)
        if u_touch != 0 and v_touch != 0:
            return "corner", float(u_touch), float(v_touch)
        return "disjoint", 0.0, 0.0

    if not strip_chain:
        return "disjoint", 0.0, 0.0

    # Strip chain: consecutive patches meet along v=dom_v1 of k and v=dom_v0 of (k+1).
    next_a = (a.patch_idx + 1) % num_patches if closed_v else a.patch_idx + 1
    next_b = (b.patch_idx + 1) % num_patches if closed_v else b.patch_idx + 1
    dom_a = patch_domains[a.patch_idx]
    dom_b = patch_domains[b.patch_idx]
    v_touch = 0
    if b.patch_idx == next_a and a.v1 == dom_a[3] and b.v0 == dom_b[2]:
        v_touch = 1
    elif a.patch_idx == next_b and b.v1 == dom_b[3] and a.v0 == dom_a[2]:
        v_touch = -1
    if v_touch == 0:
        return "disjoint", 0.0, 0.0

    u_overlap = min(a.u1, b.u1) > max(a.u0, b.u0)
    if u_overlap:
        return "v_edge", 0.0, float(v_touch)
    u_touch = 0
    if a.u1 == b.u0 or (closed_u and a.u1 == dom_a[1] and b.u0 == dom_b[0]):
        u_touch = 1
    elif b.u1 == a.u0 or (closed_u and b.u1 == dom_b[1] and a.u0 == dom_a[0]):
        u_touch = -1
    if u_touch != 0:
        return "corner", float(u_touch), float(v_touch)
    return "disjoint", 0.0, 0.0


def _initial_overlapping_tile_pairs(
    tiles: Sequence[_EmbeddingTile], /
) -> list[tuple[_EmbeddingTile, _EmbeddingTile]]:
    """Return all overlapping tile pairs in canonical deterministic ``(i, j)`` order."""
    num_tiles = len(tiles)
    if num_tiles < 2:
        return []
    p_lo = np.stack([tile.p_lo for tile in tiles], axis=0)
    p_hi = np.stack([tile.p_hi for tile in tiles], axis=0)
    finite_bounds = bool(np.all(np.isfinite(p_lo)) and np.all(np.isfinite(p_hi)))
    if num_tiles > 128 and finite_bounds:
        bvh = build_host_aabb_overlap_bvh(p_lo, p_hi)
        if bvh.status is OverlapSearchStatus.SUCCESS:
            query = query_host_aabb_overlaps(
                bvh,
                p_lo,
                p_hi,
                include_zero_measure=True,
                absolute_tolerance=0.0,
                relative_tolerance=0.0,
            )
            if query.valid:
                src = query.source_local_ids
                dst = query.target_local_ids
                mask = src < dst
                return [
                    (tiles[int(ia)], tiles[int(ib)])
                    for ia, ib in zip(src[mask].tolist(), dst[mask].tolist(), strict=True)
                ]

    # Sorted 1D sweep-and-prune along the maximum-spread coordinate axis.
    if finite_bounds:
        centers = 0.5 * (p_lo + p_hi)
        axis = int(np.argmax(np.var(centers, axis=0)))
    else:
        axis = 0
    other1 = (axis + 1) % 3
    other2 = (axis + 2) % 3
    order = np.argsort(p_lo[:, axis], kind="mergesort").tolist()
    raw_pairs: list[tuple[int, int]] = []
    for pos_a in range(num_tiles):
        ia = order[pos_a]
        a_hi_ax = float(p_hi[ia, axis])
        a_lo_1 = float(p_lo[ia, other1])
        a_hi_1 = float(p_hi[ia, other1])
        a_lo_2 = float(p_lo[ia, other2])
        a_hi_2 = float(p_hi[ia, other2])
        for pos_b in range(pos_a + 1, num_tiles):
            ib = order[pos_b]
            if float(p_lo[ib, axis]) > a_hi_ax:
                break
            if (
                float(p_hi[ib, other1]) < a_lo_1
                or a_hi_1 < float(p_lo[ib, other1])
                or float(p_hi[ib, other2]) < a_lo_2
                or a_hi_2 < float(p_lo[ib, other2])
            ):
                continue
            raw_pairs.append((ia, ib) if ia < ib else (ib, ia))
    raw_pairs.sort()
    return [(tiles[ia], tiles[ib]) for ia, ib in raw_pairs]


def certify_bspline_patches_embedding(
    patches: Sequence[BSplineSurfacePatch],
    /,
    *,
    closed_u: bool = False,
    closed_v: bool = False,
    strip_chain: bool = True,
    max_pairs: int = 4096,
    max_depth: int = 5,
) -> tuple[bool, bool, str]:
    """Certify global non-self-intersection of a B-spline patch set.

    Returns ``(certified_embedded, confirmed_self_intersection, reason)``.
    A ``True`` first return proves every tile is locally injective (MVT cross-norm
    lower bound > 0), every adjacent tile pair separates cleanly across its shared
    edge/corner cone, and every non-adjacent tile pair has disjoint rational
    Bernstein AABBs. Never returns ``True`` without a complete global proof.
    """
    if not patches:
        return True, False, ""

    all_ctrl = np.concatenate(
        [
            np.asarray(p.control_points, dtype=np.float64).reshape((-1, 3))
            for p in patches
        ],
        axis=0,
    )
    scale = max(1.0, float(np.linalg.norm(np.ptp(all_ctrl, axis=0))))

    tiles: list[_EmbeddingTile] = []
    patch_domains: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    for p_idx, patch in enumerate(patches):
        prepared = patch.prepare_spans()
        if not prepared.spans:
            return False, False, "Surface patch has an empty parameter domain."
        u_vals = sorted(
            {
                _exact_scalar_to_fraction(b)
                for sp in prepared.spans
                for b in sp.parameter_bounds[0]
            }
        )
        v_vals = sorted(
            {
                _exact_scalar_to_fraction(b)
                for sp in prepared.spans
                for b in sp.parameter_bounds[1]
            }
        )
        patch_domains.append((u_vals[0], u_vals[-1], v_vals[0], v_vals[-1]))
        split_u_init = closed_u and len(u_vals) - 1 < 3
        split_v_init = closed_v and len(patches) == 1 and len(v_vals) - 1 < 3
        for sp in prepared.spans:
            su0 = _exact_scalar_to_fraction(sp.parameter_bounds[0][0])
            su1 = _exact_scalar_to_fraction(sp.parameter_bounds[0][1])
            sv0 = _exact_scalar_to_fraction(sp.parameter_bounds[1][0])
            sv1 = _exact_scalar_to_fraction(sp.parameter_bounds[1][1])
            if su1 <= su0 or sv1 <= sv0:
                continue
            u_subs = (
                ((su0, (su0 + su1) / 2), ((su0 + su1) / 2, su1))
                if split_u_init
                else ((su0, su1),)
            )
            v_subs = (
                ((sv0, (sv0 + sv1) / 2), ((sv0 + sv1) / 2, sv1))
                if split_v_init
                else ((sv0, sv1),)
            )
            sub_queue: deque[tuple[Fraction, Fraction, Fraction, Fraction, int]] = deque(
                (a0, a1, b0, b1, 0) for a0, a1 in u_subs for b0, b1 in v_subs
            )
            while sub_queue:
                tu0, tu1, tv0, tv1, dep = sub_queue.popleft()
                tile = _make_embedding_tile(p_idx, sp, tu0, tu1, tv0, tv1, dep)
                if tile is None:
                    return False, False, "Rational patch denominator failed positivity."
                # Local injectivity on convex tile requires 0 not in B_u x B_v.
                if (
                    _interval_cross_norm_lower(
                        tile.du_lo, tile.du_hi, tile.dv_lo, tile.dv_hi
                    )
                    > 0.0
                ):
                    tiles.append(tile)
                    continue
                if dep >= max_depth + 2 or len(tiles) + len(sub_queue) > max_pairs:
                    return (
                        False,
                        False,
                        "Could not partition surface into locally injective tiles.",
                    )
                um, vm = (tu0 + tu1) / 2, (tv0 + tv1) / 2
                sub_queue.append((tu0, um, tv0, vm, dep + 1))
                sub_queue.append((um, tu1, tv0, vm, dep + 1))
                sub_queue.append((tu0, um, vm, tv1, dep + 1))
                sub_queue.append((um, tu1, vm, tv1, dep + 1))

    # Build initial overlapping pair queue via broad-phase AABB pruning.
    pair_queue: deque[tuple[_EmbeddingTile, _EmbeddingTile]] = deque(
        _initial_overlapping_tile_pairs(tiles)
    )

    checked_pairs = 0
    while pair_queue:
        if checked_pairs >= max_pairs:
            return (
                False,
                False,
                "Global non-self-intersection proof exceeded pair budget.",
            )
        a, b = pair_queue.popleft()
        checked_pairs += 1
        if _aabb_disjoint(a.p_lo, a.p_hi, b.p_lo, b.p_hi):
            continue

        adj_kind, sgn_u, sgn_v = _tile_pair_adjacency(
            a,
            b,
            patch_domains,
            num_patches=len(patches),
            closed_u=closed_u,
            closed_v=closed_v,
            strip_chain=strip_chain,
        )
        if adj_kind == "u_edge":
            # Shared boundary runs along v; check cone separation of (du_a, du_b) wrt dv_shared.
            dv_shared = (np.minimum(a.dv_lo, b.dv_lo), np.maximum(a.dv_hi, b.dv_hi))
            if _cone_separate_shared_edge(
                (a.du_lo, a.du_hi), (b.du_lo, b.du_hi), dv_shared
            ):
                continue
        elif adj_kind == "v_edge":
            du_shared = (np.minimum(a.du_lo, b.du_lo), np.maximum(a.du_hi, b.du_hi))
            if _cone_separate_shared_edge(
                (a.dv_lo, a.dv_hi), (b.dv_lo, b.dv_hi), du_shared
            ):
                continue
        elif adj_kind == "corner":
            if _cone_separate_shared_corner(
                (a.du_lo, a.du_hi),
                (b.du_lo, b.du_hi),
                (a.dv_lo, a.dv_hi),
                (b.dv_lo, b.dv_hi),
                sgn_u,
                sgn_v,
            ):
                continue
        else:
            # Non-adjacent overlapping AABBs: probe for a concrete surface crossing.
            if _probe_non_adjacent_crossing(patches, a, b, scale):
                return (
                    False,
                    True,
                    "Global self-intersection detected between non-adjacent surface regions.",
                )

        # Subdivide whichever tile has larger AABB diameter.
        diam_a = float(binary64_norm(a.p_hi - a.p_lo))
        diam_b = float(binary64_norm(b.p_hi - b.p_lo))
        split_first = diam_a >= diam_b and a.depth < max_depth
        if not split_first and b.depth >= max_depth:
            if a.depth < max_depth:
                split_first = True
            else:
                return (
                    False,
                    False,
                    "Could not certify separation of overlapping surface tiles within subdivision depth.",
                )
        if split_first:
            children = _split_embedding_tile(a)
            if children is None:
                return False, False, "Tile subdivision failed denominator positivity."
            for ch in children:
                if not _aabb_disjoint(ch.p_lo, ch.p_hi, b.p_lo, b.p_hi):
                    pair_queue.append((ch, b))
        else:
            children = _split_embedding_tile(b)
            if children is None:
                return False, False, "Tile subdivision failed denominator positivity."
            for ch in children:
                if not _aabb_disjoint(a.p_lo, a.p_hi, ch.p_lo, ch.p_hi):
                    pair_queue.append((a, ch))

    return True, False, ""


__all__ = [
    "certify_bspline_patches_embedding",
    "certify_surface_regularity",
]
