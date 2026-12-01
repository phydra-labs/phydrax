#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Fixed-budget differentiable GJK, EPA, proximity, and linear sweep kernels.

All kernels operate on the Minkowski difference ``C = K_A ⊖ K_B`` of two convex
cores ``K_A`` and ``K_B`` in world coordinates, with rounding margins
``margin_a`` and ``margin_b`` applied analytically after core evaluation.

Sign and normal convention (shared across GJK, EPA, proximity, and clipping):
- ``normal`` is a unit vector pointing from shape A toward shape B (equivalently
  the outward unit normal of ``C = K_A ⊖ K_B`` at its closest boundary point to
  the origin).
- ``signed_distance = (witness_b - witness_a) · normal`` is strictly positive
  when separated, zero at grazing contact, and negative when penetrating.
- ``witness_a = core_witness_a + margin_a * normal`` and
  ``witness_b = core_witness_b - margin_b * normal``.
- Whenever ``core_distance > 0`` (covering separated, grazing with positive
  margin, and margin-overlapping configurations), ``convex_core_proximity``
  provides exact first-order Danskin envelope derivatives via ``custom_jvp``.
  Degenerate ``core_distance == 0`` (including ``margin == 0`` contact) and
  non-converged evaluations keep inspectable primal outputs while guarding
  derivatives through ``guard_derivative_validity``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import partial
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    DOMAIN_REASON_SHIFT,
    guard_derivative_validity,
    safe_norm,
    switch_where,
    SwitchDeclaration,
)
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_finite_float, positive_integer
from ..linalg import SmallLinearSolvePlan, solve_small_linear
from ..typing import checked, ConvertibleToArray
from ._convex_core import (
    _core_support_single,
    ConvexCoreKind,
    ConvexCoreParameters,
    CubemapGaussMap,
)


class GJKStatus(IntEnum):
    """Terminal status of a fixed-budget GJK core distance query."""

    SEPARATED = 0
    INTERSECTING = 1
    ITERATION_LIMIT = 2
    DEGENERATE = 3


class EPAStatus(IntEnum):
    """Terminal status of a fixed-budget EPA core penetration query."""

    CONVERGED = 0
    NOT_PENETRATING = 1
    ITERATION_LIMIT = 2
    CAPACITY_EXCEEDED = 3
    DEGENERATE = 4


class GJKSweepStatus(IntEnum):
    """Terminal status of a conservative-advancement linear sweep query."""

    HIT = 0
    MISS = 1
    INITIAL_OVERLAP = 2
    ITERATION_LIMIT = 3
    DEGENERATE = 4


# Domain-specific admissibility reason bits (above DOMAIN_REASON_SHIFT).
_REASON_ITERATION_LIMIT = 1 << (DOMAIN_REASON_SHIFT + 0)
_REASON_DEGENERATE = 1 << (DOMAIN_REASON_SHIFT + 1)
_REASON_NOT_PENETRATING = 1 << (DOMAIN_REASON_SHIFT + 2)

# Auditable switch declarations for proximity regime transitions.
PROXIMITY_CORE_REGIME_SWITCH = SwitchDeclaration(
    "geometry.convex_core_proximity.core_regime",
    "core_distance > simplex_tolerance separating GJK smooth core gap from EPA core penetration",
    smoothness="kink",
    route_note="Smooth C1 Danskin JVP holds when core_distance > 0; EPA branch guards derivatives.",
)
PROXIMITY_ZERO_MARGIN_SWITCH = SwitchDeclaration(
    "geometry.convex_core_proximity.zero_margin_contact",
    "margin_a + margin_b > 0 maintaining positive core separation through grazing and margin overlap",
    smoothness="jump",
    route_note="Zero-margin touching/penetrating contacts are guarded with guard_derivative_validity.",
)

_SMALL_SOLVE_3 = SmallLinearSolvePlan(
    3,
    singular_tolerance=1.0e-12,
    maximum_condition=1.0e12,
    refinement_iterations=0,
)


@final
class GJKPolicy(StrictModule, NonTrainableState):
    """Immutable fixed-budget configuration for ``gjk_distance`` and sweeps."""

    max_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    simplex_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 64,
        tolerance: float = 1.0e-12,
        relative_tolerance: float = 1.0e-11,
        simplex_tolerance: float = 1.0e-12,
    ) -> None:
        max_iter = positive_integer(max_iterations, "max_iterations")
        tol = positive_finite_float(tolerance, "tolerance")
        rel_tol = finite_real_scalar(relative_tolerance, "relative_tolerance")
        if rel_tol < 0.0:
            raise ValueError("relative_tolerance must be nonnegative.")
        simplex_tol = positive_finite_float(simplex_tolerance, "simplex_tolerance")
        self.max_iterations = max_iter
        self.tolerance = tol
        self.relative_tolerance = rel_tol
        self.simplex_tolerance = simplex_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "gjk-policy",
                "max_iterations": max_iter,
                "tolerance": tol,
                "relative_tolerance": rel_tol,
                "simplex_tolerance": simplex_tol,
            }
        )


@final
class EPAPolicy(StrictModule, NonTrainableState):
    """Immutable fixed-budget and fixed-capacity configuration for ``epa_penetration``."""

    max_iterations: int = eqx.field(static=True)
    max_vertices: int = eqx.field(static=True)
    max_faces: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    degenerate_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 96,
        max_vertices: int = 96,
        max_faces: int = 192,
        tolerance: float = 1.0e-8,
        degenerate_tolerance: float = 1.0e-12,
    ) -> None:
        max_iter = positive_integer(max_iterations, "max_iterations")
        max_v = positive_integer(max_vertices, "max_vertices")
        max_f = positive_integer(max_faces, "max_faces")
        if max_v < 5:
            raise ValueError(
                "max_vertices must be at least 5 to hold an initial polytope."
            )
        if max_f < 6:
            raise ValueError("max_faces must be at least 6 to hold an initial polytope.")
        tol = positive_finite_float(tolerance, "tolerance")
        deg_tol = positive_finite_float(degenerate_tolerance, "degenerate_tolerance")
        self.max_iterations = max_iter
        self.max_vertices = max_v
        self.max_faces = max_f
        self.tolerance = tol
        self.degenerate_tolerance = deg_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "epa-policy",
                "max_iterations": max_iter,
                "max_vertices": max_v,
                "max_faces": max_f,
                "tolerance": tol,
                "degenerate_tolerance": deg_tol,
            }
        )


@final
class GJKResult(StrictModule):
    """Output of a fixed-budget GJK core distance evaluation."""

    core_distance: Array
    normal: Array
    witness_a: Array
    witness_b: Array
    simplex_c: Array
    simplex_a: Array
    simplex_b: Array
    simplex_weights: Array
    simplex_size: Array
    simplex_idx_a: Array
    simplex_idx_b: Array
    iterations: Array
    status: Array
    admissibility: AdmissibilityHeader
    regularity_margin: Array


@final
class EPAResult(StrictModule):
    """Output of a fixed-budget EPA core penetration evaluation."""

    penetration_depth: Array
    normal: Array
    witness_a: Array
    witness_b: Array
    face_weights: Array
    face_idx_a: Array
    face_idx_b: Array
    iterations: Array
    num_vertices: Array
    num_faces: Array
    status: Array
    admissibility: AdmissibilityHeader
    regularity_margin: Array


@final
class ConvexProximityResult(StrictModule):
    """Unified Minkowski-rounded convex proximity result with admissibility evidence."""

    signed_distance: Array
    core_distance: Array
    normal: Array
    witness_a: Array
    witness_b: Array
    core_witness_a: Array
    core_witness_b: Array
    used_epa: Array
    gjk_status: Array
    epa_status: Array
    gjk_iterations: Array
    epa_iterations: Array
    admissibility: AdmissibilityHeader
    regularity_margin: Array


@final
class GJKSweepResult(StrictModule):
    """Result of a conservative-advancement linear sweep (TOI) query."""

    hit: Array
    initial_overlap: Array
    toi: Array
    normal: Array
    witness_a: Array
    witness_b: Array
    iterations: Array
    status: Array
    admissibility: AdmissibilityHeader
    regularity_margin: Array


# ---------------------------------------------------------------------------
# Minkowski-difference support & simplex minimum-norm primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _CoreState:
    """Internal posed convex core bundle for GJK/EPA/sweep kernels."""

    kind: ConvexCoreKind
    half_extents: Array
    vertices: Array | None
    gauss_map: CubemapGaussMap | None
    position: Array
    rotation: Array


@dataclass(frozen=True, slots=True)
class _ProximitySpec:
    """Static non-differentiable descriptor for ``_proximity_differentiable``."""

    kind_a: ConvexCoreKind
    gauss_a: CubemapGaussMap | None
    kind_b: ConvexCoreKind
    gauss_b: CubemapGaussMap | None
    gjk_policy: GJKPolicy
    epa_policy: EPAPolicy


def _inputs_finite(core_a: _CoreState, core_b: _CoreState, /) -> Array:
    """Return True iff all numerical core parameters, poses, and vertices are finite."""
    finite = (
        jnp.all(jnp.isfinite(core_a.half_extents))
        & jnp.all(jnp.isfinite(core_a.position))
        & jnp.all(jnp.isfinite(core_a.rotation))
        & jnp.all(jnp.isfinite(core_b.half_extents))
        & jnp.all(jnp.isfinite(core_b.position))
        & jnp.all(jnp.isfinite(core_b.rotation))
    )
    if core_a.vertices is not None:
        finite = finite & jnp.all(jnp.isfinite(core_a.vertices))
    if core_b.vertices is not None:
        finite = finite & jnp.all(jnp.isfinite(core_b.vertices))
    return finite


def _minkowski_support(
    core_a: _CoreState,
    core_b: _CoreState,
    direction: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate support of ``C = K_A ⊖ K_B`` along world ``direction``."""
    loc_a, idx_a = _core_support_single(
        core_a.kind,
        core_a.half_extents,
        core_a.rotation.T @ direction,
        core_a.vertices,
        core_a.gauss_map,
    )
    loc_b, idx_b = _core_support_single(
        core_b.kind,
        core_b.half_extents,
        core_b.rotation.T @ (-direction),
        core_b.vertices,
        core_b.gauss_map,
    )
    w_a = core_a.rotation @ loc_a + core_a.position
    w_b = core_b.rotation @ loc_b + core_b.position
    return w_a - w_b, w_a, w_b, idx_a, idx_b


def _closest_on_segment_raw(
    w0: Array, w1: Array, tol: Array, /
) -> tuple[Array, Array, Array, Array]:
    """Return ``(point, l0, l1, interior_valid)`` for origin projection onto segment ``w0->w1``."""
    dtype = w0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eps2 = jnp.asarray(float(jnp.finfo(dtype).eps) ** 2, dtype=dtype)
    edge = w1 - w0
    ee = jnp.dot(edge, edge)
    scale = jnp.maximum(jnp.maximum(jnp.dot(w0, w0), jnp.dot(w1, w1)), one)
    nondeg = ee > eps2 * scale
    safe_ee = jnp.where(nondeg, ee, one)
    t = -jnp.dot(w0, edge) / safe_ee
    interior = nondeg & (t > zero) & (t < one)
    t_clamped = jnp.clip(t, zero, one)
    pt = (one - t_clamped) * w0 + t_clamped * w1
    del tol
    return pt, one - t_clamped, t_clamped, interior


def _closest_on_triangle(
    c0: Array,
    c1: Array,
    c2: Array,
    tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Exact minimum-norm point on triangle ``(c0, c1, c2)`` via Gram determinant.

    Returns ``(closest, bary3, active_mask3, dist2, size)``.
    """
    dtype = c0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    big = jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    # Candidate 0: Face interior via scale-invariant 2x2 Gram matrix determinant.
    e1 = c1 - c0
    e2 = c2 - c0
    g00 = jnp.dot(e1, e1)
    g01 = jnp.dot(e1, e2)
    g11 = jnp.dot(e2, e2)
    r0 = -jnp.dot(c0, e1)
    r1 = -jnp.dot(c0, e2)
    det = g00 * g11 - g01 * g01
    # Scale-invariant sin^2(angle) check so tiny or skinny simplices on smooth/conical
    # surfaces remain valid down to floating-point precision; argmin over all 7
    # sub-simplices guarantees the face projection is only chosen if it beats all edges.
    g_prod = g00 * g11
    face_nondeg = (
        (g00 > tiny)
        & (g11 > tiny)
        & (det > jnp.asarray(16.0, dtype=dtype) * eps * g_prod)
        & (det > tiny)
    )
    safe_det = jnp.where(face_nondeg, det, one)
    f1 = (g11 * r0 - g01 * r1) / safe_det
    f2 = (g00 * r1 - g01 * r0) / safe_det
    f0 = one - f1 - f2
    p_face = f0 * c0 + f1 * c1 + f2 * c2
    face_valid = (
        face_nondeg
        & (f0 > zero)
        & (f1 > zero)
        & (f2 > zero)
        & jnp.all(jnp.isfinite(p_face))
    )
    d2_face = jnp.where(face_valid, jnp.dot(p_face, p_face), big)

    # Candidates 1, 2, 3: Edges (0,1), (0,2), (1,2).
    p_01, a01, b01, ok_01 = _closest_on_segment_raw(c0, c1, tol)
    p_02, a02, b02, ok_02 = _closest_on_segment_raw(c0, c2, tol)
    p_12, a12, b12, ok_12 = _closest_on_segment_raw(c1, c2, tol)
    d2_01 = jnp.where(ok_01, jnp.dot(p_01, p_01), big)
    d2_02 = jnp.where(ok_02, jnp.dot(p_02, p_02), big)
    d2_12 = jnp.where(ok_12, jnp.dot(p_12, p_12), big)

    # Candidates 4, 5, 6: Vertices 0, 1, 2.
    d2_v0 = jnp.dot(c0, c0)
    d2_v1 = jnp.dot(c1, c1)
    d2_v2 = jnp.dot(c2, c2)

    all_d2 = jnp.stack((d2_v0, d2_v1, d2_v2, d2_01, d2_02, d2_12, d2_face))
    all_pts = jnp.stack((c0, c1, c2, p_01, p_02, p_12, p_face), axis=0)
    all_bary = jnp.stack(
        (
            jnp.stack((one, zero, zero)),
            jnp.stack((zero, one, zero)),
            jnp.stack((zero, zero, one)),
            jnp.stack((a01, b01, zero)),
            jnp.stack((a02, zero, b02)),
            jnp.stack((zero, a12, b12)),
            jnp.stack((f0, f1, f2)),
        ),
        axis=0,
    )
    all_masks = jnp.asarray(
        (
            (True, False, False),
            (False, True, False),
            (False, False, True),
            (True, True, False),
            (True, False, True),
            (False, True, True),
            (True, True, True),
        ),
        dtype=jnp.bool_,
    )
    all_sizes = jnp.asarray((1, 1, 1, 2, 2, 2, 3), dtype=jnp.int32)
    # Vertices precede edges which precede face so exact ties prefer minimal sub-simplices.
    best = jnp.argmin(all_d2)
    return all_pts[best], all_bary[best], all_masks[best], all_d2[best], all_sizes[best]


def _compact_simplex(
    sc: Array,
    sa: Array,
    sb: Array,
    ia: Array,
    ib: Array,
    weights: Array,
    active_mask: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Compact active vertices of a 4-slot simplex to leading indices ``0..new_size-1``."""
    dtype = sc.dtype
    zero3 = jnp.zeros((3,), dtype=dtype)
    zero_w = jnp.asarray(0.0, dtype=dtype)
    no_idx = jnp.asarray(-1, dtype=jnp.int32)

    def body(
        i: int,
        carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        oc, oa, ob, oia, oib, ow, cursor = carry
        keep = active_mask[i]
        slot = jnp.where(keep, cursor, jnp.asarray(4, dtype=jnp.int32))
        oc = oc.at[slot].set(sc[i], mode="drop")
        oa = oa.at[slot].set(sa[i], mode="drop")
        ob = ob.at[slot].set(sb[i], mode="drop")
        oia = oia.at[slot].set(ia[i], mode="drop")
        oib = oib.at[slot].set(ib[i], mode="drop")
        ow = ow.at[slot].set(weights[i], mode="drop")
        cursor = cursor + keep.astype(jnp.int32)
        return oc, oa, ob, oia, oib, ow, cursor

    init = (
        jnp.broadcast_to(zero3, (4, 3)),
        jnp.broadcast_to(zero3, (4, 3)),
        jnp.broadcast_to(zero3, (4, 3)),
        jnp.full((4,), no_idx, dtype=jnp.int32),
        jnp.full((4,), no_idx, dtype=jnp.int32),
        jnp.full((4,), zero_w, dtype=dtype),
        jnp.asarray(0, dtype=jnp.int32),
    )
    return jax.lax.fori_loop(0, 4, body, init)


def _reduce_simplex(
    sc: Array,
    sa: Array,
    sb: Array,
    ia: Array,
    ib: Array,
    size: Array,
    tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute closest point to origin on simplex of ``size`` in 1..4 and prune inactive verts.

    Returns ``(sc, sa, sb, ia, ib, weights, new_size, closest, contains_origin)``.
    """
    dtype = sc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol2 = tol * tol

    # Case size == 1
    p1 = sc[0]
    w1 = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    m1 = jnp.asarray((True, False, False, False), dtype=jnp.bool_)
    in1 = jnp.dot(p1, p1) <= tol2

    # Case size == 2
    p2_seg, a2, b2, ok2 = _closest_on_segment_raw(sc[0], sc[1], tol)
    d2_0 = jnp.dot(sc[0], sc[0])
    d2_1 = jnp.dot(sc[1], sc[1])
    v0_wins = d2_0 <= d2_1
    p2 = jnp.where(ok2, p2_seg, jnp.where(v0_wins, sc[0], sc[1]))
    w2 = jnp.where(
        ok2,
        jnp.stack((a2, b2, zero, zero)),
        jnp.where(
            v0_wins,
            jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype),
            jnp.asarray((0.0, 1.0, 0.0, 0.0), dtype=dtype),
        ),
    )
    m2 = jnp.where(
        ok2,
        jnp.asarray((True, True, False, False), dtype=jnp.bool_),
        jnp.where(
            v0_wins,
            jnp.asarray((True, False, False, False), dtype=jnp.bool_),
            jnp.asarray((False, True, False, False), dtype=jnp.bool_),
        ),
    )
    in2 = jnp.dot(p2, p2) <= tol2

    # Case size == 3
    p3, b3, mask3, d2_3, _ = _closest_on_triangle(sc[0], sc[1], sc[2], tol)
    w3 = jnp.stack((b3[0], b3[1], b3[2], zero))
    m3 = jnp.stack((mask3[0], mask3[1], mask3[2], jnp.asarray(False, dtype=jnp.bool_)))
    in3 = d2_3 <= tol2

    # Case size == 4: check origin containment via SmallLinearSolvePlan(3).
    mat = jnp.stack((sc[1] - sc[0], sc[2] - sc[0], sc[3] - sc[0]), axis=-1)
    tet_solve = solve_small_linear(_SMALL_SOLVE_3, mat, -sc[0])
    lam123 = tet_solve.value
    lam0 = one - jnp.sum(lam123)
    lam4 = jnp.stack((lam0, lam123[0], lam123[1], lam123[2]))
    inside_tet = tet_solve.successful & jnp.all(lam4 >= -tol)
    lam4_pos = jnp.maximum(lam4, zero)
    lam4_sum = jnp.sum(lam4_pos)
    lam4_norm = lam4_pos / jnp.where(lam4_sum > zero, lam4_sum, one)

    # Evaluate all 4 tetrahedron faces for exterior closest point.
    face_ids = (
        (0, 1, 2),
        (0, 1, 3),
        (0, 2, 3),
        (1, 2, 3),
    )
    f_pts: list[Array] = []
    f_ws: list[Array] = []
    f_ms: list[Array] = []
    f_d2s: list[Array] = []
    for i0, i1, i2 in face_ids:
        fp, fb, fm, fd2, _ = _closest_on_triangle(sc[i0], sc[i1], sc[i2], tol)
        fw = (
            jnp.zeros((4,), dtype=dtype)
            .at[i0]
            .set(fb[0])
            .at[i1]
            .set(fb[1])
            .at[i2]
            .set(fb[2])
        )
        fmask = (
            jnp.zeros((4,), dtype=jnp.bool_)
            .at[i0]
            .set(fm[0])
            .at[i1]
            .set(fm[1])
            .at[i2]
            .set(fm[2])
        )
        f_pts.append(fp)
        f_ws.append(fw)
        f_ms.append(fmask)
        f_d2s.append(fd2)
    best_face = jnp.argmin(jnp.stack(f_d2s))
    p4_ext = jnp.stack(f_pts, axis=0)[best_face]
    w4_ext = jnp.stack(f_ws, axis=0)[best_face]
    m4_ext = jnp.stack(f_ms, axis=0)[best_face]
    d2_4_ext = jnp.stack(f_d2s)[best_face]

    p4 = jnp.where(inside_tet, jnp.zeros((3,), dtype=dtype), p4_ext)
    w4 = jnp.where(inside_tet, lam4_norm, w4_ext)
    m4 = jnp.where(inside_tet, jnp.ones((4,), dtype=jnp.bool_), m4_ext)
    in4 = inside_tet | (d2_4_ext <= tol2)

    s_idx = jnp.clip(size - jnp.asarray(1, dtype=jnp.int32), 0, 3)
    closest = jnp.stack((p1, p2, p3, p4), axis=0)[s_idx]
    weights = jnp.stack((w1, w2, w3, w4), axis=0)[s_idx]
    mask = jnp.stack((m1, m2, m3, m4), axis=0)[s_idx]
    contains_origin = jnp.stack((in1, in2, in3, in4))[s_idx]

    c_sc, c_sa, c_sb, c_ia, c_ib, c_w, new_size = _compact_simplex(
        sc, sa, sb, ia, ib, weights, mask
    )
    return c_sc, c_sa, c_sb, c_ia, c_ib, c_w, new_size, closest, contains_origin


type _GJKCarry = tuple[
    Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
]


def _gjk_init_state(
    core_a: _CoreState,
    core_b: _CoreState,
    s_tol: Array,
    finite: Array,
    /,
) -> _GJKCarry:
    """Seed the initial 1-simplex and terminal flags for fixed-budget GJK."""
    dtype = core_a.half_extents.dtype
    center_dir = core_b.position - core_a.position
    center_norm = safe_norm(center_dir, axis=-1)
    init_dir = jnp.where(
        center_norm > s_tol,
        center_dir,
        jnp.asarray((1.0, 0.0, 0.0), dtype=dtype),
    )
    w0, wa0, wb0, ia0, ib0 = _minkowski_support(core_a, core_b, init_dir)
    sc0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(w0)
    sa0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(wa0)
    sb0 = jnp.zeros((4, 3), dtype=dtype).at[0].set(wb0)
    ia_arr0 = jnp.full((4,), -1, dtype=jnp.int32).at[0].set(ia0)
    ib_arr0 = jnp.full((4,), -1, dtype=jnp.int32).at[0].set(ib0)
    weights0 = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype)
    size0 = jnp.asarray(1, dtype=jnp.int32)
    init_hit = safe_norm(w0, axis=-1) <= s_tol
    done0 = (~finite) | init_hit
    status0 = jnp.where(
        ~finite,
        jnp.asarray(int(GJKStatus.DEGENERATE), dtype=jnp.int32),
        jnp.where(
            init_hit,
            jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32),
            jnp.asarray(int(GJKStatus.ITERATION_LIMIT), dtype=jnp.int32),
        ),
    )
    return (
        sc0,
        sa0,
        sb0,
        ia_arr0,
        ib_arr0,
        weights0,
        size0,
        w0,
        done0,
        status0,
        jnp.asarray(0, dtype=jnp.int32),
    )


def _gjk_step(
    core_a: _CoreState,
    core_b: _CoreState,
    tol: Array,
    rel_tol: Array,
    s_tol: Array,
    carry: _GJKCarry,
    /,
) -> _GJKCarry:
    """Execute one masked fixed-budget GJK support + simplex-reduction step."""
    sc, sa, sb, ia, ib, weights, size, v, done, status, iters = carry
    dtype = sc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    d_now = safe_norm(v, axis=-1)
    safe_d = jnp.where(d_now > zero, d_now, one)
    w, wa, wb, wia, wib = _minkowski_support(core_a, core_b, -v)
    lower_bound = jnp.dot(w, v) / safe_d
    gap = d_now - lower_bound
    tol_eff = tol + rel_tol * d_now

    slots = jnp.arange(4, dtype=jnp.int32)
    active = slots < size
    diff_sq = jnp.sum((sc - w[None, :]) ** 2, axis=-1)
    dup_tol2 = s_tol * s_tol * jnp.maximum(jnp.dot(w, w), one)
    duplicate = jnp.any(active & (diff_sq <= dup_tol2))
    converged = (gap <= tol_eff) | duplicate

    append_slot = jnp.minimum(size, jnp.asarray(3, dtype=jnp.int32))
    sc_ext = sc.at[append_slot].set(w)
    sa_ext = sa.at[append_slot].set(wa)
    sb_ext = sb.at[append_slot].set(wb)
    ia_ext = ia.at[append_slot].set(wia)
    ib_ext = ib.at[append_slot].set(wib)
    ext_size = jnp.minimum(
        size + jnp.asarray(1, dtype=jnp.int32), jnp.asarray(4, dtype=jnp.int32)
    )

    r_sc, r_sa, r_sb, r_ia, r_ib, r_w, r_size, r_v, hit_origin = _reduce_simplex(
        sc_ext, sa_ext, sb_ext, ia_ext, ib_ext, ext_size, s_tol
    )
    eps_fp = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    d2_now = jnp.dot(v, v)
    d2_new = jnp.dot(r_v, r_v)
    stagnated = (
        (~hit_origin)
        & (
            d2_new
            >= d2_now - jnp.asarray(4.0, dtype=dtype) * eps_fp * jnp.maximum(d2_now, one)
        )
        & (
            gap
            <= jnp.maximum(
                tol_eff, jnp.asarray(1.0e-8, dtype=dtype) * jnp.maximum(d_now, one)
            )
        )
    )
    converged_eff = converged | stagnated
    step_active = ~done
    hit_now = step_active & (~converged_eff) & hit_origin
    sep_now = step_active & converged_eff
    update_simplex = step_active & (~converged_eff)

    return (
        jnp.where(update_simplex, r_sc, sc),
        jnp.where(update_simplex, r_sa, sa),
        jnp.where(update_simplex, r_sb, sb),
        jnp.where(update_simplex, r_ia, ia),
        jnp.where(update_simplex, r_ib, ib),
        jnp.where(update_simplex, r_w, weights),
        jnp.where(update_simplex, r_size, size),
        jnp.where(update_simplex, r_v, v),
        done | sep_now | hit_now,
        jnp.where(
            sep_now,
            jnp.asarray(int(GJKStatus.SEPARATED), dtype=jnp.int32),
            jnp.where(
                hit_now,
                jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32),
                status,
            ),
        ),
        iters + step_active.astype(jnp.int32),
    )


def _finalize_gjk_result(
    final_carry: _GJKCarry,
    s_tol: Array,
    finite: Array,
    policy: GJKPolicy,
    /,
) -> GJKResult:
    """Assemble witnesses, normal, admissibility, and ``GJKResult``."""
    sc, sa, sb, ia, ib, weights, size, _, _, status, iters = final_carry
    dtype = sc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    witness_a = jnp.sum(weights[:, None] * sa, axis=0)
    witness_b = jnp.sum(weights[:, None] * sb, axis=0)
    v_final = witness_a - witness_b
    raw_dist = safe_norm(v_final, axis=-1)
    is_sep = status == jnp.asarray(int(GJKStatus.SEPARATED), dtype=jnp.int32)
    is_hit = status == jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32)
    is_limit = status == jnp.asarray(int(GJKStatus.ITERATION_LIMIT), dtype=jnp.int32)
    is_deg = status == jnp.asarray(int(GJKStatus.DEGENERATE), dtype=jnp.int32)

    core_distance = jnp.where(is_hit, zero, raw_dist)
    valid_normal = (raw_dist > s_tol) & (~is_hit) & (~is_deg)
    safe_dist = jnp.where(valid_normal, raw_dist, one)
    normal = jnp.where(valid_normal, -v_final / safe_dist, jnp.zeros((3,), dtype=dtype))

    ok = (is_sep | is_hit) & finite & jnp.isfinite(core_distance)
    reasons = jnp.asarray(0, dtype=jnp.uint32)
    reasons = jnp.where(
        finite & jnp.isfinite(core_distance),
        reasons,
        reasons | jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
    )
    reasons = jnp.where(
        is_limit,
        reasons | jnp.asarray(_REASON_ITERATION_LIMIT, dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_deg,
        reasons | jnp.asarray(_REASON_DEGENERATE, dtype=jnp.uint32),
        reasons,
    )
    reg_margin = jnp.where(is_sep, core_distance, zero)
    adm_margin = jnp.where(ok, reg_margin, jnp.asarray(-1.0, dtype=dtype))
    admissibility = AdmissibilityHeader(
        adm_margin,
        reasons,
        "geometry.gjk_distance",
        policy.policy_id,
    )
    return GJKResult(
        core_distance=core_distance,
        normal=normal,
        witness_a=witness_a,
        witness_b=witness_b,
        simplex_c=sc,
        simplex_a=sa,
        simplex_b=sb,
        simplex_weights=weights,
        simplex_size=size,
        simplex_idx_a=ia,
        simplex_idx_b=ib,
        iterations=iters,
        status=status,
        admissibility=admissibility,
        regularity_margin=reg_margin,
    )


def _smooth_support_and_hessian_world(
    core: _CoreState,
    world_dir: Array,
    /,
) -> tuple[Array, Array]:
    """Return ``(world_support_point, world_support_hessian)`` for ``point``/``ellipsoid``."""
    dtype = core.half_extents.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    if core.kind == "point":
        return core.position, jnp.zeros((3, 3), dtype=dtype)
    n_loc = core.rotation.T @ world_dir
    he = core.half_extents
    scaled = he * n_loc
    q = safe_norm(scaled, axis=-1)
    pos_q = q > jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    safe_q = jnp.where(pos_q, q, one)
    u_loc = (he * scaled) / safe_q
    h_loc = jnp.where(
        pos_q,
        (jnp.diag(he * he) - u_loc[:, None] * u_loc[None, :]) / safe_q,
        jnp.zeros((3, 3), dtype=dtype),
    )
    return core.rotation @ u_loc + core.position, core.rotation @ h_loc @ core.rotation.T


def _polish_smooth_gjk_result(
    core_a: _CoreState,
    core_b: _CoreState,
    result: GJKResult,
    s_tol: Array,
    /,
) -> GJKResult:
    """Polish separated smooth-core (``point``/``ellipsoid``) witnesses to machine precision.

    GJK stops at duality gap ``O(tol)`` which leaves smooth-surface normals and
    witnesses accurate only to ``O(sqrt(tol))``. Four tangential KKT Newton steps
    on ``T^T (w_b(n) - w_a(n)) = 0`` converge quadratically to machine precision.
    """
    dtype = result.core_distance.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    is_sep = (result.status == jnp.asarray(int(GJKStatus.SEPARATED), dtype=jnp.int32)) & (
        result.core_distance > s_tol
    )

    def newton_step(
        _: int, carry: tuple[Array, Array, Array]
    ) -> tuple[Array, Array, Array]:
        n_cur, wa_cur, wb_cur = carry
        wa, ha = _smooth_support_and_hessian_world(core_a, n_cur)
        wb, hb = _smooth_support_and_hessian_world(core_b, -n_cur)
        diff = wb - wa
        d_cur = jnp.dot(diff, n_cur)
        t1, t2 = _orthonormal_perp(n_cur)
        t_basis = jnp.stack((t1, t2), axis=-1)
        res = t_basis.T @ diff
        k_mat = jnp.maximum(d_cur, s_tol) * jnp.eye(2, dtype=dtype) + (
            t_basis.T @ (ha + hb) @ t_basis
        )
        k_inv, k_ok = _inv2x2(k_mat)
        eta = jnp.where(k_ok & (d_cur > s_tol), k_inv @ res, jnp.zeros((2,), dtype=dtype))
        n_raw = n_cur + t_basis @ eta
        n_norm = safe_norm(n_raw, axis=-1)
        valid_upd = (
            k_ok & (d_cur > s_tol) & (n_norm > s_tol) & jnp.all(jnp.isfinite(n_raw))
        )
        n_next = jnp.where(valid_upd, n_raw / jnp.where(valid_upd, n_norm, one), n_cur)
        return n_next, jnp.where(valid_upd, wa, wa_cur), jnp.where(valid_upd, wb, wb_cur)

    n_pol, _, _ = jax.lax.fori_loop(
        0,
        6,
        newton_step,
        (result.normal, result.witness_a, result.witness_b),
    )
    wa_pol, _ = _smooth_support_and_hessian_world(core_a, n_pol)
    wb_pol, _ = _smooth_support_and_hessian_world(core_b, -n_pol)
    diff_pol = wb_pol - wa_pol
    dist_pol = safe_norm(diff_pol, axis=-1)
    pol_ok = (
        is_sep
        & (dist_pol > s_tol)
        & jnp.all(jnp.isfinite(diff_pol))
        & (dist_pol <= result.core_distance + jnp.asarray(1.0e-7, dtype=dtype))
    )
    n_final = jnp.where(
        pol_ok, diff_pol / jnp.where(pol_ok, dist_pol, one), result.normal
    )
    dist_final = jnp.where(pol_ok, dist_pol, result.core_distance)
    wa_final = jnp.where(pol_ok, wa_pol, result.witness_a)
    wb_final = jnp.where(pol_ok, wb_pol, result.witness_b)
    reg_final = jnp.where(pol_ok, dist_pol, result.regularity_margin)
    adm_final = AdmissibilityHeader(
        jnp.where(
            pol_ok & result.admissibility.eligible, dist_pol, result.admissibility.margin
        ),
        result.admissibility.reason_bits,
        result.admissibility.model_id,
        result.admissibility.evidence_id,
    )
    return GJKResult(
        core_distance=dist_final,
        normal=n_final,
        witness_a=wa_final,
        witness_b=wb_final,
        simplex_c=result.simplex_c,
        simplex_a=result.simplex_a,
        simplex_b=result.simplex_b,
        simplex_weights=result.simplex_weights,
        simplex_size=result.simplex_size,
        simplex_idx_a=result.simplex_idx_a,
        simplex_idx_b=result.simplex_idx_b,
        iterations=result.iterations,
        status=result.status,
        admissibility=adm_final,
        regularity_margin=reg_final,
    )


def _gjk_distance_raw(
    core_a: _CoreState,
    core_b: _CoreState,
    policy: GJKPolicy,
    /,
) -> GJKResult:
    """Pure-JAX fixed-budget GJK core distance kernel."""
    dtype = core_a.half_extents.dtype
    tol = jnp.asarray(policy.tolerance, dtype=dtype)
    rel_tol = jnp.asarray(policy.relative_tolerance, dtype=dtype)
    s_tol = jnp.asarray(policy.simplex_tolerance, dtype=dtype)
    finite = _inputs_finite(core_a, core_b)
    init_carry = _gjk_init_state(core_a, core_b, s_tol, finite)
    final_carry = jax.lax.fori_loop(
        0,
        policy.max_iterations,
        lambda _, carry: _gjk_step(core_a, core_b, tol, rel_tol, s_tol, carry),
        init_carry,
    )
    result = _finalize_gjk_result(final_carry, s_tol, finite, policy)
    if core_a.kind in ("point", "ellipsoid") and core_b.kind in ("point", "ellipsoid"):
        return _polish_smooth_gjk_result(core_a, core_b, result, s_tol)
    return result


@checked
def gjk_distance(
    core_a: ConvexCoreParameters,
    position_a: ConvertibleToArray,
    rotation_a: ConvertibleToArray,
    core_b: ConvexCoreParameters,
    position_b: ConvertibleToArray,
    rotation_b: ConvertibleToArray,
    /,
    *,
    policy: GJKPolicy = GJKPolicy(),
) -> GJKResult:
    """Compute exact core-to-core separation distance between two convex cores via GJK."""
    dtype = jnp.result_type(core_a.half_extents.dtype, core_b.half_extents.dtype)
    pos_a = jnp.asarray(position_a, dtype=dtype)
    rot_a = jnp.asarray(rotation_a, dtype=dtype)
    pos_b = jnp.asarray(position_b, dtype=dtype)
    rot_b = jnp.asarray(rotation_b, dtype=dtype)
    if pos_a.shape != (3,) or pos_b.shape != (3,):
        raise ValueError("Positions must have shape (3,).")
    if rot_a.shape != (3, 3) or rot_b.shape != (3, 3):
        raise ValueError("Rotations must have shape (3, 3).")
    verts_a = None if core_a.vertices is None else core_a.vertices.astype(dtype)
    verts_b = None if core_b.vertices is None else core_b.vertices.astype(dtype)
    state_a = _CoreState(
        core_a.kind,
        core_a.half_extents.astype(dtype),
        verts_a,
        core_a.gauss_map,
        pos_a,
        rot_a,
    )
    state_b = _CoreState(
        core_b.kind,
        core_b.half_extents.astype(dtype),
        verts_b,
        core_b.gauss_map,
        pos_b,
        rot_b,
    )
    return _gjk_distance_raw(state_a, state_b, policy)


# ---------------------------------------------------------------------------
# Fixed-capacity pure-JAX EPA penetration kernel
# ---------------------------------------------------------------------------


def _orthonormal_perp(axis: Array, /) -> tuple[Array, Array]:
    """Return two unit vectors ``(u, v)`` orthonormal to nonzero ``axis``."""
    dtype = axis.dtype
    n = safe_norm(axis, axis=-1)
    unit = axis / jnp.where(
        n > jnp.asarray(0.0, dtype=dtype), n, jnp.asarray(1.0, dtype=dtype)
    )
    helper = jnp.where(
        jnp.abs(unit[0]) < jnp.asarray(0.875, dtype=dtype),
        jnp.asarray((1.0, 0.0, 0.0), dtype=dtype),
        jnp.asarray((0.0, 1.0, 0.0), dtype=dtype),
    )
    u_raw = jnp.cross(unit, helper)
    u_n = safe_norm(u_raw, axis=-1)
    u = u_raw / jnp.where(
        u_n > jnp.asarray(0.0, dtype=dtype), u_n, jnp.asarray(1.0, dtype=dtype)
    )
    v = jnp.cross(unit, u)
    return u, v


def _face_plane(
    verts_c: Array, i0: Array, i1: Array, i2: Array, deg_tol: Array, /
) -> tuple[Array, Array, Array]:
    """Compute scale-invariant outward unit normal, origin distance, and non-degeneracy."""
    dtype = verts_c.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    v0 = verts_c[i0]
    v1 = verts_c[i1]
    v2 = verts_c[i2]
    e1 = v1 - v0
    e2 = v2 - v0
    l1 = safe_norm(e1, axis=-1)
    l2 = safe_norm(e2, axis=-1)
    edges_ok = (l1 > tiny) & (l2 > tiny)
    u1 = e1 / jnp.where(edges_ok, l1, one)
    u2 = e2 / jnp.where(edges_ok, l2, one)
    raw_n = jnp.cross(u1, u2)
    norm = safe_norm(raw_n, axis=-1)
    valid = edges_ok & (norm > deg_tol) & (norm > tiny)
    safe_n = jnp.where(valid, norm, one)
    normal = jnp.where(valid, raw_n / safe_n, jnp.zeros((3,), dtype=dtype))
    dist = jnp.where(valid, jnp.dot(normal, v0), jnp.asarray(jnp.inf, dtype=dtype))
    return normal, dist, valid


def _select_coplanar_origin_triangle(
    sc_u: Array,
    deg_tol: Array,
    /,
) -> tuple[Array, Array]:
    """Select the best non-degenerate origin-containing triangle of a coplanar 4-simplex."""
    dtype = sc_u.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    face_ids = jnp.asarray(((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)), dtype=jnp.int32)

    def eval_tri(tri: Array) -> tuple[Array, Array]:
        p0, p1, p2 = sc_u[tri[0]], sc_u[tri[1]], sc_u[tri[2]]
        _, _, _, d2_u, _ = _closest_on_triangle(p0, p1, p2, deg_tol)
        area_u = safe_norm(jnp.cross(p1 - p0, p2 - p0), axis=-1)
        return d2_u, area_u

    d2s, areas = jax.vmap(eval_tri)(face_ids)
    tri_ok = areas > deg_tol
    min_d2 = jnp.min(jnp.where(tri_ok, d2s, inf))
    near_min = tri_ok & (
        d2s <= min_d2 + deg_tol * deg_tol + jnp.asarray(64.0, dtype=dtype) * eps
    )
    best_k = jnp.argmax(jnp.where(near_min, areas, -one)).astype(jnp.int32)
    return face_ids[best_k], jnp.any(tri_ok)


def _build_epa_bipyramid(
    gjk: GJKResult,
    core_a: _CoreState,
    core_b: _CoreState,
    c6: Array,
    a6: Array,
    b6: Array,
    ia6: Array,
    ib6: Array,
    scale: Array,
    tet_valid: Array,
    deg_tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Build a 5-vertex triangular bipyramid enclosing the origin from a 1..4-simplex."""
    dtype = scale.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    sc, sa, sb, sia, sib = (
        gjk.simplex_c,
        gjk.simplex_a,
        gjk.simplex_b,
        gjk.simplex_idx_a,
        gjk.simplex_idx_b,
    )
    sc_u = sc / scale
    coplanar_tri, has_coplanar_tri = _select_coplanar_origin_triangle(sc_u, deg_tol)
    use_coplanar = (
        (gjk.simplex_size == jnp.asarray(4, dtype=jnp.int32))
        & (~tet_valid)
        & has_coplanar_tri
    )

    # 1D / 2D fallback blow-up when not using a coplanar 4-simplex triangle.
    best1 = jnp.argmax(jnp.sum((c6 - sc[0][None, :]) ** 2, axis=-1))
    seg01_ok = safe_norm(sc_u[1] - sc_u[0], axis=-1) > deg_tol
    need1 = (gjk.simplex_size < jnp.asarray(2, dtype=jnp.int32)) | (~seg01_ok)
    fb_w1 = jnp.where(need1, c6[best1], sc[1])
    fb_wa1 = jnp.where(need1, a6[best1], sa[1])
    fb_wb1 = jnp.where(need1, b6[best1], sb[1])
    fb_ia1 = jnp.where(need1, ia6[best1], sia[1])
    fb_ib1 = jnp.where(need1, ib6[best1], sib[1])

    u_perp, v_perp = _orthonormal_perp(fb_w1 - sc[0])
    dirs4 = jnp.stack((u_perp, -u_perp, v_perp, -v_perp), axis=0)
    c4, a4, b4, ia4, ib4 = jax.vmap(lambda d: _minkowski_support(core_a, core_b, d))(
        dirs4
    )
    area4 = jnp.sum(
        jnp.cross((c4 - sc[0][None, :]) / scale, ((fb_w1 - sc[0]) / scale)[None, :]) ** 2,
        axis=-1,
    )
    best2 = jnp.argmax(area4)
    tri_cross_existing = safe_norm(
        jnp.cross((fb_w1 - sc[0]) / scale, (sc[2] - sc[0]) / scale), axis=-1
    )
    need2 = (gjk.simplex_size < jnp.asarray(3, dtype=jnp.int32)) | (
        tri_cross_existing <= deg_tol
    )
    fb_w2 = jnp.where(need2, c4[best2], sc[2])
    fb_wa2 = jnp.where(need2, a4[best2], sa[2])
    fb_wb2 = jnp.where(need2, b4[best2], sb[2])
    fb_ia2 = jnp.where(need2, ia4[best2], sia[2])
    fb_ib2 = jnp.where(need2, ib4[best2], sib[2])

    i0, i1, i2 = coplanar_tri[0], coplanar_tri[1], coplanar_tri[2]
    w0 = jnp.where(use_coplanar, sc[i0], sc[0])
    wa0 = jnp.where(use_coplanar, sa[i0], sa[0])
    wb0 = jnp.where(use_coplanar, sb[i0], sb[0])
    ia0 = jnp.where(use_coplanar, sia[i0], sia[0])
    ib0 = jnp.where(use_coplanar, sib[i0], sib[0])
    w1 = jnp.where(use_coplanar, sc[i1], fb_w1)
    wa1 = jnp.where(use_coplanar, sa[i1], fb_wa1)
    wb1 = jnp.where(use_coplanar, sb[i1], fb_wb1)
    ia1 = jnp.where(use_coplanar, sia[i1], fb_ia1)
    ib1 = jnp.where(use_coplanar, sib[i1], fb_ib1)
    w2 = jnp.where(use_coplanar, sc[i2], fb_w2)
    wa2 = jnp.where(use_coplanar, sa[i2], fb_wa2)
    wb2 = jnp.where(use_coplanar, sb[i2], fb_wb2)
    ia2 = jnp.where(use_coplanar, sia[i2], fb_ia2)
    ib2 = jnp.where(use_coplanar, sib[i2], fb_ib2)

    tri_cross_u = jnp.cross((w1 - w0) / scale, (w2 - w0) / scale)
    tri_norm_u = safe_norm(tri_cross_u, axis=-1)
    tri_valid = tri_norm_u > deg_tol
    tri_n = tri_cross_u / jnp.where(tri_valid, tri_norm_u, one)

    wp, wap, wbp, iap, ibp = _minkowski_support(core_a, core_b, tri_n)
    wm, wam, wbm, iam, ibm = _minkowski_support(core_a, core_b, -tri_n)
    d_plus = jnp.dot(wp - w0, tri_n)
    d_minus = jnp.dot(w0 - wm, tri_n)
    d_tol = deg_tol * scale

    touching_plus = tri_valid & (d_plus <= d_tol)
    touching_minus = tri_valid & (~touching_plus) & (d_minus <= d_tol)
    touching_zero = (~tet_valid) & (touching_plus | touching_minus)
    touching_normal = jnp.where(touching_plus, tri_n, -tri_n)
    degenerate_init = (~tet_valid) & (~tri_valid)

    bip_vc = jnp.stack((w0, w1, w2, wp, wm))
    bip_va = jnp.stack((wa0, wa1, wa2, wap, wam))
    bip_vb = jnp.stack((wb0, wb1, wb2, wbp, wbm))
    bip_ia = jnp.stack((ia0, ia1, ia2, iap, iam))
    bip_ib = jnp.stack((ib0, ib1, ib2, ibp, ibm))
    return (
        bip_vc,
        bip_va,
        bip_vb,
        bip_ia,
        bip_ib,
        touching_zero,
        touching_normal,
        degenerate_init,
    )


def _orient_tet_simplex(
    gjk: GJKResult,
    scale: Array,
    deg_tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Validate and positively orient a 4-vertex GJK simplex for EPA initialization."""
    dtype = scale.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    sc, sa, sb, sia, sib = (
        gjk.simplex_c,
        gjk.simplex_a,
        gjk.simplex_b,
        gjk.simplex_idx_a,
        gjk.simplex_idx_b,
    )
    sc_u = sc / scale
    e01_u = safe_norm(sc_u[1] - sc_u[0], axis=-1)
    e02_u = safe_norm(sc_u[2] - sc_u[0], axis=-1)
    e03_u = safe_norm(sc_u[3] - sc_u[0], axis=-1)
    det4_u = jnp.dot(jnp.cross(sc_u[1] - sc_u[0], sc_u[2] - sc_u[0]), sc_u[3] - sc_u[0])
    tet_valid = (
        (gjk.simplex_size == jnp.asarray(4, dtype=jnp.int32))
        & (e01_u > deg_tol)
        & (e02_u > deg_tol)
        & (e03_u > deg_tol)
        & (jnp.abs(det4_u) > deg_tol * e01_u * e02_u * e03_u)
    )
    swap23 = det4_u < zero

    def swap_arr(arr: Array) -> Array:
        return jnp.stack(
            (
                arr[0],
                arr[1],
                jnp.where(swap23, arr[3], arr[2]),
                jnp.where(swap23, arr[2], arr[3]),
            )
        )

    return (
        tet_valid,
        swap_arr(sc),
        swap_arr(sa),
        swap_arr(sb),
        swap_arr(sia),
        swap_arr(sib),
    )


def _build_initial_epa_polytope(
    gjk: GJKResult,
    core_a: _CoreState,
    core_b: _CoreState,
    policy: EPAPolicy,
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
    """Expand a 1..4-vertex origin-containing GJK simplex into a closed EPA polytope.

    Returns ``(vc, va, vb, ia, ib, num_verts, faces, f_normals, f_dists, f_active,
    touching_zero, touching_normal, degenerate_init, scale)``.
    """
    dtype = core_a.half_extents.dtype
    v_cap = policy.max_vertices
    f_cap = policy.max_faces
    zero = jnp.asarray(0.0, dtype=dtype)
    deg_tol = jnp.asarray(policy.degenerate_tolerance, dtype=dtype)

    axes6 = jnp.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=dtype,
    )
    c6, a6, b6, ia6, ib6 = jax.vmap(lambda d: _minkowski_support(core_a, core_b, d))(
        axes6
    )
    active_sc = jnp.arange(4, dtype=jnp.int32) < gjk.simplex_size
    sc_max = jnp.max(jnp.where(active_sc, safe_norm(gjk.simplex_c, axis=-1), zero))
    c6_max = jnp.max(safe_norm(c6, axis=-1))
    scale = jnp.maximum(jnp.maximum(sc_max, c6_max), jnp.asarray(1.0e-30, dtype=dtype))

    tet_valid, tet_vc, tet_va, tet_vb, tet_ia, tet_ib = _orient_tet_simplex(
        gjk, scale, deg_tol
    )
    tet_faces = jnp.asarray(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=jnp.int32)

    (
        bip_vc,
        bip_va,
        bip_vb,
        bip_ia,
        bip_ib,
        touching_zero,
        touching_normal,
        degenerate_init,
    ) = _build_epa_bipyramid(
        gjk, core_a, core_b, c6, a6, b6, ia6, ib6, scale, tet_valid, deg_tol
    )
    bip_faces = jnp.asarray(
        ((0, 1, 3), (1, 2, 3), (2, 0, 3), (1, 0, 4), (2, 1, 4), (0, 2, 4)),
        dtype=jnp.int32,
    )

    vc = (
        jnp.zeros((v_cap, 3), dtype=dtype)
        .at[:4]
        .set(jnp.where(tet_valid, tet_vc, bip_vc[:4]))
        .at[4]
        .set(bip_vc[4])
    )
    va = (
        jnp.zeros((v_cap, 3), dtype=dtype)
        .at[:4]
        .set(jnp.where(tet_valid, tet_va, bip_va[:4]))
        .at[4]
        .set(bip_va[4])
    )
    vb = (
        jnp.zeros((v_cap, 3), dtype=dtype)
        .at[:4]
        .set(jnp.where(tet_valid, tet_vb, bip_vb[:4]))
        .at[4]
        .set(bip_vb[4])
    )
    ia = (
        jnp.full((v_cap,), -1, dtype=jnp.int32)
        .at[:4]
        .set(jnp.where(tet_valid, tet_ia, bip_ia[:4]))
        .at[4]
        .set(bip_ia[4])
    )
    ib = (
        jnp.full((v_cap,), -1, dtype=jnp.int32)
        .at[:4]
        .set(jnp.where(tet_valid, tet_ib, bip_ib[:4]))
        .at[4]
        .set(bip_ib[4])
    )
    num_verts = jnp.where(
        tet_valid, jnp.asarray(4, dtype=jnp.int32), jnp.asarray(5, dtype=jnp.int32)
    )

    faces = jnp.zeros((f_cap, 3), dtype=jnp.int32)
    faces = faces.at[:4].set(jnp.where(tet_valid, tet_faces, bip_faces[:4]))
    faces = faces.at[4:6].set(bip_faces[4:6])
    num_init_faces = jnp.where(
        tet_valid, jnp.asarray(4, dtype=jnp.int32), jnp.asarray(6, dtype=jnp.int32)
    )
    init_mask = jnp.arange(f_cap, dtype=jnp.int32) < num_init_faces

    f_normals, f_dists, f_valid = jax.vmap(
        lambda tri: _face_plane(vc, tri[0], tri[1], tri[2], deg_tol)
    )(faces)
    any_init_invalid = jnp.any(init_mask & (~f_valid))
    degenerate_init = degenerate_init | ((~touching_zero) & any_init_invalid)
    f_active = init_mask & f_valid
    f_dists = jnp.where(f_active, f_dists, jnp.asarray(jnp.inf, dtype=dtype))
    return (
        vc,
        va,
        vb,
        ia,
        ib,
        num_verts,
        faces,
        f_normals,
        f_dists,
        f_active,
        touching_zero,
        touching_normal,
        degenerate_init,
        scale,
    )


type _EPACarry = tuple[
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
]


def _epa_horizon_edges(
    faces: Array,
    visible: Array,
    v_cap: int,
    f_cap: int,
    /,
) -> tuple[Array, Array, Array]:
    """Extract compacted horizon edge endpoints ``(h_u, h_v, horizon_count)``."""
    v_cap_i32 = jnp.asarray(v_cap, dtype=jnp.int32)
    f_cap_i32 = jnp.asarray(f_cap, dtype=jnp.int32)
    e_u = faces.reshape((3 * f_cap,))
    e_v = jnp.roll(faces, -1, axis=1).reshape((3 * f_cap,))
    e_vis = jnp.repeat(visible, 3)
    key_fwd = e_u * v_cap_i32 + e_v
    key_rev = e_v * v_cap_i32 + e_u
    has_twin = jnp.any(
        e_vis[None, :] & (key_fwd[:, None] == key_rev[None, :]),
        axis=1,
    )
    is_horizon = e_vis & (~has_twin)
    horizon_count = jnp.sum(is_horizon).astype(jnp.int32)
    h_rank = jnp.cumsum(is_horizon.astype(jnp.int32)) - jnp.asarray(1, dtype=jnp.int32)
    h_dst = jnp.where(is_horizon, h_rank, f_cap_i32)
    h_u = jnp.zeros((f_cap,), dtype=jnp.int32).at[h_dst].set(e_u, mode="drop")
    h_v = jnp.zeros((f_cap,), dtype=jnp.int32).at[h_dst].set(e_v, mode="drop")
    return h_u, h_v, horizon_count


def _epa_step(
    core_a: _CoreState,
    core_b: _CoreState,
    scale: Array,
    tol: Array,
    deg_tol: Array,
    v_cap: int,
    f_cap: int,
    carry: _EPACarry,
    /,
) -> _EPACarry:
    """Execute one masked fixed-capacity EPA face expansion iteration."""
    (
        vc,
        va,
        vb,
        ia,
        ib,
        n_verts,
        faces,
        f_norm,
        f_dist,
        f_act,
        done,
        status,
        iters,
    ) = carry
    dtype = vc.dtype
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    v_cap_i32 = jnp.asarray(v_cap, dtype=jnp.int32)
    f_cap_i32 = jnp.asarray(f_cap, dtype=jnp.int32)
    vert_slots = jnp.arange(v_cap, dtype=jnp.int32)

    eff_dists = jnp.where(f_act, f_dist, inf)
    best_f = jnp.argmin(eff_dists).astype(jnp.int32)
    best_n = f_norm[best_f]
    best_d = f_dist[best_f]

    w, wa, wb, wia, wib = _minkowski_support(core_a, core_b, best_n)
    d_sup = jnp.dot(w, best_n)
    gap = d_sup - best_d
    w_scale = jnp.maximum(scale, safe_norm(w, axis=-1))
    tol_eff = tol * jnp.maximum(scale, jnp.abs(d_sup))

    v_used = vert_slots < n_verts
    v_diff2 = jnp.sum((vc - w[None, :]) ** 2, axis=-1)
    dup_lim = deg_tol * w_scale
    dup_vert = jnp.any(v_used & (v_diff2 <= dup_lim * dup_lim))
    converged = (gap <= tol_eff) | dup_vert | (~jnp.isfinite(best_d))
    vert_overflow = n_verts >= v_cap_i32

    f_v0 = vc[faces[:, 0]]
    signed_side = jnp.sum((w[None, :] - f_v0) * f_norm, axis=-1)
    vis_tol = jnp.minimum(
        deg_tol * jnp.asarray(100.0, dtype=dtype) * w_scale,
        jnp.asarray(0.25, dtype=dtype) * tol_eff,
    )
    visible = f_act & (signed_side > vis_tol)
    visible = visible.at[best_f].set(f_act[best_f])

    h_u, h_v, horizon_count = _epa_horizon_edges(faces, visible, v_cap, f_cap)
    active_after_rm = f_act & (~visible)
    free_slots = ~active_after_rm
    num_free = jnp.sum(free_slots).astype(jnp.int32)
    face_overflow = horizon_count > num_free
    horizon_deg = horizon_count < jnp.asarray(3, dtype=jnp.int32)

    # Tentatively evaluate candidate horizon faces so invalid triangles never activate.
    step_active = ~done
    pre_expand = (
        step_active & (~converged) & (~vert_overflow) & (~face_overflow) & (~horizon_deg)
    )
    v_slot_cand = jnp.where(pre_expand, n_verts, v_cap_i32)
    cand_vc = vc.at[v_slot_cand].set(w, mode="drop")
    free_rank = jnp.cumsum(free_slots.astype(jnp.int32)) - jnp.asarray(1, dtype=jnp.int32)
    write_face = free_slots & (free_rank < horizon_count)
    safe_rank = jnp.clip(
        free_rank,
        jnp.asarray(0, dtype=jnp.int32),
        f_cap_i32 - jnp.asarray(1, dtype=jnp.int32),
    )
    cand_faces = jnp.stack(
        (h_u[safe_rank], h_v[safe_rank], jnp.broadcast_to(n_verts, (f_cap,))),
        axis=-1,
    )
    cand_norm, cand_dist, cand_valid = jax.vmap(
        lambda tri: _face_plane(cand_vc, tri[0], tri[1], tri[2], deg_tol)
    )(cand_faces)
    any_cand_invalid = jnp.any(write_face & (~cand_valid))

    conv_now = step_active & converged
    cap_now = step_active & (~converged) & (vert_overflow | face_overflow)
    deg_now = (
        step_active
        & (~converged)
        & (~(vert_overflow | face_overflow))
        & (horizon_deg | any_cand_invalid)
    )
    expand_now = pre_expand & (~any_cand_invalid)

    v_slot = jnp.where(expand_now, n_verts, v_cap_i32)
    next_vc = vc.at[v_slot].set(w, mode="drop")
    next_va = va.at[v_slot].set(wa, mode="drop")
    next_vb = vb.at[v_slot].set(wb, mode="drop")
    next_ia = ia.at[v_slot].set(wia, mode="drop")
    next_ib = ib.at[v_slot].set(wib, mode="drop")
    next_n_verts = n_verts + expand_now.astype(jnp.int32)

    valid_write = write_face & cand_valid
    upd_faces = jnp.where(valid_write[:, None], cand_faces, faces)
    upd_norm = jnp.where(valid_write[:, None], cand_norm, f_norm)
    upd_act = active_after_rm | valid_write
    upd_dist = jnp.where(
        valid_write,
        cand_dist,
        jnp.where(active_after_rm, f_dist, inf),
    )

    return (
        next_vc,
        next_va,
        next_vb,
        next_ia,
        next_ib,
        next_n_verts,
        jnp.where(expand_now, upd_faces, faces),
        jnp.where(expand_now, upd_norm, f_norm),
        jnp.where(expand_now, upd_dist, f_dist),
        jnp.where(expand_now, upd_act, f_act),
        done | conv_now | cap_now | deg_now,
        jnp.where(
            conv_now,
            jnp.asarray(int(EPAStatus.CONVERGED), dtype=jnp.int32),
            jnp.where(
                cap_now,
                jnp.asarray(int(EPAStatus.CAPACITY_EXCEEDED), dtype=jnp.int32),
                jnp.where(
                    deg_now,
                    jnp.asarray(int(EPAStatus.DEGENERATE), dtype=jnp.int32),
                    status,
                ),
            ),
        ),
        iters + step_active.astype(jnp.int32),
    )


def _finalize_epa_result(
    final_carry: _EPACarry,
    gjk: GJKResult,
    is_penetrating: Array,
    finite: Array,
    touching_zero: Array,
    touching_normal: Array,
    deg_tol: Array,
    policy: EPAPolicy,
    /,
) -> EPAResult:
    """Recover winning EPA witness points, admissibility, and ``EPAResult``."""
    vc, va, vb, ia, ib, n_verts, faces, f_norm, f_dist, f_act, _, status, iters = (
        final_carry
    )
    dtype = vc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)

    best_f = jnp.argmin(jnp.where(f_act, f_dist, inf)).astype(jnp.int32)
    best_tri = faces[best_f]
    best_n = f_norm[best_f]
    best_d = jnp.maximum(f_dist[best_f], zero)

    _, bary3, _, _, _ = _closest_on_triangle(
        vc[best_tri[0]], vc[best_tri[1]], vc[best_tri[2]], deg_tol
    )
    wit_a_poly = (
        bary3[0] * va[best_tri[0]]
        + bary3[1] * va[best_tri[1]]
        + bary3[2] * va[best_tri[2]]
    )
    wit_b_poly = (
        bary3[0] * vb[best_tri[0]]
        + bary3[1] * vb[best_tri[1]]
        + bary3[2] * vb[best_tri[2]]
    )
    f_ia_poly = jnp.stack((ia[best_tri[0]], ia[best_tri[1]], ia[best_tri[2]]))
    f_ib_poly = jnp.stack((ib[best_tri[0]], ib[best_tri[1]], ib[best_tri[2]]))

    depth = jnp.where(touching_zero, zero, jnp.where(is_penetrating, best_d, zero))
    normal = jnp.where(
        touching_zero,
        touching_normal,
        jnp.where(is_penetrating, best_n, jnp.zeros((3,), dtype=dtype)),
    )
    witness_a = jnp.where(touching_zero, gjk.witness_a, wit_a_poly)
    witness_b = jnp.where(touching_zero, gjk.witness_b, wit_b_poly)
    face_weights = jnp.where(touching_zero, gjk.simplex_weights[:3], bary3)
    face_idx_a = jnp.where(touching_zero, gjk.simplex_idx_a[:3], f_ia_poly)
    face_idx_b = jnp.where(touching_zero, gjk.simplex_idx_b[:3], f_ib_poly)

    is_conv = status == jnp.asarray(int(EPAStatus.CONVERGED), dtype=jnp.int32)
    is_not_pen = status == jnp.asarray(int(EPAStatus.NOT_PENETRATING), dtype=jnp.int32)
    is_limit = status == jnp.asarray(int(EPAStatus.ITERATION_LIMIT), dtype=jnp.int32)
    is_cap = status == jnp.asarray(int(EPAStatus.CAPACITY_EXCEEDED), dtype=jnp.int32)
    is_deg = status == jnp.asarray(int(EPAStatus.DEGENERATE), dtype=jnp.int32)

    ok = is_conv & finite & jnp.isfinite(depth) & jnp.all(jnp.isfinite(normal))
    reasons = jnp.asarray(0, dtype=jnp.uint32)
    reasons = jnp.where(
        finite & jnp.isfinite(depth) & jnp.all(jnp.isfinite(normal)),
        reasons,
        reasons | jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
    )
    reasons = jnp.where(
        is_cap,
        reasons
        | jnp.asarray(int(AdmissibilityReason.CAPACITY_INSUFFICIENT), dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_limit,
        reasons | jnp.asarray(_REASON_ITERATION_LIMIT, dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_deg,
        reasons | jnp.asarray(_REASON_DEGENERATE, dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_not_pen,
        reasons | jnp.asarray(_REASON_NOT_PENETRATING, dtype=jnp.uint32),
        reasons,
    )
    adm_margin = jnp.where(ok, zero, jnp.asarray(-1.0, dtype=dtype))
    admissibility = AdmissibilityHeader(
        adm_margin,
        reasons,
        "geometry.epa_penetration",
        policy.policy_id,
    )
    return EPAResult(
        penetration_depth=depth,
        normal=normal,
        witness_a=witness_a,
        witness_b=witness_b,
        face_weights=face_weights,
        face_idx_a=face_idx_a,
        face_idx_b=face_idx_b,
        iterations=iters,
        num_vertices=n_verts,
        num_faces=jnp.sum(f_act).astype(jnp.int32),
        status=status,
        admissibility=admissibility,
        regularity_margin=zero,
    )


def _epa_penetration_raw(
    gjk: GJKResult,
    core_a: _CoreState,
    core_b: _CoreState,
    policy: EPAPolicy,
    /,
) -> EPAResult:
    """Pure-JAX fixed-capacity EPA penetration kernel."""
    dtype = core_a.half_extents.dtype
    tol = jnp.asarray(policy.tolerance, dtype=dtype)
    deg_tol = jnp.asarray(policy.degenerate_tolerance, dtype=dtype)
    is_penetrating = gjk.status == jnp.asarray(
        int(GJKStatus.INTERSECTING), dtype=jnp.int32
    )
    finite = _inputs_finite(core_a, core_b)

    (
        vc0,
        va0,
        vb0,
        ia0,
        ib0,
        n_verts0,
        faces0,
        f_norm0,
        f_dist0,
        f_act0,
        touching_zero,
        touching_normal,
        deg_init,
        scale,
    ) = _build_initial_epa_polytope(gjk, core_a, core_b, policy)

    done0 = (~finite) | (~is_penetrating) | touching_zero | deg_init
    status0 = jnp.where(
        ~finite,
        jnp.asarray(int(EPAStatus.DEGENERATE), dtype=jnp.int32),
        jnp.where(
            ~is_penetrating,
            jnp.asarray(int(EPAStatus.NOT_PENETRATING), dtype=jnp.int32),
            jnp.where(
                touching_zero,
                jnp.asarray(int(EPAStatus.CONVERGED), dtype=jnp.int32),
                jnp.where(
                    deg_init,
                    jnp.asarray(int(EPAStatus.DEGENERATE), dtype=jnp.int32),
                    jnp.asarray(int(EPAStatus.ITERATION_LIMIT), dtype=jnp.int32),
                ),
            ),
        ),
    )
    init_carry: _EPACarry = (
        vc0,
        va0,
        vb0,
        ia0,
        ib0,
        n_verts0,
        faces0,
        f_norm0,
        f_dist0,
        f_act0,
        done0,
        status0,
        jnp.asarray(0, dtype=jnp.int32),
    )
    final_carry = jax.lax.fori_loop(
        0,
        policy.max_iterations,
        lambda _, carry: _epa_step(
            core_a,
            core_b,
            scale,
            tol,
            deg_tol,
            policy.max_vertices,
            policy.max_faces,
            carry,
        ),
        init_carry,
    )
    return _finalize_epa_result(
        final_carry,
        gjk,
        is_penetrating,
        finite,
        touching_zero,
        touching_normal,
        deg_tol,
        policy,
    )


@checked
def epa_penetration(
    gjk_result: GJKResult,
    core_a: ConvexCoreParameters,
    position_a: ConvertibleToArray,
    rotation_a: ConvertibleToArray,
    core_b: ConvexCoreParameters,
    position_b: ConvertibleToArray,
    rotation_b: ConvertibleToArray,
    /,
    *,
    policy: EPAPolicy = EPAPolicy(),
) -> EPAResult:
    """Compute exact core penetration depth and normal via fixed-capacity EPA."""
    dtype = jnp.result_type(core_a.half_extents.dtype, core_b.half_extents.dtype)
    pos_a = jnp.asarray(position_a, dtype=dtype)
    rot_a = jnp.asarray(rotation_a, dtype=dtype)
    pos_b = jnp.asarray(position_b, dtype=dtype)
    rot_b = jnp.asarray(rotation_b, dtype=dtype)
    if pos_a.shape != (3,) or pos_b.shape != (3,):
        raise ValueError("Positions must have shape (3,).")
    if rot_a.shape != (3, 3) or rot_b.shape != (3, 3):
        raise ValueError("Rotations must have shape (3, 3).")
    verts_a = None if core_a.vertices is None else core_a.vertices.astype(dtype)
    verts_b = None if core_b.vertices is None else core_b.vertices.astype(dtype)
    state_a = _CoreState(
        core_a.kind,
        core_a.half_extents.astype(dtype),
        verts_a,
        core_a.gauss_map,
        pos_a,
        rot_a,
    )
    state_b = _CoreState(
        core_b.kind,
        core_b.half_extents.astype(dtype),
        verts_b,
        core_b.gauss_map,
        pos_b,
        rot_b,
    )
    return _epa_penetration_raw(gjk_result, state_a, state_b, policy)


# ---------------------------------------------------------------------------
# Differentiable convex_core_proximity with Danskin C^1 custom JVP
# ---------------------------------------------------------------------------


def _inv2x2(mat: Array, /) -> tuple[Array, Array]:
    """Return ``(inv_mat, invertible)`` for a 2x2 matrix without forming singular divisions."""
    dtype = mat.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
    scale = jnp.maximum(jnp.sum(mat * mat), jnp.asarray(1.0e-30, dtype=dtype))
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    ok = jnp.abs(det) > jnp.asarray(16.0, dtype=dtype) * eps * scale
    safe_det = jnp.where(ok, det, one)
    inv = (
        jnp.stack(
            (
                jnp.stack((mat[1, 1], -mat[0, 1])),
                jnp.stack((-mat[1, 0], mat[0, 0])),
            )
        )
        / safe_det
    )
    return inv, ok


def _polytope_local_surface_geometry(
    verts: Array,
    verts_dot: Array,
    u_loc: Array,
    n_loc: Array,
    w4: Array,
    vert_indices4: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute local ``(H_loc, flat_dirs, k_int, k_supp, du_param, flat_tilt)`` for a polytope."""
    dtype = u_loc.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    h_zero = jnp.zeros((3, 3), dtype=dtype)
    n_v = verts.shape[0]
    if n_v == 0:
        return (
            h_zero,
            jnp.zeros((3, 2), dtype=dtype),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.zeros((3,), dtype=dtype),
            jnp.zeros((2,), dtype=dtype),
        )

    dots = verts @ n_loc
    max_dot = jnp.max(dots)
    v_scale = jnp.maximum(
        jnp.max(safe_norm(verts, axis=-1)), jnp.asarray(1.0e-12, dtype=dtype)
    )
    act_tol = jnp.asarray(1.0e-5, dtype=dtype) * v_scale
    active_v = dots >= max_dot - act_tol

    u1, u2 = _orthonormal_perp(n_loc)
    t_loc = jnp.stack((u1, u2), axis=-1)
    rel_2d = (verts - u_loc[None, :]) @ t_loc
    rel_norms = safe_norm(rel_2d, axis=-1)
    min_v_idx = jnp.argmin(jnp.where(active_v, rel_norms, inf))
    is_vertex = rel_norms[min_v_idx] <= act_tol

    # Supporting-face affine dimension from centered covariance of active vertices.
    act_f = active_v.astype(dtype)
    act_cnt = jnp.maximum(jnp.sum(act_f), one)
    mean_2d = jnp.sum(rel_2d * act_f[:, None], axis=0) / act_cnt
    cen_2d = (rel_2d - mean_2d[None, :]) * act_f[:, None]
    cov_s = cen_2d.T @ cen_2d
    tr_s = cov_s[0, 0] + cov_s[1, 1]
    det_s = cov_s[0, 0] * cov_s[1, 1] - cov_s[0, 1] * cov_s[1, 0]
    tol2 = act_tol * act_tol
    k_supp = jnp.where(
        (tr_s > tol2) & (det_s > tol2 * tr_s),
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(
            tr_s > tol2, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        ),
    )

    ray_ok = active_v & (rel_norms > act_tol)
    r_all = rel_2d / jnp.where(ray_ok, rel_norms, one)[:, None]
    r_perp = jnp.stack((-r_all[:, 1], r_all[:, 0]), axis=-1)
    projs = r_perp @ rel_2d.T
    act_row = active_v[None, :]
    all_left = jnp.all((~act_row) | (projs >= -act_tol), axis=1)
    all_right = jnp.all((~act_row) | (projs <= act_tol), axis=1)
    is_bnd_ray = ray_ok & (all_left | all_right)
    on_edge = (~is_vertex) & jnp.any(is_bnd_ray)
    on_face = (~is_vertex) & (~on_edge)

    edge_idx = jnp.argmax(is_bnd_ray.astype(jnp.int32))
    edge_2d = r_all[edge_idx]
    edge_perp = jnp.stack((-edge_2d[1], edge_2d[0]))
    edge_3d = t_loc @ edge_2d

    valid_i = (vert_indices4 >= jnp.asarray(0, dtype=jnp.int32)) & (
        vert_indices4 < jnp.asarray(n_v, dtype=jnp.int32)
    )
    safe_idx = jnp.clip(
        vert_indices4,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(n_v - 1, dtype=jnp.int32),
    )
    bary_dot = jnp.sum(
        w4[:, None] * jnp.where(valid_i[:, None], verts_dot[safe_idx], zero), axis=0
    )
    du_param = jnp.where(is_vertex, verts_dot[min_v_idx], bary_dot)

    on_line = active_v & (jnp.abs(rel_2d @ edge_perp) <= act_tol)
    along = rel_2d @ edge_2d
    k_plus = jnp.argmax(jnp.where(on_line, along, -inf))
    k_minus = jnp.argmin(jnp.where(on_line, along, inf))
    edge_span = safe_norm(verts[k_plus] - verts[k_minus], axis=-1)
    edge_tilt = jnp.dot(verts_dot[k_plus] - verts_dot[k_minus], n_loc) / jnp.where(
        edge_span > act_tol, edge_span, one
    )

    m_cov = (rel_2d * act_f[:, None]).T @ rel_2d
    m_inv, m_ok = _inv2x2(m_cov)
    normal_vel_diff = (verts_dot - du_param[None, :]) @ n_loc
    rhs_face = (rel_2d * act_f[:, None]).T @ normal_vel_diff
    face_tilt = jnp.where(m_ok, m_inv @ rhs_face, jnp.zeros((2,), dtype=dtype))

    flat_dirs_loc = jnp.where(
        on_face,
        t_loc,
        jnp.where(
            on_edge,
            jnp.stack((edge_3d, jnp.zeros((3,), dtype=dtype)), axis=-1),
            jnp.zeros((3, 2), dtype=dtype),
        ),
    )
    k_int = jnp.where(
        on_face,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(
            on_edge, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)
        ),
    )
    flat_tilt = jnp.where(
        on_face,
        face_tilt,
        jnp.where(
            on_edge,
            jnp.stack((edge_tilt, zero)),
            jnp.zeros((2,), dtype=dtype),
        ),
    )
    return h_zero, flat_dirs_loc, k_int, k_supp, du_param, flat_tilt


def _cylinder_local_surface_geometry(
    half_extents: Array,
    half_extents_dot: Array,
    u_loc: Array,
    n_loc: Array,
    feat_tol: Array,
    n_tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute local ``(H_loc, flat_dirs, k_int, k_supp, du_param, flat_tilt)`` for a cylinder."""
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero3 = jnp.zeros((3,), dtype=dtype)
    h_zero = jnp.zeros((3, 3), dtype=dtype)
    flat_zero = jnp.zeros((3, 2), dtype=dtype)
    ex = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    ey = jnp.asarray((0.0, 1.0, 0.0), dtype=dtype)
    ez = jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)
    i0 = jnp.asarray(0, dtype=jnp.int32)

    r = half_extents[0]
    hz = half_extents[2]
    rho_u = safe_norm(u_loc[:2], axis=-1)
    rho_n = safe_norm(n_loc[:2], axis=-1)
    supp_cap = (r > feat_tol) & (rho_n <= n_tol)
    supp_wall = (~supp_cap) & (hz > feat_tol) & (jnp.abs(n_loc[2]) <= n_tol)
    on_cap = supp_cap & (rho_u < r - feat_tol)
    on_wall = supp_wall & (jnp.abs(u_loc[2]) < hz - feat_tol)
    has_curv = (~on_cap) & (r > feat_tol) & (rho_n > n_tol)
    safe_rn = jnp.where(has_curv, rho_n, one)
    r_xy = n_loc[:2] / safe_rn
    t_phi = jnp.stack((-r_xy[1], r_xy[0], zero))
    h_mat = jnp.where(has_curv, (r / safe_rn) * (t_phi[:, None] * t_phi[None, :]), h_zero)
    flat_dirs = jnp.where(
        on_cap,
        jnp.stack((ex, ey), axis=-1),
        jnp.where(on_wall, jnp.stack((ez, zero3), axis=-1), flat_zero),
    )
    k_int = jnp.where(
        on_cap,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(on_wall, jnp.asarray(1, dtype=jnp.int32), i0),
    )
    k_supp = jnp.where(
        supp_cap,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(supp_wall, jnp.asarray(1, dtype=jnp.int32), i0),
    )
    du_xy = jnp.where(has_curv, half_extents_dot[0] * r_xy, jnp.zeros((2,), dtype=dtype))
    sign_z = jnp.where(u_loc[2] >= zero, one, -one)
    du_z = jnp.where(on_wall | (hz <= feat_tol), zero, sign_z * half_extents_dot[2])
    return (
        h_mat,
        flat_dirs,
        k_int,
        k_supp,
        jnp.stack((du_xy[0], du_xy[1], du_z)),
        jnp.zeros((2,), dtype=dtype),
    )


def _cone_local_surface_geometry(
    half_extents: Array,
    half_extents_dot: Array,
    u_loc: Array,
    n_loc: Array,
    feat_tol: Array,
    n_tol: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute local ``(H_loc, flat_dirs, k_int, k_supp, du_param, flat_tilt)`` for a cone."""
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    zero3 = jnp.zeros((3,), dtype=dtype)
    h_zero = jnp.zeros((3, 3), dtype=dtype)
    flat_zero = jnp.zeros((3, 2), dtype=dtype)
    tilt_zero = jnp.zeros((2,), dtype=dtype)
    ex = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    ey = jnp.asarray((0.0, 1.0, 0.0), dtype=dtype)
    i0 = jnp.asarray(0, dtype=jnp.int32)

    r = half_extents[0]
    hz = half_extents[2]
    height = two * hz
    slant = safe_norm(jnp.stack((r, height)), axis=-1)
    valid_slant = slant > feat_tol
    safe_slant = jnp.where(valid_slant, slant, one)
    sin_a = jnp.where(valid_slant, r / safe_slant, zero)
    rho_u = safe_norm(u_loc[:2], axis=-1)
    rho_n = safe_norm(n_loc[:2], axis=-1)

    supp_base = (r > feat_tol) & (n_loc[2] < -one + n_tol)
    supp_slant = (~supp_base) & valid_slant & (jnp.abs(n_loc[2] - sin_a) <= n_tol)
    on_base = supp_base & (rho_u < r - feat_tol) & (u_loc[2] < -hz + feat_tol)
    on_apex = (~on_base) & (u_loc[2] > hz - feat_tol) & (n_loc[2] > sin_a + n_tol)
    on_slant = supp_slant & (u_loc[2] > -hz + feat_tol) & (u_loc[2] < hz - feat_tol)
    has_curv = (~on_base) & (~on_apex) & (rho_n > n_tol) & (rho_u > feat_tol)
    safe_rn = jnp.where(has_curv, rho_n, one)
    r_xy = n_loc[:2] / safe_rn
    t_phi = jnp.stack((-r_xy[1], r_xy[0], zero))
    curv_r = jnp.where(on_slant, rho_u, r)
    h_mat = jnp.where(
        has_curv, (curv_r / safe_rn) * (t_phi[:, None] * t_phi[None, :]), h_zero
    )
    e_slant = jnp.stack((-r * r_xy[0], -r * r_xy[1], height)) / safe_slant
    flat_dirs = jnp.where(
        on_base,
        jnp.stack((ex, ey), axis=-1),
        jnp.where(on_slant, jnp.stack((e_slant, zero3), axis=-1), flat_zero),
    )
    k_int = jnp.where(
        on_base,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(on_slant, jnp.asarray(1, dtype=jnp.int32), i0),
    )
    k_supp = jnp.where(
        supp_base,
        jnp.asarray(2, dtype=jnp.int32),
        jnp.where(supp_slant, jnp.asarray(1, dtype=jnp.int32), i0),
    )
    slant_tilt = (
        -half_extents_dot[0] * rho_n + two * half_extents_dot[2] * n_loc[2]
    ) / safe_slant
    flat_tilt = jnp.where(on_slant, jnp.stack((slant_tilt, zero)), tilt_zero)

    safe_r = jnp.where(r > feat_tol, r, one)
    safe_hz = jnp.where(hz > feat_tol, hz, one)
    du_apex = jnp.stack((zero, zero, half_extents_dot[2]))
    du_base = jnp.stack((zero, zero, -half_extents_dot[2]))
    du_rim = jnp.stack(
        (
            half_extents_dot[0] * r_xy[0],
            half_extents_dot[0] * r_xy[1],
            -half_extents_dot[2],
        )
    )
    du_slant = jnp.stack(
        (
            (u_loc[0] / safe_r) * half_extents_dot[0],
            (u_loc[1] / safe_r) * half_extents_dot[0],
            (u_loc[2] / safe_hz) * half_extents_dot[2],
        )
    )
    du = jnp.where(
        on_apex,
        du_apex,
        jnp.where(on_base, du_base, jnp.where(on_slant, du_slant, du_rim)),
    )
    return h_mat, flat_dirs, k_int, k_supp, du, flat_tilt


def _core_local_surface_geometry(
    kind: ConvexCoreKind,
    half_extents: Array,
    half_extents_dot: Array,
    verts: Array,
    verts_dot: Array,
    u_loc: Array,
    n_loc: Array,
    w4: Array,
    vert_indices4: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Return local ``(H_loc, flat_dirs, k_int, k_supp, du_param, flat_tilt)`` for one core."""
    dtype = half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    zero3 = jnp.zeros((3,), dtype=dtype)
    h_zero = jnp.zeros((3, 3), dtype=dtype)
    flat_zero = jnp.zeros((3, 2), dtype=dtype)
    tilt_zero = jnp.zeros((2,), dtype=dtype)
    he_scale = jnp.maximum(jnp.max(half_extents), jnp.asarray(1.0e-12, dtype=dtype))
    feat_tol = jnp.asarray(1.0e-5, dtype=dtype) * he_scale
    n_tol = jnp.asarray(1.0e-4, dtype=dtype)
    ex = jnp.asarray((1.0, 0.0, 0.0), dtype=dtype)
    ey = jnp.asarray((0.0, 1.0, 0.0), dtype=dtype)
    ez = jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)
    i0 = jnp.asarray(0, dtype=jnp.int32)

    match kind:
        case "point":
            return h_zero, flat_zero, i0, i0, zero3, tilt_zero
        case "segment":
            hz = half_extents[2]
            supp_z = (hz > feat_tol) & (jnp.abs(n_loc[2]) <= n_tol)
            interior_z = supp_z & (jnp.abs(u_loc[2]) < hz - feat_tol)
            flat_dirs = jnp.where(interior_z, jnp.stack((ez, zero3), axis=-1), flat_zero)
            sign_z = jnp.where(u_loc[2] >= zero, one, -one)
            du_z = jnp.where(
                interior_z | (hz <= feat_tol), zero, sign_z * half_extents_dot[2]
            )
            return (
                h_zero,
                flat_dirs,
                interior_z.astype(jnp.int32),
                supp_z.astype(jnp.int32),
                jnp.stack((zero, zero, du_z)),
                tilt_zero,
            )
        case "box":
            supp_axes = (half_extents > feat_tol) & (jnp.abs(n_loc) <= n_tol)
            interior = supp_axes & (jnp.abs(u_loc) < half_extents - feat_tol)
            ix, iy, iz = interior[0], interior[1], interior[2]
            f0 = jnp.where(ix, ex, jnp.where(iy, ey, jnp.where(iz, ez, zero3)))
            f1 = jnp.where(ix & iy, ey, jnp.where((ix | iy) & iz, ez, zero3))
            flat_dirs = jnp.stack((f0, f1), axis=-1)
            k_int = jnp.minimum(
                jnp.sum(interior.astype(jnp.int32), dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            )
            k_supp = jnp.minimum(
                jnp.sum(supp_axes.astype(jnp.int32), dtype=jnp.int32),
                jnp.asarray(2, dtype=jnp.int32),
            )
            signs = jnp.where(u_loc >= zero, one, -one)
            du = jnp.where(
                interior | (half_extents <= feat_tol), zero, signs * half_extents_dot
            )
            return h_zero, flat_dirs, k_int, k_supp, du, tilt_zero
        case "ellipsoid":
            scaled = half_extents * n_loc
            q = safe_norm(scaled, axis=-1)
            pos_q = q > jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
            safe_q = jnp.where(pos_q, q, one)
            u_supp = (half_extents * scaled) / safe_q
            h_mat = jnp.where(
                pos_q,
                (
                    jnp.diag(half_extents * half_extents)
                    - u_supp[:, None] * u_supp[None, :]
                )
                / safe_q,
                h_zero,
            )
            safe_h = jnp.where(half_extents > zero, half_extents, one)
            dq = jnp.sum((u_supp * n_loc / safe_h) * half_extents_dot)
            du = jnp.where(
                pos_q,
                (two * u_supp / safe_h) * half_extents_dot - (u_supp / safe_q) * dq,
                zero3,
            )
            return h_mat, flat_zero, i0, i0, du, tilt_zero
        case "cylinder":
            return _cylinder_local_surface_geometry(
                half_extents, half_extents_dot, u_loc, n_loc, feat_tol, n_tol
            )
        case "cone":
            return _cone_local_surface_geometry(
                half_extents, half_extents_dot, u_loc, n_loc, feat_tol, n_tol
            )
        case "polytope":
            return _polytope_local_surface_geometry(
                verts, verts_dot, u_loc, n_loc, w4, vert_indices4
            )
        case _ as unreachable:
            assert_never(unreachable)


def _solve_contact_kkt_tangent(
    core_distance: Array,
    s_a: Array,
    f_a: Array,
    k_a: Array,
    r_a: Array,
    c_a: Array,
    s_b: Array,
    f_b: Array,
    k_b: Array,
    r_b: Array,
    c_b: Array,
    rhs: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve the 2D tangential contact KKT system for ``(eta, delta_a, delta_b, regular)``."""
    dtype = core_distance.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero2 = jnp.zeros((2,), dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)

    k_mat = core_distance * jnp.eye(2, dtype=dtype) + s_a + s_b
    k_inv, k_ok = _inv2x2(k_mat)

    eta_00 = k_inv @ rhs
    eta_20 = f_a @ c_a
    aa_20 = f_a.T @ (rhs - k_mat @ eta_20)
    eta_02 = f_b @ c_b
    ab_02 = -(f_b.T @ (rhs - k_mat @ eta_02))

    fa = f_a[:, 0]
    fa_perp = jnp.stack((-fa[1], fa[0]))
    den_10 = jnp.dot(fa_perp, k_mat @ fa_perp)
    ok_10 = den_10 > tiny
    c_perp_10 = jnp.dot(fa_perp, rhs - c_a[0] * (k_mat @ fa)) / jnp.where(
        ok_10, den_10, one
    )
    eta_10 = c_a[0] * fa + c_perp_10 * fa_perp
    aa_10 = jnp.stack((jnp.dot(fa, rhs - k_mat @ eta_10), zero))

    fb = f_b[:, 0]
    fb_perp = jnp.stack((-fb[1], fb[0]))
    den_01 = jnp.dot(fb_perp, k_mat @ fb_perp)
    ok_01 = den_01 > tiny
    c_perp_01 = jnp.dot(fb_perp, rhs - c_b[0] * (k_mat @ fb)) / jnp.where(
        ok_01, den_01, one
    )
    eta_01 = c_b[0] * fb + c_perp_01 * fb_perp
    ab_01 = jnp.stack((-jnp.dot(fb, rhs - k_mat @ eta_01), zero))

    det_f = fa[0] * fb[1] - fa[1] * fb[0]
    ok_11 = jnp.abs(det_f) > jnp.asarray(1.0e-5, dtype=dtype)
    safe_det_f = jnp.where(ok_11, det_f, one)
    eta_11 = (
        jnp.stack((c_a[0] * fb[1] - c_b[0] * fa[1], fa[0] * c_b[0] - fb[0] * c_a[0]))
        / safe_det_f
    )
    res_11 = rhs - k_mat @ eta_11
    aa_11 = jnp.stack(((res_11[0] * fb[1] - res_11[1] * fb[0]) / safe_det_f, zero))
    ab_11 = jnp.stack((-(fa[0] * res_11[1] - fa[1] * res_11[0]) / safe_det_f, zero))

    code = jnp.clip(
        jnp.asarray(3, dtype=jnp.int32) * k_a + k_b,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(8, dtype=jnp.int32),
    )
    true_b = jnp.asarray(True, dtype=jnp.bool_)
    false_b = jnp.asarray(False, dtype=jnp.bool_)
    reg_table = jnp.stack(
        (k_ok, ok_01, true_b, ok_10, ok_11, false_b, true_b, false_b, false_b)
    )
    eta_table = jnp.stack(
        (eta_00, eta_01, eta_02, eta_10, eta_11, zero2, eta_20, zero2, zero2)
    )
    aa_table = jnp.stack((zero2, zero2, zero2, aa_10, aa_11, zero2, aa_20, zero2, zero2))
    ab_table = jnp.stack((zero2, ab_01, ab_02, zero2, ab_11, zero2, zero2, zero2, zero2))

    regular = reg_table[code]
    eta = jnp.where(regular, eta_table[code], zero2)
    delta_a = jnp.where(regular, s_a @ (eta + r_a) + f_a @ aa_table[code], zero2)
    delta_b = jnp.where(regular, -(s_b @ (eta + r_b)) + f_b @ ab_table[code], zero2)
    return eta, delta_a, delta_b, regular


def _eval_pair_tangent_geometry(
    core_a: _CoreState,
    core_b: _CoreState,
    core_witness_a: Array,
    core_witness_b: Array,
    normal: Array,
    w4: Array,
    ia4: Array,
    ib4: Array,
    /,
    *,
    param_dots: tuple[Array, Array, Array, Array] | None = None,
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
    Array,
]:
    """Compute world-tangent KKT operators and local witness geometry for both cores."""
    dtype = core_a.half_extents.dtype
    va = jnp.zeros((0, 3), dtype=dtype) if core_a.vertices is None else core_a.vertices
    vb = jnp.zeros((0, 3), dtype=dtype) if core_b.vertices is None else core_b.vertices
    u_a_loc = core_a.rotation.T @ (core_witness_a - core_a.position)
    u_b_loc = core_b.rotation.T @ (core_witness_b - core_b.position)
    n_a_loc = core_a.rotation.T @ normal
    n_b_loc = -(core_b.rotation.T @ normal)
    t1, t2 = _orthonormal_perp(normal)
    t_basis = jnp.stack((t1, t2), axis=-1)
    if param_dots is None:
        ha_d = jnp.zeros_like(core_a.half_extents)
        va_d = jnp.zeros_like(va)
        hb_d = jnp.zeros_like(core_b.half_extents)
        vb_d = jnp.zeros_like(vb)
    else:
        ha_d, va_d, hb_d, vb_d = param_dots
    h_a_loc, fd_a_loc, k_a, k_supp_a, du_a_param, tilt_a = _core_local_surface_geometry(
        core_a.kind, core_a.half_extents, ha_d, va, va_d, u_a_loc, n_a_loc, w4, ia4
    )
    h_b_loc, fd_b_loc, k_b, k_supp_b, du_b_param, tilt_b = _core_local_surface_geometry(
        core_b.kind, core_b.half_extents, hb_d, vb, vb_d, u_b_loc, n_b_loc, w4, ib4
    )
    s_a = t_basis.T @ (core_a.rotation @ h_a_loc @ core_a.rotation.T) @ t_basis
    s_b = t_basis.T @ (core_b.rotation @ h_b_loc @ core_b.rotation.T) @ t_basis
    f_a = t_basis.T @ (core_a.rotation @ fd_a_loc)
    f_b = t_basis.T @ (core_b.rotation @ fd_b_loc)
    return (
        u_a_loc,
        u_b_loc,
        t_basis,
        s_a,
        f_a,
        k_a,
        k_supp_a,
        du_a_param,
        tilt_a,
        s_b,
        f_b,
        k_b,
        k_supp_b,
        du_b_param,
        tilt_b,
    )


def _proximity_primal_arrays(
    spec: _ProximitySpec,
    he_a: Array,
    margin_a: Array,
    verts_a: Array,
    pos_a: Array,
    rot_a: Array,
    he_b: Array,
    margin_b: Array,
    verts_b: Array,
    pos_b: Array,
    rot_b: Array,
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
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    """Core primal evaluation returning float leaves, discrete status, and regularity."""
    dtype = he_a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    va_opt = verts_a if spec.kind_a == "polytope" else None
    vb_opt = verts_b if spec.kind_b == "polytope" else None
    state_a = _CoreState(spec.kind_a, he_a, va_opt, spec.gauss_a, pos_a, rot_a)
    state_b = _CoreState(spec.kind_b, he_b, vb_opt, spec.gauss_b, pos_b, rot_b)

    gjk = _gjk_distance_raw(state_a, state_b, spec.gjk_policy)
    need_epa = gjk.status == jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32)
    epa = _epa_penetration_raw(gjk, state_a, state_b, spec.epa_policy)

    total_margin = margin_a + margin_b
    core_sep = ~need_epa
    signed_distance = switch_where(
        PROXIMITY_CORE_REGIME_SWITCH.owner,
        core_sep,
        gjk.core_distance - total_margin,
        -(epa.penetration_depth + total_margin),
        indicator=gjk.core_distance,
    )
    core_distance = jnp.where(core_sep, gjk.core_distance, zero)
    normal = jnp.where(core_sep, gjk.normal, epa.normal)
    core_witness_a = jnp.where(core_sep, gjk.witness_a, epa.witness_a)
    core_witness_b = jnp.where(core_sep, gjk.witness_b, epa.witness_b)
    witness_a = core_witness_a + margin_a * normal
    witness_b = core_witness_b - margin_b * normal
    reg_margin = jnp.where(
        gjk.status == jnp.asarray(int(GJKStatus.SEPARATED), dtype=jnp.int32),
        gjk.core_distance,
        zero,
    )

    adm_margin = jnp.where(core_sep, gjk.admissibility.margin, epa.admissibility.margin)
    adm_reasons = jnp.where(
        core_sep, gjk.admissibility.reason_bits, epa.admissibility.reason_bits
    )

    epa_w4 = jnp.concatenate((epa.face_weights, jnp.zeros((1,), dtype=dtype)))
    epa_ia4 = jnp.concatenate((epa.face_idx_a, jnp.asarray((-1,), dtype=jnp.int32)))
    epa_ib4 = jnp.concatenate((epa.face_idx_b, jnp.asarray((-1,), dtype=jnp.int32)))
    w4 = jnp.where(core_sep, gjk.simplex_weights, epa_w4)
    ia4 = jnp.where(core_sep, gjk.simplex_idx_a, epa_ia4)
    ib4 = jnp.where(core_sep, gjk.simplex_idx_b, epa_ib4)

    (
        _,
        _,
        _,
        s_a,
        f_a,
        k_a,
        k_supp_a,
        _,
        _,
        s_b,
        f_b,
        k_b,
        k_supp_b,
        _,
        _,
    ) = _eval_pair_tangent_geometry(
        state_a, state_b, core_witness_a, core_witness_b, normal, w4, ia4, ib4
    )
    zero2 = jnp.zeros((2,), dtype=dtype)
    _, _, _, kkt_regular = _solve_contact_kkt_tangent(
        jnp.maximum(
            core_distance, jnp.asarray(spec.gjk_policy.simplex_tolerance, dtype=dtype)
        ),
        s_a,
        f_a,
        k_a,
        zero2,
        zero2,
        s_b,
        f_b,
        k_b,
        zero2,
        zero2,
        zero2,
    )
    vec_regular = kkt_regular & (k_a == k_supp_a) & (k_b == k_supp_b)

    primal_ok = gjk.admissibility.eligible & (~need_epa | epa.admissibility.eligible)
    return (
        signed_distance,
        core_distance,
        normal,
        witness_a,
        witness_b,
        core_witness_a,
        core_witness_b,
        reg_margin,
        adm_margin,
        adm_reasons,
        need_epa,
        gjk.status,
        epa.status,
        gjk.iterations,
        epa.iterations,
        w4,
        ia4,
        ib4,
        primal_ok,
        vec_regular,
    )


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _proximity_differentiable(
    spec: _ProximitySpec,
    he_a: Array,
    margin_a: Array,
    verts_a: Array,
    pos_a: Array,
    rot_a: Array,
    he_b: Array,
    margin_b: Array,
    verts_b: Array,
    pos_b: Array,
    rot_b: Array,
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
    Array,
    Array,
    Array,
]:
    """Differentiable proximity core returning primals plus discrete status leaves."""
    out = _proximity_primal_arrays(
        spec,
        he_a,
        margin_a,
        verts_a,
        pos_a,
        rot_a,
        he_b,
        margin_b,
        verts_b,
        pos_b,
        rot_b,
    )
    return out[:15] + (out[18], out[19])


@_proximity_differentiable.defjvp
def _proximity_differentiable_jvp(
    spec: _ProximitySpec,
    primals: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array],
) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
    he_a, margin_a, verts_a, pos_a, rot_a, he_b, margin_b, verts_b, pos_b, rot_b = primals
    (
        he_a_dot,
        margin_a_dot,
        verts_a_dot,
        pos_a_dot,
        rot_a_dot,
        he_b_dot,
        margin_b_dot,
        verts_b_dot,
        pos_b_dot,
        rot_b_dot,
    ) = tangents

    full = _proximity_primal_arrays(
        spec,
        he_a,
        margin_a,
        verts_a,
        pos_a,
        rot_a,
        he_b,
        margin_b,
        verts_b,
        pos_b,
        rot_b,
    )
    (
        signed_distance,
        core_distance,
        normal,
        witness_a,
        witness_b,
        core_witness_a,
        core_witness_b,
        reg_margin,
        adm_margin,
        adm_reasons,
        used_epa,
        gjk_status,
        epa_status,
        gjk_iters,
        epa_iters,
        w4,
        ia4,
        ib4,
        primal_ok,
        vec_regular,
    ) = full

    dtype = he_a.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    state_a = _CoreState(
        spec.kind_a,
        he_a,
        verts_a if spec.kind_a == "polytope" else None,
        spec.gauss_a,
        pos_a,
        rot_a,
    )
    state_b = _CoreState(
        spec.kind_b,
        he_b,
        verts_b if spec.kind_b == "polytope" else None,
        spec.gauss_b,
        pos_b,
        rot_b,
    )
    (
        u_a_loc,
        u_b_loc,
        t_basis,
        s_a,
        f_a,
        k_a,
        _,
        du_a_param,
        tilt_a,
        s_b,
        f_b,
        k_b,
        _,
        du_b_param,
        tilt_b,
    ) = _eval_pair_tangent_geometry(
        state_a,
        state_b,
        core_witness_a,
        core_witness_b,
        normal,
        w4,
        ia4,
        ib4,
        param_dots=(he_a_dot, verts_a_dot, he_b_dot, verts_b_dot),
    )

    dp_a_mat = pos_a_dot + rot_a_dot @ u_a_loc + rot_a @ du_a_param
    dp_b_mat = pos_b_dot + rot_b_dot @ u_b_loc + rot_b @ du_b_param
    delta_mat = dp_b_mat - dp_a_mat

    # Exact first-order Danskin envelope tangent of core and signed distances.
    d_core_dist = jnp.dot(normal, delta_mat)
    d_signed_dist = d_core_dist - margin_a_dot - margin_b_dot

    # Exact implicit-function-theorem KKT tangent for normal and sliding witnesses.
    sep_core = core_distance > jnp.asarray(spec.gjk_policy.simplex_tolerance, dtype=dtype)
    safe_d = jnp.where(sep_core, core_distance, one)
    r_a = t_basis.T @ (rot_a @ (rot_a_dot.T @ normal))
    r_b = t_basis.T @ (rot_b @ (rot_b_dot.T @ normal))
    c_a = -(f_a.T @ r_a) - tilt_a
    c_b = -(f_b.T @ r_b) + tilt_b
    rhs = (t_basis.T @ delta_mat) - (s_a @ r_a) - (s_b @ r_b)

    eta, delta_a, delta_b, _ = _solve_contact_kkt_tangent(
        safe_d, s_a, f_a, k_a, r_a, c_a, s_b, f_b, k_b, r_b, c_b, rhs
    )
    d_normal = jnp.where(sep_core, t_basis @ eta, jnp.zeros((3,), dtype=dtype))
    d_core_a = jnp.where(sep_core, dp_a_mat + t_basis @ delta_a, dp_a_mat)
    d_core_b = jnp.where(sep_core, dp_b_mat + t_basis @ delta_b, dp_b_mat)
    d_witness_a = d_core_a + margin_a_dot * normal + margin_a * d_normal
    d_witness_b = d_core_b - margin_b_dot * normal - margin_b * d_normal
    d_core_dist_out = jnp.where(sep_core, d_core_dist, zero)
    d_reg_margin = jnp.where(sep_core, d_core_dist, zero)
    d_adm_margin = jnp.where(primal_ok & sep_core, d_core_dist, zero)

    primal_out = (
        signed_distance,
        core_distance,
        normal,
        witness_a,
        witness_b,
        core_witness_a,
        core_witness_b,
        reg_margin,
        adm_margin,
        adm_reasons,
        used_epa,
        gjk_status,
        epa_status,
        gjk_iters,
        epa_iters,
        primal_ok,
        vec_regular,
    )
    f0 = jax.dtypes.float0
    tangent_out = (
        d_signed_dist,
        d_core_dist_out,
        d_normal,
        d_witness_a,
        d_witness_b,
        d_core_a,
        d_core_b,
        d_reg_margin,
        d_adm_margin,
        jnp.zeros(adm_reasons.shape, dtype=f0),
        jnp.zeros(used_epa.shape, dtype=f0),
        jnp.zeros(gjk_status.shape, dtype=f0),
        jnp.zeros(epa_status.shape, dtype=f0),
        jnp.zeros(gjk_iters.shape, dtype=f0),
        jnp.zeros(epa_iters.shape, dtype=f0),
        jnp.zeros(primal_ok.shape, dtype=f0),
        jnp.zeros(vec_regular.shape, dtype=f0),
    )
    return primal_out, tangent_out


@checked
def convex_core_proximity(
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
) -> ConvexProximityResult:
    """Compute unified Minkowski-rounded proximity with smooth implicit derivatives.

    Scalar distance derivatives (Danskin envelope) are admitted whenever
    ``core_distance > gjk_policy.simplex_tolerance`` (including separated,
    grazing, and margin-overlapping configurations when ``margin_a + margin_b > 0``).
    Vector derivatives (``normal``, ``witness_*``, ``core_witness_*``) solve the
    exact tangential KKT system and are admitted whenever the active contact
    geometry has a unique regular witness pair, guarding non-unique continua
    (such as parallel face-face or parallel edge-edge contacts) and
    ``core_distance == 0`` degeneracies via ``guard_derivative_validity``.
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

    he_a = core_a.half_extents.astype(dtype)
    margin_a = core_a.margin.astype(dtype)
    verts_a = (
        jnp.zeros((0, 3), dtype=dtype)
        if core_a.vertices is None
        else core_a.vertices.astype(dtype)
    )
    he_b = core_b.half_extents.astype(dtype)
    margin_b = core_b.margin.astype(dtype)
    verts_b = (
        jnp.zeros((0, 3), dtype=dtype)
        if core_b.vertices is None
        else core_b.vertices.astype(dtype)
    )

    spec = _ProximitySpec(
        core_a.kind,
        core_a.gauss_map,
        core_b.kind,
        core_b.gauss_map,
        gjk_policy,
        epa_policy,
    )
    (
        signed_distance,
        core_distance,
        normal,
        witness_a,
        witness_b,
        core_witness_a,
        core_witness_b,
        reg_margin,
        adm_margin,
        adm_reasons,
        used_epa,
        gjk_status,
        epa_status,
        gjk_iters,
        epa_iters,
        primal_ok,
        vec_regular,
    ) = _proximity_differentiable(
        spec,
        he_a,
        margin_a,
        verts_a,
        pos_a,
        rot_a,
        he_b,
        margin_b,
        verts_b,
        pos_b,
        rot_b,
    )

    s_tol = jnp.asarray(gjk_policy.simplex_tolerance, dtype=dtype)
    total_margin = margin_a + margin_b
    has_margin = total_margin > jnp.asarray(0.0, dtype=dtype)
    core_separated = core_distance > s_tol
    derivative_valid = switch_where(
        PROXIMITY_ZERO_MARGIN_SWITCH.owner,
        has_margin,
        primal_ok & core_separated,
        primal_ok & core_separated,
        indicator=total_margin,
    )
    dependencies = (
        he_a,
        margin_a,
        verts_a,
        pos_a,
        rot_a,
        he_b,
        margin_b,
        verts_b,
        pos_b,
        rot_b,
    )
    signed_distance, core_distance, reg_margin = guard_derivative_validity(
        (signed_distance, core_distance, reg_margin),
        derivative_valid,
        dependencies=dependencies,
        failure="status",
        message=(
            "convex_core_proximity scalar derivative is invalid at core_distance == 0 "
            "(zero-margin contact, deep EPA penetration, or non-converged solve)."
        ),
    )
    normal, witness_a, witness_b, core_witness_a, core_witness_b = (
        guard_derivative_validity(
            (normal, witness_a, witness_b, core_witness_a, core_witness_b),
            derivative_valid & vec_regular,
            dependencies=dependencies,
            failure="status",
            message=(
                "convex_core_proximity vector derivative is invalid at core_distance == 0 "
                "or on a non-unique parallel face/edge witness continuum."
            ),
        )
    )

    evidence_id = canonical_fingerprint(
        {
            "kind": "convex-core-proximity",
            "gjk_policy": gjk_policy.policy_id,
            "epa_policy": epa_policy.policy_id,
        }
    )
    admissibility = AdmissibilityHeader(
        adm_margin,
        adm_reasons,
        "geometry.convex_core_proximity",
        evidence_id,
    )
    return ConvexProximityResult(
        signed_distance=signed_distance,
        core_distance=core_distance,
        normal=normal,
        witness_a=witness_a,
        witness_b=witness_b,
        core_witness_a=core_witness_a,
        core_witness_b=core_witness_b,
        used_epa=used_epa,
        gjk_status=gjk_status,
        epa_status=epa_status,
        gjk_iterations=gjk_iters,
        epa_iterations=epa_iters,
        admissibility=admissibility,
        regularity_margin=reg_margin,
    )


# ---------------------------------------------------------------------------
# Conservative-advancement GJK linear sweep (TOI + initial overlap)
# ---------------------------------------------------------------------------


type _SweepCarry = tuple[Array, Array, Array, Array, Array, Array, Array, Array]


def _gjk_sweep_init(
    state_a: _CoreState,
    state_b: _CoreState,
    margin_a: Array,
    margin_b: Array,
    rel_disp: Array,
    c_tol: Array,
    finite: Array,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    /,
) -> tuple[_SweepCarry, Array, Array, Array]:
    """Evaluate t = 0 overlap, failure propagation, and initial conservative-advancement state."""
    dtype = state_a.half_extents.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    total_margin = margin_a + margin_b

    gjk0 = _gjk_distance_raw(state_a, state_b, gjk_policy)
    gjk0_limit = gjk0.status == jnp.asarray(
        int(GJKStatus.ITERATION_LIMIT), dtype=jnp.int32
    )
    gjk0_deg = gjk0.status == jnp.asarray(int(GJKStatus.DEGENERATE), dtype=jnp.int32)
    gjk0_bad = gjk0_limit | gjk0_deg
    core_overlap0 = gjk0.status == jnp.asarray(
        int(GJKStatus.INTERSECTING), dtype=jnp.int32
    )

    epa0 = _epa_penetration_raw(gjk0, state_a, state_b, epa_policy)
    epa0_conv = epa0.status == jnp.asarray(int(EPAStatus.CONVERGED), dtype=jnp.int32)
    epa0_limit = epa0.status == jnp.asarray(
        int(EPAStatus.ITERATION_LIMIT), dtype=jnp.int32
    )
    epa0_cap = epa0.status == jnp.asarray(
        int(EPAStatus.CAPACITY_EXCEEDED), dtype=jnp.int32
    )
    epa0_bad = core_overlap0 & (~epa0_conv)
    init_failed = (~finite) | gjk0_bad | epa0_bad

    gap0 = gjk0.core_distance - total_margin
    v_close0 = jnp.dot(rel_disp, gjk0.normal)
    # Trigger INITIAL_OVERLAP only when strictly/weakly overlapping (sd0 <= 0)
    # or within contact tolerance while strictly approaching (v_close0 > 0).
    initial_overlap = (~init_failed) & (
        core_overlap0 | (gap0 <= zero) | ((gap0 <= c_tol) & (v_close0 > zero))
    )

    init_n = jnp.where(core_overlap0, epa0.normal, gjk0.normal)
    init_wa = jnp.where(core_overlap0, epa0.witness_a, gjk0.witness_a) + margin_a * init_n
    init_wb = jnp.where(core_overlap0, epa0.witness_b, gjk0.witness_b) - margin_b * init_n

    done0 = init_failed | initial_overlap
    init_limit = (~gjk0_deg) & (gjk0_limit | (core_overlap0 & epa0_limit))
    status0 = jnp.where(
        (~finite) | gjk0_deg | (epa0_bad & (~epa0_limit)),
        jnp.asarray(int(GJKSweepStatus.DEGENERATE), dtype=jnp.int32),
        jnp.where(
            init_limit,
            jnp.asarray(int(GJKSweepStatus.ITERATION_LIMIT), dtype=jnp.int32),
            jnp.where(
                initial_overlap,
                jnp.asarray(int(GJKSweepStatus.INITIAL_OVERLAP), dtype=jnp.int32),
                jnp.asarray(int(GJKSweepStatus.ITERATION_LIMIT), dtype=jnp.int32),
            ),
        ),
    )
    init_carry: _SweepCarry = (
        zero,
        initial_overlap,
        init_n,
        init_wa,
        init_wb,
        done0,
        status0,
        jnp.asarray(0, dtype=jnp.int32),
    )
    return init_carry, initial_overlap, gap0, core_overlap0 & epa0_cap


def _gjk_sweep_step(
    state_a0: _CoreState,
    state_b0: _CoreState,
    disp_a: Array,
    disp_b: Array,
    margin_a: Array,
    margin_b: Array,
    c_tol: Array,
    gjk_policy: GJKPolicy,
    carry: _SweepCarry,
    /,
) -> _SweepCarry:
    """Execute one conservative-advancement linear sweep iteration."""
    t, hit, normal, wa, wb, done, status, iters = carry
    dtype = t.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    total_margin = margin_a + margin_b
    rel_disp = disp_a - disp_b

    state_a = _CoreState(
        state_a0.kind,
        state_a0.half_extents,
        state_a0.vertices,
        state_a0.gauss_map,
        state_a0.position + t * disp_a,
        state_a0.rotation,
    )
    state_b = _CoreState(
        state_b0.kind,
        state_b0.half_extents,
        state_b0.vertices,
        state_b0.gauss_map,
        state_b0.position + t * disp_b,
        state_b0.rotation,
    )
    gjk = _gjk_distance_raw(state_a, state_b, gjk_policy)
    gjk_deg = gjk.status == jnp.asarray(int(GJKStatus.DEGENERATE), dtype=jnp.int32)
    gjk_lim = gjk.status == jnp.asarray(int(GJKStatus.ITERATION_LIMIT), dtype=jnp.int32)
    gjk_bad = gjk_deg | gjk_lim
    core_hit = gjk.status == jnp.asarray(int(GJKStatus.INTERSECTING), dtype=jnp.int32)
    gap = gjk.core_distance - total_margin
    v_close = jnp.dot(rel_disp, gjk.normal)

    hit_now_cond = (~gjk_bad) & (
        core_hit | (gap <= zero) | ((gap <= c_tol) & (v_close > zero))
    )
    separating = (~gjk_bad) & (~hit_now_cond) & (v_close <= zero)
    safe_v = jnp.where(v_close > zero, v_close, one)
    dt = jnp.where(v_close > zero, gap / safe_v, jnp.asarray(jnp.inf, dtype=dtype))
    t_next = t + dt
    miss_past_one = (~gjk_bad) & (~hit_now_cond) & (~separating) & (t_next > one)
    miss_now_cond = separating | miss_past_one

    step_active = ~done
    deg_now = step_active & gjk_deg
    lim_now = step_active & gjk_lim
    hit_now = step_active & hit_now_cond
    miss_now = step_active & miss_now_cond
    advance = step_active & (~gjk_bad) & (~hit_now_cond) & (~miss_now_cond)

    cur_n_raw = gjk.normal
    has_cur_n = jnp.dot(cur_n_raw, cur_n_raw) > jnp.asarray(0.25, dtype=dtype)
    cur_n = jnp.where(has_cur_n, cur_n_raw, normal)
    cur_wa = gjk.witness_a + margin_a * cur_n
    cur_wb = gjk.witness_b - margin_b * cur_n

    return (
        jnp.where(miss_now, one, jnp.where(advance, t_next, t)),
        hit | hit_now,
        jnp.where(hit_now | advance, cur_n, normal),
        jnp.where(hit_now | advance, cur_wa, wa),
        jnp.where(hit_now | advance, cur_wb, wb),
        done | deg_now | lim_now | hit_now | miss_now,
        jnp.where(
            deg_now,
            jnp.asarray(int(GJKSweepStatus.DEGENERATE), dtype=jnp.int32),
            jnp.where(
                lim_now,
                jnp.asarray(int(GJKSweepStatus.ITERATION_LIMIT), dtype=jnp.int32),
                jnp.where(
                    hit_now,
                    jnp.asarray(int(GJKSweepStatus.HIT), dtype=jnp.int32),
                    jnp.where(
                        miss_now,
                        jnp.asarray(int(GJKSweepStatus.MISS), dtype=jnp.int32),
                        status,
                    ),
                ),
            ),
        ),
        iters + step_active.astype(jnp.int32),
    )


def _finalize_sweep_result(
    final_carry: _SweepCarry,
    initial_overlap: Array,
    gap0: Array,
    total_margin: Array,
    finite: Array,
    epa_cap_failed: Array,
    gjk_policy: GJKPolicy,
    epa_policy: EPAPolicy,
    max_steps: int,
    c_tol_val: float,
    /,
) -> GJKSweepResult:
    """Build ``GJKSweepResult`` with canonical admissibility evidence."""
    toi, hit, normal, wa, wb, _, status, iters = final_carry
    dtype = toi.dtype
    zero = jnp.asarray(0.0, dtype=dtype)

    is_hit = status == jnp.asarray(int(GJKSweepStatus.HIT), dtype=jnp.int32)
    is_miss = status == jnp.asarray(int(GJKSweepStatus.MISS), dtype=jnp.int32)
    is_init_ov = status == jnp.asarray(
        int(GJKSweepStatus.INITIAL_OVERLAP), dtype=jnp.int32
    )
    is_limit = status == jnp.asarray(int(GJKSweepStatus.ITERATION_LIMIT), dtype=jnp.int32)
    is_deg = status == jnp.asarray(int(GJKSweepStatus.DEGENERATE), dtype=jnp.int32)
    ok = (is_hit | is_miss | is_init_ov) & finite & jnp.isfinite(toi)

    reasons = jnp.asarray(0, dtype=jnp.uint32)
    reasons = jnp.where(
        finite & jnp.isfinite(toi),
        reasons,
        reasons | jnp.asarray(int(AdmissibilityReason.NONFINITE), dtype=jnp.uint32),
    )
    reasons = jnp.where(
        epa_cap_failed,
        reasons
        | jnp.asarray(int(AdmissibilityReason.CAPACITY_INSUFFICIENT), dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_limit,
        reasons | jnp.asarray(_REASON_ITERATION_LIMIT, dtype=jnp.uint32),
        reasons,
    )
    reasons = jnp.where(
        is_deg,
        reasons | jnp.asarray(_REASON_DEGENERATE, dtype=jnp.uint32),
        reasons,
    )
    reg_margin = jnp.where(
        is_miss,
        jnp.maximum(gap0, zero),
        jnp.where(is_hit, jnp.maximum(total_margin, zero), zero),
    )
    adm_margin = jnp.where(ok, reg_margin, jnp.asarray(-1.0, dtype=dtype))
    evidence_id = canonical_fingerprint(
        {
            "kind": "gjk-raycast-sweep",
            "gjk_policy": gjk_policy.policy_id,
            "epa_policy": epa_policy.policy_id,
            "max_sweep_iterations": max_steps,
            "contact_tolerance": c_tol_val,
        }
    )
    admissibility = AdmissibilityHeader(
        adm_margin,
        reasons,
        "geometry.gjk_raycast_sweep",
        evidence_id,
    )
    return GJKSweepResult(
        hit=hit,
        initial_overlap=initial_overlap,
        toi=toi,
        normal=normal,
        witness_a=wa,
        witness_b=wb,
        iterations=iters,
        status=status,
        admissibility=admissibility,
        regularity_margin=reg_margin,
    )


@checked
def gjk_raycast_sweep(
    core_a: ConvexCoreParameters,
    position_a: ConvertibleToArray,
    rotation_a: ConvertibleToArray,
    displacement_a: ConvertibleToArray,
    core_b: ConvexCoreParameters,
    position_b: ConvertibleToArray,
    rotation_b: ConvertibleToArray,
    displacement_b: ConvertibleToArray = (0.0, 0.0, 0.0),
    /,
    *,
    gjk_policy: GJKPolicy = GJKPolicy(),
    epa_policy: EPAPolicy = EPAPolicy(),
    max_sweep_iterations: int = 64,
    contact_tolerance: float = 1.0e-7,
) -> GJKSweepResult:
    """Compute time of impact ``toi in [0, 1]`` via conservative advancement.

    Translates ``core_a`` linearly by ``t * displacement_a`` and ``core_b`` by
    ``t * displacement_b`` over ``t in [0, 1]``.  Detects initial overlap at
    ``t = 0`` and certifies misses whenever a separating plane prevents closure.
    """
    max_steps = positive_integer(max_sweep_iterations, "max_sweep_iterations")
    c_tol_val = positive_finite_float(contact_tolerance, "contact_tolerance")
    dtype = jnp.result_type(core_a.half_extents.dtype, core_b.half_extents.dtype)
    pos_a = jnp.asarray(position_a, dtype=dtype)
    rot_a = jnp.asarray(rotation_a, dtype=dtype)
    disp_a = jnp.asarray(displacement_a, dtype=dtype)
    pos_b = jnp.asarray(position_b, dtype=dtype)
    rot_b = jnp.asarray(rotation_b, dtype=dtype)
    disp_b = jnp.asarray(displacement_b, dtype=dtype)
    if (
        pos_a.shape != (3,)
        or disp_a.shape != (3,)
        or pos_b.shape != (3,)
        or disp_b.shape != (3,)
    ):
        raise ValueError("Positions and displacements must have shape (3,).")
    if rot_a.shape != (3, 3) or rot_b.shape != (3, 3):
        raise ValueError("Rotations must have shape (3, 3).")

    c_tol = jnp.asarray(c_tol_val, dtype=dtype)
    rel_disp = disp_a - disp_b
    he_a = core_a.half_extents.astype(dtype)
    margin_a = core_a.margin.astype(dtype)
    verts_a = None if core_a.vertices is None else core_a.vertices.astype(dtype)
    he_b = core_b.half_extents.astype(dtype)
    margin_b = core_b.margin.astype(dtype)
    verts_b = None if core_b.vertices is None else core_b.vertices.astype(dtype)
    total_margin = margin_a + margin_b

    state_a0 = _CoreState(core_a.kind, he_a, verts_a, core_a.gauss_map, pos_a, rot_a)
    state_b0 = _CoreState(core_b.kind, he_b, verts_b, core_b.gauss_map, pos_b, rot_b)
    finite = (
        _inputs_finite(state_a0, state_b0)
        & jnp.all(jnp.isfinite(disp_a))
        & jnp.all(jnp.isfinite(disp_b))
        & jnp.isfinite(total_margin)
    )
    init_carry, initial_overlap, gap0, epa_cap_failed = _gjk_sweep_init(
        state_a0,
        state_b0,
        margin_a,
        margin_b,
        rel_disp,
        c_tol,
        finite,
        gjk_policy,
        epa_policy,
    )
    final_carry = jax.lax.fori_loop(
        0,
        max_steps,
        lambda _, carry: _gjk_sweep_step(
            state_a0,
            state_b0,
            disp_a,
            disp_b,
            margin_a,
            margin_b,
            c_tol,
            gjk_policy,
            carry,
        ),
        init_carry,
    )
    return _finalize_sweep_result(
        final_carry,
        initial_overlap,
        gap0,
        total_margin,
        finite,
        epa_cap_failed,
        gjk_policy,
        epa_policy,
        max_steps,
        c_tol_val,
    )


__all__ = [
    "ConvexProximityResult",
    "EPAPolicy",
    "EPAResult",
    "EPAStatus",
    "GJKPolicy",
    "GJKResult",
    "GJKStatus",
    "GJKSweepResult",
    "GJKSweepStatus",
    "PROXIMITY_CORE_REGIME_SWITCH",
    "PROXIMITY_ZERO_MARGIN_SWITCH",
    "convex_core_proximity",
    "epa_penetration",
    "gjk_distance",
    "gjk_raycast_sweep",
]
