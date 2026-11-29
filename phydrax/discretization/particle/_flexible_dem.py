#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Flexible DEM fibers/membranes, patch-reduced triangle contact with wear, and analytic barriers."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...nonlinear import LocalRootPlan, VectorLocalRootPlan


def _safe_sqrt(value: Array, /) -> Array:
    """Reverse-mode AD-safe square root returning zero at nonpositive inputs."""
    pos = value > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, value, 1.0)), 0.0)


def _safe_norm(vec: Array, /, *, axis: int = -1, keepdims: bool = False) -> Array:
    """Reverse-mode AD-safe Euclidean norm with finite zero-vector gradients."""
    sq = jnp.sum(vec * vec, axis=axis, keepdims=keepdims)
    pos = sq > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


def _closest_point_on_triangle(
    point: Array,
    v0: Array,
    v1: Array,
    v2: Array,
    /,
) -> tuple[Array, Array]:
    """Branchless Ericson Voronoi-region closest point and barycentric weights on a triangle."""
    ab = v1 - v0
    ac = v2 - v0
    ap = point - v0
    d1 = jnp.dot(ab, ap)
    d2 = jnp.dot(ac, ap)

    bp = point - v1
    d3 = jnp.dot(ab, bp)
    d4 = jnp.dot(ac, bp)

    vc = d1 * d4 - d3 * d2
    cp = point - v2
    d5 = jnp.dot(ab, cp)
    d6 = jnp.dot(ac, cp)
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Region flags (mutually exclusive precedence order).
    r_v0 = (d1 <= 0.0) & (d2 <= 0.0)
    r_v1 = ~r_v0 & (d3 >= 0.0) & (d4 <= d3)
    r_ab = ~r_v0 & ~r_v1 & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    r_v2 = ~r_v0 & ~r_v1 & ~r_ab & (d6 >= 0.0) & (d5 <= d6)
    r_ac = ~r_v0 & ~r_v1 & ~r_ab & ~r_v2 & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    r_bc = (
        ~r_v0
        & ~r_v1
        & ~r_ab
        & ~r_v2
        & ~r_ac
        & (va <= 0.0)
        & ((d4 - d3) >= 0.0)
        & ((d5 - d6) >= 0.0)
    )

    denom_ab = d1 - d3
    v_ab = d1 / jnp.where(jnp.abs(denom_ab) > 1.0e-30, denom_ab, 1.0)
    denom_ac = d2 - d6
    w_ac = d2 / jnp.where(jnp.abs(denom_ac) > 1.0e-30, denom_ac, 1.0)
    denom_bc = (d4 - d3) + (d5 - d6)
    w_bc = (d4 - d3) / jnp.where(jnp.abs(denom_bc) > 1.0e-30, denom_bc, 1.0)
    denom_face = va + vb + vc
    safe_face = jnp.where(jnp.abs(denom_face) > 1.0e-30, denom_face, 1.0)
    v_face = vb / safe_face
    w_face = vc / safe_face

    dtype = point.dtype
    w_v0 = jnp.asarray([1.0, 0.0, 0.0], dtype=dtype)
    w_v1 = jnp.asarray([0.0, 1.0, 0.0], dtype=dtype)
    w_v2 = jnp.asarray([0.0, 0.0, 1.0], dtype=dtype)
    w_e_ab = jnp.stack((1.0 - v_ab, v_ab, jnp.asarray(0.0, dtype=dtype)))
    w_e_ac = jnp.stack((1.0 - w_ac, jnp.asarray(0.0, dtype=dtype), w_ac))
    w_e_bc = jnp.stack((jnp.asarray(0.0, dtype=dtype), 1.0 - w_bc, w_bc))
    w_in = jnp.stack((1.0 - v_face - w_face, v_face, w_face))

    weights = jnp.where(
        r_v0,
        w_v0,
        jnp.where(
            r_v1,
            w_v1,
            jnp.where(
                r_ab,
                w_e_ab,
                jnp.where(
                    r_v2,
                    w_v2,
                    jnp.where(r_ac, w_e_ac, jnp.where(r_bc, w_e_bc, w_in)),
                ),
            ),
        ),
    )
    closest = weights[0] * v0 + weights[1] * v1 + weights[2] * v2
    return closest, weights


def _tangential_handoff_step(
    normal: Array,
    overlap: Array,
    rel_velocity: Array,
    active: Array,
    active_entity: Array,
    prev_active: Array,
    prev_entity: Array,
    prev_u_t: Array,
    adjacency: Array,
    /,
    *,
    normal_stiffness: ArrayLike,
    tangential_stiffness: ArrayLike,
    friction: ArrayLike,
    damping: ArrayLike,
    step_size: ArrayLike,
) -> tuple[Array, Array, Array, Array]:
    """Compute normal+Cundall-Strack tangential contact force with adjacency history handoff."""
    dtype = normal.dtype
    k_n = jnp.asarray(normal_stiffness, dtype=dtype)
    k_t = jnp.asarray(tangential_stiffness, dtype=dtype)
    mu = jnp.asarray(friction, dtype=dtype)
    c_n = jnp.asarray(damping, dtype=dtype)
    dt = jnp.asarray(step_size, dtype=dtype)

    v_n = jnp.sum(rel_velocity * normal, axis=-1)
    v_t = rel_velocity - v_n[:, None] * normal

    f_n_mag = jnp.where(
        active,
        jnp.maximum(k_n * overlap - c_n * v_n, 0.0),
        0.0,
    )
    safe_prev = jnp.maximum(prev_entity, 0)
    safe_curr = jnp.maximum(active_entity, 0)
    adjacent = adjacency[safe_prev, safe_curr]
    carry_history = prev_active & active & adjacent
    handed_off = carry_history & (prev_entity != active_entity)

    # Project carried tangential displacement onto the new contact tangent plane.
    u_t_carried = jnp.where(
        carry_history[:, None],
        prev_u_t - jnp.sum(prev_u_t * normal, axis=-1, keepdims=True) * normal,
        0.0,
    )
    u_t_trial = jnp.where(active[:, None], u_t_carried + v_t * dt, 0.0)
    f_t_trial = -k_t * u_t_trial
    f_t_norm = _safe_norm(f_t_trial, axis=-1)
    coulomb_limit = mu * f_n_mag
    slipping = (f_t_norm > coulomb_limit) & (f_t_norm > 1.0e-30)
    scale = jnp.where(
        slipping,
        coulomb_limit / jnp.where(slipping, f_t_norm, 1.0),
        jnp.asarray(1.0, dtype=dtype),
    )
    u_t_next = jnp.where(active[:, None], u_t_trial * scale[:, None], 0.0)
    f_t = jnp.where(active[:, None], f_t_trial * scale[:, None], 0.0)
    total_force = f_n_mag[:, None] * normal + f_t
    return total_force, u_t_next, handed_off, f_n_mag


def _orthonormal_frame_from_axis(
    axis: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal frame (e1, e2, e3=axis_unit)."""
    e3 = axis / np.linalg.norm(axis)
    seed = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(e3, seed))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = seed - np.dot(seed, e3) * e3
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return e1, e2, e3


@final
class CapsuleChainTangentialHistory(StrictModule):
    """Per-particle tangential spring history on a swept capsule chain."""

    active_segment: Array
    tangential_displacement: Array
    normal: Array
    active: Array


@final
class CapsuleChainContactResult(StrictModule):
    """Virtual-sphere projection, barycentric node loads, and handoff diagnostics."""

    sphere_force: Array
    node_force: Array
    contact_point: Array
    normal: Array
    overlap: Array
    projection_parameter: Array
    active_segment: Array
    active: Array
    handed_off: Array
    next_history: CapsuleChainTangentialHistory


def _segment_shared_node_adjacency(segments: np.ndarray, /) -> np.ndarray:
    """Return symmetric (S, S) bool matrix True iff two segments share a node."""
    seg_count = segments.shape[0]
    adjacency = np.zeros((seg_count, seg_count), dtype=np.bool_)
    for i in range(seg_count):
        a0, a1 = int(segments[i, 0]), int(segments[i, 1])
        for j in range(seg_count):
            b0, b1 = int(segments[j, 0]), int(segments[j, 1])
            if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                adjacency[i, j] = True
    return adjacency


@final
class SweptCapsuleChainPlan(StrictModule, NonTrainableState):
    """Flexible swept-capsule fiber chain (GridConnection) with shared-node handoff."""

    segments: Array
    radii: Array
    material_ids: Array
    shared_node_adjacency: Array
    node_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        segments: ArrayLike,
        radii: ArrayLike,
        node_count: int,
        /,
        *,
        material_ids: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        seg = np.asarray(segments)
        rad = np.asarray(radii, dtype=np.float64)
        if (
            isinstance(node_count, bool)
            or not isinstance(node_count, int)
            or node_count < 2
        ):
            raise ValueError("node_count must be an integer >= 2.")
        if (
            seg.ndim != 2
            or seg.shape[1] != 2
            or seg.shape[0] == 0
            or not np.issubdtype(seg.dtype, np.integer)
        ):
            raise TypeError("segments must be a nonempty (S, 2) integer array.")
        seg_count = seg.shape[0]
        if np.any(seg < 0) or np.any(seg >= node_count) or np.any(seg[:, 0] == seg[:, 1]):
            raise ValueError("segments must reference distinct valid node indices.")
        if rad.ndim == 0:
            rad = np.full((seg_count,), float(rad), dtype=np.float64)
        if rad.shape != (seg_count,) or np.any(~np.isfinite(rad)) or np.any(rad <= 0.0):
            raise ValueError("radii must be finite and strictly positive per segment.")
        mat = (
            np.zeros((seg_count,), dtype=np.int32)
            if material_ids is None
            else np.asarray(material_ids)
        )
        if (
            mat.shape != (seg_count,)
            or not np.issubdtype(mat.dtype, np.integer)
            or np.any(mat < 0)
        ):
            raise ValueError("material_ids must be nonnegative integers per segment.")

        adjacency = _segment_shared_node_adjacency(seg)

        generated = canonical_fingerprint(
            {
                "kind": "swept-capsule-chain-plan",
                "node_count": node_count,
                "values": array_tree_fingerprint(
                    {"segments": seg, "radii": rad, "material_ids": mat}
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.segments = jnp.asarray(seg, dtype=jnp.int32)
        self.radii = jnp.asarray(rad, dtype=jnp.float64)
        self.material_ids = jnp.asarray(mat, dtype=jnp.int32)
        self.shared_node_adjacency = jnp.asarray(adjacency, dtype=jnp.bool_)
        self.node_count = node_count
        self.plan_id = identifier

    def initialize_history(self, sphere_count: int, /) -> CapsuleChainTangentialHistory:
        """Create empty tangential history for ``sphere_count`` mobile spheres."""
        if (
            isinstance(sphere_count, bool)
            or not isinstance(sphere_count, int)
            or sphere_count < 0
        ):
            raise ValueError("sphere_count must be a nonnegative integer.")
        return CapsuleChainTangentialHistory(
            jnp.full((sphere_count,), -1, dtype=jnp.int32),
            jnp.zeros((sphere_count, 3), dtype=jnp.float64),
            jnp.zeros((sphere_count, 3), dtype=jnp.float64),
            jnp.zeros((sphere_count,), dtype=jnp.bool_),
        )

    def resolve_sphere_contacts(
        self,
        node_positions: ArrayLike,
        node_velocities: ArrayLike,
        sphere_positions: ArrayLike,
        sphere_velocities: ArrayLike,
        sphere_radii: ArrayLike,
        /,
        *,
        normal_stiffness: ArrayLike,
        tangential_stiffness: ArrayLike = 0.0,
        friction: ArrayLike = 0.0,
        damping: ArrayLike = 0.0,
        step_size: ArrayLike = 0.0,
        history: CapsuleChainTangentialHistory | None = None,
    ) -> CapsuleChainContactResult:
        """Project spheres onto chain capsules, distribute barycentric loads, and hand off history."""
        nodes_x = jnp.asarray(node_positions, dtype=jnp.float64)
        nodes_v = jnp.asarray(node_velocities, dtype=nodes_x.dtype)
        spheres_x = jnp.asarray(sphere_positions, dtype=nodes_x.dtype)
        spheres_v = jnp.asarray(sphere_velocities, dtype=nodes_x.dtype)
        spheres_r = jnp.asarray(sphere_radii, dtype=nodes_x.dtype)
        if nodes_x.shape != (self.node_count, 3) or nodes_v.shape != nodes_x.shape:
            raise ValueError(
                "node_positions and node_velocities must have shape (node_count, 3)."
            )
        if (
            spheres_x.ndim != 2
            or spheres_x.shape[1] != 3
            or spheres_v.shape != spheres_x.shape
            or spheres_r.shape != (spheres_x.shape[0],)
        ):
            raise ValueError("Sphere position/velocity/radius shapes are incompatible.")
        p_count = spheres_x.shape[0]
        hist = self.initialize_history(p_count) if history is None else history

        x0 = nodes_x[self.segments[:, 0]]  # (S, 3)
        x1 = nodes_x[self.segments[:, 1]]
        v0 = nodes_v[self.segments[:, 0]]
        v1 = nodes_v[self.segments[:, 1]]
        edge = x1 - x0  # (S, 3)
        len_sq = jnp.sum(edge * edge, axis=-1)  # (S,)

        # (P, S, 3)
        rel_p = spheres_x[:, None, :] - x0[None, :, :]
        t_raw = jnp.sum(rel_p * edge[None, :, :], axis=-1) / jnp.maximum(
            len_sq[None, :], 1.0e-30
        )
        t_star = jnp.clip(t_raw, 0.0, 1.0)
        x_virt = (1.0 - t_star[:, :, None]) * x0[None, :, :] + t_star[:, :, None] * x1[
            None, :, :
        ]
        diff = spheres_x[:, None, :] - x_virt
        dist = _safe_norm(diff, axis=-1)
        gap_all = dist - (spheres_r[:, None] + self.radii[None, :])
        overlap_all = jnp.maximum(-gap_all, 0.0)

        # Select deepest contacting segment per sphere (closest gap).
        best_seg = jnp.argmin(gap_all, axis=-1).astype(jnp.int32)
        rows = jnp.arange(p_count, dtype=jnp.int32)
        best_t = t_star[rows, best_seg]
        best_xv = x_virt[rows, best_seg]
        best_diff = diff[rows, best_seg]
        best_dist = dist[rows, best_seg]
        best_overlap = overlap_all[rows, best_seg]
        active = best_overlap > 0.0

        nonzero_dist = best_dist > 1.0e-14
        normal = jnp.where(
            nonzero_dist[:, None],
            best_diff / jnp.where(nonzero_dist, best_dist, 1.0)[:, None],
            jnp.asarray([0.0, 0.0, 1.0], dtype=nodes_x.dtype)[None, :],
        )
        v_virt = (1.0 - best_t)[:, None] * v0[best_seg] + best_t[:, None] * v1[best_seg]
        rel_vel = spheres_v - v_virt
        contact_point = best_xv + self.radii[best_seg, None] * normal

        sphere_force, u_t_next, handed_off, _ = _tangential_handoff_step(
            normal,
            best_overlap,
            rel_vel,
            active,
            best_seg,
            hist.active,
            hist.active_segment,
            hist.tangential_displacement,
            self.shared_node_adjacency,
            normal_stiffness=normal_stiffness,
            tangential_stiffness=tangential_stiffness,
            friction=friction,
            damping=damping,
            step_size=step_size,
        )
        # Barycentric reaction distribution onto endpoint nodes preserves linear & angular momentum.
        node_force = jnp.zeros_like(nodes_x)
        i0 = self.segments[best_seg, 0]
        i1 = self.segments[best_seg, 1]
        node_force = node_force.at[i0].add(-(1.0 - best_t)[:, None] * sphere_force)
        node_force = node_force.at[i1].add(-best_t[:, None] * sphere_force)

        next_history = CapsuleChainTangentialHistory(
            jnp.where(active, best_seg, -1),
            u_t_next,
            jnp.where(active[:, None], normal, 0.0),
            active,
        )
        return CapsuleChainContactResult(
            sphere_force,
            node_force,
            contact_point,
            normal,
            best_overlap,
            best_t,
            jnp.where(active, best_seg, -1),
            active,
            handed_off,
            next_history,
        )


@final
class PFacetTangentialHistory(StrictModule):
    """Per-particle tangential spring history on a PFacet swept-triangle membrane."""

    active_triangle: Array
    tangential_displacement: Array
    normal: Array
    active: Array


@final
class PFacetContactResult(StrictModule):
    """PFacet virtual-sphere projection, barycentric 3-node loads, and edge handoff."""

    sphere_force: Array
    node_force: Array
    contact_point: Array
    normal: Array
    overlap: Array
    barycentric_weights: Array
    active_triangle: Array
    active: Array
    handed_off: Array
    next_history: PFacetTangentialHistory


def _triangle_shared_edge_adjacency(triangles: np.ndarray, /) -> np.ndarray:
    """Return symmetric (T, T) bool matrix True iff two triangles share an edge."""
    tri_count = triangles.shape[0]
    adjacency = np.zeros((tri_count, tri_count), dtype=np.bool_)
    tri_sets = [{int(v) for v in row} for row in triangles]
    for i in range(tri_count):
        for j in range(tri_count):
            if len(tri_sets[i].intersection(tri_sets[j])) >= 2:
                adjacency[i, j] = True
    return adjacency


@final
class PFacetMembranePlan(StrictModule, NonTrainableState):
    """Flexible swept-triangle PFacet membrane with barycentric loads and shared-edge handoff."""

    triangles: Array
    thickness_radii: Array
    material_ids: Array
    shared_edge_adjacency: Array
    node_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        triangles: ArrayLike,
        thickness_radii: ArrayLike,
        node_count: int,
        /,
        *,
        material_ids: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        tris = np.asarray(triangles)
        rad = np.asarray(thickness_radii, dtype=np.float64)
        if (
            isinstance(node_count, bool)
            or not isinstance(node_count, int)
            or node_count < 3
        ):
            raise ValueError("node_count must be an integer >= 3.")
        if (
            tris.ndim != 2
            or tris.shape[1] != 3
            or tris.shape[0] == 0
            or not np.issubdtype(tris.dtype, np.integer)
        ):
            raise TypeError("triangles must be a nonempty (T, 3) integer array.")
        tri_count = tris.shape[0]
        if (
            np.any(tris < 0)
            or np.any(tris >= node_count)
            or np.any(tris[:, 0] == tris[:, 1])
            or np.any(tris[:, 1] == tris[:, 2])
            or np.any(tris[:, 2] == tris[:, 0])
        ):
            raise ValueError("triangles must reference 3 distinct valid node indices.")
        if rad.ndim == 0:
            rad = np.full((tri_count,), float(rad), dtype=np.float64)
        if rad.shape != (tri_count,) or np.any(~np.isfinite(rad)) or np.any(rad <= 0.0):
            raise ValueError("thickness_radii must be finite and strictly positive.")
        mat = (
            np.zeros((tri_count,), dtype=np.int32)
            if material_ids is None
            else np.asarray(material_ids)
        )
        if (
            mat.shape != (tri_count,)
            or not np.issubdtype(mat.dtype, np.integer)
            or np.any(mat < 0)
        ):
            raise ValueError("material_ids must be nonnegative integers per triangle.")

        adjacency = _triangle_shared_edge_adjacency(tris)

        generated = canonical_fingerprint(
            {
                "kind": "pfacet-membrane-plan",
                "node_count": node_count,
                "values": array_tree_fingerprint(
                    {"triangles": tris, "thickness_radii": rad, "material_ids": mat}
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.triangles = jnp.asarray(tris, dtype=jnp.int32)
        self.thickness_radii = jnp.asarray(rad, dtype=jnp.float64)
        self.material_ids = jnp.asarray(mat, dtype=jnp.int32)
        self.shared_edge_adjacency = jnp.asarray(adjacency, dtype=jnp.bool_)
        self.node_count = node_count
        self.plan_id = identifier

    def initialize_history(self, sphere_count: int, /) -> PFacetTangentialHistory:
        if (
            isinstance(sphere_count, bool)
            or not isinstance(sphere_count, int)
            or sphere_count < 0
        ):
            raise ValueError("sphere_count must be a nonnegative integer.")
        return PFacetTangentialHistory(
            jnp.full((sphere_count,), -1, dtype=jnp.int32),
            jnp.zeros((sphere_count, 3), dtype=jnp.float64),
            jnp.zeros((sphere_count, 3), dtype=jnp.float64),
            jnp.zeros((sphere_count,), dtype=jnp.bool_),
        )

    def resolve_sphere_contacts(
        self,
        node_positions: ArrayLike,
        node_velocities: ArrayLike,
        sphere_positions: ArrayLike,
        sphere_velocities: ArrayLike,
        sphere_radii: ArrayLike,
        /,
        *,
        normal_stiffness: ArrayLike,
        tangential_stiffness: ArrayLike = 0.0,
        friction: ArrayLike = 0.0,
        damping: ArrayLike = 0.0,
        step_size: ArrayLike = 0.0,
        history: PFacetTangentialHistory | None = None,
    ) -> PFacetContactResult:
        """Project spheres onto PFacet triangles, distribute 3-node loads, and hand off history."""
        nodes_x = jnp.asarray(node_positions, dtype=jnp.float64)
        nodes_v = jnp.asarray(node_velocities, dtype=nodes_x.dtype)
        spheres_x = jnp.asarray(sphere_positions, dtype=nodes_x.dtype)
        spheres_v = jnp.asarray(sphere_velocities, dtype=nodes_x.dtype)
        spheres_r = jnp.asarray(sphere_radii, dtype=nodes_x.dtype)
        if nodes_x.shape != (self.node_count, 3) or nodes_v.shape != nodes_x.shape:
            raise ValueError(
                "node_positions and node_velocities must have shape (node_count, 3)."
            )
        if (
            spheres_x.ndim != 2
            or spheres_x.shape[1] != 3
            or spheres_v.shape != spheres_x.shape
            or spheres_r.shape != (spheres_x.shape[0],)
        ):
            raise ValueError("Sphere position/velocity/radius shapes are incompatible.")
        p_count = spheres_x.shape[0]
        hist = self.initialize_history(p_count) if history is None else history

        v0 = nodes_x[self.triangles[:, 0]]
        v1 = nodes_x[self.triangles[:, 1]]
        v2 = nodes_x[self.triangles[:, 2]]

        def project_one_sphere(p: Array) -> tuple[Array, Array]:
            return jax.vmap(lambda a, b, c: _closest_point_on_triangle(p, a, b, c))(
                v0, v1, v2
            )

        x_virt_all, bary_all = jax.vmap(project_one_sphere)(
            spheres_x
        )  # (P, T, 3), (P, T, 3)
        diff_all = spheres_x[:, None, :] - x_virt_all
        dist_all = _safe_norm(diff_all, axis=-1)
        gap_all = dist_all - (spheres_r[:, None] + self.thickness_radii[None, :])
        overlap_all = jnp.maximum(-gap_all, 0.0)

        best_tri = jnp.argmin(gap_all, axis=-1).astype(jnp.int32)
        rows = jnp.arange(p_count, dtype=jnp.int32)
        best_xv = x_virt_all[rows, best_tri]
        best_w = bary_all[rows, best_tri]
        best_diff = diff_all[rows, best_tri]
        best_dist = dist_all[rows, best_tri]
        best_overlap = overlap_all[rows, best_tri]
        active = best_overlap > 0.0

        nonzero_dist = best_dist > 1.0e-14
        normal = jnp.where(
            nonzero_dist[:, None],
            best_diff / jnp.where(nonzero_dist, best_dist, 1.0)[:, None],
            jnp.asarray([0.0, 0.0, 1.0], dtype=nodes_x.dtype)[None, :],
        )
        tri_nodes = self.triangles[best_tri]  # (P, 3)
        v_virt = (
            best_w[:, 0:1] * nodes_v[tri_nodes[:, 0]]
            + best_w[:, 1:2] * nodes_v[tri_nodes[:, 1]]
            + best_w[:, 2:3] * nodes_v[tri_nodes[:, 2]]
        )
        rel_vel = spheres_v - v_virt
        contact_point = best_xv + self.thickness_radii[best_tri, None] * normal

        sphere_force, u_t_next, handed_off, _ = _tangential_handoff_step(
            normal,
            best_overlap,
            rel_vel,
            active,
            best_tri,
            hist.active,
            hist.active_triangle,
            hist.tangential_displacement,
            self.shared_edge_adjacency,
            normal_stiffness=normal_stiffness,
            tangential_stiffness=tangential_stiffness,
            friction=friction,
            damping=damping,
            step_size=step_size,
        )
        node_force = jnp.zeros_like(nodes_x)
        node_force = node_force.at[tri_nodes[:, 0]].add(-best_w[:, 0:1] * sphere_force)
        node_force = node_force.at[tri_nodes[:, 1]].add(-best_w[:, 1:2] * sphere_force)
        node_force = node_force.at[tri_nodes[:, 2]].add(-best_w[:, 2:3] * sphere_force)

        next_history = PFacetTangentialHistory(
            jnp.where(active, best_tri, -1),
            u_t_next,
            jnp.where(active[:, None], normal, 0.0),
            active,
        )
        return PFacetContactResult(
            sphere_force,
            node_force,
            contact_point,
            normal,
            best_overlap,
            best_w,
            jnp.where(active, best_tri, -1),
            active,
            handed_off,
            next_history,
        )


@final
class DeformableMembraneEvaluation(StrictModule):
    """Stretching, Bridson/Tamstorf dihedral bending, and enclosed pressure loads."""

    total_force: Array
    stretch_force: Array
    bending_force: Array
    pressure_force: Array
    stretch_energy: Array
    bending_energy: Array
    enclosed_volume: Array
    dihedral_angles: Array


def _extract_membrane_topology(
    vertices: np.ndarray,
    triangles: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique edges, rest lengths, interior oriented hinges, rest angles, and weights."""
    edge_set: set[tuple[int, int]] = set()
    directed_opposite: dict[tuple[int, int], tuple[int, float]] = {}
    hinges: list[tuple[int, int, int, int]] = []
    hinge_weights: list[float] = []

    for tri in triangles:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        area = 0.5 * float(
            np.linalg.norm(
                np.cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
            )
        )
        if area <= 0.0:
            raise ValueError("Deformable membrane mesh contains a degenerate triangle.")
        for a, b, opp in ((i0, i1, i2), (i1, i2, i0), (i2, i0, i1)):
            edge_set.add((min(a, b), max(a, b)))
            if (b, a) in directed_opposite:
                opp_other, area_other = directed_opposite[(b, a)]
                # Face 1 = (a, b, opp), Face 2 = (b, a, opp_other).
                # With shared edge e = x_b - x_a:
                # n1 = (x_b - x_a) x (x_opp - x_a), n2 = (x_opp_other - x_a) x (x_b - x_a).
                length = float(np.linalg.norm(vertices[b] - vertices[a]))
                hinges.append((a, b, opp, opp_other))
                hinge_weights.append(3.0 * length * length / (area + area_other))
            else:
                directed_opposite[(a, b)] = (opp, area)

    edges = np.asarray(sorted(edge_set), dtype=np.int32)
    rest_lengths = np.linalg.norm(
        vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=-1
    ).astype(np.float64)

    if hinges:
        hinge_arr = np.asarray(hinges, dtype=np.int32)
        weight_arr = np.asarray(hinge_weights, dtype=np.float64)
        x0 = vertices[hinge_arr[:, 0]]
        x1 = vertices[hinge_arr[:, 1]]
        x2 = vertices[hinge_arr[:, 2]]
        x3 = vertices[hinge_arr[:, 3]]
        e = x1 - x0
        e_hat = e / np.linalg.norm(e, axis=-1, keepdims=True)
        n1 = np.cross(e, x2 - x0)
        n2 = np.cross(x3 - x0, e)
        n1_hat = n1 / np.linalg.norm(n1, axis=-1, keepdims=True)
        n2_hat = n2 / np.linalg.norm(n2, axis=-1, keepdims=True)
        sin_theta = np.sum(np.cross(n1_hat, n2_hat) * e_hat, axis=-1)
        cos_theta = np.sum(n1_hat * n2_hat, axis=-1)
        rest_angles = np.arctan2(sin_theta, cos_theta).astype(np.float64)
    else:
        hinge_arr = np.zeros((0, 4), dtype=np.int32)
        weight_arr = np.zeros((0,), dtype=np.float64)
        rest_angles = np.zeros((0,), dtype=np.float64)

    return edges, rest_lengths, hinge_arr, rest_angles, weight_arr


@final
class DeformableDEMMembranePlan(StrictModule, NonTrainableState):
    """Triangulated flexible DEM membrane with stretching, dihedral bending, and pressure."""

    rest_vertices: Array
    triangles: Array
    edges: Array
    rest_edge_lengths: Array
    hinges: Array
    rest_dihedral_angles: Array
    hinge_geometric_weights: Array
    stretch_stiffness: Array
    bending_stiffness: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        rest_vertices: ArrayLike,
        triangles: ArrayLike,
        /,
        *,
        stretch_stiffness: ArrayLike = 1.0e4,
        bending_stiffness: ArrayLike = 1.0e1,
        plan_id: str | None = None,
    ) -> None:
        verts = np.asarray(rest_vertices, dtype=np.float64)
        tris = np.asarray(triangles)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
            raise ValueError("rest_vertices must have shape (V>=3, 3).")
        if np.any(~np.isfinite(verts)):
            raise ValueError("rest_vertices must be finite.")
        if (
            tris.ndim != 2
            or tris.shape[1] != 3
            or tris.shape[0] == 0
            or not np.issubdtype(tris.dtype, np.integer)
            or np.any(tris < 0)
            or np.any(tris >= verts.shape[0])
        ):
            raise ValueError("triangles must be valid (T, 3) vertex index triples.")

        edges, rest_lengths, hinges, rest_angles, hinge_weights = (
            _extract_membrane_topology(verts, tris)
        )
        k_stretch = np.asarray(stretch_stiffness, dtype=np.float64)
        if k_stretch.ndim == 0:
            k_stretch = np.full((edges.shape[0],), float(k_stretch), dtype=np.float64)
        if (
            k_stretch.shape != (edges.shape[0],)
            or np.any(~np.isfinite(k_stretch))
            or np.any(k_stretch < 0.0)
        ):
            raise ValueError("stretch_stiffness must be finite and nonnegative per edge.")

        k_bend = np.asarray(bending_stiffness, dtype=np.float64)
        if k_bend.ndim == 0:
            k_bend = np.full((hinges.shape[0],), float(k_bend), dtype=np.float64)
        if (
            k_bend.shape != (hinges.shape[0],)
            or np.any(~np.isfinite(k_bend))
            or np.any(k_bend < 0.0)
        ):
            raise ValueError(
                "bending_stiffness must be finite and nonnegative per hinge."
            )

        generated = canonical_fingerprint(
            {
                "kind": "deformable-dem-membrane-plan",
                "values": array_tree_fingerprint(
                    {
                        "rest_vertices": verts,
                        "triangles": tris,
                        "edges": edges,
                        "hinges": hinges,
                        "stretch_stiffness": k_stretch,
                        "bending_stiffness": k_bend,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.rest_vertices = jnp.asarray(verts, dtype=jnp.float64)
        self.triangles = jnp.asarray(tris, dtype=jnp.int32)
        self.edges = jnp.asarray(edges, dtype=jnp.int32)
        self.rest_edge_lengths = jnp.asarray(rest_lengths, dtype=jnp.float64)
        self.hinges = jnp.asarray(hinges, dtype=jnp.int32)
        self.rest_dihedral_angles = jnp.asarray(rest_angles, dtype=jnp.float64)
        self.hinge_geometric_weights = jnp.asarray(hinge_weights, dtype=jnp.float64)
        self.stretch_stiffness = jnp.asarray(k_stretch, dtype=jnp.float64)
        self.bending_stiffness = jnp.asarray(k_bend, dtype=jnp.float64)
        self.plan_id = identifier

    def evaluate(
        self,
        vertices: ArrayLike,
        /,
        *,
        pressure: ArrayLike = 0.0,
        fluid_density: ArrayLike = 0.0,
        gravity: ArrayLike | None = None,
        reference_point: ArrayLike | None = None,
    ) -> DeformableMembraneEvaluation:
        """Evaluate stretching, Bridson/Tamstorf dihedral bending, and pressure loads."""
        x = jnp.asarray(vertices, dtype=self.rest_vertices.dtype)
        if x.shape != self.rest_vertices.shape:
            raise ValueError("vertices shape does not match rest_vertices.")
        dtype = x.dtype

        # 1. Edge stretching springs.
        e_vec = x[self.edges[:, 1]] - x[self.edges[:, 0]]
        e_len = _safe_norm(e_vec, axis=-1)
        e_dir = e_vec / jnp.where(e_len > 1.0e-30, e_len, 1.0)[:, None]
        stretch = e_len - self.rest_edge_lengths
        stretch_energy = 0.5 * jnp.sum(self.stretch_stiffness * stretch * stretch)
        edge_tension = (self.stretch_stiffness * stretch)[:, None] * e_dir
        stretch_force = jnp.zeros_like(x)
        stretch_force = stretch_force.at[self.edges[:, 0]].add(edge_tension)
        stretch_force = stretch_force.at[self.edges[:, 1]].add(-edge_tension)

        # 2. Exact Bridson/Tamstorf dihedral hinge bending (zero rigid-motion artifact).
        bending_force = jnp.zeros_like(x)
        if self.hinges.shape[0] > 0:
            x0 = x[self.hinges[:, 0]]
            x1 = x[self.hinges[:, 1]]
            x2 = x[self.hinges[:, 2]]
            x3 = x[self.hinges[:, 3]]
            e = x1 - x0
            e_norm = _safe_norm(e, axis=-1)
            safe_e = jnp.where(e_norm > 1.0e-30, e_norm, 1.0)
            e_hat = e / safe_e[:, None]
            n1 = jnp.cross(e, x2 - x0)
            n2 = jnp.cross(x3 - x0, e)
            n1_sq = jnp.sum(n1 * n1, axis=-1)
            n2_sq = jnp.sum(n2 * n2, axis=-1)
            n1_hat = n1 / jnp.sqrt(jnp.where(n1_sq > 1.0e-30, n1_sq, 1.0))[:, None]
            n2_hat = n2 / jnp.sqrt(jnp.where(n2_sq > 1.0e-30, n2_sq, 1.0))[:, None]
            sin_t = jnp.sum(jnp.cross(n1_hat, n2_hat) * e_hat, axis=-1)
            cos_t = jnp.sum(n1_hat * n2_hat, axis=-1)
            dihedral = jnp.arctan2(sin_t, cos_t)
            # Wrap angle difference smoothly onto (-pi, pi].
            d_theta = jnp.arctan2(
                jnp.sin(dihedral - self.rest_dihedral_angles),
                jnp.cos(dihedral - self.rest_dihedral_angles),
            )
            eff_k = self.bending_stiffness * self.hinge_geometric_weights
            bending_energy = 0.5 * jnp.sum(eff_k * d_theta * d_theta)
            torque_coeff = (
                -eff_k * d_theta
            )  # force = -dE/dx = (-eff_k * d_theta) * d(theta)/dx

            grad_x2 = -(e_norm / jnp.maximum(n1_sq, 1.0e-30))[:, None] * n1
            grad_x3 = -(e_norm / jnp.maximum(n2_sq, 1.0e-30))[:, None] * n2
            c01 = jnp.sum((x2 - x0) * e, axis=-1) / jnp.maximum(e_norm * e_norm, 1.0e-30)
            c02 = jnp.sum((x3 - x0) * e, axis=-1) / jnp.maximum(e_norm * e_norm, 1.0e-30)
            grad_x0 = (c01 - 1.0)[:, None] * grad_x2 + (c02 - 1.0)[:, None] * grad_x3
            grad_x1 = -c01[:, None] * grad_x2 - c02[:, None] * grad_x3

            bending_force = bending_force.at[self.hinges[:, 0]].add(
                torque_coeff[:, None] * grad_x0
            )
            bending_force = bending_force.at[self.hinges[:, 1]].add(
                torque_coeff[:, None] * grad_x1
            )
            bending_force = bending_force.at[self.hinges[:, 2]].add(
                torque_coeff[:, None] * grad_x2
            )
            bending_force = bending_force.at[self.hinges[:, 3]].add(
                torque_coeff[:, None] * grad_x3
            )
        else:
            dihedral = jnp.zeros((0,), dtype=dtype)
            bending_energy = jnp.asarray(0.0, dtype=dtype)

        # 3. Enclosed pneumatic / hydrostatic pressure load F_p = (p / 3) * A_face * n_face.
        v0 = x[self.triangles[:, 0]]
        v1 = x[self.triangles[:, 1]]
        v2 = x[self.triangles[:, 2]]
        area_vec = 0.5 * jnp.cross(v1 - v0, v2 - v0)  # A_face * n_face
        centroids = (v0 + v1 + v2) / 3.0
        p0 = jnp.asarray(pressure, dtype=dtype)
        rho = jnp.asarray(fluid_density, dtype=dtype)
        g_vec = (
            jnp.zeros((3,), dtype=dtype)
            if gravity is None
            else jnp.asarray(gravity, dtype=dtype)
        )
        ref = (
            jnp.zeros((3,), dtype=dtype)
            if reference_point is None
            else jnp.asarray(reference_point, dtype=dtype)
        )
        face_pressure = p0 + rho * contract("ti,i->t", centroids - ref[None, :], g_vec)
        vertex_load = (face_pressure / 3.0)[:, None] * area_vec
        pressure_force = jnp.zeros_like(x)
        pressure_force = pressure_force.at[self.triangles[:, 0]].add(vertex_load)
        pressure_force = pressure_force.at[self.triangles[:, 1]].add(vertex_load)
        pressure_force = pressure_force.at[self.triangles[:, 2]].add(vertex_load)

        enclosed_volume = jnp.sum(jnp.sum(v0 * jnp.cross(v1, v2), axis=-1)) / 6.0
        total_force = stretch_force + bending_force + pressure_force
        return DeformableMembraneEvaluation(
            total_force,
            stretch_force,
            bending_force,
            pressure_force,
            stretch_energy,
            bending_energy,
            enclosed_volume,
            dihedral,
        )


def _build_triangle_neighbors(triangles: np.ndarray, /) -> list[list[int]]:
    """Build edge-adjacency list over triangles."""
    tri_count = triangles.shape[0]
    edge_owners: dict[tuple[int, int], list[int]] = {}
    for idx, tri in enumerate(triangles):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            edge_owners.setdefault((min(a, b), max(a, b)), []).append(idx)
    neighbors: list[list[int]] = [[] for _ in range(tri_count)]
    for owners in edge_owners.values():
        for i in owners:
            for j in owners:
                if i != j:
                    neighbors[i].append(j)
    return neighbors


def _flood_fill_graph(
    neighbors: list[list[int]],
    allow_edge: Callable[[int, int], bool],
    /,
) -> tuple[np.ndarray, int]:
    """Flood-fill connected components under an edge acceptance predicate."""
    count = len(neighbors)
    labels = np.full((count,), -1, dtype=np.int32)
    counter = 0
    for start in range(count):
        if labels[start] != -1:
            continue
        queue: deque[int] = deque([start])
        labels[start] = counter
        while queue:
            curr = queue.popleft()
            for nxt in neighbors[curr]:
                if labels[nxt] == -1 and allow_edge(curr, nxt):
                    labels[nxt] = counter
                    queue.append(nxt)
        counter += 1
    return labels, counter


def _flood_fill_patches_and_islands(
    triangles: np.ndarray,
    normals: np.ndarray,
    cos_threshold: float,
    /,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Group edge-adjacent triangles into coplanar/convex patches and mesh islands."""
    neighbors = _build_triangle_neighbors(triangles)
    island_ids, _ = _flood_fill_graph(neighbors, lambda _a, _b: True)
    patch_ids, patch_count = _flood_fill_graph(
        neighbors,
        lambda a, b: float(np.dot(normals[a], normals[b])) >= cos_threshold,
    )
    return patch_ids, island_ids, patch_count


@final
class PatchReducedContactResult(StrictModule):
    """Two-pass convex-patch reduced sphere-triangle contacts."""

    active_mask: Array
    triangle_indices: Array
    barycentric_weights: Array
    contact_points: Array
    normals: Array
    overlaps: Array
    raw_contact_count: Array
    reduced_contact_count: Array


@final
class ArchardWearState(StrictModule):
    """Volume-conserving Archard wear vertex displacement and cumulative ledger."""

    vertices: Array
    vertex_wear_volume: Array
    vertex_wear_depth: Array
    cumulative_wear_volume: Array
    step_wear_volume: Array
    conservation_error: Array


@final
class PatchReducedTriangleContactPlan(StrictModule, NonTrainableState):
    """Two-pass convex-patch triangle contact reduction with volume-conserving Archard wear."""

    vertices: Array
    triangles: Array
    triangle_normals: Array
    triangle_areas: Array
    vertex_normals: Array
    vertex_areas: Array
    patch_ids: Array
    island_ids: Array
    patch_count: int = eqx.field(static=True)
    coplanar_angle_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        vertices: ArrayLike,
        triangles: ArrayLike,
        /,
        *,
        coplanar_angle_tolerance: float = 0.05,
        plan_id: str | None = None,
    ) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(triangles)
        tol = float(coplanar_angle_tolerance)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
            raise ValueError("vertices must have shape (V>=3, 3).")
        if np.any(~np.isfinite(verts)):
            raise ValueError("vertices must be finite.")
        if (
            tris.ndim != 2
            or tris.shape[1] != 3
            or tris.shape[0] == 0
            or not np.issubdtype(tris.dtype, np.integer)
            or np.any(tris < 0)
            or np.any(tris >= verts.shape[0])
        ):
            raise ValueError("triangles must be valid (T, 3) integer indices.")
        if not np.isfinite(tol) or tol < 0.0 or tol >= math.pi:
            raise ValueError("coplanar_angle_tolerance must be in [0, pi).")

        cross = np.cross(
            verts[tris[:, 1]] - verts[tris[:, 0]],
            verts[tris[:, 2]] - verts[tris[:, 0]],
        )
        double_areas = np.linalg.norm(cross, axis=-1)
        if np.any(double_areas <= 0.0):
            raise ValueError("Triangle mesh contains a degenerate face.")
        tri_areas = 0.5 * double_areas
        tri_normals = cross / double_areas[:, None]

        vertex_areas = np.zeros((verts.shape[0],), dtype=np.float64)
        vertex_normal_sum = np.zeros((verts.shape[0], 3), dtype=np.float64)
        for t_idx, tri in enumerate(tris):
            for v_idx in tri:
                vertex_areas[int(v_idx)] += tri_areas[t_idx] / 3.0
                vertex_normal_sum[int(v_idx)] += tri_areas[t_idx] * tri_normals[t_idx]
        vn_norms = np.linalg.norm(vertex_normal_sum, axis=-1, keepdims=True)
        vertex_normals = np.where(
            vn_norms > 0.0,
            vertex_normal_sum / np.where(vn_norms > 0.0, vn_norms, 1.0),
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        )
        patch_ids, island_ids, patch_count = _flood_fill_patches_and_islands(
            tris, tri_normals, math.cos(tol)
        )

        generated = canonical_fingerprint(
            {
                "kind": "patch-reduced-triangle-contact-plan",
                "coplanar_angle_tolerance": tol,
                "values": array_tree_fingerprint(
                    {
                        "vertices": verts,
                        "triangles": tris,
                        "patch_ids": patch_ids,
                        "island_ids": island_ids,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.vertices = jnp.asarray(verts, dtype=jnp.float64)
        self.triangles = jnp.asarray(tris, dtype=jnp.int32)
        self.triangle_normals = jnp.asarray(tri_normals, dtype=jnp.float64)
        self.triangle_areas = jnp.asarray(tri_areas, dtype=jnp.float64)
        self.vertex_normals = jnp.asarray(vertex_normals, dtype=jnp.float64)
        self.vertex_areas = jnp.asarray(vertex_areas, dtype=jnp.float64)
        self.patch_ids = jnp.asarray(patch_ids, dtype=jnp.int32)
        self.island_ids = jnp.asarray(island_ids, dtype=jnp.int32)
        self.patch_count = patch_count
        self.coplanar_angle_tolerance = tol
        self.plan_id = identifier

    def reduce_contacts(
        self,
        sphere_positions: ArrayLike,
        sphere_radii: ArrayLike,
        /,
        *,
        vertices: ArrayLike | None = None,
    ) -> PatchReducedContactResult:
        """Two-pass convex-patch reduction eliminating multi-triangle double-counting."""
        verts = (
            self.vertices
            if vertices is None
            else jnp.asarray(vertices, dtype=self.vertices.dtype)
        )
        spheres_x = jnp.asarray(sphere_positions, dtype=verts.dtype)
        spheres_r = jnp.asarray(sphere_radii, dtype=verts.dtype)
        if verts.shape != self.vertices.shape:
            raise ValueError("vertices shape does not match plan vertices.")
        if (
            spheres_x.ndim != 2
            or spheres_x.shape[1] != 3
            or spheres_r.shape != (spheres_x.shape[0],)
        ):
            raise ValueError(
                "sphere_positions must have shape (P, 3) and sphere_radii (P,)."
            )

        v0 = verts[self.triangles[:, 0]]
        v1 = verts[self.triangles[:, 1]]
        v2 = verts[self.triangles[:, 2]]
        face_cross = jnp.cross(v1 - v0, v2 - v0)
        face_cross_norm = _safe_norm(face_cross, axis=-1, keepdims=True)
        face_unit = face_cross / jnp.where(
            face_cross_norm > 1.0e-30, face_cross_norm, 1.0
        )

        # Pass 1: evaluate all sphere-triangle overlaps and face-interior preference scores.
        def eval_sphere(
            p: Array, r: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
            closest, bary = jax.vmap(
                lambda a, b, c: _closest_point_on_triangle(p, a, b, c)
            )(v0, v1, v2)
            diff = p[None, :] - closest
            dist = _safe_norm(diff, axis=-1)
            overlap = jnp.maximum(r - dist, 0.0)
            active = overlap > 0.0
            nonzero_dist = dist > 1.0e-14
            normals = jnp.where(
                nonzero_dist[:, None],
                diff / jnp.where(nonzero_dist, dist, 1.0)[:, None],
                face_unit,
            )
            # Face-interior contacts get a tiny tie-breaker bonus over edge/vertex contacts.
            is_interior = jnp.all(bary > 1.0e-9, axis=-1)
            score = jnp.where(
                active, overlap + jnp.where(is_interior, 1.0e-12, 0.0), -1.0
            )
            raw_count = jnp.sum(active, dtype=jnp.int32)

            # Pass 2: select at most ONE deepest representative contact per coplanar/convex patch.
            patch_range = jnp.arange(self.patch_count, dtype=jnp.int32)

            def select_patch(
                patch_id: Array,
            ) -> tuple[Array, Array, Array, Array, Array, Array]:
                in_patch = active & (self.patch_ids == patch_id)
                patch_score = jnp.where(in_patch, score, -jnp.inf)
                best_t = jnp.argmax(patch_score).astype(jnp.int32)
                has_contact = jnp.any(in_patch)
                return (
                    has_contact,
                    jnp.where(has_contact, best_t, -1),
                    jnp.where(has_contact, bary[best_t], 0.0),
                    jnp.where(has_contact, closest[best_t], 0.0),
                    jnp.where(has_contact, normals[best_t], 0.0),
                    jnp.where(has_contact, overlap[best_t], 0.0),
                )

            p_active, p_tri, p_bary, p_pt, p_norm, p_ov = jax.vmap(select_patch)(
                patch_range
            )
            reduced_count = jnp.sum(p_active, dtype=jnp.int32)
            return p_active, p_tri, p_bary, p_pt, p_norm, p_ov, raw_count, reduced_count

        (
            active_mask,
            tri_indices,
            bary_weights,
            contact_points,
            normals,
            overlaps,
            raw_count,
            reduced_count,
        ) = jax.vmap(eval_sphere)(spheres_x, spheres_r)
        return PatchReducedContactResult(
            active_mask,
            tri_indices,
            bary_weights,
            contact_points,
            normals,
            overlaps,
            raw_count,
            reduced_count,
        )

    def initialize_wear_state(self) -> ArchardWearState:
        """Create zero-wear ledger on reference mesh vertices."""
        dtype = self.vertices.dtype
        v_count = self.vertices.shape[0]
        return ArchardWearState(
            self.vertices,
            jnp.zeros((v_count,), dtype=dtype),
            jnp.zeros((v_count,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
        )

    def apply_archard_wear(
        self,
        wear_state: ArchardWearState,
        triangle_indices: ArrayLike,
        barycentric_weights: ArrayLike,
        normal_force_magnitudes: ArrayLike,
        slip_speeds: ArrayLike,
        step_size: ArrayLike,
        /,
        *,
        wear_coefficient: ArrayLike,
        hardness: ArrayLike,
        active_mask: ArrayLike | None = None,
    ) -> ArchardWearState:
        """Conservatively distribute Archard wear volume across triangle vertices."""
        dtype = wear_state.vertices.dtype
        if isinstance(wear_coefficient, (int, float, np.number)) and (
            not np.isfinite(float(wear_coefficient)) or float(wear_coefficient) < 0.0
        ):
            raise ValueError("wear_coefficient>=0 and hardness>0 must be finite.")
        if isinstance(hardness, (int, float, np.number)) and (
            not np.isfinite(float(hardness)) or float(hardness) <= 0.0
        ):
            raise ValueError("wear_coefficient>=0 and hardness>0 must be finite.")
        k_wear = jnp.asarray(wear_coefficient, dtype=dtype)
        hard = jnp.asarray(hardness, dtype=dtype)
        tris = jnp.asarray(triangle_indices, dtype=jnp.int32).reshape((-1,))
        bary = jnp.asarray(barycentric_weights, dtype=dtype).reshape((-1, 3))
        fn = jnp.asarray(normal_force_magnitudes, dtype=dtype).reshape((-1,))
        v_slip = jnp.asarray(slip_speeds, dtype=dtype).reshape((-1,))
        dt = jnp.asarray(step_size, dtype=dtype)
        if active_mask is None:
            active = tris >= 0
        else:
            active = jnp.asarray(active_mask, dtype=jnp.bool_).reshape((-1,)) & (
                tris >= 0
            )

        # Normalize barycentric weights defensively to guarantee exact partition of unity.
        bary_sum = jnp.sum(bary, axis=-1, keepdims=True)
        unit_bary = bary / jnp.maximum(bary_sum, 1.0e-30)
        delta_v = jnp.where(
            active,
            (k_wear / hard) * jnp.maximum(fn, 0.0) * jnp.maximum(v_slip, 0.0) * dt,
            0.0,
        )
        safe_tris = jnp.maximum(tris, 0)
        tri_verts = self.triangles[safe_tris]  # (C, 3)

        step_vertex_vol = jnp.zeros_like(wear_state.vertex_wear_volume)
        step_vertex_vol = step_vertex_vol.at[tri_verts[:, 0]].add(
            unit_bary[:, 0] * delta_v
        )
        step_vertex_vol = step_vertex_vol.at[tri_verts[:, 1]].add(
            unit_bary[:, 1] * delta_v
        )
        step_vertex_vol = step_vertex_vol.at[tri_verts[:, 2]].add(
            unit_bary[:, 2] * delta_v
        )

        safe_areas = jnp.maximum(self.vertex_areas, 1.0e-30)
        step_depth = jnp.where(self.vertex_areas > 0.0, step_vertex_vol / safe_areas, 0.0)
        new_vertices = wear_state.vertices - step_depth[:, None] * self.vertex_normals
        new_vertex_vol = wear_state.vertex_wear_volume + step_vertex_vol
        new_vertex_depth = wear_state.vertex_wear_depth + step_depth
        step_total = jnp.sum(delta_v)
        new_cumulative = wear_state.cumulative_wear_volume + step_total
        conservation_err = jnp.abs(jnp.sum(new_vertex_vol) - new_cumulative)
        return ArchardWearState(
            new_vertices,
            new_vertex_vol,
            new_vertex_depth,
            new_cumulative,
            step_total,
            conservation_err,
        )


@final
class AnalyticBarrierContactResult(StrictModule):
    """Exact analytic industrial barrier contact point, normal, gap, and surface velocity."""

    contact_point: Array
    normal: Array
    gap: Array
    overlap: Array
    surface_velocity: Array
    converged: Array
    active: Array


@final
class AxisymmetricRevolutionBarrierPlan(StrictModule, NonTrainableState):
    """Smooth analytic surface of revolution ``(r(z), z)`` for silos/hoppers/cyclones/mills."""

    radius_profile: Callable[[Array], Array]
    axis_origin: Array
    frame_e1: Array
    frame_e2: Array
    axis_direction: Array
    z_min: float = eqx.field(static=True)
    z_max: float = eqx.field(static=True)
    inward_normal: bool = eqx.field(static=True)
    root_plan: LocalRootPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        radius_profile: Callable[[Array], Array],
        z_min: float,
        z_max: float,
        /,
        *,
        axis_origin: ArrayLike | None = None,
        axis_direction: ArrayLike | None = None,
        inward_normal: bool = True,
        root_plan: LocalRootPlan | None = None,
        plan_id: str,
    ) -> None:
        if not callable(radius_profile):
            raise TypeError("radius_profile must be callable.")
        z0 = float(z_min)
        z1 = float(z_max)
        if not np.isfinite(z0) or not np.isfinite(z1) or z1 <= z0:
            raise ValueError("z_min and z_max must be finite with z_max > z_min.")
        origin = (
            np.zeros((3,), dtype=np.float64)
            if axis_origin is None
            else np.asarray(axis_origin, dtype=np.float64)
        )
        direction = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if axis_direction is None
            else np.asarray(axis_direction, dtype=np.float64)
        )
        if origin.shape != (3,) or direction.shape != (3,):
            raise ValueError("axis_origin and axis_direction must be 3-D vectors.")
        if (
            np.any(~np.isfinite(origin))
            or np.any(~np.isfinite(direction))
            or np.linalg.norm(direction) <= 0.0
        ):
            raise ValueError("axis_origin and axis_direction must be finite and nonzero.")
        if not isinstance(inward_normal, bool):
            raise TypeError("inward_normal must be a bool.")
        e1, e2, e3 = _orthonormal_frame_from_axis(direction)
        root = (
            LocalRootPlan(
                maximum_steps=25,
                tolerance=1.0e-12,
                minimum_derivative=1.0e-14,
                plan_id=f"axisymmetric-barrier:{plan_id}",
            )
            if root_plan is None
            else root_plan
        )
        if not isinstance(root, LocalRootPlan):
            raise TypeError("root_plan must be a LocalRootPlan.")
        identifier = str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.radius_profile = radius_profile
        self.axis_origin = jnp.asarray(origin, dtype=jnp.float64)
        self.frame_e1 = jnp.asarray(e1, dtype=jnp.float64)
        self.frame_e2 = jnp.asarray(e2, dtype=jnp.float64)
        self.axis_direction = jnp.asarray(e3, dtype=jnp.float64)
        self.z_min = z0
        self.z_max = z1
        self.inward_normal = inward_normal
        self.root_plan = root
        self.plan_id = canonical_fingerprint(
            {
                "kind": "axisymmetric-revolution-barrier-plan",
                "declared_id": identifier,
                "z_min": z0,
                "z_max": z1,
                "inward_normal": inward_normal,
                "root_plan": root.plan_id,
                "axis": array_tree_fingerprint({"origin": origin, "direction": e3}),
            }
        )

    def evaluate_sphere_contacts(
        self,
        sphere_positions: ArrayLike,
        sphere_radii: ArrayLike,
        /,
        *,
        angular_velocity: ArrayLike = 0.0,
    ) -> AnalyticBarrierContactResult:
        """Compute O(1) closest-point contacts onto the smooth revolution surface."""
        positions = jnp.asarray(sphere_positions, dtype=jnp.float64)
        radii = jnp.asarray(sphere_radii, dtype=positions.dtype)
        omega = jnp.asarray(angular_velocity, dtype=positions.dtype)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or radii.shape != (positions.shape[0],)
        ):
            raise ValueError(
                "sphere_positions must have shape (P, 3) and sphere_radii (P,)."
            )
        dtype = positions.dtype
        dr_dz = jax.grad(self.radius_profile)
        sign = jnp.asarray(-1.0 if self.inward_normal else 1.0, dtype=dtype)

        def eval_one(
            p: Array, rad: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            rel = p - self.axis_origin
            z_p = jnp.dot(rel, self.axis_direction)
            x1 = jnp.dot(rel, self.frame_e1)
            x2 = jnp.dot(rel, self.frame_e2)
            rho = _safe_sqrt(x1 * x1 + x2 * x2)
            e_rho = jnp.where(
                rho > 1.0e-14,
                (x1 * self.frame_e1 + x2 * self.frame_e2)
                / jnp.where(rho > 1.0e-14, rho, 1.0),
                self.frame_e1,
            )

            def stationarity(z: Array) -> Array:
                return (self.radius_profile(z) - rho) * dr_dz(z) + (z - z_p)

            z_seed = jnp.clip(z_p, self.z_min, self.z_max)
            z_root, diag = self.root_plan.solve_with_diagnostics(stationarity, z_seed)
            z_int = jnp.clip(z_root, self.z_min, self.z_max)
            candidates = jnp.asarray([z_int, self.z_min, self.z_max], dtype=dtype)
            r_cands = jax.vmap(self.radius_profile)(candidates)
            dist_sq = (r_cands - rho) ** 2 + (candidates - z_p) ** 2
            best_idx = jnp.argmin(dist_sq)
            z_star = candidates[best_idx]
            r_star = r_cands[best_idx]
            slope = dr_dz(z_star)

            z_clamped_low = (best_idx == 1) | ((best_idx == 0) & (z_root <= self.z_min))
            z_clamped_high = (best_idx == 2) | ((best_idx == 0) & (z_root >= self.z_max))
            at_endpoint = z_clamped_low | z_clamped_high

            contact_pt = self.axis_origin + r_star * e_rho + z_star * self.axis_direction
            inv_norm = 1.0 / jnp.sqrt(1.0 + slope * slope)
            # Inward normal points toward axis: (-1, slope) / sqrt(1 + slope^2).
            n_rho = sign * inv_norm
            n_z = -sign * slope * inv_norm
            surf_normal = n_rho * e_rho + n_z * self.axis_direction
            meridian_tangent = (slope * e_rho + self.axis_direction) * inv_norm

            diff = p - contact_pt
            euclid_dist = _safe_norm(diff)
            tangential = jnp.dot(diff, meridian_tangent)
            at_boundary = (z_clamped_low & (tangential < 0.0)) | (
                z_clamped_high & (tangential > 0.0)
            )
            nonzero_dist = euclid_dist > 1.0e-14
            boundary_normal = jnp.where(
                nonzero_dist,
                diff / jnp.where(nonzero_dist, euclid_dist, 1.0),
                surf_normal,
            )
            normal = jnp.where(at_boundary, boundary_normal, surf_normal)
            signed_dist = jnp.where(at_boundary, euclid_dist, jnp.dot(diff, surf_normal))
            gap = signed_dist - rad
            overlap = jnp.maximum(-gap, 0.0)
            surface_vel = omega * jnp.cross(
                self.axis_direction, contact_pt - self.axis_origin
            )
            converged = (diag.converged | at_endpoint) & jnp.isfinite(gap)
            active = overlap > 0.0
            return contact_pt, normal, gap, overlap, surface_vel, converged, active

        pt, normal, gap, overlap, vel, conv, active = jax.vmap(eval_one)(positions, radii)
        return AnalyticBarrierContactResult(pt, normal, gap, overlap, vel, conv, active)


@final
class HelicalScrewBarrierPlan(StrictModule, NonTrainableState):
    """Analytic rotating Archimedes screw / auger blade barrier with hub cylinder."""

    axis_origin: Array
    frame_e1: Array
    frame_e2: Array
    axis_direction: Array
    pitch: float = eqx.field(static=True)
    hub_radius: float = eqx.field(static=True)
    outer_radius: float = eqx.field(static=True)
    z_min: float = eqx.field(static=True)
    z_max: float = eqx.field(static=True)
    blade_half_thickness: float = eqx.field(static=True)
    angular_velocity: float = eqx.field(static=True)
    initial_phase: float = eqx.field(static=True)
    handedness: int = eqx.field(static=True)
    root_plan: LocalRootPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        pitch: float,
        hub_radius: float,
        outer_radius: float,
        z_min: float,
        z_max: float,
        /,
        *,
        blade_half_thickness: float = 0.0,
        angular_velocity: float = 0.0,
        initial_phase: float = 0.0,
        handedness: int = 1,
        axis_origin: ArrayLike | None = None,
        axis_direction: ArrayLike | None = None,
        root_plan: LocalRootPlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        p_val = float(pitch)
        r_hub = float(hub_radius)
        r_out = float(outer_radius)
        z0 = float(z_min)
        z1 = float(z_max)
        h_blade = float(blade_half_thickness)
        omega = float(angular_velocity)
        phase0 = float(initial_phase)
        if (
            not np.isfinite(p_val)
            or p_val <= 0.0
            or not np.isfinite(r_hub)
            or r_hub < 0.0
            or not np.isfinite(r_out)
            or r_out <= r_hub
            or not np.isfinite(z0)
            or not np.isfinite(z1)
            or z1 <= z0
            or not np.isfinite(h_blade)
            or h_blade < 0.0
            or not np.isfinite(omega)
            or not np.isfinite(phase0)
        ):
            raise ValueError(
                "Helical screw geometric or kinematic parameters are invalid."
            )
        if handedness not in (-1, 1):
            raise ValueError("handedness must be +1 (right-hand) or -1 (left-hand).")
        origin = (
            np.zeros((3,), dtype=np.float64)
            if axis_origin is None
            else np.asarray(axis_origin, dtype=np.float64)
        )
        direction = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if axis_direction is None
            else np.asarray(axis_direction, dtype=np.float64)
        )
        if (
            origin.shape != (3,)
            or direction.shape != (3,)
            or np.linalg.norm(direction) <= 0.0
        ):
            raise ValueError(
                "axis_origin and axis_direction must be finite nonzero 3-vectors."
            )
        e1, e2, e3 = _orthonormal_frame_from_axis(direction)
        root = (
            LocalRootPlan(
                maximum_steps=25,
                tolerance=1.0e-12,
                minimum_derivative=1.0e-14,
                plan_id="helical-screw-closest-point",
            )
            if root_plan is None
            else root_plan
        )
        if not isinstance(root, LocalRootPlan):
            raise TypeError("root_plan must be a LocalRootPlan.")
        generated = canonical_fingerprint(
            {
                "kind": "helical-screw-barrier-plan",
                "pitch": p_val,
                "hub_radius": r_hub,
                "outer_radius": r_out,
                "z_min": z0,
                "z_max": z1,
                "blade_half_thickness": h_blade,
                "angular_velocity": omega,
                "initial_phase": phase0,
                "handedness": handedness,
                "root_plan": root.plan_id,
                "axis": array_tree_fingerprint({"origin": origin, "direction": e3}),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.axis_origin = jnp.asarray(origin, dtype=jnp.float64)
        self.frame_e1 = jnp.asarray(e1, dtype=jnp.float64)
        self.frame_e2 = jnp.asarray(e2, dtype=jnp.float64)
        self.axis_direction = jnp.asarray(e3, dtype=jnp.float64)
        self.pitch = p_val
        self.hub_radius = r_hub
        self.outer_radius = r_out
        self.z_min = z0
        self.z_max = z1
        self.blade_half_thickness = h_blade
        self.angular_velocity = omega
        self.initial_phase = phase0
        self.handedness = handedness
        self.root_plan = root
        self.plan_id = identifier

    def evaluate_sphere_contacts(
        self,
        sphere_positions: ArrayLike,
        sphere_radii: ArrayLike,
        time: ArrayLike,
        /,
    ) -> AnalyticBarrierContactResult:
        """Evaluate analytic closest point on the rotating helicoid blade and central hub."""
        positions = jnp.asarray(sphere_positions, dtype=jnp.float64)
        radii = jnp.asarray(sphere_radii, dtype=positions.dtype)
        t_val = jnp.asarray(time, dtype=positions.dtype)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or radii.shape != (positions.shape[0],)
        ):
            raise ValueError(
                "sphere_positions must have shape (P, 3) and sphere_radii (P,)."
            )
        dtype = positions.dtype
        b = jnp.asarray(self.pitch / (2.0 * math.pi), dtype=dtype)
        hand = jnp.asarray(self.handedness, dtype=dtype)
        phase_shift = (
            jnp.asarray(self.initial_phase, dtype=dtype)
            + jnp.asarray(self.angular_velocity, dtype=dtype) * t_val
        )
        phi_min = jnp.asarray(self.z_min, dtype=dtype) / b
        phi_max = jnp.asarray(self.z_max, dtype=dtype) / b

        def eval_one(
            p: Array, rad: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            rel = p - self.axis_origin
            z_p = jnp.dot(rel, self.axis_direction)
            x1 = jnp.dot(rel, self.frame_e1)
            x2 = jnp.dot(rel, self.frame_e2)
            rho = _safe_sqrt(x1 * x1 + x2 * x2)
            x1_safe = jnp.where(rho > 0.0, x1, 1.0)
            x2_safe = jnp.where(rho > 0.0, x2, 0.0)
            theta_p = jnp.arctan2(x2_safe, x1_safe)
            psi_p = hand * (theta_p - phase_shift)
            turn0 = jnp.round((z_p / b - psi_p) / (2.0 * jnp.pi))
            seeds = psi_p + 2.0 * jnp.pi * (
                turn0 + jnp.asarray([-1.0, 0.0, 1.0], dtype=dtype)
            )

            def solve_turn(phi_seed: Array) -> tuple[Array, Array, Array, Array]:
                def stationarity(phi: Array) -> Array:
                    d_ang = phi - psi_p
                    r_opt = jnp.clip(
                        rho * jnp.cos(d_ang), self.hub_radius, self.outer_radius
                    )
                    return rho * r_opt * jnp.sin(d_ang) + b * (b * phi - z_p)

                phi_root, diag = self.root_plan.solve_with_diagnostics(
                    stationarity, jnp.clip(phi_seed, phi_min, phi_max)
                )
                phi_c = jnp.clip(phi_root, phi_min, phi_max)
                r_c = jnp.clip(
                    rho * jnp.cos(phi_c - psi_p), self.hub_radius, self.outer_radius
                )
                alpha = hand * phi_c + phase_shift
                pt = (
                    self.axis_origin
                    + r_c
                    * (jnp.cos(alpha) * self.frame_e1 + jnp.sin(alpha) * self.frame_e2)
                    + (b * phi_c) * self.axis_direction
                )
                dist_sq = jnp.sum((p - pt) ** 2)
                return pt, dist_sq, phi_c, diag.converged

            cand_pts, cand_d2, cand_phis, cand_conv = jax.vmap(solve_turn)(seeds)
            best_idx = jnp.argmin(cand_d2)
            blade_pt = cand_pts[best_idx]
            blade_phi = cand_phis[best_idx]
            blade_conv = cand_conv[best_idx]
            blade_diff = p - blade_pt
            blade_dist = _safe_norm(blade_diff)
            blade_gap = blade_dist - (rad + self.blade_half_thickness)

            alpha_b = hand * blade_phi + phase_shift
            r_b = jnp.clip(
                rho * jnp.cos(blade_phi - psi_p), self.hub_radius, self.outer_radius
            )
            # Exact analytic surface normal S_r x S_phi when dist is tiny.
            surf_tan_r = (
                jnp.cos(alpha_b) * self.frame_e1 + jnp.sin(alpha_b) * self.frame_e2
            )
            surf_tan_phi = (
                hand
                * r_b
                * (-jnp.sin(alpha_b) * self.frame_e1 + jnp.cos(alpha_b) * self.frame_e2)
                + b * self.axis_direction
            )
            surf_n = jnp.cross(surf_tan_r, surf_tan_phi)
            surf_n_norm = _safe_norm(surf_n)
            surf_n = surf_n / jnp.where(surf_n_norm > 1.0e-30, surf_n_norm, 1.0)
            blade_normal = jnp.where(
                blade_dist > 1.0e-14,
                blade_diff / jnp.where(blade_dist > 1.0e-14, blade_dist, 1.0),
                surf_n,
            )

            # Central cylindrical hub contact check.
            z_hub = jnp.clip(z_p, self.z_min, self.z_max)
            e_rho = jnp.where(
                rho > 1.0e-14,
                (x1 * self.frame_e1 + x2 * self.frame_e2)
                / jnp.where(rho > 1.0e-14, rho, 1.0),
                self.frame_e1,
            )
            hub_pt = (
                self.axis_origin + self.hub_radius * e_rho + z_hub * self.axis_direction
            )
            hub_diff = p - hub_pt
            hub_dist = _safe_norm(hub_diff)
            hub_signed = jnp.where(
                (z_p >= self.z_min) & (z_p <= self.z_max),
                rho - self.hub_radius,
                hub_dist,
            )
            hub_gap = jnp.where(self.hub_radius > 0.0, hub_signed - rad, jnp.inf)
            hub_cap_normal = jnp.where(
                hub_dist > 1.0e-14,
                hub_diff / jnp.where(hub_dist > 1.0e-14, hub_dist, 1.0),
                e_rho,
            )
            hub_normal = jnp.where(
                (z_p >= self.z_min) & (z_p <= self.z_max),
                e_rho,
                hub_cap_normal,
            )

            use_hub = hub_gap < blade_gap
            contact_pt = jnp.where(use_hub, hub_pt, blade_pt)
            normal = jnp.where(use_hub, hub_normal, blade_normal)
            gap = jnp.where(use_hub, hub_gap, blade_gap)
            overlap = jnp.maximum(-gap, 0.0)
            surface_vel = jnp.asarray(self.angular_velocity, dtype=dtype) * jnp.cross(
                self.axis_direction, contact_pt - self.axis_origin
            )
            converged = jnp.where(
                use_hub, jnp.asarray(True, dtype=jnp.bool_), blade_conv
            ) & jnp.isfinite(gap)
            active = overlap > 0.0
            return contact_pt, normal, gap, overlap, surface_vel, converged, active

        pt, normal, gap, overlap, vel, conv, active = jax.vmap(eval_one)(positions, radii)
        return AnalyticBarrierContactResult(pt, normal, gap, overlap, vel, conv, active)


def _uniform_clamped_knots(control_count: int, degree: int, /) -> np.ndarray:
    internal = control_count - degree - 1
    mid = (
        np.linspace(0.0, 1.0, internal + 2, dtype=np.float64)[1:-1]
        if internal > 0
        else np.zeros((0,), dtype=np.float64)
    )
    return np.concatenate(
        (
            np.zeros((degree + 1,), dtype=np.float64),
            mid,
            np.ones((degree + 1,), dtype=np.float64),
        )
    )


def _bspline_basis(t: Array, knots: Array, control_count: int, degree: int, /) -> Array:
    """Smooth differentiable Cox-de Boor B-spline basis values N_{i, p}(t)."""
    dtype = t.dtype
    t_clamped = jnp.clip(t, knots[degree], knots[control_count])
    n_spans = knots.shape[0] - 1
    idx = jnp.arange(n_spans, dtype=jnp.int32)
    left = knots[:-1]
    right = knots[1:]
    is_last = idx == (control_count - 1)
    active_0 = jnp.where(
        is_last,
        (t_clamped >= left) & (t_clamped <= right),
        (t_clamped >= left) & (t_clamped < right),
    )
    basis = active_0.astype(dtype)
    for d in range(1, degree + 1):
        count_d = n_spans - d
        d_left = knots[d : d + count_d] - knots[:count_d]
        d_right = knots[d + 1 : d + 1 + count_d] - knots[1 : 1 + count_d]
        w_left = jnp.where(
            d_left > 0.0,
            (t_clamped - knots[:count_d]) / jnp.where(d_left > 0.0, d_left, 1.0),
            0.0,
        )
        w_right = jnp.where(
            d_right > 0.0,
            (knots[d + 1 : d + 1 + count_d] - t_clamped)
            / jnp.where(d_right > 0.0, d_right, 1.0),
            0.0,
        )
        basis = w_left * basis[:count_d] + w_right * basis[1 : 1 + count_d]
    return basis[:control_count]


def _validate_nurbs_basis_spec(
    nu: int,
    nv: int,
    degree_u: int | None,
    degree_v: int | None,
    knots_u: ArrayLike | None,
    knots_v: ArrayLike | None,
    /,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    pu = min(3, nu - 1) if degree_u is None else int(degree_u)
    pv = min(3, nv - 1) if degree_v is None else int(degree_v)
    if pu < 1 or pu >= nu or pv < 1 or pv >= nv:
        raise ValueError("NURBS degrees must satisfy 1 <= degree < control_count.")
    ku = (
        _uniform_clamped_knots(nu, pu)
        if knots_u is None
        else np.asarray(knots_u, dtype=np.float64)
    )
    kv = (
        _uniform_clamped_knots(nv, pv)
        if knots_v is None
        else np.asarray(knots_v, dtype=np.float64)
    )
    if ku.shape != (nu + pu + 1,) or kv.shape != (nv + pv + 1,):
        raise ValueError("Knot vector lengths must equal control_count + degree + 1.")
    if (
        np.any(np.diff(ku) < 0.0)
        or np.any(np.diff(kv) < 0.0)
        or ku[nu] <= ku[pu]
        or kv[nv] <= kv[pv]
    ):
        raise ValueError(
            "Knot vectors must be nondecreasing with positive parameter domain."
        )
    return pu, pv, ku, kv


@final
class NurbsBarrierPlan(StrictModule, NonTrainableState):
    """Direct analytic rational B-spline / NURBS surface barrier (zero facet noise)."""

    control_points: Array
    weights: Array
    knots_u: Array
    knots_v: Array
    degree_u: int = eqx.field(static=True)
    degree_v: int = eqx.field(static=True)
    seed_resolution: int = eqx.field(static=True)
    flip_normal: bool = eqx.field(static=True)
    root_plan: VectorLocalRootPlan
    edge_root_plan: LocalRootPlan
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        control_points: ArrayLike,
        /,
        *,
        weights: ArrayLike | None = None,
        knots_u: ArrayLike | None = None,
        knots_v: ArrayLike | None = None,
        degree_u: int | None = None,
        degree_v: int | None = None,
        seed_resolution: int = 8,
        flip_normal: bool = False,
        root_plan: VectorLocalRootPlan | None = None,
        edge_root_plan: LocalRootPlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        cp = np.asarray(control_points, dtype=np.float64)
        if cp.ndim != 3 or cp.shape[2] != 3 or cp.shape[0] < 2 or cp.shape[1] < 2:
            raise ValueError("control_points must have shape (n_u>=2, n_v>=2, 3).")
        if np.any(~np.isfinite(cp)):
            raise ValueError("control_points must be finite.")
        nu, nv, _ = cp.shape
        w = (
            np.ones((nu, nv), dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64)
        )
        if w.shape != (nu, nv) or np.any(~np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError(
                "weights must be finite and strictly positive with shape (n_u, n_v)."
            )
        pu, pv, ku, kv = _validate_nurbs_basis_spec(
            nu, nv, degree_u, degree_v, knots_u, knots_v
        )
        if (
            isinstance(seed_resolution, bool)
            or not isinstance(seed_resolution, int)
            or seed_resolution < 2
        ):
            raise ValueError("seed_resolution must be an integer >= 2.")
        if not isinstance(flip_normal, bool):
            raise TypeError("flip_normal must be a bool.")

        vec_root = (
            VectorLocalRootPlan(
                2,
                maximum_steps=25,
                tolerance=1.0e-11,
                plan_id="nurbs-barrier-closest-point",
            )
            if root_plan is None
            else root_plan
        )
        if not isinstance(vec_root, VectorLocalRootPlan) or vec_root.dimension != 2:
            raise TypeError("root_plan must be a 2-D VectorLocalRootPlan.")
        edge_root = (
            LocalRootPlan(
                maximum_steps=20,
                tolerance=1.0e-11,
                minimum_derivative=1.0e-14,
                plan_id="nurbs-barrier-boundary-edge",
            )
            if edge_root_plan is None
            else edge_root_plan
        )
        if not isinstance(edge_root, LocalRootPlan):
            raise TypeError("edge_root_plan must be a LocalRootPlan.")

        generated = canonical_fingerprint(
            {
                "kind": "nurbs-barrier-plan",
                "degree_u": pu,
                "degree_v": pv,
                "seed_resolution": seed_resolution,
                "flip_normal": flip_normal,
                "root_plan": vec_root.plan_id,
                "edge_root_plan": edge_root.plan_id,
                "values": array_tree_fingerprint(
                    {"control_points": cp, "weights": w, "knots_u": ku, "knots_v": kv}
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.control_points = jnp.asarray(cp, dtype=jnp.float64)
        self.weights = jnp.asarray(w, dtype=jnp.float64)
        self.knots_u = jnp.asarray(ku, dtype=jnp.float64)
        self.knots_v = jnp.asarray(kv, dtype=jnp.float64)
        self.degree_u = pu
        self.degree_v = pv
        self.seed_resolution = seed_resolution
        self.flip_normal = flip_normal
        self.root_plan = vec_root
        self.edge_root_plan = edge_root
        self.plan_id = identifier

    def evaluate_surface(self, u: ArrayLike, v: ArrayLike, /) -> Array:
        """Evaluate rational NURBS surface point ``S(u, v)``."""
        u_val = jnp.asarray(u, dtype=self.control_points.dtype)
        v_val = jnp.asarray(v, dtype=self.control_points.dtype)
        bu = _bspline_basis(
            u_val, self.knots_u, self.control_points.shape[0], self.degree_u
        )
        bv = _bspline_basis(
            v_val, self.knots_v, self.control_points.shape[1], self.degree_v
        )
        weighted_basis = (bu[:, None] * bv[None, :]) * self.weights
        denom = jnp.sum(weighted_basis)
        num = contract("ij,ijk->k", weighted_basis, self.control_points)
        return num / jnp.maximum(denom, 1.0e-30)

    def evaluate_sphere_contacts(
        self,
        sphere_positions: ArrayLike,
        sphere_radii: ArrayLike,
        /,
    ) -> AnalyticBarrierContactResult:
        """Project spheres directly onto the analytic NURBS surface via VectorLocalRootPlan."""
        positions = jnp.asarray(sphere_positions, dtype=self.control_points.dtype)
        radii = jnp.asarray(sphere_radii, dtype=positions.dtype)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or radii.shape != (positions.shape[0],)
        ):
            raise ValueError(
                "sphere_positions must have shape (P, 3) and sphere_radii (P,)."
            )
        dtype = positions.dtype
        u_min = self.knots_u[self.degree_u]
        u_max = self.knots_u[self.control_points.shape[0]]
        v_min = self.knots_v[self.degree_v]
        v_max = self.knots_v[self.control_points.shape[1]]
        normal_sign = jnp.asarray(-1.0 if self.flip_normal else 1.0, dtype=dtype)

        # Precompute coarse parameter grid for reliable Newton basin seeding.
        u_grid = jnp.linspace(u_min, u_max, self.seed_resolution, dtype=dtype)
        v_grid = jnp.linspace(v_min, v_max, self.seed_resolution, dtype=dtype)
        ug, vg = jnp.meshgrid(u_grid, v_grid, indexing="ij")
        seed_uv = jnp.stack((ug.reshape(-1), vg.reshape(-1)), axis=-1)
        seed_pts = jax.vmap(lambda uv: self.evaluate_surface(uv[0], uv[1]))(seed_uv)

        def surf_uv(uv: Array) -> Array:
            return self.evaluate_surface(uv[0], uv[1])

        def eval_one(
            p: Array, rad: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            seed_d2 = jnp.sum((seed_pts - p[None, :]) ** 2, axis=-1)
            uv0 = seed_uv[jnp.argmin(seed_d2)]
            # Nudge strictly off boundary so interior Jacobian is nondegenerate.
            eps_u = 1.0e-4 * (u_max - u_min)
            eps_v = 1.0e-4 * (v_max - v_min)
            uv_start = jnp.asarray(
                [
                    jnp.clip(uv0[0], u_min + eps_u, u_max - eps_u),
                    jnp.clip(uv0[1], v_min + eps_v, v_max - eps_v),
                ],
                dtype=dtype,
            )

            def ortho_residual(uv: Array) -> Array:
                pt = surf_uv(uv)
                jac = jax.jacfwd(surf_uv)(uv)  # (3, 2)
                return contract("ij,i->j", jac, pt - p)

            uv_int, diag = self.root_plan.solve_with_diagnostics(ortho_residual, uv_start)
            uv_int_c = jnp.asarray(
                [jnp.clip(uv_int[0], u_min, u_max), jnp.clip(uv_int[1], v_min, v_max)],
                dtype=dtype,
            )

            # Also check the 4 parameter boundary edges via 1-D LocalRootPlan.
            u_b0 = jnp.clip(
                self.edge_root_plan.solve(
                    lambda u: jnp.dot(
                        self.evaluate_surface(u, v_min) - p,
                        jax.jacfwd(lambda uu: self.evaluate_surface(uu, v_min))(u),
                    ),
                    uv_start[0],
                ),
                u_min,
                u_max,
            )
            u_b1 = jnp.clip(
                self.edge_root_plan.solve(
                    lambda u: jnp.dot(
                        self.evaluate_surface(u, v_max) - p,
                        jax.jacfwd(lambda uu: self.evaluate_surface(uu, v_max))(u),
                    ),
                    uv_start[0],
                ),
                u_min,
                u_max,
            )
            v_b0 = jnp.clip(
                self.edge_root_plan.solve(
                    lambda v: jnp.dot(
                        self.evaluate_surface(u_min, v) - p,
                        jax.jacfwd(lambda vv: self.evaluate_surface(u_min, vv))(v),
                    ),
                    uv_start[1],
                ),
                v_min,
                v_max,
            )
            v_b1 = jnp.clip(
                self.edge_root_plan.solve(
                    lambda v: jnp.dot(
                        self.evaluate_surface(u_max, v) - p,
                        jax.jacfwd(lambda vv: self.evaluate_surface(u_max, vv))(v),
                    ),
                    uv_start[1],
                ),
                v_min,
                v_max,
            )

            candidates_uv = jnp.stack(
                (
                    uv_int_c,
                    jnp.asarray([u_b0, v_min], dtype=dtype),
                    jnp.asarray([u_b1, v_max], dtype=dtype),
                    jnp.asarray([u_min, v_b0], dtype=dtype),
                    jnp.asarray([u_max, v_b1], dtype=dtype),
                    jnp.asarray([u_min, v_min], dtype=dtype),
                    jnp.asarray([u_min, v_max], dtype=dtype),
                    jnp.asarray([u_max, v_min], dtype=dtype),
                    jnp.asarray([u_max, v_max], dtype=dtype),
                    uv0,
                ),
                axis=0,
            )
            cand_pts = jax.vmap(surf_uv)(candidates_uv)
            cand_d2 = jnp.sum((cand_pts - p[None, :]) ** 2, axis=-1)
            best_idx = jnp.argmin(cand_d2)
            uv_star = candidates_uv[best_idx]
            contact_pt = cand_pts[best_idx]

            jac = jax.jacfwd(surf_uv)(uv_star)
            surf_cross = jnp.cross(jac[:, 0], jac[:, 1])
            surf_cross_norm = _safe_norm(surf_cross)
            surf_n = (
                normal_sign
                * surf_cross
                / jnp.where(surf_cross_norm > 1.0e-30, surf_cross_norm, 1.0)
            )
            diff = p - contact_pt
            euclid_dist = _safe_norm(diff)
            proj_u = jnp.dot(diff, jac[:, 0])
            proj_v = jnp.dot(diff, jac[:, 1])
            tol_u = 1.0e-11 * (u_max - u_min)
            tol_v = 1.0e-11 * (v_max - v_min)
            on_u_min = uv_star[0] <= u_min + tol_u
            on_u_max = uv_star[0] >= u_max - tol_u
            on_v_min = uv_star[1] <= v_min + tol_v
            on_v_max = uv_star[1] >= v_max - tol_v
            at_boundary = (
                (on_u_min & (proj_u < 0.0))
                | (on_u_max & (proj_u > 0.0))
                | (on_v_min & (proj_v < 0.0))
                | (on_v_max & (proj_v > 0.0))
            )
            nonzero_dist = euclid_dist > 1.0e-14
            boundary_n = jnp.where(
                nonzero_dist,
                diff / jnp.where(nonzero_dist, euclid_dist, 1.0),
                surf_n,
            )
            normal = jnp.where(at_boundary, boundary_n, surf_n)
            signed_dist = jnp.where(at_boundary, euclid_dist, jnp.dot(diff, surf_n))
            gap = signed_dist - rad
            overlap = jnp.maximum(-gap, 0.0)
            vel = jnp.zeros((3,), dtype=dtype)
            on_param_boundary = on_u_min | on_u_max | on_v_min | on_v_max
            converged = (
                diag.converged | (best_idx > 0) | on_param_boundary
            ) & jnp.isfinite(gap)
            active = overlap > 0.0
            return contact_pt, normal, gap, overlap, vel, converged, active

        pt, normal, gap, overlap, vel, conv, active = jax.vmap(eval_one)(positions, radii)
        return AnalyticBarrierContactResult(pt, normal, gap, overlap, vel, conv, active)


__all__ = [
    "AnalyticBarrierContactResult",
    "ArchardWearState",
    "AxisymmetricRevolutionBarrierPlan",
    "CapsuleChainContactResult",
    "CapsuleChainTangentialHistory",
    "DeformableDEMMembranePlan",
    "DeformableMembraneEvaluation",
    "HelicalScrewBarrierPlan",
    "NurbsBarrierPlan",
    "PFacetContactResult",
    "PFacetMembranePlan",
    "PFacetTangentialHistory",
    "PatchReducedContactResult",
    "PatchReducedTriangleContactPlan",
    "SweptCapsuleChainPlan",
]
