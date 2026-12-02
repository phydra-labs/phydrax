#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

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
from ..._validation import finite_real_scalar, positive_integer
from ...geometry._convex_core import (
    ConvexCorePack,
    ConvexCoreParameters,
    CubemapGaussMap,
)
from ...typing import parse
from ..contact._face_clipping import (
    ContactManifoldClipPolicy,
    convex_core_contact_manifold,
)
from ._core import ParticleDiscretization
from ._pair_state import ParticlePairKeys, ParticlePairKeySpace
from ._pairwise import ParticlePairGeometry, ParticlePairRelation
from ._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from ._rigid_contact import RigidContactGeometry
from ._rigid_shape import (
    AbstractPreparedRigidContactShape,
    AbstractRigidContactShapePlan,
    bounded_contact_geometry,
    CompliantContactShapeKind,
    RigidContactGeometryBatch,
)
from ._signed_field import (
    exact_signed_field_result,
    posed_signed_field_coordinates,
    PosedSignedFieldQueryResult,
)


@final
class ConvexShapePlan(StrictModule, NonTrainableState):
    vertices: Array
    triangles: Array
    edges: Array
    center_of_mass: Array
    volume: Array
    inertia_per_mass: Array
    material_id: int = eqx.field(static=True)
    shape_id: str = eqx.field(static=True)

    def __init__(
        self,
        vertices: ArrayLike,
        triangles: ArrayLike,
        material_id: int,
        /,
        *,
        volume_tolerance: float = 1.0e-14,
        shape_id: str | None = None,
    ) -> None:
        vertices_ = np.asarray(vertices)
        triangles_ = np.asarray(triangles)
        material = int(material_id)
        if vertices_.ndim != 2 or vertices_.shape[1] != 3 or vertices_.shape[0] < 4:
            raise ValueError("Convex vertices must have shape (vertices>=4,3).")
        if (
            triangles_.ndim != 2
            or triangles_.shape[1] != 3
            or not np.issubdtype(triangles_.dtype, np.integer)
        ):
            raise TypeError("Convex triangles must be integer triples.")
        if (
            np.any(~np.isfinite(vertices_))
            or np.any(triangles_ < 0)
            or np.any(triangles_ >= vertices_.shape[0])
            or material < 0
        ):
            raise ValueError("Convex shape geometry/material is invalid.")
        faces = vertices_[triangles_]
        cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        scale = float(
            np.max(np.linalg.norm(vertices_ - np.mean(vertices_, axis=0), axis=-1))
        )
        if np.any(np.linalg.norm(cross, axis=-1) <= volume_tolerance * scale**2):
            raise ValueError("Convex shape contains a degenerate face.")
        center, volume, inertia = _closed_shell_mass_properties(
            vertices_, triangles_, float(volume_tolerance)
        )
        normals = cross / np.linalg.norm(cross, axis=-1, keepdims=True)
        distances = np.sum(
            normals[:, None, :] * (vertices_[None, :, :] - faces[:, :1, :]), axis=-1
        )
        scale = np.max(np.linalg.norm(vertices_ - center, axis=-1))
        if np.any(distances > volume_tolerance * scale):
            raise ValueError(
                "Triangle shell must bound a convex solid with outward faces."
            )
        edge_set = {
            tuple(sorted((int(left), int(right))))
            for triangle in triangles_
            for left, right in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            )
        }
        edges = np.asarray(sorted(edge_set), dtype=np.int32)
        generated = canonical_fingerprint(
            {
                "kind": "convex-shape-plan",
                "values": array_tree_fingerprint(
                    {"vertices": vertices_, "triangles": triangles_, "edges": edges}
                ),
                "material_id": material,
            }
        )
        self.vertices = jnp.asarray(vertices_)
        self.triangles = jnp.asarray(triangles_, dtype=jnp.int32)
        self.edges = jnp.asarray(edges, dtype=jnp.int32)
        self.center_of_mass = jnp.asarray(center)
        self.volume = jnp.asarray(volume)
        self.inertia_per_mass = jnp.asarray(inertia)
        self.material_id = material
        self.shape_id = generated if shape_id is None else str(shape_id)
        if not self.shape_id:
            raise ValueError("shape_id must be nonempty.")

    def prepare(self) -> PreparedConvexShape:
        return PreparedConvexShape(self)


@final
class PreparedConvexShape(StrictModule, NonTrainableState):
    plan: ConvexShapePlan
    face_normals: Array
    local_center: Array
    bounding_radius: Array
    prepared_id: str = eqx.field(static=True)

    def __init__(self, plan: ConvexShapePlan, /) -> None:
        faces = plan.vertices[plan.triangles]
        cross = jnp.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normals = cross / jnp.linalg.norm(cross, axis=-1, keepdims=True)
        center = plan.center_of_mass
        self.plan = plan
        self.face_normals = normals
        self.local_center = center
        self.bounding_radius = jnp.max(jnp.linalg.norm(plan.vertices - center, axis=-1))
        self.prepared_id = canonical_fingerprint(
            {"kind": "prepared-convex-shape", "plan": plan.shape_id}
        )


@final
class ConvexContactResult(StrictModule):
    geometry: RigidContactGeometry
    separating_axis_count: Array
    minimum_overlap: Array
    successful: Array


def _world_shape(
    shape: PreparedConvexShape, position: Array, orientation: Array, /
) -> tuple[Array, Array, Array, Array]:
    rotation = quaternion_rotation_matrix(orientation[None, :])[0]
    vertices = contract("ij,kj->ki", rotation, shape.plan.vertices) + position
    normals = contract("ij,kj->ki", rotation, shape.face_normals)
    edge_vectors = vertices[shape.plan.edges[:, 1]] - vertices[shape.plan.edges[:, 0]]
    center = contract("ij,j->i", rotation, shape.local_center) + position
    return vertices, normals, edge_vectors, center


def convex_sat_contact(
    left: PreparedConvexShape,
    right: PreparedConvexShape,
    left_position: Array,
    right_position: Array,
    left_orientation: Array,
    right_orientation: Array,
    left_velocity: Array,
    right_velocity: Array,
    left_angular_velocity: Array,
    right_angular_velocity: Array,
    contact_key: Array,
    /,
    *,
    axis_tolerance: float = 1.0e-12,
) -> ConvexContactResult:
    """Qualified convex-polyhedron contact using complete SAT face/edge axes."""

    lv, ln, le, _ = _world_shape(left, left_position, left_orientation)
    rv, rn, re, _ = _world_shape(right, right_position, right_orientation)
    left_packed = (
        lv,
        ln,
        le,
        jnp.ones((lv.shape[0],), dtype=jnp.bool_),
        jnp.ones((ln.shape[0],), dtype=jnp.bool_),
        jnp.ones((le.shape[0],), dtype=jnp.bool_),
    )
    right_packed = (
        rv,
        rn,
        re,
        jnp.ones((rv.shape[0],), dtype=jnp.bool_),
        jnp.ones((rn.shape[0],), dtype=jnp.bool_),
        jnp.ones((re.shape[0],), dtype=jnp.bool_),
    )
    normal, gap, contact_point, selected, margin, finite, axis_count = _packed_sat(
        left_packed, right_packed, axis_tolerance=axis_tolerance
    )
    penetration = jnp.maximum(-gap, 0.0)
    left_arm = contact_point - left_position
    right_arm = contact_point - right_position
    left_contact_velocity = left_velocity + jnp.cross(left_angular_velocity, left_arm)
    right_contact_velocity = right_velocity + jnp.cross(right_angular_velocity, right_arm)
    relative = left_contact_velocity - right_contact_velocity
    normal_velocity = jnp.dot(relative, normal)
    tangent = relative - normal_velocity * normal
    valid = finite & (gap <= 0.0)
    geometry = RigidContactGeometry(
        normal[None, :],
        jnp.asarray([gap]),
        jnp.asarray([penetration]),
        jnp.zeros((1,)),
        contact_point[None, :],
        left_arm[None, :],
        right_arm[None, :],
        left_arm[None, :],
        right_arm[None, :],
        relative[None, :],
        jnp.asarray([normal_velocity]),
        tangent[None, :],
        left_angular_velocity[None, :],
        right_angular_velocity[None, :],
        jnp.asarray([contact_key], dtype=jnp.int64),
        jnp.asarray([selected], dtype=jnp.int32),
        jnp.asarray([selected], dtype=jnp.int32),
        valid[None],
        jnp.where(valid, 0, 1).astype(jnp.int32)[None],
        margin[None],
        valid,
        "rigid-contact:convex-sat",
        jnp.zeros((1,), dtype=jnp.int32),
        jnp.ones((1,), dtype=jnp.int32),
        normal[None, :],
        jnp.ones((1,), dtype=normal.dtype),
        jnp.zeros((1,), dtype=jnp.bool_),
        margin[None],
        jnp.zeros((1,), dtype=normal.dtype),
    )
    return ConvexContactResult(
        geometry,
        axis_count,
        penetration,
        valid,
    )


def _closed_shell_mass_properties(
    vertices: np.ndarray, triangles: np.ndarray, tolerance: float, /
) -> tuple[np.ndarray, float, np.ndarray]:
    """Integrate signed tetrahedra of a closed outward triangle shell."""
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("volume_tolerance must be finite and positive.")
    directed: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for face in triangles:
        for left, right in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            lower, upper = sorted((int(left), int(right)))
            edge = (lower, upper)
            directed.setdefault(edge, []).append((int(left), int(right)))
    if any(len(uses) != 2 or uses[0] != uses[1][::-1] for uses in directed.values()):
        raise ValueError(
            "Convex triangles must form a closed consistently oriented shell."
        )
    reference = np.mean(vertices, axis=0)
    faces = vertices[triangles] - reference
    signed = np.sum(faces[:, 0] * np.cross(faces[:, 1], faces[:, 2]), axis=-1) / 6.0
    volume = float(np.sum(signed))
    scale = float(np.max(np.linalg.norm(vertices - reference, axis=-1)))
    if volume <= tolerance * scale**3:
        raise ValueError("Convex shell must have positive outward-oriented volume.")
    total = np.sum(faces, axis=1)
    center_relative = np.sum(signed[:, None] * total, axis=0) / (4.0 * volume)
    second = np.zeros((3, 3), dtype=np.float64)
    for weight, face, vector in zip(signed, faces, total, strict=True):
        second += weight * (face.T @ face + np.outer(vector, vector)) / 20.0
    covariance = second / volume - np.outer(center_relative, center_relative)
    inertia = np.trace(covariance) * np.eye(3, dtype=np.float64) - covariance
    if np.any(~np.isfinite(inertia)) or np.any(np.linalg.eigvalsh(inertia) <= 0.0):
        raise ValueError("Convex shell COM inertia must be positive definite.")
    return reference + center_relative, volume, inertia


def _spherical_triangle_moments(
    a_n: np.ndarray, b_n: np.ndarray, c_n: np.ndarray, /
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact ``(solid_angle, int u dOmega, int u u^T dOmega)`` of a spherical triangle."""
    det = float(np.dot(a_n, np.cross(b_n, c_n)))
    if abs(det) <= 1.0e-15:
        return 0.0, np.zeros((3,), dtype=np.float64), np.zeros((3, 3), dtype=np.float64)
    if det < 0.0:
        b_n, c_n = c_n, b_n
        det = -det
    denom = (
        1.0 + float(np.dot(a_n, b_n)) + float(np.dot(b_n, c_n)) + float(np.dot(c_n, a_n))
    )
    omega = 2.0 * math.atan2(det, denom)
    if omega < 0.0:
        omega += 2.0 * math.pi
    int_u = np.zeros((3,), dtype=np.float64)
    m_raw = np.zeros((3, 3), dtype=np.float64)
    tri_vecs = (a_n, b_n, c_n)
    for idx in range(3):
        vi = tri_vecs[idx]
        vj = tri_vecs[(idx + 1) % 3]
        cross = np.cross(vi, vj)
        cross_norm = float(np.linalg.norm(cross))
        if cross_norm <= 1.0e-15:
            continue
        ei = cross / cross_norm
        alpha = math.acos(float(np.clip(np.dot(vi, vj), -1.0, 1.0)))
        int_u += 0.5 * alpha * ei
        wi = np.cross(ei, vi)
        arc_vec = math.sin(alpha) * vi + (1.0 - math.cos(alpha)) * wi
        m_raw += (1.0 / 6.0) * (np.outer(arc_vec, ei) + np.outer(ei, arc_vec))
    int_uu = (omega / 3.0) * np.eye(3, dtype=np.float64) + m_raw
    return omega, int_u, int_uu


def _steiner_face_moments(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    areas: np.ndarray,
    normals: np.ndarray,
    r: float,
    /,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, first moment, and second moment of extruded triangular face prisms."""
    vol = 0.0
    m1 = np.zeros((3,), dtype=np.float64)
    m2 = np.zeros((3, 3), dtype=np.float64)
    for area, n, a, b, c in zip(areas, normals, v0, v1, v2, strict=True):
        area_f = float(area)
        p = (a + b + c) / 3.0
        s_tri = (area_f / 12.0) * (
            np.outer(a, a) + np.outer(b, b) + np.outer(c, c) + 9.0 * np.outer(p, p)
        )
        vol += r * area_f
        m1 += r * area_f * p + 0.5 * r * r * area_f * n
        m2 += (
            r * s_tri
            + 0.5 * r * r * area_f * (np.outer(p, n) + np.outer(n, p))
            + (r**3 / 3.0) * area_f * np.outer(n, n)
        )
    return vol, m1, m2


def _steiner_edge_moments(
    verts: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    r: float,
    /,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, first moment, and second moment of cylindrical edge wedges."""
    half_edge_face: dict[tuple[int, int], int] = {}
    for f_idx, tri in enumerate(triangles):
        for k in range(3):
            half_edge_face[(int(tri[k]), int(tri[(k + 1) % 3]))] = f_idx
    vol = 0.0
    m1 = np.zeros((3,), dtype=np.float64)
    m2 = np.zeros((3, 3), dtype=np.float64)
    seen: set[tuple[int, int]] = set()
    for (a_i, b_i), f_left in half_edge_face.items():
        key = (min(a_i, b_i), max(a_i, b_i))
        if key in seen:
            continue
        seen.add(key)
        f_right = half_edge_face[(b_i, a_i)]
        n_l, n_r = normals[f_left], normals[f_right]
        theta = math.acos(float(np.clip(np.dot(n_l, n_r), -1.0, 1.0)))
        if theta <= 1.0e-13:
            continue
        va, vb = verts[a_i], verts[b_i]
        edge_vec = vb - va
        length = float(np.linalg.norm(edge_vec))
        u_e = edge_vec / length
        m_e = 0.5 * (va + vb)
        b_raw = n_l + n_r
        b_norm = float(np.linalg.norm(b_raw))
        b_e = (
            np.cross(u_e, n_l) / float(np.linalg.norm(np.cross(u_e, n_l)))
            if b_norm <= 1.0e-14
            else b_raw / b_norm
        )
        t_e = np.cross(u_e, b_e)
        v_edge = 0.5 * r * r * length * theta
        m1_rel = (2.0 / 3.0) * (r**3) * length * math.sin(0.5 * theta) * b_e
        s_zz = (length**3 / 12.0) * (0.5 * r * r * theta)
        s_bb = length * (0.25 * r**4) * 0.5 * (theta + math.sin(theta))
        s_tt = length * (0.25 * r**4) * 0.5 * (theta - math.sin(theta))
        m2_rel = (
            s_zz * np.outer(u_e, u_e)
            + s_bb * np.outer(b_e, b_e)
            + s_tt * np.outer(t_e, t_e)
        )
        vol += v_edge
        m1 += v_edge * m_e + m1_rel
        m2 += (
            v_edge * np.outer(m_e, m_e)
            + np.outer(m_e, m1_rel)
            + np.outer(m1_rel, m_e)
            + m2_rel
        )
    return vol, m1, m2


def _steiner_vertex_moments(
    verts: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    r: float,
    /,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, first moment, and second moment of vertex outer-normal spherical cones."""
    vert_outgoing: dict[int, dict[int, tuple[int, int]]] = {}
    for f_idx, tri in enumerate(triangles):
        for k in range(3):
            v_i = int(tri[k])
            a_i = int(tri[(k + 1) % 3])
            b_i = int(tri[(k + 2) % 3])
            vert_outgoing.setdefault(v_i, {})[a_i] = (b_i, f_idx)
    vol = 0.0
    m1 = np.zeros((3,), dtype=np.float64)
    m2 = np.zeros((3, 3), dtype=np.float64)
    for v_i, out_map in vert_outgoing.items():
        cur_a = next(iter(out_map))
        fan_normals: list[np.ndarray] = []
        for _ in range(len(out_map)):
            if cur_a not in out_map:
                break
            nxt_b, f_idx = out_map[cur_a]
            fan_normals.append(normals[f_idx])
            cur_a = nxt_b
        unique_n: list[np.ndarray] = []
        for n in fan_normals:
            if not unique_n or float(np.linalg.norm(n - unique_n[-1])) > 1.0e-12:
                unique_n.append(n)
        if (
            len(unique_n) > 1
            and float(np.linalg.norm(unique_n[0] - unique_n[-1])) <= 1.0e-12
        ):
            unique_n.pop()
        if len(unique_n) < 3:
            continue
        omega_v = 0.0
        int_u = np.zeros((3,), dtype=np.float64)
        int_uu = np.zeros((3, 3), dtype=np.float64)
        n0 = unique_n[0]
        for k in range(1, len(unique_n) - 1):
            omega_t, u_t, uu_t = _spherical_triangle_moments(
                n0, unique_n[k], unique_n[k + 1]
            )
            omega_v += omega_t
            int_u += u_t
            int_uu += uu_t
        xv = verts[v_i]
        v_cone = (r**3 / 3.0) * omega_v
        m1_rel = (r**4 / 4.0) * int_u
        m2_rel = (r**5 / 5.0) * int_uu
        vol += v_cone
        m1 += v_cone * xv + m1_rel
        m2 += (
            v_cone * np.outer(xv, xv)
            + np.outer(xv, m1_rel)
            + np.outer(m1_rel, xv)
            + m2_rel
        )
    return vol, m1, m2


def _rounded_polytope_mass_properties(
    vertices: np.ndarray, triangles: np.ndarray, margin: float, /
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact Steiner mass properties ``(com, volume, inertia_per_mass)`` of ``K ⊕ B(0, margin)``."""
    ref = np.mean(vertices, axis=0)
    verts = vertices - ref
    v0 = verts[triangles[:, 0]]
    v1 = verts[triangles[:, 1]]
    v2 = verts[triangles[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=-1)
    normals = cross / (2.0 * areas[:, None])
    signed_vol = np.sum(v0 * cross, axis=-1) / 6.0
    vol_tot = float(np.sum(signed_vol))
    sum_abc = v0 + v1 + v2
    m1_tot = np.sum(signed_vol[:, None] * sum_abc, axis=0) / 4.0
    m2_tot = np.zeros((3, 3), dtype=np.float64)
    for dv, a, b, c, s in zip(signed_vol, v0, v1, v2, sum_abc, strict=True):
        m2_tot += (float(dv) / 20.0) * (
            np.outer(a, a) + np.outer(b, b) + np.outer(c, c) + np.outer(s, s)
        )
    if margin > 0.0:
        r = float(margin)
        fv, fm1, fm2 = _steiner_face_moments(v0, v1, v2, areas, normals, r)
        ev, em1, em2 = _steiner_edge_moments(verts, triangles, normals, r)
        vv, vm1, vm2 = _steiner_vertex_moments(verts, triangles, normals, r)
        vol_tot += fv + ev + vv
        m1_tot += fm1 + em1 + vm1
        m2_tot += fm2 + em2 + vm2
    com = m1_tot / vol_tot
    cov = m2_tot / vol_tot - np.outer(com, com)
    inertia = np.trace(cov) * np.eye(3, dtype=np.float64) - cov
    return ref + com, vol_tot, inertia


type ConvexContactMethod = Literal["sat-single", "gjk-epa-manifold"]


def _extract_scaled_polytope_from_pack(
    pack: ConvexCorePack,
    template_index: Array,
    scale: Array,
    /,
    *,
    gauss_map: CubemapGaussMap | None = None,
) -> ConvexCoreParameters:
    """Gather one fixed-shape padded polytope core dynamically from ``ConvexCorePack``."""
    idx = jnp.asarray(template_index, dtype=jnp.int32).reshape(())
    dtype = pack.half_extents.dtype
    s = jnp.asarray(scale, dtype=dtype).reshape(())
    max_v = pack.max_vertices_per_polytope
    max_f = pack.max_faces_per_polytope
    v_off = pack.vertex_offsets[idx]
    v_cnt = pack.vertex_counts[idx]
    f_off = pack.face_offsets[idx]
    f_cnt = pack.face_counts[idx]
    v_rel = jnp.arange(max_v, dtype=jnp.int32)
    f_rel = jnp.arange(max_f, dtype=jnp.int32)
    v_last = jnp.asarray(pack.vertex_pool.shape[0] - 1, dtype=jnp.int32)
    f_last = jnp.asarray(pack.face_pool.shape[0] - 1, dtype=jnp.int32)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    v_gather = jnp.minimum(v_off + jnp.where(v_rel < v_cnt, v_rel, zero_i32), v_last)
    verts = pack.vertex_pool[v_gather] * s
    f_gather = jnp.minimum(f_off + jnp.where(f_rel < f_cnt, f_rel, zero_i32), f_last)
    raw_faces = pack.face_pool[f_gather]
    # Padded faces map to degenerate (0, 0, 0) triangles which _polytope_contact_face masks out.
    faces = jnp.where(
        (f_rel < f_cnt)[:, None], raw_faces, jnp.zeros((3,), dtype=jnp.int32)
    )
    return ConvexCoreParameters(
        "polytope",
        pack.half_extents[idx] * s,
        pack.margins[idx] * s,
        vertices=verts,
        faces=faces,
        gauss_map=gauss_map,
        dtype=dtype,
    )


@final
class ConvexShapeSetPlan(AbstractRigidContactShapePlan):
    templates: tuple[ConvexShapePlan, ...]
    owner_template_ids: Array
    owner_material_ids: Array
    fixed_mask: Array
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)
    contact_method: ConvexContactMethod = eqx.field(static=True)
    rounding_margin: float = eqx.field(static=True)
    cubemap_subdivision: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        templates: Sequence[ConvexShapePlan],
        owner_template_ids: ArrayLike,
        owner_material_ids: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        contact_method: ConvexContactMethod = "sat-single",
        rounding_margin: float = 0.0,
        cubemap_subdivision: int = 8,
        plan_id: str | None = None,
    ) -> None:
        templates_ = tuple(templates)
        if not templates_ or any(
            not isinstance(value, ConvexShapePlan) for value in templates_
        ):
            raise TypeError("templates must contain ConvexShapePlan values.")
        method = parse(contact_method, ConvexContactMethod, "contact_method")
        margin = finite_real_scalar(rounding_margin, "rounding_margin")
        if margin < 0.0:
            raise ValueError("rounding_margin must be nonnegative.")
        match method:
            case "sat-single":
                if margin > 0.0:
                    raise ValueError(
                        "rounding_margin > 0 requires contact_method='gjk-epa-manifold'; "
                        "'sat-single' only evaluates sharp convex polyhedra."
                    )
            case "gjk-epa-manifold":
                pass
            case _ as unreachable:
                assert_never(unreachable)
        subdiv = positive_integer(cubemap_subdivision, "cubemap_subdivision")
        selected = np.asarray(owner_template_ids)
        material = np.asarray(owner_material_ids)
        if selected.ndim != 1 or selected.size == 0 or material.shape != selected.shape:
            raise ValueError(
                "Owner template/material IDs must be matching nonempty vectors."
            )
        if not np.issubdtype(selected.dtype, np.integer) or not np.issubdtype(
            material.dtype, np.integer
        ):
            raise TypeError("Owner template/material IDs must be integer arrays.")
        if (
            np.any(selected < 0)
            or np.any(selected >= len(templates_))
            or np.any(material < 0)
        ):
            raise ValueError("Owner template/material IDs are out of range.")
        fixed = (
            np.zeros(selected.shape, dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != selected.shape:
            raise ValueError("fixed_mask must have owner-capacity shape.")
        fingerprint_payload: dict[str, object] = {
            "kind": "convex-shape-set-plan",
            "templates": [value.shape_id for value in templates_],
            "owners": array_tree_fingerprint(
                {"templates": selected, "materials": material, "fixed": fixed}
            ),
        }
        if method != "sat-single" or margin != 0.0 or subdiv != 8:
            fingerprint_payload["contact_method"] = method
            fingerprint_payload["rounding_margin"] = margin
            fingerprint_payload["cubemap_subdivision"] = subdiv
        generated = canonical_fingerprint(fingerprint_payload)
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.templates = templates_
        self.owner_template_ids = jnp.asarray(selected, dtype=jnp.int32)
        self.owner_material_ids = jnp.asarray(material, dtype=jnp.int32)
        self.fixed_mask = jnp.asarray(fixed)
        self.shape_kind = parse("convex", CompliantContactShapeKind, "shape_kind")
        self.contact_method = method
        self.rounding_margin = margin
        self.cubemap_subdivision = subdiv
        self.plan_id = identifier

    def rigid_body_plan(self, particles: ParticleDiscretization, /) -> RigidBodySetPlan:
        if particles.ambient_dimension != 3 or self.owner_template_ids.shape != (
            particles.capacity,
        ):
            raise ValueError(
                "Convex shapes require a matching three-dimensional population."
            )
        selected = np.asarray(self.owner_template_ids)
        if self.rounding_margin > 0.0:
            template_inertias = [
                _rounded_polytope_mass_properties(
                    np.asarray(template.vertices, dtype=np.float64),
                    np.asarray(template.triangles, dtype=np.int32),
                    self.rounding_margin,
                )[2]
                for template in self.templates
            ]
        else:
            template_inertias = [
                np.asarray(template.inertia_per_mass, dtype=np.float64)
                for template in self.templates
            ]
        unit_inertia = np.stack([template_inertias[index] for index in selected])
        inertia = np.asarray(particles.safe_masses)[:, None, None] * unit_inertia
        return RigidBodySetPlan(
            self.owner_material_ids,
            inertia,
            fixed_mask=self.fixed_mask,
            name="convex-rigid-bodies",
        )

    def prepare(self, particles: ParticleDiscretization, /) -> PreparedConvexShapeSet:
        return PreparedConvexShapeSet(self, particles)


@final
class PreparedConvexShapeSet(AbstractPreparedRigidContactShape):
    plan: ConvexShapeSetPlan
    bodies: PreparedRigidBodySet
    vertices: Array
    face_normals: Array
    triangle_indices: Array
    edge_vectors: Array
    vertex_valid: Array
    face_valid: Array
    edge_valid: Array
    bounding_radii: Array
    volumes: Array
    template_cores: tuple[ConvexCoreParameters, ...]
    core_pack: ConvexCorePack | None
    prepared_id: str = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_faces: int = eqx.field(static=True)
    maximum_edges: int = eqx.field(static=True)

    def __init__(
        self, plan: ConvexShapeSetPlan, particles: ParticleDiscretization, /
    ) -> None:
        bodies = plan.rigid_body_plan(particles).prepare(particles)
        count = len(plan.templates)
        nv = max(value.vertices.shape[0] for value in plan.templates)
        nf = max(value.triangles.shape[0] for value in plan.templates)
        ne = max(value.edges.shape[0] for value in plan.templates)
        vertices = np.zeros((count, nv, 3), dtype=np.float64)
        triangles = np.zeros((count, nf, 3), dtype=np.int32)
        normals = np.zeros((count, nf, 3), dtype=np.float64)
        edges = np.zeros((count, ne, 3), dtype=np.float64)
        vv = np.zeros((count, nv), dtype=np.bool_)
        fv = np.zeros((count, nf), dtype=np.bool_)
        ev = np.zeros((count, ne), dtype=np.bool_)
        bounds = np.zeros(count, dtype=np.float64)
        volumes = np.zeros(count, dtype=np.float64)
        dtype = particles.safe_masses.dtype
        compiled_cores: list[ConvexCoreParameters] = []
        for index, template in enumerate(plan.templates):
            verts_np = np.asarray(template.vertices, dtype=np.float64)
            tris_np = np.asarray(template.triangles, dtype=np.int32)
            if plan.rounding_margin > 0.0:
                center_np, vol_val, _ = _rounded_polytope_mass_properties(
                    verts_np, tris_np, plan.rounding_margin
                )
            else:
                center_np = np.asarray(template.center_of_mass, dtype=np.float64)
                vol_val = float(np.asarray(template.volume))
            local = verts_np - center_np
            faces = local[tris_np]
            normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
            edge = np.asarray(template.edges)
            vertices[index, : local.shape[0]] = local
            normals[index, : normal.shape[0]] = normal
            triangles[index, : normal.shape[0]] = tris_np
            edges[index, : edge.shape[0]] = local[edge[:, 1]] - local[edge[:, 0]]
            vv[index, : local.shape[0]] = True
            fv[index, : normal.shape[0]] = True
            ev[index, : edge.shape[0]] = True
            bounds[index] = (
                float(np.max(np.linalg.norm(local, axis=-1))) + plan.rounding_margin
            )
            volumes[index] = vol_val
            if plan.contact_method == "gjk-epa-manifold":
                compiled_cores.append(
                    ConvexCoreParameters.polytope(
                        local,
                        tris_np,
                        margin=plan.rounding_margin,
                        cook_gauss_map=True,
                        cubemap_subdivision=plan.cubemap_subdivision,
                        dtype=dtype,
                    )
                )
        template_cores = tuple(compiled_cores)
        core_pack = (
            ConvexCorePack.from_cores(template_cores, dtype=dtype)
            if template_cores
            else None
        )
        selected = np.asarray(plan.owner_template_ids)
        self.plan = plan
        self.bodies = bodies
        self.vertices = jnp.asarray(vertices[selected], dtype=dtype)
        self.face_normals = jnp.asarray(normals[selected], dtype=dtype)
        self.triangle_indices = jnp.asarray(triangles[selected], dtype=jnp.int32)
        self.edge_vectors = jnp.asarray(edges[selected], dtype=dtype)
        self.vertex_valid = jnp.asarray(vv[selected])
        self.face_valid = jnp.asarray(fv[selected])
        self.edge_valid = jnp.asarray(ev[selected])
        self.bounding_radii = jnp.where(
            particles.active_mask, jnp.asarray(bounds[selected], dtype=dtype), 0.0
        )
        self.volumes = jnp.where(
            particles.active_mask, jnp.asarray(volumes[selected], dtype=dtype), 0.0
        )
        self.template_cores = template_cores
        self.core_pack = core_pack
        self.maximum_vertices = nv
        self.maximum_faces = nf
        self.maximum_edges = ne
        prepared_payload: dict[str, object] = {
            "kind": "prepared-convex-shape-set",
            "plan": plan.plan_id,
            "bodies": bodies.prepared_id,
            "max_vertices": nv,
            "max_faces": nf,
            "max_edges": ne,
        }
        if core_pack is not None:
            prepared_payload["core_pack"] = core_pack.pack_id
        self.prepared_id = canonical_fingerprint(prepared_payload)

    @property
    def particles(self) -> ParticleDiscretization:
        return self.bodies.particles

    @property
    def material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.bodies.material_ids

    @property
    def contact_material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.material_ids

    @property
    def shape_kind(self) -> CompliantContactShapeKind:
        return self.plan.shape_kind

    @property
    def shape_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return self.prepared_id

    @property
    def routes_per_pair(self) -> int:  # ty: ignore[incompatible-property-override]
        match self.plan.contact_method:
            case "sat-single":
                return 1
            case "gjk-epa-manifold":
                return 4
            case _ as unreachable:
                assert_never(unreachable)

    def evaluate_signed_field_query(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        world_points: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> PosedSignedFieldQueryResult:
        """Exact Euclidean signed distance to the (optionally rounded) convex solid."""
        local, indices, scale, supported = posed_signed_field_coordinates(
            kinematics,
            body_indices,
            world_points,
            self.bodies.particles.active_mask,
            shape_scale=shape_scale,
        )

        def query(route: tuple[Array, Array]) -> Array:
            point, body = route
            return _convex_signed_distance(
                point,
                self.vertices[body][self.triangle_indices[body]],
                self.face_normals[body],
                self.face_valid[body],
            )

        # One prepared maximum-face working set, not queries × maximum_faces.
        core_sd = jax.lax.map(query, (local, indices))
        value = scale * (
            core_sd - jnp.asarray(self.plan.rounding_margin, dtype=local.dtype)
        )
        return exact_signed_field_result(value, supported, self.shape_id)

    def _sat_pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        maximum_contact_routes: int,
        /,
    ) -> RigidContactGeometryBatch:
        left, right = pairs.left_indices, pairs.right_indices
        rotation = quaternion_rotation_matrix(kinematics.orientation)
        vertices = kinematics.position[:, None, :] + contract(
            "...ij,...vj->...vi", rotation, self.vertices * shape_scale[:, None, None]
        )
        normals = contract("...ij,...fj->...fi", rotation, self.face_normals)
        edges = contract("...ij,...ej->...ei", rotation, self.edge_vectors)

        def packed(indices: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
            return (
                vertices[indices],
                normals[indices],
                edges[indices],
                self.vertex_valid[indices],
                self.face_valid[indices],
                self.edge_valid[indices],
            )

        normal, gap, point, feature, margin, finite, _ = jax.vmap(_packed_sat)(
            packed(left), packed(right)
        )
        valid = pairs.valid & (left != right) & finite
        left_arm, right_arm = (
            point - kinematics.position[left],
            point - kinematics.position[right],
        )
        relative = (
            kinematics.velocity[left]
            + jnp.cross(kinematics.angular_velocity[left], left_arm)
            - kinematics.velocity[right]
            - jnp.cross(kinematics.angular_velocity[right], right_arm)
        )
        normal_velocity = jnp.sum(relative * normal, axis=-1)
        keys = pair_key_space.keys(pairs)
        geometry = RigidContactGeometry(
            normal,
            gap,
            jnp.where(valid, jnp.maximum(-gap, 0.0), 0.0),
            jnp.zeros_like(gap),
            point,
            left_arm,
            right_arm,
            left_arm,
            right_arm,
            relative,
            normal_velocity,
            relative - normal_velocity[:, None] * normal,
            kinematics.angular_velocity[left],
            kinematics.angular_velocity[right],
            keys.keys,
            feature,
            feature,
            valid,
            (~finite).astype(jnp.int32),
            margin,
            jnp.all(~pairs.valid | valid),
            "rigid-contact:convex-sat",
            left,
            right,
            normal,
            jnp.ones_like(gap),
            jnp.zeros_like(valid),
            margin,
            jnp.zeros_like(gap),
        )
        return bounded_contact_geometry(
            geometry,
            keys,
            maximum_contact_routes,
            self.shape_id,
            left_material_ids=self.material_ids[left],
            right_material_ids=self.material_ids[right],
        )

    def _manifold_pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        maximum_contact_routes: int,
        distance_tolerance: float,
        /,
    ) -> RigidContactGeometryBatch:
        pack = self.core_pack
        if pack is None:
            raise RuntimeError(
                "PreparedConvexShapeSet requires core_pack for gjk-epa-manifold."
            )
        left, right = pairs.left_indices, pairs.right_indices
        rotation = quaternion_rotation_matrix(kinematics.orientation)
        template_ids = self.plan.owner_template_ids
        single_gauss_map = (
            self.template_cores[0].gauss_map if len(self.template_cores) == 1 else None
        )
        clip_policy = ContactManifoldClipPolicy(
            speculative_distance=max(float(distance_tolerance), 1.0e-9)
        )

        def eval_one_pair(
            idx_l: Array, idx_r: Array
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
            core_a = _extract_scaled_polytope_from_pack(
                pack,
                template_ids[idx_l],
                shape_scale[idx_l],
                gauss_map=single_gauss_map,
            )
            core_b = _extract_scaled_polytope_from_pack(
                pack,
                template_ids[idx_r],
                shape_scale[idx_r],
                gauss_map=single_gauss_map,
            )
            manifold = convex_core_contact_manifold(
                core_a,
                kinematics.position[idx_l],
                rotation[idx_l],
                core_b,
                kinematics.position[idx_r],
                rotation[idx_r],
                clip_policy=clip_policy,
            )
            return (
                manifold.points_a,
                manifold.points_b,
                manifold.normal,
                manifold.signed_distances,
                manifold.active_mask,
                manifold.proximity_admissibility.eligible,
                manifold.regularity_margin,
                manifold.clip_overflow,
            )

        pts_a, pts_b, normal_ab, sd_4, active_4, eligible, reg_margin, clip_ov = jax.vmap(
            eval_one_pair
        )(left, right)

        # DEM normal points from right (B) toward left (A); manifold.normal is A -> B.
        pair_ok = pairs.valid & (left != right)
        normal_dem_pair = -normal_ab
        pair_finite = (
            eligible
            & jnp.all(jnp.isfinite(normal_dem_pair), axis=-1)
            & jnp.all(jnp.isfinite(sd_4), axis=-1)
            & jnp.all(jnp.isfinite(pts_a), axis=(-2, -1))
            & jnp.all(jnp.isfinite(pts_b), axis=(-2, -1))
        )
        pair_admissible = pair_finite & ~clip_ov

        left_rep = jnp.repeat(left, 4)
        right_rep = jnp.repeat(right, 4)
        pair_ok_rep = jnp.repeat(pair_ok, 4)
        pair_finite_rep = jnp.repeat(pair_finite, 4)
        clip_ov_rep = jnp.repeat(clip_ov, 4)
        pair_admissible_rep = jnp.repeat(pair_admissible, 4)
        normal = jnp.repeat(normal_dem_pair, 4, axis=0)
        gap = sd_4.reshape((-1,))
        point = (0.5 * (pts_a + pts_b)).reshape((-1, 3))
        margin = jnp.repeat(reg_margin, 4)
        slots = jnp.tile(jnp.arange(4, dtype=jnp.int32), left.shape[0])
        valid = pair_ok_rep & active_4.reshape((-1,)) & pair_admissible_rep
        # Bit 0: nonfinite/ineligible proximity; bit 1: face-clipping polygon overflow.
        degeneracy_code = (pair_ok_rep & ~pair_finite_rep).astype(jnp.int32) | (
            (pair_ok_rep & clip_ov_rep).astype(jnp.int32) << jnp.int32(1)
        )

        left_arm = point - kinematics.position[left_rep]
        right_arm = point - kinematics.position[right_rep]
        relative = (
            kinematics.velocity[left_rep]
            + jnp.cross(kinematics.angular_velocity[left_rep], left_arm)
            - kinematics.velocity[right_rep]
            - jnp.cross(kinematics.angular_velocity[right_rep], right_arm)
        )
        normal_velocity = jnp.sum(relative * normal, axis=-1)

        base = pair_key_space.keys(pairs)
        raw_keys = jnp.repeat(base.keys, 4, axis=0)
        slot_keys = raw_keys.at[:, 3].set(slots.astype(raw_keys.dtype))
        slot_keys = jnp.where(
            valid[:, None], slot_keys, jnp.asarray(-1, dtype=slot_keys.dtype)
        )
        keys = ParticlePairKeys(
            slot_keys, valid, base.successful, pair_key_space.key_space_id
        )
        geometry = RigidContactGeometry(
            normal,
            gap,
            jnp.where(valid, jnp.maximum(-gap, 0.0), 0.0),
            jnp.zeros_like(gap),
            point,
            left_arm,
            right_arm,
            left_arm,
            right_arm,
            relative,
            normal_velocity,
            relative - normal_velocity[:, None] * normal,
            kinematics.angular_velocity[left_rep],
            kinematics.angular_velocity[right_rep],
            slot_keys,
            slots,
            slots,
            valid,
            degeneracy_code,
            margin,
            jnp.all(~pair_ok | pair_admissible),
            "rigid-contact:convex-gjk-epa-manifold",
            left_rep,
            right_rep,
            normal,
            jnp.ones_like(gap),
            jnp.zeros_like(valid),
            margin,
            jnp.zeros_like(gap),
        )
        return bounded_contact_geometry(
            geometry,
            keys,
            maximum_contact_routes,
            self.shape_id,
            left_material_ids=self.material_ids[left_rep],
            right_material_ids=self.material_ids[right_rep],
        )

    def pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        /,
        *,
        maximum_contact_routes: int,
        center_geometry: ParticlePairGeometry | None = None,
        distance_tolerance: float = 1.0e-12,
    ) -> RigidContactGeometryBatch:
        del center_geometry
        match self.plan.contact_method:
            case "sat-single":
                return self._sat_pair_geometry(
                    kinematics,
                    shape_scale,
                    pairs,
                    pair_key_space,
                    maximum_contact_routes,
                )
            case "gjk-epa-manifold":
                return self._manifold_pair_geometry(
                    kinematics,
                    shape_scale,
                    pairs,
                    pair_key_space,
                    maximum_contact_routes,
                    distance_tolerance,
                )
            case _ as unreachable:
                assert_never(unreachable)


def _convex_signed_distance(
    point: Array, triangles: Array, normals: Array, face_valid: Array, /
) -> Array:
    """Closest points lie on a face interior or one of its closed edges."""
    first = triangles[:, 0, :]
    signed_plane = jnp.sum((point[None, :] - first) * normals, axis=-1)
    projection = point[None, :] - signed_plane[:, None] * normals
    ends = jnp.roll(triangles, -1, axis=1)
    edges = ends - triangles
    edge_cross = jnp.cross(edges, projection[:, None, :] - triangles)
    projected_inside = jnp.all(
        jnp.sum(edge_cross * normals[:, None, :], axis=-1) >= 0.0, axis=-1
    )
    edge_squared = jnp.sum(edges * edges, axis=-1)
    fraction = jnp.sum((point[None, None, :] - triangles) * edges, axis=-1) / jnp.where(
        face_valid[:, None], edge_squared, 1.0
    )
    closest_edge = triangles + jnp.clip(fraction, 0.0, 1.0)[:, :, None] * edges
    edge_distance_squared = jnp.min(
        jnp.sum((point[None, None, :] - closest_edge) ** 2, axis=-1), axis=-1
    )
    face_distance_squared = jnp.where(
        projected_inside, signed_plane**2, edge_distance_squared
    )
    distance = jnp.sqrt(jnp.min(jnp.where(face_valid, face_distance_squared, jnp.inf)))
    inside = jnp.all(~face_valid | (signed_plane <= 0.0))
    return jnp.where(inside, -distance, distance)


def _packed_sat(
    left: tuple[Array, Array, Array, Array, Array, Array],
    right: tuple[Array, Array, Array, Array, Array, Array],
    /,
    *,
    axis_tolerance: float = 1.0e-12,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    lv, ln, le, lvv, lfv, lev = left
    rv, rn, re, rvv, rfv, rev = right
    left_norm = jnp.sqrt(jnp.sum(le * le, axis=-1))
    right_norm = jnp.sqrt(jnp.sum(re * re, axis=-1))
    le = le / jnp.where(lev, left_norm, 1.0)[:, None]
    re = re / jnp.where(rev, right_norm, 1.0)[:, None]
    edge_axes = jnp.cross(le[:, None, :], re[None, :, :]).reshape((-1, 3))
    axes = jnp.concatenate((ln, rn, edge_axes), axis=0)
    norms = jnp.sqrt(jnp.sum(axes * axes, axis=-1))
    valid = jnp.concatenate((lfv, rfv, (lev[:, None] & rev[None, :]).reshape((-1,)))) & (
        norms > axis_tolerance
    )
    axes = axes / jnp.where(valid, norms, 1.0)[:, None]
    lp = contract("ad,vd->av", axes, lv)
    rp = contract("ad,vd->av", axes, rv)
    lmin = jnp.min(jnp.where(lvv[None, :], lp, jnp.inf), axis=-1)
    lmax = jnp.max(jnp.where(lvv[None, :], lp, -jnp.inf), axis=-1)
    rmin = jnp.min(jnp.where(rvv[None, :], rp, jnp.inf), axis=-1)
    rmax = jnp.max(jnp.where(rvv[None, :], rp, -jnp.inf), axis=-1)
    positive_gap, negative_gap = lmin - rmax, rmin - lmax
    gap = jnp.where(valid, jnp.maximum(positive_gap, negative_gap), -jnp.inf)
    selected = jnp.argmax(gap)
    normal = jnp.where(
        positive_gap[selected] >= negative_gap[selected], axes[selected], -axes[selected]
    )
    left_projection = lv @ normal
    right_projection = rv @ normal
    left_witness = lv[jnp.argmin(jnp.where(lvv, left_projection, jnp.inf))]
    right_witness = rv[jnp.argmax(jnp.where(rvv, right_projection, -jnp.inf))]
    point = 0.5 * (left_witness + right_witness)
    margin = jnp.min(jnp.where(valid, jnp.abs(gap - gap[selected]), jnp.inf))
    finite = (
        jnp.any(valid)
        & jnp.all(jnp.isfinite(normal))
        & jnp.isfinite(gap[selected])
        & jnp.all(jnp.isfinite(point))
    )
    return (
        normal,
        gap[selected],
        point,
        selected.astype(jnp.int32),
        margin,
        finite,
        jnp.sum(valid, dtype=jnp.int32),
    )


__all__ = [
    "ConvexContactMethod",
    "ConvexContactResult",
    "ConvexShapeSetPlan",
    "PreparedConvexShapeSet",
    "ConvexShapePlan",
    "PreparedConvexShape",
    "convex_sat_contact",
]
