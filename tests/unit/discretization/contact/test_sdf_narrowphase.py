#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization.contact._guarantee import ContactGuaranteeLevel
from phydrax.discretization.contact._sdf_narrowphase import (
    mesh_sdf_contact,
    SDFNarrowphasePolicy,
    SDFNarrowphaseReason,
    segment_sdf_contact,
    SubgridSDFContactGeometry,
    tetrahedron_sdf_contact,
    triangle_sdf_contact,
    vertex_sdf_contact,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
)
from phydrax.geometry import Box, Sphere


pytestmark = pytest.mark.strict_jax


def _box_triangle_mesh(
    center: tuple[float, float, float], half_extents: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Build an outward-oriented 12-triangle mesh of an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    verts = np.asarray(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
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
    return verts, faces


def _sphere_sdf(
    radius: float = 0.75,
    *,
    coarse_dims: tuple[int, int, int] = (6, 6, 6),
    subgrid_size: int = 4,
    box_half: float = 1.2,
) -> PreparedQuantizedSubgridSDF:
    sphere = Sphere((0.0, 0.0, 0.0), radius).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=coarse_dims,
        subgrid_size=subgrid_size,
        quantization="uint16",
        narrow_band_relative=0.15,
        linearity_tolerance=1.0e-5,
        lower_bound=(-box_half, -box_half, -box_half),
        upper_bound=(box_half, box_half, box_half),
    )
    return build_quantized_subgrid_sdf(sphere, plan)


def test_subgrid_sdf_contact_geometry_pose_and_evaluate() -> None:
    sdf = _sphere_sdf(radius=0.75)
    angle = 0.5 * np.pi
    quat = jnp.asarray(
        [np.cos(0.5 * angle), 0.0, 0.0, np.sin(0.5 * angle)], dtype=jnp.float64
    )
    pos = jnp.asarray([1.5, -0.5, 0.25], dtype=jnp.float64)
    geom = SubgridSDFContactGeometry(sdf, position=pos, orientation=quat)
    phx.typing.validate(geom)

    assert geom.ambient_dimension == 3
    assert geom.guarantee_level is ContactGuaranteeLevel.PRACTICAL_CONSERVATIVE
    assert geom.quantization_error_bound == sdf.quantization_error_bound
    np.testing.assert_allclose(
        geom.feature_policy.proxy_error,
        jnp.asarray([sdf.quantization_error_bound], dtype=jnp.float64),
    )

    pts = jnp.asarray(
        [[1.5 + 0.9, -0.5, 0.25], [1.5, -0.5 + 0.6, 0.25]], dtype=jnp.float64
    )
    ev = geom.evaluate(pts)
    assert bool(ev.finite)
    assert bool(ev.successful)
    np.testing.assert_allclose(ev.signed_distance, [0.15, -0.15], atol=5.0e-3)
    # Piecewise-trilinear cell-face normal error is O(h_f / (2R)) ~ 0.08 at h_f = 0.1.
    np.testing.assert_allclose(ev.normal, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=0.10)

    b_lo, b_hi = geom.bounds()
    np.testing.assert_allclose(b_lo, pos - 1.2, atol=1.0e-5)
    np.testing.assert_allclose(b_hi, pos + 1.2, atol=1.0e-5)


def test_vertex_sdf_contact_and_medial_axis_fallback() -> None:
    # Odd fine resolution (5 * 5 = 25 cells) centers a symmetric cell on (0, 0, 0)
    # where all 8 corners have equal SDF value and analytical gradient is identically zero.
    sdf = _sphere_sdf(radius=0.75, coarse_dims=(5, 5, 5), subgrid_size=5, box_half=1.2)
    policy = SDFNarrowphasePolicy(contact_distance=0.05, gradient_floor=1.0e-5)
    verts = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.70, 0.0, 0.0],
            [0.95, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    res = eqx.filter_jit(vertex_sdf_contact)(sdf, verts, policy=policy)
    phx.typing.validate(res)

    # Center point triggers explicit medial-axis fallback with unit normal and admissibility flag.
    assert bool(res.medial_axis_fallback[0])
    assert not bool(res.medial_axis_fallback[1])
    assert not bool(res.medial_axis_fallback[2])
    medial_bit = int(SDFNarrowphaseReason.MEDIAL_AXIS_FALLBACK)
    assert bool((res.admissibility.reason_bits[0] & medial_bit) != 0)
    assert not bool(res.admissibility.eligible[0])
    assert bool(res.admissibility.eligible[1])

    # Active mask reflects contact_distance = 0.05.
    np.testing.assert_array_equal(res.active, [True, True, False])
    np.testing.assert_allclose(res.signed_distance[1], -0.05, atol=8.0e-3)
    np.testing.assert_allclose(res.normal[1], [1.0, 0.0, 0.0], atol=2.0e-2)
    np.testing.assert_allclose(
        jnp.linalg.norm(res.normal, axis=-1),
        jnp.ones((3,), dtype=jnp.float64),
        atol=1.0e-12,
    )


def test_segment_sdf_contact_golden_section_interior_and_endpoints() -> None:
    sdf = _sphere_sdf(radius=0.75)
    policy = SDFNarrowphasePolicy(contact_distance=0.1, golden_section_iterations=16)

    starts = jnp.asarray(
        [
            [-1.0, 0.65, 0.0],  # Interior minimum at x = 0 (t = 0.4)
            [0.70, 0.0, 0.0],  # Endpoint t = 0 minimum
            [1.40, 0.0, 0.0],  # Endpoint t = 1 minimum
        ],
        dtype=jnp.float64,
    )
    ends = jnp.asarray(
        [
            [1.5, 0.65, 0.0],
            [1.4, 0.0, 0.0],
            [0.72, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    res = eqx.filter_jit(segment_sdf_contact)(sdf, starts, ends, policy=policy)
    phx.typing.validate(res)

    assert bool(jnp.all(res.active))
    np.testing.assert_allclose(res.barycentric[0], [0.6, 0.4], atol=5.0e-3)
    np.testing.assert_allclose(res.witness_point[0], [0.0, 0.65, 0.0], atol=1.0e-2)
    np.testing.assert_allclose(res.signed_distance[0], -0.10, atol=5.0e-3)
    np.testing.assert_allclose(res.normal[0], [0.0, 1.0, 0.0], atol=0.10)

    np.testing.assert_allclose(res.barycentric[1], [1.0, 0.0], atol=1.0e-6)
    np.testing.assert_allclose(res.signed_distance[1], -0.05, atol=5.0e-3)
    np.testing.assert_allclose(res.barycentric[2], [0.0, 1.0], atol=1.0e-6)
    np.testing.assert_allclose(res.signed_distance[2], -0.03, atol=5.0e-3)


def test_triangle_sdf_contact_cull_pgd_and_quaternary_refinement() -> None:
    # Small fine sphere SDF shifted away from a large floor triangle's centroid and vertices.
    small_sdf = _sphere_sdf(
        radius=0.35, coarse_dims=(6, 6, 6), subgrid_size=4, box_half=0.6
    )
    geom = SubgridSDFContactGeometry(
        small_sdf,
        position=jnp.asarray([1.5, 0.5, 0.0], dtype=jnp.float64),
    )

    # Batch of 3 triangles:
    # 0: distant separated triangle (must be circumscribed-sphere culled)
    # 1: small grazing triangle directly above sphere
    # 2: huge floor triangle (edge ~14) whose centroid & vertices are far outside the sphere,
    #    requiring quaternary 1-to-4 subdivision to locate penetration at (1.5, 0.5, 0.25).
    v0 = jnp.asarray(
        [
            [5.0, 5.0, 5.0],
            [1.1, 0.2, 0.30],
            [-6.0, -6.0, 0.25],
        ],
        dtype=jnp.float64,
    )
    v1 = jnp.asarray(
        [
            [5.4, 5.0, 5.0],
            [1.9, 0.2, 0.30],
            [8.0, -6.0, 0.25],
        ],
        dtype=jnp.float64,
    )
    v2 = jnp.asarray(
        [
            [5.0, 5.4, 5.0],
            [1.5, 1.0, 0.30],
            [-2.0, 9.0, 0.25],
        ],
        dtype=jnp.float64,
    )
    policy = SDFNarrowphasePolicy(
        contact_distance=0.02,
        triangle_refinement_levels=2,
        triangle_refinement_ratio=0.0625,
        triangle_max_candidates=8,
        pgd_iterations=32,
    )
    res = eqx.filter_jit(triangle_sdf_contact)(geom, v0, v1, v2, policy=policy)
    phx.typing.validate(res)

    assert bool(res.culled[0]) and not bool(res.active[0])
    assert bool(res.admissibility.eligible[0])
    assert int(res.admissibility.reason_bits[0]) == 0
    assert not bool(res.culled[1]) and bool(res.active[1])
    assert not bool(res.culled[2]) and bool(res.active[2])

    # Simplex invariants on barycentric weights.
    assert bool(jnp.all(res.barycentric >= -1.0e-12))
    np.testing.assert_allclose(jnp.sum(res.barycentric, axis=-1), 1.0, atol=1.0e-12)

    # Small triangle witness directly above sphere center at z = 0.30 (depth = -0.05).
    np.testing.assert_allclose(res.witness_point[1], [1.5, 0.5, 0.30], atol=2.0e-2)
    np.testing.assert_allclose(res.signed_distance[1], -0.05, atol=8.0e-3)
    np.testing.assert_allclose(res.normal[1], [0.0, 0.0, 1.0], atol=0.10)

    # Huge floor triangle refined witness at (1.5, 0.5, 0.25) (depth = -0.10).
    np.testing.assert_allclose(res.witness_point[2], [1.5, 0.5, 0.25], atol=4.0e-2)
    np.testing.assert_allclose(res.signed_distance[2], -0.10, atol=1.0e-2)
    np.testing.assert_allclose(res.normal[2], [0.0, 0.0, 1.0], atol=0.12)


def test_tetrahedron_sdf_contact_3_simplex_pgd() -> None:
    sdf = _sphere_sdf(radius=0.75)
    policy = SDFNarrowphasePolicy(contact_distance=0.05, pgd_iterations=32)

    # Tet 0: face lies on plane z = 0.65 directly over sphere pole -> closest point (0, 0, 0.65).
    # Tet 1: far separated -> culled.
    v0 = jnp.asarray([[-0.5, -0.5, 0.65], [4.0, 4.0, 4.0]], dtype=jnp.float64)
    v1 = jnp.asarray([[0.6, -0.4, 0.65], [4.5, 4.0, 4.0]], dtype=jnp.float64)
    v2 = jnp.asarray([[0.0, 0.6, 0.65], [4.0, 4.5, 4.0]], dtype=jnp.float64)
    v3 = jnp.asarray([[0.0, 0.0, 1.25], [4.0, 4.0, 4.5]], dtype=jnp.float64)

    res = eqx.filter_jit(tetrahedron_sdf_contact)(sdf, v0, v1, v2, v3, policy=policy)
    phx.typing.validate(res)

    assert not bool(res.culled[0]) and bool(res.active[0])
    assert bool(res.culled[1]) and not bool(res.active[1])
    assert bool(res.admissibility.eligible[1])
    assert int(res.admissibility.reason_bits[1]) == 0
    assert bool(jnp.all(res.barycentric >= -1.0e-12))
    np.testing.assert_allclose(jnp.sum(res.barycentric, axis=-1), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(res.witness_point[0], [0.0, 0.0, 0.65], atol=2.0e-2)
    np.testing.assert_allclose(res.signed_distance[0], -0.10, atol=8.0e-3)
    np.testing.assert_allclose(res.normal[0], [0.0, 0.0, 1.0], atol=0.10)


def test_mesh_sdf_contact_symmetric_two_pass_and_4_point_reduction() -> None:
    box_geom = Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.15,
        lower_bound=(-0.8, -0.8, -0.8),
        upper_bound=(0.8, 0.8, 0.8),
    )
    box_sdf = build_quantized_subgrid_sdf(box_geom, plan)

    # Box A at origin, Box B shifted along +z by 0.90 (flat face overlap of depth 0.10).
    pos_a = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    pos_b = jnp.asarray([0.0, 0.0, 0.90], dtype=jnp.float64)
    geom_a = SubgridSDFContactGeometry(box_sdf, position=pos_a)
    geom_b = SubgridSDFContactGeometry(box_sdf, position=pos_b)
    verts_a, faces_a = _box_triangle_mesh((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    verts_b, faces_b = _box_triangle_mesh((0.0, 0.0, 0.90), (0.5, 0.5, 0.5))

    policy = SDFNarrowphasePolicy(
        contact_distance=0.02,
        triangle_refinement_levels=1,
        max_clusters=4,
        max_contacts_per_cluster=4,
    )
    res_ab = eqx.filter_jit(mesh_sdf_contact)(
        geom_a, verts_a, faces_a, geom_b, verts_b, faces_b, policy=policy
    )
    phx.typing.validate(res_ab)
    assert res_ab.signed_distance.shape == (
        policy.max_clusters * policy.max_contacts_per_cluster,
    )
    active_ab = np.asarray(res_ab.active, dtype=np.bool_)
    assert np.count_nonzero(active_ab) >= 1

    # Deepest penetration matches 0.10 overlap with +z normal (from A to B).
    min_dist_ab = float(np.min(np.asarray(res_ab.signed_distance)[active_ab]))
    np.testing.assert_allclose(min_dist_ab, -0.10, atol=1.5e-2)
    deepest_idx = int(
        np.argmin(np.where(active_ab, np.asarray(res_ab.signed_distance), np.inf))
    )
    np.testing.assert_allclose(res_ab.normal[deepest_idx], [0.0, 0.0, 1.0], atol=5.0e-2)

    # Symmetric swap (B, A): same penetration depth, opposite normal.
    res_ba = mesh_sdf_contact(
        geom_b, verts_b, faces_b, geom_a, verts_a, faces_a, policy=policy
    )
    active_ba = np.asarray(res_ba.active, dtype=np.bool_)
    assert np.count_nonzero(active_ba) >= 1
    min_dist_ba = float(np.min(np.asarray(res_ba.signed_distance)[active_ba]))
    np.testing.assert_allclose(min_dist_ba, min_dist_ab, atol=5.0e-3)
    deepest_ba = int(
        np.argmin(np.where(active_ba, np.asarray(res_ba.signed_distance), np.inf))
    )
    np.testing.assert_allclose(res_ba.normal[deepest_ba], [0.0, 0.0, -1.0], atol=5.0e-2)

    # Well-separated meshes produce zero active contacts.
    geom_far = SubgridSDFContactGeometry(
        box_sdf, position=jnp.asarray([0.0, 0.0, 3.0], dtype=jnp.float64)
    )
    verts_far, faces_far = _box_triangle_mesh((0.0, 0.0, 3.0), (0.5, 0.5, 0.5))
    res_sep = mesh_sdf_contact(
        geom_a, verts_a, faces_a, geom_far, verts_far, faces_far, policy=policy
    )
    assert not bool(jnp.any(res_sep.active))


def test_narrowphase_jvp_and_vjp_match_finite_differences() -> None:
    sdf = _sphere_sdf(radius=0.75)
    policy = SDFNarrowphasePolicy(
        contact_distance=0.5,
        golden_section_iterations=16,
        pgd_iterations=36,
        triangle_refinement_levels=0,
    )
    eps = 1.0e-5

    def check_jvp_vjp(
        fn: Callable[[jax.Array], jax.Array],
        x0: jax.Array,
        tangent: jax.Array,
        atol: float,
    ) -> None:
        primal, jvp_val = jax.jvp(fn, (x0,), (tangent,))
        vjp_grad = jax.grad(fn)(x0)
        assert bool(jnp.isfinite(primal))
        assert bool(jnp.isfinite(jvp_val))
        assert bool(jnp.all(jnp.isfinite(vjp_grad)))
        # Exact JVP/VJP transpose consistency.
        np.testing.assert_allclose(
            jvp_val, jnp.sum(vjp_grad * tangent), rtol=1.0e-10, atol=1.0e-10
        )
        # Central finite-difference directional derivative check.
        fd = (fn(x0 + eps * tangent) - fn(x0 - eps * tangent)) / (2.0 * eps)
        np.testing.assert_allclose(jvp_val, fd, rtol=1.0e-4, atol=atol)

    # 1. Vertex contact w.r.t. query point.
    v_pt = jnp.asarray([0.631, 0.317, -0.211], dtype=jnp.float64)
    v_tan = jnp.asarray([0.4, -0.7, 0.5], dtype=jnp.float64)
    check_jvp_vjp(
        lambda x: vertex_sdf_contact(sdf, x, policy=policy).signed_distance,
        v_pt,
        v_tan,
        atol=1.0e-5,
    )

    # 2. Vertex contact w.r.t. posed SubgridSDFContactGeometry translation.
    geom_base = SubgridSDFContactGeometry(sdf)
    pose0 = jnp.asarray([0.11, -0.07, 0.05], dtype=jnp.float64)
    pose_tan = jnp.asarray([-0.3, 0.6, 0.2], dtype=jnp.float64)
    quat0 = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    check_jvp_vjp(
        lambda p: (
            vertex_sdf_contact(
                geom_base.with_pose(p, quat0), v_pt, policy=policy
            ).signed_distance
        ),
        pose0,
        pose_tan,
        atol=1.0e-5,
    )

    # 3. Segment contact w.r.t. endpoints at interior minimum.
    seg0 = jnp.asarray([[-0.9, 0.68, 0.05], [1.1, 0.68, 0.05]], dtype=jnp.float64)
    seg_tan = jnp.asarray([[0.1, 0.5, -0.2], [-0.1, 0.4, 0.3]], dtype=jnp.float64)
    check_jvp_vjp(
        lambda s: segment_sdf_contact(sdf, s[0], s[1], policy=policy).signed_distance,
        seg0,
        seg_tan,
        atol=2.0e-3,
    )

    # 4. Triangle contact w.r.t. vertices at interior face minimum.
    tri0 = jnp.asarray(
        [[-0.45, -0.35, 0.68], [0.55, -0.35, 0.68], [0.05, 0.55, 0.68]],
        dtype=jnp.float64,
    )
    tri_tan = jnp.asarray(
        [[0.0, 0.0, 0.5], [0.0, 0.0, 0.3], [0.0, 0.0, 0.7]],
        dtype=jnp.float64,
    )
    check_jvp_vjp(
        lambda t: (
            triangle_sdf_contact(sdf, t[0], t[1], t[2], policy=policy).signed_distance
        ),
        tri0,
        tri_tan,
        atol=2.0e-3,
    )

    # 5. Tetrahedron contact w.r.t. vertices.
    tet0 = jnp.asarray(
        [
            [-0.45, -0.35, 0.68],
            [0.55, -0.35, 0.68],
            [0.05, 0.55, 0.68],
            [0.05, 0.05, 1.20],
        ],
        dtype=jnp.float64,
    )
    tet_tan = jnp.asarray(
        [[0.0, 0.0, 0.4], [0.0, 0.0, 0.2], [0.0, 0.0, 0.6], [0.0, 0.0, 0.1]],
        dtype=jnp.float64,
    )
    check_jvp_vjp(
        lambda q: (
            tetrahedron_sdf_contact(
                sdf, q[0], q[1], q[2], q[3], policy=policy
            ).signed_distance
        ),
        tet0,
        tet_tan,
        atol=2.0e-3,
    )


def test_mesh_sdf_contact_surfaces_cluster_overflow_in_admissibility() -> None:
    box_geom = Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)).compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(6, 6, 6),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.15,
        lower_bound=(-0.8, -0.8, -0.8),
        upper_bound=(0.8, 0.8, 0.8),
    )
    box_sdf = build_quantized_subgrid_sdf(box_geom, plan)
    geom_a = SubgridSDFContactGeometry(
        box_sdf, position=jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    )
    # Deeply nested overlapping box so faces with all 6 orthogonal normals are active.
    geom_b = SubgridSDFContactGeometry(
        box_sdf, position=jnp.asarray([0.1, 0.1, 0.1], dtype=jnp.float64)
    )
    verts_a, faces_a = _box_triangle_mesh((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    verts_b, faces_b = _box_triangle_mesh((0.1, 0.1, 0.1), (0.5, 0.5, 0.5))

    # Restrict max_clusters=1 with high cluster_normal_dot so orthogonal faces overflow.
    tight_policy = SDFNarrowphasePolicy(
        contact_distance=0.02,
        triangle_refinement_levels=0,
        cluster_normal_dot=0.99,
        max_clusters=1,
        max_contacts_per_cluster=4,
    )
    res_ov = eqx.filter_jit(mesh_sdf_contact)(
        geom_a, verts_a, faces_a, geom_b, verts_b, faces_b, policy=tight_policy
    )
    phx.typing.validate(res_ov)
    assert bool(res_ov.cluster_overflow)
    assert not bool(res_ov.admissibility.globally_eligible)
    overflow_bit = int(SDFNarrowphaseReason.CLUSTER_OVERFLOW)
    assert bool(jnp.all((res_ov.admissibility.reason_bits & overflow_bit) != 0))

    # With sufficient cluster capacity (max_clusters=16), no cluster overflow occurs.
    ample_policy = SDFNarrowphasePolicy(
        contact_distance=0.02,
        triangle_refinement_levels=0,
        cluster_normal_dot=0.99,
        max_clusters=16,
        max_contacts_per_cluster=4,
    )
    res_ok = mesh_sdf_contact(
        geom_a, verts_a, faces_a, geom_b, verts_b, faces_b, policy=ample_policy
    )
    assert not bool(res_ok.cluster_overflow)
    assert bool(jnp.all((res_ok.admissibility.reason_bits & overflow_bit) == 0))
