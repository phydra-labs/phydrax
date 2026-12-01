#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for 3D face clipping, 4-point manifold reduction, and active-edge validation."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.contact._face_clipping import (
    build_triangle_mesh_edge_adjacency,
    clip_polygon_polygon_2d,
    clip_segment_segment_2d,
    ContactManifoldClipPolicy,
    convex_core_contact_manifold,
    reduce_contact_manifold_4pt,
    validate_triangle_adjacency_contact,
)
from phydrax.geometry._convex_core import ConvexCoreParameters


def _rot_x(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=jnp.float64)


def _rot_y(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=jnp.float64)


def _rot_z(angle: float) -> jax.Array:
    c = math.cos(angle)
    s = math.sin(angle)
    return jnp.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=jnp.float64)


def _polygon_area_2d(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _convex_quad_area_2d(pts4: np.ndarray) -> float:
    center = np.mean(pts4, axis=0)
    angles = np.arctan2(pts4[:, 1] - center[1], pts4[:, 0] - center[0])
    ordered = pts4[np.argsort(angles)]
    return _polygon_area_2d(ordered)


@pytest.mark.strict_jax
def test_box_on_box_rotated_45_deg_octagonal_clip_and_4pt_quad_reduction() -> None:
    """Two unit boxes rotated 45 deg produce an 8-gon clip reduced to a max-area 4-pt quad."""
    # Direct 2D Sutherland-Hodgman check on [-1, 1]^2 vs 45-deg rotated square.
    sq_a = jnp.asarray(
        ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), dtype=jnp.float64
    )
    r2 = math.sqrt(2.0)
    sq_b = jnp.asarray(((r2, 0.0), (0.0, r2), (-r2, 0.0), (0.0, -r2)), dtype=jnp.float64)
    clipped_2d, clip_cnt, overflow = clip_polygon_polygon_2d(
        sq_b, 4, sq_a, 4, max_polygon_vertices=16
    )
    assert not bool(overflow)
    assert int(clip_cnt) == 8
    oct_area = _polygon_area_2d(np.asarray(clipped_2d[:8]))
    # Exact area of the regular octagon = intersection of [-1, 1]^2 and its 45-deg copy: 8*(sqrt(2) - 1).
    np.testing.assert_allclose(
        oct_area, 8.0 * (math.sqrt(2.0) - 1.0), rtol=1e-12, atol=1e-12
    )

    # Full 3D convex_core_contact_manifold check on two 2x2x2 boxes rotated 45 deg around z.
    box = ConvexCoreParameters.box((1.0, 1.0, 1.0), margin=0.0)
    penetration = 0.02
    pos_a = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    pos_b = jnp.asarray((0.0, 0.0, 2.0 - penetration), dtype=jnp.float64)
    rot_a = jnp.eye(3, dtype=jnp.float64)
    rot_b = _rot_z(math.pi / 4.0)

    manifold = jax.jit(convex_core_contact_manifold)(box, pos_a, rot_a, box, pos_b, rot_b)
    assert bool(manifold.proximity_admissibility.eligible)
    assert not bool(manifold.clip_overflow)
    assert int(manifold.clipped_vertex_count) == 8
    assert int(manifold.num_contacts) == 4
    assert bool(jnp.all(manifold.active_mask))
    np.testing.assert_allclose(np.asarray(manifold.normal), (0.0, 0.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(manifold.signed_distances), -penetration, atol=1e-10
    )
    np.testing.assert_allclose(np.asarray(manifold.points_a[:, 2]), 1.0, atol=1e-10)
    np.testing.assert_allclose(
        np.asarray(manifold.points_b[:, 2]), 1.0 - penetration, atol=1e-10
    )

    # Selected 4 points must form a maximal-area inscribed square of the regular octagon:
    # Circumradius of octagon vertices is sqrt(1 + (sqrt(2)-1)^2) = sqrt(4 - 2*sqrt(2)),
    # so inscribed square area = 2 * R^2 = 8 - 4*sqrt(2) ≈ 2.34314575!
    quad_area = _convex_quad_area_2d(np.asarray(manifold.points_a[:, :2]))
    expected_max_quad = 8.0 - 4.0 * math.sqrt(2.0)
    np.testing.assert_allclose(quad_area, expected_max_quad, rtol=1e-10, atol=1e-10)

    # Equal impulses at the 4 corners balance a centered vertical load with zero net torque!
    torque = jnp.sum(
        jnp.cross(
            manifold.points_a - jnp.asarray(((0.0, 0.0, 1.0),), dtype=jnp.float64),
            0.25 * manifold.normal[None, :],
        ),
        axis=0,
    )
    np.testing.assert_allclose(np.asarray(torque), 0.0, atol=1e-10)


@pytest.mark.strict_jax
def test_parallel_cylinders_produce_two_point_manifold() -> None:
    """Two parallel cylinders touching side-to-side emit a 2-point contact segment manifold."""
    cyl = ConvexCoreParameters.cylinder(radius=0.5, half_height=1.0, margin=0.0)
    # Rotate both cylinders so their axes lie along world x-axis.
    rot = _rot_y(math.pi / 2.0)
    penetration = 0.02
    # Offset along x by 0.4 so axis overlap spans [-0.6, +1.0].
    pos_a = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    pos_b = jnp.asarray((0.4, 0.0, 1.0 - penetration), dtype=jnp.float64)

    manifold = jax.jit(convex_core_contact_manifold)(cyl, pos_a, rot, cyl, pos_b, rot)
    assert bool(manifold.proximity_admissibility.eligible)
    assert int(manifold.num_contacts) == 2
    np.testing.assert_array_equal(
        np.asarray(manifold.active_mask), (True, True, False, False)
    )
    # Curved EPA with tol=1e-8 achieves normal accuracy O(sqrt(2*tol)) ~ 1.4e-4.
    np.testing.assert_allclose(np.asarray(manifold.normal), (0.0, 0.0, 1.0), atol=5e-4)
    np.testing.assert_allclose(
        np.asarray(manifold.signed_distances[:2]), -penetration, atol=1e-5
    )
    xs = np.sort(np.asarray(manifold.points_a[:2, 0]))
    np.testing.assert_allclose(xs, (-0.6, 1.0), atol=1e-4)
    np.testing.assert_allclose(np.asarray(manifold.points_a[:2, 2]), 0.5, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(manifold.points_b[:2, 2]), 0.5 - penetration, atol=1e-4
    )

    # Margin-rounded parallel cylinders (GJK margin-overlap) achieve tight 1e-10 normal accuracy!
    cyl_m = ConvexCoreParameters.cylinder(radius=0.45, half_height=1.0, margin=0.05)
    m_round = jax.jit(convex_core_contact_manifold)(cyl_m, pos_a, rot, cyl_m, pos_b, rot)
    assert int(m_round.num_contacts) == 2
    np.testing.assert_allclose(np.asarray(m_round.normal), (0.0, 0.0, 1.0), atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(m_round.signed_distances[:2]), -penetration, atol=1e-9
    )

    # Also check cylinder lying horizontally on a flat box floor -> 2-point generator manifold.
    floor = ConvexCoreParameters.box((5.0, 5.0, 0.5), margin=0.0)
    m_cyl_floor = convex_core_contact_manifold(
        floor,
        (0.0, 0.0, -0.5),
        jnp.eye(3, dtype=jnp.float64),
        cyl,
        (0.0, 0.0, 0.5 - penetration),
        rot,
    )
    assert int(m_cyl_floor.num_contacts) == 2
    xs_cf = np.sort(np.asarray(m_cyl_floor.points_a[:2, 0]))
    np.testing.assert_allclose(xs_cf, (-1.0, 1.0), atol=1e-6)


@pytest.mark.strict_jax
def test_cone_base_vs_apex_and_slant_contacts() -> None:
    """Cone on box emits 4-pt manifold on base, 1-pt on apex, and 2-pt on slant side."""
    floor = ConvexCoreParameters.box((4.0, 4.0, 0.5), margin=0.0)
    cone = ConvexCoreParameters.cone(radius=0.6, half_height=0.8, margin=0.0)
    eye = jnp.eye(3, dtype=jnp.float64)
    pen = 0.01

    # 1. Cone standing upright on its base (base at z = -0.8 local).
    m_base = convex_core_contact_manifold(
        floor,
        (0.0, 0.0, -0.5),
        eye,
        cone,
        (0.0, 0.0, 0.8 - pen),
        eye,
    )
    assert bool(m_base.proximity_admissibility.eligible)
    assert int(m_base.num_contacts) == 4
    np.testing.assert_allclose(np.asarray(m_base.normal), (0.0, 0.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(np.asarray(m_base.signed_distances), -pen, atol=1e-6)
    # All 4 base contact points lie on the base circle of radius 0.6.
    radii = np.linalg.norm(np.asarray(m_base.points_a[:, :2]), axis=-1)
    np.testing.assert_allclose(radii, 0.6, atol=1e-6)

    # 2. Cone inverted balancing on its apex (rotate 180 deg around x -> apex at z = -0.8 world).
    rot_inv = _rot_x(math.pi)
    m_apex = convex_core_contact_manifold(
        floor,
        (0.0, 0.0, -0.5),
        eye,
        cone,
        (0.3, -0.2, 0.8 - pen),
        rot_inv,
    )
    assert bool(m_apex.proximity_admissibility.eligible)
    assert int(m_apex.num_contacts) == 1
    np.testing.assert_array_equal(
        np.asarray(m_apex.active_mask), (True, False, False, False)
    )
    np.testing.assert_allclose(np.asarray(m_apex.normal), (0.0, 0.0, 1.0), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(m_apex.points_b[0]), (0.3, -0.2, -pen), atol=1e-5
    )
    np.testing.assert_allclose(float(m_apex.signed_distances[0]), -pen, atol=1e-5)

    # 3. Cone resting on its slant side against floor -> 2-point generator manifold.
    # Slant normal in local frame is (cos_a, 0, sin_a); rotate around y so slant normal points along -z!
    slant_angle = math.atan2(0.6, 1.6)  # alpha
    # Local slant normal is (cos(alpha), 0, sin(alpha)); rotate by +(pi/2 + alpha) around y -> (0, 0, -1).
    rot_slant = _rot_y(0.5 * math.pi + slant_angle)
    # Distance from cone origin (0, 0, 0) to slant face is r * cos(alpha) - (-h) * sin(alpha)?
    # Check: base rim (r, 0, -h) dotted with (cos_a, 0, sin_a) = r cos_a - h sin_a.
    # Apex (0, 0, +h) dotted with (cos_a, 0, sin_a) = +h sin_a.
    # Since r = 2h tan(a), r cos_a - h sin_a = 2h sin_a - h sin_a = +h sin_a! Exact!
    dist_to_slant = 0.8 * math.sin(slant_angle)
    m_slant = convex_core_contact_manifold(
        floor,
        (0.0, 0.0, -0.5),
        eye,
        cone,
        (0.0, 0.0, dist_to_slant - pen),
        rot_slant,
    )
    assert bool(m_slant.proximity_admissibility.eligible)
    assert int(m_slant.num_contacts) == 2
    np.testing.assert_allclose(np.asarray(m_slant.normal), (0.0, 0.0, 1.0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(m_slant.signed_distances[:2]), -pen, atol=1e-5)


@pytest.mark.strict_jax
def test_flat_two_triangle_mesh_eliminates_ghost_internal_edge_snagging() -> None:
    """Active-edge bitmask + Voronoi check eliminates horizontal snagging on flat internal seams."""
    # Flat 2-triangle square floor in z = 0:
    # T0 = (0, 1, 2), T1 = (2, 1, 3) sharing internal diagonal edge (1, 2).
    verts = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 1, 2), (2, 1, 3)), dtype=np.int32)
    masks, nbr_normals = build_triangle_mesh_edge_adjacency(verts, faces)

    # T0 edges: 0=(0,1) boundary [active], 1=(1,2) shared flat [INACTIVE], 2=(2,0) boundary [active].
    # T1 edges: 0=(2,1) shared flat [INACTIVE], 1=(1,3) boundary [active], 2=(3,2) boundary [active].
    assert int(masks[0]) == 0b101
    assert int(masks[1]) == 0b110

    # Sphere sliding across internal shared diagonal edge (1, 2) at midpoint (0.5, 0.5, 0.0)
    # experiences a raw snagged normal tilted horizontally across the seam toward T1 (+x, +y).
    v0, v1, v2 = jnp.asarray(verts[0]), jnp.asarray(verts[1]), jnp.asarray(verts[2])
    snag_point = jnp.asarray((0.5, 0.5, 0.0), dtype=jnp.float64)
    raw_snag = jnp.asarray(
        (0.35, 0.35, math.sqrt(1.0 - 2.0 * 0.35**2)), dtype=jnp.float64
    )
    res_seam = jax.jit(validate_triangle_adjacency_contact)(
        v0, v1, v2, snag_point, raw_snag, masks[0], nbr_normals[0]
    )
    assert bool(res_seam.is_valid)
    assert bool(res_seam.was_corrected)
    assert bool(res_seam.on_edge_mask[1])
    # Ghost horizontal snagging component is completely eliminated -> pure vertical (0, 0, 1)!
    np.testing.assert_allclose(
        np.asarray(res_seam.corrected_normal), (0.0, 0.0, 1.0), atol=1e-13
    )

    # Open boundary edge (0, 1) at (0.5, 0.0, 0.0) IS active: legitimate outward tilt (-y, +z) stays intact!
    boundary_pt = jnp.asarray((0.5, 0.0, 0.0), dtype=jnp.float64)
    boundary_normal = jnp.asarray((0.0, -0.5, math.sqrt(0.75)), dtype=jnp.float64)
    res_bnd = validate_triangle_adjacency_contact(
        v0, v1, v2, boundary_pt, boundary_normal, masks[0], nbr_normals[0]
    )
    assert bool(res_bnd.is_valid)
    assert not bool(res_bnd.was_corrected)
    np.testing.assert_allclose(
        np.asarray(res_bnd.corrected_normal), np.asarray(boundary_normal), atol=1e-13
    )

    # Convex 90-deg step edge: T_top in z=0 (normal +z), T_side in x=1 (normal +x), shared edge x=1.
    step_verts = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    step_faces = np.asarray(((0, 1, 2), (2, 1, 3)), dtype=np.int32)
    step_masks, step_nbrs = build_triangle_mesh_edge_adjacency(step_verts, step_faces)
    # Edge 1=(1,2) of top triangle is convex -> active!
    assert (int(step_masks[0]) & (1 << 1)) != 0
    ridge_pt = jnp.asarray((1.0, 0.5, 0.0), dtype=jnp.float64)
    # 45-deg normal inside Voronoi wedge [(0,0,1), (1,0,0)] stays unmodified.
    valid_ridge_n = jnp.asarray((math.sqrt(0.5), 0.0, math.sqrt(0.5)), dtype=jnp.float64)
    res_ridge_ok = validate_triangle_adjacency_contact(
        step_verts[0],
        step_verts[1],
        step_verts[2],
        ridge_pt,
        valid_ridge_n,
        step_masks[0],
        step_nbrs[0],
    )
    assert bool(res_ridge_ok.is_valid)
    assert not bool(res_ridge_ok.was_corrected)
    np.testing.assert_allclose(
        np.asarray(res_ridge_ok.corrected_normal), np.asarray(valid_ridge_n), atol=1e-13
    )
    # Normal tilted past (1,0,0) into side face's Voronoi zone gets clamped back to (1,0,0)!
    over_tilted = jnp.asarray((0.95, 0.0, -math.sqrt(1.0 - 0.95**2)), dtype=jnp.float64)
    res_ridge_clamp = validate_triangle_adjacency_contact(
        step_verts[0],
        step_verts[1],
        step_verts[2],
        ridge_pt,
        over_tilted,
        step_masks[0],
        step_nbrs[0],
    )
    assert bool(res_ridge_clamp.was_corrected)
    np.testing.assert_allclose(
        np.asarray(res_ridge_clamp.corrected_normal), (1.0, 0.0, 0.0), atol=1e-13
    )

    # Concave 90-deg floor-wall seam: T_floor in z=0 (+z), T_wall in x=1 (-x).
    concave_verts = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    # Wall normal must point toward -x: (1->2) is +y, (1->3) is +z, (1->3)x(1->2) = (-1,0,0) -> (1, 3, 2) or (2, 1, 3) has +x, so (1, 3, 2) has (-1,0,0) and shares reversed edge (2, 1)!
    # Wait: T_floor has edge (1, 2), so twin must have edge (2, 1): (2, 1, 3) has (1-2)x(3-2) = (0,-1,0)x(0,-1,1) = (-1, 0, 0)! Exact!
    concave_faces = np.asarray(((0, 1, 2), (2, 1, 3)), dtype=np.int32)
    c_masks, c_nbrs = build_triangle_mesh_edge_adjacency(concave_verts, concave_faces)
    assert (int(c_masks[0]) & (1 << 1)) == 0  # Concave seam MUST be inactive!
    snag_wall = jnp.asarray((0.4, 0.0, math.sqrt(1.0 - 0.16)), dtype=jnp.float64)
    res_concave = validate_triangle_adjacency_contact(
        concave_verts[0],
        concave_verts[1],
        concave_verts[2],
        ridge_pt,
        snag_wall,
        c_masks[0],
        c_nbrs[0],
    )
    assert bool(res_concave.is_valid)
    assert bool(res_concave.was_corrected)
    np.testing.assert_allclose(
        np.asarray(res_concave.corrected_normal), (0.0, 0.0, 1.0), atol=1e-13
    )


@pytest.mark.strict_jax
def test_segment_clip_and_4pt_reduction_edge_cases() -> None:
    # Parallel overlapping segments -> 2 endpoints.
    pts_par, cnt_par = clip_segment_segment_2d(
        (0.0, 0.0), (2.0, 0.0), (0.5, 0.0), (3.0, 0.0)
    )
    assert int(cnt_par) == 2
    np.testing.assert_allclose(np.asarray(pts_par), ((0.5, 0.0), (2.0, 0.0)), atol=1e-13)

    # Crossing non-parallel segments -> 1 intersection point.
    pts_x, cnt_x = clip_segment_segment_2d(
        (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)
    )
    assert int(cnt_x) == 1
    np.testing.assert_allclose(np.asarray(pts_x[0]), (0.0, 0.0), atol=1e-13)

    # Disjoint segments (collinear and parallel non-collinear) -> 0 points.
    _, cnt_dis = clip_segment_segment_2d((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0))
    assert int(cnt_dis) == 0
    _, cnt_par_disjoint = clip_segment_segment_2d(
        (0.0, 0.0), (1.0, 0.0), (0.0, 100.0), (1.0, 100.0)
    )
    assert int(cnt_par_disjoint) == 0
    _, cnt_par_offset = clip_segment_segment_2d(
        (0.0, 0.0), (1.0, 0.0), (0.0, 1.0e-5), (1.0, 1.0e-5)
    )
    assert int(cnt_par_offset) == 0

    # Deepest point is always kept in slot 0 of reduce_contact_manifold_4pt!
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    ring = jnp.asarray(
        np.stack((np.cos(angles), np.sin(angles)), axis=-1), dtype=jnp.float64
    )
    depths = jnp.full((12,), 0.01, dtype=jnp.float64).at[5].set(0.05)
    mask = jnp.ones((12,), dtype=jnp.bool_)
    sel_idx, sel_mask, sel_cnt = reduce_contact_manifold_4pt(ring, depths, mask)
    assert int(sel_cnt) == 4
    assert bool(jnp.all(sel_mask))
    assert int(sel_idx[0]) == 5  # Deepest point preserved!
    assert len(set(int(i) for i in np.asarray(sel_idx))) == 4  # Four distinct vertices!
    # Inscribed square on unit circle has area 2.0!
    quad_area = _convex_quad_area_2d(np.asarray(ring[sel_idx]))
    np.testing.assert_allclose(quad_area, 2.0, atol=1e-12)

    # Policy validation rejects invalid budgets.
    with pytest.raises(ValueError, match="max_polygon_vertices"):
        ContactManifoldClipPolicy(max_polygon_vertices=4)
    with pytest.raises(ValueError, match="speculative_distance"):
        ContactManifoldClipPolicy(speculative_distance=-0.1)
