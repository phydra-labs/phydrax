#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit and strict-JAX tests for navmesh-free BVH multi-agent mobility planning."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.geometry as geom
from phydrax.geometry import (
    BVHMobilityPlan,
    BVHMobilityPolicy,
    BVHMobilityResult,
    ConvexCoreParameters,
    HeightFieldGeometrySpec,
    plan_bvh_rrt_trajectories,
    prepare_scene_query,
    PreparedSceneQuery,
    SceneActorVelocities,
    SceneQueryPlan,
    SceneShapeEntry,
    trajectories_to_frame_timelines,
    TriangleRayQueryPlan,
)
from phydrax.geometry._frame_timeline import _rotation_to_quaternion


def _box_mesh(
    lower: tuple[float, float, float],
    upper: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    vertices = np.asarray(
        (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ),
        dtype=np.float64,
    )
    triangles = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (0, 4, 7),
            (0, 7, 3),
            (1, 2, 6),
            (1, 6, 5),
        ),
        dtype=np.int32,
    )
    return vertices, triangles


def _prism_mesh_from_polygon(
    polygon_xy: list[tuple[float, float]],
    z_min: float,
    z_max: float,
    tri_indices_2d: list[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented extruded prism mesh from a CCW 2D polygon."""
    n = len(polygon_xy)
    bottom = [(x, y, z_min) for x, y in polygon_xy]
    top = [(x, y, z_max) for x, y in polygon_xy]
    vertices = np.asarray(bottom + top, dtype=np.float64)
    faces: list[tuple[int, int, int]] = []
    # Bottom cap (outward normal -z -> reversed winding).
    for i, j, k in tri_indices_2d:
        faces.append((i, k, j))
    # Top cap (outward normal +z -> CCW winding).
    for i, j, k in tri_indices_2d:
        faces.append((n + i, n + j, n + k))
    # Side walls (outward normals for CCW polygon).
    for i in range(n):
        nxt = (i + 1) % n
        faces.append((i, nxt, n + nxt))
        faces.append((i, n + nxt, n + i))
    return vertices, np.asarray(faces, dtype=np.int32)


def _u_shaped_building_mesh(
    z_min: float = 0.0, z_max: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Closed watertight U-shaped building with exterior courtyard at x in (3, 7), y in (0, 5)."""
    poly = [
        (0.0, 0.0),  # 0
        (3.0, 0.0),  # 1
        (3.0, 5.0),  # 2
        (7.0, 5.0),  # 3
        (7.0, 0.0),  # 4
        (10.0, 0.0),  # 5
        (10.0, 8.0),  # 6
        (0.0, 8.0),  # 7
    ]
    tris = [
        (0, 1, 2),
        (0, 2, 7),
        (7, 2, 3),
        (7, 3, 6),
        (3, 4, 5),
        (3, 5, 6),
    ]
    return _prism_mesh_from_polygon(poly, z_min, z_max, tris)


def _identity_pose(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    return np.asarray(
        (position[0], position[1], position[2], 1.0, 0.0, 0.0, 0.0),
        dtype=np.float64,
    )


def _box_scene(
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], bool]],
) -> PreparedSceneQuery:
    """Build a PreparedSceneQuery from ``(center, half_extents, is_static)`` specs."""
    entries: list[SceneShapeEntry] = []
    poses: list[np.ndarray] = []
    for idx, (center, half_ext, is_static) in enumerate(boxes):
        entries.append(
            SceneShapeEntry.from_convex_core(
                ConvexCoreParameters.box(half_ext),
                actor_index=idx,
                shape_id=idx,
                is_static=is_static,
            )
        )
        poses.append(_identity_pose(center))
    plan = SceneQueryPlan(entries, initial_poses=np.stack(poses, axis=0))
    return prepare_scene_query(plan)


def _audit_timeline_zero_collision(
    obstacle_query: PreparedSceneQuery,
    positions: np.ndarray,
    /,
    *,
    scene_poses: np.ndarray | None = None,
) -> None:
    """Independently raycast every consecutive timeline segment against obstacles."""
    seg_a = positions[:-1]
    seg_b = positions[1:]
    deltas = seg_b - seg_a
    lengths = np.linalg.norm(deltas, axis=-1)
    moving = lengths > 1.0e-9
    if not np.any(moving):
        return
    dirs = deltas[moving] / lengths[moving, None]
    res = obstacle_query.raycast(
        jnp.asarray(seg_a[moving], dtype=jnp.float64),
        jnp.asarray(dirs, dtype=jnp.float64),
        jnp.asarray(lengths[moving], dtype=jnp.float64),
        poses=scene_poses,
        mode="any-hit",
    )
    assert not bool(np.any(np.asarray(res.hit)))
    assert not bool(np.any(np.asarray(res.initial_overlap)))


def test_policy_plan_validation_and_public_exports() -> None:
    assert geom.BVHMobilityPlan is BVHMobilityPlan
    assert geom.BVHMobilityPolicy is BVHMobilityPolicy
    assert geom.BVHMobilityResult is BVHMobilityResult
    assert geom.plan_bvh_rrt_trajectories is plan_bvh_rrt_trajectories
    assert geom.trajectories_to_frame_timelines is trajectories_to_frame_timelines

    with pytest.raises(ValueError):
        BVHMobilityPolicy("invalid-mode")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="max_iterations"):
        BVHMobilityPolicy(max_iterations=0)
    with pytest.raises(ValueError, match="step_size_m"):
        BVHMobilityPolicy(step_size_m=-1.0)
    with pytest.raises(ValueError, match="goal_sample_bias"):
        BVHMobilityPolicy(goal_sample_bias=1.5)
    with pytest.raises(ValueError, match="clearance_radius_m"):
        BVHMobilityPolicy(clearance_radius_m=-0.1)
    with pytest.raises(ValueError, match="agent_height_m"):
        BVHMobilityPolicy(agent_height_m=-0.2)
    with pytest.raises(ValueError, match="speed_mps"):
        BVHMobilityPolicy(speed_mps=0.0)
    with pytest.raises(ValueError, match="floor_z_bounds"):
        BVHMobilityPolicy(floor_z_bounds=(3.0, 1.0))
    with pytest.raises(ValueError, match="winding_threshold"):
        BVHMobilityPolicy(winding_threshold=1.0)
    with pytest.raises(ValueError, match="max_waypoints"):
        BVHMobilityPolicy(max_waypoints=1)

    scene = _box_scene([((0.0, 0.0, 1.0), (1.0, 1.0, 1.0), True)])
    p1 = BVHMobilityPolicy("outdoor-2d", max_iterations=64, step_size_m=1.0)
    p2 = BVHMobilityPolicy("outdoor-2d", max_iterations=64, step_size_m=1.0)
    assert p1.policy_id == p2.policy_id

    plan1 = BVHMobilityPlan(scene, p1)
    plan2 = BVHMobilityPlan(scene, p2)
    assert plan1.plan_id == plan2.plan_id

    with pytest.raises(ValueError, match="enclosure_mesh"):
        plan1.enclosure_winding(jnp.zeros((2, 3), dtype=jnp.float64))

    with pytest.raises(ValueError, match="search_bounds"):
        BVHMobilityPlan(
            scene,
            p1,
            search_bounds=(np.asarray((5.0, 0.0, 0.0)), np.asarray((1.0, 1.0, 1.0))),
        )

    # Legacy uint32[2] PRNGKey must be refused by @checked PRNGKey contract.
    legacy_key = jax.random.PRNGKey(0)
    starts = jnp.asarray(((-4.0, 0.0, 1.0),), dtype=jnp.float64)
    goals = jnp.asarray(((4.0, 0.0, 1.0),), dtype=jnp.float64)
    with pytest.raises(TypeError):
        plan_bvh_rrt_trajectories(plan1, starts, goals, legacy_key)


@pytest.mark.strict_jax
def test_outdoor_2d_obstacle_avoidance_and_timeline_audit() -> None:
    # Building blocking direct path between x=-5 and x=+5 along y=0.
    obstacles = _box_scene([((0.0, 0.0, 2.0), (1.5, 2.2, 2.0), True)])
    policy = BVHMobilityPolicy(
        "outdoor-2d",
        max_iterations=220,
        step_size_m=1.4,
        goal_sample_bias=0.25,
        goal_tolerance_m=0.8,
        clearance_radius_m=0.35,
        speed_mps=2.0,
    )
    plan = BVHMobilityPlan(
        obstacles,
        policy,
        search_bounds=(
            np.asarray((-7.0, -5.5, 0.0), dtype=np.float64),
            np.asarray((7.0, 5.5, 4.0), dtype=np.float64),
        ),
    )
    starts = jnp.asarray(((-5.0, 0.0, 1.5), (-5.0, 0.5, 1.5)), dtype=jnp.float64)
    goals = jnp.asarray(((5.0, 0.0, 1.5), (5.0, -0.5, 1.5)), dtype=jnp.float64)

    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(42))
    assert isinstance(result, BVHMobilityResult)
    assert result.plan_id == plan.plan_id
    assert bool(jnp.all(result.path_found))
    assert bool(jnp.all(result.collision_free))
    assert bool(jnp.all(result.min_clearance_m >= policy.clearance_radius_m - 1.0e-6))

    waypoints = np.asarray(result.waypoints)
    times = np.asarray(result.waypoint_times)
    counts = np.asarray(result.waypoint_counts)
    for idx in range(2):
        cnt = int(counts[idx])
        assert cnt >= 3  # Must detour around the central obstacle.
        pts = waypoints[idx, :cnt]
        ts = times[idx, :cnt]
        np.testing.assert_allclose(pts[0], np.asarray(starts[idx]), atol=1.0e-9)
        np.testing.assert_allclose(pts[-1], np.asarray(goals[idx]), atol=1.0e-9)
        np.testing.assert_allclose(pts[:, 2], 1.5, atol=1.0e-9)
        # Path must detour laterally around the obstacle (|y| > 2.2 + 0.35).
        assert float(np.max(np.abs(pts[:, 1]))) > 2.5
        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        assert np.all(seg_lens > 0.0)
        np.testing.assert_allclose(np.diff(ts), seg_lens / policy.speed_mps, rtol=1.0e-12)

    timelines = trajectories_to_frame_timelines(
        result, source_frame="agent", target_frame="world", sample_count=32
    )
    assert len(timelines) == 2
    for idx, tl in enumerate(timelines):
        assert tl.source_frame == "agent"
        assert tl.target_frame == "world"
        assert tl.time_axis.sample_count == 32
        positions = np.stack([np.asarray(f.translation) for f in tl.frames], axis=0)
        rotations = np.stack([np.asarray(f.rotation) for f in tl.frames], axis=0)
        np.testing.assert_allclose(positions[0], np.asarray(starts[idx]), atol=1.0e-9)
        np.testing.assert_allclose(positions[-1], np.asarray(goals[idx]), atol=1.0e-9)
        _audit_timeline_zero_collision(obstacles, positions)
        # Verify SO(3) tangent alignment along moving samples.
        for s in range(len(tl.frames) - 1):
            rot = rotations[s]
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1.0e-10)
            assert np.isclose(np.linalg.det(rot), 1.0, atol=1.0e-10)
            # Zero roll: local +z has nonnegative world z component.
            assert rot[2, 2] >= 0.0


@pytest.mark.strict_jax
def test_outdoor_2d_terrain_projection_and_hole_refusal() -> None:
    # Sloped terrain z(x, y) = 0.2 * x + 0.1 * y on [0, 12] x [0, 10] with a central hole.
    rows, cols = 13, 11
    xs = np.arange(rows, dtype=np.float64)[:, None]
    ys = np.arange(cols, dtype=np.float64)[None, :]
    heights = 0.2 * xs + 0.1 * ys
    holes = np.zeros((rows - 1, cols - 1), dtype=np.bool_)
    holes[5:7, 4:6] = True  # Hole in x in [5, 7], y in [4, 6].

    hf = HeightFieldGeometrySpec(
        heights, row_scale=1.0, column_scale=1.0, hole_mask=holes
    )
    terrain_query = prepare_scene_query(
        SceneQueryPlan([SceneShapeEntry.from_heightfield(hf)])
    )
    # Place a small building pillar away from the hole at (3.5, 5.0).
    obstacles = _box_scene([((3.5, 5.0, 2.5), (0.6, 0.6, 2.5), True)])

    policy = BVHMobilityPolicy(
        "outdoor-2d",
        max_iterations=240,
        step_size_m=1.4,
        goal_sample_bias=0.25,
        goal_tolerance_m=0.8,
        clearance_radius_m=0.3,
        agent_height_m=1.5,
        speed_mps=1.5,
    )
    plan = BVHMobilityPlan(obstacles, policy, terrain_query=terrain_query)

    # Agent 0: valid route across sloped terrain around pillar & hole.
    # Agent 1: goal sits directly over the terrain hole -> must fail closed.
    starts = jnp.asarray(((1.5, 5.0, 0.0), (1.5, 5.0, 0.0)), dtype=jnp.float64)
    goals = jnp.asarray(((10.5, 5.0, 0.0), (6.0, 5.0, 0.0)), dtype=jnp.float64)

    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(7))
    assert bool(result.path_found[0])
    assert bool(result.collision_free[0])
    assert not bool(result.path_found[1])
    assert not bool(result.collision_free[1])
    assert int(result.waypoint_counts[1]) == 0

    cnt = int(result.waypoint_counts[0])
    pts = np.asarray(result.waypoints[0, :cnt])
    expected_z = 0.2 * pts[:, 0] + 0.1 * pts[:, 1] + policy.agent_height_m
    np.testing.assert_allclose(pts[:, 2], expected_z, atol=1.0e-6)
    # None of the waypoints may fall inside the hole [5, 7] x [4, 6].
    in_hole = (
        (pts[:, 0] > 5.05) & (pts[:, 0] < 6.95) & (pts[:, 1] > 4.05) & (pts[:, 1] < 5.95)
    )
    assert not bool(np.any(in_hole))

    timelines = trajectories_to_frame_timelines(result, sample_count=24)
    assert len(timelines) == 1
    # Check upward pitch alignment on sloped terrain.
    prep = timelines[0].prepare()
    rot, _, lin_vel, _, ev = prep.evaluate_kinematics(
        0.5 * float(timelines[0].time_axis.sample_times[-1])
    )
    assert bool(ev.successful)
    vel_np = np.asarray(lin_vel)
    vel_unit = vel_np / np.linalg.norm(vel_np)
    # Forward axis R[:, 0] should track the 3D sloped velocity closely.
    assert float(np.dot(np.asarray(rot)[:, 0], vel_unit)) > 0.9


@pytest.mark.strict_jax
def test_indoor_2d_winding_enclosure_doorway_and_concrete_traced_parity() -> None:
    # Watertight room [0, 10] x [0, 6] x [0, 3].
    room_verts, room_tris = _box_mesh((0.0, 0.0, 0.0), (10.0, 6.0, 3.0))
    # Interior dividing wall at x=5 spanning y in [0, 4.0] (doorway open at y in [4.0, 6.0]).
    wall_verts, wall_tris = _box_mesh((4.85, 0.0, 0.0), (5.15, 4.0, 3.0))
    obstacles = prepare_scene_query(
        SceneQueryPlan(
            [
                SceneShapeEntry.from_triangle_mesh(
                    TriangleRayQueryPlan(wall_verts, wall_tris)
                )
            ]
        )
    )

    policy = BVHMobilityPolicy(
        "indoor-2d",
        max_iterations=300,
        step_size_m=1.1,
        goal_sample_bias=0.22,
        goal_tolerance_m=0.75,
        clearance_radius_m=0.3,
        floor_z_bounds=(0.5, 2.5),
        winding_threshold=0.5,
        speed_mps=1.2,
    )
    plan = BVHMobilityPlan(
        obstacles,
        policy,
        enclosure_mesh=(room_verts, room_tris),
    )

    # Verify concrete (native triangle_winding_exact) vs traced (pure-JAX solid angle) parity.
    probe_pts = jnp.asarray(
        (
            (5.0, 3.0, 1.5),  # strictly inside room
            (1.0, 1.0, 1.2),  # inside room
            (-1.0, 3.0, 1.5),  # outside room
            (12.0, 3.0, 1.5),  # outside room
        ),
        dtype=jnp.float64,
    )
    w_concrete = plan.enclosure_winding(probe_pts)
    w_traced = jax.jit(lambda pts: plan.enclosure_winding(pts))(probe_pts)
    np.testing.assert_allclose(np.asarray(w_concrete), np.asarray(w_traced), atol=1.0e-12)
    assert np.all(np.abs(np.asarray(w_concrete[:2])) > 0.99)
    assert np.all(np.abs(np.asarray(w_concrete[2:])) < 1.0e-9)

    # Also verify tiled pure-JAX winding (> 64 faces) matches native triangle_winding_exact.
    sub_verts, sub_tris = room_verts, room_tris
    for _ in range(2):
        tri_pts = sub_verts[sub_tris]
        m01 = 0.5 * (tri_pts[:, 0] + tri_pts[:, 1])
        m12 = 0.5 * (tri_pts[:, 1] + tri_pts[:, 2])
        m20 = 0.5 * (tri_pts[:, 2] + tri_pts[:, 0])
        new_tri_pts = np.concatenate(
            (
                np.stack((tri_pts[:, 0], m01, m20), axis=1),
                np.stack((m01, tri_pts[:, 1], m12), axis=1),
                np.stack((m20, m12, tri_pts[:, 2]), axis=1),
                np.stack((m01, m12, m20), axis=1),
            ),
            axis=0,
        )
        sub_verts = new_tri_pts.reshape((-1, 3))
        sub_tris = np.arange(sub_verts.shape[0], dtype=np.int32).reshape((-1, 3))
    assert sub_tris.shape[0] == 192
    tiled_plan = BVHMobilityPlan(obstacles, policy, enclosure_mesh=(sub_verts, sub_tris))
    w_tiled_concrete = tiled_plan.enclosure_winding(probe_pts)
    w_tiled_traced = jax.jit(lambda pts: tiled_plan.enclosure_winding(pts))(probe_pts)
    np.testing.assert_allclose(
        np.asarray(w_tiled_concrete), np.asarray(w_tiled_traced), atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(w_tiled_traced), np.asarray(w_concrete), atol=1.0e-12
    )

    # Agent 0: valid indoor room-to-room traversal through doorway.
    # Agent 1: goal outside the watertight enclosure -> must fail closed.
    # Agent 2: goal outside floor_z_bounds -> must fail closed.
    starts = jnp.asarray(
        (
            (1.5, 1.5, 1.2),
            (1.5, 1.5, 1.2),
            (1.5, 1.5, 1.2),
        ),
        dtype=jnp.float64,
    )
    goals = jnp.asarray(
        (
            (8.5, 1.5, 1.2),
            (12.0, 1.5, 1.2),
            (8.5, 1.5, 2.8),
        ),
        dtype=jnp.float64,
    )

    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(123))
    assert bool(result.path_found[0])
    assert bool(result.collision_free[0])
    assert not bool(result.path_found[1])
    assert not bool(result.collision_free[1])
    assert not bool(result.path_found[2])
    assert not bool(result.collision_free[2])

    cnt = int(result.waypoint_counts[0])
    pts = np.asarray(result.waypoints[0, :cnt])
    assert np.all((pts[:, 2] >= 0.5) & (pts[:, 2] <= 2.5))
    # Every waypoint must lie strictly inside the watertight room via winding number.
    w_path = np.asarray(plan.enclosure_winding(pts))
    assert np.all(np.abs(w_path) >= policy.winding_threshold)
    # Path must go through the doorway (y > 4.0) to cross x = 5.
    assert float(np.max(pts[:, 1])) > 4.1

    timelines = trajectories_to_frame_timelines(result, sample_count=40)
    assert len(timelines) == 1
    tl_pos = np.stack([np.asarray(f.translation) for f in timelines[0].frames], axis=0)
    _audit_timeline_zero_collision(obstacles, tl_pos)
    assert np.all(np.abs(np.asarray(plan.enclosure_winding(tl_pos))) >= 0.5)


def test_indoor_2d_nonconvex_u_shaped_enclosure_prevents_courtyard_shortcut() -> None:
    u_verts, u_tris = _u_shaped_building_mesh(0.0, 3.0)
    # Place only a distant irrelevant obstacle so containment relies strictly on winding number.
    distant_obstacle = _box_scene([((50.0, 50.0, 1.5), (1.0, 1.0, 1.5), True)])
    policy = BVHMobilityPolicy(
        "indoor-2d",
        max_iterations=350,
        step_size_m=1.2,
        goal_sample_bias=0.18,
        goal_tolerance_m=0.8,
        clearance_radius_m=0.25,
        floor_z_bounds=(0.5, 2.5),
    )
    plan = BVHMobilityPlan(
        distant_obstacle,
        policy,
        enclosure_mesh=(u_verts, u_tris),
    )

    starts = jnp.asarray(((1.5, 1.5, 1.5),), dtype=jnp.float64)
    goals = jnp.asarray(((8.5, 1.5, 1.5),), dtype=jnp.float64)
    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(99))
    assert bool(result.path_found[0])
    assert bool(result.collision_free[0])

    timelines = trajectories_to_frame_timelines(result, sample_count=48)
    assert len(timelines) == 1
    tl_pos = np.stack([np.asarray(f.translation) for f in timelines[0].frames], axis=0)
    # Every sample along the U-shaped interior trajectory must remain inside the building.
    w_vals = np.asarray(plan.enclosure_winding(tl_pos))
    assert np.all(np.abs(w_vals) >= 0.5)
    # Must bridge through the upper corridor y >= 5.0 (never across the courtyard y < 5, x in (3, 7)).
    assert float(np.max(tl_pos[:, 1])) > 5.1


@pytest.mark.strict_jax
def test_outdoor_3d_uav_overpass_routing_and_pitch_orientation() -> None:
    # Wide vertical barrier blocking y in [-12, 12], z in [0, 5], forcing 3D UAV climb over z > 5.
    obstacles = _box_scene([((0.0, 0.0, 2.5), (1.2, 12.0, 2.5), True)])
    policy = BVHMobilityPolicy(
        "outdoor-3d",
        max_iterations=300,
        step_size_m=1.8,
        goal_sample_bias=0.25,
        goal_tolerance_m=1.0,
        clearance_radius_m=0.4,
        agent_height_m=0.0,
        speed_mps=4.0,
        floor_z_bounds=(1.0, 10.0),
    )
    plan = BVHMobilityPlan(
        obstacles,
        policy,
        search_bounds=(
            np.asarray((-7.0, -3.0, 1.0), dtype=np.float64),
            np.asarray((7.0, 3.0, 9.5), dtype=np.float64),
        ),
    )
    starts = jnp.asarray(((-5.0, 0.0, 2.5),), dtype=jnp.float64)
    goals = jnp.asarray(((5.0, 0.0, 2.5),), dtype=jnp.float64)

    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(2026))
    assert bool(result.path_found[0])
    assert bool(result.collision_free[0])
    assert float(result.min_clearance_m[0]) >= policy.clearance_radius_m - 1.0e-6

    cnt = int(result.waypoint_counts[0])
    pts = np.asarray(result.waypoints[0, :cnt])
    # Must climb over z = 5.0 + clearance_radius_m.
    assert float(np.max(pts[:, 2])) > 5.35
    assert np.all((pts[:, 2] >= 1.0) & (pts[:, 2] <= 10.0))

    timelines = trajectories_to_frame_timelines(result, sample_count=36)
    assert len(timelines) == 1
    tl = timelines[0]
    positions = np.stack([np.asarray(f.translation) for f in tl.frames], axis=0)
    rotations = np.stack([np.asarray(f.rotation) for f in tl.frames], axis=0)
    _audit_timeline_zero_collision(obstacles, positions)
    # Verify non-trivial 3D pitch (nonzero vertical component in local +x forward axis).
    assert float(np.max(np.abs(rotations[:, 2, 0]))) > 0.1


def test_unreachable_walled_off_goal_and_nonfinite_inputs_fail_closed() -> None:
    # Build a completely sealed 4-wall cage around x in [3, 7], y in [-2, 2], z in [0, 4].
    obstacles = _box_scene(
        [
            ((3.0, 0.0, 2.0), (0.3, 2.3, 2.0), True),  # west wall
            ((7.0, 0.0, 2.0), (0.3, 2.3, 2.0), True),  # east wall
            ((5.0, -2.0, 2.0), (2.3, 0.3, 2.0), True),  # south wall
            ((5.0, 2.0, 2.0), (2.3, 0.3, 2.0), True),  # north wall
        ]
    )
    policy = BVHMobilityPolicy(
        "outdoor-2d",
        max_iterations=80,
        step_size_m=1.0,
        clearance_radius_m=0.25,
    )
    plan = BVHMobilityPlan(
        obstacles,
        policy,
        search_bounds=(
            np.asarray((-4.0, -5.0, 0.0), dtype=np.float64),
            np.asarray((9.0, 5.0, 4.0), dtype=np.float64),
        ),
    )
    # Agent 0: open reachable path outside the cage.
    # Agent 1: goal sealed inside the 4-wall cage (unreachable).
    # Agent 2: NaN goal (non-finite).
    starts = jnp.asarray(
        ((-2.0, 3.5, 1.5), (-2.0, 0.0, 1.5), (-2.0, 3.5, 1.5)),
        dtype=jnp.float64,
    )
    goals = jnp.asarray(
        ((2.0, 3.5, 1.5), (5.0, 0.0, 1.5), (jnp.nan, 3.5, 1.5)),
        dtype=jnp.float64,
    )
    result = plan_bvh_rrt_trajectories(plan, starts, goals, jax.random.key(55))
    assert bool(result.path_found[0])
    assert bool(result.collision_free[0])

    assert not bool(result.path_found[1])
    assert not bool(result.collision_free[1])
    assert int(result.waypoint_counts[1]) == 0
    assert not bool(jnp.any(result.waypoint_valid[1]))
    assert int(result.iterations_used[1]) == policy.max_iterations

    assert not bool(result.path_found[2])
    assert not bool(result.collision_free[2])
    assert int(result.waypoint_counts[2]) == 0
    assert int(result.iterations_used[2]) == 0

    timelines = trajectories_to_frame_timelines(result, sample_count=16)
    assert len(timelines) == 1


def test_jit_dynamic_scene_poses_and_refit_kinematics_integration() -> None:
    # Dynamic obstacle initially far away at y = 10, then moved into y = 0 via scene_poses.
    obstacles = _box_scene([((0.0, 10.0, 1.5), (1.2, 2.0, 1.5), False)])
    policy = BVHMobilityPolicy(
        "outdoor-2d",
        max_iterations=220,
        step_size_m=1.4,
        goal_sample_bias=0.25,
        goal_tolerance_m=0.8,
        clearance_radius_m=0.35,
        speed_mps=2.5,
    )
    plan = BVHMobilityPlan(
        obstacles,
        policy,
        search_bounds=(
            np.asarray((-6.0, -5.0, 0.0), dtype=np.float64),
            np.asarray((6.0, 5.0, 3.0), dtype=np.float64),
        ),
    )
    starts = jnp.asarray(((-4.5, 0.0, 1.5),), dtype=jnp.float64)
    goals = jnp.asarray(((4.5, 0.0, 1.5),), dtype=jnp.float64)
    moved_poses = jnp.asarray((_identity_pose((0.0, 0.0, 1.5)),), dtype=jnp.float64)
    key = jax.random.key(314)

    res_eager = plan_bvh_rrt_trajectories(
        plan, starts, goals, key, scene_poses=moved_poses
    )
    res_jit = jax.jit(
        lambda s, g, k, p: plan_bvh_rrt_trajectories(plan, s, g, k, scene_poses=p)
    )(starts, goals, key, moved_poses)

    assert bool(res_eager.path_found[0])
    assert bool(res_jit.path_found[0])
    np.testing.assert_allclose(
        np.asarray(res_eager.waypoints), np.asarray(res_jit.waypoints), atol=1.0e-12
    )
    cnt = int(res_jit.waypoint_counts[0])
    pts = np.asarray(res_jit.waypoints[0, :cnt])
    # Must detour around the dynamically moved obstacle at (0, 0).
    assert float(np.max(np.abs(pts[:, 1]))) > 2.3

    # Convert to FrameTransformTimeline -> evaluate_kinematics -> refit dynamic actor in scene.
    timelines = trajectories_to_frame_timelines(res_jit, sample_count=24)
    assert len(timelines) == 1
    tl = timelines[0]
    _audit_timeline_zero_collision(
        obstacles,
        np.stack([np.asarray(f.translation) for f in tl.frames], axis=0),
        scene_poses=np.asarray(moved_poses),
    )

    prepared_tl = tl.prepare()
    t_mid = 0.5 * float(tl.time_axis.sample_times[-1])
    rot, pos, lin_vel, ang_vel, ev = prepared_tl.evaluate_kinematics(t_mid)
    assert bool(ev.successful)
    assert np.all(np.isfinite(np.asarray(lin_vel)))
    assert np.all(np.isfinite(np.asarray(ang_vel)))
    assert float(np.linalg.norm(np.asarray(lin_vel))) > 0.5 * policy.speed_mps

    # Refit a dynamic vehicle actor in PreparedSceneQuery using the timeline pose + velocity.
    agent_scene = _box_scene([((0.0, 0.0, 0.0), (0.4, 0.4, 0.4), False)])
    q_wxyz = _rotation_to_quaternion(np.asarray(rot))
    actor_pose = np.concatenate((np.asarray(pos), q_wxyz), axis=0)[None, :]
    refitted_scene = agent_scene.refit(actor_pose)
    actor_vels = SceneActorVelocities(
        np.asarray(lin_vel)[None, :],
        np.asarray(ang_vel)[None, :],
        np.asarray(pos)[None, :],
    )
    # Ray aimed at the refitted agent position must hit and report exact rigid hit velocity.
    ray_origin = np.asarray(pos) + np.asarray((0.0, 0.0, 5.0), dtype=np.float64)
    ray_res = refitted_scene.raycast(
        ray_origin[None, :],
        np.asarray(((0.0, 0.0, -1.0),), dtype=np.float64),
        np.asarray((10.0,), dtype=np.float64),
        actor_velocities=actor_vels,
    )
    assert bool(ray_res.hit[0])
    expected_v_hit = np.asarray(lin_vel) + np.cross(
        np.asarray(ang_vel), np.asarray(ray_res.position[0]) - np.asarray(pos)
    )
    np.testing.assert_allclose(
        np.asarray(ray_res.hit_velocities[0]), expected_v_hit, atol=1.0e-10
    )
