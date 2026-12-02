#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX contract tests for unified pure-JAX scene queries and subgrid SDF bridge."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.discretization.spatial._sdf_subgrid import QuantizedSubgridSDFPlan
from phydrax.geometry import Sphere
from phydrax.geometry._convex_core import ConvexCoreParameters
from phydrax.geometry._gjk_epa import GJKPolicy
from phydrax.geometry._scene_query import (
    _bvh_collect_ray_candidates,
    _heightfield_nearest_cell_bvh,
    _mesh_nearest_triangle_bvh,
    _REASON_NONCONVERGED,
    HeightFieldGeometrySpec,
    prepare_scene_query,
    SceneActorVelocities,
    SceneQueryFilter,
    SceneQueryPlan,
    SceneQueryStatus,
    SceneShapeEntry,
)
from phydrax.geometry._triangle_ray import TriangleRayQueryPlan
from phydrax.geometry._voxel_sampling import sample_quantized_subgrid_sdf_from_geometry
from phydrax.geometry.simplicial._bvh import TriangleBVH
from phydrax.geometry.simplicial._mesh import TriangleMesh


def _unit_cube_mesh(half_extent: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    h = float(half_extent)
    vertices = np.asarray(
        (
            (-h, -h, -h),
            (h, -h, -h),
            (h, h, -h),
            (-h, h, -h),
            (-h, -h, h),
            (h, -h, h),
            (h, h, h),
            (-h, h, h),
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


def _identity_pose(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    return np.asarray(
        (position[0], position[1], position[2], 1.0, 0.0, 0.0, 0.0),
        dtype=np.float64,
    )


def _quat_from_z_angle(angle: float) -> tuple[float, float, float, float]:
    return (float(np.cos(0.5 * angle)), 0.0, 0.0, float(np.sin(0.5 * angle)))


@pytest.mark.strict_jax
def test_voxel_sampling_subgrid_sdf_bridge_geometry_and_bvh() -> None:
    sphere = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="bridge-sphere").compile()
    plan = QuantizedSubgridSDFPlan(
        coarse_dims=(8, 8, 8),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.08,
        bounds_padding_relative=0.25,
    )
    sdf_geom = sample_quantized_subgrid_sdf_from_geometry(sphere, plan)
    assert sdf_geom.evidence.finite
    assert sdf_geom.active_block_count < sdf_geom.evidence.coarse_cells

    verts, tris = _unit_cube_mesh(0.5)
    bvh = TriangleBVH(TriangleMesh(verts, tris))
    bvh_plan = QuantizedSubgridSDFPlan(
        coarse_dims=(8, 8, 8),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.08,
        bounds_padding_relative=0.25,
        sign_mode="pseudonormal",
    )
    sdf_bvh = sample_quantized_subgrid_sdf_from_geometry(bvh, bvh_plan)
    assert sdf_bvh.evidence.finite
    assert sdf_bvh.coarse_dims == (8, 8, 8)


@pytest.mark.strict_jax
def test_raycast_all_four_shape_kinds_and_heightfield_hole() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    verts, tris = _unit_cube_mesh(0.5)
    mesh = TriangleRayQueryPlan(
        verts, tris, entity_ids=np.zeros((tris.shape[0],), dtype=np.int32)
    )

    # 3x3 heightfield covering x in [0, 2], y in [0, 2], constant height z = 0.0,
    # with cell (0, 1) masked as a hole!
    heights = np.zeros((3, 3), dtype=np.float64)
    hole_mask = np.asarray(((False, True), (False, False)), dtype=np.bool_)
    hf = HeightFieldGeometrySpec(
        heights,
        row_scale=1.0,
        column_scale=1.0,
        height_scale=1.0,
        hole_mask=hole_mask,
    )

    sphere = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="sq-sphere").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere,
        QuantizedSubgridSDFPlan(
            coarse_dims=(8, 8, 8),
            subgrid_size=4,
            quantization="uint16",
            narrow_band_relative=0.2,
        ),
    )

    entries = (
        SceneShapeEntry.from_convex_core(box, actor_index=0, shape_id=10),
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=1, shape_id=20),
        SceneShapeEntry.from_heightfield(hf, actor_index=2, shape_id=30),
        SceneShapeEntry.from_subgrid_sdf(sdf, actor_index=3, shape_id=40),
    )
    poses = jnp.asarray(
        (
            _identity_pose((0.0, 0.0, 0.0)),
            _identity_pose((10.0, 0.0, 0.0)),
            _identity_pose((20.0, 0.0, 0.0)),
            _identity_pose((30.0, 0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses, max_touches=4)
    )

    # 5 rays: hit box, hit mesh, hit hf solid cell (0,0), pass through hf hole (0,1), hit sdf.
    origins = jnp.asarray(
        (
            (-3.0, 0.0, 0.0),
            (7.0, 0.1, 0.1),
            (20.5, 0.5, 2.0),
            (20.5, 1.5, 2.0),
            (27.0, 0.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    directions = jnp.asarray(
        (
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, -1.0),
            (1.0, 0.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    max_dists = jnp.full((5,), 10.0, dtype=jnp.float64)

    res = eqx.filter_jit(scene.raycast)(origins, directions, max_dists, poses)
    assert bool(res.hit[0]) and int(res.shape_id[0]) == 10
    np.testing.assert_allclose(float(res.distance[0]), 2.5, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(res.normal[0]), (-1.0, 0.0, 0.0), atol=1.0e-6)

    assert bool(res.hit[1]) and int(res.shape_id[1]) == 20
    np.testing.assert_allclose(float(res.distance[1]), 2.5, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(res.normal[1]), (-1.0, 0.0, 0.0), atol=1.0e-6)

    assert bool(res.hit[2]) and int(res.shape_id[2]) == 30
    np.testing.assert_allclose(float(res.distance[2]), 2.0, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(res.normal[2]), (0.0, 0.0, 1.0), atol=1.0e-6)

    # Hole cell must be missed.
    assert not bool(res.hit[3])
    assert int(res.status[3]) == int(SceneQueryStatus.MISS)

    # Subgrid SDF sphere of radius 0.5 centered at x=30 hit from x=27 -> distance 2.5.
    assert bool(res.hit[4]) and int(res.shape_id[4]) == 40
    np.testing.assert_allclose(float(res.distance[4]), 2.5, atol=5.0e-3)
    np.testing.assert_allclose(np.asarray(res.normal[4]), (-1.0, 0.0, 0.0), atol=5.0e-2)


@pytest.mark.strict_jax
def test_long_range_1e6_sweep_origin_offset_precision_inflation_and_mtd() -> None:
    target_box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    swept_sphere = ConvexCoreParameters.point(margin=0.5)
    scene = prepare_scene_query(
        SceneQueryPlan(
            (SceneShapeEntry.from_convex_core(target_box, shape_id=7),),
            initial_poses=jnp.asarray(
                (_identity_pose((0.0, 0.0, 0.0)),), dtype=jnp.float64
            ),
        )
    )

    # 1,000,000 m sweep along +x toward unit box at origin.
    start_poses = jnp.asarray((_identity_pose((-1.0e6, 0.0, 0.0)),), dtype=jnp.float64)
    directions = jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float64)
    max_dists = jnp.asarray((2.0e6,), dtype=jnp.float64)

    res = eqx.filter_jit(scene.sweep)(swept_sphere, start_poses, directions, max_dists)
    assert bool(res.hit[0])
    assert not bool(res.initial_overlap[0])
    assert int(res.shape_id[0]) == 7
    np.testing.assert_allclose(float(res.distance[0]), 999_999.0, atol=1.0e-6, rtol=0.0)
    np.testing.assert_allclose(np.asarray(res.normal[0]), (-1.0, 0.0, 0.0), atol=1.0e-6)

    # Inflation shifts hit distance earlier by exact inflation amount.
    res_inf = scene.sweep(
        swept_sphere, start_poses, directions, max_dists, inflation=0.25
    )
    assert bool(res_inf.hit[0])
    np.testing.assert_allclose(
        float(res_inf.distance[0]), 999_998.75, atol=1.0e-6, rtol=0.0
    )

    # Initial overlap with compute_mtd=True reports distance 0 and valid MTD normal.
    ov_pose = jnp.asarray((_identity_pose((-0.8, 0.0, 0.0)),), dtype=jnp.float64)
    res_mtd = scene.sweep(
        swept_sphere, ov_pose, directions, jnp.asarray((5.0,)), compute_mtd=True
    )
    assert bool(res_mtd.hit[0]) and bool(res_mtd.initial_overlap[0])
    np.testing.assert_allclose(float(res_mtd.distance[0]), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(res_mtd.normal[0])), 1.0, atol=1.0e-6
    )


@pytest.mark.strict_jax
def test_sweep_mesh_heightfield_and_sdf() -> None:
    verts, tris = _unit_cube_mesh(0.5)
    mesh = TriangleRayQueryPlan(verts, tris)
    hf = HeightFieldGeometrySpec(np.zeros((3, 3), dtype=np.float64))
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="sweep-sdf").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere_geom,
        QuantizedSubgridSDFPlan(
            coarse_dims=(8, 8, 8),
            subgrid_size=4,
            quantization="uint16",
            bounds_padding_relative=0.35,
        ),
    )
    entries = (
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=0, shape_id=1),
        SceneShapeEntry.from_heightfield(hf, actor_index=1, shape_id=2),
        SceneShapeEntry.from_subgrid_sdf(sdf, actor_index=2, shape_id=3),
    )
    poses = jnp.asarray(
        (
            _identity_pose((0.0, 0.0, 0.0)),
            _identity_pose((10.0, 0.0, 0.0)),
            _identity_pose((20.0, 0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(SceneQueryPlan(entries, initial_poses=poses))
    ball = ConvexCoreParameters.point(margin=0.25)

    start_poses = jnp.asarray(
        (
            _identity_pose((-3.0, 0.0, 0.0)),
            _identity_pose((11.0, 1.0, 2.0)),
            _identity_pose((17.0, 0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    dirs = jnp.asarray(
        ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)), dtype=jnp.float64
    )
    res = scene.sweep(ball, start_poses, dirs, jnp.full((3,), 10.0), poses)
    assert bool(res.hit[0]) and int(res.shape_id[0]) == 1
    np.testing.assert_allclose(float(res.distance[0]), 2.25, atol=1.0e-4)

    assert bool(res.hit[1]) and int(res.shape_id[1]) == 2
    np.testing.assert_allclose(float(res.distance[1]), 1.75, atol=1.0e-4)

    assert bool(res.hit[2]) and int(res.shape_id[2]) == 3
    np.testing.assert_allclose(float(res.distance[2]), 2.25, atol=2.0e-2)


@pytest.mark.strict_jax
def test_overlap_compound_actor_and_point_distance_all_kinds() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    verts, tris = _unit_cube_mesh(0.5)
    mesh = TriangleRayQueryPlan(verts, tris)
    hf = HeightFieldGeometrySpec(np.zeros((3, 3), dtype=np.float64))
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="ov-sdf").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere_geom,
        QuantizedSubgridSDFPlan(
            coarse_dims=(6, 6, 6),
            subgrid_size=4,
            quantization="uint16",
            bounds_padding_relative=0.35,
        ),
    )

    # Actor 0 is a 2-shape compound actor (Level-2 BVH) holding box at x=-2 and sdf at x=+2.
    entries = (
        SceneShapeEntry.from_convex_core(
            box, actor_index=0, shape_id=101, local_position=(-2.0, 0.0, 0.0)
        ),
        SceneShapeEntry.from_subgrid_sdf(
            sdf, actor_index=0, shape_id=102, local_position=(2.0, 0.0, 0.0)
        ),
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=1, shape_id=103),
        SceneShapeEntry.from_heightfield(hf, actor_index=2, shape_id=104),
    )
    poses = jnp.asarray(
        (
            _identity_pose((0.0, 0.0, 0.0)),
            _identity_pose((10.0, 0.0, 0.0)),
            _identity_pose((20.0, 0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses, max_touches=4)
    )
    assert scene.compound_bvhs[0] is not None

    probe = ConvexCoreParameters.point(margin=0.3)
    query_poses = jnp.asarray(
        (
            _identity_pose((-2.0, 0.0, 0.0)),  # hits shape 101 (actor 0)
            _identity_pose((2.0, 0.0, 0.0)),  # hits shape 102 (actor 0)
            _identity_pose((10.6, 0.0, 0.0)),  # hits shape 103 (actor 1)
            _identity_pose((20.5, 0.5, 0.1)),  # hits shape 104 (actor 2)
            _identity_pose((0.0, 5.0, 0.0)),  # misses all
        ),
        dtype=jnp.float64,
    )
    ov = eqx.filter_jit(scene.overlap)(probe, query_poses, poses)
    assert bool(ov.overlaps[0]) and int(ov.touch_shape_ids[0, 0]) == 101
    assert bool(ov.overlaps[1]) and int(ov.touch_shape_ids[1, 0]) == 102
    assert bool(ov.overlaps[2]) and int(ov.touch_shape_ids[2, 0]) == 103
    assert bool(ov.overlaps[3]) and int(ov.touch_shape_ids[3, 0]) == 104
    assert not bool(ov.overlaps[4])

    # point_distance: outside box, inside box, outside sdf, outside mesh, above hf.
    pts = jnp.asarray(
        (
            (-3.0, 0.0, 0.0),  # 0.5 outside box at (-2,0,0)
            (-2.0, 0.0, 0.0),  # -0.5 inside box
            (3.0, 0.0, 0.0),  # 0.5 outside sdf sphere at (2,0,0)
            (11.0, 0.0, 0.0),  # 0.5 outside cube mesh at (10,0,0)
            (20.5, 0.5, 0.7),  # 0.7 above heightfield at (20,0,0)
        ),
        dtype=jnp.float64,
    )
    pd = eqx.filter_jit(scene.point_distance)(pts, poses)
    assert bool(jnp.all(pd.valid))
    np.testing.assert_allclose(float(pd.distance[0]), 0.5, atol=1.0e-6)
    assert int(pd.shape_id[0]) == 101
    assert bool(pd.inside[1])
    np.testing.assert_allclose(float(pd.distance[1]), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(float(pd.signed_distance[1]), -0.5, atol=1.0e-6)
    assert int(pd.shape_id[1]) == 101
    np.testing.assert_allclose(float(pd.distance[2]), 0.5, atol=1.0e-2)
    assert int(pd.shape_id[2]) == 102
    np.testing.assert_allclose(float(pd.distance[3]), 0.5, atol=1.0e-6)
    assert int(pd.shape_id[3]) == 103
    np.testing.assert_allclose(float(pd.distance[4]), 0.7, atol=1.0e-6)
    assert int(pd.shape_id[4]) == 104


@pytest.mark.strict_jax
def test_compute_penetration_mtd_resolution_and_unsupported_refusal() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="pen-sdf").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere_geom,
        QuantizedSubgridSDFPlan(
            coarse_dims=(9, 9, 9),
            subgrid_size=4,
            quantization="uint16",
            bounds_padding_relative=0.25,
        ),
    )
    verts, tris = _unit_cube_mesh(0.5)
    mesh = TriangleRayQueryPlan(verts, tris)
    hf = HeightFieldGeometrySpec(np.zeros((3, 3), dtype=np.float64))

    entries = (
        SceneShapeEntry.from_convex_core(box, actor_index=0, shape_id=1),
        SceneShapeEntry.from_subgrid_sdf(sdf, actor_index=1, shape_id=2),
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=2, shape_id=3),
        SceneShapeEntry.from_heightfield(hf, actor_index=3, shape_id=4),
    )
    poses = jnp.asarray(
        (
            _identity_pose((0.0, 0.0, 0.0)),
            _identity_pose((10.0, 0.0, 0.0)),
            _identity_pose((20.0, 0.0, 0.0)),
            _identity_pose((30.0, 0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(SceneQueryPlan(entries, initial_poses=poses))
    query_sphere = ConvexCoreParameters.point(margin=0.5)

    # 1) Convex-core MTD: sphere centered at x = 0.8 overlaps box ([-0.5, 0.5]^3) by 0.2.
    q_box = jnp.asarray((_identity_pose((0.8, 0.0, 0.0)),), dtype=jnp.float64)
    pen_box = eqx.filter_jit(scene.compute_penetration)(query_sphere, q_box, poses)
    assert bool(pen_box.penetrating[0])
    assert int(pen_box.shape_id[0]) == 1
    np.testing.assert_allclose(float(pen_box.depth[0]), 0.2, atol=1.0e-5)
    np.testing.assert_allclose(
        np.asarray(pen_box.direction[0]), (1.0, 0.0, 0.0), atol=1.0e-5
    )
    # Shifting query pose by (depth + 1e-4) * direction resolves penetration.
    resolved_pos = np.asarray(q_box[0, :3]) + (
        float(pen_box.depth[0]) + 1.0e-4
    ) * np.asarray(pen_box.direction[0])
    pen_after = scene.compute_penetration(
        query_sphere,
        jnp.asarray(
            (
                _identity_pose(
                    (
                        float(resolved_pos[0]),
                        float(resolved_pos[1]),
                        float(resolved_pos[2]),
                    )
                ),
            )
        ),
        poses,
    )
    assert not bool(pen_after.penetrating[0])

    # 2) Subgrid SDF MTD: sphere centered at x = 10.75 overlaps R=0.5 SDF sphere by 0.25.
    q_sdf = jnp.asarray((_identity_pose((10.75, 0.0, 0.0)),), dtype=jnp.float64)
    pen_sdf = scene.compute_penetration(query_sphere, q_sdf, poses)
    assert bool(pen_sdf.penetrating[0])
    assert int(pen_sdf.shape_id[0]) == 2
    np.testing.assert_allclose(float(pen_sdf.depth[0]), 0.25, atol=1.0e-2)
    np.testing.assert_allclose(
        np.asarray(pen_sdf.direction[0]), (1.0, 0.0, 0.0), atol=5.0e-2
    )
    resolved_sdf = np.asarray(q_sdf[0, :3]) + (
        float(pen_sdf.depth[0]) + 1.0e-2
    ) * np.asarray(pen_sdf.direction[0])
    pen_sdf_after = scene.compute_penetration(
        query_sphere,
        jnp.asarray(
            (
                _identity_pose(
                    (
                        float(resolved_sdf[0]),
                        float(resolved_sdf[1]),
                        float(resolved_sdf[2]),
                    )
                ),
            )
        ),
        poses,
    )
    assert not bool(pen_sdf_after.penetrating[0])

    # 3) Explicit refusal on triangle-mesh and heightfield.
    q_unsupported = jnp.asarray(
        (_identity_pose((20.0, 0.0, 0.0)), _identity_pose((30.5, 0.5, 0.0))),
        dtype=jnp.float64,
    )
    pen_ref = scene.compute_penetration(query_sphere, q_unsupported, poses)
    assert int(pen_ref.status[0]) == int(SceneQueryStatus.UNSUPPORTED_SHAPE)
    assert int(pen_ref.status[1]) == int(SceneQueryStatus.UNSUPPORTED_SHAPE)
    assert not bool(pen_ref.admissibility.eligible[0])
    assert not bool(pen_ref.admissibility.eligible[1])


@pytest.mark.strict_jax
def test_filter_masks_query_modes_overflow_and_dynamic_refit() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    # 3 static aligned boxes + 1 dynamic box with disjoint filter words.
    entries = (
        SceneShapeEntry.from_convex_core(
            box, actor_index=0, shape_id=1, is_static=True, filter_words=(0x1, 0, 0, 0)
        ),
        SceneShapeEntry.from_convex_core(
            box, actor_index=1, shape_id=2, is_static=True, filter_words=(0x2, 0, 0, 0)
        ),
        SceneShapeEntry.from_convex_core(
            box, actor_index=2, shape_id=3, is_static=True, filter_words=(0, 0, 0, 0x8)
        ),
        SceneShapeEntry.from_convex_core(
            box, actor_index=3, shape_id=4, is_static=False, filter_words=(0x4, 0, 0, 0)
        ),
    )
    poses_t0 = jnp.asarray(
        (
            _identity_pose((2.0, 0.0, 0.0)),
            _identity_pose((5.0, 0.0, 0.0)),
            _identity_pose((8.0, 0.0, 0.0)),
            _identity_pose((0.0, 5.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    scene_mt4 = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses_t0, max_touches=4)
    )
    origin = jnp.asarray(((0.0, 0.0, 0.0),), dtype=jnp.float64)
    direction = jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float64)
    max_d = jnp.asarray((20.0,), dtype=jnp.float64)

    # closest-block returns shape 1 at d=1.5
    r_closest = scene_mt4.raycast(
        origin, direction, max_d, poses_t0, mode="closest-block"
    )
    assert bool(r_closest.hit[0]) and int(r_closest.shape_id[0]) == 1
    np.testing.assert_allclose(float(r_closest.distance[0]), 1.5, atol=1.0e-6)

    # any-hit returns a hit
    r_any = scene_mt4.raycast(origin, direction, max_d, poses_t0, mode="any-hit")
    assert bool(r_any.hit[0])

    # multi-touch returns all 3 static aligned boxes in sorted distance order
    r_multi = scene_mt4.raycast(origin, direction, max_d, poses_t0, mode="multi-touch")
    assert int(r_multi.touch_count[0]) == 3
    assert not bool(r_multi.overflow[0])
    np.testing.assert_array_equal(np.asarray(r_multi.touch_shape_ids[0, :3]), (1, 2, 3))
    np.testing.assert_allclose(
        np.asarray(r_multi.touch_distances[0, :3]), (1.5, 4.5, 7.5), atol=1.0e-6
    )

    # Bitwise filter word 3 selects ONLY shape 3 (skipping shapes 1 and 2!)
    f_word3 = SceneQueryFilter((0, 0, 0, 0x8))
    r_f3 = scene_mt4.raycast(
        origin, direction, max_d, poses_t0, query_filter=f_word3, mode="closest-block"
    )
    assert bool(r_f3.hit[0]) and int(r_f3.shape_id[0]) == 3
    np.testing.assert_allclose(float(r_f3.distance[0]), 7.5, atol=1.0e-6)

    # include_static=False skips all static boxes -> MISS along x-axis at t0
    f_dyn_only = SceneQueryFilter(include_static=False, include_dynamic=True)
    r_dyn0 = scene_mt4.raycast(
        origin, direction, max_d, poses_t0, query_filter=f_dyn_only
    )
    assert not bool(r_dyn0.hit[0])

    # Dynamic BVH refit parity: move dynamic actor 3 onto the x-axis at (3.5, 0, 0) rotated 45 deg
    q45 = _quat_from_z_angle(0.25 * np.pi)
    poses_t1 = poses_t0.at[3].set(
        jnp.asarray((3.5, 0.0, 0.0, q45[0], q45[1], q45[2], q45[3]), dtype=jnp.float64)
    )

    def dynamic_ray(p: Array) -> tuple[Array, Array]:
        res = scene_mt4.raycast(origin, direction, max_d, p, query_filter=f_dyn_only)
        return res.hit[0], res.distance[0]

    hit_live, dist_live = eqx.filter_jit(dynamic_ray)(poses_t1)
    refitted = scene_mt4.refit(poses_t1)
    r_refit = refitted.raycast(origin, direction, max_d, query_filter=f_dyn_only)
    expected_dist = 3.5 - 0.5 * np.sqrt(2.0)
    assert bool(hit_live) and bool(r_refit.hit[0])
    np.testing.assert_allclose(float(dist_live), expected_dist, atol=1.0e-5)
    np.testing.assert_allclose(float(r_refit.distance[0]), expected_dist, atol=1.0e-5)

    # Fail-closed TOUCH_OVERFLOW when max_touches=2 and 3 boxes are hit
    scene_mt2 = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses_t0, max_touches=2)
    )
    r_tov = scene_mt2.raycast(origin, direction, max_d, poses_t0, mode="multi-touch")
    assert bool(r_tov.overflow[0])
    assert int(r_tov.status[0]) == int(SceneQueryStatus.TOUCH_OVERFLOW)
    assert not bool(r_tov.admissibility.eligible[0])

    # Fail-closed STACK_OVERFLOW when traversal_stack_capacity=1 on a multi-node BVH
    many_entries = tuple(
        SceneShapeEntry.from_convex_core(box, actor_index=i, shape_id=i) for i in range(8)
    )
    many_poses = jnp.asarray(
        tuple(_identity_pose((float(3 * i), 0.0, 0.0)) for i in range(8)),
        dtype=jnp.float64,
    )
    scene_tiny_stack = prepare_scene_query(
        SceneQueryPlan(
            many_entries,
            initial_poses=many_poses,
            traversal_stack_capacity=1,
            bvh_leaf_size=1,
        )
    )
    r_sov = scene_tiny_stack.raycast(origin, direction, max_d, many_poses)
    assert bool(r_sov.stack_overflow[0])
    assert int(r_sov.status[0]) == int(SceneQueryStatus.STACK_OVERFLOW)
    assert not bool(r_sov.admissibility.eligible[0])


def _grid_triangle_mesh(
    nx: int, ny: int, *, amplitude: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, float(nx), nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, float(ny), ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = amplitude * np.sin(0.6 * gx) * np.cos(0.5 * gy)
    verts = np.stack((gx, gy, gz), axis=-1).reshape((-1, 3))
    tris_list: list[tuple[int, int, int]] = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            v00 = i * stride + j
            v10 = (i + 1) * stride + j
            v11 = (i + 1) * stride + (j + 1)
            v01 = i * stride + (j + 1)
            tris_list.append((v00, v10, v11))
            tris_list.append((v00, v11, v01))
    return verts, np.asarray(tris_list, dtype=np.int32)


def _bruteforce_point_triangle_dist(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> float:
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(p - a))
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(p - b))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return float(np.linalg.norm(p - (a + v * ab)))
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(p - c))
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return float(np.linalg.norm(p - (a + w * ac)))
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(p - (b + w * (c - b))))
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return float(np.linalg.norm(p - (a + v * ab + w * ac)))


@pytest.mark.strict_jax
def test_mixed_static_dynamic_bvh_pruning_and_constant_hlo() -> None:
    # 64 static + 64 dynamic spheres laid out on a well-separated 3D lattice.
    sphere = ConvexCoreParameters.point(margin=0.4)
    entries_list: list[SceneShapeEntry] = []
    centers: list[tuple[float, float, float]] = []
    idx = 0
    for ix in range(8):
        for iy in range(4):
            for iz in range(4):
                is_static = (ix + iy + iz) % 2 == 0
                entries_list.append(
                    SceneShapeEntry.from_convex_core(
                        sphere,
                        actor_index=idx,
                        shape_id=100 + idx,
                        is_static=is_static,
                    )
                )
                centers.append((4.0 * ix, 4.0 * iy, 4.0 * iz))
                idx += 1
    poses = jnp.asarray(tuple(_identity_pose(c) for c in centers), dtype=jnp.float64)
    scene = prepare_scene_query(
        SceneQueryPlan(tuple(entries_list), initial_poses=poses, bvh_leaf_size=2)
    )
    assert scene.static_bvh is not None
    assert scene.dynamic_bvh is not None

    q_pts = jnp.asarray(
        (
            (0.6, 0.0, 0.0),  # nearest static actor 0 at (0,0,0)
            (4.7, 0.0, 0.0),  # nearest dynamic actor at (4,0,0)
            (28.5, 12.1, 12.0),  # far corner near (28,12,12)
            (13.8, 8.2, 4.1),  # interior point
        ),
        dtype=jnp.float64,
    )
    pd = eqx.filter_jit(scene.point_distance)(q_pts, poses)
    assert bool(jnp.all(pd.valid))
    centers_np = np.asarray(centers, dtype=np.float64)
    for k in range(q_pts.shape[0]):
        p_np = np.asarray(q_pts[k], dtype=np.float64)
        dists_bf = np.linalg.norm(centers_np - p_np[None, :], axis=-1) - 0.4
        best_i = int(np.argmin(dists_bf))
        np.testing.assert_allclose(
            float(pd.signed_distance[k]), float(dists_bf[best_i]), atol=1.0e-10
        )
        assert int(pd.shape_id[k]) == 100 + best_i

    # Verify BOTH static and dynamic BVHs prune on a mixed scene (visits & candidates << total).
    qf = SceneQueryFilter()
    sf_ok = scene._shape_filter_mask(qf)
    _, _, cand_cnt, _, ov, visits = scene._collect_level1_nearest_actors(
        q_pts[0], scene.dynamic_bvh, qf, sf_ok
    )
    total_nodes = scene.static_bvh.node_count + scene.dynamic_bvh.node_count
    assert not bool(ov)
    assert int(cand_cnt) <= 12
    assert int(visits) < total_nodes // 2

    # Verify compiled HLO size does NOT scale O(N) with shape count (packed ConvexCorePack).
    def build_packed_scene(n_shapes: int) -> tuple[int, int]:
        box = ConvexCoreParameters.box((0.4, 0.4, 0.4))
        cap = ConvexCoreParameters.segment(0.3, margin=0.2)
        cores = (sphere, box, cap)
        sh = tuple(
            SceneShapeEntry.from_convex_core(
                cores[i % 3], actor_index=i, shape_id=i, is_static=(i % 2 == 0)
            )
            for i in range(n_shapes)
        )
        ps = jnp.asarray(
            tuple(_identity_pose((3.0 * i, 0.0, 0.0)) for i in range(n_shapes)),
            dtype=jnp.float64,
        )
        sc = prepare_scene_query(SceneQueryPlan(sh, initial_poses=ps, bvh_leaf_size=2))
        ro = jnp.asarray(((-2.0, 0.0, 0.0),), dtype=jnp.float64)
        rd = jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float64)
        rm = jnp.asarray((200.0,), dtype=jnp.float64)
        hlo_ray = (
            jax.jit(lambda o, d, m, p: sc.raycast(o, d, m, p))
            .lower(ro, rd, rm, ps)
            .as_text()
        )
        hlo_pd = jax.jit(lambda q, p: sc.point_distance(q, p)).lower(ro, ps).as_text()
        return len(hlo_ray), len(hlo_pd)

    ray16, pd16 = build_packed_scene(16)
    ray64, pd64 = build_packed_scene(64)
    assert float(ray64) / float(ray16) < 1.25
    assert float(pd64) / float(pd16) < 1.25


@pytest.mark.strict_jax
def test_large_mesh_and_heightfield_level2_bvh_pruning_and_parity() -> None:
    verts, tris = _grid_triangle_mesh(16, 16, amplitude=0.15)
    assert tris.shape[0] == 512
    mesh = TriangleRayQueryPlan(verts, tris)

    gx, gy = np.meshgrid(
        np.arange(24, dtype=np.float64),
        np.arange(24, dtype=np.float64),
        indexing="ij",
    )
    heights = 0.1 * np.sin(0.5 * gx) * np.cos(0.4 * gy)
    hf = HeightFieldGeometrySpec(heights, row_scale=1.0, column_scale=1.0)
    assert (heights.shape[0] - 1) * (heights.shape[1] - 1) == 529

    entries = (
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=0, shape_id=10),
        SceneShapeEntry.from_heightfield(hf, actor_index=1, shape_id=20),
    )
    poses = jnp.asarray(
        (_identity_pose((0.0, 0.0, 0.0)), _identity_pose((100.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses, bvh_leaf_size=2)
    )
    prep_mesh = scene.plan.shapes[0].triangle_mesh
    hf_bvh = scene.heightfield_bvhs[1]
    hf_coords = scene.heightfield_cell_coords[1]
    assert prep_mesh is not None and hf_bvh is not None and hf_coords is not None

    # Level-2 BVH nearest pruning on 512-triangle mesh & 529-cell heightfield.
    p_mesh = jnp.asarray((8.25, 7.6, 0.5), dtype=jnp.float64)
    d_m, _, _, ov_m, vis_m, evals_m = _mesh_nearest_triangle_bvh(prep_mesh, p_mesh, 64)
    assert not bool(ov_m)
    assert int(evals_m) < 48
    assert int(vis_m) < 96
    p_mesh_np = np.asarray(p_mesh, dtype=np.float64)
    bf_mesh_d = min(
        _bruteforce_point_triangle_dist(p_mesh_np, verts[t[0]], verts[t[1]], verts[t[2]])
        for t in tris
    )
    np.testing.assert_allclose(float(d_m), bf_mesh_d, atol=1.0e-10)

    p_hf = jnp.asarray((11.3, 12.7, 0.6), dtype=jnp.float64)
    sd_h, _, _, ov_h, vis_h, evals_h = _heightfield_nearest_cell_bvh(
        hf, hf_bvh, hf_coords, p_hf, 64
    )
    assert not bool(ov_h)
    assert int(evals_h) < 48
    assert int(vis_h) < 96

    # Scene-level point_distance parity for both shapes.
    pd = eqx.filter_jit(scene.point_distance)(
        jnp.asarray(((8.25, 7.6, 0.5), (111.3, 12.7, 0.6)), dtype=jnp.float64), poses
    )
    assert bool(jnp.all(pd.valid))
    assert int(pd.shape_id[0]) == 10
    assert int(pd.shape_id[1]) == 20
    np.testing.assert_allclose(float(pd.distance[0]), bf_mesh_d, atol=1.0e-10)
    np.testing.assert_allclose(float(pd.distance[1]), float(sd_h), atol=1.0e-10)

    # Level-2 BVH ray/sweep candidate pruning on 512-triangle mesh & 529-cell heightfield.
    ext = jnp.asarray((0.2, 0.2, 0.2), dtype=jnp.float64)
    _, _, n_m, ov_rm, _ = _bvh_collect_ray_candidates(
        prep_mesh.bvh,
        jnp.asarray((8.25, 7.6, 3.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64),
        jnp.asarray(10.0, dtype=jnp.float64),
        64,
        expand_ext=ext,
    )
    assert not bool(ov_rm)
    assert int(n_m) < 32

    _, _, n_h, ov_rh, _ = _bvh_collect_ray_candidates(
        hf_bvh,
        jnp.asarray((11.3, 12.7, 3.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64),
        jnp.asarray(10.0, dtype=jnp.float64),
        64,
        expand_ext=ext,
    )
    assert not bool(ov_rh)
    assert int(n_h) < 32

    # End-to-end sweep parity on large mesh & large heightfield.
    ball = ConvexCoreParameters.point(margin=0.2)
    sw = eqx.filter_jit(scene.sweep)(
        ball,
        jnp.asarray(
            (_identity_pose((8.25, 7.6, 3.0)), _identity_pose((111.3, 12.7, 3.0))),
            dtype=jnp.float64,
        ),
        jnp.asarray(((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)), dtype=jnp.float64),
        jnp.asarray((10.0, 10.0), dtype=jnp.float64),
        poses,
    )
    assert bool(sw.hit[0]) and int(sw.shape_id[0]) == 10
    assert bool(sw.hit[1]) and int(sw.shape_id[1]) == 20
    # Contact point lies on mesh / heightfield surface (distance <= 3.0 - (z_max) + 0.3).
    assert 2.5 < float(sw.distance[0]) < 3.1
    assert 2.5 < float(sw.distance[1]) < 3.1


@pytest.mark.strict_jax
def test_mixed_scene_all_query_types_brute_force_parity() -> None:
    # 8 static + 8 dynamic spheres of varied radii for exact closed-form brute-force oracle.
    radii = np.asarray((0.4, 0.5, 0.35, 0.6, 0.45, 0.5, 0.4, 0.55) * 2, dtype=np.float64)
    centers = np.asarray(
        tuple((3.0 * (i % 4), 3.0 * ((i // 4) % 2), 3.0 * (i // 8)) for i in range(16)),
        dtype=np.float64,
    )
    entries = tuple(
        SceneShapeEntry.from_convex_core(
            ConvexCoreParameters.point(margin=float(radii[i])),
            actor_index=i,
            shape_id=10 + i,
            is_static=(i % 2 == 0),
        )
        for i in range(16)
    )
    poses = jnp.asarray(
        tuple(_identity_pose((float(c[0]), float(c[1]), float(c[2]))) for c in centers),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses, bvh_leaf_size=2, max_touches=8)
    )

    # 1) Raycast parity
    origins = jnp.asarray(
        ((-2.0, 0.0, 0.0), (-2.0, 3.0, 3.0), (15.0, 15.0, 15.0)), dtype=jnp.float64
    )
    dirs = jnp.asarray(
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=jnp.float64
    )
    max_d = jnp.full((3,), 30.0, dtype=jnp.float64)
    rc = eqx.filter_jit(scene.raycast)(origins, dirs, max_d, poses)
    for k in range(3):
        o = np.asarray(origins[k], dtype=np.float64)
        d = np.asarray(dirs[k], dtype=np.float64)
        best_t = np.inf
        best_sid = -1
        for i in range(16):
            oc = o - centers[i]
            b_val = float(np.dot(oc, d))
            c_val = float(np.dot(oc, oc) - radii[i] ** 2)
            disc = b_val * b_val - c_val
            if disc >= 0.0:
                t = max(0.0, -b_val - float(np.sqrt(disc)))
                if t <= 30.0 and t < best_t:
                    best_t = t
                    best_sid = 10 + i
        assert bool(rc.hit[k]) == (best_sid >= 0)
        if best_sid >= 0:
            assert int(rc.shape_id[k]) == best_sid
            np.testing.assert_allclose(float(rc.distance[k]), best_t, atol=1.0e-6)

    # 2) Sweep parity
    probe = ConvexCoreParameters.point(margin=0.25)
    sw_starts = jnp.asarray(
        (_identity_pose((-2.0, 0.0, 0.0)), _identity_pose((-2.0, 3.0, 3.0))),
        dtype=jnp.float64,
    )
    sw = eqx.filter_jit(scene.sweep)(
        probe, sw_starts, dirs[:2], max_d[:2], poses, compute_mtd=True
    )
    np.testing.assert_allclose(
        float(sw.distance[0]), 2.0 - (radii[0] + 0.25), atol=1.0e-5
    )
    assert int(sw.shape_id[0]) == 10
    np.testing.assert_allclose(
        float(sw.distance[1]), 2.0 - (radii[12] + 0.25), atol=1.0e-5
    )
    assert int(sw.shape_id[1]) == 22

    # 3) Overlap parity
    ov_poses = jnp.asarray(
        (
            _identity_pose((3.5, 0.0, 0.0)),  # overlaps sphere 1 at (3,0,0), r=0.5+0.25
            _identity_pose((1.5, 1.5, 1.5)),  # misses all
        ),
        dtype=jnp.float64,
    )
    ov = eqx.filter_jit(scene.overlap)(probe, ov_poses, poses)
    assert bool(ov.overlaps[0]) and int(ov.touch_shape_ids[0, 0]) == 11
    assert not bool(ov.overlaps[1])

    # 4) Point-distance parity
    pts = jnp.asarray(((3.8, 0.0, 0.0), (6.0, 3.0, 3.1)), dtype=jnp.float64)
    pd = eqx.filter_jit(scene.point_distance)(pts, poses)
    for k in range(2):
        p = np.asarray(pts[k], dtype=np.float64)
        sds = np.linalg.norm(centers - p[None, :], axis=-1) - radii
        bi = int(np.argmin(sds))
        assert int(pd.shape_id[k]) == 10 + bi
        np.testing.assert_allclose(
            float(pd.signed_distance[k]), float(sds[bi]), atol=1.0e-10
        )

    # 5) Compute-penetration parity
    pen_poses = jnp.asarray(
        (_identity_pose((3.55, 0.0, 0.0)), _identity_pose((1.5, 1.5, 1.5))),
        dtype=jnp.float64,
    )
    pen = eqx.filter_jit(scene.compute_penetration)(probe, pen_poses, poses)
    assert bool(pen.penetrating[0]) and int(pen.shape_id[0]) == 11
    np.testing.assert_allclose(float(pen.depth[0]), (radii[1] + 0.25) - 0.55, atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(pen.direction[0]), (1.0, 0.0, 0.0), atol=1.0e-5)
    assert not bool(pen.penetrating[1])


@pytest.mark.strict_jax
def test_sweep_contact_surface_position_on_mesh_and_heightfield() -> None:
    # Planar quad at z = 0 spanning [-2, 2]^2.
    verts = np.asarray(
        ((-2.0, -2.0, 0.0), (2.0, -2.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0)),
        dtype=np.float64,
    )
    tris = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    mesh = TriangleRayQueryPlan(verts, tris)
    hf = HeightFieldGeometrySpec(np.zeros((3, 3), dtype=np.float64))

    entries = (
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=0, shape_id=1),
        SceneShapeEntry.from_heightfield(hf, actor_index=1, shape_id=2),
    )
    poses = jnp.asarray(
        (_identity_pose((0.0, 0.0, 0.0)), _identity_pose((10.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(SceneQueryPlan(entries, initial_poses=poses))
    big_sphere = ConvexCoreParameters.point(margin=2.0)

    starts = jnp.asarray(
        (_identity_pose((0.0, 0.0, 5.0)), _identity_pose((11.0, 1.0, 5.0))),
        dtype=jnp.float64,
    )
    dirs = jnp.asarray(((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)), dtype=jnp.float64)
    res = eqx.filter_jit(scene.sweep)(
        big_sphere, starts, dirs, jnp.full((2,), 10.0, dtype=jnp.float64), poses
    )
    assert bool(res.hit[0]) and int(res.shape_id[0]) == 1
    np.testing.assert_allclose(float(res.distance[0]), 3.0, atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(res.normal[0]), (0.0, 0.0, 1.0), atol=1.0e-5)
    # Contact surface point must lie on z = 0 (NOT swept center z = 2.0).
    np.testing.assert_allclose(np.asarray(res.position[0]), (0.0, 0.0, 0.0), atol=1.0e-5)

    assert bool(res.hit[1]) and int(res.shape_id[1]) == 2
    np.testing.assert_allclose(float(res.distance[1]), 3.0, atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(res.normal[1]), (0.0, 0.0, 1.0), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(res.position[1]), (11.0, 1.0, 0.0), atol=1.0e-5)


@pytest.mark.strict_jax
def test_nonconverged_status_and_admissibility_propagation() -> None:
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="nc-sdf").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere_geom,
        QuantizedSubgridSDFPlan(
            coarse_dims=(8, 8, 8),
            subgrid_size=4,
            quantization="uint16",
            bounds_padding_relative=0.4,
        ),
    )
    verts, tris = _unit_cube_mesh(0.5)
    mesh = TriangleRayQueryPlan(verts, tris)
    entries = (
        SceneShapeEntry.from_subgrid_sdf(sdf, actor_index=0, shape_id=1),
        SceneShapeEntry.from_triangle_mesh(mesh, actor_index=1, shape_id=2),
    )
    poses = jnp.asarray(
        (_identity_pose((0.0, 0.0, 0.0)), _identity_pose((10.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene_nc = prepare_scene_query(
        SceneQueryPlan(
            entries,
            initial_poses=poses,
            max_sphere_trace_steps=1,
            max_sweep_iterations=1,
            gjk_policy=GJKPolicy(max_iterations=1),
        )
    )

    # 1) Raycast SDF step exhaustion -> NONCONVERGED & ineligible admissibility.
    rc = eqx.filter_jit(scene_nc.raycast)(
        jnp.asarray(((-3.0, 0.0, 0.0),), dtype=jnp.float64),
        jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float64),
        jnp.asarray((10.0,), dtype=jnp.float64),
        poses,
    )
    assert not bool(rc.hit[0])
    assert int(rc.status[0]) == int(SceneQueryStatus.NONCONVERGED)
    assert not bool(rc.admissibility.eligible[0])
    assert (int(rc.admissibility.reason_bits[0]) & int(_REASON_NONCONVERGED)) != 0

    # 2) Sweep SDF and mesh step exhaustion -> NONCONVERGED & ineligible admissibility.
    ball = ConvexCoreParameters.point(margin=0.2)
    sw = eqx.filter_jit(scene_nc.sweep)(
        ball,
        jnp.asarray(
            (_identity_pose((-3.0, 0.0, 0.0)), _identity_pose((7.0, 0.0, 0.0))),
            dtype=jnp.float64,
        ),
        jnp.asarray(((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=jnp.float64),
        jnp.asarray((10.0, 10.0), dtype=jnp.float64),
        poses,
    )
    for k in range(2):
        assert not bool(sw.hit[k])
        assert int(sw.status[k]) == int(SceneQueryStatus.NONCONVERGED)
        assert not bool(sw.admissibility.eligible[k])
        assert (int(sw.admissibility.reason_bits[k]) & int(_REASON_NONCONVERGED)) != 0


@pytest.mark.strict_jax
def test_grazing_sdf_raycast_bisection_fallback_stability() -> None:
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="graze-sdf").compile()
    sdf = sample_quantized_subgrid_sdf_from_geometry(
        sphere_geom,
        QuantizedSubgridSDFPlan(
            coarse_dims=(10, 10, 10),
            subgrid_size=4,
            quantization="uint16",
            bounds_padding_relative=0.35,
        ),
    )
    poses = jnp.asarray((_identity_pose((0.0, 0.0, 0.0)),), dtype=jnp.float64)
    scene = prepare_scene_query(
        SceneQueryPlan(
            (SceneShapeEntry.from_subgrid_sdf(sdf, actor_index=0, shape_id=1),),
            initial_poses=poses,
            max_sphere_trace_steps=256,
        )
    )
    # Near-tangent grazing ray at y = 0.495 (true hit at x = -sqrt(0.25 - 0.495^2) = -0.07053)
    # and clean near-miss at y = 0.53.
    origins = jnp.asarray(((-2.0, 0.495, 0.0), (-2.0, 0.53, 0.0)), dtype=jnp.float64)
    dirs = jnp.asarray(((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=jnp.float64)
    res = eqx.filter_jit(scene.raycast)(
        origins, dirs, jnp.full((2,), 5.0, dtype=jnp.float64), poses
    )
    assert bool(res.hit[0])
    assert int(res.status[0]) == int(SceneQueryStatus.HIT)
    expected_t = 2.0 - float(np.sqrt(0.5**2 - 0.495**2))
    np.testing.assert_allclose(float(res.distance[0]), expected_t, atol=3.0e-2)
    pos0 = np.asarray(res.position[0], dtype=np.float64)
    assert abs(float(np.linalg.norm(pos0)) - 0.5) < 2.0e-2
    np.testing.assert_allclose(
        float(np.linalg.norm(np.asarray(res.normal[0]))), 1.0, atol=1.0e-6
    )

    assert not bool(res.hit[1])
    assert int(res.status[1]) == int(SceneQueryStatus.MISS)


@pytest.mark.strict_jax
def test_sweep_mtd_depth_matches_winning_shape_id_under_initial_overlap() -> None:
    target = ConvexCoreParameters.point(margin=0.5)
    swept = ConvexCoreParameters.point(margin=0.5)
    # Non-monotonic shape_ids: index 0 has shape_id=20 (depth 0.2), index 1 has shape_id=5 (depth 0.6).
    entries = (
        SceneShapeEntry.from_convex_core(target, actor_index=0, shape_id=20),
        SceneShapeEntry.from_convex_core(target, actor_index=1, shape_id=5),
    )
    poses_a = jnp.asarray(
        (_identity_pose((0.8, 0.0, 0.0)), _identity_pose((0.4, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene_a = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses_a, max_touches=4)
    )
    start = jnp.asarray((_identity_pose((0.0, 0.0, 0.0)),), dtype=jnp.float64)
    direction = jnp.asarray(((1.0, 0.0, 0.0),), dtype=jnp.float64)
    max_d = jnp.asarray((5.0,), dtype=jnp.float64)

    res_a = eqx.filter_jit(scene_a.sweep)(
        swept, start, direction, max_d, poses_a, compute_mtd=True
    )
    assert bool(res_a.hit[0]) and bool(res_a.initial_overlap[0])
    assert int(res_a.shape_id[0]) == 5
    np.testing.assert_allclose(float(res_a.mtd_depth[0]), 0.6, atol=1.0e-5)

    # Reversed depths: shape_id=20 has depth 0.6, shape_id=5 has depth 0.2 -> still picks shape_id=5 with depth 0.2!
    poses_b = jnp.asarray(
        (_identity_pose((0.4, 0.0, 0.0)), _identity_pose((0.8, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene_b = prepare_scene_query(
        SceneQueryPlan(entries, initial_poses=poses_b, max_touches=4)
    )
    res_b = eqx.filter_jit(scene_b.sweep)(
        swept, start, direction, max_d, poses_b, compute_mtd=True
    )
    assert bool(res_b.hit[0]) and bool(res_b.initial_overlap[0])
    assert int(res_b.shape_id[0]) == 5
    np.testing.assert_allclose(float(res_b.mtd_depth[0]), 0.2, atol=1.0e-5)


@pytest.mark.strict_jax
def test_static_actor_poses_pinned_to_reference_poses_matching_static_bvh() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    entries = (
        SceneShapeEntry.from_convex_core(box, actor_index=0, shape_id=1, is_static=True),
        SceneShapeEntry.from_convex_core(box, actor_index=1, shape_id=2, is_static=False),
    )
    poses_init = jnp.asarray(
        (_identity_pose((0.0, 0.0, 0.0)), _identity_pose((0.0, 5.0, 0.0))),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(SceneQueryPlan(entries, initial_poses=poses_init))

    # Caller tries to move BOTH static actor 0 (to y=10) and dynamic actor 1 (to x=5).
    mutated = jnp.asarray(
        (_identity_pose((0.0, 10.0, 0.0)), _identity_pose((5.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    origins = jnp.asarray(((-3.0, 0.0, 0.0), (-3.0, 10.0, 0.0)), dtype=jnp.float64)
    dirs = jnp.asarray(((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)), dtype=jnp.float64)
    max_d = jnp.full((2,), 20.0, dtype=jnp.float64)

    # Static actor remains pinned to reference_poses[0] = (0, 0, 0), NOT (0, 10, 0).
    rc = eqx.filter_jit(scene.raycast)(origins, dirs, max_d, mutated)
    assert bool(rc.hit[0]) and int(rc.shape_id[0]) == 1
    np.testing.assert_allclose(float(rc.distance[0]), 2.5, atol=1.0e-6)
    assert not bool(rc.hit[1])

    # Dynamic actor moves cleanly to (5, 0, 0).
    rc_dyn = scene.raycast(
        origins[:1],
        dirs[:1],
        max_d[:1],
        mutated,
        query_filter=SceneQueryFilter(include_static=False, include_dynamic=True),
    )
    assert bool(rc_dyn.hit[0]) and int(rc_dyn.shape_id[0]) == 2
    np.testing.assert_allclose(float(rc_dyn.distance[0]), 7.5, atol=1.0e-6)

    # refit() keeps static actor pinned while updating dynamic actor.
    refitted = scene.refit(mutated)
    np.testing.assert_allclose(
        np.asarray(refitted.reference_poses[0]), np.asarray(poses_init[0]), atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(refitted.reference_poses[1]), np.asarray(mutated[1]), atol=0.0
    )

    # Nonfinite static pose still fails closed with INVALID_INPUT.
    bad_poses = poses_init.at[0, 0].set(jnp.nan)
    rc_bad = scene.raycast(origins[:1], dirs[:1], max_d[:1], bad_poses)
    assert int(rc_bad.status[0]) == int(SceneQueryStatus.INVALID_INPUT)
    assert not bool(rc_bad.admissibility.eligible[0])


@pytest.mark.strict_jax
def test_identity_fingerprints_and_heightfield_slab_thickness() -> None:
    box = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    entry_box = SceneShapeEntry.from_convex_core(box, actor_index=0, shape_id=1)

    # 1) Distinct plan_id and prepared_id when initial_poses differ.
    p1 = SceneQueryPlan(
        (entry_box,),
        initial_poses=jnp.asarray((_identity_pose((0.0, 0.0, 0.0)),), dtype=jnp.float64),
    )
    p2 = SceneQueryPlan(
        (entry_box,),
        initial_poses=jnp.asarray((_identity_pose((5.0, 0.0, 0.0)),), dtype=jnp.float64),
    )
    assert p1.plan_id != p2.plan_id
    assert prepare_scene_query(p1).prepared_id != prepare_scene_query(p2).prepared_id

    # 2) Distinct entry_id for two polytopes sharing identical half_extents and margin.
    cube_v, cube_f = _unit_cube_mesh(0.5)
    octa_v = np.asarray(
        (
            (0.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, -0.5, 0.0),
            (0.0, 0.0, 0.5),
            (0.0, 0.0, -0.5),
        ),
        dtype=np.float64,
    )
    octa_f = np.asarray(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    poly_cube = ConvexCoreParameters.polytope(cube_v, cube_f, margin=0.0)
    poly_octa = ConvexCoreParameters.polytope(octa_v, octa_f, margin=0.0)
    np.testing.assert_allclose(
        np.asarray(poly_cube.half_extents), np.asarray(poly_octa.half_extents), atol=0.0
    )
    e_cube = SceneShapeEntry.from_convex_core(poly_cube, actor_index=0, shape_id=1)
    e_octa = SceneShapeEntry.from_convex_core(poly_octa, actor_index=0, shape_id=1)
    assert e_cube.entry_id != e_octa.entry_id

    # 3) HeightField slab thickness in overlap and point_distance.
    hf = HeightFieldGeometrySpec(np.zeros((3, 3), dtype=np.float64), thickness=2.0)
    poses = jnp.asarray((_identity_pose((0.0, 0.0, 0.0)),), dtype=jnp.float64)
    scene_hf = prepare_scene_query(
        SceneQueryPlan(
            (SceneShapeEntry.from_heightfield(hf, actor_index=0, shape_id=9),),
            initial_poses=poses,
        )
    )
    probe = ConvexCoreParameters.point(margin=0.2)
    ov_poses = jnp.asarray(
        (
            _identity_pose((1.0, 1.0, -0.5)),  # inside slab [-2, 0]
            _identity_pose((1.0, 1.0, -1.5)),  # inside slab [-2, 0]
            _identity_pose((1.0, 1.0, -2.5)),  # below slab by 0.5 > R=0.2
        ),
        dtype=jnp.float64,
    )
    ov = eqx.filter_jit(scene_hf.overlap)(probe, ov_poses, poses)
    assert bool(ov.overlaps[0])
    assert bool(ov.overlaps[1])
    assert not bool(ov.overlaps[2])

    pts = jnp.asarray(
        (
            (1.0, 1.0, -0.5),  # inside slab, closer to top z=0
            (1.0, 1.0, -1.7),  # inside slab, closer to bottom z=-2
            (1.0, 1.0, -2.5),  # outside below slab by 0.5
        ),
        dtype=jnp.float64,
    )
    pd = eqx.filter_jit(scene_hf.point_distance)(pts, poses)
    assert bool(pd.inside[0])
    np.testing.assert_allclose(float(pd.signed_distance[0]), -0.5, atol=1.0e-6)
    np.testing.assert_allclose(float(pd.distance[0]), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(pd.closest_point[0]), (1.0, 1.0, 0.0), atol=1.0e-6
    )
    np.testing.assert_allclose(np.asarray(pd.normal[0]), (0.0, 0.0, 1.0), atol=1.0e-6)

    assert bool(pd.inside[1])
    np.testing.assert_allclose(float(pd.signed_distance[1]), -0.3, atol=1.0e-6)
    np.testing.assert_allclose(float(pd.distance[1]), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(pd.closest_point[1]), (1.0, 1.0, -2.0), atol=1.0e-6
    )
    np.testing.assert_allclose(np.asarray(pd.normal[1]), (0.0, 0.0, -1.0), atol=1.0e-6)

    assert not bool(pd.inside[2])
    np.testing.assert_allclose(float(pd.signed_distance[2]), 0.5, atol=1.0e-6)
    np.testing.assert_allclose(float(pd.distance[2]), 0.5, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(pd.closest_point[2]), (1.0, 1.0, -2.0), atol=1.0e-6
    )
    np.testing.assert_allclose(np.asarray(pd.normal[2]), (0.0, 0.0, -1.0), atol=1.0e-6)


@pytest.mark.strict_jax
def test_raycast_does_not_turn_an_ambiguous_triangle_hit_into_a_miss() -> None:
    vertices = np.asarray([[0, 0, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float64)
    faces = np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.int32)
    entry = SceneShapeEntry.from_triangle_mesh(
        TriangleRayQueryPlan(vertices, faces), actor_index=0, shape_id=1
    )
    scene = prepare_scene_query(
        SceneQueryPlan((entry,), initial_poses=_identity_pose()[None])
    )
    origins = jnp.asarray([[0.25, 0.25, 1.0], [0.25, 0.25, 1.0]], dtype=jnp.float64)
    directions = jnp.asarray([[0, 0, -1], [0, 0, -1]], dtype=jnp.float64)
    limits = jnp.asarray([0.5, 1.0], dtype=jnp.float64)
    result = eqx.filter_jit(scene.raycast)(origins, directions, limits)
    np.testing.assert_array_equal(
        result.status, [SceneQueryStatus.MISS, SceneQueryStatus.NONCONVERGED]
    )


@pytest.mark.strict_jax
def test_raycast_actor_velocities_and_inside_parity_guard() -> None:
    box_a = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    box_b = ConvexCoreParameters.box((0.5, 0.5, 0.5))
    entries = (
        SceneShapeEntry.from_convex_core(box_a, actor_index=0, shape_id=10),
        SceneShapeEntry.from_convex_core(box_b, actor_index=1, shape_id=20),
    )
    poses = jnp.asarray(
        (_identity_pose((0.0, 0.0, 0.0)), _identity_pose((10.0, 0.0, 0.0))),
        dtype=jnp.float64,
    )
    scene = prepare_scene_query(SceneQueryPlan(entries, initial_poses=poses))
    velocities = SceneActorVelocities(
        jnp.asarray([[1.0, -2.0, 0.5], [0.0, 3.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 4.0], [2.0, -1.0, 0.5]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=jnp.float64),
    )
    # Ray 0 hits actor 0 at (-0.5, 0.25, 0.0); Ray 1 hits actor 1 at (9.5, 0.0, 0.2); Ray 2 misses.
    origins = jnp.asarray(
        [[-3.0, 0.25, 0.0], [7.0, 0.0, 0.2], [0.0, 5.0, 0.0]], dtype=jnp.float64
    )
    directions = jnp.asarray(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64
    )
    max_dists = jnp.full((3,), 10.0, dtype=jnp.float64)

    res = eqx.filter_jit(scene.raycast)(
        origins, directions, max_dists, poses, actor_velocities=velocities
    )
    p0 = np.asarray([-0.5, 0.25, 0.0])
    v0_expected = np.asarray([1.0, -2.0, 0.5]) + np.cross([0.0, 0.0, 4.0], p0)
    p1 = np.asarray([9.5, 0.0, 0.2]) - np.asarray([10.0, 0.0, 0.0])
    v1_expected = np.asarray([0.0, 3.0, 0.0]) + np.cross([2.0, -1.0, 0.5], p1)
    np.testing.assert_allclose(np.asarray(res.hit_velocities[0]), v0_expected, atol=1e-6)
    np.testing.assert_allclose(np.asarray(res.hit_velocities[1]), v1_expected, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(res.hit_velocities[2]), np.zeros((3,)), atol=1e-12
    )

    # Differentiable wrt linear and angular velocities.
    def vel_objective(lin: Array, ang: Array) -> Array:
        v_state = SceneActorVelocities(lin, ang, velocities.reference_points)
        r = scene.raycast(
            origins[:1], directions[:1], max_dists[:1], poses, actor_velocities=v_state
        )
        return jnp.sum(r.hit_velocities)

    grad_lin, grad_ang = jax.grad(vel_objective, argnums=(0, 1))(
        velocities.linear_velocities, velocities.angular_velocities
    )
    np.testing.assert_allclose(np.asarray(grad_lin[0]), [1.0, 1.0, 1.0], atol=1e-12)
    assert bool(jnp.all(jnp.isfinite(grad_ang)))

    # Abutting party wall deduplication under inside_parity_guard=True.
    verts_a, tris_a = _unit_cube_mesh(0.5)
    verts_a = verts_a + np.asarray([0.5, 0.0, 0.0])  # x in [0, 1]
    verts_b, tris_b = _unit_cube_mesh(0.5)
    verts_b = verts_b + np.asarray(
        [1.5, 0.0, 0.0]
    )  # x in [1, 2], shares party wall x = 1
    abutting_entries = (
        SceneShapeEntry.from_triangle_mesh(
            TriangleRayQueryPlan(
                verts_a, tris_a, entity_ids=np.zeros((12,), dtype=np.int32)
            ),
            actor_index=0,
            shape_id=101,
        ),
        SceneShapeEntry.from_triangle_mesh(
            TriangleRayQueryPlan(
                verts_b, tris_b, entity_ids=np.zeros((12,), dtype=np.int32)
            ),
            actor_index=1,
            shape_id=102,
        ),
    )
    abutting_poses = jnp.asarray((_identity_pose(), _identity_pose()), dtype=jnp.float64)
    plan_raw = SceneQueryPlan(
        abutting_entries,
        initial_poses=abutting_poses,
        max_touches=4,
        inside_parity_guard=False,
    )
    plan_guarded = SceneQueryPlan(
        abutting_entries,
        initial_poses=abutting_poses,
        max_touches=4,
        inside_parity_guard=True,
    )
    assert plan_raw.plan_id != plan_guarded.plan_id

    # Ray starting inside Building A (x = 0.5) hits Building A exit (x=1) and Building B entry (x=1).
    ray_o = jnp.asarray([[0.5, 0.1, 0.1], [-1.0, 0.1, 0.1]], dtype=jnp.float64)
    ray_d = jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
    ray_m = jnp.asarray([5.0, 5.0], dtype=jnp.float64)
    res_raw = eqx.filter_jit(prepare_scene_query(plan_raw).raycast)(
        ray_o, ray_d, ray_m, abutting_poses, mode="multi-touch"
    )
    res_guarded = eqx.filter_jit(prepare_scene_query(plan_guarded).raycast)(
        ray_o, ray_d, ray_m, abutting_poses, mode="multi-touch"
    )
    assert int(res_raw.touch_count[0]) == 2
    assert int(res_guarded.touch_count[0]) == 1
    np.testing.assert_allclose(float(res_guarded.touch_distances[0, 0]), 0.5, atol=1e-6)
    # Second ray hits x=0 then x=1 (separated by 1.0 m) -> both touches preserved!
    assert int(res_guarded.touch_count[1]) == 2


@pytest.mark.strict_jax
def test_frame_timeline_evaluate_kinematics_matches_finite_differences() -> None:
    from phydrax.geometry._frame_timeline import FrameTransformTimeline
    from phydrax.geometry.analytic import RigidFrame
    from phydrax.measurement._time import SampleTimeAxis
    from phydrax.units import SECOND

    def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
        u = axis / np.linalg.norm(axis)
        k = np.asarray(
            [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)

    axis1 = np.asarray([0.3, -0.5, 0.8], dtype=np.float64)
    axis2 = np.asarray([-0.6, 0.4, 0.2], dtype=np.float64)
    r0 = np.eye(3, dtype=np.float64)
    r1 = rot_axis_angle(axis1, 0.9) @ r0
    r2 = rot_axis_angle(axis2, 0.7) @ r1

    frames = (
        RigidFrame(r0, np.asarray([1.0, -2.0, 0.5], dtype=np.float64)),
        RigidFrame(r1, np.asarray([3.5, 0.5, -1.0], dtype=np.float64)),
        RigidFrame(r2, np.asarray([2.0, 4.0, 2.5], dtype=np.float64)),
    )
    time_axis = SampleTimeAxis(
        "frame-time", np.asarray([0.0, 2.0, 5.0], dtype=np.float64), SECOND
    )
    timeline = FrameTransformTimeline(
        "body", "world", time_axis, frames, "cal-1"
    ).prepare()

    t_eval = jnp.asarray([0.75, 3.25], dtype=jnp.float64)
    rot, trans, lin_v, ang_v, ev = timeline.evaluate_kinematics(t_eval)
    assert bool(ev.successful)

    eps = 1.0e-6
    rot_p, trans_p, _ = timeline.evaluate(t_eval + eps)
    rot_m, trans_m, _ = timeline.evaluate(t_eval - eps)
    dtrans_fd = (trans_p - trans_m) / (2.0 * eps)
    drot_fd = (rot_p - rot_m) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(lin_v), np.asarray(dtrans_fd), atol=1e-7)

    # Verify dR/dt = [ω]× R and rigid point velocity v + ω × (p - T) = dp/dt.
    p_local = np.asarray([0.4, -1.2, 0.7], dtype=np.float64)
    for i in range(2):
        w = np.asarray(ang_v[i])
        skew_w = np.asarray([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
        np.testing.assert_allclose(
            skew_w @ np.asarray(rot[i]), np.asarray(drot_fd[i]), atol=1e-6
        )
        p_t = np.asarray(rot[i]) @ p_local + np.asarray(trans[i])
        p_plus = np.asarray(rot_p[i]) @ p_local + np.asarray(trans_p[i])
        p_minus = np.asarray(rot_m[i]) @ p_local + np.asarray(trans_m[i])
        dp_fd = (p_plus - p_minus) / (2.0 * eps)
        dp_kin = np.asarray(lin_v[i]) + np.cross(w, p_t - np.asarray(trans[i]))
        np.testing.assert_allclose(dp_kin, dp_fd, atol=1e-6)

    # Out-of-domain refuses by default and succeeds when allow_extrapolation=True.
    _, _, lv_oob, av_oob, ev_oob = timeline.evaluate_kinematics(
        jnp.asarray(-0.5, dtype=jnp.float64)
    )
    assert not bool(ev_oob.successful)
    assert bool(jnp.all(jnp.isnan(lv_oob))) and bool(jnp.all(jnp.isnan(av_oob)))

    _, _, lv_ext, av_ext, ev_ext = timeline.evaluate_kinematics(
        jnp.asarray(-0.5, dtype=jnp.float64), allow_extrapolation=True
    )
    assert bool(ev_ext.successful)
    assert bool(jnp.all(jnp.isfinite(lv_ext))) and bool(jnp.all(jnp.isfinite(av_ext)))
