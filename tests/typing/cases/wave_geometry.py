# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for Wave 1 wave-propagation geometry surfaces."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.geometry import (
    coarsen_surface_hash,
    condition_surface_for_wave_propagation,
    decode_octahedral_morton_hash,
    discover_wave_paths,
    encode_octahedral_morton_hash,
    encode_surface_class_hash,
    extract_wedge_topology,
    FermatStationPlan,
    fibonacci_sphere_directions,
    intersect_triangle_rays,
    is_reserved_surface_hash,
    MeshConditioningEvidence,
    MeshConditioningPolicy,
    PathCandidateTopology,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    prepare_triangle_ray_query,
    PreparedFrameTransformTimeline,
    PreparedSceneQuery,
    PreparedTriangleRayQuery,
    refine_fermat_paths,
    RefinedWavePaths,
    SceneActorVelocities,
    SceneQueryPlan,
    SceneRaycastResult,
    SceneShapeEntry,
    SpatialSurfaceHashConfig,
    SurfaceHashClass,
    SurfaceModel,
    TriangleRayIntersectionResult,
    TriangleRayQueryPlan,
    WedgeExtractionEvidence,
    WedgeExtractionPolicy,
    WedgeTopology,
)
from phydrax.geometry._frame_timeline import FrameQueryEvidence


def wave_geometry_contracts(
    surface: SurfaceModel,
    vertices: Array,
    triangles: Array,
    origins: Array,
    directions: Array,
    max_distances: Array,
    tx: Array,
    rx: Array,
    lats: Array,
    lons: Array,
    scene: PreparedSceneQuery,
    shape_entry: SceneShapeEntry,
    timeline: PreparedFrameTransformTimeline,
) -> None:
    # 1. Upgraded TriangleRayQueryPlan selectors and query result.
    ray_plan = TriangleRayQueryPlan(
        vertices,
        triangles,
        acceleration="bvh",
        precision_mode="fp64-refined",
        hit_mode="any",
        max_traversal_steps=32,
    )
    prepared_ray = prepare_triangle_ray_query(ray_plan)
    assert_type(prepared_ray, PreparedTriangleRayQuery)
    ray_res = intersect_triangle_rays(
        prepared_ray, origins, directions, max_distances=max_distances
    )
    assert_type(ray_res, TriangleRayIntersectionResult)

    # 2. SceneActorVelocities, inside_parity_guard, and timeline kinematics.
    velocities = SceneActorVelocities(origins, directions, origins)
    assert_type(velocities.linear_velocities, Array)
    scene_plan = SceneQueryPlan((shape_entry,), inside_parity_guard=True)
    assert_type(scene_plan, SceneQueryPlan)
    rc_res = scene.raycast(
        origins, directions, max_distances, actor_velocities=velocities
    )
    assert_type(rc_res, SceneRaycastResult)
    assert_type(rc_res.hit_velocities, Array)

    rot, trans, lin_v, ang_v, frame_ev = timeline.evaluate_kinematics(0.5)
    assert_type(rot, Array)
    assert_type(trans, Array)
    assert_type(lin_v, Array)
    assert_type(ang_v, Array)
    assert_type(frame_ev, FrameQueryEvidence)

    # 3. Mesh conditioning and wedge topology extraction.
    cond_policy = MeshConditioningPolicy(enforce_manifold_shell=True)
    cond_surface, cond_ev = condition_surface_for_wave_propagation(surface, cond_policy)
    assert_type(cond_surface, SurfaceModel)
    assert_type(cond_ev, MeshConditioningEvidence)

    wedges, wedge_ev = extract_wedge_topology(
        vertices, triangles, policy=WedgeExtractionPolicy(include_free_edges=True)
    )
    assert_type(wedges, WedgeTopology)
    assert_type(wedge_ev, WedgeExtractionEvidence)
    assert_type(wedges.exterior_wedge_factor, Array)

    # 4. Spatial surface hashing.
    cfg = SpatialSurfaceHashConfig()
    keys = encode_octahedral_morton_hash(lats, lons, config=cfg)
    assert_type(keys, Array)
    dec_lat, dec_lon = decode_octahedral_morton_hash(keys, config=cfg)
    assert_type(dec_lat, Array)
    assert_type(dec_lon, Array)
    coarse = coarsen_surface_hash(keys, 8, config=cfg)
    assert_type(coarse, Array)
    terrain_key = encode_surface_class_hash(SurfaceHashClass.TERRAIN, config=cfg)
    assert_type(terrain_key, Array)
    reserved = is_reserved_surface_hash(terrain_key, config=cfg)
    assert_type(reserved, Array)

    # 5. Path discovery and Fermat stationary-path refinement.
    fib = fibonacci_sphere_directions(64)
    assert_type(fib, Array)
    disc_plan = PathDiscoveryPlan(PathDiscoveryPolicy(max_bounces=2, max_paths=32))
    candidates = discover_wave_paths(prepared_ray, tx, rx, disc_plan, wedges=wedges)
    assert_type(candidates, PathCandidateTopology)
    fermat_plan = FermatStationPlan(derivative_mode="implicit-fermat")
    refined = refine_fermat_paths(
        candidates, prepared_ray, tx, rx, fermat_plan, wedges=wedges
    )
    assert_type(refined, RefinedWavePaths)
    assert_type(refined.path_lengths, Array)

    # Negative static checks (invalid selector literals & mismatched types).
    TriangleRayQueryPlan(
        vertices,
        triangles,
        precision_mode="fp16",  # ty: ignore[invalid-argument-type]
    )
    TriangleRayQueryPlan(
        vertices,
        triangles,
        hit_mode="all",  # ty: ignore[invalid-argument-type]
    )
    FermatStationPlan(
        derivative_mode="unrolled",  # ty: ignore[invalid-argument-type]
    )
    condition_surface_for_wave_propagation(
        "not-a-surface",  # ty: ignore[invalid-argument-type]
        cond_policy,
    )
    encode_surface_class_hash(
        "terrain",  # ty: ignore[invalid-argument-type]
    )
