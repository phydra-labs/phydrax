# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for Minkowski convex cores, GJK/EPA, and manifold clipping."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.discretization.contact import (
    ClippedContactManifold,
    ContactManifoldClipPolicy,
    convex_core_contact_manifold,
    reduce_contact_manifold_4pt,
)
from phydrax.geometry import (
    ClosestPointResult,
    convex_core_aabb,
    convex_core_contact_face,
    convex_core_pack_aabb,
    convex_core_pack_contact_face,
    convex_core_pack_support,
    convex_core_proximity,
    convex_core_support,
    ConvexCoreGeometry,
    ConvexCoreKind,
    ConvexCorePack,
    ConvexCoreParameters,
    ConvexProximityResult,
    cook_cubemap_gauss_map,
    CubemapGaussMap,
    DesignState,
    epa_penetration,
    EPAPolicy,
    EPAResult,
    GeometryMassProperties,
    gjk_distance,
    gjk_raycast_sweep,
    GJKPolicy,
    GJKResult,
    GJKSweepResult,
)


def convex_core_and_gjk_contracts(
    design: DesignState,
    points: Array,
    vertices: Array,
    faces: Array,
    position: Array,
    rotation: Array,
    direction: Array,
    depths: Array,
    active_mask: Array,
) -> None:
    box = ConvexCoreParameters("box", (0.5, 0.4, 0.3), 0.05)
    assert_type(box, ConvexCoreParameters)
    assert_type(box.kind, ConvexCoreKind)

    gauss_map = cook_cubemap_gauss_map(vertices, faces, subdivision=4)
    assert_type(gauss_map, CubemapGaussMap)

    polytope = ConvexCoreParameters(
        "polytope",
        (1.0, 1.0, 1.0),
        0.02,
        vertices=vertices,
        faces=faces,
        gauss_map=gauss_map,
    )
    assert_type(polytope, ConvexCoreParameters)

    geometry = ConvexCoreGeometry(box)
    assert_type(geometry, ConvexCoreGeometry)
    assert_type(geometry.closest_point(design, points), ClosestPointResult)
    assert_type(geometry.mass_properties(design), GeometryMassProperties)
    assert_type(geometry.support_map(design, points), Array)
    assert_type(convex_core_support(box, direction), Array)
    assert_type(convex_core_aabb(box, position, rotation), Array)
    assert_type(convex_core_contact_face(box, direction), tuple[Array, Array, Array])

    pack = ConvexCorePack.from_cores((box, polytope))
    assert_type(pack, ConvexCorePack)
    assert_type(convex_core_pack_support(pack, 0, direction), Array)
    assert_type(convex_core_pack_aabb(pack, 0, position, rotation), Array)
    assert_type(
        convex_core_pack_contact_face(pack, 0, direction),
        tuple[Array, Array, Array],
    )

    gjk_policy = GJKPolicy(max_iterations=32, tolerance=1.0e-11)
    epa_policy = EPAPolicy(max_iterations=48, max_vertices=48, max_faces=96)
    assert_type(gjk_policy, GJKPolicy)
    assert_type(epa_policy, EPAPolicy)

    gjk = gjk_distance(
        box, position, rotation, polytope, position, rotation, policy=gjk_policy
    )
    assert_type(gjk, GJKResult)

    epa = epa_penetration(
        gjk, box, position, rotation, polytope, position, rotation, policy=epa_policy
    )
    assert_type(epa, EPAResult)

    proximity = convex_core_proximity(
        box,
        position,
        rotation,
        polytope,
        position,
        rotation,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
    )
    assert_type(proximity, ConvexProximityResult)

    sweep = gjk_raycast_sweep(
        box,
        position,
        rotation,
        direction,
        polytope,
        position,
        rotation,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
    )
    assert_type(sweep, GJKSweepResult)

    clip_policy = ContactManifoldClipPolicy(max_polygon_vertices=16)
    assert_type(clip_policy, ContactManifoldClipPolicy)
    manifold = convex_core_contact_manifold(
        box,
        position,
        rotation,
        polytope,
        position,
        rotation,
        gjk_policy=gjk_policy,
        epa_policy=epa_policy,
        clip_policy=clip_policy,
    )
    assert_type(manifold, ClippedContactManifold)
    assert_type(
        reduce_contact_manifold_4pt(points, depths, active_mask, direction),
        tuple[Array, Array, Array],
    )

    # Deliberate static contract rejections.
    ConvexCoreParameters("torus", (0.5, 0.5, 0.5))  # ty: ignore[invalid-argument-type]
    ConvexCoreGeometry(gjk_policy)  # ty: ignore[invalid-argument-type]
    gjk_distance(geometry, position, rotation, polytope, position, rotation)  # ty: ignore[invalid-argument-type]
    epa_penetration(proximity, box, position, rotation, polytope, position, rotation)  # ty: ignore[invalid-argument-type]
    convex_core_contact_manifold(
        box,
        position,
        rotation,
        polytope,
        position,
        rotation,
        clip_policy=gjk_policy,  # ty: ignore[invalid-argument-type]
    )
