#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX integration tests for multi-env LBVH, ConvexCore/SDF contact, PCM, and DEM."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.applications.contact._cone import ContactConeBranch
from phydrax.applications.contact._manifold import (
    ContactManifoldObservation,
    ContactManifoldPolicy,
    ContactManifoldState,
    GeometricPCMReductionPolicy,
    record_contact_response,
    update_contact_manifold,
    update_geometric_pcm_manifold,
)
from phydrax.applications.contact._participant_adapters import (
    ArticulatedPrimitiveContactParticipant,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedContactTrajectory,
    ArticulatedLiftedPath,
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.contact._ccd import (
    AdmissiblePathPlan,
    AdmissiblePathStatus,
    CCDStatus,
    certify_admissible_path,
    collision_free_step_limit,
    InclusionCCDPlan,
)
from phydrax.discretization.contact._compiled_search import LBVHContactSearchPlan
from phydrax.discretization.contact._face_clipping import (
    ClippedContactManifold,
    ContactManifoldClipPolicy,
    convex_core_contact_manifold,
)
from phydrax.discretization.contact._implicit_geometry import PlaneContactGeometry
from phydrax.discretization.contact._participant import (
    ContactParticipantScene,
    LinearContactParticipant,
)
from phydrax.discretization.contact._search import ContactSearchStatus
from phydrax.discretization.contact._stencils import (
    ContactPrimitiveProfile,
    ContactStencilKind,
)
from phydrax.discretization.contact._surface import (
    CollisionFeatureKind,
    CollisionFeaturePolicy,
    CollisionSurfacePlan,
    PreparedCollisionSurface,
    selection_collision_operator,
)
from phydrax.discretization.particle import _convex_contact as convex_contact_mod
from phydrax.discretization.particle._convex_contact import (
    ConvexShapePlan,
    ConvexShapeSetPlan,
    PreparedConvexShapeSet,
)
from phydrax.discretization.particle._dem_contact import (
    LevelSetPenaltyNormalPlan,
    LevelSetTangentialContactPlan,
)
from phydrax.discretization.particle._level_set import (
    evaluate_level_set_point_query,
    LevelSetRigidShapeSetPlan,
    LevelSetShapeTemplatePlan,
    PreparedLevelSetRigidShapeSet,
)
from phydrax.discretization.particle._pair_state import ParticlePairKeySpace
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
)
from phydrax.discretization.spatial._sdf_subgrid import QuantizedSubgridSDFPlan
from phydrax.geometry import Sphere
from phydrax.geometry._convex_core import (
    convex_core_mass_properties,
    ConvexCoreGeometry,
    ConvexCorePack,
    ConvexCoreParameters,
)
from phydrax.geometry._voxel_sampling import sample_quantized_subgrid_sdf_from_geometry
from phydrax.geometry.design._schema import DesignState, ParameterSchema
from phydrax.linalg import ArraySpace


def _unit_cube_convex_shape(half_extent: float = 0.5) -> ConvexShapePlan:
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
    return ConvexShapePlan(vertices, triangles, 0)


def _hinge_articulation() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([10, 11], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 2.0]), ambient_dimension=3
    ).prepare()
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.broadcast_to(jnp.eye(3), (2, 3, 3)),
        fixed_mask=jnp.asarray([True, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2),
        jnp.zeros((2, 3)),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([20]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        )
    ).prepare(bodies, reference)
    return phx.discretization.ReducedArticulationPlan(
        10, jnp.asarray([20]), jnp.asarray([10]), jnp.asarray([11])
    ).prepare(graph, reference)


@pytest.mark.strict_jax
def test_multi_env_lbvh_32_colocated_envs_zero_cross_pairs_and_shared_ground() -> None:
    num_envs = 32
    shared_env_id = -1
    # 2 dynamic spheres per environment + 1 shared static obstacle at the exact same coords!
    n_env_verts = 2 * num_envs
    n_verts = n_env_verts + 1

    env_positions = np.tile(
        np.asarray(((0.0, 0.0, 0.25), (0.3, 0.0, 0.25)), dtype=np.float64),
        (num_envs, 1),
    )
    shared_obstacle = np.asarray(((0.15, 0.0, 0.25),), dtype=np.float64)
    positions = jnp.asarray(
        np.concatenate((env_positions, shared_obstacle), axis=0), dtype=jnp.float64
    )

    static_mask = np.zeros((n_verts,), dtype=np.bool_)
    static_mask[-1] = True
    surface = CollisionSurfacePlan(
        np.arange(n_verts, dtype=np.int64),
        ambient_dimension=3,
        codimensional_mask=np.ones((n_verts,), dtype=np.bool_),
        static_mask=static_mask,
        physical_radius=np.full((n_verts,), 0.2, dtype=np.float64),
        allow_isolated_vertices=True,
    )
    ground_plane = PlaneContactGeometry(
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        0.0,
        feature_policy=CollisionFeaturePolicy(
            np.asarray((10_000,), dtype=np.int64),
            np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
            participant_ids=1,
            body_ids=1,
            material_ids=0,
            patch_ids=0,
            static_mask=True,
            provenance_id="multi-env-shared-ground",
        ),
    )
    prepared_surface = PreparedCollisionSurface(
        surface,
        positions,
        selection_collision_operator(
            ArraySpace((n_verts, 3), dtype=jnp.float64),
            np.arange(n_verts, dtype=np.int32),
        ),
    )
    scene = ContactParticipantScene(
        (LinearContactParticipant(prepared_surface),), planes=(ground_plane,)
    )

    # Environment IDs per primitive (plane automatically defaults to shared_env_id).
    prim_env_ids = np.repeat(np.arange(num_envs, dtype=np.int32), 2)
    env_ids = np.concatenate((prim_env_ids, np.asarray((shared_env_id,), dtype=np.int32)))

    plan = LBVHContactSearchPlan(
        scene,
        activation_distance=0.5,
        maximum_traversal_visits=4096,
        vertex_vertex_capacity=4 * num_envs,
        vertex_plane_capacity=3 * num_envs,
        primitive_profile=ContactPrimitiveProfile.SPHERE_CAPSULE,
        env_ids=env_ids,
        shared_env_id=shared_env_id,
        env_bits=16,
    )
    result = eqx.filter_jit(plan.evaluate)(scene, positions)
    assert bool(result.epoch.complete)
    assert int(result.epoch.status) == int(ContactSearchStatus.SUCCESS)

    # Check vertex-vertex pairs: 32 intra-env + 64 (each env sphere vs shared obstacle) = 96.
    vv = result.epoch.vertex_vertex
    valid_vv = np.asarray(vv.valid)
    assert int(np.sum(valid_vv)) == 3 * num_envs
    left_v = np.asarray(vv.left_feature_indices)[valid_vv]
    right_v = np.asarray(vv.right_feature_indices)[valid_vv]
    left_env = env_ids[left_v]
    right_env = env_ids[right_v]
    cross_env = (
        (left_env != right_env)
        & (left_env != shared_env_id)
        & (right_env != shared_env_id)
    )
    assert int(np.sum(cross_env)) == 0
    intra_env = (left_env == right_env) & (left_env != shared_env_id)
    shared_pairs = (left_env == shared_env_id) | (right_env == shared_env_id)
    assert int(np.sum(intra_env)) == num_envs
    assert int(np.sum(shared_pairs)) == 2 * num_envs

    # Check shared ground plane pairs: all 64 dynamic env spheres pair with ground plane.
    vp = result.epoch.vertex_plane
    assert int(np.sum(np.asarray(vp.valid))) == 2 * num_envs

    # Verify O(E) subtree pruning: visits << naive O((2E)^2) overlap (~4000+ visits).
    assert int(result.evidence.traversal_visits) < 1200


@pytest.mark.strict_jax
def test_convex_core_search_ccd_and_articulated_rotated_interval_bounds() -> None:
    # 1) CONVEX_CORE profile search & CCD with 2 convex centers + 1 static triangle + 1 plane.
    surface = CollisionSurfacePlan(
        np.arange(5, dtype=np.int64),
        ambient_dimension=3,
        faces=np.asarray(((2, 3, 4),), dtype=np.int32),
        face_ids=np.asarray((100,), dtype=np.int64),
        codimensional_mask=np.asarray((True, True, False, False, False), dtype=np.bool_),
        static_mask=np.asarray((False, False, True, True, True), dtype=np.bool_),
        physical_radius=np.asarray((0.2, 0.2, 0.0, 0.0, 0.0), dtype=np.float64),
        allow_isolated_vertices=True,
    )
    plane = PlaneContactGeometry(
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        0.0,
        feature_policy=CollisionFeaturePolicy(
            np.asarray((200,), dtype=np.int64),
            np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
            participant_ids=1,
            body_ids=1,
            material_ids=0,
            patch_ids=0,
            static_mask=True,
            provenance_id="convex-core-plane",
        ),
    )
    start = jnp.asarray(
        (
            (0.0, 0.0, 0.5),
            (0.8, 0.0, 0.5),
            (-1.0, -1.0, 1.2),
            (1.0, -1.0, 1.2),
            (0.0, 1.0, 1.2),
        ),
        dtype=jnp.float64,
    )
    prepared_surface = PreparedCollisionSurface(
        surface,
        start,
        selection_collision_operator(
            ArraySpace((5, 3), dtype=jnp.float64),
            np.arange(5, dtype=np.int32),
        ),
    )
    scene = ContactParticipantScene(
        (LinearContactParticipant(prepared_surface),), planes=(plane,)
    )
    end = start.at[0].set(jnp.asarray((0.6, 0.0, 0.5), dtype=jnp.float64))
    search = LBVHContactSearchPlan(
        scene,
        activation_distance=1.0,
        maximum_traversal_visits=512,
        convex_convex_capacity=4,
        convex_plane_capacity=4,
        convex_triangle_capacity=4,
        primitive_profile=ContactPrimitiveProfile.CONVEX_CORE,
    )
    res = eqx.filter_jit(search.evaluate)(scene, start, end_positions=end)
    assert bool(res.epoch.complete)
    assert res.epoch.convex_convex is not None
    assert res.epoch.convex_plane is not None
    assert res.epoch.convex_triangle is not None
    assert res.epoch.convex_convex.kind == ContactStencilKind.CONVEX_CONVEX
    assert int(jnp.sum(res.epoch.convex_convex.valid)) == 1
    assert int(jnp.sum(res.epoch.convex_plane.valid)) == 2
    assert int(jnp.sum(res.epoch.convex_triangle.valid)) == 2

    ccd = collision_free_step_limit(
        InclusionCCDPlan(time_tolerance=1.0e-6), scene, res.epoch, start, end
    )
    assert int(ccd.status) == int(CCDStatus.SUCCESS)
    # Vertex 0 moves from x=0 to x=0.6 toward vertex 1 at x=0.8 (sum radii 0.4) -> impact at s = 0.4/0.6 = 2/3.
    np.testing.assert_allclose(float(ccd.minimum_time_of_impact), 2.0 / 3.0, atol=1.0e-4)

    # 2) ArticulatedCollisionGeometry with rotated BOX, CYLINDER, and SUBGRID_SDF.
    articulation = _hinge_articulation()
    box_he = (0.3, 0.15, 0.1)
    box_core = ConvexCoreParameters.box(box_he, margin=0.02)
    cyl_core = ConvexCoreParameters.cylinder(radius=0.12, half_height=0.25, margin=0.01)
    sdf_sphere = sample_quantized_subgrid_sdf_from_geometry(
        Sphere((0.0, 0.0, 0.0), 0.15, feature_id="art-sdf").compile(),
        QuantizedSubgridSDFPlan(coarse_dims=(4, 4, 4), subgrid_size=2),
    )
    q_local = (
        (float(np.cos(0.2)), 0.0, 0.0, float(np.sin(0.2))),
        (1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
    )
    geom = ArticulatedCollisionGeometry(
        articulation,
        primitive_ids=(1, 2, 3),
        primitive_body_ids=(11, 11, 11),
        primitive_kinds=(
            ArticulatedPrimitiveKind.BOX,
            ArticulatedPrimitiveKind.CYLINDER,
            ArticulatedPrimitiveKind.SUBGRID_SDF,
        ),
        local_first=((0.2, 0.0, 0.0), (-0.2, 0.1, 0.0), (0.0, -0.1, 0.2)),
        local_second=((0.2, 0.0, 0.0), (-0.2, 0.1, 0.0), (0.0, -0.1, 0.2)),
        radii=(0.4, 0.3, 0.2),
        convex_cores=(box_core, cyl_core, None),
        local_orientations=q_local,
        subgrid_sdfs=(sdf_sphere,),
    )
    assert not geom.is_sphere_capsule_only

    path = ArticulatedLiftedPath(
        articulation,
        jnp.asarray((0.1,), dtype=jnp.float64),
        jnp.asarray((0.8,), dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    traj = ArticulatedContactTrajectory(geom, path)
    enclosure, _ = eqx.filter_jit(traj.interval_bounds)(0.0, 1.0)
    assert bool(enclosure.successful)

    # Verify center enclosure encloses every primitive center across s in [0, 1],
    # and inflating by the validated enclosing radii contains every rotated box
    # corner and SDF surface point without double-counting radii inside interval_bounds!
    lo = np.asarray(enclosure.lower)
    hi = np.asarray(enclosure.upper)
    radii_np = np.asarray((0.4, 0.3, 0.2), dtype=np.float64)
    hx, hy, hz = (box_he[0] + 0.02, box_he[1] + 0.02, box_he[2] + 0.02)
    box_corners = np.asarray(
        [
            (sx * hx, sy * hy, sz * hz)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ],
        dtype=np.float64,
    )
    sphere_dirs = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    sdf_surface_pts = 0.15 * sphere_dirs
    for s in np.linspace(0.0, 1.0, 41):
        q_s = path.configuration(float(s))
        w_pos, w_rot = geom.primitive_world_poses(articulation, q_s)
        w_pos_np = np.asarray(w_pos)
        w_rot_np = np.asarray(w_rot)
        # Tight center containment (uninflated):
        assert np.all(w_pos_np >= lo - 1.0e-12)
        assert np.all(w_pos_np <= hi + 1.0e-12)
        # Surface containment after applying physical_radius once:
        box_world = w_pos_np[0][None, :] + box_corners @ w_rot_np[0].T
        assert np.all(box_world >= (lo[0] - radii_np[0])[None, :] - 1.0e-12)
        assert np.all(box_world <= (hi[0] + radii_np[0])[None, :] + 1.0e-12)
        sdf_world = w_pos_np[2][None, :] + sdf_surface_pts @ w_rot_np[2].T
        assert np.all(sdf_world >= (lo[2] - radii_np[2])[None, :] - 1.0e-12)
        assert np.all(sdf_world <= (hi[2] + radii_np[2])[None, :] + 1.0e-12)


@pytest.mark.strict_jax
def test_geometric_pcm_drift_eviction_clustering_and_warm_start_transfer() -> None:
    policy = GeometricPCMReductionPolicy(
        drift_eviction_factor=1.0,
        normal_eviction_factor=1.0,
        normal_cluster_cos=0.95,
        match_distance_factor=1.5,
        max_clusters=4,
    )
    state0 = ContactManifoldState.empty(
        8, catalogue_id="pcm-test", ambient_dimension=3, witness_count=2, anchored=True
    )
    pose_l0 = jnp.asarray((0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    pose_r0 = jnp.asarray((0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    min_margin = jnp.asarray(0.05, dtype=jnp.float64)

    # 6 coplanar points on z=0 plane (4 corners + 2 interior) with normal (0, 0, +1).
    cand_r = jnp.asarray(
        (
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
            (0.0, 0.0, 0.0),
            (0.1, -0.1, 0.0),
        ),
        dtype=jnp.float64,
    )
    # Penetrating by 0.01 along normal=(0,0,1) -> left points at z = -0.01.
    cand_l = cand_r.at[:, 2].set(-0.01)
    cand_n = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64), (6, 3))
    cand_v = jnp.ones((6,), dtype=jnp.bool_)

    step_fn = eqx.filter_jit(
        lambda st, pl, pr, pn, pv, ql, qr, rev: update_geometric_pcm_manifold(
            st,
            pl,
            pr,
            pn,
            pv,
            ql,
            qr,
            min_margin,
            policy=policy,
            geometry_revision=rev,
        )
    )
    res0 = step_fn(state0, cand_l, cand_r, cand_n, cand_v, pose_l0, pose_r0, 1)
    assert bool(res0.successful)
    assert int(res0.active_count) == 4
    assert int(res0.cluster_count) == 1

    # Record distinct warm-start impulses & slips on the 4 active reduced points.
    active_keys = res0.state.route_keys
    recorded_imp = jnp.broadcast_to(
        jnp.asarray((12.5, 1.5, -0.5), dtype=jnp.float64), (8, 3)
    )
    recorded_slip = jnp.broadcast_to(jnp.asarray((0.2, -0.1), dtype=jnp.float64), (8, 2))
    recorded_branch = jnp.full((8,), int(ContactConeBranch.STICKING), dtype=jnp.int8)
    state_warm = record_contact_response(
        res0.state,
        active_keys,
        recorded_imp,
        recorded_branch,
        recorded_slip,
        step_size=1.0,
        valid=res0.state.occupied,
    )

    # 1) Rigid co-moving translation + 90 deg z-rotation: all 4 points retained,
    #    warm-start impulse & slip transferred accurately to matched candidates!
    shift = jnp.asarray((2.0, -1.0, 0.3), dtype=jnp.float64)
    q90 = jnp.asarray(
        (np.cos(0.25 * np.pi), 0.0, 0.0, np.sin(0.25 * np.pi)), dtype=jnp.float64
    )
    rot90 = jnp.asarray(
        ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=jnp.float64
    )
    pose_l1 = jnp.concatenate((shift + rot90 @ pose_l0[:3], q90))
    pose_r1 = jnp.concatenate((shift + rot90 @ pose_r0[:3], q90))
    cand_l1 = (cand_l @ rot90.T) + shift[None, :]
    cand_r1 = (cand_r @ rot90.T) + shift[None, :]

    res1 = step_fn(state_warm, cand_l1, cand_r1, cand_n, cand_v, pose_l1, pose_r1, 2)
    assert bool(res1.successful)
    assert int(res1.retained_count) == 4
    assert int(res1.evicted_normal_count) == 0
    assert int(res1.evicted_drift_count) == 0
    assert int(res1.matched_warm_start_count) == 4
    # Normal impulse magnitude 12.5 preserved on every active slot!
    active_mask = np.asarray(res1.state.occupied)
    np.testing.assert_allclose(
        np.asarray(res1.warm_start)[active_mask, 0], 12.5, atol=1.0e-10
    )
    # Tangential impulse norm sqrt(1.5^2 + (-0.5)^2) preserved under 90-deg rotation!
    tan_norms = np.linalg.norm(np.asarray(res1.warm_start)[active_mask, 1:], axis=-1)
    np.testing.assert_allclose(tan_norms, np.hypot(1.5, 0.5), atol=1.0e-10)

    # 2) Tangential drift eviction: slide left body tangentially by 0.1 > 1.0 * 0.05 (no new candidates).
    empty_p = jnp.zeros((0, 3), dtype=jnp.float64)
    empty_v = jnp.zeros((0,), dtype=jnp.bool_)
    pose_l_drift = pose_l0.at[0].set(0.1)
    res_drift = update_geometric_pcm_manifold(
        state_warm,
        empty_p,
        empty_p,
        empty_p,
        empty_v,
        pose_l_drift,
        pose_r0,
        min_margin,
        policy=policy,
        geometry_revision=2,
    )
    assert int(res_drift.evicted_drift_count) == 4
    assert int(res_drift.retained_count) == 0
    assert int(res_drift.active_count) == 0

    # 3) Normal separation eviction: lift left body by +0.1 > 0.05 + 0.01.
    pose_l_sep = pose_l0.at[2].set(0.6)
    res_sep = update_geometric_pcm_manifold(
        state_warm,
        empty_p,
        empty_p,
        empty_p,
        empty_v,
        pose_l_sep,
        pose_r0,
        min_margin,
        policy=policy,
        geometry_revision=2,
    )
    assert int(res_sep.evicted_normal_count) == 4
    assert int(res_sep.retained_count) == 0

    # 4) Two distinct normal clusters -> each reduced independently to 4 points (8 total).
    n_cluster_b = jnp.broadcast_to(
        jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64), (6, 3)
    )
    c_r_b = jnp.asarray(
        (
            (0.0, -0.4, -0.4),
            (0.0, 0.4, -0.4),
            (0.0, 0.4, 0.4),
            (0.0, -0.4, 0.4),
            (0.0, 0.0, 0.0),
            (0.0, 0.1, 0.1),
        ),
        dtype=jnp.float64,
    )
    c_l_b = c_r_b.at[:, 0].set(-0.01)
    res_2c = update_geometric_pcm_manifold(
        state0,
        jnp.concatenate((cand_l, c_l_b), axis=0),
        jnp.concatenate((cand_r, c_r_b), axis=0),
        jnp.concatenate((cand_n, n_cluster_b), axis=0),
        jnp.ones((12,), dtype=jnp.bool_),
        pose_l0,
        pose_r0,
        min_margin,
        policy=policy,
        geometry_revision=1,
    )
    assert bool(res_2c.successful)
    assert int(res_2c.cluster_count) == 2
    assert int(res_2c.active_count) == 8


@pytest.mark.strict_jax
def test_convex_dem_gjk_epa_manifold_4pt_box_on_box_stability() -> None:
    cube = _unit_cube_convex_shape(0.5)
    shapes_plan = ConvexShapeSetPlan(
        (cube,),
        jnp.asarray((0, 0), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        fixed_mask=jnp.asarray((True, False), dtype=jnp.bool_),
        contact_method="gjk-epa-manifold",
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        jnp.asarray((10.0, 1.0), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray((2.0e5,), dtype=jnp.float64),
        jnp.asarray((0.25,), dtype=jnp.float64),
        jnp.asarray(((1.0,),), dtype=jnp.float64),
        jnp.asarray(((0.4,),), dtype=jnp.float64),
    )
    compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "box-on-box-4pt",
            materials,
            gravity=jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
        ),
        particles,
        shapes_plan,
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                phx.discretization.LinearSpringDashpotNormalPlan(500.0),
                tangential=phx.discretization.CundallStrackTangentialPlan(100.0),
            ),
            maximum_overlap_fraction=0.5,
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    prepared_shapes = compiled.dynamics.shapes
    assert isinstance(prepared_shapes, PreparedConvexShapeSet)
    assert prepared_shapes.routes_per_pair == 4
    assert prepared_shapes.core_pack is not None
    assert prepared_shapes.template_cores[0].gauss_map is not None

    # Bottom cube fixed at z = -0.5; top cube resting flat at z = +0.495 (overlap 0.005).
    state = compiled.initialize_state(
        0.0,
        jnp.asarray(((0.0, 0.0, -0.5), (0.0, 0.0, 0.495)), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        orientation=jnp.asarray(((1.0, 0.0, 0.0, 0.0),) * 2, dtype=jnp.float64),
    )
    ev = compiled.dynamics.evaluate(
        jnp.asarray(0.0, dtype=jnp.float64),
        state,
        jnp.asarray(1.0e-3, dtype=jnp.float64),
        None,
    )
    assert bool(ev.successful)
    assert int(ev.geometry.active_count) == 4
    # Top cube (index 1) gets upward restoring force and ZERO tipping torque from 4 symmetric corners!
    top_force = np.asarray(ev.loads.total.force)[1]
    top_torque = np.asarray(ev.loads.total.torque)[1]
    assert top_force[2] > 0.0
    np.testing.assert_allclose(top_force[:2], 0.0, atol=1.0e-10)
    np.testing.assert_allclose(top_torque, 0.0, atol=1.0e-10)

    # Run 40 compiled steps under gravity: cube settles flat without tipping!
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    def rollout(
        init_state: phx.discretization.DEMRuntimeState,
    ) -> tuple[phx.discretization.DEMRuntimeState, jax.Array]:
        def step_body(
            step_i: int,
            carry: tuple[phx.discretization.DEMRuntimeState, jax.Array],
        ) -> tuple[phx.discretization.DEMRuntimeState, jax.Array]:
            st, all_ok = carry
            detail = compiled.dynamics.step_detailed(
                jnp.asarray(step_i, dtype=jnp.int32),
                jnp.asarray(step_i, dtype=jnp.float64) * dt,
                st,
                dt,
                None,
            )
            return detail.accepted_state, all_ok & detail.successful

        return jax.lax.fori_loop(
            0, 40, step_body, (init_state, jnp.asarray(True, dtype=jnp.bool_))
        )

    final_state, all_ok = eqx.filter_jit(rollout)(state)
    assert bool(all_ok)
    np.testing.assert_allclose(
        np.asarray(final_state.kinematics.angular_velocity)[1], 0.0, atol=1.0e-8
    )
    np.testing.assert_allclose(
        np.asarray(final_state.kinematics.orientation)[1],
        (1.0, 0.0, 0.0, 0.0),
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_level_set_template_backed_by_quantized_subgrid_sdf() -> None:
    sphere_geom = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="ls-subgrid-sphere").compile()
    sdf_plan = QuantizedSubgridSDFPlan(
        coarse_dims=(8, 8, 8),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.12,
        bounds_padding_relative=0.25,
    )
    subgrid_sdf = sample_quantized_subgrid_sdf_from_geometry(sphere_geom, sdf_plan)
    assert subgrid_sdf.active_block_count < subgrid_sdf.evidence.coarse_cells

    # Gauss-Legendre spherical surface nodes on R = 0.5.
    mu, w = np.polynomial.legendre.leggauss(12)
    angle = 2.0 * np.pi * np.arange(8, dtype=np.float64) / 8.0
    nodes = 0.5 * np.stack(
        (
            np.broadcast_to(mu[:, None], (12, 8)),
            np.sqrt(1.0 - mu[:, None] ** 2) * np.cos(angle)[None, :],
            np.sqrt(1.0 - mu[:, None] ** 2) * np.sin(angle)[None, :],
        ),
        axis=-1,
    ).reshape((-1, 3))
    weights = np.broadcast_to((0.25 * w * 2.0 * np.pi / 8.0)[:, None], (12, 8)).reshape(
        (-1,)
    )

    template = LevelSetShapeTemplatePlan(
        subgrid_sdf,
        np.arange(nodes.shape[0], dtype=np.int64),
        nodes,
        weights,
        0,
        exact_volume=4.0 * np.pi * 0.5**3 / 3.0,
        exact_center_of_mass=np.zeros((3,), dtype=np.float64),
        exact_inertia_per_mass=0.1 * np.eye(3, dtype=np.float64),
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray((17, 41), dtype=jnp.int64),
        jnp.ones((2,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    shapes_plan = LevelSetRigidShapeSetPlan(
        (template,),
        np.zeros((2,), dtype=np.int32),
        np.zeros((2,), dtype=np.int32),
        maximum_contact_routes=2 * nodes.shape[0],
        maximum_candidate_slots=2 * nodes.shape[0],
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray((2.0e5,), dtype=jnp.float64),
        jnp.asarray((0.25,), dtype=jnp.float64),
        jnp.asarray(((1.0,),), dtype=jnp.float64),
        jnp.asarray(((0.4,),), dtype=jnp.float64),
    )
    compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "subgrid-level-set-dem", materials, gravity=jnp.zeros((3,), dtype=jnp.float64)
        ),
        particles,
        shapes_plan,
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                LevelSetPenaltyNormalPlan(100.0),
                tangential=LevelSetTangentialContactPlan(20.0),
            ),
            maximum_overlap_fraction=0.8,
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    state = compiled.initialize_state(
        0.0,
        jnp.asarray(((0.0, 0.0, 0.0), (0.8, 0.0, 0.0)), dtype=jnp.float64),
        jnp.asarray(((0.0, 0.01, 0.0), (0.0, -0.01, 0.0)), dtype=jnp.float64),
        orientation=jnp.asarray(((1.0, 0.0, 0.0, 0.0),) * 2, dtype=jnp.float64),
    )

    # Verify in-bounds accuracy and fail-closed out-of-bounds gating on evaluate_level_set_point_query!
    prepared = compiled.dynamics.shapes
    assert isinstance(prepared, PreparedLevelSetRigidShapeSet)
    in_pts = jnp.asarray(((0.55, 0.0, 0.0), (0.0, -0.55, 0.0)), dtype=jnp.float64)
    q_in = eqx.filter_jit(evaluate_level_set_point_query)(
        prepared,
        state.kinematics,
        jnp.asarray((0, 0), dtype=jnp.int32),
        in_pts,
    )
    assert bool(jnp.all(q_in.valid))
    assert bool(jnp.all(q_in.stencil_complete))
    np.testing.assert_allclose(np.asarray(q_in.field_value), (0.05, 0.05), atol=5.0e-3)
    np.testing.assert_allclose(
        np.asarray(q_in.unit_normal),
        ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
        atol=6.0e-2,
    )

    far_pts = jnp.asarray(((2.5, 0.0, 0.0), (0.0, -3.0, 0.0)), dtype=jnp.float64)
    q_far = eqx.filter_jit(evaluate_level_set_point_query)(
        prepared,
        state.kinematics,
        jnp.asarray((0, 0), dtype=jnp.int32),
        far_pts,
    )
    assert not bool(jnp.any(q_far.valid))
    assert not bool(jnp.any(q_far.stencil_complete))
    upper_x = float(subgrid_sdf.upper_bound[0])
    lower_y = float(subgrid_sdf.lower_bound[1])
    expected_far = (
        math.hypot(upper_x - 0.5, 2.5 - upper_x),
        math.hypot(-lower_y - 0.5, -3.0 - lower_y),
    )
    np.testing.assert_allclose(np.asarray(q_far.field_value), expected_far, atol=5.0e-2)
    assert bool(jnp.all(q_far.field_value > 0.0))
    assert bool(jnp.all(q_far.field_value <= jnp.asarray((2.0, 2.5), dtype=jnp.float64)))
    np.testing.assert_allclose(np.asarray(q_far.unit_normal), 0.0, atol=1.0e-12)

    # Full compiled DEM step succeeds with symmetric equal-and-opposite repulsive forces!
    detail = eqx.filter_jit(compiled.dynamics.step_detailed)(
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float64),
        state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    assert bool(detail.successful)
    forces = np.asarray(state.loads.total.force)
    np.testing.assert_allclose(forces[0] + forces[1], 0.0, atol=1.0e-10)
    assert forces[1, 0] > 0.0


def _box_convex_shape(hx: float, hy: float, hz: float) -> ConvexShapePlan:
    vertices = np.asarray(
        (
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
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
    return ConvexShapePlan(vertices, triangles, 0)


def _tetrahedron_convex_shape(scale: float = 0.5) -> ConvexShapePlan:
    s = float(scale)
    vertices = np.asarray(
        ((s, s, s), (-s, -s, s), (-s, s, -s), (s, -s, -s)),
        dtype=np.float64,
    )
    triangles = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        dtype=np.int32,
    )
    return ConvexShapePlan(vertices, triangles, 0)


def _prismatic_articulation() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([10, 11], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 2.0]), ambient_dimension=3
    ).prepare()
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.broadcast_to(jnp.eye(3), (2, 3, 3)),
        fixed_mask=jnp.asarray([True, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2),
        jnp.zeros((2, 3)),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([20]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0]]),
        )
    ).prepare(bodies, reference)
    return phx.discretization.ReducedArticulationPlan(
        10, jnp.asarray([20]), jnp.asarray([10]), jnp.asarray([11])
    ).prepare(graph, reference)


@pytest.mark.strict_jax
@pytest.mark.parametrize("env_bits", [32, 34], ids=["env-bits-32", "env-bits-34"])
def test_multi_env_lbvh_env_bits_32_and_34_no_overflow_and_isolation(
    env_bits: int,
) -> None:
    """H8 regression: env_bits >= 32 must not overflow int32 when forming shared bucket."""
    shared_env_id = -1
    env_labels = np.asarray((0, 1, 100_000, 2_000_000_000), dtype=np.int32)
    num_envs = env_labels.size
    n_verts = 2 * num_envs + 1
    env_positions = np.tile(
        np.asarray(((0.0, 0.0, 0.25), (0.3, 0.0, 0.25)), dtype=np.float64),
        (num_envs, 1),
    )
    shared_obstacle = np.asarray(((0.15, 0.0, 0.25),), dtype=np.float64)
    positions = jnp.asarray(
        np.concatenate((env_positions, shared_obstacle), axis=0), dtype=jnp.float64
    )
    static_mask = np.zeros((n_verts,), dtype=np.bool_)
    static_mask[-1] = True
    surface = CollisionSurfacePlan(
        np.arange(n_verts, dtype=np.int64),
        ambient_dimension=3,
        codimensional_mask=np.ones((n_verts,), dtype=np.bool_),
        static_mask=static_mask,
        physical_radius=np.full((n_verts,), 0.2, dtype=np.float64),
        allow_isolated_vertices=True,
    )
    ground_plane = PlaneContactGeometry(
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
        0.0,
        feature_policy=CollisionFeaturePolicy(
            np.asarray((10_000,), dtype=np.int64),
            np.asarray((int(CollisionFeatureKind.ANALYTIC),), dtype=np.int32),
            participant_ids=1,
            body_ids=1,
            material_ids=0,
            patch_ids=0,
            static_mask=True,
            provenance_id="multi-env-bits-ground",
        ),
    )
    prepared_surface = PreparedCollisionSurface(
        surface,
        positions,
        selection_collision_operator(
            ArraySpace((n_verts, 3), dtype=jnp.float64),
            np.arange(n_verts, dtype=np.int32),
        ),
    )
    scene = ContactParticipantScene(
        (LinearContactParticipant(prepared_surface),), planes=(ground_plane,)
    )
    prim_env_ids = np.repeat(env_labels, 2)
    env_ids = np.concatenate((prim_env_ids, np.asarray((shared_env_id,), dtype=np.int32)))

    plan = LBVHContactSearchPlan(
        scene,
        activation_distance=0.5,
        maximum_traversal_visits=2048,
        vertex_vertex_capacity=4 * num_envs,
        vertex_plane_capacity=3 * num_envs,
        primitive_profile=ContactPrimitiveProfile.SPHERE_CAPSULE,
        morton_bits=10,
        env_ids=env_ids,
        shared_env_id=shared_env_id,
        env_bits=env_bits,
    )
    for result in (
        plan.evaluate(scene, positions),
        eqx.filter_jit(plan.evaluate)(scene, positions),
    ):
        assert bool(result.epoch.complete)
        assert int(result.epoch.status) == int(ContactSearchStatus.SUCCESS)
        vv = result.epoch.vertex_vertex
        valid_vv = np.asarray(vv.valid)
        assert int(np.sum(valid_vv)) == 3 * num_envs
        left_env = env_ids[np.asarray(vv.left_feature_indices)[valid_vv]]
        right_env = env_ids[np.asarray(vv.right_feature_indices)[valid_vv]]
        cross_env = (
            (left_env != right_env)
            & (left_env != shared_env_id)
            & (right_env != shared_env_id)
        )
        assert int(np.sum(cross_env)) == 0
        assert (
            int(np.sum((left_env == shared_env_id) | (right_env == shared_env_id)))
            == 2 * num_envs
        )
        assert int(np.sum(np.asarray(result.epoch.vertex_plane.valid))) == 2 * num_envs


@pytest.mark.strict_jax
def test_convex_dem_core_pack_dispatch_multi_template_parity() -> None:
    """H9 regression: multi-template gjk-epa-manifold dispatches via core_pack with exact parity."""
    t_cube = _box_convex_shape(0.5, 0.5, 0.5)
    t_slab = _box_convex_shape(0.6, 0.4, 0.25)
    t_tet = _tetrahedron_convex_shape(0.4)
    templates = (t_cube, t_slab, t_tet)

    # 3 bodies using templates 0, 1, 2 respectively.
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray((1, 2, 3), dtype=jnp.int64),
        jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    plan = ConvexShapeSetPlan(
        templates,
        jnp.asarray((0, 1, 2), dtype=jnp.int32),
        jnp.asarray((0, 0, 0), dtype=jnp.int32),
        contact_method="gjk-epa-manifold",
    )
    prepared = plan.prepare(particles)
    assert prepared.core_pack is not None
    assert prepared.core_pack.count == 3

    positions = jnp.asarray(
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.72), (0.0, 0.0, 1.33)),
        dtype=jnp.float64,
    )
    orientations = jnp.asarray(((1.0, 0.0, 0.0, 0.0),) * 3, dtype=jnp.float64)
    kin = prepared.bodies.kinematics(
        positions,
        jnp.zeros((3, 3), dtype=jnp.float64),
        orientations,
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    pairs = (
        phx.discretization.DenseParticleNeighborhoodPlan(3)
        .prepare(particles)
        .pair_relation
    )
    key_space = ParticlePairKeySpace(particles)
    scale = jnp.ones((3,), dtype=jnp.float64)
    batch = eqx.filter_jit(
        lambda k, s, p: prepared.pair_geometry(
            k, s, p, key_space, maximum_contact_routes=12, distance_tolerance=1.0e-3
        )
    )(kin, scale, pairs)
    assert bool(batch.successful)
    assert bool(batch.geometry.successful)

    # Compare every pair's 4 slots directly against convex_core_contact_manifold on template_cores.
    clip_policy = ContactManifoldClipPolicy(speculative_distance=1.0e-3)
    eye = jnp.eye(3, dtype=jnp.float64)
    left_np = np.asarray(pairs.left_indices)
    right_np = np.asarray(pairs.right_indices)
    for pair_idx in range(left_np.size):
        a_idx, b_idx = int(left_np[pair_idx]), int(right_np[pair_idx])
        ref = convex_core_contact_manifold(
            prepared.template_cores[a_idx],
            positions[a_idx],
            eye,
            prepared.template_cores[b_idx],
            positions[b_idx],
            eye,
            clip_policy=clip_policy,
        )
        sl = slice(4 * pair_idx, 4 * pair_idx + 4)
        np.testing.assert_array_equal(
            np.asarray(batch.geometry.valid[sl]), np.asarray(ref.active_mask)
        )
        active = np.asarray(ref.active_mask)
        if np.any(active):
            np.testing.assert_allclose(
                np.asarray(batch.geometry.gap[sl])[active],
                np.asarray(ref.signed_distances)[active],
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                np.asarray(batch.geometry.normal[sl])[active],
                np.broadcast_to(-np.asarray(ref.normal), (4, 3))[active],
                atol=1.0e-12,
            )
    assert int(batch.active_count) >= 5


@pytest.mark.strict_jax
def test_convex_dem_clip_overflow_propagates_to_failure_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H9 regression: manifold.clip_overflow must invalidate routes and mark batch unsuccessful."""
    cube = _unit_cube_convex_shape(0.5)
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        jnp.asarray((1.0, 1.0), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    prepared = ConvexShapeSetPlan(
        (cube,),
        jnp.asarray((0, 0), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        contact_method="gjk-epa-manifold",
    ).prepare(particles)

    orig_manifold = convex_contact_mod.convex_core_contact_manifold

    def overflowing_manifold(
        core_a: ConvexCoreParameters,
        pos_a: jax.Array,
        rot_a: jax.Array,
        core_b: ConvexCoreParameters,
        pos_b: jax.Array,
        rot_b: jax.Array,
        /,
        *,
        clip_policy: ContactManifoldClipPolicy = ContactManifoldClipPolicy(),
    ) -> ClippedContactManifold:
        res = orig_manifold(
            core_a, pos_a, rot_a, core_b, pos_b, rot_b, clip_policy=clip_policy
        )
        return eqx.tree_at(
            lambda m: m.clip_overflow, res, jnp.asarray(True, dtype=jnp.bool_)
        )

    monkeypatch.setattr(
        convex_contact_mod, "convex_core_contact_manifold", overflowing_manifold
    )
    kin = prepared.bodies.kinematics(
        jnp.asarray(((0.0, 0.0, -0.5), (0.0, 0.0, 0.49)), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray(((1.0, 0.0, 0.0, 0.0),) * 2, dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    pairs = (
        phx.discretization.DenseParticleNeighborhoodPlan(1)
        .prepare(particles)
        .pair_relation
    )
    batch = prepared.pair_geometry(
        kin,
        jnp.ones((2,), dtype=jnp.float64),
        pairs,
        ParticlePairKeySpace(particles),
        maximum_contact_routes=4,
    )
    assert not bool(batch.successful)
    assert not bool(batch.geometry.successful)
    assert not bool(jnp.any(batch.geometry.valid))
    assert np.all((np.asarray(batch.geometry.degeneracy_code) & 2) == 2)


@pytest.mark.strict_jax
def test_convex_dem_rounding_margin_consistency_and_sat_refusal() -> None:
    """H9 regression: rounding_margin > 0 is refused on sat-single and consistent on gjk-epa-manifold."""
    hx, hy, hz = 0.5, 0.4, 0.3
    margin = 0.05
    box_template = _box_convex_shape(hx, hy, hz)

    with pytest.raises(ValueError, match="rounding_margin > 0 requires"):
        ConvexShapeSetPlan(
            (box_template,),
            jnp.asarray((0,), dtype=jnp.int32),
            jnp.asarray((0,), dtype=jnp.int32),
            contact_method="sat-single",
            rounding_margin=margin,
        )

    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        jnp.asarray((2.5, 2.5), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    plan = ConvexShapeSetPlan(
        (box_template,),
        jnp.asarray((0, 0), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        contact_method="gjk-epa-manifold",
        rounding_margin=margin,
    )
    prepared = plan.prepare(particles)

    # Exact closed-form rounded-box mass properties parity (volume & inertia).
    ref_core = ConvexCoreParameters.box((hx, hy, hz), margin=margin)
    ref_mass = convex_core_mass_properties(ref_core)
    np.testing.assert_allclose(
        np.asarray(prepared.volumes), float(ref_mass.volume), rtol=1.0e-12, atol=1.0e-12
    )
    ref_inertia = 2.5 * np.asarray(ref_mass.inertia_unit_density) / float(ref_mass.volume)
    np.testing.assert_allclose(
        np.asarray(prepared.bodies.mass_properties.inertia_com)[0],
        ref_inertia,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    # Signed-field query matches ConvexCoreGeometry(ref_core) including scaling.
    kin = prepared.bodies.kinematics(
        jnp.asarray(
            ((0.0, 0.0, 0.0), (0.0, 0.0, 2.0 * hz + 1.5 * margin)), dtype=jnp.float64
        ),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray(((1.0, 0.0, 0.0, 0.0),) * 2, dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    query_pts = jnp.asarray(
        (
            (0.0, 0.0, 0.0),
            (hx + 0.5 * margin, 0.0, 0.0),
            (hx + margin, 0.0, 0.0),
            (hx + 0.2, hy + 0.1, hz + 0.15),
        ),
        dtype=jnp.float64,
    )
    sf = eqx.filter_jit(prepared.evaluate_signed_field_query)(
        kin,
        jnp.zeros((4,), dtype=jnp.int32),
        query_pts,
    )
    ref_geom = ConvexCoreGeometry(ref_core)
    ref_sd = ref_geom.boundary_field(DesignState(ParameterSchema(()), ()), query_pts)
    assert bool(sf.successful)
    np.testing.assert_allclose(np.asarray(sf.value), np.asarray(ref_sd), atol=1.0e-12)

    # Pair geometry sees penetration when core separation (1.5 * margin) < 2 * margin!
    pairs = (
        phx.discretization.DenseParticleNeighborhoodPlan(1)
        .prepare(particles)
        .pair_relation
    )
    batch = prepared.pair_geometry(
        kin,
        jnp.ones((2,), dtype=jnp.float64),
        pairs,
        ParticlePairKeySpace(particles),
        maximum_contact_routes=4,
    )
    assert bool(batch.successful)
    assert int(batch.active_count) == 4
    np.testing.assert_allclose(
        np.asarray(batch.geometry.gap)[np.asarray(batch.geometry.valid)],
        -0.5 * margin,
        atol=1.0e-10,
    )


@pytest.mark.strict_jax
def test_articulated_geometry_refuses_core_kind_mismatch_and_undersized_radii() -> None:
    """H10 regression: validate primitive_kind vs convex_core.kind and enclosing radii."""
    articulation = _hinge_articulation()
    box_core = ConvexCoreParameters.box((0.3, 0.2, 0.1), margin=0.02)
    cone_core = ConvexCoreParameters.cone(radius=0.15, half_height=0.25, margin=0.01)
    cyl_core = ConvexCoreParameters.cylinder(radius=0.12, half_height=0.2, margin=0.01)
    ell_core = ConvexCoreParameters.ellipsoid((0.25, 0.15, 0.1), margin=0.01)
    sdf_sphere = sample_quantized_subgrid_sdf_from_geometry(
        Sphere((0.0, 0.0, 0.0), 0.15, feature_id="h10-sdf").compile(),
        QuantizedSubgridSDFPlan(coarse_dims=(4, 4, 4), subgrid_size=2),
    )

    # Kind mismatch: BOX paired with cone core (sequence and pack).
    with pytest.raises(ValueError, match="requires convex core kind 'box', got 'cone'"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.BOX,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(1.0,),
            convex_cores=(cone_core,),
        )
    with pytest.raises(
        ValueError, match="requires convex core kind 'cylinder', got 'box'"
    ):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.CYLINDER,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(1.0,),
            convex_cores=ConvexCorePack.from_cores((box_core,)),
        )
    with pytest.raises(ValueError, match="SUBGRID_SDF primitives cannot bind"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.SUBGRID_SDF,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(0.2,),
            convex_cores=(box_core,),
            subgrid_sdfs=(sdf_sphere,),
        )

    # Undersized radii refused for BOX, CYLINDER, ELLIPSOID, and SUBGRID_SDF.
    with pytest.raises(ValueError, match="smaller than its convex core enclosing radius"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.BOX,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(0.1,),
            convex_cores=(box_core,),
        )
    with pytest.raises(ValueError, match="smaller than its convex core enclosing radius"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.CYLINDER,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(0.15,),
            convex_cores=(cyl_core,),
        )
    with pytest.raises(ValueError, match="smaller than its convex core enclosing radius"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.ELLIPSOID,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(0.2,),
            convex_cores=(ell_core,),
        )
    with pytest.raises(ValueError, match="smaller than its subgrid SDF enclosing radius"):
        ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=(1,),
            primitive_body_ids=(11,),
            primitive_kinds=(ArticulatedPrimitiveKind.SUBGRID_SDF,),
            local_first=((0.0, 0.0, 0.0),),
            local_second=((0.0, 0.0, 0.0),),
            radii=(0.05,),
            subgrid_sdfs=(sdf_sphere,),
        )


@pytest.mark.strict_jax
def test_articulated_convex_core_trajectory_ccd_no_double_counting() -> None:
    """H10 regression: trajectory-bound CCD certifies convex cores without double-counting radii."""
    articulation = _prismatic_articulation()
    he = (0.2, 0.2, 0.2)
    box_core = ConvexCoreParameters.box(he, margin=0.0)
    r_box = math.sqrt(3.0) * 0.2
    geom = ArticulatedCollisionGeometry(
        articulation,
        primitive_ids=(1, 2),
        primitive_body_ids=(10, 11),
        primitive_kinds=(ArticulatedPrimitiveKind.BOX, ArticulatedPrimitiveKind.BOX),
        local_first=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        local_second=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        radii=(r_box, r_box),
        convex_cores=(box_core, box_core),
    )
    participant = ArticulatedPrimitiveContactParticipant(articulation, geom)
    scene = ContactParticipantScene((participant,))

    # Case 1: Separated motion from x=0.90 to x=0.85 (min center dist 0.85 > 2*r_box ≈ 0.6928,
    # whereas double-counting would require > 4*r_box ≈ 1.3856 and falsely fail!).
    path_sep = ArticulatedLiftedPath(
        articulation,
        jnp.asarray((0.90,), dtype=jnp.float64),
        jnp.asarray((-0.05,), dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    traj_sep = ArticulatedContactTrajectory(geom, path_sep)
    search = LBVHContactSearchPlan(
        scene,
        activation_distance=1.5,
        maximum_traversal_visits=256,
        convex_convex_capacity=4,
        primitive_profile=ContactPrimitiveProfile.CONVEX_CORE,
    )
    start_sep = traj_sep.evaluate(0.0)
    end_sep = traj_sep.evaluate(1.0)
    epoch_sep = search.build(
        scene, start_sep, path_enclosure=traj_sep.enclosure(0.0, 1.0)
    )
    assert bool(epoch_sep.complete)

    ccd_sep = collision_free_step_limit(
        InclusionCCDPlan(time_tolerance=1.0e-6),
        scene,
        epoch_sep,
        start_sep,
        end_sep,
        trajectory_bounds=traj_sep,
    )
    assert int(ccd_sep.status) == int(CCDStatus.SUCCESS)
    np.testing.assert_allclose(float(ccd_sep.step_size), 1.0, atol=1.0e-12)

    adm_sep = certify_admissible_path(
        AdmissiblePathPlan(0.0, time_tolerance=1.0e-6),
        scene,
        epoch_sep,
        traj_sep,
    )
    assert int(adm_sep.status) == int(AdmissiblePathStatus.ADMISSIBLE)
    assert float(adm_sep.minimum_lower_gap) > 0.15

    # Case 2: Approaching motion from x=1.2 to x=0.2 -> exact non-double-counted TOI = (1.2 - 2*r_box) / 1.0.
    path_hit = ArticulatedLiftedPath(
        articulation,
        jnp.asarray((1.2,), dtype=jnp.float64),
        jnp.asarray((-1.0,), dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    traj_hit = ArticulatedContactTrajectory(geom, path_hit)
    start_hit = traj_hit.evaluate(0.0)
    end_hit = traj_hit.evaluate(1.0)
    epoch_hit = search.build(
        scene, start_hit, path_enclosure=traj_hit.enclosure(0.0, 1.0)
    )
    ccd_hit = collision_free_step_limit(
        InclusionCCDPlan(time_tolerance=1.0e-6),
        scene,
        epoch_hit,
        start_hit,
        end_hit,
        trajectory_bounds=traj_hit,
    )
    assert int(ccd_hit.status) == int(CCDStatus.SUCCESS)
    expected_toi = 1.2 - 2.0 * r_box
    np.testing.assert_allclose(
        float(ccd_hit.minimum_time_of_impact), expected_toi, atol=1.0e-3
    )


@pytest.mark.strict_jax
def test_geometric_pcm_no_duplicate_route_keys_when_candidate_count_shrinks() -> None:
    """H11 regression: Step 1 (m=10) -> Step 2 (m=4) -> Step 3 (m=1) produces zero duplicate route_keys."""
    policy = GeometricPCMReductionPolicy(
        drift_eviction_factor=1.0,
        normal_eviction_factor=1.0,
        normal_cluster_cos=0.95,
        match_distance_factor=0.5,
        max_clusters=4,
    )
    state0 = ContactManifoldState.empty(
        12,
        catalogue_id="pcm-key-test",
        ambient_dimension=3,
        witness_count=2,
        anchored=True,
    )
    pose_l = jnp.asarray((0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    pose_r = jnp.asarray((0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    min_margin = jnp.asarray(0.05, dtype=jnp.float64)

    # Step 1: m=10 candidates on z=0 plane -> 4 retained corners.
    angles10 = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
    cand_r1 = jnp.asarray(
        np.stack((0.5 * np.cos(angles10), 0.5 * np.sin(angles10), np.zeros(10)), axis=-1),
        dtype=jnp.float64,
    )
    cand_l1 = cand_r1.at[:, 2].set(-0.01)
    cand_n1 = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64), (10, 3))
    res1 = update_geometric_pcm_manifold(
        state0,
        cand_l1,
        cand_r1,
        cand_n1,
        jnp.ones((10,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        geometry_revision=1,
    )
    assert bool(res1.successful)
    keys1 = np.asarray(res1.state.route_keys)[np.asarray(res1.state.occupied)]
    assert keys1.size == 4 and np.unique(keys1).size == 4

    # Step 2: m=4 candidates in an orthogonal normal cluster (+x) -> retained + 4 new = 8 unique keys.
    cand_r2 = jnp.asarray(
        (
            (0.0, -0.4, -0.4),
            (0.0, 0.4, -0.4),
            (0.0, 0.4, 0.4),
            (0.0, -0.4, 0.4),
        ),
        dtype=jnp.float64,
    )
    cand_l2 = cand_r2.at[:, 0].set(-0.01)
    cand_n2 = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64), (4, 3))
    res2 = update_geometric_pcm_manifold(
        res1.state,
        cand_l2,
        cand_r2,
        cand_n2,
        jnp.ones((4,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        geometry_revision=2,
    )
    assert bool(res2.successful)
    keys2 = np.asarray(res2.state.route_keys)[np.asarray(res2.state.occupied)]
    assert keys2.size == 8 and np.unique(keys2).size == 8
    new_keys2 = set(keys2.tolist()) - set(keys1.tolist())
    assert min(new_keys2) > max(keys1.tolist())

    # Step 3: m=1 candidate in a third normal cluster (+y) -> 9 strictly unique keys.
    cand_r3 = jnp.asarray(((0.0, 0.0, 0.0),), dtype=jnp.float64)
    cand_l3 = jnp.asarray(((0.0, -0.01, 0.0),), dtype=jnp.float64)
    cand_n3 = jnp.asarray(((0.0, 1.0, 0.0),), dtype=jnp.float64)
    res3 = update_geometric_pcm_manifold(
        res2.state,
        cand_l3,
        cand_r3,
        cand_n3,
        jnp.ones((1,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        geometry_revision=3,
    )
    assert bool(res3.successful)
    keys3 = np.asarray(res3.state.route_keys)[np.asarray(res3.state.occupied)]
    assert keys3.size == 9 and np.unique(keys3).size == 9
    assert max(keys3.tolist()) > max(keys2.tolist())


@pytest.mark.strict_jax
def test_geometric_pcm_material_revision_permuted_with_slots_and_invalidates_warm_start() -> (
    None
):
    """H11 regression: per-slot material_revision permutes with sort_order and resets warm-start on change."""
    policy = GeometricPCMReductionPolicy(
        drift_eviction_factor=1.0,
        normal_eviction_factor=1.0,
        normal_cluster_cos=0.95,
        match_distance_factor=1.0,
        max_clusters=4,
    )
    state0 = ContactManifoldState.empty(
        8, catalogue_id="pcm-mat-rev", ambient_dimension=3, witness_count=2, anchored=True
    )
    pose_l = jnp.asarray((0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    pose_r = jnp.asarray((0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    min_margin = jnp.asarray(0.05, dtype=jnp.float64)

    # Step 1: unsorted route keys (50, 20) with distinct material_revisions (11, 22).
    r1 = jnp.asarray(((-0.4, 0.0, 0.0), (0.4, 0.0, 0.0)), dtype=jnp.float64)
    l1 = r1.at[:, 2].set(-0.01)
    n1 = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64), (2, 3))
    res1 = update_geometric_pcm_manifold(
        state0,
        l1,
        r1,
        n1,
        jnp.ones((2,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        candidate_route_keys=jnp.asarray((50, 20), dtype=jnp.int64),
        material_revision=jnp.asarray((11, 22), dtype=jnp.int64),
        geometry_revision=1,
    )
    occ1 = np.asarray(res1.state.occupied)
    np.testing.assert_array_equal(np.asarray(res1.state.route_keys)[occ1], (20, 50))
    np.testing.assert_array_equal(
        np.asarray(res1.state.material_revision)[occ1], (22, 11)
    )

    # Record warm-start impulse on both slots.
    warm1 = record_contact_response(
        res1.state,
        res1.state.route_keys,
        jnp.broadcast_to(jnp.asarray((9.0, 1.0, 0.0), dtype=jnp.float64), (8, 3)),
        jnp.full((8,), int(ContactConeBranch.STICKING), dtype=jnp.int8),
        jnp.zeros((8, 2), dtype=jnp.float64),
        step_size=1.0,
        valid=res1.state.occupied,
    )

    # Step 2: add 2 new non-matching points with keys (30, 10) and material_revisions (44, 33).
    # Canonical sorted order (10, 20, 30, 50) must carry material_revision (33, 22, 44, 11)!
    r2 = jnp.asarray(((0.0, -0.4, 0.0), (0.0, 0.4, 0.0)), dtype=jnp.float64)
    l2 = r2.at[:, 0].set(-0.01)
    n2 = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64), (2, 3))
    res2 = update_geometric_pcm_manifold(
        warm1,
        l2,
        r2,
        n2,
        jnp.ones((2,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        candidate_route_keys=jnp.asarray((30, 10), dtype=jnp.int64),
        material_revision=jnp.asarray((44, 33), dtype=jnp.int64),
        geometry_revision=2,
    )
    occ2 = np.asarray(res2.state.occupied)
    np.testing.assert_array_equal(
        np.asarray(res2.state.route_keys)[occ2], (10, 20, 30, 50)
    )
    np.testing.assert_array_equal(
        np.asarray(res2.state.material_revision)[occ2], (33, 22, 44, 11)
    )

    # Step 3: re-observe key 20 at (0.4, 0, 0) with changed material_revision=99 ->
    # warm-start must be zeroed on key 20 while key 50 keeps its retained impulse!
    res3 = update_geometric_pcm_manifold(
        res2.state,
        l1[1:2],
        r1[1:2],
        n1[1:2],
        jnp.ones((1,), dtype=jnp.bool_),
        pose_l,
        pose_r,
        min_margin,
        policy=policy,
        candidate_route_keys=jnp.asarray((999,), dtype=jnp.int64),
        material_revision=jnp.asarray((99,), dtype=jnp.int64),
        geometry_revision=3,
    )
    occ3 = np.asarray(res3.state.occupied)
    keys3 = np.asarray(res3.state.route_keys)[occ3]
    mats3 = np.asarray(res3.state.material_revision)[occ3]
    imps3 = np.asarray(res3.warm_start)[occ3]
    idx_20 = int(np.where(keys3 == 20)[0][0])
    idx_50 = int(np.where(keys3 == 50)[0][0])
    assert int(mats3[idx_20]) == 99
    assert int(mats3[idx_50]) == 11
    np.testing.assert_allclose(imps3[idx_20], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(imps3[idx_50, 0], 9.0, atol=1.0e-12)


@pytest.mark.strict_jax
def test_geometric_pcm_refuses_occupied_unanchored_prior_state_and_allows_empty() -> None:
    """H11 regression: empty unanchored state succeeds; occupied unanchored state fails closed."""
    policy = GeometricPCMReductionPolicy()
    pose_l = jnp.asarray((0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    pose_r = jnp.asarray((0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    min_margin = jnp.asarray(0.05, dtype=jnp.float64)
    cand_r = jnp.asarray(((0.0, 0.0, 0.0),), dtype=jnp.float64)
    cand_l = jnp.asarray(((0.0, 0.0, -0.01),), dtype=jnp.float64)
    cand_n = jnp.asarray(((0.0, 0.0, 1.0),), dtype=jnp.float64)
    cand_v = jnp.ones((1,), dtype=jnp.bool_)

    # 1) Empty unanchored initial state succeeds (both eager and JIT) and produces anchored output.
    empty_unanchored = ContactManifoldState.empty(
        4,
        catalogue_id="pcm-unanchored",
        ambient_dimension=3,
        witness_count=2,
        anchored=False,
    )
    res_empty = eqx.filter_jit(
        lambda st: update_geometric_pcm_manifold(
            st, cand_l, cand_r, cand_n, cand_v, pose_l, pose_r, min_margin, policy=policy
        )
    )(empty_unanchored)
    assert bool(res_empty.successful)
    assert int(res_empty.active_count) == 1
    assert res_empty.state.left_local_anchor is not None

    # 2) Occupied unanchored prior state (created by non-anchored update_contact_manifold) fails closed!
    obs = ContactManifoldObservation(
        jnp.asarray((10,), dtype=jnp.int64),
        jnp.asarray((True,), dtype=jnp.bool_),
        cand_n,
        jnp.asarray((((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),), dtype=jnp.float64),
        jnp.stack((cand_l, cand_r), axis=1),
        0,
        1,
        catalogue_id="pcm-unanchored",
    )
    occupied_unanchored = update_contact_manifold(
        empty_unanchored, obs, policy=ContactManifoldPolicy()
    ).commit()
    assert bool(jnp.any(occupied_unanchored.occupied))
    assert occupied_unanchored.left_local_anchor is None

    with pytest.raises(ValueError, match="requires SE\\(3\\)-anchored state history"):
        update_geometric_pcm_manifold(
            occupied_unanchored,
            cand_l,
            cand_r,
            cand_n,
            cand_v,
            pose_l,
            pose_r,
            min_margin,
            policy=policy,
            geometry_revision=2,
        )
    with pytest.raises(RuntimeError, match="requires SE\\(3\\)-anchored state history"):
        eqx.filter_jit(
            lambda st: update_geometric_pcm_manifold(
                st,
                cand_l,
                cand_r,
                cand_n,
                cand_v,
                pose_l,
                pose_r,
                min_margin,
                policy=policy,
                geometry_revision=2,
            )
        )(occupied_unanchored)
