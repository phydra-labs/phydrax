#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the opt-in velocity-level articulated contact step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.contact._articulated_step import (
    ArticulatedActuationMode,
    ArticulatedContactSource,
)
from phydrax.applications.contact._cone_pgs import MatrixFreePGSContactSolverPlan
from phydrax.applications.contact._friction_patch import ContactFrictionPatchPolicy
from phydrax.applications.contact._manifold import (
    ContactFrameTransport,
    ContactManifoldPolicy,
)
from phydrax.applications.contact._velocity_step import (
    PreparedVelocityArticulatedStep,
    VelocityLevelArticulatedStepPolicy,
    VelocityLevelArticulatedStepStatus,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._rigid_body import (
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joint_coordinates import (
    LiftedJointCoordinateState,
    PreparedLiftedJointCoordinates,
)
from phydrax.discretization.particle._rigid_joint_laws import (
    ImplicitJointDrivePlan,
    JointArmaturePlan,
)
from phydrax.discretization.particle._rigid_joints import RigidJointGraphPlan
from phydrax.discretization.particle._rigid_unilateral import (
    JointVelocityLimitPlan,
)
from tests._support.native_articulated import (
    pendulum_model,
    slider_model,
    standard_gravity,
    zero_gravity,
)


def _floating_sphere_step(
    policy: VelocityLevelArticulatedStepPolicy,
    *,
    radius: float = 0.1,
    mass: float = 2.0,
    static_friction: float = 0.5,
    dynamic_friction: float = 0.5,
    multi_sphere_foot: bool = False,
    activation_distance: float = 0.05,
) -> PreparedVelocityArticulatedStep:
    """Build a 3D floating-base sphere (or 4-corner coplanar foot) over z=0 plane."""

    inertia_val = 0.4 * mass * radius * radius
    particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([mass], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray(
            [
                [
                    [inertia_val, 0.0, 0.0],
                    [0.0, inertia_val, 0.0],
                    [0.0, 0.0, inertia_val],
                ]
            ],
            dtype=jnp.float64,
        ),
        fixed_mask=jnp.asarray([False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.zeros((1, 3), dtype=jnp.float64),
        orientation=jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        angular_velocity=jnp.zeros((1, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan().prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        0,
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)
    coordinates = PreparedLiftedJointCoordinates(articulation)
    if multi_sphere_foot:
        local_offsets = np.asarray(
            [
                [-0.2, -0.05, 0.0],
                [0.2, -0.05, 0.0],
                [-0.2, 0.05, 0.0],
                [0.2, 0.05, 0.0],
            ],
            dtype=np.float64,
        )
        n_prim = 4
        prim_ids = np.arange(n_prim, dtype=np.int64)
        prim_body = np.zeros((n_prim,), dtype=np.int64)
        prim_kind = (ArticulatedPrimitiveKind.SPHERE,) * n_prim
        prim_radius = np.full((n_prim,), radius, dtype=np.float64)
        prim_mat = np.full((n_prim,), 1, dtype=np.int64)
        route_caps = (0, 0, 0, 0, 4, 0)
    else:
        local_offsets = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
        prim_ids = np.asarray([0], dtype=np.int64)
        prim_body = np.asarray([0], dtype=np.int64)
        prim_kind = (ArticulatedPrimitiveKind.SPHERE,)
        prim_radius = np.asarray([radius], dtype=np.float64)
        prim_mat = np.asarray([1], dtype=np.int64)
        route_caps = (0, 0, 0, 0, 2, 0)
    geometry = ArticulatedCollisionGeometry(
        articulation,
        primitive_ids=prim_ids,
        primitive_body_ids=prim_body,
        primitive_kinds=prim_kind,
        local_first=local_offsets,
        local_second=local_offsets,
        radii=prim_radius,
        plane_ids=np.asarray([10], dtype=np.int64),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        primitive_material_ids=prim_mat,
        plane_material_ids=np.asarray([2], dtype=np.int64),
    )
    return PreparedVelocityArticulatedStep(
        articulation,
        coordinates,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geometry,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([static_friction], dtype=np.float64),
        dynamic_friction=np.asarray([dynamic_friction], dtype=np.float64),
        route_capacities=route_caps,
        activation_distance=activation_distance,
    )


def _slider_velocity_step(
    policy: VelocityLevelArticulatedStepPolicy,
    *,
    mass: float = 2.0,
    armature_val: float = 0.0,
    drive_stiffness: float | None = None,
    velocity_limit: float | None = None,
) -> PreparedVelocityArticulatedStep:
    model = slider_model(mass=mass, stop_bounds=(-0.2, 0.5))
    prepared = model.prepare()
    art = prepared.articulation
    coords = PreparedLiftedJointCoordinates(art)
    joint_ids = np.asarray(art.joint_ids, dtype=np.int64)
    armature = (
        JointArmaturePlan(np.asarray([armature_val], dtype=np.float64)).prepare(art)
        if armature_val > 0.0
        else None
    )
    drives = (
        ImplicitJointDrivePlan(
            joint_ids,
            stiffness=np.asarray([drive_stiffness], dtype=np.float64),
            damping=np.asarray([0.5], dtype=np.float64),
            mode="implicit-diagonal",
        ).prepare(art)
        if drive_stiffness is not None
        else None
    )
    vel_limits = (
        JointVelocityLimitPlan(
            joint_ids,
            lower_velocity=np.asarray([-velocity_limit], dtype=np.float64),
            upper_velocity=np.asarray([velocity_limit], dtype=np.float64),
        ).prepare(art)
        if velocity_limit is not None
        else None
    )
    assert model.collision is not None
    return PreparedVelocityArticulatedStep(
        art,
        coords,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=prepared.collision,
        material_pairs=model.collision.materials.material_pairs,
        static_friction=model.collision.materials.static_friction,
        dynamic_friction=model.collision.materials.dynamic_friction,
        stops=prepared.stops,
        armature=armature,
        drives=drives,
        velocity_limits=vel_limits,
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )


def _free_source(
    step: PreparedVelocityArticulatedStep,
    pos: tuple[float, float, float],
    vel: tuple[float, float, float, float, float, float],
) -> ArticulatedContactSource:
    q = jnp.asarray([pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0], dtype=step.dtype)
    w = jnp.zeros((step.articulation.nq,), dtype=jnp.int32)
    v = jnp.asarray(vel, dtype=step.dtype)
    return step.initial_source(q, w, v)


@pytest.mark.strict_jax
def test_split_impulse_penetration_recovery_zero_bounce() -> None:
    radius = 0.1
    penetration = 0.02
    dt = 0.01
    split_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=12,
        velocity_iterations=16,
        baumgarte_beta=1.0,
        restitution=0.0,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    step = _floating_sphere_step(split_policy, radius=radius)
    source = _free_source(
        step, (0.0, 0.0, radius - penetration), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )
    res = step.step(source, jnp.zeros((0,)), zero_gravity(), dt)

    assert bool(res.successful)
    assert float(res.accepted.configuration[2]) == pytest.approx(radius, abs=1.0e-9)
    assert float(res.evidence.maximum_penetration) <= 1.0e-9
    assert float(res.evidence.split_position_correction_norm) == pytest.approx(
        penetration, rel=1.0e-6
    )
    # Split impulse MUST NOT inject artificial bounce velocity into v_1.
    assert abs(float(res.accepted.velocity[2])) <= 1.0e-12

    # Contrast with position_iterations=0 (pure Baumgarte): injects artificial bounce!
    baumgarte_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=0,
        velocity_iterations=16,
        baumgarte_beta=0.5,
        restitution=0.0,
    )
    step_bg = _floating_sphere_step(baumgarte_policy, radius=radius)
    res_bg = step_bg.step(source, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(res_bg.successful)
    assert float(res_bg.accepted.velocity[2]) > 0.5


@pytest.mark.strict_jax
def test_restitution_velocity_threshold_gates_chatter_vs_bounce() -> None:
    radius = 0.1
    dt = 0.01
    policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=8,
        velocity_iterations=24,
        restitution=0.8,
        restitution_velocity_threshold=0.5,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    step = _floating_sphere_step(policy, radius=radius)

    # Low-speed contact below threshold: inelastic, zero micro-bounce chatter.
    low_src = _free_source(step, (0.0, 0.0, radius), (0.0, 0.0, -0.1, 0.0, 0.0, 0.0))
    low_res = step.step(low_src, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(low_res.successful)
    assert abs(float(low_res.accepted.velocity[2])) <= 1.0e-9

    # High-speed impact above threshold: exact restitution bounce v_post = e * |v_in|.
    high_src = _free_source(step, (0.0, 0.0, radius), (0.0, 0.0, -2.0, 0.0, 0.0, 0.0))
    high_res = step.step(high_src, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(high_res.successful)
    assert float(high_res.accepted.velocity[2]) == pytest.approx(1.6, rel=1.0e-6)


@pytest.mark.strict_jax
def test_speculative_margin_catches_approaching_projectile_without_tunneling() -> None:
    radius = 0.1
    initial_gap = 0.015
    dt = 0.01
    policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=0,
        velocity_iterations=16,
        speculative_margin=0.02,
        restitution=0.0,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    step = _floating_sphere_step(policy, radius=radius, activation_distance=0.06)
    # Free motion over dt=0.01 at v_z=-5.0 would travel -0.05 and tunnel -0.035!
    src = _free_source(
        step, (0.0, 0.0, radius + initial_gap), (0.0, 0.0, -5.0, 0.0, 0.0, 0.0)
    )
    res = step.step(src, jnp.zeros((0,)), zero_gravity(), dt)

    assert bool(res.successful)
    assert int(res.evidence.active_contact_count) >= 1
    assert float(res.evidence.maximum_penetration) <= 1.0e-9
    assert float(res.accepted.configuration[2]) == pytest.approx(radius, abs=1.0e-9)
    assert float(res.accepted.velocity[2]) == pytest.approx(-initial_gap / dt, rel=1.0e-6)


@pytest.mark.strict_jax
def test_mosaic_whitened_pgs_matches_coupled_path_vmap_and_grad() -> None:
    radius = 0.1
    dt = 0.01
    mosaic_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=8,
        velocity_iterations=24,
        baumgarte_beta=0.5,
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    coupled_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=8,
        velocity_iterations=24,
        baumgarte_beta=0.5,
        use_sparse_mass=False,
        use_mosaic_pgs=False,
    )
    step_mosaic = _floating_sphere_step(
        mosaic_policy, radius=radius, static_friction=0.4, dynamic_friction=0.4
    )
    step_coupled = _floating_sphere_step(
        coupled_policy, radius=radius, static_friction=0.4, dynamic_friction=0.4
    )
    src = _free_source(step_mosaic, (0.0, 0.0, radius), (1.2, -0.5, -1.5, 0.2, 0.3, -0.1))
    res_m = step_mosaic.step(src, jnp.zeros((0,)), standard_gravity(), dt)
    res_c = step_coupled.step(src, jnp.zeros((0,)), standard_gravity(), dt)

    assert bool(res_m.successful) and bool(res_c.successful)
    np.testing.assert_allclose(
        np.asarray(res_m.accepted.velocity),
        np.asarray(res_c.accepted.velocity),
        rtol=1.0e-9,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        np.asarray(res_m.accepted.configuration),
        np.asarray(res_c.accepted.configuration),
        rtol=1.0e-9,
        atol=1.0e-9,
    )
    assert float(res_m.evidence.momentum_residual_energy) <= 1.0e-12

    # Batched vmap over 8 worlds with distinct velocities.
    vx_batch = jnp.linspace(0.5, 2.0, 8, dtype=jnp.float64)

    def run_world(vx: jax.Array) -> jax.Array:
        s = _free_source(step_mosaic, (0.0, 0.0, radius), (0.0, 0.0, -1.5, 0.0, 0.0, 0.0))
        s = ArticulatedContactSource(
            s.configuration,
            s.winding,
            s.velocity.at[0].set(vx),
            s.contact_history,
            s.stop_impulse,
            s.stop_branch,
        )
        out = step_mosaic.step(s, jnp.zeros((0,)), standard_gravity(), dt)
        return out.accepted.velocity

    batched_v = jax.jit(jax.vmap(run_world))(vx_batch)
    single_v = run_world(vx_batch[3])
    np.testing.assert_allclose(
        np.asarray(batched_v[3]), np.asarray(single_v), atol=1.0e-12
    )

    # Reverse-mode jax.grad through PreparedVelocityArticulatedStep matches FD!
    def loss_fn(vx: jax.Array) -> jax.Array:
        v_out = run_world(vx)
        return 0.5 * jnp.sum(v_out * v_out)

    vx0 = jnp.asarray(1.25, dtype=jnp.float64)
    grad_ad = float(jax.grad(loss_fn)(vx0))
    eps = 1.0e-6
    grad_fd = float((loss_fn(vx0 + eps) - loss_fn(vx0 - eps)) / (2.0 * eps))
    assert np.isfinite(grad_ad)
    assert grad_ad == pytest.approx(grad_fd, rel=1.0e-5, abs=1.0e-6)


@pytest.mark.strict_jax
def test_velocity_step_friction_patches_joint_laws_and_atomic_rollback() -> None:
    radius = 0.05
    dt = 0.01
    patch_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=6,
        velocity_iterations=16,
        friction_patches=ContactFrictionPatchPolicy(max_patches=8),
        manifold=ContactManifoldPolicy(
            frame_transport=ContactFrameTransport.SE3_ANCHORED
        ),
        use_sparse_mass=True,
    )
    step = _floating_sphere_step(
        patch_policy,
        radius=radius,
        multi_sphere_foot=True,
        static_friction=0.6,
        dynamic_friction=0.6,
    )
    src = _free_source(step, (0.0, 0.0, radius), (0.8, 0.0, -0.5, 0.0, 0.0, 0.5))
    res = step.step(src, jnp.zeros((0,)), standard_gravity(), dt)

    assert bool(res.successful)
    assert int(res.evidence.active_contact_count) == 4
    assert int(res.evidence.patch_count) == 1
    assert res.evidence.peak_watermarks is not None
    # Friction patch slows both linear slip and yaw spin!
    assert float(res.accepted.velocity[0]) < 0.8
    assert float(res.accepted.velocity[5]) < 0.5

    # Joint laws (armature + implicit diagonal drive + velocity limit) on slider.
    slider_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=16,
        use_sparse_mass=True,
    )
    slider_step = _slider_velocity_step(
        slider_policy,
        armature_val=1.5,
        drive_stiffness=50.0,
        velocity_limit=0.5,
    )
    q_s = jnp.asarray([0.3], dtype=jnp.float64)
    w_s = jnp.zeros((1,), dtype=jnp.int32)
    v_s = jnp.asarray([0.0], dtype=jnp.float64)
    s_src = slider_step.initial_source(q_s, w_s, v_s)
    s_res = slider_step.step(
        s_src,
        jnp.zeros((0,)),
        zero_gravity(),
        dt,
        drive_target_position=jnp.asarray([0.5], dtype=jnp.float64),
        drive_target_velocity=jnp.asarray([0.0], dtype=jnp.float64),
    )
    assert bool(s_res.successful)
    assert float(s_res.accepted.velocity[0]) <= 0.5 + 1.0e-7

    # Atomic rollback on nonfinite input.
    bad_src = _free_source(step, (0.0, 0.0, float("nan")), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    bad_res = step.step(bad_src, jnp.zeros((0,)), standard_gravity(), dt)
    assert not bool(bad_res.successful)
    assert int(bad_res.status) == int(VelocityLevelArticulatedStepStatus.INVALID_INPUT)
    assert np.isnan(float(bad_res.accepted.configuration[2]))


@pytest.mark.strict_jax
def test_velocity_step_manifold_revisions_capacity_se3_anchor_and_warmstart() -> None:
    radius = 0.1
    dt = 0.01
    policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=6,
        velocity_iterations=16,
        manifold=ContactManifoldPolicy(
            frame_transport=ContactFrameTransport.SE3_ANCHORED
        ),
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    base = _floating_sphere_step(policy, radius=radius)
    # Distinct history_capacity != contact_capacity (2 vs 5).
    assert base.geometry is not None
    step = PreparedVelocityArticulatedStep(
        base.articulation,
        base.coordinates,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=base.geometry,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([0.5], dtype=np.float64),
        dynamic_friction=np.asarray([0.5], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
        history_capacity=5,
    )
    src = _free_source(step, (0.0, 0.0, radius), (1.0, 0.0, -0.2, 0.0, 0.0, 0.0))
    res1 = step.step(
        src,
        jnp.zeros((0,)),
        standard_gravity(),
        dt,
        geometry_revision=3,
        material_revision=7,
    )
    assert bool(res1.successful)
    hist1 = res1.accepted.contact_history
    assert hist1 is not None
    assert int(hist1.geometry_revision) == 3
    active_slots = np.flatnonzero(np.asarray(hist1.active))
    assert active_slots.size == 1
    slot = int(active_slots[0])
    assert int(hist1.material_revision[slot]) == 7
    # SE(3) local anchor must be evaluated at q1 (surface radius == radius and
    # world offset R1 @ anchor_local == [0, 0, -radius]), NOT shifted by -vx*dt from q0!
    assert hist1.left_local_anchor is not None
    anchor_local = np.asarray(hist1.left_local_anchor[slot])
    q1_lifted = step.coordinates.lift(
        res1.accepted.configuration, LiftedJointCoordinateState(res1.accepted.winding)
    )
    rot1 = np.asarray(
        step.articulation.forward_kinematics(q1_lifted).body_transforms[0, :3, :3]
    )
    assert float(np.linalg.norm(anchor_local)) == pytest.approx(radius, abs=1.0e-12)
    np.testing.assert_allclose(
        rot1 @ anchor_local, np.asarray([0.0, 0.0, -radius]), atol=1.0e-6
    )

    # Stale geometry_revision < history.geometry_revision fails closed.
    stale = step.step(
        res1.accepted,
        jnp.zeros((0,)),
        standard_gravity(),
        dt,
        geometry_revision=2,
        material_revision=7,
    )
    assert not bool(stale.successful)
    assert int(stale.status) == int(VelocityLevelArticulatedStepStatus.HISTORY_FAILED)

    # Warm-start from contact_history accelerates 1-iteration PGS on persistent contact.
    one_iter_policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=0,
        velocity_iterations=1,
        cone_solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=1,
            relaxation=0.5,
            local_solver="split-2d-disk",
            sweep_order="gauss-seidel",
        ),
        use_sparse_mass=True,
        use_mosaic_pgs=True,
    )
    step_1it = _floating_sphere_step(one_iter_policy, radius=radius)
    rest_src = _free_source(step_1it, (0.0, 0.0, radius), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    cold = step_1it.step(rest_src, jnp.zeros((0,)), standard_gravity(), dt)
    warm = step_1it.step(cold.accepted, jnp.zeros((0,)), standard_gravity(), dt)
    assert bool(cold.successful) and bool(warm.successful)
    # With relaxation=0.5 and 1 iteration, warm-started step produces larger normal impulse
    # and smaller downward velocity drift than cold start!
    assert float(warm.contact_impulses[0, 0]) > float(cold.contact_impulses[0, 0])
    assert abs(float(warm.accepted.velocity[2])) < abs(float(cold.accepted.velocity[2]))


@pytest.mark.strict_jax
def test_velocity_step_winding_refusal_mosaic_gates_patches_and_energy_defect() -> None:
    radius = 0.05
    dt = 0.01
    # [C7] Distinct static/dynamic friction, coupled-3d, and colored sweep bypass Mosaic cleanly.
    for s_fric, d_fric in ((0.8, 0.4), (0.5, 0.5)):
        for solver in (
            MatrixFreePGSContactSolverPlan(
                maximum_iterations=24,
                local_solver="coupled-3d",
                sweep_order="symmetric-gauss-seidel",
            ),
            MatrixFreePGSContactSolverPlan(
                maximum_iterations=24,
                local_solver="split-2d-disk",
                sweep_order="colored",
            ),
        ):
            pol = VelocityLevelArticulatedStepPolicy(
                position_iterations=4,
                velocity_iterations=24,
                cone_solver=solver,
                use_sparse_mass=True,
                use_mosaic_pgs=True,
            )
            st = _floating_sphere_step(
                pol,
                radius=radius,
                static_friction=s_fric,
                dynamic_friction=d_fric,
            )
            s0 = _free_source(st, (0.0, 0.0, radius), (0.5, 0.0, -0.5, 0.0, 0.0, 0.0))
            out = st.step(s0, jnp.zeros((0,)), standard_gravity(), dt)
            assert bool(out.successful)
            assert float(out.evidence.positive_contact_work) <= 1.0e-12

    # [M4] Friction patches distribute tangential impulses back onto contact_impulses[:, 1:].
    patch_pol = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=16,
        friction_patches=ContactFrictionPatchPolicy(max_patches=8),
        use_sparse_mass=True,
    )
    patch_step = _floating_sphere_step(
        patch_pol,
        radius=radius,
        multi_sphere_foot=True,
        static_friction=0.6,
        dynamic_friction=0.6,
    )
    p_src = _free_source(patch_step, (0.0, 0.0, radius), (0.8, 0.0, -0.5, 0.0, 0.0, 0.0))
    p_res = patch_step.step(p_src, jnp.zeros((0,)), standard_gravity(), dt)
    assert bool(p_res.successful)
    assert int(p_res.evidence.patch_count) == 1
    tangential_norm = float(jnp.linalg.norm(p_res.contact_impulses[:, 1:]))
    assert tangential_norm > 1.0e-3
    assert p_res.accepted.contact_history is not None
    assert float(jnp.linalg.norm(p_res.accepted.contact_history.impulse[:, 1:])) > 1.0e-3
    assert float(p_res.evidence.energy_defect) <= 1.0e-9

    # [H3 & H4] Resting split-impulse body has zero bogus positive energy_defect;
    # high-speed restitution bounce reports positive_contact_work > 0.
    rest_pol = VelocityLevelArticulatedStepPolicy(
        position_iterations=8, velocity_iterations=16, baumgarte_beta=1.0, restitution=0.0
    )
    rest_step = _floating_sphere_step(rest_pol, radius=0.1)
    pen_src = _free_source(rest_step, (0.0, 0.0, 0.08), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    pen_res = rest_step.step(pen_src, jnp.zeros((0,)), standard_gravity(), dt)
    assert bool(pen_res.successful)
    assert float(pen_res.evidence.energy_defect) <= 1.0e-6

    bounce_pol = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=16,
        restitution=0.8,
        restitution_velocity_threshold=0.2,
    )
    bounce_step = _floating_sphere_step(bounce_pol, radius=0.1)
    b_src = _free_source(bounce_step, (0.0, 0.0, 0.1), (0.0, 0.0, -2.0, 0.0, 0.0, 0.0))
    b_res = bounce_step.step(b_src, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(b_res.successful)
    assert float(b_res.evidence.positive_contact_work) > 0.1

    # [M2, H4, C6, M3] Box-constrained drive: honest energy_defect, NaN target -> INVALID_INPUT,
    # non-hinge nonzero winding refused on step() and admissibility().
    model = slider_model(mass=2.0, stop_bounds=(-0.2, 0.5))
    prep = model.prepare()
    art = prep.articulation
    coords = PreparedLiftedJointCoordinates(art, maximum_turns=1)
    j_ids = np.asarray(art.joint_ids, dtype=np.int64)
    box_drives = ImplicitJointDrivePlan(
        j_ids,
        stiffness=np.asarray([40.0], dtype=np.float64),
        damping=np.asarray([2.0], dtype=np.float64),
        effort_lower=np.asarray([-100.0], dtype=np.float64),
        effort_upper=np.asarray([100.0], dtype=np.float64),
        mode="box-constrained",
    ).prepare(art)
    armature = JointArmaturePlan(np.asarray([1.0], dtype=np.float64)).prepare(art)
    assert model.collision is not None
    box_step = PreparedVelocityArticulatedStep(
        art,
        coords,
        VelocityLevelArticulatedStepPolicy(position_iterations=4, velocity_iterations=24),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=prep.collision,
        material_pairs=model.collision.materials.material_pairs,
        static_friction=model.collision.materials.static_friction,
        dynamic_friction=model.collision.materials.dynamic_friction,
        stops=prep.stops,
        armature=armature,
        drives=box_drives,
        route_capacities=(0, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )
    s_src = box_step.initial_source(
        jnp.asarray([0.2], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0.0], dtype=jnp.float64),
    )
    box_ok = box_step.step(
        s_src,
        jnp.zeros((0,)),
        zero_gravity(),
        dt,
        drive_target_position=jnp.asarray([0.4], dtype=jnp.float64),
        drive_target_velocity=jnp.asarray([0.0], dtype=jnp.float64),
    )
    assert bool(box_ok.successful)
    assert float(box_ok.accepted.velocity[0]) > 0.0
    assert float(box_ok.evidence.energy_defect) <= 1.0e-8

    # NaN box-drive target fails upfront with INVALID_INPUT and rolls back.
    box_nan = box_step.step(
        s_src,
        jnp.zeros((0,)),
        zero_gravity(),
        dt,
        drive_target_position=jnp.asarray([jnp.nan], dtype=jnp.float64),
    )
    assert not bool(box_nan.successful)
    assert int(box_nan.status) == int(VelocityLevelArticulatedStepStatus.INVALID_INPUT)

    # Nonzero winding on prismatic DOF fails closed in step() and admissibility().
    bad_w_src = box_step.initial_source(
        jnp.asarray([0.2], dtype=jnp.float64),
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray([0.0], dtype=jnp.float64),
    )
    bad_w_res = box_step.step(bad_w_src, jnp.zeros((0,)), zero_gravity(), dt)
    assert not bool(bad_w_res.successful)
    assert int(bad_w_res.status) == int(VelocityLevelArticulatedStepStatus.INVALID_INPUT)
    bad_adm = box_step.admissibility(bad_w_src)
    assert not bool(bad_adm.successful)
    assert not bool(bad_adm.winding_valid)

    # [C6] Output winding overflow (~split_valid) fails closed and rolls back.
    pend = pendulum_model(obstacle_angle=None)
    p_prep = pend.prepare(maximum_turns=1)
    p_step = PreparedVelocityArticulatedStep(
        p_prep.articulation,
        p_prep.coordinates,
        VelocityLevelArticulatedStepPolicy(position_iterations=0, velocity_iterations=4),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
    )
    p_src = p_step.initial_source(
        jnp.asarray([3.0], dtype=jnp.float64),
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray([100.0], dtype=jnp.float64),
    )
    ov_res = p_step.step(p_src, jnp.zeros((0,)), zero_gravity(), 0.1)
    assert not bool(ov_res.successful)
    assert int(ov_res.status) == int(VelocityLevelArticulatedStepStatus.NONFINITE_OUTPUT)
    assert int(ov_res.accepted.winding[0]) == 1


@pytest.mark.strict_jax
@pytest.mark.parametrize("use_sparse_mass", [True, False], ids=["whitened", "probed"])
def test_velocity_step_patch_anchor_sor_relaxation_preserves_friction_cone(
    use_sparse_mass: bool,
) -> None:
    radius = 0.05
    mu = 0.4
    dt = 0.01
    policy = VelocityLevelArticulatedStepPolicy(
        position_iterations=4,
        velocity_iterations=10,
        cone_solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=10,
            relaxation=1.6,
            local_solver="split-2d-disk",
            sweep_order="gauss-seidel",
        ),
        friction_patches=ContactFrictionPatchPolicy(max_patches=8),
        use_sparse_mass=use_sparse_mass,
    )
    step = _floating_sphere_step(
        policy,
        radius=radius,
        multi_sphere_foot=True,
        static_friction=mu,
        dynamic_friction=mu,
    )
    src = _free_source(step, (0.0, 0.0, radius), (3.0, -1.5, -0.5, 0.0, 0.0, 2.0))
    res = step.step(src, jnp.zeros((0,)), standard_gravity(), dt)
    assert bool(res.successful)
    assert int(res.evidence.patch_count) == 1
    total_pn = float(jnp.sum(res.contact_impulses[:, 0]))
    total_pt = float(jnp.linalg.norm(jnp.sum(res.contact_impulses[:, 1:3], axis=0)))
    assert total_pn > 0.0
    assert total_pt <= mu * total_pn + 1.0e-9
