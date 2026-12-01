#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Temporal Gauss-Seidel (TGS) articulated contact stepping."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.contact._articulated_step import (
    ArticulatedActuationMode,
    ArticulatedContactSource,
)
from phydrax.applications.contact._cone_pgs import TongeActiveSlabPolicy
from phydrax.applications.contact._tgs_step import (
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepStatus,
)
from phydrax.applications.robotics._fixed_body_route import FixedBodyRoutePlan
from phydrax.circuit._coupled_inductance import CoupledInductancePlan
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle._articulated_bilateral import (
    prepare_bilateral_constraints,
    recover_bilateral_impulses,
)
from phydrax.discretization.particle._articulated_multidof_laws import (
    D6JointLimitPlan,
    MultiDOFVelocityLimitPlan,
)
from phydrax.discretization.particle._articulated_sparse_mass import (
    prepare_sparse_articulated_mass,
)
from phydrax.discretization.particle._articulated_tendons import (
    SpatialTendonPlan,
    TendonWrapPlan,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._rigid_body import (
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joint_coordinates import (
    PreparedLiftedJointCoordinates,
)
from phydrax.discretization.particle._rigid_joint_laws import (
    ElectromechanicalJointMotorPlan,
    ImplicitJointDrivePlan,
    JointDriveMode,
)
from phydrax.discretization.particle._rigid_joints import (
    BallJointSetPlan,
    MimicJointCouplingPlan,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)
from phydrax.discretization.particle._rigid_unilateral import ReducedJointStopPlan
from tests._support.native_articulated import (
    slider_model,
    standard_gravity,
    zero_gravity,
)


def _single_free_body_tgs(
    policy: TemporalGaussSeidelPolicy,
    *,
    mass: float = 2.0,
    radius: float = 0.1,
    local_offsets: np.ndarray | None = None,
    friction: float = 0.5,
    activation_distance: float = 0.05,
) -> PreparedTGSArticulatedStep:
    offsets = (
        np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)
        if local_offsets is None
        else np.asarray(local_offsets, dtype=np.float64)
    )
    n_prim = offsets.shape[0]
    inertia_val = 0.4 * mass * radius * radius + mass * float(
        np.mean(np.sum(offsets * offsets, axis=-1))
    )
    particles = ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([mass], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1], dtype=jnp.int32),
        jnp.asarray(
            [np.diag([inertia_val, inertia_val, inertia_val])], dtype=jnp.float64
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
    art = ReducedArticulationPlan(
        0,
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)
    coords = PreparedLiftedJointCoordinates(art)
    geom = ArticulatedCollisionGeometry(
        art,
        primitive_ids=np.arange(n_prim, dtype=np.int64),
        primitive_body_ids=np.zeros((n_prim,), dtype=np.int64),
        primitive_kinds=(ArticulatedPrimitiveKind.SPHERE,) * n_prim,
        local_first=offsets,
        local_second=offsets,
        radii=np.full((n_prim,), radius, dtype=np.float64),
        plane_ids=np.asarray([10], dtype=np.int64),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        primitive_material_ids=np.full((n_prim,), 1, dtype=np.int64),
        plane_material_ids=np.asarray([2], dtype=np.int64),
    )
    return PreparedTGSArticulatedStep(
        art,
        coords,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 2]], dtype=np.int32),
        static_friction=np.asarray([friction], dtype=np.float64),
        dynamic_friction=np.asarray([friction], dtype=np.float64),
        route_capacities=(0, 0, 0, 0, max(2, n_prim), 0),
        activation_distance=activation_distance,
    )


def _free_source(
    step: PreparedTGSArticulatedStep,
    pos: tuple[float, float, float],
    vel: tuple[float, float, float, float, float, float],
) -> ArticulatedContactSource:
    q = jnp.asarray([pos[0], pos[1], pos[2], 1.0, 0.0, 0.0, 0.0], dtype=step.dtype)
    w = jnp.zeros((step.articulation.nq,), dtype=jnp.int32)
    v = jnp.asarray(vel, dtype=step.dtype)
    return step.initial_source(q, w, v)


def _two_body_stack_tgs(
    policy: TemporalGaussSeidelPolicy,
    *,
    bottom_mass: float = 1.0,
    top_mass: float = 100.0,
    radius: float = 0.1,
) -> PreparedTGSArticulatedStep:
    """Two-root free-body forest: heavy sphere stacked on light sphere over z=0."""

    masses = np.asarray([bottom_mass, top_mass], dtype=np.float64)
    inertias = np.asarray(
        [np.eye(3, dtype=np.float64) * (0.4 * m * radius * radius) for m in masses],
        dtype=np.float64,
    )
    particles = ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.asarray(masses, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray(inertias, dtype=jnp.float64),
        fixed_mask=jnp.asarray([False, False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.zeros((2, 3), dtype=jnp.float64),
        velocity=jnp.zeros((2, 3), dtype=jnp.float64),
        orientation=jnp.asarray(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        angular_velocity=jnp.zeros((2, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan().prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        jnp.empty((0,), dtype=jnp.int64),
        root_motion="free",
        root_body_ids=(0, 1),
        root_motions=("free", "free"),
    ).prepare(graph, reference)
    coords = PreparedLiftedJointCoordinates(art)
    geom = ArticulatedCollisionGeometry(
        art,
        primitive_ids=np.asarray([0, 1], dtype=np.int64),
        primitive_body_ids=np.asarray([0, 1], dtype=np.int64),
        primitive_kinds=(
            ArticulatedPrimitiveKind.SPHERE,
            ArticulatedPrimitiveKind.SPHERE,
        ),
        local_first=np.zeros((2, 3), dtype=np.float64),
        local_second=np.zeros((2, 3), dtype=np.float64),
        radii=np.asarray([radius, radius], dtype=np.float64),
        plane_ids=np.asarray([10], dtype=np.int64),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64),
        plane_offsets=np.asarray([0.0], dtype=np.float64),
        primitive_material_ids=np.asarray([1, 1], dtype=np.int64),
        plane_material_ids=np.asarray([2], dtype=np.int64),
    )
    return PreparedTGSArticulatedStep(
        art,
        coords,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 1], [1, 2]], dtype=np.int32),
        static_friction=np.asarray([0.5, 0.5], dtype=np.float64),
        dynamic_friction=np.asarray([0.5, 0.5], dtype=np.float64),
        route_capacities=(2, 0, 0, 0, 2, 0),
        activation_distance=0.05,
    )


def _gripper_and_object_tgs(
    policy: TemporalGaussSeidelPolicy,
    *,
    drive_stiffness: float = 4000.0,
    drive_damping: float = 40.0,
    friction: float = 0.9,
) -> tuple[PreparedTGSArticulatedStep, PreparedReducedArticulation]:
    """Two actuated prismatic fingers gripping a free central sphere against gravity."""

    # Bodies: 0 = fixed palm, 1 = left finger (prismatic +x), 2 = right finger (prismatic +x),
    # 3 = free object sphere.
    masses = np.asarray([10.0, 1.0, 1.0, 0.5], dtype=np.float64)
    inertias = np.asarray(
        [np.eye(3, dtype=np.float64) * 0.01 for _ in masses], dtype=np.float64
    )
    particles = ParticleSetPlan(
        jnp.asarray([0, 1, 2, 3], dtype=jnp.int64),
        jnp.asarray(masses, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2, 3, 4], dtype=jnp.int32),
        jnp.asarray(inertias, dtype=jnp.float64),
        fixed_mask=jnp.asarray([True, False, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.asarray(
            [
                [0.0, 0.0, 0.5],
                [-0.2, 0.0, 0.5],
                [0.2, 0.0, 0.5],
                [0.0, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        ),
        velocity=jnp.zeros((4, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)
        ),
        angular_velocity=jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        prismatic=PrismaticJointSetPlan(
            jnp.asarray([100, 101], dtype=jnp.int64),
            jnp.asarray([0, 0], dtype=jnp.int64),
            jnp.asarray([1, 2], dtype=jnp.int64),
            jnp.asarray([[-0.2, 0.0, 0.5], [0.2, 0.0, 0.5]], dtype=jnp.float64),
            jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([0, 0], dtype=jnp.int64),
        jnp.asarray([1, 2], dtype=jnp.int64),
        root_motion="fixed",
        root_body_ids=(0, 3),
        root_motions=("fixed", "free"),
    ).prepare(graph, reference)
    coords = PreparedLiftedJointCoordinates(art)
    drives = ImplicitJointDrivePlan(
        jnp.asarray([100, 101], dtype=jnp.int64),
        stiffness=jnp.asarray([drive_stiffness, drive_stiffness], dtype=jnp.float64),
        damping=jnp.asarray([drive_damping, drive_damping], dtype=jnp.float64),
        effort_lower=jnp.asarray([-200.0, -200.0], dtype=jnp.float64),
        effort_upper=jnp.asarray([200.0, 200.0], dtype=jnp.float64),
        mode="box-constrained",
    ).prepare(art)
    # Finger spheres (radius 0.1) at body 1 & 2, object sphere (radius 0.1) at body 3.
    geom = ArticulatedCollisionGeometry(
        art,
        primitive_ids=np.asarray([0, 1, 2], dtype=np.int64),
        primitive_body_ids=np.asarray([1, 2, 3], dtype=np.int64),
        primitive_kinds=(
            ArticulatedPrimitiveKind.SPHERE,
            ArticulatedPrimitiveKind.SPHERE,
            ArticulatedPrimitiveKind.SPHERE,
        ),
        local_first=np.zeros((3, 3), dtype=np.float64),
        local_second=np.zeros((3, 3), dtype=np.float64),
        radii=np.asarray([0.1, 0.1, 0.1], dtype=np.float64),
        primitive_material_ids=np.asarray([1, 1, 2], dtype=np.int64),
    )
    step = PreparedTGSArticulatedStep(
        art,
        coords,
        policy,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        geometry=geom,
        material_pairs=np.asarray([[1, 1], [1, 2]], dtype=np.int32),
        static_friction=np.asarray([0.2, friction], dtype=np.float64),
        dynamic_friction=np.asarray([0.2, friction], dtype=np.float64),
        drives=drives,
        route_capacities=(4, 0, 0, 0, 0, 0),
        activation_distance=0.08,
    )
    return step, art


@pytest.mark.strict_jax
def test_tgs_100_to_1_mass_ratio_stack_stability() -> None:
    radius = 0.1
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=4,
        substep_pgs_iterations=2,
        enable_speculative_ccd=True,
        restitution=0.0,
    )
    step = _two_body_stack_tgs(policy, bottom_mass=1.0, top_mass=100.0, radius=radius)
    q0 = jnp.asarray(
        [
            0.0,
            0.0,
            radius,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            3.0 * radius,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
        dtype=jnp.float64,
    )
    w0 = jnp.zeros((step.articulation.nq,), dtype=jnp.int32)
    v0 = jnp.zeros((step.articulation.nv,), dtype=jnp.float64)
    src = step.initial_source(q0, w0, v0)
    dt = 0.01
    grav = standard_gravity()
    zero_act = jnp.zeros((0,), dtype=jnp.float64)

    step_jit = jax.jit(lambda s: step.step(s, zero_act, grav, dt))
    for _ in range(30):
        res = step_jit(src)
        assert bool(res.successful)
        assert bool(res.evidence.finite)
        assert res.evidence.certificate is not None
        src = res.accepted

    z_bottom = float(src.configuration[2])
    z_top = float(src.configuration[9])
    assert z_bottom >= radius - 5.0e-3
    assert z_top - z_bottom >= 2.0 * radius - 5.0e-3
    assert z_top <= 3.0 * radius + 5.0e-3
    assert float(res.evidence.momentum_residual_energy) <= 1.0e-9


@pytest.mark.strict_jax
@pytest.mark.parametrize("drive_mode", ["implicit-diagonal", "box-constrained"])
def test_tgs_high_stiffness_spring_zero_double_integration(
    drive_mode: JointDriveMode,
) -> None:
    model = slider_model(mass=2.0, stop_bounds=(-5.0, 5.0))
    prepared = model.prepare()
    art = prepared.articulation
    coords = PreparedLiftedJointCoordinates(art)
    joint_ids = np.asarray(art.joint_ids, dtype=np.int64)
    drives = ImplicitJointDrivePlan(
        joint_ids,
        stiffness=np.asarray([1.0e4], dtype=np.float64),
        damping=np.asarray([10.0], dtype=np.float64),
        mode=drive_mode,
    ).prepare(art)

    step_v0 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=0),
        drives=drives,
    )
    step_v8 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=8),
        drives=drives,
    )
    q0 = jnp.asarray([0.25], dtype=jnp.float64)
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.asarray([-0.3], dtype=jnp.float64)
    src = step_v0.initial_source(q0, w0, v0)
    tgt_q = jnp.asarray([0.0], dtype=jnp.float64)
    tgt_v = jnp.asarray([0.0], dtype=jnp.float64)

    r0 = step_v0.step(
        src,
        jnp.zeros((0,), dtype=jnp.float64),
        zero_gravity(),
        0.01,
        drive_target_position=tgt_q,
        drive_target_velocity=tgt_v,
    )
    r8 = step_v8.step(
        src,
        jnp.zeros((0,), dtype=jnp.float64),
        zero_gravity(),
        0.01,
        drive_target_position=tgt_q,
        drive_target_velocity=tgt_v,
    )
    assert bool(r0.successful) and bool(r8.successful)
    # Velocity iterations MUST NOT double-integrate spring/drive impulses!
    np.testing.assert_allclose(
        np.asarray(r8.accepted.configuration),
        np.asarray(r0.accepted.configuration),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(r8.accepted.velocity),
        np.asarray(r0.accepted.velocity),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_tgs_bounce_lookahead_restitution_height() -> None:
    radius = 0.1
    e = 0.8
    h0 = 1.0
    dt = 0.01
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=2,
        enable_bounce_lookahead=True,
        enable_speculative_ccd=True,
        restitution=e,
        restitution_velocity_threshold=0.5,
    )
    step = _single_free_body_tgs(policy, radius=radius, friction=0.0)

    # 1. Single-step speculative bounce lookahead: separated by 2 mm, falling at -5 m/s.
    src_spec = _free_source(
        step, (0.0, 0.0, radius + 0.002), (0.0, 0.0, -5.0, 0.0, 0.0, 0.0)
    )
    res_look = step.step(src_spec, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(res_look.successful)
    assert float(res_look.accepted.velocity[2]) == pytest.approx(e * 5.0, rel=1.0e-6)

    # Contrast with enable_bounce_lookahead=False: speculative stop kills restitution.
    policy_no_la = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=2,
        enable_bounce_lookahead=False,
        enable_speculative_ccd=True,
        restitution=e,
        restitution_velocity_threshold=0.5,
    )
    step_no_la = _single_free_body_tgs(policy_no_la, radius=radius, friction=0.0)
    res_no_la = step_no_la.step(src_spec, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(res_no_la.successful)
    assert float(res_no_la.accepted.velocity[2]) < 0.5 * e * 5.0

    # 2. Full drop from h0 = 1.0 m under gravity: verify apex matches e^2 * h0 = 0.64 m!
    src = _free_source(step, (0.0, 0.0, radius + h0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    grav = standard_gravity()
    bounced = False
    peak_clearance = 0.0
    zero_act_b = jnp.zeros((0,), dtype=jnp.float64)
    bounce_step_jit = jax.jit(lambda s: step.step(s, zero_act_b, grav, dt))
    for _ in range(100):
        res = bounce_step_jit(src)
        assert bool(res.successful)
        src = res.accepted
        vz = float(src.velocity[2])
        clearance = float(src.configuration[2]) - radius
        if vz > 0.5:
            bounced = True
        if bounced:
            peak_clearance = max(peak_clearance, clearance)
            if vz < 0.0:
                break
    assert bounced
    assert peak_clearance == pytest.approx(e * e * h0, rel=0.03)


@pytest.mark.strict_jax
def test_tgs_speculative_ccd_fast_spinning_and_translating_body() -> None:
    radius = 0.05
    # Rigid barbell with two spheres at x = +-0.25 -> R_bounds = 0.30 m.
    offsets = np.asarray([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=4,
        enable_speculative_ccd=True,
        speculative_angular_factor=1.0,
        restitution=0.0,
    )
    step = _single_free_body_tgs(
        policy,
        mass=2.0,
        radius=radius,
        local_offsets=offsets,
        friction=0.3,
        activation_distance=0.01,
    )
    # Fast falling + spinning: in dt = 0.01 it translates 0.35 m and rotates 0.25 rad!
    src = _free_source(step, (0.0, 0.0, 0.22), (0.0, 0.0, -35.0, 0.0, 25.0, 0.0))
    res = step.step(src, jnp.zeros((0,)), standard_gravity(), 0.01)
    assert bool(res.successful)
    assert int(res.evidence.active_contact_count) >= 1
    assert step.geometry is not None
    v_pos = np.asarray(
        step.geometry.vertex_positions(step.articulation, res.accepted.configuration)
    )
    # Both sphere bottoms (center_z - radius) must be caught without tunneling past z = 0!
    min_bottom_z = float(np.min(v_pos[:, 2]) - radius)
    assert min_bottom_z >= -1.0e-2
    assert float(res.accepted.velocity[2]) >= -2.0


@pytest.mark.strict_jax
def test_tgs_zero_phantom_air_damping_on_separated_compliant_speculative_contact() -> (
    None
):
    radius = 0.1
    dt = 0.01
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=2,
        enable_speculative_ccd=True,
        speculative_margin=0.1,
        contact_compliance=1.0e-3,
        contact_damping=100.0,
        restitution=0.0,
    )
    step = _single_free_body_tgs(
        policy, radius=radius, friction=0.5, activation_distance=0.15
    )
    # Separated by +0.05 m, slow closing -0.1 m/s -> gap + dt * v_n = +0.049 > 0!
    v_init = -0.1
    src = _free_source(step, (0.0, 0.0, radius + 0.05), (0.0, 0.0, v_init, 0.0, 0.0, 0.0))
    grav = standard_gravity()
    res = step.step(src, jnp.zeros((0,)), grav, dt)
    assert bool(res.successful)
    expected_vz = v_init + float(grav[2]) * dt
    assert float(res.accepted.velocity[2]) == pytest.approx(expected_vz, abs=1.0e-12)
    assert float(jnp.max(jnp.abs(res.contact_impulses))) <= 1.0e-12


@pytest.mark.strict_jax
def test_tgs_articulation_contact_last_gripper_holds_object_without_ejection() -> None:
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=4,
        substep_pgs_iterations=2,
        pass_order="articulation-contact-last",
        enable_speculative_ccd=True,
        restitution=0.0,
    )
    step, art = _gripper_and_object_tgs(
        policy, drive_stiffness=4000.0, drive_damping=40.0, friction=0.9
    )
    # q layout: root 3 is free [obj_x, obj_y, obj_z, qw, qx, qy, qz], followed by [q_left, q_right].
    # Left finger starts at x = -0.2 (q_left=0), right at x = +0.2 (q_right=0), object at (0,0,0.5).
    q0 = jnp.asarray([0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)
    v0 = jnp.zeros((art.nv,), dtype=jnp.float64)
    src = step.initial_source(q0, w0, v0)
    # Drive left finger inward (+0.015) and right finger inward (-0.015) to squeeze object tightly!
    tgt_q = jnp.asarray([0.015, -0.015], dtype=jnp.float64)
    tgt_v = jnp.zeros((2,), dtype=jnp.float64)
    grav = standard_gravity()
    zero_act = jnp.zeros((0,), dtype=jnp.float64)

    grip_step_jit = jax.jit(
        lambda s: step.step(
            s,
            zero_act,
            grav,
            0.01,
            drive_target_position=tgt_q,
            drive_target_velocity=tgt_v,
        )
    )
    for _ in range(25):
        res = grip_step_jit(src)
        assert bool(res.successful)
        src = res.accepted

    obj_pos = np.asarray(art.forward_kinematics(src.configuration).bodies.position[3])
    obj_x = float(obj_pos[0])
    obj_z = float(obj_pos[2])
    # Object stays centered between fingers (no horizontal ejection) and supported against gravity!
    assert abs(obj_x) <= 0.03
    assert obj_z >= 0.40


@pytest.mark.strict_jax
def test_tgs_tonge_active_slab_splitting_convergence() -> None:
    radius = 0.05
    mass = 4.0
    dt = 0.01
    offsets = np.asarray(
        [
            [-0.2, -0.1, 0.0],
            [0.2, -0.1, 0.0],
            [-0.2, 0.1, 0.0],
            [0.2, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    policy = TemporalGaussSeidelPolicy(
        substeps=8,
        velocity_iterations=4,
        substep_pgs_iterations=2,
        active_slab_policy=TongeActiveSlabPolicy(
            enable_dynamic_mass_splitting=True, max_slabs=8
        ),
        enable_speculative_ccd=True,
    )
    step = _single_free_body_tgs(
        policy, mass=mass, radius=radius, local_offsets=offsets, friction=0.5
    )
    src = _free_source(step, (0.0, 0.0, radius), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    grav = standard_gravity()
    zero_act_s = jnp.zeros((0,), dtype=jnp.float64)
    slab_step_jit = jax.jit(lambda s: step.step(s, zero_act_s, grav, dt))
    for _ in range(15):
        res = slab_step_jit(src)
        assert bool(res.successful)
        src = res.accepted

    expected_normal_impulse = mass * abs(float(grav[2])) * dt
    total_pn = float(jnp.sum(res.contact_impulses[:, 0]))
    assert total_pn == pytest.approx(expected_normal_impulse, rel=0.05)
    assert abs(float(src.configuration[2]) - radius) <= 2.0e-3
    assert float(jnp.linalg.norm(src.velocity[3:])) <= 1.0e-3


@pytest.mark.strict_jax
def test_tgs_ad_jvp_and_vjp_through_checkpointed_scan() -> None:
    radius = 0.1
    dt = 0.01
    policy_ckpt = TemporalGaussSeidelPolicy(
        substeps=6,
        velocity_iterations=2,
        checkpoint_substeps=True,
        enable_speculative_ccd=True,
        restitution=0.0,
    )
    policy_fori = TemporalGaussSeidelPolicy(
        substeps=6,
        velocity_iterations=2,
        checkpoint_substeps=False,
        enable_speculative_ccd=True,
        restitution=0.0,
    )
    step_ckpt = _single_free_body_tgs(policy_ckpt, radius=radius, friction=0.4)
    step_fori = _single_free_body_tgs(policy_fori, radius=radius, friction=0.4)
    base_src = _free_source(
        step_ckpt, (0.0, 0.0, radius), (0.0, 0.0, -1.5, 0.0, 0.0, 0.0)
    )
    grav = standard_gravity()
    zero_act = jnp.zeros((0,), dtype=jnp.float64)

    def run_step(step_obj: PreparedTGSArticulatedStep, vx: jax.Array) -> jax.Array:
        s = ArticulatedContactSource(
            base_src.configuration,
            base_src.winding,
            base_src.velocity.at[0].set(vx),
            base_src.contact_history,
            base_src.stop_impulse,
            base_src.stop_branch,
        )
        out = step_obj.step(s, zero_act, grav, dt)
        return out.accepted.velocity[0]

    vx0 = jnp.asarray(2.0, dtype=jnp.float64)
    val_ckpt, jvp_ckpt = jax.jvp(
        lambda x: run_step(step_ckpt, x), (vx0,), (jnp.asarray(1.0),)
    )
    val_fori, jvp_fori = jax.jvp(
        lambda x: run_step(step_fori, x), (vx0,), (jnp.asarray(1.0),)
    )
    grad_ckpt = jax.grad(lambda x: run_step(step_ckpt, x))(vx0)
    grad_fori = jax.grad(lambda x: run_step(step_fori, x))(vx0)

    eps = 1.0e-6
    fd = (
        float(run_step(step_ckpt, vx0 + eps)) - float(run_step(step_ckpt, vx0 - eps))
    ) / (2.0 * eps)

    assert np.isfinite(float(val_ckpt))
    assert np.isfinite(float(jvp_ckpt)) and abs(float(jvp_ckpt)) > 0.1
    assert float(val_ckpt) == pytest.approx(float(val_fori), rel=1.0e-12, abs=1.0e-12)
    assert float(jvp_ckpt) == pytest.approx(float(jvp_fori), rel=1.0e-11, abs=1.0e-11)
    assert float(grad_ckpt) == pytest.approx(float(jvp_ckpt), rel=1.0e-11, abs=1.0e-11)
    assert float(grad_fori) == pytest.approx(float(grad_ckpt), rel=1.0e-11, abs=1.0e-11)
    assert float(grad_ckpt) == pytest.approx(fd, rel=1.0e-4, abs=1.0e-5)


def _two_prismatic_mimic_articulation() -> tuple[
    PreparedReducedArticulation, PreparedLiftedJointCoordinates, MimicJointCouplingPlan
]:
    particles = ParticleSetPlan(
        jnp.asarray([0, 1, 2], dtype=jnp.int64),
        jnp.asarray([10.0, 2.0, 3.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2, 3], dtype=jnp.int32),
        jnp.asarray([np.eye(3, dtype=np.float64) * 0.1] * 3, dtype=jnp.float64),
        fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=jnp.float64
        ),
        velocity=jnp.zeros((3, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)
        ),
        angular_velocity=jnp.zeros((3, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        prismatic=PrismaticJointSetPlan(
            jnp.asarray([10, 11], dtype=jnp.int64),
            jnp.asarray([0, 0], dtype=jnp.int64),
            jnp.asarray([1, 2], dtype=jnp.int64),
            jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=jnp.float64),
            jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([0, 0], dtype=jnp.int64),
        jnp.asarray([1, 2], dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph, reference)
    coords = PreparedLiftedJointCoordinates(art)
    # Compliant mimic (R > 0 -> P_B^2 != P_B): tests single-projection bilateral coupling!
    mimic = MimicJointCouplingPlan(
        jnp.asarray([11], dtype=jnp.int64),
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        natural_frequency=jnp.asarray([25.0], dtype=jnp.float64),
        damping_ratio=jnp.asarray([0.7], dtype=jnp.float64),
    )
    return art, coords, mimic


@pytest.mark.strict_jax
def test_tgs_compliant_bilateral_mimic_zero_overdamping_and_momentum_closure() -> None:
    art, coords, mimic = _two_prismatic_mimic_articulation()
    dt = 0.02
    q0 = jnp.asarray([0.1, -0.05], dtype=jnp.float64)
    w0 = jnp.zeros((2,), dtype=jnp.int32)
    v0 = jnp.asarray([1.5, -0.4], dtype=jnp.float64)
    zero_act = jnp.zeros((0,), dtype=jnp.float64)

    step_n1 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=1, velocity_iterations=2),
        mimics=mimic,
    )
    step_n8 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=2),
        mimics=mimic,
    )
    res_n1 = step_n1.step(
        step_n1.initial_source(q0, w0, v0), zero_act, zero_gravity(), dt
    )
    res_n8 = step_n8.step(
        step_n8.initial_source(q0, w0, v0), zero_act, zero_gravity(), dt
    )
    assert bool(res_n1.successful) and bool(res_n8.successful)

    # Independent single-projection bilateral reference at t_0 with full dt.
    sparse_m = prepare_sparse_articulated_mass(art, q0)
    bi_ref = prepare_bilateral_constraints(art, sparse_m, q0, v0, dt, mimics=mimic)
    rec_ref = recover_bilateral_impulses(bi_ref, v0, jnp.zeros((2,), dtype=jnp.float64))

    # Zero P_B^N over-damping: substeps=8 matches substeps=1 and exact single recovery!
    np.testing.assert_allclose(
        np.asarray(res_n8.accepted.velocity),
        np.asarray(res_n1.accepted.velocity),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_n8.accepted.velocity),
        np.asarray(rec_ref.post_velocity),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_n8.bilateral_impulses),
        np.asarray(rec_ref.impulses),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    assert float(res_n8.evidence.momentum_residual_energy) <= 1.0e-20

    # Also verify compliant mimic coupled simultaneously with an active unilateral stop!
    stops = ReducedJointStopPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([-1.0], dtype=jnp.float64),
        jnp.asarray([0.105], dtype=jnp.float64),
    ).prepare(art)
    step_stop = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=4),
        stops=stops,
        mimics=mimic,
    )
    res_stop = step_stop.step(
        step_stop.initial_source(q0, w0, v0), zero_act, zero_gravity(), dt
    )
    assert bool(res_stop.successful)
    assert float(res_stop.evidence.momentum_residual_energy) <= 1.0e-18
    assert float(res_stop.evidence.bilateral_constraint_residual) <= 1.0e-12


@pytest.mark.strict_jax
def test_tgs_bounce_while_penetrating_single_bounce_and_no_snapback() -> None:
    radius = 0.1
    e = 0.8
    v_in = -4.0
    dt = 0.01
    for vel_iters in (0, 4):
        policy = TemporalGaussSeidelPolicy(
            substeps=8,
            velocity_iterations=vel_iters,
            enable_bounce_lookahead=True,
            enable_speculative_ccd=True,
            restitution=e,
            restitution_velocity_threshold=0.5,
        )
        step = _single_free_body_tgs(policy, radius=radius, friction=0.0)
        # Starts penetrating by 1 cm (sep_0 = -0.01 < 0) while moving downward.
        src = _free_source(
            step, (0.0, 0.0, radius - 0.01), (0.0, 0.0, v_in, 0.0, 0.0, 0.0)
        )
        res = step.step(src, jnp.zeros((0,)), zero_gravity(), dt)
        assert bool(res.successful)
        # Exact single bounce at +e * |v_in| (no penetration double-kick, no vel-iter snap-back!).
        assert float(res.accepted.velocity[2]) == pytest.approx(e * abs(v_in), rel=1.0e-6)
        assert float(res.evidence.momentum_residual_energy) <= 1.0e-18


@pytest.mark.strict_jax
def test_tgs_speculative_no_midair_bounce() -> None:
    radius = 0.1
    e = 0.8
    gap0 = 0.04
    v_in = -5.0
    dt = 0.01
    # 1. Single substep: sep_0 = +0.04 > 0, sep_0 + dt*v_in = -0.01 <= 0 (will_hit=True).
    # Must close the gap to z = radius WITHOUT ejecting upward while still in mid-air!
    step_sub1 = _single_free_body_tgs(
        TemporalGaussSeidelPolicy(
            substeps=1,
            velocity_iterations=2,
            enable_bounce_lookahead=True,
            enable_speculative_ccd=True,
            restitution=e,
            restitution_velocity_threshold=0.5,
        ),
        radius=radius,
        friction=0.0,
    )
    src1 = _free_source(
        step_sub1, (0.0, 0.0, radius + gap0), (0.0, 0.0, v_in, 0.0, 0.0, 0.0)
    )
    res1 = step_sub1.step(src1, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(res1.successful)
    assert float(res1.accepted.velocity[2]) <= 0.0
    assert float(res1.accepted.configuration[2]) == pytest.approx(radius, abs=1.0e-9)

    # 2. Substepped: descends from +0.04 down to z = radius first, then bounces at +e * |v_in|!
    step_sub8 = _single_free_body_tgs(
        TemporalGaussSeidelPolicy(
            substeps=8,
            velocity_iterations=2,
            enable_bounce_lookahead=True,
            enable_speculative_ccd=True,
            restitution=e,
            restitution_velocity_threshold=0.5,
        ),
        radius=radius,
        friction=0.0,
    )
    res8 = step_sub8.step(src1, jnp.zeros((0,)), zero_gravity(), dt)
    assert bool(res8.successful)
    assert float(res8.accepted.velocity[2]) == pytest.approx(e * abs(v_in), rel=1.0e-6)
    # Rebounds only after reaching z = radius (around radius + 0.005 m, NOT mid-air radius + 0.07+ m!).
    assert float(res8.accepted.configuration[2]) < radius + 0.015


def _ball_joint_articulation() -> tuple[
    PreparedReducedArticulation, PreparedLiftedJointCoordinates
]:
    particles = ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.asarray([10.0, 1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray(
            [np.eye(3, dtype=np.float64) * 0.1, np.eye(3, dtype=np.float64) * 0.05],
            dtype=jnp.float64,
        ),
        fixed_mask=jnp.asarray([True, False], dtype=jnp.bool_),
    ).prepare(particles)
    reference = RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, -0.2]], dtype=jnp.float64),
        velocity=jnp.zeros((2, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (2, 4)
        ),
        angular_velocity=jnp.zeros((2, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([50], dtype=jnp.int64),
            jnp.asarray([0], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    art = ReducedArticulationPlan(
        0,
        jnp.asarray([50], dtype=jnp.int64),
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph, reference)
    return art, PreparedLiftedJointCoordinates(art)


@pytest.mark.strict_jax
def test_tgs_swing_cone_starting_at_identity_and_isotropic_speed_from_rest() -> None:
    art, coords = _ball_joint_articulation()
    q_id = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    w0 = jnp.zeros((art.nq,), dtype=jnp.int32)

    # 1. Swing cone starting right at cone center q = identity (where t_0 Jacobian is zero!).
    cone_limits = D6JointLimitPlan(
        jnp.asarray([50], dtype=jnp.int64),
        angular_limit_kind="swing-cone",
        swing_y_limit=np.asarray([0.25], dtype=np.float64),
        swing_z_limit=np.asarray([0.25], dtype=np.float64),
    ).prepare(art)
    step_cone = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=4),
        multidof_limits=cone_limits,
    )
    # Without live substep Jacobians, omega_y=8.0 over dt=0.1 swings to ~0.8 rad (gap ~ -0.55)!
    src_cone = step_cone.initial_source(
        q_id, w0, jnp.asarray([0.0, 8.0, 0.0], dtype=jnp.float64)
    )
    res_cone = step_cone.step(src_cone, jnp.zeros((0,)), zero_gravity(), 0.1)
    assert bool(res_cone.successful)
    end_eval = cone_limits.evaluate(res_cone.accepted.configuration)
    swing_gap = float(end_eval.gap[-1])
    assert swing_gap >= -0.05
    assert float(res_cone.evidence.momentum_residual_energy) <= 1.0e-18

    # 2. Isotropic angular speed limit starting from rest v_0 = 0 (where t_0 Jacobian is zero!).
    max_spd = 2.0
    vel_lim = MultiDOFVelocityLimitPlan(
        jnp.asarray([50], dtype=jnp.int64),
        max_angular_speed=np.asarray([max_spd], dtype=np.float64),
    ).prepare(art)
    step_spd = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=4),
        actuation_mode=ArticulatedActuationMode.GENERALIZED_EFFORT,
        multidof_velocity_limits=vel_lim,
    )
    src_rest = step_spd.initial_source(q_id, w0, jnp.zeros((art.nv,), dtype=jnp.float64))
    res_spd = step_spd.step(
        src_rest, jnp.asarray([0.0, 20.0, 0.0], dtype=jnp.float64), zero_gravity(), 0.05
    )
    assert bool(res_spd.successful)
    assert float(jnp.linalg.norm(res_spd.accepted.velocity)) <= max_spd + 1.0e-4
    assert float(res_spd.evidence.momentum_residual_energy) <= 1.0e-18


@pytest.mark.strict_jax
def test_tgs_electromechanical_motor_current_evolves_across_substeps() -> None:
    model = slider_model(mass=2.0, stop_bounds=(-5.0, 5.0))
    prepared = model.prepare()
    art = prepared.articulation
    coords = PreparedLiftedJointCoordinates(art)
    joint_ids = np.asarray(art.joint_ids, dtype=np.int64)
    circuit = CoupledInductancePlan(
        inductance_h=np.asarray([[0.04]], dtype=np.float64),
        resistance_ohm=np.asarray([[2.0]], dtype=np.float64),
        winding_ids=("slider_motor",),
    )
    em_motors = ElectromechanicalJointMotorPlan(
        joint_ids,
        circuit,
        torque_constant_nm_per_a=np.asarray([1.5], dtype=np.float64),
        back_emf_constant_v_s_per_rad=np.asarray([1.5], dtype=np.float64),
    ).prepare(art)

    dt = 0.04
    substeps = 8
    step_n8 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=substeps, velocity_iterations=0),
        electromechanical_motors=em_motors,
    )
    step_n1 = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=1, velocity_iterations=0),
        electromechanical_motors=em_motors,
    )
    q0 = jnp.asarray([0.0], dtype=jnp.float64)
    w0 = jnp.zeros((1,), dtype=jnp.int32)
    v0 = jnp.asarray([0.0], dtype=jnp.float64)
    i0 = jnp.asarray([0.0], dtype=jnp.float64)
    voltage = jnp.asarray([12.0], dtype=jnp.float64)
    zero_act = jnp.zeros((0,), dtype=jnp.float64)

    res_n8 = step_n8.step(
        step_n8.initial_source(q0, w0, v0),
        zero_act,
        zero_gravity(),
        dt,
        motor_voltage=voltage,
        motor_current=i0,
    )
    assert bool(res_n8.successful)
    assert res_n8.motor_currents is not None
    assert res_n8.motor_ledger is not None
    assert bool(res_n8.motor_ledger.successful)
    assert abs(float(res_n8.motor_ledger.closure_residual_j)) <= 1.0e-12

    # Reference: 8 sequential single-substep TGS micro-steps of duration dt / 8.
    src_seq = step_n1.initial_source(q0, w0, v0)
    cur_seq = i0
    for _ in range(substeps):
        r_sub = step_n1.step(
            src_seq,
            zero_act,
            zero_gravity(),
            dt / substeps,
            motor_voltage=voltage,
            motor_current=cur_seq,
        )
        assert bool(r_sub.successful) and r_sub.motor_currents is not None
        src_seq = r_sub.accepted
        cur_seq = r_sub.motor_currents

    # Exact parity between 1 TGS step of 8 substeps and 8 sequential 1-substep steps!
    np.testing.assert_allclose(
        np.asarray(res_n8.motor_currents),
        np.asarray(cur_seq),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        np.asarray(res_n8.accepted.velocity),
        np.asarray(src_seq.velocity),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    # Single-microstep stale current (the old bug) would be ~5x smaller!
    stale_i = float(
        em_motors.step_dynamic(i0, voltage, v0, dt / substeps).accepted_current_a[0]
    )
    assert float(res_n8.motor_currents[0]) > 3.0 * stale_i


@pytest.mark.strict_jax
def test_tgs_spatial_tendon_wrap_endpoint_inside_fails_closed() -> None:
    model = slider_model(mass=2.0, stop_bounds=(-5.0, 5.0))
    prepared = model.prepare()
    art = prepared.articulation
    coords = PreparedLiftedJointCoordinates(art)
    base_id = int(art.body_ids[0])
    slider_id = int(art.body_ids[1])
    route = FixedBodyRoutePlan(("t0",), (0, 2), (base_id, slider_id))
    # base COM is at [0, 0, -1.0]; slider COM starts at [0, 0, 0.1] moving in +z.
    # Wrap sphere attached to base at local [0, 0, 1.25] sits at world [0, 0, 0.25]
    # with radius 0.05: both endpoints are strictly outside at t_0, and the slider
    # moves straight into the wrap obstacle during substeps!
    wrap = TendonWrapPlan(
        (0,),
        (base_id,),
        ("sphere",),
        np.asarray([[0.0, 0.0, 1.25]], dtype=np.float64),
        np.asarray([0.05], dtype=np.float64),
    )
    spatial = SpatialTendonPlan(
        route, wraps=wrap, rest_length=0.5, stiffness=1.0, damping=0.1
    ).prepare(art, np.asarray([[0.0, 0.2, 1.0], [0.0, 0.0, 0.0]], dtype=np.float64))
    step = PreparedTGSArticulatedStep(
        art,
        coords,
        TemporalGaussSeidelPolicy(substeps=8, velocity_iterations=0),
        spatial_tendons=spatial,
    )
    q0 = jnp.asarray([0.0], dtype=jnp.float64)
    w0 = jnp.zeros((1,), dtype=jnp.int32)
    v0 = jnp.asarray([4.0], dtype=jnp.float64)
    src = step.initial_source(q0, w0, v0)
    res = step.step(src, jnp.zeros((0,)), zero_gravity(), 0.05)
    assert not bool(res.successful)
    assert int(res.status) == int(TGSArticulatedStepStatus.SOLVER_FAILED)
    np.testing.assert_allclose(np.asarray(res.accepted.configuration), np.asarray(q0))
