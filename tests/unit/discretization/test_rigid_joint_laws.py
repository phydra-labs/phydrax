#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx
from phydrax.discretization.particle._articulated_mass import prepare_articulated_mass
from phydrax.discretization.particle._reduced_articulation import (
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._reduced_dynamics import (
    reduced_forward_dynamics,
    reduced_joint_reaction_wrenches,
    reduced_mass_matrix,
)
from phydrax.discretization.particle._rigid_joint_laws import (
    accept_rigid_joint_hinge_coordinate,
    CompliantRigidJointLawPlan,
    DissipativeRigidJointLawPlan,
    evaluate_rigid_joint_law_compatibility,
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointFrictionPlan,
    RigidJointCoordinate,
    RigidJointEffortMotorPlan,
    RigidJointPDServoPlan,
    ScalarJointDampingPlan,
)


def _quaternion_z(angle: Any) -> Any:
    return jnp.asarray([jnp.cos(0.5 * angle), 0.0, 0.0, jnp.sin(0.5 * angle)])


def _prepared_mechanism() -> Any:
    body_ids = jnp.arange(100, 104, dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids,
        jnp.ones((4,)),
        ambient_dimension=3,
    ).prepare()
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        jnp.stack(tuple(jnp.eye(3) for _ in range(4))),
        fixed_mask=jnp.asarray([True, False, False, False]),
    ).prepare(particles)
    position = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
    )
    reference = bodies.kinematics(
        position,
        jnp.zeros_like(position),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 4),
        jnp.zeros_like(position),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([10]), body_ids[:1], body_ids[1:2]
        ),
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([20]),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[1.5, 0.0, 0.0]]),
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([30]),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[2.5, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        ),
    ).prepare(bodies, reference)
    return bodies, reference, graph


def _moved(
    reference: Any, *, body: Any, angle: Any = 0.0, angular_velocity: Any = 0.0
) -> Any:
    orientation = reference.orientation.at[body].set(_quaternion_z(angle))
    angular = reference.angular_velocity.at[body, 2].set(angular_velocity)
    return phx.discretization.RigidBodyKinematics(
        reference.position,
        reference.velocity,
        orientation,
        angular,
    )


def test_law_plans_validate_physics_fingerprints_and_hard_compatibility() -> None:
    _, _, graph = _prepared_mechanism()
    with pytest.raises(ValueError, match="positive semidefinite"):
        CompliantRigidJointLawPlan(
            # ty: ignore[invalid-argument-type]
            [20],
            RigidJointCoordinate.BALL_ORIENTATION,
            jnp.diag(jnp.asarray([1.0, -1.0, 1.0])),
        )
    with pytest.raises(ValueError, match="symmetric"):
        DissipativeRigidJointLawPlan(
            # ty: ignore[invalid-argument-type]
            [20],
            RigidJointCoordinate.BALL_ORIENTATION,
            jnp.asarray([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        )
    with pytest.raises(ValueError, match="strictly positive"):
        CompliantRigidJointLawPlan(
            # ty: ignore[invalid-argument-type]
            [20],
            RigidJointCoordinate.BALL_ORIENTATION,
            1.0,
            coordinate_scale=0.0,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        RigidJointPDServoPlan(
            # ty: ignore[invalid-argument-type]
            [30],
            proportional_gain=-1.0,
            derivative_gain=0.0,
            effort_limit=1.0,
        )
    with pytest.raises(ValueError, match="strictly positive"):
        # ty: ignore[invalid-argument-type]
        RigidJointEffortMotorPlan([30], effort_limit=0.0)
    with pytest.raises(ValueError, match="hinge-axial or prismatic-axial"):
        RigidJointEffortMotorPlan(
            # ty: ignore[invalid-argument-type]
            [30],
            effort_limit=1.0,
            coordinate=RigidJointCoordinate.BALL_ORIENTATION,
        )

    first = CompliantRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.diag(jnp.asarray([1.0, 2.0, 3.0])),
    )
    same = CompliantRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.diag(jnp.asarray([1.0, 2.0, 3.0])),
    )
    changed = CompliantRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.diag(jnp.asarray([1.0, 2.0, 4.0])),
    )
    assert first.plan_id == same.plan_id
    assert first.plan_id != changed.plan_id
    assert first.prepare(graph).prepared_id == same.prepare(graph).prepared_id

    hard_fixed = CompliantRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [10],
        RigidJointCoordinate.FIXED_TRANSLATION,
        1.0,
    )
    # ty: ignore[invalid-argument-type]
    hard_ball = DissipativeRigidJointLawPlan([20], RigidJointCoordinate.BALL_ANCHOR, 1.0)
    fixed_evidence = evaluate_rigid_joint_law_compatibility(hard_fixed, graph)
    ball_evidence = evaluate_rigid_joint_law_compatibility(hard_ball, graph)
    assert fixed_evidence.joint_found[0]
    assert fixed_evidence.joint_kind_matches[0]
    assert not fixed_evidence.coordinate_is_free[0]
    assert not fixed_evidence.valid
    assert not ball_evidence.valid
    with pytest.raises(ValueError, match="incompatible joint IDs"):
        hard_fixed.prepare(graph)
    with pytest.raises(ValueError, match="incompatible joint IDs"):
        hard_ball.prepare(graph)


def test_damping_is_nonnegative_and_removes_mechanical_power() -> None:
    _, reference, graph = _prepared_mechanism()
    law = DissipativeRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.diag(jnp.asarray([0.0, 0.0, 5.0])),
    ).prepare(graph)
    angular = reference.angular_velocity.at[1, 2].set(-0.25).at[2, 2].set(0.75)
    kinematics = phx.discretization.RigidBodyKinematics(
        reference.position,
        reference.velocity,
        reference.orientation,
        angular,
    )
    evaluation = law.evaluate(kinematics)
    mechanical_power = jnp.sum(evaluation.load.torque * angular)

    assert jnp.allclose(evaluation.rate[0, 2], 1.0)
    assert evaluation.dissipation_rate >= 0.0
    assert jnp.allclose(evaluation.dissipation_rate, 5.0)
    assert jnp.allclose(mechanical_power, -evaluation.dissipation_rate)
    assert jnp.allclose(evaluation.load.torque[1], -evaluation.load.torque[2])
    assert evaluation.evidence.valid


def test_zero_law_is_exact_zero_baseline() -> None:
    _, reference, graph = _prepared_mechanism()
    law = CompliantRigidJointLawPlan(
        jnp.empty((0,), dtype=jnp.int64),
        RigidJointCoordinate.BALL_ORIENTATION,
        0.0,
    ).prepare(graph)
    evaluation = law.evaluate(reference)

    assert evaluation.coordinate.shape == (0, 3)
    assert jnp.array_equal(evaluation.load.force, jnp.zeros_like(evaluation.load.force))
    assert jnp.array_equal(evaluation.load.torque, jnp.zeros_like(evaluation.load.torque))
    assert evaluation.stored_energy == 0.0
    assert evaluation.dissipation_rate == 0.0
    assert evaluation.actuator_source_power == 0.0
    assert evaluation.evidence.valid


def test_compliance_energy_gradient_and_equal_opposite_wrench() -> None:
    _, reference, graph = _prepared_mechanism()
    law = CompliantRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.diag(jnp.asarray([0.0, 0.0, 8.0])),
    ).prepare(graph)
    angle = jnp.asarray(0.25)

    def energy(value: Any) -> Any:
        return law.evaluate(_moved(reference, body=2, angle=value)).stored_energy

    kinematics = _moved(reference, body=2, angle=angle)
    evaluation = law.evaluate(kinematics)
    energy_gradient = jax.grad(energy)(angle)
    total_origin_torque = jnp.sum(
        evaluation.load.torque + jnp.cross(kinematics.position, evaluation.load.force),
        axis=0,
    )

    assert jnp.allclose(evaluation.coordinate[0, 2], angle, atol=1.0e-7)
    assert jnp.allclose(evaluation.stored_energy, 0.5 * 8.0 * angle**2)
    assert jnp.allclose(evaluation.load.torque[2, 2], -energy_gradient, atol=1.0e-6)
    assert jnp.allclose(jnp.sum(evaluation.load.force, axis=0), 0.0, atol=1.0e-7)
    assert jnp.allclose(total_origin_torque, 0.0, atol=1.0e-6)
    assert evaluation.evidence.valid


def test_hinge_effort_has_consistent_sign_work_and_unwrapped_state() -> None:
    _, reference, graph = _prepared_mechanism()
    # ty: ignore[invalid-argument-type]
    motor = RigidJointEffortMotorPlan([30], effort_limit=5.0).prepare(graph)
    command = jnp.asarray([3.0])
    state = motor.initialize_state(reference)
    kinematics = _moved(reference, body=3, angle=0.4, angular_velocity=2.0)
    evaluation = motor.evaluate(kinematics, command, state)
    mechanical_power = jnp.sum(
        evaluation.load.force * kinematics.velocity
        + evaluation.load.torque * kinematics.angular_velocity
    )

    assert jnp.allclose(evaluation.coordinate, jnp.asarray([[0.4]]), atol=1.0e-6)
    assert jnp.allclose(evaluation.rate, jnp.asarray([[2.0]]), atol=1.0e-6)
    assert jnp.allclose(evaluation.load.torque[2, 2], -3.0, atol=1.0e-6)
    assert jnp.allclose(evaluation.load.torque[3, 2], 3.0, atol=1.0e-6)
    assert jnp.allclose(evaluation.actuator_source_power, 6.0, atol=1.0e-6)
    assert jnp.allclose(mechanical_power, evaluation.actuator_source_power, atol=1.0e-6)

    near_branch = motor.evaluate(_moved(reference, body=3, angle=3.0), command, state)
    crossed = motor.evaluate(
        _moved(reference, body=3, angle=3.2), command, near_branch.accepted_state
    )
    assert jnp.allclose(
        # ty: ignore[missing-union-attribute]
        crossed.candidate_state.unwrapped_coordinate,
        jnp.asarray([[3.2]]),
        atol=1.0e-6,
    )
    rolled_back = accept_rigid_joint_hinge_coordinate(
        # ty: ignore[invalid-argument-type]
        near_branch.accepted_state,
        # ty: ignore[invalid-argument-type]
        crossed.candidate_state,
        False,
    )
    assert jnp.array_equal(
        rolled_back.unwrapped_coordinate,
        # ty: ignore[missing-union-attribute]
        near_branch.accepted_state.unwrapped_coordinate,
    )

    compiled = eqx.filter_jit(motor.evaluate)(kinematics, command, state)
    assert jnp.allclose(compiled.load.torque, evaluation.load.torque)
    assert compiled.evidence.valid


def test_pd_servo_saturates_and_reports_source_power() -> None:
    _, reference, graph = _prepared_mechanism()
    servo = RigidJointPDServoPlan(
        # ty: ignore[invalid-argument-type]
        [30],
        proportional_gain=10.0,
        derivative_gain=0.0,
        effort_limit=2.0,
    ).prepare(graph)
    state = servo.initialize_state(reference)
    kinematics = _moved(reference, body=3, angular_velocity=0.5)
    evaluation = servo.evaluate(kinematics, jnp.asarray([1.0]), jnp.asarray([0.0]), state)

    assert jnp.allclose(evaluation.effort, jnp.asarray([[2.0]]))
    assert evaluation.saturated[0, 0]
    assert jnp.allclose(evaluation.saturation_margin, jnp.asarray([[-8.0]]))
    assert jnp.allclose(evaluation.actuator_source_power, 1.0)
    assert evaluation.evidence.valid


def test_chart_and_nonfinite_failures_are_explicit_and_rollback_state() -> None:
    _, reference, graph = _prepared_mechanism()
    # ty: ignore[invalid-argument-type]
    motor = RigidJointEffortMotorPlan([30], effort_limit=2.0).prepare(graph)
    motor_state = motor.initialize_state(reference)
    unit_command = jnp.asarray([1.0])
    chart_failure = motor.evaluate(
        _moved(reference, body=3, angle=jnp.pi), unit_command, motor_state
    )

    assert chart_failure.chart_margin[0] <= motor.plan.chart_tolerance
    assert not chart_failure.evidence.chart_valid
    assert not chart_failure.successful
    # ty: ignore[missing-union-attribute]
    assert not chart_failure.candidate_state.chart_valid[0]
    assert jnp.array_equal(
        # ty: ignore[missing-union-attribute]
        chart_failure.accepted_state.unwrapped_coordinate,
        # ty: ignore[missing-union-attribute]
        motor_state.unwrapped_coordinate,
    )

    nonfinite_actuator = phx.discretization.RigidBodyKinematics(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity.at[3, 2].set(jnp.nan),
    )
    actuator_failure = motor.evaluate(nonfinite_actuator, unit_command, motor_state)
    assert not actuator_failure.evidence.finite
    assert jnp.array_equal(
        # ty: ignore[missing-union-attribute]
        actuator_failure.accepted_state.unwrapped_coordinate,
        # ty: ignore[missing-union-attribute]
        motor_state.unwrapped_coordinate,
    )

    damper = DissipativeRigidJointLawPlan(
        # ty: ignore[invalid-argument-type]
        [20],
        RigidJointCoordinate.BALL_ORIENTATION,
        jnp.eye(3),
    ).prepare(graph)
    nonfinite = phx.discretization.RigidBodyKinematics(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity.at[2, 2].set(jnp.nan),
    )
    failure = damper.evaluate(nonfinite)

    assert not failure.evidence.finite
    assert not failure.evidence.valid
    assert not failure.successful


def _prepared_slider() -> Any:
    body_ids = jnp.asarray([200, 201], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([3.0, 2.0]), ambient_dimension=3
    ).prepare()
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.stack((jnp.eye(3), jnp.eye(3))),
        fixed_mask=jnp.asarray([True, False]),
    ).prepare(particles)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    reference = bodies.kinematics(
        position,
        jnp.zeros_like(position),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2),
        jnp.zeros_like(position),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([40]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[1.0, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0]]),
        )
    ).prepare(bodies, reference)
    return reference, graph


def test_prismatic_axial_motor_applies_equal_opposite_axial_force() -> None:
    reference, graph = _prepared_slider()
    motor = RigidJointEffortMotorPlan(
        # ty: ignore[invalid-argument-type]
        [40],
        effort_limit=4.0,
        coordinate=RigidJointCoordinate.PRISMATIC_AXIAL,
    ).prepare(graph)
    displaced = phx.discretization.RigidBodyKinematics(
        reference.position.at[1, 0].add(0.25),
        reference.velocity.at[1, 0].set(-0.5),
        reference.orientation,
        reference.angular_velocity,
    )
    evaluation = motor.evaluate(displaced, jnp.asarray([6.0]))

    assert motor.initialize_state(reference) is None
    assert jnp.allclose(evaluation.coordinate, jnp.asarray([[0.25]]))
    assert jnp.allclose(evaluation.rate, jnp.asarray([[-0.5]]))
    assert jnp.allclose(evaluation.effort, jnp.asarray([[4.0]]))
    assert evaluation.saturated[0, 0]
    assert jnp.allclose(evaluation.load.force[1], jnp.asarray([4.0, 0.0, 0.0]))
    assert jnp.allclose(evaluation.load.force[0], jnp.asarray([-4.0, 0.0, 0.0]))
    assert jnp.allclose(evaluation.actuator_source_power, -2.0)
    assert evaluation.evidence.valid


def test_prismatic_axial_servo_tracks_runtime_targets() -> None:
    reference, graph = _prepared_slider()
    servo = RigidJointPDServoPlan(
        # ty: ignore[invalid-argument-type]
        [40],
        proportional_gain=10.0,
        derivative_gain=2.0,
        effort_limit=100.0,
        coordinate=RigidJointCoordinate.PRISMATIC_AXIAL,
    ).prepare(graph)
    moving = phx.discretization.RigidBodyKinematics(
        reference.position.at[1, 0].add(0.1),
        reference.velocity.at[1, 0].set(0.3),
        reference.orientation,
        reference.angular_velocity,
    )
    first = servo.evaluate(moving, jnp.asarray([0.5]), jnp.asarray([0.0]))
    second = servo.evaluate(moving, jnp.asarray([-0.5]), jnp.asarray([0.3]))

    assert jnp.allclose(first.effort, jnp.asarray([[10.0 * 0.4 - 2.0 * 0.3]]))
    assert jnp.allclose(second.effort, jnp.asarray([[10.0 * -0.6]]))
    assert first.evidence.valid and second.evidence.valid


@pytest.mark.strict_jax
def test_joint_friction_bounds_with_reaction_wrenches_and_implicit_diagonal_laws() -> (
    None
):
    body_ids = jnp.asarray([10, 11, 12], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 2.0, 1.5], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        (
            jnp.eye(3, dtype=jnp.float64),
            jnp.diag(jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.08, 0.12, 0.15], dtype=jnp.float64)),
        )
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        jnp.zeros((3, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)),
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([100, 101], dtype=jnp.int64),
            jnp.asarray([10, 11], dtype=jnp.int64),
            jnp.asarray([11, 12], dtype=jnp.int64),
            jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        10,
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([11, 12], dtype=jnp.int64),
    ).prepare(graph, reference)

    q = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    v = jnp.asarray([0.2, -0.3], dtype=jnp.float64)
    zero = jnp.zeros((2,), dtype=jnp.float64)
    gravity = jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # Static reaction wrenches drive load-dependent joint friction impulse bounds.
    wrenches = reduced_joint_reaction_wrenches(articulation, q, zero, zero, gravity)
    friction = JointFrictionPlan(
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([0.25, 0.15], dtype=jnp.float64),
        load_coefficient=jnp.asarray([0.1, 0.2], dtype=jnp.float64),
    ).prepare(articulation)
    lo, hi = friction.impulse_bounds(dt, wrenches)
    expected_tau0 = 0.25 + 0.1 * (
        jnp.linalg.norm(wrenches[0, :3]) + jnp.linalg.norm(wrenches[0, 3:])
    )
    expected_tau1 = 0.15 + 0.2 * (
        jnp.linalg.norm(wrenches[1, :3]) + jnp.linalg.norm(wrenches[1, 3:])
    )
    assert jnp.allclose(
        hi, dt * jnp.asarray([expected_tau0, expected_tau1]), rtol=1.0e-12
    )
    assert jnp.allclose(lo, -hi, rtol=1.0e-13)

    # Compose armature + implicit damping + stiff implicit PD into ABA diagonal augmentation!
    armature = JointArmaturePlan(
        jnp.asarray([0.05, 0.03], dtype=jnp.float64),
        joint_ids=jnp.asarray([100, 101], dtype=jnp.int64),
    ).prepare(articulation)
    damping = ScalarJointDampingPlan(
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([2.0, 1.5], dtype=jnp.float64),
        implicit=True,
    ).prepare(articulation)
    drives = ImplicitJointDrivePlan(
        jnp.asarray([100, 101], dtype=jnp.int64),
        stiffness=jnp.asarray([1.0e6, 5.0e5], dtype=jnp.float64),
        damping=jnp.asarray([20.0, 10.0], dtype=jnp.float64),
        mode="implicit-diagonal",
    ).prepare(articulation)

    drive_diag, drive_effort = drives.implicit_terms(
        q,
        v,
        jnp.asarray([0.1, -0.05], dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        dt,
    )
    total_diag = (
        armature.diagonal_augmentation(jnp.float64)
        + damping.diagonal_augmentation(dt)
        + drive_diag
    )
    mass = prepare_articulated_mass(articulation, q, diagonal_augmentation=total_diag)
    fwd = reduced_forward_dynamics(
        articulation, q, v, drive_effort, gravity, diagonal_augmentation=total_diag
    )
    dense_m = reduced_mass_matrix(
        articulation, q, diagonal_augmentation=total_diag
    ).matrix
    assert mass.successful and fwd.successful
    assert fwd.relative_inverse_forward_residual < 1.0e-11
    inv_probe = mass.apply_inverse(
        articulation, q, drive_effort, diagonal_augmentation=total_diag
    )
    assert inv_probe.successful
    assert jnp.allclose(
        inv_probe.value,
        jnp.linalg.solve(dense_m, drive_effort),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_box_constraint_rows_pure_target_bias_matches_implicit_pd_law() -> None:
    body_ids = jnp.asarray([10, 11, 12], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 2.0, 1.5], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        (
            jnp.eye(3, dtype=jnp.float64),
            jnp.diag(jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.08, 0.12, 0.15], dtype=jnp.float64)),
        )
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        jnp.zeros((3, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)),
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([100, 101], dtype=jnp.int64),
            jnp.asarray([10, 11], dtype=jnp.int64),
            jnp.asarray([11, 12], dtype=jnp.int64),
            jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        10,
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([11, 12], dtype=jnp.int64),
    ).prepare(graph, reference)

    ke = jnp.asarray([150.0, 80.0], dtype=jnp.float64)
    kd = jnp.asarray([12.0, 5.0], dtype=jnp.float64)
    drives = ImplicitJointDrivePlan(
        jnp.asarray([100, 101], dtype=jnp.int64),
        stiffness=ke,
        damping=kd,
        mode="box-constrained",
    ).prepare(articulation)

    q0 = jnp.asarray([0.25, -0.4], dtype=jnp.float64)
    v0_a = jnp.asarray([1.5, -2.0], dtype=jnp.float64)
    v0_b = jnp.asarray([-3.2, 4.7], dtype=jnp.float64)
    q_tgt = jnp.asarray([0.6, 0.1], dtype=jnp.float64)
    v_tgt = jnp.asarray([-0.3, 0.8], dtype=jnp.float64)
    h = jnp.asarray(0.02, dtype=jnp.float64)

    rows_a = drives.box_constraint_rows(q0, v0_a, q_tgt, v_tgt, h)
    rows_b = drives.box_constraint_rows(q0, v0_b, q_tgt, v_tgt, h)
    # Pure target bias must NOT bake in v0!
    expected_bias = -(ke * (q_tgt - q0) + kd * v_tgt) / (kd + h * ke)
    expected_compliance = 1.0 / (h * (kd + h * ke))
    assert jnp.allclose(rows_a.free_bias, expected_bias, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.allclose(rows_b.free_bias, expected_bias, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.allclose(
        rows_a.compliance, expected_compliance, rtol=1.0e-13, atol=1.0e-13
    )

    # Algebraic equivalence: solving (M^{-1} + diag(c)) p = -(v_free + free_bias) with
    # v_1 = v_free + M^{-1} p satisfies p == h * (ke*(q_tgt - q0 - h*v_1) + kd*(v_tgt - v_1))!
    M = reduced_mass_matrix(articulation, q0).matrix
    M_inv = jnp.linalg.inv(M)
    v_free = jnp.asarray([1.1, -0.9], dtype=jnp.float64)
    p = jnp.linalg.solve(
        M_inv + jnp.diag(rows_a.compliance), -(v_free + rows_a.free_bias)
    )
    v1 = v_free + M_inv @ p
    expected_p = h * (ke * (q_tgt - q0 - h * v1) + kd * (v_tgt - v1))
    assert jnp.allclose(v1 + rows_a.compliance * p + rows_a.free_bias, 0.0, atol=1.0e-13)
    assert jnp.allclose(p, expected_p, rtol=1.0e-12, atol=1.0e-12)
