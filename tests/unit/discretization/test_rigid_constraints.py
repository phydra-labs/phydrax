#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization.particle import quaternion_rotation_matrix
from phydrax.discretization.particle._rigid_body import RigidBodyGyroscopicMode
from phydrax.discretization.particle._rigid_constraint_rank import (
    RigidConstraintRankStatus,
)


def _quaternion_z(angle: Any) -> Any:
    return jnp.asarray([jnp.cos(0.5 * angle), 0.0, 0.0, jnp.sin(0.5 * angle)])


def _prepared_bodies(
    count: Any = 3, *, fixed_mask: Any = None, dimension: Any = 3
) -> Any:
    ids = jnp.arange(100, 100 + count, dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        ids,
        jnp.ones((count,)),
        ambient_dimension=dimension,
    ).prepare()
    inertia = (
        jnp.ones((count,))
        if dimension == 2
        else jnp.stack(tuple(jnp.eye(3) for _ in range(count)))
    )
    fixed = (
        jnp.zeros((count,), dtype="bool")
        if fixed_mask is None
        else jnp.asarray(fixed_mask)
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((count,), dtype=jnp.int32),
        inertia,
        fixed_mask=fixed,
    ).prepare(particles)
    return ids, bodies


def _reference(bodies: Any, position: Any) -> Any:
    position = jnp.asarray(position)
    if bodies.ambient_dimension == 2:
        orientation = jnp.zeros((bodies.capacity, 1))
        angular = jnp.zeros((bodies.capacity, 1))
    else:
        orientation = jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * bodies.capacity)
        angular = jnp.zeros_like(position)
    return bodies.kinematics(
        position,
        jnp.zeros_like(position),
        orientation,
        angular,
    )


def _constant_load(force: Any, torque: Any) -> Any:
    load = phx.discretization.RigidBodyLoad(jnp.asarray(force), jnp.asarray(torque))

    def evaluate(time: Any, kinematics: Any, args: Any) -> Any:
        del time, kinematics, args
        return load

    return evaluate


def test_joint_plan_validation_and_static_scope() -> None:
    with pytest.raises(ValueError, match="nonzero"):
        phx.discretization.HingeJointSetPlan(
            jnp.asarray([1]),
            jnp.asarray([100]),
            jnp.asarray([101]),
            jnp.zeros((1, 3)),
            jnp.zeros((1, 3)),
        )
    with pytest.raises(ValueError, match="globally unique"):
        phx.discretization.RigidJointGraphPlan(
            fixed=phx.discretization.FixedJointSetPlan(
                jnp.asarray([1]), jnp.asarray([100]), jnp.asarray([101])
            ),
            ball=phx.discretization.BallJointSetPlan(
                jnp.asarray([1]),
                jnp.asarray([100]),
                jnp.asarray([101]),
                jnp.zeros((1, 3)),
            ),
        )

    _, bodies_2d = _prepared_bodies(2, fixed_mask=[True, False], dimension=2)
    reference_2d = _reference(bodies_2d, [[0.0, 0.0], [1.0, 0.0]])
    graph = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([1]), jnp.asarray([100]), jnp.asarray([101])
        )
    )
    prepared_2d = graph.prepare(bodies_2d, reference_2d)
    assert prepared_2d.constraint_count == 3

    _, fixed_bodies = _prepared_bodies(2, fixed_mask=[True, True])
    fixed_reference = _reference(fixed_bodies, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="mobile endpoint"):
        graph.prepare(fixed_bodies, fixed_reference)

    _, one_mobile = _prepared_bodies(2, fixed_mask=[True, False])
    one_reference = _reference(one_mobile, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    overconstrained = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([2]), jnp.asarray([100]), jnp.asarray([101])
        ),
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([3]),
            jnp.asarray([100]),
            jnp.asarray([101]),
            jnp.asarray([[0.5, 0.0, 0.0]]),
        ),
    )
    with pytest.raises(ValueError, match="rows exceed"):
        overconstrained.prepare(one_mobile, one_reference)


def test_fixed_and_hinge_residuals_are_objective_and_preserve_hinge_spin() -> None:
    _, bodies = _prepared_bodies(3, fixed_mask=[True, False, False])
    reference = _reference(
        bodies,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )
    graph = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([10]), jnp.asarray([100]), jnp.asarray([101])
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([11]),
            jnp.asarray([101]),
            jnp.asarray([102]),
            jnp.asarray([[1.5, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        ),
    ).prepare(bodies, reference)
    assert (
        phx.discretization.rigid_joint_maximum_residual(graph.residuals(reference))
        < 1.0e-12
    )

    angle = jnp.asarray(0.4)
    quaternion = _quaternion_z(angle)
    cosine, sine = jnp.cos(angle), jnp.sin(angle)
    rotation = jnp.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    translation = jnp.asarray([0.3, -0.2, 0.7])
    transformed_position = reference.position @ rotation.T + translation
    transformed = bodies.kinematics(
        transformed_position,
        reference.velocity,
        jnp.broadcast_to(quaternion, reference.orientation.shape),
        reference.angular_velocity,
    )
    assert (
        phx.discretization.rigid_joint_maximum_residual(graph.residuals(transformed))
        < 1.0e-12
    )

    axial = transformed.orientation.at[2].set(_quaternion_z(angle + jnp.asarray(0.3)))
    axial_state = bodies.kinematics(
        transformed.position,
        transformed.velocity,
        axial,
        transformed.angular_velocity,
    )
    residuals = graph.residuals(axial_state)
    assert jnp.max(jnp.abs(residuals.hinge_axis)) < 1.0e-12
    assert jnp.min(graph.hinge_alignment(axial_state)) > 0.99


def test_fixed_joint_projects_pose_and_velocity_globally() -> None:
    _, bodies = _prepared_bodies(2, fixed_mask=[True, False])
    reference = _reference(bodies, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    graph = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([20]), jnp.asarray([100]), jnp.asarray([101])
        )
    )
    dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies, reference
    )
    perturbed_orientation = reference.orientation.at[1].set(_quaternion_z(0.05))
    state = dynamics.initialize_state(
        reference.position.at[1].add(jnp.asarray([0.03, -0.02, 0.01])),
        jnp.asarray([[0.0, 0.0, 0.0], [0.2, -0.1, 0.05]]),
        perturbed_orientation,
        jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]),
    )
    result = dynamics.step(state, jnp.asarray(0.0), jnp.asarray(1.0e-3))
    assert result.successful
    assert (
        result.evaluation.diagnostics.maximum_position_residual
        <= dynamics.solver.position_tolerance
    )
    assert (
        result.evaluation.diagnostics.maximum_velocity_residual
        <= dynamics.solver.velocity_tolerance
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.position[0], state.kinematics.position[0]
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.orientation[0], state.kinematics.orientation[0]
    )
    assert result.evaluation.diagnostics.quaternion_defect <= 1.0e-12


def test_empty_graph_matches_unconstrained_rigid_kdk() -> None:
    _, bodies = _prepared_bodies(2, fixed_mask=[False, False])
    reference = _reference(bodies, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    force = jnp.asarray([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
    torque = jnp.asarray([[0.0, 0.0, 0.5], [0.0, 0.2, 0.0]])
    load_function = _constant_load(force, torque)
    load = phx.discretization.RigidBodyLoad(force, torque)
    expected = phx.discretization.rigid_body_kick_drift_kick(
        bodies,
        reference,
        load,
        jnp.asarray(0.0),
        jnp.asarray(1.0e-3),
        load_function,
        None,
    )
    dynamics = phx.discretization.RigidConstraintDynamicsPlan(
        phx.discretization.RigidJointGraphPlan()
    ).prepare(
        bodies,
        reference,
        external_load=load_function,
        external_load_id="constant-load",
    )
    state = dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity,
    )
    result = dynamics.step(state, jnp.asarray(0.0), jnp.asarray(1.0e-3))
    assert result.successful
    assert jnp.allclose(
        result.accepted_state.kinematics.position, expected.kinematics.position
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.velocity, expected.kinematics.velocity
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.orientation, expected.kinematics.orientation
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.angular_velocity,
        expected.kinematics.angular_velocity,
    )


def test_ball_and_hinge_steps_are_jittable_and_certified() -> None:
    _, bodies = _prepared_bodies(3, fixed_mask=[True, False, False])
    reference = _reference(
        bodies,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )
    graph = phx.discretization.RigidJointGraphPlan(
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([30]),
            jnp.asarray([100]),
            jnp.asarray([101]),
            jnp.asarray([[0.5, 0.0, 0.0]]),
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([31]),
            jnp.asarray([101]),
            jnp.asarray([102]),
            jnp.asarray([[1.5, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        ),
    )

    def gravity(time: Any, kinematics: Any, args: Any) -> Any:
        del time, args
        return phx.discretization.RigidBodyLoad(
            jnp.broadcast_to(jnp.asarray([0.0, -9.81, 0.0]), kinematics.position.shape),
            jnp.zeros_like(kinematics.angular_velocity),
        )

    dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies,
        reference,
        external_load=gravity,
        external_load_id="gravity",
    )
    state = dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity.at[2, 2].set(0.2),
    )
    step = eqx.filter_jit(
        lambda current: dynamics.step(current, jnp.asarray(0.0), jnp.asarray(1.0e-3))
    )
    result = step(state)
    assert result.successful
    assert result.evaluation.diagnostics.maximum_position_residual < 1.0e-8
    assert result.evaluation.diagnostics.maximum_velocity_residual < 1.0e-8
    assert result.accepted_state.kinematics.angular_velocity[2, 2] != 0.0
    assert result.evaluation.diagnostics.velocity_projection_energy_increase < 1.0e-10


def test_invalid_step_and_nonfinite_load_roll_back_atomically() -> None:
    _, bodies = _prepared_bodies(2, fixed_mask=[True, False])
    reference = _reference(bodies, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    graph = phx.discretization.RigidJointGraphPlan()

    def bad_load(time: Any, kinematics: Any, args: Any) -> Any:
        del time, args
        return phx.discretization.RigidBodyLoad(
            jnp.full_like(kinematics.position, jnp.nan),
            jnp.zeros_like(kinematics.angular_velocity),
        )

    dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies,
        reference,
        external_load=bad_load,
        external_load_id="nonfinite-load",
    )
    state = dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity,
    )
    result = dynamics.step(state, jnp.asarray(0.0), jnp.asarray(1.0e-3))
    assert not result.successful
    assert jnp.allclose(
        result.accepted_state.kinematics.position, state.kinematics.position
    )
    assert int(result.rejection_reasons) & int(
        phx.discretization.RigidConstraintRejectionReason.INITIAL_LOAD
    )

    valid_dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies, reference
    )
    invalid_step = valid_dynamics.step(state, jnp.asarray(0.0), jnp.asarray(0.0))
    assert not invalid_step.successful
    assert jnp.allclose(
        invalid_step.accepted_state.kinematics.position, state.kinematics.position
    )
    assert int(invalid_step.rejection_reasons) & int(
        phx.discretization.RigidConstraintRejectionReason.INVALID_STEP
    )

    invalid_orientation_state = valid_dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation.at[1].set(jnp.zeros((4,))),
        reference.angular_velocity,
    )
    invalid_orientation = valid_dynamics.step(
        invalid_orientation_state,
        jnp.asarray(0.0),
        jnp.asarray(1.0e-3),
    )
    assert not invalid_orientation.successful
    assert int(invalid_orientation.rejection_reasons) & int(
        phx.discretization.RigidConstraintRejectionReason.INVALID_STATE
    )


def test_successful_constraint_step_has_implicit_load_derivative() -> None:
    _, bodies = _prepared_bodies(2, fixed_mask=[True, False])
    reference = _reference(bodies, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    graph = phx.discretization.RigidJointGraphPlan(
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([40]),
            jnp.asarray([100]),
            jnp.asarray([101]),
            jnp.asarray([[0.5, 0.0, 0.0]]),
        )
    )

    def parameterized_load(time: Any, kinematics: Any, vertical_force: Any) -> Any:
        del time
        return phx.discretization.RigidBodyLoad(
            jnp.asarray([[0.0, 0.0, 0.0], [0.0, vertical_force, 0.0]]),
            jnp.zeros_like(kinematics.angular_velocity),
        )

    dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies,
        reference,
        external_load=parameterized_load,
        external_load_id="vertical-force",
    )
    state = dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity,
    )

    def observable(vertical_force: Any) -> Any:
        result = dynamics.step(
            state,
            jnp.asarray(0.0),
            jnp.asarray(1.0e-3),
            vertical_force,
        )
        return result.candidate_state.kinematics.position[1, 1]

    value = observable(jnp.asarray(-1.0))
    derivative = jax.grad(observable)(jnp.asarray(-1.0))
    epsilon = jnp.asarray(1.0e-4)
    finite_difference = (
        observable(jnp.asarray(-1.0) + epsilon) - observable(jnp.asarray(-1.0) - epsilon)
    ) / (2.0 * epsilon)
    assert jnp.isfinite(value)
    assert derivative != 0.0
    assert jnp.allclose(derivative, finite_difference, rtol=1.0e-5, atol=1.0e-10)


def test_redundant_joint_rows_fail_rank_qualification() -> None:
    _, bodies = _prepared_bodies(3, fixed_mask=[True, False, False])
    reference = _reference(
        bodies,
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
    )
    graph = phx.discretization.RigidJointGraphPlan(
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([50, 51]),
            jnp.asarray([100, 100]),
            jnp.asarray([101, 101]),
            jnp.asarray([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        )
    )
    dynamics = phx.discretization.RigidConstraintDynamicsPlan(graph).prepare(
        bodies, reference
    )
    state = dynamics.initialize_state(
        reference.position,
        reference.velocity,
        reference.orientation,
        reference.angular_velocity,
    )
    result = dynamics.step(state, jnp.asarray(0.0), jnp.asarray(1.0e-3))
    assert not result.successful
    rank = result.evaluation.diagnostics.rank
    assert int(rank.status) == RigidConstraintRankStatus.RANK_DEFICIENT_MEASURED
    assert int(rank.rank_upper_bound) < graph.constraint_count
    assert int(rank.rank_lower_bound) == int(rank.rank_upper_bound)
    assert int(result.rejection_reasons) & int(
        phx.discretization.RigidConstraintRejectionReason.RANK_OR_CONDITION
    )
    assert jnp.allclose(
        result.accepted_state.kinematics.position, state.kinematics.position
    )


def test_rigid_body_drift_masks_fixed_body_orientation() -> None:
    _, bodies = _prepared_bodies(2, fixed_mask=[True, False], dimension=3)
    raw_kin = phx.discretization.RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.asarray([[2.0, -1.0, 0.5], [0.2, 0.0, 0.0]], dtype=jnp.float64),
        orientation=jnp.asarray(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        angular_velocity=jnp.asarray(
            [[3.0, -2.0, 1.5], [0.0, 0.0, 1.0]], dtype=jnp.float64
        ),
    )
    dt = jnp.asarray(0.1, dtype=jnp.float64)
    drifted_explicit = phx.discretization.rigid_body_drift(
        bodies, raw_kin, dt, symplectic_rotation=False
    )
    drifted_symplectic = phx.discretization.rigid_body_drift(
        bodies, raw_kin, dt, symplectic_rotation=True
    )
    np.testing.assert_allclose(
        drifted_explicit.position[0], raw_kin.position[0], atol=1.0e-15
    )
    np.testing.assert_allclose(
        drifted_explicit.orientation[0], raw_kin.orientation[0], atol=1.0e-15
    )
    np.testing.assert_allclose(
        drifted_symplectic.orientation[0], raw_kin.orientation[0], atol=1.0e-15
    )
    assert not bool(jnp.allclose(drifted_explicit.orientation[1], raw_kin.orientation[1]))
    assert not bool(
        jnp.allclose(drifted_symplectic.orientation[1], raw_kin.orientation[1])
    )

    # 2D fixed body orientation is also preserved even with nonzero raw angular velocity.
    _, bodies_2d = _prepared_bodies(2, fixed_mask=[True, False], dimension=2)
    raw_kin_2d = phx.discretization.RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.asarray([[1.5, -0.5], [0.2, 0.0]], dtype=jnp.float64),
        orientation=jnp.asarray([[0.3], [0.0]], dtype=jnp.float64),
        angular_velocity=jnp.asarray([[2.5], [1.0]], dtype=jnp.float64),
    )
    drifted_2d = phx.discretization.rigid_body_drift(bodies_2d, raw_kin_2d, dt)
    np.testing.assert_allclose(
        drifted_2d.position[0], raw_kin_2d.position[0], atol=1.0e-15
    )
    np.testing.assert_allclose(
        drifted_2d.orientation[0], raw_kin_2d.orientation[0], atol=1.0e-15
    )
    np.testing.assert_allclose(drifted_2d.orientation[1], [0.1], atol=1.0e-15)


def _torque_free_pair(
    inertia: Array, angular_velocity: Array
) -> tuple[
    phx.discretization.PreparedRigidBodySet,
    phx.discretization.RigidBodyKinematics,
    phx.discretization.RigidBodyLoad,
    Callable[
        [Array, phx.discretization.RigidBodyKinematics, object],
        phx.discretization.RigidBodyLoad,
    ],
]:
    ids = jnp.asarray([100, 101], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        ids,
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.stack((inertia, inertia), axis=0),
        fixed_mask=jnp.asarray([True, False], dtype=jnp.bool_),
    ).prepare(particles)

    q0 = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    kin0 = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        q0,
        jnp.stack((jnp.zeros((3,), dtype=jnp.float64), angular_velocity), axis=0),
    )
    zero_load = phx.discretization.RigidBodyLoad(
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )

    def zero_load_fn(
        time: Array, kinematics: phx.discretization.RigidBodyKinematics, args: object
    ) -> phx.discretization.RigidBodyLoad:
        del time, kinematics, args
        return zero_load

    return bodies, kin0, zero_load, zero_load_fn


def test_gyroscopic_modes_match_analytic_torque_free_precession() -> None:
    i_perp, i_par = 1.0, 2.5
    inertia_top = jnp.diag(jnp.asarray([i_perp, i_perp, i_par], dtype=jnp.float64))
    omega_body_0 = jnp.asarray([1.2, -0.5, 2.0], dtype=jnp.float64)
    bodies, kin0, zero_load, zero_load_fn = _torque_free_pair(inertia_top, omega_body_0)

    steps = 200
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)
    total_time = steps * float(dt)
    precession_rate = ((i_par - i_perp) / i_perp) * float(omega_body_0[2])
    cos_p = math.cos(precession_rate * total_time)
    sin_p = math.sin(precession_rate * total_time)
    expected_omega_body = np.array(
        [
            float(omega_body_0[0]) * cos_p - float(omega_body_0[1]) * sin_p,
            float(omega_body_0[0]) * sin_p + float(omega_body_0[1]) * cos_p,
            float(omega_body_0[2]),
        ],
        dtype=np.float64,
    )
    l_world_0 = np.asarray(inertia_top @ omega_body_0, dtype=np.float64)
    e0 = float(0.5 * jnp.dot(omega_body_0, inertia_top @ omega_body_0))

    def run_mode(
        mode: RigidBodyGyroscopicMode,
        *,
        step_dt: Array,
        n_steps: int,
        substeps: int = 1,
    ) -> tuple[phx.discretization.RigidBodyKinematics, Array]:
        def scan_step(
            carry: tuple[phx.discretization.RigidBodyKinematics, Array], _: None
        ) -> tuple[tuple[phx.discretization.RigidBodyKinematics, Array], Array]:
            kin, t = carry
            step_res = phx.discretization.rigid_body_kick_drift_kick(
                bodies,
                kin,
                zero_load,
                t,
                step_dt,
                zero_load_fn,
                None,
                gyroscopic_mode=mode,
                rotation_substeps=substeps,
            )
            return (step_res.kinematics, t + step_dt), step_res.successful

        (final_kin, _), oks = jax.lax.scan(
            scan_step,
            (kin0, jnp.asarray(0.0, dtype=jnp.float64)),
            None,
            length=n_steps,
        )
        return final_kin, jnp.all(oks)

    for mode in ("explicit", "cayley", "symplectic"):
        substeps = 2 if mode == "symplectic" else 1
        final_kin, all_ok = jax.jit(
            lambda m=mode, s=substeps: run_mode(m, step_dt=dt, n_steps=steps, substeps=s)
        )()
        assert bool(all_ok)
        # Fixed body remains stationary in every mode.
        np.testing.assert_allclose(final_kin.position[0], kin0.position[0], atol=1.0e-15)
        np.testing.assert_allclose(
            final_kin.orientation[0], kin0.orientation[0], atol=1.0e-15
        )
        np.testing.assert_allclose(final_kin.angular_velocity[0], 0.0, atol=1.0e-15)

        rot_f = quaternion_rotation_matrix(final_kin.orientation[1])
        omega_body_f = np.asarray(rot_f.T @ final_kin.angular_velocity[1])
        l_world_f = np.asarray(
            rot_f @ inertia_top @ rot_f.T @ final_kin.angular_velocity[1]
        )
        ef = float(
            0.5
            * jnp.dot(
                final_kin.angular_velocity[1],
                rot_f @ inertia_top @ rot_f.T @ final_kin.angular_velocity[1],
            )
        )
        # Matching exact analytic precession proves symplectic mode does not double-count -w x (I w).
        if mode == "explicit":
            np.testing.assert_allclose(
                omega_body_f, expected_omega_body, rtol=5.0e-3, atol=5.0e-3
            )
        elif mode == "symplectic":
            np.testing.assert_allclose(
                omega_body_f, expected_omega_body, rtol=2.0e-5, atol=2.0e-5
            )
            np.testing.assert_allclose(l_world_f, l_world_0, rtol=1.0e-11, atol=1.0e-11)
            assert abs(ef - e0) / e0 < 1.0e-6
        elif mode == "cayley":
            np.testing.assert_allclose(
                omega_body_f, expected_omega_body, rtol=1.0e-5, atol=1.0e-5
            )
            assert abs(ef - e0) / e0 < 1.0e-12


def test_cayley_preserves_energy_when_explicit_large_steps_are_unstable() -> None:
    inertia_tri = jnp.diag(jnp.asarray([1.0, 2.0, 3.5], dtype=jnp.float64))
    omega_large = jnp.asarray([0.6, 2.5, -0.8], dtype=jnp.float64)
    bodies_tri, kin_tri, zero_load, zero_load_fn = _torque_free_pair(
        inertia_tri, omega_large
    )
    e0_tri = float(0.5 * jnp.dot(omega_large, inertia_tri @ omega_large))
    large_dt = jnp.asarray(0.25, dtype=jnp.float64)

    def run_tri(mode: RigidBodyGyroscopicMode) -> tuple[Array, Array]:
        def scan_tri(
            carry: tuple[phx.discretization.RigidBodyKinematics, Array], _: None
        ) -> tuple[
            tuple[phx.discretization.RigidBodyKinematics, Array], tuple[Array, Array]
        ]:
            kin, t = carry
            step_res = phx.discretization.rigid_body_kick_drift_kick(
                bodies_tri,
                kin,
                zero_load,
                t,
                large_dt,
                zero_load_fn,
                None,
                gyroscopic_mode=mode,
            )
            rot = quaternion_rotation_matrix(step_res.kinematics.orientation[1])
            w = step_res.kinematics.angular_velocity[1]
            energy = 0.5 * jnp.dot(w, rot @ inertia_tri @ rot.T @ w)
            return (step_res.kinematics, t + large_dt), (energy, step_res.successful)

        _, (energies, oks) = jax.lax.scan(
            scan_tri,
            (kin_tri, jnp.asarray(0.0, dtype=jnp.float64)),
            None,
            length=120,
        )
        return energies, jnp.all(oks)

    energies_cayley, ok_cayley = jax.jit(lambda: run_tri("cayley"))()
    energies_explicit, _ = jax.jit(lambda: run_tri("explicit"))()
    assert bool(ok_cayley)
    assert float(jnp.max(jnp.abs(energies_cayley - e0_tri)) / e0_tri) < 1.0e-12
    assert (
        not bool(jnp.all(jnp.isfinite(energies_explicit)))
        or float(jnp.max(jnp.abs(energies_explicit - e0_tri)) / e0_tri) > 1.0
    )


def test_gyroscopic_modes_agree_for_planar_rotation() -> None:
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)
    _, bodies_2d = _prepared_bodies(2, fixed_mask=[True, False], dimension=2)
    ref_2d = _reference(bodies_2d, [[0.0, 0.0], [1.0, 0.0]])
    force_2d = jnp.asarray([[0.0, 0.0], [1.0, -0.5]], dtype=jnp.float64)
    torque_2d = jnp.asarray([[0.0], [0.4]], dtype=jnp.float64)
    load_2d = phx.discretization.RigidBodyLoad(force_2d, torque_2d)
    load_fn_2d = _constant_load(force_2d, torque_2d)
    res_2d_exp = phx.discretization.rigid_body_kick_drift_kick(
        bodies_2d,
        ref_2d,
        load_2d,
        jnp.asarray(0.0),
        dt,
        load_fn_2d,
        None,
        gyroscopic_mode="explicit",
    )
    res_2d_cay = phx.discretization.rigid_body_kick_drift_kick(
        bodies_2d,
        ref_2d,
        load_2d,
        jnp.asarray(0.0),
        dt,
        load_fn_2d,
        None,
        gyroscopic_mode="cayley",
    )
    res_2d_sym = phx.discretization.rigid_body_kick_drift_kick(
        bodies_2d,
        ref_2d,
        load_2d,
        jnp.asarray(0.0),
        dt,
        load_fn_2d,
        None,
        gyroscopic_mode="symplectic",
    )
    np.testing.assert_allclose(
        res_2d_cay.kinematics.angular_velocity,
        res_2d_exp.kinematics.angular_velocity,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(
        res_2d_sym.kinematics.angular_velocity,
        res_2d_exp.kinematics.angular_velocity,
        atol=1.0e-15,
    )


def test_gyroscopic_step_refuses_invalid_time_and_rotation_policy() -> None:
    inertia = jnp.diag(jnp.asarray([1.0, 1.0, 2.5], dtype=jnp.float64))
    omega = jnp.asarray([1.2, -0.5, 2.0], dtype=jnp.float64)
    bodies, kin0, zero_load, zero_load_fn = _torque_free_pair(inertia, omega)
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)
    bad_step = phx.discretization.rigid_body_kick_drift_kick(
        bodies,
        kin0,
        zero_load,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(-0.01, dtype=jnp.float64),
        zero_load_fn,
        None,
        gyroscopic_mode="cayley",
    )
    assert not bool(bad_step.successful)

    # Invalid selector and invalid rotation_substeps raise ValueError.
    with pytest.raises(ValueError, match="gyroscopic_mode"):
        phx.discretization.rigid_body_kick_drift_kick(
            bodies,
            kin0,
            zero_load,
            jnp.asarray(0.0, dtype=jnp.float64),
            dt,
            zero_load_fn,
            None,
            gyroscopic_mode="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="rotation_substeps"):
        phx.discretization.rigid_body_kick_drift_kick(
            bodies,
            kin0,
            zero_load,
            jnp.asarray(0.0, dtype=jnp.float64),
            dt,
            zero_load_fn,
            None,
            gyroscopic_mode="symplectic",
            rotation_substeps=0,
        )
