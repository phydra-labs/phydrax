#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.particle._articulated_mass import (
    ArticulatedMassPolicy,
    ArticulatedMassStatus,
    PreparedArticulatedMass,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
    ReducedArticulationState,
)
from phydrax.discretization.particle._reduced_dynamics import (
    reduced_bias_terms,
    reduced_energy,
    reduced_forward_dynamics,
    reduced_inverse_dynamics,
    reduced_joint_reaction_wrenches,
    reduced_mass_matrix,
    reduced_semi_implicit_velocity_euler_step,
    ReducedDynamicsStatus,
    ReducedSemiImplicitVelocityEulerStepPolicy,
)
from phydrax.discretization.particle._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyLoad,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joints import (
    BallJointSetPlan,
    D6JointSetPlan,
    FixedJointSetPlan,
    HingeJointSetPlan,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)
from phydrax.discretization.particle._rigid_parameters import (
    RigidInertialParameterization,
)


def _single_axis_articulation(kind: str) -> Any:
    body_ids = jnp.asarray([10, 11], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 2.0]),
        ambient_dimension=3,
    ).prepare()
    inertia = jnp.stack(
        (
            jnp.eye(3),
            jnp.diag(jnp.asarray([1.0, 1.0, 3.0])),
        )
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        inertia,
        fixed_mask=jnp.asarray([True, False]),
    ).prepare(particles)
    position = (
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        if kind == "hinge"
        else jnp.zeros((2, 3))
    )
    reference = bodies.kinematics(
        position,
        jnp.zeros((2, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2),
        jnp.zeros((2, 3)),
    )
    if kind == "hinge":
        joint = HingeJointSetPlan(
            jnp.asarray([20]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        )
        graph = RigidJointGraphPlan(hinge=joint).prepare(bodies, reference)
    else:
        joint = PrismaticJointSetPlan(
            jnp.asarray([20]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0]]),
        )
        graph = RigidJointGraphPlan(prismatic=joint).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        10,
        jnp.asarray([20]),
        jnp.asarray([10]),
        jnp.asarray([11]),
    ).prepare(graph, reference)
    return articulation


def test_single_hinge_has_analytic_mass_gravity_and_acceleration() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.0])
    v = jnp.asarray([0.0])
    gravity = jnp.asarray([0.0, -9.81, 0.0])

    mass = reduced_mass_matrix(articulation, q)
    bias = reduced_bias_terms(articulation, q, v, gravity)
    forward = reduced_forward_dynamics(articulation, q, v, jnp.asarray([0.0]), gravity)

    assert mass.successful
    assert mass.positive_definite
    assert jnp.allclose(mass.matrix, mass.matrix.T, atol=1.0e-7)
    assert jnp.allclose(mass.matrix, jnp.asarray([[5.0]]), rtol=2.0e-6)
    assert jnp.allclose(mass.operator.mv(jnp.asarray([2.0])), jnp.asarray([10.0]))
    assert bias.successful
    assert jnp.allclose(bias.velocity, 0.0, atol=1.0e-7)
    assert jnp.allclose(bias.gravity, jnp.asarray([19.62]), rtol=2.0e-6)
    assert forward.successful
    assert jnp.allclose(forward.acceleration, jnp.asarray([-19.62 / 5.0]), rtol=2.0e-5)


def test_single_prismatic_has_analytic_mass_gravity_and_acceleration() -> None:
    articulation = _single_axis_articulation("prismatic")
    q = jnp.asarray([0.0])
    v = jnp.asarray([0.0])
    gravity = jnp.asarray([-9.81, 0.0, 0.0])

    mass = reduced_mass_matrix(articulation, q)
    bias = reduced_bias_terms(articulation, q, v, gravity)
    forward = reduced_forward_dynamics(articulation, q, v, jnp.asarray([0.0]), gravity)

    assert mass.successful
    assert jnp.allclose(mass.matrix, jnp.asarray([[2.0]]), rtol=2.0e-6)
    assert jnp.allclose(bias.gravity, jnp.asarray([19.62]), rtol=2.0e-6)
    assert forward.successful
    assert jnp.allclose(forward.acceleration, jnp.asarray([-9.81]), rtol=2.0e-5)


def test_inverse_then_forward_dynamics_round_trips_with_residual_evidence() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.31])
    v = jnp.asarray([0.47])
    acceleration = jnp.asarray([-0.73])
    gravity = jnp.asarray([0.0, -9.81, 0.0])

    inverse = reduced_inverse_dynamics(articulation, q, v, acceleration, gravity)
    forward = reduced_forward_dynamics(
        articulation, q, v, inverse.generalized_effort, gravity
    )

    assert inverse.successful
    assert forward.successful
    assert jnp.allclose(forward.acceleration, acceleration, rtol=2.0e-5, atol=2.0e-6)
    assert forward.relative_inverse_forward_residual <= 1.0e-6


def test_external_body_load_pullback_preserves_power() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.0])
    v = jnp.asarray([0.5])
    zero = jnp.asarray([0.0, 0.0, 0.0])
    load = RigidBodyLoad(
        jnp.asarray([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    )

    inverse = reduced_inverse_dynamics(
        articulation,
        q,
        v,
        jnp.asarray([0.0]),
        zero,
        external_load=load,
    )

    assert inverse.successful
    assert jnp.allclose(inverse.external_effort, jnp.asarray([3.0]))
    assert jnp.abs(inverse.external_power_residual) <= 1.0e-7


def test_zero_force_velocity_euler_step_reports_and_respects_energy_bound() -> None:
    articulation = _single_axis_articulation("hinge")
    state = ReducedArticulationState(jnp.asarray([0.2]), jnp.asarray([0.3]))
    zero_gravity = jnp.zeros((3,))
    initial = reduced_energy(
        articulation, state.configuration, state.velocity, zero_gravity
    )
    result = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        jnp.asarray([0.0]),
        zero_gravity,
        jnp.asarray(1.0e-2),
    )
    accepted = reduced_energy(
        articulation,
        result.accepted_state.configuration,
        result.accepted_state.velocity,
        zero_gravity,
    )

    assert result.successful
    assert jnp.abs(result.diagnostics.energy_defect) <= (
        result.diagnostics.allowed_energy_defect
    )
    assert jnp.allclose(accepted.total, initial.total, rtol=2.0e-6)
    assert jnp.allclose(
        result.accepted_state.configuration, result.candidate_state.configuration
    )


def test_failed_step_rolls_back_candidate_state() -> None:
    articulation = _single_axis_articulation("prismatic")
    state = ReducedArticulationState(jnp.asarray([0.2]), jnp.asarray([0.3]))
    result = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        jnp.asarray([1.0]),
        jnp.zeros((3,)),
        jnp.asarray(0.2),
        policy=ReducedSemiImplicitVelocityEulerStepPolicy(maximum_step_size=0.1),
    )

    assert not result.successful
    assert result.status == int(ReducedDynamicsStatus.STEP_SIZE_REJECTED)
    assert jnp.allclose(result.accepted_state.configuration, state.configuration)
    assert jnp.allclose(result.accepted_state.velocity, state.velocity)
    assert not jnp.allclose(result.candidate_state.configuration, state.configuration)

    nonfinite = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        jnp.asarray([jnp.nan]),
        jnp.zeros((3,)),
        jnp.asarray(1.0e-2),
    )
    assert not nonfinite.successful
    assert nonfinite.status == int(ReducedDynamicsStatus.NONFINITE_INPUT)
    assert jnp.allclose(nonfinite.accepted_state.configuration, state.configuration)
    assert jnp.allclose(nonfinite.accepted_state.velocity, state.velocity)


def test_rebased_nonzero_com_energy_matches_maximal_com_evaluation() -> None:
    source_articulation = _single_axis_articulation("hinge")
    baseline = source_articulation.graph.bodies
    source = RigidBodySetPlan(
        baseline.material_ids,
        jnp.stack(
            (
                jnp.eye(3),
                jnp.diag(jnp.asarray([1.0, 1.2, 1.5])),
            )
        ),
        fixed_mask=baseline.fixed_mask,
    ).prepare(baseline.particles)
    source_reference = source.kinematics(
        jnp.asarray([[1.0, -0.5, 0.2], [2.0, -0.5, 0.2]]),
        jnp.zeros((2, 3)),
        jnp.asarray(
            [
                [0.9238795325, 0.0, 0.3826834324, 0.0],
                [0.9238795325, 0.0, 0.3826834324, 0.0],
            ]
        ),
        jnp.zeros((2, 3)),
    )
    offsets = jnp.asarray([[0.1, -0.2, 0.05], [-0.25, 0.15, 0.3]])
    parameterization = RigidInertialParameterization(source)
    realization = parameterization.realize(parameterization.inverse(offsets))
    target = realization.rigid_body_plan.prepare(realization.particle_plan.prepare())
    target_reference = realization.reference_frame_rebase.rebase_kinematics(
        source_reference, source, target
    )
    graph = source_articulation.graph.plan.prepare(target, target_reference)
    articulation = source_articulation.plan.prepare(graph, target_reference)
    configuration = jnp.asarray([0.37])
    velocity = jnp.asarray([-0.61])

    reduced = reduced_energy(articulation, configuration, velocity, jnp.zeros((3,)))
    kinematics = articulation.forward_kinematics(configuration, velocity).bodies
    rotation = quaternion_rotation_matrix(kinematics.orientation)
    world_inertia = (
        rotation @ target.mass_properties.inertia_com @ jnp.swapaxes(rotation, -1, -2)
    )
    angular_momentum = (world_inertia @ kinematics.angular_velocity[..., None])[..., 0]
    maximal_kinetic = 0.5 * jnp.sum(
        target.mass_properties.masses
        * jnp.sum(kinematics.velocity * kinematics.velocity, axis=-1)
    ) + 0.5 * jnp.sum(kinematics.angular_velocity * angular_momentum)

    assert reduced.successful
    assert jnp.allclose(reduced.kinetic, maximal_kinetic, rtol=2.0e-6)


def test_forward_dynamics_reuses_its_bound_articulated_mass() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.37])
    v = jnp.asarray([-0.61])
    effort = jnp.asarray([0.8])
    gravity = jnp.asarray([0.0, -9.81, 0.0])

    forward = reduced_forward_dynamics(articulation, q, v, effort, gravity)
    bias = reduced_bias_terms(articulation, q, v, gravity)
    mass = forward.mass
    response = mass.apply_inverse(articulation, q, effort - bias.total)

    assert forward.successful
    assert isinstance(mass, PreparedArticulatedMass)
    assert mass.is_current(articulation, q)
    assert response.successful
    assert jnp.allclose(response.value, forward.acceleration, rtol=1.0e-12)
    assert jnp.allclose(forward.minimum_articulated_inertia, 5.0, rtol=1.0e-12)
    stale = mass.apply_inverse(articulation, q + 0.1, effort)
    assert stale.status == int(ArticulatedMassStatus.STALE_BINDING)
    step = reduced_semi_implicit_velocity_euler_step(
        articulation,
        ReducedArticulationState(q, v),
        effort,
        gravity,
        jnp.asarray(1.0e-3),
    )
    assert step.dynamics.mass.is_current(articulation, q)


def test_forward_dynamics_compiles_with_closed_over_articulation() -> None:
    articulation = _single_axis_articulation("prismatic")
    gravity = jnp.asarray([-9.81, 0.0, 0.0])

    def acceleration(point: jax.Array, rate: jax.Array) -> jax.Array:
        return reduced_forward_dynamics(
            articulation, point, rate, jnp.zeros((1,)), gravity
        ).acceleration

    compiled = jax.jit(acceleration)(jnp.asarray([0.2]), jnp.asarray([0.1]))
    assert jnp.allclose(compiled, jnp.asarray([-9.81]), rtol=1.0e-12)


def test_forward_dynamics_keeps_legacy_pivot_acceptance_without_mass_policy() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.2])
    v = jnp.asarray([0.1])
    effort = jnp.asarray([0.5])
    zero_gravity = jnp.zeros((3,))
    strict = ArticulatedMassPolicy(relative_pivot_tolerance=1.5)

    legacy = reduced_forward_dynamics(articulation, q, v, effort, zero_gravity)
    explicit = reduced_forward_dynamics(
        articulation, q, v, effort, zero_gravity, mass_policy=strict
    )
    step = reduced_semi_implicit_velocity_euler_step(
        articulation,
        ReducedArticulationState(q, v),
        effort,
        zero_gravity,
        jnp.asarray(1.0e-3),
        mass_policy=strict,
    )

    assert legacy.successful
    assert legacy.mass.successful
    assert not explicit.successful
    assert explicit.status == int(ReducedDynamicsStatus.MASS_NOT_POSITIVE_DEFINITE)
    assert explicit.mass.status == int(ArticulatedMassStatus.PIVOT_NOT_POSITIVE)
    assert jnp.all(explicit.acceleration == 0.0)
    assert not step.successful
    assert jnp.allclose(step.accepted_state.configuration, q)


_BRANCHED_BODY_IDS = (100, 101, 102, 103, 104)
_BRANCHED_POSITIONS = (
    (0.0, 0.0, 0.0),
    (0.4, 0.0, 0.1),
    (0.8, 0.3, 0.1),
    (0.4, -0.5, 0.2),
    (0.6, -0.9, 0.0),
)
_BRANCHED_ORIENTATIONS = (
    (1.0, 0.0, 0.0, 0.0),
    (0.95, 0.1, 0.2, 0.05),
    (1.0, 0.0, 0.0, 0.0),
    (0.9, 0.0, 0.3, 0.3),
    (0.97, -0.1, 0.0, 0.2),
)


def _branched_articulation() -> Any:
    """Root, hinge 31 with a prismatic 32 branch and a hinge 33 → fixed 34 branch."""

    body_ids = jnp.asarray(_BRANCHED_BODY_IDS, dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 1.3, 0.7, 0.9, 0.5]), ambient_dimension=3
    ).prepare()
    inertia = np.stack(
        [
            np.asarray([[a, d, 0.0], [d, b, 0.5 * d], [0.0, 0.5 * d, c]])
            for a, b, c, d in (
                (0.2, 0.25, 0.3, 0.02),
                (0.1, 0.12, 0.09, 0.01),
                (0.05, 0.04, 0.06, 0.005),
                (0.08, 0.1, 0.07, -0.01),
                (0.03, 0.02, 0.025, 0.003),
            )
        ]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((5,), dtype=jnp.int32),
        jnp.asarray(inertia),
        fixed_mask=jnp.asarray([True, False, False, False, False]),
    ).prepare(particles)
    quaternions = np.asarray(_BRANCHED_ORIENTATIONS)
    reference = bodies.kinematics(
        jnp.asarray(_BRANCHED_POSITIONS),
        jnp.zeros((5, 3)),
        jnp.asarray(quaternions / np.linalg.norm(quaternions, axis=-1, keepdims=True)),
        jnp.zeros((5, 3)),
    )
    hinge_axes = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.5, 0.0]])
    prismatic_axis = np.asarray([[0.3, 1.0, 0.2]])
    graph = RigidJointGraphPlan(
        fixed=FixedJointSetPlan(
            jnp.asarray([34]), jnp.asarray([103]), jnp.asarray([104])
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([31, 33]),
            jnp.asarray([100, 101]),
            jnp.asarray([101, 103]),
            jnp.asarray([[0.1, 0.0, 0.05], [0.4, -0.2, 0.15]]),
            jnp.asarray(hinge_axes / np.linalg.norm(hinge_axes, axis=-1, keepdims=True)),
        ),
        prismatic=PrismaticJointSetPlan(
            jnp.asarray([32]),
            jnp.asarray([101]),
            jnp.asarray([102]),
            jnp.asarray([[0.8, 0.3, 0.1]]),
            jnp.asarray(prismatic_axis / np.linalg.norm(prismatic_axis)),
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        100,
        jnp.asarray([31, 32, 33, 34]),
        jnp.asarray([100, 101, 101, 103]),
        jnp.asarray([101, 102, 103, 104]),
    ).prepare(graph, reference)


def _fixed_only_articulation() -> Any:
    body_ids = jnp.asarray([5, 6], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 2.0]), ambient_dimension=3
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.zeros((2,), dtype=jnp.int32),
        jnp.broadcast_to(jnp.eye(3), (2, 3, 3)),
        fixed_mask=jnp.asarray([True, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        jnp.zeros((2, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]] * 2),
        jnp.zeros((2, 3)),
    )
    graph = RigidJointGraphPlan(
        fixed=FixedJointSetPlan(jnp.asarray([8]), body_ids[:1], body_ids[1:])
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        5, jnp.asarray([8]), jnp.asarray([5]), jnp.asarray([6])
    ).prepare(graph, reference)


_BRANCHED_Q = jnp.asarray([0.41, -0.23, 0.77])
_BRANCHED_V = jnp.asarray([-0.6, 0.35, 1.1])
_BRANCHED_A = jnp.asarray([0.9, -1.4, 0.25])
_BRANCHED_GRAVITY = jnp.asarray([0.3, -9.81, 1.2])


def _branched_load() -> RigidBodyLoad:
    return RigidBodyLoad(
        jnp.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.4, -1.1, 0.3],
                [0.0, 0.0, 0.0],
                [-0.7, 0.2, 0.9],
            ]
        ),
        jnp.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, -0.2],
                [0.0, 0.0, 0.0],
                [0.3, 0.5, -0.4],
                [0.0, 0.0, 0.0],
            ]
        ),
    )


def _lagrangian_references(
    articulation: Any, q: jax.Array, v: jax.Array, gravity: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Independent ``M``, ``c`` and ``g`` from the energy Lagrangian, not RNEA."""

    zero_gravity = jnp.zeros((3,))

    def kinetic(point: jax.Array, rate: jax.Array) -> jax.Array:
        return reduced_energy(articulation, point, rate, zero_gravity).kinetic

    def potential(point: jax.Array) -> jax.Array:
        return reduced_energy(articulation, point, jnp.zeros_like(v), gravity).potential

    momentum = jax.grad(kinetic, argnums=1)
    mass = jax.jacfwd(momentum, argnums=1)(q, v)
    bias = jax.jacfwd(momentum, argnums=0)(q, v) @ v - jax.grad(kinetic)(q, v)
    return mass, bias, jax.grad(potential)(q)


def _external_reference(
    articulation: Any, q: jax.Array, load: RigidBodyLoad
) -> jax.Array:
    jacobian = jax.jacfwd(lambda rate: articulation.body_velocity_action(q, rate))(
        jnp.zeros((articulation.nv,))
    )
    wrench = jnp.concatenate((load.force, load.torque), axis=-1)
    return jnp.einsum("bkn,bk->n", jacobian, wrench)


def test_branched_inverse_dynamics_columns_match_lagrangian_references() -> None:
    articulation = _branched_articulation()
    q, v, a = _BRANCHED_Q, _BRANCHED_V, _BRANCHED_A
    gravity = _BRANCHED_GRAVITY
    load = _branched_load()
    mass, bias, generalized_gravity = _lagrangian_references(articulation, q, v, gravity)
    external = _external_reference(articulation, q, load)

    inverse = reduced_inverse_dynamics(articulation, q, v, a, gravity, external_load=load)
    terms = reduced_bias_terms(articulation, q, v, gravity)

    assert articulation.nv == 3
    assert inverse.successful
    assert inverse.status == int(ReducedDynamicsStatus.SUCCESS)
    assert inverse.external_duality.valid
    assert jnp.abs(inverse.external_power_residual) <= 1.0e-12
    assert inverse.decomposition_residual <= 1.0e-12
    assert jnp.allclose(inverse.mass_effort, mass @ a, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(inverse.bias_effort, bias, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(
        inverse.gravity_effort, generalized_gravity, rtol=1.0e-10, atol=1.0e-10
    )
    assert jnp.allclose(inverse.external_effort, external, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(
        inverse.generalized_effort,
        mass @ a + bias + generalized_gravity - external,
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert terms.successful
    assert jnp.allclose(terms.velocity, bias, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(terms.gravity, generalized_gravity, rtol=1.0e-10, atol=1.0e-10)
    assert jnp.allclose(terms.velocity, inverse.bias_effort, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(terms.gravity, inverse.gravity_effort, rtol=1.0e-12, atol=1.0e-12)

    effort = jnp.asarray([0.8, -0.3, 0.45])
    forward = reduced_forward_dynamics(
        articulation, q, v, effort, gravity, external_load=load
    )
    expected = jnp.linalg.solve(mass, effort + external - bias - generalized_gravity)
    assert forward.successful
    assert jnp.allclose(forward.acceleration, expected, rtol=1.0e-10, atol=1.0e-10)
    assert forward.relative_inverse_forward_residual <= 1.0e-12
    assert jnp.allclose(forward.reconstructed_effort, effort, rtol=1.0e-10, atol=1.0e-10)


def test_branched_inverse_dynamics_derivatives_compile_and_batch() -> None:
    articulation = _branched_articulation()
    q, v, a = _BRANCHED_Q, _BRANCHED_V, _BRANCHED_A
    gravity = _BRANCHED_GRAVITY
    load = _branched_load()
    mass, _, _ = _lagrangian_references(articulation, q, v, gravity)

    def candidate(point: jax.Array, rate: jax.Array, change: jax.Array) -> jax.Array:
        return reduced_inverse_dynamics(
            articulation, point, rate, change, gravity, external_load=load
        ).candidate_effort

    def gravity_effort(point: jax.Array) -> jax.Array:
        return reduced_inverse_dynamics(articulation, point, v, a, gravity).gravity_effort

    def potential(point: jax.Array) -> jax.Array:
        return reduced_energy(articulation, point, jnp.zeros_like(v), gravity).potential

    stiffness = jax.hessian(potential)(q)
    assert jnp.allclose(
        jax.jacrev(candidate, argnums=2)(q, v, a), mass, rtol=1.0e-10, atol=1.0e-10
    )
    assert jnp.allclose(
        jax.jacfwd(candidate, argnums=2)(q, v, a), mass, rtol=1.0e-10, atol=1.0e-10
    )
    assert jnp.allclose(
        jax.jacfwd(gravity_effort)(q), stiffness, rtol=1.0e-9, atol=1.0e-9
    )
    assert jnp.allclose(
        jax.jacrev(gravity_effort)(q), stiffness, rtol=1.0e-9, atol=1.0e-9
    )
    forward_q = jax.jacfwd(candidate, argnums=0)(q, v, a)
    reverse_q = jax.jacrev(candidate, argnums=0)(q, v, a)
    forward_v = jax.jacfwd(candidate, argnums=1)(q, v, a)
    reverse_v = jax.jacrev(candidate, argnums=1)(q, v, a)
    assert jnp.all(jnp.isfinite(forward_q)) and jnp.all(jnp.isfinite(forward_v))
    assert jnp.allclose(forward_q, reverse_q, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(forward_v, reverse_v, rtol=1.0e-12, atol=1.0e-12)

    compiled = jax.jit(candidate)(q, v, a)
    assert jnp.allclose(compiled, candidate(q, v, a), rtol=1.0e-12, atol=1.0e-12)
    points = jnp.stack((q, q + 0.2, q - 0.35))
    batched = jax.vmap(candidate, in_axes=(0, None, None))(points, v, a)
    looped = jnp.stack([candidate(point, v, a) for point in points])
    assert jnp.allclose(batched, looped, rtol=1.0e-12, atol=1.0e-12)


def test_inverse_dynamics_columns_stay_independent_under_nonfinite_velocity() -> None:
    articulation = _branched_articulation()
    q, v, a = _BRANCHED_Q, _BRANCHED_V, _BRANCHED_A
    gravity = _BRANCHED_GRAVITY
    finite = reduced_inverse_dynamics(articulation, q, v, a, gravity)
    dof_joint_ids = np.asarray(articulation.joint_ids)[
        np.asarray(articulation.dof_joint_indices)
    ]
    root_dof = int(np.flatnonzero(dof_joint_ids == 31)[0])
    nonfinite_v = v.at[root_dof].set(jnp.nan)

    inverse = reduced_inverse_dynamics(articulation, q, nonfinite_v, a, gravity)

    assert not inverse.successful
    assert inverse.status == int(ReducedDynamicsStatus.NONFINITE_INPUT)
    assert jnp.all(inverse.generalized_effort == 0.0)
    assert jnp.array_equal(inverse.mass_effort, finite.mass_effort)
    assert jnp.array_equal(inverse.gravity_effort, finite.gravity_effort)
    assert jnp.all(jnp.isnan(inverse.bias_effort))
    assert jnp.all(jnp.isnan(inverse.candidate_effort))


def test_nonfinite_velocity_keeps_configuration_bound_mass_usable() -> None:
    articulation = _single_axis_articulation("hinge")
    q = jnp.asarray([0.3], dtype=jnp.float64)
    result = reduced_forward_dynamics(
        articulation,
        q,
        jnp.asarray([jnp.nan], dtype=jnp.float64),
        jnp.zeros((1,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
    )

    assert not result.successful
    assert result.status == int(ReducedDynamicsStatus.NONFINITE_INPUT)
    assert result.mass.successful
    response = result.mass.apply_inverse(
        articulation, q, jnp.asarray([2.5], dtype=jnp.float64)
    )
    assert response.successful
    # The axis inertia is I_zz + mass * radius**2 = 3 + 2.
    np.testing.assert_allclose(response.value, [0.5], rtol=1.0e-12, atol=1.0e-12)


def test_zero_rate_mass_preparation_rejects_nonfinite_reference_pose() -> None:
    articulation = _single_axis_articulation("hinge")
    invalid = eqx.tree_at(
        lambda value: value.reference_orientation,
        articulation,
        articulation.reference_orientation.at[articulation.root_index, 0].set(jnp.nan),
    )
    zero = jnp.zeros((1,), dtype=jnp.float64)
    result = reduced_forward_dynamics(
        invalid, zero, zero, zero, jnp.zeros((3,), dtype=jnp.float64)
    )

    assert not result.successful
    assert not result.mass.successful
    assert not result.mass.evidence.factor_finite


def test_nonfinite_inertia_propagates_through_zero_motion_columns() -> None:
    articulation = _branched_articulation()
    leaf = articulation.graph.bodies.mass_properties.inertia_com
    infinite = eqx.tree_at(
        lambda value: value.graph.bodies.mass_properties.inertia_com,
        articulation,
        leaf.at[4].set(jnp.full((3, 3), jnp.inf)),
    )
    zero = jnp.zeros((3,))
    dof_joint_ids = np.asarray(infinite.joint_ids)[np.asarray(infinite.dof_joint_indices)]
    ancestor = np.isin(dof_joint_ids, (31, 33))

    inverse = reduced_inverse_dynamics(infinite, _BRANCHED_Q, zero, zero, zero)
    terms = reduced_bias_terms(infinite, _BRANCHED_Q, zero, zero)

    assert not inverse.successful
    assert inverse.status == int(ReducedDynamicsStatus.NONFINITE_OUTPUT)
    assert jnp.all(inverse.generalized_effort == 0.0)
    for component in (
        inverse.mass_effort,
        inverse.bias_effort,
        inverse.gravity_effort,
        inverse.candidate_effort,
    ):
        assert jnp.all(jnp.isnan(component[ancestor]))
        assert jnp.all(jnp.isfinite(component[~ancestor]))
    assert not terms.successful
    assert terms.status == int(ReducedDynamicsStatus.NONFINITE_OUTPUT)


def test_zero_dof_inverse_bias_and_forward_dynamics_are_exact() -> None:
    articulation = _fixed_only_articulation()
    empty = jnp.zeros((0,))
    gravity = jnp.asarray([0.0, -9.81, 0.0])

    inverse = reduced_inverse_dynamics(articulation, empty, empty, empty, gravity)
    terms = reduced_bias_terms(articulation, empty, empty, gravity)
    forward = reduced_forward_dynamics(articulation, empty, empty, empty, gravity)

    assert articulation.nv == 0
    assert inverse.successful and terms.successful and forward.successful
    assert inverse.candidate_effort.shape == (0,)
    assert inverse.mass_effort.shape == (0,)
    assert terms.total.shape == (0,)
    assert forward.acceleration.shape == (0,)
    assert inverse.decomposition_residual == 0.0


def _single_floating_body() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([42], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids, jnp.asarray([2.5], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    inertia = jnp.diag(jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64))[None]
    bodies = RigidBodySetPlan(
        jnp.zeros((1,), dtype=jnp.int32),
        inertia,
        fixed_mask=jnp.asarray([False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray([[0.2, -0.3, 1.5]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan().prepare(bodies, reference)
    return ReducedArticulationPlan(
        42,
        jnp.zeros((0,), dtype=jnp.int64),
        jnp.zeros((0,), dtype=jnp.int64),
        jnp.zeros((0,), dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)


def _floating_two_branch_tree() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([1, 2, 3, 4], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([2.0, 1.1, 0.8, 1.3], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = jnp.asarray(
        [
            [[0.3, 0.02, 0.0], [0.02, 0.4, 0.01], [0.0, 0.01, 0.5]],
            [[0.12, -0.01, 0.0], [-0.01, 0.15, 0.0], [0.0, 0.0, 0.09]],
            [[0.06, 0.0, 0.0], [0.0, 0.08, 0.005], [0.0, 0.005, 0.07]],
            [[0.1, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.14]],
        ],
        dtype=jnp.float64,
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([False, False, False, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 1.0], [0.5, 0.1, 1.0], [1.0, 0.3, 1.1], [-0.4, -0.3, 0.9]],
            dtype=jnp.float64,
        ),
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([21], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([[0.25, 0.05, 1.0]], dtype=jnp.float64),
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([22], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([3], dtype=jnp.int64),
            jnp.asarray([[0.75, 0.2, 1.05]], dtype=jnp.float64),
            jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([23], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([[-0.2, -0.15, 0.95]], dtype=jnp.float64),
            translation_mask=(True, False, False),
            rotation_mode="axial-1",
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        1,
        jnp.asarray([21, 22, 23], dtype=jnp.int64),
        jnp.asarray([1, 2, 1], dtype=jnp.int64),
        jnp.asarray([2, 3, 4], dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)


def _multi_root_forest() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([1, 2, 10, 11], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.5, 2.0, 0.9], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = jnp.broadcast_to(
        jnp.diag(jnp.asarray([0.1, 0.2, 0.3], dtype=jnp.float64)), (4, 3, 3)
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False, False]),
    ).prepare(particles)
    reference = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [2.0, 0.0, 0.5], [2.5, 0.2, 0.5]],
            dtype=jnp.float64,
        ),
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(
            jnp.asarray([51, 52], dtype=jnp.int64),
            jnp.asarray([1, 10], dtype=jnp.int64),
            jnp.asarray([2, 11], dtype=jnp.int64),
            jnp.asarray([[0.3, 0.0, 0.0], [2.25, 0.1, 0.5]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        1,
        jnp.asarray([51, 52], dtype=jnp.int64),
        jnp.asarray([1, 10], dtype=jnp.int64),
        jnp.asarray([2, 11], dtype=jnp.int64),
        root_body_ids=(1, 10),
        root_motions=("fixed", "free"),
    ).prepare(graph, reference)


@pytest.mark.strict_jax
def test_floating_single_body_energy_dynamics_and_cayley_gyro_conservation() -> None:
    articulation = _single_floating_body()
    q = jnp.asarray(
        [0.2, -0.3, 1.5, 0.9, 0.2, -0.3, 0.2449489742783178], dtype=jnp.float64
    )
    q = q.at[3:7].set(q[3:7] / jnp.linalg.norm(q[3:7]))
    v = jnp.asarray([0.4, -0.6, 0.2, 0.5, 2.2, 0.3], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)

    energy = reduced_energy(articulation, q, v, gravity)
    kin = articulation.forward_kinematics(q, v).bodies
    rot = quaternion_rotation_matrix(kin.orientation[0])
    I_world = rot @ articulation.graph.bodies.mass_properties.inertia_com[0] @ rot.T
    expected_T = 0.5 * 2.5 * jnp.sum(v[:3] ** 2) + 0.5 * jnp.dot(v[3:], I_world @ v[3:])
    expected_V = -2.5 * jnp.dot(q[:3], gravity)
    assert energy.successful
    assert jnp.allclose(energy.kinetic, expected_T, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.allclose(energy.potential, expected_V, rtol=1.0e-13, atol=1.0e-13)

    # Exact free-body spatial forward dynamics!
    fwd = reduced_forward_dynamics(
        articulation, q, v, jnp.zeros((6,), dtype=jnp.float64), gravity
    )
    assert fwd.successful
    expected_alpha = -jnp.linalg.solve(I_world, jnp.cross(v[3:], I_world @ v[3:]))
    assert jnp.allclose(fwd.acceleration[:3], gravity, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(fwd.acceleration[3:], expected_alpha, rtol=1.0e-12, atol=1.0e-12)

    # Cayley gyroscopic mode fingerprinted in plan_id and conserves torque-free energy!
    pol_exp = ReducedSemiImplicitVelocityEulerStepPolicy(gyroscopic_mode="explicit")
    pol_cay = ReducedSemiImplicitVelocityEulerStepPolicy(
        maximum_step_size=0.1,
        absolute_energy_tolerance=1.0e-10,
        relative_energy_tolerance=1.0e-10,
        gyroscopic_mode="cayley",
    )
    pol_sym = ReducedSemiImplicitVelocityEulerStepPolicy(gyroscopic_mode="symplectic")
    assert pol_exp.plan_id != pol_cay.plan_id != pol_sym.plan_id

    zero_g = jnp.zeros((3,), dtype=jnp.float64)
    state = ReducedArticulationState(q, v)
    e0 = reduced_energy(articulation, q, v, zero_g).kinetic
    dt = jnp.asarray(0.05, dtype=jnp.float64)
    step_cay = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        jnp.zeros((6,), dtype=jnp.float64),
        zero_g,
        dt,
        policy=pol_cay,
    )
    assert step_cay.successful
    e1_cay = reduced_energy(
        articulation,
        step_cay.accepted_state.configuration,
        step_cay.accepted_state.velocity,
        zero_g,
    ).kinetic
    assert jnp.abs(e1_cay - e0) < 1.0e-12

    step_exp = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        jnp.zeros((6,), dtype=jnp.float64),
        zero_g,
        dt,
        policy=ReducedSemiImplicitVelocityEulerStepPolicy(
            maximum_step_size=0.1,
            absolute_energy_tolerance=10.0,
            relative_energy_tolerance=10.0,
            gyroscopic_mode="explicit",
        ),
    )
    e1_exp = reduced_energy(
        articulation,
        step_exp.candidate_state.configuration,
        step_exp.candidate_state.velocity,
        zero_g,
    ).kinetic
    assert jnp.abs(e1_cay - e0) < 1.0e-6 * jnp.abs(e1_exp - e0)


@pytest.mark.strict_jax
def test_floating_two_branch_tree_conserves_linear_and_angular_momentum() -> None:
    articulation = _floating_two_branch_tree()
    q0 = articulation.reference_configuration()
    v = jnp.linspace(-0.4, 0.5, articulation.nv, dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q0, 0.3 * v, jnp.asarray(1.0, dtype=jnp.float64)
    )
    zero_g = jnp.zeros((3,), dtype=jnp.float64)
    zero_tau = jnp.zeros((articulation.nv,), dtype=jnp.float64)

    fwd = reduced_forward_dynamics(articulation, q, v, zero_tau, zero_g)
    assert fwd.successful
    assert fwd.relative_inverse_forward_residual < 1.0e-12

    def total_momenta(point: jax.Array, rate: jax.Array) -> tuple[jax.Array, jax.Array]:
        kin = articulation.forward_kinematics(point, rate)
        rot = kin.body_transforms[:, :3, :3]
        masses = articulation.graph.bodies.mass_properties.masses
        inertias = (
            rot
            @ articulation.graph.bodies.mass_properties.inertia_com
            @ jnp.swapaxes(rot, -1, -2)
        )
        pos = kin.bodies.position
        lin = kin.bodies.velocity
        ang = kin.bodies.angular_velocity
        P = jnp.sum(masses[:, None] * lin, axis=0)
        L = jnp.sum(
            jnp.cross(pos, masses[:, None] * lin)
            + jnp.einsum("bij,bj->bi", inertias, ang),
            axis=0,
        )
        return P, L

    q_dot = articulation.configuration_velocity_map(q, v)
    _, (dP_dt, dL_dt) = jax.jvp(total_momenta, (q, v), (q_dot, fwd.acceleration))
    assert jnp.max(jnp.abs(dP_dt)) < 1.0e-12
    assert jnp.max(jnp.abs(dL_dt)) < 1.0e-12


@pytest.mark.strict_jax
def test_multi_root_forest_block_diagonal_mass_and_stiff_pd_forward_dynamics() -> None:
    forest = _multi_root_forest()
    q0 = forest.reference_configuration()
    v = jnp.linspace(-0.2, 0.35, forest.nv, dtype=jnp.float64)
    q = forest.integrate_configuration(q0, v, jnp.asarray(0.4, dtype=jnp.float64))
    mass = reduced_mass_matrix(forest, q)
    assert mass.successful
    # Free root occupies DOFs 0..5, edge 51 (fixed root tree) is DOF 6, edge 52 (free root tree) is DOF 7!
    # Tree 1 (DOF 6) is completely decoupled from Tree 2 (DOFs 0..5 and 7)!
    assert jnp.allclose(mass.matrix[6, :6], 0.0, atol=1.0e-14)
    assert jnp.allclose(mass.matrix[:6, 6], 0.0, atol=1.0e-14)
    assert jnp.allclose(mass.matrix[6, 7], 0.0, atol=1.0e-14)
    assert jnp.allclose(mass.matrix[7, 6], 0.0, atol=1.0e-14)

    # Stiff diagonal augmentation (k_e = 1e6, h = 1e-2) in forward/inverse dynamics.
    diag = jnp.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 100.0], dtype=jnp.float64)
    effort = jnp.linspace(0.5, -0.8, forest.nv, dtype=jnp.float64)
    gravity = jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64)
    fwd = reduced_forward_dynamics(
        forest, q, v, effort, gravity, diagonal_augmentation=diag
    )
    inv = reduced_inverse_dynamics(
        forest, q, v, fwd.acceleration, gravity, diagonal_augmentation=diag
    )
    assert fwd.successful and inv.successful
    assert fwd.relative_inverse_forward_residual < 1.0e-11
    assert jnp.allclose(inv.generalized_effort, effort, rtol=1.0e-11, atol=1.0e-11)


@pytest.mark.strict_jax
def test_reduced_joint_reaction_wrenches_exact_static_balance_and_projection() -> None:
    articulation = _branched_articulation()
    q = _BRANCHED_Q
    zero_v = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    zero_a = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    gravity = jnp.asarray([0.2, -9.81, 0.5], dtype=jnp.float64)

    wrenches = reduced_joint_reaction_wrenches(articulation, q, zero_v, zero_a, gravity)
    assert wrenches.shape == (articulation.edge_count, 6)

    # Edge 0 connects fixed root 100 to body 101, supporting the ENTIRE moving subtree {101, 102, 103, 104}!
    kin = articulation.forward_kinematics(q)
    masses = articulation.graph.bodies.mass_properties.masses
    positions = kin.bodies.position
    subtree = jnp.asarray([1, 2, 3, 4], dtype=jnp.int32)
    expected_force = -jnp.sum(masses[subtree]) * gravity
    child0 = int(articulation.child_indices[0])
    expected_torque = -jnp.sum(
        jnp.cross(
            positions[subtree] - positions[child0][None, :],
            masses[subtree, None] * gravity[None, :],
        ),
        axis=0,
    )
    assert jnp.allclose(wrenches[0, :3], expected_force, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(wrenches[0, 3:], expected_torque, rtol=1.0e-12, atol=1.0e-12)

    # Dynamic moving tree with external loads: S_e^T w_e == reduced_inverse_dynamics.candidate_effort!
    load = _branched_load()
    dyn_wrenches = reduced_joint_reaction_wrenches(
        articulation, q, _BRANCHED_V, _BRANCHED_A, _BRANCHED_GRAVITY, external_load=load
    )
    inv = reduced_inverse_dynamics(
        articulation, q, _BRANCHED_V, _BRANCHED_A, _BRANCHED_GRAVITY, external_load=load
    )
    subspaces, _ = articulation.joint_subspaces_world(q)
    projected = jnp.einsum("ei,ei->e", subspaces[:, :, 0], dyn_wrenches)
    assert jnp.allclose(
        projected[articulation.dof_joint_indices],
        inv.candidate_effort,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_euler_step_diagonal_augmentation_energy_order_and_gyro_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Constant effort with nonzero diagonal augmentation has O(dt^2) energy defect.
    articulation = _branched_articulation()
    q0 = _BRANCHED_Q
    v0 = _BRANCHED_V
    effort = jnp.asarray([0.6, -0.4, 0.5], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, -9.81, 0.0], dtype=jnp.float64)
    diag = jnp.asarray([0.5, 0.8, 0.3], dtype=jnp.float64)
    state = ReducedArticulationState(q0, v0)
    policy = ReducedSemiImplicitVelocityEulerStepPolicy(
        maximum_step_size=0.1,
        absolute_energy_tolerance=1.0e-3,
        relative_energy_tolerance=1.0e-3,
    )
    step_coarse = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        effort,
        gravity,
        jnp.asarray(2.0e-3, dtype=jnp.float64),
        diagonal_augmentation=diag,
        policy=policy,
    )
    step_fine = reduced_semi_implicit_velocity_euler_step(
        articulation,
        state,
        effort,
        gravity,
        jnp.asarray(1.0e-3, dtype=jnp.float64),
        diagonal_augmentation=diag,
        policy=policy,
    )
    assert bool(step_coarse.successful) and bool(step_fine.successful)
    ratio = float(jnp.abs(step_coarse.diagnostics.energy_defect)) / float(
        jnp.abs(step_fine.diagnostics.energy_defect)
    )
    assert ratio > 3.5

    # 2. Free body with anisotropic angular diagonal_augmentation: Cayley and symplectic
    # match ABA's (I_w + diag) a + omega x (I_w omega) = tau and conserve augmented energy.
    free_art = _single_floating_body()
    q_free = jnp.asarray(
        [0.1, -0.2, 1.0, 0.9, 0.2, -0.3, 0.2449489742783178], dtype=jnp.float64
    )
    q_free = q_free.at[3:7].set(q_free[3:7] / jnp.linalg.norm(q_free[3:7]))
    v_free = jnp.asarray([0.2, -0.1, 0.3, 1.0, 2.0, 3.0], dtype=jnp.float64)
    diag_aniso = jnp.asarray([0.0, 0.0, 0.0, 5.0, 1.0, 2.0], dtype=jnp.float64)
    zero_g = jnp.zeros((3,), dtype=jnp.float64)
    zero_tau = jnp.zeros((6,), dtype=jnp.float64)
    tau_ext = jnp.asarray([0.5, -0.3, 0.2, 0.7, -1.1, 0.4], dtype=jnp.float64)
    dt_small = jnp.asarray(1.0e-4, dtype=jnp.float64)
    free_state = ReducedArticulationState(q_free, v_free)

    for torque in (zero_tau, tau_ext):
        aba = reduced_forward_dynamics(
            free_art, q_free, v_free, torque, zero_g, diagonal_augmentation=diag_aniso
        )
        assert bool(aba.successful)
        for mode in ("cayley", "symplectic"):
            step_res = reduced_semi_implicit_velocity_euler_step(
                free_art,
                free_state,
                torque,
                zero_g,
                dt_small,
                diagonal_augmentation=diag_aniso,
                policy=ReducedSemiImplicitVelocityEulerStepPolicy(
                    maximum_step_size=0.1,
                    absolute_energy_tolerance=1.0e-5,
                    relative_energy_tolerance=1.0e-5,
                    gyroscopic_mode=mode,
                ),
            )
            assert bool(step_res.successful)
            ang_accel_fd = (step_res.accepted_state.velocity[3:] - v_free[3:]) / dt_small
            assert jnp.allclose(
                ang_accel_fd, aba.acceleration[3:], rtol=5.0e-3, atol=5.0e-3
            )

    # Torque-free augmented kinetic energy is conserved to ~1e-12 even at dt = 0.05.
    dt_large = jnp.asarray(0.05, dtype=jnp.float64)
    for mode in ("cayley", "symplectic"):
        step_big = reduced_semi_implicit_velocity_euler_step(
            free_art,
            free_state,
            zero_tau,
            zero_g,
            dt_large,
            diagonal_augmentation=diag_aniso,
            policy=ReducedSemiImplicitVelocityEulerStepPolicy(
                maximum_step_size=0.1,
                absolute_energy_tolerance=1.0e-10,
                relative_energy_tolerance=1.0e-10,
                gyroscopic_mode=mode,
            ),
        )
        assert bool(step_big.successful)
        assert float(jnp.abs(step_big.diagnostics.energy_defect)) < 1.0e-12

    # 3. Failed (singular) gyro linear solve reports LINEAR_SOLVE_FAILED (not NONFINITE_OUTPUT)
    # while keeping diagnostics.finite True and rolling back atomically.
    import phydrax.discretization.particle._reduced_dynamics as rd_mod

    orig_solve = rd_mod.solve_small_linear

    def failing_solve(plan: Any, matrix: Any, rhs: Any) -> Any:
        res = orig_solve(plan, matrix, rhs)
        return eqx.tree_at(
            lambda r: r.successful, res, jnp.asarray(False, dtype=jnp.bool_)
        )

    monkeypatch.setattr(rd_mod, "solve_small_linear", failing_solve)
    failed_step = reduced_semi_implicit_velocity_euler_step(
        free_art,
        free_state,
        zero_tau,
        zero_g,
        dt_small,
        diagonal_augmentation=diag_aniso,
        policy=ReducedSemiImplicitVelocityEulerStepPolicy(gyroscopic_mode="cayley"),
    )
    assert not bool(failed_step.successful)
    assert bool(failed_step.diagnostics.finite)
    assert int(failed_step.status) == int(ReducedDynamicsStatus.LINEAR_SOLVE_FAILED)
    assert jnp.array_equal(failed_step.accepted_state.configuration, q_free)
    assert jnp.array_equal(failed_step.accepted_state.velocity, v_free)
