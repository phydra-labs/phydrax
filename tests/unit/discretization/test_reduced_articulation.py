#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization.particle._reduced_articulation import (
    ArticulationDualityEvidence,
    ArticulationKinematics,
    PreparedReducedArticulation,
    ReducedArticulationPlan,
    ReducedArticulationState,
)
from phydrax.discretization.particle._rigid_joint_coordinates import (
    PreparedLiftedJointCoordinates,
)
from phydrax.discretization.particle._rigid_joints import D6JointSetPlan


def _prepared_bodies(count: Any, *, dimension: Any = 3) -> Any:
    body_ids = jnp.arange(100, 100 + count, dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids,
        jnp.ones((count,)),
        ambient_dimension=dimension,
    ).prepare()
    inertia = (
        jnp.ones((count,))
        if dimension == 2
        else jnp.broadcast_to(jnp.eye(3), (count, 3, 3))
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((count,), dtype=jnp.int32),
        inertia,
        fixed_mask=jnp.arange(count) == 0,
    ).prepare(particles)
    positions = jnp.pad(
        jnp.arange(count, dtype=jnp.float64)[:, None],
        ((0, 0), (0, dimension - 1)),
    )
    orientation = (
        jnp.zeros((count, 1))
        if dimension == 2
        else jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0]), (count, 4))
    )
    angular = jnp.zeros((count, 1 if dimension == 2 else 3))
    reference = bodies.kinematics(
        positions,
        jnp.zeros_like(positions),
        orientation,
        angular,
    )
    return body_ids, bodies, reference


def _chain() -> Any:
    body_ids, bodies, reference = _prepared_bodies(4)
    graph = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([11]), body_ids[:1], body_ids[1:2]
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([12]),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[1.5, 0.0, 0.0]]),
            jnp.asarray([[0.0, 0.0, 1.0]]),
        ),
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([13]),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[2.5, 0.0, 0.0]]),
            jnp.asarray([[0.0, 1.0, 0.0]]),
        ),
    ).prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([13, 11, 12]),
        jnp.asarray([body_ids[2], body_ids[0], body_ids[1]]),
        jnp.asarray([body_ids[3], body_ids[1], body_ids[2]]),
    )
    return body_ids, reference, plan.prepare(graph, reference)


def _quaternion_multiply(left: Any, right: Any) -> Any:
    return jnp.concatenate(
        (
            left[:1] * right[:1] - jnp.sum(left[1:] * right[1:], keepdims=True),
            left[:1] * right[1:] + right[:1] * left[1:] + jnp.cross(left[1:], right[1:]),
        )
    )


def _quaternion_conjugate(value: Any) -> Any:
    return jnp.concatenate((value[:1], -value[1:]))


def test_preparation_derives_stable_topology_layouts_and_reference_pose() -> None:
    body_ids, reference, articulation = _chain()

    assert isinstance(articulation, PreparedReducedArticulation)
    assert articulation.nq == 2
    assert articulation.nv == 2
    assert articulation.state_size == 4
    assert articulation.configuration_slice == slice(0, 2)
    assert articulation.velocity_slice == slice(2, 4)
    assert articulation.joint_configuration_slices == (
        slice(0, 0),
        slice(0, 1),
        slice(1, 2),
    )
    assert articulation.joint_velocity_slices == (
        slice(0, 0),
        slice(0, 1),
        slice(1, 2),
    )
    assert jnp.array_equal(articulation.body_ids, body_ids)
    assert jnp.array_equal(articulation.joint_ids, jnp.asarray([11, 12, 13]))
    assert jnp.array_equal(articulation.dof_body_indices, jnp.asarray([2, 3]))
    assert articulation.state_layout.shape == (4,)
    assert articulation.input_layout.shape == (2,)
    assert articulation.state_layout.local_size == 4
    assert articulation.state_layout.tangent_size == 4
    assert articulation.state_layout.local_component_names == (
        "delta_q:12",
        "delta_q:13",
        "delta_v:12",
        "delta_v:13",
    )
    assert articulation.state_layout.tangent_component_names == (
        "q_rate:12",
        "q_rate:13",
        "v_rate:12",
        "v_rate:13",
    )
    assert articulation.parent_reference_transforms.shape == (3, 4, 4)
    assert articulation.parent_axes.shape == (3, 3)
    assert articulation.parent_anchors.shape == (3, 3)

    zero = articulation.reference_configuration()
    kinematics = articulation.forward_kinematics(zero)
    assert isinstance(kinematics, ArticulationKinematics)
    assert kinematics.finite
    assert jnp.allclose(kinematics.bodies.position, reference.position, atol=1.0e-12)
    assert jnp.allclose(
        kinematics.bodies.orientation, reference.orientation, atol=1.0e-12
    )
    assert jnp.allclose(kinematics.body_transforms[:, :3, 3], reference.position)
    assert jnp.allclose(
        kinematics.body_transforms[:, 3],
        jnp.asarray([0.0, 0.0, 0.0, 1.0]),
    )

    state = ReducedArticulationState(jnp.asarray([0.2, -0.1]), jnp.asarray([0.3, 0.4]))
    packed = articulation.pack_state(state)
    unpacked = articulation.unpack_state(packed)
    assert packed.shape == (4,)
    assert jnp.array_equal(unpacked.configuration, state.configuration)
    assert jnp.array_equal(unpacked.velocity, state.velocity)
    assert jnp.array_equal(
        articulation.pack_state(state.configuration, state.velocity), packed
    )
    assert articulation.state_layout.geometry.contains(packed)


def test_reduced_articulation_geometry_certifies_four_space_duality() -> None:
    _, _, articulation = _chain()
    layout = articulation.state_layout
    geometry = layout.geometry
    state = jnp.asarray([0.4, -0.2, 0.1, -0.3])
    local = jnp.asarray([0.2, 0.15, -0.1, 0.05])
    direction = jnp.asarray([-0.3, 0.25, 0.4, -0.2])
    cotangent = jnp.asarray([0.7, -0.5, 0.2, 0.6])

    point = geometry.retract(state, local)
    assert geometry.inverse_retract(state, point) == pytest.approx(local)
    pushed = geometry.retraction_jvp(state, local, direction)
    assert geometry.retraction_inverse_jvp(state, point, pushed) == pytest.approx(
        direction
    )
    pulled = geometry.retraction_vjp(state, local, cotangent)
    assert layout.cotangent_space.pair(cotangent, pushed) == pytest.approx(
        layout.local_cotangent_space.pair(pulled, direction)
    )

    transported = geometry.transport_tangent(state, point, pushed)
    transport_pullback = geometry.transport_cotangent_pullback(
        state,
        point,
        cotangent,
    )
    assert geometry.transport_tangent(point, state, transported) == pytest.approx(pushed)
    assert layout.cotangent_space.pair(cotangent, transported) == pytest.approx(
        layout.cotangent_space.pair(transport_pullback, pushed)
    )
    assert geometry.cut_locus_margin(state, point) > 0.0
    assert geometry.supports_exact_inverse
    assert geometry.supports_exact_differential
    assert geometry.supports_transport
    assert geometry.supports_isometric_transport

    with pytest.raises(Exception, match="principal-angle cut locus"):
        geometry.retract(state, local.at[0].set(jnp.pi))


def test_hinge_and_prismatic_forward_geometry_is_parent_frame_exact() -> None:
    body_ids, _, articulation = _chain()
    angle = 0.5 * jnp.pi
    extension = 0.25
    configuration = jnp.asarray([angle, extension])
    kinematics = articulation.forward_kinematics(configuration)

    expected_position = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.5, 0.5, 0.0],
            [1.25, 1.5, 0.0],
        ]
    )
    expected_orientation = jnp.asarray(
        [jnp.cos(0.5 * angle), 0.0, 0.0, jnp.sin(0.5 * angle)]
    )
    assert jnp.allclose(kinematics.bodies.position, expected_position, atol=1.0e-12)
    assert jnp.allclose(
        kinematics.bodies.orientation[2:], expected_orientation, atol=1.0e-12
    )
    assert jnp.allclose(
        articulation.body_transform(configuration, int(body_ids[3]))[:3, 3],
        expected_position[3],
        atol=1.0e-12,
    )

    local_transform = jnp.eye(4).at[:3, 3].set(jnp.asarray([0.2, 0.0, 0.0]))
    frame = articulation.frame_transform(configuration, int(body_ids[3]), local_transform)
    assert jnp.allclose(
        frame[:3, 3],
        expected_position[3] + jnp.asarray([0.0, 0.2, 0.0]),
    )


def test_configuration_retraction_difference_and_body_jvp_are_consistent() -> None:
    body_ids, _, articulation = _chain()
    configuration = jnp.asarray([0.3, 0.1])
    velocity = jnp.asarray([0.4, -0.2])
    step_size = jnp.asarray(1.0e-5)
    point = articulation.integrate_configuration(configuration, velocity, step_size)
    difference = articulation.configuration_difference(configuration, point)
    assert jnp.allclose(difference, step_size * velocity, atol=1.0e-13)

    body_velocity = articulation.body_velocity_action(configuration, velocity)
    _, position_jvp = jax.jvp(
        lambda value: articulation.forward_kinematics(value).bodies.position,
        (configuration,),
        (velocity,),
    )
    orientation, orientation_jvp = jax.jvp(
        lambda value: articulation.forward_kinematics(value).bodies.orientation,
        (configuration,),
        (velocity,),
    )
    angular_jvp = jax.vmap(
        lambda tangent, quaternion: (
            2.0 * _quaternion_multiply(tangent, _quaternion_conjugate(quaternion))[1:]
        )
    )(orientation_jvp, orientation)
    assert jnp.allclose(body_velocity[:, :3], position_jvp, atol=1.0e-12)
    assert jnp.allclose(body_velocity[:, 3:], angular_jvp, atol=1.0e-12)

    jacobian = articulation.body_jacobian_operator(configuration)
    assert isinstance(jacobian, phx.linalg.FunctionLinearOperator)
    assert jnp.allclose(jacobian.mv(velocity), body_velocity, atol=1.0e-12)

    local_position = jnp.asarray([0.2, -0.1, 0.3])
    frame_jacobian = articulation.frame_jacobian_operator(
        configuration, int(body_ids[3]), local_position
    )
    local_transform = jnp.eye(4).at[:3, 3].set(local_position)
    _, frame_position_jvp = jax.jvp(
        lambda value: articulation.frame_transform(
            value, int(body_ids[3]), local_transform
        )[:3, 3],
        (configuration,),
        (velocity,),
    )
    assert jnp.allclose(frame_jacobian.mv(velocity)[:3], frame_position_jvp, atol=1.0e-12)


def test_body_load_pullback_reports_finite_power_duality() -> None:
    _, _, articulation = _chain()
    configuration = jnp.asarray([0.4, -0.15])
    velocity = jnp.asarray([0.7, -0.3])
    force = jnp.asarray(
        [
            [0.2, -0.4, 0.1],
            [1.0, 0.3, -0.2],
            [-0.5, 0.8, 0.6],
            [0.4, -0.9, 0.7],
        ]
    )
    torque = jnp.asarray(
        [
            [0.1, 0.2, 0.3],
            [-0.2, 0.5, 0.4],
            [0.7, -0.1, 0.2],
            [0.3, 0.6, -0.8],
        ]
    )
    load = phx.discretization.RigidBodyLoad(force, torque)
    generalized_load, evidence = articulation.body_load_pullback(
        configuration, load, velocity
    )

    assert generalized_load.shape == (articulation.nv,)
    assert isinstance(evidence, ArticulationDualityEvidence)
    assert evidence.finite
    assert evidence.valid
    body_velocity = articulation.body_velocity_action(configuration, velocity)
    body_power = jnp.sum(body_velocity[:, :3] * force) + jnp.sum(
        body_velocity[:, 3:] * torque
    )
    assert jnp.allclose(evidence.body_power, body_power, atol=1.0e-12)
    assert jnp.allclose(evidence.generalized_power, velocity @ generalized_load)
    assert jnp.abs(evidence.residual) < 1.0e-12


def test_malformed_disconnected_reversed_and_missing_tree_inputs_reject() -> None:
    body_ids, reference, articulation = _chain()
    graph = articulation.graph

    with pytest.raises(ValueError, match="matching shapes"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([11, 12]),
            jnp.asarray([body_ids[0]]),
            jnp.asarray([body_ids[1], body_ids[2]]),
        )
    with pytest.raises(ValueError, match="left-to-right orientation"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([11, 12, 13]),
            jnp.asarray([body_ids[0], body_ids[2], body_ids[2]]),
            jnp.asarray([body_ids[1], body_ids[1], body_ids[3]]),
        ).prepare(graph, reference)
    with pytest.raises(ValueError, match="joint ID is absent"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([11, 12, 999]),
            jnp.asarray([body_ids[0], body_ids[1], body_ids[2]]),
            jnp.asarray([body_ids[1], body_ids[2], body_ids[3]]),
        ).prepare(graph, reference)
    with pytest.raises(ValueError, match="body ID is absent"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([11, 12, 13]),
            jnp.asarray([body_ids[0], body_ids[1], body_ids[2]]),
            jnp.asarray([body_ids[1], body_ids[2], 999]),
        ).prepare(graph, reference)

    disconnected_ids, bodies, disconnected_reference = _prepared_bodies(4)
    disconnected_graph = phx.discretization.RigidJointGraphPlan(
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([21, 22]),
            jnp.asarray([disconnected_ids[0], disconnected_ids[2]]),
            jnp.asarray([disconnected_ids[1], disconnected_ids[3]]),
            jnp.asarray([[0.5, 0.0, 0.0], [2.5, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        )
    ).prepare(bodies, disconnected_reference)
    with pytest.raises(ValueError, match="connected articulation tree"):
        ReducedArticulationPlan(
            int(disconnected_ids[0]),
            jnp.asarray([21, 22]),
            jnp.asarray([disconnected_ids[0], disconnected_ids[2]]),
            jnp.asarray([disconnected_ids[1], disconnected_ids[3]]),
        ).prepare(disconnected_graph, disconnected_reference)

    duplicate_ids, duplicate_bodies, duplicate_reference = _prepared_bodies(3)
    duplicate_graph = phx.discretization.RigidJointGraphPlan(
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([31, 32]),
            jnp.asarray([duplicate_ids[0], duplicate_ids[2]]),
            jnp.asarray([duplicate_ids[1], duplicate_ids[1]]),
            jnp.asarray([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        )
    ).prepare(duplicate_bodies, duplicate_reference)
    with pytest.raises(ValueError, match="exactly one parent"):
        ReducedArticulationPlan(
            int(duplicate_ids[0]),
            jnp.asarray([31, 32]),
            jnp.asarray([duplicate_ids[0], duplicate_ids[2]]),
            jnp.asarray([duplicate_ids[1], duplicate_ids[1]]),
        ).prepare(duplicate_graph, duplicate_reference)


def test_cyclic_ball_distance_and_non_3d_tree_inputs_reject() -> None:
    cycle_ids, cycle_bodies, cycle_reference = _prepared_bodies(6)
    cycle_graph = phx.discretization.RigidJointGraphPlan(
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.arange(40, 46),
            cycle_ids,
            jnp.roll(cycle_ids, -1),
            jnp.zeros((6, 3)),
            jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0]), (6, 3)),
        )
    ).prepare(cycle_bodies, cycle_reference)
    with pytest.raises(ValueError):
        ReducedArticulationPlan(
            int(cycle_ids[0]),
            jnp.arange(40, 46),
            cycle_ids,
            jnp.roll(cycle_ids, -1),
        ).prepare(cycle_graph, cycle_reference)

    body_ids, bodies, reference = _prepared_bodies(2)
    distance_graph = phx.discretization.RigidJointGraphPlan(
        distance=phx.discretization.DistanceJointSetPlan(
            jnp.asarray([51]),
            body_ids[:1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0]]),
            jnp.asarray([[1.0, 0.0, 0.0]]),
        )
    ).prepare(bodies, reference)
    with pytest.raises(ValueError, match="fixed, hinge, prismatic, ball, and d6"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([51]),
            body_ids[:1],
            body_ids[1:],
        ).prepare(distance_graph, reference)

    body_ids_2d, bodies_2d, reference_2d = _prepared_bodies(2, dimension=2)
    graph_2d = phx.discretization.RigidJointGraphPlan(
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([61]), body_ids_2d[:1], body_ids_2d[1:]
        )
    ).prepare(bodies_2d, reference_2d)
    with pytest.raises(ValueError, match="three dimensions"):
        ReducedArticulationPlan(
            int(body_ids_2d[0]),
            jnp.asarray([61]),
            body_ids_2d[:1],
            body_ids_2d[1:],
        ).prepare(graph_2d, reference_2d)


@pytest.mark.parametrize(
    ("extra_kind", "body_count"),
    (("ball", 4), ("distance", 2), ("prismatic", 6)),
)
def test_unconsumed_graph_joints_reject(extra_kind: Any, body_count: Any) -> None:
    body_ids, bodies, reference = _prepared_bodies(body_count)
    edge_count = body_count - 1
    tree_ids = jnp.arange(70, 70 + edge_count)
    tree_anchors = jnp.pad(
        (jnp.arange(edge_count, dtype=jnp.float64) + 0.5)[:, None],
        ((0, 0), (0, 2)),
    )
    tree_joint = phx.discretization.HingeJointSetPlan(
        tree_ids,
        body_ids[:-1],
        body_ids[1:],
        tree_anchors,
        jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0]), (edge_count, 3)),
    )
    extra_id = jnp.asarray([99])
    if extra_kind == "ball":
        graph_plan = phx.discretization.RigidJointGraphPlan(
            hinge=tree_joint,
            ball=phx.discretization.BallJointSetPlan(
                extra_id,
                body_ids[:1],
                body_ids[-1:],
                jnp.asarray([[1.5, 0.0, 0.0]]),
            ),
        )
    elif extra_kind == "distance":
        graph_plan = phx.discretization.RigidJointGraphPlan(
            hinge=tree_joint,
            distance=phx.discretization.DistanceJointSetPlan(
                extra_id,
                body_ids[:1],
                body_ids[-1:],
                jnp.asarray([[0.0, 0.0, 0.0]]),
                jnp.asarray([[1.0, 0.0, 0.0]]),
            ),
        )
    else:
        graph_plan = phx.discretization.RigidJointGraphPlan(
            hinge=tree_joint,
            prismatic=phx.discretization.PrismaticJointSetPlan(
                extra_id,
                body_ids[:1],
                body_ids[-1:],
                jnp.asarray([[2.5, 0.0, 0.0]]),
                jnp.asarray([[1.0, 0.0, 0.0]]),
            ),
        )
    graph = graph_plan.prepare(bodies, reference)

    with pytest.raises(ValueError, match="neither selected tree edges"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            tree_ids,
            body_ids[:-1],
            body_ids[1:],
        ).prepare(graph, reference)


def test_body_id_lookups_compile_with_closed_over_articulation() -> None:
    body_ids, _, articulation = _chain()
    tip = int(body_ids[3])
    configuration = jnp.asarray([0.4, -0.15])
    velocity = jnp.asarray([0.7, -0.3])

    def frame_actions(point: jax.Array, rate: jax.Array) -> tuple[jax.Array, ...]:
        operator = articulation.frame_jacobian_operator(point, tip)
        return (
            operator.mv(rate),
            operator.transpose_mv(jnp.ones((6,))),
            articulation.body_transform(point, tip),
        )

    compiled = jax.jit(frame_actions)(configuration, velocity)
    eager = frame_actions(configuration, velocity)

    for compiled_value, eager_value in zip(compiled, eager, strict=True):
        assert jnp.allclose(compiled_value, eager_value, atol=1.0e-12)
    assert jnp.array_equal(articulation.body_ids, body_ids)
    with pytest.raises(ValueError, match="not part of this articulation"):
        articulation.body_transform(configuration, 999)


def test_generalized_spaces_and_hinge_coordinates() -> None:
    _, _, articulation = _chain()
    configuration = jnp.asarray([0.4, -0.15])
    velocity_space = articulation.generalized_velocity_space
    effort_space = articulation.generalized_effort_space

    assert velocity_space.shape == (articulation.nv,)
    assert effort_space.primal.compatible(velocity_space)
    assert not effort_space.compatible(velocity_space)
    assert articulation.body_jacobian_operator(configuration).source.compatible(
        velocity_space
    )
    assert articulation.hinge_dof_indices == (0,)
    wrapped = articulation.integrate_configuration(
        jnp.asarray([3.0, 0.0]), jnp.asarray([1.0, 1.0]), 1.0
    )
    assert jnp.allclose(wrapped[0], 4.0 - 2.0 * jnp.pi)
    assert jnp.allclose(wrapped[1], 1.0)


def _custom_bodies(
    count: int,
    *,
    fixed_indices: tuple[int, ...] = (),
    seed: int = 11,
) -> tuple[jax.Array, Any, Any]:
    rng = np.random.default_rng(seed)
    body_ids = jnp.arange(200, 200 + count, dtype=jnp.int64)
    masses = jnp.asarray(rng.uniform(0.6, 2.4, size=(count,)), dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, masses, ambient_dimension=3
    ).prepare()
    inertias = np.zeros((count, 3, 3), dtype=np.float64)
    for i in range(count):
        factor = rng.normal(size=(3, 3))
        inertias[i] = factor @ factor.T + 0.5 * np.eye(3, dtype=np.float64)
    fixed_mask = np.zeros((count,), dtype=np.bool_)
    for idx in fixed_indices:
        fixed_mask[idx] = True
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((count,), dtype=jnp.int32),
        jnp.asarray(inertias, dtype=jnp.float64),
        fixed_mask=jnp.asarray(fixed_mask),
    ).prepare(particles)
    positions = rng.normal(size=(count, 3))
    quats = rng.normal(size=(count, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    quats = np.where(quats[:, :1] < 0.0, -quats, quats)
    reference = bodies.kinematics(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.zeros((count, 3), dtype=jnp.float64),
        jnp.asarray(quats, dtype=jnp.float64),
        jnp.zeros((count, 3), dtype=jnp.float64),
    )
    return body_ids, bodies, reference


def _assert_jvp_and_motion_and_subspaces(
    articulation: PreparedReducedArticulation,
    q: jax.Array,
    v: jax.Array,
) -> None:
    q_dot = articulation.configuration_velocity_map(q, v)
    _, pos_jvp = jax.jvp(
        lambda point: articulation.forward_kinematics(point).bodies.position,
        (q,),
        (q_dot,),
    )
    orient, orient_jvp = jax.jvp(
        lambda point: articulation.forward_kinematics(point).bodies.orientation,
        (q,),
        (q_dot,),
    )
    ang_jvp = jax.vmap(
        lambda tangent, quat: (
            2.0 * _quaternion_multiply(tangent, _quaternion_conjugate(quat))[1:]
        )
    )(orient_jvp, orient)
    body_vel = articulation.body_velocity_action(q, v)
    assert jnp.allclose(body_vel[:, :3], pos_jvp, atol=1.0e-12, rtol=1.0e-12)
    assert jnp.allclose(body_vel[:, 3:], ang_jvp, atol=1.0e-12, rtol=1.0e-12)

    # Verify _motion Jdot(q, v) v against central finite differences along retract(q, t v).
    eps = jnp.asarray(1.0e-6, dtype=jnp.float64)
    _, _, twists, derivatives = articulation._motion(q, v[None], v[None])
    assert jnp.allclose(twists[0], body_vel, atol=1.0e-12)
    q_plus = articulation.integrate_configuration(q, v, eps)
    q_minus = articulation.integrate_configuration(q, v, -eps)
    fd_jdot = (
        articulation.body_velocity_action(q_plus, v)
        - articulation.body_velocity_action(q_minus, v)
    ) / (2.0 * eps)
    assert jnp.allclose(derivatives[0], fd_jdot, atol=1.0e-8, rtol=1.0e-8)

    # Verify joint_subspaces_world reproduces body_velocity_action identically.
    subspaces, transforms = articulation.joint_subspaces_world(q)
    reconstructed = jnp.zeros((articulation.graph.bodies.capacity, 6), dtype=q.dtype)
    for root_idx, motion, rv_slice in zip(
        articulation.root_indices,
        articulation.root_motions,
        articulation.root_v_slices,
        strict=True,
    ):
        if motion == "free":
            reconstructed = reconstructed.at[root_idx].set(v[rv_slice])
    for edge in range(articulation.edge_count):
        parent = int(articulation.parent_indices[edge])
        child = int(articulation.child_indices[edge])
        v_slice = articulation.joint_velocity_slices[edge]
        vw = articulation.edge_v_widths[edge]
        twist = transforms[edge] @ reconstructed[parent]
        if vw > 0:
            twist = twist + subspaces[edge, :, :vw] @ v[v_slice]
        reconstructed = reconstructed.at[child].set(twist)
    assert jnp.allclose(reconstructed, body_vel, atol=1.0e-12, rtol=1.0e-12)

    # Verify J^T duality.
    rng = np.random.default_rng(77)
    cap = articulation.graph.bodies.capacity
    load = phx.discretization.RigidBodyLoad(
        jnp.asarray(rng.normal(size=(cap, 3)), dtype=jnp.float64),
        jnp.asarray(rng.normal(size=(cap, 3)), dtype=jnp.float64),
    )
    gen_load, evidence = articulation.body_load_pullback(q, load, v)
    assert gen_load.shape == (articulation.nv,)
    assert evidence.finite and evidence.valid
    assert abs(float(evidence.residual)) < 1.0e-12


@pytest.mark.strict_jax
def test_single_floating_base_body_zero_edges() -> None:
    body_ids, bodies, reference = _custom_bodies(1, fixed_indices=(), seed=101)
    graph = phx.discretization.RigidJointGraphPlan().prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.zeros((0,), dtype=jnp.int64),
        jnp.zeros((0,), dtype=jnp.int64),
        jnp.zeros((0,), dtype=jnp.int64),
        root_motion="free",
    )
    articulation = plan.prepare(graph, reference)
    assert articulation.nq == 7
    assert articulation.nv == 6
    assert articulation.state_size == 13
    assert articulation.has_free_roots
    assert not articulation.has_multi_dof_joints
    assert not articulation.is_scalar_fixed_tree
    assert articulation.root_q_slices == (slice(0, 7),)
    assert articulation.root_v_slices == (slice(0, 6),)
    assert articulation.quaternion_q_slices == ((3, 7),)
    assert articulation.quaternion_v_slices == ((3, 6),)
    assert jnp.array_equal(
        articulation.dof_joint_indices, jnp.full((6,), -1, dtype=jnp.int32)
    )
    assert articulation.state_layout is not None
    assert articulation.state_layout.size == 13
    assert articulation.state_layout.local_size == 12
    assert articulation.state_layout.tangent_size == 12

    q_ref = articulation.reference_configuration()
    kin = articulation.forward_kinematics(q_ref)
    assert jnp.allclose(kin.bodies.position, reference.position, atol=1.0e-15)
    assert jnp.allclose(kin.bodies.orientation, reference.orientation, atol=1.0e-15)

    v = jnp.asarray([0.3, -0.5, 0.2, 0.4, -0.1, 0.7], dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q_ref, v, jnp.asarray(0.25, dtype=jnp.float64)
    )
    delta = articulation.configuration_difference(q_ref, q)
    assert jnp.allclose(delta, 0.25 * v, atol=1.0e-12)
    _assert_jvp_and_motion_and_subspaces(articulation, q, v)


@pytest.mark.strict_jax
def test_floating_base_branched_tree_and_ball_double_cover() -> None:
    body_ids, bodies, reference = _custom_bodies(5, fixed_indices=(), seed=202)
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([10], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[1:2],
            jnp.asarray([[0.2, -0.1, 0.3]], dtype=jnp.float64),
            jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
        ),
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([11], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[2:3],
            jnp.asarray([[-0.3, 0.4, 0.1]], dtype=jnp.float64),
        ),
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([12], dtype=jnp.int64),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[0.5, 0.0, -0.2]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
        fixed=phx.discretization.FixedJointSetPlan(
            jnp.asarray([13], dtype=jnp.int64),
            body_ids[1:2],
            body_ids[4:5],
        ),
    ).prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([13, 12, 10, 11], dtype=jnp.int64),
        jnp.asarray(
            [body_ids[1], body_ids[2], body_ids[0], body_ids[0]], dtype=jnp.int64
        ),
        jnp.asarray(
            [body_ids[4], body_ids[3], body_ids[1], body_ids[2]], dtype=jnp.int64
        ),
        root_motion="free",
    )
    articulation = plan.prepare(graph, reference)
    # Free root (7/6) + hinge (1/1) + ball (4/3) + fixed (0/0) + prismatic (1/1) = (13, 11)
    assert articulation.nq == 13
    assert articulation.nv == 11
    assert articulation.has_free_roots and articulation.has_multi_dof_joints
    assert not articulation.is_scalar_fixed_tree
    assert articulation.hinge_dof_indices == (7,)
    assert len(articulation.quaternion_q_slices) == 2

    q_ref = articulation.reference_configuration()
    kin_ref = articulation.forward_kinematics(q_ref)
    assert jnp.allclose(kin_ref.bodies.position, reference.position, atol=1.0e-14)
    assert jnp.allclose(kin_ref.bodies.orientation, reference.orientation, atol=1.0e-14)

    rng = np.random.default_rng(203)
    v = jnp.asarray(rng.normal(size=(articulation.nv,)), dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q_ref, v, jnp.asarray(0.4, dtype=jnp.float64)
    )
    _assert_jvp_and_motion_and_subspaces(articulation, q, v)

    # Double-cover q vs -q invariance on BOTH free root and BALL quaternion slices.
    q_flipped = q
    for qs, qe in articulation.quaternion_q_slices:
        q_flipped = q_flipped.at[qs:qe].set(-q_flipped[qs:qe])
    assert jnp.allclose(
        articulation.body_transforms(q),
        articulation.body_transforms(q_flipped),
        atol=1.0e-13,
    )
    assert jnp.allclose(
        articulation.body_velocity_action(q, v),
        articulation.body_velocity_action(q_flipped, v),
        atol=1.0e-13,
    )
    assert jnp.allclose(
        articulation.configuration_difference(q_ref, q),
        articulation.configuration_difference(q_ref, q_flipped),
        atol=1.0e-12,
    )
    # Near-pi BALL rotation remains unit-norm and smooth.
    ball_v = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    ball_vs, ball_ve = articulation.quaternion_v_slices[1]
    ball_v = ball_v.at[ball_vs:ball_ve].set(
        jnp.asarray([jnp.pi - 1.0e-3, 0.0, 0.0], dtype=jnp.float64)
    )
    q_near_pi = articulation.integrate_configuration(
        q_ref, ball_v, jnp.asarray(1.0, dtype=jnp.float64)
    )
    ball_qs, ball_qe = articulation.quaternion_q_slices[1]
    assert abs(float(jnp.linalg.norm(q_near_pi[ball_qs:ball_qe])) - 1.0) < 1.0e-14
    _assert_jvp_and_motion_and_subspaces(articulation, q_near_pi, v)

    # Compatibility with Track 2A PreparedLiftedJointCoordinates.
    from phydrax.discretization.particle._rigid_joint_coordinates import (
        PreparedLiftedJointCoordinates,
    )

    lifted = PreparedLiftedJointCoordinates(articulation)
    assert lifted.quaternion_q_slices == articulation.quaternion_q_slices
    assert lifted.quaternion_v_slices == articulation.quaternion_v_slices


@pytest.mark.strict_jax
def test_multi_root_forest_fixed_arm_plus_free_bodies() -> None:
    # Bodies 0->1 (fixed arm with hinge), body 2 (solo free body), bodies 3->4 (free root + ball).
    body_ids, bodies, reference = _custom_bodies(5, fixed_indices=(0,), seed=303)
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([21], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[1:2],
            jnp.asarray([[0.1, 0.2, 0.3]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([22], dtype=jnp.int64),
            body_ids[3:4],
            body_ids[4:5],
            jnp.asarray([[-0.2, 0.3, -0.1]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([21, 22], dtype=jnp.int64),
        jnp.asarray([body_ids[0], body_ids[3]], dtype=jnp.int64),
        jnp.asarray([body_ids[1], body_ids[4]], dtype=jnp.int64),
        root_body_ids=(int(body_ids[0]), int(body_ids[2]), int(body_ids[3])),
        root_motions=("fixed", "free", "free"),
    )
    articulation = plan.prepare(graph, reference)
    assert articulation.root_indices == (0, 2, 3)
    assert articulation.root_motions == ("fixed", "free", "free")
    assert articulation.root_q_slices == (slice(0, 0), slice(0, 7), slice(7, 14))
    assert articulation.root_v_slices == (slice(0, 0), slice(0, 6), slice(6, 12))
    # 14 root q + 1 hinge + 4 ball = 19; 12 root v + 1 hinge + 3 ball = 16
    assert articulation.nq == 19
    assert articulation.nv == 16
    assert articulation.free_root_indices == (2, 3)

    q_ref = articulation.reference_configuration()
    kin_ref = articulation.forward_kinematics(q_ref)
    assert jnp.allclose(kin_ref.bodies.position, reference.position, atol=1.0e-14)
    assert jnp.allclose(kin_ref.bodies.orientation, reference.orientation, atol=1.0e-14)

    rng = np.random.default_rng(304)
    v = jnp.asarray(rng.normal(size=(articulation.nv,)), dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q_ref, v, jnp.asarray(0.3, dtype=jnp.float64)
    )
    _assert_jvp_and_motion_and_subspaces(articulation, q, v)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "translation_mask,rotation_mode,expected_widths",
    (
        ((True, True, False), "axial-1", (3, 3)),
        ((False, False, True), "axial-1", (2, 2)),
        ((False, False, False), "euler-2", (2, 2)),
        ((True, False, False), "euler-2", (3, 3)),
        ((False, False, False), "spherical", (4, 3)),
        ((True, True, True), "spherical", (7, 6)),
        ((True, False, True), "none", (2, 2)),
    ),
    ids=(
        "planar",
        "cylindrical",
        "euler-2",
        "trans-euler-2",
        "spherical",
        "full-6dof",
        "trans-only",
    ),
)
def test_d6_joint_modes_kinematics_jvp_motion_and_subspaces(
    translation_mask: tuple[bool, bool, bool],
    rotation_mode: Any,
    expected_widths: tuple[int, int],
) -> None:
    body_ids, bodies, reference = _custom_bodies(3, fixed_indices=(0,), seed=404)
    # Non-identity SO(3) joint reference frames.
    angle_1 = 0.6
    angle_2 = -0.4
    r1 = np.asarray(
        [
            [np.cos(angle_1), -np.sin(angle_1), 0.0],
            [np.sin(angle_1), np.cos(angle_1), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    r2 = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle_2), -np.sin(angle_2)],
            [0.0, np.sin(angle_2), np.cos(angle_2)],
        ],
        dtype=np.float64,
    )
    frames = np.stack((r1, r2 @ r1), axis=0)
    d6_plan = D6JointSetPlan(
        jnp.asarray([31, 32], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
        jnp.asarray([[0.25, -0.15, 0.35], [-0.4, 0.2, 0.1]], dtype=jnp.float64),
        reference_frames=jnp.asarray(frames, dtype=jnp.float64),
        translation_mask=translation_mask,
        rotation_mode=rotation_mode,
    )
    graph = phx.discretization.RigidJointGraphPlan(d6=d6_plan).prepare(bodies, reference)
    plan = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([31, 32], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
    )
    articulation = plan.prepare(graph, reference)
    qw, vw = expected_widths
    assert articulation.nq == 2 * qw
    assert articulation.nv == 2 * vw
    assert articulation.edge_q_widths == (qw, qw)
    assert articulation.edge_v_widths == (vw, vw)
    assert articulation.has_multi_dof_joints
    assert not articulation.is_scalar_fixed_tree

    q_ref = articulation.reference_configuration()
    kin_ref = articulation.forward_kinematics(q_ref)
    assert jnp.allclose(kin_ref.bodies.position, reference.position, atol=1.0e-14)
    assert jnp.allclose(kin_ref.bodies.orientation, reference.orientation, atol=1.0e-14)

    rng = np.random.default_rng(405)
    v = jnp.asarray(rng.normal(size=(articulation.nv,)), dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q_ref, v, jnp.asarray(0.35, dtype=jnp.float64)
    )
    _assert_jvp_and_motion_and_subspaces(articulation, q, v)


@pytest.mark.strict_jax
def test_loop_joint_ids_admission_and_validation() -> None:
    body_ids, bodies, reference = _custom_bodies(3, fixed_indices=(0,), seed=505)
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
        distance=phx.discretization.DistanceJointSetPlan(
            jnp.asarray([99], dtype=jnp.int64),
            body_ids[:1],
            body_ids[2:],
            jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 1.0, 0.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)

    # Admitted when loop_joint_ids declares the closure.
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([41, 42], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
        loop_joint_ids=(99,),
    ).prepare(graph, reference)
    assert articulation.loop_joint_ids == (99,)

    # Refused when loop_joint_ids omits the extra joint.
    with pytest.raises(ValueError, match="neither selected tree edges"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
        ).prepare(graph, reference)

    # Refused when loop_joint_ids declares an absent joint.
    with pytest.raises(ValueError, match="loop joint IDs are absent"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            loop_joint_ids=(99, 777),
        ).prepare(graph, reference)

    # Refused when loop_joint_ids overlaps tree joint_ids.
    with pytest.raises(ValueError, match="disjoint from tree joint_ids"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            loop_joint_ids=(41,),
        )

    # Refused on invalid root_motion selector or fixed/free mismatch.
    with pytest.raises(ValueError, match="root_motion"):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            root_motion="floating",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(
        ValueError, match="Free articulation root body must not be marked fixed"
    ):
        ReducedArticulationPlan(
            int(body_ids[0]),
            jnp.asarray([41, 42], dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            root_motion="free",
            loop_joint_ids=(99,),
        ).prepare(graph, reference)


@pytest.mark.strict_jax
def test_manifold_state_geometry_with_nq_neq_nv() -> None:
    body_ids, bodies, reference = _custom_bodies(4, fixed_indices=(), seed=606)
    graph = phx.discretization.RigidJointGraphPlan(
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([51], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[1:2],
            jnp.asarray([[0.1, 0.2, 0.3]], dtype=jnp.float64),
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([52], dtype=jnp.int64),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[0.4, -0.2, 0.1]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([53], dtype=jnp.int64),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[-0.1, 0.3, 0.2]], dtype=jnp.float64),
            translation_mask=(True, False, False),
            rotation_mode="spherical",
        ),
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([51, 52, 53], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
        root_motion="free",
    ).prepare(graph, reference)
    # Free root (7/6) + ball (4/3) + hinge (1/1) + D6 trans+spherical (5/4) = (17, 14)
    assert articulation.nq == 17
    assert articulation.nv == 14
    layout = articulation.state_layout
    assert layout is not None
    assert layout.size == 31
    assert layout.local_size == 28
    assert layout.tangent_size == 28
    geometry = layout.geometry

    rng = np.random.default_rng(607)
    q0 = articulation.reference_configuration()
    v0 = jnp.asarray(rng.normal(scale=0.3, size=(articulation.nv,)), dtype=jnp.float64)
    state = articulation.pack_state(q0, v0)
    assert geometry.contains(state)
    assert not geometry.contains(
        state.at[3:7].set(jnp.asarray([2.0, 0.0, 0.0, 0.0], dtype=jnp.float64))
    )

    local = jnp.asarray(
        rng.normal(scale=0.25, size=(layout.local_size,)), dtype=jnp.float64
    )
    direction = jnp.asarray(
        rng.normal(scale=0.2, size=(layout.local_size,)), dtype=jnp.float64
    )
    cotangent = jnp.asarray(
        rng.normal(scale=0.4, size=(layout.tangent_size,)), dtype=jnp.float64
    )

    point = geometry.retract(state, local)
    assert geometry.contains(point)
    recovered = geometry.inverse_retract(state, point)
    assert jnp.allclose(recovered, local, atol=1.0e-12)

    # Double-cover invariance of inverse_retract and cut_locus_margin.
    flipped_point = point
    for qs, qe in articulation.quaternion_q_slices:
        flipped_point = flipped_point.at[qs:qe].set(-flipped_point[qs:qe])
    assert jnp.allclose(
        geometry.inverse_retract(state, flipped_point), local, atol=1.0e-12
    )
    assert jnp.allclose(
        geometry.cut_locus_margin(state, point),
        geometry.cut_locus_margin(state, flipped_point),
        atol=1.0e-13,
    )

    # Direct differential, VJP duality, and transport checks under strict_jax.
    pushed = geometry.retraction_jvp(state, local, direction)
    recovered_dir = geometry.retraction_inverse_jvp(state, point, pushed)
    assert jnp.allclose(recovered_dir, direction, atol=1.0e-11)
    pulled_covec = geometry.retraction_vjp(state, local, cotangent)
    assert jnp.allclose(
        jnp.dot(cotangent, pushed), jnp.dot(pulled_covec, direction), atol=1.0e-12
    )
    transported = geometry.transport_tangent(state, point, pushed)
    transport_pullback = geometry.transport_cotangent_pullback(state, point, cotangent)
    assert jnp.allclose(
        geometry.transport_tangent(point, state, transported), pushed, atol=1.0e-12
    )
    assert jnp.allclose(
        jnp.dot(cotangent, transported),
        jnp.dot(transport_pullback, pushed),
        atol=1.0e-12,
    )
    assert float(geometry.cut_locus_margin(state, point)) > 0.0

    # Verify AbstractStateGeometry chart_evidence & transport_evidence helpers.
    with phx.config.context(phx.config.NumericsConfig(dtype_promotion="standard")):
        chart = geometry.chart_evidence(state, local, direction, cotangent)
        assert chart.valid
        assert float(chart.inverse_roundtrip_residual) < 1.0e-12
        assert float(chart.forward_inverse_differential_residual) < 1.0e-11
        assert float(chart.vjp_duality_residual) < 1.0e-12
        transport = geometry.transport_evidence(state, point, pushed, cotangent)
        assert transport.valid

    # Ambient tangent projection maps R^{nq+nv} -> R^{2*nv}.
    q_dot = articulation.configuration_velocity_map(q0, direction[: articulation.nv])
    ambient = jnp.concatenate((q_dot, direction[articulation.nv :]))
    projected = geometry.project_tangent(state, ambient)
    assert jnp.allclose(projected, direction, atol=1.0e-12)

    # Cut-locus refusal on quaternion and hinge slices.
    bad_quat = local.at[3:6].set(jnp.asarray([jnp.pi, 0.0, 0.0], dtype=jnp.float64))
    with pytest.raises(Exception, match="cut locus"):
        geometry.retract(state, bad_quat)
    hinge_v = articulation._hinge_v_indices[0]
    with pytest.raises(Exception, match="principal-angle cut locus"):
        geometry.retract(state, local.at[hinge_v].set(jnp.pi))


@pytest.mark.strict_jax
def test_lifted_joint_coordinates_two_free_root_forest_multi_turn() -> None:
    # Two FREE roots (14 q, 12 v) plus one hinge edge (nq=15, nv=13).
    body_ids, bodies, reference = _custom_bodies(3, fixed_indices=(), seed=707)
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([61], dtype=jnp.int64),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[0.2, -0.1, 0.3]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        )
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([61], dtype=jnp.int64),
        jnp.asarray([body_ids[1]], dtype=jnp.int64),
        jnp.asarray([body_ids[2]], dtype=jnp.int64),
        root_body_ids=(int(body_ids[0]), int(body_ids[1])),
        root_motions=("free", "free"),
    ).prepare(graph, reference)
    assert articulation.nq == 15 and articulation.nv == 13
    assert articulation.quaternion_q_slices == ((3, 7), (10, 14))
    assert articulation.quaternion_v_slices == ((3, 6), (9, 12))

    lifted = PreparedLiftedJointCoordinates(articulation)
    assert lifted.quaternion_q_slices == articulation.quaternion_q_slices
    assert lifted.quaternion_v_slices == articulation.quaternion_v_slices
    state = lifted.initial_state()
    q0 = articulation.reference_configuration()
    # Full turn (+2*pi) on the hinge while both free roots translate and rotate.
    v = jnp.asarray(
        [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, -0.3, 0.2, 0.1, -0.5, 0.3, 0.2, 2.0 * np.pi],
        dtype=jnp.float64,
    )
    upd = lifted.advance(q0, state, v, jnp.asarray(1.0, dtype=jnp.float64))
    assert bool(upd.successful)
    assert int(upd.accepted_state.winding[14]) == 1
    assert jnp.allclose(upd.lifted_configuration[14], 2.0 * np.pi, atol=1.0e-12)
    assert jnp.allclose(jnp.linalg.norm(upd.configuration[3:7]), 1.0, atol=1.0e-13)
    assert jnp.allclose(jnp.linalg.norm(upd.configuration[10:14]), 1.0, atol=1.0e-13)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "translation_mask,rotation_mode",
    (
        ((False, False, False), "none"),
        ((True, False, False), "none"),
        ((True, True, False), "axial-1"),
        ((False, False, True), "axial-1"),
        ((False, False, False), "euler-2"),
        ((True, False, False), "euler-2"),
        ((False, False, False), "spherical"),
        ((True, True, True), "spherical"),
    ),
    ids=(
        "fixed-d6",
        "slide-x",
        "planar",
        "cylindrical",
        "universal",
        "trans-euler-2",
        "spherical",
        "free-6dof",
    ),
)
def test_d6_residuals_and_endpoint_jacobian_blocks_stay_1_to_1(
    translation_mask: tuple[bool, bool, bool],
    rotation_mode: Any,
) -> None:
    body_ids, bodies, reference = _custom_bodies(3, fixed_indices=(0,), seed=808)
    angle = 0.55
    frame = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    d6_plan = D6JointSetPlan(
        jnp.asarray([71, 72], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
        jnp.asarray([[0.2, -0.1, 0.3], [-0.25, 0.15, -0.05]], dtype=jnp.float64),
        reference_frames=jnp.asarray(
            np.stack((frame, frame.T), axis=0), dtype=jnp.float64
        ),
        translation_mask=translation_mask,
        rotation_mode=rotation_mode,
    )
    graph = phx.discretization.RigidJointGraphPlan(d6=d6_plan).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([71, 72], dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
    ).prepare(graph, reference)

    rng = np.random.default_rng(809)
    q_ref = articulation.reference_configuration()
    v = jnp.asarray(rng.normal(scale=0.35, size=(articulation.nv,)), dtype=jnp.float64)
    q = articulation.integrate_configuration(
        q_ref, v, jnp.asarray(1.0, dtype=jnp.float64)
    )
    kin = articulation.forward_kinematics(q, v).bodies

    res = graph.residuals(kin)
    packed = graph.pack_residuals(res)
    assert packed.shape == (graph.row_layout.row_count,)
    assert float(jnp.max(jnp.abs(packed), initial=0.0)) < 1.0e-12

    # Bipartite coloring of the 3-body chain: body 0 is fixed (-1), body 1 color 0, body 2 color 1.
    body_colors = jnp.asarray([-1, 0, 1], dtype=jnp.int32)
    left_blocks, right_blocks = graph.endpoint_jacobian_blocks(
        lambda inc: graph.velocity_residuals(kin, inc.translation, inc.rotation),
        body_colors,
        jnp.float64,
    )
    assert left_blocks.shape == (2, 6, 6)
    assert right_blocks.shape == (2, 6, 6)

    # Verify packed velocity residuals match endpoint blocks exactly on a random mobile twist.
    twists = jnp.asarray(rng.normal(size=(graph.mobile_count, 6)), dtype=jnp.float64)
    vel_res = graph.pack_residuals(
        graph.velocity_residuals(kin, twists[:, :3], twists[:, 3:])
    )
    full_twists = (
        jnp.zeros((3, 6), dtype=jnp.float64).at[graph.mobile_indices].set(twists)
    )
    left_ep, right_ep = graph.layout_endpoints()
    rows_per_joint = 6 - d6_plan.velocity_width
    expected_parts = []
    for slot in range(2):
        val = (
            left_blocks[slot, :rows_per_joint] @ full_twists[left_ep[slot]]
            + right_blocks[slot, :rows_per_joint] @ full_twists[right_ep[slot]]
        )
        expected_parts.append(val)
    expected = (
        jnp.concatenate(expected_parts, axis=0)
        if expected_parts
        else jnp.zeros((0,), dtype=jnp.float64)
    )
    assert jnp.allclose(vel_res, expected, rtol=1.0e-12, atol=1.0e-12)
    # Non-D6 graphs retain None D6 fields (zero PyTree impact).
    _, non_d6_ref, non_d6_art = _chain()
    non_d6_res = non_d6_art.graph.residuals(non_d6_ref)
    assert non_d6_res.d6_translation is None and non_d6_res.d6_rotation is None
