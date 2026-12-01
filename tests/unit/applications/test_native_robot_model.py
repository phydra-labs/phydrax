#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native robot model, scalar joint laws, stops, winding, and URDF lowering."""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import DimensionalScaleContract
from phydrax.applications.robotics._fixed_body_route import FixedBodyRoutePlan
from phydrax.applications.robotics._native_model import (
    _remap_drives,
    _remap_multidof_drives,
    graft_rigid_payload,
    lower_native_robot_tree,
    mount_spinner_rotor,
    NativeTreeJoint,
    RobotAdaptation,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
)
from phydrax.applications.robotics._urdf import (
    parse_urdf_text,
    URDFCollisionPolicy,
    URDFImportError,
    URDFJointMotor,
    URDFStaticPlane,
)
from phydrax.circuit import CoupledInductancePlan
from phydrax.discretization import reduced_forward_dynamics
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle._articulated_multidof_laws import (
    D6JointLimitPlan,
    JointDrivePerformanceEnvelope,
    MultiDOFJointDampingPlan,
    MultiDOFJointDrivePlan,
    MultiDOFJointFrictionPlan,
    MultiDOFVelocityLimitPlan,
    SwingConeLimitPlan,
    SwingPyramidLimitPlan,
)
from phydrax.discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
    TendonWrapPlan,
)
from phydrax.discretization.particle._rigid_joint_coordinates import (
    LiftedJointCoordinateState,
)
from phydrax.discretization.particle._rigid_joint_laws import (
    ElectromechanicalJointMotorPlan,
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointFrictionPlan,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from phydrax.discretization.particle._rigid_joints import MimicJointCouplingPlan
from phydrax.discretization.particle._rigid_unilateral import (
    JointVelocityLimitPlan,
    ReducedJointStopPlan,
)
from phydrax.discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    QuantizedSubgridSDFPlan,
)
from phydrax.geometry import TriangleBVH, TriangleMesh
from phydrax.geometry._convex_core import ConvexCoreParameters
from phydrax.geometry._scene_query import HeightFieldGeometrySpec
from phydrax.interchange._report import AdapterStatus


_BODIES = RobotNameIDMap(("base", "carriage", "link"))
_JOINTS = RobotNameIDMap(("elbow", "slide"))
_BASE, _CARRIAGE, _LINK = _BODIES.ids
_ELBOW, _SLIDE = _JOINTS.ids


def _frames() -> RobotFramePlan:
    return RobotFramePlan(
        RobotNameIDMap(("tool",)),
        np.asarray([_LINK], dtype=np.int64),
        np.asarray([[0.5, 0.0, 0.0]]),
        np.asarray([[1.0, 0.0, 0.0, 0.0]]),
    )


def _direct_model(**components: Any) -> Any:
    # base (fixed) --slide along x--> carriage --elbow about z at x=1--> link
    return lower_native_robot_tree(
        "direct",
        _BODIES,
        np.asarray([10.0, 2.0, 1.0]),
        np.stack((np.eye(3), 0.2 * np.eye(3), np.diag([0.01, 0.1, 0.1]))),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (3, 1)),
        "base",
        (
            NativeTreeJoint(
                "slide", "prismatic", "base", "carriage", axis=(1.0, 0.0, 0.0)
            ),
            NativeTreeJoint(
                "elbow",
                "hinge",
                "carriage",
                "link",
                anchor=(1.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        _frames(),
        **components,
    )


def _dof(prepared: Any, joint_id: int) -> int:
    edges = [int(value) for value in np.asarray(prepared.articulation.joint_ids)]
    return prepared.articulation.joint_velocity_slices[edges.index(joint_id)].start


def test_direct_model_prepares_reference_and_manifest() -> None:
    model = _direct_model()
    prepared = model.prepare()
    articulation = prepared.articulation
    zero = articulation.forward_kinematics(articulation.zero_configuration())

    assert articulation.nq == articulation.nv == 2
    assert zero.finite
    assert jnp.allclose(zero.bodies.position, prepared.reference.position)
    assert model.manifest.capabilities == ("fixed-base-reduced-tree",)
    assert model.manifest.hinge_count == 1
    assert model.manifest.prismatic_count == 1
    assert model.manifest.frame_count == 1
    assert prepared.motors is None and prepared.stops is None
    assert prepared.coordinates.hinge_dof_indices == (_dof(prepared, _ELBOW),)
    assert _direct_model().model_id == model.model_id


def test_named_frame_follows_lifted_hinge_rotation() -> None:
    prepared = _direct_model().prepare()
    articulation = prepared.articulation
    frames = prepared.model.frames
    configuration = jnp.zeros((2,)).at[_dof(prepared, _ELBOW)].set(0.5 * math.pi)
    tool = articulation.frame_transform(
        configuration, int(np.asarray(frames.body_ids)[0]), frames.local_transforms()[0]
    )

    # The link COM sits 0.5 m beyond the elbow and the tool 0.5 m beyond the COM.
    assert jnp.allclose(tool[:3, 3], jnp.asarray([1.0, 1.0, 0.0]), atol=1.0e-12)
    assert jnp.allclose(tool[:3, 0], jnp.asarray([0.0, 1.0, 0.0]), atol=1.0e-12)


def test_compiled_query_receives_the_prepared_articulation_as_dynamic_input() -> None:
    articulation = _direct_model().prepare().articulation
    configuration = jnp.asarray([0.1, 0.4])
    velocity = jnp.asarray([0.2, -0.3])
    effort = jnp.asarray([0.5, -0.1])
    gravity = jnp.asarray([0.0, -9.81, 0.0])

    def query(
        value: Any, q: jax.Array, v: jax.Array, tau: jax.Array, g: jax.Array
    ) -> Any:
        return reduced_forward_dynamics(value, q, v, tau, g)

    # One ahead-of-time executable; the articulation is an argument, not a constant.
    executable = (
        jax.jit(query)
        .lower(articulation, configuration, velocity, effort, gravity)
        .compile()
    )
    result = executable(articulation, configuration, velocity, effort, gravity)
    eager = reduced_forward_dynamics(
        articulation, configuration, velocity, effort, gravity
    )
    assert bool(result.successful) and bool(eager.successful)
    np.testing.assert_allclose(
        result.acceleration, eager.acceleration, rtol=1.0e-10, atol=1.0e-12
    )

    # Updated mass properties reach that same executable: nothing was captured.
    masses = articulation.graph.bodies.mass_properties.masses
    heavier = eqx.tree_at(
        lambda value: value.graph.bodies.mass_properties.masses,
        articulation,
        2.0 * masses,
    )
    updated = executable(heavier, configuration, velocity, effort, gravity)
    expected = reduced_forward_dynamics(heavier, configuration, velocity, effort, gravity)
    assert bool(updated.successful)
    np.testing.assert_allclose(
        updated.acceleration, expected.acceleration, rtol=1.0e-10, atol=1.0e-12
    )
    assert not np.allclose(updated.acceleration, result.acceleration)


def test_massless_world_anchor_is_refused_without_invented_mass() -> None:
    model = _direct_model()
    particles = type(model.particles)(
        np.asarray(_BODIES.ids, dtype=np.int64),
        np.asarray([0.0, 2.0, 1.0]),
        ambient_dimension=3,
        active_mask=np.asarray([False, True, True]),
    )
    with pytest.raises(ValueError, match="massless world anchor"):
        type(model)(
            particles,
            model.bodies,
            model.joints,
            model.articulation,
            model.reference,
            model.dimensions,
            model.body_names,
            model.joint_names,
            model.frames,
        )


def test_motor_transmission_order_saturation_and_power() -> None:
    motors = ScalarJointMotorPlan(
        np.asarray([_ELBOW, _SLIDE, _SLIDE], dtype=np.int64),
        np.asarray([-2.0, 3.0, 1.0]),
        effort_limit=np.asarray([5.0, np.inf, 0.0]),
        command_lower=np.asarray([-1.0, -np.inf, -1.0]),
        command_upper=np.asarray([1.0, np.inf, 1.0]),
    )
    model = _direct_model(
        actuator_names=RobotNameIDMap(("a-elbow", "b-slide", "c-disabled")),
        motors=motors,
    )
    prepared = model.prepare()
    elbow, slide = _dof(prepared, _ELBOW), _dof(prepared, _SLIDE)
    velocity = jnp.zeros((2,)).at[elbow].set(0.5).at[slide].set(-2.0)
    command = jnp.asarray([4.0, 1.5, 0.7])
    assert prepared.motors is not None
    evaluation = prepared.motors.evaluate(command, velocity)

    # Elbow: clip 4 -> 1, gear -2 -> -2, limit 5 keeps -2.
    assert jnp.allclose(evaluation.actuator_effort, jnp.asarray([-2.0, 4.5, 0.0]))
    assert jnp.allclose(evaluation.generalized_effort[elbow], -2.0)
    assert jnp.allclose(evaluation.generalized_effort[slide], 4.5)
    assert evaluation.command_saturated.tolist() == [True, False, False]
    assert evaluation.disabled.tolist() == [False, False, True]
    assert jnp.allclose(evaluation.source_power, -2.0 * 0.5 + 4.5 * -2.0)
    assert jnp.allclose(
        evaluation.source_power, jnp.vdot(evaluation.generalized_effort, velocity)
    )
    compiled = eqx.filter_jit(prepared.motors.evaluate)(command, velocity)
    assert jnp.array_equal(compiled.generalized_effort, evaluation.generalized_effort)
    assert "stateless-scalar-joint-motors" in model.manifest.capabilities


def test_motor_command_gradient_vanishes_only_beyond_saturation() -> None:
    motors = ScalarJointMotorPlan(
        np.asarray([_ELBOW], dtype=np.int64), 2.0, effort_limit=3.0
    )
    prepared = _direct_model(
        actuator_names=RobotNameIDMap(("motor",)), motors=motors
    ).prepare()
    assert prepared.motors is not None
    elbow = _dof(prepared, _ELBOW)

    def effort(command: jax.Array) -> jax.Array:
        assert prepared.motors is not None
        return prepared.motors.evaluate(command, jnp.zeros((2,))).generalized_effort[
            elbow
        ]

    assert jnp.allclose(jax.grad(lambda u: effort(u[None]))(jnp.asarray(1.0)), 2.0)
    assert jnp.allclose(jax.grad(lambda u: effort(u[None]))(jnp.asarray(2.0)), 0.0)


def test_executed_damping_effort_and_dissipation() -> None:
    damping = ScalarJointDampingPlan(
        np.asarray([_ELBOW, _SLIDE], dtype=np.int64), np.asarray([0.3, 4.0])
    )
    prepared = _direct_model(damping=damping).prepare()
    assert prepared.damping is not None
    elbow, slide = _dof(prepared, _ELBOW), _dof(prepared, _SLIDE)
    velocity = jnp.zeros((2,)).at[elbow].set(2.0).at[slide].set(-0.5)
    evaluation = prepared.damping.evaluate(velocity)

    assert jnp.allclose(evaluation.generalized_effort[elbow], -0.6)
    assert jnp.allclose(evaluation.generalized_effort[slide], 2.0)
    assert jnp.allclose(evaluation.dissipation_rate, 0.3 * 4.0 + 4.0 * 0.25)
    assert jnp.allclose(
        jnp.vdot(evaluation.generalized_effort, velocity), -evaluation.dissipation_rate
    )
    assert evaluation.successful


def test_stop_rows_are_affine_dual_and_exact_on_lifted_paths() -> None:
    stops = ReducedJointStopPlan(
        np.asarray([_ELBOW, _SLIDE], dtype=np.int64),
        np.asarray([-np.inf, -0.2]),
        np.asarray([7.0, 0.4]),
    )
    prepared = _direct_model(stops=stops).prepare()
    rows = prepared.stops
    assert rows is not None
    elbow, slide = _dof(prepared, _ELBOW), _dof(prepared, _SLIDE)
    lifted = jnp.zeros((2,)).at[elbow].set(2.0 * math.pi).at[slide].set(0.1)
    gaps = rows.gaps(lifted)

    assert rows.capacity == 4
    assert rows.row_valid.tolist() == [False, True, True, True]
    assert rows.row_units == ("rad", "rad", "m", "m")
    assert jnp.allclose(gaps, jnp.asarray([0.0, 7.0 - 2.0 * math.pi, 0.3, 0.3]))

    velocity = jnp.asarray([0.7, -1.3])
    impulse = jnp.asarray([5.0, 2.0, 3.0, 0.5])
    assert jnp.allclose(
        jnp.vdot(rows.row_velocity(velocity), impulse),
        jnp.vdot(velocity, rows.generalized_impulse(impulse)),
    )
    assert jnp.allclose(rows.generalized_impulse(impulse)[elbow], -2.0)
    operator = rows.jacobian_operator()
    assert jnp.allclose(operator.mv(velocity), rows.row_velocity(velocity))

    start = lifted
    end = lifted.at[slide].set(0.6)
    fractions = jnp.linspace(0.0, 1.0, 33)
    sampled = jax.vmap(lambda s: rows.gaps(start + s * (end - start)))(fractions)
    assert jnp.allclose(
        rows.path_minimum_gaps(start, end), jnp.min(sampled, axis=0), atol=1.0e-14
    )
    assert rows.path_minimum_gaps(start, end)[3] < 0.0


def test_lifted_winding_follows_actual_full_turn_increment() -> None:
    prepared = _direct_model().prepare()
    coordinates = prepared.coordinates
    articulation = prepared.articulation
    elbow = _dof(prepared, _ELBOW)
    source = jnp.zeros((2,)).at[elbow].set(0.25)
    velocity = jnp.zeros((2,)).at[elbow].set(2.0 * math.pi)
    state = coordinates.initial_state()
    update = coordinates.advance(source, state, velocity, jnp.asarray(1.0))

    assert update.successful
    assert jnp.allclose(update.configuration, source, atol=1.0e-12)
    assert jnp.array_equal(
        update.configuration,
        articulation.integrate_configuration(source, velocity, 1.0),
    )
    assert update.accepted_state.winding.tolist()[elbow] == 1
    assert jnp.allclose(
        update.lifted_configuration[elbow], 0.25 + 2.0 * math.pi, atol=1.0e-12
    )
    reverse = coordinates.advance(
        update.configuration, update.accepted_state, -velocity, jnp.asarray(1.0)
    )
    assert reverse.accepted_state.winding.tolist()[elbow] == 0

    halves = coordinates.advance(source, state, velocity, jnp.asarray(0.5))
    continued = coordinates.advance(
        halves.configuration, halves.accepted_state, velocity, jnp.asarray(0.5)
    )
    assert jnp.array_equal(
        continued.accepted_state.winding, update.accepted_state.winding
    )
    principal, split_state, valid = coordinates.split(update.lifted_configuration)
    assert valid
    assert jnp.allclose(principal, update.configuration, atol=1.0e-12)
    assert jnp.array_equal(split_state.winding, update.accepted_state.winding)


def test_lifted_winding_refuses_counter_overflow_and_keeps_history() -> None:
    prepared = _direct_model().prepare(maximum_turns=1)
    coordinates = prepared.coordinates
    elbow = _dof(prepared, _ELBOW)
    state = LiftedJointCoordinateState(jnp.zeros((2,), jnp.int32).at[elbow].set(1))
    velocity = jnp.zeros((2,)).at[elbow].set(2.0 * math.pi)
    update = coordinates.advance(jnp.zeros((2,)), state, velocity, jnp.asarray(1.0))

    assert not update.within_range
    assert not update.successful
    assert jnp.array_equal(update.accepted_state.winding, state.winding)
    _, _, valid = coordinates.split(jnp.zeros((2,)).at[elbow].set(5.0 * math.pi))
    assert not valid


def test_collision_declaration_requires_complete_materials_and_valid_shapes() -> None:
    materials = RobotContactMaterialTable(
        np.asarray([[1, 1]], dtype=np.int64), np.asarray([0.8]), np.asarray([0.6])
    )
    names = RobotNameIDMap(("capsule", "sphere"))
    kinds = (ArticulatedPrimitiveKind.CAPSULE, ArticulatedPrimitiveKind.SPHERE)
    first = np.asarray([[-0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    second = np.asarray([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    plan = RobotCollisionGeometryPlan(
        names,
        kinds,
        np.asarray([_LINK, _CARRIAGE], dtype=np.int64),
        first,
        second,
        np.asarray([0.05, 0.1]),
        np.asarray([1, 1], dtype=np.int64),
        materials=materials,
        plane_names=RobotNameIDMap(("floor",)),
        plane_normals=np.asarray([[0.0, 0.0, 1.0]]),
        plane_offsets=np.asarray([-1.0]),
        plane_material_ids=np.asarray([1], dtype=np.int64),
    )
    model = _direct_model(collision=plan)

    assert "body-attached-sphere-capsule-collision" in model.manifest.capabilities
    assert "static-plane-collision" in model.manifest.capabilities
    with pytest.raises(ValueError, match="no entry for materials"):
        RobotCollisionGeometryPlan(
            names,
            kinds,
            np.asarray([_LINK, _CARRIAGE], dtype=np.int64),
            first,
            second,
            np.asarray([0.05, 0.1]),
            np.asarray([1, 2], dtype=np.int64),
            materials=materials,
        )
    with pytest.raises(ValueError, match="distinct endpoints"):
        RobotCollisionGeometryPlan(
            names,
            kinds,
            np.asarray([_LINK, _CARRIAGE], dtype=np.int64),
            second,
            second,
            np.asarray([0.05, 0.1]),
            np.asarray([1, 1], dtype=np.int64),
            materials=materials,
        )
    with pytest.raises(ValueError, match="dynamic_friction"):
        RobotContactMaterialTable(
            np.asarray([[1, 1]], dtype=np.int64), np.asarray([0.5]), np.asarray([0.6])
        )


_SPHERE_ARM = """
<robot name="sphere-arm">
  <link name="base">
    <inertial><mass value="4"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>
  <link name="arm">
    <inertial><origin xyz="0.3 0 0"/><mass value="1"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/></inertial>
    <collision name="tip"><origin xyz="0.6 0 0" rpy="0 0.3 0"/>
      <geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <link name="slider">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="0" velocity="2"/>
  </joint>
  <joint name="rail" type="prismatic">
    <parent link="arm"/><child link="slider"/><origin xyz="0.6 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.1" upper="0.2" effort="30" velocity="1"/>
    <dynamics damping="1.5"/>
  </joint>
</robot>
"""


_ARM_COLLISION = "/robot/links/arm/collision/0"


def _sphere_policy(**options: Any) -> URDFCollisionPolicy:
    return URDFCollisionPolicy(
        RobotContactMaterialTable(
            np.asarray([[0, 0], [0, 7]], dtype=np.int64),
            np.asarray([0.9, 0.7]),
            np.asarray([0.6, 0.5]),
        ),
        {"arm": 0},
        planes=(URDFStaticPlane("floor", (0.0, 0.0, 1.0), -0.5, 7),),
        **options,
    )


def test_urdf_lowers_sphere_collision_motor_damping_and_explicit_stops() -> None:
    adaptation = parse_urdf_text(
        _SPHERE_ARM,
        root_policy="fixed_world",
        joint_stops="native-unilateral-stops",
        motors=(
            URDFJointMotor("rail-drive", "rail", gear=-2.0, command_upper=10.0),
            URDFJointMotor("shoulder-drive", "shoulder"),
        ),
        collision=_sphere_policy(exclude_jointed_links=True),
    )
    model = adaptation.model
    assert isinstance(adaptation, RobotAdaptation)
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert model.collision is not None
    arm = int(model.body_names.id_for_name("arm"))
    assert np.asarray(model.collision.body_ids).tolist() == [arm]
    assert np.allclose(np.asarray(model.collision.local_first), [[0.3, 0.0, 0.0]])
    assert np.allclose(np.asarray(model.collision.radii), [0.05])
    assert adaptation.evidence.collisions[0].source_name == "tip"
    assert adaptation.evidence.collisions[0].origin_rpy_rad == (0.0, 0.3, 0.0)
    assert model.collision.excluded_body_pairs.shape == (2, 2)

    assert model.motors is not None
    assert model.actuator_names.names == ("rail-drive", "shoulder-drive")
    assert np.allclose(np.asarray(model.motors.effort_limit), [30.0, 0.0])
    assert np.allclose(np.asarray(model.motors.gear), [-2.0, 1.0])

    assert model.damping is not None
    rail = int(model.joint_names.id_for_name("rail"))
    assert np.asarray(model.damping.joint_ids).tolist() == [rail]
    assert model.stops is not None
    assert np.allclose(np.asarray(model.stops.lower), [-0.1, -1.0])
    assert np.allclose(np.asarray(model.stops.upper), [0.2, 1.0])

    # Without a collision policy the URDF sphere is an interpretation-changing
    # loss that the caller must waive explicitly.
    evidence_only = parse_urdf_text(
        _SPHERE_ARM,
        root_policy="fixed_world",
        waived_loss_paths=(_ARM_COLLISION,),
    )
    assert evidence_only.report.status == AdapterStatus.DECLARED_LOSS
    assert evidence_only.model.stops is None
    assert evidence_only.model.collision is None
    assert evidence_only.model.motors is None
    assert evidence_only.model.model_id != model.model_id


def test_urdf_requested_collision_refuses_unsupported_shapes_unwaivably() -> None:
    meshed = _SPHERE_ARM.replace('<sphere radius="0.05"/>', '<mesh filename="arm.stl"/>')
    path = "/robot/links/arm/collision/0/geometry/mesh"
    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(
            meshed,
            root_policy="fixed_world",
            collision=_sphere_policy(),
            waived_loss_paths=(path,),
        )
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert caught.value.report is not None
    assert {loss.path for loss in caught.value.report.negotiation.unwaived_losses} == {
        path
    }

    unrequested = parse_urdf_text(
        meshed,
        root_policy="fixed_world",
        waived_loss_paths=("/robot/links/arm/collision/0",),
    )
    assert unrequested.model.collision is None
    assert unrequested.report.status == AdapterStatus.DECLARED_LOSS


def test_urdf_transmission_is_unwaivable_once_motors_are_requested() -> None:
    transmitted = _SPHERE_ARM.replace("</robot>", '<transmission name="t"/></robot>')
    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(
            transmitted,
            root_policy="fixed_world",
            motors=(URDFJointMotor("drive", "rail"),),
            collision=_sphere_policy(),
            waived_loss_paths=("/robot/transmission/0",),
        )
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert caught.value.report is not None
    assert caught.value.evidence is not None
    assert caught.value.evidence.motors[0].command_lower == -math.inf
    assert caught.value.report.negotiation.waived_losses == ()
    assert {loss.path for loss in caught.value.report.negotiation.unwaived_losses} == {
        "/robot/transmission/0"
    }
    accepted = parse_urdf_text(
        transmitted,
        root_policy="fixed_world",
        collision=_sphere_policy(),
        waived_loss_paths=("/robot/transmission/0",),
    )
    assert accepted.report.status == AdapterStatus.DECLARED_LOSS
    with pytest.raises(ValueError, match="revolute, continuous, or prismatic"):
        parse_urdf_text(
            _SPHERE_ARM,
            root_policy="fixed_world",
            motors=(URDFJointMotor("drive", "missing"),),
        )


def test_urdf_declaration_order_does_not_change_the_model() -> None:
    reordered = _SPHERE_ARM.replace('<link name="slider">', '<link name="__marker__">')
    # Move the slider link declaration ahead of the base link.
    slider_start = reordered.index('<link name="__marker__">')
    slider_end = reordered.index("</link>", slider_start) + len("</link>")
    slider = reordered[slider_start:slider_end].replace("__marker__", "slider")
    reordered = reordered[:slider_start] + reordered[slider_end:]
    reordered = reordered.replace('<link name="base">', slider + '\n  <link name="base">')
    first = parse_urdf_text(
        _SPHERE_ARM, root_policy="fixed_world", collision=_sphere_policy()
    )
    second = parse_urdf_text(
        reordered, root_policy="fixed_world", collision=_sphere_policy()
    )

    assert first.model.model_id == second.model.model_id
    assert first.evidence.source_id != second.evidence.source_id


def test_robot_adaptation_requires_matching_model_identity() -> None:
    adaptation = parse_urdf_text(
        _SPHERE_ARM, root_policy="fixed_world", collision=_sphere_policy()
    )
    other = _direct_model()
    with pytest.raises(ValueError, match="target the native model"):
        RobotAdaptation(other, adaptation.report, adaptation.evidence)


def test_fixed_descendants_own_no_scalar_law_or_stop_rows() -> None:
    welded = _SPHERE_ARM.replace(
        "</robot>",
        """
  <link name="tool">
    <inertial><origin xyz="0.05 0 0" rpy="0.2 0 0"/><mass value="0.2"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial>
  </link>
  <joint name="weld" type="fixed">
    <parent link="slider"/><child link="tool"/><origin xyz="0.1 0 0" rpy="0 0 0.4"/>
  </joint>
</robot>""",
    )
    model = parse_urdf_text(
        welded, root_policy="fixed_world", collision=_sphere_policy()
    ).model
    prepared = model.prepare()
    weld = model.joint_names.id_for_name("weld")

    assert prepared.articulation.nq == 2
    assert model.manifest.fixed_count == 1
    with pytest.raises(ValueError, match="fixed edge"):
        ReducedJointStopPlan(
            np.asarray([weld], dtype=np.int64), np.asarray([-1.0]), np.asarray([1.0])
        ).prepare(prepared.articulation)
    with pytest.raises(ValueError, match="hinge or prismatic"):
        type(model)(
            model.particles,
            model.bodies,
            model.joints,
            model.articulation,
            model.reference,
            model.dimensions,
            model.body_names,
            model.joint_names,
            model.frames,
            damping=ScalarJointDampingPlan(np.asarray([weld], dtype=np.int64), 1.0),
        )
    with pytest.raises(ValueError, match="revolute, continuous, or prismatic"):
        parse_urdf_text(
            welded,
            root_policy="fixed_world",
            motors=(URDFJointMotor("weld-drive", "weld"),),
        )


def test_floating_base_and_multi_root_forest_models() -> None:
    floating = lower_native_robot_tree(
        "floating-arm",
        _BODIES,
        np.asarray([10.0, 2.0, 1.0]),
        np.stack((np.eye(3), 0.2 * np.eye(3), np.diag([0.01, 0.1, 0.1]))),
        np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.5, 0.0, 1.0]]),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (3, 1)),
        "base",
        (
            NativeTreeJoint(
                "slide", "prismatic", "base", "carriage", axis=(1.0, 0.0, 0.0)
            ),
            NativeTreeJoint(
                "elbow",
                "hinge",
                "carriage",
                "link",
                anchor=(1.0, 0.0, 1.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        _frames(),
        root_motion="free",
    )
    assert floating.manifest.capabilities == ("floating-base-reduced-tree",)
    assert floating.manifest.root_count == 1
    assert not bool(np.any(np.asarray(floating.bodies.fixed_mask)))
    prepared_floating = floating.prepare()
    assert prepared_floating.articulation.nq == 9
    assert prepared_floating.articulation.nv == 8
    fk_ref = prepared_floating.articulation.forward_kinematics(
        prepared_floating.articulation.reference_configuration()
    )
    assert jnp.allclose(fk_ref.bodies.position, prepared_floating.reference.position)

    # Multi-root forest: fixed arm (base -> link) + free object (box).
    forest_bodies = RobotNameIDMap(("base", "box", "link"))
    base_id = int(forest_bodies.id_for_name("base"))
    box_id = int(forest_bodies.id_for_name("box"))
    link_id = int(forest_bodies.id_for_name("link"))
    forest_frames = RobotFramePlan(
        RobotNameIDMap(("box-origin", "tool")),
        np.asarray([box_id, link_id], dtype=np.int64),
        np.zeros((2, 3), dtype=np.float64),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (2, 1)),
    )
    forest = lower_native_robot_tree(
        "forest",
        forest_bodies,
        np.asarray([5.0, 1.0, 2.0]),
        np.broadcast_to(np.eye(3), (3, 3, 3)),
        np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.5], [1.0, 0.0, 0.0]]),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (3, 1)),
        "base",
        (
            NativeTreeJoint(
                "shoulder",
                "hinge",
                "base",
                "link",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        forest_frames,
        root_body_names=("base", "box"),
        root_motions=("fixed", "free"),
    )
    assert forest.manifest.root_count == 2
    assert set(forest.manifest.capabilities) == {
        "fixed-base-reduced-tree",
        "floating-base-reduced-tree",
        "reduced-forest",
    }
    fixed_mask = np.asarray(forest.bodies.fixed_mask)
    assert bool(fixed_mask[base_id]) and not bool(fixed_mask[box_id])
    prepared_forest = forest.prepare()
    assert prepared_forest.articulation.nq == 8
    assert prepared_forest.articulation.nv == 7
    fk_forest = prepared_forest.articulation.forward_kinematics(
        prepared_forest.articulation.reference_configuration()
    )
    assert jnp.allclose(fk_forest.bodies.position, prepared_forest.reference.position)


def test_ball_d6_loops_mimics_armature_drives_friction_and_velocity_limits() -> None:
    bodies = RobotNameIDMap(("arm1", "arm2", "ball_link", "base", "d6_link"))
    arm1_id = int(bodies.id_for_name("arm1"))
    frames = RobotFramePlan(
        RobotNameIDMap(("tip",)),
        np.asarray([arm1_id], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]]),
    )
    joint_names = RobotNameIDMap(
        ("ball_j", "d6_j", "hinge_follower", "hinge_leader", "loop_weld")
    )
    leader_id = int(joint_names.id_for_name("hinge_leader"))
    follower_id = int(joint_names.id_for_name("hinge_follower"))
    ball_id = int(joint_names.id_for_name("ball_j"))
    loop_id = int(joint_names.id_for_name("loop_weld"))

    model = lower_native_robot_tree(
        "full-featured",
        bodies,
        np.asarray([1.5, 1.2, 0.8, 10.0, 0.6]),
        np.broadcast_to(0.1 * np.eye(3), (5, 3, 3)),
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (5, 1)),
        "base",
        (
            NativeTreeJoint(
                "hinge_leader",
                "hinge",
                "base",
                "arm1",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "hinge_follower",
                "hinge",
                "arm1",
                "arm2",
                anchor=(1.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "ball_j", "ball", "base", "ball_link", anchor=(0.0, 0.5, 0.0)
            ),
            NativeTreeJoint(
                "d6_j",
                "d6",
                "base",
                "d6_link",
                anchor=(0.0, 0.0, 0.5),
                translation_mask=(True, True, False),
                rotation_mode="axial-1",
                reference_frame=np.eye(3, dtype=np.float64),
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        loop_joints=(NativeTreeJoint("loop_weld", "fixed", "arm2", "ball_link"),),
        mimics=MimicJointCouplingPlan(
            np.asarray([follower_id], dtype=np.int64),
            np.asarray([leader_id], dtype=np.int64),
            np.asarray([2.0], dtype=np.float64),
            np.asarray([0.1], dtype=np.float64),
        ),
        armature=JointArmaturePlan(
            np.asarray([0.05, 0.02], dtype=np.float64),
            joint_ids=np.asarray([leader_id, ball_id], dtype=np.int64),
        ),
        drives=ImplicitJointDrivePlan(
            np.asarray([leader_id], dtype=np.int64),
            np.asarray([50.0], dtype=np.float64),
            np.asarray([5.0], dtype=np.float64),
        ),
        joint_friction=JointFrictionPlan(
            np.asarray([leader_id, follower_id], dtype=np.int64),
            np.asarray([0.3, 0.4], dtype=np.float64),
        ),
        velocity_limits=JointVelocityLimitPlan(
            np.asarray([leader_id], dtype=np.int64),
            np.asarray([-3.0], dtype=np.float64),
            np.asarray([3.0], dtype=np.float64),
        ),
    )
    manifest = model.manifest
    assert manifest.hinge_count == 2
    assert manifest.ball_count == 1
    assert manifest.d6_count == 1
    assert manifest.loop_joint_count == 1
    assert manifest.mimic_count == 1
    assert manifest.armature_count == 2
    assert manifest.drive_count == 1
    assert manifest.friction_joint_count == 2
    assert manifest.velocity_limit_count == 1
    expected_caps = {
        "fixed-base-reduced-tree",
        "ball-joint",
        "d6-joint",
        "closed-loop-bilateral",
        "mimic-coupling",
        "joint-armature",
        "implicit-drives",
        "joint-friction",
        "velocity-limits",
    }
    assert expected_caps <= set(manifest.capabilities)

    prepared = model.prepare()
    # 2 hinges (2,2) + 1 ball (4,3) + 1 planar d6 (3,3) -> nq=9, nv=8
    assert prepared.articulation.nq == 9
    assert prepared.articulation.nv == 8
    assert prepared.loop_joint_ids == (loop_id,)
    assert prepared.prepared_loop_joints is not None
    assert prepared.mimics is not None
    assert prepared.prepared_armature is not None
    assert prepared.prepared_drives is not None
    assert prepared.prepared_joint_friction is not None
    assert prepared.prepared_velocity_limits is not None

    arm_diag = prepared.prepared_armature.diagonal_augmentation()
    assert arm_diag.shape == (8,)
    assert float(jnp.sum(arm_diag)) == pytest.approx(0.05 + 3.0 * 0.02)

    q_zero = prepared.articulation.zero_configuration()
    v_zero = jnp.zeros((8,), dtype=jnp.float64)
    drive_diag, drive_tau = prepared.prepared_drives.implicit_terms(
        q_zero, v_zero, jnp.asarray([0.5]), jnp.asarray([0.0]), 0.01
    )
    assert drive_diag.shape == (8,) and drive_tau.shape == (8,)
    assert float(jnp.max(drive_tau)) == pytest.approx(25.0)

    lo_imp, hi_imp = prepared.prepared_joint_friction.impulse_bounds(0.1)
    np.testing.assert_allclose(lo_imp, [-0.03, -0.04])
    np.testing.assert_allclose(hi_imp, [0.03, 0.04])

    v_gaps = prepared.prepared_velocity_limits.velocity_gaps(v_zero)
    np.testing.assert_allclose(v_gaps, [3.0, 3.0])


def test_closed_loop_four_bar_linkage_prepares_with_redundant_rows() -> None:
    # Tree-only models keep allow_redundant_constraints=False.
    assert not _direct_model().joints.allow_redundant_constraints

    # Planar 4-bar linkage: 1 fixed base + 3 mobile links (18 mobile rigid-body
    # coordinates) constrained by 3 tree hinges + 1 loop hinge = 20 rows > 18.
    bodies = RobotNameIDMap(("base", "coupler", "crank", "rocker"))
    coupler_id = int(bodies.id_for_name("coupler"))
    frames = RobotFramePlan(
        RobotNameIDMap(("coupler-mid",)),
        np.asarray([coupler_id], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]]),
    )
    model = lower_native_robot_tree(
        "four-bar",
        bodies,
        np.asarray([10.0, 1.0, 1.0, 1.0]),
        np.broadcast_to(0.1 * np.eye(3), (4, 3, 3)),
        np.asarray(
            [
                [0.0, 0.0, 0.0],  # base
                [0.5, 1.0, 0.0],  # coupler
                [0.0, 0.5, 0.0],  # crank
                [1.0, 0.5, 0.0],  # rocker
            ]
        ),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (4, 1)),
        "base",
        (
            NativeTreeJoint(
                "j_crank",
                "hinge",
                "base",
                "crank",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "j_coupler",
                "hinge",
                "crank",
                "coupler",
                anchor=(0.0, 1.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "j_rocker",
                "hinge",
                "base",
                "rocker",
                anchor=(1.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        loop_joints=(
            NativeTreeJoint(
                "j_loop",
                "hinge",
                "coupler",
                "rocker",
                anchor=(1.0, 1.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
        ),
    )
    assert model.joints.allow_redundant_constraints
    assert model.loop_joints is not None
    assert model.loop_joints.allow_redundant_constraints
    assert model.joints.constraint_count == 20

    prepared = model.prepare()
    assert prepared.articulation.nq == 3
    assert prepared.articulation.nv == 3
    assert prepared.prepared_loop_joints is not None
    zero = prepared.articulation.forward_kinematics(
        prepared.articulation.zero_configuration()
    )
    assert zero.finite
    residuals = prepared.prepared_loop_joints.residuals(zero.bodies)
    np.testing.assert_allclose(np.asarray(residuals.hinge_anchor), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(residuals.hinge_axis), 0.0, atol=1.0e-12)


def _unit_box_sdf() -> Any:
    h = 0.08
    verts = np.asarray(
        [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    bvh = TriangleBVH(TriangleMesh(verts, faces))
    return build_quantized_subgrid_sdf(
        bvh, QuantizedSubgridSDFPlan(coarse_dims=(6, 6, 6), subgrid_size=2)
    )


def test_contact_material_table_torsional_and_rolling_friction_and_pair_tables() -> None:
    pairs = np.asarray([[0, 0], [0, 1], [1, 1]], dtype=np.int64)
    static = np.asarray([0.8, 0.7, 0.6], dtype=np.float64)
    dynamic = np.asarray([0.6, 0.5, 0.4], dtype=np.float64)
    plain = RobotContactMaterialTable(pairs, static, dynamic)
    explicit_zero = RobotContactMaterialTable(
        pairs, static, dynamic, torsional_friction=0.0, rolling_friction=0.0
    )
    assert plain.plan_id == explicit_zero.plan_id
    assert not plain.has_torsional_friction
    assert not plain.has_rolling_friction
    assert plain.square_torsional_table([0, 1]) is None

    rich = RobotContactMaterialTable(
        pairs,
        static,
        dynamic,
        torsional_friction=np.asarray([0.05, 0.03, 0.02], dtype=np.float64),
        rolling_friction=np.asarray([0.01, 0.008, 0.004], dtype=np.float64),
    )
    assert rich.plan_id != plain.plan_id
    assert rich.has_torsional_friction and rich.has_rolling_friction

    pair_01 = rich.pair_parameters(0, 1)
    assert float(pair_01.torsional_friction) == pytest.approx(0.03)
    assert float(pair_01.rolling_friction) == pytest.approx(0.008)
    pair_11 = rich.pair_parameters(1, 1)
    assert float(pair_11.torsional_friction) == pytest.approx(0.02)
    assert float(pair_11.rolling_friction) == pytest.approx(0.004)

    square_table = rich.to_contact_material_pair_table()
    np.testing.assert_allclose(
        np.asarray(square_table.torsional_friction),
        [[0.05, 0.03], [0.03, 0.02]],
    )
    np.testing.assert_allclose(
        np.asarray(square_table.rolling_friction),
        [[0.01, 0.008], [0.008, 0.004]],
    )
    tors_square = rich.square_torsional_table([0, 1])
    assert tors_square is not None
    np.testing.assert_allclose(tors_square, [[0.05, 0.03], [0.03, 0.02]])

    with pytest.raises(ValueError, match="torsional_friction"):
        RobotContactMaterialTable(pairs, static, dynamic, torsional_friction=-0.1)
    with pytest.raises(ValueError, match="rolling_friction"):
        RobotContactMaterialTable(pairs, static, dynamic, rolling_friction=np.nan)
    with pytest.raises(TypeError, match="real numbers, not bool"):
        RobotContactMaterialTable(pairs, static, dynamic, torsional_friction=True)


def test_collision_plan_convex_cores_subgrid_sdf_and_height_fields() -> None:
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8], dtype=np.float64),
        np.asarray([0.6], dtype=np.float64),
        torsional_friction=np.asarray([0.04], dtype=np.float64),
    )
    sdf = _unit_box_sdf()
    hfield = HeightFieldGeometrySpec(
        np.asarray([[0.0, 0.1, 0.0], [0.1, 0.2, 0.1], [0.0, 0.1, 0.0]], dtype=np.float64),
        row_scale=0.5,
        column_scale=0.5,
        height_scale=0.25,
        thickness=0.05,
    )
    box_core = ConvexCoreParameters.box(np.asarray([0.1, 0.08, 0.05], dtype=np.float64))
    cyl_core = ConvexCoreParameters.cylinder(0.05, 0.12)
    ell_core = ConvexCoreParameters.ellipsoid(
        np.asarray([0.09, 0.06, 0.04], dtype=np.float64)
    )
    q_rot = np.asarray([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64)
    ident = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    plan = RobotCollisionGeometryPlan(
        RobotNameIDMap(("a_sphere", "b_box", "c_cyl", "d_ell", "e_sdf")),
        (
            ArticulatedPrimitiveKind.SPHERE,
            ArticulatedPrimitiveKind.BOX,
            ArticulatedPrimitiveKind.CYLINDER,
            ArticulatedPrimitiveKind.ELLIPSOID,
            ArticulatedPrimitiveKind.SUBGRID_SDF,
        ),
        np.asarray([_CARRIAGE, _CARRIAGE, _LINK, _LINK, _LINK], dtype=np.int64),
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [-0.1, 0.0, 0.0],
                [0.2, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [-0.1, 0.0, 0.0],
                [0.2, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.asarray(
            [0.05, math.sqrt(0.01 + 0.0064 + 0.0025), math.hypot(0.05, 0.12), 0.09, 0.14],
            dtype=np.float64,
        ),
        np.zeros((5,), dtype=np.int64),
        materials=materials,
        local_orientations=np.asarray(
            [ident, q_rot, ident, q_rot, ident], dtype=np.float64
        ),
        convex_cores=(None, box_core, cyl_core, ell_core, None),
        subgrid_sdfs=(sdf,),
        primitive_sdf_indices=np.asarray([-1, -1, -1, -1, 0], dtype=np.int64),
        height_fields=(hfield,),
    )
    model = _direct_model(collision=plan)
    assert {
        "body-attached-convex-core-collision",
        "body-attached-subgrid-sdf-collision",
        "static-heightfield-collision",
        "torsional-contact-friction",
    } <= set(model.manifest.capabilities)
    prepared = model.prepare()
    assert prepared.collision is not None
    assert prepared.collision.convex_cores is not None
    assert prepared.collision.local_orientations is not None
    assert len(prepared.collision.subgrid_sdfs) == 1

    # Validation refusals: missing convex_cores for BOX, missing SDF for SUBGRID_SDF, non-unit quat.
    with pytest.raises(ValueError, match="convex_cores"):
        RobotCollisionGeometryPlan(
            RobotNameIDMap(("bad_box",)),
            (ArticulatedPrimitiveKind.BOX,),
            np.asarray([_LINK], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0.1], dtype=np.float64),
            np.asarray([0], dtype=np.int64),
            materials=materials,
        )
    with pytest.raises(ValueError, match="SUBGRID_SDF"):
        RobotCollisionGeometryPlan(
            RobotNameIDMap(("bad_sdf",)),
            (ArticulatedPrimitiveKind.SUBGRID_SDF,),
            np.asarray([_LINK], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0.1], dtype=np.float64),
            np.asarray([0], dtype=np.int64),
            materials=materials,
        )
    with pytest.raises(ValueError, match="unit quaternions"):
        RobotCollisionGeometryPlan(
            RobotNameIDMap(("bad_q",)),
            (ArticulatedPrimitiveKind.SPHERE,),
            np.asarray([_LINK], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0.1], dtype=np.float64),
            np.asarray([0], dtype=np.int64),
            materials=materials,
            local_orientations=np.asarray([[2.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        )


def test_multidof_laws_tendons_and_electromechanical_motors_on_native_model() -> None:
    bodies = RobotNameIDMap(("arm1", "arm2", "ball_link", "base", "d6_link"))
    base_id = int(bodies.id_for_name("base"))
    arm1_id = int(bodies.id_for_name("arm1"))
    arm2_id = int(bodies.id_for_name("arm2"))
    ball_link_id = int(bodies.id_for_name("ball_link"))
    frames = RobotFramePlan(
        RobotNameIDMap(("arm1_frame", "arm2_frame")),
        np.asarray([arm1_id, arm2_id], dtype=np.int64),
        np.asarray([[0.2, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (2, 1)),
    )
    joint_names = RobotNameIDMap(("ball_j", "d6_j", "hinge1", "hinge2"))
    ball_id = int(joint_names.id_for_name("ball_j"))
    d6_id = int(joint_names.id_for_name("d6_j"))
    h1_id = int(joint_names.id_for_name("hinge1"))
    h2_id = int(joint_names.id_for_name("hinge2"))

    def _build(**extra: Any) -> Any:
        return lower_native_robot_tree(
            "multiphysics",
            bodies,
            np.asarray([1.5, 1.2, 0.8, 10.0, 0.6], dtype=np.float64),
            np.broadcast_to(0.1 * np.eye(3, dtype=np.float64), (5, 3, 3)),
            np.asarray(
                [
                    [1.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (5, 1)),
            "base",
            (
                NativeTreeJoint(
                    "hinge1",
                    "hinge",
                    "base",
                    "arm1",
                    anchor=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                ),
                NativeTreeJoint(
                    "hinge2",
                    "hinge",
                    "arm1",
                    "arm2",
                    anchor=(1.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                ),
                NativeTreeJoint(
                    "ball_j", "ball", "base", "ball_link", anchor=(0.0, 0.5, 0.0)
                ),
                NativeTreeJoint(
                    "d6_j",
                    "d6",
                    "base",
                    "d6_link",
                    anchor=(0.0, 0.0, 0.5),
                    translation_mask=(True, True, False),
                    rotation_mode="axial-1",
                    reference_frame=np.eye(3, dtype=np.float64),
                ),
            ),
            DimensionalScaleContract.si(),
            frames,
            **extra,
        )

    route = FixedBodyRoutePlan(("cable_0",), (0, 2), (base_id, arm2_id))
    wrap = TendonWrapPlan(
        (0,),
        (arm1_id,),
        ("sphere",),
        np.asarray([[0.0, 0.15, 0.0]], dtype=np.float64),
        np.asarray([0.05], dtype=np.float64),
    )
    spatial = SpatialTendonPlan(
        route, wraps=wrap, rest_length=1.0, stiffness=25.0, damping=1.0
    )
    spatial_pos = np.asarray([[0.0, 0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float64)
    fixed_tendon = FixedTendonPlan(
        (0, 2),
        np.asarray([h1_id, h2_id], dtype=np.int64),
        np.asarray([1.0, -0.5], dtype=np.float64),
        tendon_names=("fixed_t0",),
        stiffness=15.0,
        damping=0.5,
        lower_limit=-1.0,
        upper_limit=1.0,
    )
    em_motors = ElectromechanicalJointMotorPlan(
        np.asarray([h1_id, h2_id], dtype=np.int64),
        CoupledInductancePlan(
            np.asarray([[0.02, 0.002], [0.002, 0.025]], dtype=np.float64),
            np.asarray([[3.0, 0.0], [0.0, 4.0]], dtype=np.float64),
            ("coil_h1", "coil_h2"),
        ),
        torque_constant_nm_per_a=np.asarray([0.1, 0.08], dtype=np.float64),
        gear_ratio=np.asarray([10.0, 8.0], dtype=np.float64),
    )
    for limit_plan in (
        SwingConeLimitPlan(np.asarray([ball_id], dtype=np.int64), 0.7, 0.5),
        SwingPyramidLimitPlan(
            np.asarray([ball_id], dtype=np.int64), -0.6, 0.6, -0.4, 0.4
        ),
        D6JointLimitPlan(
            np.asarray([ball_id, d6_id], dtype=np.int64),
            swing_y_limit=np.asarray([0.7, np.inf], dtype=np.float64),
            swing_z_limit=np.asarray([0.5, np.inf], dtype=np.float64),
        ),
    ):
        model = _build(
            multidof_limits=limit_plan,
            multidof_drives=MultiDOFJointDrivePlan(
                np.asarray([ball_id], dtype=np.int64),
                angular_stiffness=12.0,
                angular_damping=1.5,
            ),
            multidof_damping=MultiDOFJointDampingPlan(
                np.asarray([ball_id], dtype=np.int64), 0.25
            ),
            multidof_friction=MultiDOFJointFrictionPlan(
                np.asarray([ball_id], dtype=np.int64), 0.1
            ),
            multidof_velocity_limits=MultiDOFVelocityLimitPlan(
                np.asarray([ball_id], dtype=np.int64), max_angular_speed=6.0
            ),
            fixed_tendons=fixed_tendon,
            spatial_tendons=spatial,
            spatial_tendon_local_positions=spatial_pos,
            electromechanical_motors=em_motors,
        )
        assert {
            "multidof-joint-limits",
            "multidof-joint-drives",
            "multidof-joint-damping",
            "multidof-joint-friction",
            "multidof-velocity-limits",
            "fixed-tendons",
            "spatial-tendons",
            "electromechanical-joint-motors",
        } <= set(model.manifest.capabilities)
        prepared = model.prepare()
        assert prepared.prepared_multidof_limits is not None
        assert prepared.prepared_multidof_drives is not None
        assert prepared.prepared_multidof_damping is not None
        assert prepared.prepared_multidof_friction is not None
        assert prepared.prepared_multidof_velocity_limits is not None
        assert prepared.prepared_fixed_tendons is not None
        assert prepared.prepared_spatial_tendons is not None
        assert prepared.prepared_electromechanical_motors is not None

    # Omitting spatial_tendon_local_positions defaults to body COM zeros cleanly;
    # passing local positions without spatial_tendons fails closed.
    default_spatial = _build(spatial_tendons=spatial)
    assert default_spatial.spatial_tendon_local_positions is not None
    np.testing.assert_allclose(
        np.asarray(default_spatial.spatial_tendon_local_positions), 0.0
    )
    with pytest.raises(ValueError, match="spatial_tendon_local_positions"):
        _build(spatial_tendon_local_positions=spatial_pos)
    with pytest.raises(ValueError, match="BALL or D6"):
        _build(
            multidof_damping=MultiDOFJointDampingPlan(
                np.asarray([h1_id], dtype=np.int64), 0.2
            )
        )
    with pytest.raises(ValueError, match="hinge or prismatic"):
        _build(
            electromechanical_motors=ElectromechanicalJointMotorPlan(
                np.asarray([ball_id], dtype=np.int64),
                CoupledInductancePlan(
                    np.asarray([[0.01]], dtype=np.float64),
                    np.asarray([[2.0]], dtype=np.float64),
                    ("bad_coil",),
                ),
                torque_constant_nm_per_a=0.1,
            )
        )
    assert ball_link_id >= 0


def test_graft_and_mount_preserve_convex_sdf_tendons_multidof_and_em_motors() -> None:
    bodies = RobotNameIDMap(("arm1", "arm2", "ball_link", "base"))
    base_id = int(bodies.id_for_name("base"))
    arm1_id = int(bodies.id_for_name("arm1"))
    arm2_id = int(bodies.id_for_name("arm2"))
    joint_names = RobotNameIDMap(("ball_j", "hinge1", "hinge2"))
    ball_id = int(joint_names.id_for_name("ball_j"))
    h1_id = int(joint_names.id_for_name("hinge1"))
    h2_id = int(joint_names.id_for_name("hinge2"))

    frames = RobotFramePlan(
        RobotNameIDMap(("arm1_mount",)),
        np.asarray([arm1_id], dtype=np.int64),
        np.asarray([[0.15, 0.05, 0.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8], dtype=np.float64),
        np.asarray([0.6], dtype=np.float64),
        torsional_friction=np.asarray([0.05], dtype=np.float64),
    )
    sdf = _unit_box_sdf()
    hfield = HeightFieldGeometrySpec(
        np.zeros((3, 3), dtype=np.float64),
        row_scale=0.5,
        column_scale=0.5,
        height_scale=0.1,
    )
    q_box = np.asarray([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64)
    collision = RobotCollisionGeometryPlan(
        RobotNameIDMap(("arm1_box", "arm2_sdf")),
        (ArticulatedPrimitiveKind.BOX, ArticulatedPrimitiveKind.SUBGRID_SDF),
        np.asarray([arm1_id, arm2_id], dtype=np.int64),
        np.asarray([[0.1, 0.05, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[0.1, 0.05, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([0.15, 0.14], dtype=np.float64),
        np.asarray([0, 0], dtype=np.int64),
        materials=materials,
        local_orientations=np.asarray([q_box, [1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        convex_cores=(
            ConvexCoreParameters.box(np.asarray([0.1, 0.08, 0.05], dtype=np.float64)),
            None,
        ),
        subgrid_sdfs=(sdf,),
        primitive_sdf_indices=np.asarray([-1, 0], dtype=np.int64),
        height_fields=(hfield,),
    )
    route = FixedBodyRoutePlan(("tendon_a",), (0, 2), (arm1_id, arm2_id))
    wrap = TendonWrapPlan(
        (0,),
        (arm1_id,),
        ("sphere",),
        np.asarray([[0.25, 0.12, 0.0]], dtype=np.float64),
        np.asarray([0.04], dtype=np.float64),
    )
    spatial = SpatialTendonPlan(route, wraps=wrap, rest_length=0.5, stiffness=20.0)
    spatial_locals = np.asarray([[0.05, 0.1, 0.0], [0.0, 0.1, 0.0]], dtype=np.float64)
    fixed_t = FixedTendonPlan(
        (0, 2),
        np.asarray([h1_id, h2_id], dtype=np.int64),
        np.asarray([1.0, 1.0], dtype=np.float64),
        stiffness=10.0,
    )
    mimics = MimicJointCouplingPlan(
        np.asarray([h2_id], dtype=np.int64),
        np.asarray([h1_id], dtype=np.int64),
        np.asarray([1.5], dtype=np.float64),
        np.asarray([0.0], dtype=np.float64),
        natural_frequency=np.asarray([40.0], dtype=np.float64),
        damping_ratio=np.asarray([0.8], dtype=np.float64),
    )
    em_motors = ElectromechanicalJointMotorPlan(
        np.asarray([h2_id, h1_id], dtype=np.int64),
        CoupledInductancePlan(
            np.asarray([[0.02, 0.001], [0.001, 0.03]], dtype=np.float64),
            np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype=np.float64),
            ("c_h2", "c_h1"),
        ),
        torque_constant_nm_per_a=np.asarray([0.09, 0.12], dtype=np.float64),
    )
    base_model = lower_native_robot_tree(
        "rich-base",
        bodies,
        np.asarray([1.5, 1.2, 0.8, 10.0], dtype=np.float64),
        np.broadcast_to(0.1 * np.eye(3, dtype=np.float64), (4, 3, 3)),
        np.asarray(
            [
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (4, 1)),
        "base",
        (
            NativeTreeJoint(
                "hinge1",
                "hinge",
                "base",
                "arm1",
                anchor=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "hinge2",
                "hinge",
                "arm1",
                "arm2",
                anchor=(1.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
            ),
            NativeTreeJoint(
                "ball_j", "ball", "base", "ball_link", anchor=(0.0, 0.5, 0.0)
            ),
        ),
        DimensionalScaleContract.si(),
        frames,
        collision=collision,
        mimics=mimics,
        multidof_limits=SwingConeLimitPlan(
            np.asarray([ball_id], dtype=np.int64), 0.8, 0.8
        ),
        multidof_damping=MultiDOFJointDampingPlan(
            np.asarray([ball_id], dtype=np.int64), 0.2
        ),
        fixed_tendons=fixed_t,
        spatial_tendons=spatial,
        spatial_tendon_local_positions=spatial_locals,
        electromechanical_motors=em_motors,
    )

    # 1) graft_rigid_payload shifts COM of arm1 and preserves world points of box, tendon, wrap.
    grafted = graft_rigid_payload(
        base_model,
        parent_frame="arm1_mount",
        payload_name="sensor_pod",
        mass_kg=0.75,
        com_in_frame_m=(0.12, -0.04, 0.06),
        inertia_about_com_kg_m2=0.005 * np.eye(3, dtype=np.float64),
    )
    assert grafted.collision is not None
    assert grafted.collision.convex_cores is not None
    assert grafted.collision.local_orientations is not None
    assert len(grafted.collision.subgrid_sdfs) == 1
    assert len(grafted.collision.height_fields) == 1
    assert grafted.spatial_tendons is not None
    assert grafted.spatial_tendon_local_positions is not None
    assert grafted.spatial_tendons.wraps is not None
    assert grafted.mimics is not None
    np.testing.assert_allclose(np.asarray(grafted.mimics.natural_frequency), [40.0])

    prep_base = base_model.prepare()
    prep_graft = grafted.prepare()
    q_test = prep_base.articulation.zero_configuration().at[0].set(0.35)
    fk_base = prep_base.articulation.forward_kinematics(q_test)
    fk_graft = prep_graft.articulation.forward_kinematics(q_test)

    # Box center, spatial tendon point 0, and wrap center on arm1 match in world coordinates!
    assert base_model.collision is not None
    base_box_w = (
        fk_base.body_transforms[arm1_id, :3, :3] @ base_model.collision.local_first[0]
        + fk_base.body_transforms[arm1_id, :3, 3]
    )
    graft_box_w = (
        fk_graft.body_transforms[arm1_id, :3, :3] @ grafted.collision.local_first[0]
        + fk_graft.body_transforms[arm1_id, :3, 3]
    )
    np.testing.assert_allclose(graft_box_w, base_box_w, atol=1.0e-12)

    base_tp_w = (
        fk_base.body_transforms[arm1_id, :3, :3] @ spatial_locals[0]
        + fk_base.body_transforms[arm1_id, :3, 3]
    )
    graft_tp_w = (
        fk_graft.body_transforms[arm1_id, :3, :3]
        @ np.asarray(grafted.spatial_tendon_local_positions[0])
        + fk_graft.body_transforms[arm1_id, :3, 3]
    )
    np.testing.assert_allclose(graft_tp_w, base_tp_w, atol=1.0e-12)

    base_wrap_w = (
        fk_base.body_transforms[arm1_id, :3, :3] @ np.asarray(wrap.local_centers[0])
        + fk_base.body_transforms[arm1_id, :3, 3]
    )
    graft_wrap_w = (
        fk_graft.body_transforms[arm1_id, :3, :3]
        @ np.asarray(grafted.spatial_tendons.wraps.local_centers[0])
        + fk_graft.body_transforms[arm1_id, :3, 3]
    )
    np.testing.assert_allclose(graft_wrap_w, base_wrap_w, atol=1.0e-12)

    # 2) mount_spinner_rotor inserts "a_rotor" at ID 0 and remaps every law cleanly!
    mounted = mount_spinner_rotor(
        grafted,
        parent_frame="arm1_mount",
        spinner_name="a_rotor",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.25,
        rotor_inertia_about_com_kg_m2=np.diag([0.002, 0.002, 0.004]),
    )
    assert mounted.body_names.id_for_name("a_rotor") == 0
    assert mounted.joint_names.id_for_name("a_rotor") == 0
    assert mounted.electromechanical_motors is not None
    # Winding order (c_h2, c_h1) is preserved with remapped joint IDs!
    np.testing.assert_array_equal(
        np.asarray(mounted.electromechanical_motors.joint_ids),
        [
            int(mounted.joint_names.id_for_name("hinge2")),
            int(mounted.joint_names.id_for_name("hinge1")),
        ],
    )
    assert mounted.mimics is not None
    np.testing.assert_allclose(np.asarray(mounted.mimics.natural_frequency), [40.0])
    prep_mounted = mounted.prepare()
    assert prep_mounted.collision is not None
    assert prep_mounted.collision.convex_cores is not None
    assert len(prep_mounted.collision.subgrid_sdfs) == 1
    assert prep_mounted.prepared_multidof_limits is not None
    assert prep_mounted.prepared_multidof_damping is not None
    assert prep_mounted.prepared_fixed_tendons is not None
    assert prep_mounted.prepared_spatial_tendons is not None
    assert prep_mounted.prepared_electromechanical_motors is not None
    assert base_id >= 0


def test_remap_drives_and_multidof_drives_preserve_and_permute_performance_envelope() -> (
    None
):
    """H8: joint remapping preserves and permutes 1-DOF and multi-DOF drive envelopes."""
    old_joints = RobotNameIDMap(("j_a", "j_b"))
    id_a = int(old_joints.id_for_name("j_a"))
    id_b = int(old_joints.id_for_name("j_b"))
    # Insert "a_extra" at ID 0 so j_a -> 1 and j_b -> 2; declare drives in [j_b, j_a]
    # order so remapping must both shift IDs AND permute rows [1, 0].
    new_joints = RobotNameIDMap(("a_extra", "j_a", "j_b"))
    new_a = int(new_joints.id_for_name("j_a"))
    new_b = int(new_joints.id_for_name("j_b"))
    assert new_a == 1 and new_b == 2

    # 1-DOF per-joint performance_envelope: row 0 belongs to j_b, row 1 to j_a.
    scalar_env = JointDrivePerformanceEnvelope(
        max_effort=np.asarray([25.0, 12.0], dtype=np.float64),
        max_actuator_velocity=np.asarray([9.0, 4.0], dtype=np.float64),
        velocity_dependent_resistance=np.asarray([0.7, 0.2], dtype=np.float64),
        speed_effort_gradient=np.asarray([0.15, 0.05], dtype=np.float64),
    )
    drives_1d = ImplicitJointDrivePlan(
        np.asarray([id_b, id_a], dtype=np.int64),
        np.asarray([200.0, 100.0], dtype=np.float64),
        np.asarray([10.0, 5.0], dtype=np.float64),
        np.asarray([-30.0, -15.0], dtype=np.float64),
        np.asarray([30.0, 15.0], dtype=np.float64),
        mode="box-constrained",
        performance_envelope=scalar_env,
    )
    remapped_1d = _remap_drives(drives_1d, old_joints, new_joints)
    assert remapped_1d is not None
    assert remapped_1d.performance_envelope is not None
    # Sorted by new ID -> [j_a (id=1), j_b (id=2)].
    np.testing.assert_array_equal(np.asarray(remapped_1d.joint_ids), [new_a, new_b])
    np.testing.assert_allclose(np.asarray(remapped_1d.stiffness), [100.0, 200.0])
    np.testing.assert_allclose(
        np.asarray(remapped_1d.performance_envelope.max_effort), [12.0, 25.0]
    )
    np.testing.assert_allclose(
        np.asarray(remapped_1d.performance_envelope.max_actuator_velocity), [4.0, 9.0]
    )
    np.testing.assert_allclose(
        np.asarray(remapped_1d.performance_envelope.velocity_dependent_resistance),
        [0.2, 0.7],
    )
    np.testing.assert_allclose(
        np.asarray(remapped_1d.performance_envelope.speed_effort_gradient), [0.05, 0.15]
    )

    # Scalar (0-D) envelope is preserved unchanged across remapping.
    shared_env = JointDrivePerformanceEnvelope(max_effort=20.0, max_actuator_velocity=6.0)
    drives_shared = ImplicitJointDrivePlan(
        np.asarray([id_b, id_a], dtype=np.int64),
        np.asarray([80.0, 50.0], dtype=np.float64),
        np.asarray([4.0, 2.0], dtype=np.float64),
        performance_envelope=shared_env,
    )
    remapped_shared = _remap_drives(drives_shared, old_joints, new_joints)
    assert remapped_shared is not None
    assert remapped_shared.performance_envelope is not None
    assert remapped_shared.performance_envelope.envelope_id == shared_env.envelope_id

    # Multi-DOF per-joint (2, 6) performance_envelope permutes cleanly along axis 0!
    md_env = JointDrivePerformanceEnvelope(
        max_effort=np.asarray(
            [
                [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
                [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            ],
            dtype=np.float64,
        ),
        max_actuator_velocity=np.asarray(
            [
                [4.0, 4.5, 5.0, 5.5, 6.0, 6.5],
                [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            ],
            dtype=np.float64,
        ),
        velocity_dependent_resistance=np.asarray(
            [[0.4] * 6, [0.1] * 6], dtype=np.float64
        ),
        speed_effort_gradient=np.asarray([[0.08] * 6, [0.02] * 6], dtype=np.float64),
    )
    md_drives = MultiDOFJointDrivePlan(
        np.asarray([id_b, id_a], dtype=np.int64),
        angular_stiffness=np.asarray([[30.0, 30.0, 30.0], [10.0, 10.0, 10.0]]),
        angular_damping=np.asarray([[3.0, 3.0, 3.0], [1.0, 1.0, 1.0]]),
        performance_envelope=md_env,
    )
    remapped_md = _remap_multidof_drives(md_drives, old_joints, new_joints)
    assert remapped_md is not None
    assert remapped_md.performance_envelope is not None
    np.testing.assert_array_equal(np.asarray(remapped_md.joint_ids), [new_a, new_b])
    np.testing.assert_allclose(
        np.asarray(remapped_md.angular_stiffness),
        [[10.0, 10.0, 10.0], [30.0, 30.0, 30.0]],
    )
    np.testing.assert_allclose(
        np.asarray(remapped_md.performance_envelope.max_effort),
        [
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            [20.0, 21.0, 22.0, 23.0, 24.0, 25.0],
        ],
    )
    np.testing.assert_allclose(
        np.asarray(remapped_md.performance_envelope.speed_effort_gradient),
        [[0.02] * 6, [0.08] * 6],
    )

    # Full-model mount_spinner_rotor preserves per-joint 1-DOF drive envelope!
    model = _direct_model(
        drives=ImplicitJointDrivePlan(
            np.asarray([_SLIDE, _ELBOW], dtype=np.int64),
            np.asarray([120.0, 60.0], dtype=np.float64),
            np.asarray([8.0, 4.0], dtype=np.float64),
            np.asarray([-30.0, -15.0], dtype=np.float64),
            np.asarray([30.0, 15.0], dtype=np.float64),
            performance_envelope=JointDrivePerformanceEnvelope(
                max_effort=np.asarray([30.0, 15.0], dtype=np.float64),
                max_actuator_velocity=np.asarray([5.0, 8.0], dtype=np.float64),
                velocity_dependent_resistance=np.asarray([0.3, 0.1], dtype=np.float64),
                speed_effort_gradient=np.asarray([0.04, 0.09], dtype=np.float64),
            ),
        ),
    )
    mounted = mount_spinner_rotor(
        model,
        parent_frame="tool",
        spinner_name="a_rotor",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.2,
        rotor_inertia_about_com_kg_m2=np.diag([0.001, 0.001, 0.002]),
    )
    assert mounted.drives is not None
    assert mounted.drives.performance_envelope is not None
    elbow_new = int(mounted.joint_names.id_for_name("elbow"))
    slide_new = int(mounted.joint_names.id_for_name("slide"))
    assert elbow_new < slide_new
    np.testing.assert_array_equal(
        np.asarray(mounted.drives.joint_ids), [elbow_new, slide_new]
    )
    np.testing.assert_allclose(
        np.asarray(mounted.drives.performance_envelope.max_effort), [15.0, 30.0]
    )
    np.testing.assert_allclose(
        np.asarray(mounted.drives.performance_envelope.max_actuator_velocity), [8.0, 5.0]
    )


def test_collision_plan_height_field_pose_material_fingerprint_and_validation() -> None:
    """C5: heightfield pose/material fields validate, fingerprint, and survive grafting."""
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0], [0, 3], [3, 3]], dtype=np.int64),
        np.asarray([0.8, 0.7, 0.6], dtype=np.float64),
        np.asarray([0.6, 0.5, 0.4], dtype=np.float64),
    )
    hfield = HeightFieldGeometrySpec(
        np.asarray([[0.0, 0.1], [0.2, 0.3]], dtype=np.float64),
        row_scale=0.5,
        column_scale=0.25,
        height_scale=0.4,
    )
    q_z90 = np.asarray([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], dtype=np.float64)
    plan_a = RobotCollisionGeometryPlan(
        RobotNameIDMap(("tip",)),
        (ArticulatedPrimitiveKind.SPHERE,),
        np.asarray([_LINK], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray([0.05], dtype=np.float64),
        np.asarray([0], dtype=np.int64),
        materials=materials,
        height_fields=(hfield,),
        height_field_positions=np.asarray([[1.0, -0.5, 0.2]], dtype=np.float64),
        height_field_orientations=np.asarray([q_z90], dtype=np.float64),
        height_field_material_ids=np.asarray([3], dtype=np.int64),
    )
    plan_b = RobotCollisionGeometryPlan(
        RobotNameIDMap(("tip",)),
        (ArticulatedPrimitiveKind.SPHERE,),
        np.asarray([_LINK], dtype=np.int64),
        np.zeros((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray([0.05], dtype=np.float64),
        np.asarray([0], dtype=np.int64),
        materials=materials,
        height_fields=(hfield,),
        height_field_positions=np.asarray([[2.0, -0.5, 0.2]], dtype=np.float64),
        height_field_orientations=np.asarray([q_z90], dtype=np.float64),
        height_field_material_ids=np.asarray([3], dtype=np.int64),
    )
    assert plan_a.plan_id != plan_b.plan_id

    grafted = graft_rigid_payload(
        _direct_model(collision=plan_a),
        parent_frame="tool",
        payload_name="pod",
        mass_kg=0.2,
        com_in_frame_m=(0.0, 0.0, 0.0),
        inertia_about_com_kg_m2=0.001 * np.eye(3, dtype=np.float64),
    )
    assert grafted.collision is not None
    np.testing.assert_allclose(
        np.asarray(grafted.collision.height_field_positions), [[1.0, -0.5, 0.2]]
    )
    np.testing.assert_allclose(
        np.asarray(grafted.collision.height_field_orientations), [q_z90], atol=1e-12
    )
    np.testing.assert_array_equal(
        np.asarray(grafted.collision.height_field_material_ids), [3]
    )

    with pytest.raises(ValueError, match="unit quaternions"):
        RobotCollisionGeometryPlan(
            RobotNameIDMap(("tip",)),
            (ArticulatedPrimitiveKind.SPHERE,),
            np.asarray([_LINK], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0.05], dtype=np.float64),
            np.asarray([0], dtype=np.int64),
            materials=materials,
            height_fields=(hfield,),
            height_field_orientations=np.asarray([[2.0, 0.0, 0.0, 0.0]]),
        )
    with pytest.raises(ValueError, match="material table"):
        RobotCollisionGeometryPlan(
            RobotNameIDMap(("tip",)),
            (ArticulatedPrimitiveKind.SPHERE,),
            np.asarray([_LINK], dtype=np.int64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0.05], dtype=np.float64),
            np.asarray([0], dtype=np.int64),
            materials=materials,
            height_fields=(hfield,),
            height_field_material_ids=np.asarray([99], dtype=np.int64),
        )
