#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Reflected joint armature, URDF transmissions, payloads, spinners, and RL motors."""

from __future__ import annotations

import math
from types import ModuleType, SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._physical import DimensionalScaleContract
from phydrax.applications.contact import (
    VelocityLevelArticulatedStepPolicy,
    VelocityLevelArticulatedStepStatus,
)
from phydrax.applications.contact._articulated_step import (
    ArticulatedActuationMode,
    ArticulatedContactStepStatus,
    PreparedArticulatedContactStep,
)
from phydrax.applications.contact._tgs_step import (
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
)
from phydrax.applications.robotics import (
    ElectromechanicalJointMotorPlan,
    ElectromechanicalMotorEvaluation,
    ElectromechanicalMotorStepResult,
    graft_rigid_payload,
    lower_native_robot_tree,
    mount_spinner_rotor,
    MujocoModelAdaptationError,
    NativeRobotModel,
    NativeTreeJoint,
    parse_urdf_text,
    PreparedElectromechanicalJointMotors,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
    URDFImportError,
    URDFJointMotor,
    URDFTransmissionEvidence,
)
from phydrax.applications.robotics._articulated_plant import (
    ArticulatedPlantCommand,
    ArticulatedPlantStepEvidence,
    NativeArticulatedPlantPlan,
    prepare_articulated_plant,
    REVISION_MISMATCH_STATUS,
)
from phydrax.applications.robotics._mujoco_model import (
    _Actuation,
    _ContactLowering,
    _EqualityLowering,
    _executed_semantics,
    _joint_laws,
    _joint_map,
    _refuse_unsupported_inventory,
    _RootTopology,
    _SourceOptions,
    _TendonLowering,
    _TreeJoints,
)
from phydrax.circuit import CoupledInductancePlan
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle import (
    ArticulatedMassStatus,
    JointArmaturePlan,
    prepare_articulated_mass,
    PreparedReducedArticulation,
    reduced_bias_terms,
    reduced_energy,
    reduced_forward_dynamics,
    reduced_inverse_dynamics,
    reduced_mass_matrix,
    reduced_semi_implicit_velocity_euler_step,
    ReducedArticulationState,
    ReducedDynamicsStatus,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from phydrax.discretization.particle._rigid_unilateral import ReducedJointStopPlan
from phydrax.dynamics import PlantStepContext
from phydrax.interchange._report import AdapterStatus
from tests._support.native_articulated import step_policy


pytestmark = pytest.mark.strict_jax


def _quaternion_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = axis / np.linalg.norm(axis)
    half = 0.5 * angle
    return np.asarray(
        (math.cos(half), *(math.sin(half) * unit)),
        dtype=np.float64,
    )


def _rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(value) for value in quaternion)
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _branched_robot_model(
    *,
    armature_by_joint: dict[str, float] | None = None,
    per_dof_armature: np.ndarray | None = None,
    with_motors: bool = False,
) -> NativeRobotModel:
    """Fixed base + welded pedestal + hinge shoulder + prismatic rail + hinge wrist."""

    body_names = RobotNameIDMap(("base", "pedestal", "rail_body", "upper", "wrist"))
    masses = np.asarray([10.0, 2.0, 0.7, 1.5, 0.8], dtype=np.float64)
    inertias = np.stack(
        (
            np.diag([0.5, 0.5, 0.5]),
            np.diag([0.1, 0.12, 0.11]),
            np.diag([0.04, 0.05, 0.06]),
            np.asarray([[0.09, 0.01, 0.0], [0.01, 0.11, 0.005], [0.0, 0.005, 0.12]]),
            np.asarray([[0.03, -0.004, 0.0], [-0.004, 0.04, 0.002], [0.0, 0.002, 0.05]]),
        )
    )
    positions = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.2],
            [0.45, 0.2, 0.25],
            [0.25, 0.0, 0.2],
            [0.6, 0.0, 0.3],
        ],
        dtype=np.float64,
    )
    q_upper = _quaternion_from_axis_angle(np.asarray([0.0, 0.0, 1.0]), 0.35)
    q_wrist = _quaternion_from_axis_angle(np.asarray([1.0, 0.0, 0.0]), -0.25)
    orientations = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            q_upper,
            q_wrist,
        ],
        dtype=np.float64,
    )
    joints = (
        NativeTreeJoint("pedestal_weld", "fixed", "base", "pedestal"),
        NativeTreeJoint(
            "shoulder",
            "hinge",
            "pedestal",
            "upper",
            anchor=(0.0, 0.0, 0.2),
            axis=(0.0, 0.0, 1.0),
        ),
        NativeTreeJoint(
            "rail",
            "prismatic",
            "upper",
            "rail_body",
            anchor=(0.3, 0.1, 0.25),
            axis=(0.0, 1.0, 0.0),
        ),
        NativeTreeJoint(
            "wrist_joint",
            "hinge",
            "upper",
            "wrist",
            anchor=(0.5, 0.0, 0.25),
            axis=(0.0, 1.0, 0.0),
        ),
    )
    frames = RobotFramePlan(
        RobotNameIDMap(("upper_mount", "wrist_tip")),
        np.asarray(
            [
                int(body_names.id_for_name("upper")),
                int(body_names.id_for_name("wrist")),
            ],
            dtype=np.int64,
        ),
        np.asarray([[0.15, -0.05, 0.02], [0.12, 0.0, 0.04]], dtype=np.float64),
        np.asarray(
            [
                _quaternion_from_axis_angle(np.asarray([0.0, 1.0, 0.0]), 0.4),
                [1.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    )
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64), np.asarray([0.8]), np.asarray([0.6])
    )
    collision = RobotCollisionGeometryPlan(
        RobotNameIDMap(("upper_ball",)),
        (ArticulatedPrimitiveKind.SPHERE,),
        np.asarray([int(body_names.id_for_name("upper"))], dtype=np.int64),
        np.asarray([[0.05, 0.02, -0.01]], dtype=np.float64),
        np.asarray([[0.05, 0.02, -0.01]], dtype=np.float64),
        np.asarray([0.04], dtype=np.float64),
        np.asarray([0], dtype=np.int64),
        materials=materials,
    )
    joint_names = RobotNameIDMap(tuple(sorted(joint.name for joint in joints)))
    damping = ScalarJointDampingPlan(
        np.asarray([int(joint_names.id_for_name("shoulder"))], dtype=np.int64),
        np.asarray([0.15], dtype=np.float64),
    )
    stops = ReducedJointStopPlan(
        np.asarray([int(joint_names.id_for_name("rail"))], dtype=np.int64),
        np.asarray([-0.2], dtype=np.float64),
        np.asarray([0.2], dtype=np.float64),
    )
    armature: JointArmaturePlan | None = None
    if armature_by_joint is not None:
        ordered = sorted(armature_by_joint)
        armature = JointArmaturePlan(
            np.asarray([armature_by_joint[name] for name in ordered], dtype=np.float64),
            joint_ids=np.asarray(
                [int(joint_names.id_for_name(name)) for name in ordered],
                dtype=np.int64,
            ),
        )
    elif per_dof_armature is not None:
        armature = JointArmaturePlan(per_dof_armature)
    actuator_names: RobotNameIDMap | None = None
    motors: ScalarJointMotorPlan | None = None
    if with_motors:
        actuator_names = RobotNameIDMap(("m_rail", "m_shoulder", "m_wrist"))
        motors = ScalarJointMotorPlan(
            np.asarray(
                [
                    int(joint_names.id_for_name("rail")),
                    int(joint_names.id_for_name("shoulder")),
                    int(joint_names.id_for_name("wrist_joint")),
                ],
                dtype=np.int64,
            ),
            np.asarray([1.0, 1.0, 1.0], dtype=np.float64),
            effort_limit=np.asarray([30.0, 40.0, 20.0], dtype=np.float64),
        )
    return lower_native_robot_tree(
        "branched",
        body_names,
        masses,
        inertias,
        positions,
        orientations,
        "base",
        joints,
        DimensionalScaleContract.si(),
        frames,
        actuator_names=actuator_names,
        motors=motors,
        damping=damping,
        stops=stops,
        collision=collision,
        armature=armature,
    )


def _dof_index(articulation: PreparedReducedArticulation, joint_id: int) -> int:
    edges = [int(value) for value in np.asarray(articulation.joint_ids)]
    return articulation.joint_velocity_slices[edges.index(joint_id)].start


def test_armature_aba_matches_dense_solve_rnea_and_energy() -> None:
    armature_map = {"shoulder": 0.45, "rail": 1.25, "wrist_joint": 0.08}
    model = _branched_robot_model(armature_by_joint=armature_map)
    assert model.armature is not None
    assert "joint-armature" in model.manifest.capabilities
    prepared = model.prepare()
    articulation = prepared.articulation
    assert prepared.prepared_armature is not None

    q = jnp.asarray([0.42, -0.15, 0.63], dtype=jnp.float64)
    v = jnp.asarray([-0.7, 0.5, 1.1], dtype=jnp.float64)
    tau = jnp.asarray([1.4, -0.8, 0.35], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)
    armature = prepared.prepared_armature.diagonal_augmentation()

    bare_mass = reduced_mass_matrix(articulation, q)
    armed_mass = prepared.mass_matrix(q)
    assert bool(bare_mass.successful) and bool(armed_mass.successful)
    expected_matrix = bare_mass.matrix + jnp.diag(armature)
    np.testing.assert_allclose(armed_mass.matrix, expected_matrix, rtol=1e-13, atol=1e-14)

    factor = prepared.prepare_mass(q)
    assert bool(factor.successful)
    assert bool(factor.is_current(articulation, q, diagonal_augmentation=armature))
    assert not bool(factor.is_current(articulation, q))
    assert not bool(
        factor.is_current(articulation, q, diagonal_augmentation=armature + 1.0e-6)
    )

    stale = factor.apply_inverse(articulation, q, tau)
    assert not bool(stale.successful)
    assert int(stale.status) == int(ArticulatedMassStatus.STALE_BINDING)

    inv_action = factor.apply_inverse(
        articulation, q, tau, diagonal_augmentation=armature
    )
    fwd_action = factor.apply_mass(articulation, q, v, diagonal_augmentation=armature)
    assert bool(inv_action.successful) and bool(fwd_action.successful)
    np.testing.assert_allclose(
        inv_action.value,
        np.linalg.solve(np.asarray(expected_matrix), np.asarray(tau)),
        rtol=1e-11,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        fwd_action.value, expected_matrix @ v, rtol=1e-11, atol=1e-13
    )
    pivot_product = float(
        np.prod(np.asarray(factor.evidence.pivots)[np.asarray(factor.evidence.moving)])
    )
    np.testing.assert_allclose(
        pivot_product, float(np.linalg.det(np.asarray(expected_matrix))), rtol=1e-11
    )

    bias_bare = reduced_bias_terms(articulation, q, v, gravity)
    bias_armed = prepared.bias_terms(q, v, gravity)
    assert bool(bias_armed.successful)
    np.testing.assert_allclose(bias_armed.total, bias_bare.total, rtol=1e-13, atol=1e-14)

    forward = prepared.forward_dynamics(q, v, tau, gravity)
    assert bool(forward.successful)
    expected_acc = np.linalg.solve(
        np.asarray(expected_matrix), np.asarray(tau - bias_armed.total)
    )
    np.testing.assert_allclose(forward.acceleration, expected_acc, rtol=1e-11, atol=1e-12)

    inverse = prepared.inverse_dynamics(q, v, forward.acceleration, gravity)
    assert bool(inverse.successful)
    np.testing.assert_allclose(inverse.generalized_effort, tau, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(
        inverse.mass_effort,
        expected_matrix @ forward.acceleration,
        rtol=1e-11,
        atol=1e-12,
    )
    assert float(inverse.decomposition_residual) <= 1.0e-12

    energy = prepared.energy(q, v, gravity)
    bare_energy = reduced_energy(articulation, q, v, gravity)
    assert bool(energy.successful)
    np.testing.assert_allclose(
        energy.kinetic,
        bare_energy.kinetic + 0.5 * jnp.sum(armature * v * v),
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        energy.kinetic, 0.5 * float(v @ expected_matrix @ v), rtol=1e-12, atol=1e-14
    )

    step = reduced_semi_implicit_velocity_euler_step(
        articulation,
        ReducedArticulationState(q, v),
        tau,
        gravity,
        jnp.asarray(1.0e-3, dtype=jnp.float64),
        diagonal_augmentation=armature,
    )
    assert bool(step.successful)
    assert abs(float(step.diagnostics.energy_defect)) <= float(
        step.diagnostics.allowed_energy_defect
    )


def test_armature_jvp_and_vjp_wrt_q_v_tau_and_armature() -> None:
    articulation = _branched_robot_model().prepare().articulation
    q = jnp.asarray([0.31, -0.12, 0.54], dtype=jnp.float64)
    v = jnp.asarray([-0.4, 0.6, -0.9], dtype=jnp.float64)
    tau = jnp.asarray([0.9, -0.5, 0.7], dtype=jnp.float64)
    armature = jnp.asarray([0.35, 0.9, 0.12], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)

    def aba(q_: Array, v_: Array, tau_: Array, arm_: Array) -> Array:
        return reduced_forward_dynamics(
            articulation, q_, v_, tau_, gravity, diagonal_augmentation=arm_
        ).acceleration

    def dense(q_: Array, v_: Array, tau_: Array, arm_: Array) -> Array:
        mass = reduced_mass_matrix(articulation, q_, diagonal_augmentation=arm_).matrix
        bias = reduced_bias_terms(articulation, q_, v_, gravity).total
        return jnp.linalg.solve(mass, tau_ - bias)

    primals = (q, v, tau, armature)
    tangents = (
        jnp.asarray([0.2, -0.1, 0.3], dtype=jnp.float64),
        jnp.asarray([-0.15, 0.25, 0.05], dtype=jnp.float64),
        jnp.asarray([0.4, 0.1, -0.2], dtype=jnp.float64),
        jnp.asarray([0.05, -0.08, 0.03], dtype=jnp.float64),
    )
    cotangent = jnp.asarray([0.7, -1.1, 0.4], dtype=jnp.float64)

    aba_val, aba_jvp = jax.jvp(aba, primals, tangents)
    dense_val, dense_jvp = jax.jvp(dense, primals, tangents)
    np.testing.assert_allclose(aba_val, dense_val, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(aba_jvp, dense_jvp, rtol=1e-9, atol=1e-11)

    _, aba_vjp = jax.vjp(aba, *primals)
    _, dense_vjp = jax.vjp(dense, *primals)
    for actual, expected in zip(aba_vjp(cotangent), dense_vjp(cotangent), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)

    # Exact derivative wrt armature at zero armature as well.
    zero_arm = jnp.zeros_like(armature)
    grad_aba = jax.grad(lambda a: jnp.vdot(cotangent, aba(q, v, tau, a)))(zero_arm)
    grad_dense = jax.grad(lambda a: jnp.vdot(cotangent, dense(q, v, tau, a)))(zero_arm)
    np.testing.assert_allclose(grad_aba, grad_dense, rtol=1e-9, atol=1e-11)
    assert float(jnp.linalg.norm(grad_aba)) > 0.0


def test_armature_refuses_negative_nonfinite_and_invalid_shapes() -> None:
    articulation = _branched_robot_model().prepare().articulation
    q = jnp.asarray([0.1, 0.0, 0.2], dtype=jnp.float64)
    v = jnp.asarray([0.2, -0.1, 0.3], dtype=jnp.float64)
    tau = jnp.asarray([0.5, 0.2, -0.1], dtype=jnp.float64)
    gravity = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)

    negative = jnp.asarray([0.0, -1.0e-3, 0.0], dtype=jnp.float64)
    nonfinite = jnp.asarray([0.0, jnp.nan, 0.0], dtype=jnp.float64)

    with pytest.raises(ValueError, match="nonnegative"):
        JointArmaturePlan(np.asarray([0.0, -1.0e-3, 0.0], dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        JointArmaturePlan(np.asarray([0.0, np.nan, 0.0], dtype=np.float64))
    with pytest.raises(TypeError, match="numeric"):
        JointArmaturePlan(np.asarray([True, False, False], dtype=np.bool_))
    with pytest.raises(ValueError, match="nv"):
        JointArmaturePlan(np.zeros((2,), dtype=np.float64)).prepare(articulation)

    neg_factor = prepare_articulated_mass(articulation, q, diagonal_augmentation=negative)
    assert not bool(neg_factor.successful)
    assert int(neg_factor.status) == int(ArticulatedMassStatus.INVALID_INPUT)

    neg_forward = reduced_forward_dynamics(
        articulation, q, v, tau, gravity, diagonal_augmentation=negative
    )
    assert not bool(neg_forward.successful)
    assert int(neg_forward.status) == int(ReducedDynamicsStatus.INVALID_INPUT)
    assert jnp.all(neg_forward.acceleration == 0.0)

    for result in (
        reduced_mass_matrix(articulation, q, diagonal_augmentation=negative),
        reduced_energy(articulation, q, v, gravity, diagonal_augmentation=negative),
        reduced_inverse_dynamics(
            articulation, q, v, tau, gravity, diagonal_augmentation=negative
        ),
    ):
        assert not bool(result.successful)
        assert int(result.status) == int(ReducedDynamicsStatus.INVALID_INPUT)

    nan_factor = prepare_articulated_mass(
        articulation, q, diagonal_augmentation=nonfinite
    )
    assert not bool(nan_factor.successful)
    assert not bool(nan_factor.evidence.input_finite)
    assert int(nan_factor.status) == int(ArticulatedMassStatus.INVALID_INPUT)

    nan_energy = reduced_energy(
        articulation, q, v, gravity, diagonal_augmentation=nonfinite
    )
    assert not bool(nan_energy.successful)
    assert int(nan_energy.status) == int(ReducedDynamicsStatus.NONFINITE_INPUT)

    with pytest.raises(ValueError, match="velocity shape"):
        prepare_articulated_mass(
            articulation, q, diagonal_augmentation=jnp.zeros((2,), dtype=jnp.float64)
        )
    with pytest.raises(TypeError, match="numeric"):
        prepare_articulated_mass(
            articulation, q, diagonal_augmentation=jnp.asarray([True, False, False])
        )


_URDF_WITH_TRANSMISSIONS = """
<robot name="geared-arm">
  <link name="base">
    <inertial><mass value="4.0"/>
      <inertia ixx="0.5" ixy="0" ixz="0" iyy="0.5" iyz="0" izz="0.5"/></inertial>
  </link>
  <link name="link1">
    <inertial><origin xyz="0.2 0 0"/><mass value="1.2"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
  </link>
  <link name="link2">
    <inertial><origin xyz="0.1 0 0"/><mass value="0.6"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="link1"/>
    <origin xyz="0 0 0.5"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="40" velocity="4"/>
    <dynamics damping="0.1"/>
  </joint>
  <joint name="slider" type="prismatic">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0.4 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-0.1" upper="0.2" effort="30" velocity="2"/>
  </joint>
  <transmission name="shoulder_tx">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="shoulder">
      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
    </joint>
    <actuator name="shoulder_motor">
      <hardwareInterface>hardware_interface/EffortJointInterface</hardwareInterface>
      <mechanicalReduction>50</mechanicalReduction>
    </actuator>
  </transmission>
  <transmission name="slider_tx">
    <type>SimpleTransmission</type>
    <joint name="slider"/>
    <actuator name="slider_motor"/>
    <mechanicalReduction>-20</mechanicalReduction>
  </transmission>
</robot>
"""


def test_urdf_simple_transmission_parses_reflected_armature() -> None:
    adaptation = parse_urdf_text(
        _URDF_WITH_TRANSMISSIONS,
        root_policy="fixed_world",
        transmissions="parse",
        actuator_rotor_inertias={"shoulder_motor": 1.2e-4, "slider_motor": 5.0e-4},
        motors=(
            URDFJointMotor("m_shoulder", "shoulder", gear=1.0),
            URDFJointMotor("m_slider", "slider", gear=1.0),
        ),
    )
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.valid
    assert adaptation.evidence.transmission_policy == "parse"
    assert len(adaptation.evidence.transmissions) == 2

    by_name = {item.name: item for item in adaptation.evidence.transmissions}
    assert isinstance(by_name["shoulder_tx"], URDFTransmissionEvidence)
    assert by_name["shoulder_tx"].mechanical_reduction == pytest.approx(50.0)
    assert by_name["shoulder_tx"].rotor_inertia_kg_m2 == pytest.approx(1.2e-4)
    assert by_name["shoulder_tx"].reflected_armature_kg_m2 == pytest.approx(
        50.0**2 * 1.2e-4
    )
    assert by_name["slider_tx"].mechanical_reduction == pytest.approx(-20.0)
    assert by_name["slider_tx"].reflected_armature_kg_m2 == pytest.approx(
        20.0**2 * 5.0e-4
    )

    model = adaptation.model
    assert model.armature is not None
    assert "joint-armature" in model.manifest.capabilities
    assert "robot.joint-armature" in {
        cap.semantic_id for cap in adaptation.report.capabilities
    }
    prepared = model.prepare()
    assert prepared.prepared_armature is not None
    shoulder_dof = _dof_index(
        prepared.articulation, int(model.joint_names.id_for_name("shoulder"))
    )
    slider_dof = _dof_index(
        prepared.articulation, int(model.joint_names.id_for_name("slider"))
    )
    expected = np.zeros((2,), dtype=np.float64)
    expected[shoulder_dof] = 50.0**2 * 1.2e-4
    expected[slider_dof] = 20.0**2 * 5.0e-4
    np.testing.assert_allclose(
        np.asarray(prepared.prepared_armature.diagonal_augmentation()),
        expected,
        rtol=1e-14,
    )

    q = jnp.asarray([0.25, 0.05], dtype=jnp.float64)
    bare = reduced_mass_matrix(prepared.articulation, q).matrix
    armed = prepared.mass_matrix(q).matrix
    np.testing.assert_allclose(armed, bare + jnp.diag(jnp.asarray(expected)), rtol=1e-13)

    # Default policy drops transmissions and refuses actuator_rotor_inertias.
    with pytest.raises(ValueError, match="transmissions='parse'"):
        parse_urdf_text(
            _URDF_WITH_TRANSMISSIONS,
            root_policy="fixed_world",
            actuator_rotor_inertias={"shoulder_motor": 1.0e-4},
            waived_loss_paths=("/robot/transmission/0", "/robot/transmission/1"),
        )
    # Unsupported transmission type fails closed.
    bad_type = _URDF_WITH_TRANSMISSIONS.replace(
        "transmission_interface/SimpleTransmission",
        "transmission_interface/DifferentialTransmission",
    )
    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(bad_type, root_policy="fixed_world", transmissions="parse")
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_mujoco_host_lowering_accepts_dof_armature_and_refuses_actuator_armature() -> (
    None
):
    fake_mujoco = ModuleType("fake_mujoco")
    fake_mujoco.__dict__["mjtEnableBit"] = SimpleNamespace(mjENBL_SLEEP=1)
    valid_model = SimpleNamespace(
        opt=SimpleNamespace(
            density=0.0,
            viscosity=0.0,
            wind=np.zeros((3,), dtype=np.float64),
            enableflags=0,
        ),
        dof_armature=np.asarray([0.35], dtype=np.float64),
        actuator_armature=np.asarray([0.0], dtype=np.float64),
        jnt_qposadr=np.asarray([0], dtype=np.int64),
        jnt_dofadr=np.asarray([0], dtype=np.int64),
        qpos0=np.asarray([0.0], dtype=np.float64),
        dof_damping=np.asarray([0.0], dtype=np.float64),
        dof_frictionloss=np.asarray([0.0], dtype=np.float64),
        jnt_limited=np.asarray([False], dtype=np.bool_),
        jnt_range=np.asarray([[0.0, 0.0]], dtype=np.float64),
    )
    _refuse_unsupported_inventory(fake_mujoco, valid_model)

    edge = NativeTreeJoint("hinge", "hinge", "base", "link", axis=(0.0, 1.0, 0.0))
    joint_names = RobotNameIDMap(("hinge",))
    mapped = _joint_map(valid_model, edge, 0, joint_names)

    topology = _RootTopology(
        root=1,
        root_motion="fixed",
        root_free_joint=-1,
        parent=np.asarray([0, 0, 1], dtype=np.int64),
        joint_count=np.asarray([0, 0, 1], dtype=np.int64),
    )
    tree = _TreeJoints((edge,), joint_names, (mapped,), {0: mapped})
    options = _SourceOptions(
        disabled=(),
        enabled=(),
        limits_executed=False,
        contact_enabled=False,
        damping_executed=True,
        frictionloss_executed=True,
        equality_executed=True,
        clamp_control=True,
        filterparent=True,
        gravity=np.asarray([0.0, 0.0, -9.81], dtype=np.float64),
        timestep=0.002,
        integrator="euler",
    )
    laws = _joint_laws(valid_model, topology, tree, options, None)
    assert isinstance(laws.armature, JointArmaturePlan)
    assert laws.armature.joint_ids is not None
    np.testing.assert_array_equal(np.asarray(laws.armature.joint_ids), [0])
    np.testing.assert_allclose(np.asarray(laws.armature.armature), [0.35])
    semantics, _ = _executed_semantics(
        "fixed",
        tree,
        _EqualityLowering((), (), (), None, ()),
        None,
        _Actuation(None, (), None, None),
        laws,
        _TendonLowering(None, None, None, ()),
        _ContactLowering("no-compiled-contact", None, (), (), ()),
        (),
    )
    assert "robot.joint-armature" in semantics

    # Negative dof_armature and nonzero actuator_armature remain refused.
    negative_armature = SimpleNamespace(
        **{**valid_model.__dict__, "dof_armature": np.asarray([-0.1], dtype=np.float64)}
    )
    with pytest.raises(MujocoModelAdaptationError, match="nonnegative"):
        _joint_laws(negative_armature, topology, tree, options, None)
    with_actuator_armature = SimpleNamespace(
        **{
            **valid_model.__dict__,
            "actuator_armature": np.asarray([0.05], dtype=np.float64),
        }
    )
    with pytest.raises(MujocoModelAdaptationError, match="actuator armature"):
        _refuse_unsupported_inventory(fake_mujoco, with_actuator_armature)


def test_graft_rigid_payload_parallel_axis_and_world_frames() -> None:
    base_model = _branched_robot_model(
        armature_by_joint={"shoulder": 0.2, "rail": 0.1, "wrist_joint": 0.05}
    )
    payload_mass = 0.45
    com_in_frame = np.asarray([0.08, -0.03, 0.05], dtype=np.float64)
    inertia_payload_f = np.asarray(
        [[0.004, 0.0005, 0.0], [0.0005, 0.006, -0.0003], [0.0, -0.0003, 0.007]],
        dtype=np.float64,
    )
    dipole_pos_f = np.asarray([0.11, 0.02, -0.01], dtype=np.float64)
    dipole_quat_f = _quaternion_from_axis_angle(np.asarray([1.0, 0.0, 1.0]), 0.6)

    grafted = graft_rigid_payload(
        base_model,
        parent_frame="upper_mount",
        payload_name="magnet_head",
        mass_kg=payload_mass,
        com_in_frame_m=com_in_frame,
        inertia_about_com_kg_m2=inertia_payload_f,
        extra_frames=(("magnet_dipole", dipole_pos_f, dipole_quat_f),),
    )

    # Independent Steiner parallel-axis oracle for "upper".
    upper_id = int(base_model.body_names.id_for_name("upper"))
    frame_idx = int(base_model.frames.names.id_for_name("upper_mount"))
    t_bf = np.asarray(base_model.frames.translation, dtype=np.float64)[frame_idx]
    q_bf = np.asarray(base_model.frames.orientation, dtype=np.float64)[frame_idx]
    r_bf = _rotation_matrix(q_bf)
    m0 = float(np.asarray(base_model.particles.masses)[upper_id])
    i0 = np.asarray(base_model.bodies.inertia_com, dtype=np.float64)[upper_id]
    p0 = np.asarray(base_model.reference.position, dtype=np.float64)[upper_id]
    r_wb = _rotation_matrix(
        np.asarray(base_model.reference.orientation, dtype=np.float64)[upper_id]
    )

    r_p = t_bf + r_bf @ com_in_frame
    m_new = m0 + payload_mass
    delta_c = (payload_mass / m_new) * r_p
    d0 = -delta_c
    dp = r_p - delta_c
    i_new = (
        i0
        + m0 * (float(d0 @ d0) * np.eye(3) - np.outer(d0, d0))
        + r_bf @ inertia_payload_f @ r_bf.T
        + payload_mass * (float(dp @ dp) * np.eye(3) - np.outer(dp, dp))
    )

    assert float(np.asarray(grafted.particles.masses)[upper_id]) == pytest.approx(m_new)
    np.testing.assert_allclose(
        np.asarray(grafted.reference.position)[upper_id],
        p0 + r_wb @ delta_c,
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(grafted.bodies.inertia_com)[upper_id], i_new, rtol=1e-13, atol=1e-14
    )

    # Child body poses, existing frames, collision spheres, and new dipole frame
    # at an arbitrary nonzero configuration match exact rigid kinematics.
    q = jnp.asarray([0.55, -0.08, -0.4], dtype=jnp.float64)
    base_prep = base_model.prepare()
    graft_prep = grafted.prepare()
    base_fk = base_prep.articulation.forward_kinematics(q)
    graft_fk = graft_prep.articulation.forward_kinematics(q)

    # Child links ("wrist", "rail_body") keep exact same world COM poses!
    for child_name in ("wrist", "rail_body"):
        bid = int(base_model.body_names.id_for_name(child_name))
        np.testing.assert_allclose(
            graft_fk.body_transforms[bid], base_fk.body_transforms[bid], atol=1e-12
        )

    # Existing frames keep exact same world transforms!
    for fname in ("upper_mount", "wrist_tip"):
        b_idx = int(base_model.frames.names.id_for_name(fname))
        g_idx = int(grafted.frames.names.id_for_name(fname))
        b_pose = base_prep.articulation.frame_transform(
            q,
            int(np.asarray(base_model.frames.body_ids)[b_idx]),
            base_model.frames.local_transforms()[b_idx],
        )
        g_pose = graft_prep.articulation.frame_transform(
            q,
            int(np.asarray(grafted.frames.body_ids)[g_idx]),
            grafted.frames.local_transforms()[g_idx],
        )
        np.testing.assert_allclose(g_pose, b_pose, atol=1e-12)

    # Collision primitive on "upper" stays at the exact same world point!
    assert base_model.collision is not None and grafted.collision is not None
    base_ball = (
        base_fk.body_transforms[upper_id, :3, :3] @ base_model.collision.local_first[0]
        + base_fk.body_transforms[upper_id, :3, 3]
    )
    graft_ball = (
        graft_fk.body_transforms[upper_id, :3, :3] @ grafted.collision.local_first[0]
        + graft_fk.body_transforms[upper_id, :3, 3]
    )
    np.testing.assert_allclose(graft_ball, base_ball, atol=1e-12)

    # New "magnet_dipole" frame equals upper_mount_world @ T_dipole_in_frame!
    mount_idx = int(grafted.frames.names.id_for_name("upper_mount"))
    dipole_idx = int(grafted.frames.names.id_for_name("magnet_dipole"))
    mount_world = np.asarray(
        graft_prep.articulation.frame_transform(
            q, upper_id, grafted.frames.local_transforms()[mount_idx]
        )
    )
    dipole_world = np.asarray(
        graft_prep.articulation.frame_transform(
            q, upper_id, grafted.frames.local_transforms()[dipole_idx]
        )
    )
    expected_dipole = np.eye(4, dtype=np.float64)
    expected_dipole[:3, :3] = mount_world[:3, :3] @ _rotation_matrix(dipole_quat_f)
    expected_dipole[:3, 3] = mount_world[:3, 3] + mount_world[:3, :3] @ dipole_pos_f
    np.testing.assert_allclose(dipole_world, expected_dipole, atol=1e-12)
    assert grafted.armature is not None
    assert base_model.armature is not None
    assert graft_prep.prepared_armature is not None
    assert base_prep.prepared_armature is not None
    np.testing.assert_allclose(
        graft_prep.prepared_armature.diagonal_augmentation(),
        base_prep.prepared_armature.diagonal_augmentation(),
        atol=1e-15,
    )


def _two_axis_gimbal_model() -> NativeRobotModel:
    """Two-DOF orthogonal gimbal (x-hinge then y-hinge) with a z-aligned rotor mount."""

    body_names = RobotNameIDMap(("base", "gimbal_inner", "gimbal_outer"))
    masses = np.asarray([5.0, 0.5, 0.5], dtype=np.float64)
    inertias = np.stack((np.eye(3), 0.02 * np.eye(3), 0.02 * np.eye(3)))
    positions = np.zeros((3, 3), dtype=np.float64)
    orientations = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0]), (3, 1))
    joints = (
        NativeTreeJoint(
            "gimbal_x", "hinge", "base", "gimbal_outer", axis=(1.0, 0.0, 0.0)
        ),
        NativeTreeJoint(
            "gimbal_y", "hinge", "gimbal_outer", "gimbal_inner", axis=(0.0, 1.0, 0.0)
        ),
    )
    frames = RobotFramePlan(
        RobotNameIDMap(("rotor_mount",)),
        np.asarray([int(body_names.id_for_name("gimbal_inner"))], dtype=np.int64),
        np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    joint_names = RobotNameIDMap(("gimbal_x", "gimbal_y"))
    damping = ScalarJointDampingPlan(
        np.asarray([int(joint_names.id_for_name("gimbal_x"))], dtype=np.int64),
        np.asarray([0.05], dtype=np.float64),
    )
    armature = JointArmaturePlan(
        np.asarray([0.01, 0.02], dtype=np.float64),
        joint_ids=np.asarray(
            [
                int(joint_names.id_for_name("gimbal_x")),
                int(joint_names.id_for_name("gimbal_y")),
            ],
            dtype=np.int64,
        ),
    )
    return lower_native_robot_tree(
        "gimbal",
        body_names,
        masses,
        inertias,
        positions,
        orientations,
        "base",
        joints,
        DimensionalScaleContract.si(),
        frames,
        damping=damping,
        armature=armature,
    )


def test_mount_spinner_rotor_gyroscopic_reaction_torque_and_dipole_frame() -> None:
    gimbal = _two_axis_gimbal_model()
    ix, iy, iz = 0.008, 0.005, 0.011  # Unequal transverse inertias + spin inertia.
    dipole_offset = np.asarray([0.02, 0.0, 0.0], dtype=np.float64)
    mounted = mount_spinner_rotor(
        gimbal,
        parent_frame="rotor_mount",
        spinner_name="a_spinner",  # Sorts first lexicographically to test ID remapping!
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.3,
        rotor_inertia_about_com_kg_m2=np.diag([ix, iy, iz]),
        com_offset_in_frame_m=(0.0, 0.0, 0.02),  # Pure axial offset -> r_perp == 0.
        max_spin_rate_rad_s=500.0,
        damping=0.002,
        effort_limit=1.5,
        extra_frames=(("rotor_dipole", dipole_offset, (1.0, 0.0, 0.0, 0.0)),),
    )
    prepared = mounted.prepare()
    articulation = prepared.articulation
    assert articulation.nv == 3
    assert mounted.damping is not None and mounted.damping.count == 2
    assert mounted.motors is not None and mounted.motors.count == 1
    assert mounted.armature is not None
    assert prepared.prepared_armature is not None

    dof_x = _dof_index(articulation, int(mounted.joint_names.id_for_name("gimbal_x")))
    dof_y = _dof_index(articulation, int(mounted.joint_names.id_for_name("gimbal_y")))
    dof_s = _dof_index(articulation, int(mounted.joint_names.id_for_name("a_spinner")))

    # Verify preserved armature on existing joints and zero on the new spinner.
    arm_diag = prepared.prepared_armature.diagonal_augmentation()
    np.testing.assert_allclose(float(arm_diag[dof_x]), 0.01, atol=1e-15)
    np.testing.assert_allclose(float(arm_diag[dof_y]), 0.02, atol=1e-15)
    np.testing.assert_allclose(float(arm_diag[dof_s]), 0.0, atol=1e-15)

    # Also verify per-DOF JointArmaturePlan (joint_ids=None) remaps cleanly on internal mount.
    branched_per_dof = _branched_robot_model(
        per_dof_armature=np.asarray([0.11, 0.22, 0.33], dtype=np.float64)
    )
    mounted_per_dof = mount_spinner_rotor(
        branched_per_dof,
        parent_frame="upper_mount",
        spinner_name="mid_spinner",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.2,
        rotor_inertia_about_com_kg_m2=np.diag([0.002, 0.002, 0.003]),
    )
    prep_per_dof = mounted_per_dof.prepare()
    assert prep_per_dof.prepared_armature is not None
    per_dof_diag = prep_per_dof.prepared_armature.diagonal_augmentation()
    orig_art = branched_per_dof.prepare().articulation
    for jname in ("shoulder", "rail", "wrist_joint"):
        old_d = _dof_index(orig_art, int(branched_per_dof.joint_names.id_for_name(jname)))
        new_d = _dof_index(
            prep_per_dof.articulation,
            int(mounted_per_dof.joint_names.id_for_name(jname)),
        )
        np.testing.assert_allclose(
            float(per_dof_diag[new_d]),
            [0.11, 0.22, 0.33][old_d],
            atol=1e-15,
        )
    spin_d = _dof_index(
        prep_per_dof.articulation,
        int(mounted_per_dof.joint_names.id_for_name("mid_spinner")),
    )
    np.testing.assert_allclose(float(per_dof_diag[spin_d]), 0.0, atol=1e-15)

    # Analytical Euler gyroscopic reaction torque on gimbal_y at q = 0 when
    # gimbal_x pitches at Omega_x and the rotor spins about z at omega_s:
    # tau_y = I_y * alpha_conv_y + (omega x (I omega))_y
    #       = -I_y * Omega_x * omega_s + (I_x - I_z) * Omega_x * omega_s
    #       = (I_x - I_y - I_z) * Omega_x * omega_s.
    omega_x = 1.7
    omega_s = 40.0
    q_zero = jnp.zeros((3,), dtype=jnp.float64)
    v_spin = (
        jnp.zeros((3,), dtype=jnp.float64).at[dof_x].set(omega_x).at[dof_s].set(omega_s)
    )
    v_still = jnp.zeros((3,), dtype=jnp.float64).at[dof_x].set(omega_x)
    zero_g = jnp.zeros((3,), dtype=jnp.float64)

    bias_spin = prepared.bias_terms(q_zero, v_spin, zero_g)
    bias_still = prepared.bias_terms(q_zero, v_still, zero_g)
    assert bool(bias_spin.successful) and bool(bias_still.successful)
    expected_gyro_y = (ix - iy - iz) * omega_x * omega_s
    np.testing.assert_allclose(
        float(bias_spin.velocity[dof_y] - bias_still.velocity[dof_y]),
        expected_gyro_y,
        rtol=1e-12,
        atol=1e-14,
    )

    # Spinning the rotor by +pi/2 rotates the rotor_dipole frame from +x to +y.
    q_quarter = jnp.zeros((3,), dtype=jnp.float64).at[dof_s].set(0.5 * math.pi)
    dipole_idx = int(mounted.frames.names.id_for_name("rotor_dipole"))
    rotor_body_id = int(mounted.body_names.id_for_name("a_spinner"))
    dipole_world = articulation.frame_transform(
        q_quarter, rotor_body_id, mounted.frames.local_transforms()[dipole_idx]
    )
    np.testing.assert_allclose(
        dipole_world[:3, 3], np.asarray([0.0, 0.02, 0.0]), atol=1e-12
    )
    np.testing.assert_allclose(
        dipole_world[:3, 0], np.asarray([0.0, 1.0, 0.0]), atol=1e-12
    )


def test_mount_spinner_rotor_refuses_excessive_radial_imbalance() -> None:
    gimbal = _two_axis_gimbal_model()
    # Radial offset 1 mm at 100 rad/s -> r_perp * omega^2 = 10 m/s^2 > 1e-3 * g.
    with pytest.raises(ValueError, match="radial imbalance"):
        mount_spinner_rotor(
            gimbal,
            parent_frame="rotor_mount",
            spinner_name="unbalanced",
            spin_axis_in_frame=(0.0, 0.0, 1.0),
            rotor_mass_kg=0.2,
            rotor_inertia_about_com_kg_m2=np.diag([0.002, 0.002, 0.003]),
            com_offset_in_frame_m=(1.0e-3, 0.0, 0.0),
            max_spin_rate_rad_s=100.0,
            imbalance_residue_limit=1.0e-3,
        )

    # Small radial offset within limit is admitted cleanly.
    balanced = mount_spinner_rotor(
        gimbal,
        parent_frame="rotor_mount",
        spinner_name="balanced",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.2,
        rotor_inertia_about_com_kg_m2=np.diag([0.002, 0.002, 0.003]),
        com_offset_in_frame_m=(1.0e-7, 0.0, 0.05),
        max_spin_rate_rad_s=100.0,
        imbalance_residue_limit=1.0e-3,
    )
    assert "balanced" in balanced.body_names.names


def test_electromechanical_motor_rl_rise_back_emf_ledger_and_quasistatic() -> None:
    model = _branched_robot_model()
    prepared_model = model.prepare()
    articulation = prepared_model.articulation
    shoulder_id = int(model.joint_names.id_for_name("shoulder"))
    wrist_id = int(model.joint_names.id_for_name("wrist_joint"))
    shoulder_dof = _dof_index(articulation, shoulder_id)
    wrist_dof = _dof_index(articulation, wrist_id)

    # 1) Single-motor analytical RL rise + back-EMF steady speed + energy closure.
    inductance = 0.02
    resistance = 4.0
    kt = 0.08
    ke = 0.08
    gear = 25.0
    circuit_1 = CoupledInductancePlan(
        np.asarray([[inductance]], dtype=np.float64),
        np.asarray([[resistance]], dtype=np.float64),
        ("shoulder_coil",),
    )
    plan_1 = ElectromechanicalJointMotorPlan(
        np.asarray([shoulder_id], dtype=np.int64),
        circuit_1,
        torque_constant_nm_per_a=kt,
        back_emf_constant_v_s_per_rad=ke,
        gear_ratio=gear,
        effort_limit=50.0,
        voltage_bounds=(-24.0, 24.0),
    )
    motor_1 = plan_1.prepare(articulation)
    assert isinstance(motor_1, PreparedElectromechanicalJointMotors)

    dt = 1.0e-4
    voltage = jnp.asarray([12.0], dtype=jnp.float64)
    v_locked = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    current = jnp.asarray([0.0], dtype=jnp.float64)
    steps = 100
    for _ in range(steps):
        res = motor_1.step_dynamic(current, voltage, v_locked, dt)
        assert isinstance(res, ElectromechanicalMotorStepResult)
        assert bool(res.successful) and bool(res.ledger.successful)
        assert abs(float(res.ledger.closure_residual_j)) <= 1.0e-13
        current = res.accepted_current_a

    # Exact discrete implicit-Euler closed form and continuous RL exponential match.
    alpha = inductance / (inductance + dt * resistance)
    discrete_expected = (12.0 / resistance) * (1.0 - alpha**steps)
    continuous_expected = (12.0 / resistance) * (
        1.0 - math.exp(-(resistance / inductance) * (steps * dt))
    )
    np.testing.assert_allclose(float(current[0]), discrete_expected, rtol=1e-12)
    np.testing.assert_allclose(float(current[0]), continuous_expected, rtol=1.5e-2)

    # Nonzero joint speed: exact electromechanical energy closure (E_back_emf == W_mech).
    v_spin = jnp.zeros((articulation.nv,), dtype=jnp.float64).at[shoulder_dof].set(2.5)
    moving = motor_1.step_dynamic(current, voltage, v_spin, dt)
    assert bool(moving.successful)
    np.testing.assert_allclose(
        moving.ledger.back_emf_conversion_energy_j,
        moving.ledger.mechanical_work_j,
        rtol=1e-13,
        atol=1e-15,
    )
    balance = (
        moving.ledger.candidate_magnetic_energy_j
        - moving.ledger.initial_magnetic_energy_j
        + moving.ledger.resistive_loss_j
        + moving.ledger.numerical_dissipation_j
        + moving.ledger.mechanical_work_j
        - moving.ledger.electrical_input_energy_j
    )
    assert abs(float(balance)) <= 1.0e-13

    # At no-load steady speed v_nl = V / (K_e * N), quasistatic current & effort vanish.
    v_no_load = (
        jnp.zeros((articulation.nv,), dtype=jnp.float64)
        .at[shoulder_dof]
        .set(12.0 / (ke * gear))
    )
    qs_nl = motor_1.evaluate_quasistatic(voltage, v_no_load)
    assert isinstance(qs_nl, ElectromechanicalMotorEvaluation)
    assert bool(qs_nl.successful)
    np.testing.assert_allclose(qs_nl.current_a, [0.0], atol=1e-14)
    np.testing.assert_allclose(qs_nl.generalized_effort, np.zeros((3,)), atol=1e-14)

    # 2) Coupled 2-winding mutual inductance + resistance: dynamic -> quasistatic limit.
    inductance_2 = np.asarray([[0.01, 0.002], [0.002, 0.015]], dtype=np.float64)
    resistance_2 = np.asarray([[3.0, 0.4], [0.4, 5.0]], dtype=np.float64)
    motor_2 = ElectromechanicalJointMotorPlan(
        np.asarray([shoulder_id, wrist_id], dtype=np.int64),
        CoupledInductancePlan(inductance_2, resistance_2, ("coil_a", "coil_b")),
        torque_constant_nm_per_a=np.asarray([0.1, 0.06], dtype=np.float64),
        gear_ratio=np.asarray([10.0, -8.0], dtype=np.float64),
        effort_limit=np.asarray([25.0, 1.5], dtype=np.float64),
        voltage_bounds=(-20.0, 20.0),
    ).prepare(articulation)
    vel_2 = (
        jnp.zeros((articulation.nv,), dtype=jnp.float64)
        .at[shoulder_dof]
        .set(1.2)
        .at[wrist_dof]
        .set(-0.8)
    )
    v_cmd_2 = jnp.asarray([15.0, -9.0], dtype=jnp.float64)
    qs_2 = motor_2.evaluate_quasistatic(v_cmd_2, vel_2)
    assert bool(qs_2.successful)
    assert qs_2.effort_saturated.tolist() == [False, False]
    assert abs(float(qs_2.power_closure_residual_w)) <= 1.0e-13

    # Dynamic rollout converges to the quasistatic steady state, and L -> 0 agrees directly.
    rolled = jnp.zeros((2,), dtype=jnp.float64)
    for _ in range(25):
        step_2 = motor_2.step_dynamic(rolled, v_cmd_2, vel_2, 0.02)
        assert bool(step_2.successful)
        assert abs(float(step_2.ledger.closure_residual_j)) <= 1.0e-12
        rolled = step_2.accepted_current_a
    np.testing.assert_allclose(rolled, qs_2.current_a, rtol=1e-10, atol=1e-12)

    low_inductance_motor = ElectromechanicalJointMotorPlan(
        np.asarray([shoulder_id, wrist_id], dtype=np.int64),
        CoupledInductancePlan(1.0e-8 * inductance_2, resistance_2, ("coil_a", "coil_b")),
        torque_constant_nm_per_a=np.asarray([0.1, 0.06], dtype=np.float64),
        gear_ratio=np.asarray([10.0, -8.0], dtype=np.float64),
        effort_limit=np.asarray([25.0, 1.5], dtype=np.float64),
        voltage_bounds=(-20.0, 20.0),
    ).prepare(articulation)
    qs_limit = low_inductance_motor.step_dynamic(
        jnp.zeros((2,), dtype=jnp.float64), v_cmd_2, vel_2, 1.0e-2
    )
    assert bool(qs_limit.successful)
    assert abs(float(qs_limit.ledger.closure_residual_j)) <= 1.0e-12
    np.testing.assert_allclose(
        qs_limit.accepted_current_a, qs_2.current_a, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        qs_limit.generalized_effort, qs_2.generalized_effort, rtol=1e-6, atol=1e-8
    )

    # Voltage & effort saturation + JIT + differentiation wrt voltage.
    saturated = eqx.filter_jit(motor_2.evaluate_quasistatic)(
        jnp.asarray([100.0, -100.0], dtype=jnp.float64), vel_2
    )
    assert bool(saturated.successful)
    assert saturated.voltage_saturated.tolist() == [True, True]
    np.testing.assert_allclose(saturated.clamped_voltage_v, [20.0, -20.0], atol=1e-14)
    assert saturated.effort_saturated.tolist() == [False, True]
    np.testing.assert_allclose(abs(float(saturated.actuator_effort[1])), 1.5, atol=1e-14)

    grad_v = jax.grad(
        lambda v_in: motor_2.evaluate_quasistatic(v_in, vel_2).generalized_effort[
            shoulder_dof
        ]
    )(v_cmd_2)
    expected_grad = 10.0 * 0.1 * np.linalg.inv(resistance_2)[0]
    np.testing.assert_allclose(grad_v, expected_grad, rtol=1e-11, atol=1e-12)

    # Non-positive dt fails cleanly and rolls back current to initial state.
    i0 = jnp.asarray([0.5, -0.25], dtype=jnp.float64)
    bad_dt = motor_2.step_dynamic(i0, v_cmd_2, vel_2, 0.0)
    assert not bool(bad_dt.successful)
    np.testing.assert_array_equal(bad_dt.accepted_current_a, i0)
    np.testing.assert_array_equal(
        bad_dt.generalized_effort, np.zeros((articulation.nv,), dtype=np.float64)
    )


def test_articulated_contact_step_and_plant_succeed_with_urdf_reflected_armature() -> (
    None
):
    """Nonzero URDF JointArmaturePlan steps cleanly through contact step and plant."""
    adaptation_armed = parse_urdf_text(
        _URDF_WITH_TRANSMISSIONS,
        root_policy="fixed_world",
        transmissions="parse",
        actuator_rotor_inertias={"shoulder_motor": 1.2e-4, "slider_motor": 5.0e-4},
        motors=(
            URDFJointMotor("m_shoulder", "shoulder", gear=1.0),
            URDFJointMotor("m_slider", "slider", gear=1.0),
        ),
        joint_stops="native-unilateral-stops",
    )
    adaptation_bare = parse_urdf_text(
        _URDF_WITH_TRANSMISSIONS,
        root_policy="fixed_world",
        transmissions="parse",
        motors=(
            URDFJointMotor("m_shoulder", "shoulder", gear=1.0),
            URDFJointMotor("m_slider", "slider", gear=1.0),
        ),
        joint_stops="native-unilateral-stops",
    )
    assert adaptation_armed.model.armature is not None
    assert adaptation_bare.model.armature is None

    # URDF lowers <limit velocity> into velocity_limits, executed by velocity-level plant.
    vel_policy = VelocityLevelArticulatedStepPolicy()
    vel_plant_plan = NativeArticulatedPlantPlan(
        vel_policy,
        gravity=(0.0, 0.0, -9.81),
        actuation_mode=ArticulatedActuationMode.MAPPED_MOTORS,
    )
    plant_armed = prepare_articulated_plant(adaptation_armed.model, vel_plant_plan)
    plant_bare = prepare_articulated_plant(adaptation_bare.model, vel_plant_plan)

    key = jax.random.key(0)
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    reset_armed = plant_armed.reset(key, plant_armed.bind_parameters(), initial_time=t0)
    reset_bare = plant_bare.reset(key, plant_bare.bind_parameters(), initial_time=t0)
    assert bool(reset_armed.successful) and bool(reset_bare.successful)

    cmd = ArticulatedPlantCommand(jnp.asarray([6.0, 4.0], dtype=jnp.float64))
    ctx = PlantStepContext(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.01, dtype=jnp.float64),
        jnp.asarray(0, dtype=jnp.int32),
    )
    res_armed = plant_armed.step(
        ctx, reset_armed.accepted_state, cmd, plant_armed.bind_parameters()
    )
    res_bare = plant_bare.step(
        ctx, reset_bare.accepted_state, cmd, plant_bare.bind_parameters()
    )
    assert bool(res_armed.successful)
    assert int(res_armed.backend_status) == int(
        VelocityLevelArticulatedStepStatus.SUCCESS
    )
    assert bool(res_bare.successful)
    assert int(res_bare.backend_status) == int(VelocityLevelArticulatedStepStatus.SUCCESS)

    # Reflected rotor inertia genuinely reduces joint acceleration under identical torque.
    v_armed = np.asarray(res_armed.accepted_state.payload.velocity, dtype=np.float64)
    v_bare = np.asarray(res_bare.accepted_state.payload.velocity, dtype=np.float64)
    assert np.all(np.abs(v_armed) > 0.0)
    assert np.all(np.abs(v_armed) < np.abs(v_bare))

    # Direct certified PreparedArticulatedContactStep with URDF prepared_armature certifies.
    policy = step_policy()
    prepared = adaptation_armed.model.prepare()
    assert prepared.prepared_armature is not None
    step = PreparedArticulatedContactStep(
        prepared.articulation,
        prepared.coordinates,
        policy,
        stops=prepared.stops,
        motors=prepared.motors,
        damping=prepared.damping,
        armature=prepared.prepared_armature,
        actuation_mode=ArticulatedActuationMode.MAPPED_MOTORS,
    )
    source0 = step.initial_source(
        jnp.zeros((prepared.articulation.nq,), dtype=jnp.float64),
        jnp.zeros((prepared.articulation.nq,), dtype=jnp.int32),
        jnp.zeros((prepared.articulation.nv,), dtype=jnp.float64),
    )
    direct_res = step.step(
        source0,
        0.01,
        jnp.asarray([6.0, 4.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64),
    )
    assert bool(direct_res.successful)
    assert int(direct_res.status) == int(ArticulatedContactStepStatus.SUCCESS)

    # Certified plant also steps cleanly with JointArmaturePlan on a native model.
    cert_model = _branched_robot_model(
        armature_by_joint={"shoulder": 0.3, "rail": 0.2, "wrist_joint": 0.1},
        with_motors=True,
    )
    cert_plan = NativeArticulatedPlantPlan(
        policy,
        gravity=(0.0, 0.0, -9.81),
        actuation_mode=ArticulatedActuationMode.MAPPED_MOTORS,
        activation_distance=0.02,
    )
    cert_plant = prepare_articulated_plant(cert_model, cert_plan)
    cert_reset = cert_plant.reset(key, cert_plant.bind_parameters(), initial_time=t0)
    assert bool(cert_reset.successful)
    cert_res = cert_plant.step(
        ctx,
        cert_reset.accepted_state,
        ArticulatedPlantCommand(jnp.asarray([2.0, 4.0, 1.0], dtype=jnp.float64)),
        cert_plant.bind_parameters(),
    )
    assert bool(cert_res.successful)
    assert int(cert_res.backend_status) == int(ArticulatedContactStepStatus.SUCCESS)


def test_bool_inputs_rejected_with_type_error_across_armature_and_payload_apis() -> None:
    """Boolean inputs are refused with TypeError on armature, payload, and URDF APIs."""
    model = _branched_robot_model()
    prepared = model.prepare()
    policy = step_policy()
    q = jnp.zeros((prepared.articulation.nq,), dtype=jnp.float64)

    for bad_armature in (
        True,
        [True, False, False],
        np.asarray([True, False, False], dtype=np.bool_),
        jnp.asarray([True, False, False], dtype=jnp.bool_),
    ):
        with pytest.raises(TypeError, match="numeric"):
            JointArmaturePlan(bad_armature)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="numeric"):
            prepare_articulated_mass(
                prepared.articulation,
                q,
                diagonal_augmentation=bad_armature,  # ty: ignore[invalid-argument-type]
            )
        with pytest.raises(TypeError, match="PreparedJointArmature"):
            PreparedArticulatedContactStep(
                prepared.articulation,
                prepared.coordinates,
                policy,
                armature=bad_armature,  # ty: ignore[invalid-argument-type]
            )

    with pytest.raises(TypeError, match="mass_kg"):
        graft_rigid_payload(
            model,
            parent_frame="upper_mount",
            payload_name="bad_mass",
            mass_kg=True,
            com_in_frame_m=(0.0, 0.0, 0.0),
            inertia_about_com_kg_m2=np.eye(3, dtype=np.float64) * 1.0e-3,
        )

    with pytest.raises(TypeError, match="rotor_mass_kg"):
        mount_spinner_rotor(
            model,
            parent_frame="upper_mount",
            spinner_name="bad_spinner",
            spin_axis_in_frame=(0.0, 0.0, 1.0),
            rotor_mass_kg=True,
            rotor_inertia_about_com_kg_m2=np.eye(3, dtype=np.float64) * 1.0e-3,
        )

    with pytest.raises(TypeError, match="bool"):
        parse_urdf_text(
            _URDF_WITH_TRANSMISSIONS,
            root_policy="fixed_world",
            transmissions="parse",
            actuator_rotor_inertias={"shoulder_motor": True},
        )


def test_electromechanical_motors_in_native_model_and_plant_vel_and_tgs_with_rollback() -> (
    None
):
    """ElectromechanicalJointMotorPlan runs end-to-end inside NativeRobotModel and Plant."""
    base = _branched_robot_model()
    shoulder_id = int(base.joint_names.id_for_name("shoulder"))
    wrist_id = int(base.joint_names.id_for_name("wrist_joint"))

    inductance = np.asarray([[0.02, 0.002], [0.002, 0.015]], dtype=np.float64)
    resistance = np.asarray([[4.0, 0.2], [0.2, 5.0]], dtype=np.float64)
    em_plan = ElectromechanicalJointMotorPlan(
        np.asarray([shoulder_id, wrist_id], dtype=np.int64),
        CoupledInductancePlan(inductance, resistance, ("shoulder_coil", "wrist_coil")),
        torque_constant_nm_per_a=np.asarray([0.1, 0.08], dtype=np.float64),
        back_emf_constant_v_s_per_rad=np.asarray([0.1, 0.08], dtype=np.float64),
        gear_ratio=np.asarray([15.0, 10.0], dtype=np.float64),
        effort_limit=np.asarray([40.0, 20.0], dtype=np.float64),
        voltage_bounds=(-24.0, 24.0),
    )
    em_model = NativeRobotModel(
        base.particles,
        base.bodies,
        base.joints,
        base.articulation,
        base.reference,
        base.dimensions,
        base.body_names,
        base.joint_names,
        base.frames,
        damping=base.damping,
        stops=base.stops,
        electromechanical_motors=em_plan,
    )
    assert "electromechanical-joint-motors" in em_model.manifest.capabilities
    prepared = em_model.prepare()
    assert prepared.prepared_electromechanical_motors is not None
    shoulder_dof = _dof_index(prepared.articulation, shoulder_id)
    wrist_dof = _dof_index(prepared.articulation, wrist_id)

    # Certified plant fails closed on electromechanical_motors.
    with pytest.raises(ValueError, match="electromechanical_motors"):
        prepare_articulated_plant(
            em_model,
            NativeArticulatedPlantPlan(
                step_policy(),
                gravity=(0.0, 0.0, 0.0),
                actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            ),
        )

    # Model without electromechanical_motors refuses initial_motor_currents.
    bare_no_coll = NativeRobotModel(
        base.particles,
        base.bodies,
        base.joints,
        base.articulation,
        base.reference,
        base.dimensions,
        base.body_names,
        base.joint_names,
        base.frames,
    )
    with pytest.raises(ValueError, match="initial_motor_currents"):
        prepare_articulated_plant(
            bare_no_coll,
            NativeArticulatedPlantPlan(
                VelocityLevelArticulatedStepPolicy(
                    velocity_iterations=8, position_iterations=2
                ),
                gravity=(0.0, 0.0, 0.0),
                actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
                initial_motor_currents=jnp.zeros((2,), dtype=jnp.float64),
            ),
        )

    key = jax.random.key(7)
    t0 = jnp.asarray(0.0, dtype=jnp.float64)
    init_i = jnp.asarray([0.1, -0.05], dtype=jnp.float64)
    voltage = jnp.asarray([12.0, -9.0], dtype=jnp.float64)
    dt = 0.002

    for policy, expect_tgs in (
        (
            VelocityLevelArticulatedStepPolicy(
                velocity_iterations=8, position_iterations=4
            ),
            False,
        ),
        (
            TemporalGaussSeidelPolicy(
                substeps=4, velocity_iterations=2, substep_pgs_iterations=2
            ),
            True,
        ),
    ):
        plan = NativeArticulatedPlantPlan(
            policy,
            gravity=(0.0, 0.0, 0.0),
            actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
            initial_motor_currents=init_i,
        )
        plant = prepare_articulated_plant(em_model, plan)
        params = plant.bind_parameters()
        reset = plant.reset(key, params, initial_time=t0)
        assert bool(reset.successful)
        state = reset.accepted_state
        assert state.payload.motor_currents is not None
        np.testing.assert_allclose(state.payload.motor_currents, init_i, atol=1e-15)

        obs0 = plant.observe(state)
        assert obs0.motor_currents is not None
        np.testing.assert_allclose(obs0.motor_currents, init_i, atol=1e-15)

        # Commands carry zero mechanical actuation values + terminal voltage commands.
        cmd = ArticulatedPlantCommand(
            jnp.zeros((0,), dtype=jnp.float64),
            motor_voltage_commands=voltage,
        )
        for step_idx in range(4):
            ctx = PlantStepContext(
                state.time, state.time + dt, jnp.asarray(step_idx, dtype=jnp.int32)
            )
            res = plant.step(ctx, state, cmd, params)
            assert bool(res.successful)
            assert isinstance(res.evidence, ArticulatedPlantStepEvidence)
            if expect_tgs:
                assert isinstance(res.evidence.step, TGSArticulatedStepResult)
            assert res.evidence.motor_ledger is not None
            assert bool(res.evidence.motor_ledger.successful)
            assert abs(float(res.evidence.motor_ledger.closure_residual_j)) <= 1.0e-12
            state = res.accepted_state

        obs_end = plant.observe(state)
        assert obs_end.motor_currents is not None
        assert bool(obs_end.finite) and bool(obs_end.fresh)
        # Positive voltage on shoulder drives positive current & positive velocity;
        # negative voltage on wrist drives negative current & negative velocity.
        assert float(obs_end.motor_currents[0]) > float(init_i[0])
        assert float(obs_end.motor_currents[1]) < float(init_i[1])
        assert float(obs_end.velocity[shoulder_dof]) > 0.0
        assert float(obs_end.velocity[wrist_dof]) < 0.0

        # Refresh preserves motor_currents and restores freshness.
        stale_sensors = eqx.tree_at(
            lambda s: s.payload.sensor_epoch, state, state.payload.sensor_epoch - 1
        )
        refreshed = plant.refresh(stale_sensors)
        assert bool(refreshed.successful) and bool(refreshed.observation.fresh)
        assert refreshed.accepted_state.payload.motor_currents is not None
        np.testing.assert_array_equal(
            refreshed.accepted_state.payload.motor_currents, state.payload.motor_currents
        )

        # Atomic rollback of motor_currents on NaN voltage command.
        bad_cmd = ArticulatedPlantCommand(
            jnp.zeros((0,), dtype=jnp.float64),
            motor_voltage_commands=jnp.asarray([jnp.nan, -9.0], dtype=jnp.float64),
        )
        bad_ctx = PlantStepContext(
            state.time, state.time + dt, jnp.asarray(4, dtype=jnp.int32)
        )
        bad_res = plant.step(bad_ctx, state, bad_cmd, params)
        assert not bool(bad_res.successful)
        assert bad_res.accepted_state.payload.motor_currents is not None
        np.testing.assert_array_equal(
            bad_res.accepted_state.payload.motor_currents, state.payload.motor_currents
        )

        # Atomic rollback of motor_currents on revision mismatch.
        mismatch_state = eqx.tree_at(
            lambda s: s.payload.geometry_revision,
            state,
            state.payload.geometry_revision + 1,
        )
        mismatch_res = plant.step(bad_ctx, mismatch_state, cmd, params)
        assert not bool(mismatch_res.successful)
        assert int(mismatch_res.status) == REVISION_MISMATCH_STATUS
        assert mismatch_res.accepted_state.payload.motor_currents is not None
        np.testing.assert_array_equal(
            mismatch_res.accepted_state.payload.motor_currents,
            mismatch_state.payload.motor_currents,
        )


def test_tgs_plant_consumes_live_substep_motor_currents_and_ledger() -> None:
    """C3 (Plant): TGS plant uses live substep motor_currents/ledger, not stale t_0 step."""
    base = _branched_robot_model()
    shoulder_id = int(base.joint_names.id_for_name("shoulder"))
    wrist_id = int(base.joint_names.id_for_name("wrist_joint"))

    # Strong back-EMF + light inductance + 8 substeps over dt=0.02 so live substep velocity
    # acceleration causes significant divergence from a single stale t_0 step.
    inductance = np.asarray([[0.005, 0.0005], [0.0005, 0.004]], dtype=np.float64)
    resistance = np.asarray([[2.5, 0.1], [0.1, 3.0]], dtype=np.float64)
    em_plan = ElectromechanicalJointMotorPlan(
        np.asarray([shoulder_id, wrist_id], dtype=np.int64),
        CoupledInductancePlan(inductance, resistance, ("shoulder_coil", "wrist_coil")),
        torque_constant_nm_per_a=np.asarray([0.4, 0.3], dtype=np.float64),
        back_emf_constant_v_s_per_rad=np.asarray([0.4, 0.3], dtype=np.float64),
        gear_ratio=np.asarray([20.0, 15.0], dtype=np.float64),
        effort_limit=np.asarray([80.0, 50.0], dtype=np.float64),
        voltage_bounds=(-24.0, 24.0),
    )
    em_model = NativeRobotModel(
        base.particles,
        base.bodies,
        base.joints,
        base.articulation,
        base.reference,
        base.dimensions,
        base.body_names,
        base.joint_names,
        base.frames,
        damping=base.damping,
        stops=base.stops,
        electromechanical_motors=em_plan,
    )
    init_i = jnp.asarray([0.2, -0.15], dtype=jnp.float64)
    voltage = jnp.asarray([18.0, -14.0], dtype=jnp.float64)
    dt = 0.02
    plan = NativeArticulatedPlantPlan(
        TemporalGaussSeidelPolicy(
            substeps=8, velocity_iterations=2, substep_pgs_iterations=2
        ),
        gravity=(0.0, 0.0, 0.0),
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        initial_motor_currents=init_i,
    )
    plant = prepare_articulated_plant(em_model, plan)
    params = plant.bind_parameters()
    reset = plant.reset(jax.random.key(11), params, initial_time=jnp.asarray(0.0))
    assert bool(reset.successful)
    state = reset.accepted_state
    cmd = ArticulatedPlantCommand(
        jnp.zeros((0,), dtype=jnp.float64), motor_voltage_commands=voltage
    )
    ctx = PlantStepContext(state.time, state.time + dt, jnp.asarray(0, dtype=jnp.int32))
    plant_res = plant.step(ctx, state, cmd, params)
    assert bool(plant_res.successful)
    assert isinstance(plant_res.evidence, ArticulatedPlantStepEvidence)
    assert isinstance(plant_res.evidence.step, TGSArticulatedStepResult)

    # Compare directly against PreparedTGSArticulatedStep.step(...) on the exact same inputs.
    assert isinstance(plant.contact_step, PreparedTGSArticulatedStep)
    tgs_res = plant.contact_step.step(
        state.payload.mechanics,
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        motor_voltage=voltage,
        motor_current=state.payload.motor_currents,
        geometry_revision=state.payload.geometry_revision,
        material_revision=state.payload.material_revision,
    )
    assert bool(tgs_res.successful)
    assert tgs_res.motor_currents is not None and tgs_res.motor_ledger is not None
    assert plant_res.accepted_state.payload.motor_currents is not None
    assert plant_res.evidence.motor_ledger is not None
    np.testing.assert_allclose(
        np.asarray(plant_res.accepted_state.payload.motor_currents),
        np.asarray(tgs_res.motor_currents),
        rtol=1e-13,
        atol=1e-13,
    )
    for field in (
        "initial_magnetic_energy_j",
        "candidate_magnetic_energy_j",
        "electrical_input_energy_j",
        "resistive_loss_j",
        "numerical_dissipation_j",
        "back_emf_conversion_energy_j",
        "mechanical_work_j",
        "closure_residual_j",
    ):
        np.testing.assert_allclose(
            float(getattr(plant_res.evidence.motor_ledger, field)),
            float(getattr(tgs_res.motor_ledger, field)),
            rtol=1e-13,
            atol=1e-13,
        )

    # Prove live substep evolution strictly differs from stale single-step t_0 evolution!
    em_prepared = plant.model.prepared_electromechanical_motors
    assert em_prepared is not None
    stale = em_prepared.step_dynamic(
        init_i, voltage, state.payload.velocity, jnp.asarray(dt, dtype=jnp.float64)
    )
    diff = float(
        jnp.max(
            jnp.abs(
                plant_res.accepted_state.payload.motor_currents - stale.accepted_current_a
            )
        )
    )
    assert diff > 1.0e-3
