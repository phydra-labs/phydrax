#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host-only adaptation of a compiled MuJoCo model into a native robot model.

`adapt_mujoco_model` accepts an already compiled public ``mujoco.MjModel``,
inventories every compiled feature, snapshots the admitted numerical data and
lowers it through the shared `lower_native_robot_tree` owner. It never parses
XML, never retains the provider model, callbacks or plugins, and the returned
native model executes without MuJoCo.

Closed compatibility profile (everything else is refused, never ignored):

* one physical fixed base: the only child of the world body has no joint and
  positive compiled mass; every other body descends from it, has positive
  mass and at most one hinge or slide joint (zero joints lower to a native
  fixed edge). A massless world anchor is not given an artificial mass.
* compiled COM inertias: body ``i`` becomes the native COM-centered body whose
  axes are the compiled principal inertial frame ``body_iquat``, with the
  principal moments ``body_inertia`` as its diagonal tensor. No parallel-axis
  shift is applied because MuJoCo already compiles inertia about the COM.
* references: native lifted coordinates are ``q = qpos - qpos0``; the native
  reference pose is the compiled ``qpos0`` pose from ``body_pos``/``body_quat``.
* stateless motors: joint transmission, no dynamics, fixed gain, no bias,
  symmetric or absent force range. Native ``gear = gain * gear`` and
  ``effort_limit = |gear| * forcerange`` reproduce MuJoCo's order
  ``clip(ctrl) -> gain -> clip(force) -> gear``.
* executed viscous joint damping ``dof_damping`` unless the damper is disabled.
* body-origin and site frames retained exactly in the COM body frames.
* joint position/velocity, frame pose/velocity and clock sensors as evidence.

Joint limits and contacts are MuJoCo regularized constraint laws. They are
never treated as equivalent native laws: a model that executes them is refused
unless the caller explicitly requests a declared transformation
(`MujocoJointStopTransformation`, `MujocoNativeContactTransformation`) or an
explicit exclusion (`MujocoContactExclusion`), each recorded as an
interpretation-changing loss whose waiver rationale is the caller's.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, assert_never, Literal

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike
from scipy.spatial import ConvexHull, QhullError

from ..._fingerprint import canonical_fingerprint
from ..._physical import DimensionalScaleContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...backends._availability import import_backend_module, probe_backend
from ...backends._types import BackendAvailability, BackendCapabilities
from ...discretization.contact._articulated_geometry import ArticulatedPrimitiveKind
from ...discretization.particle._articulated_bilateral import BilateralSchurPolicy
from ...discretization.particle._articulated_kinematics import ArticulationRootMotion
from ...discretization.particle._articulated_multidof_laws import (
    MultiDOFJointDampingPlan,
    MultiDOFJointFrictionPlan,
    SwingConeLimitPlan,
)
from ...discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
    TendonWrapKind,
    TendonWrapPlan,
)
from ...discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
)
from ...discretization.particle._rigid_joint_laws import (
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointDriveMode,
    JointFrictionPlan,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from ...discretization.particle._rigid_joints import MimicJointCouplingPlan
from ...discretization.particle._rigid_unilateral import ReducedJointStopPlan
from ...discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
)
from ...geometry._convex_core import ConvexCoreParameters
from ...geometry._scene_query import HeightFieldGeometrySpec
from ...geometry.simplicial._bvh import TriangleBVH
from ...geometry.simplicial._mesh import TriangleMesh
from ...interchange._report import (
    _AdapterLossCategory,
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterRequirement,
    AdapterStatus,
    AdapterWaiver,
    negotiate_adapter,
)
from ...typing import parse
from ._fixed_body_route import FixedBodyRoutePlan
from ._native_model import (
    _bfs_joint_velocity_slices,
    AbstractRobotSourceEvidence,
    lower_native_robot_tree,
    NativeRobotModel,
    NativeTreeJoint,
    RobotAdaptation,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
)


type MujocoJointKind = Literal["fixed", "hinge", "prismatic", "ball", "free"]
type MujocoSensorStage = Literal["position", "velocity", "clock"]
type MujocoGeomRole = Literal[
    "primitive", "plane", "heightfield", "excluded-contact", "non-colliding"
]
type MujocoContactMode = Literal[
    "no-compiled-contact", "excluded", "native-inelastic-coulomb-hard-contact"
]
type MujocoJointLimitMode = Literal["none", "disabled-in-source", "native-hard-stops"]
type MujocoMeshCollisionPolicy = Literal["auto", "convex-hull", "subgrid-sdf"]
type _FloatVectorLike = ArrayLike | Sequence[float]

_SOURCE_FORMAT = "MuJoCo compiled mjModel"
_TARGET_FORMAT = "phydrax-native-robot-model"
_IDENTITY_QUATERNION = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_DEFAULT_EQ_SOLREF = np.asarray([0.02, 1.0], dtype=np.float64)
_DEFAULT_EQ_SOLIMP = np.asarray([0.9, 0.95, 0.001, 0.5, 2.0], dtype=np.float64)
_EQUALITY_POSE_TOLERANCE = 1.0e-7
_WORLD_PLANE_OWNER = -1

MUJOCO_HOST_CAPABILITIES = BackendCapabilities(
    backend="mujoco-host",
    problem_kinds=("robotics.model-adaptation",),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=False,
    coordinate_dtypes=("float64",),
    supports_plan_prepare_solve_refresh=False,
)

_CAPABILITY_SEMANTICS = (
    "robot.connected-oriented-tree",
    "robot.inertial-rigid-links",
    "robot.fixed-hinge-prismatic-kinematics",
    "robot.ball-kinematics",
    "robot.reference-kinematics",
    "robot.si-dimensional-contract",
    "robot.stable-int64-name-maps",
    "robot.source-index-maps",
    "robot.fixed-world-root",
    "robot.floating-root",
    "robot.actuation-mapping",
    "robot.implicit-drives",
    "robot.executed-joint-damping",
    "robot.joint-armature",
    "robot.joint-friction",
    "robot.closed-loop-bilateral",
    "robot.mimic-coupling",
    "robot.unilateral-joint-stops",
    "robot.multidof-joint-limits",
    "robot.multidof-joint-damping",
    "robot.multidof-joint-friction",
    "robot.fixed-tendons",
    "robot.spatial-tendons",
    "robot.collision-geometry",
    "robot.sensor-selection",
)
_CAPABILITIES = {
    semantic: AdapterCapability(semantic) for semantic in _CAPABILITY_SEMANTICS
}
# Source laws that the native model never preserves. Losses replacing or
# dropping them affect these capabilities, which the native target does not
# advertise; they are optional requirements, so a declared waiver is honored
# while every executed native capability stays a required semantic.
_LIMIT_LAW_SEMANTIC = "mujoco.regularized-joint-limit-law"
_CONTACT_LAW_SEMANTIC = "mujoco.soft-contact-law"
_EQUALITY_LAW_SEMANTIC = "mujoco.position-dependent-equality-impedance"
_LIMIT_LAW_CAPABILITY_ID = AdapterCapability(_LIMIT_LAW_SEMANTIC).capability_id
_CONTACT_LAW_CAPABILITY_ID = AdapterCapability(_CONTACT_LAW_SEMANTIC).capability_id
_EQUALITY_LAW_CAPABILITY_ID = AdapterCapability(_EQUALITY_LAW_SEMANTIC).capability_id
_NAME_CAPABILITY_ID = _CAPABILITIES["robot.stable-int64-name-maps"].capability_id


def mujoco_host_availability() -> BackendAvailability:
    """Probe the optional host MuJoCo provider used only for adaptation."""

    return probe_backend(
        MUJOCO_HOST_CAPABILITIES,
        module="mujoco",
        requirement="install phydrax[robotics] (optional mujoco provider) to adapt compiled models",
        distributions=("mujoco",),
    )


class MujocoModelAdaptationError(AdapterError):
    """Fail-closed compiled-model refusal with optional report and evidence."""

    report: AdapterReport | None
    evidence: MujocoModelEvidence | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
        evidence: MujocoModelEvidence | None = None,
    ) -> None:
        self.report = report
        self.evidence = evidence
        super().__init__(status, message)


def _refuse(message: str, /) -> MujocoModelAdaptationError:
    return MujocoModelAdaptationError(
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC, message
    )


class MujocoJointStopTransformation(StrictModule, NonTrainableState):
    """Declared replacement of MuJoCo regularized limits by native hard stops.

    MuJoCo limits are soft constraints shaped by ``solref``/``solimp``; native
    stops are coupled hard unilateral stops on the lifted coordinates
    ``[range_low - qpos0, range_high - qpos0]``. The two laws are different;
    ``rationale`` is the caller's waiver of that interpretation change.
    """

    rationale: str = eqx.field(static=True)

    def __init__(self, rationale: str, /) -> None:
        rationale_ = str(rationale).strip()
        if not rationale_:
            raise ValueError("A joint-stop transformation requires a rationale.")
        self.rationale = rationale_


class MujocoContactExclusion(StrictModule, NonTrainableState):
    """Declared removal of every MuJoCo contact from the native model."""

    rationale: str = eqx.field(static=True)

    def __init__(self, rationale: str, /) -> None:
        rationale_ = str(rationale).strip()
        if not rationale_:
            raise ValueError("A contact exclusion requires a rationale.")
        self.rationale = rationale_


class MujocoNativeContactTransformation(StrictModule, NonTrainableState):
    """Declared replacement of MuJoCo contact by the native hard-contact law.

    The compiled geometry (sphere, capsule, box, cylinder, ellipsoid, mesh,
    plane, heightfield) and MuJoCo's exact pair filtering are retained.
    Every native primitive takes its material ID from ``geom_material_ids``
    (by compiled geom name) or ``default_material_id``; ``materials`` must
    cover every pair that can meet. When colliding geoms specify ``condim``
    4 or 6 with nonzero torsional/rolling friction and ``extract_condim_friction``
    is enabled, those coefficients are forwarded into ``RobotContactMaterialTable``
    unless explicitly provided on ``materials``.
    """

    materials: RobotContactMaterialTable
    geom_material_ids: tuple[tuple[str, int], ...] = eqx.field(static=True)
    default_material_id: int | None = eqx.field(static=True)
    rationale: str = eqx.field(static=True)
    mesh_collision: MujocoMeshCollisionPolicy = eqx.field(static=True)
    subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = eqx.field(static=True)
    extract_condim_friction: bool = eqx.field(static=True)

    def __init__(
        self,
        materials: RobotContactMaterialTable,
        rationale: str,
        /,
        *,
        geom_material_ids: Mapping[str, int] | None = None,
        default_material_id: int | None = None,
        mesh_collision: MujocoMeshCollisionPolicy = "auto",
        subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = None,
        extract_condim_friction: bool = True,
    ) -> None:
        if not isinstance(materials, RobotContactMaterialTable):
            raise TypeError("materials must be a RobotContactMaterialTable.")
        rationale_ = str(rationale).strip()
        if not rationale_:
            raise ValueError("A native contact transformation requires a rationale.")
        mesh_policy = parse(mesh_collision, MujocoMeshCollisionPolicy, "mesh_collision")
        if subgrid_sdf_plan is not None and not isinstance(
            subgrid_sdf_plan, QuantizedSubgridSDFPlan
        ):
            raise TypeError("subgrid_sdf_plan must be a QuantizedSubgridSDFPlan or None.")
        entries = tuple(
            sorted(
                (str(name), int(material))
                for name, material in dict(geom_material_ids or {}).items()
            )
        )
        if any(not name for name, _ in entries):
            raise ValueError("Geom material names must be non-empty.")
        self.materials = materials
        self.geom_material_ids = entries
        self.default_material_id = (
            None if default_material_id is None else int(default_material_id)
        )
        self.rationale = rationale_
        self.mesh_collision = mesh_policy
        self.subgrid_sdf_plan = subgrid_sdf_plan
        self.extract_condim_friction = bool(extract_condim_friction)

    def material_for(self, geom_name: str, /) -> int:
        for name, material in self.geom_material_ids:
            if name == geom_name:
                return material
        if self.default_material_id is None:
            raise _refuse(f"Native contact geom {geom_name!r} has no declared material.")
        return self.default_material_id


type MujocoContactPolicy = MujocoContactExclusion | MujocoNativeContactTransformation


class MujocoBodyMap(StrictModule, NonTrainableState):
    """One compiled body and its native body."""

    name: str = eqx.field(static=True)
    mujoco_body_id: int = eqx.field(static=True)
    native_body_id: int = eqx.field(static=True)
    mass: float = eqx.field(static=True)
    principal_inertia: tuple[float, float, float] = eqx.field(static=True)
    com_in_body: tuple[float, float, float] = eqx.field(static=True)
    inertial_quaternion: tuple[float, float, float, float] = eqx.field(static=True)
    reference_com_position: tuple[float, float, float] = eqx.field(static=True)
    reference_com_orientation: tuple[float, float, float, float] = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mujoco_body_id: int,
        native_body_id: int,
        mass: float,
        principal_inertia: _FloatVectorLike,
        com_in_body: _FloatVectorLike,
        inertial_quaternion: _FloatVectorLike,
        reference_com_position: _FloatVectorLike,
        reference_com_orientation: _FloatVectorLike,
        /,
    ) -> None:
        self.name = str(name)
        self.mujoco_body_id = int(mujoco_body_id)
        self.native_body_id = int(native_body_id)
        self.mass = float(mass)
        self.principal_inertia = _vector3(principal_inertia, "principal_inertia")
        self.com_in_body = _vector3(com_in_body, "com_in_body")
        self.inertial_quaternion = _quaternion4(
            inertial_quaternion, "inertial_quaternion"
        )
        self.reference_com_position = _vector3(
            reference_com_position, "reference_com_position"
        )
        self.reference_com_orientation = _quaternion4(
            reference_com_orientation, "reference_com_orientation"
        )


class MujocoJointMap(StrictModule, NonTrainableState):
    """One native tree edge and its compiled joint, if any.

    Fixed edges of jointless bodies have ``mujoco_joint_id == -1`` and no
    coordinate addresses. ``qpos0`` is the compiled reference coordinate
    subtracted to obtain the native lifted coordinate.
    """

    name: str = eqx.field(static=True)
    mujoco_joint_id: int = eqx.field(static=True)
    native_joint_id: int = eqx.field(static=True)
    kind: MujocoJointKind = eqx.field(static=True)
    parent_body: str = eqx.field(static=True)
    child_body: str = eqx.field(static=True)
    qpos_address: int = eqx.field(static=True)
    dof_address: int = eqx.field(static=True)
    qpos0: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    limited: bool = eqx.field(static=True)
    range: tuple[float, float] = eqx.field(static=True)
    anchor: tuple[float, float, float] = eqx.field(static=True)
    axis: tuple[float, float, float] = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mujoco_joint_id: int,
        native_joint_id: int,
        kind: MujocoJointKind,
        parent_body: str,
        child_body: str,
        qpos_address: int,
        dof_address: int,
        qpos0: float,
        damping: float,
        limited: bool,
        range_: _FloatVectorLike,
        anchor: _FloatVectorLike,
        axis: _FloatVectorLike,
        /,
    ) -> None:
        self.name = str(name)
        self.mujoco_joint_id = int(mujoco_joint_id)
        self.native_joint_id = int(native_joint_id)
        self.kind = parse(kind, MujocoJointKind, "kind")
        self.parent_body = str(parent_body)
        self.child_body = str(child_body)
        self.qpos_address = int(qpos_address)
        self.dof_address = int(dof_address)
        self.qpos0 = float(qpos0)
        self.damping = float(damping)
        self.limited = bool(limited)
        self.range = _pair(range_, "range")
        self.anchor = _vector3(anchor, "anchor")
        self.axis = _vector3(axis, "axis")


class MujocoActuatorMap(StrictModule, NonTrainableState):
    """One compiled actuator and the native motor row it became."""

    name: str = eqx.field(static=True)
    mujoco_actuator_id: int = eqx.field(static=True)
    native_actuator_id: int = eqx.field(static=True)
    joint: str = eqx.field(static=True)
    gain: float = eqx.field(static=True)
    source_gear: float = eqx.field(static=True)
    native_gear: float = eqx.field(static=True)
    command_range: tuple[float, float] = eqx.field(static=True)
    force_range: tuple[float, float] = eqx.field(static=True)
    native_effort_limit: float = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mujoco_actuator_id: int,
        native_actuator_id: int,
        joint: str,
        gain: float,
        source_gear: float,
        native_gear: float,
        command_range: _FloatVectorLike,
        force_range: _FloatVectorLike,
        native_effort_limit: float,
        /,
    ) -> None:
        self.name = str(name)
        self.mujoco_actuator_id = int(mujoco_actuator_id)
        self.native_actuator_id = int(native_actuator_id)
        self.joint = str(joint)
        self.gain = float(gain)
        self.source_gear = float(source_gear)
        self.native_gear = float(native_gear)
        self.command_range = _pair(command_range, "command_range")
        self.force_range = _pair(force_range, "force_range")
        self.native_effort_limit = float(native_effort_limit)


class MujocoGeomMap(StrictModule, NonTrainableState):
    """One compiled geom and its native role.

    ``role`` is ``"primitive"`` or ``"plane"`` for lowered native contact
    geometry, ``"excluded-contact"`` for collidable geometry removed by an
    explicit exclusion, and ``"non-colliding"`` for geometry that takes part in
    no compiled collision pair (its mass is already in the compiled inertia).
    """

    name: str = eqx.field(static=True)
    mujoco_geom_id: int = eqx.field(static=True)
    mujoco_type: str = eqx.field(static=True)
    body: str = eqx.field(static=True)
    role: MujocoGeomRole = eqx.field(static=True)
    native_name: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mujoco_geom_id: int,
        mujoco_type: str,
        body: str,
        role: MujocoGeomRole,
        native_name: str,
        /,
    ) -> None:
        self.name = str(name)
        self.mujoco_geom_id = int(mujoco_geom_id)
        self.mujoco_type = str(mujoco_type)
        self.body = str(body)
        self.role = parse(role, MujocoGeomRole, "role")
        self.native_name = str(native_name)


class MujocoSensorMap(StrictModule, NonTrainableState):
    """One admitted compiled sensor: quantity, native target, units and stage."""

    name: str = eqx.field(static=True)
    mujoco_sensor_id: int = eqx.field(static=True)
    quantity: str = eqx.field(static=True)
    target: str = eqx.field(static=True)
    units: str = eqx.field(static=True)
    stage: MujocoSensorStage = eqx.field(static=True)
    address: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mujoco_sensor_id: int,
        quantity: str,
        target: str,
        units: str,
        stage: MujocoSensorStage,
        address: int,
        dimension: int,
        /,
    ) -> None:
        self.name = str(name)
        self.mujoco_sensor_id = int(mujoco_sensor_id)
        self.quantity = str(quantity)
        self.target = str(target)
        self.units = str(units)
        self.stage = parse(stage, MujocoSensorStage, "stage")
        self.address = int(address)
        self.dimension = int(dimension)


class MujocoModelEvidence(AbstractRobotSourceEvidence):
    """Exact compiled-source identities, maps and executed source options.

    Options that the native model does not own (timestep, integrator, gravity,
    enabled/disabled flags) are retained here so a comparison can decide
    whether its tier is valid; they are not silently executed by the model.
    """

    mujoco_version: str = eqx.field(static=True)
    model_sha256: str = eqx.field(static=True)
    root_body: str = eqx.field(static=True)
    timestep: float = eqx.field(static=True)
    integrator: str = eqx.field(static=True)
    gravity: tuple[float, float, float] = eqx.field(static=True)
    disabled_flags: tuple[str, ...] = eqx.field(static=True)
    enabled_flags: tuple[str, ...] = eqx.field(static=True)
    contact_mode: MujocoContactMode = eqx.field(static=True)
    joint_limit_mode: MujocoJointLimitMode = eqx.field(static=True)
    damping_executed: bool = eqx.field(static=True)
    control_clamped: bool = eqx.field(static=True)
    bodies: tuple[MujocoBodyMap, ...] = eqx.field(static=True)
    joints: tuple[MujocoJointMap, ...] = eqx.field(static=True)
    actuators: tuple[MujocoActuatorMap, ...] = eqx.field(static=True)
    geoms: tuple[MujocoGeomMap, ...] = eqx.field(static=True)
    sensors: tuple[MujocoSensorMap, ...] = eqx.field(static=True)
    frames: tuple[tuple[str, str, int], ...] = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    target_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    loss_paths: tuple[str, ...] = eqx.field(static=True)
    bilateral_policy: BilateralSchurPolicy | None = eqx.field(static=True)

    def __init__(
        self,
        mujoco_version: str,
        model_sha256: str,
        root_body: str,
        timestep: float,
        integrator: str,
        gravity: _FloatVectorLike,
        disabled_flags: Sequence[str],
        enabled_flags: Sequence[str],
        contact_mode: MujocoContactMode,
        joint_limit_mode: MujocoJointLimitMode,
        damping_executed: bool,
        control_clamped: bool,
        bodies: Sequence[MujocoBodyMap],
        joints: Sequence[MujocoJointMap],
        actuators: Sequence[MujocoActuatorMap],
        geoms: Sequence[MujocoGeomMap],
        sensors: Sequence[MujocoSensorMap],
        frames: Sequence[tuple[str, str, int]],
        loss_paths: Sequence[str],
        source_id: str,
        target_id: str,
        /,
        *,
        bilateral_policy: BilateralSchurPolicy | None = None,
    ) -> None:
        if bilateral_policy is not None and not isinstance(
            bilateral_policy, BilateralSchurPolicy
        ):
            raise TypeError("bilateral_policy must be a BilateralSchurPolicy or None.")
        self.mujoco_version = str(mujoco_version)
        self.model_sha256 = str(model_sha256)
        self.root_body = str(root_body)
        self.timestep = float(timestep)
        self.integrator = str(integrator)
        self.gravity = _vector3(gravity, "gravity")
        self.disabled_flags = tuple(sorted(str(item) for item in disabled_flags))
        self.enabled_flags = tuple(sorted(str(item) for item in enabled_flags))
        self.contact_mode = parse(contact_mode, MujocoContactMode, "contact_mode")
        self.joint_limit_mode = parse(
            joint_limit_mode, MujocoJointLimitMode, "joint_limit_mode"
        )
        self.damping_executed = bool(damping_executed)
        self.control_clamped = bool(control_clamped)
        self.bodies = tuple(bodies)
        self.joints = tuple(joints)
        self.actuators = tuple(actuators)
        self.geoms = tuple(geoms)
        self.sensors = tuple(sensors)
        self.frames = tuple((str(a), str(b), int(c)) for a, b, c in frames)
        self.loss_paths = tuple(str(item) for item in loss_paths)
        self.source_id = str(source_id)
        self.target_id = str(target_id)
        self.bilateral_policy = bilateral_policy
        payload: dict[str, object] = {
            "kind": "mujoco-compiled-model-evidence",
            "mujoco_version": self.mujoco_version,
            "model_sha256": self.model_sha256,
            "root_body": self.root_body,
            "timestep": np.asarray(self.timestep, dtype=np.float64),
            "integrator": self.integrator,
            "gravity": np.asarray(self.gravity, dtype=np.float64),
            "disabled_flags": list(self.disabled_flags),
            "enabled_flags": list(self.enabled_flags),
            "contact_mode": self.contact_mode,
            "joint_limit_mode": self.joint_limit_mode,
            "damping_executed": self.damping_executed,
            "control_clamped": self.control_clamped,
            "bodies": [_record(item) for item in self.bodies],
            "joints": [_record(item) for item in self.joints],
            "actuators": [_record(item) for item in self.actuators],
            "geoms": [_record(item) for item in self.geoms],
            "sensors": [_record(item) for item in self.sensors],
            "frames": [list(item) for item in self.frames],
            "loss_paths": list(self.loss_paths),
            "source_id": self.source_id,
            "target_id": self.target_id,
        }
        if bilateral_policy is not None:
            payload["bilateral_policy"] = bilateral_policy.policy_id
        self.evidence_id = canonical_fingerprint(payload)

    def coordinate_map(
        self, articulation: PreparedReducedArticulation, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return MuJoCo ``qpos``/``qvel`` addresses and ``qpos0`` per native DOF.

        Native configuration ``q[k] = qpos[qpos_address[k]] - qpos0[k]`` and
        native velocity ``v[k] = qvel[dof_address[k]]``.
        """

        if not isinstance(articulation, PreparedReducedArticulation):
            raise TypeError("articulation must be a PreparedReducedArticulation.")
        dof_joints = np.asarray(articulation.dof_joint_indices, dtype=np.int64)
        if np.any(dof_joints < 0):
            raise ValueError(
                "Scalar coordinate_map does not apply to articulations with free-root DOFs."
            )
        by_id = {joint.native_joint_id: joint for joint in self.joints}
        ordered_ids = np.asarray(articulation.joint_ids)[dof_joints]
        selected = [by_id[int(identifier)] for identifier in ordered_ids]
        if any(joint.kind not in ("hinge", "prismatic") for joint in selected):
            raise ValueError("The articulation does not match this source evidence.")
        return (
            np.asarray([joint.qpos_address for joint in selected], dtype=np.int64),
            np.asarray([joint.dof_address for joint in selected], dtype=np.int64),
            np.asarray([joint.qpos0 for joint in selected], dtype=np.float64),
        )

    def frame_name(self, kind: Literal["body", "site"], source_name: str, /) -> str:
        """Return the native frame name of a compiled body origin or site."""

        for frame, kind_, _ in self.frames:
            if kind_ == kind and frame == _frame_name(kind, source_name):
                return frame
        raise KeyError((kind, source_name))


def _host_floats(value: _FloatVectorLike, size: int, name: str, /) -> np.ndarray:
    """Convert one rank-1 host vector of exactly ``size`` floats (no reshaping)."""

    array = np.asarray(value, dtype=np.float64)
    if array.shape != (size,) or np.any(np.isnan(array)):
        raise ValueError(f"{name} must be {size} non-NaN values of shape ({size},).")
    return array


def _pair(value: _FloatVectorLike, name: str, /) -> tuple[float, float]:
    array = _host_floats(value, 2, name)
    return float(array[0]), float(array[1])


def _vector3(value: _FloatVectorLike, name: str, /) -> tuple[float, float, float]:
    array = _host_floats(value, 3, name)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return float(array[0]), float(array[1]), float(array[2])


def _quaternion4(
    value: _FloatVectorLike, name: str, /
) -> tuple[float, float, float, float]:
    array = _host_floats(value, 4, name)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return float(array[0]), float(array[1]), float(array[2]), float(array[3])


type _EvidenceRecord = (
    MujocoBodyMap | MujocoJointMap | MujocoActuatorMap | MujocoGeomMap | MujocoSensorMap
)


def _float_payload(value: float | tuple[float, ...], /) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _record(item: _EvidenceRecord, /) -> dict[str, object]:
    """Canonical evidence payload; floats are content-addressed float64 arrays.

    Unbounded ranges and limits (``±inf``) therefore keep their exact IEEE
    identity, as in the native plans, instead of non-JSON float literals.
    """

    match item:
        case MujocoBodyMap():
            return {
                "name": item.name,
                "mujoco_body_id": item.mujoco_body_id,
                "native_body_id": item.native_body_id,
                "mass": _float_payload(item.mass),
                "principal_inertia": _float_payload(item.principal_inertia),
                "com_in_body": _float_payload(item.com_in_body),
                "inertial_quaternion": _float_payload(item.inertial_quaternion),
                "reference_com_position": _float_payload(item.reference_com_position),
                "reference_com_orientation": _float_payload(
                    item.reference_com_orientation
                ),
            }
        case MujocoJointMap():
            return {
                "name": item.name,
                "mujoco_joint_id": item.mujoco_joint_id,
                "native_joint_id": item.native_joint_id,
                "kind": item.kind,
                "parent_body": item.parent_body,
                "child_body": item.child_body,
                "qpos_address": item.qpos_address,
                "dof_address": item.dof_address,
                "qpos0": _float_payload(item.qpos0),
                "damping": _float_payload(item.damping),
                "limited": item.limited,
                "range": _float_payload(item.range),
                "anchor": _float_payload(item.anchor),
                "axis": _float_payload(item.axis),
            }
        case MujocoActuatorMap():
            return {
                "name": item.name,
                "mujoco_actuator_id": item.mujoco_actuator_id,
                "native_actuator_id": item.native_actuator_id,
                "joint": item.joint,
                "gain": _float_payload(item.gain),
                "source_gear": _float_payload(item.source_gear),
                "native_gear": _float_payload(item.native_gear),
                "command_range": _float_payload(item.command_range),
                "force_range": _float_payload(item.force_range),
                "native_effort_limit": _float_payload(item.native_effort_limit),
            }
        case MujocoGeomMap():
            return {
                "name": item.name,
                "mujoco_geom_id": item.mujoco_geom_id,
                "mujoco_type": item.mujoco_type,
                "body": item.body,
                "role": item.role,
                "native_name": item.native_name,
            }
        case MujocoSensorMap():
            return {
                "name": item.name,
                "mujoco_sensor_id": item.mujoco_sensor_id,
                "quantity": item.quantity,
                "target": item.target,
                "units": item.units,
                "stage": item.stage,
                "address": item.address,
                "dimension": item.dimension,
            }
        case unknown:
            assert_never(unknown)


def _frame_name(kind: str, source_name: str, /) -> str:
    return f"{kind}:{source_name}"


def _quaternion_multiply(left: np.ndarray, right: np.ndarray, /) -> np.ndarray:
    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quaternion_conjugate(value: np.ndarray, /) -> np.ndarray:
    return np.asarray([value[0], -value[1], -value[2], -value[3]], dtype=np.float64)


def _unit_quaternion(value: np.ndarray, /) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not norm > 0.0 or not np.isfinite(norm):
        raise _refuse("The compiled model contains a degenerate quaternion.")
    return quaternion / norm


def _rotation(value: np.ndarray, /) -> np.ndarray:
    w, x, y, z = _unit_quaternion(value)
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _enum_name(enum: type, value: int, prefix: str, /) -> str:
    for name in dir(enum):
        if name.startswith(prefix) and int(getattr(enum, name)) == int(value):
            return name[len(prefix) :].lower()
    return f"unknown-{int(value)}"


def _flag_names(enum: type, mask: int, prefix: str, /) -> tuple[str, ...]:
    names: list[str] = []
    for name in dir(enum):
        if not name.startswith(prefix):
            continue
        bit = int(getattr(enum, name))
        if bit and mask & bit:
            names.append(name[len(prefix) :].lower())
    return tuple(sorted(names))


def _object_names(
    mujoco: ModuleType, model: Any, object_type: object, count: int, prefix: str, /
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    names: list[str] = []
    synthesized: list[int] = []
    for index in range(count):
        name = mujoco.mj_id2name(model, object_type, index)
        if name is None or not str(name):
            names.append(f"{prefix}/{index}")
            synthesized.append(index)
        else:
            names.append(str(name))
    if len(set(names)) != len(names):
        raise _refuse(f"Compiled {prefix} names are not unique after naming.")
    return tuple(names), tuple(synthesized)


def _loss(
    path: str,
    category: _AdapterLossCategory,
    rationale: str,
    /,
    *,
    changes_interpretation: bool,
    affected: Sequence[str],
) -> AdapterLoss:
    return AdapterLoss(
        path,
        "import",
        category,
        rationale,
        changes_interpretation=changes_interpretation,
        affected_capability_ids=affected,
    )


def _nonzero(value: ArrayLike, /) -> bool:
    array = np.asarray(value, dtype=np.float64)
    return bool(array.size) and bool(np.any(array != 0.0))


def _refuse_unsupported_inventory(mujoco: ModuleType, model: Any, /) -> None:
    counts = (
        ("nflex", "flexible bodies"),
        ("nmocap", "mocap bodies"),
        ("nplugin", "plugins"),
        ("npluginstate", "plugin state"),
        ("na", "actuator activation state"),
        ("nhistory", "actuator/sensor history buffers"),
        ("ngravcomp", "gravity compensation"),
    )
    for field, label in counts:
        if int(getattr(model, field, 0)):
            raise _refuse(f"Compiled {label} are outside the native profile.")
    option = model.opt
    if (
        float(option.density) != 0.0
        or float(option.viscosity) != 0.0
        or _nonzero(option.wind)
    ):
        raise _refuse("Fluid forces (density, viscosity, wind) are not native.")
    if int(getattr(option, "disableactuator", 0)):
        raise _refuse("Actuator-group disabling is outside the native profile.")
    sleep = getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", None)
    if sleep is not None and int(option.enableflags) & int(sleep):
        raise _refuse("Body sleeping changes dynamics and is not native.")
    for field, label in (
        ("body_gravcomp", "body gravity compensation"),
        ("jnt_stiffness", "passive joint springs"),
        ("jnt_stiffnesspoly", "polynomial passive joint springs"),
        ("jnt_actgravcomp", "actuator gravity compensation"),
        ("jnt_actfrclimited", "joint-level actuator force limits"),
        ("dof_dampingpoly", "polynomial joint damping"),
        ("actuator_armature", "actuator armature"),
        ("actuator_damping", "actuator damping"),
        ("actuator_dampingpoly", "polynomial actuator damping"),
        ("actuator_delay", "actuator delay"),
        ("actuator_history", "actuator history"),
        ("actuator_plugin", "actuator plugins"),
        ("body_plugin", "body plugins"),
        ("geom_plugin", "geom plugins"),
    ):
        if not hasattr(model, field):
            continue
        if field.endswith("plugin"):
            if np.any(np.asarray(getattr(model, field), dtype=np.int64) >= 0):
                raise _refuse(f"Compiled {label} are outside the native profile.")
        elif _nonzero(getattr(model, field)):
            raise _refuse(f"Compiled {label} are outside the native profile.")


@dataclass(frozen=True, slots=True)
class _GeomPairAdmission:
    """Host-only predicate reproducing MuJoCo's static geom-pair admission.

    Storage is per-geom (``O(G)``) plus the sparse compiled ``<exclude>`` and
    ``<pair>`` overrides; no pair table is materialized. The predicate is used
    only during adaptation and is not retained by the native model, which
    receives exclusively the resulting sparse excluded body pairs.
    """

    enabled: bool
    filterparent: bool
    geom_body: np.ndarray
    geom_weld: np.ndarray
    geom_parent_weld: np.ndarray
    geom_plane: np.ndarray
    contype: np.ndarray
    conaffinity: np.ndarray
    excluded_signatures: frozenset[int]
    explicit_pairs: frozenset[tuple[int, int]]

    @classmethod
    def from_model(
        cls, mujoco: ModuleType, model: Any, filterparent: bool, enabled: bool, /
    ) -> _GeomPairAdmission:
        weld = np.asarray(model.body_weldid, dtype=np.int64)
        parent = np.asarray(model.body_parentid, dtype=np.int64)
        geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
        geom_weld = weld[geom_body]
        return cls(
            enabled,
            filterparent,
            geom_body,
            geom_weld,
            weld[parent[geom_weld]],
            np.asarray(model.geom_type, dtype=np.int64)
            == int(mujoco.mjtGeom.mjGEOM_PLANE),
            np.asarray(model.geom_contype, dtype=np.int64),
            np.asarray(model.geom_conaffinity, dtype=np.int64),
            frozenset(
                int(item) for item in np.asarray(model.exclude_signature, dtype=np.int64)
            ),
            frozenset(
                (
                    min(int(first), int(second)),
                    max(int(first), int(second)),
                )
                for first, second in zip(
                    np.asarray(model.pair_geom1, dtype=np.int64),
                    np.asarray(model.pair_geom2, dtype=np.int64),
                    strict=True,
                )
            ),
        )

    def admitted(self, first: int, second: int, /) -> bool:
        if not self.enabled:
            return False
        low, high = (first, second) if first < second else (second, first)
        if (low, high) in self.explicit_pairs:
            return True
        weld_low = int(self.geom_weld[low])
        weld_high = int(self.geom_weld[high])
        if weld_low == weld_high or (self.geom_plane[low] and self.geom_plane[high]):
            return False
        if (
            self.filterparent
            and weld_low != 0
            and weld_high != 0
            and (
                weld_low == int(self.geom_parent_weld[high])
                or weld_high == int(self.geom_parent_weld[low])
            )
        ):
            return False
        body_low, body_high = sorted(
            (int(self.geom_body[low]), int(self.geom_body[high]))
        )
        if (body_low << 16) + body_high in self.excluded_signatures:
            return False
        return bool(
            (self.contype[low] & self.conaffinity[high])
            or (self.contype[high] & self.conaffinity[low])
        )

    def colliding_geoms(self, maximum_pair_checks: int, /) -> tuple[int, ...]:
        """Geoms in at least one admitted pair, within a declared check budget.

        The scan costs ``G(G-1)/2`` predicate evaluations and ``O(G)`` memory;
        it is refused before it starts when that exceeds the budget.
        """

        if not self.enabled:
            return ()
        count = self.geom_body.shape[0]
        checks = count * (count - 1) // 2
        if checks > maximum_pair_checks:
            raise _refuse(
                f"Collision-pair inventory needs {checks} predicate checks, above "
                f"maximum_geom_pair_checks={maximum_pair_checks}."
            )
        colliding = np.zeros((count,), dtype=np.bool_)
        for first in range(count):
            for second in range(first + 1, count):
                if (not colliding[first] or not colliding[second]) and self.admitted(
                    first, second
                ):
                    colliding[first] = colliding[second] = True
        return tuple(int(item) for item in np.flatnonzero(colliding))


def _model_digest(mujoco: ModuleType, model: Any, /) -> str:
    buffer = np.empty(int(mujoco.mj_sizeModel(model)), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class _SourceOptions:
    """Executed compiled option flags that change the admitted mechanics."""

    disabled: tuple[str, ...]
    enabled: tuple[str, ...]
    limits_executed: bool
    contact_enabled: bool
    damping_executed: bool
    frictionloss_executed: bool
    equality_executed: bool
    clamp_control: bool
    filterparent: bool
    gravity: np.ndarray
    timestep: float
    integrator: str


def _source_options(mujoco: ModuleType, model: Any, /) -> _SourceOptions:
    option = model.opt
    disable = int(option.disableflags)

    def is_disabled(name: str) -> bool:
        return bool(disable & int(getattr(mujoco.mjtDisableBit, f"mjDSBL_{name}")))

    constraints = not is_disabled("CONSTRAINT")
    gravity = (
        np.zeros((3,), dtype=np.float64)
        if is_disabled("GRAVITY")
        else np.asarray(option.gravity, dtype=np.float64)
    )
    if int(model.nu) and is_disabled("ACTUATION"):
        raise _refuse("Disabled actuation with declared actuators is not mapped.")
    return _SourceOptions(
        _flag_names(mujoco.mjtDisableBit, disable, "mjDSBL_"),
        _flag_names(mujoco.mjtEnableBit, int(option.enableflags), "mjENBL_"),
        constraints and not is_disabled("LIMIT"),
        constraints and not is_disabled("CONTACT"),
        not is_disabled("DAMPER"),
        constraints and not is_disabled("FRICTIONLOSS"),
        constraints and not is_disabled("EQUALITY"),
        not is_disabled("CLAMPCTRL"),
        not is_disabled("FILTERPARENT"),
        gravity,
        float(option.timestep),
        _enum_name(mujoco.mjtIntegrator, int(option.integrator), "mjINT_"),
    )


@dataclass(frozen=True, slots=True)
class _SourceNames:
    """Compiled object names by source index, with synthesized-name losses."""

    bodies: tuple[str, ...]
    joints: tuple[str, ...]
    actuators: tuple[str, ...]
    geoms: tuple[str, ...]
    sites: tuple[str, ...]
    sensors: tuple[str, ...]
    losses: tuple[AdapterLoss, ...]


def _source_names(mujoco: ModuleType, model: Any, /) -> _SourceNames:
    objects = mujoco.mjtObj
    inventory = (
        ("bodies", objects.mjOBJ_BODY, int(model.nbody), "body"),
        ("joints", objects.mjOBJ_JOINT, int(model.njnt), "joint"),
        ("actuators", objects.mjOBJ_ACTUATOR, int(model.nu), "actuator"),
        ("geoms", objects.mjOBJ_GEOM, int(model.ngeom), "geom"),
        ("sites", objects.mjOBJ_SITE, int(model.nsite), "site"),
        ("sensors", objects.mjOBJ_SENSOR, int(model.nsensor), "sensor"),
    )
    resolved = [
        _object_names(mujoco, model, object_type, count, prefix)
        for _, object_type, count, prefix in inventory
    ]
    losses = tuple(
        _loss(
            f"/{plural}/{index}/name",
            "synthesized",
            f"unnamed compiled {plural[:-1]} {index} received a positional native name",
            changes_interpretation=False,
            affected=(_NAME_CAPABILITY_ID,),
        )
        for (plural, _, _, _), (_, synthesized) in zip(inventory, resolved, strict=True)
        for index in synthesized
        if not (plural == "bodies" and index == 0)
    )
    return _SourceNames(
        resolved[0][0],
        resolved[1][0],
        resolved[2][0],
        resolved[3][0],
        resolved[4][0],
        resolved[5][0],
        losses,
    )


@dataclass(frozen=True, slots=True)
class _BodyFrames:
    """Physical fixed or floating base, qpos0 body frames and COM-centered native bodies.

    Per-compiled-body arrays are indexed by MuJoCo body ID (row 0 is the
    world); native arrays are in ``names`` ID order.
    """

    root: int
    root_motion: ArticulationRootMotion
    parent: np.ndarray
    joint_count: np.ndarray
    position: np.ndarray
    orientation: np.ndarray
    inertial_quaternion: np.ndarray
    com_in_body: np.ndarray
    names: RobotNameIDMap
    native_id: dict[int, int]
    masses: np.ndarray
    inertia: np.ndarray
    reference_position: np.ndarray
    reference_orientation: np.ndarray
    maps: tuple[MujocoBodyMap, ...]

    def to_com_point(self, body: int, point: ArrayLike, /) -> np.ndarray:
        """A point of compiled body frame ``body`` in its native COM frame."""

        return _rotation(self.inertial_quaternion[body]).T @ (
            np.asarray(point, dtype=np.float64) - self.com_in_body[body]
        )

    def to_com_orientation(self, body: int, quaternion: ArrayLike, /) -> np.ndarray:
        """An orientation in compiled body frame ``body`` relative to COM axes."""

        return _unit_quaternion(
            _quaternion_multiply(
                _quaternion_conjugate(self.inertial_quaternion[body]),
                np.asarray(quaternion, dtype=np.float64),
            )
        )


@dataclass(frozen=True, slots=True)
class _RootTopology:
    """Validated root body, root motion mode, and parent/joint-count arrays."""

    root: int
    root_motion: ArticulationRootMotion
    root_free_joint: int
    parent: np.ndarray
    joint_count: np.ndarray


def _root_topology(
    mujoco: ModuleType, model: Any, names: _SourceNames, /
) -> _RootTopology:
    """Validate one physical root (fixed or free) and admitted body joints."""

    parent = np.asarray(model.body_parentid, dtype=np.int64)
    world_children = [body for body in range(1, int(model.nbody)) if parent[body] == 0]
    if len(world_children) != 1:
        raise _refuse("Exactly one compiled body must attach to the world as the base.")
    root = world_children[0]
    joint_count = np.asarray(model.body_jntnum, dtype=np.int64)
    joint_type = np.asarray(model.jnt_type, dtype=np.int64)
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)
    ball_type = int(mujoco.mjtJoint.mjJNT_BALL)
    admitted_child = (
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
        ball_type,
    )
    root_jntnum = int(joint_count[root])
    if root_jntnum == 0:
        root_motion: ArticulationRootMotion = "fixed"
        root_free_joint = -1
    elif root_jntnum == 1:
        root_joint = int(model.body_jntadr[root])
        if int(joint_type[root_joint]) != free_type:
            raise _refuse(
                "The world child must be welded (no joint) or attached by a free joint."
            )
        root_motion = "free"
        root_free_joint = root_joint
    else:
        raise _refuse(
            f"Root body {names.bodies[root]!r} has multiple joints; only zero joints "
            "or one free joint is admitted on the root."
        )
    masses = np.asarray(model.body_mass, dtype=np.float64)
    for body in range(1, int(model.nbody)):
        if not masses[body] > 0.0:
            raise _refuse(
                f"Body {names.bodies[body]!r} has no positive compiled mass; "
                "no artificial mass is invented."
            )
        if int(joint_count[body]) > 1:
            raise _refuse(
                f"Body {names.bodies[body]!r} has multiple joints; only one "
                "joint per body is admitted."
            )
    for joint in range(int(model.njnt)):
        if joint == root_free_joint:
            continue
        if int(joint_type[joint]) not in admitted_child:
            raise _refuse(
                f"Joint {names.joints[joint]!r} is not a hinge, slide, or ball joint."
            )
    return _RootTopology(root, root_motion, root_free_joint, parent, joint_count)


def _body_frames(
    model: Any,
    names: _SourceNames,
    topology: _RootTopology,
    /,
) -> _BodyFrames:
    """Compose qpos0 frames and lower compiled inertials without shifting them."""

    root = topology.root
    parent = topology.parent
    joint_count = topology.joint_count
    count = int(model.nbody)
    position = np.zeros((count, 3), dtype=np.float64)
    orientation = np.tile(_IDENTITY_QUATERNION, (count, 1))
    inertial_quaternion = np.tile(_IDENTITY_QUATERNION, (count, 1))
    com_in_body = np.zeros((count, 3), dtype=np.float64)
    for body in range(1, count):
        rotation = _rotation(orientation[parent[body]])
        position[body] = position[parent[body]] + rotation @ np.asarray(
            model.body_pos[body], dtype=np.float64
        )
        orientation[body] = _unit_quaternion(
            _quaternion_multiply(
                orientation[parent[body]],
                np.asarray(model.body_quat[body], dtype=np.float64),
            )
        )
        inertial_quaternion[body] = _unit_quaternion(
            np.asarray(model.body_iquat[body], dtype=np.float64)
        )
        com_in_body[body] = np.asarray(model.body_ipos[body], dtype=np.float64)
    body_names = RobotNameIDMap(tuple(sorted(names.bodies[1:])))
    native_id = {
        body: int(body_names.id_for_name(names.bodies[body])) for body in range(1, count)
    }
    native_count = body_names.count
    masses = np.empty((native_count,), dtype=np.float64)
    inertia = np.zeros((native_count, 3, 3), dtype=np.float64)
    reference_position = np.empty((native_count, 3), dtype=np.float64)
    reference_orientation = np.empty((native_count, 4), dtype=np.float64)
    compiled_mass = np.asarray(model.body_mass, dtype=np.float64)
    maps: list[MujocoBodyMap] = []
    for body in range(1, count):
        index = native_id[body]
        com = position[body] + _rotation(orientation[body]) @ com_in_body[body]
        axes = _unit_quaternion(
            _quaternion_multiply(orientation[body], inertial_quaternion[body])
        )
        principal = np.asarray(model.body_inertia[body], dtype=np.float64)
        masses[index] = compiled_mass[body]
        inertia[index] = np.diag(principal)
        reference_position[index] = com
        reference_orientation[index] = axes
        maps.append(
            MujocoBodyMap(
                names.bodies[body],
                body,
                index,
                float(compiled_mass[body]),
                principal,
                com_in_body[body],
                inertial_quaternion[body],
                com,
                axes,
            )
        )
    return _BodyFrames(
        root,
        topology.root_motion,
        parent,
        joint_count,
        position,
        orientation,
        inertial_quaternion,
        com_in_body,
        body_names,
        native_id,
        masses,
        inertia,
        reference_position,
        reference_orientation,
        tuple(sorted(maps, key=lambda item: item.native_body_id)),
    )


@dataclass(frozen=True, slots=True)
class _TreeJoints:
    """Native tree edges in compiled traversal order and their source maps."""

    edges: tuple[NativeTreeJoint, ...]
    names: RobotNameIDMap
    maps: tuple[MujocoJointMap, ...]
    by_source: dict[int, MujocoJointMap]


@dataclass(frozen=True, slots=True)
class _DriveEntry:
    """Validated affine position/velocity actuator entry lowered to a PD drive."""

    label: str
    native_joint_id: int
    gain: float
    gear: float
    biasprm: np.ndarray
    forcelimited: bool
    forcerange: np.ndarray
    ctrl_clamped: bool = False
    qpos0: float = 0.0


def _lower_armature_plan(
    joint_armatures: Sequence[tuple[int, float]], /
) -> JointArmaturePlan | None:
    """Build a canonical per-joint `JointArmaturePlan` from nonzero entries."""

    entries = sorted(
        (
            (int(joint_id), float(value))
            for joint_id, value in joint_armatures
            if value != 0.0
        ),
        key=lambda item: item[0],
    )
    if not entries:
        return None
    if any(value < 0.0 or not np.isfinite(value) for _, value in entries):
        raise _refuse("Joint armature must be finite and nonnegative.")
    return JointArmaturePlan(
        np.asarray([value for _, value in entries], dtype=np.float64),
        joint_ids=np.asarray([joint_id for joint_id, _ in entries], dtype=np.int64),
    )


def _lower_friction_plan(
    joint_frictions: Sequence[tuple[int, float]], /
) -> JointFrictionPlan | None:
    """Build a canonical `JointFrictionPlan` from nonzero scalar friction entries."""

    entries = sorted(
        (
            (int(joint_id), float(value))
            for joint_id, value in joint_frictions
            if value != 0.0
        ),
        key=lambda item: item[0],
    )
    if not entries:
        return None
    if any(value < 0.0 or not np.isfinite(value) for _, value in entries):
        raise _refuse("Joint friction loss must be finite and nonnegative.")
    return JointFrictionPlan(
        np.asarray([joint_id for joint_id, _ in entries], dtype=np.int64),
        np.asarray([value for _, value in entries], dtype=np.float64),
    )


def _check_mimic_acyclic(entries: Sequence[tuple[int, int, float, float]], /) -> None:
    leader_of = {follower: leader for follower, leader, _, _ in entries}
    state: dict[int, int] = {}
    for start in leader_of:
        if state.get(start, 0) != 0:
            continue
        node = start
        visited: list[int] = []
        while node in leader_of and state.get(node, 0) == 0:
            state[node] = 1
            visited.append(node)
            node = leader_of[node]
        if state.get(node, 0) == 1:
            raise _refuse("Mimic joint coupling graph must be acyclic.")
        for item in visited:
            state[item] = 2


def _lower_mimic_equality_plan(
    rows: Sequence[tuple[int, int, ArrayLike]],
    /,
    *,
    compliance: Sequence[tuple[float, float]] | None = None,
) -> MimicJointCouplingPlan | None:
    """Lower linear 1:1 ``mjEQ_JOINT`` polynomial equalities to a mimic plan."""

    if not rows:
        return None
    if compliance is not None and len(compliance) != len(rows):
        raise _refuse("Mimic compliance rows must align with mimic equality rows.")
    parsed: list[tuple[int, int, float, float, float, float]] = []
    seen_followers: set[int] = set()
    for row_idx, (follower, leader, polycoef) in enumerate(rows):
        follower_id = int(follower)
        leader_id = int(leader)
        if leader_id < 0 or follower_id == leader_id:
            raise _refuse(
                "Joint equality constraints must couple two distinct scalar joints."
            )
        if follower_id in seen_followers:
            raise _refuse(
                f"Joint {follower_id} is driven by multiple mimic equality constraints."
            )
        seen_followers.add(follower_id)
        coef = np.asarray(polycoef, dtype=np.float64)
        if coef.shape != (5,) or not np.all(np.isfinite(coef)):
            raise _refuse("Joint equality polycoef must contain five finite values.")
        if _nonzero(coef[2:]):
            raise _refuse(
                "Higher-order polynomial joint equality constraints (polycoef[2:] != 0) "
                "are outside the native linear mimic profile."
            )
        omega_n, zeta = (0.0, 0.0) if compliance is None else compliance[row_idx]
        parsed.append(
            (
                follower_id,
                leader_id,
                float(coef[1]),
                float(coef[0]),
                float(omega_n),
                float(zeta),
            )
        )
    parsed.sort(key=lambda item: item[0])
    _check_mimic_acyclic([(a, b, c, d) for a, b, c, d, _, _ in parsed])
    has_compliance = any(item[4] > 0.0 for item in parsed)
    return MimicJointCouplingPlan(
        np.asarray([item[0] for item in parsed], dtype=np.int64),
        np.asarray([item[1] for item in parsed], dtype=np.int64),
        np.asarray([item[2] for item in parsed], dtype=np.float64),
        np.asarray([item[3] for item in parsed], dtype=np.float64),
        natural_frequency=(
            np.asarray([item[4] for item in parsed], dtype=np.float64)
            if has_compliance
            else None
        ),
        damping_ratio=(
            np.asarray([item[5] for item in parsed], dtype=np.float64)
            if has_compliance
            else None
        ),
    )


def _validate_drive_entry(
    entry: _DriveEntry, seen_joints: set[int], /
) -> tuple[float, float, float, float, bool]:
    if entry.ctrl_clamped:
        raise _refuse(
            f"Actuator {entry.label!r} has control-range clamping, which "
            "effort-limited implicit drives do not own."
        )
    bias = np.asarray(entry.biasprm, dtype=np.float64)
    if bias.size < 3 or bias[0] != 0.0 or _nonzero(bias[3:]):
        raise _refuse(f"Actuator {entry.label!r} has an unsupported affine bias term.")
    b1 = float(bias[1])
    b2 = float(bias[2])
    if b1 > 0.0 or b2 > 0.0 or (b1 == 0.0 and b2 == 0.0):
        raise _refuse(f"Actuator {entry.label!r} must have nonpositive PD bias terms.")
    if b1 < 0.0 and entry.qpos0 != 0.0:
        raise _refuse(
            f"Position drive actuator {entry.label!r} targets a joint with "
            f"nonzero qpos0={entry.qpos0}, which shifts the zero-control "
            "equilibrium away from the lifted reference coordinate."
        )
    expected_gain = -b1 if b1 < 0.0 else -b2
    if not np.isclose(entry.gain, expected_gain, rtol=1.0e-12, atol=1.0e-12):
        raise _refuse(
            f"Actuator {entry.label!r} gain does not match a position/velocity drive bias."
        )
    if entry.native_joint_id in seen_joints:
        raise _refuse(
            f"Multiple implicit drive actuators target the same joint for {entry.label!r}."
        )
    seen_joints.add(entry.native_joint_id)
    gear_sq = entry.gear * entry.gear
    if entry.forcelimited:
        force_range = np.asarray(entry.forcerange, dtype=np.float64)
        scaled = (
            entry.gear * float(force_range[0]),
            entry.gear * float(force_range[1]),
        )
        return -b1 * gear_sq, -b2 * gear_sq, min(scaled), max(scaled), True
    return -b1 * gear_sq, -b2 * gear_sq, -np.inf, np.inf, False


def _lower_drive_plan(entries: Sequence[_DriveEntry], /) -> ImplicitJointDrivePlan | None:
    """Lower validated position/velocity affine actuators to `ImplicitJointDrivePlan`."""

    if not entries:
        return None
    ordered = sorted(entries, key=lambda item: item.native_joint_id)
    seen_joints: set[int] = set()
    joint_ids: list[int] = []
    stiffness: list[float] = []
    damping: list[float] = []
    effort_lower: list[float] = []
    effort_upper: list[float] = []
    bounded = False
    for entry in ordered:
        k, c, low, high, is_bounded = _validate_drive_entry(entry, seen_joints)
        joint_ids.append(entry.native_joint_id)
        stiffness.append(k)
        damping.append(c)
        effort_lower.append(low)
        effort_upper.append(high)
        bounded = bounded or is_bounded
    mode: JointDriveMode = "box-constrained" if bounded else "implicit-diagonal"
    return ImplicitJointDrivePlan(
        np.asarray(joint_ids, dtype=np.int64),
        np.asarray(stiffness, dtype=np.float64),
        np.asarray(damping, dtype=np.float64),
        np.asarray(effort_lower, dtype=np.float64),
        np.asarray(effort_upper, dtype=np.float64),
        mode=mode,
    )


def _tree_edge(
    mujoco: ModuleType,
    model: Any,
    names: _SourceNames,
    frames: _BodyFrames,
    body: int,
    /,
) -> tuple[NativeTreeJoint, int]:
    """One parent-to-``body`` edge in world zero-configuration coordinates."""

    parent = names.bodies[int(frames.parent[body])]
    child = names.bodies[body]
    if int(frames.joint_count[body]) == 0:
        return NativeTreeJoint(f"weld/{child}", "fixed", parent, child), -1
    source = int(model.body_jntadr[body])
    joint_type = int(model.jnt_type[source])
    rotation = _rotation(frames.orientation[body])
    anchor = frames.position[body] + rotation @ np.asarray(
        model.jnt_pos[source], dtype=np.float64
    )
    if joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
        qpos_address = int(model.jnt_qposadr[source])
        q0 = np.asarray(model.qpos0[qpos_address : qpos_address + 4], dtype=np.float64)
        if not (
            np.allclose(q0, _IDENTITY_QUATERNION, atol=1.0e-9)
            or np.allclose(q0, -_IDENTITY_QUATERNION, atol=1.0e-9)
        ):
            raise _refuse(
                f"Ball joint {names.joints[source]!r} has non-identity qpos0 orientation."
            )
        return (
            NativeTreeJoint(names.joints[source], "ball", parent, child, anchor=anchor),
            source,
        )
    hinge = joint_type == int(mujoco.mjtJoint.mjJNT_HINGE)
    axis = rotation @ np.asarray(model.jnt_axis[source], dtype=np.float64)
    edge = NativeTreeJoint(
        names.joints[source],
        "hinge" if hinge else "prismatic",
        parent,
        child,
        anchor=anchor,
        axis=axis / np.linalg.norm(axis),
    )
    return edge, source


def _joint_map(
    model: Any, edge: NativeTreeJoint, source: int, joint_names: RobotNameIDMap, /
) -> MujocoJointMap:
    native = int(joint_names.id_for_name(edge.name))
    if source < 0:
        return MujocoJointMap(
            edge.name,
            -1,
            native,
            "fixed",
            edge.parent,
            edge.child,
            -1,
            -1,
            0.0,
            0.0,
            False,
            (0.0, 0.0),
            edge.anchor,
            edge.axis,
        )
    qpos_address = int(model.jnt_qposadr[source])
    dof_address = int(model.jnt_dofadr[source])
    if edge.kind == "ball":
        return MujocoJointMap(
            edge.name,
            source,
            native,
            "ball",
            edge.parent,
            edge.child,
            qpos_address,
            dof_address,
            0.0,
            0.0,
            bool(model.jnt_limited[source]),
            np.asarray(model.jnt_range[source], dtype=np.float64),
            edge.anchor,
            edge.axis,
        )
    kind: MujocoJointKind
    match edge.kind:
        case "fixed" | "hinge" | "prismatic":
            kind = edge.kind
        case _:
            raise _refuse(f"Unsupported native tree edge kind {edge.kind!r}.")
    return MujocoJointMap(
        edge.name,
        source,
        native,
        kind,
        edge.parent,
        edge.child,
        qpos_address,
        dof_address,
        float(model.qpos0[qpos_address]),
        float(model.dof_damping[dof_address]),
        bool(model.jnt_limited[source]),
        np.asarray(model.jnt_range[source], dtype=np.float64),
        edge.anchor,
        edge.axis,
    )


@dataclass(frozen=True, slots=True)
class _EqualityLowering:
    """Closed-loop edges, raw mimic rows, bilateral policy, and losses."""

    loop_edges: tuple[NativeTreeJoint, ...]
    mimic_source_rows: tuple[tuple[int, int, np.ndarray], ...]
    mimic_compliance: tuple[tuple[float, float], ...]
    bilateral_policy: BilateralSchurPolicy | None
    losses: tuple[AdapterLoss, ...]


def _equality_body_pair(
    mujoco: ModuleType, model: Any, index: int, label: str, /
) -> tuple[int, int]:
    if hasattr(model, "eq_objtype"):
        body_obj = int(mujoco.mjtObj.mjOBJ_BODY)
        if int(model.eq_objtype[index]) != body_obj:
            raise _refuse(
                f"Equality constraint {label!r} must reference bodies, not sites."
            )
    body1 = int(model.eq_obj1id[index])
    body2 = int(model.eq_obj2id[index])
    if body1 <= 0 or body2 <= 0 or body1 == body2:
        raise _refuse(
            f"Equality constraint {label!r} must join two distinct non-world bodies."
        )
    return body1, body2


def _equality_active_flags(model: Any, count: int, /) -> np.ndarray:
    if hasattr(model, "eq_active0"):
        raw = model.eq_active0
    elif hasattr(model, "eq_active"):
        raw = model.eq_active
    else:
        raise _refuse(
            "Compiled model with equality constraints exposes neither "
            "eq_active0 nor eq_active."
        )
    flags = np.asarray(raw, dtype=np.bool_)
    if flags.shape != (count,):
        raise _refuse(f"Compiled equality active-flag array must have shape ({count},).")
    return flags


def _parse_equality_compliance(
    model: Any, index: int, label: str, options: _SourceOptions, /
) -> tuple[float | None, float | None, AdapterLoss | None]:
    """Parse ``eq_solref``/``eq_solimp`` into ``(omega_n, zeta, solimp_loss)``.

    Default MuJoCo regularization lowers as a hard bilateral row
    ``(None, None, None)``. Custom ``solref``/``solimp`` lowers to exact
    inertia-invariant compliance ``(omega_n, zeta)``; non-constant ``solimp``
    impedance ``dmin != dmax`` records an explicit ``AdapterLoss``.
    """

    if "override" in options.enabled:
        solref = np.asarray(model.opt.o_solref, dtype=np.float64)
        solimp = np.asarray(model.opt.o_solimp, dtype=np.float64)
    else:
        solref = np.asarray(model.eq_solref[index], dtype=np.float64)
        solimp = np.asarray(model.eq_solimp[index], dtype=np.float64)
    if (
        solref.shape != (2,)
        or solimp.shape != (5,)
        or not np.all(np.isfinite(solref))
        or not np.all(np.isfinite(solimp))
    ):
        raise _refuse(
            f"Equality constraint {label!r} has invalid solref/solimp parameters."
        )
    if np.allclose(solref, _DEFAULT_EQ_SOLREF, rtol=0.0, atol=1.0e-12) and np.allclose(
        solimp, _DEFAULT_EQ_SOLIMP, rtol=0.0, atol=1.0e-12
    ):
        return None, None, None
    dmin, dmax = float(solimp[0]), float(solimp[1])
    if not (0.0 < dmin <= dmax <= 1.0):
        raise _refuse(
            f"Equality constraint {label!r} has invalid solimp impedance bounds "
            f"(dmin={dmin}, dmax={dmax}); expected 0 < dmin <= dmax <= 1."
        )
    s0, s1 = float(solref[0]), float(solref[1])
    if s0 > 0.0 and s1 > 0.0:
        omega_n = 1.0 / (s0 * s1)
        zeta = s1
    elif s0 < 0.0 and s1 <= 0.0:
        omega_n = math.sqrt(-s0)
        zeta = (-s1) / (2.0 * omega_n)
    else:
        raise _refuse(
            f"Equality constraint {label!r} has unsupported solref={solref.tolist()} "
            "(expected both positive (timeconst, dampratio) or direct (-stiffness, -damping))."
        )
    loss: AdapterLoss | None = None
    if not np.isclose(dmin, dmax, rtol=0.0, atol=1.0e-12):
        loss = _loss(
            f"/equalities/{index}/solimp",
            "transformed",
            f"position-dependent MuJoCo solimp impedance [{dmin:.4g}, {dmax:.4g}] "
            "was lowered to constant-impedance inertia-invariant compliance at dmax",
            changes_interpretation=False,
            affected=(_EQUALITY_LAW_CAPABILITY_ID,),
        )
    return omega_n, zeta, loss


def _loop_bilateral_policy(
    loop_compliances: Sequence[tuple[float, float] | None],
    timestep: float,
    /,
) -> BilateralSchurPolicy | None:
    """Build scalar `BilateralSchurPolicy` for compliant connect/weld loops."""

    if not loop_compliances or all(item is None for item in loop_compliances):
        return None
    if any(item is None for item in loop_compliances):
        raise _refuse(
            "Mixing hard and custom-compliant connect/weld loops cannot be "
            "represented by one scalar BilateralSchurPolicy."
        )
    present = [item for item in loop_compliances if item is not None]
    omega_n, zeta = present[0]
    for other_omega, other_zeta in present[1:]:
        if not (
            np.isclose(other_omega, omega_n, rtol=1.0e-9, atol=1.0e-12)
            and np.isclose(other_zeta, zeta, rtol=1.0e-9, atol=1.0e-12)
        ):
            raise _refuse(
                "Multiple closed-loop equalities with distinct custom solref/solimp "
                "compliance cannot be represented by one scalar BilateralSchurPolicy."
            )
    if not (math.isfinite(timestep) and timestep > 0.0):
        raise _refuse(
            "Compliant closed-loop equalities require a positive model timestep."
        )
    h = float(timestep)
    denom = h * omega_n * omega_n + 2.0 * omega_n * zeta
    if not (math.isfinite(denom) and denom > 0.0):
        raise _refuse("Invalid compliant closed-loop frequency/damping parameters.")
    rel_reg = 1.0 / (h * denom)
    erp = (h * omega_n * omega_n) / denom
    return BilateralSchurPolicy(
        relative_regularization=rel_reg,
        baumgarte_stiffness=erp,
    )


def _lower_connect_equality(
    mujoco: ModuleType,
    model: Any,
    index: int,
    label: str,
    data: np.ndarray,
    names: _SourceNames,
    frames: _BodyFrames,
    /,
) -> NativeTreeJoint:
    body1, body2 = _equality_body_pair(mujoco, model, index, label)
    if data.size < 6 or not np.all(np.isfinite(data[:6])):
        raise _refuse(
            f"Connect equality {label!r} requires six finite local anchor coordinates."
        )
    anchor1 = frames.position[body1] + _rotation(frames.orientation[body1]) @ data[:3]
    anchor2 = frames.position[body2] + _rotation(frames.orientation[body2]) @ data[3:6]
    if not np.allclose(anchor1, anchor2, rtol=1.0e-9, atol=_EQUALITY_POSE_TOLERANCE):
        raise _refuse(
            f"Connect equality {label!r} anchors do not coincide at qpos0; "
            "native ball loops require zero initial anchor residual."
        )
    return NativeTreeJoint(
        f"eq/{label}",
        "ball",
        names.bodies[body1],
        names.bodies[body2],
        anchor=anchor1,
    )


def _lower_weld_equality(
    mujoco: ModuleType,
    model: Any,
    index: int,
    label: str,
    data: np.ndarray,
    names: _SourceNames,
    frames: _BodyFrames,
    /,
) -> NativeTreeJoint:
    body1, body2 = _equality_body_pair(mujoco, model, index, label)
    if data.size < 11 or not np.all(np.isfinite(data[:11])):
        raise _refuse(
            f"Weld equality {label!r} requires eleven finite eq_data parameters."
        )
    torquescale = float(data[10])
    if not np.isclose(torquescale, 1.0, rtol=0.0, atol=1.0e-9):
        raise _refuse(
            f"Weld equality {label!r} torquescale={torquescale} != 1.0 is "
            "outside the native fixed-loop profile."
        )
    anchor2 = frames.position[body2] + _rotation(frames.orientation[body2]) @ data[:3]
    anchor1 = frames.position[body1] + _rotation(frames.orientation[body1]) @ data[3:6]
    if not np.allclose(anchor1, anchor2, rtol=1.0e-9, atol=_EQUALITY_POSE_TOLERANCE):
        raise _refuse(
            f"Weld equality {label!r} target anchor offset does not match the "
            "qpos0 relative body pose."
        )
    relquat = data[6:10]
    relquat_norm = float(np.linalg.norm(relquat))
    if not np.isclose(relquat_norm, 1.0, rtol=0.0, atol=1.0e-6):
        raise _refuse(f"Weld equality {label!r} has a non-unit relpose quaternion.")
    relquat_unit = relquat / relquat_norm
    expected_relquat = _unit_quaternion(
        _quaternion_multiply(
            _quaternion_conjugate(frames.orientation[body1]),
            frames.orientation[body2],
        )
    )
    if not (
        np.allclose(
            relquat_unit, expected_relquat, rtol=0.0, atol=_EQUALITY_POSE_TOLERANCE
        )
        or np.allclose(
            relquat_unit, -expected_relquat, rtol=0.0, atol=_EQUALITY_POSE_TOLERANCE
        )
    ):
        raise _refuse(
            f"Weld equality {label!r} relpose orientation does not match the "
            "qpos0 relative body pose."
        )
    return NativeTreeJoint(
        f"eq/{label}",
        "fixed",
        names.bodies[body1],
        names.bodies[body2],
    )


def _equalities(
    mujoco: ModuleType,
    model: Any,
    names: _SourceNames,
    frames: _BodyFrames,
    options: _SourceOptions,
    /,
) -> _EqualityLowering:
    count = int(getattr(model, "neq", 0))
    if not count:
        return _EqualityLowering((), (), (), None, ())
    eq_names, _ = _object_names(mujoco, model, mujoco.mjtObj.mjOBJ_EQUALITY, count, "eq")
    eq_enum = mujoco.mjtEq
    connect_type = int(eq_enum.mjEQ_CONNECT)
    weld_type = int(eq_enum.mjEQ_WELD)
    joint_type = int(eq_enum.mjEQ_JOINT)
    loop_edges: list[NativeTreeJoint] = []
    loop_compliances: list[tuple[float, float] | None] = []
    mimic_rows: list[tuple[int, int, np.ndarray]] = []
    mimic_compliance: list[tuple[float, float]] = []
    losses: list[AdapterLoss] = []
    active_flags = _equality_active_flags(model, count)
    for index in range(count):
        label = eq_names[index]
        if not options.equality_executed or not bool(active_flags[index]):
            losses.append(
                _loss(
                    f"/equalities/{index}",
                    "dropped",
                    "the compiled equality constraint is disabled in source options and not lowered",
                    changes_interpretation=False,
                    affected=(
                        _CAPABILITIES["robot.closed-loop-bilateral"].capability_id,
                    ),
                )
            )
            continue
        omega_n, zeta, solimp_loss = _parse_equality_compliance(
            model, index, label, options
        )
        if solimp_loss is not None:
            losses.append(solimp_loss)
        kind = int(model.eq_type[index])
        data = np.asarray(model.eq_data[index], dtype=np.float64)
        if kind == connect_type:
            loop_edges.append(
                _lower_connect_equality(mujoco, model, index, label, data, names, frames)
            )
            loop_compliances.append(
                None if omega_n is None or zeta is None else (omega_n, zeta)
            )
        elif kind == weld_type:
            loop_edges.append(
                _lower_weld_equality(mujoco, model, index, label, data, names, frames)
            )
            loop_compliances.append(
                None if omega_n is None or zeta is None else (omega_n, zeta)
            )
        elif kind == joint_type:
            obj1 = int(model.eq_obj1id[index])
            obj2 = int(model.eq_obj2id[index])
            mimic_rows.append((obj1, obj2, data[:5].copy()))
            mimic_compliance.append(
                (0.0, 0.0) if omega_n is None or zeta is None else (omega_n, zeta)
            )
        else:
            raise _refuse(
                f"Equality constraint {label!r} of type "
                f"{_enum_name(eq_enum, kind, 'mjEQ_')!r} is outside the native profile."
            )
    bilateral_policy = _loop_bilateral_policy(loop_compliances, options.timestep)
    return _EqualityLowering(
        tuple(loop_edges),
        tuple(mimic_rows),
        tuple(mimic_compliance),
        bilateral_policy,
        tuple(losses),
    )


def _tree_joints(
    mujoco: ModuleType,
    model: Any,
    names: _SourceNames,
    frames: _BodyFrames,
    loop_edges: Sequence[NativeTreeJoint],
    /,
) -> _TreeJoints:
    edges: list[NativeTreeJoint] = []
    sources: list[int] = []
    for body in range(1, int(model.nbody)):
        if body == frames.root:
            continue
        edge, source = _tree_edge(mujoco, model, names, frames, body)
        edges.append(edge)
        sources.append(source)
    all_names = [edge.name for edge in edges] + [edge.name for edge in loop_edges]
    if len(set(all_names)) != len(all_names):
        raise _refuse(
            "Synthesized fixed/loop edge names collide with compiled joint names."
        )
    joint_names = RobotNameIDMap(tuple(sorted(all_names)))
    maps = tuple(
        _joint_map(model, edge, source, joint_names)
        for edge, source in zip(edges, sources, strict=True)
    )
    return _TreeJoints(
        tuple(edges),
        joint_names,
        maps,
        {joint.mujoco_joint_id: joint for joint in maps if joint.kind != "fixed"},
    )


def _resolve_mimics(
    tree: _TreeJoints,
    mimic_source_rows: Sequence[tuple[int, int, np.ndarray]],
    /,
    *,
    mimic_compliance: Sequence[tuple[float, float]] | None = None,
) -> MimicJointCouplingPlan | None:
    resolved: list[tuple[int, int, np.ndarray]] = []
    for obj1, obj2, polycoef in mimic_source_rows:
        first = tree.by_source.get(obj1)
        second = tree.by_source.get(obj2)
        if (
            first is None
            or second is None
            or first.kind not in ("hinge", "prismatic")
            or second.kind not in ("hinge", "prismatic")
        ):
            raise _refuse(
                "Joint equality constraints must reference two mapped hinge or slide joints."
            )
        resolved.append((first.native_joint_id, second.native_joint_id, polycoef))
    return _lower_mimic_equality_plan(resolved, compliance=mimic_compliance)


@dataclass(frozen=True, slots=True)
class _JointLaws:
    """Executed damping, armature, friction, multi-DOF laws, and joint stops."""

    damping: ScalarJointDampingPlan | None
    stops: ReducedJointStopPlan | None
    armature: JointArmaturePlan | None
    joint_friction: JointFrictionPlan | None
    multidof_limits: SwingConeLimitPlan | None
    multidof_damping: MultiDOFJointDampingPlan | None
    multidof_friction: MultiDOFJointFrictionPlan | None
    limit_mode: MujocoJointLimitMode
    losses: tuple[AdapterLoss, ...]
    waivers: tuple[AdapterWaiver, ...]


def _check_free_root_laws(
    model: Any,
    root_free_joint: int,
    options: _SourceOptions,
    armature_values: np.ndarray,
    damping_values: np.ndarray,
    friction_values: np.ndarray,
    /,
) -> None:
    if root_free_joint < 0:
        return
    dof = int(model.jnt_dofadr[root_free_joint])
    if _nonzero(armature_values[dof : dof + 6]):
        raise _refuse("Free-root joint armature is outside the native profile.")
    if options.damping_executed and _nonzero(damping_values[dof : dof + 6]):
        raise _refuse("Free-root joint damping is outside the native profile.")
    if options.frictionloss_executed and _nonzero(friction_values[dof : dof + 6]):
        raise _refuse("Free-root dry friction loss is outside the native profile.")


@dataclass(frozen=True, slots=True)
class _BallJointLowering:
    armatures: list[tuple[int, float]]
    has_nonuniform_armature: bool
    multidof_damping: MultiDOFJointDampingPlan | None
    multidof_friction: MultiDOFJointFrictionPlan | None
    limited_joints: list[MujocoJointMap]


def _lower_ball_joint_laws(
    tree: _TreeJoints,
    options: _SourceOptions,
    armature_values: np.ndarray,
    damping_values: np.ndarray,
    friction_values: np.ndarray,
    /,
) -> _BallJointLowering:
    ball_armatures: list[tuple[int, float]] = []
    has_nonuniform = False
    damp_ids: list[int] = []
    damp_vecs: list[np.ndarray] = []
    fric_ids: list[int] = []
    fric_vecs: list[np.ndarray] = []
    limited_balls: list[MujocoJointMap] = []
    for joint in tree.maps:
        if joint.kind != "ball":
            continue
        dof = joint.dof_address
        if joint.limited:
            limited_balls.append(joint)
        if options.damping_executed and _nonzero(damping_values[dof : dof + 3]):
            vec = np.asarray(damping_values[dof : dof + 3], dtype=np.float64)
            if not np.all(np.isfinite(vec)) or np.any(vec < 0.0):
                raise _refuse(
                    f"Ball joint {joint.name!r} damping must be finite and nonnegative."
                )
            damp_ids.append(joint.native_joint_id)
            damp_vecs.append(vec)
        if options.frictionloss_executed and _nonzero(friction_values[dof : dof + 3]):
            vec = np.asarray(friction_values[dof : dof + 3], dtype=np.float64)
            if not np.all(np.isfinite(vec)) or np.any(vec < 0.0):
                raise _refuse(
                    f"Ball joint {joint.name!r} friction loss must be finite and nonnegative."
                )
            fric_ids.append(joint.native_joint_id)
            fric_vecs.append(vec)
        slice_arm = np.asarray(armature_values[dof : dof + 3], dtype=np.float64)
        if not np.all(np.isfinite(slice_arm)) or np.any(slice_arm < 0.0):
            raise _refuse(
                f"Ball joint {joint.name!r} armature must be finite and nonnegative."
            )
        if not np.allclose(slice_arm, slice_arm[0], rtol=0.0, atol=1.0e-15):
            has_nonuniform = True
        ball_armatures.append((joint.native_joint_id, float(slice_arm[0])))
    multidof_damping: MultiDOFJointDampingPlan | None = None
    if damp_ids:
        order = np.argsort(np.asarray(damp_ids, dtype=np.int64))
        multidof_damping = MultiDOFJointDampingPlan(
            np.asarray([damp_ids[i] for i in order], dtype=np.int64),
            np.asarray([damp_vecs[i] for i in order], dtype=np.float64),
        )
    multidof_friction: MultiDOFJointFrictionPlan | None = None
    if fric_ids:
        order = np.argsort(np.asarray(fric_ids, dtype=np.int64))
        multidof_friction = MultiDOFJointFrictionPlan(
            np.asarray([fric_ids[i] for i in order], dtype=np.int64),
            np.asarray([fric_vecs[i] for i in order], dtype=np.float64),
        )
    return _BallJointLowering(
        ball_armatures,
        has_nonuniform,
        multidof_damping,
        multidof_friction,
        limited_balls,
    )


def _lower_per_dof_armature(
    topology: _RootTopology,
    tree: _TreeJoints,
    armature_values: np.ndarray,
    /,
) -> JointArmaturePlan:
    parents = {edge.parent for edge in tree.edges}
    children = {edge.child for edge in tree.edges}
    roots = sorted(parents - children)
    if len(roots) != 1:
        raise _refuse(
            "Could not uniquely identify articulation root for per-DOF armature."
        )
    root_nv, slices, _ = _bfs_joint_velocity_slices(
        (roots[0],), (topology.root_motion,), tree.edges
    )
    nv = root_nv + sum(sl.stop - sl.start for sl in slices.values())
    per_dof = np.zeros((nv,), dtype=np.float64)
    for joint in tree.maps:
        if joint.kind == "fixed":
            continue
        sl = slices[joint.name]
        width = sl.stop - sl.start
        values = np.asarray(
            armature_values[joint.dof_address : joint.dof_address + width],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise _refuse("Joint armature must be finite and nonnegative.")
        per_dof[sl] = values
    return JointArmaturePlan(per_dof)


def _lower_ball_swing_limits(
    model: Any, limited_balls: Sequence[MujocoJointMap], /
) -> tuple[SwingConeLimitPlan | None, tuple[AdapterLoss, ...]]:
    if not limited_balls:
        return None, ()
    margins = np.asarray(model.jnt_margin, dtype=np.float64)
    if _nonzero(margins[[joint.mujoco_joint_id for joint in limited_balls]]):
        raise _refuse("Ball joint-limit margins have no native stop equivalent.")
    ordered = sorted(limited_balls, key=lambda joint: joint.native_joint_id)
    cone_angles: list[float] = []
    ball_losses: list[AdapterLoss] = []
    for joint in ordered:
        low, high = float(joint.range[0]), float(joint.range[1])
        cone = max(abs(low), abs(high))
        if not (math.isfinite(cone) and 0.0 < cone < math.pi):
            raise _refuse(
                f"Ball joint {joint.name!r} limit range ({low}, {high}) must define "
                "a cone half-angle in (0, pi)."
            )
        if not (low == 0.0 or np.isclose(low, -high, rtol=0.0, atol=1.0e-12)):
            raise _refuse(
                f"Ball joint {joint.name!r} limit range ({low}, {high}) must be "
                "symmetric or [0, cone_angle]."
            )
        cone_angles.append(cone)
        ball_losses.append(
            _loss(
                f"/joints/{joint.mujoco_joint_id}/ball_limit",
                "transformed",
                f"MuJoCo total-angle spherical ball limit on joint {joint.name!r} "
                "was lowered to a swing-only cone limit with unconstrained twist",
                changes_interpretation=True,
                affected=(_LIMIT_LAW_CAPABILITY_ID,),
            )
        )
    angles_arr = np.asarray(cone_angles, dtype=np.float64)
    return (
        SwingConeLimitPlan(
            np.asarray([joint.native_joint_id for joint in ordered], dtype=np.int64),
            angles_arr,
            angles_arr,
        ),
        tuple(ball_losses),
    )


def _lower_joint_stops(
    model: Any,
    scalar: Sequence[MujocoJointMap],
    limited_balls: Sequence[MujocoJointMap],
    options: _SourceOptions,
    joint_stops: MujocoJointStopTransformation | None,
    /,
) -> tuple[
    ReducedJointStopPlan | None,
    SwingConeLimitPlan | None,
    MujocoJointLimitMode,
    tuple[AdapterLoss, ...],
    tuple[AdapterWaiver, ...],
]:
    limited_scalar = [joint for joint in scalar if joint.limited]
    all_limited = [*limited_scalar, *limited_balls]
    if not all_limited:
        return None, None, "none", (), ()
    if not options.limits_executed:
        losses = tuple(
            _loss(
                f"/joints/{joint.mujoco_joint_id}/range",
                "dropped",
                "the compiled limit is disabled by the source option flags and is "
                "retained only as evidence",
                changes_interpretation=False,
                affected=(_LIMIT_LAW_CAPABILITY_ID,),
            )
            for joint in all_limited
        )
        return None, None, "disabled-in-source", losses, ()
    if joint_stops is None:
        raise _refuse(
            "Executed MuJoCo joint limits are regularized constraints; pass an "
            "explicit MujocoJointStopTransformation to lower them to native hard "
            "stops."
        )
    stops: ReducedJointStopPlan | None = None
    if limited_scalar:
        margins = np.asarray(model.jnt_margin, dtype=np.float64)
        if _nonzero(margins[[joint.mujoco_joint_id for joint in limited_scalar]]):
            raise _refuse("Joint-limit margins have no native stop equivalent.")
        stops = ReducedJointStopPlan(
            np.asarray(
                [joint.native_joint_id for joint in limited_scalar], dtype=np.int64
            ),
            np.asarray(
                [joint.range[0] - joint.qpos0 for joint in limited_scalar],
                dtype=np.float64,
            ),
            np.asarray(
                [joint.range[1] - joint.qpos0 for joint in limited_scalar],
                dtype=np.float64,
            ),
        )
    multidof_limits, ball_losses = _lower_ball_swing_limits(model, limited_balls)
    loss = _loss(
        "/joints/limits",
        "transformed",
        "MuJoCo solref/solimp-regularized joint limits were replaced by native "
        "coupled hard unilateral stops and swing-cone limits on lifted coordinates",
        changes_interpretation=True,
        affected=(_LIMIT_LAW_CAPABILITY_ID,),
    )
    all_losses = (loss, *ball_losses)
    waivers = tuple(
        AdapterWaiver(item, joint_stops.rationale)
        for item in all_losses
        if item.changes_interpretation
    )
    return (
        stops,
        multidof_limits,
        "native-hard-stops",
        all_losses,
        waivers,
    )


def _joint_laws(
    model: Any,
    topology: _RootTopology,
    tree: _TreeJoints,
    options: _SourceOptions,
    joint_stops: MujocoJointStopTransformation | None,
    /,
) -> _JointLaws:
    armature_values = np.asarray(model.dof_armature, dtype=np.float64)
    damping_values = np.asarray(model.dof_damping, dtype=np.float64)
    friction_values = np.asarray(model.dof_frictionloss, dtype=np.float64)
    _check_free_root_laws(
        model,
        topology.root_free_joint,
        options,
        armature_values,
        damping_values,
        friction_values,
    )
    ball = _lower_ball_joint_laws(
        tree, options, armature_values, damping_values, friction_values
    )
    scalar = [joint for joint in tree.maps if joint.kind in ("hinge", "prismatic")]
    damped = [joint for joint in scalar if joint.damping != 0.0]
    damping = (
        ScalarJointDampingPlan(
            np.asarray([joint.native_joint_id for joint in damped], dtype=np.int64),
            np.asarray([joint.damping for joint in damped], dtype=np.float64),
        )
        if damped and options.damping_executed
        else None
    )
    if ball.has_nonuniform_armature:
        armature: JointArmaturePlan | None = _lower_per_dof_armature(
            topology, tree, armature_values
        )
    else:
        scalar_armatures = [
            (joint.native_joint_id, float(armature_values[joint.dof_address]))
            for joint in scalar
        ]
        armature = _lower_armature_plan([*scalar_armatures, *ball.armatures])
    joint_friction = (
        _lower_friction_plan(
            [
                (joint.native_joint_id, float(friction_values[joint.dof_address]))
                for joint in scalar
            ]
        )
        if options.frictionloss_executed
        else None
    )
    stops, multidof_limits, limit_mode, losses, waivers = _lower_joint_stops(
        model, scalar, ball.limited_joints, options, joint_stops
    )
    return _JointLaws(
        damping,
        stops,
        armature,
        joint_friction,
        multidof_limits,
        ball.multidof_damping,
        ball.multidof_friction,
        limit_mode,
        losses,
        waivers,
    )


@dataclass(frozen=True, slots=True)
class _Actuation:
    """Stateless joint motors and implicit PD drives in canonical ID order."""

    names: RobotNameIDMap | None
    rows: tuple[MujocoActuatorMap, ...]
    motors: ScalarJointMotorPlan | None
    drives: ImplicitJointDrivePlan | None


def _validate_actuator_common(
    mujoco: ModuleType,
    model: Any,
    actuator: int,
    label: str,
    tree: _TreeJoints,
    /,
) -> tuple[MujocoJointMap, float, float]:
    if int(model.actuator_trntype[actuator]) != int(mujoco.mjtTrn.mjTRN_JOINT):
        raise _refuse(f"Actuator {label!r} does not use a joint transmission.")
    if int(model.actuator_dyntype[actuator]) != int(mujoco.mjtDyn.mjDYN_NONE):
        raise _refuse(f"Actuator {label!r} has stateful activation dynamics.")
    gain_parameters = np.asarray(model.actuator_gainprm[actuator], dtype=np.float64)
    if int(model.actuator_gaintype[actuator]) != int(
        mujoco.mjtGain.mjGAIN_FIXED
    ) or _nonzero(gain_parameters[1:]):
        raise _refuse(f"Actuator {label!r} has a state-dependent gain.")
    gear_vector = np.asarray(model.actuator_gear[actuator], dtype=np.float64)
    if _nonzero(gear_vector[1:]):
        raise _refuse(f"Actuator {label!r} has a non-scalar joint gear.")
    source_joint = int(model.actuator_trnid[actuator, 0])
    joint = tree.by_source.get(source_joint)
    if joint is None or joint.kind not in ("hinge", "prismatic"):
        raise _refuse(f"Actuator {label!r} drives an unmapped or non-scalar joint.")
    gain = float(gain_parameters[0])
    gear = float(gear_vector[0])
    if gain == 0.0 or gear == 0.0:
        raise _refuse(f"Actuator {label!r} has a zero gain or gear.")
    return joint, gain, gear


def _motor_row(
    model: Any,
    actuator: int,
    label: str,
    native_id: int,
    joint: MujocoJointMap,
    gain: float,
    gear: float,
    clamp_control: bool,
    /,
) -> MujocoActuatorMap:
    unbounded = np.asarray([-np.inf, np.inf], dtype=np.float64)
    ctrl_range = (
        np.asarray(model.actuator_ctrlrange[actuator], dtype=np.float64)
        if clamp_control and bool(model.actuator_ctrllimited[actuator])
        else unbounded
    )
    force_range = unbounded
    effort_limit = np.inf
    if bool(model.actuator_forcelimited[actuator]):
        force_range = np.asarray(model.actuator_forcerange[actuator], dtype=np.float64)
        if force_range[0] != -force_range[1] or force_range[1] < 0.0:
            raise _refuse(
                f"Actuator {label!r} has an asymmetric force range, which the "
                "native symmetric effort clamp cannot represent."
            )
        effort_limit = abs(gear) * float(force_range[1])
    return MujocoActuatorMap(
        label,
        actuator,
        native_id,
        joint.name,
        gain,
        gear,
        gain * gear,
        ctrl_range,
        force_range,
        effort_limit,
    )


def _build_motor_actuation(
    model: Any,
    motor_specs: Sequence[tuple[int, str, MujocoJointMap, float, float]],
    tree: _TreeJoints,
    clamp_control: bool,
    drives: ImplicitJointDrivePlan | None,
    /,
) -> _Actuation:
    if not motor_specs:
        return _Actuation(None, (), None, drives)
    actuator_names = RobotNameIDMap(tuple(sorted(spec[1] for spec in motor_specs)))
    rows = sorted(
        (
            _motor_row(
                model,
                actuator,
                label,
                int(actuator_names.id_for_name(label)),
                joint,
                gain,
                gear,
                clamp_control,
            )
            for actuator, label, joint, gain, gear in motor_specs
        ),
        key=lambda row: row.native_actuator_id,
    )
    motors = ScalarJointMotorPlan(
        np.asarray(
            [int(tree.names.id_for_name(row.joint)) for row in rows], dtype=np.int64
        ),
        np.asarray([row.native_gear for row in rows], dtype=np.float64),
        effort_limit=np.asarray(
            [row.native_effort_limit for row in rows], dtype=np.float64
        ),
        command_lower=np.asarray(
            [row.command_range[0] for row in rows], dtype=np.float64
        ),
        command_upper=np.asarray(
            [row.command_range[1] for row in rows], dtype=np.float64
        ),
    )
    return _Actuation(actuator_names, tuple(rows), motors, drives)


def _actuation(
    mujoco: ModuleType,
    model: Any,
    names: _SourceNames,
    tree: _TreeJoints,
    options: _SourceOptions,
    /,
) -> _Actuation:
    if not int(model.nu):
        return _Actuation(None, (), None, None)
    none_bias = int(mujoco.mjtBias.mjBIAS_NONE)
    affine_bias = int(mujoco.mjtBias.mjBIAS_AFFINE)
    motor_specs: list[tuple[int, str, MujocoJointMap, float, float]] = []
    drive_entries: list[_DriveEntry] = []
    for actuator in range(int(model.nu)):
        label = names.actuators[actuator]
        joint, gain, gear = _validate_actuator_common(
            mujoco, model, actuator, label, tree
        )
        bias_type = int(model.actuator_biastype[actuator])
        bias_prm = np.asarray(model.actuator_biasprm[actuator], dtype=np.float64)
        if bias_type == none_bias or (
            bias_type == affine_bias and not _nonzero(bias_prm)
        ):
            motor_specs.append((actuator, label, joint, gain, gear))
        elif bias_type == affine_bias:
            drive_entries.append(
                _DriveEntry(
                    label,
                    joint.native_joint_id,
                    gain,
                    gear,
                    bias_prm,
                    bool(model.actuator_forcelimited[actuator]),
                    np.asarray(model.actuator_forcerange[actuator], dtype=np.float64),
                    ctrl_clamped=(
                        options.clamp_control
                        and bool(model.actuator_ctrllimited[actuator])
                    ),
                    qpos0=joint.qpos0,
                )
            )
        else:
            raise _refuse(f"Actuator {label!r} uses an unsupported bias law.")
    drives = _lower_drive_plan(drive_entries)
    return _build_motor_actuation(model, motor_specs, tree, options.clamp_control, drives)


def _frame_plan(
    model: Any, names: _SourceNames, frames: _BodyFrames, /
) -> tuple[RobotFramePlan, tuple[tuple[str, str, int], ...]]:
    """Every body origin and site, exactly in native COM body frames."""

    entries: list[tuple[str, str, int, np.ndarray, np.ndarray]] = [
        (
            _frame_name("body", names.bodies[body]),
            "body",
            body,
            frames.to_com_point(body, np.zeros((3,), dtype=np.float64)),
            frames.to_com_orientation(body, _IDENTITY_QUATERNION),
        )
        for body in range(1, int(model.nbody))
    ]
    site_body = np.asarray(model.site_bodyid, dtype=np.int64)
    for site in range(int(model.nsite)):
        body = int(site_body[site])
        if body == 0:
            raise _refuse(
                f"World site {names.sites[site]!r} is not attached to a native body."
            )
        entries.append(
            (
                _frame_name("site", names.sites[site]),
                "site",
                body,
                frames.to_com_point(body, model.site_pos[site]),
                frames.to_com_orientation(body, model.site_quat[site]),
            )
        )
    entries.sort(key=lambda entry: entry[0])
    plan = RobotFramePlan(
        RobotNameIDMap(tuple(entry[0] for entry in entries)),
        np.asarray([frames.native_id[entry[2]] for entry in entries], dtype=np.int64),
        np.asarray([entry[3] for entry in entries], dtype=np.float64).reshape((-1, 3)),
        np.asarray([entry[4] for entry in entries], dtype=np.float64).reshape((-1, 4)),
    )
    records = tuple((entry[0], entry[1], frames.native_id[entry[2]]) for entry in entries)
    return plan, records


@dataclass(frozen=True, slots=True)
class _TendonLowering:
    """Lowered fixed and spatial tendons plus any tendon-level losses."""

    fixed_tendons: FixedTendonPlan | None
    spatial_tendons: SpatialTendonPlan | None
    spatial_tendon_local_positions: np.ndarray | None
    losses: tuple[AdapterLoss, ...]


def _tendon_rest_length(model: Any, index: int, label: str, /) -> float:
    length0 = (
        float(model.tendon_length0[index]) if hasattr(model, "tendon_length0") else 0.0
    )
    if not hasattr(model, "tendon_lengthspring"):
        return length0
    raw = np.asarray(model.tendon_lengthspring[index], dtype=np.float64)
    if raw.ndim == 0:
        val = float(raw)
        return length0 if val < 0.0 else val
    if raw.shape == (2,):
        low, high = float(raw[0]), float(raw[1])
        if low == -1.0 and high == -1.0:
            return length0
        if not np.isclose(low, high, rtol=0.0, atol=1.0e-12):
            raise _refuse(
                f"Tendon {label!r} deadband springlength [{low}, {high}] with "
                "low != high is outside the native single-rest-length tendon profile."
            )
        return low
    raise _refuse(f"Tendon {label!r} has unexpected tendon_lengthspring shape.")


def _tendon_scalar_params(
    model: Any,
    index: int,
    label: str,
    options: _SourceOptions,
    losses: list[AdapterLoss],
    /,
) -> tuple[float, float, float, float, float]:
    """Return ``(rest_length, lower_limit, upper_limit, stiffness, damping)``."""

    if hasattr(model, "tendon_frictionloss") and options.frictionloss_executed:
        if float(model.tendon_frictionloss[index]) != 0.0:
            raise _refuse(
                f"Tendon {label!r} dry frictionloss is outside the native tendon profile."
            )
    for poly_field, desc in (
        ("tendon_stiffnesspoly", "polynomial tendon stiffness"),
        ("tendon_dampingpoly", "polynomial tendon damping"),
    ):
        if hasattr(model, poly_field) and _nonzero(
            np.asarray(getattr(model, poly_field)[index], dtype=np.float64)
        ):
            raise _refuse(f"Tendon {label!r} {desc} is outside the native profile.")
    stiffness = (
        float(model.tendon_stiffness[index])
        if hasattr(model, "tendon_stiffness")
        else 0.0
    )
    damping = (
        float(model.tendon_damping[index])
        if options.damping_executed and hasattr(model, "tendon_damping")
        else 0.0
    )
    if not (math.isfinite(stiffness) and stiffness >= 0.0):
        raise _refuse(f"Tendon {label!r} stiffness must be finite and nonnegative.")
    if not (math.isfinite(damping) and damping >= 0.0):
        raise _refuse(f"Tendon {label!r} damping must be finite and nonnegative.")
    rest = _tendon_rest_length(model, index, label)
    if not math.isfinite(rest):
        raise _refuse(f"Tendon {label!r} rest length must be finite.")
    limited = (
        bool(model.tendon_limited[index]) if hasattr(model, "tendon_limited") else False
    )
    lower, upper = -math.inf, math.inf
    if limited:
        if not options.limits_executed:
            losses.append(
                _loss(
                    f"/tendons/{index}/range",
                    "dropped",
                    "the compiled tendon limit is disabled by source option flags",
                    changes_interpretation=False,
                    affected=(_LIMIT_LAW_CAPABILITY_ID,),
                )
            )
        else:
            if (
                hasattr(model, "tendon_margin")
                and float(model.tendon_margin[index]) != 0.0
            ):
                raise _refuse(
                    f"Tendon {label!r} limit margin is outside the native tendon profile."
                )
            rng = np.asarray(model.tendon_range[index], dtype=np.float64)
            lower, upper = float(rng[0]), float(rng[1])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
                raise _refuse(f"Tendon {label!r} has invalid limit range.")
    return rest, lower, upper, stiffness, damping


def _lower_spatial_tendon_route(
    mujoco: ModuleType,
    model: Any,
    label: str,
    wrap_slice: range,
    frames: _BodyFrames,
    base_segment_offset: int,
    /,
) -> tuple[
    list[int],
    list[np.ndarray],
    list[tuple[int, int, TendonWrapKind, np.ndarray, float, np.ndarray, np.ndarray]],
]:
    """Parse one spatial tendon's sites and sphere/cylinder wrap obstacles."""

    wrap_enum = mujoco.mjtWrap
    site_type = int(wrap_enum.mjWRAP_SITE)
    sphere_type = int(wrap_enum.mjWRAP_SPHERE)
    cyl_type = int(wrap_enum.mjWRAP_CYLINDER)
    pulley_type = int(wrap_enum.mjWRAP_PULLEY)

    wrap_type = np.asarray(model.wrap_type, dtype=np.int64)
    wrap_objid = np.asarray(model.wrap_objid, dtype=np.int64)
    wrap_prm = np.asarray(model.wrap_prm, dtype=np.float64)
    site_body = np.asarray(model.site_bodyid, dtype=np.int64)
    geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)

    point_bodies: list[int] = []
    point_locals: list[np.ndarray] = []
    pending_wrap: (
        tuple[int, TendonWrapKind, np.ndarray, float, np.ndarray, np.ndarray] | None
    ) = None
    wraps: list[
        tuple[int, int, TendonWrapKind, np.ndarray, float, np.ndarray, np.ndarray]
    ] = []

    for w_idx in wrap_slice:
        wtype = int(wrap_type[w_idx])
        obj_id = int(wrap_objid[w_idx])
        prm = float(wrap_prm[w_idx])
        if wtype == pulley_type:
            if not np.isclose(prm, 1.0, rtol=0.0, atol=1.0e-12):
                raise _refuse(
                    f"Spatial tendon {label!r} pulley divisor {prm} != 1.0 is "
                    "outside the native spatial tendon profile."
                )
            continue
        if wtype == site_type:
            body = int(site_body[obj_id])
            if body <= 0:
                raise _refuse(
                    f"Spatial tendon {label!r} references world site {obj_id}, which "
                    "has no native body."
                )
            local_pos = frames.to_com_point(body, model.site_pos[obj_id])
            if pending_wrap is not None:
                seg_idx = base_segment_offset + len(point_bodies) - 1
                wraps.append((seg_idx, *pending_wrap))
                pending_wrap = None
            point_bodies.append(frames.native_id[body])
            point_locals.append(local_pos)
            continue
        if wtype in (sphere_type, cyl_type):
            if not point_bodies or pending_wrap is not None:
                raise _refuse(
                    f"Spatial tendon {label!r} wrap obstacle must sit between two "
                    "consecutive sites."
                )
            body = int(geom_body[obj_id])
            if body <= 0:
                raise _refuse(
                    f"Spatial tendon {label!r} wrap obstacle on world geom {obj_id} "
                    "has no native body."
                )
            geom_pos = np.asarray(model.geom_pos[obj_id], dtype=np.float64)
            geom_quat = np.asarray(model.geom_quat[obj_id], dtype=np.float64)
            radius = float(model.geom_size[obj_id, 0])
            if not (math.isfinite(radius) and radius > 0.0):
                raise _refuse(
                    f"Spatial tendon {label!r} wrap obstacle radius must be positive."
                )
            local_center = frames.to_com_point(body, geom_pos)
            kind: TendonWrapKind = "sphere" if wtype == sphere_type else "cylinder"
            axis_in_body = _rotation(geom_quat)[:, 2]
            local_axis = _rotation(frames.inertial_quaternion[body]).T @ axis_in_body
            side_dir = np.zeros((3,), dtype=np.float64)
            side_id = int(round(prm))
            if side_id >= 0:
                if int(site_body[side_id]) != body:
                    raise _refuse(
                        f"Spatial tendon {label!r} wrap sidesite must belong to the "
                        "same body as the wrap geom."
                    )
                side_pos = frames.to_com_point(body, model.site_pos[side_id])
                side_vec = side_pos - local_center
                if float(np.linalg.norm(side_vec)) <= np.finfo(np.float64).eps:
                    raise _refuse(
                        f"Spatial tendon {label!r} wrap sidesite coincides with geom center."
                    )
                side_dir = side_vec
            pending_wrap = (
                frames.native_id[body],
                kind,
                local_center,
                radius,
                local_axis,
                side_dir,
            )
            continue
        raise _refuse(
            f"Spatial tendon {label!r} uses unsupported wrap type "
            f"{_enum_name(wrap_enum, wtype, 'mjWRAP_')!r}."
        )
    if pending_wrap is not None or len(point_bodies) < 2:
        raise _refuse(
            f"Spatial tendon {label!r} must begin and end on sites with at least two sites."
        )
    return point_bodies, point_locals, wraps


type _FixedTendonEntry = tuple[
    str, list[int], list[float], float, float, float, float, float, float
]
type _WrapSpec = tuple[
    int, int, TendonWrapKind, np.ndarray, float, np.ndarray, np.ndarray
]
type _SpatialTendonEntry = tuple[
    str,
    list[int],
    list[np.ndarray],
    list[_WrapSpec],
    float,
    float,
    float,
    float,
    float,
]


def _build_fixed_tendon_plan(
    entries: Sequence[_FixedTendonEntry], /
) -> FixedTendonPlan | None:
    if not entries:
        return None
    ordered = sorted(entries, key=lambda item: item[0])
    offsets = [0]
    joint_ids: list[int] = []
    coefficients: list[float] = []
    for entry in ordered:
        joint_ids.extend(entry[1])
        coefficients.extend(entry[2])
        offsets.append(len(joint_ids))
    return FixedTendonPlan(
        offsets,
        np.asarray(joint_ids, dtype=np.int64),
        np.asarray(coefficients, dtype=np.float64),
        tendon_names=tuple(entry[0] for entry in ordered),
        offset=np.asarray([entry[3] for entry in ordered], dtype=np.float64),
        rest_length=np.asarray([entry[4] for entry in ordered], dtype=np.float64),
        lower_limit=np.asarray([entry[5] for entry in ordered], dtype=np.float64),
        upper_limit=np.asarray([entry[6] for entry in ordered], dtype=np.float64),
        stiffness=np.asarray([entry[7] for entry in ordered], dtype=np.float64),
        damping=np.asarray([entry[8] for entry in ordered], dtype=np.float64),
    )


def _build_spatial_tendon_plan(
    entries: Sequence[_SpatialTendonEntry], /
) -> tuple[SpatialTendonPlan | None, np.ndarray | None]:
    if not entries:
        return None, None
    ordered = sorted(entries, key=lambda item: item[0])
    offsets = [0]
    bodies: list[int] = []
    locals_list: list[np.ndarray] = []
    w_segs: list[int] = []
    w_bodies: list[int] = []
    w_kinds: list[TendonWrapKind] = []
    w_centers: list[np.ndarray] = []
    w_radii: list[float] = []
    w_axes: list[np.ndarray] = []
    w_sides: list[np.ndarray] = []
    seg_cursor = 0
    for entry in ordered:
        bodies.extend(entry[1])
        locals_list.extend(entry[2])
        for local_seg, wb, wk, wc, wr, wa, ws in entry[3]:
            w_segs.append(seg_cursor + local_seg)
            w_bodies.append(wb)
            w_kinds.append(wk)
            w_centers.append(wc)
            w_radii.append(wr)
            w_axes.append(wa)
            w_sides.append(ws)
        seg_cursor += len(entry[1]) - 1
        offsets.append(len(bodies))
    route_plan = FixedBodyRoutePlan(tuple(entry[0] for entry in ordered), offsets, bodies)
    wrap_plan: TendonWrapPlan | None = None
    if w_segs:
        sides_arr = np.asarray(w_sides, dtype=np.float64).reshape((-1, 3))
        has_any_side = bool(np.any(np.linalg.norm(sides_arr, axis=-1) > 0.0))
        wrap_plan = TendonWrapPlan(
            w_segs,
            w_bodies,
            w_kinds,
            np.asarray(w_centers, dtype=np.float64).reshape((-1, 3)),
            np.asarray(w_radii, dtype=np.float64),
            local_axes=np.asarray(w_axes, dtype=np.float64).reshape((-1, 3)),
            side_directions=sides_arr if has_any_side else None,
        )
    spatial_plan = SpatialTendonPlan(
        route_plan,
        wraps=wrap_plan,
        rest_length=np.asarray([entry[4] for entry in ordered], dtype=np.float64),
        lower_limit=np.asarray([entry[5] for entry in ordered], dtype=np.float64),
        upper_limit=np.asarray([entry[6] for entry in ordered], dtype=np.float64),
        stiffness=np.asarray([entry[7] for entry in ordered], dtype=np.float64),
        damping=np.asarray([entry[8] for entry in ordered], dtype=np.float64),
    )
    return spatial_plan, np.asarray(locals_list, dtype=np.float64).reshape((-1, 3))


def _lower_tendons(
    mujoco: ModuleType,
    model: Any,
    frames: _BodyFrames,
    tree: _TreeJoints,
    options: _SourceOptions,
    /,
) -> _TendonLowering:
    count = int(getattr(model, "ntendon", 0))
    if not count:
        return _TendonLowering(None, None, None, ())
    tendon_names, synthesized = _object_names(
        mujoco, model, mujoco.mjtObj.mjOBJ_TENDON, count, "tendon"
    )
    losses: list[AdapterLoss] = [
        _loss(
            f"/tendons/{idx}/name",
            "synthesized",
            f"unnamed compiled tendon {idx} received a positional native name",
            changes_interpretation=False,
            affected=(_NAME_CAPABILITY_ID,),
        )
        for idx in synthesized
    ]
    joint_wrap = int(mujoco.mjtWrap.mjWRAP_JOINT)
    tendon_adr = np.asarray(model.tendon_adr, dtype=np.int64)
    tendon_num = np.asarray(model.tendon_num, dtype=np.int64)
    wrap_type = np.asarray(model.wrap_type, dtype=np.int64)
    wrap_objid = np.asarray(model.wrap_objid, dtype=np.int64)
    wrap_prm = np.asarray(model.wrap_prm, dtype=np.float64)

    fixed_entries: list[_FixedTendonEntry] = []
    spatial_entries: list[_SpatialTendonEntry] = []
    for index in range(count):
        label = tendon_names[index]
        adr = int(tendon_adr[index])
        num = int(tendon_num[index])
        if num < 1:
            raise _refuse(f"Tendon {label!r} has no wrap entries.")
        rest, lower, upper, stiffness, damping = _tendon_scalar_params(
            model, index, label, options, losses
        )
        if int(wrap_type[adr]) == joint_wrap:
            j_ids: list[int] = []
            j_coefs: list[float] = []
            offset = 0.0
            for w_idx in range(adr, adr + num):
                if int(wrap_type[w_idx]) != joint_wrap:
                    raise _refuse(
                        f"Fixed tendon {label!r} cannot mix joint and spatial wraps."
                    )
                src_joint = int(wrap_objid[w_idx])
                j_map = tree.by_source.get(src_joint)
                if j_map is None or j_map.kind not in ("hinge", "prismatic"):
                    raise _refuse(
                        f"Fixed tendon {label!r} references unmapped or non-scalar joint {src_joint}."
                    )
                coef = float(wrap_prm[w_idx])
                j_ids.append(j_map.native_joint_id)
                j_coefs.append(coef)
                offset += coef * j_map.qpos0
            fixed_entries.append(
                (label, j_ids, j_coefs, offset, rest, lower, upper, stiffness, damping)
            )
        else:
            p_bodies, p_locals, p_wraps = _lower_spatial_tendon_route(
                mujoco, model, label, range(adr, adr + num), frames, 0
            )
            spatial_entries.append(
                (
                    label,
                    p_bodies,
                    p_locals,
                    p_wraps,
                    rest,
                    lower,
                    upper,
                    stiffness,
                    damping,
                )
            )

    fixed_plan = _build_fixed_tendon_plan(fixed_entries)
    spatial_plan, spatial_positions = _build_spatial_tendon_plan(spatial_entries)
    return _TendonLowering(fixed_plan, spatial_plan, spatial_positions, tuple(losses))


@dataclass(frozen=True, slots=True)
class _ContactLowering:
    """Declared treatment of compiled contact and every geom's native role."""

    mode: MujocoContactMode
    plan: RobotCollisionGeometryPlan | None
    geoms: tuple[MujocoGeomMap, ...]
    losses: tuple[AdapterLoss, ...]
    waivers: tuple[AdapterWaiver, ...]


def _contact_lowering(
    mujoco: ModuleType,
    model: Any,
    names: _SourceNames,
    frames: _BodyFrames,
    options: _SourceOptions,
    contact: MujocoContactPolicy | None,
    maximum_geom_pair_checks: int,
    /,
) -> _ContactLowering:
    admission = _GeomPairAdmission.from_model(
        mujoco, model, options.filterparent, options.contact_enabled
    )
    colliding = admission.colliding_geoms(maximum_geom_pair_checks)
    geom_types = tuple(
        _enum_name(mujoco.mjtGeom, int(value), "mjGEOM_")
        for value in np.asarray(model.geom_type, dtype=np.int64)
    )
    roles: dict[int, tuple[MujocoGeomRole, str]] = {
        geom: ("non-colliding", "") for geom in range(int(model.ngeom))
    }
    mode: MujocoContactMode = "no-compiled-contact"
    plan: RobotCollisionGeometryPlan | None = None
    losses: tuple[AdapterLoss, ...] = ()
    waivers: tuple[AdapterWaiver, ...] = ()
    if colliding and contact is None:
        raise _refuse(
            "The compiled model executes MuJoCo contact; pass an explicit "
            "MujocoNativeContactTransformation or MujocoContactExclusion."
        )
    if colliding and isinstance(contact, MujocoContactExclusion):
        mode = "excluded"
        for geom in colliding:
            roles[geom] = ("excluded-contact", "")
        loss = _loss(
            "/contact",
            "dropped",
            "every compiled MuJoCo contact pair was removed from the native model",
            changes_interpretation=True,
            affected=(_CONTACT_LAW_CAPABILITY_ID,),
        )
        losses, waivers = (loss,), (AdapterWaiver(loss, contact.rationale),)
    elif colliding and isinstance(contact, MujocoNativeContactTransformation):
        mode = "native-inelastic-coulomb-hard-contact"
        plan, geom_losses = _native_collision_plan(
            model, contact, admission, colliding, names, geom_types, frames, roles
        )
        loss = _loss(
            "/contact",
            "transformed",
            "the MuJoCo soft-contact law (solref/solimp, margin/gap, friction "
            "mixing, priority) was replaced by the native position-level inelastic "
            "hard-contact law with declared Coulomb/torsional/rolling materials; "
            "compiled geometry and pair filtering were retained",
            changes_interpretation=True,
            affected=(_CONTACT_LAW_CAPABILITY_ID,),
        )
        all_contact_losses = (loss, *geom_losses)
        losses = all_contact_losses
        waivers = tuple(
            AdapterWaiver(item, contact.rationale)
            for item in all_contact_losses
            if item.changes_interpretation
        )
    geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
    geoms = tuple(
        MujocoGeomMap(
            names.geoms[geom],
            geom,
            geom_types[geom],
            names.bodies[int(geom_body[geom])] if int(geom_body[geom]) else "world",
            roles[geom][0],
            roles[geom][1],
        )
        for geom in range(int(model.ngeom))
    )
    return _ContactLowering(mode, plan, geoms, losses, waivers)


@dataclass(frozen=True, slots=True)
class _LoweredPrimitive:
    name: str
    kind: ArticulatedPrimitiveKind
    body_id: int
    first: np.ndarray
    second: np.ndarray
    radius: float
    material_id: int
    orientation: np.ndarray
    convex_core: ConvexCoreParameters | None = None
    subgrid_sdf: PreparedQuantizedSubgridSDF | None = None


type _PlaneRow = tuple[str, np.ndarray, float, int]
type _HeightFieldRow = tuple[str, HeightFieldGeometrySpec, np.ndarray, np.ndarray, int]


@dataclass(frozen=True, slots=True)
class _LoweredGeoms:
    primitives: list[_LoweredPrimitive]
    planes: list[_PlaneRow]
    height_fields: list[_HeightFieldRow]
    owner: dict[int, int]
    losses: list[AdapterLoss]


def _cook_mujoco_convex_hull(
    vertices: np.ndarray, faces: np.ndarray, name: str, /
) -> tuple[ConvexCoreParameters, float, bool]:
    if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
        raise _refuse(
            f"Mesh geom {name!r} requires at least 4 finite 3D vertices for convex cooking."
        )
    if not np.all(np.isfinite(vertices)):
        raise _refuse(f"Mesh geom {name!r} vertices must be finite.")
    try:
        hull = ConvexHull(vertices)
    except (QhullError, ValueError) as error:
        raise _refuse(
            f"Mesh geom {name!r} failed 3D convex-hull cooking: {error}"
        ) from error
    hull_indices = np.asarray(hull.vertices, dtype=np.int64)
    index_map = {int(old): new for new, old in enumerate(hull_indices.tolist())}
    hull_verts = vertices[hull_indices]
    simplices = np.asarray(hull.simplices, dtype=np.int64)
    hull_faces = np.empty((simplices.shape[0], 3), dtype=np.int32)
    centroid = np.mean(hull_verts, axis=0)
    for row in range(simplices.shape[0]):
        i0 = index_map[int(simplices[row, 0])]
        i1 = index_map[int(simplices[row, 1])]
        i2 = index_map[int(simplices[row, 2])]
        v0, v1, v2 = hull_verts[i0], hull_verts[i1], hull_verts[i2]
        normal = np.cross(v1 - v0, v2 - v0)
        if float(np.dot(normal, v0 - centroid)) < 0.0:
            i1, i2 = i2, i1
        hull_faces[row] = (i0, i1, i2)
    core = ConvexCoreParameters.polytope(hull_verts, hull_faces, cook_gauss_map=True)
    bound_radius = float(np.max(np.linalg.norm(hull_verts, axis=-1)))
    if not math.isfinite(bound_radius) or bound_radius <= 0.0:
        raise _refuse(f"Mesh geom {name!r} convex hull has zero spatial extent.")
    span = float(np.linalg.norm(np.max(hull_verts, axis=0) - np.min(hull_verts, axis=0)))
    tol = 1.0e-5 * max(1.0, span)
    equations = np.asarray(hull.equations, dtype=np.float64)
    signed = vertices @ equations[:, :3].T + equations[:, 3][None, :]
    vertex_on_boundary = bool(np.all(np.max(signed, axis=1) >= -tol))
    volume_matches = True
    if faces.shape[0] >= 4:
        tris = vertices[faces]
        signed_vol = float(np.sum(tris[:, 0] * np.cross(tris[:, 1], tris[:, 2])) / 6.0)
        hull_vol = float(hull.volume)
        if hull_vol > 0.0 and abs(signed_vol) < (1.0 - 1.0e-4) * hull_vol:
            volume_matches = False
    return core, bound_radius, vertex_on_boundary and volume_matches


def _lower_mesh_geom(
    model: Any,
    geom: int,
    name: str,
    policy: MujocoNativeContactTransformation,
    /,
) -> tuple[
    ArticulatedPrimitiveKind,
    ConvexCoreParameters | None,
    PreparedQuantizedSubgridSDF | None,
    float,
    AdapterLoss | None,
]:
    mesh_id = int(model.geom_dataid[geom])
    if mesh_id < 0:
        raise _refuse(f"Mesh geom {name!r} has an invalid mesh data ID {mesh_id}.")
    v_adr = int(model.mesh_vertadr[mesh_id])
    v_num = int(model.mesh_vertnum[mesh_id])
    f_adr = int(model.mesh_faceadr[mesh_id])
    f_num = int(model.mesh_facenum[mesh_id])
    verts = np.asarray(model.mesh_vert[v_adr : v_adr + v_num], dtype=np.float64).reshape(
        (-1, 3)
    )
    faces = np.asarray(model.mesh_face[f_adr : f_adr + f_num], dtype=np.int32).reshape(
        (-1, 3)
    )
    sdf_plan = (
        QuantizedSubgridSDFPlan()
        if policy.subgrid_sdf_plan is None
        else policy.subgrid_sdf_plan
    )
    match policy.mesh_collision:
        case "subgrid-sdf":
            if faces.shape[0] < 4:
                raise _refuse(
                    f"Mesh geom {name!r} requires triangle faces for subgrid-sdf lowering."
                )
            bvh = TriangleBVH(TriangleMesh(verts, faces))
            sdf = build_quantized_subgrid_sdf(bvh, sdf_plan)
            radius = float(np.max(np.linalg.norm(verts, axis=-1)))
            if not math.isfinite(radius) or radius <= 0.0:
                raise _refuse(f"Mesh geom {name!r} has zero spatial extent.")
            return ArticulatedPrimitiveKind.SUBGRID_SDF, None, sdf, radius, None
        case "convex-hull":
            core, radius, is_convex = _cook_mujoco_convex_hull(verts, faces, name)
            loss = (
                None
                if is_convex
                else _loss(
                    f"/geoms/{geom}/mesh",
                    "transformed",
                    f"non-convex MuJoCo mesh geom {name!r} was approximated by its convex hull",
                    changes_interpretation=True,
                    affected=(_CONTACT_LAW_CAPABILITY_ID,),
                )
            )
            return ArticulatedPrimitiveKind.CONVEX_POLYTOPE, core, None, radius, loss
        case "auto":
            core, radius, is_convex = _cook_mujoco_convex_hull(verts, faces, name)
            if is_convex:
                return ArticulatedPrimitiveKind.CONVEX_POLYTOPE, core, None, radius, None
            if faces.shape[0] >= 4:
                bvh = TriangleBVH(TriangleMesh(verts, faces))
                sdf = build_quantized_subgrid_sdf(bvh, sdf_plan)
                return ArticulatedPrimitiveKind.SUBGRID_SDF, None, sdf, radius, None
            loss = _loss(
                f"/geoms/{geom}/mesh",
                "transformed",
                f"non-convex MuJoCo mesh geom {name!r} without triangle faces was "
                "approximated by its convex hull",
                changes_interpretation=True,
                affected=(_CONTACT_LAW_CAPABILITY_ID,),
            )
            return ArticulatedPrimitiveKind.CONVEX_POLYTOPE, core, None, radius, loss
        case unknown:
            assert_never(unknown)


def _lower_hfield_geom(
    model: Any, geom: int, name: str, /
) -> tuple[HeightFieldGeometrySpec, float, float]:
    hf_id = int(model.geom_dataid[geom])
    if hf_id < 0:
        raise _refuse(f"Heightfield geom {name!r} has an invalid hfield data ID {hf_id}.")
    nrow = int(model.hfield_nrow[hf_id])
    ncol = int(model.hfield_ncol[hf_id])
    adr = int(model.hfield_adr[hf_id])
    if nrow < 2 or ncol < 2:
        raise _refuse(f"Heightfield geom {name!r} must have at least 2x2 samples.")
    hf_size = np.asarray(model.hfield_size[hf_id], dtype=np.float64)
    if hf_size.shape != (4,) or not np.all(np.isfinite(hf_size)):
        raise _refuse(
            f"Heightfield geom {name!r} requires four finite hfield_size values."
        )
    rx, ry, elev_z, base_z = (float(val) for val in hf_size)
    if rx <= 0.0 or ry <= 0.0 or elev_z <= 0.0 or base_z < 0.0:
        raise _refuse(
            f"Heightfield geom {name!r} requires positive x/y/elevation extents and "
            "nonnegative base thickness."
        )
    raw = np.asarray(
        model.hfield_data[adr : adr + nrow * ncol], dtype=np.float64
    ).reshape((nrow, ncol))
    # MuJoCo stores hfield_data as (nrow [Y], ncol [X]) over [-rx, +rx] x [-ry, +ry];
    # HeightFieldGeometrySpec indexes (row [X], column [Y]) from local (0, 0, 0).
    row_scale = (2.0 * rx) / float(ncol - 1)
    col_scale = (2.0 * ry) / float(nrow - 1)
    spec = HeightFieldGeometrySpec(
        raw.T,
        row_scale=row_scale,
        column_scale=col_scale,
        height_scale=elev_z,
        thickness=base_z,
    )
    return spec, rx, ry


def _lower_body_primitive(
    model: Any,
    geom: int,
    kind: str,
    name: str,
    body: int,
    material: int,
    position: np.ndarray,
    quaternion: np.ndarray,
    size: np.ndarray,
    frames: _BodyFrames,
    policy: MujocoNativeContactTransformation,
    losses: list[AdapterLoss],
    /,
) -> _LoweredPrimitive:
    center = frames.to_com_point(body, position)
    local_orient = frames.to_com_orientation(body, quaternion)
    native_body = frames.native_id[body]
    if kind == "sphere":
        return _LoweredPrimitive(
            name,
            ArticulatedPrimitiveKind.SPHERE,
            native_body,
            center,
            center,
            float(size[0]),
            material,
            local_orient,
        )
    if kind == "capsule":
        half = _rotation(quaternion)[:, 2] * float(size[1])
        first = frames.to_com_point(body, position - half)
        second = frames.to_com_point(body, position + half)
        return _LoweredPrimitive(
            name,
            ArticulatedPrimitiveKind.CAPSULE,
            native_body,
            first,
            second,
            float(size[0]),
            material,
            local_orient,
        )
    if kind == "box":
        half_ext = np.asarray(size[:3], dtype=np.float64)
        if np.any(half_ext <= 0.0) or not np.all(np.isfinite(half_ext)):
            raise _refuse(f"Box geom {name!r} half-extents must be positive and finite.")
        return _LoweredPrimitive(
            name,
            ArticulatedPrimitiveKind.BOX,
            native_body,
            center,
            center,
            float(np.linalg.norm(half_ext)),
            material,
            local_orient,
            convex_core=ConvexCoreParameters.box(half_ext),
        )
    if kind == "cylinder":
        cyl_r, cyl_hh = float(size[0]), float(size[1])
        if (
            cyl_r <= 0.0
            or cyl_hh <= 0.0
            or not (math.isfinite(cyl_r) and math.isfinite(cyl_hh))
        ):
            raise _refuse(
                f"Cylinder geom {name!r} radius and half-height must be positive."
            )
        return _LoweredPrimitive(
            name,
            ArticulatedPrimitiveKind.CYLINDER,
            native_body,
            center,
            center,
            float(math.hypot(cyl_r, cyl_hh)),
            material,
            local_orient,
            convex_core=ConvexCoreParameters.cylinder(cyl_r, cyl_hh),
        )
    if kind == "ellipsoid":
        radii = np.asarray(size[:3], dtype=np.float64)
        if np.any(radii <= 0.0) or not np.all(np.isfinite(radii)):
            raise _refuse(
                f"Ellipsoid geom {name!r} semi-axes must be positive and finite."
            )
        return _LoweredPrimitive(
            name,
            ArticulatedPrimitiveKind.ELLIPSOID,
            native_body,
            center,
            center,
            float(np.max(radii)),
            material,
            local_orient,
            convex_core=ConvexCoreParameters.ellipsoid(radii),
        )
    if kind == "mesh":
        p_kind, core, sdf, bound_r, loss = _lower_mesh_geom(model, geom, name, policy)
        if loss is not None:
            losses.append(loss)
        return _LoweredPrimitive(
            name,
            p_kind,
            native_body,
            center,
            center,
            bound_r,
            material,
            local_orient,
            convex_core=core,
            subgrid_sdf=sdf,
        )
    raise _refuse(f"Colliding {kind} geom {name!r} has no native primitive.")


def _lower_geoms(
    model: Any,
    policy: MujocoNativeContactTransformation,
    colliding: Sequence[int],
    names: _SourceNames,
    geom_types: Sequence[str],
    frames: _BodyFrames,
    roles: dict[int, tuple[MujocoGeomRole, str]],
    /,
) -> _LoweredGeoms:
    """Lower colliding geoms into COM-frame primitives, planes, and heightfields."""

    primitives: list[_LoweredPrimitive] = []
    planes: list[_PlaneRow] = []
    height_fields: list[_HeightFieldRow] = []
    owner: dict[int, int] = {}
    losses: list[AdapterLoss] = []
    weld = np.asarray(model.body_weldid, dtype=np.int64)
    geom_body = np.asarray(model.geom_bodyid, dtype=np.int64)
    for geom in colliding:
        kind = geom_types[geom]
        name = names.geoms[geom]
        body = int(geom_body[geom])
        material = policy.material_for(name)
        position = np.asarray(model.geom_pos[geom], dtype=np.float64)
        quaternion = np.asarray(model.geom_quat[geom], dtype=np.float64)
        size = np.asarray(model.geom_size[geom], dtype=np.float64)
        if kind == "plane":
            if int(weld[body]) != 0:
                raise _refuse(f"Plane {name!r} is not world-static.")
            rotation = _rotation(frames.orientation[body])
            world_position = frames.position[body] + rotation @ position
            normal = rotation @ _rotation(quaternion)[:, 2]
            normal = normal / np.linalg.norm(normal)
            planes.append((name, normal, float(normal @ world_position), material))
            roles[geom] = ("plane", name)
            owner[geom] = _WORLD_PLANE_OWNER
            continue
        if kind == "hfield":
            if int(weld[body]) != 0:
                raise _refuse(f"Heightfield {name!r} is not world-static.")
            spec, rx, ry = _lower_hfield_geom(model, geom, name)
            world_quat = _unit_quaternion(
                _quaternion_multiply(frames.orientation[body], quaternion)
            )
            geom_world_pos = (
                frames.position[body] + _rotation(frames.orientation[body]) @ position
            )
            world_origin = geom_world_pos + _rotation(world_quat) @ np.asarray(
                [-rx, -ry, 0.0], dtype=np.float64
            )
            height_fields.append((name, spec, world_origin, world_quat, material))
            roles[geom] = ("heightfield", name)
            owner[geom] = _WORLD_PLANE_OWNER
            continue
        if body == 0:
            raise _refuse(
                f"World {kind} {name!r} has no native body; attach static "
                "primitives to the fixed base."
            )
        prim = _lower_body_primitive(
            model,
            geom,
            kind,
            name,
            body,
            material,
            position,
            quaternion,
            size,
            frames,
            policy,
            losses,
        )
        primitives.append(prim)
        roles[geom] = ("primitive", name)
        owner[geom] = frames.native_id[body]
    return _LoweredGeoms(primitives, planes, height_fields, owner, losses)


def _materials_with_condim_friction(
    model: Any,
    policy: MujocoNativeContactTransformation,
    colliding: Sequence[int],
    names: _SourceNames,
    /,
) -> RobotContactMaterialTable:
    """Forward MuJoCo condim 4/6 torsional & rolling friction into the material table."""

    if (
        not policy.extract_condim_friction
        or policy.materials.has_torsional_friction
        or policy.materials.has_rolling_friction
    ):
        return policy.materials
    raw_condim = getattr(model, "geom_condim", None)
    raw_friction = getattr(model, "geom_friction", None)
    if raw_condim is None or raw_friction is None:
        return policy.materials
    condim_arr = np.asarray(raw_condim, dtype=np.int64)
    friction_arr = np.asarray(raw_friction, dtype=np.float64)
    mat_tors: dict[int, float] = {}
    mat_roll: dict[int, float] = {}
    for geom in colliding:
        dim = int(condim_arr[geom])
        if dim not in (1, 3, 4, 6):
            raise _refuse(
                f"Geom {names.geoms[geom]!r} has unsupported condim={dim} "
                "(expected 1, 3, 4, or 6)."
            )
        if dim < 4:
            continue
        mat = policy.material_for(names.geoms[geom])
        fric = friction_arr[geom]
        if (
            fric.shape[0] < 3
            or not np.all(np.isfinite(fric[:3]))
            or np.any(fric[:3] < 0.0)
        ):
            raise _refuse(
                f"Geom {names.geoms[geom]!r} has invalid geom_friction parameters."
            )
        mat_tors[mat] = max(mat_tors.get(mat, 0.0), float(fric[1]))
        if dim == 6:
            mat_roll[mat] = max(mat_roll.get(mat, 0.0), float(fric[2]))
    if not any(v > 0.0 for v in mat_tors.values()) and not any(
        v > 0.0 for v in mat_roll.values()
    ):
        return policy.materials
    pairs = np.asarray(policy.materials.material_pairs, dtype=np.int64)
    tors_vec = np.asarray(
        [max(mat_tors.get(int(a), 0.0), mat_tors.get(int(b), 0.0)) for a, b in pairs],
        dtype=np.float64,
    )
    roll_vec = np.asarray(
        [max(mat_roll.get(int(a), 0.0), mat_roll.get(int(b), 0.0)) for a, b in pairs],
        dtype=np.float64,
    )
    return RobotContactMaterialTable(
        pairs,
        np.asarray(policy.materials.static_friction, dtype=np.float64),
        np.asarray(policy.materials.dynamic_friction, dtype=np.float64),
        torsional_friction=tors_vec,
        rolling_friction=roll_vec,
    )


def _check_plane_body_filtering(
    admission: _GeomPairAdmission,
    plane_geoms: Sequence[int],
    by_body: Mapping[int, Sequence[int]],
    fixed_root_id: int | None,
    /,
) -> None:
    """Verify world-plane collision admission matches native static-plane rules."""

    for body in sorted(by_body):
        admitted = False
        refused = False
        for plane in plane_geoms:
            for geom in by_body[body]:
                if admission.admitted(plane, geom):
                    admitted = True
                else:
                    refused = True
                if admitted and refused:
                    raise _refuse(
                        f"MuJoCo geom-level pair filtering between body {body} and "
                        "world planes is not representable by native body-pair exclusions."
                    )
        if body == fixed_root_id:
            if admitted:
                raise _refuse(
                    f"MuJoCo admits collision between fixed root body {body} and "
                    "world planes, which native static-plane contact cannot represent."
                )
        elif not admitted:
            raise _refuse(
                f"MuJoCo excludes mobile body {body} from world planes, which "
                "native static-plane contact cannot represent via body-pair exclusions."
            )


def _excluded_body_pairs(
    admission: _GeomPairAdmission,
    owner: Mapping[int, int],
    /,
    *,
    fixed_root_id: int | None = None,
) -> list[tuple[int, int]]:
    """Native body pairs MuJoCo never admits; mixed admission is refused.

    World-static planes use the dedicated ``_WORLD_PLANE_OWNER`` sentinel
    rather than the root body, so floating-base roots remain distinct from
    static planes. Native candidates are every geometry pair between distinct
    native bodies (except excluded body pairs) plus every mobile primitive
    against every static plane, so MuJoCo's admission must be all-or-none per
    native body pair and consistent with static-plane rules.
    """

    by_body: dict[int, list[int]] = {}
    for geom, body in owner.items():
        by_body.setdefault(body, []).append(geom)
    plane_geoms = by_body.pop(_WORLD_PLANE_OWNER, [])
    if plane_geoms:
        _check_plane_body_filtering(admission, plane_geoms, by_body, fixed_root_id)
    excluded: list[tuple[int, int]] = []
    bodies = sorted(by_body)
    for index, left in enumerate(bodies):
        for right in bodies[index + 1 :]:
            admitted = False
            refused = False
            for first in by_body[left]:
                for second in by_body[right]:
                    if admission.admitted(first, second):
                        admitted = True
                    else:
                        refused = True
                    if admitted and refused:
                        raise _refuse(
                            "MuJoCo geom-level pair filtering between bodies "
                            f"{left} and {right} is not representable by native "
                            "body-pair exclusions."
                        )
            if not admitted:
                excluded.append((left, right))
    return excluded


def _native_collision_plan(
    model: Any,
    policy: MujocoNativeContactTransformation,
    admission: _GeomPairAdmission,
    colliding: Sequence[int],
    names: _SourceNames,
    geom_types: Sequence[str],
    frames: _BodyFrames,
    roles: dict[int, tuple[MujocoGeomRole, str]],
    /,
) -> tuple[RobotCollisionGeometryPlan, tuple[AdapterLoss, ...]]:
    """Lower colliding geoms with exact body-pair filtering and condim friction."""

    lowered = _lower_geoms(model, policy, colliding, names, geom_types, frames, roles)
    fixed_root_id = (
        frames.native_id[frames.root] if frames.root_motion == "fixed" else None
    )
    excluded = _excluded_body_pairs(admission, lowered.owner, fixed_root_id=fixed_root_id)
    primitives = sorted(lowered.primitives, key=lambda item: item.name)
    planes = sorted(lowered.planes, key=lambda item: item[0])
    height_fields = sorted(lowered.height_fields, key=lambda item: item[0])
    materials = _materials_with_condim_friction(model, policy, colliding, names)
    needs_orientations = any(
        item.kind
        not in (ArticulatedPrimitiveKind.SPHERE, ArticulatedPrimitiveKind.CAPSULE)
        for item in primitives
    )
    local_orientations = (
        np.asarray([item.orientation for item in primitives], dtype=np.float64).reshape(
            (-1, 4)
        )
        if needs_orientations
        else None
    )
    cores_seq = tuple(item.convex_core for item in primitives)
    convex_cores = cores_seq if any(c is not None for c in cores_seq) else None
    sdfs: list[PreparedQuantizedSubgridSDF] = []
    sdf_indices: list[int] = []
    for item in primitives:
        if item.subgrid_sdf is not None:
            sdf_indices.append(len(sdfs))
            sdfs.append(item.subgrid_sdf)
        else:
            sdf_indices.append(-1)
    plan = RobotCollisionGeometryPlan(
        RobotNameIDMap(tuple(item.name for item in primitives)),
        tuple(item.kind for item in primitives),
        np.asarray([item.body_id for item in primitives], dtype=np.int64),
        np.asarray([item.first for item in primitives], dtype=np.float64).reshape(
            (-1, 3)
        ),
        np.asarray([item.second for item in primitives], dtype=np.float64).reshape(
            (-1, 3)
        ),
        np.asarray([item.radius for item in primitives], dtype=np.float64),
        np.asarray([item.material_id for item in primitives], dtype=np.int64),
        materials=materials,
        plane_names=RobotNameIDMap(tuple(item[0] for item in planes)),
        plane_normals=np.asarray([item[1] for item in planes], dtype=np.float64).reshape(
            (-1, 3)
        ),
        plane_offsets=np.asarray([item[2] for item in planes], dtype=np.float64),
        plane_material_ids=np.asarray([item[3] for item in planes], dtype=np.int64),
        excluded_body_pairs=np.asarray(excluded, dtype=np.int64).reshape((-1, 2)),
        local_orientations=local_orientations,
        convex_cores=convex_cores,
        subgrid_sdfs=tuple(sdfs),
        primitive_sdf_indices=(
            None if not sdfs else np.asarray(sdf_indices, dtype=np.int64)
        ),
        height_fields=tuple(item[1] for item in height_fields),
        height_field_positions=np.asarray(
            [item[2] for item in height_fields], dtype=np.float64
        ).reshape((-1, 3)),
        height_field_orientations=np.asarray(
            [item[3] for item in height_fields], dtype=np.float64
        ).reshape((-1, 4)),
        height_field_material_ids=np.asarray(
            [item[4] for item in height_fields], dtype=np.int64
        ),
    )
    return plan, tuple(lowered.losses)


def _refuse_sensor_processing(model: Any, index: int, label: str, /) -> None:
    for field in (
        "sensor_noise",
        "sensor_cutoff",
        "sensor_delay",
        "sensor_interval",
        "sensor_history",
    ):
        if hasattr(model, field) and _nonzero(
            np.asarray(getattr(model, field), dtype=np.float64)[index]
        ):
            raise _refuse(
                f"Sensor {label!r} has noise, filtering, delay, interval or "
                "history, which are not native observations."
            )
    if hasattr(model, "sensor_plugin") and int(model.sensor_plugin[index]) >= 0:
        raise _refuse(f"Sensor {label!r} is a plugin sensor.")


def _frame_sensor_target(
    mujoco: ModuleType, model: Any, index: int, label: str, names: _SourceNames, /
) -> str:
    objects = mujoco.mjtObj
    if (
        int(model.sensor_reftype[index]) != int(objects.mjOBJ_UNKNOWN)
        and int(model.sensor_refid[index]) >= 0
    ):
        raise _refuse(f"Sensor {label!r} uses a non-world reference frame.")
    object_type = int(model.sensor_objtype[index])
    object_id = int(model.sensor_objid[index])
    if object_type == int(objects.mjOBJ_SITE):
        return _frame_name("site", names.sites[object_id])
    if object_type == int(objects.mjOBJ_XBODY) and object_id > 0:
        return _frame_name("body", names.bodies[object_id])
    if object_type == int(objects.mjOBJ_BODY) and object_id > 0:
        return f"com:{names.bodies[object_id]}"
    raise _refuse(f"Sensor {label!r} observes an unmapped frame object.")


def _sensor_maps(
    mujoco: ModuleType, model: Any, names: _SourceNames, tree: _TreeJoints, /
) -> tuple[MujocoSensorMap, ...]:
    sensor = mujoco.mjtSensor
    frame_quantities: dict[int, tuple[str, str, MujocoSensorStage]] = {
        int(sensor.mjSENS_FRAMEPOS): ("frame-position", "m", "position"),
        int(sensor.mjSENS_FRAMEQUAT): ("frame-quaternion", "1", "position"),
        int(sensor.mjSENS_FRAMELINVEL): ("frame-linear-velocity", "m/s", "velocity"),
        int(sensor.mjSENS_FRAMEANGVEL): ("frame-angular-velocity", "rad/s", "velocity"),
    }
    joint_quantities: dict[int, tuple[str, str, MujocoSensorStage]] = {
        int(sensor.mjSENS_JOINTPOS): ("joint-position", "", "position"),
        int(sensor.mjSENS_JOINTVEL): ("joint-velocity", "/s", "velocity"),
    }
    maps: list[MujocoSensorMap] = []
    for index in range(int(model.nsensor)):
        label = names.sensors[index]
        _refuse_sensor_processing(model, index, label)
        kind = int(model.sensor_type[index])
        address = int(model.sensor_adr[index])
        dimension = int(model.sensor_dim[index])
        stage: MujocoSensorStage
        if kind in joint_quantities:
            object_id = int(model.sensor_objid[index])
            if object_id not in tree.by_source:
                raise _refuse(f"Sensor {label!r} observes an unmapped joint.")
            joint = tree.by_source[object_id]
            quantity, rate, stage = joint_quantities[kind]
            units = ("m" if joint.kind == "prismatic" else "rad") + rate
            target = f"joint:{joint.name}"
        elif kind == int(sensor.mjSENS_CLOCK):
            quantity, target, units, dimension = "clock", "time", "s", 1
            stage = "clock"
        elif kind in frame_quantities:
            quantity, units, stage = frame_quantities[kind]
            target = _frame_sensor_target(mujoco, model, index, label, names)
        else:
            raise _refuse(
                f"Sensor {label!r} of type "
                f"{_enum_name(sensor, kind, 'mjSENS_')!r} has no native observation."
            )
        maps.append(
            MujocoSensorMap(
                label, index, quantity, target, units, stage, address, dimension
            )
        )
    return tuple(maps)


def _adapter_report(
    source_id: str,
    target_id: str,
    version: str,
    root_motion: ArticulationRootMotion,
    contact_mode: MujocoContactMode,
    semantics: Sequence[str],
    source_laws: Sequence[str],
    losses: Sequence[AdapterLoss],
    waivers: Sequence[AdapterWaiver],
    /,
) -> AdapterReport:
    """Negotiate executed native semantics; replaced source laws are optional."""

    requirements = tuple(AdapterRequirement(semantic) for semantic in semantics) + tuple(
        AdapterRequirement(
            law,
            required=False,
            rationale="the source law is not preserved; the native model executes "
            "its own declared law",
        )
        for law in source_laws
    )
    capabilities = tuple(_CAPABILITIES[semantic] for semantic in semantics)
    negotiation = negotiate_adapter(
        requirements, capabilities, losses=losses, waivers=waivers
    )
    return AdapterReport(
        negotiation.status,
        _SOURCE_FORMAT,
        _TARGET_FORMAT,
        source_id=source_id,
        target_id=target_id,
        stage="host-import",
        source_profile=AdapterFormatProfile(
            _SOURCE_FORMAT,
            qualifiers={
                "execution": "host-only",
                "provider": f"mujoco:{version}",
                "units": "MuJoCo SI base units",
            },
        ),
        target_profile=AdapterFormatProfile(
            _TARGET_FORMAT,
            qualifiers={
                "base": "fixed" if root_motion == "fixed" else "floating",
                "body-frame": "center-of-mass",
                "coordinates": "lifted q = qpos - qpos0",
                "contact-law": contact_mode,
            },
        ),
        coordinate_mapping=(
            "compiled body_pos/body_quat at qpos0 -> zero-configuration body frames",
            "compiled body_ipos/body_iquat -> COM-centered native body pose and axes",
            "compiled principal body_inertia -> diagonal COM tensor in inertial axes",
            "compiled jnt_pos/jnt_axis -> world zero-configuration anchor and axis",
            "qpos - qpos0 -> native lifted coordinate; qvel -> native velocity",
            "gain*gear, |gear|*forcerange, ctrlrange -> native motor transmission",
            "affine position/velocity servo bias -> native implicit PD joint drives",
            "connect/weld equalities -> native closed-loop ball/fixed constraints",
            "linear joint equalities -> native affine mimic couplings",
            "body origins and sites -> frames in native COM body coordinates",
        ),
        preserved_fields=(
            "body, joint, actuator, geom, site and sensor names and source indices",
            "compiled masses, COM positions, inertial frames and principal inertias",
            "hinge, slide, ball, and free-root kinematics and qpos0 reference offsets",
            "stateless joint-motor gain, gear, control and force clamps",
            "implicit position/velocity PD joint drives",
            "executed viscous joint damping, joint armature, and dry friction loss",
            "closed-loop connect/weld equalities and linear joint mimic couplings",
            "site and body-origin frames",
        ),
        assumptions=(
            "compiled MuJoCo quantities are SI (m, kg, s, rad)",
            "the compiled model is the single authority; no XML is parsed",
            "timestep, integrator and gravity are retained as source evidence "
            "and are runtime choices of any native execution",
            "default-regularization MuJoCo equality constraints lower as hard "
            "native bilateral constraints; custom solref/solimp equalities lower "
            "to compliant mimic couplings or inertia-invariant BilateralSchurPolicy",
        ),
        losses=losses,
        requirements=requirements,
        capabilities=capabilities,
        waivers=waivers,
    )


def _executed_semantics(
    root_motion: ArticulationRootMotion,
    tree: _TreeJoints,
    equalities: _EqualityLowering,
    mimics: MimicJointCouplingPlan | None,
    actuation: _Actuation,
    laws: _JointLaws,
    tendons: _TendonLowering,
    contact: _ContactLowering,
    sensors: Sequence[MujocoSensorMap],
    /,
) -> tuple[list[str], list[str]]:
    """Required executed native semantics and replaced optional source laws."""

    match root_motion:
        case "fixed":
            root_semantic = "robot.fixed-world-root"
        case "free":
            root_semantic = "robot.floating-root"
        case unknown:
            assert_never(unknown)
    semantics = [
        "robot.connected-oriented-tree",
        "robot.inertial-rigid-links",
        "robot.fixed-hinge-prismatic-kinematics",
        "robot.reference-kinematics",
        "robot.si-dimensional-contract",
        "robot.stable-int64-name-maps",
        "robot.source-index-maps",
        root_semantic,
    ]
    optional_entries = (
        (any(joint.kind == "ball" for joint in tree.maps), "robot.ball-kinematics"),
        (bool(equalities.loop_edges), "robot.closed-loop-bilateral"),
        (mimics is not None, "robot.mimic-coupling"),
        (actuation.motors is not None, "robot.actuation-mapping"),
        (actuation.drives is not None, "robot.implicit-drives"),
        (laws.damping is not None, "robot.executed-joint-damping"),
        (laws.armature is not None, "robot.joint-armature"),
        (laws.joint_friction is not None, "robot.joint-friction"),
        (laws.stops is not None, "robot.unilateral-joint-stops"),
        (laws.multidof_limits is not None, "robot.multidof-joint-limits"),
        (laws.multidof_damping is not None, "robot.multidof-joint-damping"),
        (laws.multidof_friction is not None, "robot.multidof-joint-friction"),
        (tendons.fixed_tendons is not None, "robot.fixed-tendons"),
        (tendons.spatial_tendons is not None, "robot.spatial-tendons"),
        (contact.plan is not None, "robot.collision-geometry"),
        (bool(sensors), "robot.sensor-selection"),
    )
    semantics.extend(semantic for present, semantic in optional_entries if present)
    source_laws: list[str] = []
    if laws.limit_mode != "none":
        source_laws.append(_LIMIT_LAW_SEMANTIC)
    if contact.mode != "no-compiled-contact":
        source_laws.append(_CONTACT_LAW_SEMANTIC)
    if any(
        _EQUALITY_LAW_CAPABILITY_ID in loss.affected_capability_ids
        for loss in equalities.losses
    ):
        source_laws.append(_EQUALITY_LAW_SEMANTIC)
    return semantics, source_laws


def _validated_mujoco(
    model: Any,
    contact: MujocoContactPolicy | None,
    joint_stops: MujocoJointStopTransformation | None,
    maximum_geom_pair_checks: int,
    /,
) -> tuple[ModuleType, str]:
    """Import the probed provider and validate every adaptation argument."""

    if (
        isinstance(maximum_geom_pair_checks, bool)
        or not isinstance(maximum_geom_pair_checks, int)
        or maximum_geom_pair_checks < 0
    ):
        raise ValueError("maximum_geom_pair_checks must be a nonnegative integer.")
    availability = mujoco_host_availability()
    if not availability.available:
        raise MujocoModelAdaptationError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE, availability.reason
        )
    mujoco = import_backend_module(availability, "robotics.model-adaptation", "mujoco")
    if not isinstance(model, mujoco.MjModel):
        raise TypeError("model must be an already compiled mujoco.MjModel.")
    if contact is not None and not isinstance(
        contact, (MujocoContactExclusion, MujocoNativeContactTransformation)
    ):
        raise TypeError("contact must be a declared MuJoCo contact policy.")
    if joint_stops is not None and not isinstance(
        joint_stops, MujocoJointStopTransformation
    ):
        raise TypeError("joint_stops must be a MujocoJointStopTransformation.")
    version = dict(availability.versions).get("mujoco", str(mujoco.__version__))
    return mujoco, version


@dataclass(frozen=True, slots=True)
class _LoweredCompiledModel:
    """Host-lowered native model and source-adaptation intermediates."""

    native: NativeRobotModel
    options: _SourceOptions
    names: _SourceNames
    topology: _RootTopology
    frames: _BodyFrames
    equalities: _EqualityLowering
    tree: _TreeJoints
    mimics: MimicJointCouplingPlan | None
    laws: _JointLaws
    tendons: _TendonLowering
    actuation: _Actuation
    frame_records: tuple[tuple[str, str, int], ...]
    lowering: _ContactLowering
    sensors: tuple[MujocoSensorMap, ...]


def _lower_compiled_model(
    mujoco: ModuleType,
    model: Any,
    contact: MujocoContactPolicy | None,
    joint_stops: MujocoJointStopTransformation | None,
    maximum_geom_pair_checks: int,
    /,
) -> _LoweredCompiledModel:
    _refuse_unsupported_inventory(mujoco, model)
    options = _source_options(mujoco, model)
    names = _source_names(mujoco, model)
    topology = _root_topology(mujoco, model, names)
    frames = _body_frames(model, names, topology)
    equalities = _equalities(mujoco, model, names, frames, options)
    tree = _tree_joints(mujoco, model, names, frames, equalities.loop_edges)
    mimics = _resolve_mimics(
        tree,
        equalities.mimic_source_rows,
        mimic_compliance=equalities.mimic_compliance,
    )
    laws = _joint_laws(model, topology, tree, options, joint_stops)
    tendons = _lower_tendons(mujoco, model, frames, tree, options)
    actuation = _actuation(mujoco, model, names, tree, options)
    frame_plan, frame_records = _frame_plan(model, names, frames)
    lowering = _contact_lowering(
        mujoco, model, names, frames, options, contact, maximum_geom_pair_checks
    )
    sensors = _sensor_maps(mujoco, model, names, tree)
    native = lower_native_robot_tree(
        "mujoco",
        frames.names,
        frames.masses,
        frames.inertia,
        frames.reference_position,
        frames.reference_orientation,
        names.bodies[topology.root],
        tree.edges,
        DimensionalScaleContract.si(),
        frame_plan,
        root_motion=topology.root_motion,
        loop_joints=equalities.loop_edges,
        actuator_names=actuation.names,
        motors=actuation.motors,
        damping=laws.damping,
        stops=laws.stops,
        collision=lowering.plan,
        mimics=mimics,
        armature=laws.armature,
        drives=actuation.drives,
        joint_friction=laws.joint_friction,
        multidof_limits=laws.multidof_limits,
        multidof_damping=laws.multidof_damping,
        multidof_friction=laws.multidof_friction,
        fixed_tendons=tendons.fixed_tendons,
        spatial_tendons=tendons.spatial_tendons,
        spatial_tendon_local_positions=tendons.spatial_tendon_local_positions,
    )
    return _LoweredCompiledModel(
        native,
        options,
        names,
        topology,
        frames,
        equalities,
        tree,
        mimics,
        laws,
        tendons,
        actuation,
        frame_records,
        lowering,
        sensors,
    )


def _build_adaptation_envelope(
    mujoco: ModuleType,
    model: Any,
    version: str,
    lowered: _LoweredCompiledModel,
    waivers: Sequence[AdapterWaiver],
    /,
) -> RobotAdaptation[MujocoModelEvidence]:
    digest = _model_digest(mujoco, model)
    source_id = f"mujoco-mjb-sha256:{digest}"
    losses = (
        lowered.names.losses
        + lowered.equalities.losses
        + lowered.laws.losses
        + lowered.tendons.losses
        + lowered.lowering.losses
    )
    applied_waivers = tuple(waivers) + lowered.laws.waivers + lowered.lowering.waivers
    evidence = MujocoModelEvidence(
        version,
        digest,
        lowered.names.bodies[lowered.topology.root],
        lowered.options.timestep,
        lowered.options.integrator,
        lowered.options.gravity,
        lowered.options.disabled,
        lowered.options.enabled,
        lowered.lowering.mode,
        lowered.laws.limit_mode,
        lowered.options.damping_executed,
        lowered.options.clamp_control,
        lowered.frames.maps,
        sorted(lowered.tree.maps, key=lambda item: item.native_joint_id),
        lowered.actuation.rows,
        lowered.lowering.geoms,
        lowered.sensors,
        lowered.frame_records,
        tuple(loss.path for loss in losses),
        source_id,
        lowered.native.model_id,
        bilateral_policy=lowered.equalities.bilateral_policy,
    )
    semantics, source_laws = _executed_semantics(
        lowered.topology.root_motion,
        lowered.tree,
        lowered.equalities,
        lowered.mimics,
        lowered.actuation,
        lowered.laws,
        lowered.tendons,
        lowered.lowering,
        lowered.sensors,
    )
    report = _adapter_report(
        source_id,
        lowered.native.model_id,
        version,
        lowered.topology.root_motion,
        lowered.lowering.mode,
        semantics,
        source_laws,
        losses,
        applied_waivers,
    )
    if not report.negotiation.valid or not report.valid:
        raise MujocoModelAdaptationError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "The compiled model has an unwaived interpretation-changing loss or a "
            "stale waiver.",
            report=report,
            evidence=evidence,
        )
    return RobotAdaptation(lowered.native, report, evidence)


def adapt_mujoco_model(
    model: Any,
    /,
    *,
    contact: MujocoContactPolicy | None = None,
    joint_stops: MujocoJointStopTransformation | None = None,
    waivers: Sequence[AdapterWaiver] = (),
    maximum_geom_pair_checks: int = 1 << 22,
) -> RobotAdaptation[MujocoModelEvidence]:
    """Adapt one compiled ``mujoco.MjModel`` to a provider-free native model.

    Refuses every compiled feature outside the closed profile with
    `MujocoModelAdaptationError`. Executed MuJoCo limits require
    ``joint_stops``; any compiled collision pair requires ``contact``. Each
    declared transformation or exclusion is an interpretation-changing loss of
    the optional source-law semantic, waived by its own rationale; caller
    ``waivers`` may accept any remaining interpretation-changing loss.

    Reproducing MuJoCo's static pair filtering is a temporary host scan of at
    most ``G(G-1)/2`` pair predicates with ``O(G)`` memory for ``G`` compiled
    geoms; a model whose scan exceeds ``maximum_geom_pair_checks`` is refused
    before scanning. No pair table is materialized or retained: the native
    model receives only sparse excluded body pairs.
    """

    mujoco, version = _validated_mujoco(
        model, contact, joint_stops, maximum_geom_pair_checks
    )
    lowered = _lower_compiled_model(
        mujoco, model, contact, joint_stops, maximum_geom_pair_checks
    )
    return _build_adaptation_envelope(mujoco, model, version, lowered, waivers)


__all__ = [
    "MUJOCO_HOST_CAPABILITIES",
    "MujocoActuatorMap",
    "MujocoBodyMap",
    "MujocoContactExclusion",
    "MujocoContactMode",
    "MujocoContactPolicy",
    "MujocoGeomMap",
    "MujocoGeomRole",
    "MujocoJointKind",
    "MujocoJointLimitMode",
    "MujocoJointMap",
    "MujocoJointStopTransformation",
    "MujocoMeshCollisionPolicy",
    "MujocoModelAdaptationError",
    "MujocoModelEvidence",
    "MujocoNativeContactTransformation",
    "MujocoSensorMap",
    "MujocoSensorStage",
    "adapt_mujoco_model",
    "mujoco_host_availability",
]
