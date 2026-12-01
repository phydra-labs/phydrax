#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Secure host-only adaptation of the supported URDF 1.0 robot subset."""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import cos, inf, isfinite, isnan, sin
from pathlib import Path
from typing import assert_never, final, get_args, Literal, Never

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike
from scipy.spatial import ConvexHull, QhullError

from ..._external_resource import (
    account_bounded_resource,
    bounded_resource_from_bytes,
    BoundedResource,
    read_bounded_resource,
    ResourceLimits,
    ResourceManifest,
    ResourceReadError,
)
from ..._fingerprint import canonical_fingerprint
from ..._physical import DimensionalScaleContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._articulated_geometry import ArticulatedPrimitiveKind
from ...discretization.particle._articulated_kinematics import ArticulationRootMotion
from ...discretization.particle._rigid_joint_laws import (
    JointArmaturePlan,
    JointFrictionPlan,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from ...discretization.particle._rigid_joints import MimicJointCouplingPlan
from ...discretization.particle._rigid_unilateral import (
    JointVelocityLimitPlan,
    ReducedJointStopPlan,
)
from ...discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
)
from ...geometry._convex_core import ConvexCoreParameters
from ...geometry.simplicial._bvh import TriangleBVH
from ...geometry.simplicial._mesh import TriangleMesh
from ...interchange._mesh_surface_formats import (
    decode_obj_bytes,
    decode_off_bytes,
    decode_ply_bytes,
    decode_stl_bytes,
)
from ...interchange._mesh_table import NativeMeshData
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
from ._native_model import (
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


_DEFAULT_MAX_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_DEPTH = 64
_DEFAULT_MAX_NODES = 100_000
_DEFAULT_MAX_ATTRIBUTES = 500_000
_DEFAULT_MAX_LOSSES = 4_096
_FLOAT_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_UNSAFE_DECLARATION = re.compile(
    r"<!\s*(?:DOCTYPE|ENTITY|ELEMENT|ATTLIST|NOTATION)|<!\[CDATA\[",
    re.IGNORECASE,
)
_PROCESSING_INSTRUCTION = re.compile(r"<\?(?!xml(?:\s|\?>))", re.IGNORECASE)
_XML_DECLARATION = re.compile(
    r"<\?xml\s+version\s*=\s*(['\"])1\.0\1"
    r"(?:\s+encoding\s*=\s*(['\"])UTF-8\2)?"
    r"(?:\s+standalone\s*=\s*(['\"])(?:yes|no)\3)?\s*\?>",
    re.IGNORECASE,
)
type _URDFJointKind = Literal[
    "fixed", "revolute", "continuous", "prismatic", "floating", "planar"
]
_SUPPORTED_JOINT_KINDS: frozenset[str] = frozenset(get_args(_URDFJointKind.__value__))
type _URDFRootPolicy = Literal["fixed_world", "floating", "reject_unpinned"]
type URDFJointStopPolicy = Literal["evidence-only", "native-unilateral-stops"]
type URDFTransmissionPolicy = Literal["drop", "parse"]
type URDFMeshCollisionPolicy = Literal["reject", "convex-hull", "subgrid-sdf"]
_URDF_BASE_CAPABILITIES = (
    AdapterCapability("robot.connected-oriented-tree"),
    AdapterCapability("robot.inertial-rigid-links"),
    AdapterCapability("robot.fixed-hinge-prismatic-kinematics"),
    AdapterCapability("robot.reference-kinematics"),
    AdapterCapability("robot.joint-limit-evidence"),
    AdapterCapability("robot.executed-joint-damping"),
    AdapterCapability("robot.si-dimensional-contract"),
    AdapterCapability("robot.stable-int64-name-maps"),
)
_FIXED_ROOT_CAPABILITY = AdapterCapability("robot.fixed-world-root")
_FLOATING_ROOT_CAPABILITY = AdapterCapability("robot.floating-root")
_D6_CAPABILITY = AdapterCapability("robot.d6-kinematics")
_MIMIC_CAPABILITY = AdapterCapability("robot.mimic-coupling")
_FRICTION_CAPABILITY = AdapterCapability("robot.joint-friction")
_VELOCITY_LIMIT_CAPABILITY = AdapterCapability("robot.velocity-limits")
_URDF_CAPABILITY_IDS = {
    capability.semantic_id: capability.capability_id
    for capability in (
        *_URDF_BASE_CAPABILITIES,
        _FIXED_ROOT_CAPABILITY,
        _FLOATING_ROOT_CAPABILITY,
        _D6_CAPABILITY,
        _MIMIC_CAPABILITY,
        _FRICTION_CAPABILITY,
        _VELOCITY_LIMIT_CAPABILITY,
    )
}
_EXTENSION_CAPABILITY_ID = AdapterCapability(
    "robot.source-extension-semantics"
).capability_id
_VISUAL_CAPABILITY_ID = AdapterCapability("robot.visual-description").capability_id
_COLLISION_CAPABILITY = AdapterCapability("robot.collision-geometry")
_ACTUATION_CAPABILITY = AdapterCapability("robot.actuation-mapping")
_STOP_CAPABILITY = AdapterCapability("robot.unilateral-joint-stops")
_ARMATURE_CAPABILITY = AdapterCapability("robot.joint-armature")
_COLLISION_CAPABILITY_ID = _COLLISION_CAPABILITY.capability_id
_MESH_CONCAVITY_CAPABILITY_ID = AdapterCapability(
    "robot.nonconvex-mesh-concavity"
).capability_id
_ACTUATION_CAPABILITY_ID = _ACTUATION_CAPABILITY.capability_id
_FRICTION_CAPABILITY_ID = _FRICTION_CAPABILITY.capability_id
_MIMIC_CAPABILITY_ID = _MIMIC_CAPABILITY.capability_id
_IDENTITY_ORIENTATION = (1.0, 0.0, 0.0, 0.0)
_SIMPLE_TRANSMISSION_TYPES = frozenset(
    ("SimpleTransmission", "transmission_interface/SimpleTransmission")
)


class URDFLinkEvidence(StrictModule, NonTrainableState):
    """Exact link-frame information retained beside COM-centered native bodies."""

    name: str = eqx.field(static=True)
    body_id: int = eqx.field(static=True)
    mass_kg: float = eqx.field(static=True)
    com_in_link_frame_m: tuple[float, float, float] = eqx.field(static=True)
    link_frame_in_body_m: tuple[float, float, float] = eqx.field(static=True)
    inertial_frame_rpy_rad: tuple[float, float, float] = eqx.field(static=True)
    inertia_in_inertial_frame_kg_m2: tuple[float, ...] = eqx.field(static=True)
    inertia_in_body_frame_kg_m2: tuple[float, ...] = eqx.field(static=True)
    reference_link_position_m: tuple[float, float, float] = eqx.field(static=True)
    reference_body_position_m: tuple[float, float, float] = eqx.field(static=True)
    reference_orientation_wxyz: tuple[float, float, float, float] = eqx.field(static=True)


class URDFJointEvidence(StrictModule, NonTrainableState):
    """URDF joint data, including limits, dynamics, and mimic declarations."""

    name: str = eqx.field(static=True)
    joint_id: int = eqx.field(static=True)
    kind: str = eqx.field(static=True)
    parent_link: str = eqx.field(static=True)
    parent_body_id: int = eqx.field(static=True)
    child_link: str = eqx.field(static=True)
    child_body_id: int = eqx.field(static=True)
    origin_xyz_m: tuple[float, float, float] = eqx.field(static=True)
    origin_rpy_rad: tuple[float, float, float] = eqx.field(static=True)
    reference_anchor_m: tuple[float, float, float] = eqx.field(static=True)
    axis_in_joint_frame: tuple[float, float, float] = eqx.field(static=True)
    reference_axis: tuple[float, float, float] = eqx.field(static=True)
    lower_limit: float | None = eqx.field(static=True)
    upper_limit: float | None = eqx.field(static=True)
    effort_limit: float | None = eqx.field(static=True)
    velocity_limit: float | None = eqx.field(static=True)
    damping: float | None = eqx.field(static=True)
    friction: float | None = eqx.field(static=True, default=None)
    mimic_joint: str | None = eqx.field(static=True, default=None)
    mimic_multiplier: float | None = eqx.field(static=True, default=None)
    mimic_offset: float | None = eqx.field(static=True, default=None)


class URDFCollisionEvidence(StrictModule, NonTrainableState):
    """One URDF collision primitive lowered into native body-attached geometry."""

    primitive_name: str = eqx.field(static=True)
    primitive_id: int = eqx.field(static=True)
    link: str = eqx.field(static=True)
    source_index: int = eqx.field(static=True)
    source_name: str | None = eqx.field(static=True)
    radius_m: float = eqx.field(static=True)
    center_in_link_frame_m: tuple[float, float, float] = eqx.field(static=True)
    origin_rpy_rad: tuple[float, float, float] = eqx.field(static=True)
    center_in_body_frame_m: tuple[float, float, float] = eqx.field(static=True)
    material_id: int = eqx.field(static=True)
    shape_kind: ArticulatedPrimitiveKind = eqx.field(
        static=True, default=ArticulatedPrimitiveKind.SPHERE
    )
    local_orientation_wxyz: tuple[float, float, float, float] = eqx.field(
        static=True, default=_IDENTITY_ORIENTATION
    )
    box_size_m: tuple[float, float, float] | None = eqx.field(static=True, default=None)
    cylinder_length_m: float | None = eqx.field(static=True, default=None)
    mesh_filename: str | None = eqx.field(static=True, default=None)


class URDFJointMotor(StrictModule, NonTrainableState):
    """Explicit caller mapping of one stateless motor onto a URDF joint.

    URDF transmissions are not interpreted. The motor's effort clamp is the
    joint's URDF ``<limit effort>``; a zero effort limit lowers to an
    explicitly disabled motor. ``gear`` is signed and command bounds may be
    infinite.
    """

    name: str = eqx.field(static=True)
    joint: str = eqx.field(static=True)
    gear: float = eqx.field(static=True)
    command_lower: float = eqx.field(static=True)
    command_upper: float = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        joint: str,
        /,
        *,
        gear: float = 1.0,
        command_lower: float = -inf,
        command_upper: float = inf,
    ) -> None:
        name_ = str(name)
        joint_ = str(joint)
        if not name_ or not joint_:
            raise ValueError("URDF motor and joint names must be non-empty.")
        gear_ = float(gear)
        lower = float(command_lower)
        upper = float(command_upper)
        if not isfinite(gear_) or gear_ == 0.0:
            raise ValueError("URDF motor gear must be finite and nonzero.")
        if isnan(lower) or isnan(upper) or not lower < upper:
            raise ValueError("URDF motor command_lower must lie below command_upper.")
        self.name = name_
        self.joint = joint_
        self.gear = gear_
        self.command_lower = lower
        self.command_upper = upper


class URDFStaticPlane(StrictModule, NonTrainableState):
    """A world-fixed plane ``n . x = offset`` with free space on ``n . x > offset``."""

    name: str = eqx.field(static=True)
    normal: tuple[float, float, float] = eqx.field(static=True)
    offset: float = eqx.field(static=True)
    material_id: int = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        normal: Sequence[float],
        offset: float,
        material_id: int,
        /,
    ) -> None:
        name_ = str(name)
        values = tuple(float(value) for value in normal)
        if not name_ or len(values) != 3:
            raise ValueError("URDF static planes need a name and a 3-vector normal.")
        self.name = name_
        self.normal = (values[0], values[1], values[2])
        self.offset = float(offset)
        self.material_id = int(material_id)


def _normalize_mesh_sources(
    mesh_sources: Mapping[str, TriangleMesh | tuple[ArrayLike, ArrayLike]] | None, /
) -> tuple[tuple[str, TriangleMesh], ...]:
    if mesh_sources is None:
        return ()
    entries: list[tuple[str, TriangleMesh]] = []
    for raw_key, raw_mesh in mesh_sources.items():
        key = str(raw_key).strip()
        if not key:
            raise ValueError("mesh_sources keys must be non-empty strings.")
        if isinstance(raw_mesh, TriangleMesh):
            mesh = raw_mesh
        elif isinstance(raw_mesh, tuple) and len(raw_mesh) == 2:
            mesh = TriangleMesh(raw_mesh[0], raw_mesh[1])
        else:
            raise TypeError(
                f"mesh_sources[{key!r}] must be a TriangleMesh or (vertices, faces) tuple."
            )
        entries.append((key, mesh))
    return tuple(sorted(entries, key=lambda item: item[0]))


class URDFCollisionPolicy(StrictModule, NonTrainableState):
    """Explicit native contact declaration for URDF collision lowering.

    URDF has no contact law, so the caller supplies the native Coulomb
    material table, one material per link that owns lowered collision geometry,
    any static planes, and the excluded link pairs. Supports ``<sphere>``,
    ``<box>``, ``<cylinder>``, and policy-controlled ``<mesh>`` lowering
    (``"reject"``, ``"convex-hull"``, or ``"subgrid-sdf"``).
    """

    materials: RobotContactMaterialTable
    planes: tuple[URDFStaticPlane, ...]
    mesh_sources: tuple[tuple[str, TriangleMesh], ...]
    link_materials: tuple[tuple[str, int], ...] = eqx.field(static=True)
    excluded_link_pairs: tuple[tuple[str, str], ...] = eqx.field(static=True)
    exclude_jointed_links: bool = eqx.field(static=True)
    mesh_collision: URDFMeshCollisionPolicy = eqx.field(static=True)
    mesh_root: str | None = eqx.field(static=True)
    subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = eqx.field(static=True)

    def __init__(
        self,
        materials: RobotContactMaterialTable,
        link_materials: Mapping[str, int],
        /,
        *,
        planes: Sequence[URDFStaticPlane] = (),
        excluded_link_pairs: Sequence[tuple[str, str]] = (),
        exclude_jointed_links: bool = False,
        mesh_collision: URDFMeshCollisionPolicy = "reject",
        mesh_root: str | Path | None = None,
        mesh_sources: Mapping[str, TriangleMesh | tuple[ArrayLike, ArrayLike]]
        | None = None,
        subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = None,
    ) -> None:
        if not isinstance(materials, RobotContactMaterialTable):
            raise TypeError("materials must be a RobotContactMaterialTable.")
        mesh_policy = parse(mesh_collision, URDFMeshCollisionPolicy, "mesh_collision")
        if subgrid_sdf_plan is not None and not isinstance(
            subgrid_sdf_plan, QuantizedSubgridSDFPlan
        ):
            raise TypeError("subgrid_sdf_plan must be a QuantizedSubgridSDFPlan or None.")
        planes_ = tuple(planes)
        if not all(isinstance(plane, URDFStaticPlane) for plane in planes_):
            raise TypeError("planes must contain URDFStaticPlane values.")
        if len({plane.name for plane in planes_}) != len(planes_):
            raise ValueError("URDF static plane names must be unique.")
        pairs = tuple(
            sorted(
                (min(str(first), str(second)), max(str(first), str(second)))
                for first, second in excluded_link_pairs
            )
        )
        if len(set(pairs)) != len(pairs) or any(
            first == second for first, second in pairs
        ):
            raise ValueError(
                "excluded_link_pairs must be unique pairs of distinct links."
            )
        normalized_sources = _normalize_mesh_sources(mesh_sources)
        self.materials = materials
        self.planes = tuple(sorted(planes_, key=lambda plane: plane.name))
        self.mesh_sources = normalized_sources
        self.link_materials = tuple(
            sorted(
                (str(link), int(material)) for link, material in link_materials.items()
            )
        )
        self.excluded_link_pairs = pairs
        self.exclude_jointed_links = bool(exclude_jointed_links)
        self.mesh_collision = mesh_policy
        self.mesh_root = None if mesh_root is None else str(Path(mesh_root))
        self.subgrid_sdf_plan = subgrid_sdf_plan


@final
class URDFTransmissionEvidence(StrictModule, NonTrainableState):
    """One parsed URDF ``<SimpleTransmission>`` and its reflected rotor armature."""

    name: str = eqx.field(static=True)
    transmission_type: str = eqx.field(static=True)
    joint: str = eqx.field(static=True)
    actuator: str = eqx.field(static=True)
    mechanical_reduction: float = eqx.field(static=True)
    rotor_inertia_kg_m2: float = eqx.field(static=True)
    reflected_armature_kg_m2: float = eqx.field(static=True)


class URDFFormatEvidence(AbstractRobotSourceEvidence):
    """Auditable format, security, topology, mapping, and frame evidence."""

    robot_name: str = eqx.field(static=True)
    format_name: str = eqx.field(static=True)
    format_version: str = eqx.field(static=True)
    source_path: str | None = eqx.field(static=True)
    source_size_bytes: int = eqx.field(static=True)
    source_bytes: bytes = eqx.field(static=True)
    source_content_sha256: str = eqx.field(static=True)
    resource_manifest: ResourceManifest = eqx.field(static=True)
    root_policy: _URDFRootPolicy = eqx.field(static=True)
    joint_stop_policy: URDFJointStopPolicy = eqx.field(static=True)
    transmission_policy: URDFTransmissionPolicy = eqx.field(static=True)
    root_link: str = eqx.field(static=True)
    link_count: int = eqx.field(static=True)
    joint_count: int = eqx.field(static=True)
    link_ids: RobotNameIDMap
    joint_ids: RobotNameIDMap
    links: tuple[URDFLinkEvidence, ...]
    joints: tuple[URDFJointEvidence, ...]
    collisions: tuple[URDFCollisionEvidence, ...]
    motors: tuple[URDFJointMotor, ...]
    transmissions: tuple[URDFTransmissionEvidence, ...]
    execution_policy: tuple[str, ...] = eqx.field(static=True)
    loss_paths: tuple[str, ...] = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    target_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        robot_name: str,
        resource: BoundedResource,
        root_policy: _URDFRootPolicy,
        joint_stop_policy: URDFJointStopPolicy,
        root_link: str,
        link_ids: RobotNameIDMap,
        joint_ids: RobotNameIDMap,
        links: Sequence[URDFLinkEvidence],
        joints: Sequence[URDFJointEvidence],
        collisions: Sequence[URDFCollisionEvidence],
        motors: Sequence[URDFJointMotor],
        loss_paths: Sequence[str],
        source_id: str,
        target_id: str,
        /,
        *,
        transmission_policy: URDFTransmissionPolicy = "drop",
        transmissions: Sequence[URDFTransmissionEvidence] = (),
    ) -> None:
        links_ = tuple(links)
        joints_ = tuple(joints)
        collisions_ = tuple(collisions)
        motors_ = tuple(motors)
        transmissions_ = tuple(transmissions)
        manifest = resource.manifest
        policies = (
            "host-only parsing",
            "network access disabled",
            "DTD and entity declarations disabled",
            "xacro and include expansion disabled",
            "plugin execution disabled",
            "URDF joint damping executed as native viscous damping",
            f"URDF position limits lowered as {joint_stop_policy}",
            f"URDF transmissions handled as {transmission_policy}",
            "motors only from explicit caller joint mappings",
            "collision spheres only under an explicit native contact policy",
            f"root interpretation explicitly selected as {root_policy}",
        )
        paths = tuple(loss_paths)
        self.robot_name = robot_name
        self.format_name = "URDF"
        self.format_version = "1.0"
        self.source_path = manifest.source_path
        self.source_size_bytes = manifest.size_bytes
        self.source_bytes = resource.data
        self.source_content_sha256 = manifest.content_sha256
        self.resource_manifest = manifest
        self.root_policy = root_policy
        self.joint_stop_policy = joint_stop_policy
        self.transmission_policy = transmission_policy
        self.root_link = root_link
        self.link_count = len(links_)
        self.joint_count = len(joints_)
        self.link_ids = link_ids
        self.joint_ids = joint_ids
        self.links = links_
        self.joints = joints_
        self.collisions = collisions_
        self.motors = motors_
        self.transmissions = transmissions_
        self.execution_policy = policies
        self.loss_paths = paths
        self.source_id = source_id
        self.target_id = target_id
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "urdf-adapter-evidence",
                "format": "URDF 1.0",
                "robot_name": robot_name,
                "source_path": manifest.source_path,
                "source_size_bytes": manifest.size_bytes,
                "source_content_sha256": manifest.content_sha256,
                "resource_manifest": manifest.manifest_id,
                "root_policy": root_policy,
                "joint_stop_policy": joint_stop_policy,
                "transmission_policy": transmission_policy,
                "root_link": root_link,
                "link_mapping": link_ids.mapping_id,
                "joint_mapping": joint_ids.mapping_id,
                "links": [_link_evidence_payload(item) for item in links_],
                "joints": [_joint_evidence_payload(item) for item in joints_],
                "collisions": [_collision_evidence_payload(item) for item in collisions_],
                "motors": [_motor_evidence_payload(item) for item in motors_],
                "transmissions": [
                    _transmission_evidence_payload(item) for item in transmissions_
                ],
                "execution_policy": list(policies),
                "loss_paths": list(paths),
                "source_id": source_id,
                "target_id": target_id,
            }
        )


class URDFImportError(AdapterError):
    """Fail-closed URDF error with an optional canonical report and evidence."""

    report: AdapterReport | None
    evidence: URDFFormatEvidence | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
        evidence: URDFFormatEvidence | None = None,
    ) -> None:
        self.report = report
        self.evidence = evidence
        super().__init__(status, message)


@dataclass(frozen=True, slots=True)
class _CollisionRecord:
    index: int
    source_name: str | None
    kind: ArticulatedPrimitiveKind
    xyz: np.ndarray
    rpy: np.ndarray
    radius: float
    convex_core: ConvexCoreParameters | None = None
    subgrid_sdf: PreparedQuantizedSubgridSDF | None = None
    box_size: tuple[float, float, float] | None = None
    cylinder_length: float | None = None
    mesh_filename: str | None = None
    policy_waived_loss_path: str | None = None


@dataclass(frozen=True, slots=True)
class _CollisionParseContext:
    policy: URDFCollisionPolicy
    mesh_root: Path | None
    source_dir: Path | None
    limits: ResourceLimits


@dataclass(frozen=True, slots=True)
class _LinkRecord:
    name: str
    mass: float
    inertial_xyz: np.ndarray
    inertial_rpy: np.ndarray
    inertia_inertial: np.ndarray
    inertia_body: np.ndarray
    collisions: tuple[_CollisionRecord, ...]


@dataclass(frozen=True, slots=True)
class _JointRecord:
    name: str
    kind: _URDFJointKind
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None
    damping: float | None
    friction: float | None
    mimic_joint: str | None
    mimic_multiplier: float | None
    mimic_offset: float | None


@dataclass(frozen=True, slots=True)
class _TransmissionRecord:
    name: str
    transmission_type: str
    joint: str
    actuator: str
    mechanical_reduction: float


@dataclass(frozen=True, slots=True)
class _ParsedURDF:
    robot_name: str
    links: tuple[_LinkRecord, ...]
    joints: tuple[_JointRecord, ...]
    root_link: str
    traversal: tuple[_JointRecord, ...]
    transmissions: tuple[_TransmissionRecord, ...]
    losses: tuple[AdapterLoss, ...]


@dataclass(slots=True)
class _LossAccumulator:
    maximum: int
    items: list[AdapterLoss]

    def __init__(self, maximum: int, /) -> None:
        self.maximum = int(maximum)
        self.items = []

    def append(self, loss: AdapterLoss, /) -> None:
        if len(self.items) >= self.maximum:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"URDF semantic losses exceed the configured {self.maximum}-loss limit.",
            )
        self.items.append(loss)


def _fail(status: AdapterStatus, message: str, /) -> Never:
    raise URDFImportError(status, message)


def _pointer(value: str, /) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _tag_name(element: ET.Element, /) -> str:
    tag = element.tag
    return tag if isinstance(tag, str) else "non-element"


def _check_leaf_text(element: ET.Element, path: str, /) -> None:
    if element.text is not None and element.text.strip():
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} cannot contain text content.")
    for child in element:
        if child.tail is not None and child.tail.strip():
            _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} cannot contain mixed text.")


def _float(token: str, path: str, /) -> float:
    token_ = str(token).strip()
    if _FLOAT_TOKEN.fullmatch(token_) is None:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} must be a finite decimal number.")
    value = float(token_)
    if not isfinite(value):
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} must be finite.")
    return value


def _vector(token: str, size: int, path: str, /) -> np.ndarray:
    fields = str(token).split()
    if len(fields) != size:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"{path} must contain exactly {size} numbers."
        )
    return np.asarray(
        [_float(field, f"{path}[{index}]") for index, field in enumerate(fields)]
    )


def _required_attribute(element: ET.Element, name: str, path: str, /) -> str:
    if name not in element.attrib:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/@{name} is required.")
    value = element.attrib[name]
    if not value or value != value.strip():
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path}/@{name} must be non-empty and unpadded.",
        )
    return value


def _loss(
    path: str,
    rationale: str,
    /,
    *,
    changes_interpretation: bool,
    category: _AdapterLossCategory = "unsupported",
    affected_capability_ids: Sequence[str] = (_EXTENSION_CAPABILITY_ID,),
) -> AdapterLoss:
    return AdapterLoss(
        path,
        "import",
        category,
        rationale,
        changes_interpretation=changes_interpretation,
        affected_capability_ids=affected_capability_ids,
    )


def _attribute_losses(
    element: ET.Element,
    allowed: frozenset[str],
    path: str,
    losses: _LossAccumulator,
    /,
) -> None:
    for name in sorted(set(element.attrib) - allowed):
        losses.append(
            _loss(
                f"{path}/@{_pointer(name)}",
                "This attribute is outside the supported URDF subset and is not lowered.",
                changes_interpretation=True,
            )
        )


def _unknown_child_losses(
    element: ET.Element,
    allowed: frozenset[str],
    path: str,
    losses: _LossAccumulator,
    /,
) -> None:
    counts: dict[str, int] = {}
    for child in element:
        tag = _tag_name(child)
        if tag in allowed:
            continue
        index = counts.get(tag, 0)
        counts[tag] = index + 1
        losses.append(
            _loss(
                f"{path}/extensions/{_pointer(tag)}/{index}",
                "This extension subtree is retained only as declared format loss; it is never executed or expanded.",
                changes_interpretation=True,
            )
        )


def _children(element: ET.Element, tag: str, /) -> tuple[ET.Element, ...]:
    return tuple(child for child in element if _tag_name(child) == tag)


def _single_child(
    element: ET.Element,
    tag: str,
    path: str,
    /,
    *,
    required: bool,
) -> ET.Element | None:
    matches = _children(element, tag)
    if len(matches) > 1:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/{tag} may occur at most once.")
    if required and not matches:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/{tag} is required.")
    return None if not matches else matches[0]


def _parse_origin(
    owner: ET.Element,
    owner_path: str,
    losses: _LossAccumulator,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    origin = _single_child(owner, "origin", owner_path, required=False)
    if origin is None:
        return np.zeros((3,), dtype=np.float64), np.zeros((3,), dtype=np.float64)
    path = f"{owner_path}/origin"
    _attribute_losses(origin, frozenset(("xyz", "rpy")), path, losses)
    _unknown_child_losses(origin, frozenset(), path, losses)
    _check_leaf_text(origin, path)
    xyz = (
        np.zeros((3,), dtype=np.float64)
        if "xyz" not in origin.attrib
        else _vector(origin.attrib["xyz"], 3, f"{path}/@xyz")
    )
    rpy = (
        np.zeros((3,), dtype=np.float64)
        if "rpy" not in origin.attrib
        else _vector(origin.attrib["rpy"], 3, f"{path}/@rpy")
    )
    return xyz, rpy


def _rotation_from_rpy(rpy: np.ndarray, /) -> np.ndarray:
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    cy, sy = cos(yaw), sin(yaw)
    return np.asarray(
        (
            (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr),
        ),
        dtype=np.float64,
    )


def _quaternion_from_rotation(rotation: np.ndarray, /) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(1.0 + trace)
        quaternion = np.asarray(
            (
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            )
        )
    else:
        diagonal = int(np.argmax(np.diag(rotation)))
        if diagonal == 0:
            scale = 2.0 * np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2])
            quaternion = np.asarray(
                (
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                )
            )
        elif diagonal == 1:
            scale = 2.0 * np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2])
            quaternion = np.asarray(
                (
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                )
            )
        else:
            scale = 2.0 * np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1])
            quaternion = np.asarray(
                (
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                )
            )
    quaternion /= np.linalg.norm(quaternion)
    return quaternion if quaternion[0] >= 0.0 else -quaternion


def _append_polygon_triangles(
    triangles: list[tuple[int, int, int]],
    poly: Sequence[int],
    vertex_count: int,
    path: str,
    /,
) -> None:
    for v_idx in poly:
        if v_idx < 0 or v_idx >= vertex_count:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"{path} mesh face vertex index {v_idx} is out of bounds "
                f"for {vertex_count} vertices.",
            )
    if len(poly) >= 3:
        for idx in range(1, len(poly) - 1):
            triangles.append((poly[0], poly[idx], poly[idx + 1]))


def _triangulate_native_mesh(
    mesh_data: NativeMeshData, path: str, /
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(mesh_data.points, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} mesh must contain finite 3D vertices.",
        )
    if not np.all(np.isfinite(verts)):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} mesh vertices must be finite.",
        )
    vertex_count = verts.shape[0]
    triangles: list[tuple[int, int, int]] = []
    for block in mesh_data.cells:
        if block.cell_type not in ("triangle", "quad", "polygon"):
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"{path} mesh contains unsupported cell type {block.cell_type!r}.",
            )
        if block.offsets is not None:
            start = 0
            data_len = len(block.data)
            for end_val in block.offsets:
                stop = int(end_val)
                if stop < start or stop > data_len:
                    _fail(
                        AdapterStatus.MALFORMED_SOURCE,
                        f"{path} mesh cell offset {stop} is out of bounds.",
                    )
                poly = [int(v) for v in block.data[start:stop]]
                start = stop
                _append_polygon_triangles(triangles, poly, vertex_count, path)
        else:
            for row in block.data:
                poly = [int(v) for v in row]
                _append_polygon_triangles(triangles, poly, vertex_count, path)
    faces = (
        np.zeros((0, 3), dtype=np.int32)
        if not triangles
        else np.asarray(triangles, dtype=np.int32)
    )
    return verts, faces


def _decode_mesh_resource(
    filename: str, data: bytes, path: str, /
) -> tuple[np.ndarray, np.ndarray]:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".stl":
            mesh_data = decode_stl_bytes(data)
        elif suffix == ".obj":
            mesh_data = decode_obj_bytes(data)
        elif suffix == ".off":
            mesh_data = decode_off_bytes(data)
        elif suffix == ".ply":
            mesh_data = decode_ply_bytes(data)
        else:
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"{path} mesh format {suffix!r} is unsupported (expected .stl, .obj, .off, or .ply).",
            )
    except ValueError as error:
        raise URDFImportError(
            AdapterStatus.MALFORMED_SOURCE,
            f"Malformed mesh resource {filename!r} at {path}: {error}",
        ) from error
    return _triangulate_native_mesh(mesh_data, path)


def _load_urdf_mesh(
    filename: str, path: str, context: _CollisionParseContext, /
) -> tuple[np.ndarray, np.ndarray]:
    in_memory = dict(context.policy.mesh_sources)
    if filename in in_memory:
        mesh = in_memory[filename]
        return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(
            mesh.faces, dtype=np.int32
        )
    trusted_root = (
        Path(context.policy.mesh_root)
        if context.policy.mesh_root is not None
        else context.mesh_root
    )
    if trusted_root is None:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"{path} references mesh {filename!r}, which requires "
            "URDFCollisionPolicy.mesh_sources or mesh_root (or parse_urdf_file allowed_root).",
        )
    abs_root = Path(os.path.abspath(trusted_root))
    raw_path = Path(filename)
    if raw_path.is_absolute():
        candidate = Path(os.path.abspath(raw_path))
        if not candidate.is_relative_to(abs_root):
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"{path} mesh path {filename!r} escapes trusted root.",
            )
    else:
        candidate = Path(os.path.abspath(abs_root / raw_path))
        if context.source_dir is not None:
            source_candidate = Path(os.path.abspath(context.source_dir / raw_path))
            if source_candidate.is_relative_to(abs_root) and source_candidate.exists():
                candidate = source_candidate
        if not candidate.is_relative_to(abs_root):
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"{path} mesh path {filename!r} escapes trusted root.",
            )
    try:
        resource = read_bounded_resource(
            candidate, trusted_root=trusted_root, limits=context.limits
        )
    except ResourceReadError as error:
        _resource_failure(error)
    return _decode_mesh_resource(filename, resource.data, path)


def _cook_urdf_convex_hull(
    vertices: np.ndarray, faces: np.ndarray, path: str, /
) -> tuple[ConvexCoreParameters, float, bool]:
    if vertices.shape[0] < 4:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} mesh requires at least 4 non-coplanar vertices for a 3D convex hull.",
        )
    try:
        hull = ConvexHull(vertices)
    except (QhullError, ValueError) as error:
        raise URDFImportError(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} mesh failed 3D convex-hull cooking: {error}",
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
    if not isfinite(bound_radius) or bound_radius <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} convex hull has zero extent.")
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


def _parse_box_collision(
    shape: ET.Element,
    geometry_path: str,
    index: int,
    source_name: str | None,
    xyz: np.ndarray,
    rpy: np.ndarray,
    losses: _LossAccumulator,
    /,
) -> _CollisionRecord:
    box_path = f"{geometry_path}/box"
    _attribute_losses(shape, frozenset(("size",)), box_path, losses)
    _unknown_child_losses(shape, frozenset(), box_path, losses)
    _check_leaf_text(shape, box_path)
    size = _vector(_required_attribute(shape, "size", box_path), 3, f"{box_path}/@size")
    if np.any(size <= 0.0):
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"{box_path}/@size entries must be positive."
        )
    half = 0.5 * size
    core = ConvexCoreParameters.box(half)
    radius = float(np.linalg.norm(half))
    return _CollisionRecord(
        index,
        source_name,
        ArticulatedPrimitiveKind.BOX,
        xyz,
        rpy,
        radius,
        convex_core=core,
        box_size=_tuple3(size),
    )


def _parse_cylinder_collision(
    shape: ET.Element,
    geometry_path: str,
    index: int,
    source_name: str | None,
    xyz: np.ndarray,
    rpy: np.ndarray,
    losses: _LossAccumulator,
    /,
) -> _CollisionRecord:
    cyl_path = f"{geometry_path}/cylinder"
    _attribute_losses(shape, frozenset(("radius", "length")), cyl_path, losses)
    _unknown_child_losses(shape, frozenset(), cyl_path, losses)
    _check_leaf_text(shape, cyl_path)
    cyl_radius = _float(
        _required_attribute(shape, "radius", cyl_path), f"{cyl_path}/@radius"
    )
    cyl_length = _float(
        _required_attribute(shape, "length", cyl_path), f"{cyl_path}/@length"
    )
    if cyl_radius <= 0.0 or cyl_length <= 0.0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{cyl_path}/@radius and @length must be positive.",
        )
    half_height = 0.5 * cyl_length
    # Both URDF <cylinder> and ConvexCoreParameters.cylinder are Z-aligned.
    core = ConvexCoreParameters.cylinder(cyl_radius, half_height)
    bound_radius = float(np.hypot(cyl_radius, half_height))
    return _CollisionRecord(
        index,
        source_name,
        ArticulatedPrimitiveKind.CYLINDER,
        xyz,
        rpy,
        bound_radius,
        convex_core=core,
        cylinder_length=cyl_length,
    )


def _parse_mesh_collision(
    shape: ET.Element,
    geometry_path: str,
    index: int,
    source_name: str | None,
    xyz: np.ndarray,
    rpy: np.ndarray,
    losses: _LossAccumulator,
    context: _CollisionParseContext,
    /,
) -> _CollisionRecord | None:
    mesh_path = f"{geometry_path}/mesh"
    mesh_policy = context.policy.mesh_collision
    match mesh_policy:
        case "reject":
            losses.append(
                _loss(
                    mesh_path,
                    "URDF mesh collision geometry is rejected under "
                    "mesh_collision='reject'; opt into 'convex-hull' or 'subgrid-sdf'.",
                    changes_interpretation=True,
                    affected_capability_ids=(_COLLISION_CAPABILITY_ID,),
                )
            )
            return None
        case "convex-hull" | "subgrid-sdf":
            _attribute_losses(shape, frozenset(("filename", "scale")), mesh_path, losses)
            _unknown_child_losses(shape, frozenset(), mesh_path, losses)
            _check_leaf_text(shape, mesh_path)
            filename = _required_attribute(shape, "filename", mesh_path)
            scale = (
                np.ones((3,), dtype=np.float64)
                if "scale" not in shape.attrib
                else _vector(shape.attrib["scale"], 3, f"{mesh_path}/@scale")
            )
            if np.any(scale <= 0.0):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"{mesh_path}/@scale entries must be strictly positive.",
                )
            raw_verts, faces = _load_urdf_mesh(filename, mesh_path, context)
            vertices = raw_verts * scale[None, :]
            if mesh_policy == "convex-hull":
                core, bound_radius, is_convex = _cook_urdf_convex_hull(
                    vertices, faces, mesh_path
                )
                waived_path: str | None = None
                if not is_convex:
                    losses.append(
                        _loss(
                            mesh_path,
                            "Non-convex URDF mesh collision geometry was approximated "
                            "by its convex hull under mesh_collision='convex-hull'.",
                            changes_interpretation=True,
                            category="transformed",
                            affected_capability_ids=(_MESH_CONCAVITY_CAPABILITY_ID,),
                        )
                    )
                    waived_path = mesh_path
                return _CollisionRecord(
                    index,
                    source_name,
                    ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
                    xyz,
                    rpy,
                    bound_radius,
                    convex_core=core,
                    mesh_filename=filename,
                    policy_waived_loss_path=waived_path,
                )
            if faces.shape[0] == 0:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"{mesh_path} requires triangle faces for subgrid-sdf lowering.",
                )
            sdf_plan = (
                QuantizedSubgridSDFPlan()
                if context.policy.subgrid_sdf_plan is None
                else context.policy.subgrid_sdf_plan
            )
            bvh = TriangleBVH(TriangleMesh(vertices, faces))
            prepared_sdf = build_quantized_subgrid_sdf(bvh, sdf_plan)
            bound_radius = float(np.max(np.linalg.norm(vertices, axis=-1)))
            if not isfinite(bound_radius) or bound_radius <= 0.0:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"{mesh_path} mesh has zero spatial extent.",
                )
            return _CollisionRecord(
                index,
                source_name,
                ArticulatedPrimitiveKind.SUBGRID_SDF,
                xyz,
                rpy,
                bound_radius,
                subgrid_sdf=prepared_sdf,
                mesh_filename=filename,
            )
        case unknown:
            assert_never(unknown)


def _parse_collision(
    element: ET.Element,
    path: str,
    index: int,
    losses: _LossAccumulator,
    context: _CollisionParseContext | None,
    /,
) -> _CollisionRecord | None:
    if context is None:
        losses.append(
            _loss(
                path,
                "Collision geometry is not lowered because no native collision "
                "policy was supplied.",
                changes_interpretation=True,
                category="dropped",
                affected_capability_ids=(_COLLISION_CAPABILITY_ID,),
            )
        )
        return None
    _check_leaf_text(element, path)
    _attribute_losses(element, frozenset(("name",)), path, losses)
    _unknown_child_losses(element, frozenset(("origin", "geometry")), path, losses)
    xyz, rpy = _parse_origin(element, path, losses)
    geometry = _single_child(element, "geometry", path, required=True)
    if geometry is None:
        raise RuntimeError("A required URDF collision geometry was not returned.")
    geometry_path = f"{path}/geometry"
    _check_leaf_text(geometry, geometry_path)
    _attribute_losses(geometry, frozenset(), geometry_path, losses)
    shapes = tuple(geometry)
    if len(shapes) != 1:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{geometry_path} must contain exactly one shape.",
        )
    shape = shapes[0]
    tag = _tag_name(shape)
    source_name = element.attrib.get("name")
    if tag == "sphere":
        sphere_path = f"{geometry_path}/sphere"
        _attribute_losses(shape, frozenset(("radius",)), sphere_path, losses)
        _unknown_child_losses(shape, frozenset(), sphere_path, losses)
        _check_leaf_text(shape, sphere_path)
        radius = _float(
            _required_attribute(shape, "radius", sphere_path), f"{sphere_path}/@radius"
        )
        if radius <= 0.0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE, f"{sphere_path}/@radius must be positive."
            )
        return _CollisionRecord(
            index, source_name, ArticulatedPrimitiveKind.SPHERE, xyz, rpy, radius
        )
    if tag == "box":
        return _parse_box_collision(
            shape, geometry_path, index, source_name, xyz, rpy, losses
        )
    if tag == "cylinder":
        return _parse_cylinder_collision(
            shape, geometry_path, index, source_name, xyz, rpy, losses
        )
    if tag == "mesh":
        return _parse_mesh_collision(
            shape, geometry_path, index, source_name, xyz, rpy, losses, context
        )
    losses.append(
        _loss(
            f"{geometry_path}/{_pointer(tag)}",
            f"URDF {tag} collision geometry has no exact primitive in the "
            "supported URDF collision profile and is not approximated.",
            changes_interpretation=True,
            affected_capability_ids=(_COLLISION_CAPABILITY_ID,),
        )
    )
    return None


def _parse_link(
    element: ET.Element,
    losses: _LossAccumulator,
    collision_context: _CollisionParseContext | None,
    /,
) -> _LinkRecord:
    name = _required_attribute(element, "name", "/robot/link")
    path = f"/robot/links/{_pointer(name)}"
    _check_leaf_text(element, path)
    _attribute_losses(element, frozenset(("name",)), path, losses)
    _unknown_child_losses(
        element, frozenset(("inertial", "visual", "collision")), path, losses
    )
    inertial = _single_child(element, "inertial", path, required=True)
    if inertial is None:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/inertial is required.")
    inertial_path = f"{path}/inertial"
    _check_leaf_text(inertial, inertial_path)
    _attribute_losses(inertial, frozenset(), inertial_path, losses)
    _unknown_child_losses(
        inertial, frozenset(("origin", "mass", "inertia")), inertial_path, losses
    )
    inertial_xyz, inertial_rpy = _parse_origin(inertial, inertial_path, losses)
    mass_element = _single_child(inertial, "mass", inertial_path, required=True)
    inertia_element = _single_child(inertial, "inertia", inertial_path, required=True)
    if mass_element is None or inertia_element is None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"{inertial_path} requires mass and inertia."
        )
    _attribute_losses(
        mass_element, frozenset(("value",)), f"{inertial_path}/mass", losses
    )
    _unknown_child_losses(mass_element, frozenset(), f"{inertial_path}/mass", losses)
    _check_leaf_text(mass_element, f"{inertial_path}/mass")
    mass = _float(
        _required_attribute(mass_element, "value", f"{inertial_path}/mass"),
        f"{inertial_path}/mass/@value",
    )
    if mass <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{inertial_path}/mass must be positive.")
    tensor_names = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    _attribute_losses(
        inertia_element, frozenset(tensor_names), f"{inertial_path}/inertia", losses
    )
    _unknown_child_losses(
        inertia_element, frozenset(), f"{inertial_path}/inertia", losses
    )
    _check_leaf_text(inertia_element, f"{inertial_path}/inertia")
    tensor_values = {
        field: _float(
            _required_attribute(inertia_element, field, f"{inertial_path}/inertia"),
            f"{inertial_path}/inertia/@{field}",
        )
        for field in tensor_names
    }
    inertia_inertial = np.asarray(
        (
            (tensor_values["ixx"], tensor_values["ixy"], tensor_values["ixz"]),
            (tensor_values["ixy"], tensor_values["iyy"], tensor_values["iyz"]),
            (tensor_values["ixz"], tensor_values["iyz"], tensor_values["izz"]),
        ),
        dtype=np.float64,
    )
    eigenvalues = np.linalg.eigvalsh(inertia_inertial)
    scale = float(np.max(np.abs(inertia_inertial)))
    tolerance = 64.0 * np.finfo(np.float64).eps * scale
    if np.any(eigenvalues <= 0.0):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{inertial_path}/inertia must be symmetric positive definite.",
        )
    if eigenvalues[-1] > eigenvalues[0] + eigenvalues[1] + tolerance:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{inertial_path}/inertia violates the physical principal-moment triangle inequality.",
        )
    inertial_rotation = _rotation_from_rpy(inertial_rpy)
    inertia_body = inertial_rotation @ inertia_inertial @ inertial_rotation.T
    for index, visual in enumerate(_children(element, "visual")):
        del visual
        losses.append(
            _loss(
                f"{path}/visual/{index}",
                "Visual geometry and material are intentionally not lowered into the native dynamics plans.",
                changes_interpretation=False,
                category="dropped",
                affected_capability_ids=(_VISUAL_CAPABILITY_ID,),
            )
        )
    collisions = tuple(
        _parse_collision(
            collision,
            f"{path}/collision/{index}",
            index,
            losses,
            collision_context,
        )
        for index, collision in enumerate(_children(element, "collision"))
    )
    return _LinkRecord(
        name,
        mass,
        inertial_xyz,
        inertial_rpy,
        inertia_inertial,
        inertia_body,
        tuple(record for record in collisions if record is not None),
    )


def _parse_limit(
    joint: ET.Element,
    path: str,
    kind: _URDFJointKind,
    losses: _LossAccumulator,
    /,
) -> tuple[float | None, float | None, float | None, float | None]:
    match kind:
        case "fixed":
            limit = _single_child(joint, "limit", path, required=False)
            if limit is not None:
                losses.append(
                    _loss(
                        f"{path}/limit",
                        "A fixed-joint limit has no native interpretation and is not lowered.",
                        changes_interpretation=True,
                        affected_capability_ids=(
                            _URDF_CAPABILITY_IDS["robot.joint-limit-evidence"],
                        ),
                    )
                )
            return None, None, None, None
        case "floating" | "planar":
            limit = _single_child(joint, "limit", path, required=False)
            if limit is not None:
                losses.append(
                    _loss(
                        f"{path}/limit",
                        "Multi-DOF URDF joint limits have no scalar native limit equivalent and are not lowered.",
                        changes_interpretation=True,
                        affected_capability_ids=(
                            _URDF_CAPABILITY_IDS["robot.joint-limit-evidence"],
                        ),
                    )
                )
            return None, None, None, None
        case "continuous" | "revolute" | "prismatic":
            limit = _single_child(joint, "limit", path, required=True)
            if limit is None:
                _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/limit is required.")
        case unknown:
            assert_never(unknown)
    limit_path = f"{path}/limit"
    allowed = frozenset(("lower", "upper", "effort", "velocity"))
    _attribute_losses(limit, allowed, limit_path, losses)
    _unknown_child_losses(limit, frozenset(), limit_path, losses)
    _check_leaf_text(limit, limit_path)
    effort = _float(
        _required_attribute(limit, "effort", limit_path), f"{limit_path}/@effort"
    )
    velocity = _float(
        _required_attribute(limit, "velocity", limit_path), f"{limit_path}/@velocity"
    )
    if effort < 0.0 or velocity < 0.0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{limit_path} effort and velocity limits must be nonnegative.",
        )
    if kind == "continuous":
        for bound in ("lower", "upper"):
            if bound in limit.attrib:
                _float(limit.attrib[bound], f"{limit_path}/@{bound}")
                losses.append(
                    _loss(
                        f"{limit_path}/@{bound}",
                        "Continuous-joint position bounds contradict the unbounded "
                        "native coordinate and are not lowered.",
                        changes_interpretation=True,
                        affected_capability_ids=(
                            _URDF_CAPABILITY_IDS["robot.joint-limit-evidence"],
                        ),
                    )
                )
        return None, None, effort, velocity
    lower = _float(
        _required_attribute(limit, "lower", limit_path), f"{limit_path}/@lower"
    )
    upper = _float(
        _required_attribute(limit, "upper", limit_path), f"{limit_path}/@upper"
    )
    if lower >= upper:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{limit_path} lower must be below upper.")
    return lower, upper, effort, velocity


def _parse_dynamics(
    joint: ET.Element,
    path: str,
    kind: _URDFJointKind,
    losses: _LossAccumulator,
    /,
) -> tuple[float | None, float | None]:
    dynamics = _single_child(joint, "dynamics", path, required=False)
    if dynamics is None:
        return None, None
    dynamics_path = f"{path}/dynamics"
    if kind in ("fixed", "floating", "planar"):
        losses.append(
            _loss(
                dynamics_path,
                f"{kind.capitalize()}-joint dynamics has no scalar native damping/friction "
                "equivalent and is not lowered.",
                changes_interpretation=True,
                affected_capability_ids=(
                    _URDF_CAPABILITY_IDS["robot.executed-joint-damping"],
                ),
            )
        )
        return None, None
    _attribute_losses(dynamics, frozenset(("damping", "friction")), dynamics_path, losses)
    _unknown_child_losses(dynamics, frozenset(), dynamics_path, losses)
    _check_leaf_text(dynamics, dynamics_path)
    damping: float | None = None
    friction: float | None = None
    if "damping" in dynamics.attrib:
        damping = _float(dynamics.attrib["damping"], f"{dynamics_path}/@damping")
        if damping < 0.0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"{dynamics_path}/@damping must be nonnegative.",
            )
    if "friction" in dynamics.attrib:
        friction = _float(dynamics.attrib["friction"], f"{dynamics_path}/@friction")
        if friction < 0.0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"{dynamics_path}/@friction must be nonnegative.",
            )
    return damping, friction


def _parse_mimic(
    joint: ET.Element,
    path: str,
    kind: _URDFJointKind,
    losses: _LossAccumulator,
    /,
) -> tuple[str | None, float | None, float | None]:
    mimic = _single_child(joint, "mimic", path, required=False)
    if mimic is None:
        return None, None, None
    mimic_path = f"{path}/mimic"
    if kind not in ("revolute", "continuous", "prismatic"):
        losses.append(
            _loss(
                mimic_path,
                "Mimic coupling is admitted only for revolute, continuous, and prismatic joints.",
                changes_interpretation=True,
                affected_capability_ids=(_MIMIC_CAPABILITY_ID,),
            )
        )
        return None, None, None
    _attribute_losses(
        mimic, frozenset(("joint", "multiplier", "offset")), mimic_path, losses
    )
    _unknown_child_losses(mimic, frozenset(), mimic_path, losses)
    _check_leaf_text(mimic, mimic_path)
    leader = _required_attribute(mimic, "joint", mimic_path)
    multiplier = (
        1.0
        if "multiplier" not in mimic.attrib
        else _float(mimic.attrib["multiplier"], f"{mimic_path}/@multiplier")
    )
    offset = (
        0.0
        if "offset" not in mimic.attrib
        else _float(mimic.attrib["offset"], f"{mimic_path}/@offset")
    )
    return leader, multiplier, offset


def _parse_joint_axis(
    element: ET.Element,
    path: str,
    kind: _URDFJointKind,
    losses: _LossAccumulator,
    /,
) -> np.ndarray:
    axis_element = _single_child(element, "axis", path, required=False)
    if kind in ("fixed", "floating"):
        if axis_element is not None:
            losses.append(
                _loss(
                    f"{path}/axis",
                    f"A {kind}-joint axis has no native interpretation and is not lowered.",
                    changes_interpretation=True,
                    affected_capability_ids=(
                        _URDF_CAPABILITY_IDS["robot.fixed-hinge-prismatic-kinematics"],
                    ),
                )
            )
        return np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    if axis_element is None:
        return np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    axis_path = f"{path}/axis"
    _attribute_losses(axis_element, frozenset(("xyz",)), axis_path, losses)
    _unknown_child_losses(axis_element, frozenset(), axis_path, losses)
    _check_leaf_text(axis_element, axis_path)
    axis = _vector(axis_element.attrib.get("xyz", "1 0 0"), 3, f"{axis_path}/@xyz")
    norm = float(np.linalg.norm(axis))
    if norm <= np.finfo(np.float64).eps:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{axis_path} must be nonzero.")
    return axis / norm


def _parse_joint(element: ET.Element, losses: _LossAccumulator, /) -> _JointRecord:
    name = _required_attribute(element, "name", "/robot/joint")
    path = f"/robot/joints/{_pointer(name)}"
    _check_leaf_text(element, path)
    raw_kind = _required_attribute(element, "type", path)
    if raw_kind not in _SUPPORTED_JOINT_KINDS:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"{path} has unsupported joint type {raw_kind!r}.",
        )
    kind = parse(raw_kind, _URDFJointKind, "type")
    _attribute_losses(element, frozenset(("name", "type")), path, losses)
    _unknown_child_losses(
        element,
        frozenset(("origin", "parent", "child", "axis", "limit", "dynamics", "mimic")),
        path,
        losses,
    )
    parent_element = _single_child(element, "parent", path, required=True)
    child_element = _single_child(element, "child", path, required=True)
    if parent_element is None or child_element is None:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} requires parent and child links.")
    _attribute_losses(parent_element, frozenset(("link",)), f"{path}/parent", losses)
    _attribute_losses(child_element, frozenset(("link",)), f"{path}/child", losses)
    _unknown_child_losses(parent_element, frozenset(), f"{path}/parent", losses)
    _unknown_child_losses(child_element, frozenset(), f"{path}/child", losses)
    _check_leaf_text(parent_element, f"{path}/parent")
    _check_leaf_text(child_element, f"{path}/child")
    parent = _required_attribute(parent_element, "link", f"{path}/parent")
    child = _required_attribute(child_element, "link", f"{path}/child")
    if parent == child:
        _fail(AdapterStatus.INCONSISTENT_SOURCE, f"{path} cannot join a link to itself.")
    origin_xyz, origin_rpy = _parse_origin(element, path, losses)
    axis = _parse_joint_axis(element, path, kind, losses)
    lower, upper, effort, velocity = _parse_limit(element, path, kind, losses)
    damping, friction = _parse_dynamics(element, path, kind, losses)
    mimic_joint, mimic_multiplier, mimic_offset = _parse_mimic(
        element, path, kind, losses
    )
    return _JointRecord(
        name,
        kind,
        parent,
        child,
        origin_xyz,
        origin_rpy,
        axis,
        lower,
        upper,
        effort,
        velocity,
        damping,
        friction,
        mimic_joint,
        mimic_multiplier,
        mimic_offset,
    )


def _parse_text_leaf(element: ET.Element, path: str, losses: _LossAccumulator, /) -> str:
    _attribute_losses(element, frozenset(), path, losses)
    _unknown_child_losses(element, frozenset(), path, losses)
    for child in element:
        if child.tail is not None and child.tail.strip():
            _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} cannot contain mixed text.")
    text = "" if element.text is None else element.text.strip()
    if not text:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} requires non-empty text.")
    return text


def _parse_transmission(
    element: ET.Element,
    index: int,
    losses: _LossAccumulator,
    joints_by_name: Mapping[str, _JointRecord],
    /,
) -> _TransmissionRecord:
    name = _required_attribute(element, "name", f"/robot/transmission/{index}")
    path = f"/robot/transmissions/{_pointer(name)}"
    _check_leaf_text(element, path)
    _attribute_losses(element, frozenset(("name",)), path, losses)
    _unknown_child_losses(
        element,
        frozenset(("type", "joint", "actuator", "mechanicalReduction")),
        path,
        losses,
    )
    type_el = _single_child(element, "type", path, required=True)
    if type_el is None:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path}/type is required.")
    tx_type = _parse_text_leaf(type_el, f"{path}/type", losses)
    if tx_type not in _SIMPLE_TRANSMISSION_TYPES:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"{path}/type {tx_type!r} is outside the supported SimpleTransmission profile.",
        )
    joint_el = _single_child(element, "joint", path, required=True)
    actuator_el = _single_child(element, "actuator", path, required=True)
    if joint_el is None or actuator_el is None:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} requires <joint> and <actuator>.")
    joint_path = f"{path}/joint"
    _check_leaf_text(joint_el, joint_path)
    _attribute_losses(joint_el, frozenset(("name",)), joint_path, losses)
    _unknown_child_losses(joint_el, frozenset(("hardwareInterface",)), joint_path, losses)
    joint_name = _required_attribute(joint_el, "name", joint_path)
    joint_record = joints_by_name.get(joint_name)
    if joint_record is None or joint_record.kind not in (
        "revolute",
        "continuous",
        "prismatic",
    ):
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"{joint_path} must reference a declared revolute, continuous, or "
            f"prismatic joint; got {joint_name!r}.",
        )
    actuator_path = f"{path}/actuator"
    _check_leaf_text(actuator_el, actuator_path)
    _attribute_losses(actuator_el, frozenset(("name",)), actuator_path, losses)
    _unknown_child_losses(
        actuator_el,
        frozenset(("hardwareInterface", "mechanicalReduction")),
        actuator_path,
        losses,
    )
    actuator_name = _required_attribute(actuator_el, "name", actuator_path)
    act_red = _single_child(
        actuator_el, "mechanicalReduction", actuator_path, required=False
    )
    top_red = _single_child(element, "mechanicalReduction", path, required=False)
    if act_red is not None and top_red is not None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} cannot declare mechanicalReduction in both actuator and transmission.",
        )
    red_el = act_red if act_red is not None else top_red
    if red_el is None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} requires a <mechanicalReduction> element.",
        )
    red_path = (
        f"{actuator_path}/mechanicalReduction"
        if act_red is not None
        else f"{path}/mechanicalReduction"
    )
    reduction = _float(_parse_text_leaf(red_el, red_path, losses), red_path)
    if reduction == 0.0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{red_path} must be nonzero.",
        )
    return _TransmissionRecord(name, tx_type, joint_name, actuator_name, reduction)


def _parse_transmissions(
    root: ET.Element,
    transmission_policy: URDFTransmissionPolicy,
    joints: tuple[_JointRecord, ...],
    losses: _LossAccumulator,
    /,
) -> tuple[_TransmissionRecord, ...]:
    match transmission_policy:
        case "drop":
            for index, transmission in enumerate(_children(root, "transmission")):
                del transmission
                losses.append(
                    _loss(
                        f"/robot/transmission/{index}",
                        "URDF transmissions and actuator mappings are not represented "
                        "by the native articulation target.",
                        changes_interpretation=True,
                        category="dropped",
                        affected_capability_ids=(_ACTUATION_CAPABILITY_ID,),
                    )
                )
            return ()
        case "parse":
            joints_by_name = {joint.name: joint for joint in joints}
            seen_tx_names: set[str] = set()
            seen_tx_joints: set[str] = set()
            seen_tx_actuators: set[str] = set()
            parsed: list[_TransmissionRecord] = []
            for index, transmission in enumerate(_children(root, "transmission")):
                record = _parse_transmission(transmission, index, losses, joints_by_name)
                if record.name in seen_tx_names:
                    _fail(
                        AdapterStatus.INCONSISTENT_SOURCE,
                        f"Duplicate URDF transmission name {record.name!r}.",
                    )
                if record.joint in seen_tx_joints:
                    _fail(
                        AdapterStatus.INCONSISTENT_SOURCE,
                        f"Multiple URDF SimpleTransmissions target joint {record.joint!r}.",
                    )
                if record.actuator in seen_tx_actuators:
                    _fail(
                        AdapterStatus.INCONSISTENT_SOURCE,
                        f"Duplicate URDF transmission actuator name {record.actuator!r}.",
                    )
                seen_tx_names.add(record.name)
                seen_tx_joints.add(record.joint)
                seen_tx_actuators.add(record.actuator)
                parsed.append(record)
            return tuple(sorted(parsed, key=lambda item: item.name))
        case unknown:
            assert_never(unknown)


def _validate_mimic_graph(joints: tuple[_JointRecord, ...], /) -> None:
    by_name = {joint.name: joint for joint in joints}
    leaders: dict[str, str] = {}
    for joint in joints:
        if joint.mimic_joint is None:
            continue
        leader = by_name.get(joint.mimic_joint)
        if leader is None or leader.kind not in ("revolute", "continuous", "prismatic"):
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Joint {joint.name!r} mimics unknown or non-scalar joint {joint.mimic_joint!r}.",
            )
        if leader.name == joint.name:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Joint {joint.name!r} cannot mimic itself.",
            )
        leaders[joint.name] = leader.name
    state: dict[str, int] = {}
    for start in leaders:
        if state.get(start, 0) != 0:
            continue
        node = start
        chain: list[str] = []
        while node in leaders and state.get(node, 0) == 0:
            state[node] = 1
            chain.append(node)
            node = leaders[node]
        if state.get(node, 0) == 1:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                "URDF mimic coupling graph must be acyclic.",
            )
        for visited in chain:
            state[visited] = 2


def _validate_tree_topology(
    links: tuple[_LinkRecord, ...], joints: tuple[_JointRecord, ...], /
) -> tuple[str, tuple[_JointRecord, ...]]:
    link_names = tuple(record.name for record in links)
    joint_names = tuple(record.name for record in joints)
    if len(set(link_names)) != len(link_names):
        _fail(AdapterStatus.INCONSISTENT_SOURCE, "URDF link names must be unique.")
    if len(set(joint_names)) != len(joint_names):
        _fail(AdapterStatus.INCONSISTENT_SOURCE, "URDF joint names must be unique.")
    known_links = frozenset(link_names)
    incoming: dict[str, _JointRecord] = {}
    adjacency: dict[str, list[_JointRecord]] = {name: [] for name in link_names}
    for joint in joints:
        if joint.parent not in known_links or joint.child not in known_links:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Joint {joint.name!r} references a missing parent or child link.",
            )
        if joint.child in incoming:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Link {joint.child!r} has more than one parent joint.",
            )
        incoming[joint.child] = joint
        adjacency[joint.parent].append(joint)
    resolved: set[str] = set()
    for name in link_names:
        chain: set[str] = set()
        current = name
        while current in incoming and current not in resolved:
            if current in chain:
                _fail(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    "URDF joint graph must be acyclic.",
                )
            chain.add(current)
            current = incoming[current].parent
        resolved.update(chain)
    roots = tuple(sorted(known_links - frozenset(incoming)))
    if len(roots) != 1:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            "URDF joint graph must contain exactly one root link.",
        )
    root_name = roots[0]
    traversal: list[_JointRecord] = []
    visited = {root_name}
    queue = deque((root_name,))
    while queue:
        parent = queue.popleft()
        outgoing = sorted(adjacency[parent], key=lambda item: (item.child, item.name))
        for joint in outgoing:
            if joint.child in visited:
                _fail(
                    AdapterStatus.INCONSISTENT_SOURCE, "URDF joint graph must be a tree."
                )
            visited.add(joint.child)
            traversal.append(joint)
            queue.append(joint.child)
    if visited != known_links or len(joints) != len(links) - 1:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            "Every URDF link must belong to one connected tree.",
        )
    return root_name, tuple(traversal)


def _parse_tree(
    root: ET.Element,
    max_losses: int,
    collision_context: _CollisionParseContext | None,
    transmission_policy: URDFTransmissionPolicy,
    /,
) -> _ParsedURDF:
    if _tag_name(root) != "robot":
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF 1.0 input must have an unnamespaced <robot> document element.",
        )
    robot_name = _required_attribute(root, "name", "/robot")
    _check_leaf_text(root, "/robot")
    losses = _LossAccumulator(max_losses)
    _attribute_losses(root, frozenset(("name", "version")), "/robot", losses)
    if "version" in root.attrib and root.attrib["version"] != "1.0":
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Only the URDF 1.0 format version is supported.",
        )
    _unknown_child_losses(
        root, frozenset(("link", "joint", "material", "transmission")), "/robot", losses
    )
    link_elements = _children(root, "link")
    joint_elements = _children(root, "joint")
    if not link_elements:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, "URDF robot must contain at least one link."
        )
    links = tuple(
        _parse_link(element, losses, collision_context) for element in link_elements
    )
    joints = tuple(_parse_joint(element, losses) for element in joint_elements)
    root_name, traversal = _validate_tree_topology(links, joints)
    _validate_mimic_graph(joints)
    for index, material in enumerate(_children(root, "material")):
        del material
        losses.append(
            _loss(
                f"/robot/material/{index}",
                "Robot-level visual material declarations are not lowered into dynamics plans.",
                changes_interpretation=False,
                category="dropped",
                affected_capability_ids=(_VISUAL_CAPABILITY_ID,),
            )
        )
    parsed_transmissions = _parse_transmissions(root, transmission_policy, joints, losses)
    return _ParsedURDF(
        robot_name,
        tuple(sorted(links, key=lambda item: item.name)),
        tuple(sorted(joints, key=lambda item: item.name)),
        root_name,
        traversal,
        parsed_transmissions,
        tuple(sorted(losses.items, key=lambda item: (item.path, item.loss_id))),
    )


def _decode_and_check_xml_preamble(resource: BoundedResource, /) -> str:
    try:
        text = resource.data.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise URDFImportError(
            AdapterStatus.MALFORMED_SOURCE,
            "URDF sources must be strict UTF-8.",
        ) from error
    if _UNSAFE_DECLARATION.search(text) is not None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF DTD, entity, notation, and CDATA declarations are disabled.",
        )
    if _PROCESSING_INSTRUCTION.search(text) is not None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF processing instructions are disabled.",
        )
    stripped = text.lstrip("\ufeff \t\r\n")
    if stripped.startswith("<?xml"):
        declaration_end = stripped.find("?>")
        if (
            declaration_end < 0
            or _XML_DECLARATION.fullmatch(stripped[: declaration_end + 2]) is None
        ):
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                "Only a standard UTF-8 XML 1.0 declaration is accepted.",
            )
    return text


def _enforce_xml_counts(
    observed_depth: int, nodes: int, attributes: int, limits: ResourceLimits, /
) -> None:
    if observed_depth > limits.max_depth:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"URDF XML exceeds the configured {limits.max_depth}-level depth limit.",
        )
    if nodes > limits.max_nodes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"URDF XML exceeds the configured {limits.max_nodes}-node limit.",
        )
    if attributes > limits.max_attributes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"URDF XML exceeds the configured {limits.max_attributes}-attribute limit.",
        )


def _validated_xml(resource: BoundedResource, /) -> tuple[ET.Element, str, int, int, int]:
    text = _decode_and_check_xml_preamble(resource)
    limits = resource.manifest.limits
    parser = ET.XMLPullParser(events=("start", "end"))
    root: ET.Element | None = None
    current_depth = 0
    observed_depth = 0
    nodes = 0
    attributes = 0

    def consume_events() -> None:
        nonlocal root, current_depth, observed_depth, nodes, attributes
        for raw_event in parser.read_events():
            if not isinstance(raw_event, tuple) or len(raw_event) != 2:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    "URDF XML pull-parser yielded a malformed event.",
                )
            event, element = raw_event
            if not isinstance(element, ET.Element):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    "URDF XML pull-parser yielded a non-element event.",
                )
            if event == "start":
                if root is None:
                    root = element
                current_depth += 1
                observed_depth = max(observed_depth, current_depth)
                nodes += 1
                attributes += len(element.attrib)
                _enforce_xml_counts(observed_depth, nodes, attributes, limits)
                _reject_external_execution(element)
            else:
                current_depth -= 1

    try:
        for offset in range(0, len(text), 64 * 1024):
            parser.feed(text[offset : offset + 64 * 1024])
            consume_events()
        parser.close()
        consume_events()
    except ET.ParseError as error:
        raise URDFImportError(
            AdapterStatus.MALFORMED_SOURCE, f"Malformed URDF XML: {error}."
        ) from error
    if root is None or current_depth != 0:
        _fail(AdapterStatus.MALFORMED_SOURCE, "URDF XML must contain one complete root.")
    return root, text, observed_depth, nodes, attributes


def _reject_external_execution(element: ET.Element, /) -> None:
    tag = _tag_name(element)
    local_tag = tag.rsplit("}", 1)[-1].lower()
    if local_tag in ("include", "plugin"):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF include and plugin elements are disabled.",
        )
    if any(
        "://" in value or value.startswith(("//", "\\\\"))
        for value in element.attrib.values()
    ):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF network and external resource references are disabled.",
        )


def _resource_limits(
    max_bytes: int,
    max_depth: int,
    max_nodes: int,
    max_attributes: int,
    max_losses: int,
    /,
) -> ResourceLimits:
    return ResourceLimits(
        max_bytes,
        max_depth,
        max_nodes,
        max_attributes,
        max_losses,
    )


def _resource_failure(error: ResourceReadError, /) -> Never:
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if error.reason == "policy"
        else AdapterStatus.INCONSISTENT_SOURCE
        if error.reason == "inconsistent"
        else AdapterStatus.MALFORMED_SOURCE
    )
    raise URDFImportError(status, str(error)) from error


def _root_policy(value: _URDFRootPolicy, /) -> _URDFRootPolicy:
    return parse(value, _URDFRootPolicy, "root_policy")


def _world_link_frames(
    parsed: _ParsedURDF,
    /,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    frames: dict[str, tuple[np.ndarray, np.ndarray]] = {
        parsed.root_link: (np.zeros((3,), dtype=np.float64), np.eye(3, dtype=np.float64))
    }
    for joint in parsed.traversal:
        parent_position, parent_rotation = frames[joint.parent]
        child_position = parent_position + parent_rotation @ joint.origin_xyz
        child_rotation = parent_rotation @ _rotation_from_rpy(joint.origin_rpy)
        frames[joint.child] = (child_position, child_rotation)
    return frames


def _link_evidence_payload(item: URDFLinkEvidence, /) -> dict[str, object]:
    return {
        "name": item.name,
        "body_id": item.body_id,
        "mass_kg": item.mass_kg,
        "com_in_link_frame_m": list(item.com_in_link_frame_m),
        "link_frame_in_body_m": list(item.link_frame_in_body_m),
        "inertial_frame_rpy_rad": list(item.inertial_frame_rpy_rad),
        "inertia_in_inertial_frame_kg_m2": list(item.inertia_in_inertial_frame_kg_m2),
        "inertia_in_body_frame_kg_m2": list(item.inertia_in_body_frame_kg_m2),
        "reference_link_position_m": list(item.reference_link_position_m),
        "reference_body_position_m": list(item.reference_body_position_m),
        "reference_orientation_wxyz": list(item.reference_orientation_wxyz),
    }


def _joint_evidence_payload(item: URDFJointEvidence, /) -> dict[str, object]:
    return {
        "name": item.name,
        "joint_id": item.joint_id,
        "kind": item.kind,
        "parent_link": item.parent_link,
        "parent_body_id": item.parent_body_id,
        "child_link": item.child_link,
        "child_body_id": item.child_body_id,
        "origin_xyz_m": list(item.origin_xyz_m),
        "origin_rpy_rad": list(item.origin_rpy_rad),
        "reference_anchor_m": list(item.reference_anchor_m),
        "axis_in_joint_frame": list(item.axis_in_joint_frame),
        "reference_axis": list(item.reference_axis),
        "lower_limit": item.lower_limit,
        "upper_limit": item.upper_limit,
        "effort_limit": item.effort_limit,
        "velocity_limit": item.velocity_limit,
        "damping": item.damping,
        "friction": item.friction,
        "mimic_joint": item.mimic_joint,
        "mimic_multiplier": item.mimic_multiplier,
        "mimic_offset": item.mimic_offset,
    }


def _bound_payload(value: float, /) -> float | str:
    # Canonical JSON admits only finite numbers; an absent bound is the explicit
    # token for the corresponding infinite side, never a NaN/Infinity literal.
    if isfinite(value):
        return value
    return "unbounded-above" if value > 0.0 else "unbounded-below"


def _motor_evidence_payload(item: URDFJointMotor, /) -> dict[str, object]:
    return {
        "name": item.name,
        "joint": item.joint,
        "gear": item.gear,
        "command_lower": _bound_payload(item.command_lower),
        "command_upper": _bound_payload(item.command_upper),
    }


def _collision_evidence_payload(item: URDFCollisionEvidence, /) -> dict[str, object]:
    payload: dict[str, object] = {
        "primitive_name": item.primitive_name,
        "primitive_id": item.primitive_id,
        "link": item.link,
        "source_index": item.source_index,
        "source_name": item.source_name,
        "radius_m": item.radius_m,
        "center_in_link_frame_m": list(item.center_in_link_frame_m),
        "origin_rpy_rad": list(item.origin_rpy_rad),
        "center_in_body_frame_m": list(item.center_in_body_frame_m),
        "material_id": item.material_id,
    }
    if (
        item.shape_kind != ArticulatedPrimitiveKind.SPHERE
        or item.local_orientation_wxyz != _IDENTITY_ORIENTATION
        or item.box_size_m is not None
        or item.cylinder_length_m is not None
        or item.mesh_filename is not None
    ):
        payload["shape_kind"] = int(item.shape_kind)
        payload["local_orientation_wxyz"] = list(item.local_orientation_wxyz)
        if item.box_size_m is not None:
            payload["box_size_m"] = list(item.box_size_m)
        if item.cylinder_length_m is not None:
            payload["cylinder_length_m"] = item.cylinder_length_m
        if item.mesh_filename is not None:
            payload["mesh_filename"] = item.mesh_filename
    return payload


def _transmission_evidence_payload(
    item: URDFTransmissionEvidence, /
) -> dict[str, object]:
    return {
        "name": item.name,
        "transmission_type": item.transmission_type,
        "joint": item.joint,
        "actuator": item.actuator,
        "mechanical_reduction": item.mechanical_reduction,
        "rotor_inertia_kg_m2": item.rotor_inertia_kg_m2,
        "reflected_armature_kg_m2": item.reflected_armature_kg_m2,
    }


def _tuple3(value: np.ndarray, /) -> tuple[float, float, float]:
    return float(value[0]), float(value[1]), float(value[2])


def _tuple4(value: np.ndarray, /) -> tuple[float, float, float, float]:
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def _waivers_for_losses(
    losses: tuple[AdapterLoss, ...],
    waivers: Sequence[AdapterWaiver],
    waived_loss_paths: Sequence[str],
    /,
) -> tuple[AdapterWaiver, ...]:
    supplied = tuple(waivers)
    if not all(isinstance(item, AdapterWaiver) for item in supplied):
        raise TypeError("waivers must contain AdapterWaiver values.")
    paths = tuple(str(path) for path in waived_loss_paths)
    if any(not path for path in paths) or len(set(paths)) != len(paths):
        raise ValueError("waived_loss_paths must contain unique non-empty paths.")
    by_path = {loss.path: loss for loss in losses}
    generated = tuple(
        AdapterWaiver(
            by_path[path],
            f"Caller explicitly accepted the interpretation change at {path}.",
        )
        for path in paths
        if path in by_path
    )
    unknown = tuple(path for path in paths if path not in by_path)
    if unknown:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"URDF loss waiver paths do not name declared losses: {unknown!r}.",
        )
    combined = supplied + generated
    if len({item.loss_id for item in combined}) != len(combined):
        raise ValueError("Each URDF loss may be waived at most once.")
    return combined


def _orthonormal_frame_from_z(z_axis: np.ndarray, /) -> np.ndarray:
    """Right-handed SO(3) frame whose local z-axis aligns with ``z_axis``."""
    z = np.asarray(z_axis, dtype=np.float64)
    z = z / float(np.linalg.norm(z))
    basis = np.eye(3, dtype=np.float64)
    candidate = basis[int(np.argmin(np.abs(z)))]
    x = candidate - float(np.dot(candidate, z)) * z
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    y = y / float(np.linalg.norm(y))
    return np.column_stack((x, y, z))


def _lower_tree_joint(
    joint: _JointRecord,
    frames: Mapping[str, tuple[np.ndarray, np.ndarray]],
    /,
) -> NativeTreeJoint:
    anchor, joint_rotation = frames[joint.child]
    world_axis = joint_rotation @ joint.axis
    match joint.kind:
        case "fixed":
            return NativeTreeJoint(
                joint.name,
                "fixed",
                joint.parent,
                joint.child,
                anchor=_tuple3(anchor),
            )
        case "revolute" | "continuous":
            return NativeTreeJoint(
                joint.name,
                "hinge",
                joint.parent,
                joint.child,
                anchor=_tuple3(anchor),
                axis=_tuple3(world_axis),
            )
        case "prismatic":
            return NativeTreeJoint(
                joint.name,
                "prismatic",
                joint.parent,
                joint.child,
                anchor=_tuple3(anchor),
                axis=_tuple3(world_axis),
            )
        case "floating":
            return NativeTreeJoint(
                joint.name,
                "d6",
                joint.parent,
                joint.child,
                anchor=_tuple3(anchor),
                translation_mask=(True, True, True),
                rotation_mode="spherical",
                reference_frame=joint_rotation,
            )
        case "planar":
            return NativeTreeJoint(
                joint.name,
                "d6",
                joint.parent,
                joint.child,
                anchor=_tuple3(anchor),
                translation_mask=(True, True, False),
                rotation_mode="axial-1",
                reference_frame=_orthonormal_frame_from_z(world_axis),
            )
        case unknown:
            assert_never(unknown)


def _lower_tree_joints(
    parsed: _ParsedURDF,
    frames: Mapping[str, tuple[np.ndarray, np.ndarray]],
    /,
) -> tuple[NativeTreeJoint, ...]:
    tree_joints = tuple(_lower_tree_joint(joint, frames) for joint in parsed.traversal)
    d6_signatures = {
        (joint.translation_mask, joint.rotation_mode)
        for joint in tree_joints
        if joint.kind == "d6"
    }
    if len(d6_signatures) > 1:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF models mixing multiple D6-lowered joint kinds (such as floating "
            "and planar joints with distinct translation_mask/rotation_mode "
            "signatures) cannot be lowered into one native D6 joint set.",
        )
    return tree_joints


def _motor_components(
    motors: Sequence[URDFJointMotor],
    parsed: _ParsedURDF,
    joint_ids: RobotNameIDMap,
    /,
) -> tuple[
    RobotNameIDMap | None, ScalarJointMotorPlan | None, tuple[URDFJointMotor, ...]
]:
    supplied = tuple(motors)
    if not all(isinstance(motor, URDFJointMotor) for motor in supplied):
        raise TypeError("motors must contain URDFJointMotor values.")
    if not supplied:
        return None, None, ()
    ordered = tuple(sorted(supplied, key=lambda motor: motor.name))
    names = RobotNameIDMap(tuple(motor.name for motor in ordered))
    by_name = {joint.name: joint for joint in parsed.joints}
    efforts: list[float] = []
    for motor in ordered:
        joint = by_name.get(motor.joint)
        if (
            joint is None
            or joint.kind not in ("revolute", "continuous", "prismatic")
            or joint.effort is None
        ):
            raise ValueError(
                f"URDF motor {motor.name!r} must map to a revolute, continuous, or "
                "prismatic joint."
            )
        efforts.append(joint.effort)
    plan = ScalarJointMotorPlan(
        np.asarray([joint_ids.id_for_name(motor.joint) for motor in ordered], np.int64),
        np.asarray([motor.gear for motor in ordered], dtype=np.float64),
        effort_limit=np.asarray(efforts, dtype=np.float64),
        command_lower=np.asarray(
            [motor.command_lower for motor in ordered], dtype=np.float64
        ),
        command_upper=np.asarray(
            [motor.command_upper for motor in ordered], dtype=np.float64
        ),
    )
    return names, plan, ordered


def _damping_plan(
    parsed: _ParsedURDF, joint_ids: RobotNameIDMap, /
) -> ScalarJointDampingPlan | None:
    damped = tuple(
        joint
        for joint in parsed.joints
        if joint.kind in ("revolute", "continuous", "prismatic")
        and joint.damping is not None
    )
    if not damped:
        return None
    return ScalarJointDampingPlan(
        np.asarray([joint_ids.id_for_name(joint.name) for joint in damped], np.int64),
        np.asarray([joint.damping for joint in damped], dtype=np.float64),
    )


def _friction_plan(
    parsed: _ParsedURDF, joint_ids: RobotNameIDMap, /
) -> JointFrictionPlan | None:
    entries = tuple(
        joint
        for joint in parsed.joints
        if joint.kind in ("revolute", "continuous", "prismatic")
        and joint.friction is not None
    )
    if not entries:
        return None
    return JointFrictionPlan(
        np.asarray([joint_ids.id_for_name(joint.name) for joint in entries], np.int64),
        np.asarray([joint.friction for joint in entries], dtype=np.float64),
    )


def _mimic_plan(
    parsed: _ParsedURDF, joint_ids: RobotNameIDMap, /
) -> MimicJointCouplingPlan | None:
    entries = tuple(joint for joint in parsed.joints if joint.mimic_joint is not None)
    if not entries:
        return None
    followers = np.asarray(
        [joint_ids.id_for_name(joint.name) for joint in entries], dtype=np.int64
    )
    leaders = np.asarray(
        [
            joint_ids.id_for_name(joint.mimic_joint)
            for joint in entries
            if joint.mimic_joint is not None
        ],
        dtype=np.int64,
    )
    multipliers = np.asarray(
        [
            1.0 if joint.mimic_multiplier is None else joint.mimic_multiplier
            for joint in entries
        ],
        dtype=np.float64,
    )
    offsets = np.asarray(
        [0.0 if joint.mimic_offset is None else joint.mimic_offset for joint in entries],
        dtype=np.float64,
    )
    return MimicJointCouplingPlan(followers, leaders, multipliers, offsets)


def _velocity_limit_plan(
    parsed: _ParsedURDF, joint_ids: RobotNameIDMap, /
) -> JointVelocityLimitPlan | None:
    entries = tuple(
        joint
        for joint in parsed.joints
        if joint.kind in ("revolute", "continuous", "prismatic")
        and joint.velocity is not None
    )
    if not entries:
        return None
    velocities = np.asarray([joint.velocity for joint in entries], dtype=np.float64)
    return JointVelocityLimitPlan(
        np.asarray([joint_ids.id_for_name(joint.name) for joint in entries], np.int64),
        -velocities,
        velocities,
    )


def _stop_plan(
    parsed: _ParsedURDF,
    joint_ids: RobotNameIDMap,
    policy: URDFJointStopPolicy,
    /,
) -> ReducedJointStopPlan | None:
    match policy:
        case "evidence-only":
            return None
        case "native-unilateral-stops":
            limited = tuple(
                joint
                for joint in parsed.joints
                if joint.lower is not None and joint.upper is not None
            )
            if not limited:
                return None
            return ReducedJointStopPlan(
                np.asarray(
                    [joint_ids.id_for_name(joint.name) for joint in limited], np.int64
                ),
                np.asarray([joint.lower for joint in limited], dtype=np.float64),
                np.asarray([joint.upper for joint in limited], dtype=np.float64),
            )
        case unknown:
            assert_never(unknown)


def _collision_components(
    policy: URDFCollisionPolicy | None,
    parsed: _ParsedURDF,
    link_ids: RobotNameIDMap,
    /,
) -> tuple[
    RobotCollisionGeometryPlan | None,
    tuple[URDFCollisionEvidence, ...],
    tuple[str, ...],
]:
    if policy is None:
        return None, (), ()
    known = frozenset(link_ids.names)
    materials = dict(policy.link_materials)
    referenced = set(materials) | {
        link for pair in policy.excluded_link_pairs for link in pair
    }
    unknown = sorted(referenced - known)
    if unknown:
        raise ValueError(f"URDF collision policy names unknown links {unknown!r}.")
    records = sorted(
        (
            (f"{link.name}/collision/{collision.index}", link, collision)
            for link in parsed.links
            for collision in link.collisions
        ),
        key=lambda item: item[0],
    )
    missing = sorted({link.name for _, link, _ in records} - set(materials))
    if missing:
        raise ValueError(f"URDF collision policy has no material for links {missing!r}.")
    if not records:
        # Unsupported shapes are already unwaivable losses; with no lowered
        # primitive there is no body-attached geometry to execute.
        return None, (), ()
    names = RobotNameIDMap(tuple(name for name, _, _ in records))
    kinds = tuple(collision.kind for _, _, collision in records)
    centers = np.asarray(
        [collision.xyz - link.inertial_xyz for _, link, collision in records],
        dtype=np.float64,
    ).reshape((-1, 3))
    quaternions = [
        _quaternion_from_rotation(_rotation_from_rpy(collision.rpy))
        for _, _, collision in records
    ]
    needs_orientations = any(
        collision.kind != ArticulatedPrimitiveKind.SPHERE
        or bool(np.any(collision.rpy != 0.0))
        for _, _, collision in records
    )
    local_orientations = (
        np.asarray(quaternions, dtype=np.float64).reshape((-1, 4))
        if needs_orientations
        else None
    )
    cores_seq = tuple(collision.convex_core for _, _, collision in records)
    convex_cores = cores_seq if any(core is not None for core in cores_seq) else None
    subgrid_sdfs: list[PreparedQuantizedSubgridSDF] = []
    sdf_indices: list[int] = []
    for _, _, collision in records:
        if collision.subgrid_sdf is not None:
            sdf_indices.append(len(subgrid_sdfs))
            subgrid_sdfs.append(collision.subgrid_sdf)
        else:
            sdf_indices.append(-1)
    excluded = set(policy.excluded_link_pairs)
    if policy.exclude_jointed_links:
        excluded |= {
            (min(joint.parent, joint.child), max(joint.parent, joint.child))
            for joint in parsed.joints
        }
    pairs = sorted(excluded)
    planes = policy.planes
    plan = RobotCollisionGeometryPlan(
        names,
        kinds,
        np.asarray([link_ids.id_for_name(link.name) for _, link, _ in records], np.int64),
        centers,
        centers,
        np.asarray([collision.radius for _, _, collision in records], np.float64),
        np.asarray([materials[link.name] for _, link, _ in records], np.int64),
        materials=policy.materials,
        plane_names=RobotNameIDMap(tuple(plane.name for plane in planes)),
        plane_normals=np.asarray(
            [plane.normal for plane in planes], dtype=np.float64
        ).reshape((-1, 3)),
        plane_offsets=np.asarray([plane.offset for plane in planes], dtype=np.float64),
        plane_material_ids=np.asarray(
            [plane.material_id for plane in planes], dtype=np.int64
        ),
        excluded_body_pairs=np.asarray(
            [
                [link_ids.id_for_name(first), link_ids.id_for_name(second)]
                for first, second in pairs
            ],
            dtype=np.int64,
        ).reshape((-1, 2)),
        local_orientations=local_orientations,
        convex_cores=convex_cores,
        subgrid_sdfs=tuple(subgrid_sdfs),
        primitive_sdf_indices=(
            None if not subgrid_sdfs else np.asarray(sdf_indices, dtype=np.int64)
        ),
    )
    evidence = tuple(
        URDFCollisionEvidence(
            name,
            int(names.id_for_name(name)),
            link.name,
            collision.index,
            collision.source_name,
            collision.radius,
            _tuple3(collision.xyz),
            _tuple3(collision.rpy),
            _tuple3(collision.xyz - link.inertial_xyz),
            materials[link.name],
            shape_kind=collision.kind,
            local_orientation_wxyz=_tuple4(quat),
            box_size_m=collision.box_size,
            cylinder_length_m=collision.cylinder_length,
            mesh_filename=collision.mesh_filename,
        )
        for (name, link, collision), quat in zip(records, quaternions, strict=True)
    )
    policy_waived = tuple(
        collision.policy_waived_loss_path
        for _, _, collision in records
        if collision.policy_waived_loss_path is not None
    )
    return plan, evidence, policy_waived


def _validated_actuator_rotor_inertias(
    actuator_rotor_inertias: Mapping[str, float] | None,
    known_actuators: set[str],
    /,
) -> dict[str, float]:
    if actuator_rotor_inertias is None:
        return {}
    inertias: dict[str, float] = {}
    for name, value in actuator_rotor_inertias.items():
        key = str(name)
        if not key:
            raise ValueError("actuator_rotor_inertias keys must be non-empty strings.")
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"Rotor inertia for actuator {key!r} must be a real float, not bool."
            )
        inertia = float(value)
        if not isfinite(inertia) or inertia < 0.0:
            raise ValueError(
                f"Rotor inertia for actuator {key!r} must be finite and nonnegative."
            )
        inertias[key] = inertia
    unknown = sorted(set(inertias) - known_actuators)
    if unknown:
        raise ValueError(
            f"actuator_rotor_inertias names unknown transmission actuators {unknown!r}."
        )
    return inertias


def _transmission_components(
    parsed: _ParsedURDF,
    joint_ids: RobotNameIDMap,
    transmission_policy: URDFTransmissionPolicy,
    actuator_rotor_inertias: Mapping[str, float] | None,
    /,
) -> tuple[tuple[URDFTransmissionEvidence, ...], JointArmaturePlan | None]:
    match transmission_policy:
        case "drop":
            if actuator_rotor_inertias is not None:
                raise ValueError(
                    "actuator_rotor_inertias requires transmissions='parse'."
                )
            return (), None
        case "parse":
            known_actuators = {tx.actuator for tx in parsed.transmissions}
            inertias = _validated_actuator_rotor_inertias(
                actuator_rotor_inertias, known_actuators
            )
            evidence: list[URDFTransmissionEvidence] = []
            armature_entries: list[tuple[int, float]] = []
            for tx in parsed.transmissions:
                rotor_inertia = inertias.get(tx.actuator, 0.0)
                reflected = (
                    tx.mechanical_reduction * tx.mechanical_reduction
                ) * rotor_inertia
                evidence.append(
                    URDFTransmissionEvidence(
                        tx.name,
                        tx.transmission_type,
                        tx.joint,
                        tx.actuator,
                        tx.mechanical_reduction,
                        rotor_inertia,
                        reflected,
                    )
                )
                if reflected > 0.0:
                    armature_entries.append(
                        (int(joint_ids.id_for_name(tx.joint)), reflected)
                    )
            if not armature_entries:
                return tuple(evidence), None
            armature_entries.sort(key=lambda item: item[0])
            plan = JointArmaturePlan(
                np.asarray([item[1] for item in armature_entries], dtype=np.float64),
                joint_ids=np.asarray(
                    [item[0] for item in armature_entries], dtype=np.int64
                ),
            )
            return tuple(evidence), plan
        case unknown:
            assert_never(unknown)


def _requirements_and_capabilities(
    *,
    root_motion: ArticulationRootMotion,
    d6_joints: bool,
    mimics: bool,
    joint_friction: bool,
    velocity_limits: bool,
    motors: bool,
    stops: bool,
    collision: bool,
    armature: bool,
) -> tuple[tuple[AdapterRequirement, ...], tuple[AdapterCapability, ...]]:
    capabilities = list(_URDF_BASE_CAPABILITIES)
    match root_motion:
        case "fixed":
            capabilities.append(_FIXED_ROOT_CAPABILITY)
        case "free":
            capabilities.append(_FLOATING_ROOT_CAPABILITY)
        case unknown:
            assert_never(unknown)
    optional = (
        (d6_joints, _D6_CAPABILITY),
        (mimics, _MIMIC_CAPABILITY),
        (joint_friction, _FRICTION_CAPABILITY),
        (velocity_limits, _VELOCITY_LIMIT_CAPABILITY),
        (motors, _ACTUATION_CAPABILITY),
        (stops, _STOP_CAPABILITY),
        (collision, _COLLISION_CAPABILITY),
        (armature, _ARMATURE_CAPABILITY),
    )
    capabilities.extend(cap for present, cap in optional if present)
    requirements = tuple(
        AdapterRequirement(capability.semantic_id) for capability in capabilities
    )
    return requirements, tuple(capabilities)


def _build_link_kinematics_and_evidence(
    parsed: _ParsedURDF,
    frames: Mapping[str, tuple[np.ndarray, np.ndarray]],
    link_id: Mapping[str, int],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[URDFLinkEvidence, ...]]:
    count = len(parsed.links)
    masses = np.asarray([link.mass for link in parsed.links], dtype=np.float64)
    inertias = np.stack([link.inertia_body for link in parsed.links], axis=0)
    positions = np.empty((count, 3), dtype=np.float64)
    orientations = np.empty((count, 4), dtype=np.float64)
    link_evidence: list[URDFLinkEvidence] = []
    for index, link in enumerate(parsed.links):
        link_position, link_rotation = frames[link.name]
        body_position = link_position + link_rotation @ link.inertial_xyz
        quaternion = _quaternion_from_rotation(link_rotation)
        positions[index] = body_position
        orientations[index] = quaternion
        link_evidence.append(
            URDFLinkEvidence(
                link.name,
                link_id[link.name],
                link.mass,
                _tuple3(link.inertial_xyz),
                _tuple3(-link.inertial_xyz),
                _tuple3(link.inertial_rpy),
                tuple(float(value) for value in link.inertia_inertial.reshape((-1,))),
                tuple(float(value) for value in link.inertia_body.reshape((-1,))),
                _tuple3(link_position),
                _tuple3(body_position),
                _tuple4(quaternion),
            )
        )
    return masses, inertias, positions, orientations, tuple(link_evidence)


def _build_joint_evidence(
    parsed: _ParsedURDF,
    frames: Mapping[str, tuple[np.ndarray, np.ndarray]],
    link_id: Mapping[str, int],
    joint_id: Mapping[str, int],
    /,
) -> tuple[URDFJointEvidence, ...]:
    joint_evidence: list[URDFJointEvidence] = []
    for joint in parsed.joints:
        anchor, joint_rotation = frames[joint.child]
        axis = joint_rotation @ joint.axis
        joint_evidence.append(
            URDFJointEvidence(
                joint.name,
                joint_id[joint.name],
                joint.kind,
                joint.parent,
                link_id[joint.parent],
                joint.child,
                link_id[joint.child],
                _tuple3(joint.origin_xyz),
                _tuple3(joint.origin_rpy),
                _tuple3(anchor),
                _tuple3(joint.axis),
                _tuple3(axis),
                joint.lower,
                joint.upper,
                joint.effort,
                joint.velocity,
                joint.damping,
                joint.friction,
                joint.mimic_joint,
                joint.mimic_multiplier,
                joint.mimic_offset,
            )
        )
    return tuple(joint_evidence)


def _build_urdf_report(
    *,
    status: AdapterStatus,
    source_id: str,
    target_id: str,
    root_policy: _URDFRootPolicy,
    root_motion: ArticulationRootMotion,
    joint_stop_policy: URDFJointStopPolicy,
    transmission_policy: URDFTransmissionPolicy,
    collision: RobotCollisionGeometryPlan | None,
    losses: tuple[AdapterLoss, ...],
    requirements: tuple[AdapterRequirement, ...],
    capabilities: tuple[AdapterCapability, ...],
    applied_waivers: tuple[AdapterWaiver, ...],
) -> AdapterReport:
    target_qualifiers = {
        "base": "fixed" if root_motion == "fixed" else "floating",
        "body-frame": "center-of-mass",
        "coordinates": "SI",
        "joint-stops": joint_stop_policy,
    }
    if transmission_policy == "parse":
        target_qualifiers["transmissions"] = "parse"
    if collision is not None:
        target_qualifiers["contact-law"] = collision.contact_law
    return AdapterReport(
        status,
        "URDF 1.0",
        "phydrax-native-robot-model",
        source_id=source_id,
        target_id=target_id,
        stage="host-import",
        source_profile=AdapterFormatProfile(
            "URDF 1.0",
            qualifiers={
                "execution": "host-only",
                "length": "m",
                "mass": "kg",
                "time": "s",
            },
        ),
        target_profile=AdapterFormatProfile(
            "phydrax-native-robot-model", qualifiers=target_qualifiers
        ),
        coordinate_mapping=(
            "URDF parent-link joint origin -> zero-configuration world anchor",
            "URDF joint-frame axis -> zero-configuration world reference axis",
            "URDF joint position -> native lifted coordinate (zero at the URDF origin)",
            "URDF planar joint -> D6(translation_mask=(True, True, False), rotation_mode='axial-1') with local z aligned to axis",
            "URDF floating joint -> D6(translation_mask=(True, True, True), rotation_mode='spherical')",
            "URDF link origin -> COM-centered body position with the link frame "
            "retained as a named native frame",
            "URDF inertial-frame tensor -> body-frame tensor by R_link_inertial I R_link_inertial^T",
            "URDF roll-pitch-yaw -> scalar-first unit quaternion",
            "URDF collision sphere origin -> COM body-frame center (origin - inertial origin)",
        ),
        preserved_fields=(
            "robot and link/joint names",
            "oriented connected tree topology",
            "link masses and COM positions",
            "link inertial-frame rotations and tensors",
            "link frames",
            "fixed, revolute, continuous, prismatic, planar, and floating joint kinematics",
            "joint position, effort, and velocity limits",
            "joint viscous damping and dry friction (executed)",
            "affine mimic joint couplings",
            "zero-configuration reference kinematics",
        ),
        assumptions=(
            "URDF linear dimensions are meters",
            "URDF masses are kilograms",
            "URDF angles are radians",
            "URDF inertia components are kg*m^2 about the link COM",
            "URDF damping is linear viscous joint damping",
            "URDF friction is dry Coulomb joint friction",
            f"the caller explicitly selected {root_policy} root attachment",
            f"the caller explicitly selected {joint_stop_policy} for position limits",
            "motors and contact materials are explicit caller declarations, not URDF semantics",
            "external macros, includes, resources, networks, and plugins are rejected",
        ),
        losses=losses,
        requirements=requirements,
        capabilities=capabilities,
        waivers=applied_waivers,
    )


def _build_urdf_frame_plan(
    parsed: _ParsedURDF, link_ids: RobotNameIDMap, /
) -> RobotFramePlan:
    # URDF body axes are the link axes, so the link frame sits at minus the
    # inertial origin in the COM-centered body frame.
    return RobotFramePlan(
        link_ids,
        np.asarray(link_ids.ids, dtype=np.int64),
        np.stack([-link.inertial_xyz for link in parsed.links], axis=0),
        np.tile(
            np.asarray(_IDENTITY_ORIENTATION, dtype=np.float64),
            (len(parsed.links), 1),
        ),
    )


def _finalize_urdf_adaptation(
    *,
    parsed: _ParsedURDF,
    model: NativeRobotModel,
    evidence: URDFFormatEvidence,
    source_id: str,
    root_policy: _URDFRootPolicy,
    root_motion: ArticulationRootMotion,
    joint_stop_policy: URDFJointStopPolicy,
    transmission_policy: URDFTransmissionPolicy,
    collision: RobotCollisionGeometryPlan | None,
    collision_requested: bool,
    applied_waivers: tuple[AdapterWaiver, ...],
) -> RobotAdaptation[URDFFormatEvidence]:
    requirements, capabilities = _requirements_and_capabilities(
        root_motion=root_motion,
        d6_joints=any(joint.kind in ("floating", "planar") for joint in parsed.joints),
        mimics=model.mimics is not None,
        joint_friction=model.joint_friction is not None,
        velocity_limits=model.velocity_limits is not None,
        motors=model.motors is not None,
        stops=joint_stop_policy == "native-unilateral-stops",
        collision=collision_requested,
        armature=model.armature is not None,
    )
    negotiation = negotiate_adapter(
        requirements, capabilities, losses=parsed.losses, waivers=applied_waivers
    )
    report = _build_urdf_report(
        status=negotiation.status,
        source_id=source_id,
        target_id=model.model_id,
        root_policy=root_policy,
        root_motion=root_motion,
        joint_stop_policy=joint_stop_policy,
        transmission_policy=transmission_policy,
        collision=collision,
        losses=parsed.losses,
        requirements=requirements,
        capabilities=capabilities,
        applied_waivers=applied_waivers,
    )
    if not negotiation.valid:
        raise URDFImportError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "URDF input contains an unwaived or unwaivable semantic loss or a stale waiver.",
            report=report,
            evidence=evidence,
        )
    if not report.valid:
        raise URDFImportError(
            report.status,
            "URDF adapter negotiation did not produce a valid conversion.",
            report=report,
            evidence=evidence,
        )
    return RobotAdaptation(model, report, evidence)


def _adapt(
    parsed: _ParsedURDF,
    source_id: str,
    resource: BoundedResource,
    root_policy: _URDFRootPolicy,
    root_motion: ArticulationRootMotion,
    joint_stop_policy: URDFJointStopPolicy,
    transmission_policy: URDFTransmissionPolicy,
    actuator_rotor_inertias: Mapping[str, float] | None,
    motors: Sequence[URDFJointMotor],
    collision_policy: URDFCollisionPolicy | None,
    waivers: Sequence[AdapterWaiver],
    waived_loss_paths: Sequence[str],
    /,
) -> RobotAdaptation[URDFFormatEvidence]:
    link_ids = RobotNameIDMap(tuple(link.name for link in parsed.links))
    joint_ids = RobotNameIDMap(tuple(joint.name for joint in parsed.joints))
    link_id = {name: int(identifier) for name, identifier in link_ids.name_to_id}
    joint_id = {name: int(identifier) for name, identifier in joint_ids.name_to_id}
    frames = _world_link_frames(parsed)
    masses, inertias, positions, orientations, link_evidence = (
        _build_link_kinematics_and_evidence(parsed, frames, link_id)
    )
    joint_evidence = _build_joint_evidence(parsed, frames, link_id, joint_id)
    tree_joints = _lower_tree_joints(parsed, frames)
    frame_plan = _build_urdf_frame_plan(parsed, link_ids)
    actuator_names, motor_plan, mapped_motors = _motor_components(
        motors, parsed, joint_ids
    )
    collision, collision_evidence, policy_waived_paths = _collision_components(
        collision_policy, parsed, link_ids
    )
    transmission_evidence, armature_plan = _transmission_components(
        parsed, joint_ids, transmission_policy, actuator_rotor_inertias
    )
    model = lower_native_robot_tree(
        parsed.robot_name,
        link_ids,
        masses,
        inertias,
        positions,
        orientations,
        parsed.root_link,
        tree_joints,
        DimensionalScaleContract.si(),
        frame_plan,
        root_motion=root_motion,
        actuator_names=actuator_names,
        motors=motor_plan,
        damping=_damping_plan(parsed, joint_ids),
        stops=_stop_plan(parsed, joint_ids, joint_stop_policy),
        collision=collision,
        mimics=_mimic_plan(parsed, joint_ids),
        armature=armature_plan,
        joint_friction=_friction_plan(parsed, joint_ids),
        velocity_limits=_velocity_limit_plan(parsed, joint_ids),
    )
    explicit_waiver_ids = {item.loss_id for item in waivers}
    loss_by_path = {loss.path: loss for loss in parsed.losses}
    extra_paths = tuple(
        path
        for path in policy_waived_paths
        if path not in waived_loss_paths
        and path in loss_by_path
        and loss_by_path[path].loss_id not in explicit_waiver_ids
    )
    applied_waivers = _waivers_for_losses(
        parsed.losses, waivers, (*waived_loss_paths, *extra_paths)
    )
    evidence = URDFFormatEvidence(
        parsed.robot_name,
        resource,
        root_policy,
        joint_stop_policy,
        parsed.root_link,
        link_ids,
        joint_ids,
        link_evidence,
        joint_evidence,
        collision_evidence,
        mapped_motors,
        tuple(loss.path for loss in parsed.losses),
        source_id,
        model.model_id,
        transmission_policy=transmission_policy,
        transmissions=transmission_evidence,
    )
    return _finalize_urdf_adaptation(
        parsed=parsed,
        model=model,
        evidence=evidence,
        source_id=source_id,
        root_policy=root_policy,
        root_motion=root_motion,
        joint_stop_policy=joint_stop_policy,
        transmission_policy=transmission_policy,
        collision=collision,
        collision_requested=collision_policy is not None,
        applied_waivers=applied_waivers,
    )


def _adapt_resource(
    resource: BoundedResource,
    root_policy: _URDFRootPolicy,
    joint_stop_policy: URDFJointStopPolicy,
    transmission_policy: URDFTransmissionPolicy,
    actuator_rotor_inertias: Mapping[str, float] | None,
    motors: Sequence[URDFJointMotor],
    collision: URDFCollisionPolicy | None,
    waivers: Sequence[AdapterWaiver],
    waived_loss_paths: Sequence[str],
    /,
    *,
    mesh_root: Path | None = None,
    source_dir: Path | None = None,
) -> RobotAdaptation[URDFFormatEvidence]:
    if collision is not None and not isinstance(collision, URDFCollisionPolicy):
        raise TypeError("collision must be a URDFCollisionPolicy or None.")
    root, _, depth, nodes, attributes = _validated_xml(resource)
    collision_context = (
        None
        if collision is None
        else _CollisionParseContext(
            collision,
            mesh_root,
            source_dir,
            resource.manifest.limits,
        )
    )
    parsed = _parse_tree(
        root,
        resource.manifest.limits.max_losses,
        collision_context,
        transmission_policy,
    )
    try:
        accounted = account_bounded_resource(
            resource,
            depth=depth,
            nodes=nodes,
            attributes=attributes,
            losses=len(parsed.losses),
        )
    except ResourceReadError as error:
        _resource_failure(error)
    match root_policy:
        case "reject_unpinned":
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                "URDF does not encode a world attachment for its root link; reject_unpinned forbids synthesizing one.",
            )
        case "fixed_world":
            root_motion: ArticulationRootMotion = "fixed"
        case "floating":
            root_motion = "free"
        case unknown:
            assert_never(unknown)
    source_id = canonical_fingerprint(
        {
            "kind": "urdf-source",
            "format": "URDF 1.0",
            "size_bytes": accounted.manifest.size_bytes,
            "content_sha256": accounted.manifest.content_sha256,
        }
    )
    return _adapt(
        parsed,
        source_id,
        accounted,
        root_policy,
        root_motion,
        joint_stop_policy,
        transmission_policy,
        actuator_rotor_inertias,
        motors,
        collision,
        waivers,
        waived_loss_paths,
    )


def parse_urdf_text(
    text: str,
    /,
    *,
    root_policy: _URDFRootPolicy,
    joint_stops: URDFJointStopPolicy = "evidence-only",
    transmissions: URDFTransmissionPolicy = "drop",
    actuator_rotor_inertias: Mapping[str, float] | None = None,
    motors: Sequence[URDFJointMotor] = (),
    collision: URDFCollisionPolicy | None = None,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    max_depth: int = _DEFAULT_MAX_DEPTH,
    max_nodes: int = _DEFAULT_MAX_NODES,
    max_attributes: int = _DEFAULT_MAX_ATTRIBUTES,
    max_losses: int = _DEFAULT_MAX_LOSSES,
    waivers: Sequence[AdapterWaiver] = (),
    waived_loss_paths: Sequence[str] = (),
) -> RobotAdaptation[URDFFormatEvidence]:
    """Lower bounded URDF text into a native robot model.

    ``root_policy`` is the required root interpretation. URDF damping is
    executed; position limits become native unilateral stops only under
    ``joint_stops="native-unilateral-stops"``; ``<SimpleTransmission>``
    elements are parsed into reflected rotor armature ``N^2 I_rotor`` under
    ``transmissions="parse"`` with optional ``actuator_rotor_inertias``;
    motors exist only for explicit ``motors`` mappings; sphere collisions are
    lowered only under an explicit ``collision`` policy.
    """

    policy = _root_policy(root_policy)
    stop_policy = parse(joint_stops, URDFJointStopPolicy, "joint_stops")
    tx_policy = parse(transmissions, URDFTransmissionPolicy, "transmissions")
    if not isinstance(text, str):
        raise TypeError("URDF text must be a string.")
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as error:
        raise URDFImportError(
            AdapterStatus.MALFORMED_SOURCE,
            "URDF text must be valid Unicode encodable as UTF-8.",
        ) from error
    limits = _resource_limits(max_bytes, max_depth, max_nodes, max_attributes, max_losses)
    try:
        resource = bounded_resource_from_bytes(data, limits=limits)
    except ResourceReadError as error:
        _resource_failure(error)
    return _adapt_resource(
        resource,
        policy,
        stop_policy,
        tx_policy,
        actuator_rotor_inertias,
        motors,
        collision,
        waivers,
        waived_loss_paths,
    )


def parse_urdf_file(
    path: str | Path,
    /,
    *,
    allowed_root: str | Path,
    root_policy: _URDFRootPolicy,
    joint_stops: URDFJointStopPolicy = "evidence-only",
    transmissions: URDFTransmissionPolicy = "drop",
    actuator_rotor_inertias: Mapping[str, float] | None = None,
    motors: Sequence[URDFJointMotor] = (),
    collision: URDFCollisionPolicy | None = None,
    max_bytes: int = _DEFAULT_MAX_BYTES,
    max_depth: int = _DEFAULT_MAX_DEPTH,
    max_nodes: int = _DEFAULT_MAX_NODES,
    max_attributes: int = _DEFAULT_MAX_ATTRIBUTES,
    max_losses: int = _DEFAULT_MAX_LOSSES,
    waivers: Sequence[AdapterWaiver] = (),
    waived_loss_paths: Sequence[str] = (),
) -> RobotAdaptation[URDFFormatEvidence]:
    """Descriptor-read one bounded UTF-8 URDF and lower it like `parse_urdf_text`."""

    policy = _root_policy(root_policy)
    stop_policy = parse(joint_stops, URDFJointStopPolicy, "joint_stops")
    tx_policy = parse(transmissions, URDFTransmissionPolicy, "transmissions")
    limits = _resource_limits(max_bytes, max_depth, max_nodes, max_attributes, max_losses)
    try:
        resource = read_bounded_resource(
            path,
            trusted_root=allowed_root,
            limits=limits,
        )
    except ResourceReadError as error:
        _resource_failure(error)
    return _adapt_resource(
        resource,
        policy,
        stop_policy,
        tx_policy,
        actuator_rotor_inertias,
        motors,
        collision,
        waivers,
        waived_loss_paths,
        mesh_root=Path(allowed_root),
        source_dir=Path(path).parent,
    )


__all__ = [
    "URDFCollisionEvidence",
    "URDFCollisionPolicy",
    "URDFFormatEvidence",
    "URDFImportError",
    "URDFJointEvidence",
    "URDFJointMotor",
    "URDFJointStopPolicy",
    "URDFLinkEvidence",
    "URDFMeshCollisionPolicy",
    "URDFStaticPlane",
    "URDFTransmissionEvidence",
    "URDFTransmissionPolicy",
    "parse_urdf_file",
    "parse_urdf_text",
]
