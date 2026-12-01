#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded-security bidirectional OpenUSD Physics interchange adapter.

Implements two-tier OpenUSD Physics (``UsdPhysics``, ``OmniPhysicsDeformable``,
and selected ``PhysxSchema``) interchange:

* **Tier 1 (zero-dependency built-in `.usda`)**: bounded, fail-closed ASCII
  lexer, recursive-descent parser, canonical deterministic serializer, and
  semantic lowering into ``NativeRobotModel`` and XPBD/FEM deformable plans.
* **Tier 2 (optional binary `.usdc` / `.usd` via `pxr`)**: capability-gated
  through ``probe_backend`` / ``import_backend_module`` without importing
  ``pxr`` at module load time or retaining ``pxr.Usd.Stage`` handles past the
  read/write boundary.

All file reads flow through ``read_bounded_resource`` with explicit
``trusted_root`` confinement (refusing external path traversal and symlinks
outside ``trusted_root``); all file writes flow through ``publish_bytes``
returning a durable ``PublicationReceipt``.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import (
    Any,
    assert_never,
    final,
    get_args,
    Literal,
    Never,
    Protocol,
    runtime_checkable,
)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.spatial import ConvexHull, QhullError

from .._external_resource import (
    account_bounded_resource,
    bounded_resource_from_bytes,
    BoundedResource,
    read_bounded_resource,
    ResourceLimits,
    ResourceManifest,
    ResourceReadError,
)
from .._fingerprint import canonical_fingerprint
from .._physical import DimensionalScaleContract
from .._publication import PublicationMode, PublicationReceipt, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..applications.robotics._fixed_body_route import FixedBodyRoutePlan
from ..applications.robotics._native_model import (
    AbstractRobotSourceEvidence,
    NativeRobotModel,
    RobotAdaptation,
    RobotCollisionGeometryPlan,
    RobotContactMaterialTable,
    RobotFramePlan,
    RobotNameIDMap,
)
from ..applications.solid_mechanics._xpbd_deformables import (
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
)
from ..backends._availability import import_backend_module, probe_backend
from ..backends._types import (
    BackendAvailability,
    BackendCapabilities,
    BackendUnavailableError,
)
from ..discretization.contact._articulated_geometry import ArticulatedPrimitiveKind
from ..discretization.contact._element_filter import (
    ANY_BODY_ID,
    DeformableElementFilterPlan,
    ElementExclusionRule,
    ElementFilterTargetKind,
)
from ..discretization.fem._deformable_skinning import (
    SurfaceSkinningPlan,
    TetrahedralSkinningPlan,
)
from ..discretization.fem._rigid_coupling import (
    DeformableAttachmentAnchorSpec,
    UnifiedDeformableAttachmentPlan,
)
from ..discretization.particle._articulated_kinematics import ArticulationRootMotion
from ..discretization.particle._articulated_multidof_laws import (
    AngularLimitKind,
    D6JointLimitPlan,
    JointDriveMode,
    JointDrivePerformanceEnvelope,
    MultiDOFDriveKind,
    MultiDOFJointDampingPlan,
    MultiDOFJointDrivePlan,
    MultiDOFJointFrictionPlan,
    MultiDOFVelocityLimitPlan,
    SwingConeLimitPlan,
    SwingPyramidLimitPlan,
)
from ..discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
)
from ..discretization.particle._core import ParticleSetPlan
from ..discretization.particle._reduced_articulation import ReducedArticulationPlan
from ..discretization.particle._rigid_body import (
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from ..discretization.particle._rigid_joint_laws import (
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointFrictionPlan,
    ScalarJointDampingPlan,
)
from ..discretization.particle._rigid_joints import (
    BallJointSetPlan,
    D6JointSetPlan,
    D6RotationMode,
    DistanceJointSetPlan,
    FixedJointSetPlan,
    HingeJointSetPlan,
    MimicJointCouplingPlan,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)
from ..discretization.particle._rigid_unilateral import (
    JointVelocityLimitPlan,
    ReducedJointStopPlan,
)
from ..discretization.spatial._sdf_subgrid import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
    SDFSubgridQuantization,
)
from ..geometry._convex_core import ConvexCoreParameters
from ..geometry.simplicial._bvh import TriangleBVH
from ..geometry.simplicial._mesh import TriangleMesh
from ..typing import checked, parse
from ._report import (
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
    require_lossless,
)


# ---------------------------------------------------------------------------
# Closed selectors, constants, capabilities, and optional pxr backend probe.
# ---------------------------------------------------------------------------

type UsdPhysicsFormatKind = Literal["usda", "usdc", "usd"]
type UsdPhysicsUpAxis = Literal["X", "Y", "Z"]
type UsdPhysicsMeshCollisionPolicy = Literal["reject", "convex-hull", "subgrid-sdf"]
type UsdPhysicsColliderKind = Literal[
    "sphere", "capsule", "cube", "cylinder", "cone", "mesh"
]
type UsdPhysicsJointKind = Literal[
    "fixed", "revolute", "prismatic", "spherical", "distance", "d6"
]
type UsdPhysicsDriveType = Literal["force", "acceleration"]
type UsdPhysicsDeformableKind = Literal["volume-tet", "surface-cloth"]
type UsdPhysicsAttachmentKind = Literal[
    "vtx-tet", "vtx-tri", "vtx-xform", "tet-xform", "tri-xform", "vtx-vtx"
]
type UsdPhysicsTendonAttachmentRole = Literal["root", "intermediate", "leaf"]

_DEFAULT_MAX_BYTES: int = 16 * 1024 * 1024
_DEFAULT_MAX_DEPTH: int = 64
_DEFAULT_MAX_PRIMS: int = 100_000
_DEFAULT_MAX_ATTRIBUTES: int = 500_000
_DEFAULT_MAX_LOSSES: int = 4_096

DEFAULT_USD_PHYSICS_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=_DEFAULT_MAX_BYTES,
    max_depth=_DEFAULT_MAX_DEPTH,
    max_nodes=_DEFAULT_MAX_PRIMS,
    max_attributes=_DEFAULT_MAX_ATTRIBUTES,
    max_losses=_DEFAULT_MAX_LOSSES,
)

_USDC_MAGIC: bytes = b"PXR-USDC"
_IDENTITY_QUAT: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
_ZERO_VEC3: tuple[float, float, float] = (0.0, 0.0, 0.0)
_ONE_VEC3: tuple[float, float, float] = (1.0, 1.0, 1.0)
_UNIT_TOL: float = 1.0e-5
_D6_TRANSLATION_AXES: tuple[str, str, str] = ("transX", "transY", "transZ")
_D6_ROTATION_AXES: tuple[str, str, str] = ("rotX", "rotY", "rotZ")
_ANGULAR_DRIVE_AXES: frozenset[str] = frozenset(
    ("angular", "rotX", "rotY", "rotZ", "slerp", "swing", "twist")
)

USD_PXR_BACKEND_CAPABILITIES: BackendCapabilities = BackendCapabilities(
    backend="pxr-usd",
    problem_kinds=("usd-binary-read", "usd-binary-write"),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float32", "float64"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
)

_CAP_USD_SCENE = AdapterCapability("usd-physics.scene-ir")
_CAP_USD_ROBOT = AdapterCapability("usd-physics.native-robot")
_CAP_USD_COLLISION = AdapterCapability("usd-physics.collision-geometry")
_CAP_USD_DEFORMABLE = AdapterCapability("usd-physics.deformable-xpbd")
_CAP_USD_TENDON = AdapterCapability("usd-physics.tendons")
_CAP_USD_MIMIC = AdapterCapability("usd-physics.mimic-coupling")
_CAP_USD_ENVELOPE = AdapterCapability("usd-physics.drive-performance-envelope")

_CAP_ID_EXTENSION: str = AdapterCapability("usd-physics.unsupported-schema").capability_id
_CAP_ID_MESH_CONCAVITY: str = AdapterCapability(
    "usd-physics.nonconvex-mesh-concavity"
).capability_id
_CAP_ID_MESH_REJECTED: str = AdapterCapability(
    "usd-physics.mesh-collision-rejected"
).capability_id
_CAP_ID_DRIVE_ACCELERATION: str = AdapterCapability(
    "usd-physics.acceleration-drive-mode"
).capability_id
_CAP_ID_TIME_SAMPLES: str = AdapterCapability(
    "usd-physics.time-sampled-attributes"
).capability_id
_CAP_ID_FIXED_TENDON_FORCE_COEFF: str = AdapterCapability(
    "usd-physics.fixed-tendon-force-coefficient"
).capability_id
_CAP_ID_SPATIAL_TENDON_GEARING: str = AdapterCapability(
    "usd-physics.spatial-tendon-gearing"
).capability_id
_CAP_ID_STATIC_WORLD_COLLIDER: str = AdapterCapability(
    "usd-physics.static-world-collider"
).capability_id


def usd_pxr_availability() -> BackendAvailability:
    """Probe optional ``pxr.Usd`` availability without importing at module load."""
    return probe_backend(
        USD_PXR_BACKEND_CAPABILITIES,
        module="pxr.Usd",
        requirement="usd-core (pxr.Usd)",
        distributions=("usd-core",),
    )


# ---------------------------------------------------------------------------
# Error and Policy types.
# ---------------------------------------------------------------------------


class UsdPhysicsAdapterError(AdapterError):
    """Fail-closed USD Physics interchange error retaining report and evidence."""

    report: AdapterReport | None
    evidence: UsdPhysicsSourceEvidence | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
        evidence: UsdPhysicsSourceEvidence | None = None,
    ) -> None:
        self.report = report
        self.evidence = evidence
        super().__init__(status, message)


def _fail(status: AdapterStatus, message: str, /) -> Never:
    raise UsdPhysicsAdapterError(status, message)


def _resource_failure(error: ResourceReadError, /) -> Never:
    status = (
        AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
        if error.reason == "policy"
        else AdapterStatus.INCONSISTENT_SOURCE
        if error.reason == "inconsistent"
        else AdapterStatus.MALFORMED_SOURCE
    )
    raise UsdPhysicsAdapterError(status, str(error)) from error


def _resolve_resource_limits(
    resource_limits: ResourceLimits | None,
    max_bytes: int | None,
    max_depth: int | None,
    max_prims: int | None,
    max_attributes: int | None,
    max_losses: int | None,
    /,
) -> ResourceLimits:
    base = DEFAULT_USD_PHYSICS_LIMITS if resource_limits is None else resource_limits
    if not isinstance(base, ResourceLimits):
        raise TypeError("resource_limits must be a ResourceLimits or None.")
    return ResourceLimits(
        max_bytes=base.max_bytes if max_bytes is None else max_bytes,
        max_depth=base.max_depth if max_depth is None else max_depth,
        max_nodes=base.max_nodes if max_prims is None else max_prims,
        max_attributes=(
            base.max_attributes if max_attributes is None else max_attributes
        ),
        max_losses=base.max_losses if max_losses is None else max_losses,
    )


@final
class UsdPhysicsPolicy(StrictModule, NonTrainableState):
    """Immutable security, resource, lowering, and semantic-accounting policy."""

    resource_limits: ResourceLimits = eqx.field(static=True)
    trusted_root: str | None = eqx.field(static=True)
    mesh_collision_policy: UsdPhysicsMeshCollisionPolicy = eqx.field(static=True)
    subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = eqx.field(static=True)
    waivers: tuple[AdapterWaiver, ...] = eqx.field(static=True)
    require_lossless: bool = eqx.field(static=True)
    up_axis: UsdPhysicsUpAxis | None = eqx.field(static=True)
    meters_per_unit: float | None = eqx.field(static=True)
    allow_external_layers: bool = eqx.field(static=True)
    default_static_friction: float = eqx.field(static=True)
    default_dynamic_friction: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        resource_limits: ResourceLimits | None = None,
        max_bytes: int | None = None,
        max_depth: int | None = None,
        max_prims: int | None = None,
        max_attributes: int | None = None,
        max_losses: int | None = None,
        trusted_root: str | os.PathLike[str] | None = None,
        mesh_collision_policy: UsdPhysicsMeshCollisionPolicy = "convex-hull",
        subgrid_sdf_plan: QuantizedSubgridSDFPlan | None = None,
        waivers: Sequence[AdapterWaiver] = (),
        require_lossless: bool = False,
        up_axis: UsdPhysicsUpAxis | None = None,
        meters_per_unit: float | None = None,
        allow_external_layers: bool = True,
        default_static_friction: float = 0.5,
        default_dynamic_friction: float = 0.5,
    ) -> None:
        limits = _resolve_resource_limits(
            resource_limits, max_bytes, max_depth, max_prims, max_attributes, max_losses
        )
        mesh_policy = parse(
            mesh_collision_policy, UsdPhysicsMeshCollisionPolicy, "mesh_collision_policy"
        )
        if subgrid_sdf_plan is not None and not isinstance(
            subgrid_sdf_plan, QuantizedSubgridSDFPlan
        ):
            raise TypeError("subgrid_sdf_plan must be a QuantizedSubgridSDFPlan or None.")
        waivers_ = tuple(waivers)
        if not all(isinstance(w, AdapterWaiver) for w in waivers_):
            raise TypeError("waivers must contain AdapterWaiver values.")
        if not isinstance(require_lossless, bool):
            raise TypeError("require_lossless must be a bool.")
        if not isinstance(allow_external_layers, bool):
            raise TypeError("allow_external_layers must be a bool.")
        up_ = None if up_axis is None else parse(up_axis, UsdPhysicsUpAxis, "up_axis")
        mpu_: float | None = None
        if meters_per_unit is not None:
            mpu_ = _positive_finite_float(meters_per_unit, "meters_per_unit")
        mu_s = _nonnegative_finite_float(
            default_static_friction, "default_static_friction"
        )
        mu_d = _nonnegative_finite_float(
            default_dynamic_friction, "default_dynamic_friction"
        )
        if mu_d > mu_s:
            raise ValueError(
                "default_dynamic_friction must not exceed default_static_friction."
            )
        root_str: str | None = None
        if trusted_root is not None:
            raw_root = os.fspath(trusted_root)
            if not isinstance(raw_root, str):
                raise TypeError(
                    "trusted_root must be a string path, os.PathLike[str], or None."
                )
            if not raw_root.strip():
                raise ValueError("trusted_root must be a non-empty path or None.")
            root_str = str(Path(raw_root))
        self.resource_limits = limits
        self.trusted_root = root_str
        self.mesh_collision_policy = mesh_policy
        self.subgrid_sdf_plan = subgrid_sdf_plan
        self.waivers = tuple(sorted(waivers_, key=lambda item: item.waiver_id))
        self.require_lossless = require_lossless
        self.up_axis = up_
        self.meters_per_unit = mpu_
        self.allow_external_layers = allow_external_layers
        self.default_static_friction = mu_s
        self.default_dynamic_friction = mu_d
        self.policy_id = canonical_fingerprint(
            {
                "kind": "usd-physics-policy",
                "limits": [
                    limits.max_bytes,
                    limits.max_depth,
                    limits.max_nodes,
                    limits.max_attributes,
                    limits.max_losses,
                ],
                "trusted_root": root_str,
                "mesh_collision_policy": mesh_policy,
                "subgrid_sdf_plan": (
                    None if subgrid_sdf_plan is None else subgrid_sdf_plan.plan_id
                ),
                "waivers": [w.waiver_id for w in self.waivers],
                "require_lossless": require_lossless,
                "up_axis": up_,
                "meters_per_unit": mpu_,
                "allow_external_layers": allow_external_layers,
                "default_static_friction": mu_s,
                "default_dynamic_friction": mu_d,
            }
        )

    @property
    def max_bytes(self) -> int:
        return self.resource_limits.max_bytes

    @property
    def max_depth(self) -> int:
        return self.resource_limits.max_depth

    @property
    def max_prims(self) -> int:
        return self.resource_limits.max_nodes

    @property
    def max_attributes(self) -> int:
        return self.resource_limits.max_attributes

    @property
    def max_losses(self) -> int:
        return self.resource_limits.max_losses


# ---------------------------------------------------------------------------
# Numeric, quaternion, frame, and analytic primitive helpers.
# ---------------------------------------------------------------------------


def _finite_float(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _real_float_allow_inf(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if math.isnan(scalar):
        raise ValueError(f"{name} must not be NaN.")
    return scalar


def _positive_finite_float(value: object, name: str, /) -> float:
    scalar = _finite_float(value, name)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be strictly positive.")
    return scalar


def _nonnegative_finite_float(value: object, name: str, /) -> float:
    scalar = _finite_float(value, name)
    if scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return scalar


def _vec3_tuple(
    value: Sequence[float] | ArrayLike, name: str, /
) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _quat_tuple(
    value: Sequence[float] | ArrayLike, name: str, /
) -> tuple[float, float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 4-vector quaternion (w, x, y, z).")
    norm = float(np.linalg.norm(arr))
    if not norm > 0.0 or abs(norm - 1.0) > 1.0e-3:
        raise ValueError(f"{name} must be a unit quaternion.")
    unit = arr / norm
    if unit[0] < 0.0:
        unit = -unit
    return (float(unit[0]), float(unit[1]), float(unit[2]), float(unit[3]))


def _nonempty_str(value: str, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be non-empty.")
    return text


_RAD_PER_DEG: float = math.pi / 180.0


def _deg_to_rad(value: float, /) -> float:
    return float(value) * _RAD_PER_DEG


def _rad_to_deg(value: float, /) -> float:
    return float(value) / _RAD_PER_DEG


def _float_hex(value: float, /) -> str:
    return float.hex(float(value))


def _is_neg_inf(value: float, /) -> bool:
    return math.isinf(value) and value < 0.0


def _is_pos_inf(value: float, /) -> bool:
    return math.isinf(value) and value > 0.0


def _axis_unit_vector(axis: UsdPhysicsUpAxis, /) -> np.ndarray:
    match axis:
        case "X":
            return np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        case "Y":
            return np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        case "Z":
            return np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        case _ as unreachable:
            assert_never(unreachable)


def _default_gravity_direction(
    up_axis: UsdPhysicsUpAxis, /
) -> tuple[float, float, float]:
    match up_axis:
        case "X":
            return (-1.0, 0.0, 0.0)
        case "Y":
            return (0.0, -1.0, 0.0)
        case "Z":
            return (0.0, 0.0, -1.0)
        case _ as unreachable:
            assert_never(unreachable)


def _axial_and_radial_scale(
    scale: np.ndarray, axis: UsdPhysicsUpAxis, /
) -> tuple[float, float]:
    """Return ``(axial_scale, radial_scale)`` for an axis-aligned revolution shape."""
    abs_s = np.abs(scale)
    match axis:
        case "X":
            return float(abs_s[0]), float(max(abs_s[1], abs_s[2]))
        case "Y":
            return float(abs_s[1]), float(max(abs_s[0], abs_s[2]))
        case "Z":
            return float(abs_s[2]), float(max(abs_s[0], abs_s[1]))
        case _ as unreachable:
            assert_never(unreachable)


def _quat_to_rot(quat: Sequence[float] | np.ndarray, /) -> np.ndarray:
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _rot_to_quat(rot: np.ndarray, /) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = np.asarray(
            (
                0.25 * s,
                (rot[2, 1] - rot[1, 2]) / s,
                (rot[0, 2] - rot[2, 0]) / s,
                (rot[1, 0] - rot[0, 1]) / s,
            ),
            dtype=np.float64,
        )
    else:
        diag = int(np.argmax(np.diag(rot)))
        if diag == 0:
            s = 2.0 * math.sqrt(1.0 + float(rot[0, 0] - rot[1, 1] - rot[2, 2]))
            q = np.asarray(
                (
                    (rot[2, 1] - rot[1, 2]) / s,
                    0.25 * s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                ),
                dtype=np.float64,
            )
        elif diag == 1:
            s = 2.0 * math.sqrt(1.0 + float(rot[1, 1] - rot[0, 0] - rot[2, 2]))
            q = np.asarray(
                (
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    0.25 * s,
                    (rot[1, 2] + rot[2, 1]) / s,
                ),
                dtype=np.float64,
            )
        else:
            s = 2.0 * math.sqrt(1.0 + float(rot[2, 2] - rot[0, 0] - rot[1, 1]))
            q = np.asarray(
                (
                    (rot[1, 0] - rot[0, 1]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                    (rot[1, 2] + rot[2, 1]) / s,
                    0.25 * s,
                ),
                dtype=np.float64,
            )
    q = q / float(np.linalg.norm(q))
    return -q if q[0] < 0.0 else q


def _quat_mul(
    left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray, /
) -> np.ndarray:
    w1, x1, y1, z1 = (float(left[0]), float(left[1]), float(left[2]), float(left[3]))
    w2, x2, y2, z2 = (float(right[0]), float(right[1]), float(right[2]), float(right[3]))
    prod = np.asarray(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dtype=np.float64,
    )
    prod = prod / float(np.linalg.norm(prod))
    return -prod if prod[0] < 0.0 else prod


def _quat_conj(quat: Sequence[float] | np.ndarray, /) -> np.ndarray:
    return np.asarray((quat[0], -quat[1], -quat[2], -quat[3]), dtype=np.float64)


def _quat_from_z_to_axis(axis: UsdPhysicsUpAxis, /) -> np.ndarray:
    half = math.sqrt(0.5)
    match axis:
        case "Z":
            return np.asarray(_IDENTITY_QUAT, dtype=np.float64)
        case "X":
            return np.asarray((half, 0.0, half, 0.0), dtype=np.float64)
        case "Y":
            return np.asarray((half, -half, 0.0, 0.0), dtype=np.float64)
        case _ as unreachable:
            assert_never(unreachable)


def _rot_axis_angle(axis_idx: int, angle_rad: float, /) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    if axis_idx == 0:
        return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)
    if axis_idx == 1:
        return np.asarray(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)


def _analytic_shape_volume_and_inertia(
    kind: UsdPhysicsColliderKind | None,
    params: tuple[float, ...],
    axis: UsdPhysicsUpAxis,
    mass: float | None,
    density: float | None,
    /,
) -> tuple[float, np.ndarray]:
    """Compute exact (mass, 3x3 COM inertia) for analytic USD Geom primitives."""
    vol = _analytic_shape_volume(kind, params)
    resolved_mass = (
        mass
        if mass is not None
        else (density * vol if density is not None and vol > 0.0 else 1.0)
    )
    if resolved_mass <= 0.0:
        resolved_mass = 1.0
    diag = _analytic_shape_diagonal_inertia(kind, params, resolved_mass)
    rot_axis = _quat_to_rot(_quat_from_z_to_axis(axis))
    inertia = rot_axis @ np.diag(diag) @ rot_axis.T
    return resolved_mass, 0.5 * (inertia + inertia.T)


def _analytic_shape_volume(
    kind: UsdPhysicsColliderKind | None, params: tuple[float, ...], /
) -> float:
    if kind is None:
        return 1.0
    match kind:
        case "sphere":
            r = params[0] if params else 0.5
            return (4.0 / 3.0) * math.pi * (r**3)
        case "cube":
            sx, sy, sz = params if len(params) == 3 else (1.0, 1.0, 1.0)
            return sx * sy * sz
        case "capsule":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            return math.pi * r * r * (h + (4.0 / 3.0) * r)
        case "cylinder":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            return math.pi * r * r * h
        case "cone":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            return (1.0 / 3.0) * math.pi * r * r * h
        case "mesh":
            sx, sy, sz = params if len(params) == 3 else (1.0, 1.0, 1.0)
            return max(sx * sy * sz, 1.0e-9)
        case _ as unreachable:
            assert_never(unreachable)


def _analytic_shape_diagonal_inertia(
    kind: UsdPhysicsColliderKind | None, params: tuple[float, ...], mass: float, /
) -> np.ndarray:
    """Return Z-aligned principal moments ``(I_xx, I_yy, I_zz)`` for one primitive."""
    if kind is None:
        return np.asarray((mass, mass, mass), dtype=np.float64)
    match kind:
        case "sphere":
            r = params[0] if params else 0.5
            val = 0.4 * mass * r * r
            return np.asarray((val, val, val), dtype=np.float64)
        case "cube" | "mesh":
            sx, sy, sz = params if len(params) == 3 else (1.0, 1.0, 1.0)
            return np.asarray(
                (
                    (mass / 12.0) * (sy * sy + sz * sz),
                    (mass / 12.0) * (sx * sx + sz * sz),
                    (mass / 12.0) * (sx * sx + sy * sy),
                ),
                dtype=np.float64,
            )
        case "capsule":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            v_cyl = math.pi * r * r * h
            v_sph = (4.0 / 3.0) * math.pi * (r**3)
            m_cyl = mass * v_cyl / (v_cyl + v_sph)
            m_sph = mass - m_cyl
            i_z = 0.5 * m_cyl * r * r + 0.4 * m_sph * r * r
            i_xy = m_cyl * (0.25 * r * r + (1.0 / 12.0) * h * h) + m_sph * (
                0.4 * r * r + 0.25 * h * h + 0.375 * h * r
            )
            return np.asarray((i_xy, i_xy, i_z), dtype=np.float64)
        case "cylinder":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            i_z = 0.5 * mass * r * r
            i_xy = (mass / 12.0) * (3.0 * r * r + h * h)
            return np.asarray((i_xy, i_xy, i_z), dtype=np.float64)
        case "cone":
            r = params[0] if len(params) >= 1 else 0.5
            h = params[1] if len(params) >= 2 else 1.0
            i_z = 0.3 * mass * r * r
            i_xy = 0.15 * mass * r * r + 0.0375 * mass * h * h
            return np.asarray((i_xy, i_xy, i_z), dtype=np.float64)
        case _ as unreachable:
            assert_never(unreachable)


def _cook_convex_hull(
    vertices: np.ndarray, faces: np.ndarray, path: str, /
) -> tuple[ConvexCoreParameters, float, bool]:
    if vertices.shape[0] < 4:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} mesh requires at least 4 non-coplanar vertices for convex hull.",
        )
    try:
        hull = ConvexHull(vertices)
    except (QhullError, ValueError) as error:
        raise UsdPhysicsAdapterError(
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
        if float(np.dot(np.cross(v1 - v0, v2 - v0), v0 - centroid)) < 0.0:
            i1, i2 = i2, i1
        hull_faces[row] = (i0, i1, i2)
    core = ConvexCoreParameters.polytope(hull_verts, hull_faces, cook_gauss_map=True)
    bound_radius = float(np.max(np.linalg.norm(hull_verts, axis=-1)))
    if not math.isfinite(bound_radius) or bound_radius <= 0.0:
        _fail(AdapterStatus.MALFORMED_SOURCE, f"{path} convex hull has zero extent.")
    is_convex = _check_mesh_convexity(vertices, faces, hull, hull_verts)
    return core, bound_radius, is_convex


def _check_mesh_convexity(
    vertices: np.ndarray,
    faces: np.ndarray,
    hull: ConvexHull,
    hull_verts: np.ndarray,
    /,
) -> bool:
    span = float(np.linalg.norm(np.max(hull_verts, axis=0) - np.min(hull_verts, axis=0)))
    tol = 1.0e-5 * max(1.0, span)
    equations = np.asarray(hull.equations, dtype=np.float64)
    signed = vertices @ equations[:, :3].T + equations[:, 3][None, :]
    if not bool(np.all(np.max(signed, axis=1) >= -tol)):
        return False
    if faces.shape[0] >= 4:
        tris = vertices[faces]
        signed_vol = float(np.sum(tris[:, 0] * np.cross(tris[:, 1], tris[:, 2])) / 6.0)
        hull_vol = float(hull.volume)
        if hull_vol > 0.0 and abs(signed_vol) < (1.0 - 1.0e-4) * hull_vol:
            return False
    return True


def _triangulate_polygons(
    face_vertex_counts: Sequence[int], face_vertex_indices: Sequence[int], path: str, /
) -> np.ndarray:
    triangles: list[tuple[int, int, int]] = []
    cursor = 0
    total = len(face_vertex_indices)
    for count in face_vertex_counts:
        n = int(count)
        if n < 3 or cursor + n > total:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"{path} faceVertexCounts/faceVertexIndices are malformed.",
            )
        poly = [int(face_vertex_indices[cursor + k]) for k in range(n)]
        cursor += n
        for idx in range(1, n - 1):
            triangles.append((poly[0], poly[idx], poly[idx + 1]))
    if cursor != total:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"{path} faceVertexIndices length does not match sum of faceVertexCounts.",
        )
    if not triangles:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(triangles, dtype=np.int32)


def _float_hex_seq(values: Sequence[float], /) -> list[str]:
    return [float(v).hex() for v in values]


# ---------------------------------------------------------------------------
# Canonical Immutable USD Physics IR Classes.
# ---------------------------------------------------------------------------


@final
class UsdPhysicsSceneSettings(StrictModule, NonTrainableState):
    """Scene-level USD Physics gravity settings."""

    path: str = eqx.field(static=True)
    gravity_direction: tuple[float, float, float] = eqx.field(static=True)
    gravity_magnitude: float = eqx.field(static=True)
    settings_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        path: str = "/World/PhysicsScene",
        gravity_direction: Sequence[float] = (0.0, 0.0, -1.0),
        gravity_magnitude: float = 9.81,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        direction = np.asarray(_vec3_tuple(gravity_direction, "gravity_direction"))
        norm = float(np.linalg.norm(direction))
        if norm <= 0.0:
            raise ValueError("gravity_direction must be nonzero.")
        unit = direction / norm
        unit_tuple = (float(unit[0]), float(unit[1]), float(unit[2]))
        mag = _nonnegative_finite_float(gravity_magnitude, "gravity_magnitude")
        self.path = clean_path
        self.gravity_direction = unit_tuple
        self.gravity_magnitude = mag
        self.settings_id = canonical_fingerprint(
            {
                "kind": "usd-physics-scene-settings",
                "path": clean_path,
                "gravity_direction": _float_hex_seq(unit_tuple),
                "gravity_magnitude": _float_hex(mag),
            }
        )

    @property
    def gravity_vector(self) -> tuple[float, float, float]:
        return (
            self.gravity_direction[0] * self.gravity_magnitude,
            self.gravity_direction[1] * self.gravity_magnitude,
            self.gravity_direction[2] * self.gravity_magnitude,
        )


@final
class UsdPhysicsMaterialSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysicsMaterialAPI`` spec with torsional/rolling extensions."""

    path: str = eqx.field(static=True)
    static_friction: float = eqx.field(static=True)
    dynamic_friction: float = eqx.field(static=True)
    restitution: float = eqx.field(static=True)
    torsional_friction: float = eqx.field(static=True)
    rolling_friction: float = eqx.field(static=True)
    density: float | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        *,
        static_friction: float = 0.5,
        dynamic_friction: float = 0.5,
        restitution: float = 0.0,
        torsional_friction: float = 0.0,
        rolling_friction: float = 0.0,
        density: float | None = None,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        mu_s = _nonnegative_finite_float(static_friction, "static_friction")
        mu_d = _nonnegative_finite_float(dynamic_friction, "dynamic_friction")
        if mu_d > mu_s:
            raise ValueError("dynamic_friction must not exceed static_friction.")
        rest = _nonnegative_finite_float(restitution, "restitution")
        if rest > 1.0:
            raise ValueError("restitution must lie in [0, 1].")
        mu_t = _nonnegative_finite_float(torsional_friction, "torsional_friction")
        mu_r = _nonnegative_finite_float(rolling_friction, "rolling_friction")
        dens = None if density is None else _positive_finite_float(density, "density")
        self.path = clean_path
        self.static_friction = mu_s
        self.dynamic_friction = mu_d
        self.restitution = rest
        self.torsional_friction = mu_t
        self.rolling_friction = mu_r
        self.density = dens
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-material-spec",
                "path": clean_path,
                "static_friction": _float_hex(mu_s),
                "dynamic_friction": _float_hex(mu_d),
                "restitution": _float_hex(rest),
                "torsional_friction": _float_hex(mu_t),
                "rolling_friction": _float_hex(mu_r),
                "density": None if dens is None else _float_hex(dens),
            }
        )


@final
class UsdPhysicsSdfCollisionSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysxSDFMeshCollisionAPI`` parameters."""

    sdf_resolution: int = eqx.field(static=True)
    sdf_subgrid_resolution: int = eqx.field(static=True)
    sdf_bits_per_subgrid_pixel: int = eqx.field(static=True)
    sdf_narrow_band_thickness: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        sdf_resolution: int = 16,
        sdf_subgrid_resolution: int = 4,
        sdf_bits_per_subgrid_pixel: int = 16,
        sdf_narrow_band_thickness: float = 0.01,
    ) -> None:
        if (
            isinstance(sdf_resolution, bool)
            or not isinstance(sdf_resolution, int)
            or sdf_resolution < 2
        ):
            raise ValueError("sdf_resolution must be an integer >= 2.")
        if (
            isinstance(sdf_subgrid_resolution, bool)
            or not isinstance(sdf_subgrid_resolution, int)
            or sdf_subgrid_resolution < 1
        ):
            raise ValueError("sdf_subgrid_resolution must be a positive integer.")
        if sdf_bits_per_subgrid_pixel not in (8, 16, 32):
            raise ValueError("sdf_bits_per_subgrid_pixel must be 8, 16, or 32.")
        thick = _nonnegative_finite_float(
            sdf_narrow_band_thickness, "sdf_narrow_band_thickness"
        )
        self.sdf_resolution = sdf_resolution
        self.sdf_subgrid_resolution = sdf_subgrid_resolution
        self.sdf_bits_per_subgrid_pixel = sdf_bits_per_subgrid_pixel
        self.sdf_narrow_band_thickness = thick
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-sdf-collision-spec",
                "sdf_resolution": sdf_resolution,
                "sdf_subgrid_resolution": sdf_subgrid_resolution,
                "sdf_bits_per_subgrid_pixel": sdf_bits_per_subgrid_pixel,
                "sdf_narrow_band_thickness": _float_hex(thick),
            }
        )

    def to_subgrid_sdf_plan(self) -> QuantizedSubgridSDFPlan:
        coarse = max(2, self.sdf_resolution // self.sdf_subgrid_resolution)
        quant: SDFSubgridQuantization
        if self.sdf_bits_per_subgrid_pixel == 8:
            quant = "uint8"
        elif self.sdf_bits_per_subgrid_pixel == 16:
            quant = "uint16"
        else:
            quant = "float32"
        return QuantizedSubgridSDFPlan(
            coarse_dims=(coarse, coarse, coarse),
            subgrid_size=self.sdf_subgrid_resolution,
            quantization=quant,
            narrow_band_thickness=(
                self.sdf_narrow_band_thickness
                if self.sdf_narrow_band_thickness > 0.0
                else None
            ),
        )


@final
class UsdPhysicsColliderSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysicsCollisionAPI`` geometry attached to a body or world."""

    path: str = eqx.field(static=True)
    body_path: str = eqx.field(static=True)
    kind: UsdPhysicsColliderKind = eqx.field(static=True)
    local_position: tuple[float, float, float] = eqx.field(static=True)
    local_orientation: tuple[float, float, float, float] = eqx.field(static=True)
    scale: tuple[float, float, float] = eqx.field(static=True)
    radius: float | None = eqx.field(static=True)
    height: float | None = eqx.field(static=True)
    size: float | None = eqx.field(static=True)
    axis: UsdPhysicsUpAxis = eqx.field(static=True)
    points: tuple[tuple[float, float, float], ...] = eqx.field(static=True)
    face_vertex_counts: tuple[int, ...] = eqx.field(static=True)
    face_vertex_indices: tuple[int, ...] = eqx.field(static=True)
    approximation: str = eqx.field(static=True)
    sdf_spec: UsdPhysicsSdfCollisionSpec | None = eqx.field(static=True)
    material_path: str | None = eqx.field(static=True)
    collision_enabled: bool = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        body_path: str,
        kind: UsdPhysicsColliderKind,
        *,
        local_position: Sequence[float] = _ZERO_VEC3,
        local_orientation: Sequence[float] = _IDENTITY_QUAT,
        scale: Sequence[float] = _ONE_VEC3,
        radius: float | None = None,
        height: float | None = None,
        size: float | None = None,
        axis: UsdPhysicsUpAxis = "Z",
        points: Sequence[Sequence[float]] = (),
        face_vertex_counts: Sequence[int] = (),
        face_vertex_indices: Sequence[int] = (),
        approximation: str = "none",
        sdf_spec: UsdPhysicsSdfCollisionSpec | None = None,
        material_path: str | None = None,
        collision_enabled: bool = True,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        clean_body = str(body_path).strip()
        parsed_kind = parse(kind, UsdPhysicsColliderKind, "kind")
        parsed_axis = parse(axis, UsdPhysicsUpAxis, "axis")
        pos = _vec3_tuple(local_position, "local_position")
        ori = _quat_tuple(local_orientation, "local_orientation")
        scl = _vec3_tuple(scale, "scale")
        if any(s <= 0.0 for s in scl):
            raise ValueError("Collider scale entries must be strictly positive.")
        rad = None if radius is None else _positive_finite_float(radius, "radius")
        hgt = None if height is None else _positive_finite_float(height, "height")
        sz = None if size is None else _positive_finite_float(size, "size")
        pts = tuple(_vec3_tuple(p, "points") for p in points)
        counts = tuple(int(c) for c in face_vertex_counts)
        indices = tuple(int(i) for i in face_vertex_indices)
        approx = str(approximation).strip() or "none"
        if sdf_spec is not None and not isinstance(sdf_spec, UsdPhysicsSdfCollisionSpec):
            raise TypeError("sdf_spec must be UsdPhysicsSdfCollisionSpec or None.")
        mat_p = (
            None
            if material_path is None
            else _nonempty_str(material_path, "material_path")
        )
        self.path = clean_path
        self.body_path = clean_body
        self.kind = parsed_kind
        self.local_position = pos
        self.local_orientation = ori
        self.scale = scl
        self.radius = rad
        self.height = hgt
        self.size = sz
        self.axis = parsed_axis
        self.points = pts
        self.face_vertex_counts = counts
        self.face_vertex_indices = indices
        self.approximation = approx
        self.sdf_spec = sdf_spec
        self.material_path = mat_p
        self.collision_enabled = bool(collision_enabled)
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-collider-spec",
                "path": clean_path,
                "body_path": clean_body,
                "collider_kind": parsed_kind,
                "local_position": _float_hex_seq(pos),
                "local_orientation": _float_hex_seq(ori),
                "scale": _float_hex_seq(scl),
                "radius": None if rad is None else _float_hex(rad),
                "height": None if hgt is None else _float_hex(hgt),
                "size": None if sz is None else _float_hex(sz),
                "axis": parsed_axis,
                "points": [_float_hex_seq(p) for p in pts],
                "face_vertex_counts": list(counts),
                "face_vertex_indices": list(indices),
                "approximation": approx,
                "sdf_spec": None if sdf_spec is None else sdf_spec.spec_id,
                "material_path": mat_p,
                "collision_enabled": self.collision_enabled,
            }
        )


@final
class UsdPhysicsBodySpec(StrictModule, NonTrainableState):
    """Canonical ``PhysicsRigidBodyAPI`` + ``PhysicsMassAPI`` rigid body."""

    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    position: tuple[float, float, float] = eqx.field(static=True)
    orientation: tuple[float, float, float, float] = eqx.field(static=True)
    linear_velocity: tuple[float, float, float] = eqx.field(static=True)
    angular_velocity: tuple[float, float, float] = eqx.field(static=True)
    rigid_body_enabled: bool = eqx.field(static=True)
    kinematic: bool = eqx.field(static=True)
    is_articulation_root: bool = eqx.field(static=True)
    mass: float | None = eqx.field(static=True)
    density: float | None = eqx.field(static=True)
    center_of_mass: tuple[float, float, float] = eqx.field(static=True)
    diagonal_inertia: tuple[float, float, float] | None = eqx.field(static=True)
    principal_axes: tuple[float, float, float, float] = eqx.field(static=True)
    implicit_shape_kind: UsdPhysicsColliderKind | None = eqx.field(static=True)
    implicit_shape_params: tuple[float, ...] = eqx.field(static=True)
    implicit_shape_axis: UsdPhysicsUpAxis = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        name: str,
        *,
        position: Sequence[float] = _ZERO_VEC3,
        orientation: Sequence[float] = _IDENTITY_QUAT,
        linear_velocity: Sequence[float] = _ZERO_VEC3,
        angular_velocity: Sequence[float] = _ZERO_VEC3,
        rigid_body_enabled: bool = True,
        kinematic: bool = False,
        is_articulation_root: bool = False,
        mass: float | None = None,
        density: float | None = None,
        center_of_mass: Sequence[float] = _ZERO_VEC3,
        diagonal_inertia: Sequence[float] | None = None,
        principal_axes: Sequence[float] = _IDENTITY_QUAT,
        implicit_shape_kind: UsdPhysicsColliderKind | None = None,
        implicit_shape_params: Sequence[float] = (),
        implicit_shape_axis: UsdPhysicsUpAxis = "Z",
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        clean_name = _nonempty_str(name, "name")
        pos = _vec3_tuple(position, "position")
        ori = _quat_tuple(orientation, "orientation")
        vel = _vec3_tuple(linear_velocity, "linear_velocity")
        ang_vel = _vec3_tuple(angular_velocity, "angular_velocity")
        m_val: float | None = None
        if mass is not None:
            m_num = _nonnegative_finite_float(mass, "mass")
            m_val = None if m_num == 0.0 else m_num
        d_val: float | None = None
        if density is not None:
            d_num = _nonnegative_finite_float(density, "density")
            d_val = None if d_num == 0.0 else d_num
        com = _vec3_tuple(center_of_mass, "center_of_mass")
        diag: tuple[float, float, float] | None = None
        if diagonal_inertia is not None:
            raw_diag = _vec3_tuple(diagonal_inertia, "diagonal_inertia")
            if raw_diag != _ZERO_VEC3:
                if any(v <= 0.0 for v in raw_diag):
                    raise ValueError(
                        "diagonal_inertia entries must be strictly positive."
                    )
                diag = raw_diag
        p_axes = _quat_tuple(principal_axes, "principal_axes")
        shape_kind = (
            None
            if implicit_shape_kind is None
            else parse(implicit_shape_kind, UsdPhysicsColliderKind, "implicit_shape_kind")
        )
        shape_params = tuple(
            _positive_finite_float(v, "implicit_shape_params")
            for v in implicit_shape_params
        )
        shape_axis = parse(implicit_shape_axis, UsdPhysicsUpAxis, "implicit_shape_axis")
        self.path = clean_path
        self.name = clean_name
        self.position = pos
        self.orientation = ori
        self.linear_velocity = vel
        self.angular_velocity = ang_vel
        self.rigid_body_enabled = bool(rigid_body_enabled)
        self.kinematic = bool(kinematic)
        self.is_articulation_root = bool(is_articulation_root)
        self.mass = m_val
        self.density = d_val
        self.center_of_mass = com
        self.diagonal_inertia = diag
        self.principal_axes = p_axes
        self.implicit_shape_kind = shape_kind
        self.implicit_shape_params = shape_params
        self.implicit_shape_axis = shape_axis
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-body-spec",
                "path": clean_path,
                "name": clean_name,
                "position": _float_hex_seq(pos),
                "orientation": _float_hex_seq(ori),
                "linear_velocity": _float_hex_seq(vel),
                "angular_velocity": _float_hex_seq(ang_vel),
                "rigid_body_enabled": self.rigid_body_enabled,
                "kinematic": self.kinematic,
                "is_articulation_root": self.is_articulation_root,
                "mass": None if m_val is None else _float_hex(m_val),
                "density": None if d_val is None else _float_hex(d_val),
                "center_of_mass": _float_hex_seq(com),
                "diagonal_inertia": None if diag is None else _float_hex_seq(diag),
                "principal_axes": _float_hex_seq(p_axes),
                "implicit_shape_kind": shape_kind,
                "implicit_shape_params": _float_hex_seq(shape_params),
                "implicit_shape_axis": shape_axis,
            }
        )


@final
class UsdPhysicsJointLimitSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysicsLimitAPI:<axis>`` bound in SI units (m or rad)."""

    axis: str = eqx.field(static=True)
    low: float = eqx.field(static=True)
    high: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self, axis: str, *, low: float = -math.inf, high: float = math.inf
    ) -> None:
        clean_axis = _nonempty_str(axis, "axis")
        lo = _real_float_allow_inf(low, "low")
        hi = _real_float_allow_inf(high, "high")
        self.axis = clean_axis
        self.low = lo
        self.high = hi
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-joint-limit-spec",
                "axis": clean_axis,
                "low": _float_hex(lo),
                "high": _float_hex(hi),
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.low > self.high


@final
class UsdPhysicsDriveEnvelopeSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysxDrivePerformanceEnvelopeAPI`` motor curve parameters."""

    max_actuator_velocity: float = eqx.field(static=True)
    velocity_dependent_resistance: float = eqx.field(static=True)
    speed_effort_gradient: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_actuator_velocity: float = math.inf,
        velocity_dependent_resistance: float = 0.0,
        speed_effort_gradient: float = 0.0,
    ) -> None:
        vmax = _real_float_allow_inf(max_actuator_velocity, "max_actuator_velocity")
        if vmax < 0.0:
            raise ValueError("max_actuator_velocity must be nonnegative.")
        cr = _nonnegative_finite_float(
            velocity_dependent_resistance, "velocity_dependent_resistance"
        )
        gse = _nonnegative_finite_float(speed_effort_gradient, "speed_effort_gradient")
        self.max_actuator_velocity = vmax
        self.velocity_dependent_resistance = cr
        self.speed_effort_gradient = gse
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-drive-envelope-spec",
                "max_actuator_velocity": _float_hex(vmax),
                "velocity_dependent_resistance": _float_hex(cr),
                "speed_effort_gradient": _float_hex(gse),
            }
        )


@final
class UsdPhysicsJointDriveSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysicsDriveAPI:<axis>`` parameters in SI units."""

    axis: str = eqx.field(static=True)
    drive_type: UsdPhysicsDriveType = eqx.field(static=True)
    stiffness: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    max_force: float = eqx.field(static=True)
    target_position: float = eqx.field(static=True)
    target_velocity: float = eqx.field(static=True)
    performance_envelope: UsdPhysicsDriveEnvelopeSpec | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        axis: str,
        *,
        drive_type: UsdPhysicsDriveType = "force",
        stiffness: float = 0.0,
        damping: float = 0.0,
        max_force: float = math.inf,
        target_position: float = 0.0,
        target_velocity: float = 0.0,
        performance_envelope: UsdPhysicsDriveEnvelopeSpec | None = None,
    ) -> None:
        clean_axis = _nonempty_str(axis, "axis")
        dtype = parse(drive_type, UsdPhysicsDriveType, "drive_type")
        k = _nonnegative_finite_float(stiffness, "stiffness")
        d = _nonnegative_finite_float(damping, "damping")
        fmax = _real_float_allow_inf(max_force, "max_force")
        if fmax < 0.0:
            raise ValueError("max_force must be nonnegative.")
        tpos = _finite_float(target_position, "target_position")
        tvel = _finite_float(target_velocity, "target_velocity")
        if performance_envelope is not None and not isinstance(
            performance_envelope, UsdPhysicsDriveEnvelopeSpec
        ):
            raise TypeError(
                "performance_envelope must be UsdPhysicsDriveEnvelopeSpec or None."
            )
        self.axis = clean_axis
        self.drive_type = dtype
        self.stiffness = k
        self.damping = d
        self.max_force = fmax
        self.target_position = tpos
        self.target_velocity = tvel
        self.performance_envelope = performance_envelope
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-joint-drive-spec",
                "axis": clean_axis,
                "drive_type": dtype,
                "stiffness": _float_hex(k),
                "damping": _float_hex(d),
                "max_force": _float_hex(fmax),
                "target_position": _float_hex(tpos),
                "target_velocity": _float_hex(tvel),
                "performance_envelope": (
                    None if performance_envelope is None else performance_envelope.spec_id
                ),
            }
        )


@final
class UsdPhysicsJointSpec(StrictModule, NonTrainableState):
    """Canonical ``UsdPhysics`` joint specification (SI units)."""

    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    kind: UsdPhysicsJointKind = eqx.field(static=True)
    body0_path: str | None = eqx.field(static=True)
    body1_path: str = eqx.field(static=True)
    local_pos0: tuple[float, float, float] = eqx.field(static=True)
    local_rot0: tuple[float, float, float, float] = eqx.field(static=True)
    local_pos1: tuple[float, float, float] = eqx.field(static=True)
    local_rot1: tuple[float, float, float, float] = eqx.field(static=True)
    axis: UsdPhysicsUpAxis = eqx.field(static=True)
    lower_limit: float | None = eqx.field(static=True)
    upper_limit: float | None = eqx.field(static=True)
    cone_angle0_limit: float | None = eqx.field(static=True)
    cone_angle1_limit: float | None = eqx.field(static=True)
    min_distance: float | None = eqx.field(static=True)
    max_distance: float | None = eqx.field(static=True)
    limits: tuple[UsdPhysicsJointLimitSpec, ...] = eqx.field(static=True)
    drives: tuple[UsdPhysicsJointDriveSpec, ...] = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    friction: float = eqx.field(static=True)
    armature: float = eqx.field(static=True)
    max_joint_velocity: float | None = eqx.field(static=True)
    collision_enabled: bool = eqx.field(static=True)
    joint_enabled: bool = eqx.field(static=True)
    exclude_from_articulation: bool = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        name: str,
        kind: UsdPhysicsJointKind,
        body0_path: str | None,
        body1_path: str,
        *,
        local_pos0: Sequence[float] = _ZERO_VEC3,
        local_rot0: Sequence[float] = _IDENTITY_QUAT,
        local_pos1: Sequence[float] = _ZERO_VEC3,
        local_rot1: Sequence[float] = _IDENTITY_QUAT,
        axis: UsdPhysicsUpAxis = "X",
        lower_limit: float | None = None,
        upper_limit: float | None = None,
        cone_angle0_limit: float | None = None,
        cone_angle1_limit: float | None = None,
        min_distance: float | None = None,
        max_distance: float | None = None,
        limits: Sequence[UsdPhysicsJointLimitSpec] = (),
        drives: Sequence[UsdPhysicsJointDriveSpec] = (),
        damping: float = 0.0,
        friction: float = 0.0,
        armature: float = 0.0,
        max_joint_velocity: float | None = None,
        collision_enabled: bool = False,
        joint_enabled: bool = True,
        exclude_from_articulation: bool = False,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        clean_name = _nonempty_str(name, "name")
        parsed_kind = parse(kind, UsdPhysicsJointKind, "kind")
        b0 = None if body0_path is None else _nonempty_str(body0_path, "body0_path")
        b1 = _nonempty_str(body1_path, "body1_path")
        if b0 == b1:
            raise ValueError("Joint body0_path and body1_path must be distinct.")
        p0 = _vec3_tuple(local_pos0, "local_pos0")
        r0 = _quat_tuple(local_rot0, "local_rot0")
        p1 = _vec3_tuple(local_pos1, "local_pos1")
        r1 = _quat_tuple(local_rot1, "local_rot1")
        parsed_axis = parse(axis, UsdPhysicsUpAxis, "axis")
        lo = (
            None
            if lower_limit is None
            else _real_float_allow_inf(lower_limit, "lower_limit")
        )
        hi = (
            None
            if upper_limit is None
            else _real_float_allow_inf(upper_limit, "upper_limit")
        )
        c0 = (
            None
            if cone_angle0_limit is None
            else _positive_finite_float(cone_angle0_limit, "cone_angle0_limit")
        )
        c1 = (
            None
            if cone_angle1_limit is None
            else _positive_finite_float(cone_angle1_limit, "cone_angle1_limit")
        )
        d_min = (
            None
            if min_distance is None
            else _nonnegative_finite_float(min_distance, "min_distance")
        )
        d_max = (
            None
            if max_distance is None
            else _nonnegative_finite_float(max_distance, "max_distance")
        )
        limits_ = tuple(sorted(limits, key=lambda item: item.axis))
        if not all(isinstance(item, UsdPhysicsJointLimitSpec) for item in limits_):
            raise TypeError("limits must contain UsdPhysicsJointLimitSpec values.")
        drives_ = tuple(sorted(drives, key=lambda item: item.axis))
        if not all(isinstance(item, UsdPhysicsJointDriveSpec) for item in drives_):
            raise TypeError("drives must contain UsdPhysicsJointDriveSpec values.")
        damp = _nonnegative_finite_float(damping, "damping")
        fric = _nonnegative_finite_float(friction, "friction")
        arm = _nonnegative_finite_float(armature, "armature")
        vmax = (
            None
            if max_joint_velocity is None
            else _positive_finite_float(max_joint_velocity, "max_joint_velocity")
        )
        self.path = clean_path
        self.name = clean_name
        self.kind = parsed_kind
        self.body0_path = b0
        self.body1_path = b1
        self.local_pos0 = p0
        self.local_rot0 = r0
        self.local_pos1 = p1
        self.local_rot1 = r1
        self.axis = parsed_axis
        self.lower_limit = lo
        self.upper_limit = hi
        self.cone_angle0_limit = c0
        self.cone_angle1_limit = c1
        self.min_distance = d_min
        self.max_distance = d_max
        self.limits = limits_
        self.drives = drives_
        self.damping = damp
        self.friction = fric
        self.armature = arm
        self.max_joint_velocity = vmax
        self.collision_enabled = bool(collision_enabled)
        self.joint_enabled = bool(joint_enabled)
        self.exclude_from_articulation = bool(exclude_from_articulation)
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-joint-spec",
                "path": clean_path,
                "name": clean_name,
                "joint_kind": parsed_kind,
                "body0_path": b0,
                "body1_path": b1,
                "local_pos0": _float_hex_seq(p0),
                "local_rot0": _float_hex_seq(r0),
                "local_pos1": _float_hex_seq(p1),
                "local_rot1": _float_hex_seq(r1),
                "axis": parsed_axis,
                "lower_limit": None if lo is None else _float_hex(lo),
                "upper_limit": None if hi is None else _float_hex(hi),
                "cone_angle0_limit": None if c0 is None else _float_hex(c0),
                "cone_angle1_limit": None if c1 is None else _float_hex(c1),
                "min_distance": None if d_min is None else _float_hex(d_min),
                "max_distance": None if d_max is None else _float_hex(d_max),
                "limits": [item.spec_id for item in limits_],
                "drives": [item.spec_id for item in drives_],
                "damping": _float_hex(damp),
                "friction": _float_hex(fric),
                "armature": _float_hex(arm),
                "max_joint_velocity": None if vmax is None else _float_hex(vmax),
                "collision_enabled": self.collision_enabled,
                "joint_enabled": self.joint_enabled,
                "exclude_from_articulation": self.exclude_from_articulation,
            }
        )


@final
class UsdPhysicsMimicSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysxMimicJointAPI`` spec (``q_follower + gearing * q_ref + offset = 0``)."""

    follower_joint_path: str = eqx.field(static=True)
    reference_joint_path: str = eqx.field(static=True)
    axis: str = eqx.field(static=True)
    gearing: float = eqx.field(static=True)
    offset: float = eqx.field(static=True)
    natural_frequency: float | None = eqx.field(static=True)
    damping_ratio: float | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        follower_joint_path: str,
        reference_joint_path: str,
        *,
        axis: str = "rotX",
        gearing: float = -1.0,
        offset: float = 0.0,
        natural_frequency: float | None = None,
        damping_ratio: float | None = None,
    ) -> None:
        follower = _nonempty_str(follower_joint_path, "follower_joint_path")
        reference = _nonempty_str(reference_joint_path, "reference_joint_path")
        if follower == reference:
            raise ValueError("A mimic joint cannot reference itself.")
        clean_axis = _nonempty_str(axis, "axis")
        gear = _finite_float(gearing, "gearing")
        off = _finite_float(offset, "offset")
        freq = (
            None
            if natural_frequency is None
            else _nonnegative_finite_float(natural_frequency, "natural_frequency")
        )
        damp = (
            None
            if damping_ratio is None
            else _nonnegative_finite_float(damping_ratio, "damping_ratio")
        )
        if freq is None and damp is not None:
            raise ValueError("damping_ratio requires natural_frequency.")
        self.follower_joint_path = follower
        self.reference_joint_path = reference
        self.axis = clean_axis
        self.gearing = gear
        self.offset = off
        self.natural_frequency = freq
        self.damping_ratio = damp
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-mimic-spec",
                "follower_joint_path": follower,
                "reference_joint_path": reference,
                "axis": clean_axis,
                "gearing": _float_hex(gear),
                "offset": _float_hex(off),
                "natural_frequency": None if freq is None else _float_hex(freq),
                "damping_ratio": None if damp is None else _float_hex(damp),
            }
        )


@final
class UsdPhysicsFixedTendonAxisSpec(StrictModule, NonTrainableState):
    """One joint entry in a ``PhysxTendonAxisRootAPI`` / ``PhysxTendonAxisAPI`` tendon."""

    joint_path: str = eqx.field(static=True)
    gearing: float = eqx.field(static=True)
    force_coefficient: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        joint_path: str,
        *,
        gearing: float = 1.0,
        force_coefficient: float = 1.0,
    ) -> None:
        jp = _nonempty_str(joint_path, "joint_path")
        g = _finite_float(gearing, "gearing")
        fc = _finite_float(force_coefficient, "force_coefficient")
        self.joint_path = jp
        self.gearing = g
        self.force_coefficient = fc
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-fixed-tendon-axis-spec",
                "joint_path": jp,
                "gearing": _float_hex(g),
                "force_coefficient": _float_hex(fc),
            }
        )


@final
class UsdPhysicsFixedTendonSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysxTendonAxisRootAPI`` + ``PhysxTendonAxisAPI`` fixed tendon."""

    name: str = eqx.field(static=True)
    root_joint_path: str = eqx.field(static=True)
    axes: tuple[UsdPhysicsFixedTendonAxisSpec, ...] = eqx.field(static=True)
    offset: float = eqx.field(static=True)
    rest_length: float = eqx.field(static=True)
    lower_limit: float = eqx.field(static=True)
    upper_limit: float = eqx.field(static=True)
    stiffness: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    limit_stiffness: float = eqx.field(static=True)
    limit_damping: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        root_joint_path: str,
        axes: Sequence[UsdPhysicsFixedTendonAxisSpec],
        *,
        offset: float = 0.0,
        rest_length: float = 0.0,
        lower_limit: float = -math.inf,
        upper_limit: float = math.inf,
        stiffness: float = 0.0,
        damping: float = 0.0,
        limit_stiffness: float = math.inf,
        limit_damping: float = 0.0,
    ) -> None:
        clean_name = _nonempty_str(name, "name")
        root_jp = _nonempty_str(root_joint_path, "root_joint_path")
        axes_ = tuple(sorted(axes, key=lambda item: item.joint_path))
        if not axes_ or not all(
            isinstance(item, UsdPhysicsFixedTendonAxisSpec) for item in axes_
        ):
            raise ValueError(
                "Fixed tendons require at least one UsdPhysicsFixedTendonAxisSpec."
            )
        off = _finite_float(offset, "offset")
        rest = _finite_float(rest_length, "rest_length")
        lo = _real_float_allow_inf(lower_limit, "lower_limit")
        hi = _real_float_allow_inf(upper_limit, "upper_limit")
        if lo > hi:
            raise ValueError("Fixed tendon lower_limit must not exceed upper_limit.")
        k = _nonnegative_finite_float(stiffness, "stiffness")
        d = _nonnegative_finite_float(damping, "damping")
        k_lim = _real_float_allow_inf(limit_stiffness, "limit_stiffness")
        if k_lim < 0.0:
            raise ValueError("limit_stiffness must be nonnegative.")
        d_lim = _nonnegative_finite_float(limit_damping, "limit_damping")
        self.name = clean_name
        self.root_joint_path = root_jp
        self.axes = axes_
        self.offset = off
        self.rest_length = rest
        self.lower_limit = lo
        self.upper_limit = hi
        self.stiffness = k
        self.damping = d
        self.limit_stiffness = k_lim
        self.limit_damping = d_lim
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-fixed-tendon-spec",
                "name": clean_name,
                "root_joint_path": root_jp,
                "axes": [item.spec_id for item in axes_],
                "offset": _float_hex(off),
                "rest_length": _float_hex(rest),
                "lower_limit": _float_hex(lo),
                "upper_limit": _float_hex(hi),
                "stiffness": _float_hex(k),
                "damping": _float_hex(d),
                "limit_stiffness": _float_hex(k_lim),
                "limit_damping": _float_hex(d_lim),
            }
        )


@final
class UsdPhysicsSpatialTendonAttachmentSpec(StrictModule, NonTrainableState):
    """One attachment point on a body for a ``PhysxTendonAttachment*`` spatial tendon."""

    name: str = eqx.field(static=True)
    role: UsdPhysicsTendonAttachmentRole = eqx.field(static=True)
    body_path: str = eqx.field(static=True)
    local_position: tuple[float, float, float] = eqx.field(static=True)
    parent_body_path: str | None = eqx.field(static=True)
    parent_attachment_name: str | None = eqx.field(static=True)
    gearing: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        role: UsdPhysicsTendonAttachmentRole,
        body_path: str,
        *,
        local_position: Sequence[float] = _ZERO_VEC3,
        parent_body_path: str | None = None,
        parent_attachment_name: str | None = None,
        gearing: float = 1.0,
    ) -> None:
        clean_name = _nonempty_str(name, "name")
        parsed_role = parse(role, UsdPhysicsTendonAttachmentRole, "role")
        bp = _nonempty_str(body_path, "body_path")
        pos = _vec3_tuple(local_position, "local_position")
        pbp = (
            None
            if parent_body_path is None
            else _nonempty_str(parent_body_path, "parent_body_path")
        )
        pan = (
            None
            if parent_attachment_name is None
            else _nonempty_str(parent_attachment_name, "parent_attachment_name")
        )
        g = _finite_float(gearing, "gearing")
        self.name = clean_name
        self.role = parsed_role
        self.body_path = bp
        self.local_position = pos
        self.parent_body_path = pbp
        self.parent_attachment_name = pan
        self.gearing = g
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-spatial-tendon-attachment-spec",
                "name": clean_name,
                "role": parsed_role,
                "body_path": bp,
                "local_position": _float_hex_seq(pos),
                "parent_body_path": pbp,
                "parent_attachment_name": pan,
                "gearing": _float_hex(g),
            }
        )


@final
class UsdPhysicsSpatialTendonSpec(StrictModule, NonTrainableState):
    """Canonical ``PhysxTendonAttachmentRoot/Attachment/LeafAPI`` spatial tendon."""

    name: str = eqx.field(static=True)
    attachments: tuple[UsdPhysicsSpatialTendonAttachmentSpec, ...] = eqx.field(
        static=True
    )
    offset: float = eqx.field(static=True)
    rest_length: float = eqx.field(static=True)
    lower_limit: float = eqx.field(static=True)
    upper_limit: float = eqx.field(static=True)
    stiffness: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    limit_stiffness: float = eqx.field(static=True)
    limit_damping: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        attachments: Sequence[UsdPhysicsSpatialTendonAttachmentSpec],
        *,
        offset: float = 0.0,
        rest_length: float = 0.0,
        lower_limit: float = -math.inf,
        upper_limit: float = math.inf,
        stiffness: float = 0.0,
        damping: float = 0.0,
        limit_stiffness: float = math.inf,
        limit_damping: float = 0.0,
    ) -> None:
        clean_name = _nonempty_str(name, "name")
        atts = tuple(attachments)
        if len(atts) < 2 or not all(
            isinstance(item, UsdPhysicsSpatialTendonAttachmentSpec) for item in atts
        ):
            raise ValueError(
                "Spatial tendons require at least 2 UsdPhysicsSpatialTendonAttachmentSpec points."
            )
        off = _finite_float(offset, "offset")
        rest = _finite_float(rest_length, "rest_length")
        lo = _real_float_allow_inf(lower_limit, "lower_limit")
        hi = _real_float_allow_inf(upper_limit, "upper_limit")
        if lo > hi:
            raise ValueError("Spatial tendon lower_limit must not exceed upper_limit.")
        k = _nonnegative_finite_float(stiffness, "stiffness")
        d = _nonnegative_finite_float(damping, "damping")
        k_lim = _real_float_allow_inf(limit_stiffness, "limit_stiffness")
        if k_lim < 0.0:
            raise ValueError("limit_stiffness must be nonnegative.")
        d_lim = _nonnegative_finite_float(limit_damping, "limit_damping")
        self.name = clean_name
        self.attachments = atts
        self.offset = off
        self.rest_length = rest
        self.lower_limit = lo
        self.upper_limit = hi
        self.stiffness = k
        self.damping = d
        self.limit_stiffness = k_lim
        self.limit_damping = d_lim
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-spatial-tendon-spec",
                "name": clean_name,
                "attachments": [item.spec_id for item in atts],
                "offset": _float_hex(off),
                "rest_length": _float_hex(rest),
                "lower_limit": _float_hex(lo),
                "upper_limit": _float_hex(hi),
                "stiffness": _float_hex(k),
                "damping": _float_hex(d),
                "limit_stiffness": _float_hex(k_lim),
                "limit_damping": _float_hex(d_lim),
            }
        )


@final
class UsdPhysicsDeformableMaterialSpec(StrictModule, NonTrainableState):
    """Canonical ``OmniPhysicsDeformableMaterialAPI`` parameters (SI units)."""

    path: str = eqx.field(static=True)
    youngs_modulus: float = eqx.field(static=True)
    poissons_ratio: float = eqx.field(static=True)
    density: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    thickness: float | None = eqx.field(static=True)
    bending_scale: float = eqx.field(static=True)
    bending_damping: float = eqx.field(static=True)
    dynamic_friction: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        *,
        youngs_modulus: float,
        poissons_ratio: float,
        density: float,
        damping: float = 0.0,
        thickness: float | None = None,
        bending_scale: float = 1.0,
        bending_damping: float = 0.0,
        dynamic_friction: float = 0.25,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        young = _positive_finite_float(youngs_modulus, "youngs_modulus")
        nu = _finite_float(poissons_ratio, "poissons_ratio")
        if nu <= -1.0 or nu >= 1.0:
            raise ValueError("poissons_ratio must lie strictly in (-1, 1).")
        rho = _positive_finite_float(density, "density")
        damp = _nonnegative_finite_float(damping, "damping")
        thick = (
            None if thickness is None else _positive_finite_float(thickness, "thickness")
        )
        b_scale = _nonnegative_finite_float(bending_scale, "bending_scale")
        b_damp = _nonnegative_finite_float(bending_damping, "bending_damping")
        fric = _nonnegative_finite_float(dynamic_friction, "dynamic_friction")
        self.path = clean_path
        self.youngs_modulus = young
        self.poissons_ratio = nu
        self.density = rho
        self.damping = damp
        self.thickness = thick
        self.bending_scale = b_scale
        self.bending_damping = b_damp
        self.dynamic_friction = fric
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-deformable-material-spec",
                "path": clean_path,
                "youngs_modulus": _float_hex(young),
                "poissons_ratio": _float_hex(nu),
                "density": _float_hex(rho),
                "damping": _float_hex(damp),
                "thickness": None if thick is None else _float_hex(thick),
                "bending_scale": _float_hex(b_scale),
                "bending_damping": _float_hex(b_damp),
                "dynamic_friction": _float_hex(fric),
            }
        )


@final
class UsdPhysicsDeformableSpec(StrictModule, NonTrainableState):
    """Canonical ``OmniPhysicsDeformableBodyAPI`` volumetric or surface deformable."""

    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    kind: UsdPhysicsDeformableKind = eqx.field(static=True)
    points: tuple[tuple[float, float, float], ...] = eqx.field(static=True)
    tetrahedra: tuple[tuple[int, int, int, int], ...] = eqx.field(static=True)
    triangles: tuple[tuple[int, int, int], ...] = eqx.field(static=True)
    skinned_points: tuple[tuple[float, float, float], ...] = eqx.field(static=True)
    skinned_triangles: tuple[tuple[int, int, int], ...] = eqx.field(static=True)
    fixed_vertex_indices: tuple[int, ...] = eqx.field(static=True)
    material_path: str | None = eqx.field(static=True)
    self_collision: bool = eqx.field(static=True)
    contact_thickness: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        name: str,
        kind: UsdPhysicsDeformableKind,
        points: Sequence[Sequence[float]],
        *,
        tetrahedra: Sequence[Sequence[int]] = (),
        triangles: Sequence[Sequence[int]] = (),
        skinned_points: Sequence[Sequence[float]] = (),
        skinned_triangles: Sequence[Sequence[int]] = (),
        fixed_vertex_indices: Sequence[int] = (),
        material_path: str | None = None,
        self_collision: bool = False,
        contact_thickness: float = 0.0,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        clean_name = _nonempty_str(name, "name")
        parsed_kind = parse(kind, UsdPhysicsDeformableKind, "kind")
        pts = tuple(_vec3_tuple(p, "points") for p in points)
        if not pts:
            raise ValueError("Deformable points must be non-empty.")
        tets = tuple((int(t[0]), int(t[1]), int(t[2]), int(t[3])) for t in tetrahedra)
        tris = tuple((int(t[0]), int(t[1]), int(t[2])) for t in triangles)
        s_pts = tuple(_vec3_tuple(p, "skinned_points") for p in skinned_points)
        s_tris = tuple((int(t[0]), int(t[1]), int(t[2])) for t in skinned_triangles)
        fixed = tuple(sorted({int(v) for v in fixed_vertex_indices}))
        if any(v < 0 or v >= len(pts) for v in fixed):
            raise ValueError("fixed_vertex_indices out of range.")
        mat_p = (
            None
            if material_path is None
            else _nonempty_str(material_path, "material_path")
        )
        thick = _nonnegative_finite_float(contact_thickness, "contact_thickness")
        self.path = clean_path
        self.name = clean_name
        self.kind = parsed_kind
        self.points = pts
        self.tetrahedra = tets
        self.triangles = tris
        self.skinned_points = s_pts
        self.skinned_triangles = s_tris
        self.fixed_vertex_indices = fixed
        self.material_path = mat_p
        self.self_collision = bool(self_collision)
        self.contact_thickness = thick
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-deformable-spec",
                "path": clean_path,
                "name": clean_name,
                "deformable_kind": parsed_kind,
                "points": [_float_hex_seq(p) for p in pts],
                "tetrahedra": [list(t) for t in tets],
                "triangles": [list(t) for t in tris],
                "skinned_points": [_float_hex_seq(p) for p in s_pts],
                "skinned_triangles": [list(t) for t in s_tris],
                "fixed_vertex_indices": list(fixed),
                "material_path": mat_p,
                "self_collision": self.self_collision,
                "contact_thickness": _float_hex(thick),
            }
        )


@final
class UsdPhysicsAttachmentSpec(StrictModule, NonTrainableState):
    """Canonical ``OmniPhysicsAttachment`` binding (VtxTet/VtxTri/VtxXform/TetXform/etc.)."""

    path: str = eqx.field(static=True)
    name: str = eqx.field(static=True)
    kind: UsdPhysicsAttachmentKind = eqx.field(static=True)
    src0_path: str = eqx.field(static=True)
    src1_path: str | None = eqx.field(static=True)
    indices0: tuple[int, ...] = eqx.field(static=True)
    coords0: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    indices1: tuple[int, ...] = eqx.field(static=True)
    coords1: tuple[tuple[float, ...], ...] = eqx.field(static=True)
    compliance: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        name: str,
        kind: UsdPhysicsAttachmentKind,
        src0_path: str,
        src1_path: str | None,
        *,
        indices0: Sequence[int] = (),
        coords0: Sequence[Sequence[float]] = (),
        indices1: Sequence[int] = (),
        coords1: Sequence[Sequence[float]] = (),
        compliance: float = 0.0,
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        clean_name = _nonempty_str(name, "name")
        parsed_kind = parse(kind, UsdPhysicsAttachmentKind, "kind")
        s0 = _nonempty_str(src0_path, "src0_path")
        s1 = None if src1_path is None else _nonempty_str(src1_path, "src1_path")
        idx0 = tuple(int(v) for v in indices0)
        idx1 = tuple(int(v) for v in indices1)
        c0 = tuple(tuple(_finite_float(x, "coords0") for x in row) for row in coords0)
        c1 = tuple(tuple(_finite_float(x, "coords1") for x in row) for row in coords1)
        comp = _nonnegative_finite_float(compliance, "compliance")
        self.path = clean_path
        self.name = clean_name
        self.kind = parsed_kind
        self.src0_path = s0
        self.src1_path = s1
        self.indices0 = idx0
        self.coords0 = c0
        self.indices1 = idx1
        self.coords1 = c1
        self.compliance = comp
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-attachment-spec",
                "path": clean_path,
                "name": clean_name,
                "attachment_kind": parsed_kind,
                "src0_path": s0,
                "src1_path": s1,
                "indices0": list(idx0),
                "coords0": [_float_hex_seq(row) for row in c0],
                "indices1": list(idx1),
                "coords1": [_float_hex_seq(row) for row in c1],
                "compliance": _float_hex(comp),
            }
        )


@final
class UsdPhysicsElementFilterSpec(StrictModule, NonTrainableState):
    """Canonical ``OmniPhysicsElementCollisionFilterAPI`` exclusion rule."""

    path: str = eqx.field(static=True)
    body0_path: str = eqx.field(static=True)
    kind0: ElementFilterTargetKind = eqx.field(static=True)
    indices0: tuple[int, ...] = eqx.field(static=True)
    body1_path: str = eqx.field(static=True)
    kind1: ElementFilterTargetKind = eqx.field(static=True)
    indices1: tuple[int, ...] = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: str,
        body0_path: str,
        kind0: ElementFilterTargetKind,
        body1_path: str,
        kind1: ElementFilterTargetKind,
        *,
        indices0: Sequence[int] = (),
        indices1: Sequence[int] = (),
    ) -> None:
        clean_path = _nonempty_str(path, "path")
        k0 = parse(kind0, ElementFilterTargetKind, "kind0")
        k1 = parse(kind1, ElementFilterTargetKind, "kind1")
        b0 = str(body0_path).strip()
        b1 = str(body1_path).strip()
        if k0 != "all" and not b0:
            raise ValueError("body0_path must be non-empty unless kind0 == 'all'.")
        if k1 != "all" and not b1:
            raise ValueError("body1_path must be non-empty unless kind1 == 'all'.")
        idx0 = tuple(int(v) for v in indices0)
        idx1 = tuple(int(v) for v in indices1)
        self.path = clean_path
        self.body0_path = b0
        self.kind0 = k0
        self.indices0 = idx0
        self.body1_path = b1
        self.kind1 = k1
        self.indices1 = idx1
        self.spec_id = canonical_fingerprint(
            {
                "kind": "usd-physics-element-filter-spec",
                "path": clean_path,
                "body0_path": b0,
                "kind0": k0,
                "indices0": list(idx0),
                "body1_path": b1,
                "kind1": k1,
                "indices1": list(idx1),
            }
        )


@final
class UsdPhysicsSceneDocument(StrictModule, NonTrainableState):
    """Canonical, deterministically ordered OpenUSD Physics scene document."""

    default_prim: str = eqx.field(static=True)
    meters_per_unit: float = eqx.field(static=True)
    up_axis: UsdPhysicsUpAxis = eqx.field(static=True)
    scene: UsdPhysicsSceneSettings = eqx.field(static=True)
    materials: tuple[UsdPhysicsMaterialSpec, ...] = eqx.field(static=True)
    deformable_materials: tuple[UsdPhysicsDeformableMaterialSpec, ...] = eqx.field(
        static=True
    )
    bodies: tuple[UsdPhysicsBodySpec, ...] = eqx.field(static=True)
    colliders: tuple[UsdPhysicsColliderSpec, ...] = eqx.field(static=True)
    joints: tuple[UsdPhysicsJointSpec, ...] = eqx.field(static=True)
    mimics: tuple[UsdPhysicsMimicSpec, ...] = eqx.field(static=True)
    fixed_tendons: tuple[UsdPhysicsFixedTendonSpec, ...] = eqx.field(static=True)
    spatial_tendons: tuple[UsdPhysicsSpatialTendonSpec, ...] = eqx.field(static=True)
    deformables: tuple[UsdPhysicsDeformableSpec, ...] = eqx.field(static=True)
    attachments: tuple[UsdPhysicsAttachmentSpec, ...] = eqx.field(static=True)
    element_filters: tuple[UsdPhysicsElementFilterSpec, ...] = eqx.field(static=True)
    document_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        default_prim: str = "World",
        meters_per_unit: float = 1.0,
        up_axis: UsdPhysicsUpAxis = "Z",
        scene: UsdPhysicsSceneSettings | None = None,
        materials: Sequence[UsdPhysicsMaterialSpec] = (),
        deformable_materials: Sequence[UsdPhysicsDeformableMaterialSpec] = (),
        bodies: Sequence[UsdPhysicsBodySpec] = (),
        colliders: Sequence[UsdPhysicsColliderSpec] = (),
        joints: Sequence[UsdPhysicsJointSpec] = (),
        mimics: Sequence[UsdPhysicsMimicSpec] = (),
        fixed_tendons: Sequence[UsdPhysicsFixedTendonSpec] = (),
        spatial_tendons: Sequence[UsdPhysicsSpatialTendonSpec] = (),
        deformables: Sequence[UsdPhysicsDeformableSpec] = (),
        attachments: Sequence[UsdPhysicsAttachmentSpec] = (),
        element_filters: Sequence[UsdPhysicsElementFilterSpec] = (),
    ) -> None:
        dp = _nonempty_str(default_prim, "default_prim")
        mpu = _positive_finite_float(meters_per_unit, "meters_per_unit")
        up = parse(up_axis, UsdPhysicsUpAxis, "up_axis")
        sc = (
            UsdPhysicsSceneSettings(path=f"/{dp}/PhysicsScene")
            if scene is None
            else scene
        )
        if not isinstance(sc, UsdPhysicsSceneSettings):
            raise TypeError("scene must be UsdPhysicsSceneSettings or None.")
        mats = tuple(sorted(materials, key=lambda x: x.path))
        dmats = tuple(sorted(deformable_materials, key=lambda x: x.path))
        bods = tuple(sorted(bodies, key=lambda x: x.path))
        cols = tuple(sorted(colliders, key=lambda x: x.path))
        jnts = tuple(sorted(joints, key=lambda x: x.path))
        mims = tuple(
            sorted(
                mimics,
                key=lambda x: (x.follower_joint_path, x.reference_joint_path, x.axis),
            )
        )
        ftends = tuple(sorted(fixed_tendons, key=lambda x: x.name))
        stends = tuple(sorted(spatial_tendons, key=lambda x: x.name))
        defs = tuple(sorted(deformables, key=lambda x: x.path))
        atts = tuple(sorted(attachments, key=lambda x: x.path))
        efilts = tuple(sorted(element_filters, key=lambda x: x.path))
        self.default_prim = dp
        self.meters_per_unit = mpu
        self.up_axis = up
        self.scene = sc
        self.materials = mats
        self.deformable_materials = dmats
        self.bodies = bods
        self.colliders = cols
        self.joints = jnts
        self.mimics = mims
        self.fixed_tendons = ftends
        self.spatial_tendons = stends
        self.deformables = defs
        self.attachments = atts
        self.element_filters = efilts
        self.document_id = canonical_fingerprint(
            {
                "kind": "usd-physics-scene-document",
                "default_prim": dp,
                "meters_per_unit": _float_hex(mpu),
                "up_axis": up,
                "scene": sc.settings_id,
                "materials": [x.spec_id for x in mats],
                "deformable_materials": [x.spec_id for x in dmats],
                "bodies": [x.spec_id for x in bods],
                "colliders": [x.spec_id for x in cols],
                "joints": [x.spec_id for x in jnts],
                "mimics": [x.spec_id for x in mims],
                "fixed_tendons": [x.spec_id for x in ftends],
                "spatial_tendons": [x.spec_id for x in stends],
                "deformables": [x.spec_id for x in defs],
                "attachments": [x.spec_id for x in atts],
                "element_filters": [x.spec_id for x in efilts],
            }
        )


@final
class UsdPhysicsSourceEvidence(AbstractRobotSourceEvidence):
    """Auditable provenance, format, unit, and structural counts for USD Physics."""

    source_id: str = eqx.field(static=True)
    target_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    loss_paths: tuple[str, ...] = eqx.field(static=True)
    format_kind: UsdPhysicsFormatKind = eqx.field(static=True)
    resource_manifest: ResourceManifest = eqx.field(static=True)
    source_content_sha256: str = eqx.field(static=True)
    meters_per_unit: float = eqx.field(static=True)
    up_axis: UsdPhysicsUpAxis = eqx.field(static=True)
    gravity_vector: tuple[float, float, float] = eqx.field(static=True)
    prim_count: int = eqx.field(static=True)
    body_count: int = eqx.field(static=True)
    collider_count: int = eqx.field(static=True)
    joint_count: int = eqx.field(static=True)
    mimic_count: int = eqx.field(static=True)
    fixed_tendon_count: int = eqx.field(static=True)
    spatial_tendon_count: int = eqx.field(static=True)
    deformable_count: int = eqx.field(static=True)
    attachment_count: int = eqx.field(static=True)
    element_filter_count: int = eqx.field(static=True)
    document_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        source_id: str,
        target_id: str,
        loss_paths: Sequence[str],
        format_kind: UsdPhysicsFormatKind,
        resource_manifest: ResourceManifest,
        document: UsdPhysicsSceneDocument,
        prim_count: int,
    ) -> None:
        fmt = parse(format_kind, UsdPhysicsFormatKind, "format_kind")
        paths = tuple(str(p) for p in loss_paths)
        grav = document.scene.gravity_vector
        self.source_id = _nonempty_str(source_id, "source_id")
        self.target_id = _nonempty_str(target_id, "target_id")
        self.loss_paths = paths
        self.format_kind = fmt
        self.resource_manifest = resource_manifest
        self.source_content_sha256 = resource_manifest.content_sha256
        self.meters_per_unit = document.meters_per_unit
        self.up_axis = document.up_axis
        self.gravity_vector = grav
        self.prim_count = int(prim_count)
        self.body_count = len(document.bodies)
        self.collider_count = len(document.colliders)
        self.joint_count = len(document.joints)
        self.mimic_count = len(document.mimics)
        self.fixed_tendon_count = len(document.fixed_tendons)
        self.spatial_tendon_count = len(document.spatial_tendons)
        self.deformable_count = len(document.deformables)
        self.attachment_count = len(document.attachments)
        self.element_filter_count = len(document.element_filters)
        self.document_id = document.document_id
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "usd-physics-source-evidence",
                "source_id": self.source_id,
                "target_id": self.target_id,
                "format_kind": fmt,
                "manifest": resource_manifest.manifest_id,
                "document": document.document_id,
                "prim_count": self.prim_count,
                "loss_paths": list(paths),
            }
        )


@final
class UsdPhysicsReadResult(StrictModule, NonTrainableState):
    """Result of reading one bounded OpenUSD Physics document."""

    document: UsdPhysicsSceneDocument = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    evidence: UsdPhysicsSourceEvidence = eqx.field(static=True)
    resource_manifest: ResourceManifest = eqx.field(static=True)

    @checked
    def __init__(
        self,
        document: UsdPhysicsSceneDocument,
        report: AdapterReport,
        evidence: UsdPhysicsSourceEvidence,
        resource_manifest: ResourceManifest,
        /,
    ) -> None:
        self.document = document
        self.report = report
        self.evidence = evidence
        self.resource_manifest = resource_manifest


@final
class UsdPhysicsWriteResult(StrictModule, NonTrainableState):
    """Result of canonical OpenUSD Physics serialization and optional publication."""

    format_kind: UsdPhysicsFormatKind = eqx.field(static=True)
    data: bytes = eqx.field(static=True)
    text: str | None = eqx.field(static=True)
    content_sha256: str = eqx.field(static=True)
    receipt: PublicationReceipt | None = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)

    @checked
    def __init__(
        self,
        format_kind: UsdPhysicsFormatKind,
        data: bytes,
        text: str | None,
        receipt: PublicationReceipt | None,
        report: AdapterReport,
        /,
    ) -> None:
        fmt = parse(format_kind, UsdPhysicsFormatKind, "format_kind")
        self.format_kind = fmt
        self.data = data
        self.text = text
        self.content_sha256 = hashlib.sha256(data).hexdigest()
        self.receipt = receipt
        self.report = report


@final
class UsdPhysicsDeformableAdaptation(StrictModule, NonTrainableState):
    """Lowered ``OmniPhysicsDeformable`` XPBD/FEM plans, attachments, and filters."""

    tetrahedral_plans: tuple[tuple[str, XPBDTetrahedralPlan], ...]
    tetrahedral_skinning: tuple[tuple[str, TetrahedralSkinningPlan], ...]
    cloth_plans: tuple[tuple[str, XPBDShellClothPlan], ...]
    cloth_skinning: tuple[tuple[str, SurfaceSkinningPlan], ...]
    attachments: tuple[tuple[str, UnifiedDeformableAttachmentPlan], ...]
    element_filter: DeformableElementFilterPlan | None
    body_id_map: tuple[tuple[str, int], ...] = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    evidence: UsdPhysicsSourceEvidence = eqx.field(static=True)
    adaptation_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        tetrahedral_plans: Sequence[tuple[str, XPBDTetrahedralPlan]],
        tetrahedral_skinning: Sequence[tuple[str, TetrahedralSkinningPlan]],
        cloth_plans: Sequence[tuple[str, XPBDShellClothPlan]],
        cloth_skinning: Sequence[tuple[str, SurfaceSkinningPlan]],
        attachments: Sequence[tuple[str, UnifiedDeformableAttachmentPlan]],
        element_filter: DeformableElementFilterPlan | None,
        body_id_map: Sequence[tuple[str, int]],
        report: AdapterReport,
        evidence: UsdPhysicsSourceEvidence,
        adaptation_id: str,
    ) -> None:
        self.tetrahedral_plans = tuple(tetrahedral_plans)
        self.tetrahedral_skinning = tuple(tetrahedral_skinning)
        self.cloth_plans = tuple(cloth_plans)
        self.cloth_skinning = tuple(cloth_skinning)
        self.attachments = tuple(attachments)
        self.element_filter = element_filter
        self.body_id_map = tuple(body_id_map)
        self.report = report
        self.evidence = evidence
        self.adaptation_id = adaptation_id

    def tetrahedral_plan(self, name: str, /) -> XPBDTetrahedralPlan:
        for key, plan in self.tetrahedral_plans:
            if key == name:
                return plan
        raise KeyError(name)

    def cloth_plan(self, name: str, /) -> XPBDShellClothPlan:
        for key, plan in self.cloth_plans:
            if key == name:
                return plan
        raise KeyError(name)

    def attachment_plan(self, name: str, /) -> UnifiedDeformableAttachmentPlan:
        for key, plan in self.attachments:
            if key == name:
                return plan
        raise KeyError(name)


# ---------------------------------------------------------------------------
# Loss accumulator & bounded resource admission helpers.
# ---------------------------------------------------------------------------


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
                f"USD Physics semantic losses exceed the configured {self.maximum}-loss limit.",
            )
        self.items.append(loss)


def _import_loss(
    path: str,
    rationale: str,
    /,
    *,
    changes_interpretation: bool,
    category: _AdapterLossCategory = "unsupported",
    affected_capability_ids: Sequence[str] = (_CAP_ID_EXTENSION,),
) -> AdapterLoss:
    return AdapterLoss(
        path,
        "import",
        category,
        rationale,
        changes_interpretation=changes_interpretation,
        affected_capability_ids=affected_capability_ids,
    )


def _detect_format_kind(
    data: bytes, source_path: str | None, explicit: UsdPhysicsFormatKind | None, /
) -> UsdPhysicsFormatKind:
    if explicit is not None:
        return parse(explicit, UsdPhysicsFormatKind, "format_kind")
    if data.startswith(_USDC_MAGIC):
        return "usdc"
    stripped = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"#usda"):
        return "usda"
    if source_path is not None:
        suffix = Path(source_path).suffix.lower()
        if suffix == ".usda":
            return "usda"
        if suffix == ".usdc":
            return "usdc"
        if suffix == ".usd":
            return "usd"
    _fail(
        AdapterStatus.MALFORMED_SOURCE,
        "Input does not begin with a recognized '#usda' or 'PXR-USDC' header.",
    )


def _relative_target_for_root(path: Path, trusted_root: Path, /) -> Path:
    """Return a path suitable for ``read_bounded_resource`` without following symlinks."""
    if ".." in path.parts or path.is_absolute():
        return path
    if not trusted_root.is_absolute() and path.is_relative_to(trusted_root):
        return path.relative_to(trusted_root)
    return path


def _admit_usd_source(
    source: str | os.PathLike[str] | bytes,
    policy: UsdPhysicsPolicy,
    /,
) -> tuple[BoundedResource, Path | None, Path | None]:
    """Admit bytes, USDA text, or a path strictly through bounded-resource APIs."""
    limits = policy.resource_limits
    if isinstance(source, bytes):
        try:
            resource = bounded_resource_from_bytes(source, limits=limits)
        except ResourceReadError as error:
            _resource_failure(error)
        root = None if policy.trusted_root is None else Path(policy.trusted_root)
        return resource, root, root
    if isinstance(source, str) and (
        "\n" in source or source.lstrip().startswith("#usda")
    ):
        try:
            encoded = source.encode("utf-8", errors="strict")
            resource = bounded_resource_from_bytes(encoded, limits=limits)
        except UnicodeEncodeError as error:
            raise UsdPhysicsAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                "USDA text must be valid UTF-8.",
            ) from error
        except ResourceReadError as error:
            _resource_failure(error)
        root = None if policy.trusted_root is None else Path(policy.trusted_root)
        return resource, root, root
    if isinstance(source, (str, os.PathLike)):
        path = Path(os.fspath(source))
        explicit_root = None if policy.trusted_root is None else Path(policy.trusted_root)
        read_root = path.parent if explicit_root is None else explicit_root
        target: Path = (
            Path(path.name)
            if explicit_root is None and ".." not in path.parts
            else _relative_target_for_root(path, read_root)
        )
        try:
            resource = read_bounded_resource(
                target, trusted_root=read_root, limits=limits
            )
        except ResourceReadError as error:
            _resource_failure(error)
        resolved_dir = (
            path.parent if target.is_absolute() else (read_root / target).parent
        )
        return resource, explicit_root, resolved_dir
    raise TypeError("source must be a file path, bytes, or USDA text string.")


# ---------------------------------------------------------------------------
# Tier 1: Zero-dependency bounded .usda Lexer & Recursive-Descent Parser.
# ---------------------------------------------------------------------------


class _TokKind:
    IDENT: int = 0
    STRING: int = 1
    NUMBER: int = 2
    ASSET: int = 3
    PATH: int = 4
    PUNCT: int = 5
    EOF: int = 6


@dataclass(frozen=True, slots=True)
class _Token:
    kind: int
    value: str
    line: int


@dataclass(frozen=True, slots=True)
class _UsdAssetRef:
    kind: Literal["subLayers", "references", "payload"]
    asset_path: str
    prim_path: str


@dataclass(slots=True)
class _UsdPrimAst:
    specifier: str
    type_name: str
    name: str
    path: str
    api_schemas: list[str]
    metadata: dict[str, Any]
    attributes: dict[str, tuple[str, Any]]
    relationships: dict[str, list[str]]
    children: list[_UsdPrimAst]
    asset_refs: list[_UsdAssetRef]


@dataclass(slots=True)
class _UsdStageAst:
    metadata: dict[str, Any]
    root_prims: list[_UsdPrimAst]
    asset_refs: list[_UsdAssetRef]
    max_depth: int
    prim_count: int
    attribute_count: int


_LIST_OP_PREFIXES: frozenset[str] = frozenset(
    ("prepend", "append", "add", "delete", "explicit")
)
_PRIM_SPECIFIERS: frozenset[str] = frozenset(("def", "over", "class"))
_PROPERTY_QUALIFIERS: frozenset[str] = frozenset(
    ("custom", "uniform", "varying", "prepend", "append", "add", "delete", "explicit")
)
_PUNCT_CHARS: frozenset[str] = frozenset("{}()[],;=:.+-")


def _skip_ws_and_comments(text: str, pos: int, line: int, /) -> tuple[int, int]:
    length = len(text)
    while pos < length:
        ch = text[pos]
        if ch in " \t\r":
            pos += 1
        elif ch == "\n":
            pos += 1
            line += 1
        elif ch == "#":
            end = text.find("\n", pos)
            if end < 0:
                return length, line
            pos = end + 1
            line += 1
        elif ch == "/" and pos + 1 < length and text[pos + 1] == "*":
            end = text.find("*/", pos + 2)
            if end < 0:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated block comment at line {line}.",
                )
            line += text.count("\n", pos, end + 2)
            pos = end + 2
        else:
            break
    return pos, line


_STRING_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
}


def _scan_triple_quoted_string(
    text: str, pos: int, line: int, quote: str, /
) -> tuple[_Token, int, int]:
    start_line = line
    pos += 3
    chars: list[str] = []
    length = len(text)
    delim = quote * 3
    while pos < length:
        if text[pos : pos + 3] == delim:
            return _Token(_TokKind.STRING, "".join(chars), start_line), pos + 3, line
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= length:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Truncated escape in triple-quoted string at line {start_line}.",
                )
            nxt = text[pos + 1]
            if nxt == "\n":
                line += 1
            else:
                chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
            pos += 2
        else:
            if ch == "\n":
                line += 1
            chars.append(ch)
            pos += 1
    _fail(
        AdapterStatus.MALFORMED_SOURCE,
        f"Unterminated triple-quoted string at line {start_line}.",
    )


def _scan_quoted_string(text: str, pos: int, line: int, /) -> tuple[_Token, int, int]:
    quote = text[pos]
    if text[pos : pos + 3] == quote * 3:
        return _scan_triple_quoted_string(text, pos, line, quote)
    start_line = line
    pos += 1
    chars: list[str] = []
    length = len(text)
    while pos < length:
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= length:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Truncated escape at line {start_line}.",
                )
            nxt = text[pos + 1]
            chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
            pos += 2
        elif ch == quote:
            return _Token(_TokKind.STRING, "".join(chars), start_line), pos + 1, line
        elif ch == "\n":
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unterminated string literal at line {start_line}.",
            )
        else:
            chars.append(ch)
            pos += 1
    _fail(
        AdapterStatus.MALFORMED_SOURCE,
        f"Unterminated string literal at line {start_line}.",
    )


def _scan_delimited(
    text: str, pos: int, line: int, open_ch: str, close_ch: str, kind: int, /
) -> tuple[_Token, int, int]:
    start_line = line
    if open_ch == "@" and text[pos : pos + 3] == "@@@":
        end = text.find("@@@", pos + 3)
        if end < 0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unterminated asset path at line {start_line}.",
            )
        content = text[pos + 3 : end]
        return _Token(kind, content, start_line), end + 3, line + content.count("\n")
    end = text.find(close_ch, pos + 1)
    if end < 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unterminated token '{open_ch}' at line {start_line}.",
        )
    content = text[pos + 1 : end]
    if "\n" in content:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Newline inside '{open_ch}...{close_ch}' at line {start_line}.",
        )
    return _Token(kind, content, start_line), end + 1, line


def _scan_number(text: str, pos: int, line: int, /) -> tuple[_Token, int]:
    length = len(text)
    start = pos
    if text[pos] in "+-":
        pos += 1
    while pos < length and text[pos].isdigit():
        pos += 1
    if pos < length and text[pos] == ".":
        pos += 1
        while pos < length and text[pos].isdigit():
            pos += 1
    if pos < length and text[pos] in "eE":
        pos += 1
        if pos < length and text[pos] in "+-":
            pos += 1
        exp_start = pos
        while pos < length and text[pos].isdigit():
            pos += 1
        if pos == exp_start:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Malformed numeric exponent at line {line}.",
            )
    return _Token(_TokKind.NUMBER, text[start:pos], line), pos


def _scan_ident(text: str, pos: int, line: int, /) -> tuple[_Token, int]:
    length = len(text)
    start = pos
    while pos < length and (text[pos].isalnum() or text[pos] in "_:"):
        pos += 1
    return _Token(_TokKind.IDENT, text[start:pos], line), pos


def _is_number_start(text: str, pos: int, /) -> bool:
    ch = text[pos]
    length = len(text)
    if ch.isdigit():
        return True
    if ch == "." and pos + 1 < length and text[pos + 1].isdigit():
        return True
    if ch in "+-" and pos + 1 < length:
        nxt = text[pos + 1]
        if nxt.isdigit():
            return True
        if nxt == "." and pos + 2 < length and text[pos + 2].isdigit():
            return True
    return False


def _tokenize_usda(text: str, /) -> list[_Token]:
    lines = text.splitlines()
    if not lines or not lines[0].lstrip("\ufeff").startswith("#usda "):
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "ASCII USD layer must start with '#usda <version>'.",
        )
    tokens: list[_Token] = []
    pos = len(lines[0])
    line = 1
    length = len(text)
    while pos < length:
        pos, line = _skip_ws_and_comments(text, pos, line)
        if pos >= length:
            break
        ch = text[pos]
        if ch in "\"'":
            tok, pos, line = _scan_quoted_string(text, pos, line)
            tokens.append(tok)
        elif ch == "@":
            tok, pos, line = _scan_delimited(text, pos, line, "@", "@", _TokKind.ASSET)
            tokens.append(tok)
        elif ch == "<":
            tok, pos, line = _scan_delimited(text, pos, line, "<", ">", _TokKind.PATH)
            tokens.append(tok)
        elif _is_number_start(text, pos):
            tok, pos = _scan_number(text, pos, line)
            tokens.append(tok)
        elif ch.isalpha() or ch == "_":
            tok, pos = _scan_ident(text, pos, line)
            tokens.append(tok)
        elif ch in _PUNCT_CHARS:
            tokens.append(_Token(_TokKind.PUNCT, ch, line))
            pos += 1
        else:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unexpected character {ch!r} in USDA source at line {line}.",
            )
    tokens.append(_Token(_TokKind.EOF, "", line))
    return tokens


@dataclass(slots=True)
class _UsdaParser:
    tokens: list[_Token]
    limits: ResourceLimits
    losses: _LossAccumulator
    pos: int = 0
    max_depth: int = 0
    prim_count: int = 0
    attribute_count: int = 0

    def peek(self, offset: int = 0, /) -> _Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self, /) -> _Token:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect_punct(self, char: str, /) -> None:
        tok = self.advance()
        if tok.kind != _TokKind.PUNCT or tok.value != char:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected {char!r} at line {tok.line}, got {tok.value!r}.",
            )

    def match_punct(self, char: str, /) -> bool:
        tok = self.peek()
        if tok.kind == _TokKind.PUNCT and tok.value == char:
            self.pos += 1
            return True
        return False

    def count_attribute(self, /) -> None:
        self.attribute_count += 1
        if self.attribute_count > self.limits.max_attributes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD attribute count exceeds configured limit {self.limits.max_attributes}.",
            )

    def count_prim(self, depth: int, /) -> None:
        if depth > self.max_depth:
            self.max_depth = depth
        if depth > self.limits.max_depth:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD prim nesting depth exceeds configured limit {self.limits.max_depth}.",
            )
        self.prim_count += 1
        if self.prim_count > self.limits.max_nodes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD prim count exceeds configured limit {self.limits.max_nodes}.",
            )

    def parse_stage(self, /) -> _UsdStageAst:
        metadata: dict[str, Any] = {}
        asset_refs: list[_UsdAssetRef] = []
        if self.peek().kind == _TokKind.PUNCT and self.peek().value == "(":
            metadata, asset_refs = self._parse_metadata_block("/")
        prims: list[_UsdPrimAst] = []
        while self.peek().kind != _TokKind.EOF:
            if self.match_punct(";"):
                continue
            prims.append(self._parse_prim("", 1))
        return _UsdStageAst(
            metadata=metadata,
            root_prims=prims,
            asset_refs=asset_refs,
            max_depth=self.max_depth,
            prim_count=self.prim_count,
            attribute_count=self.attribute_count,
        )

    def _parse_metadata_block(
        self, owner_path: str, /
    ) -> tuple[dict[str, Any], list[_UsdAssetRef]]:
        self.expect_punct("(")
        meta: dict[str, Any] = {}
        refs: list[_UsdAssetRef] = []
        while not self.match_punct(")"):
            if self.match_punct(";") or self.match_punct(","):
                continue
            if self.peek().kind == _TokKind.EOF:
                _fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated metadata block '('.")
            self._parse_metadata_entry(owner_path, meta, refs)
        return meta, refs

    def _parse_metadata_entry(
        self, owner_path: str, meta: dict[str, Any], refs: list[_UsdAssetRef], /
    ) -> None:
        tok = self.advance()
        if tok.kind == _TokKind.STRING:
            meta["doc"] = tok.value
            return
        if tok.kind != _TokKind.IDENT:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected metadata key at line {tok.line}, got {tok.value!r}.",
            )
        key = tok.value
        if key in _LIST_OP_PREFIXES:
            nxt = self.advance()
            if nxt.kind != _TokKind.IDENT:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Expected metadata key after {key!r} at line {nxt.line}.",
                )
            key = nxt.value
        if self.match_punct("="):
            val = self._parse_value(depth=1)
        elif self.peek().kind == _TokKind.PUNCT and self.peek().value == "{":
            val = self._parse_dict(depth=1)
        else:
            val = True
        self._merge_metadata_value(owner_path, key, val, meta, refs)

    def _merge_metadata_value(
        self,
        owner_path: str,
        key: str,
        val: Any,
        meta: dict[str, Any],
        refs: list[_UsdAssetRef],
        /,
    ) -> None:
        if key == "apiSchemas":
            existing = list(meta.get("apiSchemas", []))
            if isinstance(val, list):
                existing.extend(str(item) for item in val)
            elif isinstance(val, str):
                existing.append(val)
            meta["apiSchemas"] = existing
        else:
            meta[key] = val
        if key in ("subLayers", "references", "payload"):
            ref_kind: Literal["subLayers", "references", "payload"] = (
                "subLayers"
                if key == "subLayers"
                else "references"
                if key == "references"
                else "payload"
            )
            _collect_asset_refs(val, ref_kind, owner_path, refs)

    def _parse_prim(self, parent_path: str, depth: int, /) -> _UsdPrimAst:
        self.count_prim(depth)
        spec_tok = self.advance()
        if spec_tok.kind != _TokKind.IDENT or spec_tok.value not in _PRIM_SPECIFIERS:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected prim specifier (def/over/class) at line {spec_tok.line}, "
                f"got {spec_tok.value!r}.",
            )
        type_name = ""
        if self.peek().kind == _TokKind.IDENT:
            type_name = self.advance().value
        name_tok = self.advance()
        if name_tok.kind != _TokKind.STRING or not name_tok.value:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected prim name string at line {name_tok.line}.",
            )
        prim_name = name_tok.value
        prim_path = f"{parent_path}/{prim_name}"
        meta: dict[str, Any] = {}
        refs: list[_UsdAssetRef] = []
        if self.peek().kind == _TokKind.PUNCT and self.peek().value == "(":
            meta, refs = self._parse_metadata_block(prim_path)
        api_schemas = list(meta.get("apiSchemas", []))
        prim = _UsdPrimAst(
            specifier=spec_tok.value,
            type_name=type_name,
            name=prim_name,
            path=prim_path,
            api_schemas=api_schemas,
            metadata=meta,
            attributes={},
            relationships={},
            children=[],
            asset_refs=refs,
        )
        self.expect_punct("{")
        self._parse_prim_body(prim, depth)
        return prim

    def _parse_prim_body(self, prim: _UsdPrimAst, depth: int, /) -> None:
        while not self.match_punct("}"):
            tok = self.peek()
            if tok.kind == _TokKind.EOF:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated prim block {prim.path!r}.",
                )
            if self.match_punct(";"):
                continue
            if tok.kind == _TokKind.IDENT and tok.value in _PRIM_SPECIFIERS:
                prim.children.append(self._parse_prim(prim.path, depth + 1))
            elif tok.kind == _TokKind.IDENT and tok.value == "variantSet":
                self._skip_variant_set(prim.path)
            elif tok.kind == _TokKind.IDENT and tok.value == "reorder":
                self._skip_reorder()
            else:
                self._parse_property(prim)

    def _skip_variant_set(self, prim_path: str, /) -> None:
        self.advance()  # variantSet
        vname = self.advance()
        self.expect_punct("=")
        self._skip_balanced_braces()
        self.losses.append(
            _import_loss(
                f"{prim_path}/variantSet/{vname.value}",
                "USD variantSet declarations are not evaluated by the static physics importer.",
                changes_interpretation=True,
            )
        )

    def _skip_reorder(self, /) -> None:
        self.advance()  # reorder
        self.advance()  # nameChildren / properties
        if self.match_punct("="):
            self._parse_value(depth=1)

    def _skip_balanced_braces(self, /) -> None:
        self.expect_punct("{")
        nest = 1
        while nest > 0:
            tok = self.advance()
            if tok.kind == _TokKind.EOF:
                _fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated '{' block in USDA.")
            if tok.kind == _TokKind.PUNCT and tok.value == "{":
                nest += 1
            elif tok.kind == _TokKind.PUNCT and tok.value == "}":
                nest -= 1

    def _parse_property(self, prim: _UsdPrimAst, /) -> None:
        self.count_attribute()
        while (
            self.peek().kind == _TokKind.IDENT
            and self.peek().value in _PROPERTY_QUALIFIERS
        ):
            self.advance()
        head = self.advance()
        if head.kind != _TokKind.IDENT:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected property type or 'rel' at line {head.line}, got {head.value!r}.",
            )
        if head.value == "rel":
            self._parse_relationship(prim)
            return
        self._parse_attribute(prim, head.value)

    def _parse_relationship(self, prim: _UsdPrimAst, /) -> None:
        name_tok = self.advance()
        if name_tok.kind != _TokKind.IDENT:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected relationship name at line {name_tok.line}.",
            )
        targets: list[str] = []
        if self.match_punct("="):
            val = self._parse_value(depth=1)
            targets = _extract_path_targets(val)
        if self.peek().kind == _TokKind.PUNCT and self.peek().value == "(":
            _, extra_refs = self._parse_metadata_block(f"{prim.path}.{name_tok.value}")
            prim.asset_refs.extend(extra_refs)
        prim.relationships[name_tok.value] = targets

    def _parse_attribute(self, prim: _UsdPrimAst, type_name: str, /) -> None:
        if self.match_punct("["):
            self.expect_punct("]")
            type_name = f"{type_name}[]"
        name_tok = self.advance()
        if name_tok.kind != _TokKind.IDENT:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected attribute name at line {name_tok.line}, got {name_tok.value!r}.",
            )
        attr_name = name_tok.value
        is_time_samples = False
        if self.match_punct("."):
            suffix_tok = self.advance()
            if suffix_tok.value == "timeSamples":
                is_time_samples = True
            else:
                attr_name = f"{attr_name}.{suffix_tok.value}"
        val: Any = None
        if self.match_punct("="):
            if is_time_samples:
                val = self._parse_time_samples(prim.path, attr_name)
            else:
                val = self._parse_value(depth=1)
        if self.peek().kind == _TokKind.PUNCT and self.peek().value == "(":
            _, extra_refs = self._parse_metadata_block(f"{prim.path}.{attr_name}")
            prim.asset_refs.extend(extra_refs)
        prim.attributes[attr_name] = (type_name, val)

    def _parse_time_samples(self, prim_path: str, attr_name: str, /) -> Any:
        self.expect_punct("{")
        samples: list[tuple[float, Any]] = []
        while not self.match_punct("}"):
            if self.match_punct(","):
                continue
            if self.peek().kind == _TokKind.EOF:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated timeSamples block on {prim_path}.{attr_name}.",
                )
            time_val = self._parse_value(depth=1)
            if isinstance(time_val, bool) or not isinstance(time_val, (int, float)):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Invalid non-numeric timeSamples key {time_val!r} on "
                    f"{prim_path}.{attr_name}.",
                )
            t_float = float(time_val)
            if not math.isfinite(t_float):
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Non-finite timeSamples key {time_val!r} on {prim_path}.{attr_name}.",
                )
            self.expect_punct(":")
            sample_val = self._parse_value(depth=1)
            samples.append((t_float, sample_val))
        if len(samples) > 1:
            self.losses.append(
                _import_loss(
                    f"{prim_path}.{attr_name}.timeSamples",
                    "Time-varying USD attribute samples were collapsed to the first time sample.",
                    changes_interpretation=True,
                    category="transformed",
                    affected_capability_ids=(_CAP_ID_TIME_SAMPLES,),
                )
            )
        return samples[0][1] if samples else None

    def _parse_value(self, *, depth: int) -> Any:
        if depth > self.limits.max_depth:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD value nesting exceeds configured depth limit {self.limits.max_depth}.",
            )
        tok = self.peek()
        if tok.kind == _TokKind.NUMBER:
            return _parse_number_literal(self.advance().value)
        if tok.kind == _TokKind.STRING:
            return self.advance().value
        if tok.kind == _TokKind.ASSET:
            return _AssetLiteral(self.advance().value)
        if tok.kind == _TokKind.PATH:
            return _PathLiteral(self.advance().value)
        if tok.kind == _TokKind.IDENT:
            return self._parse_ident_value()
        if tok.kind == _TokKind.PUNCT:
            return self._parse_punct_value(depth=depth)
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unexpected token {tok.value!r} while parsing value at line {tok.line}.",
        )

    def _parse_ident_value(self, /) -> Any:
        val = self.advance().value
        if val == "true":
            return True
        if val == "false":
            return False
        if val == "None":
            return None
        if val == "inf":
            return math.inf
        if val == "nan":
            return math.nan
        return val

    def _parse_punct_value(self, *, depth: int) -> Any:
        tok = self.peek()
        if tok.value == "(":
            return self._parse_tuple(depth=depth)
        if tok.value == "[":
            return self._parse_list(depth=depth)
        if tok.value == "{":
            return self._parse_dict(depth=depth)
        if tok.value in "+-":
            sign = -1.0 if self.advance().value == "-" else 1.0
            nxt = self.advance()
            if nxt.kind == _TokKind.IDENT and nxt.value == "inf":
                return sign * math.inf
            if nxt.kind == _TokKind.NUMBER:
                return sign * float(nxt.value)
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unexpected token {nxt.value!r} after unary sign at line {nxt.line}.",
            )
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unexpected punctuation {tok.value!r} in value at line {tok.line}.",
        )

    def _parse_tuple(self, *, depth: int) -> tuple[Any, ...]:
        self.expect_punct("(")
        items: list[Any] = []
        while not self.match_punct(")"):
            if self.peek().kind == _TokKind.EOF:
                _fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated tuple '('.")
            items.append(self._parse_value(depth=depth + 1))
            self.match_punct(",")
        return tuple(items)

    def _parse_list(self, *, depth: int) -> list[Any]:
        self.expect_punct("[")
        items: list[Any] = []
        while not self.match_punct("]"):
            if self.peek().kind == _TokKind.EOF:
                _fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated array '['.")
            items.append(self._parse_value(depth=depth + 1))
            self.match_punct(",")
        return items

    def _parse_dict(self, *, depth: int) -> dict[str, Any]:
        self.expect_punct("{")
        out: dict[str, Any] = {}
        while not self.match_punct("}"):
            if self.match_punct(",") or self.match_punct(";"):
                continue
            if self.peek().kind == _TokKind.EOF:
                _fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated dictionary '{'.")
            first = self.advance()
            if first.kind == _TokKind.IDENT and self.match_punct("["):
                # Array-typed dict entry: `<type>[] <key> = <val>`
                self.expect_punct("]")
                key_tok = self.advance()
                if key_tok.kind not in (_TokKind.IDENT, _TokKind.STRING):
                    _fail(
                        AdapterStatus.MALFORMED_SOURCE,
                        f"Expected dictionary key after '{first.value}[]' at line {key_tok.line}.",
                    )
                key = key_tok.value
            elif first.kind == _TokKind.IDENT and self.peek().kind in (
                _TokKind.IDENT,
                _TokKind.STRING,
            ):
                # Scalar-typed dict entry: `<type> <key> = <val>`
                key = self.advance().value
            elif first.kind in (_TokKind.IDENT, _TokKind.STRING):
                key = first.value
            else:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Expected dictionary key at line {first.line}, got {first.value!r}.",
                )
            if self.match_punct("=") or self.match_punct(":"):
                out[key] = self._parse_value(depth=depth + 1)
            elif self.peek().kind == _TokKind.PUNCT and self.peek().value == "{":
                out[key] = self._parse_dict(depth=depth + 1)
            else:
                out[key] = None
        return out


@dataclass(frozen=True, slots=True)
class _AssetLiteral:
    path: str


@dataclass(frozen=True, slots=True)
class _PathLiteral:
    path: str


def _parse_number_literal(text: str, /) -> int | float:
    if "." not in text and "e" not in text and "E" not in text:
        return int(text)
    return float(text)


def _extract_path_targets(val: Any, /) -> list[str]:
    if isinstance(val, _PathLiteral):
        return [val.path]
    if isinstance(val, list):
        return [item.path for item in val if isinstance(item, _PathLiteral)]
    if isinstance(val, str) and val.startswith("/"):
        return [val]
    return []


def _collect_asset_refs(
    val: Any,
    kind: Literal["subLayers", "references", "payload"],
    owner_path: str,
    out: list[_UsdAssetRef],
    /,
) -> None:
    if isinstance(val, _AssetLiteral):
        out.append(_UsdAssetRef(kind, val.path, owner_path))
    elif isinstance(val, (list, tuple)):
        for item in val:
            _collect_asset_refs(item, kind, owner_path, out)


# ---------------------------------------------------------------------------
# External asset path security confinement & bounded recursive layer loading.
# ---------------------------------------------------------------------------


type _LayerFileKey = tuple[int | None, int | None, str]


@dataclass(slots=True)
class _LayerResolutionState:
    policy: UsdPhysicsPolicy
    trusted_root: Path | None
    losses: _LossAccumulator
    budget: list[int]
    in_stack: set[_LayerFileKey]
    memo: dict[_LayerFileKey, tuple[_UsdStageAst, int]]
    admitted_by_path: dict[Path, _LayerFileKey]


def _validate_external_asset_path(
    ref: _UsdAssetRef,
    policy: UsdPhysicsPolicy,
    trusted_root: Path | None,
    source_dir: Path | None,
    /,
) -> Path:
    raw = ref.asset_path.strip()
    if not raw or "\x00" in raw or "\\" in raw or "://" in raw:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} path {raw!r} at {ref.prim_path!r} is refused.",
        )
    if not policy.allow_external_layers:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} path {raw!r} refused because allow_external_layers=False.",
        )
    if trusted_root is None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} path {raw!r} requires an explicit trusted_root.",
        )
    posix = PurePosixPath(raw)
    if any(part == ".." for part in posix.parts):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"External USD {ref.kind} path {raw!r} escapes trusted_root via traversal.",
        )
    if posix.is_absolute():
        candidate = Path(raw)
        abs_root = Path(os.path.abspath(trusted_root))
        if not candidate.is_relative_to(abs_root):
            _fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"Absolute USD {ref.kind} path {raw!r} lies outside trusted_root.",
            )
        return candidate
    base = trusted_root if source_dir is None else source_dir
    return base / Path(*posix.parts)


def _all_stage_asset_refs(stage: _UsdStageAst, /) -> list[_UsdAssetRef]:
    refs = list(stage.asset_refs)
    stack = list(stage.root_prims)
    while stack:
        prim = stack.pop()
        refs.extend(prim.asset_refs)
        stack.extend(prim.children)
    return refs


def _rebase_path_str(target: str, old_prefix: str, new_prefix: str, /) -> str:
    if not old_prefix or old_prefix == new_prefix:
        return target
    if target == old_prefix:
        return new_prefix
    if target.startswith(f"{old_prefix}/"):
        return f"{new_prefix}{target[len(old_prefix) :]}"
    return target


def _clone_prim_ast(
    prim: _UsdPrimAst,
    /,
    *,
    old_prefix: str = "",
    new_prefix: str = "",
) -> _UsdPrimAst:
    rebased_path = _rebase_path_str(prim.path, old_prefix, new_prefix)
    rebased_rels = {
        k: [_rebase_path_str(t, old_prefix, new_prefix) for t in targets]
        for k, targets in prim.relationships.items()
    }
    cloned_children = [
        _clone_prim_ast(child, old_prefix=old_prefix, new_prefix=new_prefix)
        for child in prim.children
    ]
    return _UsdPrimAst(
        specifier=prim.specifier,
        type_name=prim.type_name,
        name=prim.name,
        path=rebased_path,
        api_schemas=list(prim.api_schemas),
        metadata=dict(prim.metadata),
        attributes=dict(prim.attributes),
        relationships=rebased_rels,
        children=cloned_children,
        asset_refs=[],
    )


def _merge_prim_into(existing: _UsdPrimAst, src: _UsdPrimAst, /) -> None:
    if not existing.type_name and src.type_name:
        existing.type_name = src.type_name
    for schema in src.api_schemas:
        if schema not in existing.api_schemas:
            existing.api_schemas.append(schema)
    for k, v in src.attributes.items():
        existing.attributes.setdefault(k, v)
    for k, v in src.relationships.items():
        existing.relationships.setdefault(k, v)
    _merge_prim_lists(existing.children, src.children)


def _merge_prim_lists(
    target: list[_UsdPrimAst], incoming: Sequence[_UsdPrimAst], /
) -> None:
    by_name = {prim.name: prim for prim in target}
    for src in incoming:
        existing = by_name.get(src.name)
        if existing is None:
            target.append(src)
            by_name[src.name] = src
        else:
            _merge_prim_into(existing, src)


def _find_prim_by_path(
    prims: Sequence[_UsdPrimAst], target_path: str, /
) -> _UsdPrimAst | None:
    parts = [part for part in PurePosixPath(target_path).parts if part != "/"]
    if not parts:
        return None
    current_list: Sequence[_UsdPrimAst] = prims
    found: _UsdPrimAst | None = None
    for part in parts:
        found = next((p for p in current_list if p.name == part), None)
        if found is None:
            return None
        current_list = found.children
    return found


def _ensure_prim_ast(roots: list[_UsdPrimAst], target_path: str, /) -> _UsdPrimAst:
    parts = [part for part in PurePosixPath(target_path).parts if part != "/"]
    if not parts:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Invalid USD prim target path {target_path!r}.",
        )
    current_list = roots
    cur_path = ""
    node: _UsdPrimAst | None = None
    for part in parts:
        cur_path = f"{cur_path}/{part}"
        node = next((p for p in current_list if p.name == part), None)
        if node is None:
            node = _UsdPrimAst(
                specifier="over",
                type_name="",
                name=part,
                path=cur_path,
                api_schemas=[],
                metadata={},
                attributes={},
                relationships={},
                children=[],
                asset_refs=[],
            )
            current_list.append(node)
        current_list = node.children
    if node is None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Invalid USD prim target path {target_path!r}.",
        )
    return node


def _select_referenced_root_prim(sub_stage: _UsdStageAst, /) -> _UsdPrimAst | None:
    default_name = sub_stage.metadata.get("defaultPrim")
    if isinstance(default_name, str) and default_name:
        for prim in sub_stage.root_prims:
            if prim.name == default_name:
                return prim
    if len(sub_stage.root_prims) == 1:
        return sub_stage.root_prims[0]
    return None


def _compose_external_stage(
    stage: _UsdStageAst, sub_stage: _UsdStageAst, ref: _UsdAssetRef, /
) -> None:
    if ref.kind == "subLayers" or ref.prim_path == "/" or "." in ref.prim_path:
        cloned_roots = [_clone_prim_ast(prim) for prim in sub_stage.root_prims]
        _merge_prim_lists(stage.root_prims, cloned_roots)
        return
    host_prim = _find_prim_by_path(stage.root_prims, ref.prim_path)
    if host_prim is None:
        host_prim = _ensure_prim_ast(stage.root_prims, ref.prim_path)
    selected = _select_referenced_root_prim(sub_stage)
    if selected is not None:
        cloned = _clone_prim_ast(
            selected, old_prefix=selected.path, new_prefix=host_prim.path
        )
        _merge_prim_into(host_prim, cloned)
        return
    rebased_children = [
        _clone_prim_ast(
            prim, old_prefix=prim.path, new_prefix=f"{host_prim.path}/{prim.name}"
        )
        for prim in sub_stage.root_prims
    ]
    _merge_prim_lists(host_prim.children, rebased_children)


def _compute_max_prim_depth(prims: Sequence[_UsdPrimAst], /) -> int:
    max_depth = 0
    stack: list[tuple[_UsdPrimAst, int]] = [(prim, 1) for prim in prims]
    while stack:
        prim, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        for child in prim.children:
            stack.append((child, depth + 1))
    return max_depth


def _load_external_layer(
    ref: _UsdAssetRef,
    candidate: Path,
    stage: _UsdStageAst,
    remaining_depth: int,
    state: _LayerResolutionState,
    /,
) -> tuple[_UsdStageAst, int]:
    if remaining_depth <= 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"External USD layer nesting exceeds configured depth limit "
            f"{state.policy.max_depth}.",
        )
    cached_key = state.admitted_by_path.get(candidate)
    if cached_key is not None:
        if cached_key in state.in_stack:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Cyclic external USD layer reference detected for {ref.asset_path!r}.",
            )
        cached_stage, cached_height = state.memo[cached_key]
        if cached_height >= remaining_depth:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"External USD layer nesting exceeds configured depth limit "
                f"{state.policy.max_depth}.",
            )
        return cached_stage, cached_height
    if state.trusted_root is None:
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "External USD layer admission requires trusted_root.",
        )
    if state.budget[0] <= 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "Combined USD layers exceed configured max_bytes limit.",
        )
    sub_limits = ResourceLimits(
        max_bytes=state.budget[0],
        max_depth=remaining_depth,
        max_nodes=max(1, state.policy.max_prims - stage.prim_count),
        max_attributes=max(0, state.policy.max_attributes - stage.attribute_count),
        max_losses=state.policy.max_losses,
    )
    sub_target = _relative_target_for_root(candidate, state.trusted_root)
    try:
        sub_res = read_bounded_resource(
            sub_target, trusted_root=state.trusted_root, limits=sub_limits
        )
    except ResourceReadError as error:
        _resource_failure(error)
    file_key: _LayerFileKey = (
        sub_res.manifest.file_device,
        sub_res.manifest.file_inode,
        sub_res.manifest.content_sha256,
    )
    if file_key in state.in_stack:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"Cyclic external USD layer reference detected for {ref.asset_path!r}.",
        )
    if file_key in state.memo:
        state.admitted_by_path[candidate] = file_key
        cached_stage, cached_height = state.memo[file_key]
        if cached_height >= remaining_depth:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"External USD layer nesting exceeds configured depth limit "
                f"{state.policy.max_depth}.",
            )
        return cached_stage, cached_height
    state.budget[0] -= len(sub_res.data)
    if state.budget[0] < 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "Combined USD layers exceed configured max_bytes limit.",
        )
    state.in_stack.add(file_key)
    try:
        sub_fmt = _detect_format_kind(sub_res.data, sub_res.manifest.source_path, None)
        sub_stage = _parse_stage_bytes(
            sub_res.data,
            sub_fmt,
            sub_limits,
            state.losses,
            state.policy,
            state.trusted_root,
            candidate.parent,
        )
        sub_height = _resolve_external_layers(
            sub_stage, candidate.parent, remaining_depth - 1, state
        )
    finally:
        state.in_stack.remove(file_key)
    state.memo[file_key] = (sub_stage, sub_height)
    state.admitted_by_path[candidate] = file_key
    return sub_stage, sub_height


def _resolve_external_layers(
    stage: _UsdStageAst,
    source_dir: Path | None,
    remaining_depth: int,
    state: _LayerResolutionState,
    /,
) -> int:
    refs = _all_stage_asset_refs(stage)
    max_child_height = 0
    for ref in refs:
        candidate = _validate_external_asset_path(
            ref, state.policy, state.trusted_root, source_dir
        )
        sub_stage, sub_height = _load_external_layer(
            ref, candidate, stage, remaining_depth, state
        )
        max_child_height = max(max_child_height, 1 + sub_height)
        stage.prim_count += sub_stage.prim_count
        stage.attribute_count += sub_stage.attribute_count
        if stage.prim_count > state.policy.max_prims:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Combined USD prim count exceeds limit {state.policy.max_prims}.",
            )
        if stage.attribute_count > state.policy.max_attributes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Combined USD attribute count exceeds limit {state.policy.max_attributes}.",
            )
        _compose_external_stage(stage, sub_stage, ref)
        stage.max_depth = max(stage.max_depth, _compute_max_prim_depth(stage.root_prims))
        if stage.max_depth > state.policy.max_depth:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Combined USD prim depth exceeds limit {state.policy.max_depth}.",
            )
    return max_child_height


# ---------------------------------------------------------------------------
# Tier 2: Optional binary .usdc/.usd reading & writing via pxr.
# ---------------------------------------------------------------------------


@runtime_checkable
class _PxrQuaternion(Protocol):
    def GetReal(self) -> float: ...
    def GetImaginary(self) -> Sequence[float]: ...


def _require_pxr_modules(capability: str, /) -> tuple[Any, Any]:
    avail = usd_pxr_availability()
    if not avail.available:
        raise UsdPhysicsAdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            f"Binary OpenUSD (.usdc/.usd) support requires optional 'usd-core' (pxr.Usd): {avail.reason}",
        )
    try:
        usd_mod = import_backend_module(avail, capability, "pxr.Usd")
        sdf_mod = import_backend_module(avail, capability, "pxr.Sdf")
    except BackendUnavailableError as error:
        raise UsdPhysicsAdapterError(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE, str(error)
        ) from error
    return usd_mod, sdf_mod


def _iter_pxr_prim_specs(container: Any, /) -> Iterable[Any]:
    if isinstance(container, Mapping):
        return container.values()
    if isinstance(container, Iterable):
        return container
    return ()


def _collect_pxr_list_op_refs(
    list_op: Any,
    kind: Literal["references", "payload"],
    prim_path: str,
    out: list[_UsdAssetRef],
    /,
) -> None:
    if list_op is None:
        return
    for bucket in (
        list_op.explicitItems,
        list_op.prependedItems,
        list_op.appendedItems,
        list_op.addedItems,
    ):
        for item in bucket:
            asset_path = str(item.assetPath)
            if asset_path:
                out.append(_UsdAssetRef(kind, asset_path, prim_path))


def _strip_pxr_list_op_externals(list_op: Any, /) -> None:
    if list_op is None:
        return
    explicit = list(list_op.explicitItems)
    prepended = list(list_op.prependedItems)
    appended = list(list_op.appendedItems)
    added = list(list_op.addedItems)
    has_ext = any(
        str(item.assetPath)
        for bucket in (explicit, prepended, appended, added)
        for item in bucket
    )
    if not has_ext:
        return
    list_op.ClearEdits()
    kept_explicit = [item for item in explicit if not str(item.assetPath)]
    kept_prepended = [item for item in prepended if not str(item.assetPath)]
    kept_appended = [item for item in appended if not str(item.assetPath)]
    kept_added = [item for item in added if not str(item.assetPath)]
    if kept_explicit:
        list_op.explicitItems = kept_explicit
    if kept_prepended:
        list_op.prependedItems = kept_prepended
    if kept_appended:
        list_op.appendedItems = kept_appended
    if kept_added:
        list_op.addedItems = kept_added


def _scan_pxr_external_arcs(
    layer: Any, limits: ResourceLimits | None = None, /
) -> list[_UsdAssetRef]:
    """Scan a ``pxr.Sdf.Layer`` for all external subLayers, references, and payloads."""
    refs: list[_UsdAssetRef] = [
        _UsdAssetRef("subLayers", str(path), "/")
        for path in layer.subLayerPaths
        if str(path)
    ]
    stack: list[tuple[Any, int]] = [
        (spec, 1) for spec in _iter_pxr_prim_specs(layer.rootPrims)
    ]
    visited_specs = 0
    while stack:
        spec, depth = stack.pop()
        visited_specs += 1
        if limits is not None:
            if depth > limits.max_depth:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"USD prim depth exceeds limit {limits.max_depth}.",
                )
            if visited_specs > limits.max_nodes:
                _fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"USD prim count exceeds limit {limits.max_nodes}.",
                )
        prim_path = str(spec.path)
        _collect_pxr_list_op_refs(spec.referenceList, "references", prim_path, refs)
        _collect_pxr_list_op_refs(spec.payloadList, "payload", prim_path, refs)
        for child in _iter_pxr_prim_specs(spec.nameChildren):
            stack.append((child, depth + 1))
    return refs


def _strip_pxr_external_arcs(layer: Any, /) -> None:
    """Remove all external subLayer, reference, and payload arcs from an in-memory layer."""
    if layer.subLayerPaths:
        layer.subLayerPaths.clear()
    stack: list[Any] = list(_iter_pxr_prim_specs(layer.rootPrims))
    while stack:
        spec = stack.pop()
        _strip_pxr_list_op_externals(spec.referenceList)
        _strip_pxr_list_op_externals(spec.payloadList)
        stack.extend(_iter_pxr_prim_specs(spec.nameChildren))


def _pxr_convert_value(value: Any, sdf_mod: Any, /) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, _PxrQuaternion):
        imag = value.GetImaginary()
        return (float(value.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
    if isinstance(value, sdf_mod.AssetPath):
        return _AssetLiteral(str(value.path))
    if isinstance(value, Sequence):
        return [_pxr_convert_value(item, sdf_mod) for item in value]
    if isinstance(value, Iterable):
        return tuple(_pxr_convert_value(item, sdf_mod) for item in value)
    return str(value)


def _extract_pxr_prim(
    prim: Any,
    depth: int,
    limits: ResourceLimits,
    counters: list[int],
    usd_mod: Any,
    sdf_mod: Any,
    prim_refs_by_path: dict[str, list[_UsdAssetRef]],
    /,
) -> _UsdPrimAst:
    counters[0] = max(counters[0], depth)
    counters[1] += 1
    if depth > limits.max_depth:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"USD prim depth exceeds limit {limits.max_depth}.",
        )
    if counters[1] > limits.max_nodes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"USD prim count exceeds limit {limits.max_nodes}.",
        )
    prim_path = str(prim.GetPath())
    api_schemas = [str(s) for s in prim.GetAppliedSchemas()]
    attrs: dict[str, tuple[str, Any]] = {}
    rels: dict[str, list[str]] = {}
    for prop in prim.GetProperties():
        counters[2] += 1
        if counters[2] > limits.max_attributes:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD attribute count exceeds limit {limits.max_attributes}.",
            )
        pname = str(prop.GetName())
        if isinstance(prop, usd_mod.Relationship):
            rels[pname] = [str(t) for t in prop.GetTargets()]
        elif isinstance(prop, usd_mod.Attribute) and prop.HasAuthoredValueOpinion():
            attrs[pname] = (
                str(prop.GetTypeName()),
                _pxr_convert_value(prop.Get(), sdf_mod),
            )
    children = [
        _extract_pxr_prim(
            child, depth + 1, limits, counters, usd_mod, sdf_mod, prim_refs_by_path
        )
        for child in prim.GetChildren()
    ]
    return _UsdPrimAst(
        specifier="def",
        type_name=str(prim.GetTypeName()),
        name=str(prim.GetName()),
        path=prim_path,
        api_schemas=api_schemas,
        metadata={},
        attributes=attrs,
        relationships=rels,
        children=children,
        asset_refs=prim_refs_by_path.pop(prim_path, []),
    )


def _parse_pxr_binary_bytes(
    data: bytes,
    format_kind: UsdPhysicsFormatKind,
    limits: ResourceLimits,
    policy: UsdPhysicsPolicy,
    trusted_root: Path | None,
    source_dir: Path | None = None,
    /,
) -> _UsdStageAst:
    usd_mod, sdf_mod = _require_pxr_modules("usd-binary-read")
    suffix = ".usdc" if format_kind == "usdc" else ".usd"
    with tempfile.TemporaryDirectory(prefix="phydrax-usd-") as tmpdir:
        staged = Path(tmpdir) / f"stage{suffix}"
        staged.write_bytes(data)
        layer = sdf_mod.Layer.FindOrOpen(str(staged))
        if layer is None:
            _fail(AdapterStatus.MALFORMED_SOURCE, "pxr failed to open binary USD layer.")
        all_refs = _scan_pxr_external_arcs(layer, limits)
        for ref in all_refs:
            _validate_external_asset_path(ref, policy, trusted_root, source_dir)
        # Strip external arcs in memory before Stage.Open so pxr never performs
        # direct filesystem I/O bypassing read_bounded_resource (O_NOFOLLOW).
        _strip_pxr_external_arcs(layer)
        stage_refs: list[_UsdAssetRef] = []
        prim_refs_by_path: dict[str, list[_UsdAssetRef]] = {}
        for ref in all_refs:
            if ref.kind == "subLayers" or ref.prim_path == "/":
                stage_refs.append(ref)
            else:
                prim_refs_by_path.setdefault(ref.prim_path, []).append(ref)
        stage = usd_mod.Stage.Open(layer, usd_mod.Stage.LoadNone)
        try:
            meta: dict[str, Any] = {}
            if stage.HasDefaultPrim():
                meta["defaultPrim"] = str(stage.GetDefaultPrim().GetName())
            if layer.HasMetadata("metersPerUnit"):
                meta["metersPerUnit"] = float(layer.GetMetadata("metersPerUnit"))
            if layer.HasMetadata("upAxis"):
                meta["upAxis"] = str(layer.GetMetadata("upAxis"))
            counters = [0, 0, 0]
            roots = [
                _extract_pxr_prim(
                    child, 1, limits, counters, usd_mod, sdf_mod, prim_refs_by_path
                )
                for child in stage.GetPseudoRoot().GetChildren()
            ]
        finally:
            del stage
            del layer
    # Preserve any external refs attached to pure `over` prim specs not returned by GetChildren().
    for leftover in prim_refs_by_path.values():
        stage_refs.extend(leftover)
    return _UsdStageAst(
        metadata=meta,
        root_prims=roots,
        asset_refs=stage_refs,
        max_depth=counters[0],
        prim_count=counters[1],
        attribute_count=counters[2],
    )


def _export_pxr_binary_bytes(
    usda_text: str, format_kind: UsdPhysicsFormatKind, /
) -> bytes:
    _, sdf_mod = _require_pxr_modules("usd-binary-write")
    suffix = ".usdc" if format_kind == "usdc" else ".usd"
    with tempfile.TemporaryDirectory(prefix="phydrax-usd-out-") as tmpdir:
        src = Path(tmpdir) / "canonical.usda"
        dst = Path(tmpdir) / f"output{suffix}"
        src.write_text(usda_text, encoding="utf-8")
        layer = sdf_mod.Layer.FindOrOpen(str(src))
        if layer is None:
            _fail(
                AdapterStatus.MALFORMED_SOURCE, "pxr failed to open canonical USDA stage."
            )
        try:
            layer.Export(str(dst), args={"format": "usdc"})
            return dst.read_bytes()
        finally:
            del layer


def _parse_stage_bytes(
    data: bytes,
    format_kind: UsdPhysicsFormatKind,
    limits: ResourceLimits,
    losses: _LossAccumulator,
    policy: UsdPhysicsPolicy,
    trusted_root: Path | None,
    source_dir: Path | None = None,
    /,
) -> _UsdStageAst:
    match format_kind:
        case "usda":
            try:
                text = data.decode("utf-8", errors="strict")
            except UnicodeDecodeError as error:
                raise UsdPhysicsAdapterError(
                    AdapterStatus.MALFORMED_SOURCE,
                    "USDA source must be valid UTF-8.",
                ) from error
            tokens = _tokenize_usda(text)
            parser = _UsdaParser(tokens=tokens, limits=limits, losses=losses)
            return parser.parse_stage()
        case "usdc" | "usd":
            return _parse_pxr_binary_bytes(
                data, format_kind, limits, policy, trusted_root, source_dir
            )
        case _ as unreachable:
            assert_never(unreachable)


# ---------------------------------------------------------------------------
# Section 7: AST -> Canonical UsdPhysicsSceneDocument Semantic Extractor.
# ---------------------------------------------------------------------------


_KNOWN_EXACT_SCHEMAS: frozenset[str] = frozenset(
    (
        "PhysicsRigidBodyAPI",
        "PhysicsCollisionAPI",
        "PhysicsMeshCollisionAPI",
        "PhysicsMassAPI",
        "PhysicsMaterialAPI",
        "PhysicsArticulationRootAPI",
        "PhysicsFilteredPairsAPI",
        "OmniPhysicsDeformableBodyAPI",
        "OmniPhysicsVolumeDeformableSimAPI",
        "OmniPhysicsSurfaceDeformableSimAPI",
        "OmniPhysicsDeformableMaterialAPI",
        "OmniPhysicsSurfaceDeformableMaterialAPI",
        "OmniPhysicsElementCollisionFilterAPI",
        "PhysxArticulationAPI",
        "PhysxJointAPI",
        "PhysxMimicJointAPI",
        "PhysxSDFMeshCollisionAPI",
        "PhysxDrivePerformanceEnvelopeAPI",
        "PhysxMaterialAPI",
        "PhysxRigidBodyAPI",
        "PhysxCollisionAPI",
        "MaterialBindingAPI",
    )
)

_KNOWN_MULTI_APPLY_PREFIXES: tuple[str, ...] = (
    "PhysicsDriveAPI:",
    "PhysicsLimitAPI:",
    "PhysxMimicJointAPI:",
    "PhysxTendonAxisRootAPI:",
    "PhysxTendonAxisAPI:",
    "PhysxTendonAttachmentRootAPI:",
    "PhysxTendonAttachmentAPI:",
    "PhysxTendonAttachmentLeafAPI:",
    "PhysxDrivePerformanceEnvelopeAPI:",
)

_KNOWN_PRIM_TYPES: frozenset[str] = frozenset(
    (
        "",
        "Xform",
        "Scope",
        "Material",
        "Sphere",
        "Capsule",
        "Cube",
        "Cylinder",
        "Cone",
        "Mesh",
        "TetMesh",
        "PhysicsScene",
        "PhysicsFixedJoint",
        "PhysicsRevoluteJoint",
        "PhysicsPrismaticJoint",
        "PhysicsSphericalJoint",
        "PhysicsDistanceJoint",
        "PhysicsD6Joint",
        "OmniPhysicsAttachment",
        "OmniPhysicsVtxTetAttachment",
        "OmniPhysicsVtxTriAttachment",
        "OmniPhysicsVtxXformAttachment",
        "OmniPhysicsTetXformAttachment",
        "OmniPhysicsTriXformAttachment",
        "OmniPhysicsVtxVtxAttachment",
        "OmniPhysicsElementCollisionFilter",
    )
)

_JOINT_TYPE_TO_KIND: dict[str, UsdPhysicsJointKind] = {
    "PhysicsFixedJoint": "fixed",
    "PhysicsRevoluteJoint": "revolute",
    "PhysicsPrismaticJoint": "prismatic",
    "PhysicsSphericalJoint": "spherical",
    "PhysicsDistanceJoint": "distance",
    "PhysicsD6Joint": "d6",
}

_SHAPE_TYPE_TO_KIND: dict[str, UsdPhysicsColliderKind] = {
    "Sphere": "sphere",
    "Capsule": "capsule",
    "Cube": "cube",
    "Cylinder": "cylinder",
    "Cone": "cone",
    "Mesh": "mesh",
}

_ATTACHMENT_TYPE_TO_KIND: dict[str, UsdPhysicsAttachmentKind] = {
    "OmniPhysicsVtxTetAttachment": "vtx-tet",
    "OmniPhysicsVtxTriAttachment": "vtx-tri",
    "OmniPhysicsVtxXformAttachment": "vtx-xform",
    "OmniPhysicsTetXformAttachment": "tet-xform",
    "OmniPhysicsTriXformAttachment": "tri-xform",
    "OmniPhysicsVtxVtxAttachment": "vtx-vtx",
}


def _is_known_schema(schema: str, /) -> bool:
    if schema in _KNOWN_EXACT_SCHEMAS:
        return True
    return any(schema.startswith(prefix) for prefix in _KNOWN_MULTI_APPLY_PREFIXES)


def _attr_val(prim: _UsdPrimAst, *names: str, default: Any = None) -> Any:
    for name in names:
        if name in prim.attributes:
            val = prim.attributes[name][1]
            if val is not None:
                return val
    return default


def _omni_attr(prim: _UsdPrimAst, *suffixes: str, default: Any = None) -> Any:
    for suffix in suffixes:
        for prefix in ("omniphysics:", "omniPhysics:", "physxDeformable:", "physics:"):
            key = f"{prefix}{suffix}"
            if key in prim.attributes:
                val = prim.attributes[key][1]
                if val is not None:
                    return val
    return default


def _omni_rel(prim: _UsdPrimAst, *suffixes: str) -> str | None:
    for suffix in suffixes:
        for prefix in ("omniphysics:", "omniPhysics:", "physics:"):
            key = f"{prefix}{suffix}"
            targets = prim.relationships.get(key)
            if targets:
                return targets[0]
    return None


def _as_bool(val: Any, default: bool = False, /) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes")
    return default


def _as_float(val: Any, default: float = 0.0, /) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, (list, tuple)) and len(val) == 1:
        return float(val[0])
    return default


def _as_vec3(
    val: Any, default: tuple[float, float, float] = _ZERO_VEC3, /
) -> tuple[float, float, float]:
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    return default


def _as_quat(
    val: Any, default: tuple[float, float, float, float] = _IDENTITY_QUAT, /
) -> tuple[float, float, float, float]:
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and len(val) == 4:
        return _quat_tuple(
            (float(val[0]), float(val[1]), float(val[2]), float(val[3])),
            "quaternion",
        )
    return default


def _as_axis(val: Any, default: UsdPhysicsUpAxis = "Z", /) -> UsdPhysicsUpAxis:
    if val is None:
        return default
    token = str(val).strip().upper()
    if token in get_args(UsdPhysicsUpAxis.__value__):
        return parse(token, UsdPhysicsUpAxis, "axis")
    _fail(AdapterStatus.MALFORMED_SOURCE, f"Invalid USD axis token {val!r}.")


def _eval_single_xform_op(
    op_name: str,
    val: Any,
    t_cur: np.ndarray,
    r_cur: np.ndarray,
    s_cur: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if val is None:
        return t_cur, r_cur, s_cur
    if op_name.startswith("xformOp:translate"):
        vec = np.asarray(_as_vec3(val), dtype=np.float64)
        return t_cur + r_cur @ (s_cur * vec), r_cur, s_cur
    if op_name.startswith("xformOp:orient"):
        rot = _quat_to_rot(_as_quat(val))
        return t_cur, r_cur @ rot, s_cur
    if op_name.startswith("xformOp:scale"):
        scl = np.asarray(_as_vec3(val, _ONE_VEC3), dtype=np.float64)
        return t_cur, r_cur, s_cur * scl
    if op_name.startswith("xformOp:rotate"):
        rot = _eval_rotate_op(op_name, val)
        return t_cur, r_cur @ rot, s_cur
    if op_name.startswith("xformOp:transform"):
        return _eval_matrix4_op(val, t_cur, r_cur, s_cur)
    return t_cur, r_cur, s_cur


def _eval_rotate_op(op_name: str, val: Any, /) -> np.ndarray:
    suffix = op_name.split(":", 1)[-1].split(":")[0]
    if suffix == "rotateX":
        return _rot_axis_angle(0, _deg_to_rad(_as_float(val)))
    if suffix == "rotateY":
        return _rot_axis_angle(1, _deg_to_rad(_as_float(val)))
    if suffix == "rotateZ":
        return _rot_axis_angle(2, _deg_to_rad(_as_float(val)))
    deg = _as_vec3(val)
    rx = _rot_axis_angle(0, _deg_to_rad(deg[0]))
    ry = _rot_axis_angle(1, _deg_to_rad(deg[1]))
    rz = _rot_axis_angle(2, _deg_to_rad(deg[2]))
    if suffix == "rotateZYX":
        return rx @ ry @ rz
    return rz @ ry @ rx


def _eval_matrix4_op(
    val: Any,
    t_cur: np.ndarray,
    r_cur: np.ndarray,
    s_cur: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat = np.asarray(val, dtype=np.float64)
    if mat.shape != (4, 4):
        return t_cur, r_cur, s_cur
    # OpenUSD uses row-vector convention: p' = p @ M.
    trans = mat[3, :3]
    lin = mat[:3, :3].T
    col_norms = np.linalg.norm(lin, axis=0)
    safe_norms = np.where(col_norms > 0.0, col_norms, 1.0)
    rot = lin / safe_norms[None, :]
    if float(np.linalg.det(rot)) < 0.0:
        rot[:, 0] = -rot[:, 0]
        col_norms[0] = -col_norms[0]
    return t_cur + r_cur @ (s_cur * trans), r_cur @ rot, s_cur * col_norms


def _eval_local_xform(prim: _UsdPrimAst, /) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order_raw = _attr_val(prim, "xformOpOrder")
    if isinstance(order_raw, (list, tuple)) and order_raw:
        ops = [str(item) for item in order_raw]
    else:
        ops = [
            name
            for name in (
                "xformOp:translate",
                "xformOp:orient",
                "xformOp:rotateXYZ",
                "xformOp:rotateZYX",
                "xformOp:rotateX",
                "xformOp:rotateY",
                "xformOp:rotateZ",
                "xformOp:scale",
                "xformOp:transform",
            )
            if name in prim.attributes
        ]
    t = np.zeros((3,), dtype=np.float64)
    r = np.eye(3, dtype=np.float64)
    s = np.ones((3,), dtype=np.float64)
    for op in ops:
        if op.startswith("!invert!"):
            continue
        if op in prim.attributes:
            t, r, s = _eval_single_xform_op(op, prim.attributes[op][1], t, r, s)
    return t, r, s


@dataclass(slots=True)
class _WorldPrimInfo:
    prim: _UsdPrimAst
    world_pos: np.ndarray
    world_rot: np.ndarray
    world_scale: np.ndarray
    owning_body_path: str
    in_articulation_subtree: bool


def _collect_world_prims(
    prims: Sequence[_UsdPrimAst],
    parent_t: np.ndarray,
    parent_r: np.ndarray,
    parent_s: np.ndarray,
    owning_body: str,
    in_art: bool,
    scale_m: float,
    out: list[_WorldPrimInfo],
    /,
) -> None:
    for prim in prims:
        if prim.specifier == "class":
            continue
        lt, lr, ls = _eval_local_xform(prim)
        wt = parent_t + parent_r @ (parent_s * (lt * scale_m))
        wr = parent_r @ lr
        ws = parent_s * ls
        has_rb = "PhysicsRigidBodyAPI" in prim.api_schemas
        next_owner = prim.path if has_rb else owning_body
        next_art = in_art or ("PhysicsArticulationRootAPI" in prim.api_schemas)
        out.append(_WorldPrimInfo(prim, wt, wr, ws, next_owner, next_art))
        _collect_world_prims(
            prim.children, wt, wr, ws, next_owner, next_art, scale_m, out
        )


def _check_prim_schema_losses(
    infos: Sequence[_WorldPrimInfo], losses: _LossAccumulator, /
) -> None:
    for info in infos:
        prim = info.prim
        if prim.type_name not in _KNOWN_PRIM_TYPES:
            losses.append(
                _import_loss(
                    f"{prim.path}/type/{prim.type_name}",
                    f"USD prim type {prim.type_name!r} is outside the supported physics schema subset.",
                    changes_interpretation=True,
                )
            )
        for schema in prim.api_schemas:
            if not _is_known_schema(schema):
                losses.append(
                    _import_loss(
                        f"{prim.path}/apiSchema/{schema}",
                        f"USD applied API schema {schema!r} is outside the supported physics subset.",
                        changes_interpretation=True,
                    )
                )


def _extract_scene_settings(
    infos: Sequence[_WorldPrimInfo],
    default_prim: str,
    scale_m: float,
    up_axis: UsdPhysicsUpAxis,
    /,
) -> UsdPhysicsSceneSettings:
    default_gdir = _default_gravity_direction(up_axis)
    for info in infos:
        if info.prim.type_name == "PhysicsScene":
            gdir_raw = _attr_val(info.prim, "physics:gravityDirection")
            gdir = default_gdir if gdir_raw is None else _as_vec3(gdir_raw, default_gdir)
            if gdir == _ZERO_VEC3:
                gdir = default_gdir
            gmag_raw = _attr_val(info.prim, "physics:gravityMagnitude")
            gmag = 9.81 if gmag_raw is None else _as_float(gmag_raw) * scale_m
            return UsdPhysicsSceneSettings(
                path=info.prim.path,
                gravity_direction=gdir,
                gravity_magnitude=gmag,
            )
    return UsdPhysicsSceneSettings(
        path=f"/{default_prim}/PhysicsScene",
        gravity_direction=default_gdir,
        gravity_magnitude=9.81,
    )


def _extract_materials(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> tuple[list[UsdPhysicsMaterialSpec], list[UsdPhysicsDeformableMaterialSpec]]:
    rigid_mats: list[UsdPhysicsMaterialSpec] = []
    deform_mats: list[UsdPhysicsDeformableMaterialSpec] = []
    inv_vol = 1.0 / (scale_m**3)
    for info in infos:
        prim = info.prim
        if "PhysicsMaterialAPI" in prim.api_schemas:
            mu_s = _as_float(_attr_val(prim, "physics:staticFriction"), 0.5)
            mu_d = _as_float(_attr_val(prim, "physics:dynamicFriction"), mu_s)
            rest = _as_float(_attr_val(prim, "physics:restitution"), 0.0)
            mu_t = _as_float(
                _attr_val(
                    prim, "physxMaterial:torsionalFriction", "physics:torsionalFriction"
                ),
                0.0,
            )
            mu_r = _as_float(
                _attr_val(
                    prim, "physxMaterial:rollingFriction", "physics:rollingFriction"
                ),
                0.0,
            )
            dens_raw = _attr_val(prim, "physics:density")
            dens: float | None = None
            if dens_raw is not None:
                raw_d = _as_float(dens_raw)
                if raw_d < 0.0:
                    _fail(
                        AdapterStatus.MALFORMED_SOURCE,
                        f"Material {prim.path!r} physics:density must be nonnegative.",
                    )
                if raw_d > 0.0:
                    dens = raw_d * inv_vol
            rigid_mats.append(
                UsdPhysicsMaterialSpec(
                    prim.path,
                    static_friction=mu_s,
                    dynamic_friction=min(mu_d, mu_s),
                    restitution=rest,
                    torsional_friction=mu_t,
                    rolling_friction=mu_r,
                    density=dens,
                )
            )
        if (
            "OmniPhysicsDeformableMaterialAPI" in prim.api_schemas
            or "OmniPhysicsSurfaceDeformableMaterialAPI" in prim.api_schemas
        ):
            deform_mats.append(_extract_one_deformable_material(prim, scale_m))
    return rigid_mats, deform_mats


def _extract_one_deformable_material(
    prim: _UsdPrimAst, scale_m: float, /
) -> UsdPhysicsDeformableMaterialSpec:
    young_raw = _omni_attr(prim, "youngsModulus")
    young = 1.0e5 if young_raw is None else _as_float(young_raw) / scale_m
    nu = _as_float(_omni_attr(prim, "poissonsRatio"), 0.3)
    rho_raw = _omni_attr(prim, "density")
    rho = 1000.0 if rho_raw is None else _as_float(rho_raw) / (scale_m**3)
    damp = _as_float(_omni_attr(prim, "damping", "dampingScale"), 0.0)
    thick_raw = _omni_attr(prim, "surfaceThickness", "thickness")
    thick = None if thick_raw is None else _as_float(thick_raw) * scale_m
    b_scale = _as_float(
        _omni_attr(prim, "bendingScale", "surfaceBendStiffness", "bendingStiffness"), 1.0
    )
    b_damp = _as_float(_omni_attr(prim, "surfaceBendDamping", "bendingDamping"), 0.0)
    fric = _as_float(_omni_attr(prim, "dynamicFriction"), 0.25)
    return UsdPhysicsDeformableMaterialSpec(
        prim.path,
        youngs_modulus=young,
        poissons_ratio=nu,
        density=rho,
        damping=damp,
        thickness=thick,
        bending_scale=b_scale,
        bending_damping=b_damp,
        dynamic_friction=fric,
    )


def _implicit_shape_from_prim(
    info: _WorldPrimInfo, scale_m: float, /
) -> tuple[UsdPhysicsColliderKind | None, tuple[float, ...], UsdPhysicsUpAxis]:
    prim = info.prim
    kind = _SHAPE_TYPE_TO_KIND.get(prim.type_name)
    if kind is None:
        return None, (), "Z"
    ws = info.world_scale * scale_m
    axis = _as_axis(_attr_val(prim, "axis"), "Z")
    match kind:
        case "sphere":
            r = _as_float(_attr_val(prim, "radius"), 1.0) * float(np.mean(ws))
            return kind, (r,), axis
        case "cube":
            sz = _as_float(_attr_val(prim, "size"), 2.0)
            return kind, (sz * float(ws[0]), sz * float(ws[1]), sz * float(ws[2])), axis
        case "capsule" | "cylinder" | "cone":
            default_r = 0.5 if kind == "capsule" else 1.0
            default_h = 1.0 if kind == "capsule" else 2.0
            axial_s, radial_s = _axial_and_radial_scale(ws, axis)
            r = _as_float(_attr_val(prim, "radius"), default_r) * radial_s
            h = _as_float(_attr_val(prim, "height"), default_h) * axial_s
            return kind, (r, h), axis
        case "mesh":
            pts_raw = _attr_val(prim, "points")
            if isinstance(pts_raw, (list, tuple)) and pts_raw:
                pts = np.asarray(pts_raw, dtype=np.float64) * ws[None, :]
                span = np.maximum(np.max(pts, axis=0) - np.min(pts, axis=0), 1.0e-3)
                return kind, (float(span[0]), float(span[1]), float(span[2])), axis
            return kind, (1.0, 1.0, 1.0), axis
        case _ as unreachable:
            assert_never(unreachable)


def _unique_names_for_paths(paths: Sequence[str], /) -> dict[str, str]:
    raw_names = [PurePosixPath(p).name or p for p in paths]
    counts: dict[str, int] = {}
    for n in raw_names:
        counts[n] = counts.get(n, 0) + 1
    out: dict[str, str] = {}
    for path, name in zip(paths, raw_names, strict=True):
        out[path] = name if counts[name] == 1 else path.lstrip("/").replace("/", "__")
    return out


def _extract_body_mass_props(
    prim: _UsdPrimAst, scale_m: float, /
) -> tuple[float | None, float | None, tuple[float, float, float] | None]:
    mass_raw = _attr_val(prim, "physics:mass")
    mass_val: float | None = None
    if mass_raw is not None:
        raw_m = _as_float(mass_raw)
        if raw_m < 0.0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Body {prim.path!r} physics:mass must be nonnegative.",
            )
        if raw_m > 0.0:
            mass_val = raw_m
    dens_raw = _attr_val(prim, "physics:density")
    dens_val: float | None = None
    if dens_raw is not None:
        raw_d = _as_float(dens_raw)
        if raw_d < 0.0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Body {prim.path!r} physics:density must be nonnegative.",
            )
        if raw_d > 0.0:
            dens_val = raw_d / (scale_m**3)
    diag_raw = _attr_val(prim, "physics:diagonalInertia")
    diag_val: tuple[float, float, float] | None = None
    if diag_raw is not None:
        raw_diag = _as_vec3(diag_raw)
        if raw_diag != _ZERO_VEC3:
            s2 = scale_m * scale_m
            diag_val = (raw_diag[0] * s2, raw_diag[1] * s2, raw_diag[2] * s2)
    return mass_val, dens_val, diag_val


def _extract_bodies(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> list[UsdPhysicsBodySpec]:
    rb_infos = [info for info in infos if "PhysicsRigidBodyAPI" in info.prim.api_schemas]
    name_map = _unique_names_for_paths([info.prim.path for info in rb_infos])
    bodies: list[UsdPhysicsBodySpec] = []
    for info in rb_infos:
        prim = info.prim
        ori = _rot_to_quat(info.world_rot)
        vel_raw = _as_vec3(_attr_val(prim, "physics:velocity"))
        ang_raw = _as_vec3(_attr_val(prim, "physics:angularVelocity"))
        mass_val, dens_val, diag_val = _extract_body_mass_props(prim, scale_m)
        com_raw = _as_vec3(_attr_val(prim, "physics:centerOfMass"))
        p_axes = _as_quat(_attr_val(prim, "physics:principalAxes"))
        shape_kind, shape_params, shape_axis = _implicit_shape_from_prim(info, scale_m)
        bodies.append(
            UsdPhysicsBodySpec(
                prim.path,
                name_map[prim.path],
                position=(
                    float(info.world_pos[0]),
                    float(info.world_pos[1]),
                    float(info.world_pos[2]),
                ),
                orientation=(float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3])),
                linear_velocity=(
                    vel_raw[0] * scale_m,
                    vel_raw[1] * scale_m,
                    vel_raw[2] * scale_m,
                ),
                angular_velocity=(
                    _deg_to_rad(ang_raw[0]),
                    _deg_to_rad(ang_raw[1]),
                    _deg_to_rad(ang_raw[2]),
                ),
                rigid_body_enabled=_as_bool(
                    _attr_val(prim, "physics:rigidBodyEnabled"), True
                ),
                kinematic=_as_bool(_attr_val(prim, "physics:kinematicEnabled"), False),
                is_articulation_root=("PhysicsArticulationRootAPI" in prim.api_schemas),
                mass=mass_val,
                density=dens_val,
                center_of_mass=(
                    com_raw[0] * scale_m,
                    com_raw[1] * scale_m,
                    com_raw[2] * scale_m,
                ),
                diagonal_inertia=diag_val,
                principal_axes=p_axes,
                implicit_shape_kind=shape_kind,
                implicit_shape_params=shape_params,
                implicit_shape_axis=shape_axis,
            )
        )
    return bodies


def _extract_sdf_spec(
    prim: _UsdPrimAst, scale_m: float, /
) -> UsdPhysicsSdfCollisionSpec | None:
    if "PhysxSDFMeshCollisionAPI" not in prim.api_schemas:
        return None
    res = int(_as_float(_attr_val(prim, "physxSDFMeshCollision:sdfResolution"), 16))
    sub = int(_as_float(_attr_val(prim, "physxSDFMeshCollision:sdfSubgridResolution"), 4))
    bits_raw = _attr_val(prim, "physxSDFMeshCollision:sdfBitsPerSubgridPixel")
    bits = _parse_sdf_bits(bits_raw)
    thick_raw = _attr_val(prim, "physxSDFMeshCollision:sdfNarrowBandThickness")
    thick = 0.01 if thick_raw is None else _as_float(thick_raw) * scale_m
    return UsdPhysicsSdfCollisionSpec(
        sdf_resolution=res,
        sdf_subgrid_resolution=sub,
        sdf_bits_per_subgrid_pixel=bits,
        sdf_narrow_band_thickness=thick,
    )


def _parse_sdf_bits(raw: Any, /) -> int:
    if raw is None:
        return 16
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw)
    text = str(raw).strip()
    if text.endswith("8"):
        return 8
    if text.endswith("32"):
        return 32
    return 16


def _extract_colliders(
    infos: Sequence[_WorldPrimInfo],
    body_map: Mapping[str, _WorldPrimInfo],
    scale_m: float,
    /,
) -> list[UsdPhysicsColliderSpec]:
    colliders: list[UsdPhysicsColliderSpec] = []
    for info in infos:
        prim = info.prim
        if "PhysicsCollisionAPI" not in prim.api_schemas:
            continue
        kind = _SHAPE_TYPE_TO_KIND.get(prim.type_name)
        if kind is None:
            continue
        owner_path = info.owning_body_path
        if owner_path and owner_path in body_map:
            b_info = body_map[owner_path]
            local_p = b_info.world_rot.T @ (info.world_pos - b_info.world_pos)
            local_q = _rot_to_quat(b_info.world_rot.T @ info.world_rot)
        else:
            local_p = info.world_pos
            local_q = _rot_to_quat(info.world_rot)
        colliders.append(
            _build_collider_spec(prim, info, owner_path, kind, local_p, local_q, scale_m)
        )
    return colliders


def _build_collider_spec(
    prim: _UsdPrimAst,
    info: _WorldPrimInfo,
    owner_path: str,
    kind: UsdPhysicsColliderKind,
    local_p: np.ndarray,
    local_q: np.ndarray,
    scale_m: float,
    /,
) -> UsdPhysicsColliderSpec:
    ws = info.world_scale
    rad_raw = _attr_val(prim, "radius")
    hgt_raw = _attr_val(prim, "height")
    sz_raw = _attr_val(prim, "size")
    radius = (
        None
        if kind not in ("sphere", "capsule", "cylinder", "cone")
        else _as_float(rad_raw, 0.5 if kind == "capsule" else 1.0) * scale_m
    )
    height = (
        None
        if kind not in ("capsule", "cylinder", "cone")
        else _as_float(hgt_raw, 1.0 if kind == "capsule" else 2.0) * scale_m
    )
    size = None if kind != "cube" else _as_float(sz_raw, 2.0) * scale_m
    pts: list[tuple[float, float, float]] = []
    fvc: list[int] = []
    fvi: list[int] = []
    if kind == "mesh":
        raw_pts = _attr_val(prim, "points", default=[])
        pts = [
            (float(p[0]) * scale_m, float(p[1]) * scale_m, float(p[2]) * scale_m)
            for p in raw_pts
        ]
        fvc = [int(c) for c in (_attr_val(prim, "faceVertexCounts", default=[]) or [])]
        fvi = [int(i) for i in (_attr_val(prim, "faceVertexIndices", default=[]) or [])]
    mat_targets = prim.relationships.get(
        "material:binding:physics"
    ) or prim.relationships.get("material:binding")
    mat_path = mat_targets[0] if mat_targets else None
    approx = str(_attr_val(prim, "physics:approximation", default="none"))
    return UsdPhysicsColliderSpec(
        prim.path,
        owner_path,
        kind,
        local_position=(float(local_p[0]), float(local_p[1]), float(local_p[2])),
        local_orientation=(
            float(local_q[0]),
            float(local_q[1]),
            float(local_q[2]),
            float(local_q[3]),
        ),
        scale=(float(ws[0]), float(ws[1]), float(ws[2])),
        radius=radius,
        height=height,
        size=size,
        axis=_as_axis(_attr_val(prim, "axis"), "Z"),
        points=pts,
        face_vertex_counts=fvc,
        face_vertex_indices=fvi,
        approximation=approx,
        sdf_spec=_extract_sdf_spec(prim, scale_m),
        material_path=mat_path,
        collision_enabled=_as_bool(_attr_val(prim, "physics:collisionEnabled"), True),
    )


def _extract_joint_limits(
    prim: _UsdPrimAst, scale_m: float, /
) -> list[UsdPhysicsJointLimitSpec]:
    limits: list[UsdPhysicsJointLimitSpec] = []
    axes: list[str] = []
    for schema in prim.api_schemas:
        if schema.startswith("PhysicsLimitAPI:"):
            axes.append(schema.split(":", 1)[1])
    for axis in sorted(set(axes)):
        is_ang = axis.startswith("rot") or axis == "angular"
        lo_raw = _attr_val(prim, f"limit:{axis}:physics:low")
        hi_raw = _attr_val(prim, f"limit:{axis}:physics:high")
        lo = -math.inf if lo_raw is None else _as_float(lo_raw)
        hi = math.inf if hi_raw is None else _as_float(hi_raw)
        if is_ang:
            lo = _deg_to_rad(lo) if math.isfinite(lo) else lo
            hi = _deg_to_rad(hi) if math.isfinite(hi) else hi
        else:
            lo = lo * scale_m if math.isfinite(lo) else lo
            hi = hi * scale_m if math.isfinite(hi) else hi
        limits.append(UsdPhysicsJointLimitSpec(axis, low=lo, high=hi))
    return limits


def _joint_physx_is_angular(
    kind: UsdPhysicsJointKind, limits: Sequence[UsdPhysicsJointLimitSpec], /
) -> bool:
    if kind in ("revolute", "spherical"):
        return True
    if kind == "d6":
        lim_by_axis = {lim.axis: lim for lim in limits}
        return any(
            not (lim_by_axis[a].is_locked if a in lim_by_axis else False)
            for a in _D6_ROTATION_AXES
        )
    return False


def _extract_drive_envelope(
    prim: _UsdPrimAst, axis: str, is_ang: bool, scale_m: float, /
) -> UsdPhysicsDriveEnvelopeSpec | None:
    schema_scoped = f"PhysxDrivePerformanceEnvelopeAPI:{axis}"
    has_scoped = schema_scoped in prim.api_schemas
    has_plain = "PhysxDrivePerformanceEnvelopeAPI" in prim.api_schemas
    if not has_scoped and not has_plain:
        return None
    vmax_raw = _attr_val(
        prim,
        f"physxDrivePerformanceEnvelope:{axis}:maxActuatorVelocity",
        "physxDrivePerformanceEnvelope:maxActuatorVelocity",
    )
    cr_raw = _attr_val(
        prim,
        f"physxDrivePerformanceEnvelope:{axis}:velocityDependentResistance",
        "physxDrivePerformanceEnvelope:velocityDependentResistance",
    )
    gse_raw = _attr_val(
        prim,
        f"physxDrivePerformanceEnvelope:{axis}:speedEffortGradient",
        "physxDrivePerformanceEnvelope:speedEffortGradient",
    )
    if vmax_raw is None and cr_raw is None and gse_raw is None:
        return None
    vmax = math.inf if vmax_raw is None else _as_float(vmax_raw)
    if math.isfinite(vmax):
        vmax = _deg_to_rad(vmax) if is_ang else vmax * scale_m
    cr = 0.0 if cr_raw is None else _as_float(cr_raw)
    gse = 0.0 if gse_raw is None else _as_float(gse_raw)
    if is_ang:
        s2 = scale_m * scale_m
        cr = (cr / _RAD_PER_DEG) * s2
        gse = (gse * _RAD_PER_DEG) / s2
    return UsdPhysicsDriveEnvelopeSpec(
        max_actuator_velocity=vmax,
        velocity_dependent_resistance=cr,
        speed_effort_gradient=gse,
    )


def _extract_joint_drives(
    prim: _UsdPrimAst, scale_m: float, /
) -> list[UsdPhysicsJointDriveSpec]:
    drives: list[UsdPhysicsJointDriveSpec] = []
    axes: list[str] = []
    for schema in prim.api_schemas:
        if schema.startswith("PhysicsDriveAPI:"):
            axes.append(schema.split(":", 1)[1])
    s2 = scale_m * scale_m
    for axis in sorted(set(axes)):
        is_ang = axis in _ANGULAR_DRIVE_AXES
        dtype_raw = str(_attr_val(prim, f"drive:{axis}:physics:type", default="force"))
        dtype = parse(dtype_raw, UsdPhysicsDriveType, "drive_type")
        k = _as_float(_attr_val(prim, f"drive:{axis}:physics:stiffness"), 0.0)
        d = _as_float(_attr_val(prim, f"drive:{axis}:physics:damping"), 0.0)
        fmax_raw = _attr_val(prim, f"drive:{axis}:physics:maxForce")
        fmax = math.inf if fmax_raw is None else _as_float(fmax_raw)
        tpos = _as_float(_attr_val(prim, f"drive:{axis}:physics:targetPosition"), 0.0)
        tvel = _as_float(_attr_val(prim, f"drive:{axis}:physics:targetVelocity"), 0.0)
        if is_ang:
            if dtype == "force":
                k = (k / _RAD_PER_DEG) * s2
                d = (d / _RAD_PER_DEG) * s2
            else:
                k = k / _RAD_PER_DEG
                d = d / _RAD_PER_DEG
            if math.isfinite(fmax):
                fmax = fmax * s2
            tpos = _deg_to_rad(tpos)
            tvel = _deg_to_rad(tvel)
        else:
            if math.isfinite(fmax):
                fmax = fmax * scale_m
            tpos = tpos * scale_m
            tvel = tvel * scale_m
        env = _extract_drive_envelope(prim, axis, is_ang, scale_m)
        drives.append(
            UsdPhysicsJointDriveSpec(
                axis,
                drive_type=dtype,
                stiffness=k,
                damping=d,
                max_force=fmax,
                target_position=tpos,
                target_velocity=tvel,
                performance_envelope=env,
            )
        )
    return drives


def _extract_joints_and_mimics(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> tuple[list[UsdPhysicsJointSpec], list[UsdPhysicsMimicSpec]]:
    joint_infos = [info for info in infos if info.prim.type_name in _JOINT_TYPE_TO_KIND]
    name_map = _unique_names_for_paths([info.prim.path for info in joint_infos])
    joints: list[UsdPhysicsJointSpec] = []
    mimics: list[UsdPhysicsMimicSpec] = []
    s2 = scale_m * scale_m
    for info in joint_infos:
        prim = info.prim
        kind = _JOINT_TYPE_TO_KIND[prim.type_name]
        b0_list = prim.relationships.get("physics:body0", [])
        b1_list = prim.relationships.get("physics:body1", [])
        if not b1_list:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Joint {prim.path!r} is missing required relationship physics:body1.",
            )
        body0 = b0_list[0] if b0_list else None
        body1 = b1_list[0]
        p0 = tuple(v * scale_m for v in _as_vec3(_attr_val(prim, "physics:localPos0")))
        p1 = tuple(v * scale_m for v in _as_vec3(_attr_val(prim, "physics:localPos1")))
        r0 = _as_quat(_attr_val(prim, "physics:localRot0"))
        r1 = _as_quat(_attr_val(prim, "physics:localRot1"))
        axis = _as_axis(_attr_val(prim, "physics:axis"), "X")
        lo, hi = _extract_scalar_joint_bounds(prim, kind, scale_m)
        limits = _extract_joint_limits(prim, scale_m)
        is_ang_joint = _joint_physx_is_angular(kind, limits)
        c0_raw = _attr_val(prim, "physics:coneAngle0Limit")
        c1_raw = _attr_val(prim, "physics:coneAngle1Limit")
        dmin_raw = _attr_val(prim, "physics:minDistance")
        dmax_raw = _attr_val(prim, "physics:maxDistance")
        vmax_raw = _attr_val(prim, "physxJoint:maxJointVelocity")
        vmax: float | None = None
        if vmax_raw is not None:
            raw_v = _as_float(vmax_raw)
            vmax = _deg_to_rad(raw_v) if is_ang_joint else raw_v * scale_m
        damping_raw = _as_float(_attr_val(prim, "physxJoint:damping"), 0.0)
        friction_raw = _as_float(_attr_val(prim, "physxJoint:jointFriction"), 0.0)
        armature_raw = _as_float(_attr_val(prim, "physxJoint:armature"), 0.0)
        if is_ang_joint:
            damping_si = damping_raw * s2
            friction_si = friction_raw * s2
            armature_si = armature_raw * s2
        else:
            damping_si = damping_raw
            friction_si = friction_raw * scale_m
            armature_si = armature_raw
        joints.append(
            UsdPhysicsJointSpec(
                prim.path,
                name_map[prim.path],
                kind,
                body0,
                body1,
                local_pos0=p0,
                local_rot0=r0,
                local_pos1=p1,
                local_rot1=r1,
                axis=axis,
                lower_limit=lo,
                upper_limit=hi,
                cone_angle0_limit=None
                if c0_raw is None
                else _deg_to_rad(_as_float(c0_raw)),
                cone_angle1_limit=None
                if c1_raw is None
                else _deg_to_rad(_as_float(c1_raw)),
                min_distance=None if dmin_raw is None else _as_float(dmin_raw) * scale_m,
                max_distance=None if dmax_raw is None else _as_float(dmax_raw) * scale_m,
                limits=limits,
                drives=_extract_joint_drives(prim, scale_m),
                damping=damping_si,
                friction=friction_si,
                armature=armature_si,
                max_joint_velocity=vmax,
                collision_enabled=_as_bool(
                    _attr_val(prim, "physics:collisionEnabled"), False
                ),
                joint_enabled=_as_bool(_attr_val(prim, "physics:jointEnabled"), True),
                exclude_from_articulation=_as_bool(
                    _attr_val(prim, "physics:excludeFromArticulation"), False
                ),
            )
        )
        _extract_prim_mimics(prim, kind, scale_m, mimics)
    return joints, mimics


def _extract_scalar_joint_bounds(
    prim: _UsdPrimAst, kind: UsdPhysicsJointKind, scale_m: float, /
) -> tuple[float | None, float | None]:
    lo_raw = _attr_val(prim, "physics:lowerLimit")
    hi_raw = _attr_val(prim, "physics:upperLimit")
    lo = None if lo_raw is None else _as_float(lo_raw)
    hi = None if hi_raw is None else _as_float(hi_raw)
    if kind == "revolute":
        lo = None if lo is None else (_deg_to_rad(lo) if math.isfinite(lo) else lo)
        hi = None if hi is None else (_deg_to_rad(hi) if math.isfinite(hi) else hi)
    elif kind == "prismatic":
        lo = None if lo is None else (lo * scale_m if math.isfinite(lo) else lo)
        hi = None if hi is None else (hi * scale_m if math.isfinite(hi) else hi)
    return lo, hi


def _extract_prim_mimics(
    prim: _UsdPrimAst,
    kind: UsdPhysicsJointKind,
    scale_m: float,
    out: list[UsdPhysicsMimicSpec],
    /,
) -> None:
    axes: list[str] = []
    for schema in prim.api_schemas:
        if schema.startswith("PhysxMimicJointAPI:"):
            axes.append(schema.split(":", 1)[1])
        elif schema == "PhysxMimicJointAPI":
            axes.append("rotX")
    for axis in sorted(set(axes)):
        ref_list = prim.relationships.get(
            f"physxMimicJoint:{axis}:referenceJoint"
        ) or prim.relationships.get("physxMimicJoint:referenceJoint", [])
        if not ref_list:
            continue
        gearing = _as_float(
            _attr_val(prim, f"physxMimicJoint:{axis}:gearing", "physxMimicJoint:gearing"),
            -1.0,
        )
        off_raw = _as_float(
            _attr_val(prim, f"physxMimicJoint:{axis}:offset", "physxMimicJoint:offset"),
            0.0,
        )
        offset = _deg_to_rad(off_raw) if kind == "revolute" else off_raw * scale_m
        freq_raw = _attr_val(
            prim,
            f"physxMimicJoint:{axis}:naturalFrequency",
            "physxMimicJoint:naturalFrequency",
        )
        damp_raw = _attr_val(
            prim,
            f"physxMimicJoint:{axis}:dampingRatio",
            "physxMimicJoint:dampingRatio",
        )
        out.append(
            UsdPhysicsMimicSpec(
                prim.path,
                ref_list[0],
                axis=axis,
                gearing=gearing,
                offset=offset,
                natural_frequency=None if freq_raw is None else _as_float(freq_raw),
                damping_ratio=None if damp_raw is None else _as_float(damp_raw),
            )
        )


def _extract_fixed_tendons(
    infos: Sequence[_WorldPrimInfo], /
) -> list[UsdPhysicsFixedTendonSpec]:
    roots: dict[str, _UsdPrimAst] = {}
    axes_by_name: dict[str, list[UsdPhysicsFixedTendonAxisSpec]] = {}
    for info in infos:
        prim = info.prim
        for schema in prim.api_schemas:
            if schema.startswith("PhysxTendonAxisRootAPI:"):
                tname = schema.split(":", 1)[1]
                roots[tname] = prim
                _append_fixed_tendon_axis(prim, tname, axes_by_name)
            elif schema.startswith("PhysxTendonAxisAPI:"):
                tname = schema.split(":", 1)[1]
                _append_fixed_tendon_axis(prim, tname, axes_by_name)
    out: list[UsdPhysicsFixedTendonSpec] = []
    for tname in sorted(roots):
        root_prim = roots[tname]
        axes = axes_by_name.get(tname, [])
        if not axes:
            continue
        p = f"physxTendon:{tname}:"
        lo_raw = _attr_val(root_prim, f"{p}lowerLimit")
        hi_raw = _attr_val(root_prim, f"{p}upperLimit")
        klim_raw = _attr_val(root_prim, f"{p}limitStiffness")
        out.append(
            UsdPhysicsFixedTendonSpec(
                tname,
                root_prim.path,
                axes,
                offset=_as_float(_attr_val(root_prim, f"{p}offset"), 0.0),
                rest_length=_as_float(_attr_val(root_prim, f"{p}restLength"), 0.0),
                lower_limit=-math.inf if lo_raw is None else _as_float(lo_raw),
                upper_limit=math.inf if hi_raw is None else _as_float(hi_raw),
                stiffness=_as_float(_attr_val(root_prim, f"{p}stiffness"), 0.0),
                damping=_as_float(_attr_val(root_prim, f"{p}damping"), 0.0),
                limit_stiffness=math.inf if klim_raw is None else _as_float(klim_raw),
                limit_damping=_as_float(_attr_val(root_prim, f"{p}limitDamping"), 0.0),
            )
        )
    return out


def _append_fixed_tendon_axis(
    prim: _UsdPrimAst,
    tname: str,
    axes_by_name: dict[str, list[UsdPhysicsFixedTendonAxisSpec]],
    /,
) -> None:
    p = f"physxTendon:{tname}:"
    g = _as_float(_attr_val(prim, f"{p}gearing"), 1.0)
    fc = _as_float(_attr_val(prim, f"{p}forceCoefficient"), 1.0)
    bucket = axes_by_name.setdefault(tname, [])
    if all(item.joint_path != prim.path for item in bucket):
        bucket.append(
            UsdPhysicsFixedTendonAxisSpec(prim.path, gearing=g, force_coefficient=fc)
        )


def _extract_spatial_tendons(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> list[UsdPhysicsSpatialTendonSpec]:
    nodes: dict[
        tuple[str, str], tuple[UsdPhysicsSpatialTendonAttachmentSpec, _UsdPrimAst]
    ] = {}
    leaves: list[tuple[str, str]] = []
    for info in infos:
        prim = info.prim
        for schema in prim.api_schemas:
            role = _spatial_tendon_role(schema)
            if role is None:
                continue
            aname = schema.split(":", 1)[1]
            p = f"physxTendon:{aname}:"
            lpos = tuple(v * scale_m for v in _as_vec3(_attr_val(prim, f"{p}localPos")))
            plinks = prim.relationships.get(f"{p}parentLink", [])
            plink = plinks[0] if plinks else None
            patt_raw = _attr_val(prim, f"{p}parentAttachment")
            patt = None if patt_raw is None else str(patt_raw)
            gear = _as_float(_attr_val(prim, f"{p}gearing"), 1.0)
            spec = UsdPhysicsSpatialTendonAttachmentSpec(
                aname,
                role,
                prim.path,
                local_position=lpos,
                parent_body_path=plink,
                parent_attachment_name=patt,
                gearing=gear,
            )
            nodes[(prim.path, aname)] = (spec, prim)
            if role == "leaf":
                leaves.append((prim.path, aname))
    return _assemble_spatial_tendon_chains(nodes, leaves, scale_m)


def _spatial_tendon_role(schema: str, /) -> UsdPhysicsTendonAttachmentRole | None:
    if schema.startswith("PhysxTendonAttachmentRootAPI:"):
        return "root"
    if schema.startswith("PhysxTendonAttachmentAPI:"):
        return "intermediate"
    if schema.startswith("PhysxTendonAttachmentLeafAPI:"):
        return "leaf"
    return None


def _assemble_spatial_tendon_chains(
    nodes: Mapping[
        tuple[str, str], tuple[UsdPhysicsSpatialTendonAttachmentSpec, _UsdPrimAst]
    ],
    leaves: Sequence[tuple[str, str]],
    scale_m: float,
    /,
) -> list[UsdPhysicsSpatialTendonSpec]:
    resolved_chains: list[
        tuple[
            str,
            _UsdPrimAst,
            UsdPhysicsSpatialTendonAttachmentSpec,
            _UsdPrimAst,
            list[UsdPhysicsSpatialTendonAttachmentSpec],
        ]
    ] = []
    root_leaf_counts: dict[str, int] = {}
    for leaf_key in sorted(leaves):
        chain: list[UsdPhysicsSpatialTendonAttachmentSpec] = []
        leaf_spec, leaf_prim = nodes[leaf_key]
        curr_key: tuple[str, str] | None = leaf_key
        visited: set[tuple[str, str]] = set()
        root_prim = leaf_prim
        root_name = leaf_spec.name
        while curr_key is not None and curr_key not in visited and curr_key in nodes:
            visited.add(curr_key)
            spec, prim = nodes[curr_key]
            chain.append(spec)
            if spec.role == "root":
                root_prim = prim
                root_name = spec.name
                break
            if spec.parent_body_path is None or spec.parent_attachment_name is None:
                break
            curr_key = (spec.parent_body_path, spec.parent_attachment_name)
        chain.reverse()
        if len(chain) >= 2:
            root_leaf_counts[root_name] = root_leaf_counts.get(root_name, 0) + 1
            resolved_chains.append((root_name, root_prim, leaf_spec, leaf_prim, chain))
    out: list[UsdPhysicsSpatialTendonSpec] = []
    for root_name, root_prim, leaf_spec, leaf_prim, chain in resolved_chains:
        rp = f"physxTendon:{root_name}:"
        lp = f"physxTendon:{leaf_spec.name}:"
        lo_raw = _attr_val(leaf_prim, f"{lp}lowerLimit")
        if lo_raw is None:
            lo_raw = _attr_val(root_prim, f"{rp}lowerLimit")
        hi_raw = _attr_val(leaf_prim, f"{lp}upperLimit")
        if hi_raw is None:
            hi_raw = _attr_val(root_prim, f"{rp}upperLimit")
        rest_raw = _attr_val(leaf_prim, f"{lp}restLength")
        if rest_raw is None:
            rest_raw = _attr_val(root_prim, f"{rp}restLength")
        klim_raw = _attr_val(root_prim, f"{rp}limitStiffness")
        tendon_name = (
            root_name
            if root_leaf_counts[root_name] == 1
            else f"{root_name}_{leaf_spec.name}"
        )
        out.append(
            UsdPhysicsSpatialTendonSpec(
                tendon_name,
                chain,
                offset=_as_float(_attr_val(root_prim, f"{rp}offset"), 0.0) * scale_m,
                rest_length=_as_float(rest_raw, 0.0) * scale_m,
                lower_limit=(
                    -math.inf
                    if lo_raw is None
                    else (
                        _as_float(lo_raw) * scale_m
                        if math.isfinite(_as_float(lo_raw))
                        else _as_float(lo_raw)
                    )
                ),
                upper_limit=(
                    math.inf
                    if hi_raw is None
                    else (
                        _as_float(hi_raw) * scale_m
                        if math.isfinite(_as_float(hi_raw))
                        else _as_float(hi_raw)
                    )
                ),
                stiffness=_as_float(_attr_val(root_prim, f"{rp}stiffness"), 0.0),
                damping=_as_float(_attr_val(root_prim, f"{rp}damping"), 0.0),
                limit_stiffness=math.inf if klim_raw is None else _as_float(klim_raw),
                limit_damping=_as_float(_attr_val(root_prim, f"{rp}limitDamping"), 0.0),
            )
        )
    return out


def _transform_points_world(
    raw_points: Sequence[Any], info: _WorldPrimInfo, scale_m: float, /
) -> list[tuple[float, float, float]]:
    pts = np.asarray(raw_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Deformable {info.prim.path!r} points must have shape (N, 3).",
        )
    scaled = pts * (info.world_scale * scale_m)[None, :]
    world = (scaled @ info.world_rot.T) + info.world_pos[None, :]
    return [(float(row[0]), float(row[1]), float(row[2])) for row in world]


def _parse_tet_indices(raw_tets: Any, path: str, /) -> list[tuple[int, int, int, int]]:
    if not isinstance(raw_tets, (list, tuple)) or not raw_tets:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, f"TetMesh {path!r} requires tetVertexIndices."
        )
    first = raw_tets[0]
    if isinstance(first, (list, tuple)):
        return [(int(t[0]), int(t[1]), int(t[2]), int(t[3])) for t in raw_tets]
    if len(raw_tets) % 4 != 0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Flat tetVertexIndices on {path!r} must have length divisible by 4.",
        )
    return [
        (
            int(raw_tets[i]),
            int(raw_tets[i + 1]),
            int(raw_tets[i + 2]),
            int(raw_tets[i + 3]),
        )
        for i in range(0, len(raw_tets), 4)
    ]


def _extract_deformables(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> list[UsdPhysicsDeformableSpec]:
    info_by_path = {info.prim.path: info for info in infos}
    deform_infos = [
        info
        for info in infos
        if "OmniPhysicsDeformableBodyAPI" in info.prim.api_schemas
        or "OmniPhysicsVolumeDeformableSimAPI" in info.prim.api_schemas
        or "OmniPhysicsSurfaceDeformableSimAPI" in info.prim.api_schemas
    ]
    # Avoid double-extracting a child sim mesh whose parent carries DeformableBodyAPI.
    body_roots = [
        info
        for info in deform_infos
        if "OmniPhysicsDeformableBodyAPI" in info.prim.api_schemas
    ]
    if not body_roots:
        body_roots = deform_infos
    name_map = _unique_names_for_paths([info.prim.path for info in body_roots])
    out: list[UsdPhysicsDeformableSpec] = []
    for root in body_roots:
        out.append(
            _extract_one_deformable(root, name_map[root.prim.path], info_by_path, scale_m)
        )
    return out


def _find_sim_and_skin_prims(
    root: _WorldPrimInfo, info_by_path: Mapping[str, _WorldPrimInfo], /
) -> tuple[_WorldPrimInfo, UsdPhysicsDeformableKind, _WorldPrimInfo | None]:
    prim = root.prim
    if (
        "OmniPhysicsVolumeDeformableSimAPI" in prim.api_schemas
        or prim.type_name == "TetMesh"
    ):
        skin = _find_child_skin_mesh(root, info_by_path)
        return root, "volume-tet", skin
    if "OmniPhysicsSurfaceDeformableSimAPI" in prim.api_schemas:
        skin = _find_child_skin_mesh(root, info_by_path)
        return root, "surface-cloth", skin
    sim_info: _WorldPrimInfo | None = None
    kind: UsdPhysicsDeformableKind = "volume-tet"
    skin_info: _WorldPrimInfo | None = None
    for child in prim.children:
        c_info = info_by_path.get(child.path)
        if c_info is None:
            continue
        if (
            "OmniPhysicsVolumeDeformableSimAPI" in child.api_schemas
            or child.type_name == "TetMesh"
        ):
            sim_info = c_info
            kind = "volume-tet"
        elif "OmniPhysicsSurfaceDeformableSimAPI" in child.api_schemas:
            sim_info = c_info
            kind = "surface-cloth"
        elif child.type_name == "Mesh" and skin_info is None:
            skin_info = c_info
    if sim_info is None:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Deformable {prim.path!r} lacks volume or surface simulation mesh.",
        )
    return sim_info, kind, skin_info


def _find_child_skin_mesh(
    root: _WorldPrimInfo, info_by_path: Mapping[str, _WorldPrimInfo], /
) -> _WorldPrimInfo | None:
    rel_target = _omni_rel(root.prim, "skinnedMesh")
    if rel_target and rel_target in info_by_path:
        return info_by_path[rel_target]
    for child in root.prim.children:
        if (
            child.type_name == "Mesh"
            and "OmniPhysicsSurfaceDeformableSimAPI" not in child.api_schemas
            and "OmniPhysicsVolumeDeformableSimAPI" not in child.api_schemas
        ):
            return info_by_path.get(child.path)
    return None


def _extract_one_deformable(
    root: _WorldPrimInfo,
    name: str,
    info_by_path: Mapping[str, _WorldPrimInfo],
    scale_m: float,
    /,
) -> UsdPhysicsDeformableSpec:
    sim_info, kind, skin_info = _find_sim_and_skin_prims(root, info_by_path)
    raw_pts = _omni_attr(sim_info.prim, "restShapePoints") or _attr_val(
        sim_info.prim, "points"
    )
    if not raw_pts:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Deformable {root.prim.path!r} requires rest points.",
        )
    pts = _transform_points_world(raw_pts, sim_info, scale_m)
    tets: list[tuple[int, int, int, int]] = []
    tris: list[tuple[int, int, int]] = []
    if kind == "volume-tet":
        tets = _parse_tet_indices(
            _attr_val(sim_info.prim, "tetVertexIndices"), sim_info.prim.path
        )
    else:
        fvc = [
            int(c)
            for c in (_attr_val(sim_info.prim, "faceVertexCounts", default=[]) or [])
        ]
        fvi = [
            int(i)
            for i in (_attr_val(sim_info.prim, "faceVertexIndices", default=[]) or [])
        ]
        tri_arr = _triangulate_polygons(fvc, fvi, sim_info.prim.path)
        tris = [(int(r[0]), int(r[1]), int(r[2])) for r in tri_arr]
    s_pts: list[tuple[float, float, float]] = []
    s_tris: list[tuple[int, int, int]] = []
    if skin_info is not None:
        raw_spts = _attr_val(skin_info.prim, "points")
        if raw_spts:
            s_pts = _transform_points_world(raw_spts, skin_info, scale_m)
            sfvc = [
                int(c)
                for c in (_attr_val(skin_info.prim, "faceVertexCounts", default=[]) or [])
            ]
            sfvi = [
                int(i)
                for i in (
                    _attr_val(skin_info.prim, "faceVertexIndices", default=[]) or []
                )
            ]
            if sfvc and sfvi:
                stri = _triangulate_polygons(sfvc, sfvi, skin_info.prim.path)
                s_tris = [(int(r[0]), int(r[1]), int(r[2])) for r in stri]
    fixed_raw = _omni_attr(root.prim, "fixedVertexIndices") or _omni_attr(
        sim_info.prim, "fixedVertexIndices"
    )
    fixed = [int(v) for v in (fixed_raw or [])]
    mat_targets = (
        root.prim.relationships.get("material:binding:physics")
        or root.prim.relationships.get("material:binding")
        or sim_info.prim.relationships.get("material:binding:physics")
        or sim_info.prim.relationships.get("material:binding")
    )
    mat_path = mat_targets[0] if mat_targets else None
    self_col = _as_bool(_omni_attr(root.prim, "selfCollision"), False)
    c_thick = _as_float(_omni_attr(root.prim, "contactThickness"), 0.0) * scale_m
    return UsdPhysicsDeformableSpec(
        root.prim.path,
        name,
        kind,
        pts,
        tetrahedra=tets,
        triangles=tris,
        skinned_points=s_pts,
        skinned_triangles=s_tris,
        fixed_vertex_indices=fixed,
        material_path=mat_path,
        self_collision=self_col,
        contact_thickness=c_thick,
    )


def _extract_attachments(
    infos: Sequence[_WorldPrimInfo], scale_m: float, /
) -> list[UsdPhysicsAttachmentSpec]:
    att_infos = [
        info
        for info in infos
        if info.prim.type_name == "OmniPhysicsAttachment"
        or info.prim.type_name in _ATTACHMENT_TYPE_TO_KIND
    ]
    name_map = _unique_names_for_paths([info.prim.path for info in att_infos])
    out: list[UsdPhysicsAttachmentSpec] = []
    for info in att_infos:
        prim = info.prim
        if prim.type_name in _ATTACHMENT_TYPE_TO_KIND:
            kind = _ATTACHMENT_TYPE_TO_KIND[prim.type_name]
        else:
            kind_raw = str(_omni_attr(prim, "attachmentKind", default="vtx-xform"))
            kind = parse(kind_raw, UsdPhysicsAttachmentKind, "attachmentKind")
        src0 = _omni_rel(prim, "src0", "actor0")
        if not src0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Attachment {prim.path!r} requires src0 relationship.",
            )
        src1 = _omni_rel(prim, "src1", "actor1")
        idx0 = [
            int(v)
            for v in (
                _omni_attr(
                    prim, "vtxIndicesSrc0", "tetIndicesSrc0", "triIndicesSrc0", "indices0"
                )
                or []
            )
        ]
        idx1 = [
            int(v)
            for v in (
                _omni_attr(
                    prim, "vtxIndicesSrc1", "tetIndicesSrc1", "triIndicesSrc1", "indices1"
                )
                or []
            )
        ]
        c0_raw = _omni_attr(prim, "tetCoordsSrc0", "triCoordsSrc0", "coords0") or []
        c1_raw = (
            _omni_attr(
                prim, "tetCoordsSrc1", "triCoordsSrc1", "localPositionsSrc1", "coords1"
            )
            or []
        )
        c0 = [tuple(float(x) for x in row) for row in c0_raw]
        is_xform_dst = kind in ("vtx-xform", "tet-xform", "tri-xform")
        c1 = [
            tuple(float(x) * (scale_m if is_xform_dst else 1.0) for x in row)
            for row in c1_raw
        ]
        comp = _as_float(_omni_attr(prim, "compliance"), 0.0)
        out.append(
            UsdPhysicsAttachmentSpec(
                prim.path,
                name_map[prim.path],
                kind,
                src0,
                src1,
                indices0=idx0,
                coords0=c0,
                indices1=idx1,
                coords1=c1,
                compliance=comp,
            )
        )
    return out


def _extract_element_filters(
    infos: Sequence[_WorldPrimInfo], /
) -> list[UsdPhysicsElementFilterSpec]:
    out: list[UsdPhysicsElementFilterSpec] = []
    for info in infos:
        prim = info.prim
        if (
            "OmniPhysicsElementCollisionFilterAPI" not in prim.api_schemas
            and prim.type_name != "OmniPhysicsElementCollisionFilter"
        ):
            continue
        b0 = _omni_rel(prim, "src0", "body0") or prim.path
        b1 = _omni_rel(prim, "src1", "body1") or ""
        k0_raw = str(_omni_attr(prim, "targetKind0", "kind0", default="tetrahedron"))
        k1_raw = str(_omni_attr(prim, "targetKind1", "kind1", default="tetrahedron"))
        k0 = parse(k0_raw, ElementFilterTargetKind, "targetKind0")
        k1 = parse(k1_raw, ElementFilterTargetKind, "targetKind1")
        idx0 = [int(v) for v in (_omni_attr(prim, "groupElemIndices0", "indices0") or [])]
        idx1 = [int(v) for v in (_omni_attr(prim, "groupElemIndices1", "indices1") or [])]
        out.append(
            UsdPhysicsElementFilterSpec(
                prim.path,
                "" if k0 == "all" else b0,
                k0,
                "" if k1 == "all" else b1,
                k1,
                indices0=idx0,
                indices1=idx1,
            )
        )
    return out


def _stage_to_document(
    stage: _UsdStageAst,
    policy: UsdPhysicsPolicy,
    losses: _LossAccumulator,
    /,
) -> tuple[UsdPhysicsSceneDocument, dict[str, _WorldPrimInfo]]:
    default_prim = str(
        stage.metadata.get("defaultPrim")
        or (stage.root_prims[0].name if stage.root_prims else "World")
    )
    mpu_raw = stage.metadata.get("metersPerUnit")
    meters_per_unit = (
        float(mpu_raw)
        if mpu_raw is not None
        else (1.0 if policy.meters_per_unit is None else policy.meters_per_unit)
    )
    if not math.isfinite(meters_per_unit) or meters_per_unit <= 0.0:
        _fail(
            AdapterStatus.MALFORMED_SOURCE, "USD metersPerUnit must be positive finite."
        )
    up_raw = stage.metadata.get("upAxis")
    up_axis = (
        _as_axis(up_raw, "Z")
        if up_raw is not None
        else ("Z" if policy.up_axis is None else policy.up_axis)
    )
    infos: list[_WorldPrimInfo] = []
    _collect_world_prims(
        stage.root_prims,
        np.zeros((3,), dtype=np.float64),
        np.eye(3, dtype=np.float64),
        np.ones((3,), dtype=np.float64),
        "",
        False,
        meters_per_unit,
        infos,
    )
    _check_prim_schema_losses(infos, losses)
    info_by_path = {info.prim.path: info for info in infos}
    scene = _extract_scene_settings(infos, default_prim, meters_per_unit, up_axis)
    rigid_mats, deform_mats = _extract_materials(infos, meters_per_unit)
    bodies = _extract_bodies(infos, meters_per_unit)
    body_info_map = {
        b.path: info_by_path[b.path] for b in bodies if b.path in info_by_path
    }
    colliders = _extract_colliders(infos, body_info_map, meters_per_unit)
    joints, mimics = _extract_joints_and_mimics(infos, meters_per_unit)
    fixed_tendons = _extract_fixed_tendons(infos)
    spatial_tendons = _extract_spatial_tendons(infos, meters_per_unit)
    deformables = _extract_deformables(infos, meters_per_unit)
    attachments = _extract_attachments(infos, meters_per_unit)
    element_filters = _extract_element_filters(infos)
    doc = UsdPhysicsSceneDocument(
        default_prim=default_prim,
        meters_per_unit=meters_per_unit,
        up_axis=up_axis,
        scene=scene,
        materials=rigid_mats,
        deformable_materials=deform_mats,
        bodies=bodies,
        colliders=colliders,
        joints=joints,
        mimics=mimics,
        fixed_tendons=fixed_tendons,
        spatial_tendons=spatial_tendons,
        deformables=deformables,
        attachments=attachments,
        element_filters=element_filters,
    )
    return doc, info_by_path


# ---------------------------------------------------------------------------
# Section 8: Canonical .usda Deterministic Serializer & Read/Write APIs.
# ---------------------------------------------------------------------------


_KIND_TO_SHAPE_TYPE: dict[UsdPhysicsColliderKind, str] = {
    "sphere": "Sphere",
    "capsule": "Capsule",
    "cube": "Cube",
    "cylinder": "Cylinder",
    "cone": "Cone",
    "mesh": "Mesh",
}

_KIND_TO_JOINT_TYPE: dict[UsdPhysicsJointKind, str] = {
    "fixed": "PhysicsFixedJoint",
    "revolute": "PhysicsRevoluteJoint",
    "prismatic": "PhysicsPrismaticJoint",
    "spherical": "PhysicsSphericalJoint",
    "distance": "PhysicsDistanceJoint",
    "d6": "PhysicsD6Joint",
}

_KIND_TO_ATTACHMENT_TYPE: dict[UsdPhysicsAttachmentKind, str] = {
    "vtx-tet": "OmniPhysicsVtxTetAttachment",
    "vtx-tri": "OmniPhysicsVtxTriAttachment",
    "vtx-xform": "OmniPhysicsVtxXformAttachment",
    "tet-xform": "OmniPhysicsTetXformAttachment",
    "tri-xform": "OmniPhysicsTriXformAttachment",
    "vtx-vtx": "OmniPhysicsVtxVtxAttachment",
}


def _fmt_float(value: float, /) -> str:
    if _is_neg_inf(value):
        return "-inf"
    if _is_pos_inf(value):
        return "inf"
    clean = 0.0 if value == 0.0 else float(value)
    return repr(clean)


def _fmt_tuple(values: Sequence[float], /) -> str:
    return "(" + ", ".join(_fmt_float(v) for v in values) + ")"


def _fmt_int_list(values: Sequence[int], /) -> str:
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def _fmt_vec_list(rows: Sequence[Sequence[float]], /) -> str:
    return "[" + ", ".join(_fmt_tuple(row) for row in rows) + "]"


def _fmt_tet_list(rows: Sequence[tuple[int, int, int, int]], /) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {d})" for a, b, c, d in rows) + "]"


def _fmt_str_list(values: Sequence[str], /) -> str:
    return "[" + ", ".join(f'"{v}"' for v in values) + "]"


@dataclass(slots=True)
class _EmitNode:
    name: str
    path: str
    type_name: str
    api_schemas: list[str]
    lines: list[str]
    children: dict[str, _EmitNode]


def _ensure_emit_node(
    roots: dict[str, _EmitNode], prim_path: str, default_type: str = "Xform", /
) -> _EmitNode:
    parts = [p for p in PurePosixPath(prim_path).parts if p != "/"]
    if not parts:
        raise ValueError(f"Invalid USD prim path {prim_path!r}.")
    top = parts[0]
    top_type = default_type if len(parts) == 1 else "Xform"
    if top not in roots:
        roots[top] = _EmitNode(top, f"/{top}", top_type, [], [], {})
    node = roots[top]
    cur_path = f"/{top}"
    last_idx = len(parts) - 1
    for idx in range(1, len(parts)):
        part = parts[idx]
        cur_path = f"{cur_path}/{part}"
        node_type = default_type if idx == last_idx else "Xform"
        if part not in node.children:
            node.children[part] = _EmitNode(part, cur_path, node_type, [], [], {})
        node = node.children[part]
    return node


def _add_schema(node: _EmitNode, schema: str, /) -> None:
    if schema not in node.api_schemas:
        node.api_schemas.append(schema)


def _emit_xform_lines(
    node: _EmitNode,
    pos: tuple[float, float, float],
    ori: tuple[float, float, float, float],
    scale: tuple[float, float, float],
    inv_scale: float,
    /,
) -> None:
    order: list[str] = []
    if pos != _ZERO_VEC3:
        scaled_pos = tuple(v * inv_scale for v in pos)
        node.lines.append(f"double3 xformOp:translate = {_fmt_tuple(scaled_pos)}")
        order.append("xformOp:translate")
    if ori != _IDENTITY_QUAT:
        node.lines.append(f"quatf xformOp:orient = {_fmt_tuple(ori)}")
        order.append("xformOp:orient")
    if scale != _ONE_VEC3:
        node.lines.append(f"float3 xformOp:scale = {_fmt_tuple(scale)}")
        order.append("xformOp:scale")
    if order:
        node.lines.append(f"uniform token[] xformOpOrder = {_fmt_str_list(order)}")


def _emit_materials_into_tree(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    scale_m = 1.0 / inv_scale
    vol_factor = scale_m**3
    for mat in doc.materials:
        node = _ensure_emit_node(roots, mat.path, "Material")
        node.type_name = "Material"
        _add_schema(node, "PhysicsMaterialAPI")
        node.lines.append(
            f"float physics:staticFriction = {_fmt_float(mat.static_friction)}"
        )
        node.lines.append(
            f"float physics:dynamicFriction = {_fmt_float(mat.dynamic_friction)}"
        )
        node.lines.append(f"float physics:restitution = {_fmt_float(mat.restitution)}")
        if mat.torsional_friction > 0.0:
            node.lines.append(
                f"float physxMaterial:torsionalFriction = {_fmt_float(mat.torsional_friction)}"
            )
        if mat.rolling_friction > 0.0:
            node.lines.append(
                f"float physxMaterial:rollingFriction = {_fmt_float(mat.rolling_friction)}"
            )
        if mat.density is not None:
            node.lines.append(
                f"float physics:density = {_fmt_float(mat.density * vol_factor)}"
            )
    for dmat in doc.deformable_materials:
        node = _ensure_emit_node(roots, dmat.path, "Material")
        node.type_name = "Material"
        _add_schema(node, "OmniPhysicsDeformableMaterialAPI")
        node.lines.append(
            f"float omniphysics:youngsModulus = {_fmt_float(dmat.youngs_modulus * scale_m)}"
        )
        node.lines.append(
            f"float omniphysics:poissonsRatio = {_fmt_float(dmat.poissons_ratio)}"
        )
        node.lines.append(
            f"float omniphysics:density = {_fmt_float(dmat.density * vol_factor)}"
        )
        node.lines.append(f"float omniphysics:damping = {_fmt_float(dmat.damping)}")
        if dmat.thickness is not None:
            node.lines.append(
                f"float omniphysics:surfaceThickness = {_fmt_float(dmat.thickness * inv_scale)}"
            )
        if dmat.bending_scale != 1.0:
            node.lines.append(
                f"float omniphysics:bendingScale = {_fmt_float(dmat.bending_scale)}"
            )
        if dmat.bending_damping > 0.0:
            node.lines.append(
                f"float omniphysics:surfaceBendDamping = {_fmt_float(dmat.bending_damping)}"
            )
        node.lines.append(
            f"float omniphysics:dynamicFriction = {_fmt_float(dmat.dynamic_friction)}"
        )


def _emit_bodies_into_tree(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    inv_scale2 = inv_scale * inv_scale
    vol_factor = 1.0 / (inv_scale**3)
    for body in doc.bodies:
        node = _ensure_emit_node(roots, body.path, "Xform")
        _add_schema(node, "PhysicsRigidBodyAPI")
        _add_schema(node, "PhysicsMassAPI")
        if body.is_articulation_root:
            _add_schema(node, "PhysicsArticulationRootAPI")
        _emit_xform_lines(node, body.position, body.orientation, _ONE_VEC3, inv_scale)
        node.lines.append(
            f"bool physics:rigidBodyEnabled = {1 if body.rigid_body_enabled else 0}"
        )
        node.lines.append(f"bool physics:kinematicEnabled = {1 if body.kinematic else 0}")
        if body.linear_velocity != _ZERO_VEC3:
            v_lin = tuple(v * inv_scale for v in body.linear_velocity)
            node.lines.append(f"vector3f physics:velocity = {_fmt_tuple(v_lin)}")
        if body.angular_velocity != _ZERO_VEC3:
            v_ang = tuple(_rad_to_deg(v) for v in body.angular_velocity)
            node.lines.append(f"vector3f physics:angularVelocity = {_fmt_tuple(v_ang)}")
        if body.mass is not None:
            node.lines.append(f"float physics:mass = {_fmt_float(body.mass)}")
        if body.density is not None:
            node.lines.append(
                f"float physics:density = {_fmt_float(body.density * vol_factor)}"
            )
        if body.center_of_mass != _ZERO_VEC3:
            com = tuple(v * inv_scale for v in body.center_of_mass)
            node.lines.append(f"point3f physics:centerOfMass = {_fmt_tuple(com)}")
        if body.diagonal_inertia is not None:
            diag = tuple(v * inv_scale2 for v in body.diagonal_inertia)
            node.lines.append(f"float3 physics:diagonalInertia = {_fmt_tuple(diag)}")
        if body.principal_axes != _IDENTITY_QUAT:
            node.lines.append(
                f"quatf physics:principalAxes = {_fmt_tuple(body.principal_axes)}"
            )


def _emit_colliders_into_tree(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    body_paths = {body.path for body in doc.bodies}
    for col in doc.colliders:
        node = _ensure_emit_node(roots, col.path, _KIND_TO_SHAPE_TYPE[col.kind])
        node.type_name = _KIND_TO_SHAPE_TYPE[col.kind]
        _add_schema(node, "PhysicsCollisionAPI")
        if col.path not in body_paths:
            _emit_xform_lines(
                node, col.local_position, col.local_orientation, col.scale, inv_scale
            )
        node.lines.append(
            f"bool physics:collisionEnabled = {1 if col.collision_enabled else 0}"
        )
        if col.material_path is not None:
            node.lines.append(f"rel material:binding:physics = <{col.material_path}>")
        _emit_collider_shape_attrs(node, col, inv_scale)


def _emit_collider_shape_attrs(
    node: _EmitNode, col: UsdPhysicsColliderSpec, inv_scale: float, /
) -> None:
    match col.kind:
        case "sphere":
            rad = (col.radius or 0.5) * inv_scale
            node.lines.append(f"double radius = {_fmt_float(rad)}")
        case "capsule" | "cylinder" | "cone":
            rad = (col.radius or 0.5) * inv_scale
            hgt = (col.height or 1.0) * inv_scale
            node.lines.append(f"double radius = {_fmt_float(rad)}")
            node.lines.append(f"double height = {_fmt_float(hgt)}")
            node.lines.append(f'uniform token axis = "{col.axis}"')
        case "cube":
            sz = (col.size or 2.0) * inv_scale
            node.lines.append(f"double size = {_fmt_float(sz)}")
        case "mesh":
            scaled_pts = [tuple(c * inv_scale for c in p) for p in col.points]
            node.lines.append(f"point3f[] points = {_fmt_vec_list(scaled_pts)}")
            node.lines.append(
                f"int[] faceVertexCounts = {_fmt_int_list(col.face_vertex_counts)}"
            )
            node.lines.append(
                f"int[] faceVertexIndices = {_fmt_int_list(col.face_vertex_indices)}"
            )
            if col.approximation != "none":
                _add_schema(node, "PhysicsMeshCollisionAPI")
                node.lines.append(
                    f'uniform token physics:approximation = "{col.approximation}"'
                )
            if col.sdf_spec is not None:
                _add_schema(node, "PhysxSDFMeshCollisionAPI")
                s = col.sdf_spec
                node.lines.append(
                    f"int physxSDFMeshCollision:sdfResolution = {s.sdf_resolution}"
                )
                node.lines.append(
                    f"int physxSDFMeshCollision:sdfSubgridResolution = {s.sdf_subgrid_resolution}"
                )
                node.lines.append(
                    "int physxSDFMeshCollision:sdfBitsPerSubgridPixel = "
                    f"{s.sdf_bits_per_subgrid_pixel}"
                )
                node.lines.append(
                    "float physxSDFMeshCollision:sdfNarrowBandThickness = "
                    f"{_fmt_float(s.sdf_narrow_band_thickness * inv_scale)}"
                )
        case _ as unreachable:
            assert_never(unreachable)


def _emit_joint_drives_and_limits(
    node: _EmitNode, joint: UsdPhysicsJointSpec, inv_scale: float, /
) -> None:
    rad_to_deg = math.pi / 180.0
    inv_s2 = inv_scale * inv_scale
    for lim in joint.limits:
        _add_schema(node, f"PhysicsLimitAPI:{lim.axis}")
        is_ang = lim.axis.startswith("rot") or lim.axis == "angular"
        if not _is_neg_inf(lim.low):
            val = _rad_to_deg(lim.low) if is_ang else lim.low * inv_scale
            node.lines.append(f"float limit:{lim.axis}:physics:low = {_fmt_float(val)}")
        if not _is_pos_inf(lim.high):
            val = _rad_to_deg(lim.high) if is_ang else lim.high * inv_scale
            node.lines.append(f"float limit:{lim.axis}:physics:high = {_fmt_float(val)}")
    for drv in joint.drives:
        _add_schema(node, f"PhysicsDriveAPI:{drv.axis}")
        is_ang = drv.axis in _ANGULAR_DRIVE_AXES
        if is_ang:
            gain_scale = rad_to_deg * inv_s2 if drv.drive_type == "force" else rad_to_deg
            k = drv.stiffness * gain_scale
            d = drv.damping * gain_scale
            fmax_out = (
                drv.max_force * inv_s2 if math.isfinite(drv.max_force) else drv.max_force
            )
            tpos = _rad_to_deg(drv.target_position)
            tvel = _rad_to_deg(drv.target_velocity)
        else:
            k = drv.stiffness
            d = drv.damping
            fmax_out = (
                drv.max_force * inv_scale
                if math.isfinite(drv.max_force)
                else drv.max_force
            )
            tpos = drv.target_position * inv_scale
            tvel = drv.target_velocity * inv_scale
        node.lines.append(
            f'uniform token drive:{drv.axis}:physics:type = "{drv.drive_type}"'
        )
        node.lines.append(f"float drive:{drv.axis}:physics:stiffness = {_fmt_float(k)}")
        node.lines.append(f"float drive:{drv.axis}:physics:damping = {_fmt_float(d)}")
        if math.isfinite(fmax_out):
            node.lines.append(
                f"float drive:{drv.axis}:physics:maxForce = {_fmt_float(fmax_out)}"
            )
        node.lines.append(
            f"float drive:{drv.axis}:physics:targetPosition = {_fmt_float(tpos)}"
        )
        node.lines.append(
            f"float drive:{drv.axis}:physics:targetVelocity = {_fmt_float(tvel)}"
        )
        if drv.performance_envelope is not None:
            _emit_drive_envelope(
                node, drv.axis, is_ang, drv.performance_envelope, inv_scale
            )


def _emit_drive_envelope(
    node: _EmitNode,
    axis: str,
    is_ang: bool,
    env: UsdPhysicsDriveEnvelopeSpec,
    inv_scale: float,
    /,
) -> None:
    _add_schema(node, f"PhysxDrivePerformanceEnvelopeAPI:{axis}")
    p = f"physxDrivePerformanceEnvelope:{axis}:"
    rad_to_deg = math.pi / 180.0
    inv_s2 = inv_scale * inv_scale
    if math.isfinite(env.max_actuator_velocity):
        vmax = (
            _rad_to_deg(env.max_actuator_velocity)
            if is_ang
            else env.max_actuator_velocity * inv_scale
        )
        node.lines.append(f"float {p}maxActuatorVelocity = {_fmt_float(vmax)}")
    if is_ang:
        cr = (env.velocity_dependent_resistance * rad_to_deg) * inv_s2
        gse = (env.speed_effort_gradient / rad_to_deg) / inv_s2
    else:
        cr = env.velocity_dependent_resistance
        gse = env.speed_effort_gradient
    node.lines.append(f"float {p}velocityDependentResistance = {_fmt_float(cr)}")
    node.lines.append(f"float {p}speedEffortGradient = {_fmt_float(gse)}")


def _emit_joints_mimics_tendons(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    joint_nodes: dict[str, _EmitNode] = {}
    joint_kinds: dict[str, UsdPhysicsJointKind] = {}
    for joint in doc.joints:
        node = _ensure_emit_node(roots, joint.path, _KIND_TO_JOINT_TYPE[joint.kind])
        node.type_name = _KIND_TO_JOINT_TYPE[joint.kind]
        joint_nodes[joint.path] = node
        joint_kinds[joint.path] = joint.kind
        _emit_one_joint_body(node, joint, inv_scale)
    for mimic in doc.mimics:
        node = joint_nodes.get(mimic.follower_joint_path) or _ensure_emit_node(
            roots, mimic.follower_joint_path, "PhysicsRevoluteJoint"
        )
        _add_schema(node, f"PhysxMimicJointAPI:{mimic.axis}")
        p = f"physxMimicJoint:{mimic.axis}:"
        node.lines.append(f"rel {p}referenceJoint = <{mimic.reference_joint_path}>")
        node.lines.append(f"float {p}gearing = {_fmt_float(mimic.gearing)}")
        is_rev = joint_kinds.get(mimic.follower_joint_path, "revolute") == "revolute"
        off_out = _rad_to_deg(mimic.offset) if is_rev else mimic.offset * inv_scale
        node.lines.append(f"float {p}offset = {_fmt_float(off_out)}")
        if mimic.natural_frequency is not None:
            node.lines.append(
                f"float {p}naturalFrequency = {_fmt_float(mimic.natural_frequency)}"
            )
        if mimic.damping_ratio is not None:
            node.lines.append(
                f"float {p}dampingRatio = {_fmt_float(mimic.damping_ratio)}"
            )
    _emit_fixed_tendons(roots, doc, joint_nodes)
    _emit_spatial_tendons(roots, doc, inv_scale)


def _emit_one_joint_body(
    node: _EmitNode, joint: UsdPhysicsJointSpec, inv_scale: float, /
) -> None:
    if joint.body0_path is not None:
        node.lines.append(f"rel physics:body0 = <{joint.body0_path}>")
    node.lines.append(f"rel physics:body1 = <{joint.body1_path}>")
    p0 = tuple(v * inv_scale for v in joint.local_pos0)
    p1 = tuple(v * inv_scale for v in joint.local_pos1)
    node.lines.append(f"point3f physics:localPos0 = {_fmt_tuple(p0)}")
    node.lines.append(f"quatf physics:localRot0 = {_fmt_tuple(joint.local_rot0)}")
    node.lines.append(f"point3f physics:localPos1 = {_fmt_tuple(p1)}")
    node.lines.append(f"quatf physics:localRot1 = {_fmt_tuple(joint.local_rot1)}")
    if joint.kind in ("revolute", "prismatic", "spherical"):
        node.lines.append(f'uniform token physics:axis = "{joint.axis}"')
    if joint.lower_limit is not None and math.isfinite(joint.lower_limit):
        val = (
            _rad_to_deg(joint.lower_limit)
            if joint.kind == "revolute"
            else joint.lower_limit * inv_scale
        )
        node.lines.append(f"float physics:lowerLimit = {_fmt_float(val)}")
    if joint.upper_limit is not None and math.isfinite(joint.upper_limit):
        val = (
            _rad_to_deg(joint.upper_limit)
            if joint.kind == "revolute"
            else joint.upper_limit * inv_scale
        )
        node.lines.append(f"float physics:upperLimit = {_fmt_float(val)}")
    if joint.cone_angle0_limit is not None:
        node.lines.append(
            f"float physics:coneAngle0Limit = {_fmt_float(_rad_to_deg(joint.cone_angle0_limit))}"
        )
    if joint.cone_angle1_limit is not None:
        node.lines.append(
            f"float physics:coneAngle1Limit = {_fmt_float(_rad_to_deg(joint.cone_angle1_limit))}"
        )
    if joint.min_distance is not None:
        node.lines.append(
            f"float physics:minDistance = {_fmt_float(joint.min_distance * inv_scale)}"
        )
    if joint.max_distance is not None:
        node.lines.append(
            f"float physics:maxDistance = {_fmt_float(joint.max_distance * inv_scale)}"
        )
    _emit_joint_physx_attrs(node, joint, inv_scale)
    _emit_joint_drives_and_limits(node, joint, inv_scale)


def _emit_joint_physx_attrs(
    node: _EmitNode, joint: UsdPhysicsJointSpec, inv_scale: float, /
) -> None:
    if joint.collision_enabled:
        node.lines.append("bool physics:collisionEnabled = 1")
    if not joint.joint_enabled:
        node.lines.append("bool physics:jointEnabled = 0")
    if joint.exclude_from_articulation:
        node.lines.append("bool physics:excludeFromArticulation = 1")
    has_physx = (
        joint.damping > 0.0
        or joint.friction > 0.0
        or joint.armature > 0.0
        or joint.max_joint_velocity is not None
    )
    if has_physx:
        _add_schema(node, "PhysxJointAPI")
    is_ang_joint = _joint_physx_is_angular(joint.kind, joint.limits)
    inv_s2 = inv_scale * inv_scale
    if joint.damping > 0.0:
        d_out = joint.damping * inv_s2 if is_ang_joint else joint.damping
        node.lines.append(f"float physxJoint:damping = {_fmt_float(d_out)}")
    if joint.friction > 0.0:
        f_out = joint.friction * inv_s2 if is_ang_joint else joint.friction * inv_scale
        node.lines.append(f"float physxJoint:jointFriction = {_fmt_float(f_out)}")
    if joint.armature > 0.0:
        a_out = joint.armature * inv_s2 if is_ang_joint else joint.armature
        node.lines.append(f"float physxJoint:armature = {_fmt_float(a_out)}")
    if joint.max_joint_velocity is not None:
        vmax = (
            _rad_to_deg(joint.max_joint_velocity)
            if is_ang_joint
            else joint.max_joint_velocity * inv_scale
        )
        node.lines.append(f"float physxJoint:maxJointVelocity = {_fmt_float(vmax)}")


def _emit_fixed_tendons(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    joint_nodes: Mapping[str, _EmitNode],
    /,
) -> None:
    for tendon in doc.fixed_tendons:
        p = f"physxTendon:{tendon.name}:"
        for axis in tendon.axes:
            node = joint_nodes.get(axis.joint_path) or _ensure_emit_node(
                roots, axis.joint_path, "PhysicsRevoluteJoint"
            )
            is_root = axis.joint_path == tendon.root_joint_path
            _add_schema(
                node,
                f"PhysxTendonAxisRootAPI:{tendon.name}"
                if is_root
                else f"PhysxTendonAxisAPI:{tendon.name}",
            )
            node.lines.append(f"float {p}gearing = {_fmt_float(axis.gearing)}")
            if axis.force_coefficient != 1.0:
                node.lines.append(
                    f"float {p}forceCoefficient = {_fmt_float(axis.force_coefficient)}"
                )
            if is_root:
                node.lines.append(f"float {p}offset = {_fmt_float(tendon.offset)}")
                node.lines.append(
                    f"float {p}restLength = {_fmt_float(tendon.rest_length)}"
                )
                if not _is_neg_inf(tendon.lower_limit):
                    node.lines.append(
                        f"float {p}lowerLimit = {_fmt_float(tendon.lower_limit)}"
                    )
                if not _is_pos_inf(tendon.upper_limit):
                    node.lines.append(
                        f"float {p}upperLimit = {_fmt_float(tendon.upper_limit)}"
                    )
                node.lines.append(f"float {p}stiffness = {_fmt_float(tendon.stiffness)}")
                node.lines.append(f"float {p}damping = {_fmt_float(tendon.damping)}")
                if math.isfinite(tendon.limit_stiffness):
                    node.lines.append(
                        f"float {p}limitStiffness = {_fmt_float(tendon.limit_stiffness)}"
                    )
                if tendon.limit_damping > 0.0:
                    node.lines.append(
                        f"float {p}limitDamping = {_fmt_float(tendon.limit_damping)}"
                    )


def _emit_spatial_tendons(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    for tendon in doc.spatial_tendons:
        for idx, att in enumerate(tendon.attachments):
            node = _ensure_emit_node(roots, att.body_path, "Xform")
            schema = _spatial_tendon_schema_for_role(att.role, att.name)
            _add_schema(node, schema)
            p = f"physxTendon:{att.name}:"
            lpos = tuple(v * inv_scale for v in att.local_position)
            node.lines.append(f"point3f {p}localPos = {_fmt_tuple(lpos)}")
            if att.gearing != 1.0:
                node.lines.append(f"float {p}gearing = {_fmt_float(att.gearing)}")
            if idx > 0 and att.parent_body_path is not None:
                node.lines.append(f"rel {p}parentLink = <{att.parent_body_path}>")
            if idx > 0 and att.parent_attachment_name is not None:
                node.lines.append(
                    f'uniform token {p}parentAttachment = "{att.parent_attachment_name}"'
                )
            if att.role == "root":
                node.lines.append(
                    f"float {p}offset = {_fmt_float(tendon.offset * inv_scale)}"
                )
                node.lines.append(f"float {p}stiffness = {_fmt_float(tendon.stiffness)}")
                node.lines.append(f"float {p}damping = {_fmt_float(tendon.damping)}")
                if math.isfinite(tendon.limit_stiffness):
                    node.lines.append(
                        f"float {p}limitStiffness = {_fmt_float(tendon.limit_stiffness)}"
                    )
                if tendon.limit_damping > 0.0:
                    node.lines.append(
                        f"float {p}limitDamping = {_fmt_float(tendon.limit_damping)}"
                    )
            if att.role == "leaf":
                node.lines.append(
                    f"float {p}restLength = {_fmt_float(tendon.rest_length * inv_scale)}"
                )
                if not _is_neg_inf(tendon.lower_limit):
                    node.lines.append(
                        f"float {p}lowerLimit = {_fmt_float(tendon.lower_limit * inv_scale)}"
                    )
                if not _is_pos_inf(tendon.upper_limit):
                    node.lines.append(
                        f"float {p}upperLimit = {_fmt_float(tendon.upper_limit * inv_scale)}"
                    )


def _spatial_tendon_schema_for_role(
    role: UsdPhysicsTendonAttachmentRole, name: str, /
) -> str:
    match role:
        case "root":
            return f"PhysxTendonAttachmentRootAPI:{name}"
        case "intermediate":
            return f"PhysxTendonAttachmentAPI:{name}"
        case "leaf":
            return f"PhysxTendonAttachmentLeafAPI:{name}"
        case _ as unreachable:
            assert_never(unreachable)


def _emit_deformables_and_filters(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    for deform in doc.deformables:
        prim_type = "TetMesh" if deform.kind == "volume-tet" else "Mesh"
        node = _ensure_emit_node(roots, deform.path, prim_type)
        node.type_name = prim_type
        _add_schema(node, "OmniPhysicsDeformableBodyAPI")
        _add_schema(
            node,
            "OmniPhysicsVolumeDeformableSimAPI"
            if deform.kind == "volume-tet"
            else "OmniPhysicsSurfaceDeformableSimAPI",
        )
        scaled_pts = [tuple(c * inv_scale for c in p) for p in deform.points]
        node.lines.append(f"point3f[] points = {_fmt_vec_list(scaled_pts)}")
        if deform.kind == "volume-tet":
            node.lines.append(
                f"int4[] tetVertexIndices = {_fmt_tet_list(deform.tetrahedra)}"
            )
        else:
            fvc = [3] * len(deform.triangles)
            fvi = [v for tri in deform.triangles for v in tri]
            node.lines.append(f"int[] faceVertexCounts = {_fmt_int_list(fvc)}")
            node.lines.append(f"int[] faceVertexIndices = {_fmt_int_list(fvi)}")
        if deform.fixed_vertex_indices:
            node.lines.append(
                "int[] omniphysics:fixedVertexIndices = "
                f"{_fmt_int_list(deform.fixed_vertex_indices)}"
            )
        if deform.material_path is not None:
            node.lines.append(f"rel material:binding:physics = <{deform.material_path}>")
        if deform.self_collision:
            node.lines.append("bool omniphysics:selfCollision = 1")
        if deform.contact_thickness > 0.0:
            node.lines.append(
                f"float omniphysics:contactThickness = {_fmt_float(deform.contact_thickness * inv_scale)}"
            )
        if deform.skinned_points:
            skin_node = _ensure_emit_node(roots, f"{deform.path}/SkinnedMesh", "Mesh")
            skin_node.type_name = "Mesh"
            s_pts = [tuple(c * inv_scale for c in p) for p in deform.skinned_points]
            skin_node.lines.append(f"point3f[] points = {_fmt_vec_list(s_pts)}")
            if deform.skinned_triangles:
                sfvc = [3] * len(deform.skinned_triangles)
                sfvi = [v for tri in deform.skinned_triangles for v in tri]
                skin_node.lines.append(f"int[] faceVertexCounts = {_fmt_int_list(sfvc)}")
                skin_node.lines.append(f"int[] faceVertexIndices = {_fmt_int_list(sfvi)}")
    _emit_attachments_into_tree(roots, doc, inv_scale)
    _emit_element_filters_into_tree(roots, doc)


def _emit_attachments_into_tree(
    roots: dict[str, _EmitNode],
    doc: UsdPhysicsSceneDocument,
    inv_scale: float,
    /,
) -> None:
    for att in doc.attachments:
        ptype = _KIND_TO_ATTACHMENT_TYPE[att.kind]
        node = _ensure_emit_node(roots, att.path, ptype)
        node.type_name = ptype
        node.lines.append(f"rel omniphysics:src0 = <{att.src0_path}>")
        if att.src1_path is not None:
            node.lines.append(f"rel omniphysics:src1 = <{att.src1_path}>")
        if att.indices0:
            node.lines.append(
                f"int[] omniphysics:indices0 = {_fmt_int_list(att.indices0)}"
            )
        if att.coords0:
            node.lines.append(
                f"float4[] omniphysics:coords0 = {_fmt_vec_list(att.coords0)}"
            )
        if att.indices1:
            node.lines.append(
                f"int[] omniphysics:indices1 = {_fmt_int_list(att.indices1)}"
            )
        if att.coords1:
            is_xform = att.kind in ("vtx-xform", "tet-xform", "tri-xform")
            scaled_c1 = [
                tuple(x * (inv_scale if is_xform else 1.0) for x in row)
                for row in att.coords1
            ]
            tname = "point3f[]" if is_xform else "float4[]"
            node.lines.append(f"{tname} omniphysics:coords1 = {_fmt_vec_list(scaled_c1)}")
        if att.compliance > 0.0:
            node.lines.append(
                f"float omniphysics:compliance = {_fmt_float(att.compliance)}"
            )


def _emit_element_filters_into_tree(
    roots: dict[str, _EmitNode], doc: UsdPhysicsSceneDocument, /
) -> None:
    for filt in doc.element_filters:
        node = _ensure_emit_node(roots, filt.path, "OmniPhysicsElementCollisionFilter")
        node.type_name = "OmniPhysicsElementCollisionFilter"
        _add_schema(node, "OmniPhysicsElementCollisionFilterAPI")
        if filt.body0_path:
            node.lines.append(f"rel omniphysics:src0 = <{filt.body0_path}>")
        if filt.body1_path:
            node.lines.append(f"rel omniphysics:src1 = <{filt.body1_path}>")
        node.lines.append(f'token omniphysics:targetKind0 = "{filt.kind0}"')
        node.lines.append(f'token omniphysics:targetKind1 = "{filt.kind1}"')
        if filt.indices0:
            node.lines.append(
                f"int[] omniphysics:groupElemIndices0 = {_fmt_int_list(filt.indices0)}"
            )
        if filt.indices1:
            node.lines.append(
                f"int[] omniphysics:groupElemIndices1 = {_fmt_int_list(filt.indices1)}"
            )


def _render_emit_node(node: _EmitNode, indent: int, out: list[str], /) -> None:
    pad = "    " * indent
    header = (
        f'{pad}def {node.type_name} "{node.name}"'
        if node.type_name
        else f'{pad}def "{node.name}"'
    )
    if node.api_schemas:
        schemas = sorted(node.api_schemas)
        out.append(f"{header} (")
        out.append(f"{pad}    prepend apiSchemas = {_fmt_str_list(schemas)}")
        out.append(f"{pad})")
    else:
        out.append(header)
    out.append(f"{pad}{{")
    for line in node.lines:
        out.append(f"{pad}    {line}")
    for child_name in sorted(node.children):
        _render_emit_node(node.children[child_name], indent + 1, out)
    out.append(f"{pad}}}")


def _serialize_document_to_usda(
    doc: UsdPhysicsSceneDocument, policy: UsdPhysicsPolicy, /
) -> str:
    meters_per_unit = (
        doc.meters_per_unit if policy.meters_per_unit is None else policy.meters_per_unit
    )
    up_axis = doc.up_axis if policy.up_axis is None else policy.up_axis
    inv_scale = 1.0 / meters_per_unit
    roots: dict[str, _EmitNode] = {}
    _ensure_emit_node(roots, f"/{doc.default_prim}", "Xform")
    scene_node = _ensure_emit_node(roots, doc.scene.path, "PhysicsScene")
    scene_node.type_name = "PhysicsScene"
    scene_node.lines.append(
        f"vector3f physics:gravityDirection = {_fmt_tuple(doc.scene.gravity_direction)}"
    )
    scene_node.lines.append(
        f"float physics:gravityMagnitude = {_fmt_float(doc.scene.gravity_magnitude * inv_scale)}"
    )
    _emit_materials_into_tree(roots, doc, inv_scale)
    _emit_bodies_into_tree(roots, doc, inv_scale)
    _emit_colliders_into_tree(roots, doc, inv_scale)
    _emit_joints_mimics_tendons(roots, doc, inv_scale)
    _emit_deformables_and_filters(roots, doc, inv_scale)
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{doc.default_prim}"',
        f"    metersPerUnit = {_fmt_float(meters_per_unit)}",
        f'    upAxis = "{up_axis}"',
        ")",
        "",
    ]
    for top_name in sorted(roots):
        _render_emit_node(roots[top_name], 0, lines)
    return "\n".join(lines) + "\n"


def _negotiate_and_build_report(
    *,
    source_format: str,
    target_format: str,
    source_id: str,
    target_id: str,
    stage: str,
    coordinate_mapping: Sequence[str],
    preserved_fields: Sequence[str],
    assumptions: Sequence[str],
    requirements: Sequence[AdapterRequirement],
    capabilities: Sequence[AdapterCapability],
    losses: Sequence[AdapterLoss],
    policy: UsdPhysicsPolicy,
    evidence: UsdPhysicsSourceEvidence | None = None,
) -> AdapterReport:
    negotiation = negotiate_adapter(
        requirements, capabilities, losses=losses, waivers=policy.waivers
    )
    report = AdapterReport(
        negotiation.status,
        source_format,
        target_format,
        source_id=source_id,
        target_id=target_id,
        stage=stage,
        source_profile=AdapterFormatProfile(source_format),
        target_profile=AdapterFormatProfile(target_format),
        coordinate_mapping=coordinate_mapping,
        preserved_fields=preserved_fields,
        assumptions=assumptions,
        losses=losses,
        requirements=requirements,
        capabilities=capabilities,
        waivers=policy.waivers,
    )
    if not negotiation.valid:
        if negotiation.unused_waivers:
            msg = "USD Physics policy contains stale/unused AdapterWaiver entries."
        else:
            msg = (
                "USD Physics conversion encountered unwaived interpretation-changing "
                f"semantic loss ({len(negotiation.unwaived_losses)} loss(es))."
            )
        raise UsdPhysicsAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            msg,
            report=report,
            evidence=evidence,
        )
    if policy.require_lossless:
        try:
            require_lossless(report)
        except AdapterError as error:
            raise UsdPhysicsAdapterError(
                error.status, str(error), report=report, evidence=evidence
            ) from error
    return report


def _read_usd_stage_internal(
    source: str | os.PathLike[str] | bytes,
    policy: UsdPhysicsPolicy,
    format_kind: UsdPhysicsFormatKind | None,
    /,
) -> tuple[
    UsdPhysicsSceneDocument,
    dict[str, _WorldPrimInfo],
    BoundedResource,
    UsdPhysicsFormatKind,
    _UsdStageAst,
    _LossAccumulator,
]:
    if not isinstance(policy, UsdPhysicsPolicy):
        raise TypeError("policy must be a UsdPhysicsPolicy.")
    resource, trusted_root, source_dir = _admit_usd_source(source, policy)
    fmt = _detect_format_kind(resource.data, resource.manifest.source_path, format_kind)
    losses = _LossAccumulator(policy.max_losses)
    stage = _parse_stage_bytes(
        resource.data,
        fmt,
        policy.resource_limits,
        losses,
        policy,
        trusted_root,
        source_dir,
    )
    root_key: _LayerFileKey = (
        resource.manifest.file_device,
        resource.manifest.file_inode,
        resource.manifest.content_sha256,
    )
    admitted_by_path: dict[Path, _LayerFileKey] = {}
    if resource.manifest.source_path is not None:
        admitted_by_path[Path(resource.manifest.source_path)] = root_key
    state = _LayerResolutionState(
        policy=policy,
        trusted_root=trusted_root,
        losses=losses,
        budget=[policy.max_bytes - len(resource.data)],
        in_stack={root_key},
        memo={},
        admitted_by_path=admitted_by_path,
    )
    _resolve_external_layers(stage, source_dir, policy.max_depth, state)
    doc, info_by_path = _stage_to_document(stage, policy, losses)
    try:
        accounted = account_bounded_resource(
            resource,
            depth=stage.max_depth,
            nodes=stage.prim_count,
            attributes=stage.attribute_count,
            losses=len(losses.items),
        )
    except ResourceReadError as error:
        _resource_failure(error)
    return doc, info_by_path, accounted, fmt, stage, losses


def read_usd_physics(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    policy: UsdPhysicsPolicy = UsdPhysicsPolicy(),
    format_kind: UsdPhysicsFormatKind | None = None,
) -> UsdPhysicsReadResult:
    """Read one bounded OpenUSD Physics source into a canonical ``UsdPhysicsSceneDocument``."""
    doc, _, accounted, fmt, stage, losses = _read_usd_stage_internal(
        source, policy, format_kind
    )
    source_id = canonical_fingerprint(
        {
            "kind": "usd-physics-source",
            "format": fmt,
            "content_sha256": accounted.manifest.content_sha256,
            "size_bytes": accounted.manifest.size_bytes,
        }
    )
    evidence = UsdPhysicsSourceEvidence(
        source_id=source_id,
        target_id=doc.document_id,
        loss_paths=tuple(loss.path for loss in losses.items),
        format_kind=fmt,
        resource_manifest=accounted.manifest,
        document=doc,
        prim_count=stage.prim_count,
    )
    report = _negotiate_and_build_report(
        source_format=f"openusd-physics-{fmt}",
        target_format="phydrax-usd-physics-document",
        source_id=source_id,
        target_id=doc.document_id,
        stage="parse",
        coordinate_mapping=(
            f"USD metersPerUnit={doc.meters_per_unit} scaled to SI meters",
            f"USD upAxis={doc.up_axis} preserved in world frame",
            "USD Physics angular limits/drives converted from degrees to SI radians",
        ),
        preserved_fields=(
            "PhysicsScene gravity",
            "PhysicsRigidBodyAPI and PhysicsMassAPI",
            "PhysicsCollisionAPI shapes, materials, and PhysxSDFMeshCollisionAPI",
            "UsdPhysics joints, limits, drives, and PhysxDrivePerformanceEnvelopeAPI",
            "PhysxMimicJointAPI and PhysxTendon fixed/spatial tendons",
            "OmniPhysicsDeformable volume/surface bodies, attachments, and element filters",
        ),
        assumptions=(
            "Host-only bounded parsing without network access",
            "External subLayers/references/payload confined strictly beneath trusted_root",
        ),
        requirements=(AdapterRequirement(_CAP_USD_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_USD_SCENE,),
        losses=losses.items,
        policy=policy,
        evidence=evidence,
    )
    return UsdPhysicsReadResult(doc, report, evidence, accounted.manifest)


@checked
def write_usd_physics(
    document: UsdPhysicsSceneDocument,
    destination: str | os.PathLike[str] | None = None,
    /,
    *,
    policy: UsdPhysicsPolicy = UsdPhysicsPolicy(),
    format_kind: UsdPhysicsFormatKind = "usda",
    mode: PublicationMode = "exclusive",
) -> UsdPhysicsWriteResult:
    """Serialize a canonical ``UsdPhysicsSceneDocument`` and optionally publish atomically."""
    fmt = parse(format_kind, UsdPhysicsFormatKind, "format_kind")
    pub_mode = parse(mode, PublicationMode, "mode")
    usda_text = _serialize_document_to_usda(document, policy)
    match fmt:
        case "usda":
            data = usda_text.encode("utf-8")
            text_out: str | None = usda_text
        case "usdc" | "usd":
            data = _export_pxr_binary_bytes(usda_text, fmt)
            text_out = None
        case _ as unreachable:
            assert_never(unreachable)
    if len(data) > policy.max_bytes:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Serialized USD payload ({len(data)} bytes) exceeds max_bytes={policy.max_bytes}.",
        )
    receipt: PublicationReceipt | None = None
    if destination is not None:
        receipt = publish_bytes(
            destination,
            data,
            maximum_bytes=policy.max_bytes,
            mode=pub_mode,
        )
    target_id = canonical_fingerprint(
        {
            "kind": "usd-physics-output",
            "format": fmt,
            "content_sha256": hashlib.sha256(data).hexdigest(),
        }
    )
    report = _negotiate_and_build_report(
        source_format="phydrax-usd-physics-document",
        target_format=f"openusd-physics-{fmt}",
        source_id=document.document_id,
        target_id=target_id,
        stage="export",
        coordinate_mapping=(
            f"SI meters scaled to USD metersPerUnit={document.meters_per_unit}",
            f"World upAxis={document.up_axis}",
            "SI radians converted to USD Physics degrees for angular joint limits/drives",
        ),
        preserved_fields=(
            "Canonical sorted prim hierarchy",
            "Deterministic IEEE-754 float formatting",
            "Full UsdPhysics, OmniPhysicsDeformable, and PhysxSchema semantics",
        ),
        assumptions=("Host-only deterministic serialization",),
        requirements=(AdapterRequirement(_CAP_USD_SCENE.semantic_id, required=True),),
        capabilities=(_CAP_USD_SCENE,),
        losses=(),
        policy=policy,
    )
    return UsdPhysicsWriteResult(fmt, data, text_out, receipt, report)


# ---------------------------------------------------------------------------
# Section 9: Lowering UsdPhysics -> NativeRobotModel.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _OrientedJoint:
    joint: UsdPhysicsJointSpec
    parent_path: str
    child_path: str
    flipped: bool


@dataclass(frozen=True, slots=True)
class _LoweredCollider:
    name: str
    kind: ArticulatedPrimitiveKind
    body_id: int
    local_first: np.ndarray
    local_second: np.ndarray
    radius: float
    local_orientation: np.ndarray
    material_id: int
    convex_core: ConvexCoreParameters | None
    subgrid_sdf: PreparedQuantizedSubgridSDF | None


def _collect_robot_bodies(
    doc: UsdPhysicsSceneDocument,
    info_by_path: Mapping[str, _WorldPrimInfo],
    /,
) -> list[UsdPhysicsBodySpec]:
    by_path: dict[str, UsdPhysicsBodySpec] = {body.path: body for body in doc.bodies}
    used_names: set[str] = {body.name for body in doc.bodies}
    needs_world = False
    for joint in doc.joints:
        if not joint.joint_enabled:
            continue
        if joint.body0_path is None:
            needs_world = True
        elif joint.body0_path not in by_path:
            by_path[joint.body0_path] = _synthesize_static_anchor(
                joint.body0_path, info_by_path, used_names
            )
        if joint.body1_path not in by_path:
            by_path[joint.body1_path] = _synthesize_static_anchor(
                joint.body1_path, info_by_path, used_names
            )
    if needs_world:
        world_name = "world" if "world" not in used_names else "__usd_world__"
        by_path["/__world__"] = UsdPhysicsBodySpec(
            "/__world__",
            world_name,
            rigid_body_enabled=False,
            kinematic=True,
            is_articulation_root=True,
            mass=1.0,
            diagonal_inertia=(1.0, 1.0, 1.0),
        )
    if not by_path:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "USD Physics scene contains no rigid bodies or joint anchors to lower.",
        )
    return sorted(by_path.values(), key=lambda b: b.name)


def _synthesize_static_anchor(
    path: str,
    info_by_path: Mapping[str, _WorldPrimInfo],
    used_names: set[str],
    /,
) -> UsdPhysicsBodySpec:
    info = info_by_path.get(path)
    pos = _ZERO_VEC3
    ori = _IDENTITY_QUAT
    if info is not None:
        pos = (
            float(info.world_pos[0]),
            float(info.world_pos[1]),
            float(info.world_pos[2]),
        )
        q = _rot_to_quat(info.world_rot)
        ori = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    base = PurePosixPath(path).name or path.lstrip("/").replace("/", "__")
    name = base if base not in used_names else path.lstrip("/").replace("/", "__")
    used_names.add(name)
    return UsdPhysicsBodySpec(
        path,
        name,
        position=pos,
        orientation=ori,
        rigid_body_enabled=False,
        kinematic=True,
        is_articulation_root=True,
        mass=1.0,
        diagonal_inertia=(1.0, 1.0, 1.0),
    )


_DEFAULT_USD_DENSITY_KG_M3: float = 1000.0


def _collider_volume_and_unit_inertia(
    col: UsdPhysicsColliderSpec, /
) -> tuple[float, np.ndarray]:
    """Return ``(volume_m3, 3x3 unit-mass inertia in body frame)`` for one collider."""
    scl = np.abs(np.asarray(col.scale, dtype=np.float64))
    r_col = _quat_to_rot(col.local_orientation)
    match col.kind:
        case "sphere":
            r0 = col.radius or 0.5
            rx, ry, rz = (r0 * float(scl[0]), r0 * float(scl[1]), r0 * float(scl[2]))
            vol = (4.0 / 3.0) * math.pi * rx * ry * rz
            diag = np.asarray(
                (
                    0.2 * (ry * ry + rz * rz),
                    0.2 * (rx * rx + rz * rz),
                    0.2 * (rx * rx + ry * ry),
                ),
                dtype=np.float64,
            )
            local_i = np.diag(diag)
        case "cube":
            sz = col.size or 2.0
            params = (sz * float(scl[0]), sz * float(scl[1]), sz * float(scl[2]))
            vol = _analytic_shape_volume("cube", params)
            local_i = np.diag(_analytic_shape_diagonal_inertia("cube", params, 1.0))
        case "capsule" | "cylinder" | "cone":
            default_r = 0.5 if col.kind == "capsule" else 1.0
            default_h = 1.0 if col.kind == "capsule" else 2.0
            axial_s, radial_s = _axial_and_radial_scale(scl, col.axis)
            r = (col.radius or default_r) * radial_s
            h = (col.height or default_h) * axial_s
            vol = _analytic_shape_volume(col.kind, (r, h))
            diag = _analytic_shape_diagonal_inertia(col.kind, (r, h), 1.0)
            rot_axis = _quat_to_rot(_quat_from_z_to_axis(col.axis))
            local_i = rot_axis @ np.diag(diag) @ rot_axis.T
        case "mesh":
            if col.points:
                pts = np.asarray(col.points, dtype=np.float64) * scl[None, :]
                span = np.maximum(np.max(pts, axis=0) - np.min(pts, axis=0), 1.0e-3)
                params = (float(span[0]), float(span[1]), float(span[2]))
            else:
                params = (1.0, 1.0, 1.0)
            vol = _analytic_shape_volume("mesh", params)
            local_i = np.diag(_analytic_shape_diagonal_inertia("mesh", params, 1.0))
        case _ as unreachable:
            assert_never(unreachable)
    body_i = r_col @ local_i @ r_col.T
    return vol, 0.5 * (body_i + body_i.T)


def _compound_colliders_mass_and_inertia(
    body: UsdPhysicsBodySpec,
    child_colliders: Sequence[UsdPhysicsColliderSpec],
    mat_by_path: Mapping[str, UsdPhysicsMaterialSpec],
    /,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine child collider masses/inertias via the 3D parallel-axis theorem."""
    parts: list[tuple[np.ndarray, float, np.ndarray]] = []
    raw_total_mass = 0.0
    for col in child_colliders:
        vol, unit_i = _collider_volume_and_unit_inertia(col)
        if body.density is not None:
            rho = body.density
        elif (
            col.material_path is not None
            and col.material_path in mat_by_path
            and mat_by_path[col.material_path].density is not None
        ):
            mat_dens = mat_by_path[col.material_path].density
            rho = _DEFAULT_USD_DENSITY_KG_M3 if mat_dens is None else mat_dens
        else:
            rho = _DEFAULT_USD_DENSITY_KG_M3
        m_part = rho * vol
        raw_total_mass += m_part
        parts.append((np.asarray(col.local_position, dtype=np.float64), m_part, unit_i))
    if body.mass is not None:
        mass_scale = body.mass / raw_total_mass if raw_total_mass > 0.0 else 1.0
        total_mass = body.mass
    else:
        mass_scale = 1.0
        total_mass = raw_total_mass if raw_total_mass > 0.0 else 1.0
    if body.center_of_mass != _ZERO_VEC3:
        com = np.asarray(body.center_of_mass, dtype=np.float64)
    else:
        weighted = np.zeros((3,), dtype=np.float64)
        for pos_i, raw_m_i, _ in parts:
            weighted += (raw_m_i * mass_scale) * pos_i
        com = weighted / total_mass
    eye3 = np.eye(3, dtype=np.float64)
    inertia = np.zeros((3, 3), dtype=np.float64)
    for pos_i, raw_m_i, unit_i in parts:
        m_i = raw_m_i * mass_scale
        d = pos_i - com
        d_sq = float(np.dot(d, d))
        inertia += m_i * unit_i + m_i * (d_sq * eye3 - np.outer(d, d))
    return total_mass, 0.5 * (inertia + inertia.T), com


def _resolve_body_mass_and_inertia(
    body: UsdPhysicsBodySpec,
    child_colliders: Sequence[UsdPhysicsColliderSpec] = (),
    mat_by_path: Mapping[str, UsdPhysicsMaterialSpec] | None = None,
    /,
) -> tuple[float, np.ndarray, np.ndarray]:
    mats = {} if mat_by_path is None else mat_by_path
    if body.diagonal_inertia is not None:
        rot_p = _quat_to_rot(body.principal_axes)
        inertia = (
            rot_p @ np.diag(np.asarray(body.diagonal_inertia, dtype=np.float64)) @ rot_p.T
        )
        inertia = 0.5 * (inertia + inertia.T)
        com = np.asarray(body.center_of_mass, dtype=np.float64)
        if body.mass is not None:
            return body.mass, inertia, com
        if child_colliders:
            mass, _, _ = _compound_colliders_mass_and_inertia(body, child_colliders, mats)
            return mass, inertia, com
        eff_density = (
            body.density
            if body.density is not None
            else (
                _DEFAULT_USD_DENSITY_KG_M3
                if body.implicit_shape_kind is not None
                else None
            )
        )
        mass = _analytic_shape_volume_and_inertia(
            body.implicit_shape_kind,
            body.implicit_shape_params,
            body.implicit_shape_axis,
            None,
            eff_density,
        )[0]
        return mass, inertia, com
    if child_colliders:
        return _compound_colliders_mass_and_inertia(body, child_colliders, mats)
    eff_density = (
        body.density
        if body.density is not None
        else (
            _DEFAULT_USD_DENSITY_KG_M3 if body.implicit_shape_kind is not None else None
        )
    )
    mass, inertia = _analytic_shape_volume_and_inertia(
        body.implicit_shape_kind,
        body.implicit_shape_params,
        body.implicit_shape_axis,
        body.mass,
        eff_density,
    )
    return mass, inertia, np.asarray(body.center_of_mass, dtype=np.float64)


def _build_body_arrays_and_frames(
    bodies: Sequence[UsdPhysicsBodySpec],
    body_names: RobotNameIDMap,
    doc: UsdPhysicsSceneDocument,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    RobotFramePlan,
    dict[str, np.ndarray],
]:
    count = len(bodies)
    masses = np.empty((count,), dtype=np.float64)
    inertias = np.empty((count, 3, 3), dtype=np.float64)
    positions = np.empty((count, 3), dtype=np.float64)
    orientations = np.empty((count, 4), dtype=np.float64)
    frame_trans = np.empty((count, 3), dtype=np.float64)
    frame_quats = np.tile(np.asarray(_IDENTITY_QUAT, dtype=np.float64), (count, 1))
    colliders_by_body: dict[str, list[UsdPhysicsColliderSpec]] = {}
    for col in doc.colliders:
        if col.body_path:
            colliders_by_body.setdefault(col.body_path, []).append(col)
    mat_by_path = {mat.path: mat for mat in doc.materials}
    effective_com_by_path: dict[str, np.ndarray] = {}
    for idx, body in enumerate(bodies):
        attached = colliders_by_body.get(body.path, [])
        enabled_attached = [c for c in attached if c.collision_enabled]
        mass, inertia, com = _resolve_body_mass_and_inertia(
            body, enabled_attached or attached, mat_by_path
        )
        masses[idx] = mass
        inertias[idx] = inertia
        effective_com_by_path[body.path] = com
        r_wb = _quat_to_rot(body.orientation)
        positions[idx] = np.asarray(body.position, dtype=np.float64) + r_wb @ com
        orientations[idx] = np.asarray(body.orientation, dtype=np.float64)
        frame_trans[idx] = -com
    frames = RobotFramePlan(
        body_names,
        np.asarray(body_names.ids, dtype=np.int64),
        frame_trans,
        frame_quats,
    )
    return masses, inertias, positions, orientations, frames, effective_com_by_path


def _build_spanning_forest(
    bodies: Sequence[UsdPhysicsBodySpec],
    joints: Sequence[UsdPhysicsJointSpec],
    /,
) -> tuple[
    list[UsdPhysicsBodySpec],
    list[ArticulationRootMotion],
    list[_OrientedJoint],
    list[_OrientedJoint],
]:
    by_path = {b.path: b for b in bodies}
    enabled = [j for j in joints if j.joint_enabled]
    forced_loops: list[_OrientedJoint] = []
    candidates: list[UsdPhysicsJointSpec] = []
    for joint in enabled:
        b0 = "/__world__" if joint.body0_path is None else joint.body0_path
        if joint.kind == "distance" or joint.exclude_from_articulation:
            forced_loops.append(_OrientedJoint(joint, b0, joint.body1_path, False))
        else:
            candidates.append(joint)
    in_degree: dict[str, int] = {b.path: 0 for b in bodies}
    adj: dict[str, list[tuple[UsdPhysicsJointSpec, str, bool]]] = {
        b.path: [] for b in bodies
    }
    for joint in candidates:
        b0 = "/__world__" if joint.body0_path is None else joint.body0_path
        b1 = joint.body1_path
        in_degree[b1] = in_degree.get(b1, 0) + 1
        adj[b0].append((joint, b1, False))
        adj[b1].append((joint, b0, True))
    priority = sorted(
        bodies,
        key=lambda b: (
            0 if (b.kinematic or not b.rigid_body_enabled) else 1,
            0 if b.is_articulation_root else 1,
            0 if in_degree.get(b.path, 0) == 0 else 1,
            b.name,
        ),
    )
    reached: set[str] = set()
    used_joints: set[str] = set()
    roots: list[UsdPhysicsBodySpec] = []
    root_motions: list[ArticulationRootMotion] = []
    tree_edges: list[_OrientedJoint] = []
    for seed in priority:
        if seed.path in reached:
            continue
        roots.append(seed)
        root_motions.append(
            "fixed" if (seed.kinematic or not seed.rigid_body_enabled) else "free"
        )
        reached.add(seed.path)
        queue: deque[str] = deque([seed.path])
        while queue:
            curr = queue.popleft()
            for joint, nbr, flipped in sorted(adj[curr], key=lambda item: item[0].name):
                if joint.path in used_joints or nbr in reached:
                    continue
                used_joints.add(joint.path)
                reached.add(nbr)
                tree_edges.append(_OrientedJoint(joint, curr, nbr, flipped))
                queue.append(nbr)
    loop_edges = list(forced_loops)
    for joint in sorted(candidates, key=lambda j: j.name):
        if joint.path not in used_joints:
            b0 = "/__world__" if joint.body0_path is None else joint.body0_path
            if b0 in by_path and joint.body1_path in by_path:
                loop_edges.append(_OrientedJoint(joint, b0, joint.body1_path, False))
    return roots, root_motions, tree_edges, loop_edges


def _d6_dofs_and_frame(
    joint: UsdPhysicsJointSpec, r_j0: np.ndarray, /
) -> tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray]:
    lim_by_axis = {lim.axis: lim for lim in joint.limits}
    t_mask = (
        not (lim_by_axis["transX"].is_locked if "transX" in lim_by_axis else False),
        not (lim_by_axis["transY"].is_locked if "transY" in lim_by_axis else False),
        not (lim_by_axis["transZ"].is_locked if "transZ" in lim_by_axis else False),
    )
    r_free = (
        not (lim_by_axis["rotX"].is_locked if "rotX" in lim_by_axis else False),
        not (lim_by_axis["rotY"].is_locked if "rotY" in lim_by_axis else False),
        not (lim_by_axis["rotZ"].is_locked if "rotZ" in lim_by_axis else False),
    )
    rot_count = int(r_free[0]) + int(r_free[1]) + int(r_free[2])
    frame = r_j0
    rot_mode: D6RotationMode
    if rot_count == 0:
        rot_mode = "none"
    elif rot_count == 1:
        rot_mode = "axial-1"
        if r_free[0] and not any(t_mask):
            frame = r_j0 @ _quat_to_rot(_quat_from_z_to_axis("X"))
        elif r_free[1] and not any(t_mask):
            frame = r_j0 @ _quat_to_rot(_quat_from_z_to_axis("Y"))
    elif rot_count == 2:
        rot_mode = "euler-2"
    else:
        rot_mode = "spherical"
    return t_mask, rot_mode, frame


def _joint_world_anchor_and_frame(
    edge: _OrientedJoint, by_path: Mapping[str, UsdPhysicsBodySpec], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    joint = edge.joint
    b0_path = "/__world__" if joint.body0_path is None else joint.body0_path
    b0 = by_path[b0_path]
    b1 = by_path[joint.body1_path]
    r0 = _quat_to_rot(b0.orientation)
    r1 = _quat_to_rot(b1.orientation)
    p0 = np.asarray(b0.position, dtype=np.float64) + r0 @ np.asarray(
        joint.local_pos0, dtype=np.float64
    )
    p1 = np.asarray(b1.position, dtype=np.float64) + r1 @ np.asarray(
        joint.local_pos1, dtype=np.float64
    )
    r_j0 = r0 @ _quat_to_rot(joint.local_rot0)
    axis_world = r_j0 @ _axis_unit_vector(joint.axis)
    if edge.flipped:
        axis_world = -axis_world
    axis_world = axis_world / float(np.linalg.norm(axis_world))
    return p0, p1, r_j0, axis_world


def _build_usd_joint_graph(
    edges: Sequence[_OrientedJoint],
    joint_names: RobotNameIDMap,
    body_names: RobotNameIDMap,
    by_path: Mapping[str, UsdPhysicsBodySpec],
    /,
    *,
    allow_redundant: bool,
) -> RigidJointGraphPlan:
    fixed: list[tuple[int, int, int]] = []
    ball: list[tuple[int, int, int, np.ndarray]] = []
    hinge: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    prismatic: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    distance: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    d6_rows: list[
        tuple[
            int, int, int, np.ndarray, np.ndarray, tuple[bool, bool, bool], D6RotationMode
        ]
    ] = []
    for edge in sorted(edges, key=lambda e: e.joint.name):
        jid = int(joint_names.id_for_name(edge.joint.name))
        pid = int(body_names.id_for_name(by_path[edge.parent_path].name))
        cid = int(body_names.id_for_name(by_path[edge.child_path].name))
        p0, p1, r_j0, axis_w = _joint_world_anchor_and_frame(edge, by_path)
        match edge.joint.kind:
            case "fixed":
                fixed.append((jid, pid, cid))
            case "spherical":
                ball.append((jid, pid, cid, p0))
            case "revolute":
                hinge.append((jid, pid, cid, p0, axis_w))
            case "prismatic":
                prismatic.append((jid, pid, cid, p0, axis_w))
            case "distance":
                distance.append((jid, pid, cid, p0, p1))
            case "d6":
                t_mask, r_mode, frame = _d6_dofs_and_frame(edge.joint, r_j0)
                d6_rows.append((jid, pid, cid, p0, frame, t_mask, r_mode))
            case _ as unreachable:
                assert_never(unreachable)
    return _assemble_joint_graph_plan(
        fixed, ball, hinge, prismatic, distance, d6_rows, allow_redundant
    )


def _build_d6_joint_set_plan(
    d6_rows: Sequence[
        tuple[
            int, int, int, np.ndarray, np.ndarray, tuple[bool, bool, bool], D6RotationMode
        ]
    ],
    /,
) -> D6JointSetPlan | None:
    if not d6_rows:
        return None
    mask0, mode0 = d6_rows[0][5], d6_rows[0][6]
    if any(row[5] != mask0 or row[6] != mode0 for row in d6_rows[1:]):
        _fail(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "All PhysicsD6Joint primitives in one NativeRobotModel must share DOF masks.",
        )
    return D6JointSetPlan(
        np.asarray([r[0] for r in d6_rows], dtype=np.int64),
        np.asarray([r[1] for r in d6_rows], dtype=np.int64),
        np.asarray([r[2] for r in d6_rows], dtype=np.int64),
        np.stack([r[3] for r in d6_rows], axis=0),
        reference_frames=np.stack([r[4] for r in d6_rows], axis=0),
        translation_mask=mask0,
        rotation_mode=mode0,
    )


def _build_fixed_joint_set_plan(
    rows: Sequence[tuple[int, int, int]], /
) -> FixedJointSetPlan | None:
    if not rows:
        return None
    return FixedJointSetPlan(
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
    )


def _build_ball_joint_set_plan(
    rows: Sequence[tuple[int, int, int, np.ndarray]], /
) -> BallJointSetPlan | None:
    if not rows:
        return None
    return BallJointSetPlan(
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.stack([r[3] for r in rows], axis=0),
    )


def _build_hinge_joint_set_plan(
    rows: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]], /
) -> HingeJointSetPlan | None:
    if not rows:
        return None
    return HingeJointSetPlan(
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.stack([r[3] for r in rows], axis=0),
        np.stack([r[4] for r in rows], axis=0),
    )


def _build_prismatic_joint_set_plan(
    rows: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]], /
) -> PrismaticJointSetPlan | None:
    if not rows:
        return None
    return PrismaticJointSetPlan(
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.stack([r[3] for r in rows], axis=0),
        np.stack([r[4] for r in rows], axis=0),
    )


def _build_distance_joint_set_plan(
    rows: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]], /
) -> DistanceJointSetPlan | None:
    if not rows:
        return None
    return DistanceJointSetPlan(
        np.asarray([r[0] for r in rows], dtype=np.int64),
        np.asarray([r[1] for r in rows], dtype=np.int64),
        np.asarray([r[2] for r in rows], dtype=np.int64),
        np.stack([r[3] for r in rows], axis=0),
        np.stack([r[4] for r in rows], axis=0),
    )


def _assemble_joint_graph_plan(
    fixed: Sequence[tuple[int, int, int]],
    ball: Sequence[tuple[int, int, int, np.ndarray]],
    hinge: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]],
    prismatic: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]],
    distance: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]],
    d6_rows: Sequence[
        tuple[
            int, int, int, np.ndarray, np.ndarray, tuple[bool, bool, bool], D6RotationMode
        ]
    ],
    allow_redundant: bool,
    /,
) -> RigidJointGraphPlan:
    return RigidJointGraphPlan(
        fixed=_build_fixed_joint_set_plan(fixed),
        ball=_build_ball_joint_set_plan(ball),
        hinge=_build_hinge_joint_set_plan(hinge),
        prismatic=_build_prismatic_joint_set_plan(prismatic),
        distance=_build_distance_joint_set_plan(distance),
        d6=_build_d6_joint_set_plan(d6_rows),
        allow_redundant_constraints=allow_redundant,
    )


def _lower_scalar_joint_laws(
    tree_edges: Sequence[_OrientedJoint],
    joint_names: RobotNameIDMap,
    losses: _LossAccumulator,
    /,
) -> tuple[
    ScalarJointDampingPlan | None,
    ReducedJointStopPlan | None,
    ImplicitJointDrivePlan | None,
    JointFrictionPlan | None,
    JointVelocityLimitPlan | None,
    JointArmaturePlan | None,
]:
    damp_rows: list[tuple[int, float]] = []
    stop_rows: list[tuple[int, float, float]] = []
    drive_rows: list[
        tuple[int, float, float, float, float, UsdPhysicsDriveEnvelopeSpec | None]
    ] = []
    fric_rows: list[tuple[int, float]] = []
    vel_rows: list[tuple[int, float, float]] = []
    arm_rows: list[tuple[int, float]] = []
    for edge in sorted(tree_edges, key=lambda e: e.joint.name):
        j = edge.joint
        jid = int(joint_names.id_for_name(j.name))
        if j.kind != "fixed" and j.armature > 0.0:
            arm_rows.append((jid, j.armature))
        if j.kind not in ("revolute", "prismatic"):
            continue
        if j.damping > 0.0:
            damp_rows.append((jid, j.damping))
        if j.friction > 0.0:
            fric_rows.append((jid, j.friction))
        if j.max_joint_velocity is not None:
            vel_rows.append((jid, -j.max_joint_velocity, j.max_joint_velocity))
        lo = -math.inf if j.lower_limit is None else j.lower_limit
        hi = math.inf if j.upper_limit is None else j.upper_limit
        if (math.isfinite(lo) or math.isfinite(hi)) and lo < hi:
            stop_rows.append((jid, lo, hi))
        _collect_scalar_drive(j, jid, drive_rows, losses)
    return _build_scalar_law_plans(
        damp_rows, stop_rows, drive_rows, fric_rows, vel_rows, arm_rows
    )


def _collect_scalar_drive(
    joint: UsdPhysicsJointSpec,
    jid: int,
    out: list[tuple[int, float, float, float, float, UsdPhysicsDriveEnvelopeSpec | None]],
    losses: _LossAccumulator,
    /,
) -> None:
    expected = "angular" if joint.kind == "revolute" else "linear"
    for drv in joint.drives:
        if drv.axis != expected and len(joint.drives) > 1:
            continue
        if drv.drive_type == "acceleration":
            losses.append(
                _import_loss(
                    f"{joint.path}/drive:{drv.axis}",
                    "USD Physics acceleration-mode drive lowered as force-mode ImplicitJointDrivePlan.",
                    changes_interpretation=True,
                    category="transformed",
                    affected_capability_ids=(_CAP_ID_DRIVE_ACCELERATION,),
                )
            )
        fmax = drv.max_force
        out.append(
            (jid, drv.stiffness, drv.damping, -fmax, fmax, drv.performance_envelope)
        )
        break


type _ScalarDriveRow = tuple[
    int, float, float, float, float, UsdPhysicsDriveEnvelopeSpec | None
]


def _build_scalar_drive_envelope(
    drive_rows: Sequence[_ScalarDriveRow], /
) -> JointDrivePerformanceEnvelope | None:
    if not any(row[5] is not None for row in drive_rows):
        return None
    max_vel = [
        math.inf if row[5] is None else row[5].max_actuator_velocity for row in drive_rows
    ]
    res = [
        0.0 if row[5] is None else row[5].velocity_dependent_resistance
        for row in drive_rows
    ]
    grad = [0.0 if row[5] is None else row[5].speed_effort_gradient for row in drive_rows]
    return JointDrivePerformanceEnvelope(
        max_effort=np.asarray([row[4] for row in drive_rows], dtype=np.float64),
        max_actuator_velocity=np.asarray(max_vel, dtype=np.float64),
        velocity_dependent_resistance=np.asarray(res, dtype=np.float64),
        speed_effort_gradient=np.asarray(grad, dtype=np.float64),
    )


def _build_scalar_drive_plan(
    drive_rows: Sequence[_ScalarDriveRow], /
) -> ImplicitJointDrivePlan | None:
    if not drive_rows:
        return None
    env = _build_scalar_drive_envelope(drive_rows)
    has_bound = any(math.isfinite(row[4]) for row in drive_rows)
    mode: JointDriveMode = (
        "box-constrained" if (has_bound or env is not None) else "implicit-diagonal"
    )
    return ImplicitJointDrivePlan(
        np.asarray([row[0] for row in drive_rows], dtype=np.int64),
        np.asarray([row[1] for row in drive_rows], dtype=np.float64),
        np.asarray([row[2] for row in drive_rows], dtype=np.float64),
        np.asarray([row[3] for row in drive_rows], dtype=np.float64),
        np.asarray([row[4] for row in drive_rows], dtype=np.float64),
        mode=mode,
        performance_envelope=env,
    )


def _unpack_id_scalar_rows(
    rows: Sequence[tuple[int, float]], /
) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([row[0] for row in rows], dtype=np.int64),
        np.asarray([row[1] for row in rows], dtype=np.float64),
    )


def _unpack_id_bound_rows(
    rows: Sequence[tuple[int, float, float]], /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray([row[0] for row in rows], dtype=np.int64),
        np.asarray([row[1] for row in rows], dtype=np.float64),
        np.asarray([row[2] for row in rows], dtype=np.float64),
    )


def _build_scalar_law_plans(
    damp_rows: Sequence[tuple[int, float]],
    stop_rows: Sequence[tuple[int, float, float]],
    drive_rows: Sequence[_ScalarDriveRow],
    fric_rows: Sequence[tuple[int, float]],
    vel_rows: Sequence[tuple[int, float, float]],
    arm_rows: Sequence[tuple[int, float]],
    /,
) -> tuple[
    ScalarJointDampingPlan | None,
    ReducedJointStopPlan | None,
    ImplicitJointDrivePlan | None,
    JointFrictionPlan | None,
    JointVelocityLimitPlan | None,
    JointArmaturePlan | None,
]:
    damping_plan = (
        ScalarJointDampingPlan(*_unpack_id_scalar_rows(damp_rows)) if damp_rows else None
    )
    stop_plan = (
        ReducedJointStopPlan(*_unpack_id_bound_rows(stop_rows)) if stop_rows else None
    )
    drive_plan = _build_scalar_drive_plan(drive_rows)
    fric_plan = (
        JointFrictionPlan(*_unpack_id_scalar_rows(fric_rows)) if fric_rows else None
    )
    vel_plan = (
        JointVelocityLimitPlan(*_unpack_id_bound_rows(vel_rows)) if vel_rows else None
    )
    arm_plan: JointArmaturePlan | None = None
    if arm_rows:
        arm_ids, arm_vals = _unpack_id_scalar_rows(arm_rows)
        arm_plan = JointArmaturePlan(arm_vals, joint_ids=arm_ids)
    return damping_plan, stop_plan, drive_plan, fric_plan, vel_plan, arm_plan


def _lower_multidof_laws(
    tree_edges: Sequence[_OrientedJoint],
    joint_names: RobotNameIDMap,
    /,
) -> tuple[
    D6JointLimitPlan | None,
    MultiDOFJointDrivePlan | None,
    MultiDOFJointDampingPlan | None,
    MultiDOFJointFrictionPlan | None,
    MultiDOFVelocityLimitPlan | None,
]:
    md_edges = [
        e
        for e in sorted(tree_edges, key=lambda x: x.joint.name)
        if e.joint.kind in ("spherical", "d6")
    ]
    if not md_edges:
        return None, None, None, None, None
    limits_plan = _lower_multidof_limits(md_edges, joint_names)
    drives_plan = _lower_multidof_drives(md_edges, joint_names)
    damp_rows = [
        (int(joint_names.id_for_name(e.joint.name)), e.joint.damping)
        for e in md_edges
        if e.joint.damping > 0.0
    ]
    fric_rows = [
        (int(joint_names.id_for_name(e.joint.name)), e.joint.friction)
        for e in md_edges
        if e.joint.friction > 0.0
    ]
    vel_rows = [
        (int(joint_names.id_for_name(e.joint.name)), e.joint.max_joint_velocity)
        for e in md_edges
        if e.joint.max_joint_velocity is not None
    ]
    damp_plan = (
        None
        if not damp_rows
        else MultiDOFJointDampingPlan(
            np.asarray([r[0] for r in damp_rows], dtype=np.int64),
            np.asarray([r[1] for r in damp_rows], dtype=np.float64),
        )
    )
    fric_plan = (
        None
        if not fric_rows
        else MultiDOFJointFrictionPlan(
            np.asarray([r[0] for r in fric_rows], dtype=np.int64),
            np.asarray([r[1] for r in fric_rows], dtype=np.float64),
        )
    )
    vel_plan = (
        None
        if not vel_rows
        else MultiDOFVelocityLimitPlan(
            np.asarray([r[0] for r in vel_rows], dtype=np.int64),
            max_angular_speed=np.asarray([r[1] for r in vel_rows], dtype=np.float64),
        )
    )
    return limits_plan, drives_plan, damp_plan, fric_plan, vel_plan


def _lower_multidof_limits(
    md_edges: Sequence[_OrientedJoint], joint_names: RobotNameIDMap, /
) -> D6JointLimitPlan | None:
    ids: list[int] = []
    lin_lo: list[list[float]] = []
    lin_hi: list[list[float]] = []
    tw_lo: list[float] = []
    tw_hi: list[float] = []
    sy_lim: list[float] = []
    sz_lim: list[float] = []
    sy_lo: list[float] = []
    sy_hi: list[float] = []
    sz_lo: list[float] = []
    sz_hi: list[float] = []
    uses_pyramid = False
    for edge in md_edges:
        j = edge.joint
        lim_map = {item.axis: item for item in j.limits if not item.is_locked}
        has_cone = j.cone_angle0_limit is not None or j.cone_angle1_limit is not None
        has_fin_lim = any(
            math.isfinite(item.low) or math.isfinite(item.high)
            for item in lim_map.values()
        )
        if not has_cone and not has_fin_lim:
            continue
        ids.append(int(joint_names.id_for_name(j.name)))
        lin_lo.append(
            [lim_map[a].low if a in lim_map else -math.inf for a in _D6_TRANSLATION_AXES]
        )
        lin_hi.append(
            [lim_map[a].high if a in lim_map else math.inf for a in _D6_TRANSLATION_AXES]
        )
        tw_lo.append(lim_map["rotX"].low if "rotX" in lim_map else -math.inf)
        tw_hi.append(lim_map["rotX"].high if "rotX" in lim_map else math.inf)
        if "rotY" in lim_map or "rotZ" in lim_map:
            uses_pyramid = True
            sy_lo.append(lim_map["rotY"].low if "rotY" in lim_map else -math.inf)
            sy_hi.append(lim_map["rotY"].high if "rotY" in lim_map else math.inf)
            sz_lo.append(lim_map["rotZ"].low if "rotZ" in lim_map else -math.inf)
            sz_hi.append(lim_map["rotZ"].high if "rotZ" in lim_map else math.inf)
            sy_lim.append(math.inf)
            sz_lim.append(math.inf)
        else:
            sy_lim.append(
                math.inf if j.cone_angle0_limit is None else j.cone_angle0_limit
            )
            sz_lim.append(
                math.inf if j.cone_angle1_limit is None else j.cone_angle1_limit
            )
            sy_lo.append(-math.inf)
            sy_hi.append(math.inf)
            sz_lo.append(-math.inf)
            sz_hi.append(math.inf)
    if not ids:
        return None
    ang_kind: AngularLimitKind = "swing-pyramid" if uses_pyramid else "swing-cone"
    return D6JointLimitPlan(
        np.asarray(ids, dtype=np.int64),
        linear_lower=np.asarray(lin_lo, dtype=np.float64),
        linear_upper=np.asarray(lin_hi, dtype=np.float64),
        twist_lower=np.asarray(tw_lo, dtype=np.float64),
        twist_upper=np.asarray(tw_hi, dtype=np.float64),
        angular_limit_kind=ang_kind,
        swing_y_limit=np.asarray(sy_lim, dtype=np.float64),
        swing_z_limit=np.asarray(sz_lim, dtype=np.float64),
        swing_y_lower=np.asarray(sy_lo, dtype=np.float64),
        swing_y_upper=np.asarray(sy_hi, dtype=np.float64),
        swing_z_lower=np.asarray(sz_lo, dtype=np.float64),
        swing_z_upper=np.asarray(sz_hi, dtype=np.float64),
    )


def _drive_axis_triplet(
    drv_map: Mapping[str, UsdPhysicsJointDriveSpec],
    axes: tuple[str, str, str],
    /,
) -> tuple[list[float], list[float], list[float]]:
    stiffness: list[float] = []
    damping: list[float] = []
    max_force: list[float] = []
    for axis in axes:
        drv = drv_map.get(axis)
        stiffness.append(0.0 if drv is None else drv.stiffness)
        damping.append(0.0 if drv is None else drv.damping)
        max_force.append(math.inf if drv is None else drv.max_force)
    return stiffness, damping, max_force


def _extract_angular_multidof_drive(
    drv_map: Mapping[str, UsdPhysicsJointDriveSpec], /
) -> tuple[MultiDOFDriveKind | None, list[float], list[float], list[float]]:
    if "slerp" in drv_map:
        s_drv = drv_map["slerp"]
        return None, [s_drv.stiffness] * 3, [s_drv.damping] * 3, [s_drv.max_force] * 3
    if "swing" in drv_map or "twist" in drv_map:
        tw = drv_map.get("twist")
        sw = drv_map.get("swing")
        tw_k, sw_k = (
            0.0 if tw is None else tw.stiffness,
            0.0 if sw is None else sw.stiffness,
        )
        tw_d, sw_d = (
            0.0 if tw is None else tw.damping,
            0.0 if sw is None else sw.damping,
        )
        tw_f = math.inf if tw is None else tw.max_force
        sw_f = math.inf if sw is None else sw.max_force
        return "swing-twist", [tw_k, sw_k, sw_k], [tw_d, sw_d, sw_d], [tw_f, sw_f, sw_f]
    ak, ad, af = _drive_axis_triplet(drv_map, _D6_ROTATION_AXES)
    return "axis-independent", ak, ad, af


def _lower_multidof_drives(
    md_edges: Sequence[_OrientedJoint], joint_names: RobotNameIDMap, /
) -> MultiDOFJointDrivePlan | None:
    ids: list[int] = []
    lin_k: list[list[float]] = []
    lin_d: list[list[float]] = []
    ang_k: list[list[float]] = []
    ang_d: list[list[float]] = []
    eff_lo: list[list[float]] = []
    eff_hi: list[list[float]] = []
    drive_kind: MultiDOFDriveKind = "slerp"
    for edge in md_edges:
        if not edge.joint.drives:
            continue
        drv_map = {d.axis: d for d in edge.joint.drives}
        ids.append(int(joint_names.id_for_name(edge.joint.name)))
        lk, ld, lf = _drive_axis_triplet(drv_map, _D6_TRANSLATION_AXES)
        kind_override, ak, ad, af = _extract_angular_multidof_drive(drv_map)
        if kind_override is not None:
            drive_kind = kind_override
        combined_hi = [*lf, *af]
        lin_k.append(lk)
        lin_d.append(ld)
        ang_k.append(ak)
        ang_d.append(ad)
        eff_hi.append(combined_hi)
        eff_lo.append([-v for v in combined_hi])
    if not ids:
        return None
    hi_arr = np.asarray(eff_hi, dtype=np.float64)
    mode: JointDriveMode = (
        "box-constrained" if bool(np.any(np.isfinite(hi_arr))) else "implicit-diagonal"
    )
    return MultiDOFJointDrivePlan(
        np.asarray(ids, dtype=np.int64),
        angular_stiffness=np.asarray(ang_k, dtype=np.float64),
        angular_damping=np.asarray(ang_d, dtype=np.float64),
        linear_stiffness=np.asarray(lin_k, dtype=np.float64),
        linear_damping=np.asarray(lin_d, dtype=np.float64),
        effort_lower=np.asarray(eff_lo, dtype=np.float64),
        effort_upper=hi_arr,
        drive_kind=drive_kind,
        mode=mode,
    )


def _lower_mimics(
    doc: UsdPhysicsSceneDocument,
    joint_names: RobotNameIDMap,
    joint_by_path: Mapping[str, UsdPhysicsJointSpec],
    /,
) -> MimicJointCouplingPlan | None:
    if not doc.mimics:
        return None
    followers: list[int] = []
    leaders: list[int] = []
    mults: list[float] = []
    offs: list[float] = []
    freqs: list[float] = []
    damps: list[float] = []
    has_compliance = any(m.natural_frequency is not None for m in doc.mimics)
    for mimic in doc.mimics:
        f_spec = joint_by_path.get(mimic.follower_joint_path)
        l_spec = joint_by_path.get(mimic.reference_joint_path)
        if f_spec is None or l_spec is None:
            _fail(
                AdapterStatus.INCONSISTENT_SOURCE,
                f"Mimic references unknown joint path ({mimic.follower_joint_path!r}, {mimic.reference_joint_path!r}).",
            )
        followers.append(int(joint_names.id_for_name(f_spec.name)))
        leaders.append(int(joint_names.id_for_name(l_spec.name)))
        # PhysxMimicJointAPI: q_follower + gearing * q_ref + offset = 0
        mults.append(-mimic.gearing)
        offs.append(-mimic.offset)
        if has_compliance:
            freqs.append(
                0.0
                if mimic.natural_frequency is None
                else 2.0 * math.pi * mimic.natural_frequency
            )
            damps.append(1.0 if mimic.damping_ratio is None else mimic.damping_ratio)
    return MimicJointCouplingPlan(
        np.asarray(followers, dtype=np.int64),
        np.asarray(leaders, dtype=np.int64),
        np.asarray(mults, dtype=np.float64),
        np.asarray(offs, dtype=np.float64),
        natural_frequency=None
        if not has_compliance
        else np.asarray(freqs, dtype=np.float64),
        damping_ratio=None if not has_compliance else np.asarray(damps, dtype=np.float64),
    )


def _lower_fixed_tendons(
    fixed_tendons: Sequence[UsdPhysicsFixedTendonSpec],
    joint_names: RobotNameIDMap,
    joint_by_path: Mapping[str, UsdPhysicsJointSpec],
    losses: _LossAccumulator,
    /,
) -> FixedTendonPlan | None:
    if not fixed_tendons:
        return None
    offsets = [0]
    jids: list[int] = []
    coeffs: list[float] = []
    for tendon in fixed_tendons:
        for axis in tendon.axes:
            js = joint_by_path.get(axis.joint_path)
            if js is None:
                _fail(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    f"Fixed tendon {tendon.name!r} references unknown joint {axis.joint_path!r}.",
                )
            if not math.isclose(
                axis.force_coefficient, 1.0, rel_tol=0.0, abs_tol=1.0e-12
            ):
                losses.append(
                    _import_loss(
                        f"{axis.joint_path}/physxTendon:{tendon.name}:forceCoefficient",
                        (
                            f"Fixed tendon {tendon.name!r} axis {axis.joint_path!r} specifies "
                            f"forceCoefficient={axis.force_coefficient} != 1.0, which "
                            "FixedTendonPlan does not represent separately from gearing."
                        ),
                        changes_interpretation=True,
                        category="unsupported",
                        affected_capability_ids=(_CAP_ID_FIXED_TENDON_FORCE_COEFF,),
                    )
                )
            jids.append(int(joint_names.id_for_name(js.name)))
            coeffs.append(axis.gearing)
        offsets.append(len(jids))
    return FixedTendonPlan(
        offsets,
        np.asarray(jids, dtype=np.int64),
        np.asarray(coeffs, dtype=np.float64),
        tendon_names=tuple(t.name for t in fixed_tendons),
        offset=np.asarray([t.offset for t in fixed_tendons], dtype=np.float64),
        rest_length=np.asarray([t.rest_length for t in fixed_tendons], dtype=np.float64),
        lower_limit=np.asarray([t.lower_limit for t in fixed_tendons], dtype=np.float64),
        upper_limit=np.asarray([t.upper_limit for t in fixed_tendons], dtype=np.float64),
        stiffness=np.asarray([t.stiffness for t in fixed_tendons], dtype=np.float64),
        damping=np.asarray([t.damping for t in fixed_tendons], dtype=np.float64),
        limit_stiffness=np.asarray(
            [t.limit_stiffness for t in fixed_tendons], dtype=np.float64
        ),
        limit_damping=np.asarray(
            [t.limit_damping for t in fixed_tendons], dtype=np.float64
        ),
    )


def _lower_spatial_tendons(
    spatial_tendons: Sequence[UsdPhysicsSpatialTendonSpec],
    body_names: RobotNameIDMap,
    by_path: Mapping[str, UsdPhysicsBodySpec],
    effective_com_by_path: Mapping[str, np.ndarray],
    losses: _LossAccumulator,
    /,
) -> tuple[SpatialTendonPlan | None, np.ndarray | None]:
    if not spatial_tendons:
        return None, None
    p_offsets = [0]
    p_bodies: list[int] = []
    p_locals: list[np.ndarray] = []
    for tendon in spatial_tendons:
        for att in tendon.attachments:
            body = by_path.get(att.body_path)
            if body is None:
                _fail(
                    AdapterStatus.INCONSISTENT_SOURCE,
                    f"Spatial tendon {tendon.name!r} references unknown body {att.body_path!r}.",
                )
            if not math.isclose(att.gearing, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
                losses.append(
                    _import_loss(
                        f"{att.body_path}/physxTendon:{att.name}:gearing",
                        (
                            f"Spatial tendon {tendon.name!r} attachment {att.name!r} specifies "
                            f"gearing={att.gearing} != 1.0, which SpatialTendonPlan does not represent."
                        ),
                        changes_interpretation=True,
                        category="unsupported",
                        affected_capability_ids=(_CAP_ID_SPATIAL_TENDON_GEARING,),
                    )
                )
            p_bodies.append(int(body_names.id_for_name(body.name)))
            com = effective_com_by_path.get(
                body.path, np.asarray(body.center_of_mass, dtype=np.float64)
            )
            p_locals.append(np.asarray(att.local_position, dtype=np.float64) - com)
        p_offsets.append(len(p_bodies))
    route = FixedBodyRoutePlan(
        tuple(st.name for st in spatial_tendons), p_offsets, p_bodies
    )
    spatial_plan = SpatialTendonPlan(
        route,
        offset=np.asarray([st.offset for st in spatial_tendons], dtype=np.float64),
        rest_length=np.asarray(
            [st.rest_length for st in spatial_tendons], dtype=np.float64
        ),
        lower_limit=np.asarray(
            [st.lower_limit for st in spatial_tendons], dtype=np.float64
        ),
        upper_limit=np.asarray(
            [st.upper_limit for st in spatial_tendons], dtype=np.float64
        ),
        stiffness=np.asarray([st.stiffness for st in spatial_tendons], dtype=np.float64),
        damping=np.asarray([st.damping for st in spatial_tendons], dtype=np.float64),
        limit_stiffness=np.asarray(
            [st.limit_stiffness for st in spatial_tendons], dtype=np.float64
        ),
        limit_damping=np.asarray(
            [st.limit_damping for st in spatial_tendons], dtype=np.float64
        ),
    )
    return spatial_plan, np.stack(p_locals, axis=0)


def _lower_tendons(
    doc: UsdPhysicsSceneDocument,
    body_names: RobotNameIDMap,
    joint_names: RobotNameIDMap,
    by_path: Mapping[str, UsdPhysicsBodySpec],
    joint_by_path: Mapping[str, UsdPhysicsJointSpec],
    effective_com_by_path: Mapping[str, np.ndarray],
    losses: _LossAccumulator,
    /,
) -> tuple[FixedTendonPlan | None, SpatialTendonPlan | None, np.ndarray | None]:
    fixed_plan = _lower_fixed_tendons(
        doc.fixed_tendons, joint_names, joint_by_path, losses
    )
    spatial_plan, spatial_pos = _lower_spatial_tendons(
        doc.spatial_tendons, body_names, by_path, effective_com_by_path, losses
    )
    return fixed_plan, spatial_plan, spatial_pos


def _build_contact_material_table(
    material_paths: Sequence[str | None],
    doc: UsdPhysicsSceneDocument,
    policy: UsdPhysicsPolicy,
    /,
) -> tuple[RobotContactMaterialTable, dict[str | None, int]]:
    by_path = {m.path: m for m in doc.materials}
    unique_keys = sorted(
        set(material_paths), key=lambda k: (0, "") if k is None else (1, k)
    )
    id_map = {key: idx for idx, key in enumerate(unique_keys)}
    resolved: list[tuple[float, float, float, float]] = []
    for key in unique_keys:
        if key is not None and key in by_path:
            m = by_path[key]
            resolved.append(
                (
                    m.static_friction,
                    m.dynamic_friction,
                    m.torsional_friction,
                    m.rolling_friction,
                )
            )
        else:
            resolved.append(
                (
                    policy.default_static_friction,
                    policy.default_dynamic_friction,
                    0.0,
                    0.0,
                )
            )
    pairs: list[tuple[int, int]] = []
    stat: list[float] = []
    dyn: list[float] = []
    tors: list[float] = []
    roll: list[float] = []
    n = len(resolved)
    for i in range(n):
        for j in range(i, n):
            pairs.append((i, j))
            s = 0.5 * (resolved[i][0] + resolved[j][0])
            d = min(s, 0.5 * (resolved[i][1] + resolved[j][1]))
            t = 0.5 * (resolved[i][2] + resolved[j][2])
            r = 0.5 * (resolved[i][3] + resolved[j][3])
            stat.append(s)
            dyn.append(d)
            tors.append(t)
            roll.append(r)
    table = RobotContactMaterialTable(
        np.asarray(pairs, dtype=np.int64),
        np.asarray(stat, dtype=np.float64),
        np.asarray(dyn, dtype=np.float64),
        torsional_friction=np.asarray(tors, dtype=np.float64),
        rolling_friction=np.asarray(roll, dtype=np.float64),
    )
    return table, id_map


def _lower_one_collider(
    col: UsdPhysicsColliderSpec,
    name: str,
    body: UsdPhysicsBodySpec,
    body_id: int,
    mat_id: int,
    body_com: np.ndarray,
    policy: UsdPhysicsPolicy,
    losses: _LossAccumulator,
    /,
) -> _LoweredCollider | None:
    del body
    center = np.asarray(col.local_position, dtype=np.float64) - body_com
    q_col = np.asarray(col.local_orientation, dtype=np.float64)
    scl = np.asarray(col.scale, dtype=np.float64)
    match col.kind:
        case "sphere":
            r0 = col.radius or 0.5
            radii_vec = r0 * scl
            if float(np.max(radii_vec) - np.min(radii_vec)) > 1.0e-9 * float(
                np.max(radii_vec)
            ):
                return _LoweredCollider(
                    name,
                    ArticulatedPrimitiveKind.ELLIPSOID,
                    body_id,
                    center,
                    center,
                    float(np.max(radii_vec)),
                    q_col,
                    mat_id,
                    ConvexCoreParameters.ellipsoid(radii_vec),
                    None,
                )
            return _LoweredCollider(
                name,
                ArticulatedPrimitiveKind.SPHERE,
                body_id,
                center,
                center,
                float(radii_vec[0]),
                q_col,
                mat_id,
                None,
                None,
            )
        case "capsule":
            axial_s, radial_s = _axial_and_radial_scale(scl, col.axis)
            r = (col.radius or 0.5) * radial_s
            half_h = 0.5 * (col.height or 1.0) * axial_s
            u = _quat_to_rot(q_col) @ _axis_unit_vector(col.axis)
            return _LoweredCollider(
                name,
                ArticulatedPrimitiveKind.CAPSULE,
                body_id,
                center - half_h * u,
                center + half_h * u,
                r,
                q_col,
                mat_id,
                None,
                None,
            )
        case "cube":
            he = 0.5 * (col.size or 2.0) * scl
            return _LoweredCollider(
                name,
                ArticulatedPrimitiveKind.BOX,
                body_id,
                center,
                center,
                float(np.linalg.norm(he)),
                q_col,
                mat_id,
                ConvexCoreParameters.box(he),
                None,
            )
        case "cylinder" | "cone":
            axial_s, radial_s = _axial_and_radial_scale(scl, col.axis)
            r = (col.radius or 1.0) * radial_s
            half_h = 0.5 * (col.height or 2.0) * axial_s
            aligned_q = _quat_mul(q_col, _quat_from_z_to_axis(col.axis))
            core = (
                ConvexCoreParameters.cylinder(r, half_h)
                if col.kind == "cylinder"
                else ConvexCoreParameters.cone(r, half_h)
            )
            prim_kind = (
                ArticulatedPrimitiveKind.CYLINDER
                if col.kind == "cylinder"
                else ArticulatedPrimitiveKind.CONE
            )
            return _LoweredCollider(
                name,
                prim_kind,
                body_id,
                center,
                center,
                float(math.hypot(r, half_h)),
                aligned_q,
                mat_id,
                core,
                None,
            )
        case "mesh":
            return _lower_mesh_collider(
                col, name, body_id, center, q_col, scl, mat_id, policy, losses
            )
        case _ as unreachable:
            assert_never(unreachable)


def _lower_mesh_collider(
    col: UsdPhysicsColliderSpec,
    name: str,
    body_id: int,
    center: np.ndarray,
    q_col: np.ndarray,
    scl: np.ndarray,
    mat_id: int,
    policy: UsdPhysicsPolicy,
    losses: _LossAccumulator,
    /,
) -> _LoweredCollider | None:
    verts = np.asarray(col.points, dtype=np.float64) * scl[None, :]
    faces = _triangulate_polygons(
        col.face_vertex_counts, col.face_vertex_indices, col.path
    )
    use_sdf = (
        col.sdf_spec is not None
        or col.approximation == "sdf"
        or policy.mesh_collision_policy == "subgrid-sdf"
    )
    if use_sdf:
        if faces.shape[0] == 0:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"SDF mesh collider {col.path!r} requires triangulated faces.",
            )
        sdf_plan = (
            col.sdf_spec.to_subgrid_sdf_plan()
            if col.sdf_spec is not None
            else (
                QuantizedSubgridSDFPlan()
                if policy.subgrid_sdf_plan is None
                else policy.subgrid_sdf_plan
            )
        )
        prepared_sdf = build_quantized_subgrid_sdf(
            TriangleBVH(TriangleMesh(verts, faces)), sdf_plan
        )
        bound = float(np.max(np.linalg.norm(verts, axis=-1)))
        return _LoweredCollider(
            name,
            ArticulatedPrimitiveKind.SUBGRID_SDF,
            body_id,
            center,
            center,
            max(bound, 1.0e-6),
            q_col,
            mat_id,
            None,
            prepared_sdf,
        )
    match policy.mesh_collision_policy:
        case "reject":
            losses.append(
                _import_loss(
                    f"{col.path}/mesh",
                    "USD mesh collision geometry rejected under mesh_collision_policy='reject'.",
                    changes_interpretation=True,
                    affected_capability_ids=(_CAP_ID_MESH_REJECTED,),
                )
            )
            return None
        case "convex-hull":
            core, bound, is_convex = _cook_convex_hull(verts, faces, col.path)
            if not is_convex:
                losses.append(
                    _import_loss(
                        f"{col.path}/mesh",
                        "Non-convex USD mesh collider was approximated by its 3D convex hull.",
                        changes_interpretation=True,
                        category="transformed",
                        affected_capability_ids=(_CAP_ID_MESH_CONCAVITY,),
                    )
                )
            return _LoweredCollider(
                name,
                ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
                body_id,
                center,
                center,
                bound,
                q_col,
                mat_id,
                core,
                None,
            )
        case "subgrid-sdf":
            raise RuntimeError("Unreachable subgrid-sdf branch.")
        case _ as unreachable:
            assert_never(unreachable)


def _lower_collisions(
    doc: UsdPhysicsSceneDocument,
    body_names: RobotNameIDMap,
    by_path: Mapping[str, UsdPhysicsBodySpec],
    effective_com_by_path: Mapping[str, np.ndarray],
    policy: UsdPhysicsPolicy,
    losses: _LossAccumulator,
    /,
) -> RobotCollisionGeometryPlan | None:
    active: list[UsdPhysicsColliderSpec] = []
    for col in doc.colliders:
        if not col.collision_enabled:
            continue
        if col.body_path not in by_path:
            losses.append(
                _import_loss(
                    f"{col.path}/staticCollider",
                    (
                        f"Static world collider {col.path!r} ({col.kind}) is not attached to "
                        "a rigid body or static plane and was omitted from "
                        "RobotCollisionGeometryPlan."
                    ),
                    changes_interpretation=True,
                    category="unsupported",
                    affected_capability_ids=(_CAP_ID_STATIC_WORLD_COLLIDER,),
                )
            )
            continue
        active.append(col)
    if not active:
        return None
    name_map = _unique_names_for_paths([c.path for c in active])
    mat_table, mat_id_map = _build_contact_material_table(
        [c.material_path for c in active], doc, policy
    )
    lowered: list[_LoweredCollider] = []
    for col in active:
        body = by_path[col.body_path]
        bid = int(body_names.id_for_name(body.name))
        mid = mat_id_map[col.material_path]
        body_com = effective_com_by_path.get(
            body.path, np.asarray(body.center_of_mass, dtype=np.float64)
        )
        item = _lower_one_collider(
            col, name_map[col.path], body, bid, mid, body_com, policy, losses
        )
        if item is not None:
            lowered.append(item)
    if not lowered:
        return None
    lowered.sort(key=lambda item: item.name)
    excluded: set[tuple[int, int]] = set()
    for joint in doc.joints:
        if joint.joint_enabled and not joint.collision_enabled:
            b0 = "/__world__" if joint.body0_path is None else joint.body0_path
            if b0 in by_path and joint.body1_path in by_path:
                i0 = int(body_names.id_for_name(by_path[b0].name))
                i1 = int(body_names.id_for_name(by_path[joint.body1_path].name))
                if i0 != i1:
                    excluded.add((min(i0, i1), max(i0, i1)))
    sdfs: list[PreparedQuantizedSubgridSDF] = []
    sdf_indices: list[int] = []
    for item in lowered:
        if item.subgrid_sdf is not None:
            sdf_indices.append(len(sdfs))
            sdfs.append(item.subgrid_sdf)
        else:
            sdf_indices.append(-1)
    cores_seq = tuple(item.convex_core for item in lowered)
    has_any_core = any(c is not None for c in cores_seq)
    return RobotCollisionGeometryPlan(
        RobotNameIDMap(tuple(item.name for item in lowered)),
        tuple(item.kind for item in lowered),
        np.asarray([item.body_id for item in lowered], dtype=np.int64),
        np.stack([item.local_first for item in lowered], axis=0),
        np.stack([item.local_second for item in lowered], axis=0),
        np.asarray([item.radius for item in lowered], dtype=np.float64),
        np.asarray([item.material_id for item in lowered], dtype=np.int64),
        materials=mat_table,
        excluded_body_pairs=np.asarray(sorted(excluded), dtype=np.int64).reshape((-1, 2)),
        local_orientations=np.stack([item.local_orientation for item in lowered], axis=0),
        convex_cores=cores_seq if has_any_core else None,
        subgrid_sdfs=tuple(sdfs),
        primitive_sdf_indices=np.asarray(sdf_indices, dtype=np.int64) if sdfs else None,
    )


def adapt_usd_physics_robot(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    policy: UsdPhysicsPolicy = UsdPhysicsPolicy(),
    format_kind: UsdPhysicsFormatKind | None = None,
) -> RobotAdaptation[UsdPhysicsSourceEvidence]:
    """Read and lower an OpenUSD Physics scene into a native ``NativeRobotModel``."""
    doc, info_by_path, accounted, fmt, stage, losses = _read_usd_stage_internal(
        source, policy, format_kind
    )
    bodies = _collect_robot_bodies(doc, info_by_path)
    by_path = {b.path: b for b in bodies}
    body_names = RobotNameIDMap(tuple(b.name for b in bodies))
    (
        masses,
        inertias,
        positions,
        orientations,
        frames,
        effective_com_by_path,
    ) = _build_body_arrays_and_frames(bodies, body_names, doc)
    roots, root_motions, tree_edges, loop_edges = _build_spanning_forest(
        bodies, doc.joints
    )
    all_edges = (*tree_edges, *loop_edges)
    joint_names = RobotNameIDMap(tuple(sorted(e.joint.name for e in all_edges)))
    joint_by_path = {e.joint.path: e.joint for e in all_edges}
    fixed_root_ids = {
        int(body_names.id_for_name(r.name))
        for r, m in zip(roots, root_motions, strict=True)
        if m == "fixed"
    }
    particles = ParticleSetPlan(
        np.asarray(body_names.ids, dtype=np.int64),
        masses,
        ambient_dimension=3,
        name=f"{doc.default_prim}-links",
        domain_labels=("rigid_body", "robot_link"),
        coordinate_dtype="float64",
    )
    rigid_bodies = RigidBodySetPlan(
        np.zeros((body_names.count,), dtype=np.int64),
        inertias,
        fixed_mask=np.asarray(
            [int(bid) in fixed_root_ids for bid in body_names.ids], dtype=np.bool_
        ),
        name=f"{doc.default_prim}-rigid-bodies",
    )
    pos_arr = jnp.asarray(positions, dtype=jnp.float64)
    reference = RigidBodyKinematics(
        pos_arr,
        jnp.zeros((body_names.count, 3), dtype=jnp.float64),
        jnp.asarray(orientations, dtype=jnp.float64),
        jnp.zeros((body_names.count, 3), dtype=jnp.float64),
    )
    graph = _build_usd_joint_graph(
        all_edges, joint_names, body_names, by_path, allow_redundant=bool(loop_edges)
    )
    loop_graph = (
        None
        if not loop_edges
        else _build_usd_joint_graph(
            loop_edges, joint_names, body_names, by_path, allow_redundant=True
        )
    )
    root_ids = tuple(int(body_names.id_for_name(r.name)) for r in roots)
    loop_ids = tuple(
        int(joint_names.id_for_name(e.joint.name))
        for e in sorted(loop_edges, key=lambda x: x.joint.name)
    )
    articulation = ReducedArticulationPlan(
        root_ids[0],
        np.asarray(
            [joint_names.id_for_name(e.joint.name) for e in tree_edges], dtype=np.int64
        ),
        np.asarray(
            [body_names.id_for_name(by_path[e.parent_path].name) for e in tree_edges],
            dtype=np.int64,
        ),
        np.asarray(
            [body_names.id_for_name(by_path[e.child_path].name) for e in tree_edges],
            dtype=np.int64,
        ),
        root_motion=root_motions[0],
        root_body_ids=None if len(root_ids) == 1 else root_ids,
        root_motions=None if len(root_ids) == 1 else tuple(root_motions),
        loop_joint_ids=loop_ids,
    )
    damping, stops, drives, fric, vel_lim, armature = _lower_scalar_joint_laws(
        tree_edges, joint_names, losses
    )
    md_lim, md_drv, md_damp, md_fric, md_vel = _lower_multidof_laws(
        tree_edges, joint_names
    )
    mimics = _lower_mimics(doc, joint_names, joint_by_path)
    fixed_tendons, spatial_tendons, spatial_pos = _lower_tendons(
        doc,
        body_names,
        joint_names,
        by_path,
        joint_by_path,
        effective_com_by_path,
        losses,
    )
    collision = _lower_collisions(
        doc, body_names, by_path, effective_com_by_path, policy, losses
    )
    model = NativeRobotModel(
        particles,
        rigid_bodies,
        graph,
        articulation,
        reference,
        DimensionalScaleContract.si(),
        body_names,
        joint_names,
        frames,
        damping=damping,
        stops=stops,
        collision=collision,
        loop_joints=loop_graph,
        mimics=mimics,
        armature=armature,
        drives=drives,
        joint_friction=fric,
        velocity_limits=vel_lim,
        multidof_limits=md_lim,
        multidof_drives=md_drv,
        multidof_damping=md_damp,
        multidof_friction=md_fric,
        multidof_velocity_limits=md_vel,
        fixed_tendons=fixed_tendons,
        spatial_tendons=spatial_tendons,
        spatial_tendon_local_positions=spatial_pos,
    )
    return _finalize_robot_adaptation(model, doc, accounted, fmt, stage, losses, policy)


def _finalize_robot_adaptation(
    model: NativeRobotModel,
    doc: UsdPhysicsSceneDocument,
    accounted: BoundedResource,
    fmt: UsdPhysicsFormatKind,
    stage: _UsdStageAst,
    losses: _LossAccumulator,
    policy: UsdPhysicsPolicy,
    /,
) -> RobotAdaptation[UsdPhysicsSourceEvidence]:
    source_id = canonical_fingerprint(
        {
            "kind": "usd-physics-source",
            "format": fmt,
            "content_sha256": accounted.manifest.content_sha256,
            "size_bytes": accounted.manifest.size_bytes,
        }
    )
    evidence = UsdPhysicsSourceEvidence(
        source_id=source_id,
        target_id=model.model_id,
        loss_paths=tuple(loss.path for loss in losses.items),
        format_kind=fmt,
        resource_manifest=accounted.manifest,
        document=doc,
        prim_count=stage.prim_count,
    )
    caps = [_CAP_USD_ROBOT]
    reqs = [AdapterRequirement(_CAP_USD_ROBOT.semantic_id, required=True)]
    if model.collision is not None:
        caps.append(_CAP_USD_COLLISION)
        reqs.append(AdapterRequirement(_CAP_USD_COLLISION.semantic_id, required=True))
    if model.mimics is not None:
        caps.append(_CAP_USD_MIMIC)
    if model.fixed_tendons is not None or model.spatial_tendons is not None:
        caps.append(_CAP_USD_TENDON)
    if model.drives is not None and model.drives.performance_envelope is not None:
        caps.append(_CAP_USD_ENVELOPE)
    report = _negotiate_and_build_report(
        source_format=f"openusd-physics-{fmt}",
        target_format="phydrax-native-robot-model",
        source_id=source_id,
        target_id=model.model_id,
        stage="lower",
        coordinate_mapping=(
            f"USD metersPerUnit={doc.meters_per_unit} scaled to SI meters",
            f"USD upAxis={doc.up_axis} preserved in world coordinates",
            "USD body origin + local centerOfMass -> COM-centered native body frame",
            "USD Physics degrees -> SI radians for angular joints, limits, and drives",
            "PhysxMimicJointAPI gearing/offset -> MimicJointCouplingPlan multiplier=-gearing, offset=-offset",
        ),
        preserved_fields=(
            "multi-root fixed and floating articulations",
            "rigid body masses, COM offsets, principal axes, and analytic primitive inertias",
            "Fixed, Revolute, Prismatic, Spherical, Distance, and D6 joints",
            "scalar and multi-DOF joint limits, drives, damping, friction, armature, and performance envelopes",
            "compliant mimic couplings and fixed/spatial tendons",
            "ConvexCore collision shapes, PhysxSDFMeshCollisionAPI subgrid SDFs, and torsional/rolling materials",
        ),
        assumptions=(
            "Static Xform prims referenced by joints lower to fixed 0-DOF articulation roots",
            "Contact material pair parameters combine via symmetric average",
        ),
        requirements=reqs,
        capabilities=caps,
        losses=losses.items,
        policy=policy,
        evidence=evidence,
    )
    return RobotAdaptation(model, report, evidence)


# ---------------------------------------------------------------------------
# Section 10: Lowering OmniPhysicsDeformable -> XPBD / FEM / Filter Plans.
# ---------------------------------------------------------------------------


def _xform_attachment_anchor(
    src1_path: str | None,
    coords1: tuple[tuple[float, ...], ...],
    body_id_by_path: Mapping[str, int],
    rigid_paths: frozenset[str],
    /,
) -> DeformableAttachmentAnchorSpec:
    arr = np.asarray(coords1, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "Xform attachment coords1 must contain 3D anchor positions.",
        )
    if src1_path is None or src1_path not in rigid_paths:
        return DeformableAttachmentAnchorSpec.world(arr)
    bid = body_id_by_path[src1_path]
    return DeformableAttachmentAnchorSpec.rigid_body(
        np.full((arr.shape[0],), bid, dtype=np.int64), arr
    )


def _lower_one_attachment(
    att: UsdPhysicsAttachmentSpec,
    deform_by_path: Mapping[str, UsdPhysicsDeformableSpec],
    body_id_by_path: Mapping[str, int],
    rigid_paths: frozenset[str],
    /,
) -> UnifiedDeformableAttachmentPlan:
    d0 = deform_by_path.get(att.src0_path)
    if d0 is None:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"Attachment {att.path!r} src0 {att.src0_path!r} is not a declared deformable.",
        )
    n0 = len(d0.points)
    idx0 = np.asarray(att.indices0, dtype=np.int32)
    idx1 = np.asarray(att.indices1, dtype=np.int32)
    match att.kind:
        case "vtx-tet":
            d1 = _require_deformable_target(att, deform_by_path)
            left = DeformableAttachmentAnchorSpec.vertex(idx0, vertex_count=n0)
            right = DeformableAttachmentAnchorSpec.tetrahedron_barycentric(
                idx1,
                np.asarray(att.coords1, dtype=np.float64),
                np.asarray(d1.tetrahedra, dtype=np.int32),
                vertex_count=len(d1.points),
            )
        case "vtx-tri":
            d1 = _require_deformable_target(att, deform_by_path)
            left = DeformableAttachmentAnchorSpec.vertex(idx0, vertex_count=n0)
            right = DeformableAttachmentAnchorSpec.triangle_barycentric(
                idx1,
                np.asarray(att.coords1, dtype=np.float64),
                np.asarray(d1.triangles, dtype=np.int32),
                vertex_count=len(d1.points),
            )
        case "vtx-vtx":
            d1 = _require_deformable_target(att, deform_by_path)
            left = DeformableAttachmentAnchorSpec.vertex(idx0, vertex_count=n0)
            right = DeformableAttachmentAnchorSpec.vertex(
                idx1, vertex_count=len(d1.points)
            )
        case "vtx-xform":
            left = DeformableAttachmentAnchorSpec.vertex(idx0, vertex_count=n0)
            right = _xform_attachment_anchor(
                att.src1_path, att.coords1, body_id_by_path, rigid_paths
            )
        case "tet-xform":
            left = DeformableAttachmentAnchorSpec.tetrahedron_barycentric(
                idx0,
                np.asarray(att.coords0, dtype=np.float64),
                np.asarray(d0.tetrahedra, dtype=np.int32),
                vertex_count=n0,
            )
            right = _xform_attachment_anchor(
                att.src1_path, att.coords1, body_id_by_path, rigid_paths
            )
        case "tri-xform":
            left = DeformableAttachmentAnchorSpec.triangle_barycentric(
                idx0,
                np.asarray(att.coords0, dtype=np.float64),
                np.asarray(d0.triangles, dtype=np.int32),
                vertex_count=n0,
            )
            right = _xform_attachment_anchor(
                att.src1_path, att.coords1, body_id_by_path, rigid_paths
            )
        case _ as unreachable:
            assert_never(unreachable)
    return UnifiedDeformableAttachmentPlan(left, right, compliance=att.compliance)


def _require_deformable_target(
    att: UsdPhysicsAttachmentSpec,
    deform_by_path: Mapping[str, UsdPhysicsDeformableSpec],
    /,
) -> UsdPhysicsDeformableSpec:
    if att.src1_path is None or att.src1_path not in deform_by_path:
        _fail(
            AdapterStatus.INCONSISTENT_SOURCE,
            f"Attachment {att.path!r} ({att.kind}) requires deformable target src1.",
        )
    return deform_by_path[att.src1_path]


def _lower_deformable_element_filters(
    doc: UsdPhysicsSceneDocument,
    body_id_by_path: Mapping[str, int],
    tet_meshes: Mapping[int, np.ndarray],
    tri_meshes: Mapping[int, np.ndarray],
    /,
) -> DeformableElementFilterPlan | None:
    if not doc.element_filters:
        return None
    rules: list[ElementExclusionRule] = []
    for filt in doc.element_filters:
        bid0 = ANY_BODY_ID if filt.kind0 == "all" else body_id_by_path[filt.body0_path]
        bid1 = ANY_BODY_ID if filt.kind1 == "all" else body_id_by_path[filt.body1_path]
        l_idx = (
            None
            if filt.kind0 in ("body", "all")
            else np.asarray(filt.indices0, dtype=np.int32)
        )
        r_idx = (
            None
            if filt.kind1 in ("body", "all")
            else np.asarray(filt.indices1, dtype=np.int32)
        )
        rules.append(
            ElementExclusionRule(
                bid0,
                filt.kind0,
                bid1,
                filt.kind1,
                left_indices=l_idx,
                right_indices=r_idx,
            )
        )
    return DeformableElementFilterPlan(
        rules,
        tetrahedral_meshes=tet_meshes if tet_meshes else None,
        triangle_meshes=tri_meshes if tri_meshes else None,
    )


def _build_deformable_body_id_map(doc: UsdPhysicsSceneDocument, /) -> dict[str, int]:
    paths: set[str] = set()
    for d in doc.deformables:
        paths.add(d.path)
    for b in doc.bodies:
        paths.add(b.path)
    for f in doc.element_filters:
        if f.body0_path:
            paths.add(f.body0_path)
        if f.body1_path:
            paths.add(f.body1_path)
    for a in doc.attachments:
        paths.add(a.src0_path)
        if a.src1_path is not None:
            paths.add(a.src1_path)
    return {path: idx for idx, path in enumerate(sorted(paths))}


def _lower_deformable_bodies(
    doc: UsdPhysicsSceneDocument,
    body_id_by_path: Mapping[str, int],
    /,
) -> tuple[
    list[tuple[str, XPBDTetrahedralPlan]],
    list[tuple[str, TetrahedralSkinningPlan]],
    list[tuple[str, XPBDShellClothPlan]],
    list[tuple[str, SurfaceSkinningPlan]],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    mat_by_path = {m.path: m for m in doc.deformable_materials}
    tet_plans: list[tuple[str, XPBDTetrahedralPlan]] = []
    tet_skins: list[tuple[str, TetrahedralSkinningPlan]] = []
    cloth_plans: list[tuple[str, XPBDShellClothPlan]] = []
    cloth_skins: list[tuple[str, SurfaceSkinningPlan]] = []
    tet_meshes: dict[int, np.ndarray] = {}
    tri_meshes: dict[int, np.ndarray] = {}
    for deform in doc.deformables:
        if deform.material_path is None or deform.material_path not in mat_by_path:
            _fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Deformable {deform.path!r} must bind an OmniPhysicsDeformableMaterialAPI material.",
            )
        mat = mat_by_path[deform.material_path]
        pts = np.asarray(deform.points, dtype=np.float64)
        fixed = np.zeros((pts.shape[0],), dtype=np.bool_)
        if deform.fixed_vertex_indices:
            fixed[np.asarray(deform.fixed_vertex_indices, dtype=np.int64)] = True
        bid = body_id_by_path[deform.path]
        match deform.kind:
            case "volume-tet":
                tets = np.asarray(deform.tetrahedra, dtype=np.int32)
                tet_mat = XPBDTetrahedralMaterial(
                    mat.youngs_modulus,
                    mat.poissons_ratio,
                    mat.density,
                    rayleigh_damping=mat.damping,
                )
                tet_plans.append(
                    (
                        deform.name,
                        XPBDTetrahedralPlan(pts, tets, tet_mat, fixed_mask=fixed),
                    )
                )
                tet_meshes[bid] = tets
                if deform.skinned_points:
                    s_pts = np.asarray(deform.skinned_points, dtype=np.float64)
                    tet_skins.append(
                        (deform.name, TetrahedralSkinningPlan(pts, tets, s_pts))
                    )
            case "surface-cloth":
                if mat.thickness is None:
                    _fail(
                        AdapterStatus.MALFORMED_SOURCE,
                        f"Surface deformable material {mat.path!r} requires positive thickness.",
                    )
                tris = np.asarray(deform.triangles, dtype=np.int32)
                cloth_mat = XPBDShellClothMaterial.isotropic(
                    mat.youngs_modulus,
                    mat.poissons_ratio,
                    thickness=mat.thickness,
                    density=mat.density,
                    bending_scale=mat.bending_scale,
                    in_plane_damping=mat.damping,
                    bending_damping=mat.bending_damping,
                )
                cloth_plans.append(
                    (
                        deform.name,
                        XPBDShellClothPlan(
                            pts,
                            tris,
                            cloth_mat,
                            fixed_mask=fixed,
                            contact_thickness=deform.contact_thickness,
                            enable_self_collision=deform.self_collision,
                        ),
                    )
                )
                tri_meshes[bid] = tris
                if deform.skinned_points:
                    s_pts = np.asarray(deform.skinned_points, dtype=np.float64)
                    cloth_skins.append(
                        (deform.name, SurfaceSkinningPlan(pts, tris, s_pts))
                    )
            case _ as unreachable:
                assert_never(unreachable)
    return tet_plans, tet_skins, cloth_plans, cloth_skins, tet_meshes, tri_meshes


def adapt_usd_physics_deformable(
    source: str | os.PathLike[str] | bytes,
    /,
    *,
    policy: UsdPhysicsPolicy = UsdPhysicsPolicy(),
    format_kind: UsdPhysicsFormatKind | None = None,
) -> UsdPhysicsDeformableAdaptation:
    """Read and lower ``OmniPhysicsDeformable`` bodies, attachments, and element filters."""
    doc, _, accounted, fmt, stage, losses = _read_usd_stage_internal(
        source, policy, format_kind
    )
    if not doc.deformables:
        _fail(
            AdapterStatus.MALFORMED_SOURCE,
            "USD Physics scene contains no OmniPhysicsDeformable bodies to lower.",
        )
    body_id_by_path = _build_deformable_body_id_map(doc)
    tet_plans, tet_skins, cloth_plans, cloth_skins, tet_meshes, tri_meshes = (
        _lower_deformable_bodies(doc, body_id_by_path)
    )
    deform_by_path = {d.path: d for d in doc.deformables}
    rigid_paths = frozenset(b.path for b in doc.bodies)
    attachments = [
        (
            att.name,
            _lower_one_attachment(att, deform_by_path, body_id_by_path, rigid_paths),
        )
        for att in doc.attachments
    ]
    element_filter = _lower_deformable_element_filters(
        doc, body_id_by_path, tet_meshes, tri_meshes
    )
    adaptation_id = canonical_fingerprint(
        {
            "kind": "usd-physics-deformable-adaptation",
            "document": doc.document_id,
            "tet_plans": [(k, p.plan_id) for k, p in tet_plans],
            "tet_skins": [(k, p.plan_id) for k, p in tet_skins],
            "cloth_plans": [(k, p.plan_id) for k, p in cloth_plans],
            "cloth_skins": [(k, p.plan_id) for k, p in cloth_skins],
            "attachments": [(k, p.plan_id) for k, p in attachments],
            "element_filter": None if element_filter is None else element_filter.plan_id,
        }
    )
    source_id = canonical_fingerprint(
        {
            "kind": "usd-physics-source",
            "format": fmt,
            "content_sha256": accounted.manifest.content_sha256,
            "size_bytes": accounted.manifest.size_bytes,
        }
    )
    evidence = UsdPhysicsSourceEvidence(
        source_id=source_id,
        target_id=adaptation_id,
        loss_paths=tuple(loss.path for loss in losses.items),
        format_kind=fmt,
        resource_manifest=accounted.manifest,
        document=doc,
        prim_count=stage.prim_count,
    )
    report = _negotiate_and_build_report(
        source_format=f"openusd-physics-{fmt}",
        target_format="phydrax-xpbd-deformable-adaptation",
        source_id=source_id,
        target_id=adaptation_id,
        stage="lower",
        coordinate_mapping=(
            f"USD metersPerUnit={doc.meters_per_unit} scaled to SI meters",
            "OmniPhysicsVolumeDeformableSimAPI TetMesh -> XPBDTetrahedralPlan + TetrahedralSkinningPlan",
            "OmniPhysicsSurfaceDeformableSimAPI Mesh -> XPBDShellClothPlan + SurfaceSkinningPlan",
            "OmniPhysicsAttachment -> UnifiedDeformableAttachmentPlan",
            "OmniPhysicsElementCollisionFilterAPI -> DeformableElementFilterPlan",
        ),
        preserved_fields=(
            "volumetric tetrahedral rest geometry, topology, and Neo-Hookean/ARAP elastic constants",
            "discrete-shell cloth rest geometry, thickness, bending scale, and damping",
            "embedded skinning rest vertices",
            "bilateral deformable/world/rigid attachments and compliance",
            "element-level collision filter exclusion rules",
        ),
        assumptions=("Host-only bounded parsing and deterministic body-ID ordering",),
        requirements=(
            AdapterRequirement(_CAP_USD_DEFORMABLE.semantic_id, required=True),
        ),
        capabilities=(_CAP_USD_DEFORMABLE,),
        losses=losses.items,
        policy=policy,
        evidence=evidence,
    )
    return UsdPhysicsDeformableAdaptation(
        tetrahedral_plans=tet_plans,
        tetrahedral_skinning=tet_skins,
        cloth_plans=cloth_plans,
        cloth_skinning=cloth_skins,
        attachments=attachments,
        element_filter=element_filter,
        body_id_map=tuple(sorted(body_id_by_path.items())),
        report=report,
        evidence=evidence,
        adaptation_id=adaptation_id,
    )


# ---------------------------------------------------------------------------
# Section 11: Native -> UsdPhysicsSceneDocument Round-Trip Builders.
# ---------------------------------------------------------------------------


def _inertia_to_principal(
    inertia: np.ndarray, /
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    sym = 0.5 * (inertia + inertia.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.linalg.det(eigvecs)) < 0.0:
        eigvecs[:, 0] = -eigvecs[:, 0]
    q = _rot_to_quat(eigvecs)
    return (
        (float(eigvals[0]), float(eigvals[1]), float(eigvals[2])),
        (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
    )


def _robot_bodies_to_specs(
    model: NativeRobotModel, default_prim: str, /
) -> tuple[list[UsdPhysicsBodySpec], dict[int, str]]:
    masses = np.asarray(model.particles.masses, dtype=np.float64)
    inertias = np.asarray(model.bodies.inertia_com, dtype=np.float64)
    fixed_mask = np.asarray(model.bodies.fixed_mask, dtype=np.bool_)
    pos = np.asarray(model.reference.position, dtype=np.float64)
    ori = np.asarray(model.reference.orientation, dtype=np.float64)
    root_set = set(model.articulation.root_body_ids)
    specs: list[UsdPhysicsBodySpec] = []
    path_by_id: dict[int, str] = {}
    for idx, bname in enumerate(model.body_names.names):
        bid = int(model.body_names.ids[idx])
        bpath = f"/{default_prim}/Bodies/{bname}"
        path_by_id[bid] = bpath
        diag, paxes = _inertia_to_principal(inertias[idx])
        specs.append(
            UsdPhysicsBodySpec(
                bpath,
                bname,
                position=(float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2])),
                orientation=(
                    float(ori[idx, 0]),
                    float(ori[idx, 1]),
                    float(ori[idx, 2]),
                    float(ori[idx, 3]),
                ),
                kinematic=bool(fixed_mask[idx]),
                is_articulation_root=(bid in root_set),
                mass=float(masses[idx]),
                diagonal_inertia=diag,
                principal_axes=paxes,
            )
        )
    return specs, path_by_id


def _robot_colliders_to_specs(
    model: NativeRobotModel,
    body_path_by_id: Mapping[int, str],
    default_prim: str,
    /,
) -> tuple[list[UsdPhysicsMaterialSpec], list[UsdPhysicsColliderSpec]]:
    col = model.collision
    if col is None:
        return [], []
    mat_ids_arr = np.asarray(col.material_ids, dtype=np.int64)
    unique_mids = sorted({int(m) for m in mat_ids_arr.tolist()})
    mat_specs: list[UsdPhysicsMaterialSpec] = []
    mat_path_by_id: dict[int, str] = {}
    for mid in unique_mids:
        params = col.materials.pair_parameters(mid, mid)
        mpath = f"/{default_prim}/Materials/Material_{mid}"
        mat_path_by_id[mid] = mpath
        mat_specs.append(
            UsdPhysicsMaterialSpec(
                mpath,
                static_friction=float(np.asarray(params.static_friction)),
                dynamic_friction=float(np.asarray(params.dynamic_friction)),
                torsional_friction=float(np.asarray(params.torsional_friction)),
                rolling_friction=float(np.asarray(params.rolling_friction)),
            )
        )
    bids = np.asarray(col.body_ids, dtype=np.int64)
    first = np.asarray(col.local_first, dtype=np.float64)
    second = np.asarray(col.local_second, dtype=np.float64)
    radii = np.asarray(col.radii, dtype=np.float64)
    oris = (
        np.tile(np.asarray(_IDENTITY_QUAT, dtype=np.float64), (col.count, 1))
        if col.local_orientations is None
        else np.asarray(col.local_orientations, dtype=np.float64)
    )
    col_specs: list[UsdPhysicsColliderSpec] = []
    for idx, pname in enumerate(col.names.names):
        bpath = body_path_by_id[int(bids[idx])]
        cpath = f"{bpath}/{pname}"
        mpath = mat_path_by_id[int(mat_ids_arr[idx])]
        col_specs.append(
            _robot_one_collider_to_spec(
                col,
                idx,
                cpath,
                bpath,
                mpath,
                first[idx],
                second[idx],
                float(radii[idx]),
                oris[idx],
            )
        )
    return mat_specs, col_specs


def _robot_one_collider_to_spec(
    col: RobotCollisionGeometryPlan,
    idx: int,
    cpath: str,
    bpath: str,
    mpath: str,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    ori: np.ndarray,
    /,
) -> UsdPhysicsColliderSpec:
    kind = col.kinds[idx]
    ori_t = (float(ori[0]), float(ori[1]), float(ori[2]), float(ori[3]))
    center_t = (float(p0[0]), float(p0[1]), float(p0[2]))
    match kind:
        case ArticulatedPrimitiveKind.SPHERE:
            return UsdPhysicsColliderSpec(
                cpath,
                bpath,
                "sphere",
                local_position=center_t,
                local_orientation=ori_t,
                radius=radius,
                material_path=mpath,
            )
        case ArticulatedPrimitiveKind.CAPSULE:
            mid = 0.5 * (p0 + p1)
            seg = p1 - p0
            hgt = float(np.linalg.norm(seg))
            cap_q = _align_z_to_vector(seg / hgt)
            return UsdPhysicsColliderSpec(
                cpath,
                bpath,
                "capsule",
                local_position=(float(mid[0]), float(mid[1]), float(mid[2])),
                local_orientation=cap_q,
                radius=radius,
                height=hgt,
                axis="Z",
                material_path=mpath,
            )
        case (
            ArticulatedPrimitiveKind.BOX
            | ArticulatedPrimitiveKind.ELLIPSOID
            | ArticulatedPrimitiveKind.CYLINDER
            | ArticulatedPrimitiveKind.CONE
            | ArticulatedPrimitiveKind.CONVEX_POLYTOPE
        ):
            return _convex_core_to_collider_spec(
                col, idx, kind, cpath, bpath, mpath, center_t, ori_t
            )
        case ArticulatedPrimitiveKind.SUBGRID_SDF:
            sdf_idx = col.primitive_sdf_indices[idx]
            sdf = col.subgrid_sdfs[sdf_idx]
            lo = np.asarray(sdf.lower_bound, dtype=np.float64)
            hi = np.asarray(sdf.upper_bound, dtype=np.float64)
            pts, counts, inds = _box_mesh_from_bounds(lo, hi)
            bits = (
                8
                if sdf.quantization == "uint8"
                else (16 if sdf.quantization == "uint16" else 32)
            )
            sdf_spec = UsdPhysicsSdfCollisionSpec(
                sdf_resolution=max(sdf.coarse_dims) * sdf.subgrid_size,
                sdf_subgrid_resolution=sdf.subgrid_size,
                sdf_bits_per_subgrid_pixel=bits,
                sdf_narrow_band_thickness=float(sdf.plan.narrow_band_thickness or 0.01),
            )
            return UsdPhysicsColliderSpec(
                cpath,
                bpath,
                "mesh",
                local_position=center_t,
                local_orientation=ori_t,
                points=pts,
                face_vertex_counts=counts,
                face_vertex_indices=inds,
                approximation="sdf",
                sdf_spec=sdf_spec,
                material_path=mpath,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _convex_core_to_collider_spec(
    col: RobotCollisionGeometryPlan,
    idx: int,
    kind: ArticulatedPrimitiveKind,
    cpath: str,
    bpath: str,
    mpath: str,
    center_t: tuple[float, float, float],
    ori_t: tuple[float, float, float, float],
    /,
) -> UsdPhysicsColliderSpec:
    pack = col.convex_cores
    if pack is None:
        raise RuntimeError("Convex-core primitive missing ConvexCorePack.")
    core_idx = col.primitive_core_indices[idx]
    he = np.asarray(pack.half_extents[core_idx], dtype=np.float64)
    if kind == ArticulatedPrimitiveKind.BOX:
        return UsdPhysicsColliderSpec(
            cpath,
            bpath,
            "cube",
            local_position=center_t,
            local_orientation=ori_t,
            size=2.0,
            scale=(float(he[0]), float(he[1]), float(he[2])),
            material_path=mpath,
        )
    if kind == ArticulatedPrimitiveKind.ELLIPSOID:
        return UsdPhysicsColliderSpec(
            cpath,
            bpath,
            "sphere",
            local_position=center_t,
            local_orientation=ori_t,
            radius=1.0,
            scale=(float(he[0]), float(he[1]), float(he[2])),
            material_path=mpath,
        )
    if kind == ArticulatedPrimitiveKind.CYLINDER:
        return UsdPhysicsColliderSpec(
            cpath,
            bpath,
            "cylinder",
            local_position=center_t,
            local_orientation=ori_t,
            radius=float(he[0]),
            height=float(2.0 * he[2]),
            axis="Z",
            material_path=mpath,
        )
    if kind == ArticulatedPrimitiveKind.CONE:
        return UsdPhysicsColliderSpec(
            cpath,
            bpath,
            "cone",
            local_position=center_t,
            local_orientation=ori_t,
            radius=float(he[0]),
            height=float(2.0 * he[2]),
            axis="Z",
            material_path=mpath,
        )
    v_off = int(np.asarray(pack.vertex_offsets)[core_idx])
    v_count = int(np.asarray(pack.vertex_counts)[core_idx])
    f_off = int(np.asarray(pack.face_offsets)[core_idx])
    f_count = int(np.asarray(pack.face_counts)[core_idx])
    verts = np.asarray(pack.vertex_pool[v_off : v_off + v_count], dtype=np.float64)
    faces = np.asarray(pack.face_pool[f_off : f_off + f_count], dtype=np.int32)
    pts = [(float(r[0]), float(r[1]), float(r[2])) for r in verts]
    counts = [3] * f_count
    inds = [int(v) for row in faces.tolist() for v in row]
    return UsdPhysicsColliderSpec(
        cpath,
        bpath,
        "mesh",
        local_position=center_t,
        local_orientation=ori_t,
        points=pts,
        face_vertex_counts=counts,
        face_vertex_indices=inds,
        approximation="convexHull",
        material_path=mpath,
    )


def _align_z_to_vector(unit: np.ndarray, /) -> tuple[float, float, float, float]:
    z = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    dot = float(np.clip(np.dot(z, unit), -1.0, 1.0))
    if dot > 1.0 - 1.0e-12:
        return _IDENTITY_QUAT
    if dot < -1.0 + 1.0e-12:
        return (0.0, 1.0, 0.0, 0.0)
    cross = np.cross(z, unit)
    q = np.asarray((1.0 + dot, cross[0], cross[1], cross[2]), dtype=np.float64)
    q = q / float(np.linalg.norm(q))
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _box_mesh_from_bounds(
    lo: np.ndarray, hi: np.ndarray, /
) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    pts = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    tris = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    ]
    return pts, [3] * len(tris), [v for tri in tris for v in tri]


def _robot_joints_and_laws_to_specs(
    model: NativeRobotModel,
    body_path_by_id: Mapping[int, str],
    default_prim: str,
    /,
) -> tuple[
    list[UsdPhysicsJointSpec],
    list[UsdPhysicsMimicSpec],
    list[UsdPhysicsFixedTendonSpec],
    list[UsdPhysicsSpatialTendonSpec],
]:
    pos = np.asarray(model.reference.position, dtype=np.float64)
    ori = np.asarray(model.reference.orientation, dtype=np.float64)
    law_maps = _extract_robot_law_maps(model)
    joint_path_by_id: dict[int, str] = {}
    joint_specs: list[UsdPhysicsJointSpec] = []
    loop_set = set(model.articulation.loop_joint_ids)
    for row in _iter_model_joint_rows(model):
        jid, kind, b0, b1, p0_w, p1_w, axis_w, d6_info = row
        jname = model.joint_names.name_for_id(jid)
        jpath = f"/{default_prim}/Joints/{jname}"
        joint_path_by_id[jid] = jpath
        r0 = _quat_to_rot(ori[b0])
        r1 = _quat_to_rot(ori[b1])
        lp0 = r0.T @ (p0_w - pos[b0])
        lp1 = r1.T @ (p1_w - pos[b1])
        lr0, lr1, axis_tok = _local_joint_frames_from_world(kind, r0, r1, axis_w, d6_info)
        lo_hi = law_maps["stops"].get(jid, (None, None))
        drives = law_maps["drives"].get(jid, ())
        limits, cone0, cone1 = _multidof_limits_for_export(
            jid, d6_info, law_maps["md_limits"]
        )
        joint_specs.append(
            UsdPhysicsJointSpec(
                jpath,
                jname,
                kind,
                body_path_by_id[b0],
                body_path_by_id[b1],
                local_pos0=(float(lp0[0]), float(lp0[1]), float(lp0[2])),
                local_rot0=lr0,
                local_pos1=(float(lp1[0]), float(lp1[1]), float(lp1[2])),
                local_rot1=lr1,
                axis=axis_tok,
                lower_limit=lo_hi[0],
                upper_limit=lo_hi[1],
                cone_angle0_limit=cone0,
                cone_angle1_limit=cone1,
                min_distance=(
                    float(np.linalg.norm(p1_w - p0_w)) if kind == "distance" else None
                ),
                max_distance=(
                    float(np.linalg.norm(p1_w - p0_w)) if kind == "distance" else None
                ),
                limits=limits,
                drives=drives,
                damping=law_maps["damping"].get(jid, 0.0),
                friction=law_maps["friction"].get(jid, 0.0),
                armature=law_maps["armature"].get(jid, 0.0),
                max_joint_velocity=law_maps["vel_limits"].get(jid),
                exclude_from_articulation=(jid in loop_set and kind != "distance"),
            )
        )
    mimics = _export_robot_mimics(model, joint_path_by_id)
    ftends = _export_robot_fixed_tendons(model, joint_path_by_id)
    stends = _export_robot_spatial_tendons(model, body_path_by_id)
    return joint_specs, mimics, ftends, stends


def _extract_multidof_vel_limits_for_export(
    mv: MultiDOFVelocityLimitPlan, vel_limits: dict[int, float], /
) -> None:
    max_spd = np.asarray(mv.max_angular_speed, dtype=np.float64)
    ang_hi = np.asarray(mv.angular_upper, dtype=np.float64)
    lin_hi = np.asarray(mv.linear_upper, dtype=np.float64)
    for row, jid in enumerate(np.asarray(mv.joint_ids).tolist()):
        spd = float(max_spd[row])
        if math.isfinite(spd) and spd > 0.0:
            vel_limits[int(jid)] = spd
            continue
        ang_fin = ang_hi[row][np.isfinite(ang_hi[row]) & (ang_hi[row] > 0.0)]
        lin_fin = lin_hi[row][np.isfinite(lin_hi[row]) & (lin_hi[row] > 0.0)]
        if ang_fin.size > 0:
            vel_limits[int(jid)] = float(np.max(ang_fin))
        elif lin_fin.size > 0:
            vel_limits[int(jid)] = float(np.max(lin_fin))


def _extract_multidof_scalar_maps_for_export(
    model: NativeRobotModel,
    damping: dict[int, float],
    friction: dict[int, float],
    vel_limits: dict[int, float],
    /,
) -> None:
    if model.multidof_damping is not None:
        md = model.multidof_damping
        ang_d = np.asarray(md.angular_damping, dtype=np.float64)
        lin_d = np.asarray(md.linear_damping, dtype=np.float64)
        for row, jid in enumerate(np.asarray(md.joint_ids).tolist()):
            val = max(float(np.max(ang_d[row])), float(np.max(lin_d[row])))
            if val > 0.0:
                damping[int(jid)] = val
    if model.multidof_friction is not None:
        mf = model.multidof_friction
        dry = np.asarray(mf.dry_friction, dtype=np.float64)
        for row, jid in enumerate(np.asarray(mf.joint_ids).tolist()):
            val = float(np.max(dry[row]))
            if val > 0.0:
                friction[int(jid)] = val
    if model.multidof_velocity_limits is not None:
        _extract_multidof_vel_limits_for_export(
            model.multidof_velocity_limits, vel_limits
        )


def _extract_robot_law_maps(model: NativeRobotModel, /) -> dict[str, Any]:
    stops: dict[int, tuple[float | None, float | None]] = {}
    if model.stops is not None:
        for jid, lo, hi in zip(
            np.asarray(model.stops.joint_ids).tolist(),
            np.asarray(model.stops.lower).tolist(),
            np.asarray(model.stops.upper).tolist(),
            strict=True,
        ):
            stops[int(jid)] = (float(lo), float(hi))
    damping: dict[int, float] = {}
    if model.damping is not None:
        for jid, val in zip(
            np.asarray(model.damping.joint_ids).tolist(),
            np.asarray(model.damping.damping).tolist(),
            strict=True,
        ):
            damping[int(jid)] = float(val)
    friction: dict[int, float] = {}
    if model.joint_friction is not None:
        for jid, val in zip(
            np.asarray(model.joint_friction.joint_ids).tolist(),
            np.asarray(model.joint_friction.dry_friction).tolist(),
            strict=True,
        ):
            friction[int(jid)] = float(val)
    armature: dict[int, float] = {}
    if model.armature is not None and model.armature.joint_ids is not None:
        for jid, val in zip(
            np.asarray(model.armature.joint_ids).tolist(),
            np.asarray(model.armature.armature).tolist(),
            strict=True,
        ):
            armature[int(jid)] = float(val)
    vel_limits: dict[int, float] = {}
    if model.velocity_limits is not None:
        for jid, hi in zip(
            np.asarray(model.velocity_limits.joint_ids).tolist(),
            np.asarray(model.velocity_limits.upper_velocity).tolist(),
            strict=True,
        ):
            if math.isfinite(float(hi)):
                vel_limits[int(jid)] = float(hi)
    _extract_multidof_scalar_maps_for_export(model, damping, friction, vel_limits)
    drives = _extract_robot_drives_for_export(model)
    if model.multidof_drives is not None:
        drives.update(_extract_multidof_drives_for_export(model.multidof_drives))
    return {
        "stops": stops,
        "damping": damping,
        "friction": friction,
        "armature": armature,
        "vel_limits": vel_limits,
        "drives": drives,
        "md_limits": model.multidof_limits,
    }


def _broadcast_multidof_envelope_arrays(
    env: JointDrivePerformanceEnvelope | None, count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if env is None:
        return None
    shape = (count, 6)

    def _to_6d(raw: Any) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == count:
            return np.broadcast_to(arr[:, None], shape)
        return np.broadcast_to(arr, shape)

    return (
        _to_6d(env.max_actuator_velocity),
        _to_6d(env.velocity_dependent_resistance),
        _to_6d(env.speed_effort_gradient),
    )


def _envelope_spec_for_dof(
    env_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    row: int,
    dof_idx: int,
    /,
) -> UsdPhysicsDriveEnvelopeSpec | None:
    if env_arrays is None:
        return None
    vmax = float(env_arrays[0][row, dof_idx])
    cr = float(env_arrays[1][row, dof_idx])
    gse = float(env_arrays[2][row, dof_idx])
    if not math.isfinite(vmax) and cr == 0.0 and gse == 0.0:
        return None
    return UsdPhysicsDriveEnvelopeSpec(
        max_actuator_velocity=vmax,
        velocity_dependent_resistance=cr,
        speed_effort_gradient=gse,
    )


def _export_multidof_angular_drives(
    drive_kind: MultiDOFDriveKind,
    ak: np.ndarray,
    ad: np.ndarray,
    af: np.ndarray,
    env_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    row: int,
    out: list[UsdPhysicsJointDriveSpec],
    /,
) -> None:
    match drive_kind:
        case "slerp":
            env3 = _envelope_spec_for_dof(env_arrays, row, 3)
            if (
                float(np.max(ak)) > 0.0
                or float(np.max(ad)) > 0.0
                or bool(np.any(np.isfinite(af)))
                or env3 is not None
            ):
                out.append(
                    UsdPhysicsJointDriveSpec(
                        "slerp",
                        stiffness=float(ak[0]),
                        damping=float(ad[0]),
                        max_force=float(af[0]),
                        performance_envelope=env3,
                    )
                )
        case "swing-twist":
            for label, a_idx in (("twist", 0), ("swing", 1)):
                env_s = _envelope_spec_for_dof(env_arrays, row, 3 + a_idx)
                k_val, d_val, f_val = float(ak[a_idx]), float(ad[a_idx]), float(af[a_idx])
                if (
                    k_val > 0.0
                    or d_val > 0.0
                    or math.isfinite(f_val)
                    or env_s is not None
                ):
                    out.append(
                        UsdPhysicsJointDriveSpec(
                            label,
                            stiffness=k_val,
                            damping=d_val,
                            max_force=f_val,
                            performance_envelope=env_s,
                        )
                    )
        case "axis-independent":
            for a_idx, axis in enumerate(_D6_ROTATION_AXES):
                env_a = _envelope_spec_for_dof(env_arrays, row, 3 + a_idx)
                k_val, d_val, f_val = float(ak[a_idx]), float(ad[a_idx]), float(af[a_idx])
                if (
                    k_val > 0.0
                    or d_val > 0.0
                    or math.isfinite(f_val)
                    or env_a is not None
                ):
                    out.append(
                        UsdPhysicsJointDriveSpec(
                            axis,
                            stiffness=k_val,
                            damping=d_val,
                            max_force=f_val,
                            performance_envelope=env_a,
                        )
                    )
        case _ as unreachable:
            assert_never(unreachable)


def _extract_multidof_drives_for_export(
    plan: MultiDOFJointDrivePlan, /
) -> dict[int, tuple[UsdPhysicsJointDriveSpec, ...]]:
    out: dict[int, tuple[UsdPhysicsJointDriveSpec, ...]] = {}
    jids = np.asarray(plan.joint_ids).tolist()
    lin_k = np.asarray(plan.linear_stiffness, dtype=np.float64)
    lin_d = np.asarray(plan.linear_damping, dtype=np.float64)
    ang_k = np.asarray(plan.angular_stiffness, dtype=np.float64)
    ang_d = np.asarray(plan.angular_damping, dtype=np.float64)
    eff_hi = np.asarray(plan.effort_upper, dtype=np.float64)
    env_arrays = _broadcast_multidof_envelope_arrays(plan.performance_envelope, len(jids))
    for row, jid in enumerate(jids):
        specs: list[UsdPhysicsJointDriveSpec] = []
        for a_idx, axis in enumerate(_D6_TRANSLATION_AXES):
            k_val = float(lin_k[row, a_idx])
            d_val = float(lin_d[row, a_idx])
            f_val = float(eff_hi[row, a_idx])
            env_l = _envelope_spec_for_dof(env_arrays, row, a_idx)
            if k_val > 0.0 or d_val > 0.0 or math.isfinite(f_val) or env_l is not None:
                specs.append(
                    UsdPhysicsJointDriveSpec(
                        axis,
                        stiffness=k_val,
                        damping=d_val,
                        max_force=f_val,
                        performance_envelope=env_l,
                    )
                )
        _export_multidof_angular_drives(
            plan.drive_kind,
            ang_k[row],
            ang_d[row],
            eff_hi[row, 3:],
            env_arrays,
            row,
            specs,
        )
        if specs:
            out[int(jid)] = tuple(specs)
    return out


def _extract_robot_drives_for_export(
    model: NativeRobotModel, /
) -> dict[int, tuple[UsdPhysicsJointDriveSpec, ...]]:
    out: dict[int, tuple[UsdPhysicsJointDriveSpec, ...]] = {}
    if model.drives is None:
        return out
    prismatic_ids = (
        set()
        if model.joints.prismatic is None
        else {int(x) for x in np.asarray(model.joints.prismatic.joint_ids).tolist()}
    )
    env = model.drives.performance_envelope
    env_v = (
        None
        if env is None
        else np.broadcast_to(
            np.asarray(env.max_actuator_velocity), model.drives.joint_ids.shape
        )
    )
    env_cr = (
        None
        if env is None
        else np.broadcast_to(
            np.asarray(env.velocity_dependent_resistance), model.drives.joint_ids.shape
        )
    )
    env_g = (
        None
        if env is None
        else np.broadcast_to(
            np.asarray(env.speed_effort_gradient), model.drives.joint_ids.shape
        )
    )
    for row, jid in enumerate(np.asarray(model.drives.joint_ids).tolist()):
        axis = "linear" if int(jid) in prismatic_ids else "angular"
        env_spec = (
            None
            if env_v is None or env_cr is None or env_g is None
            else UsdPhysicsDriveEnvelopeSpec(
                max_actuator_velocity=float(env_v[row]),
                velocity_dependent_resistance=float(env_cr[row]),
                speed_effort_gradient=float(env_g[row]),
            )
        )
        out[int(jid)] = (
            UsdPhysicsJointDriveSpec(
                axis,
                stiffness=float(np.asarray(model.drives.stiffness)[row]),
                damping=float(np.asarray(model.drives.damping)[row]),
                max_force=float(np.asarray(model.drives.effort_upper)[row]),
                performance_envelope=env_spec,
            ),
        )
    return out


def _iter_model_joint_rows(
    model: NativeRobotModel, /
) -> list[
    tuple[
        int,
        UsdPhysicsJointKind,
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray] | None,
    ]
]:
    rows: list[
        tuple[
            int,
            UsdPhysicsJointKind,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray] | None,
        ]
    ] = []
    pos = np.asarray(model.reference.position, dtype=np.float64)
    unit_x = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    if model.joints.fixed is not None:
        g = model.joints.fixed
        for j, l, r in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            strict=True,
        ):
            rows.append(
                (int(j), "fixed", int(l), int(r), pos[int(l)], pos[int(l)], unit_x, None)
            )
    if model.joints.hinge is not None:
        g = model.joints.hinge
        for j, l, r, a, ax in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            np.asarray(g.reference_anchors),
            np.asarray(g.reference_axes),
            strict=True,
        ):
            rows.append((int(j), "revolute", int(l), int(r), a, a, ax, None))
    if model.joints.prismatic is not None:
        g = model.joints.prismatic
        for j, l, r, a, ax in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            np.asarray(g.reference_anchors),
            np.asarray(g.reference_axes),
            strict=True,
        ):
            rows.append((int(j), "prismatic", int(l), int(r), a, a, ax, None))
    if model.joints.ball is not None:
        g = model.joints.ball
        for j, l, r, a in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            np.asarray(g.reference_anchors),
            strict=True,
        ):
            rows.append((int(j), "spherical", int(l), int(r), a, a, unit_x, None))
    if model.joints.distance is not None:
        g = model.joints.distance
        for j, l, r, la, ra in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            np.asarray(g.reference_left_anchors),
            np.asarray(g.reference_right_anchors),
            strict=True,
        ):
            rows.append((int(j), "distance", int(l), int(r), la, ra, unit_x, None))
    if model.joints.d6 is not None:
        g = model.joints.d6
        for j, l, r, a, f in zip(
            np.asarray(g.joint_ids).tolist(),
            np.asarray(g.left_body_ids).tolist(),
            np.asarray(g.right_body_ids).tolist(),
            np.asarray(g.reference_anchors),
            np.asarray(g.reference_frames),
            strict=True,
        ):
            rows.append(
                (
                    int(j),
                    "d6",
                    int(l),
                    int(r),
                    a,
                    a,
                    unit_x,
                    (g.translation_mask, g.rotation_mode, f),
                )
            )
    return rows


def _local_joint_frames_from_world(
    kind: UsdPhysicsJointKind,
    r0: np.ndarray,
    r1: np.ndarray,
    axis_w: np.ndarray,
    d6_info: tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray] | None,
    /,
) -> tuple[
    tuple[float, float, float, float], tuple[float, float, float, float], UsdPhysicsUpAxis
]:
    if kind == "d6" and d6_info is not None:
        r_j = d6_info[2]
        q0 = _rot_to_quat(r0.T @ r_j)
        q1 = _rot_to_quat(r1.T @ r_j)
        return (
            (float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])),
            (float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])),
            "Z",
        )
    if kind in ("revolute", "prismatic"):
        axis_local = r0.T @ axis_w
        q_align = _align_z_to_vector(axis_local)
        r_j = r0 @ _quat_to_rot(q_align)
        q1 = _rot_to_quat(r1.T @ r_j)
        return (
            q_align,
            (float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])),
            "Z",
        )
    q1 = _rot_to_quat(r1.T @ r0)
    return _IDENTITY_QUAT, (float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])), "X"


def _find_plan_row(joint_ids: Any, jid: int, /) -> int | None:
    for row, item in enumerate(np.asarray(joint_ids).tolist()):
        if int(item) == jid:
            return row
    return None


def _d6_locked_limits(
    d6_info: tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray] | None, /
) -> tuple[dict[str, UsdPhysicsJointLimitSpec], D6RotationMode | None]:
    if d6_info is None:
        return {}, None
    t_mask, r_mode, _ = d6_info
    limits_by_axis: dict[str, UsdPhysicsJointLimitSpec] = {}
    for axis, free in zip(_D6_TRANSLATION_AXES, t_mask, strict=True):
        if not free:
            limits_by_axis[axis] = UsdPhysicsJointLimitSpec(axis, low=1.0, high=-1.0)
    r_free = (
        (False, False, False)
        if r_mode == "none"
        else (False, False, True)
        if r_mode == "axial-1"
        else (True, True, False)
        if r_mode == "euler-2"
        else (True, True, True)
    )
    for axis, free in zip(_D6_ROTATION_AXES, r_free, strict=True):
        if not free:
            limits_by_axis[axis] = UsdPhysicsJointLimitSpec(axis, low=1.0, high=-1.0)
    return limits_by_axis, r_mode


def _apply_d6_limit_plan_row(
    plan: D6JointLimitPlan,
    row: int,
    r_mode: D6RotationMode | None,
    limits_by_axis: dict[str, UsdPhysicsJointLimitSpec],
    /,
) -> tuple[float | None, float | None]:
    lin_lo = np.asarray(plan.linear_lower, dtype=np.float64)[row]
    lin_hi = np.asarray(plan.linear_upper, dtype=np.float64)[row]
    for a_idx, axis in enumerate(_D6_TRANSLATION_AXES):
        lo_v, hi_v = float(lin_lo[a_idx]), float(lin_hi[a_idx])
        if axis not in limits_by_axis and (math.isfinite(lo_v) or math.isfinite(hi_v)):
            limits_by_axis[axis] = UsdPhysicsJointLimitSpec(axis, low=lo_v, high=hi_v)
    tw_lo = float(np.asarray(plan.twist_lower, dtype=np.float64)[row])
    tw_hi = float(np.asarray(plan.twist_upper, dtype=np.float64)[row])
    twist_axis = "rotZ" if r_mode == "axial-1" else "rotX"
    if twist_axis not in limits_by_axis and (
        math.isfinite(tw_lo) or math.isfinite(tw_hi)
    ):
        limits_by_axis[twist_axis] = UsdPhysicsJointLimitSpec(
            twist_axis, low=tw_lo, high=tw_hi
        )
    sy_lo = float(np.asarray(plan.swing_y_lower, dtype=np.float64)[row])
    sy_hi = float(np.asarray(plan.swing_y_upper, dtype=np.float64)[row])
    sz_lo = float(np.asarray(plan.swing_z_lower, dtype=np.float64)[row])
    sz_hi = float(np.asarray(plan.swing_z_upper, dtype=np.float64)[row])
    has_pyr = (
        math.isfinite(sy_lo)
        or math.isfinite(sy_hi)
        or math.isfinite(sz_lo)
        or math.isfinite(sz_hi)
    )
    if has_pyr:
        if "rotY" not in limits_by_axis and (
            math.isfinite(sy_lo) or math.isfinite(sy_hi)
        ):
            limits_by_axis["rotY"] = UsdPhysicsJointLimitSpec(
                "rotY", low=sy_lo, high=sy_hi
            )
        if "rotZ" not in limits_by_axis and (
            math.isfinite(sz_lo) or math.isfinite(sz_hi)
        ):
            limits_by_axis["rotZ"] = UsdPhysicsJointLimitSpec(
                "rotZ", low=sz_lo, high=sz_hi
            )
        return None, None
    sy_cone = float(np.asarray(plan.swing_y_limit, dtype=np.float64)[row])
    sz_cone = float(np.asarray(plan.swing_z_limit, dtype=np.float64)[row])
    cone0 = sy_cone if math.isfinite(sy_cone) and sy_cone > 0.0 else None
    cone1 = sz_cone if math.isfinite(sz_cone) and sz_cone > 0.0 else None
    return cone0, cone1


def _multidof_limits_for_export(
    jid: int,
    d6_info: tuple[tuple[bool, bool, bool], D6RotationMode, np.ndarray] | None,
    md_limits: SwingConeLimitPlan | SwingPyramidLimitPlan | D6JointLimitPlan | None,
    /,
) -> tuple[list[UsdPhysicsJointLimitSpec], float | None, float | None]:
    limits_by_axis, r_mode = _d6_locked_limits(d6_info)
    if md_limits is None:
        return list(limits_by_axis.values()), None, None
    row = _find_plan_row(md_limits.joint_ids, jid)
    if row is None:
        return list(limits_by_axis.values()), None, None
    if isinstance(md_limits, SwingConeLimitPlan):
        c0 = float(np.asarray(md_limits.y_limit, dtype=np.float64)[row])
        c1 = float(np.asarray(md_limits.z_limit, dtype=np.float64)[row])
        return list(limits_by_axis.values()), c0, c1
    if isinstance(md_limits, SwingPyramidLimitPlan):
        sy_lo = float(np.asarray(md_limits.y_lower, dtype=np.float64)[row])
        sy_hi = float(np.asarray(md_limits.y_upper, dtype=np.float64)[row])
        sz_lo = float(np.asarray(md_limits.z_lower, dtype=np.float64)[row])
        sz_hi = float(np.asarray(md_limits.z_upper, dtype=np.float64)[row])
        if "rotY" not in limits_by_axis and (
            math.isfinite(sy_lo) or math.isfinite(sy_hi)
        ):
            limits_by_axis["rotY"] = UsdPhysicsJointLimitSpec(
                "rotY", low=sy_lo, high=sy_hi
            )
        if "rotZ" not in limits_by_axis and (
            math.isfinite(sz_lo) or math.isfinite(sz_hi)
        ):
            limits_by_axis["rotZ"] = UsdPhysicsJointLimitSpec(
                "rotZ", low=sz_lo, high=sz_hi
            )
        return list(limits_by_axis.values()), None, None
    cone0, cone1 = _apply_d6_limit_plan_row(md_limits, row, r_mode, limits_by_axis)
    return list(limits_by_axis.values()), cone0, cone1


def _export_robot_mimics(
    model: NativeRobotModel, joint_path_by_id: Mapping[int, str], /
) -> list[UsdPhysicsMimicSpec]:
    if model.mimics is None:
        return []
    out: list[UsdPhysicsMimicSpec] = []
    f_ids = np.asarray(model.mimics.follower_joint_ids).tolist()
    l_ids = np.asarray(model.mimics.leader_joint_ids).tolist()
    mults = np.asarray(model.mimics.multiplier).tolist()
    offs = np.asarray(model.mimics.offset).tolist()
    freqs = (
        None
        if model.mimics.natural_frequency is None
        else np.asarray(model.mimics.natural_frequency).tolist()
    )
    damps = (
        None
        if model.mimics.damping_ratio is None
        else np.asarray(model.mimics.damping_ratio).tolist()
    )
    for idx in range(len(f_ids)):
        out.append(
            UsdPhysicsMimicSpec(
                joint_path_by_id[int(f_ids[idx])],
                joint_path_by_id[int(l_ids[idx])],
                gearing=-float(mults[idx]),
                offset=-float(offs[idx]),
                natural_frequency=None
                if freqs is None
                else float(freqs[idx]) / (2.0 * math.pi),
                damping_ratio=None if damps is None else float(damps[idx]),
            )
        )
    return out


def _export_robot_fixed_tendons(
    model: NativeRobotModel, joint_path_by_id: Mapping[int, str], /
) -> list[UsdPhysicsFixedTendonSpec]:
    ft = model.fixed_tendons
    if ft is None:
        return []
    jids = np.asarray(ft.joint_ids).tolist()
    coeffs = np.asarray(ft.coefficients).tolist()
    out: list[UsdPhysicsFixedTendonSpec] = []
    for idx, tname in enumerate(ft.tendon_names):
        start, stop = ft.joint_offsets[idx], ft.joint_offsets[idx + 1]
        axes = [
            UsdPhysicsFixedTendonAxisSpec(
                joint_path_by_id[int(jids[k])], gearing=float(coeffs[k])
            )
            for k in range(start, stop)
        ]
        out.append(
            UsdPhysicsFixedTendonSpec(
                tname,
                axes[0].joint_path,
                axes,
                offset=float(np.asarray(ft.offset)[idx]),
                rest_length=float(np.asarray(ft.rest_length)[idx]),
                lower_limit=float(np.asarray(ft.lower_limit)[idx]),
                upper_limit=float(np.asarray(ft.upper_limit)[idx]),
                stiffness=float(np.asarray(ft.stiffness)[idx]),
                damping=float(np.asarray(ft.damping)[idx]),
                limit_stiffness=float(np.asarray(ft.limit_stiffness)[idx]),
                limit_damping=float(np.asarray(ft.limit_damping)[idx]),
            )
        )
    return out


def _export_robot_spatial_tendons(
    model: NativeRobotModel, body_path_by_id: Mapping[int, str], /
) -> list[UsdPhysicsSpatialTendonSpec]:
    st = model.spatial_tendons
    if st is None or model.spatial_tendon_local_positions is None:
        return []
    route = st.route_plan
    local_pos = np.asarray(model.spatial_tendon_local_positions, dtype=np.float64)
    out: list[UsdPhysicsSpatialTendonSpec] = []
    for idx, rname in enumerate(route.route_names):
        start, stop = route.point_offsets[idx], route.point_offsets[idx + 1]
        atts: list[UsdPhysicsSpatialTendonAttachmentSpec] = []
        prev_body: str | None = None
        prev_name: str | None = None
        for local_i, k in enumerate(range(start, stop)):
            bpath = body_path_by_id[int(route.body_ids[k])]
            is_first = local_i == 0
            is_last = k == stop - 1
            role: UsdPhysicsTendonAttachmentRole = (
                "root" if is_first else ("leaf" if is_last else "intermediate")
            )
            aname = rname if is_first else f"{rname}_pt{local_i}"
            p = local_pos[k]
            atts.append(
                UsdPhysicsSpatialTendonAttachmentSpec(
                    aname,
                    role,
                    bpath,
                    local_position=(float(p[0]), float(p[1]), float(p[2])),
                    parent_body_path=prev_body,
                    parent_attachment_name=prev_name,
                )
            )
            prev_body = bpath
            prev_name = aname
        out.append(
            UsdPhysicsSpatialTendonSpec(
                rname,
                atts,
                offset=float(np.asarray(st.offset)[idx]),
                rest_length=float(np.asarray(st.rest_length)[idx]),
                lower_limit=float(np.asarray(st.lower_limit)[idx]),
                upper_limit=float(np.asarray(st.upper_limit)[idx]),
                stiffness=float(np.asarray(st.stiffness)[idx]),
                damping=float(np.asarray(st.damping)[idx]),
                limit_stiffness=float(np.asarray(st.limit_stiffness)[idx]),
                limit_damping=float(np.asarray(st.limit_damping)[idx]),
            )
        )
    return out


@checked
def usd_physics_document_from_robot(
    model: NativeRobotModel,
    /,
    *,
    gravity: Sequence[float] = (0.0, 0.0, -9.81),
    up_axis: UsdPhysicsUpAxis = "Z",
    meters_per_unit: float = 1.0,
    default_prim: str = "World",
) -> UsdPhysicsSceneDocument:
    """Convert a ``NativeRobotModel`` into a canonical ``UsdPhysicsSceneDocument``."""
    parsed_up = parse(up_axis, UsdPhysicsUpAxis, "up_axis")
    g_vec = np.asarray(_vec3_tuple(gravity, "gravity"), dtype=np.float64)
    g_mag = float(np.linalg.norm(g_vec))
    g_dir = (
        _default_gravity_direction(parsed_up)
        if g_mag <= 0.0
        else (
            float(g_vec[0] / g_mag),
            float(g_vec[1] / g_mag),
            float(g_vec[2] / g_mag),
        )
    )
    bodies, body_path_by_id = _robot_bodies_to_specs(model, default_prim)
    materials, colliders = _robot_colliders_to_specs(model, body_path_by_id, default_prim)
    joints, mimics, ftends, stends = _robot_joints_and_laws_to_specs(
        model, body_path_by_id, default_prim
    )
    return UsdPhysicsSceneDocument(
        default_prim=default_prim,
        meters_per_unit=meters_per_unit,
        up_axis=up_axis,
        scene=UsdPhysicsSceneSettings(
            path=f"/{default_prim}/PhysicsScene",
            gravity_direction=g_dir,
            gravity_magnitude=g_mag,
        ),
        materials=materials,
        bodies=bodies,
        colliders=colliders,
        joints=joints,
        mimics=mimics,
        fixed_tendons=ftends,
        spatial_tendons=stends,
    )


def usd_physics_document_from_deformable(
    *,
    tetrahedral_plans: Sequence[tuple[str, XPBDTetrahedralPlan]] = (),
    tetrahedral_skinning: Sequence[tuple[str, TetrahedralSkinningPlan]] = (),
    cloth_plans: Sequence[tuple[str, XPBDShellClothPlan]] = (),
    cloth_skinning: Sequence[tuple[str, SurfaceSkinningPlan]] = (),
    attachments: Sequence[
        tuple[str, str, str | None, UnifiedDeformableAttachmentPlan]
    ] = (),
    element_filter: DeformableElementFilterPlan | None = None,
    body_id_to_path: Mapping[int, str] | None = None,
    gravity: Sequence[float] = (0.0, 0.0, -9.81),
    up_axis: UsdPhysicsUpAxis = "Z",
    meters_per_unit: float = 1.0,
    default_prim: str = "World",
) -> UsdPhysicsSceneDocument:
    """Convert native XPBD/FEM deformable plans into a canonical ``UsdPhysicsSceneDocument``."""
    parsed_up = parse(up_axis, UsdPhysicsUpAxis, "up_axis")
    g_vec = np.asarray(_vec3_tuple(gravity, "gravity"), dtype=np.float64)
    g_mag = float(np.linalg.norm(g_vec))
    g_dir = (
        _default_gravity_direction(parsed_up)
        if g_mag <= 0.0
        else (
            float(g_vec[0] / g_mag),
            float(g_vec[1] / g_mag),
            float(g_vec[2] / g_mag),
        )
    )
    tet_skin_map = dict(tetrahedral_skinning)
    cloth_skin_map = dict(cloth_skinning)
    dmats: list[UsdPhysicsDeformableMaterialSpec] = []
    deforms: list[UsdPhysicsDeformableSpec] = []
    path_by_name: dict[str, str] = {}
    for name, plan in tetrahedral_plans:
        dpath = f"/{default_prim}/Deformables/{name}"
        mpath = f"/{default_prim}/Materials/{name}_Material"
        path_by_name[name] = dpath
        mat = plan.material
        dmats.append(
            UsdPhysicsDeformableMaterialSpec(
                mpath,
                youngs_modulus=float(np.asarray(mat.young_modulus)),
                poissons_ratio=float(np.asarray(mat.poisson_ratio)),
                density=float(np.asarray(mat.density)),
                damping=float(np.asarray(mat.rayleigh_damping)),
            )
        )
        pts = [
            (float(r[0]), float(r[1]), float(r[2]))
            for r in np.asarray(plan.rest_positions)
        ]
        tets = [
            (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
            for r in np.asarray(plan.elements)
        ]
        fixed = [
            int(i)
            for i in np.flatnonzero(np.asarray(plan.fixed_mask, dtype=np.bool_)).tolist()
        ]
        skin = tet_skin_map.get(name)
        s_pts = (
            ()
            if skin is None
            else tuple(
                (float(r[0]), float(r[1]), float(r[2]))
                for r in np.asarray(skin.skinned_rest_positions)
            )
        )
        deforms.append(
            UsdPhysicsDeformableSpec(
                dpath,
                name,
                "volume-tet",
                pts,
                tetrahedra=tets,
                skinned_points=s_pts,
                fixed_vertex_indices=fixed,
                material_path=mpath,
            )
        )
    for name, plan in cloth_plans:
        dpath = f"/{default_prim}/Deformables/{name}"
        mpath = f"/{default_prim}/Materials/{name}_Material"
        path_by_name[name] = dpath
        mat = plan.material
        e_val = float(np.asarray(mat.young_warp))
        nu_val = float(np.asarray(mat.poisson_warp_weft))
        kirchhoff = e_val / (12.0 * (1.0 - nu_val * nu_val))
        b_scale = (
            float(np.asarray(mat.bending_modulus)) / kirchhoff if kirchhoff > 0.0 else 1.0
        )
        dmats.append(
            UsdPhysicsDeformableMaterialSpec(
                mpath,
                youngs_modulus=e_val,
                poissons_ratio=nu_val,
                density=float(np.asarray(mat.density)),
                damping=float(np.asarray(mat.in_plane_damping)),
                thickness=float(np.asarray(mat.thickness)),
                bending_scale=b_scale,
                bending_damping=float(np.asarray(mat.bending_damping)),
            )
        )
        pts = [
            (float(r[0]), float(r[1]), float(r[2]))
            for r in np.asarray(plan.rest_positions)
        ]
        tris = [(int(r[0]), int(r[1]), int(r[2])) for r in np.asarray(plan.triangles)]
        fixed = [
            int(i)
            for i in np.flatnonzero(np.asarray(plan.fixed_mask, dtype=np.bool_)).tolist()
        ]
        skin = cloth_skin_map.get(name)
        s_pts = (
            ()
            if skin is None
            else tuple(
                (float(r[0]), float(r[1]), float(r[2]))
                for r in np.asarray(skin.skinned_rest_positions)
            )
        )
        deforms.append(
            UsdPhysicsDeformableSpec(
                dpath,
                name,
                "surface-cloth",
                pts,
                triangles=tris,
                skinned_points=s_pts,
                fixed_vertex_indices=fixed,
                material_path=mpath,
                self_collision=plan.enable_self_collision,
                contact_thickness=plan.contact_thickness,
            )
        )
    att_specs = _export_unified_attachments(attachments, path_by_name, default_prim)
    filt_specs = _export_element_filters(element_filter, body_id_to_path, default_prim)
    return UsdPhysicsSceneDocument(
        default_prim=default_prim,
        meters_per_unit=meters_per_unit,
        up_axis=up_axis,
        scene=UsdPhysicsSceneSettings(
            path=f"/{default_prim}/PhysicsScene",
            gravity_direction=g_dir,
            gravity_magnitude=g_mag,
        ),
        deformable_materials=dmats,
        deformables=deforms,
        attachments=att_specs,
        element_filters=filt_specs,
    )


def _export_unified_attachments(
    attachments: Sequence[tuple[str, str, str | None, UnifiedDeformableAttachmentPlan]],
    path_by_name: Mapping[str, str],
    default_prim: str,
    /,
) -> list[UsdPhysicsAttachmentSpec]:
    out: list[UsdPhysicsAttachmentSpec] = []
    for name, src0_key, src1_key, plan in attachments:
        src0 = path_by_name.get(src0_key, src0_key)
        src1 = None if src1_key is None else path_by_name.get(src1_key, src1_key)
        kind = _attachment_kind_from_anchors(plan.left.kind, plan.right.kind)
        idx0 = [int(v) for v in np.asarray(plan.left.element_indices).tolist()]
        c0 = _anchor_coords_for_export(plan.left)
        idx1 = (
            []
            if plan.right.kind in ("world", "rigid-body", "articulation-link")
            else [int(v) for v in np.asarray(plan.right.element_indices).tolist()]
        )
        c1 = _anchor_coords_for_export(plan.right)
        comp = float(np.mean(np.asarray(plan.compliance, dtype=np.float64)))
        out.append(
            UsdPhysicsAttachmentSpec(
                f"/{default_prim}/Attachments/{name}",
                name,
                kind,
                src0,
                src1,
                indices0=idx0,
                coords0=c0,
                indices1=idx1,
                coords1=c1,
                compliance=comp,
            )
        )
    return out


def _attachment_kind_from_anchors(
    left_kind: str, right_kind: str, /
) -> UsdPhysicsAttachmentKind:
    if left_kind == "vertex" and right_kind == "tetrahedron-barycentric":
        return "vtx-tet"
    if left_kind == "vertex" and right_kind == "triangle-barycentric":
        return "vtx-tri"
    if left_kind == "vertex" and right_kind == "vertex":
        return "vtx-vtx"
    if left_kind == "vertex":
        return "vtx-xform"
    if left_kind == "tetrahedron-barycentric":
        return "tet-xform"
    return "tri-xform"


def _anchor_coords_for_export(
    anchor: DeformableAttachmentAnchorSpec, /
) -> list[tuple[float, ...]]:
    if anchor.kind in ("world", "rigid-body", "articulation-link"):
        return [
            (float(r[0]), float(r[1]), float(r[2]))
            for r in np.asarray(anchor.local_coordinates, dtype=np.float64)
        ]
    if anchor.kind == "tetrahedron-barycentric":
        return [
            (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
            for r in np.asarray(anchor.barycentric_weights, dtype=np.float64)
        ]
    if anchor.kind == "triangle-barycentric":
        return [
            (float(r[0]), float(r[1]), float(r[2]))
            for r in np.asarray(anchor.barycentric_weights, dtype=np.float64)
        ]
    return []


def _export_element_filters(
    element_filter: DeformableElementFilterPlan | None,
    body_id_to_path: Mapping[int, str] | None,
    default_prim: str,
    /,
) -> list[UsdPhysicsElementFilterSpec]:
    if element_filter is None:
        return []
    id_map = {} if body_id_to_path is None else dict(body_id_to_path)
    out: list[UsdPhysicsElementFilterSpec] = []
    for idx, rule in enumerate(element_filter.rules):
        b0 = (
            ""
            if rule.left_kind == "all"
            else id_map.get(
                rule.left_body_id, f"/{default_prim}/Body_{rule.left_body_id}"
            )
        )
        b1 = (
            ""
            if rule.right_kind == "all"
            else id_map.get(
                rule.right_body_id, f"/{default_prim}/Body_{rule.right_body_id}"
            )
        )
        idx0 = (
            ()
            if rule.left_kind in ("body", "all")
            else tuple(int(v) for v in np.asarray(rule.left_indices).tolist())
        )
        idx1 = (
            ()
            if rule.right_kind in ("body", "all")
            else tuple(int(v) for v in np.asarray(rule.right_indices).tolist())
        )
        out.append(
            UsdPhysicsElementFilterSpec(
                f"/{default_prim}/Filters/Filter_{idx}",
                b0,
                rule.left_kind,
                b1,
                rule.right_kind,
                indices0=idx0,
                indices1=idx1,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Section 12: Explicit public exports.
# ---------------------------------------------------------------------------

__all__ = [
    "DEFAULT_USD_PHYSICS_LIMITS",
    "USD_PXR_BACKEND_CAPABILITIES",
    "UsdPhysicsAdapterError",
    "UsdPhysicsAttachmentKind",
    "UsdPhysicsAttachmentSpec",
    "UsdPhysicsBodySpec",
    "UsdPhysicsColliderKind",
    "UsdPhysicsColliderSpec",
    "UsdPhysicsDeformableAdaptation",
    "UsdPhysicsDeformableKind",
    "UsdPhysicsDeformableMaterialSpec",
    "UsdPhysicsDeformableSpec",
    "UsdPhysicsDriveEnvelopeSpec",
    "UsdPhysicsDriveType",
    "UsdPhysicsElementFilterSpec",
    "UsdPhysicsFixedTendonAxisSpec",
    "UsdPhysicsFixedTendonSpec",
    "UsdPhysicsFormatKind",
    "UsdPhysicsJointDriveSpec",
    "UsdPhysicsJointKind",
    "UsdPhysicsJointLimitSpec",
    "UsdPhysicsJointSpec",
    "UsdPhysicsMaterialSpec",
    "UsdPhysicsMeshCollisionPolicy",
    "UsdPhysicsMimicSpec",
    "UsdPhysicsPolicy",
    "UsdPhysicsReadResult",
    "UsdPhysicsSceneDocument",
    "UsdPhysicsSceneSettings",
    "UsdPhysicsSdfCollisionSpec",
    "UsdPhysicsSourceEvidence",
    "UsdPhysicsSpatialTendonAttachmentSpec",
    "UsdPhysicsSpatialTendonSpec",
    "UsdPhysicsTendonAttachmentRole",
    "UsdPhysicsUpAxis",
    "UsdPhysicsWriteResult",
    "adapt_usd_physics_deformable",
    "adapt_usd_physics_robot",
    "read_usd_physics",
    "usd_physics_document_from_deformable",
    "usd_physics_document_from_robot",
    "usd_pxr_availability",
    "write_usd_physics",
]
