#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Source-neutral executable native robot model.

`NativeRobotModel` is the single model authority consumed by native robot
execution, whether it was constructed directly or produced by a source adapter.
It composes the existing native owners rather than redefining their physics:
particle masses, COM-centered rigid-body inertias, the rigid-joint graph, the
reduced articulation (fixed-base, floating-base, or multi-root forest) and its
zero-configuration reference, plus the stateless joint motor, implicit drive,
viscous damping, armature, dry friction, mimic, closed-loop, unilateral stop,
velocity-limit, and collision declarations owned by their substrates.

Body, joint, frame, actuator, and collision-primitive identities are explicit
sorted-name maps; numerical arrays are ordered by those identities, never by
source position. A direct model carries no adapter report. A source adapter
returns `RobotAdaptation`, which pairs the same model type with its genuine
`AdapterReport` and source evidence.

Each articulation root must be an active physical body (fixed or free) with its
own declared positive mass properties. A massless world anchor is refused
rather than given an invented mass: the reduced owners represent each root as a
physical body.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, Generic, Literal, NamedTuple, Protocol, TypeVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._physical import DimensionalScaleContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._articulated_geometry import (
    ArticulatedCollisionGeometry,
    ArticulatedPrimitiveKind,
)
from ...discretization.particle._articulated_kinematics import ArticulationRootMotion
from ...discretization.particle._articulated_mass import (
    ArticulatedMassPolicy,
    prepare_articulated_mass,
    PreparedArticulatedMass,
)
from ...discretization.particle._core import ParticleDiscretization, ParticleSetPlan
from ...discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from ...discretization.particle._reduced_dynamics import (
    reduced_bias_terms,
    reduced_energy,
    reduced_forward_dynamics,
    reduced_inverse_dynamics,
    reduced_mass_matrix,
    ReducedBiasTermsResult,
    ReducedEnergyResult,
    ReducedForwardDynamicsResult,
    ReducedInverseDynamicsResult,
    ReducedMassMatrixResult,
)
from ...discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodyLoad,
    RigidBodySetPlan,
)
from ...discretization.particle._rigid_joint_coordinates import (
    PreparedLiftedJointCoordinates,
)
from ...discretization.particle._rigid_joint_laws import (
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointFrictionPlan,
    PreparedImplicitJointDrives,
    PreparedJointArmature,
    PreparedJointFriction,
    PreparedScalarJointDamping,
    PreparedScalarJointMotors,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from ...discretization.particle._rigid_joints import (
    BallJointSetPlan,
    D6JointSetPlan,
    D6RotationMode,
    FixedJointSetPlan,
    HingeJointSetPlan,
    MimicJointCouplingPlan,
    PreparedRigidJointGraph,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)
from ...discretization.particle._rigid_unilateral import (
    JointVelocityLimitPlan,
    PreparedJointVelocityLimits,
    PreparedReducedJointStops,
    ReducedJointStopPlan,
)
from ...interchange._report import AdapterReport
from ...typing import checked, ConvertibleToArray, parse


type RobotContactLaw = Literal["inelastic-coulomb-hard-contact"]

_UNIT_TOLERANCE = 1.0e-12
_STANDARD_GRAVITY_M_S2 = 9.80665
_IDENTITY_QUATERNION = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64)


class RobotNameIDMap(StrictModule, NonTrainableState):
    """Deterministic bijection between sorted names and signed 64-bit IDs.

    The ID of a name is its rank in lexicographic order, so permuting source
    declarations never changes an identity.
    """

    names: tuple[str, ...] = eqx.field(static=True)
    ids: tuple[int, ...] = eqx.field(static=True)
    mapping_id: str = eqx.field(static=True)

    def __init__(self, names: Sequence[str], /) -> None:
        names_ = tuple(str(name) for name in names)
        if (
            any(not name for name in names_)
            or tuple(sorted(names_)) != names_
            or len(set(names_)) != len(names_)
        ):
            raise ValueError("Robot name maps require unique, non-empty, sorted names.")
        ids_host = np.arange(len(names_), dtype=np.int64)
        self.names = names_
        self.ids = tuple(int(identifier) for identifier in ids_host)
        self.mapping_id = canonical_fingerprint(
            {
                "kind": "robot-name-id-map",
                "entries": [
                    [name, int(identifier)] for name, identifier in zip(names_, ids_host)
                ],
                "integer_dtype": "int64",
            }
        )

    @property
    def count(self) -> int:
        return len(self.names)

    @property
    def name_to_id(self) -> tuple[tuple[str, np.int64], ...]:
        return tuple(
            (name, np.int64(self.ids[index])) for index, name in enumerate(self.names)
        )

    @property
    def id_to_name(self) -> tuple[tuple[np.int64, str], ...]:
        return tuple((identifier, name) for name, identifier in self.name_to_id)

    def id_for_name(self, name: str, /) -> np.int64:
        name_ = str(name)
        if name_ not in self.names:
            raise KeyError(name_)
        return np.int64(np.asarray(self.ids, dtype=np.int64)[self.names.index(name_)])

    def name_for_id(self, identifier: int, /) -> str:
        identifier_ = int(identifier)
        if identifier_ < 0 or identifier_ >= len(self.names):
            raise KeyError(identifier_)
        return self.names[identifier_]


class AbstractRobotSourceEvidence(StrictModule, NonTrainableState):
    """Format-specific evidence retained beside an adapted native model."""

    source_id: eqx.AbstractVar[str]
    target_id: eqx.AbstractVar[str]
    evidence_id: eqx.AbstractVar[str]
    loss_paths: eqx.AbstractVar[tuple[str, ...]]


def _host_vector(
    value: ArrayLike, count: int, name: str, /, *, integer: bool = False
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (count,):
        raise ValueError(f"{name} must have shape ({count},).")
    if integer:
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"{name} must contain integers.")
        return array.astype(np.int64, copy=False)
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return array


def _host_points(value: ArrayLike, count: int, width: int, name: str, /) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (count, width):
        raise ValueError(f"{name} must have shape ({count}, {width}).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite.")
    return array


def _body_pairs(value: ArrayLike, name: str, /) -> np.ndarray:
    array = np.asarray(value)
    if array.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if (
        array.ndim != 2
        or array.shape[1] != 2
        or not np.issubdtype(array.dtype, np.integer)
    ):
        raise TypeError(f"{name} must be an integer array of shape (E, 2).")
    canonical = np.sort(array.astype(np.int64), axis=1)
    if np.any(canonical[:, 0] == canonical[:, 1]):
        raise ValueError(f"{name} cannot pair a body with itself.")
    unique = np.unique(canonical, axis=0)
    if unique.shape[0] != canonical.shape[0]:
        raise ValueError(f"{name} must not repeat a pair.")
    return unique


class RobotFramePlan(StrictModule, NonTrainableState):
    """Named source frames rigidly attached to native COM-centered bodies.

    ``translation`` is the frame origin and ``orientation`` the scalar-first
    unit quaternion of the frame axes, both expressed in the body's COM frame,
    so a source link frame offset from its center of mass is retained exactly.
    """

    names: RobotNameIDMap
    body_ids: Array
    translation: Array
    orientation: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        names: RobotNameIDMap,
        body_ids: ArrayLike,
        translation: ArrayLike,
        orientation: ArrayLike,
        /,
    ) -> None:
        if not isinstance(names, RobotNameIDMap):
            raise TypeError("names must be a RobotNameIDMap.")
        count = names.count
        bodies = _host_vector(body_ids, count, "body_ids", integer=True)
        offset = _host_points(translation, count, 3, "translation")
        rotation = _host_points(orientation, count, 4, "orientation")
        if count and np.any(
            np.abs(np.linalg.norm(rotation, axis=-1) - 1.0) > _UNIT_TOLERANCE
        ):
            raise ValueError("Frame orientations must be unit quaternions.")
        self.names = names
        self.body_ids = jnp.asarray(bodies)
        self.translation = jnp.asarray(offset)
        self.orientation = jnp.asarray(rotation)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "robot-frame-plan",
                "names": names.mapping_id,
                "values": array_tree_fingerprint(
                    {
                        "body_ids": bodies,
                        "translation": offset,
                        "orientation": rotation,
                    }
                ),
            }
        )

    @property
    def count(self) -> int:
        return self.names.count

    def local_transforms(self, /) -> Array:
        """Body-to-frame homogeneous transforms in name-ID order."""

        rotation = quaternion_rotation_matrix(self.orientation)
        upper = jnp.concatenate((rotation, self.translation[..., None]), axis=-1)
        bottom = jnp.broadcast_to(
            jnp.asarray([0.0, 0.0, 0.0, 1.0], dtype=upper.dtype),
            (self.count, 1, 4),
        )
        return jnp.concatenate((upper, bottom), axis=-2)


class RobotContactMaterialTable(StrictModule, NonTrainableState):
    """Explicit isotropic Coulomb coefficients for unordered material pairs.

    No mixing rule is implied: every material pair that can meet must have its
    own entry with ``0 <= dynamic_friction <= static_friction``.
    """

    material_pairs: Array
    static_friction: Array
    dynamic_friction: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        material_pairs: ArrayLike,
        static_friction: ArrayLike,
        dynamic_friction: ArrayLike,
        /,
    ) -> None:
        pairs = np.asarray(material_pairs)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not np.issubdtype(pairs.dtype, np.integer)
        ):
            raise TypeError("material_pairs must be an integer array of shape (M, 2).")
        canonical = np.sort(pairs.astype(np.int64), axis=1)
        count = canonical.shape[0]
        static = _host_vector(static_friction, count, "static_friction")
        dynamic = _host_vector(dynamic_friction, count, "dynamic_friction")
        if np.any(dynamic < 0.0) or np.any(dynamic > static):
            raise ValueError(
                "Friction coefficients require 0 <= dynamic_friction <= static_friction."
            )
        order = np.lexsort((canonical[:, 1], canonical[:, 0]))
        canonical = canonical[order]
        if count > 1 and np.any(np.all(canonical[1:] == canonical[:-1], axis=1)):
            raise ValueError("material_pairs must not repeat an unordered pair.")
        static = static[order]
        dynamic = dynamic[order]
        self.material_pairs = jnp.asarray(canonical)
        self.static_friction = jnp.asarray(static)
        self.dynamic_friction = jnp.asarray(dynamic)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "robot-contact-material-table",
                "values": array_tree_fingerprint(
                    {
                        "material_pairs": canonical,
                        "static_friction": static,
                        "dynamic_friction": dynamic,
                    }
                ),
            }
        )

    def entry(self, first: int, second: int, /) -> int:
        """Return the row of an unordered material pair or raise `KeyError`."""

        key = tuple(sorted((int(first), int(second))))
        pairs = np.asarray(self.material_pairs)
        matches = np.flatnonzero((pairs[:, 0] == key[0]) & (pairs[:, 1] == key[1]))
        if matches.size != 1:
            raise KeyError(key)
        return int(matches[0])


class RobotCollisionGeometryPlan(StrictModule, NonTrainableState):
    """Body-attached spheres/capsules and static planes with explicit materials.

    Primitive points are in the owning body's COM frame. A sphere has
    ``local_first == local_second``; a capsule is the swept sphere of the
    segment ``local_first -> local_second``, whose body-attached endpoint order
    defines its axial orientation. Planes are ``{x : n . x = offset}`` in world
    coordinates with free space on ``n . x > offset``. Radii are positive
    physical radii. Same-body pairs, pairs between geometry attached to the
    fixed root, and listed ``excluded_body_pairs`` never form candidates. The
    contact law is the native position-level inelastic hard-contact law with
    isotropic static/dynamic Coulomb friction from ``materials``; it is a native
    declaration, not an equivalent of any provider's regularized contact.
    """

    names: RobotNameIDMap
    body_ids: Array
    local_first: Array
    local_second: Array
    radii: Array
    material_ids: Array
    plane_names: RobotNameIDMap
    plane_normals: Array
    plane_offsets: Array
    plane_material_ids: Array
    excluded_body_pairs: Array
    materials: RobotContactMaterialTable
    kinds: tuple[ArticulatedPrimitiveKind, ...] = eqx.field(static=True)
    contact_law: RobotContactLaw = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        names: RobotNameIDMap,
        kinds: Sequence[ArticulatedPrimitiveKind],
        body_ids: ArrayLike,
        local_first: ArrayLike,
        local_second: ArrayLike,
        radii: ArrayLike,
        material_ids: ArrayLike,
        /,
        *,
        materials: RobotContactMaterialTable,
        plane_names: RobotNameIDMap | None = None,
        plane_normals: ArrayLike | None = None,
        plane_offsets: ArrayLike | None = None,
        plane_material_ids: ArrayLike | None = None,
        excluded_body_pairs: ArrayLike | None = None,
        contact_law: RobotContactLaw = "inelastic-coulomb-hard-contact",
    ) -> None:
        planes = RobotNameIDMap(()) if plane_names is None else plane_names
        if not isinstance(names, RobotNameIDMap) or not isinstance(
            planes, RobotNameIDMap
        ):
            raise TypeError("names and plane_names must be RobotNameIDMap values.")
        if not isinstance(materials, RobotContactMaterialTable):
            raise TypeError("materials must be a RobotContactMaterialTable.")
        law = parse(contact_law, RobotContactLaw, "contact_law")
        count = names.count
        if count == 0:
            raise ValueError(
                "Collision geometry requires at least one body-attached primitive; "
                "static planes alone have no admissible contact pair."
            )
        kinds_ = tuple(ArticulatedPrimitiveKind(kind) for kind in kinds)
        if len(kinds_) != count:
            raise ValueError("kinds must contain one primitive kind per name.")
        bodies = _host_vector(body_ids, count, "body_ids", integer=True)
        first = _host_points(local_first, count, 3, "local_first")
        second = _host_points(local_second, count, 3, "local_second")
        radius = _host_vector(radii, count, "radii")
        materials_ = _host_vector(material_ids, count, "material_ids", integer=True)
        if np.any(radius <= 0.0):
            raise ValueError("Collision radii must be positive physical radii.")
        length = np.linalg.norm(second - first, axis=-1)
        for index, kind in enumerate(kinds_):
            match kind:
                case ArticulatedPrimitiveKind.SPHERE:
                    if np.any(first[index] != second[index]):
                        raise ValueError(
                            f"Sphere {names.names[index]!r} must have equal endpoints."
                        )
                case ArticulatedPrimitiveKind.CAPSULE:
                    if not length[index] > 0.0:
                        raise ValueError(
                            f"Capsule {names.names[index]!r} must have distinct "
                            "endpoints."
                        )
                case unsupported:
                    assert_never(unsupported)
        plane_count = planes.count
        normals = _host_points(
            np.zeros((0, 3)) if plane_normals is None else plane_normals,
            plane_count,
            3,
            "plane_normals",
        )
        offsets = _host_vector(
            np.zeros((0,)) if plane_offsets is None else plane_offsets,
            plane_count,
            "plane_offsets",
        )
        plane_materials = _host_vector(
            np.zeros((0,), dtype=np.int64)
            if plane_material_ids is None
            else plane_material_ids,
            plane_count,
            "plane_material_ids",
            integer=True,
        )
        if plane_count and np.any(
            np.abs(np.linalg.norm(normals, axis=-1) - 1.0) > _UNIT_TOLERANCE
        ):
            raise ValueError("Plane normals must be unit vectors.")
        excluded = _body_pairs(
            np.zeros((0, 2), dtype=np.int64)
            if excluded_body_pairs is None
            else excluded_body_pairs,
            "excluded_body_pairs",
        )
        # Coverage is checked over distinct material IDs, never geometry pairs:
        # host work is O(distinct materials^2) and nothing pairwise is retained.
        declared = {
            (int(first), int(second))
            for first, second in np.asarray(materials.material_pairs).tolist()
        }
        primitive_materials = np.unique(materials_).tolist()
        partners = sorted(
            set(primitive_materials) | set(np.unique(plane_materials).tolist())
        )
        for left in primitive_materials:
            for right in partners:
                if (min(left, right), max(left, right)) not in declared:
                    raise ValueError(
                        "The contact material table has no entry for materials "
                        f"{left} and {right}."
                    )
        self.names = names
        self.body_ids = jnp.asarray(bodies)
        self.local_first = jnp.asarray(first)
        self.local_second = jnp.asarray(second)
        self.radii = jnp.asarray(radius)
        self.material_ids = jnp.asarray(materials_)
        self.plane_names = planes
        self.plane_normals = jnp.asarray(normals)
        self.plane_offsets = jnp.asarray(offsets)
        self.plane_material_ids = jnp.asarray(plane_materials)
        self.excluded_body_pairs = jnp.asarray(excluded)
        self.materials = materials
        self.kinds = kinds_
        self.contact_law = law
        self.plan_id = canonical_fingerprint(
            {
                "kind": "robot-collision-geometry-plan",
                "names": names.mapping_id,
                "plane_names": planes.mapping_id,
                "kinds": [int(kind) for kind in kinds_],
                "contact_law": law,
                "materials": materials.plan_id,
                "values": array_tree_fingerprint(
                    {
                        "body_ids": bodies,
                        "local_first": first,
                        "local_second": second,
                        "radii": radius,
                        "material_ids": materials_,
                        "plane_normals": normals,
                        "plane_offsets": offsets,
                        "plane_material_ids": plane_materials,
                        "excluded_body_pairs": excluded,
                    }
                ),
            }
        )

    @property
    def count(self) -> int:
        return self.names.count

    @property
    def plane_count(self) -> int:
        return self.plane_names.count

    def prepare(
        self, articulation: PreparedReducedArticulation, /
    ) -> ArticulatedCollisionGeometry:
        """Bind the declaration to articulated forward kinematics."""

        return ArticulatedCollisionGeometry(
            articulation,
            primitive_ids=np.asarray(self.names.ids, dtype=np.int64),
            primitive_body_ids=np.asarray(self.body_ids, dtype=np.int64),
            primitive_kinds=self.kinds,
            local_first=self.local_first,
            local_second=self.local_second,
            radii=self.radii,
            plane_ids=np.asarray(self.plane_names.ids, dtype=np.int64),
            plane_normals=self.plane_normals,
            plane_offsets=self.plane_offsets,
            excluded_body_pairs=self.excluded_body_pairs,
            primitive_material_ids=self.material_ids,
            plane_material_ids=self.plane_material_ids,
        )


class NativeRobotModelManifest(StrictModule, NonTrainableState):
    """Counts, executed capabilities, and component identities of one model."""

    body_count: int = eqx.field(static=True)
    joint_count: int = eqx.field(static=True)
    hinge_count: int = eqx.field(static=True)
    prismatic_count: int = eqx.field(static=True)
    fixed_count: int = eqx.field(static=True)
    frame_count: int = eqx.field(static=True)
    actuator_count: int = eqx.field(static=True)
    damped_joint_count: int = eqx.field(static=True)
    stopped_joint_count: int = eqx.field(static=True)
    primitive_count: int = eqx.field(static=True)
    plane_count: int = eqx.field(static=True)
    root_count: int = eqx.field(static=True)
    ball_count: int = eqx.field(static=True)
    d6_count: int = eqx.field(static=True)
    loop_joint_count: int = eqx.field(static=True)
    mimic_count: int = eqx.field(static=True)
    armature_count: int = eqx.field(static=True)
    drive_count: int = eqx.field(static=True)
    friction_joint_count: int = eqx.field(static=True)
    velocity_limit_count: int = eqx.field(static=True)
    capabilities: tuple[str, ...] = eqx.field(static=True)
    components: tuple[tuple[str, str], ...] = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        counts: Sequence[int],
        capabilities: Sequence[str],
        components: Sequence[tuple[str, str]],
        /,
        *,
        root_count: int = 1,
        ball_count: int = 0,
        d6_count: int = 0,
        loop_joint_count: int = 0,
        mimic_count: int = 0,
        armature_count: int = 0,
        drive_count: int = 0,
        friction_joint_count: int = 0,
        velocity_limit_count: int = 0,
    ) -> None:
        values = tuple(int(value) for value in counts)
        if len(values) != 11 or any(value < 0 for value in values):
            raise ValueError("Native robot manifests require eleven nonnegative counts.")
        extended = (
            int(root_count),
            int(ball_count),
            int(d6_count),
            int(loop_joint_count),
            int(mimic_count),
            int(armature_count),
            int(drive_count),
            int(friction_joint_count),
            int(velocity_limit_count),
        )
        if extended[0] < 1 or any(value < 0 for value in extended[1:]):
            raise ValueError("Extended native robot manifest counts are invalid.")
        capabilities_ = tuple(sorted(str(item) for item in capabilities))
        components_ = tuple(
            sorted((str(name), str(identity)) for name, identity in components)
        )
        (
            self.body_count,
            self.joint_count,
            self.hinge_count,
            self.prismatic_count,
            self.fixed_count,
            self.frame_count,
            self.actuator_count,
            self.damped_joint_count,
            self.stopped_joint_count,
            self.primitive_count,
            self.plane_count,
        ) = values
        (
            self.root_count,
            self.ball_count,
            self.d6_count,
            self.loop_joint_count,
            self.mimic_count,
            self.armature_count,
            self.drive_count,
            self.friction_joint_count,
            self.velocity_limit_count,
        ) = extended
        self.capabilities = capabilities_
        self.components = components_
        self.model_id = canonical_fingerprint(
            {
                "kind": "native-robot-model",
                "counts": list(values),
                "extended_counts": list(extended),
                "capabilities": list(capabilities_),
                "components": [list(item) for item in components_],
            }
        )


class _GraphJointSets(NamedTuple):
    fixed: set[int]
    hinge: set[int]
    prismatic: set[int]
    ball: set[int]
    d6: set[int]
    distance: set[int]

    @property
    def all_ids(self) -> set[int]:
        return (
            self.fixed | self.hinge | self.prismatic | self.ball | self.d6 | self.distance
        )

    @property
    def scalar_ids(self) -> set[int]:
        return self.hinge | self.prismatic

    @property
    def nonfixed_ids(self) -> set[int]:
        return self.hinge | self.prismatic | self.ball | self.d6


def _graph_joint_sets(joints: RigidJointGraphPlan, /) -> _GraphJointSets:
    groups = (
        joints.fixed,
        joints.hinge,
        joints.prismatic,
        joints.ball,
        joints.d6,
        joints.distance,
    )
    sets = tuple(
        set() if group is None else {int(item) for item in np.asarray(group.joint_ids)}
        for group in groups
    )
    return _GraphJointSets(*sets)


def _require_scalar_joints(name: str, joint_ids: Array, scalar: set[int], /) -> None:
    requested = {int(item) for item in np.asarray(joint_ids)}
    if not requested <= scalar:
        raise ValueError(
            f"{name} must reference hinge or prismatic joints: "
            f"{sorted(requested - scalar)!r}."
        )


def _require_nonfixed_joints(name: str, joint_ids: Array, nonfixed: set[int], /) -> None:
    requested = {int(item) for item in np.asarray(joint_ids)}
    if not requested <= nonfixed:
        raise ValueError(
            f"{name} must reference non-fixed tree joints: "
            f"{sorted(requested - nonfixed)!r}."
        )


def _require_bodies(name: str, body_ids: Array, bodies: set[int], /) -> None:
    requested = {int(item) for item in np.asarray(body_ids).reshape((-1,))}
    if not requested <= bodies:
        raise ValueError(
            f"{name} reference unknown body IDs {sorted(requested - bodies)!r}."
        )


def _validate_model_bodies(
    particles: ParticleSetPlan,
    bodies: RigidBodySetPlan,
    reference: RigidBodyKinematics,
    body_names: RobotNameIDMap,
    /,
) -> set[int]:
    body_ids = np.asarray(particles.particle_ids, dtype=np.int64)
    if body_ids.tolist() != list(body_names.ids):
        raise ValueError("Particle IDs must equal the body-name IDs in order.")
    count = body_names.count
    if (
        np.asarray(bodies.material_ids).shape != (count,)
        or reference.position.shape != (count, 3)
        or reference.velocity.shape != (count, 3)
        or reference.orientation.shape != (count, 4)
        or reference.angular_velocity.shape != (count, 3)
    ):
        raise ValueError("Body plans and reference kinematics must share capacity.")
    if particles.ambient_dimension != 3:
        raise ValueError("Native robot models are three-dimensional.")
    return set(body_names.ids)


def _validate_model_roots(
    particles: ParticleSetPlan,
    bodies: RigidBodySetPlan,
    articulation: ReducedArticulationPlan,
    body_names: RobotNameIDMap,
    body_set: set[int],
    /,
) -> None:
    fixed_mask = np.asarray(bodies.fixed_mask, dtype=np.bool_)
    masses = np.asarray(particles.masses, dtype=np.float64)
    active_mask = np.asarray(particles.active_mask, dtype=np.bool_)
    for root_id, motion in zip(
        articulation.root_body_ids, articulation.root_motions, strict=True
    ):
        if root_id not in body_set:
            raise ValueError("The articulation root is not a declared body.")
        root_index = body_names.ids.index(root_id)
        if not bool(active_mask[root_index]) or not float(masses[root_index]) > 0.0:
            raise ValueError(
                "A massless world anchor is not a supported native root; declare "
                "a physical base link with its own mass properties."
            )
        match motion:
            case "fixed":
                if not bool(fixed_mask[root_index]):
                    raise ValueError("A fixed articulation root must be a fixed body.")
            case "free":
                if bool(fixed_mask[root_index]):
                    raise ValueError("A free articulation root must not be a fixed body.")
            case unknown:
                assert_never(unknown)


def _validate_model_joints(
    joints: RigidJointGraphPlan,
    articulation: ReducedArticulationPlan,
    joint_names: RobotNameIDMap,
    loop_joints: RigidJointGraphPlan | None,
    /,
) -> tuple[_GraphJointSets, set[int], set[int]]:
    graph_sets = _graph_joint_sets(joints)
    graph_joints = graph_sets.all_ids
    if sorted(graph_joints) != list(joint_names.ids):
        raise ValueError("Joint-graph IDs must equal the joint-name IDs.")
    tree_ids = {int(item) for item in np.asarray(articulation.joint_ids)}
    loop_ids = set(articulation.loop_joint_ids)
    if tree_ids | loop_ids != graph_joints:
        raise ValueError(
            "The articulation tree edges and loop_joint_ids must cover every joint-graph edge."
        )
    if tree_ids & graph_sets.distance:
        raise ValueError("Distance joints are admitted only as closed-loop edges.")
    if loop_joints is not None:
        declared_loops = _graph_joint_sets(loop_joints).all_ids
        if declared_loops != loop_ids:
            raise ValueError("loop_joints IDs must match articulation.loop_joint_ids.")
    return graph_sets, tree_ids, loop_ids


def _validate_optional_plans(
    *,
    actuators: RobotNameIDMap,
    motors: ScalarJointMotorPlan | None,
    damping: ScalarJointDampingPlan | None,
    stops: ReducedJointStopPlan | None,
    frames: RobotFramePlan,
    collision: RobotCollisionGeometryPlan | None,
    mimics: MimicJointCouplingPlan | None,
    armature: JointArmaturePlan | None,
    drives: ImplicitJointDrivePlan | None,
    joint_friction: JointFrictionPlan | None,
    velocity_limits: JointVelocityLimitPlan | None,
    scalar_tree: set[int],
    nonfixed_tree: set[int],
    body_set: set[int],
) -> None:
    if (motors is None) != (actuators.count == 0):
        raise ValueError("motors and non-empty actuator_names must be supplied together.")
    if motors is not None:
        if motors.count != actuators.count:
            raise ValueError("motors must have one row per actuator name.")
        _require_scalar_joints("motors", motors.joint_ids, scalar_tree)
    if damping is not None:
        _require_scalar_joints("damping", damping.joint_ids, scalar_tree)
    if stops is not None:
        _require_scalar_joints("stops", stops.joint_ids, scalar_tree)
    if mimics is not None:
        _require_scalar_joints("mimics followers", mimics.follower_joint_ids, scalar_tree)
        _require_scalar_joints("mimics leaders", mimics.leader_joint_ids, scalar_tree)
    if armature is not None and armature.joint_ids is not None:
        _require_nonfixed_joints("armature", armature.joint_ids, nonfixed_tree)
    if drives is not None:
        _require_scalar_joints("drives", drives.joint_ids, scalar_tree)
    if joint_friction is not None:
        _require_scalar_joints("joint_friction", joint_friction.joint_ids, scalar_tree)
    if velocity_limits is not None:
        _require_scalar_joints("velocity_limits", velocity_limits.joint_ids, scalar_tree)
    _require_bodies("frames", frames.body_ids, body_set)
    if collision is not None:
        _require_bodies("collision primitives", collision.body_ids, body_set)
        _require_bodies(
            "excluded collision body pairs", collision.excluded_body_pairs, body_set
        )


def _root_capabilities(articulation: ReducedArticulationPlan, /) -> list[str]:
    motions = articulation.root_motions
    if len(articulation.root_body_ids) == 1:
        match motions[0]:
            case "fixed":
                return ["fixed-base-reduced-tree"]
            case "free":
                return ["floating-base-reduced-tree"]
            case unknown:
                assert_never(unknown)
    capabilities = ["reduced-forest"]
    if "fixed" in motions:
        capabilities.append("fixed-base-reduced-tree")
    if "free" in motions:
        capabilities.append("floating-base-reduced-tree")
    return capabilities


class _IdentifiedPlan(Protocol):
    @property
    def plan_id(self) -> str: ...


class _CountedPlan(Protocol):
    @property
    def count(self) -> int: ...


def _optional_count(plan: _CountedPlan | None, /) -> int:
    return 0 if plan is None else plan.count


def _reference_kinematics_id(reference: RigidBodyKinematics, /) -> str:
    return canonical_fingerprint(
        {
            "kind": "robot-reference-kinematics",
            "values": array_tree_fingerprint(
                {
                    "position": np.asarray(reference.position),
                    "velocity": np.asarray(reference.velocity),
                    "orientation": np.asarray(reference.orientation),
                    "angular_velocity": np.asarray(reference.angular_velocity),
                }
            ),
        }
    )


def _append_optional_manifest_entries(
    components: list[tuple[str, str]],
    capabilities: list[str],
    optional_plans: Sequence[tuple[str, _IdentifiedPlan | None, str]],
    collision: RobotCollisionGeometryPlan | None,
    /,
) -> None:
    for name, plan, capability in optional_plans:
        if plan is not None:
            components.append((name, plan.plan_id))
            if capability not in capabilities:
                capabilities.append(capability)
    if collision is not None:
        components.append(("collision", collision.plan_id))
        capabilities.append(collision.contact_law)
        if collision.count:
            capabilities.append("body-attached-sphere-capsule-collision")
        if collision.plane_count:
            capabilities.append("static-plane-collision")


def _build_model_manifest(
    *,
    particles: ParticleSetPlan,
    bodies: RigidBodySetPlan,
    joints: RigidJointGraphPlan,
    articulation: ReducedArticulationPlan,
    reference: RigidBodyKinematics,
    dimensions: DimensionalScaleContract,
    body_names: RobotNameIDMap,
    joint_names: RobotNameIDMap,
    frames: RobotFramePlan,
    actuators: RobotNameIDMap,
    graph_sets: _GraphJointSets,
    tree_ids: set[int],
    loop_ids: set[int],
    motors: ScalarJointMotorPlan | None,
    damping: ScalarJointDampingPlan | None,
    stops: ReducedJointStopPlan | None,
    collision: RobotCollisionGeometryPlan | None,
    loop_joints: RigidJointGraphPlan | None,
    mimics: MimicJointCouplingPlan | None,
    armature: JointArmaturePlan | None,
    drives: ImplicitJointDrivePlan | None,
    joint_friction: JointFrictionPlan | None,
    velocity_limits: JointVelocityLimitPlan | None,
) -> NativeRobotModelManifest:
    components: list[tuple[str, str]] = [
        ("particles", particles.plan_id),
        ("bodies", bodies.plan_id),
        ("joints", joints.plan_id),
        ("articulation", articulation.plan_id),
        ("reference", _reference_kinematics_id(reference)),
        ("dimensions", dimensions.scale_id),
        ("body_names", body_names.mapping_id),
        ("joint_names", joint_names.mapping_id),
        ("frames", frames.plan_id),
        ("actuator_names", actuators.mapping_id),
    ]
    capabilities = _root_capabilities(articulation)
    tree_hinge = graph_sets.hinge & tree_ids
    tree_prismatic = graph_sets.prismatic & tree_ids
    tree_fixed = graph_sets.fixed & tree_ids
    tree_ball = graph_sets.ball & tree_ids
    tree_d6 = graph_sets.d6 & tree_ids
    if tree_ball:
        capabilities.append("ball-joint")
    if tree_d6:
        capabilities.append("d6-joint")
    if loop_ids:
        capabilities.append("closed-loop-bilateral")
    optional_plans: tuple[tuple[str, _IdentifiedPlan | None, str], ...] = (
        ("motors", motors, "stateless-scalar-joint-motors"),
        ("damping", damping, "executed-viscous-joint-damping"),
        ("stops", stops, "unilateral-joint-stops"),
        ("loop_joints", loop_joints, "closed-loop-bilateral"),
        ("mimics", mimics, "mimic-coupling"),
        ("armature", armature, "joint-armature"),
        ("drives", drives, "implicit-drives"),
        ("joint_friction", joint_friction, "joint-friction"),
        ("velocity_limits", velocity_limits, "velocity-limits"),
    )
    _append_optional_manifest_entries(components, capabilities, optional_plans, collision)
    plane_count = 0 if collision is None else collision.plane_count
    return NativeRobotModelManifest(
        (
            body_names.count,
            joint_names.count,
            len(tree_hinge),
            len(tree_prismatic),
            len(tree_fixed),
            frames.count,
            actuators.count,
            _optional_count(damping),
            _optional_count(stops),
            _optional_count(collision),
            plane_count,
        ),
        capabilities,
        components,
        root_count=len(articulation.root_body_ids),
        ball_count=len(tree_ball),
        d6_count=len(tree_d6),
        loop_joint_count=len(loop_ids),
        mimic_count=_optional_count(mimics),
        armature_count=_optional_count(armature),
        drive_count=_optional_count(drives),
        friction_joint_count=_optional_count(joint_friction),
        velocity_limit_count=_optional_count(velocity_limits),
    )


class NativeRobotModel(StrictModule, NonTrainableState):
    """The executable native articulated robot model.

    ``reference`` is the zero-configuration COM-centered pose used to prepare
    both the joint graph and the articulation. Body IDs equal the IDs of
    ``body_names`` and joint IDs those of ``joint_names``. ``motors`` rows are
    in ``actuator_names`` ID order. Optional components are ``None`` when the
    model does not execute them; nothing is inferred from source limits.
    """

    particles: ParticleSetPlan
    bodies: RigidBodySetPlan
    joints: RigidJointGraphPlan
    articulation: ReducedArticulationPlan
    reference: RigidBodyKinematics
    dimensions: DimensionalScaleContract
    body_names: RobotNameIDMap
    joint_names: RobotNameIDMap
    frames: RobotFramePlan
    actuator_names: RobotNameIDMap
    motors: ScalarJointMotorPlan | None
    damping: ScalarJointDampingPlan | None
    stops: ReducedJointStopPlan | None
    collision: RobotCollisionGeometryPlan | None
    manifest: NativeRobotModelManifest
    loop_joints: RigidJointGraphPlan | None
    mimics: MimicJointCouplingPlan | None
    armature: JointArmaturePlan | None
    drives: ImplicitJointDrivePlan | None
    joint_friction: JointFrictionPlan | None
    velocity_limits: JointVelocityLimitPlan | None

    @checked
    def __init__(
        self,
        particles: ParticleSetPlan,
        bodies: RigidBodySetPlan,
        joints: RigidJointGraphPlan,
        articulation: ReducedArticulationPlan,
        reference: RigidBodyKinematics,
        dimensions: DimensionalScaleContract,
        body_names: RobotNameIDMap,
        joint_names: RobotNameIDMap,
        frames: RobotFramePlan,
        /,
        *,
        actuator_names: RobotNameIDMap | None = None,
        motors: ScalarJointMotorPlan | None = None,
        damping: ScalarJointDampingPlan | None = None,
        stops: ReducedJointStopPlan | None = None,
        collision: RobotCollisionGeometryPlan | None = None,
        loop_joints: RigidJointGraphPlan | None = None,
        mimics: MimicJointCouplingPlan | None = None,
        armature: JointArmaturePlan | None = None,
        drives: ImplicitJointDrivePlan | None = None,
        joint_friction: JointFrictionPlan | None = None,
        velocity_limits: JointVelocityLimitPlan | None = None,
    ) -> None:
        actuators = RobotNameIDMap(()) if actuator_names is None else actuator_names
        body_set = _validate_model_bodies(particles, bodies, reference, body_names)
        _validate_model_roots(particles, bodies, articulation, body_names, body_set)
        graph_sets, tree_ids, loop_ids = _validate_model_joints(
            joints, articulation, joint_names, loop_joints
        )
        _validate_optional_plans(
            actuators=actuators,
            motors=motors,
            damping=damping,
            stops=stops,
            frames=frames,
            collision=collision,
            mimics=mimics,
            armature=armature,
            drives=drives,
            joint_friction=joint_friction,
            velocity_limits=velocity_limits,
            scalar_tree=graph_sets.scalar_ids & tree_ids,
            nonfixed_tree=graph_sets.nonfixed_ids & tree_ids,
            body_set=body_set,
        )
        manifest = _build_model_manifest(
            particles=particles,
            bodies=bodies,
            joints=joints,
            articulation=articulation,
            reference=reference,
            dimensions=dimensions,
            body_names=body_names,
            joint_names=joint_names,
            frames=frames,
            actuators=actuators,
            graph_sets=graph_sets,
            tree_ids=tree_ids,
            loop_ids=loop_ids,
            motors=motors,
            damping=damping,
            stops=stops,
            collision=collision,
            loop_joints=loop_joints,
            mimics=mimics,
            armature=armature,
            drives=drives,
            joint_friction=joint_friction,
            velocity_limits=velocity_limits,
        )
        self.particles = particles
        self.bodies = bodies
        self.joints = joints
        self.articulation = articulation
        self.reference = reference
        self.dimensions = dimensions
        self.body_names = body_names
        self.joint_names = joint_names
        self.frames = frames
        self.actuator_names = actuators
        self.motors = motors
        self.damping = damping
        self.stops = stops
        self.collision = collision
        self.manifest = manifest
        self.loop_joints = loop_joints
        self.mimics = mimics
        self.armature = armature
        self.drives = drives
        self.joint_friction = joint_friction
        self.velocity_limits = velocity_limits

    @property
    def model_id(self) -> str:
        return self.manifest.model_id

    def prepare(self, /, *, maximum_turns: int = 1024) -> PreparedNativeRobotModel:
        return PreparedNativeRobotModel(self, maximum_turns=maximum_turns)


class PreparedNativeRobotModel(StrictModule, NonTrainableState):
    """All native owners of one model prepared against its exact reference."""

    model: NativeRobotModel
    particles: ParticleDiscretization
    bodies: PreparedRigidBodySet
    reference: RigidBodyKinematics
    graph: PreparedRigidJointGraph
    articulation: PreparedReducedArticulation
    coordinates: PreparedLiftedJointCoordinates
    motors: PreparedScalarJointMotors | None
    damping: PreparedScalarJointDamping | None
    stops: PreparedReducedJointStops | None
    collision: ArticulatedCollisionGeometry | None
    prepared_id: str = eqx.field(static=True)
    prepared_loop_joints: PreparedRigidJointGraph | None
    mimics: MimicJointCouplingPlan | None
    prepared_armature: PreparedJointArmature | None
    prepared_drives: PreparedImplicitJointDrives | None
    prepared_joint_friction: PreparedJointFriction | None
    prepared_velocity_limits: PreparedJointVelocityLimits | None
    loop_joint_ids: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(self, model: NativeRobotModel, /, *, maximum_turns: int = 1024) -> None:
        particles = model.particles.prepare()
        bodies = model.bodies.prepare(particles)
        reference = bodies.kinematics(
            model.reference.position,
            model.reference.velocity,
            model.reference.orientation,
            model.reference.angular_velocity,
        )
        graph = model.joints.prepare(bodies, reference)
        articulation = model.articulation.prepare(graph, reference)
        coordinates = PreparedLiftedJointCoordinates(
            articulation, maximum_turns=maximum_turns
        )
        motors = None if model.motors is None else model.motors.prepare(articulation)
        damping = None if model.damping is None else model.damping.prepare(articulation)
        stops = None if model.stops is None else model.stops.prepare(articulation)
        collision = (
            None if model.collision is None else model.collision.prepare(articulation)
        )
        prepared_loop_joints = (
            None
            if model.loop_joints is None
            else model.loop_joints.prepare(bodies, reference)
        )
        prepared_armature = (
            None if model.armature is None else model.armature.prepare(articulation)
        )
        prepared_drives = (
            None if model.drives is None else model.drives.prepare(articulation)
        )
        prepared_joint_friction = (
            None
            if model.joint_friction is None
            else model.joint_friction.prepare(articulation)
        )
        prepared_velocity_limits = (
            None
            if model.velocity_limits is None
            else model.velocity_limits.prepare(articulation)
        )
        self.model = model
        self.particles = particles
        self.bodies = bodies
        self.reference = reference
        self.graph = graph
        self.articulation = articulation
        self.coordinates = coordinates
        self.motors = motors
        self.damping = damping
        self.stops = stops
        self.collision = collision
        self.prepared_loop_joints = prepared_loop_joints
        self.mimics = model.mimics
        self.prepared_armature = prepared_armature
        self.prepared_drives = prepared_drives
        self.prepared_joint_friction = prepared_joint_friction
        self.prepared_velocity_limits = prepared_velocity_limits
        self.loop_joint_ids = articulation.loop_joint_ids
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-native-robot-model",
                "model": model.model_id,
                "articulation": articulation.prepared_id,
                "coordinates": coordinates.prepared_id,
                "loop_joints": (
                    None
                    if prepared_loop_joints is None
                    else prepared_loop_joints.prepared_id
                ),
                "armature": (
                    None if prepared_armature is None else prepared_armature.prepared_id
                ),
                "drives": (
                    None if prepared_drives is None else prepared_drives.prepared_id
                ),
                "joint_friction": (
                    None
                    if prepared_joint_friction is None
                    else prepared_joint_friction.prepared_id
                ),
                "velocity_limits": (
                    None
                    if prepared_velocity_limits is None
                    else prepared_velocity_limits.prepared_id
                ),
            }
        )

    def _armature_diagonal(self, dtype: np.dtype, /) -> Array | None:
        if self.prepared_armature is None:
            return None
        target = (
            dtype
            if np.issubdtype(dtype, np.floating)
            else self.prepared_armature.default_dtype
        )
        return self.prepared_armature.diagonal_augmentation(target)

    def prepare_mass(
        self,
        configuration: ArrayLike,
        /,
        *,
        policy: ArticulatedMassPolicy | None = None,
    ) -> PreparedArticulatedMass:
        """Prepare the ABA articulated-mass factor including any model armature."""

        return prepare_articulated_mass(
            self.articulation,
            configuration,
            diagonal_augmentation=self._armature_diagonal(
                np.dtype(self.articulation.reference_position.dtype)
            ),
            policy=policy,
        )

    def mass_matrix(self, configuration: ArrayLike, /) -> ReducedMassMatrixResult:
        """Materialize ``M(q) + diag(armature)`` with SPD evidence."""

        return reduced_mass_matrix(
            self.articulation,
            configuration,
            diagonal_augmentation=self._armature_diagonal(
                np.dtype(self.articulation.reference_position.dtype)
            ),
        )

    def energy(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        gravity: ArrayLike,
        /,
    ) -> ReducedEnergyResult:
        """Evaluate total mechanical energy including reflected joint armature."""

        return reduced_energy(
            self.articulation,
            configuration,
            velocity,
            gravity,
            diagonal_augmentation=self._armature_diagonal(
                np.dtype(self.articulation.reference_position.dtype)
            ),
        )

    def bias_terms(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        gravity: ArrayLike,
        /,
    ) -> ReducedBiasTermsResult:
        """Evaluate velocity and gravity bias terms ``c(q, v) + g(q)``."""

        return reduced_bias_terms(
            self.articulation,
            configuration,
            velocity,
            gravity,
        )

    def inverse_dynamics(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        acceleration: ArrayLike,
        gravity: ArrayLike,
        /,
        *,
        external_load: RigidBodyLoad | None = None,
        power_tolerance: float = 1.0e-6,
    ) -> ReducedInverseDynamicsResult:
        """Evaluate RNEA inverse dynamics including any model armature."""

        return reduced_inverse_dynamics(
            self.articulation,
            configuration,
            velocity,
            acceleration,
            gravity,
            external_load=external_load,
            diagonal_augmentation=self._armature_diagonal(
                np.dtype(self.articulation.reference_position.dtype)
            ),
            power_tolerance=power_tolerance,
        )

    def forward_dynamics(
        self,
        configuration: ArrayLike,
        velocity: ArrayLike,
        generalized_effort: ArrayLike,
        gravity: ArrayLike,
        /,
        *,
        external_load: RigidBodyLoad | None = None,
        residual_tolerance: float = 1.0e-6,
        mass_policy: ArticulatedMassPolicy | None = None,
    ) -> ReducedForwardDynamicsResult:
        """Evaluate ABA forward dynamics including any model armature."""

        return reduced_forward_dynamics(
            self.articulation,
            configuration,
            velocity,
            generalized_effort,
            gravity,
            external_load=external_load,
            diagonal_augmentation=self._armature_diagonal(
                np.dtype(self.articulation.reference_position.dtype)
            ),
            residual_tolerance=residual_tolerance,
            mass_policy=mass_policy,
        )


type NativeTreeJointKind = Literal["fixed", "hinge", "prismatic", "ball", "d6"]
type _RotationMatrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


def _validate_rotation_frame(value: ArrayLike, /) -> _RotationMatrix3:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("reference_frame must be a finite (3, 3) rotation matrix.")
    if not np.allclose(matrix.T @ matrix, np.eye(3, dtype=np.float64), atol=1.0e-6):
        raise ValueError("reference_frame must be orthogonal.")
    if abs(float(np.linalg.det(matrix)) - 1.0) > 1.0e-6:
        raise ValueError("reference_frame must be a proper SO(3) rotation.")
    return (
        (float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])),
        (float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])),
        (float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])),
    )


def _validate_translation_mask(
    translation_mask: tuple[bool, bool, bool], /
) -> tuple[bool, bool, bool]:
    if (
        not isinstance(translation_mask, tuple)
        or len(translation_mask) != 3
        or not all(isinstance(flag, bool | np.bool_) for flag in translation_mask)
    ):
        raise TypeError("translation_mask must be a 3-tuple of booleans.")
    return (
        bool(translation_mask[0]),
        bool(translation_mask[1]),
        bool(translation_mask[2]),
    )


def _validate_tree_joint_geometry(
    kind: NativeTreeJointKind,
    axis: np.ndarray,
    translation_mask: tuple[bool, bool, bool],
    rotation_mode: D6RotationMode,
    reference_frame: _RotationMatrix3 | None,
    /,
) -> None:
    has_d6_options = (
        translation_mask != (False, False, False)
        or rotation_mode != "none"
        or reference_frame is not None
    )
    match kind:
        case "fixed" | "ball":
            if has_d6_options:
                raise ValueError(
                    "translation_mask, rotation_mode, and reference_frame apply only to d6 joints."
                )
        case "hinge" | "prismatic":
            if abs(float(np.linalg.norm(axis)) - 1.0) > _UNIT_TOLERANCE:
                raise ValueError("Hinge and prismatic joint axes must be unit vectors.")
            if has_d6_options:
                raise ValueError(
                    "translation_mask, rotation_mode, and reference_frame apply only to d6 joints."
                )
        case "d6":
            pass
        case unknown:
            assert_never(unknown)


class NativeTreeJoint(StrictModule, NonTrainableState):
    """One oriented tree or loop edge at the zero configuration, in world coordinates.

    ``anchor`` is the joint point and ``axis`` the unit hinge/slide axis of
    the zero configuration. For ``d6`` joints, ``translation_mask``,
    ``rotation_mode``, and ``reference_frame`` select the local free DOFs and
    proper SO(3) joint frame in world reference coordinates.
    """

    name: str = eqx.field(static=True)
    kind: NativeTreeJointKind = eqx.field(static=True)
    parent: str = eqx.field(static=True)
    child: str = eqx.field(static=True)
    anchor: tuple[float, float, float] = eqx.field(static=True)
    axis: tuple[float, float, float] = eqx.field(static=True)
    translation_mask: tuple[bool, bool, bool] = eqx.field(static=True)
    rotation_mode: D6RotationMode = eqx.field(static=True)
    reference_frame: _RotationMatrix3 | None = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        kind: NativeTreeJointKind,
        parent: str,
        child: str,
        /,
        *,
        anchor: Sequence[float] = (0.0, 0.0, 0.0),
        axis: Sequence[float] = (1.0, 0.0, 0.0),
        translation_mask: tuple[bool, bool, bool] = (False, False, False),
        rotation_mode: D6RotationMode = "none",
        reference_frame: ArrayLike | None = None,
    ) -> None:
        kind_ = parse(kind, NativeTreeJointKind, "kind")
        mode_ = parse(rotation_mode, D6RotationMode, "rotation_mode")
        mask_ = _validate_translation_mask(translation_mask)
        anchor_ = _host_points(np.asarray(anchor)[None, :], 1, 3, "anchor")[0]
        axis_ = _host_points(np.asarray(axis)[None, :], 1, 3, "axis")[0]
        frame_: _RotationMatrix3 | None = (
            None if reference_frame is None else _validate_rotation_frame(reference_frame)
        )
        _validate_tree_joint_geometry(kind_, axis_, mask_, mode_, frame_)
        if not str(name) or not str(parent) or not str(child) or parent == child:
            raise ValueError("Tree joints need a name and two distinct body names.")
        self.name = str(name)
        self.kind = kind_
        self.parent = str(parent)
        self.child = str(child)
        self.anchor = (float(anchor_[0]), float(anchor_[1]), float(anchor_[2]))
        self.axis = (float(axis_[0]), float(axis_[1]), float(axis_[2]))
        self.translation_mask = mask_
        self.rotation_mode = mode_
        self.reference_frame = frame_


def _joint_set_arrays(
    joints: Sequence[NativeTreeJoint],
    joint_names: RobotNameIDMap,
    body_names: RobotNameIDMap,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ordered = sorted(joints, key=lambda joint: joint.name)
    return (
        np.asarray([joint_names.id_for_name(joint.name) for joint in ordered], np.int64),
        np.asarray([body_names.id_for_name(joint.parent) for joint in ordered], np.int64),
        np.asarray([body_names.id_for_name(joint.child) for joint in ordered], np.int64),
        np.asarray([joint.anchor for joint in ordered], np.float64).reshape((-1, 3)),
        np.asarray([joint.axis for joint in ordered], np.float64).reshape((-1, 3)),
    )


def _d6_joint_plan(
    joints: Sequence[NativeTreeJoint],
    joint_names: RobotNameIDMap,
    body_names: RobotNameIDMap,
    /,
) -> D6JointSetPlan | None:
    if not joints:
        return None
    ordered = sorted(joints, key=lambda joint: joint.name)
    mask = ordered[0].translation_mask
    mode = ordered[0].rotation_mode
    if any(
        joint.translation_mask != mask or joint.rotation_mode != mode
        for joint in ordered[1:]
    ):
        raise ValueError(
            "All d6 joints in one native robot model must share translation_mask and rotation_mode."
        )
    arrays = _joint_set_arrays(ordered, joint_names, body_names)
    frames = np.stack(
        [
            np.eye(3, dtype=np.float64)
            if joint.reference_frame is None
            else np.asarray(joint.reference_frame, dtype=np.float64)
            for joint in ordered
        ],
        axis=0,
    )
    return D6JointSetPlan(
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[3],
        reference_frames=frames,
        translation_mask=mask,
        rotation_mode=mode,
    )


def _build_joint_graph(
    joints: Sequence[NativeTreeJoint],
    joint_names: RobotNameIDMap,
    body_names: RobotNameIDMap,
    /,
    *,
    allow_redundant_constraints: bool = False,
) -> RigidJointGraphPlan:
    fixed: list[NativeTreeJoint] = []
    ball: list[NativeTreeJoint] = []
    hinge: list[NativeTreeJoint] = []
    prismatic: list[NativeTreeJoint] = []
    d6: list[NativeTreeJoint] = []
    for joint in joints:
        match joint.kind:
            case "fixed":
                fixed.append(joint)
            case "ball":
                ball.append(joint)
            case "hinge":
                hinge.append(joint)
            case "prismatic":
                prismatic.append(joint)
            case "d6":
                d6.append(joint)
            case unknown:
                assert_never(unknown)
    fixed_arrays = _joint_set_arrays(fixed, joint_names, body_names)
    ball_arrays = _joint_set_arrays(ball, joint_names, body_names)
    hinge_arrays = _joint_set_arrays(hinge, joint_names, body_names)
    prismatic_arrays = _joint_set_arrays(prismatic, joint_names, body_names)
    return RigidJointGraphPlan(
        fixed=None if not fixed else FixedJointSetPlan(*fixed_arrays[:3]),
        ball=None if not ball else BallJointSetPlan(*ball_arrays[:4]),
        hinge=None if not hinge else HingeJointSetPlan(*hinge_arrays),
        prismatic=None if not prismatic else PrismaticJointSetPlan(*prismatic_arrays),
        d6=_d6_joint_plan(d6, joint_names, body_names),
        allow_redundant_constraints=allow_redundant_constraints,
    )


def _resolve_tree_roots(
    root_body: str,
    root_motion: ArticulationRootMotion,
    root_body_names: Sequence[str] | None,
    root_motions: Sequence[ArticulationRootMotion] | None,
    known_bodies: frozenset[str],
    /,
) -> tuple[tuple[str, ...], tuple[ArticulationRootMotion, ...]]:
    single_motion = parse(root_motion, ArticulationRootMotion, "root_motion")
    if root_body_names is None:
        names = (str(root_body),)
    else:
        names = tuple(str(name) for name in root_body_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("root_body_names must be nonempty and unique.")
        if names[0] != str(root_body):
            raise ValueError("root_body_names[0] must equal root_body.")
    if any(name not in known_bodies for name in names):
        raise ValueError("Root bodies must reference declared bodies.")
    if root_motions is None:
        motions: tuple[ArticulationRootMotion, ...] = (single_motion,) * len(names)
    else:
        if isinstance(root_motions, (str, bytes)):
            raise TypeError("root_motions must be a sequence of ArticulationRootMotion.")
        motions = tuple(
            parse(motion, ArticulationRootMotion, "root_motions")
            for motion in root_motions
        )
        if len(motions) != len(names):
            raise ValueError("root_motions must match root_body_names length.")
        if single_motion != "fixed" and motions[0] != single_motion:
            raise ValueError("root_motion conflicts with root_motions[0].")
    return names, motions


class _ValidatedTreeInputs(NamedTuple):
    joints: tuple[NativeTreeJoint, ...]
    loop_joints: tuple[NativeTreeJoint, ...]
    mass: np.ndarray
    inertia: np.ndarray
    position: np.ndarray
    orientation: np.ndarray
    resolved_roots: tuple[str, ...]
    resolved_motions: tuple[ArticulationRootMotion, ...]
    joint_names: RobotNameIDMap


def _validate_tree_lowering_inputs(
    body_names: RobotNameIDMap,
    masses: ArrayLike,
    inertia_body: ArrayLike,
    reference_position: ArrayLike,
    reference_orientation: ArrayLike,
    root_body: str,
    root_motion: ArticulationRootMotion,
    root_body_names: Sequence[str] | None,
    root_motions: Sequence[ArticulationRootMotion] | None,
    joints: Sequence[NativeTreeJoint],
    loop_joints: Sequence[NativeTreeJoint],
    /,
) -> _ValidatedTreeInputs:
    if not isinstance(body_names, RobotNameIDMap):
        raise TypeError("body_names must be a RobotNameIDMap.")
    joints_ = tuple(joints)
    loop_joints_ = tuple(loop_joints)
    all_joints = (*joints_, *loop_joints_)
    if not all(isinstance(joint, NativeTreeJoint) for joint in all_joints):
        raise TypeError("joints and loop_joints must contain NativeTreeJoint values.")
    count = body_names.count
    mass = _host_vector(masses, count, "masses")
    inertia = np.asarray(inertia_body, dtype=np.float64)
    if inertia.shape != (count, 3, 3) or not np.all(np.isfinite(inertia)):
        raise ValueError(f"inertia_body must be finite with shape ({count}, 3, 3).")
    position = _host_points(reference_position, count, 3, "reference_position")
    orientation = _host_points(reference_orientation, count, 4, "reference_orientation")
    if np.any(np.abs(np.linalg.norm(orientation, axis=-1) - 1.0) > _UNIT_TOLERANCE):
        raise ValueError("Reference orientations must be unit quaternions.")
    known = frozenset(body_names.names)
    resolved_roots, resolved_motions = _resolve_tree_roots(
        root_body, root_motion, root_body_names, root_motions, known
    )
    if any(joint.parent not in known or joint.child not in known for joint in all_joints):
        raise ValueError("Tree and loop joints must reference declared bodies.")
    joint_names = RobotNameIDMap(tuple(sorted(joint.name for joint in all_joints)))
    return _ValidatedTreeInputs(
        joints_,
        loop_joints_,
        mass,
        inertia,
        position,
        orientation,
        resolved_roots,
        resolved_motions,
        joint_names,
    )


def _lower_body_plans(
    name: str,
    body_names: RobotNameIDMap,
    validated: _ValidatedTreeInputs,
    /,
) -> tuple[ParticleSetPlan, RigidBodySetPlan, RigidBodyKinematics, tuple[int, ...]]:
    count = body_names.count
    body_ids = np.asarray(body_names.ids, dtype=np.int64)
    fixed_root_ids = {
        int(body_names.id_for_name(root_name))
        for root_name, motion in zip(
            validated.resolved_roots, validated.resolved_motions, strict=True
        )
        if motion == "fixed"
    }
    fixed_mask = np.asarray(
        [int(body_id) in fixed_root_ids for body_id in body_ids], dtype=np.bool_
    )
    particles = ParticleSetPlan(
        body_ids,
        validated.mass,
        ambient_dimension=3,
        name=f"{name}-links",
        domain_labels=("rigid_body", "robot_link"),
        coordinate_dtype="float64",
    )
    bodies = RigidBodySetPlan(
        np.zeros((count,), dtype=np.int64),
        validated.inertia,
        fixed_mask=fixed_mask,
        name=f"{name}-rigid-bodies",
    )
    position_array = jnp.asarray(validated.position)
    reference = RigidBodyKinematics(
        position_array,
        jnp.zeros((count, 3), dtype=position_array.dtype),
        jnp.asarray(validated.orientation),
        jnp.zeros((count, 3), dtype=position_array.dtype),
    )
    root_ids = tuple(
        int(body_names.id_for_name(root_name)) for root_name in validated.resolved_roots
    )
    return particles, bodies, reference, root_ids


def lower_native_robot_tree(
    name: str,
    body_names: RobotNameIDMap,
    masses: ArrayLike,
    inertia_body: ArrayLike,
    reference_position: ArrayLike,
    reference_orientation: ArrayLike,
    root_body: str,
    joints: Sequence[NativeTreeJoint],
    dimensions: DimensionalScaleContract,
    frames: RobotFramePlan,
    /,
    *,
    root_motion: ArticulationRootMotion = "fixed",
    root_body_names: Sequence[str] | None = None,
    root_motions: Sequence[ArticulationRootMotion] | None = None,
    loop_joints: Sequence[NativeTreeJoint] = (),
    actuator_names: RobotNameIDMap | None = None,
    motors: ScalarJointMotorPlan | None = None,
    damping: ScalarJointDampingPlan | None = None,
    stops: ReducedJointStopPlan | None = None,
    collision: RobotCollisionGeometryPlan | None = None,
    mimics: MimicJointCouplingPlan | None = None,
    armature: JointArmaturePlan | None = None,
    drives: ImplicitJointDrivePlan | None = None,
    joint_friction: JointFrictionPlan | None = None,
    velocity_limits: JointVelocityLimitPlan | None = None,
) -> NativeRobotModel:
    """Lower a rooted tree or multi-root forest of COM-centered bodies into a native model.

    This is the one shared host lowering for source adapters. Arrays are in
    ``body_names`` ID order: masses, COM inertia tensors in body axes, and the
    zero-configuration COM positions and scalar-first body orientations.
    ``joints`` are in the source traversal order used for the articulation;
    joint IDs are the ranks of the sorted joint names across tree and loop
    edges. Fixed roots receive ``fixed_mask=True``; free roots receive
    ``fixed_mask=False`` and 6-DOF SE(3) root coordinates.
    """

    validated = _validate_tree_lowering_inputs(
        body_names,
        masses,
        inertia_body,
        reference_position,
        reference_orientation,
        root_body,
        root_motion,
        root_body_names,
        root_motions,
        joints,
        loop_joints,
    )
    particles, bodies, reference, root_ids = _lower_body_plans(
        name, body_names, validated
    )
    all_joints = (*validated.joints, *validated.loop_joints)
    graph = _build_joint_graph(
        all_joints,
        validated.joint_names,
        body_names,
        allow_redundant_constraints=bool(validated.loop_joints),
    )
    loop_graph = (
        None
        if not validated.loop_joints
        else _build_joint_graph(
            validated.loop_joints,
            validated.joint_names,
            body_names,
            allow_redundant_constraints=True,
        )
    )
    loop_ids = tuple(
        int(validated.joint_names.id_for_name(joint.name))
        for joint in sorted(validated.loop_joints, key=lambda item: item.name)
    )
    articulation = ReducedArticulationPlan(
        root_ids[0],
        np.asarray(
            [validated.joint_names.id_for_name(joint.name) for joint in validated.joints],
            np.int64,
        ),
        np.asarray(
            [body_names.id_for_name(joint.parent) for joint in validated.joints],
            np.int64,
        ),
        np.asarray(
            [body_names.id_for_name(joint.child) for joint in validated.joints],
            np.int64,
        ),
        root_motion=validated.resolved_motions[0],
        root_body_ids=None if len(root_ids) == 1 else root_ids,
        root_motions=None if len(root_ids) == 1 else validated.resolved_motions,
        loop_joint_ids=loop_ids,
    )
    return NativeRobotModel(
        particles,
        bodies,
        graph,
        articulation,
        reference,
        dimensions,
        body_names,
        validated.joint_names,
        frames,
        actuator_names=actuator_names,
        motors=motors,
        damping=damping,
        stops=stops,
        collision=collision,
        loop_joints=loop_graph,
        mimics=mimics,
        armature=armature,
        drives=drives,
        joint_friction=joint_friction,
        velocity_limits=velocity_limits,
    )


def _quaternion_to_rotation_host(quaternion: np.ndarray, /) -> np.ndarray:
    w, x, y, z = (float(component) for component in quaternion)
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)),
            (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)),
            (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _quaternion_multiply_host(left: np.ndarray, right: np.ndarray, /) -> np.ndarray:
    w1, x1, y1, z1 = (float(component) for component in left)
    w2, x2, y2, z2 = (float(component) for component in right)
    product = np.asarray(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dtype=np.float64,
    )
    return product / np.linalg.norm(product)


def _validated_spd_inertia(value: ConvertibleToArray, name: str, /) -> np.ndarray:
    tensor = np.asarray(value, dtype=np.float64)
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        raise ValueError(f"{name} must be a finite (3, 3) inertia tensor.")
    scale = max(float(np.max(np.abs(tensor))), 1.0)
    tolerance = 64.0 * np.finfo(np.float64).eps * scale
    if float(np.max(np.abs(tensor - tensor.T))) > tolerance:
        raise ValueError(f"{name} must be symmetric.")
    symmetric = 0.5 * (tensor + tensor.T)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    if np.any(eigenvalues <= 0.0):
        raise ValueError(f"{name} must be symmetric positive definite.")
    if float(eigenvalues[2]) > float(eigenvalues[0] + eigenvalues[1]) + tolerance:
        raise ValueError(
            f"{name} violates the physical principal-moment triangle inequality."
        )
    return symmetric


def _validated_extra_frames(
    extra_frames: Sequence[tuple[str, ConvertibleToArray, ConvertibleToArray]], /
) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    parsed: list[tuple[str, np.ndarray, np.ndarray]] = []
    seen: set[str] = set()
    for entry in extra_frames:
        if len(entry) != 3:
            raise ValueError(
                "Each extra_frames entry must be (name, translation_m, quaternion_wxyz)."
            )
        raw_name, raw_pos, raw_quat = entry
        frame_name = str(raw_name)
        if not frame_name or frame_name != frame_name.strip():
            raise ValueError("Extra frame names must be non-empty and unpadded.")
        if frame_name in seen:
            raise ValueError(f"Duplicate extra frame name {frame_name!r}.")
        seen.add(frame_name)
        position = _host_points(
            np.asarray(raw_pos, dtype=np.float64)[None, :],
            1,
            3,
            f"extra_frames[{frame_name!r}].translation",
        )[0]
        quaternion = _host_points(
            np.asarray(raw_quat, dtype=np.float64)[None, :],
            1,
            4,
            f"extra_frames[{frame_name!r}].orientation",
        )[0]
        if abs(float(np.linalg.norm(quaternion)) - 1.0) > _UNIT_TOLERANCE:
            raise ValueError(
                f"Extra frame {frame_name!r} orientation must be a unit quaternion."
            )
        parsed.append((frame_name, position, quaternion / np.linalg.norm(quaternion)))
    return tuple(parsed)


class _JointSpec(NamedTuple):
    kind: NativeTreeJointKind
    left_body_id: int
    right_body_id: int
    anchor: np.ndarray
    axis: np.ndarray
    translation_mask: tuple[bool, bool, bool]
    rotation_mode: D6RotationMode
    reference_frame: np.ndarray | None


def _tree_joint_from_spec(
    name: str,
    parent: str,
    child: str,
    spec: _JointSpec,
    /,
) -> NativeTreeJoint:
    anchor = (float(spec.anchor[0]), float(spec.anchor[1]), float(spec.anchor[2]))
    axis = (float(spec.axis[0]), float(spec.axis[1]), float(spec.axis[2]))
    if spec.kind == "d6":
        return NativeTreeJoint(
            name,
            "d6",
            parent,
            child,
            anchor=anchor,
            translation_mask=spec.translation_mask,
            rotation_mode=spec.rotation_mode,
            reference_frame=spec.reference_frame,
        )
    return NativeTreeJoint(name, spec.kind, parent, child, anchor=anchor, axis=axis)


def _joint_specs_by_id(model: NativeRobotModel, /) -> dict[int, _JointSpec]:
    if model.joints.distance is not None:
        raise ValueError(
            "Models containing distance loop joints cannot be re-lowered through "
            "graft_rigid_payload or mount_spinner_rotor."
        )
    by_id: dict[int, _JointSpec] = {}
    zero = np.zeros((3,), dtype=np.float64)
    unit_x = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    default_mask: tuple[bool, bool, bool] = (False, False, False)
    if model.joints.fixed is not None:
        ids = np.asarray(model.joints.fixed.joint_ids, dtype=np.int64)
        lefts = np.asarray(model.joints.fixed.left_body_ids, dtype=np.int64)
        rights = np.asarray(model.joints.fixed.right_body_ids, dtype=np.int64)
        for row, identifier in enumerate(ids):
            by_id[int(identifier)] = _JointSpec(
                "fixed",
                int(lefts[row]),
                int(rights[row]),
                zero,
                unit_x,
                default_mask,
                "none",
                None,
            )
    scalar_groups: tuple[
        tuple[NativeTreeJointKind, HingeJointSetPlan | PrismaticJointSetPlan | None], ...
    ] = (
        ("hinge", model.joints.hinge),
        ("prismatic", model.joints.prismatic),
    )
    for kind, group in scalar_groups:
        if group is None:
            continue
        ids = np.asarray(group.joint_ids, dtype=np.int64)
        lefts = np.asarray(group.left_body_ids, dtype=np.int64)
        rights = np.asarray(group.right_body_ids, dtype=np.int64)
        anchors = np.asarray(group.reference_anchors, dtype=np.float64)
        axes = np.asarray(group.reference_axes, dtype=np.float64)
        for row, identifier in enumerate(ids):
            by_id[int(identifier)] = _JointSpec(
                kind,
                int(lefts[row]),
                int(rights[row]),
                anchors[row],
                axes[row],
                default_mask,
                "none",
                None,
            )
    if model.joints.ball is not None:
        ids = np.asarray(model.joints.ball.joint_ids, dtype=np.int64)
        lefts = np.asarray(model.joints.ball.left_body_ids, dtype=np.int64)
        rights = np.asarray(model.joints.ball.right_body_ids, dtype=np.int64)
        anchors = np.asarray(model.joints.ball.reference_anchors, dtype=np.float64)
        for row, identifier in enumerate(ids):
            by_id[int(identifier)] = _JointSpec(
                "ball",
                int(lefts[row]),
                int(rights[row]),
                anchors[row],
                unit_x,
                default_mask,
                "none",
                None,
            )
    if model.joints.d6 is not None:
        d6 = model.joints.d6
        ids = np.asarray(d6.joint_ids, dtype=np.int64)
        lefts = np.asarray(d6.left_body_ids, dtype=np.int64)
        rights = np.asarray(d6.right_body_ids, dtype=np.int64)
        anchors = np.asarray(d6.reference_anchors, dtype=np.float64)
        frames = np.asarray(d6.reference_frames, dtype=np.float64)
        for row, identifier in enumerate(ids):
            by_id[int(identifier)] = _JointSpec(
                "d6",
                int(lefts[row]),
                int(rights[row]),
                anchors[row],
                unit_x,
                d6.translation_mask,
                d6.rotation_mode,
                frames[row],
            )
    return by_id


def _extract_native_joints(
    model: NativeRobotModel, /
) -> tuple[tuple[NativeTreeJoint, ...], tuple[NativeTreeJoint, ...]]:
    """Reconstruct tree and closed-loop `NativeTreeJoint` edges from a model."""

    by_id = _joint_specs_by_id(model)
    tree_edges: list[NativeTreeJoint] = []
    joint_ids = np.asarray(model.articulation.joint_ids, dtype=np.int64)
    parents = np.asarray(model.articulation.parent_body_ids, dtype=np.int64)
    children = np.asarray(model.articulation.child_body_ids, dtype=np.int64)
    for edge in range(joint_ids.size):
        identifier = int(joint_ids[edge])
        spec = by_id[identifier]
        tree_edges.append(
            _tree_joint_from_spec(
                model.joint_names.name_for_id(identifier),
                model.body_names.name_for_id(int(parents[edge])),
                model.body_names.name_for_id(int(children[edge])),
                spec,
            )
        )
    loop_edges: list[NativeTreeJoint] = []
    for identifier in model.articulation.loop_joint_ids:
        spec = by_id[int(identifier)]
        loop_edges.append(
            _tree_joint_from_spec(
                model.joint_names.name_for_id(int(identifier)),
                model.body_names.name_for_id(spec.left_body_id),
                model.body_names.name_for_id(spec.right_body_id),
                spec,
            )
        )
    return tuple(tree_edges), tuple(loop_edges)


def _joint_velocity_width(joint: NativeTreeJoint, /) -> int:
    match joint.kind:
        case "fixed":
            return 0
        case "hinge" | "prismatic":
            return 1
        case "ball":
            return 3
        case "d6":
            rot_width: int
            match joint.rotation_mode:
                case "none":
                    rot_width = 0
                case "axial-1":
                    rot_width = 1
                case "euler-2":
                    rot_width = 2
                case "spherical":
                    rot_width = 3
                case unknown_mode:
                    assert_never(unknown_mode)
            return sum(joint.translation_mask) + rot_width
        case unknown_kind:
            assert_never(unknown_kind)


def _bfs_joint_velocity_slices(
    root_names: Sequence[str],
    root_motions: Sequence[ArticulationRootMotion],
    tree_joints: Sequence[NativeTreeJoint],
    /,
) -> tuple[int, dict[str, slice], tuple[str, ...]]:
    """Return ``(root_nv, {joint_name: v_slice}, ordered_joint_names)`` in BFS order."""

    root_nv = sum(6 for motion in root_motions if motion == "free")
    remaining = list(range(len(tree_joints)))
    reached = set(root_names)
    ordered_names: list[str] = []
    slices: dict[str, slice] = {}
    cursor = root_nv
    while remaining:
        ready = [
            edge
            for edge in remaining
            if tree_joints[edge].parent in reached
            and tree_joints[edge].child not in reached
        ]
        if not ready:
            raise ValueError(
                "Articulation tree edges contain a cycle or disconnected component."
            )
        for edge in ready:
            joint = tree_joints[edge]
            reached.add(joint.child)
            width = _joint_velocity_width(joint)
            slices[joint.name] = slice(cursor, cursor + width)
            ordered_names.append(joint.name)
            cursor += width
            remaining.remove(edge)
    return root_nv, slices, tuple(ordered_names)


def _remap_armature(
    armature: JointArmaturePlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    root_names: Sequence[str],
    root_motions: Sequence[ArticulationRootMotion],
    old_tree_joints: Sequence[NativeTreeJoint],
    new_tree_joints: Sequence[NativeTreeJoint],
    /,
) -> JointArmaturePlan | None:
    if armature is None:
        return None
    if armature.joint_ids is not None:
        old_ids = np.asarray(armature.joint_ids, dtype=np.int64)
        values = np.asarray(armature.armature, dtype=np.float64)
        entries = sorted(
            (
                int(new_joints.id_for_name(old_joints.name_for_id(int(identifier)))),
                float(value),
            )
            for identifier, value in zip(old_ids, values, strict=True)
        )
        return JointArmaturePlan(
            np.asarray([item[1] for item in entries], dtype=np.float64),
            joint_ids=np.asarray([item[0] for item in entries], dtype=np.int64),
        )
    old_values = np.asarray(armature.armature, dtype=np.float64)
    root_nv, old_slices, _ = _bfs_joint_velocity_slices(
        root_names, root_motions, old_tree_joints
    )
    old_nv = root_nv + sum(sl.stop - sl.start for sl in old_slices.values())
    if old_values.shape != (old_nv,):
        raise ValueError(
            f"Per-DOF armature length {old_values.shape[0]} does not match "
            f"articulation nv={old_nv}."
        )
    _, new_slices, new_order = _bfs_joint_velocity_slices(
        root_names, root_motions, new_tree_joints
    )
    new_nv = root_nv + sum(sl.stop - sl.start for sl in new_slices.values())
    remapped = np.zeros((new_nv,), dtype=np.float64)
    if root_nv:
        remapped[:root_nv] = old_values[:root_nv]
    for joint_name in new_order:
        if joint_name in old_slices:
            remapped[new_slices[joint_name]] = old_values[old_slices[joint_name]]
    return JointArmaturePlan(remapped)


def _remap_mimics(
    mimics: MimicJointCouplingPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
) -> MimicJointCouplingPlan | None:
    if mimics is None:
        return None
    followers = np.asarray(mimics.follower_joint_ids, dtype=np.int64)
    leaders = np.asarray(mimics.leader_joint_ids, dtype=np.int64)
    multipliers = np.asarray(mimics.multiplier, dtype=np.float64)
    offsets = np.asarray(mimics.offset, dtype=np.float64)
    entries = sorted(
        (
            int(new_joints.id_for_name(old_joints.name_for_id(int(follower)))),
            int(new_joints.id_for_name(old_joints.name_for_id(int(leader)))),
            float(mult),
            float(off),
        )
        for follower, leader, mult, off in zip(
            followers, leaders, multipliers, offsets, strict=True
        )
    )
    return MimicJointCouplingPlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.int64),
        np.asarray([item[2] for item in entries], dtype=np.float64),
        np.asarray([item[3] for item in entries], dtype=np.float64),
    )


def _remap_drives(
    drives: ImplicitJointDrivePlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
) -> ImplicitJointDrivePlan | None:
    if drives is None:
        return None
    old_ids = np.asarray(drives.joint_ids, dtype=np.int64)
    stiffness = np.asarray(drives.stiffness, dtype=np.float64)
    damping = np.asarray(drives.damping, dtype=np.float64)
    lower = np.asarray(drives.effort_lower, dtype=np.float64)
    upper = np.asarray(drives.effort_upper, dtype=np.float64)
    entries = sorted(
        (
            int(new_joints.id_for_name(old_joints.name_for_id(int(identifier)))),
            float(k),
            float(c),
            float(low),
            float(high),
        )
        for identifier, k, c, low, high in zip(
            old_ids, stiffness, damping, lower, upper, strict=True
        )
    )
    return ImplicitJointDrivePlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.float64),
        np.asarray([item[2] for item in entries], dtype=np.float64),
        np.asarray([item[3] for item in entries], dtype=np.float64),
        np.asarray([item[4] for item in entries], dtype=np.float64),
        mode=drives.mode,
    )


def _remap_joint_friction(
    joint_friction: JointFrictionPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
) -> JointFrictionPlan | None:
    if joint_friction is None:
        return None
    old_ids = np.asarray(joint_friction.joint_ids, dtype=np.int64)
    dry = np.asarray(joint_friction.dry_friction, dtype=np.float64)
    load = np.asarray(joint_friction.load_coefficient, dtype=np.float64)
    entries = sorted(
        (
            int(new_joints.id_for_name(old_joints.name_for_id(int(identifier)))),
            float(d_val),
            float(l_val),
        )
        for identifier, d_val, l_val in zip(old_ids, dry, load, strict=True)
    )
    return JointFrictionPlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.float64),
        np.asarray([item[2] for item in entries], dtype=np.float64),
    )


def _remap_velocity_limits(
    velocity_limits: JointVelocityLimitPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
) -> JointVelocityLimitPlan | None:
    if velocity_limits is None:
        return None
    old_ids = np.asarray(velocity_limits.joint_ids, dtype=np.int64)
    lower = np.asarray(velocity_limits.lower_velocity, dtype=np.float64)
    upper = np.asarray(velocity_limits.upper_velocity, dtype=np.float64)
    entries = sorted(
        (
            int(new_joints.id_for_name(old_joints.name_for_id(int(identifier)))),
            float(low),
            float(high),
        )
        for identifier, low, high in zip(old_ids, lower, upper, strict=True)
    )
    return JointVelocityLimitPlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.float64),
        np.asarray([item[2] for item in entries], dtype=np.float64),
    )


def _model_base_name(model: NativeRobotModel, /) -> str:
    raw = str(model.particles.key.name)
    return raw[: -len("-links")] if raw.endswith("-links") else raw


def _parent_frame_pose(
    model: NativeRobotModel, parent_frame: str, /
) -> tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame_name = str(parent_frame)
    if frame_name not in model.frames.names.names:
        raise ValueError(f"Unknown parent_frame {frame_name!r}.")
    frame_index = int(model.frames.names.id_for_name(frame_name))
    body_id = int(np.asarray(model.frames.body_ids, dtype=np.int64)[frame_index])
    body_name = model.body_names.name_for_id(body_id)
    t_bf = np.asarray(model.frames.translation, dtype=np.float64)[frame_index]
    q_bf = np.asarray(model.frames.orientation, dtype=np.float64)[frame_index]
    p_wb = np.asarray(model.reference.position, dtype=np.float64)[body_id]
    q_wb = np.asarray(model.reference.orientation, dtype=np.float64)[body_id]
    return body_id, body_name, t_bf, q_bf, p_wb, q_wb


def _remap_collision(
    collision: RobotCollisionGeometryPlan | None,
    old_bodies: RobotNameIDMap,
    new_bodies: RobotNameIDMap,
    /,
    *,
    shifted_body: str | None = None,
    com_shift: np.ndarray | None = None,
) -> RobotCollisionGeometryPlan | None:
    if collision is None:
        return None
    old_ids = np.asarray(collision.body_ids, dtype=np.int64)
    new_ids = np.asarray(
        [
            int(new_bodies.id_for_name(old_bodies.name_for_id(int(item))))
            for item in old_ids
        ],
        dtype=np.int64,
    )
    first = np.asarray(collision.local_first, dtype=np.float64).copy()
    second = np.asarray(collision.local_second, dtype=np.float64).copy()
    if shifted_body is not None and com_shift is not None:
        shifted_id = int(new_bodies.id_for_name(shifted_body))
        mask = new_ids == shifted_id
        first[mask] = first[mask] - com_shift[None, :]
        second[mask] = second[mask] - com_shift[None, :]
    old_pairs = np.asarray(collision.excluded_body_pairs, dtype=np.int64)
    new_pairs = np.asarray(
        [
            [
                int(new_bodies.id_for_name(old_bodies.name_for_id(int(left)))),
                int(new_bodies.id_for_name(old_bodies.name_for_id(int(right)))),
            ]
            for left, right in old_pairs
        ],
        dtype=np.int64,
    ).reshape((-1, 2))
    return RobotCollisionGeometryPlan(
        collision.names,
        collision.kinds,
        new_ids,
        first,
        second,
        np.asarray(collision.radii, dtype=np.float64),
        np.asarray(collision.material_ids, dtype=np.int64),
        materials=collision.materials,
        plane_names=collision.plane_names,
        plane_normals=np.asarray(collision.plane_normals, dtype=np.float64),
        plane_offsets=np.asarray(collision.plane_offsets, dtype=np.float64),
        plane_material_ids=np.asarray(collision.plane_material_ids, dtype=np.int64),
        excluded_body_pairs=new_pairs,
        contact_law=collision.contact_law,
    )


def _remap_damping(
    damping: ScalarJointDampingPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
    *,
    extra: tuple[str, float] | None = None,
) -> ScalarJointDampingPlan | None:
    entries: list[tuple[int, float]] = []
    if damping is not None:
        old_ids = np.asarray(damping.joint_ids, dtype=np.int64)
        coeffs = np.asarray(damping.damping, dtype=np.float64)
        for identifier, coefficient in zip(old_ids, coeffs, strict=True):
            name = old_joints.name_for_id(int(identifier))
            entries.append((int(new_joints.id_for_name(name)), float(coefficient)))
    if extra is not None:
        entries.append((int(new_joints.id_for_name(extra[0])), float(extra[1])))
    if not entries:
        return None
    entries.sort(key=lambda item: item[0])
    return ScalarJointDampingPlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.float64),
        implicit=False if damping is None else damping.implicit,
    )


def _remap_stops(
    stops: ReducedJointStopPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
) -> ReducedJointStopPlan | None:
    if stops is None:
        return None
    old_ids = np.asarray(stops.joint_ids, dtype=np.int64)
    lower = np.asarray(stops.lower, dtype=np.float64)
    upper = np.asarray(stops.upper, dtype=np.float64)
    entries = sorted(
        (
            int(new_joints.id_for_name(old_joints.name_for_id(int(identifier)))),
            float(low),
            float(high),
        )
        for identifier, low, high in zip(old_ids, lower, upper, strict=True)
    )
    return ReducedJointStopPlan(
        np.asarray([item[0] for item in entries], dtype=np.int64),
        np.asarray([item[1] for item in entries], dtype=np.float64),
        np.asarray([item[2] for item in entries], dtype=np.float64),
    )


def _remap_motors(
    actuator_names: RobotNameIDMap,
    motors: ScalarJointMotorPlan | None,
    old_joints: RobotNameIDMap,
    new_joints: RobotNameIDMap,
    /,
    *,
    extra: tuple[str, str, float] | None = None,
) -> tuple[RobotNameIDMap | None, ScalarJointMotorPlan | None]:
    rows: list[tuple[str, int, float, float, float, float]] = []
    if motors is not None:
        joint_ids = np.asarray(motors.joint_ids, dtype=np.int64)
        gears = np.asarray(motors.gear, dtype=np.float64)
        lowers = np.asarray(motors.command_lower, dtype=np.float64)
        uppers = np.asarray(motors.command_upper, dtype=np.float64)
        limits = np.asarray(motors.effort_limit, dtype=np.float64)
        for index, act_name in enumerate(actuator_names.names):
            joint_name = old_joints.name_for_id(int(joint_ids[index]))
            rows.append(
                (
                    act_name,
                    int(new_joints.id_for_name(joint_name)),
                    float(gears[index]),
                    float(lowers[index]),
                    float(uppers[index]),
                    float(limits[index]),
                )
            )
    if extra is not None:
        act_name, joint_name, limit = extra
        if any(row[0] == act_name for row in rows):
            raise ValueError(f"Actuator name {act_name!r} already exists on the model.")
        rows.append(
            (
                act_name,
                int(new_joints.id_for_name(joint_name)),
                1.0,
                -math.inf,
                math.inf,
                float(limit),
            )
        )
    if not rows:
        return None, None
    rows.sort(key=lambda item: item[0])
    new_names = RobotNameIDMap(tuple(row[0] for row in rows))
    new_plan = ScalarJointMotorPlan(
        np.asarray([row[1] for row in rows], dtype=np.int64),
        np.asarray([row[2] for row in rows], dtype=np.float64),
        effort_limit=np.asarray([row[5] for row in rows], dtype=np.float64),
        command_lower=np.asarray([row[3] for row in rows], dtype=np.float64),
        command_upper=np.asarray([row[4] for row in rows], dtype=np.float64),
    )
    return new_names, new_plan


def _parallel_axis_shift(mass: float, displacement: np.ndarray, /) -> np.ndarray:
    return mass * (
        float(displacement @ displacement) * np.eye(3, dtype=np.float64)
        - np.outer(displacement, displacement)
    )


def _frame_plan_from_entries(
    entries: Sequence[tuple[str, int, np.ndarray, np.ndarray]], /
) -> RobotFramePlan:
    ordered = sorted(entries, key=lambda item: item[0])
    return RobotFramePlan(
        RobotNameIDMap(tuple(item[0] for item in ordered)),
        np.asarray([item[1] for item in ordered], dtype=np.int64),
        np.asarray([item[2] for item in ordered], dtype=np.float64).reshape((-1, 3)),
        np.asarray([item[3] for item in ordered], dtype=np.float64).reshape((-1, 4)),
    )


@checked
def graft_rigid_payload(
    model: NativeRobotModel,
    /,
    *,
    parent_frame: str,
    payload_name: str,
    mass_kg: float,
    com_in_frame_m: ConvertibleToArray,
    inertia_about_com_kg_m2: ConvertibleToArray,
    extra_frames: Sequence[tuple[str, ConvertibleToArray, ConvertibleToArray]] = (),
) -> NativeRobotModel:
    """Weld a rigid payload onto ``parent_frame``'s owning body via Steiner's theorem.

    Updates the owning body's composite mass, center of mass, and COM inertia
    tensor while shifting all frames and collision primitives attached to that
    body so every physical world pose is preserved exactly, then re-lowers
    through `lower_native_robot_tree`. Adds a frame named ``payload_name`` at
    the payload COM (oriented with ``parent_frame``) plus any ``extra_frames``
    specified as ``(name, translation_in_frame_m, orientation_in_frame_wxyz)``.
    """

    payload = str(payload_name)
    if not payload or payload != payload.strip():
        raise ValueError("payload_name must be non-empty and unpadded.")
    if isinstance(mass_kg, (bool, np.bool_)):
        raise TypeError("mass_kg must be a real float, not bool.")
    mass_p = float(mass_kg)
    if not math.isfinite(mass_p) or mass_p <= 0.0:
        raise ValueError("mass_kg must be finite and strictly positive.")
    com_f = _host_points(
        np.asarray(com_in_frame_m, dtype=np.float64)[None, :], 1, 3, "com_in_frame_m"
    )[0]
    inertia_f = _validated_spd_inertia(inertia_about_com_kg_m2, "inertia_about_com_kg_m2")
    extras = _validated_extra_frames(extra_frames)
    existing_frame_names = set(model.frames.names.names)
    if payload in existing_frame_names:
        raise ValueError(f"Frame name {payload!r} already exists on the model.")
    for extra_name, _, _ in extras:
        if extra_name == payload or extra_name in existing_frame_names:
            raise ValueError(
                f"Frame name {extra_name!r} collides with an existing frame."
            )
    body_id, body_name, t_bf, q_bf, p_wb, q_wb = _parent_frame_pose(model, parent_frame)
    r_bf = _quaternion_to_rotation_host(q_bf)
    r_wb = _quaternion_to_rotation_host(q_wb)
    masses = np.asarray(model.particles.masses, dtype=np.float64).copy()
    inertias = np.asarray(model.bodies.inertia_com, dtype=np.float64).copy()
    positions = np.asarray(model.reference.position, dtype=np.float64).copy()
    orientations = np.asarray(model.reference.orientation, dtype=np.float64).copy()
    m0 = float(masses[body_id])
    r_p = t_bf + r_bf @ com_f
    i_p = r_bf @ inertia_f @ r_bf.T
    m_new = m0 + mass_p
    delta_c = (mass_p / m_new) * r_p
    d0 = -delta_c
    dp = r_p - delta_c
    composite_inertia = (
        inertias[body_id]
        + _parallel_axis_shift(m0, d0)
        + i_p
        + _parallel_axis_shift(mass_p, dp)
    )
    masses[body_id] = m_new
    inertias[body_id] = 0.5 * (composite_inertia + composite_inertia.T)
    positions[body_id] = p_wb + r_wb @ delta_c
    old_frame_bodies = np.asarray(model.frames.body_ids, dtype=np.int64)
    old_frame_trans = np.asarray(model.frames.translation, dtype=np.float64)
    old_frame_quats = np.asarray(model.frames.orientation, dtype=np.float64)
    frame_entries: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for index, name in enumerate(model.frames.names.names):
        owner = int(old_frame_bodies[index])
        translation = (
            old_frame_trans[index] - delta_c
            if owner == body_id
            else old_frame_trans[index]
        )
        frame_entries.append((name, owner, translation, old_frame_quats[index]))
    frame_entries.append((payload, body_id, dp, q_bf))
    for extra_name, extra_pos, extra_quat in extras:
        frame_entries.append(
            (
                extra_name,
                body_id,
                t_bf + r_bf @ extra_pos - delta_c,
                _quaternion_multiply_host(q_bf, extra_quat),
            )
        )
    tree_joints, loop_joints = _extract_native_joints(model)
    root_names = tuple(
        model.body_names.name_for_id(rid) for rid in model.articulation.root_body_ids
    )
    root_motions = model.articulation.root_motions
    return lower_native_robot_tree(
        f"{_model_base_name(model)}+{payload}",
        model.body_names,
        masses,
        inertias,
        positions,
        orientations,
        root_names[0],
        tree_joints,
        model.dimensions,
        _frame_plan_from_entries(frame_entries),
        root_motion=root_motions[0],
        root_body_names=None if len(root_names) == 1 else root_names,
        root_motions=None if len(root_names) == 1 else root_motions,
        loop_joints=loop_joints,
        actuator_names=None if model.motors is None else model.actuator_names,
        motors=model.motors,
        damping=model.damping,
        stops=model.stops,
        collision=_remap_collision(
            model.collision,
            model.body_names,
            model.body_names,
            shifted_body=body_name,
            com_shift=delta_c,
        ),
        mimics=model.mimics,
        armature=model.armature,
        drives=model.drives,
        joint_friction=model.joint_friction,
        velocity_limits=model.velocity_limits,
    )


def _real_float_scalar(value: float, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real float, not bool.")
    return float(value)


def _validate_spinner_parameters(
    spinner_name: str,
    spin_axis_in_frame: ConvertibleToArray,
    rotor_mass_kg: float,
    rotor_inertia_about_com_kg_m2: ConvertibleToArray,
    com_offset_in_frame_m: ConvertibleToArray,
    max_spin_rate_rad_s: float,
    imbalance_residue_limit: float,
    damping: float,
    effort_limit: float,
    /,
) -> tuple[str, float, np.ndarray, np.ndarray, np.ndarray, float, float]:
    name = str(spinner_name)
    if not name or name != name.strip():
        raise ValueError("spinner_name must be non-empty and unpadded.")
    mass = _real_float_scalar(rotor_mass_kg, "rotor_mass_kg")
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("rotor_mass_kg must be finite and strictly positive.")
    inertia = _validated_spd_inertia(
        rotor_inertia_about_com_kg_m2, "rotor_inertia_about_com_kg_m2"
    )
    axis_raw = _host_points(
        np.asarray(spin_axis_in_frame, dtype=np.float64)[None, :],
        1,
        3,
        "spin_axis_in_frame",
    )[0]
    axis_norm = float(np.linalg.norm(axis_raw))
    if axis_norm <= np.finfo(np.float64).eps:
        raise ValueError("spin_axis_in_frame must be a nonzero vector.")
    spin_axis = axis_raw / axis_norm
    com_offset = _host_points(
        np.asarray(com_offset_in_frame_m, dtype=np.float64)[None, :],
        1,
        3,
        "com_offset_in_frame_m",
    )[0]
    omega_max = _real_float_scalar(max_spin_rate_rad_s, "max_spin_rate_rad_s")
    if not math.isfinite(omega_max) or omega_max < 0.0:
        raise ValueError("max_spin_rate_rad_s must be finite and nonnegative.")
    limit = _real_float_scalar(imbalance_residue_limit, "imbalance_residue_limit")
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError("imbalance_residue_limit must be finite and nonnegative.")
    radial_offset = com_offset - float(com_offset @ spin_axis) * spin_axis
    r_perp = float(np.linalg.norm(radial_offset))
    imbalance_load = mass * r_perp * (omega_max * omega_max)
    allowed_load = limit * mass * _STANDARD_GRAVITY_M_S2
    if imbalance_load > allowed_load:
        raise ValueError(
            f"Spinner {name!r} rotating radial imbalance load {imbalance_load:.6g} N "
            f"exceeds allowed limit {allowed_load:.6g} N "
            f"(r_perp={r_perp:.6g} m, max_spin_rate_rad_s={omega_max:.6g} rad/s, "
            f"imbalance_residue_limit={limit:.6g})."
        )
    damping_ = _real_float_scalar(damping, "damping")
    if not math.isfinite(damping_) or damping_ < 0.0:
        raise ValueError("damping must be finite and nonnegative.")
    effort_ = _real_float_scalar(effort_limit, "effort_limit")
    if math.isnan(effort_) or effort_ < 0.0:
        raise ValueError("effort_limit must be nonnegative and not NaN.")
    return name, mass, inertia, spin_axis, com_offset, damping_, effort_


def _validate_spinner_names(
    model: NativeRobotModel,
    name: str,
    extra_frames: Sequence[tuple[str, ConvertibleToArray, ConvertibleToArray]],
    /,
) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    if name in model.body_names.names:
        raise ValueError(f"Body name {name!r} already exists on the model.")
    if name in model.joint_names.names:
        raise ValueError(f"Joint name {name!r} already exists on the model.")
    existing_frame_names = set(model.frames.names.names)
    if name in existing_frame_names:
        raise ValueError(f"Frame name {name!r} already exists on the model.")
    extras = _validated_extra_frames(extra_frames)
    for extra_name, _, _ in extras:
        if extra_name == name or extra_name in existing_frame_names:
            raise ValueError(
                f"Frame name {extra_name!r} collides with an existing frame."
            )
    return extras


def _append_spinner_body_arrays(
    model: NativeRobotModel,
    name: str,
    mass: float,
    inertia: np.ndarray,
    rotor_position: np.ndarray,
    rotor_orientation: np.ndarray,
    /,
) -> tuple[RobotNameIDMap, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    new_body_names = RobotNameIDMap(tuple(sorted(model.body_names.names + (name,))))
    new_count = new_body_names.count
    old_masses = np.asarray(model.particles.masses, dtype=np.float64)
    old_inertias = np.asarray(model.bodies.inertia_com, dtype=np.float64)
    old_positions = np.asarray(model.reference.position, dtype=np.float64)
    old_orientations = np.asarray(model.reference.orientation, dtype=np.float64)
    masses = np.empty((new_count,), dtype=np.float64)
    inertias = np.empty((new_count, 3, 3), dtype=np.float64)
    positions = np.empty((new_count, 3), dtype=np.float64)
    orientations = np.empty((new_count, 4), dtype=np.float64)
    for new_index, body_name in enumerate(new_body_names.names):
        if body_name == name:
            masses[new_index] = mass
            inertias[new_index] = inertia
            positions[new_index] = rotor_position
            orientations[new_index] = rotor_orientation
        else:
            old_index = int(model.body_names.id_for_name(body_name))
            masses[new_index] = old_masses[old_index]
            inertias[new_index] = old_inertias[old_index]
            positions[new_index] = old_positions[old_index]
            orientations[new_index] = old_orientations[old_index]
    return new_body_names, masses, inertias, positions, orientations


def _remap_frames_with_spinner(
    model: NativeRobotModel,
    new_body_names: RobotNameIDMap,
    name: str,
    extras: tuple[tuple[str, np.ndarray, np.ndarray], ...],
    com_offset: np.ndarray,
    /,
) -> RobotFramePlan:
    rotor_body_id = int(new_body_names.id_for_name(name))
    old_frame_bodies = np.asarray(model.frames.body_ids, dtype=np.int64)
    old_frame_trans = np.asarray(model.frames.translation, dtype=np.float64)
    old_frame_quats = np.asarray(model.frames.orientation, dtype=np.float64)
    frame_entries: list[tuple[str, int, np.ndarray, np.ndarray]] = [
        (
            frame_name,
            int(
                new_body_names.id_for_name(
                    model.body_names.name_for_id(int(old_frame_bodies[index]))
                )
            ),
            old_frame_trans[index],
            old_frame_quats[index],
        )
        for index, frame_name in enumerate(model.frames.names.names)
    ]
    frame_entries.append(
        (name, rotor_body_id, np.zeros((3,), dtype=np.float64), _IDENTITY_QUATERNION)
    )
    for extra_name, extra_pos, extra_quat in extras:
        frame_entries.append(
            (extra_name, rotor_body_id, extra_pos - com_offset, extra_quat)
        )
    return _frame_plan_from_entries(frame_entries)


@checked
def mount_spinner_rotor(
    model: NativeRobotModel,
    /,
    *,
    parent_frame: str,
    spinner_name: str,
    spin_axis_in_frame: ConvertibleToArray,
    rotor_mass_kg: float,
    rotor_inertia_about_com_kg_m2: ConvertibleToArray,
    com_offset_in_frame_m: ConvertibleToArray = (0.0, 0.0, 0.0),
    max_spin_rate_rad_s: float = 0.0,
    imbalance_residue_limit: float = 1.0e-3,
    damping: float = 0.0,
    effort_limit: float = math.inf,
    extra_frames: Sequence[tuple[str, ConvertibleToArray, ConvertibleToArray]] = (),
) -> NativeRobotModel:
    """Mount a continuous spinning rotor body on ``parent_frame`` via a hinge joint.

    Validates positive mass, SPD inertia tensor, and rotating radial imbalance
    ``m * r_perp * omega_max^2 <= imbalance_residue_limit * m * 9.80665``.
    Preserves full 3x3 rotor inertia (including transverse anisotropy and
    gyroscopic reaction coupling onto the parent link through ABA/RNEA), adds
    a frame named ``spinner_name`` at the rotor COM plus any ``extra_frames``
    expressed in ``parent_frame`` at zero spin angle, and re-lowers through
    `lower_native_robot_tree`.
    """

    name, mass, inertia, spin_axis, com_offset, damping_, effort_ = (
        _validate_spinner_parameters(
            spinner_name,
            spin_axis_in_frame,
            rotor_mass_kg,
            rotor_inertia_about_com_kg_m2,
            com_offset_in_frame_m,
            max_spin_rate_rad_s,
            imbalance_residue_limit,
            damping,
            effort_limit,
        )
    )
    extras = _validate_spinner_names(model, name, extra_frames)
    _, parent_body_name, t_bf, q_bf, p_wb, q_wb = _parent_frame_pose(model, parent_frame)
    r_wb = _quaternion_to_rotation_host(q_wb)
    p_wf = p_wb + r_wb @ t_bf
    q_wf = _quaternion_multiply_host(q_wb, q_bf)
    r_wf = _quaternion_to_rotation_host(q_wf)
    rotor_position = p_wf + r_wf @ com_offset
    world_axis = r_wf @ spin_axis
    world_axis = world_axis / np.linalg.norm(world_axis)

    new_body_names, masses, inertias, positions, orientations = (
        _append_spinner_body_arrays(model, name, mass, inertia, rotor_position, q_wf)
    )
    spinner_joint = NativeTreeJoint(
        name,
        "hinge",
        parent_body_name,
        name,
        anchor=(float(p_wf[0]), float(p_wf[1]), float(p_wf[2])),
        axis=(float(world_axis[0]), float(world_axis[1]), float(world_axis[2])),
    )
    old_tree_joints, loop_joints = _extract_native_joints(model)
    tree_joints = old_tree_joints + (spinner_joint,)
    new_joint_names = RobotNameIDMap(
        tuple(sorted(joint.name for joint in (*tree_joints, *loop_joints)))
    )
    new_frames = _remap_frames_with_spinner(
        model, new_body_names, name, extras, com_offset
    )
    extra_motor = (
        (f"{name}_motor", name, effort_)
        if model.motors is not None or math.isfinite(effort_)
        else None
    )
    new_actuator_names, new_motors = _remap_motors(
        model.actuator_names,
        model.motors,
        model.joint_names,
        new_joint_names,
        extra=extra_motor,
    )
    root_names = tuple(
        model.body_names.name_for_id(rid) for rid in model.articulation.root_body_ids
    )
    root_motions = model.articulation.root_motions
    return lower_native_robot_tree(
        f"{_model_base_name(model)}+{name}",
        new_body_names,
        masses,
        inertias,
        positions,
        orientations,
        root_names[0],
        tree_joints,
        model.dimensions,
        new_frames,
        root_motion=root_motions[0],
        root_body_names=None if len(root_names) == 1 else root_names,
        root_motions=None if len(root_names) == 1 else root_motions,
        loop_joints=loop_joints,
        actuator_names=new_actuator_names,
        motors=new_motors,
        damping=_remap_damping(
            model.damping,
            model.joint_names,
            new_joint_names,
            extra=(name, damping_) if damping_ > 0.0 else None,
        ),
        stops=_remap_stops(model.stops, model.joint_names, new_joint_names),
        collision=_remap_collision(model.collision, model.body_names, new_body_names),
        mimics=_remap_mimics(model.mimics, model.joint_names, new_joint_names),
        armature=_remap_armature(
            model.armature,
            model.joint_names,
            new_joint_names,
            root_names,
            root_motions,
            old_tree_joints,
            tree_joints,
        ),
        drives=_remap_drives(model.drives, model.joint_names, new_joint_names),
        joint_friction=_remap_joint_friction(
            model.joint_friction, model.joint_names, new_joint_names
        ),
        velocity_limits=_remap_velocity_limits(
            model.velocity_limits, model.joint_names, new_joint_names
        ),
    )


SourceEvidence = TypeVar("SourceEvidence", bound=AbstractRobotSourceEvidence)


class RobotAdaptation(StrictModule, NonTrainableState, Generic[SourceEvidence]):
    """One source adaptation: the native model, its report, and source evidence.

    The evidence type is the adapter's own format evidence, so consumers keep
    its exact source fields while the model stays source-neutral.
    """

    model: NativeRobotModel
    report: AdapterReport
    evidence: SourceEvidence

    def __init__(
        self,
        model: NativeRobotModel,
        report: AdapterReport,
        evidence: SourceEvidence,
        /,
    ) -> None:
        if not isinstance(model, NativeRobotModel):
            raise TypeError("model must be a NativeRobotModel.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be an AdapterReport.")
        if not isinstance(evidence, AbstractRobotSourceEvidence):
            raise TypeError("evidence must be robot source evidence.")
        if not report.valid:
            raise ValueError("A robot adaptation requires a valid adapter report.")
        if report.target_id != model.model_id or evidence.target_id != model.model_id:
            raise ValueError("Adapter report and evidence must target the native model.")
        if report.source_id != evidence.source_id:
            raise ValueError("Adapter report and evidence must share one source.")
        self.model = model
        self.report = report
        self.evidence = evidence


__all__ = [
    "AbstractRobotSourceEvidence",
    "NativeRobotModel",
    "NativeRobotModelManifest",
    "NativeTreeJoint",
    "NativeTreeJointKind",
    "PreparedNativeRobotModel",
    "RobotAdaptation",
    "RobotCollisionGeometryPlan",
    "RobotContactLaw",
    "RobotContactMaterialTable",
    "RobotFramePlan",
    "RobotNameIDMap",
    "graft_rigid_payload",
    "lower_native_robot_tree",
    "mount_spinner_rotor",
]
