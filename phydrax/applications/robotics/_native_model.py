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
from ...discretization.particle._core import ParticleDiscretization, ParticleSetPlan
from ...discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from ...discretization.particle._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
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
from ...typing import checked, parse


type RobotContactLaw = Literal["inelastic-coulomb-hard-contact"]

_UNIT_TOLERANCE = 1.0e-12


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
    "lower_native_robot_tree",
]
