#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Source-neutral executable native robot model.

`NativeRobotModel` is the single model authority consumed by native robot
execution, whether it was constructed directly or produced by a source adapter.
It composes the existing native owners rather than redefining their physics:
particle masses, COM-centered rigid-body inertias, the rigid-joint graph, the
fixed-base reduced articulation and its zero-configuration reference, plus the
stateless joint motor, viscous damping, unilateral stop, and collision
declarations owned by their substrates.

Body, joint, frame, actuator, and collision-primitive identities are explicit
sorted-name maps; numerical arrays are ordered by those identities, never by
source position. A direct model carries no adapter report. A source adapter
returns `RobotAdaptation`, which pairs the same model type with its genuine
`AdapterReport` and source evidence.

The articulation root must be an active fixed body with its own declared
positive mass properties. A massless world anchor is refused rather than given
an invented mass: the reduced owners represent the root as a physical body.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import assert_never, Generic, Literal, TypeVar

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
    PreparedScalarJointDamping,
    PreparedScalarJointMotors,
    ScalarJointDampingPlan,
    ScalarJointMotorPlan,
)
from ...discretization.particle._rigid_joints import (
    FixedJointSetPlan,
    HingeJointSetPlan,
    PreparedRigidJointGraph,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)
from ...discretization.particle._rigid_unilateral import (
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
    capabilities: tuple[str, ...] = eqx.field(static=True)
    components: tuple[tuple[str, str], ...] = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        counts: Sequence[int],
        capabilities: Sequence[str],
        components: Sequence[tuple[str, str]],
        /,
    ) -> None:
        values = tuple(int(value) for value in counts)
        if len(values) != 11 or any(value < 0 for value in values):
            raise ValueError("Native robot manifests require eleven nonnegative counts.")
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
        self.capabilities = capabilities_
        self.components = components_
        self.model_id = canonical_fingerprint(
            {
                "kind": "native-robot-model",
                "counts": list(values),
                "capabilities": list(capabilities_),
                "components": [list(item) for item in components_],
            }
        )


def _graph_joint_ids(
    joints: RigidJointGraphPlan, /
) -> tuple[set[int], set[int], set[int]]:
    if joints.ball is not None or joints.distance is not None:
        raise ValueError(
            "The native robot profile admits only fixed, hinge, and prismatic joints."
        )
    groups = (joints.fixed, joints.hinge, joints.prismatic)
    fixed, hinge, prismatic = (
        set() if group is None else {int(item) for item in np.asarray(group.joint_ids)}
        for group in groups
    )
    return fixed, hinge, prismatic


def _require_scalar_joints(name: str, joint_ids: Array, scalar: set[int], /) -> None:
    requested = {int(item) for item in np.asarray(joint_ids)}
    if not requested <= scalar:
        raise ValueError(
            f"{name} must reference hinge or prismatic joints: "
            f"{sorted(requested - scalar)!r}."
        )


def _require_bodies(name: str, body_ids: Array, bodies: set[int], /) -> None:
    requested = {int(item) for item in np.asarray(body_ids).reshape((-1,))}
    if not requested <= bodies:
        raise ValueError(
            f"{name} reference unknown body IDs {sorted(requested - bodies)!r}."
        )


def _canonical_moving_joint_ids(
    articulation: ReducedArticulationPlan, scalar_joint_ids: set[int], /
) -> tuple[int, ...]:
    """Return moving joint IDs in `PreparedReducedArticulation` BFS DOF order."""

    root = articulation.root_body_id
    parent_ids = [
        int(value) for value in np.asarray(articulation.parent_body_ids, dtype=np.int64)
    ]
    child_ids = [
        int(value) for value in np.asarray(articulation.child_body_ids, dtype=np.int64)
    ]
    joint_ids = [
        int(value) for value in np.asarray(articulation.joint_ids, dtype=np.int64)
    ]
    remaining = list(range(len(joint_ids)))
    reached = {root}
    ordered_moving: list[int] = []
    while remaining:
        ready = [
            edge
            for edge in remaining
            if parent_ids[edge] in reached and child_ids[edge] not in reached
        ]
        if not ready:
            break
        for edge in ready:
            reached.add(child_ids[edge])
            if joint_ids[edge] in scalar_joint_ids:
                ordered_moving.append(joint_ids[edge])
            remaining.remove(edge)
    return tuple(ordered_moving)


def _validated_dof_armature(
    value: ArrayLike | None, dof_count: int, /
) -> np.ndarray | None:
    if value is None:
        return None
    raw = np.asarray(value)
    if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
        raise TypeError("dof_armature must be a real numeric array.")
    armature = raw.astype(np.float64, copy=False)
    if armature.shape != (dof_count,):
        raise ValueError(f"dof_armature must have shape ({dof_count},).")
    if not np.all(np.isfinite(armature)) or np.any(armature < 0.0):
        raise ValueError("dof_armature must be finite and nonnegative.")
    return armature


class NativeRobotModel(StrictModule, NonTrainableState):
    """The executable native fixed-base robot model.

    ``reference`` is the zero-configuration COM-centered pose used to prepare
    both the joint graph and the articulation. Body IDs equal the IDs of
    ``body_names`` and joint IDs those of ``joint_names``. ``motors`` rows are
    in ``actuator_names`` ID order. ``dof_armature`` holds optional nonnegative
    diagonal reflected joint inertia in prepared articulation DOF order.
    Optional components are ``None`` when the model does not execute them;
    nothing is inferred from source limits.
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
    dof_armature: Array | None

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
        dof_armature: ArrayLike | None = None,
    ) -> None:
        actuators = RobotNameIDMap(()) if actuator_names is None else actuator_names
        body_ids = np.asarray(particles.particle_ids, dtype=np.int64)
        if body_ids.tolist() != list(body_names.ids):
            raise ValueError("Particle IDs must equal the body-name IDs in order.")
        body_set = set(body_names.ids)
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
        root = articulation.root_body_id
        if root not in body_set:
            raise ValueError("The articulation root is not a declared body.")
        root_index = body_names.ids.index(root)
        if not bool(np.asarray(bodies.fixed_mask)[root_index]):
            raise ValueError("The articulation root must be a fixed body.")
        if not float(np.asarray(particles.masses)[root_index]) > 0.0:
            raise ValueError(
                "A massless world anchor is not a supported native root; declare "
                "a physical fixed base link with its own mass properties."
            )
        fixed, hinge, prismatic = _graph_joint_ids(joints)
        graph_joints = fixed | hinge | prismatic
        if sorted(graph_joints) != list(joint_names.ids):
            raise ValueError("Joint-graph IDs must equal the joint-name IDs.")
        if {int(item) for item in np.asarray(articulation.joint_ids)} != graph_joints:
            raise ValueError("The articulation must select every joint-graph edge.")
        scalar = hinge | prismatic
        armature = _validated_dof_armature(dof_armature, len(scalar))
        if (motors is None) != (actuators.count == 0):
            raise ValueError(
                "motors and non-empty actuator_names must be supplied together."
            )
        if motors is not None:
            if motors.count != actuators.count:
                raise ValueError("motors must have one row per actuator name.")
            _require_scalar_joints("motors", motors.joint_ids, scalar)
        if damping is not None:
            _require_scalar_joints("damping", damping.joint_ids, scalar)
        if stops is not None:
            _require_scalar_joints("stops", stops.joint_ids, scalar)
        _require_bodies("frames", frames.body_ids, body_set)
        if collision is not None:
            _require_bodies("collision primitives", collision.body_ids, body_set)
            _require_bodies(
                "excluded collision body pairs", collision.excluded_body_pairs, body_set
            )
        # One string identity covering the array signature and content digest.
        reference_id = canonical_fingerprint(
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
        components = [
            ("particles", particles.plan_id),
            ("bodies", bodies.plan_id),
            ("joints", joints.plan_id),
            ("articulation", articulation.plan_id),
            ("reference", reference_id),
            ("dimensions", dimensions.scale_id),
            ("body_names", body_names.mapping_id),
            ("joint_names", joint_names.mapping_id),
            ("frames", frames.plan_id),
            ("actuator_names", actuators.mapping_id),
        ]
        capabilities = ["fixed-base-reduced-tree"]
        if motors is not None:
            components.append(("motors", motors.plan_id))
            capabilities.append("stateless-scalar-joint-motors")
        if damping is not None:
            components.append(("damping", damping.plan_id))
            capabilities.append("executed-viscous-joint-damping")
        if stops is not None:
            components.append(("stops", stops.plan_id))
            capabilities.append("unilateral-joint-stops")
        if collision is not None:
            components.append(("collision", collision.plan_id))
            capabilities.append(collision.contact_law)
            if collision.count:
                capabilities.append("body-attached-sphere-capsule-collision")
            if collision.plane_count:
                capabilities.append("static-plane-collision")
        if armature is not None and bool(np.any(armature > 0.0)):
            armature_id = canonical_fingerprint(
                {
                    "kind": "robot-dof-armature",
                    "values": array_tree_fingerprint(armature),
                }
            )
            components.append(("dof_armature", armature_id))
            capabilities.append("reflected-joint-armature")
        manifest = NativeRobotModelManifest(
            (
                count,
                joint_names.count,
                len(hinge),
                len(prismatic),
                len(fixed),
                frames.count,
                actuators.count,
                0 if damping is None else damping.count,
                0 if stops is None else stops.count,
                0 if collision is None else collision.count,
                0 if collision is None else collision.plane_count,
            ),
            capabilities,
            components,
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
        self.dof_armature = None if armature is None else jnp.asarray(armature)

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
    dof_armature: Array | None
    prepared_id: str = eqx.field(static=True)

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
        self.dof_armature = model.dof_armature
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-native-robot-model",
                "model": model.model_id,
                "articulation": articulation.prepared_id,
                "coordinates": coordinates.prepared_id,
            }
        )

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
            policy=policy,
            dof_armature=self.dof_armature,
        )

    def mass_matrix(self, configuration: ArrayLike, /) -> ReducedMassMatrixResult:
        """Materialize ``M(q) + diag(dof_armature)`` with SPD evidence."""

        return reduced_mass_matrix(
            self.articulation, configuration, dof_armature=self.dof_armature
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
            dof_armature=self.dof_armature,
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
            dof_armature=self.dof_armature,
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
            power_tolerance=power_tolerance,
            dof_armature=self.dof_armature,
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
            residual_tolerance=residual_tolerance,
            mass_policy=mass_policy,
            dof_armature=self.dof_armature,
        )


type NativeTreeJointKind = Literal["fixed", "hinge", "prismatic"]


class NativeTreeJoint(StrictModule, NonTrainableState):
    """One oriented tree edge at the zero configuration, in world coordinates.

    ``anchor`` is the joint point and ``axis`` the unit hinge/slide axis of
    the zero configuration; both are ignored for fixed joints, whose child is
    welded at its reference pose.
    """

    name: str = eqx.field(static=True)
    kind: NativeTreeJointKind = eqx.field(static=True)
    parent: str = eqx.field(static=True)
    child: str = eqx.field(static=True)
    anchor: tuple[float, float, float] = eqx.field(static=True)
    axis: tuple[float, float, float] = eqx.field(static=True)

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
    ) -> None:
        kind_ = parse(kind, NativeTreeJointKind, "kind")
        anchor_ = _host_points(np.asarray(anchor)[None, :], 1, 3, "anchor")[0]
        axis_ = _host_points(np.asarray(axis)[None, :], 1, 3, "axis")[0]
        if kind_ != "fixed" and abs(float(np.linalg.norm(axis_)) - 1.0) > _UNIT_TOLERANCE:
            raise ValueError("Hinge and prismatic joint axes must be unit vectors.")
        if not str(name) or not str(parent) or not str(child) or parent == child:
            raise ValueError("Tree joints need a name and two distinct body names.")
        self.name = str(name)
        self.kind = kind_
        self.parent = str(parent)
        self.child = str(child)
        self.anchor = (float(anchor_[0]), float(anchor_[1]), float(anchor_[2]))
        self.axis = (float(axis_[0]), float(axis_[1]), float(axis_[2]))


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


def _resolved_tree_armature(
    dof_armature: ArrayLike | Mapping[str, float] | None,
    articulation: ReducedArticulationPlan,
    joint_names: RobotNameIDMap,
    moving_joint_names: set[str],
    scalar_ids: set[int],
    /,
) -> np.ndarray | ArrayLike | None:
    if dof_armature is None or not isinstance(dof_armature, Mapping):
        return dof_armature
    unknown = sorted(set(str(key) for key in dof_armature) - moving_joint_names)
    if unknown:
        raise ValueError(
            f"dof_armature must reference hinge or prismatic joints: {unknown!r}."
        )
    by_name: dict[str, float] = {}
    for key, value in dof_armature.items():
        amount = float(value)
        if not math.isfinite(amount) or amount < 0.0:
            raise ValueError(f"dof_armature for {key!r} must be finite and nonnegative.")
        by_name[str(key)] = amount
    ordered_ids = _canonical_moving_joint_ids(articulation, scalar_ids)
    return np.asarray(
        [
            by_name.get(joint_names.name_for_id(identifier), 0.0)
            for identifier in ordered_ids
        ],
        dtype=np.float64,
    )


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
    actuator_names: RobotNameIDMap | None = None,
    motors: ScalarJointMotorPlan | None = None,
    damping: ScalarJointDampingPlan | None = None,
    stops: ReducedJointStopPlan | None = None,
    collision: RobotCollisionGeometryPlan | None = None,
    dof_armature: ArrayLike | Mapping[str, float] | None = None,
) -> NativeRobotModel:
    """Lower a fixed-base tree of COM-centered bodies into a native model.

    This is the one shared host lowering for source adapters. Arrays are in
    ``body_names`` ID order: masses, COM inertia tensors in body axes, and the
    zero-configuration COM positions and scalar-first body orientations.
    ``joints`` are in the source traversal order used for the articulation;
    joint IDs are the ranks of the sorted joint names. Only ``root_body`` is
    fixed. Body and joint IDs used by the optional components must be the
    ``body_names``/sorted-joint-name IDs. ``dof_armature`` may be an array in
    prepared DOF order or a mapping from moving joint name to nonnegative
    diagonal armature.
    """

    if not isinstance(body_names, RobotNameIDMap):
        raise TypeError("body_names must be a RobotNameIDMap.")
    joints_ = tuple(joints)
    if not all(isinstance(joint, NativeTreeJoint) for joint in joints_):
        raise TypeError("joints must contain NativeTreeJoint values.")
    count = body_names.count
    mass = _host_vector(masses, count, "masses")
    inertia = np.asarray(inertia_body, dtype=np.float64)
    if inertia.shape != (count, 3, 3) or not np.all(np.isfinite(inertia)):
        raise ValueError(f"inertia_body must be finite with shape ({count}, 3, 3).")
    position = _host_points(reference_position, count, 3, "reference_position")
    orientation = _host_points(reference_orientation, count, 4, "reference_orientation")
    if np.any(np.abs(np.linalg.norm(orientation, axis=-1) - 1.0) > _UNIT_TOLERANCE):
        raise ValueError("Reference orientations must be unit quaternions.")
    joint_names = RobotNameIDMap(tuple(sorted(joint.name for joint in joints_)))
    known = frozenset(body_names.names)
    if root_body not in known or any(
        joint.parent not in known or joint.child not in known for joint in joints_
    ):
        raise ValueError("Tree joints and the root must reference declared bodies.")
    body_ids = np.asarray(body_names.ids, dtype=np.int64)
    particles = ParticleSetPlan(
        body_ids,
        mass,
        ambient_dimension=3,
        name=f"{name}-links",
        domain_labels=("rigid_body", "robot_link"),
        coordinate_dtype="float64",
    )
    bodies = RigidBodySetPlan(
        np.zeros((count,), dtype=np.int64),
        inertia,
        fixed_mask=body_ids == int(body_names.id_for_name(root_body)),
        name=f"{name}-rigid-bodies",
    )
    reference = RigidBodyKinematics(
        jnp.asarray(position),
        jnp.zeros((count, 3), dtype=jnp.asarray(position).dtype),
        jnp.asarray(orientation),
        jnp.zeros((count, 3), dtype=jnp.asarray(position).dtype),
    )
    groups: dict[NativeTreeJointKind, list[NativeTreeJoint]] = {
        "fixed": [],
        "hinge": [],
        "prismatic": [],
    }
    for joint in joints_:
        groups[joint.kind].append(joint)
    fixed = groups["fixed"]
    hinge = groups["hinge"]
    prismatic = groups["prismatic"]
    fixed_arrays = _joint_set_arrays(fixed, joint_names, body_names)
    hinge_arrays = _joint_set_arrays(hinge, joint_names, body_names)
    prismatic_arrays = _joint_set_arrays(prismatic, joint_names, body_names)
    graph = RigidJointGraphPlan(
        fixed=None if not fixed else FixedJointSetPlan(*fixed_arrays[:3]),
        hinge=None if not hinge else HingeJointSetPlan(*hinge_arrays),
        prismatic=None if not prismatic else PrismaticJointSetPlan(*prismatic_arrays),
    )
    articulation = ReducedArticulationPlan(
        int(body_names.id_for_name(root_body)),
        np.asarray([joint_names.id_for_name(joint.name) for joint in joints_], np.int64),
        np.asarray([body_names.id_for_name(joint.parent) for joint in joints_], np.int64),
        np.asarray([body_names.id_for_name(joint.child) for joint in joints_], np.int64),
    )
    moving_names = {joint.name for joint in hinge + prismatic}
    scalar_ids = {int(joint_names.id_for_name(item)) for item in moving_names}
    resolved_armature = _resolved_tree_armature(
        dof_armature, articulation, joint_names, moving_names, scalar_ids
    )
    return NativeRobotModel(
        particles,
        bodies,
        graph,
        articulation,
        reference,
        dimensions,
        body_names,
        joint_names,
        frames,
        actuator_names=actuator_names,
        motors=motors,
        damping=damping,
        stops=stops,
        collision=collision,
        dof_armature=resolved_armature,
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


def _extract_tree_joints(model: NativeRobotModel, /) -> tuple[NativeTreeJoint, ...]:
    """Reconstruct `NativeTreeJoint` edges in the model's articulation order."""

    by_id: dict[int, tuple[NativeTreeJointKind, np.ndarray, np.ndarray]] = {}
    zero = np.zeros((3,), dtype=np.float64)
    unit_x = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    if model.joints.fixed is not None:
        for identifier in np.asarray(model.joints.fixed.joint_ids, dtype=np.int64):
            by_id[int(identifier)] = ("fixed", zero, unit_x)
    for kind, group in (
        ("hinge", model.joints.hinge),
        ("prismatic", model.joints.prismatic),
    ):
        if group is None:
            continue
        ids = np.asarray(group.joint_ids, dtype=np.int64)
        anchors = np.asarray(group.reference_anchors, dtype=np.float64)
        axes = np.asarray(group.reference_axes, dtype=np.float64)
        for row, identifier in enumerate(ids):
            by_id[int(identifier)] = (kind, anchors[row], axes[row])
    edges: list[NativeTreeJoint] = []
    joint_ids = np.asarray(model.articulation.joint_ids, dtype=np.int64)
    parents = np.asarray(model.articulation.parent_body_ids, dtype=np.int64)
    children = np.asarray(model.articulation.child_body_ids, dtype=np.int64)
    for edge in range(joint_ids.size):
        identifier = int(joint_ids[edge])
        kind, anchor, axis = by_id[identifier]
        edges.append(
            NativeTreeJoint(
                model.joint_names.name_for_id(identifier),
                kind,
                model.body_names.name_for_id(int(parents[edge])),
                model.body_names.name_for_id(int(children[edge])),
                anchor=(float(anchor[0]), float(anchor[1]), float(anchor[2])),
                axis=(float(axis[0]), float(axis[1]), float(axis[2])),
            )
        )
    return tuple(edges)


def _armature_by_joint_name(model: NativeRobotModel, /) -> dict[str, float] | None:
    if model.dof_armature is None:
        return None
    _, hinge, prismatic = _graph_joint_ids(model.joints)
    ordered_ids = _canonical_moving_joint_ids(model.articulation, hinge | prismatic)
    values = np.asarray(model.dof_armature, dtype=np.float64)
    return {
        model.joint_names.name_for_id(identifier): float(values[index])
        for index, identifier in enumerate(ordered_ids)
    }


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
    root_body = model.body_names.name_for_id(model.articulation.root_body_id)
    return lower_native_robot_tree(
        f"{_model_base_name(model)}+{payload}",
        model.body_names,
        masses,
        inertias,
        positions,
        orientations,
        root_body,
        _extract_tree_joints(model),
        model.dimensions,
        _frame_plan_from_entries(frame_entries),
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
        dof_armature=_armature_by_joint_name(model),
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
    tree_joints = _extract_tree_joints(model) + (spinner_joint,)
    new_joint_names = RobotNameIDMap(tuple(sorted(joint.name for joint in tree_joints)))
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
    armature_map = _armature_by_joint_name(model)
    root_body = model.body_names.name_for_id(model.articulation.root_body_id)
    return lower_native_robot_tree(
        f"{_model_base_name(model)}+{name}",
        new_body_names,
        masses,
        inertias,
        positions,
        orientations,
        root_body,
        tree_joints,
        model.dimensions,
        new_frames,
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
        dof_armature=armature_map,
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
