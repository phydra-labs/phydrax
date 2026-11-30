#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._admissibility import domain_guard, safe_norm
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite
from ...linalg import (
    DenseLinearOperator,
    determinant_small_linear,
    DualSpace,
    OperatorProperties,
    PyTreeSpace,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...linalg.eigen import Eigenproblem, self_adjoint_spectrum
from ...metrix._quaternion_state_geometry import ScalarFirstQuaternionStateGeometry
from ...metrix._state_geometry import AbstractStateGeometry
from ...typing import checked, parse
from .._core import DiscretizationKey, DiscretizationRole, PreparationReport
from ._core import ParticleDiscretization, ParticleSetPlan


class RigidBodySetPlan(StrictModule, NonTrainableState):
    """Rigid-body material and COM-inertia data for COM-centered kinematics."""

    material_ids: Array
    inertia_com: Array
    fixed_mask: Array
    key: DiscretizationKey
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        material_ids: ArrayLike,
        inertia_com: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        name: str = "rigid-bodies",
        plan_id: str | None = None,
    ) -> None:
        material = np.asarray(material_ids)
        inertia = np.asarray(inertia_com)
        if (
            material.ndim != 1
            or material.size == 0
            or not np.issubdtype(material.dtype, np.integer)
        ):
            raise TypeError("material_ids must be a nonempty rank-1 integer array.")
        count = material.size
        if inertia.shape not in ((count,), (count, 3, 3)):
            raise ValueError("inertia_com must have shape (N,) or (N,3,3).")
        if inertia.ndim == 1:
            valid_inertia = np.isfinite(inertia) & (inertia > 0.0)
        else:
            symmetric = np.allclose(inertia, np.swapaxes(inertia, -1, -2))
            eigenvalues = np.linalg.eigvalsh(inertia)
            valid_inertia = np.isfinite(inertia).all(axis=(-2, -1)) & (
                eigenvalues > 0.0
            ).all(axis=-1)
            if not symmetric:
                raise ValueError(
                    "Three-dimensional COM inertia tensors must be symmetric."
                )
        if not np.all(valid_inertia) or np.any(material < 0):
            raise ValueError("Rigid-body COM inertia and material IDs are invalid.")
        fixed = (
            np.zeros((count,), dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != (count,):
            raise ValueError("fixed_mask must have body-capacity shape.")
        key = DiscretizationKey(
            name,
            DiscretizationRole.AUXILIARY,
            domain_labels=("material_point", "rigid_body"),
        )
        generated = canonical_fingerprint(
            {
                "kind": "rigid-body-set-plan",
                "values": array_tree_fingerprint(
                    {
                        "material_ids": material,
                        "inertia_com": inertia,
                        "fixed_mask": fixed,
                    }
                ),
                "key": key.key_id,
            }
        )
        self.material_ids = jnp.asarray(material, dtype=jnp.int32)
        self.inertia_com = jnp.asarray(inertia)
        self.fixed_mask = jnp.asarray(fixed)
        self.key = key
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    @property
    def inertia_body(self) -> Array:
        """Body-coordinate inertia about the center of mass."""

        return self.inertia_com

    def prepare(self, particles: ParticleDiscretization, /) -> PreparedRigidBodySet:
        return PreparedRigidBodySet(self, particles)


class RigidBodyMassProperties(StrictModule, NonTrainableState):
    """Prepared COM-centered mass properties shared by maximal and reduced paths.

    Linear velocity is the center-of-mass velocity, so the body-frame first
    moment is identically zero and ``inertia_com`` is the rotational block of
    the spatial inertia.
    """

    masses: Array
    inverse_masses: Array
    first_moments: Array
    inertia_com: Array
    inverse_inertia_com: Array
    properties_id: str = eqx.field(static=True)

    def __init__(
        self,
        plan: RigidBodySetPlan,
        particles: ParticleDiscretization,
        /,
    ) -> None:
        dimension = particles.ambient_dimension
        expected = (particles.capacity,) if dimension == 2 else (particles.capacity, 3, 3)
        if dimension not in (2, 3) or plan.inertia_com.shape != expected:
            raise ValueError(
                "Rigid-body COM inertia schema does not match dimension/capacity."
            )
        inertia_host = np.asarray(plan.inertia_com)
        inverse_host = (
            1.0 / inertia_host
            if dimension == 2
            else np.linalg.solve(
                inertia_host,
                np.eye(3, dtype=inertia_host.dtype),
            )
        )
        active = particles.active_mask
        fixed = plan.fixed_mask & active
        mobile = active & ~fixed
        dtype = particles.safe_masses.dtype
        inertia = jnp.asarray(inertia_host, dtype=dtype)
        inverse_inertia = jnp.asarray(inverse_host, dtype=dtype)
        if dimension == 2:
            inverse_inertia = jnp.where(mobile, inverse_inertia, 0.0)
            inertia = jnp.where(active, inertia, 1.0)
        else:
            inverse_inertia = jnp.where(mobile[:, None, None], inverse_inertia, 0.0)
            identity = jnp.eye(3, dtype=dtype)
            inertia = jnp.where(active[:, None, None], inertia, identity)
        self.masses = particles.safe_masses
        self.inverse_masses = jnp.where(mobile, 1.0 / particles.safe_masses, 0.0)
        self.first_moments = jnp.zeros((particles.capacity, dimension), dtype=dtype)
        self.inertia_com = inertia
        self.inverse_inertia_com = inverse_inertia
        self.properties_id = canonical_fingerprint(
            {
                "kind": "rigid-body-com-mass-properties",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
            }
        )


class PreparedRigidBodySet(StrictModule, NonTrainableState):
    plan: RigidBodySetPlan
    particles: ParticleDiscretization
    mass_properties: RigidBodyMassProperties
    material_ids: Array
    fixed_mask: Array
    key: DiscretizationKey
    preparation: PreparationReport
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self, plan: RigidBodySetPlan, particles: ParticleDiscretization, /
    ) -> None:
        mass_properties = RigidBodyMassProperties(plan, particles)
        active = particles.active_mask
        fixed = plan.fixed_mask & active
        preparation = PreparationReport(
            diagnostics=(
                "SO(2)/SO(3) COM-centered rigid-body pose",
                "body-frame SPD COM inertia",
                "world-frame angular velocity",
                "zero body-frame first moment",
            ),
            resource_counts={
                "body_capacity": particles.capacity,
                "active_bodies": particles.active_count,
                "ambient_dimension": particles.ambient_dimension,
            },
        )
        self.plan = plan
        self.particles = particles
        self.mass_properties = mass_properties
        self.material_ids = jnp.where(active, plan.material_ids, 0)
        self.fixed_mask = fixed
        self.key = plan.key
        self.preparation = preparation
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-rigid-body-set",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "mass_properties": mass_properties.properties_id,
                "preparation": preparation.report_id,
            }
        )

    @property
    def inertia_com(self) -> Array:
        return self.mass_properties.inertia_com

    @property
    def inverse_inertia_com(self) -> Array:
        return self.mass_properties.inverse_inertia_com

    @property
    def inverse_masses(self) -> Array:
        return self.mass_properties.inverse_masses

    @property
    def inertia_body(self) -> Array:
        """Body-coordinate inertia about the center of mass."""

        return self.inertia_com

    @property
    def inverse_inertia_body(self) -> Array:
        """Inverse body-coordinate inertia about the center of mass."""

        return self.inverse_inertia_com

    @property
    def capacity(self) -> int:
        return self.particles.capacity

    @property
    def ambient_dimension(self) -> int:
        return self.particles.ambient_dimension

    @property
    def angular_dimension(self) -> int:
        return 1 if self.ambient_dimension == 2 else 3

    @property
    def orientation_dimension(self) -> int:
        return 1 if self.ambient_dimension == 2 else 4

    def kinematics(
        self,
        position: ArrayLike,
        velocity: ArrayLike,
        orientation: ArrayLike,
        angular_velocity: ArrayLike,
        /,
    ) -> RigidBodyKinematics:
        position_ = jnp.asarray(position, dtype=self.particles.safe_masses.dtype)
        velocity_ = jnp.asarray(velocity, dtype=position_.dtype)
        orientation_ = jnp.asarray(orientation, dtype=position_.dtype)
        angular_ = jnp.asarray(angular_velocity, dtype=position_.dtype)
        if (
            position_.shape != (self.capacity, self.ambient_dimension)
            or velocity_.shape != position_.shape
        ):
            raise ValueError("Rigid-body position/velocity shape is invalid.")
        if orientation_.shape != (self.capacity, self.orientation_dimension):
            raise ValueError("Rigid-body orientation shape is invalid.")
        if angular_.shape != (self.capacity, self.angular_dimension):
            raise ValueError("Rigid-body angular-velocity shape is invalid.")
        if self.ambient_dimension == 3:
            orientation_ = _normalize_quaternion(orientation_)
        mobile = (self.particles.active_mask & ~self.fixed_mask)[:, None]
        velocity_ = jnp.where(mobile, velocity_, 0.0)
        angular_ = jnp.where(mobile, angular_, 0.0)
        return RigidBodyKinematics(position_, velocity_, orientation_, angular_)

    def load(self, force: ArrayLike, torque: ArrayLike, /) -> RigidBodyLoad:
        """Convert and validate one COM force/world-torque payload per body."""
        force_ = jnp.asarray(force, dtype=self.particles.safe_masses.dtype)
        torque_ = jnp.asarray(torque, dtype=force_.dtype)
        if force_.shape != (self.capacity, self.ambient_dimension):
            raise ValueError("Rigid-body force load shape is invalid.")
        if torque_.shape != (self.capacity, self.angular_dimension):
            raise ValueError("Rigid-body torque load shape is invalid.")
        return RigidBodyLoad(force_, torque_)


class RigidBodyKinematics(StrictModule):
    """Rigid-body pose and twist expressed at each center of mass."""

    position: Array
    velocity: Array
    orientation: Array
    angular_velocity: Array


class RigidBodyReferenceFrameRebase(StrictModule, NonTrainableState):
    """Explicit old-body-origin to COM-centered reference-frame transfer."""

    center_of_mass_offsets: Array
    body_ids: Array
    source_prepared_id: str = eqx.field(static=True)
    source_particle_plan_id: str = eqx.field(static=True)
    source_body_plan_id: str = eqx.field(static=True)
    target_particle_plan_id: str = eqx.field(static=True)
    target_body_plan_id: str = eqx.field(static=True)
    rebase_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source: PreparedRigidBodySet,
        target_particles: ParticleSetPlan,
        target_bodies: RigidBodySetPlan,
        center_of_mass_offsets: ArrayLike,
        /,
    ) -> None:
        if source.ambient_dimension != 3 or target_particles.ambient_dimension != 3:
            raise ValueError("Rigid-body reference-frame rebasing requires 3-D bodies.")
        offsets = np.asarray(center_of_mass_offsets)
        expected = (source.capacity, 3)
        if offsets.shape != expected or not np.all(np.isfinite(offsets)):
            raise ValueError(
                "center_of_mass_offsets must be finite with source body-capacity shape."
            )
        source_ids = np.asarray(source.particles.particle_ids)
        target_ids = np.asarray(target_particles.particle_ids)
        if (
            target_particles.particle_ids.shape != (source.capacity,)
            or target_bodies.material_ids.shape != (source.capacity,)
            or target_bodies.inertia_com.shape != (source.capacity, 3, 3)
            or not np.array_equal(target_ids, source_ids)
            or not np.array_equal(
                np.asarray(target_particles.active_mask),
                np.asarray(source.particles.active_mask),
            )
        ):
            raise ValueError(
                "Target particle/body plans do not preserve source body identity."
            )
        self.center_of_mass_offsets = jnp.asarray(
            offsets, dtype=source.particles.safe_masses.dtype
        )
        self.body_ids = jnp.asarray(source_ids)
        self.source_prepared_id = source.prepared_id
        self.source_particle_plan_id = source.particles.plan.plan_id
        self.source_body_plan_id = source.plan.plan_id
        self.target_particle_plan_id = target_particles.plan_id
        self.target_body_plan_id = target_bodies.plan_id
        self.rebase_id = canonical_fingerprint(
            {
                "kind": "rigid-body-reference-frame-rebase",
                "source_prepared": source.prepared_id,
                "source_particle_plan": source.particles.plan.plan_id,
                "source_body_plan": source.plan.plan_id,
                "target_particle_plan": target_particles.plan_id,
                "target_body_plan": target_bodies.plan_id,
                "body_ids": array_tree_fingerprint(source_ids),
                "center_of_mass_offsets": array_tree_fingerprint(offsets),
            }
        )

    @checked
    def _require_owners(
        self,
        source: PreparedRigidBodySet,
        target: PreparedRigidBodySet,
        /,
    ) -> None:
        if (
            source.prepared_id != self.source_prepared_id
            or source.particles.plan.plan_id != self.source_particle_plan_id
            or source.plan.plan_id != self.source_body_plan_id
        ):
            raise ValueError("Source body identity does not match this rebase.")
        if (
            target.particles.plan.plan_id != self.target_particle_plan_id
            or target.plan.plan_id != self.target_body_plan_id
        ):
            raise ValueError("Target body identity does not match this rebase.")
        expected_ids = np.asarray(self.body_ids)
        if (
            source.ambient_dimension != 3
            or target.ambient_dimension != 3
            or source.capacity != target.capacity
            or not np.array_equal(np.asarray(source.particles.particle_ids), expected_ids)
            or not np.array_equal(np.asarray(target.particles.particle_ids), expected_ids)
        ):
            raise ValueError("Rebase owners have incompatible body support.")

    @checked
    def rebase_kinematics(
        self,
        reference: RigidBodyKinematics,
        source: PreparedRigidBodySet,
        target: PreparedRigidBodySet,
        /,
    ) -> RigidBodyKinematics:
        """Shift an old-origin pose/twist to the target center of mass."""

        self._require_owners(source, target)
        expected_vector = (source.capacity, 3)
        if (
            reference.position.shape != expected_vector
            or reference.velocity.shape != expected_vector
            or reference.orientation.shape != (source.capacity, 4)
            or reference.angular_velocity.shape != expected_vector
        ):
            raise ValueError("Reference kinematics do not match rebase body support.")
        leaves = (
            reference.position,
            reference.velocity,
            reference.orientation,
            reference.angular_velocity,
        )
        if not all(np.all(np.isfinite(np.asarray(leaf))) for leaf in leaves):
            raise ValueError("Reference kinematics must be finite.")
        orientation_norm = np.linalg.norm(np.asarray(reference.orientation), axis=-1)
        if not np.allclose(orientation_norm, 1.0, rtol=0.0, atol=1.0e-8):
            raise ValueError("Reference orientations must have unit norm.")
        rotation = quaternion_rotation_matrix(reference.orientation)
        world_offset = contract("bij,bj->bi", rotation, self.center_of_mass_offsets)
        return RigidBodyKinematics(
            reference.position + world_offset,
            reference.velocity + jnp.cross(reference.angular_velocity, world_offset),
            reference.orientation,
            reference.angular_velocity,
        )

    def rebase_local_points(
        self,
        points: ArrayLike,
        source: PreparedRigidBodySet,
        target: PreparedRigidBodySet,
        /,
    ) -> Array:
        """Map full-capacity old-local attachment points into COM coordinates."""

        self._require_owners(source, target)
        points_host = np.asarray(points)
        if (
            points_host.ndim < 2
            or points_host.shape[0] != source.capacity
            or points_host.shape[-1] != 3
            or not np.all(np.isfinite(points_host))
        ):
            raise ValueError(
                "Local points must be finite with leading body-capacity and trailing spatial axes."
            )
        offsets = self.center_of_mass_offsets.reshape(
            (source.capacity,) + (1,) * (points_host.ndim - 2) + (3,)
        )
        return jnp.asarray(points_host, dtype=offsets.dtype) - offsets


type RigidBodyGyroscopicMode = Literal["explicit", "cayley", "symplectic"]


class RigidBodyLoad(StrictModule):
    force: Array
    torque: Array


class RigidBodyStepResult(StrictModule):
    kinematics: RigidBodyKinematics
    load: RigidBodyLoad
    successful: Array


@final
class CayleyGyroscopicResult(StrictModule):
    """Result and conservation evidence of one Cayley gyroscopic velocity update."""

    angular_velocity: Array
    energy_defect: Array
    angular_momentum_defect: Array
    fixed_point_residual: Array
    linear_successful: Array
    finite: Array
    successful: Array


def _quaternion_multiply(left: Array, right: Array, /) -> Array:
    lw, lv = left[..., :1], left[..., 1:]
    rw, rv = right[..., :1], right[..., 1:]
    return jnp.concatenate(
        (
            lw * rw - jnp.sum(lv * rv, axis=-1, keepdims=True),
            lw * rv + rw * lv + jnp.cross(lv, rv),
        ),
        axis=-1,
    )


def _normalize_quaternion(value: Array, /) -> Array:
    """Normalize scalar-first quaternions safely and canonicalize to ``w >= 0``."""
    dtype = value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    neg_one = jnp.asarray(-1.0, dtype=dtype)
    all_finite = jnp.all(jnp.isfinite(value), axis=-1, keepdims=True)
    norm = safe_norm(value, axis=-1)[..., None]
    valid = all_finite & (norm > zero)
    safe_n = domain_guard(valid, norm, one)
    identity = jnp.broadcast_to(
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=dtype), value.shape
    )
    normalized = jnp.where(valid, value / safe_n, identity)
    sign = jnp.where(normalized[..., :1] < zero, neg_one, one)
    return jnp.where(all_finite, normalized * sign, jnp.asarray(jnp.nan, dtype=dtype))


def _quaternion_increment(rotation_vector: Array, /) -> Array:
    """Exponential map ``exp(phi)`` from spatial rotation vector to unit quaternion."""
    dtype = rotation_vector.dtype
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    threshold = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    squared_angle = jnp.sum(rotation_vector * rotation_vector, axis=-1, keepdims=True)
    safe_angle = jnp.sqrt(jnp.maximum(squared_angle, threshold))
    exact_scale = jnp.sin(half * safe_angle) / safe_angle
    series_scale = (
        half
        - squared_angle / jnp.asarray(48.0, dtype=dtype)
        + squared_angle * squared_angle / jnp.asarray(3840.0, dtype=dtype)
    )
    scale = jnp.where(squared_angle > threshold, exact_scale, series_scale)
    exact_scalar = jnp.cos(half * safe_angle)
    series_scalar = (
        one
        - squared_angle / jnp.asarray(8.0, dtype=dtype)
        + squared_angle * squared_angle / jnp.asarray(384.0, dtype=dtype)
    )
    scalar = jnp.where(squared_angle > threshold, exact_scalar, series_scalar)
    return jnp.concatenate((scalar, scale * rotation_vector), axis=-1)


def _quaternion_conjugate(value: Array, /) -> Array:
    return jnp.concatenate((value[..., :1], -value[..., 1:]), axis=-1)


def _quaternion_retract(value: Array, rotation_vector: Array, /) -> Array:
    return _normalize_quaternion(
        _quaternion_multiply(_quaternion_increment(rotation_vector), value)
    )


def _quaternion_relative_rotation_vector(reference: Array, point: Array, /) -> Array:
    relative = _normalize_quaternion(
        _quaternion_multiply(point, _quaternion_conjugate(reference))
    )
    vector = relative[..., 1:]
    squared_norm = jnp.sum(vector * vector, axis=-1, keepdims=True)
    threshold = jnp.finfo(relative.dtype).eps
    safe_norm = jnp.sqrt(jnp.maximum(squared_norm, threshold))
    exact_scale = 2.0 * jnp.arctan2(safe_norm, relative[..., :1]) / safe_norm
    series_scale = 2.0 + squared_norm / 3.0 + 3.0 * squared_norm * squared_norm / 20.0
    scale = jnp.where(squared_norm > threshold, exact_scale, series_scale)
    return scale * vector


def _principal_angle(value: Array, /) -> Array:
    return jnp.arctan2(jnp.sin(value), jnp.cos(value))


def _planar_rotation_matrix(angle: Array, /) -> Array:
    cosine = jnp.cos(angle[..., 0])
    sine = jnp.sin(angle[..., 0])
    return jnp.stack(
        (cosine, -sine, sine, cosine),
        axis=-1,
    ).reshape(angle.shape[:-1] + (2, 2))


def _rigid_body_rotation_matrix(
    bodies: PreparedRigidBodySet,
    orientation: Array,
    /,
) -> Array:
    if bodies.ambient_dimension == 2:
        return _planar_rotation_matrix(orientation)
    return quaternion_rotation_matrix(orientation)


def _rigid_body_relative_rotation(
    bodies: PreparedRigidBodySet,
    reference: Array,
    point: Array,
    /,
) -> Array:
    if bodies.ambient_dimension == 2:
        return _principal_angle(point - reference)
    return _quaternion_relative_rotation_vector(reference, point)


def rigid_body_world_inertia(
    bodies: PreparedRigidBodySet,
    orientation: Array,
    /,
    *,
    inertia_com: Array | None = None,
    inverse_inertia_com: Array | None = None,
) -> tuple[Array, Array]:
    rotation = quaternion_rotation_matrix(orientation)
    inertia = contract(
        "...ij,...jk,...lk->...il",
        rotation,
        bodies.mass_properties.inertia_com if inertia_com is None else inertia_com,
        rotation,
    )
    inverse = contract(
        "...ij,...jk,...lk->...il",
        rotation,
        bodies.mass_properties.inverse_inertia_com
        if inverse_inertia_com is None
        else inverse_inertia_com,
        rotation,
    )
    return inertia, inverse


def _rigid_body_half_kick(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    step_size: Array,
    /,
) -> RigidBodyKinematics:
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    velocity = kinematics.velocity + 0.5 * step_size * (
        bodies.mass_properties.inverse_masses[:, None] * load.force
    )
    angular = kinematics.angular_velocity + 0.5 * step_size * (
        rigid_body_angular_acceleration(bodies, kinematics, load.torque)
    )
    return RigidBodyKinematics(
        kinematics.position,
        jnp.where(mobile, velocity, 0.0),
        kinematics.orientation,
        jnp.where(mobile, angular, 0.0),
    )


def rigid_body_drift(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    step_size: Array,
    /,
    *,
    symplectic_rotation: bool = False,
    rotation_substeps: int = 1,
    inertia_com: Array | None = None,
) -> RigidBodyKinematics:
    if not isinstance(symplectic_rotation, bool):
        raise TypeError("symplectic_rotation must be a bool.")
    if (
        isinstance(rotation_substeps, bool)
        or not isinstance(rotation_substeps, int)
        or rotation_substeps < 1
    ):
        raise ValueError("rotation_substeps must be a positive integer.")
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    position = jnp.where(
        mobile,
        kinematics.position + step_size * kinematics.velocity,
        kinematics.position,
    )
    angular_velocity = kinematics.angular_velocity
    if bodies.ambient_dimension == 2:
        next_angle = kinematics.orientation + step_size * kinematics.angular_velocity
        next_angle = (next_angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi
        orientation = jnp.where(mobile, next_angle, kinematics.orientation)
    elif symplectic_rotation:
        body_inertia = (
            bodies.mass_properties.inertia_com if inertia_com is None else inertia_com
        )
        next_q, next_omega = symplectic_free_rigid_rotation(
            kinematics.orientation,
            kinematics.angular_velocity,
            body_inertia,
            step_size,
            substeps=rotation_substeps,
        )
        orientation = jnp.where(mobile, next_q, kinematics.orientation)
        angular_velocity = jnp.where(mobile, next_omega, kinematics.angular_velocity)
    else:
        next_q = _quaternion_retract(
            kinematics.orientation,
            step_size * kinematics.angular_velocity,
        )
        orientation = jnp.where(mobile, next_q, kinematics.orientation)
    return RigidBodyKinematics(
        position,
        kinematics.velocity,
        orientation,
        angular_velocity,
    )


def _rigid_body_close_kick(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    step_size: Array,
    /,
) -> RigidBodyKinematics:
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    velocity = kinematics.velocity + 0.5 * step_size * (
        bodies.mass_properties.inverse_masses[:, None] * load.force
    )
    angular = kinematics.angular_velocity + 0.5 * step_size * (
        rigid_body_angular_acceleration(bodies, kinematics, load.torque)
    )
    return RigidBodyKinematics(
        kinematics.position,
        jnp.where(mobile, velocity, 0.0),
        kinematics.orientation,
        jnp.where(mobile, angular, 0.0),
    )


def _rigid_body_retract_pose(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    translation: Array,
    rotation: Array,
    /,
) -> RigidBodyKinematics:
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    if bodies.ambient_dimension == 2:
        orientation = _principal_angle(kinematics.orientation + rotation)
    else:
        orientation = _quaternion_retract(kinematics.orientation, rotation)
    return RigidBodyKinematics(
        jnp.where(mobile, kinematics.position + translation, kinematics.position),
        kinematics.velocity,
        jnp.where(mobile, orientation, kinematics.orientation),
        kinematics.angular_velocity,
    )


def quaternion_rotation_matrix(quaternion: Array, /) -> Array:
    q = _normalize_quaternion(quaternion)
    w, x, y, z = (q[..., index] for index in range(4))
    return jnp.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def rigid_body_angular_acceleration(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    torque: Array,
    /,
    *,
    inertia_com: Array | None = None,
    inverse_inertia_com: Array | None = None,
) -> Array:
    if bodies.ambient_dimension == 2:
        inverse = (
            bodies.mass_properties.inverse_inertia_com
            if inverse_inertia_com is None
            else inverse_inertia_com
        )
        return inverse[:, None] * torque
    inertia_world, inverse_world = rigid_body_world_inertia(
        bodies,
        kinematics.orientation,
        inertia_com=inertia_com,
        inverse_inertia_com=inverse_inertia_com,
    )
    angular_momentum = contract(
        "...ij,...j->...i", inertia_world, kinematics.angular_velocity
    )
    rhs = torque - jnp.cross(kinematics.angular_velocity, angular_momentum)
    return contract("...ij,...j->...i", inverse_world, rhs)


def _skew_3x3(vector: Array, /) -> Array:
    """Build batched 3x3 skew-symmetric cross-product matrices ``[v]_x``."""
    zero = jnp.zeros_like(vector[..., 0])
    vx = vector[..., 0]
    vy = vector[..., 1]
    vz = vector[..., 2]
    row0 = jnp.stack((zero, -vz, vy), axis=-1)
    row1 = jnp.stack((vz, zero, -vx), axis=-1)
    row2 = jnp.stack((-vy, vx, zero), axis=-1)
    return jnp.stack((row0, row1, row2), axis=-2)


def _safe_vector_norm(vector: Array, /) -> Array:
    """Differentiable Euclidean norm along the trailing axis, exact and finite at zero."""
    squared = jnp.sum(vector * vector, axis=-1)
    nonzero = squared > 0.0
    one = jnp.asarray(1.0, dtype=squared.dtype)
    zero = jnp.asarray(0.0, dtype=squared.dtype)
    safe_squared = jnp.where(nonzero, squared, one)
    return jnp.where(nonzero, jnp.sqrt(safe_squared), zero)


def _validate_cayley_controls(
    iterations: int,
    solve_plan: SmallLinearSolvePlan | None,
    /,
) -> SmallLinearSolvePlan:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if solve_plan is None:
        return SmallLinearSolvePlan(3)
    if not isinstance(solve_plan, SmallLinearSolvePlan):
        raise TypeError("solve_plan must be a SmallLinearSolvePlan or None.")
    if solve_plan.dimension != 3:
        raise ValueError("solve_plan must have dimension 3.")
    return solve_plan


def _prepare_cayley_inputs(
    angular_velocity: ArrayLike,
    effective_inertia: ArrayLike,
    step_size: ArrayLike,
    torque: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array | None, Array]:
    omega_raw = jnp.asarray(angular_velocity)
    inertia_raw = jnp.asarray(effective_inertia)
    dt_raw = jnp.asarray(step_size)
    torque_raw = None if torque is None else jnp.asarray(torque)
    if omega_raw.ndim < 1 or omega_raw.shape[-1] != 3:
        raise ValueError("angular_velocity must have trailing axis of length 3.")
    if inertia_raw.ndim < 2 or inertia_raw.shape[-2:] != (3, 3):
        raise ValueError("effective_inertia must have trailing shape (3, 3).")
    if torque_raw is not None and (torque_raw.ndim < 1 or torque_raw.shape[-1] != 3):
        raise ValueError("torque must have trailing axis of length 3.")
    dtypes = (
        (omega_raw.dtype, inertia_raw.dtype, dt_raw.dtype)
        if torque_raw is None
        else (omega_raw.dtype, inertia_raw.dtype, dt_raw.dtype, torque_raw.dtype)
    )
    dtype = jnp.result_type(*dtypes)
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
    batch_shapes = (
        (omega_raw.shape[:-1], inertia_raw.shape[:-2], dt_raw.shape)
        if torque_raw is None
        else (
            omega_raw.shape[:-1],
            inertia_raw.shape[:-2],
            dt_raw.shape,
            torque_raw.shape[:-1],
        )
    )
    batch_shape = jnp.broadcast_shapes(*batch_shapes)
    omega = jnp.broadcast_to(omega_raw.astype(dtype), batch_shape + (3,))
    inertia_cast = jnp.broadcast_to(inertia_raw.astype(dtype), batch_shape + (3, 3))
    inertia = 0.5 * (inertia_cast + jnp.swapaxes(inertia_cast, -1, -2))
    dt = jnp.broadcast_to(dt_raw.astype(dtype), batch_shape)
    torque_arr = (
        None
        if torque_raw is None
        else jnp.broadcast_to(torque_raw.astype(dtype), batch_shape + (3,))
    )
    inputs_finite = (
        jnp.all(jnp.isfinite(omega))
        & jnp.all(jnp.isfinite(inertia))
        & jnp.all(jnp.isfinite(dt))
    )
    if torque_arr is not None:
        inputs_finite = inputs_finite & jnp.all(jnp.isfinite(torque_arr))
    return omega, inertia, dt, torque_arr, inputs_finite


def _is_symmetric_3x3_spd(matrix: Array, /) -> Array:
    """Branch-free Sylvester positive-definiteness check for symmetric 3x3 tensors."""
    scale = jnp.max(jnp.abs(matrix), axis=(-2, -1))
    nonzero = scale > 0.0
    safe_scale = jnp.where(nonzero, scale, jnp.asarray(1.0, dtype=matrix.dtype))
    a = matrix / safe_scale[..., None, None]
    a00 = a[..., 0, 0]
    a01 = a[..., 0, 1]
    a02 = a[..., 0, 2]
    a11 = a[..., 1, 1]
    a12 = a[..., 1, 2]
    a22 = a[..., 2, 2]
    minor1 = a00
    minor2 = a00 * a11 - a01 * a01
    minor3 = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    return nonzero & (minor1 > 0.0) & (minor2 > 0.0) & (minor3 > 0.0)


def _cayley_gyroscopic_core(
    start_velocity: Array,
    inertia: Array,
    step_size: Array,
    iterations: int,
    plan: SmallLinearSolvePlan,
    /,
) -> tuple[Array, Array]:
    """Advance torque-free Euler velocity with Newton steps and an energy-exact Cayley finish."""
    half_dt = 0.5 * step_size[..., None, None]
    initial_ok = jnp.ones(step_size.shape, dtype=jnp.bool_)

    def newton_iterate(
        _: Array,
        carry: tuple[Array, Array],
    ) -> tuple[Array, Array]:
        velocity, linear_ok = carry
        midpoint = 0.5 * (start_velocity + velocity)
        momentum_mid = contract("...ij,...j->...i", inertia, midpoint)
        residual = contract(
            "...ij,...j->...i", inertia, velocity - start_velocity
        ) + step_size[..., None] * jnp.cross(midpoint, momentum_mid)
        jacobian = inertia - half_dt * (
            _skew_3x3(momentum_mid) - (_skew_3x3(midpoint) @ inertia)
        )
        delta = solve_small_linear(plan, jacobian, residual)
        return velocity - delta.value, linear_ok & delta.successful

    velocity, newton_ok = jax.lax.fori_loop(
        0, iterations - 1, newton_iterate, (start_velocity, initial_ok)
    )
    midpoint = 0.5 * (start_velocity + velocity)
    momentum_mid = contract("...ij,...j->...i", inertia, midpoint)
    skew = half_dt * _skew_3x3(momentum_mid)
    rhs = contract("...ij,...j->...i", inertia + skew, start_velocity)
    final_solve = solve_small_linear(plan, inertia - skew, rhs)
    return final_solve.value, newton_ok & final_solve.successful


def cayley_gyroscopic_velocity_update(
    angular_velocity: ArrayLike,
    effective_inertia: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    torque: ArrayLike | None = None,
    iterations: int = 3,
    solve_plan: SmallLinearSolvePlan | None = None,
) -> CayleyGyroscopicResult:
    """Advance rigid-body angular velocity via energy-conserving Cayley gyroscopic updates.

    Solves the implicit midpoint gyroscopic system ``A (w - u) + dt w_mid x (A w_mid) = 0``
    via ``iterations - 1`` damped-free 3x3 Newton steps followed by an energy-exact Cayley
    solve ``(A - S) w = (A + S) u`` with skew-symmetric ``S = (dt / 2) [A w_mid]_x``.
    Verifies symmetric positive-definiteness of ``A`` via Sylvester's criterion so
    indefinite or singular inertia tensors fail closed. Optional external ``torque`` is
    incorporated with symmetric Strang half-kicks.
    """
    plan = _validate_cayley_controls(iterations, solve_plan)
    omega, inertia, dt, torque_arr, inputs_finite = _prepare_cayley_inputs(
        angular_velocity, effective_inertia, step_size, torque
    )
    inertia_spd = _is_symmetric_3x3_spd(inertia)
    if torque_arr is None:
        start_velocity = omega
        half_torque_kick = None
        torque_ok = jnp.ones(dt.shape, dtype=jnp.bool_)
    else:
        torque_solve = solve_small_linear(plan, inertia, torque_arr)
        half_torque_kick = 0.5 * dt[..., None] * torque_solve.value
        start_velocity = omega + half_torque_kick
        torque_ok = torque_solve.successful

    evolved_velocity, core_ok = _cayley_gyroscopic_core(
        start_velocity, inertia, dt, iterations, plan
    )
    linear_successful = torque_ok & core_ok

    momentum_before = contract("...ij,...j->...i", inertia, start_velocity)
    momentum_after = contract("...ij,...j->...i", inertia, evolved_velocity)
    energy_before = 0.5 * jnp.sum(start_velocity * momentum_before, axis=-1)
    energy_after = 0.5 * jnp.sum(evolved_velocity * momentum_after, axis=-1)
    energy_defect = jnp.abs(energy_after - energy_before)
    angular_momentum_defect = jnp.abs(
        _safe_vector_norm(momentum_after) - _safe_vector_norm(momentum_before)
    )

    midpoint = 0.5 * (start_velocity + evolved_velocity)
    momentum_mid = contract("...ij,...j->...i", inertia, midpoint)
    midpoint_residual_vec = (
        momentum_after
        - momentum_before
        + dt[..., None] * jnp.cross(midpoint, momentum_mid)
    )
    fixed_point_residual = _safe_vector_norm(midpoint_residual_vec)

    omega_next = (
        evolved_velocity
        if half_torque_kick is None
        else evolved_velocity + half_torque_kick
    )
    outputs_finite = (
        jnp.all(jnp.isfinite(omega_next))
        & jnp.all(jnp.isfinite(energy_defect))
        & jnp.all(jnp.isfinite(angular_momentum_defect))
        & jnp.all(jnp.isfinite(fixed_point_residual))
    )
    finite = outputs_finite & inputs_finite
    nonnegative_dt = jnp.all(dt >= 0.0)
    successful = (
        finite & nonnegative_dt & jnp.all(inertia_spd) & jnp.all(linear_successful)
    )
    return CayleyGyroscopicResult(
        angular_velocity=omega_next,
        energy_defect=energy_defect,
        angular_momentum_defect=angular_momentum_defect,
        fixed_point_residual=fixed_point_residual,
        linear_successful=linear_successful,
        finite=finite,
        successful=successful,
    )


def _rigid_body_torque_only_kick(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    step_size: Array,
    /,
) -> RigidBodyKinematics:
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    velocity = kinematics.velocity + 0.5 * step_size * (
        bodies.mass_properties.inverse_masses[:, None] * load.force
    )
    if bodies.ambient_dimension == 2:
        angular_accel = bodies.mass_properties.inverse_inertia_com[:, None] * load.torque
    else:
        _, inverse_world = rigid_body_world_inertia(bodies, kinematics.orientation)
        angular_accel = contract("...ij,...j->...i", inverse_world, load.torque)
    angular = kinematics.angular_velocity + 0.5 * step_size * angular_accel
    return RigidBodyKinematics(
        kinematics.position,
        jnp.where(mobile, velocity, 0.0),
        kinematics.orientation,
        jnp.where(mobile, angular, 0.0),
    )


def _rigid_body_cayley_half_kick(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    step_size: Array,
    /,
) -> tuple[RigidBodyKinematics, Array]:
    if bodies.ambient_dimension == 2:
        return (
            _rigid_body_half_kick(bodies, kinematics, load, step_size),
            jnp.asarray(True, dtype=jnp.bool_),
        )
    mobile = (bodies.particles.active_mask & ~bodies.fixed_mask)[:, None]
    velocity = kinematics.velocity + 0.5 * step_size * (
        bodies.mass_properties.inverse_masses[:, None] * load.force
    )
    rotation = quaternion_rotation_matrix(kinematics.orientation)
    omega_body = jnp.where(
        mobile,
        contract("...ji,...j->...i", rotation, kinematics.angular_velocity),
        0.0,
    )
    torque_body = jnp.where(
        mobile,
        contract("...ji,...j->...i", rotation, load.torque),
        0.0,
    )
    cayley = cayley_gyroscopic_velocity_update(
        omega_body,
        bodies.mass_properties.inertia_com,
        0.5 * step_size,
        torque=torque_body,
    )
    omega_world = contract("...ij,...j->...i", rotation, cayley.angular_velocity)
    updated = RigidBodyKinematics(
        kinematics.position,
        jnp.where(mobile, velocity, 0.0),
        kinematics.orientation,
        jnp.where(mobile, omega_world, 0.0),
    )
    return updated, cayley.successful


def _evaluate_rigid_body_load(
    load_function: Callable[[Array, RigidBodyKinematics, Any], RigidBodyLoad],
    time: Array,
    step_size: Array,
    staged: RigidBodyKinematics,
    args: Any,
    /,
) -> RigidBodyLoad:
    next_load = load_function(time + step_size, staged, args)
    if not isinstance(next_load, RigidBodyLoad):
        raise TypeError("load_function must return RigidBodyLoad.")
    return next_load


def rigid_body_kick_drift_kick(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    load: RigidBodyLoad,
    time: Array,
    step_size: Array,
    load_function: Callable[[Array, RigidBodyKinematics, Any], RigidBodyLoad],
    args: Any = None,
    /,
    *,
    gyroscopic_mode: RigidBodyGyroscopicMode = "explicit",
    rotation_substeps: int = 1,
) -> RigidBodyStepResult:
    if not callable(load_function):
        raise TypeError("load_function must be callable.")
    if (
        isinstance(rotation_substeps, bool)
        or not isinstance(rotation_substeps, int)
        or rotation_substeps < 1
    ):
        raise ValueError("rotation_substeps must be a positive integer.")
    mode = parse(gyroscopic_mode, RigidBodyGyroscopicMode, "gyroscopic_mode")
    match mode:
        case "explicit":
            half = _rigid_body_half_kick(bodies, kinematics, load, step_size)
            staged = rigid_body_drift(bodies, half, step_size)
            next_load = _evaluate_rigid_body_load(
                load_function, time, step_size, staged, args
            )
            result = _rigid_body_close_kick(bodies, staged, next_load, step_size)
            mode_successful = jnp.asarray(True, dtype=jnp.bool_)
        case "cayley":
            half, open_ok = _rigid_body_cayley_half_kick(
                bodies, kinematics, load, step_size
            )
            staged = rigid_body_drift(bodies, half, step_size)
            next_load = _evaluate_rigid_body_load(
                load_function, time, step_size, staged, args
            )
            result, close_ok = _rigid_body_cayley_half_kick(
                bodies, staged, next_load, step_size
            )
            mode_successful = open_ok & close_ok
        case "symplectic":
            half = _rigid_body_torque_only_kick(bodies, kinematics, load, step_size)
            staged = rigid_body_drift(
                bodies,
                half,
                step_size,
                symplectic_rotation=True,
                rotation_substeps=rotation_substeps,
            )
            next_load = _evaluate_rigid_body_load(
                load_function, time, step_size, staged, args
            )
            result = _rigid_body_torque_only_kick(bodies, staged, next_load, step_size)
            mode_successful = jnp.asarray(True, dtype=jnp.bool_)
        case _:
            assert_never(mode)
    successful = (
        tree_allfinite(result)
        & jnp.all(jnp.isfinite(next_load.force))
        & jnp.all(jnp.isfinite(next_load.torque))
        & mode_successful
    )
    return RigidBodyStepResult(result, next_load, successful)


class RigidBodyStateGeometry(AbstractStateGeometry):
    """Four-space geometry for rigid-body state storage and physical twists."""

    bodies: PreparedRigidBodySet
    orientation_geometry: ScalarFirstQuaternionStateGeometry | None
    local_space: PyTreeSpace
    tangent_space: PyTreeSpace
    local_cotangent_space: DualSpace
    cotangent_space: DualSpace
    geometry_id: str = eqx.field(static=True)
    retraction_method: str = eqx.field(static=True)
    trivial: bool = eqx.field(static=True)
    supports_exact_inverse: bool = eqx.field(static=True)
    supports_exact_differential: bool = eqx.field(static=True)
    supports_transport: bool = eqx.field(static=True)
    supports_isometric_transport: bool = eqx.field(static=True)
    supports_commutator_free: bool = eqx.field(static=True)

    @checked
    def __init__(self, bodies: PreparedRigidBodySet, /) -> None:
        identifier = f"state-geometry:rigid-body:{bodies.prepared_id}"
        dtype = bodies.particles.safe_masses.dtype
        linear = jnp.zeros(
            (bodies.capacity, bodies.ambient_dimension),
            dtype=dtype,
        )
        angular = jnp.zeros(
            (bodies.capacity, bodies.angular_dimension),
            dtype=dtype,
        )
        role_template = RigidBodyKinematics(linear, linear, angular, angular)
        local_space = PyTreeSpace(
            role_template,
            space_id=f"{identifier}:local-space",
        )
        tangent_space = PyTreeSpace(
            role_template,
            space_id=f"{identifier}:tangent-space",
        )
        self.bodies = bodies
        self.orientation_geometry = (
            None
            if bodies.ambient_dimension == 2
            else ScalarFirstQuaternionStateGeometry(
                convention="spatial",
                tolerance=1.0e-8,
            )
        )
        self.local_space = local_space
        self.tangent_space = tangent_space
        self.local_cotangent_space = DualSpace(
            local_space,
            space_id=f"{identifier}:local-cotangent-space",
        )
        self.cotangent_space = DualSpace(
            tangent_space,
            space_id=f"{identifier}:cotangent-space",
        )
        self.geometry_id = identifier
        self.retraction_method = "rigid-body-canonical-lie-retraction:spatial"
        self.trivial = False
        self.supports_exact_inverse = True
        self.supports_exact_differential = True
        self.supports_transport = True
        self.supports_isometric_transport = True
        self.supports_commutator_free = True

    def _point(self, value: object, name: str, /) -> RigidBodyKinematics:
        if not isinstance(value, RigidBodyKinematics):
            raise TypeError(f"{name} must be RigidBodyKinematics.")
        position = jnp.asarray(value.position)
        velocity = jnp.asarray(value.velocity)
        orientation = jnp.asarray(value.orientation)
        angular_velocity = jnp.asarray(value.angular_velocity)
        linear_shape = (self.bodies.capacity, self.bodies.ambient_dimension)
        orientation_shape = (
            self.bodies.capacity,
            self.bodies.orientation_dimension,
        )
        angular_shape = (
            self.bodies.capacity,
            self.bodies.angular_dimension,
        )
        if position.shape != linear_shape or velocity.shape != linear_shape:
            raise ValueError(f"{name} position and velocity shapes are invalid.")
        if orientation.shape != orientation_shape:
            raise ValueError(f"{name} orientation shape is invalid.")
        if angular_velocity.shape != angular_shape:
            raise ValueError(f"{name} angular-velocity shape is invalid.")
        return RigidBodyKinematics(
            position,
            velocity,
            orientation,
            angular_velocity,
        )

    def contains(self, state: object, /) -> Array:
        if not isinstance(state, RigidBodyKinematics):
            return jnp.asarray(False)
        linear_shape = (self.bodies.capacity, self.bodies.ambient_dimension)
        orientation_shape = (
            self.bodies.capacity,
            self.bodies.orientation_dimension,
        )
        angular_shape = (
            self.bodies.capacity,
            self.bodies.angular_dimension,
        )
        if (
            jnp.shape(state.position) != linear_shape
            or jnp.shape(state.velocity) != linear_shape
            or jnp.shape(state.orientation) != orientation_shape
            or jnp.shape(state.angular_velocity) != angular_shape
        ):
            return jnp.asarray(False)
        finite = tree_allfinite(state)
        if self.bodies.ambient_dimension == 3:
            norm = jnp.linalg.norm(state.orientation, axis=-1)
            finite = finite & jnp.all(jnp.abs(norm - 1.0) <= 1.0e-8)
        return finite

    def project_tangent(
        self, state: RigidBodyKinematics, vector: RigidBodyKinematics, /
    ) -> RigidBodyKinematics:
        point = self._point(state, "Rigid-body state")
        ambient = self._point(vector, "Ambient rigid-body tangent")
        if self.orientation_geometry is None:
            orientation = ambient.orientation
        else:
            orientation = jax.vmap(self.orientation_geometry.project_tangent)(
                point.orientation,
                ambient.orientation,
            )
        return self.tangent_space.validate(
            RigidBodyKinematics(
                ambient.position,
                ambient.velocity,
                orientation,
                ambient.angular_velocity,
            )
        )

    def retract(
        self, state: RigidBodyKinematics, local_tangent: RigidBodyKinematics, /
    ) -> RigidBodyKinematics:
        point = self._point(state, "Rigid-body state")
        local = self.local_space.validate(local_tangent)
        if self.orientation_geometry is None:
            orientation = _principal_angle(point.orientation + local.orientation)
        else:
            orientation = jax.vmap(self.orientation_geometry.retract)(
                point.orientation,
                local.orientation,
            )
        return RigidBodyKinematics(
            point.position + local.position,
            point.velocity + local.velocity,
            orientation,
            point.angular_velocity + local.angular_velocity,
        )

    def inverse_retract(
        self, state: RigidBodyKinematics, point: RigidBodyKinematics, /
    ) -> RigidBodyKinematics:
        anchor = self._point(state, "Rigid-body chart anchor")
        target = self._point(point, "Rigid-body chart point")
        if self.orientation_geometry is None:
            orientation = _principal_angle(target.orientation - anchor.orientation)
        else:
            orientation = jax.vmap(self.orientation_geometry.inverse_retract)(
                anchor.orientation,
                target.orientation,
            )
        return self.local_space.validate(
            RigidBodyKinematics(
                target.position - anchor.position,
                target.velocity - anchor.velocity,
                orientation,
                target.angular_velocity - anchor.angular_velocity,
            )
        )

    def retraction_jvp(
        self,
        state: RigidBodyKinematics,
        local_tangent: RigidBodyKinematics,
        local_velocity: RigidBodyKinematics,
        /,
    ) -> RigidBodyKinematics:
        point = self._point(state, "Rigid-body state")
        local = self.local_space.validate(local_tangent)
        direction = self.local_space.validate(local_velocity)
        if self.orientation_geometry is None:
            orientation = direction.orientation
        else:
            orientation = jax.vmap(self.orientation_geometry.retraction_jvp)(
                point.orientation,
                local.orientation,
                direction.orientation,
            )
        return self.tangent_space.validate(
            RigidBodyKinematics(
                direction.position,
                direction.velocity,
                orientation,
                direction.angular_velocity,
            )
        )

    def retraction_inverse_jvp(
        self,
        state: RigidBodyKinematics,
        point: RigidBodyKinematics,
        tangent: RigidBodyKinematics,
        /,
    ) -> RigidBodyKinematics:
        anchor = self._point(state, "Rigid-body chart anchor")
        target = self._point(point, "Rigid-body chart point")
        physical = self.tangent_space.validate(tangent)
        if self.orientation_geometry is None:
            orientation = physical.orientation
        else:
            orientation = jax.vmap(self.orientation_geometry.retraction_inverse_jvp)(
                anchor.orientation,
                target.orientation,
                physical.orientation,
            )
        return self.local_space.validate(
            RigidBodyKinematics(
                physical.position,
                physical.velocity,
                orientation,
                physical.angular_velocity,
            )
        )

    def retraction_vjp(
        self,
        state: RigidBodyKinematics,
        local_tangent: RigidBodyKinematics,
        cotangent: RigidBodyKinematics,
        /,
    ) -> RigidBodyKinematics:
        point = self._point(state, "Rigid-body state")
        local = self.local_space.validate(local_tangent)
        physical = self.cotangent_space.validate(cotangent)
        if self.orientation_geometry is None:
            orientation = physical.orientation
        else:
            orientation = jax.vmap(self.orientation_geometry.retraction_vjp)(
                point.orientation,
                local.orientation,
                physical.orientation,
            )
        return self.local_cotangent_space.validate(
            RigidBodyKinematics(
                physical.position,
                physical.velocity,
                orientation,
                physical.angular_velocity,
            )
        )

    def transport_tangent(
        self,
        state: RigidBodyKinematics,
        point: RigidBodyKinematics,
        tangent: RigidBodyKinematics,
        /,
    ) -> RigidBodyKinematics:
        anchor = self._point(state, "Rigid-body transport source")
        target = self._point(point, "Rigid-body transport target")
        physical = self.tangent_space.validate(tangent)
        if self.orientation_geometry is None:
            orientation = physical.orientation
        else:
            orientation = jax.vmap(self.orientation_geometry.transport_tangent)(
                anchor.orientation,
                target.orientation,
                physical.orientation,
            )
        return self.tangent_space.validate(
            RigidBodyKinematics(
                physical.position,
                physical.velocity,
                orientation,
                physical.angular_velocity,
            )
        )

    def transport_cotangent_pullback(
        self,
        state: RigidBodyKinematics,
        point: RigidBodyKinematics,
        cotangent: RigidBodyKinematics,
        /,
    ) -> RigidBodyKinematics:
        anchor = self._point(state, "Rigid-body transport source")
        target = self._point(point, "Rigid-body transport target")
        physical = self.cotangent_space.validate(cotangent)
        if self.orientation_geometry is None:
            orientation = physical.orientation
        else:
            orientation = jax.vmap(
                self.orientation_geometry.transport_cotangent_pullback
            )(
                anchor.orientation,
                target.orientation,
                physical.orientation,
            )
        return self.cotangent_space.validate(
            RigidBodyKinematics(
                physical.position,
                physical.velocity,
                orientation,
                physical.angular_velocity,
            )
        )

    def cut_locus_margin(
        self, state: RigidBodyKinematics, point: RigidBodyKinematics, /
    ) -> Array:
        anchor = self._point(state, "Rigid-body chart anchor")
        target = self._point(point, "Rigid-body chart point")
        if self.orientation_geometry is None:
            difference = _principal_angle(target.orientation - anchor.orientation)
            return jnp.min(jnp.pi - jnp.abs(difference))
        margins = jax.vmap(self.orientation_geometry.cut_locus_margin)(
            anchor.orientation,
            target.orientation,
        )
        return jnp.min(margins)


_SYMMETRIC_INERTIA_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    evidence={"self_adjoint": "construction"},
)


def _rotation_matrix_to_quaternion(rotation: Array, /) -> Array:
    """Convert proper 3x3 rotation matrix(es) to canonical scalar-first quaternions."""
    r00 = rotation[..., 0, 0]
    r01 = rotation[..., 0, 1]
    r02 = rotation[..., 0, 2]
    r10 = rotation[..., 1, 0]
    r11 = rotation[..., 1, 1]
    r12 = rotation[..., 1, 2]
    r20 = rotation[..., 2, 0]
    r21 = rotation[..., 2, 1]
    r22 = rotation[..., 2, 2]
    eps = jnp.finfo(rotation.dtype).eps

    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22

    s0 = 2.0 * jnp.sqrt(jnp.maximum(t0, eps))
    q0 = jnp.stack(
        (0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), axis=-1
    )

    s1 = 2.0 * jnp.sqrt(jnp.maximum(t1, eps))
    q1 = jnp.stack(
        ((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), axis=-1
    )

    s2 = 2.0 * jnp.sqrt(jnp.maximum(t2, eps))
    q2 = jnp.stack(
        ((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), axis=-1
    )

    s3 = 2.0 * jnp.sqrt(jnp.maximum(t3, eps))
    q3 = jnp.stack(
        ((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), axis=-1
    )

    candidates = jnp.stack((q0, q1, q2, q3), axis=-2)
    radicands = jnp.stack((t0, t1, t2, t3), axis=-1)
    best = jnp.argmax(radicands, axis=-1)
    selected = jnp.take_along_axis(
        candidates,
        best[..., None, None],
        axis=-2,
    )[..., 0, :]
    return _normalize_quaternion(selected)


def _elementary_no_squish_step(
    orientation: Array,
    body_angular_momentum: Array,
    principal_inertia: Array,
    tau: Array,
    axis: int,
    /,
) -> tuple[Array, Array]:
    """Exact elementary body-axis rotation R_k(tau) of Miller-Kamberaj NO_SQUISH."""
    angle = tau * body_angular_momentum[..., axis] / principal_inertia[..., axis]
    half_angle = 0.5 * angle
    cos_half = jnp.cos(half_angle)[..., None]
    sin_half = jnp.sin(half_angle)[..., None]
    cos_full = jnp.cos(angle)
    sin_full = jnp.sin(angle)

    q0 = orientation[..., 0]
    q1 = orientation[..., 1]
    q2 = orientation[..., 2]
    q3 = orientation[..., 3]
    l0 = body_angular_momentum[..., 0]
    l1 = body_angular_momentum[..., 1]
    l2 = body_angular_momentum[..., 2]

    if axis == 0:
        permuted = jnp.stack((-q1, q0, q3, -q2), axis=-1)
        next_momentum = jnp.stack(
            (l0, cos_full * l1 + sin_full * l2, -sin_full * l1 + cos_full * l2),
            axis=-1,
        )
    elif axis == 1:
        permuted = jnp.stack((-q2, -q3, q0, q1), axis=-1)
        next_momentum = jnp.stack(
            (cos_full * l0 - sin_full * l2, l1, sin_full * l0 + cos_full * l2),
            axis=-1,
        )
    elif axis == 2:
        permuted = jnp.stack((-q3, q2, -q1, q0), axis=-1)
        next_momentum = jnp.stack(
            (cos_full * l0 + sin_full * l1, -sin_full * l0 + cos_full * l1, l2),
            axis=-1,
        )
    else:
        raise ValueError("Principal rotation axis must be 0, 1, or 2.")

    next_orientation = cos_half * orientation + sin_half * permuted
    return next_orientation, next_momentum


def _no_squish_single_step(
    orientation: Array,
    body_angular_momentum: Array,
    principal_inertia: Array,
    step_size: Array,
    /,
) -> tuple[Array, Array]:
    """Five-stage palindromic splitting R_3(dt/2) R_2(dt/2) R_1(dt) R_2(dt/2) R_3(dt/2)."""
    half_dt = 0.5 * step_size
    q, momentum = _elementary_no_squish_step(
        orientation, body_angular_momentum, principal_inertia, half_dt, 2
    )
    q, momentum = _elementary_no_squish_step(q, momentum, principal_inertia, half_dt, 1)
    q, momentum = _elementary_no_squish_step(q, momentum, principal_inertia, step_size, 0)
    q, momentum = _elementary_no_squish_step(q, momentum, principal_inertia, half_dt, 1)
    q, momentum = _elementary_no_squish_step(q, momentum, principal_inertia, half_dt, 2)
    return q, momentum


def no_squish_rotate(
    orientation: ArrayLike,
    body_angular_momentum: ArrayLike,
    principal_inertia: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    substeps: int = 1,
) -> tuple[Array, Array]:
    """Advance free rigid-body rotation with Miller-Kamberaj symplectic NO_SQUISH.

    Applies the 5-stage palindromic symmetric splitting
    ``R_3(dt/2) R_2(dt/2) R_1(dt) R_2(dt/2) R_3(dt/2)`` in the body principal
    frame. Preserves unit quaternion norm, exact world angular momentum, exact
    time-reversibility, and symplectic rotational energy conservation.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer.")
    q_raw = jnp.asarray(orientation)
    momentum_raw = jnp.asarray(body_angular_momentum)
    inertia_raw = jnp.asarray(principal_inertia)
    dt_raw = jnp.asarray(step_size)
    dtype = jnp.result_type(
        q_raw.dtype, momentum_raw.dtype, inertia_raw.dtype, dt_raw.dtype
    )
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
    q = q_raw.astype(dtype)
    momentum = momentum_raw.astype(dtype)
    inertia = inertia_raw.astype(dtype)
    dt = dt_raw.astype(dtype)

    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError("orientation must have trailing quaternion axis of length 4.")
    if momentum.ndim < 1 or momentum.shape[-1] != 3:
        raise ValueError("body_angular_momentum must have trailing axis of length 3.")
    if inertia.ndim < 1 or inertia.shape[-1] != 3:
        raise ValueError("principal_inertia must have trailing axis of length 3.")

    batch_shape = jnp.broadcast_shapes(
        q.shape[:-1], momentum.shape[:-1], inertia.shape[:-1], dt.shape
    )
    q = jnp.broadcast_to(q, batch_shape + (4,))
    momentum = jnp.broadcast_to(momentum, batch_shape + (3,))
    inertia = jnp.broadcast_to(inertia, batch_shape + (3,))
    dt = jnp.broadcast_to(dt, batch_shape)

    q = _normalize_quaternion(q)
    sub_dt = dt / jnp.asarray(substeps, dtype=dtype)

    if substeps == 1:
        q_next, momentum_next = _no_squish_single_step(q, momentum, inertia, sub_dt)
    else:

        def scan_body(
            carry: tuple[Array, Array], _: None
        ) -> tuple[tuple[Array, Array], None]:
            q_curr, momentum_curr = carry
            return _no_squish_single_step(q_curr, momentum_curr, inertia, sub_dt), None

        (q_next, momentum_next), _ = jax.lax.scan(
            scan_body, (q, momentum), length=substeps
        )
    return _normalize_quaternion(q_next), momentum_next


def _principal_inertia_decomposition(inertia_body: Array, /) -> tuple[Array, Array]:
    """Diagonalize symmetric 3x3 body inertia into proper SO(3) axes and principal moments."""
    sym = 0.5 * (inertia_body + jnp.swapaxes(inertia_body, -1, -2))
    batch_shape = sym.shape[:-2]
    eye = jnp.broadcast_to(jnp.eye(3, dtype=sym.dtype), sym.shape)
    diag = jnp.diagonal(sym, axis1=-2, axis2=-1)
    off_diag = jnp.max(
        jnp.abs(sym - eye * diag[..., None, :]),
        axis=(-2, -1),
    )
    scale = jnp.maximum(jnp.max(jnp.abs(sym), axis=(-2, -1)), 1.0)
    is_diagonal = off_diag <= 16.0 * jnp.finfo(sym.dtype).eps * scale

    flat = sym.reshape((-1, 3, 3))
    spectrum = self_adjoint_spectrum(
        Eigenproblem(DenseLinearOperator(flat, properties=_SYMMETRIC_INERTIA_PROPERTIES))
    )
    vectors = spectrum.eigenvectors.reshape(batch_shape + (3, 3))
    det = determinant_small_linear(SmallLinearSolvePlan(3), vectors)
    flip = jnp.where(det < 0.0, -1.0, 1.0).astype(sym.dtype)
    proper_vectors = vectors.at[..., :, 2].multiply(flip[..., None])
    basis = jnp.where(is_diagonal[..., None, None], eye, proper_vectors)
    principal = contract("...ji,...jk,...ki->...i", basis, sym, basis)
    return principal, basis


def symplectic_free_rigid_rotation(
    orientation: ArrayLike,
    angular_velocity_world: ArrayLike,
    inertia_body: ArrayLike,
    step_size: ArrayLike,
    /,
    *,
    substeps: int = 1,
) -> tuple[Array, Array]:
    """Advance torque-free 3-D rigid rotation using symplectic NO_SQUISH splitting.

    Accepts either principal inertia vectors of shape ``(..., 3)`` or general
    symmetric positive-definite body-frame inertia tensors ``(..., 3, 3)``,
    preserving scalar-first ``(w, x, y, z)`` canonicalization (``w >= 0``) and
    differentiability.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer.")
    q_raw = jnp.asarray(orientation)
    omega_raw = jnp.asarray(angular_velocity_world)
    inertia_raw = jnp.asarray(inertia_body)
    dt_raw = jnp.asarray(step_size)
    dtype = jnp.result_type(q_raw.dtype, omega_raw.dtype, inertia_raw.dtype, dt_raw.dtype)
    if not jnp.issubdtype(dtype, jnp.inexact):
        dtype = jnp.float64
    q = q_raw.astype(dtype)
    omega_world = omega_raw.astype(dtype)
    inertia = inertia_raw.astype(dtype)
    dt = dt_raw.astype(dtype)

    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError("orientation must have trailing quaternion axis of length 4.")
    if omega_world.ndim < 1 or omega_world.shape[-1] != 3:
        raise ValueError("angular_velocity_world must have trailing axis of length 3.")

    if inertia.ndim >= 2 and inertia.shape[-2:] == (3, 3):
        batch_shape = jnp.broadcast_shapes(
            q.shape[:-1], omega_world.shape[:-1], inertia.shape[:-2], dt.shape
        )
        q = _normalize_quaternion(jnp.broadcast_to(q, batch_shape + (4,)))
        omega_world = jnp.broadcast_to(omega_world, batch_shape + (3,))
        inertia_mat = jnp.broadcast_to(inertia, batch_shape + (3, 3))
        dt = jnp.broadcast_to(dt, batch_shape)
        principal, basis = _principal_inertia_decomposition(inertia_mat)
        q_basis = _rotation_matrix_to_quaternion(basis)
        q_principal = _normalize_quaternion(_quaternion_multiply(q, q_basis))
        rotation_principal = quaternion_rotation_matrix(q_principal)
        omega_principal = contract("...ji,...j->...i", rotation_principal, omega_world)
        momentum_principal = principal * omega_principal
        q_principal_next, momentum_next = no_squish_rotate(
            q_principal, momentum_principal, principal, dt, substeps=substeps
        )
        q_next = _normalize_quaternion(
            _quaternion_multiply(q_principal_next, _quaternion_conjugate(q_basis))
        )
        rotation_next = quaternion_rotation_matrix(q_principal_next)
        omega_world_next = contract(
            "...ij,...j->...i", rotation_next, momentum_next / principal
        )
        return q_next, omega_world_next

    if inertia.ndim >= 1 and inertia.shape[-1] == 3:
        batch_shape = jnp.broadcast_shapes(
            q.shape[:-1], omega_world.shape[:-1], inertia.shape[:-1], dt.shape
        )
        q = _normalize_quaternion(jnp.broadcast_to(q, batch_shape + (4,)))
        omega_world = jnp.broadcast_to(omega_world, batch_shape + (3,))
        principal = jnp.broadcast_to(inertia, batch_shape + (3,))
        dt = jnp.broadcast_to(dt, batch_shape)
        rotation = quaternion_rotation_matrix(q)
        omega_body = contract("...ji,...j->...i", rotation, omega_world)
        momentum_body = principal * omega_body
        q_next, momentum_next = no_squish_rotate(
            q, momentum_body, principal, dt, substeps=substeps
        )
        rotation_next = quaternion_rotation_matrix(q_next)
        omega_world_next = contract(
            "...ij,...j->...i", rotation_next, momentum_next / principal
        )
        return q_next, omega_world_next

    raise ValueError("inertia_body must have trailing shape (3,) or (3, 3).")


__all__ = [
    "CayleyGyroscopicResult",
    "PreparedRigidBodySet",
    "RigidBodyGyroscopicMode",
    "RigidBodyKinematics",
    "RigidBodyMassProperties",
    "RigidBodyLoad",
    "RigidBodyReferenceFrameRebase",
    "RigidBodySetPlan",
    "RigidBodyStateGeometry",
    "RigidBodyStepResult",
    "cayley_gyroscopic_velocity_update",
    "no_squish_rotate",
    "quaternion_rotation_matrix",
    "rigid_body_angular_acceleration",
    "rigid_body_drift",
    "rigid_body_kick_drift_kick",
    "rigid_body_world_inertia",
    "symplectic_free_rigid_rotation",
]
