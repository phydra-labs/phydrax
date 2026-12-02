#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._custom_root import custom_root
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...nonlinear import LocalRootPlan
from ...typing import checked, parse
from ._core import ParticleDiscretization
from ._pair_state import ParticlePairKeySpace
from ._pairwise import ParticlePairGeometry, ParticlePairRelation
from ._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from ._rigid_contact import RigidContactGeometry
from ._rigid_shape import (
    AbstractPreparedRigidContactShape,
    AbstractRigidContactShapePlan,
    bounded_contact_geometry,
    CompliantContactShapeKind,
    RigidContactGeometryBatch,
)
from ._signed_field import (
    posed_signed_field_coordinates,
    PosedSignedFieldQueryResult,
)


@final
class SuperquadricSetPlan(AbstractRigidContactShapePlan):
    semi_axes: Array
    first_blockiness: Array
    second_blockiness: Array
    material_ids: Array
    fixed_mask: Array
    plan_id: str = eqx.field(static=True)
    contact_geometry: SuperquadricContactPlan
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)

    def __init__(
        self,
        semi_axes: ArrayLike,
        first_blockiness: ArrayLike,
        second_blockiness: ArrayLike,
        material_ids: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        contact_geometry: SuperquadricContactPlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        axes = np.asarray(semi_axes, dtype=np.float64)
        first = np.asarray(first_blockiness, dtype=np.float64)
        second = np.asarray(second_blockiness, dtype=np.float64)
        material = np.asarray(material_ids)
        if axes.ndim != 2 or axes.shape[1] != 3 or axes.shape[0] == 0:
            raise ValueError("semi_axes must have nonempty shape (body,3).")
        count = axes.shape[0]
        if (
            first.shape != (count,)
            or second.shape != (count,)
            or material.shape != (count,)
        ):
            raise ValueError("Superquadric body properties must share body capacity.")
        if (
            np.any(~np.isfinite(axes))
            or np.any(axes <= 0.0)
            or np.any(~np.isfinite(first))
            or np.any(~np.isfinite(second))
            or np.any(first < 2.0)
            or np.any(second < 2.0)
            or not np.issubdtype(material.dtype, np.integer)
            or np.any(material < 0)
        ):
            raise ValueError("Superquadric shape/material parameters are invalid.")
        fixed = (
            np.zeros((count,), dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != (count,):
            raise ValueError("fixed_mask must have body-capacity shape.")
        geometry = (
            SuperquadricContactPlan() if contact_geometry is None else contact_geometry
        )
        if not isinstance(geometry, SuperquadricContactPlan):
            raise TypeError("contact_geometry must be a SuperquadricContactPlan.")
        generated = canonical_fingerprint(
            {
                "kind": "superquadric-set-plan",
                "contact_geometry": geometry.plan_id,
                "values": array_tree_fingerprint(
                    {
                        "semi_axes": axes,
                        "first_blockiness": first,
                        "second_blockiness": second,
                        "material_ids": material,
                        "fixed_mask": fixed,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.semi_axes = jnp.asarray(axes)
        self.first_blockiness = jnp.asarray(first)
        self.second_blockiness = jnp.asarray(second)
        self.material_ids = jnp.asarray(material, dtype=jnp.int32)
        self.fixed_mask = jnp.asarray(fixed)
        self.plan_id = identifier
        self.contact_geometry = geometry
        self.shape_kind = parse("superquadric", CompliantContactShapeKind, "shape_kind")

    def prepare(self, particles: ParticleDiscretization, /) -> PreparedSuperquadricSet:
        return PreparedSuperquadricSet(self, particles)

    def rigid_body_plan(self, particles: ParticleDiscretization, /) -> RigidBodySetPlan:
        if (
            particles.ambient_dimension != 3
            or particles.capacity != self.semi_axes.shape[0]
        ):
            raise ValueError(
                "Superquadrics require a matching three-dimensional population."
            )
        inertia = _superquadric_inertia(
            np.asarray(particles.safe_masses),
            np.asarray(self.semi_axes),
            np.asarray(self.first_blockiness),
            np.asarray(self.second_blockiness),
        )
        return RigidBodySetPlan(
            self.material_ids,
            inertia,
            fixed_mask=self.fixed_mask,
            name="superquadric-rigid-bodies",
        )


@final
class PreparedSuperquadricSet(AbstractPreparedRigidContactShape):
    plan: SuperquadricSetPlan
    particles: ParticleDiscretization
    semi_axes: Array
    first_blockiness: Array
    second_blockiness: Array
    bounding_radii: Array
    material_ids: Array
    prepared_id: str = eqx.field(static=True)
    bodies: PreparedRigidBodySet
    volumes: Array

    @checked
    def __init__(
        self, plan: SuperquadricSetPlan, particles: ParticleDiscretization, /
    ) -> None:
        if particles.ambient_dimension != 3 or plan.semi_axes.shape != (
            particles.capacity,
            3,
        ):
            raise ValueError("Superquadric plan requires matching 3D particle capacity.")
        active = particles.active_mask
        self.plan = plan
        self.particles = particles
        self.semi_axes = jnp.where(active[:, None], plan.semi_axes, 1.0)
        self.first_blockiness = jnp.where(active, plan.first_blockiness, 2.0)
        self.second_blockiness = jnp.where(active, plan.second_blockiness, 2.0)
        self.bounding_radii = jnp.where(
            active, jnp.linalg.norm(plan.semi_axes, axis=-1), 0.0
        )
        self.material_ids = jnp.where(active, plan.material_ids, 0)
        self.bodies = plan.rigid_body_plan(particles).prepare(particles)
        volumes = []
        for axes, first, second in zip(
            np.asarray(plan.semi_axes),
            np.asarray(plan.first_blockiness),
            np.asarray(plan.second_blockiness),
            strict=True,
        ):
            area = 4.0 * math.exp(
                2.0 * math.lgamma(1.0 + 1.0 / first) - math.lgamma(1.0 + 2.0 / first)
            )
            volumes.append(
                2.0
                * area
                * _beta_integral(float(second), 0.0, 2.0)
                * float(np.prod(axes))
            )
        self.volumes = jnp.where(
            active, jnp.asarray(volumes, dtype=particles.safe_masses.dtype), 0.0
        )
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-superquadric-set",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "bodies": self.bodies.prepared_id,
                "contact_measure": "point_force",
            }
        )

    @property
    def contact_material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.material_ids

    @property
    def shape_kind(self) -> CompliantContactShapeKind:
        return self.plan.shape_kind

    @property
    def shape_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return self.prepared_id

    @property
    def routes_per_pair(self) -> int:  # ty: ignore[incompatible-property-override]
        return 1

    def evaluate_signed_field_query(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        world_points: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> PosedSignedFieldQueryResult:
        """Refuse certification: the support witness is not a bounded field oracle."""
        _, _, scale, _ = posed_signed_field_coordinates(
            kinematics,
            body_indices,
            world_points,
            self.particles.active_mask,
            shape_scale=shape_scale,
        )
        return PosedSignedFieldQueryResult(
            jnp.full_like(scale, jnp.nan),
            jnp.full_like(scale, jnp.inf),
            jnp.full_like(scale, jnp.inf),
            jnp.zeros_like(scale, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            self.shape_id,
        )

    def pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        /,
        *,
        maximum_contact_routes: int,
        center_geometry: ParticlePairGeometry | None = None,
        distance_tolerance: float = 1.0e-12,
    ) -> RigidContactGeometryBatch:
        del center_geometry, distance_tolerance
        left, right = pairs.left_indices, pairs.right_indices
        witness = superquadric_pair_contact(
            self.plan.contact_geometry,
            self,
            kinematics.position,
            kinematics.orientation,
            left,
            right,
            shape_scale=shape_scale,
        )
        keys = pair_key_space.keys(pairs)
        relative = (
            kinematics.velocity[left]
            + jnp.cross(kinematics.angular_velocity[left], witness.left_arm)
            - kinematics.velocity[right]
            - jnp.cross(kinematics.angular_velocity[right], witness.right_arm)
        )
        normal_velocity = jnp.sum(relative * witness.normal, axis=-1)
        valid = pairs.valid & witness.valid
        geometry = RigidContactGeometry(
            witness.normal,
            witness.gap,
            jnp.where(valid, jnp.maximum(-witness.gap, 0.0), 0.0),
            witness.effective_radius,
            witness.contact_point,
            witness.left_arm,
            witness.right_arm,
            witness.left_arm,
            witness.right_arm,
            relative,
            normal_velocity,
            relative - normal_velocity[:, None] * witness.normal,
            kinematics.angular_velocity[left],
            kinematics.angular_velocity[right],
            keys.keys,
            jnp.zeros_like(left),
            jnp.zeros_like(right),
            valid,
            (~witness.valid).astype(jnp.int32),
            witness.regularity_margin,
            jnp.all(~pairs.valid | witness.valid),
            "rigid-contact:superquadric-pair",
            left,
            right,
            witness.normal,
            jnp.ones_like(witness.gap),
            witness.valid & (witness.effective_radius > 0.0),
            witness.regularity_margin,
            witness.residual,
        )
        return bounded_contact_geometry(
            geometry,
            keys,
            maximum_contact_routes,
            self.shape_id,
            left_material_ids=self.material_ids[left],
            right_material_ids=self.material_ids[right],
        )


class SuperquadricContactPlan(StrictModule, NonTrainableState):
    iterations: int = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        iterations: int = 24,
        relaxation: float = 0.5,
        residual_tolerance: float = 1.0e-6,
        plan_id: str | None = None,
    ) -> None:
        count = int(iterations)
        relax = float(relaxation)
        tolerance = float(residual_tolerance)
        if (
            count <= 0
            or not 0.0 < relax <= 1.0
            or not np.isfinite(tolerance)
            or tolerance <= 0.0
        ):
            raise ValueError("Superquadric contact iteration controls are invalid.")
        generated = canonical_fingerprint(
            {
                "kind": "superquadric-contact-plan",
                "iterations": count,
                "relaxation": relax,
                "residual_tolerance": tolerance,
            }
        )
        self.iterations = count
        self.relaxation = relax
        self.residual_tolerance = tolerance
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")


class SuperquadricContactResult(StrictModule):
    normal: Array
    gap: Array
    contact_point: Array
    left_arm: Array
    right_arm: Array
    effective_radius: Array
    left_principal_curvature: Array
    right_principal_curvature: Array
    residual: Array
    regularity_margin: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


def superquadric_pair_contact(
    plan: SuperquadricContactPlan,
    shapes: PreparedSuperquadricSet,
    position: Array,
    orientation: Array,
    left_indices: Array,
    right_indices: Array,
    /,
    *,
    shape_scale: Array | None = None,
    active_mask: Array | None = None,
) -> SuperquadricContactResult:
    if not isinstance(plan, SuperquadricContactPlan):
        raise TypeError("plan must be a SuperquadricContactPlan.")
    if not isinstance(shapes, PreparedSuperquadricSet):
        raise TypeError("shapes must be a PreparedSuperquadricSet.")
    positions = jnp.asarray(position)
    orientations = jnp.asarray(orientation)
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    if positions.shape != (shapes.particles.capacity, 3) or orientations.shape != (
        shapes.particles.capacity,
        4,
    ):
        raise ValueError("Superquadric pose arrays do not match body capacity.")
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Superquadric pair indices must be equal rank-1 arrays.")
    left_position = positions[left]
    right_position = positions[right]
    left_rotation = quaternion_rotation_matrix(orientations[left])
    right_rotation = quaternion_rotation_matrix(orientations[right])
    axes = (
        shapes.semi_axes
        if shape_scale is None
        else shapes.semi_axes * shape_scale[:, None]
    )
    left_axes = axes[left]
    right_axes = axes[right]
    left_first = shapes.first_blockiness[left]
    right_first = shapes.first_blockiness[right]
    left_second = shapes.second_blockiness[left]
    right_second = shapes.second_blockiness[right]
    displacement = right_position - left_position
    distance = jnp.linalg.norm(displacement, axis=-1)
    fallback = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0]), displacement.shape)
    direction = jnp.where(
        (distance > 0.0)[:, None],
        displacement / jnp.maximum(distance[:, None], 1.0e-30),
        fallback,
    )

    def support(
        rotation: Array, axes: Array, first: Array, second: Array, world_direction: Array
    ) -> Array:
        local_direction = contract("...ji,...j->...i", rotation, world_direction)
        local = jax.vmap(_support_local)(local_direction, axes, first, second)
        return contract("...ij,...j->...i", rotation, local)

    def iteration(_: Array, axis: Array) -> Array:
        left_support = left_position + support(
            left_rotation, left_axes, left_first, left_second, axis
        )
        right_support = right_position + support(
            right_rotation, right_axes, right_first, right_second, -axis
        )
        separation = right_support - left_support
        axial = jnp.sum(separation * axis, axis=-1, keepdims=True)
        tangent = separation - axial * axis
        scale = jnp.maximum(
            jnp.linalg.norm(separation, axis=-1, keepdims=True),
            jnp.minimum(jnp.min(left_axes, axis=-1), jnp.min(right_axes, axis=-1))[
                :, None
            ],
        )
        candidate = axis + plan.relaxation * tangent / jnp.maximum(scale, 1.0e-30)
        return candidate / jnp.maximum(
            jnp.linalg.norm(candidate, axis=-1, keepdims=True), 1.0e-30
        )

    direction = jax.lax.fori_loop(0, plan.iterations, iteration, direction)
    left_support = left_position + support(
        left_rotation, left_axes, left_first, left_second, direction
    )
    right_support = right_position + support(
        right_rotation, right_axes, right_first, right_second, -direction
    )
    separation = right_support - left_support
    gap = jnp.sum(separation * direction, axis=-1)
    tangent = separation - gap[:, None] * direction
    scale = jnp.maximum(
        jnp.minimum(jnp.min(left_axes, axis=-1), jnp.min(right_axes, axis=-1)),
        1.0e-30,
    )
    residual = jnp.linalg.norm(tangent, axis=-1) / scale
    left_local = contract("...ji,...j->...i", left_rotation, left_support - left_position)
    right_local = contract(
        "...ji,...j->...i", right_rotation, right_support - right_position
    )
    left_curvature, left_valid, left_margin = jax.vmap(_principal_curvature)(
        left_local, left_axes, left_first, left_second
    )
    right_curvature, right_valid, right_margin = jax.vmap(_principal_curvature)(
        right_local, right_axes, right_first, right_second
    )
    curvature_sum = 0.5 * jnp.sum(left_curvature + right_curvature, axis=-1)
    effective_radius = jnp.where(curvature_sum > 0.0, 1.0 / curvature_sum, 0.0)
    active = shapes.particles.active_mask if active_mask is None else active_mask
    active_shape = active[left] & active[right]
    finite = (
        jnp.all(jnp.isfinite(direction), axis=-1)
        & jnp.isfinite(gap)
        & jnp.isfinite(residual)
        & jnp.isfinite(effective_radius)
    )
    valid = (
        active_shape
        & (left != right)
        & (distance > 0.0)
        & (residual <= plan.residual_tolerance)
        & left_valid
        & right_valid
        & finite
    )
    normal = -direction
    contact_point = 0.5 * (left_support + right_support)
    margin = jnp.minimum(
        jnp.minimum(left_margin, right_margin),
        plan.residual_tolerance - residual,
    )
    return SuperquadricContactResult(
        normal,
        gap,
        contact_point,
        contact_point - left_position,
        contact_point - right_position,
        effective_radius,
        left_curvature,
        right_curvature,
        residual,
        margin,
        valid,
        plan.plan_id,
    )


def _support_local(direction: Array, axes: Array, first: Array, second: Array) -> Array:
    def dual_norm(value: Array) -> Array:
        first_dual = first / (first - 1.0)
        second_dual = second / (second - 1.0)
        scaled = axes * value
        planar = (
            jnp.abs(scaled[0]) ** first_dual + jnp.abs(scaled[1]) ** first_dual
        ) ** (second_dual / first_dual)
        return (planar + jnp.abs(scaled[2]) ** second_dual) ** (1.0 / second_dual)

    return jax.grad(dual_norm)(direction)


def _principal_curvature(
    point: Array, axes: Array, first: Array, second: Array
) -> tuple[Array, Array, Array]:
    scale = jnp.min(axes)

    def field(value: Array) -> Array:
        normalized = value / axes
        planar = (normalized[0] ** 2) ** (0.5 * first) + (normalized[1] ** 2) ** (
            0.5 * first
        )
        norm = (planar ** (second / first) + (normalized[2] ** 2) ** (0.5 * second)) ** (
            1.0 / second
        )
        return scale * (norm - 1.0)

    gradient = jax.grad(field)(point)
    step = jnp.sqrt(jnp.finfo(point.dtype).eps) * jnp.minimum(scale, 1.0)
    offsets = step * jnp.eye(3, dtype=point.dtype)
    plus = jax.vmap(jax.grad(field))(point[None, :] + offsets)
    minus = jax.vmap(jax.grad(field))(point[None, :] - offsets)
    hessian = ((plus - minus) / (2.0 * step)).T
    hessian = 0.5 * (hessian + hessian.T)
    gradient_norm = jnp.linalg.norm(gradient)
    normal = gradient / jnp.maximum(gradient_norm, 1.0e-30)
    projector = jnp.eye(3, dtype=point.dtype) - normal[:, None] * normal[None, :]
    shape = projector @ hessian @ projector / jnp.maximum(gradient_norm, 1.0e-30)
    eigenvalues = jnp.linalg.eigvalsh(shape)
    principal = eigenvalues[1:]
    valid = jnp.all(jnp.isfinite(principal)) & (gradient_norm > 1.0e-10)
    return principal, valid, jnp.minimum(gradient_norm, step)


def _superquadric_inertia(
    mass: np.ndarray, axes: np.ndarray, first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    result = np.zeros((mass.shape[0], 3, 3), dtype=np.result_type(mass, axes))
    for index in range(mass.shape[0]):
        p = float(first[index])
        q = float(second[index])
        area = 4.0 * math.exp(
            2.0 * math.lgamma(1.0 + 1.0 / p) - math.lgamma(1.0 + 2.0 / p)
        )
        planar_second = (4.0 / (p * p)) * math.exp(
            math.lgamma(3.0 / p) + math.lgamma(1.0 / p) - math.lgamma(1.0 + 4.0 / p)
        )
        i0 = _beta_integral(q, 0.0, 2.0)
        i4 = _beta_integral(q, 0.0, 4.0)
        iz = _beta_integral(q, 2.0, 2.0)
        mean_x2 = axes[index, 0] ** 2 * planar_second * i4 / (area * i0)
        mean_y2 = axes[index, 1] ** 2 * planar_second * i4 / (area * i0)
        mean_z2 = axes[index, 2] ** 2 * iz / i0
        diagonal = mass[index] * np.asarray(
            (
                mean_y2 + mean_z2,
                mean_x2 + mean_z2,
                mean_x2 + mean_y2,
            )
        )
        result[index] = np.diag(diagonal)
    return result


def _beta_integral(exponent: float, moment_power: float, radial_power: float) -> float:
    return math.exp(
        math.lgamma((moment_power + 1.0) / exponent)
        + math.lgamma(1.0 + radial_power / exponent)
        - math.lgamma(1.0 + (moment_power + radial_power + 1.0) / exponent)
        - math.log(exponent)
    )


_SMALL_SOLVE_4 = SmallLinearSolvePlan(4)
_POLY_SQ_RAY_ROOT = LocalRootPlan(
    maximum_steps=24,
    tolerance=1.0e-12,
    minimum_derivative=1.0e-14,
    plan_id="poly-superellipsoid-surface-ray",
)


def _safe_norm(vec: Array, /, *, axis: int = -1, keepdims: bool = False) -> Array:
    """Reverse-mode AD-safe Euclidean norm with finite zero-vector gradients."""
    sq = jnp.sum(vec * vec, axis=axis, keepdims=keepdims)
    pos = sq > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


@jax.custom_jvp
def _abs_power_deriv(u: Array, p: Array) -> Array:
    abs_u = jnp.abs(u)
    safe = jnp.where(abs_u > 0.0, abs_u, 1.0)
    return p * jnp.sign(u) * jnp.where(abs_u > 0.0, safe ** (p - 1.0), 0.0)


@_abs_power_deriv.defjvp
def _abs_power_deriv_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    u, p = primals
    du, dp = tangents
    abs_u = jnp.abs(u)
    pos = abs_u > 0.0
    safe = jnp.where(pos, abs_u, 1.0)
    value = _abs_power_deriv(u, p)
    second = (
        p
        * (p - 1.0)
        * jnp.where(
            p == 2.0,
            1.0,
            jnp.where(pos, safe ** (p - 2.0), 0.0),
        )
    )
    d_p = jnp.where(
        pos,
        jnp.sign(u) * (safe ** (p - 1.0)) * (1.0 + p * jnp.log(safe)),
        0.0,
    )
    return value, second * du + d_p * dp


@jax.custom_jvp
def _abs_power(u: Array, p: Array) -> Array:
    abs_u = jnp.abs(u)
    safe = jnp.where(abs_u > 0.0, abs_u, 1.0)
    return jnp.where(abs_u > 0.0, safe**p, 0.0)


@_abs_power.defjvp
def _abs_power_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    u, p = primals
    du, dp = tangents
    abs_u = jnp.abs(u)
    pos = abs_u > 0.0
    safe = jnp.where(pos, abs_u, 1.0)
    d_p = jnp.where(pos, (safe**p) * jnp.log(safe), 0.0)
    return _abs_power(u, p), _abs_power_deriv(u, p) * du + d_p * dp


@jax.custom_jvp
def _nonneg_power_deriv(r: Array, alpha: Array) -> Array:
    safe = jnp.where(r > 0.0, r, 1.0)
    return jnp.where(
        alpha == 1.0,
        1.0,
        jnp.where(r > 0.0, alpha * safe ** (alpha - 1.0), 0.0),
    )


@_nonneg_power_deriv.defjvp
def _nonneg_power_deriv_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    r, alpha = primals
    dr, dalpha = tangents
    pos = r > 0.0
    safe = jnp.where(pos, r, 1.0)
    value = _nonneg_power_deriv(r, alpha)
    second = jnp.where(
        alpha == 1.0,
        0.0,
        jnp.where(
            alpha == 2.0,
            2.0,
            jnp.where(pos, alpha * (alpha - 1.0) * safe ** (alpha - 2.0), 0.0),
        ),
    )
    d_alpha = jnp.where(
        pos,
        (safe ** (alpha - 1.0)) * (1.0 + alpha * jnp.log(safe)),
        0.0,
    )
    return value, second * dr + d_alpha * dalpha


@jax.custom_jvp
def _nonneg_power(r: Array, alpha: Array) -> Array:
    safe = jnp.where(r > 0.0, r, 1.0)
    return jnp.where(r > 0.0, safe**alpha, 0.0)


@_nonneg_power.defjvp
def _nonneg_power_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    r, alpha = primals
    dr, dalpha = tangents
    pos = r > 0.0
    safe = jnp.where(pos, r, 1.0)
    d_alpha = jnp.where(pos, (safe**alpha) * jnp.log(safe), 0.0)
    return _nonneg_power(r, alpha), _nonneg_power_deriv(r, alpha) * dr + d_alpha * dalpha


def _poly_superellipsoid_local_field(
    point: Array,
    axes_pos: Array,
    axes_neg: Array,
    first: Array,
    second: Array,
    octant_blend_width: float,
    /,
) -> Array:
    """Degree-2 homogeneous C1 poly-superellipsoid implicit field f(x) = mu(x)^2 - 1."""
    if octant_blend_width > 0.0:
        blend = jax.nn.sigmoid(point / octant_blend_width)
        axes = axes_neg + (axes_pos - axes_neg) * blend
    else:
        axes = jnp.where(point >= 0.0, axes_pos, axes_neg)
    u = point / axes
    planar_raw = _abs_power(u[0], first) + _abs_power(u[1], first)
    planar = _nonneg_power(planar_raw, second / first)
    total = planar + _abs_power(u[2], second)
    return _nonneg_power(total, 2.0 / second) - 1.0


def poly_superellipsoid_curvature(
    local_point: ArrayLike,
    semi_axes_pos: ArrayLike,
    semi_axes_neg: ArrayLike,
    first_blockiness: ArrayLike,
    second_blockiness: ArrayLike,
    /,
    *,
    octant_blend_width: float = 0.0,
) -> tuple[Array, Array, Array, Array]:
    """Compute exact analytical Hessian mean, Gaussian, and principal curvatures.

    Uses exact second derivatives of the implicit surface (no finite differences)
    via Goldman's closed-form Weingarten invariants.
    """
    point = jnp.asarray(local_point, dtype=jnp.float64)
    a_pos = jnp.asarray(semi_axes_pos, dtype=point.dtype)
    a_neg = jnp.asarray(semi_axes_neg, dtype=point.dtype)
    first = jnp.asarray(first_blockiness, dtype=point.dtype)
    second = jnp.asarray(second_blockiness, dtype=point.dtype)

    def field(x: Array) -> Array:
        return _poly_superellipsoid_local_field(
            x, a_pos, a_neg, first, second, octant_blend_width
        )

    gradient = jax.grad(field)(point)
    hessian = jax.hessian(field)(point)
    hessian = 0.5 * (hessian + hessian.T)
    grad_norm = _safe_norm(gradient)
    safe_norm = jnp.where(grad_norm > 1.0e-30, grad_norm, 1.0)
    normal = gradient / safe_norm
    projector = jnp.eye(3, dtype=point.dtype) - normal[:, None] * normal[None, :]
    shape_operator = (projector @ hessian @ projector) / safe_norm
    trace_s = jnp.trace(shape_operator)
    trace_s2 = jnp.sum(shape_operator * shape_operator)
    mean_curvature = 0.5 * trace_s
    gaussian_curvature = 0.5 * (trace_s * trace_s - trace_s2)
    discriminant = mean_curvature * mean_curvature - gaussian_curvature
    pos_disc = discriminant > 0.0
    delta = jnp.where(pos_disc, jnp.sqrt(jnp.where(pos_disc, discriminant, 1.0)), 0.0)
    principal = jnp.stack((mean_curvature - delta, mean_curvature + delta), axis=-1)
    valid = (
        jnp.isfinite(mean_curvature)
        & jnp.isfinite(gaussian_curvature)
        & jnp.all(jnp.isfinite(principal))
        & (grad_norm > 1.0e-12)
    )
    return mean_curvature, gaussian_curvature, principal, valid


def obb_sat_separated(
    left_center: ArrayLike,
    left_rotation: ArrayLike,
    left_half_extents: ArrayLike,
    right_center: ArrayLike,
    right_rotation: ArrayLike,
    right_half_extents: ArrayLike,
    /,
    *,
    tolerance: float = 1.0e-12,
) -> tuple[Array, Array]:
    """15-axis Oriented Bounding Box Separating Axis Theorem (OBB SAT) filter.

    Tests all 3 face normals of box A, 3 face normals of box B, and 9 edge-edge
    cross products ``u_i x v_j``. Returns ``(separated, separation_bound)``.
    """
    c_a = jnp.asarray(left_center, dtype=jnp.float64)
    r_a = jnp.asarray(left_rotation, dtype=c_a.dtype)
    h_a = jnp.asarray(left_half_extents, dtype=c_a.dtype)
    c_b = jnp.asarray(right_center, dtype=c_a.dtype)
    r_b = jnp.asarray(right_rotation, dtype=c_a.dtype)
    h_b = jnp.asarray(right_half_extents, dtype=c_a.dtype)

    u_axes = jnp.swapaxes(r_a, -1, -2)  # (..., 3, 3): rows are u_0, u_1, u_2
    v_axes = jnp.swapaxes(r_b, -1, -2)  # (..., 3, 3): rows are v_0, v_1, v_2
    cross_axes = jnp.cross(
        u_axes[..., :, None, :],
        v_axes[..., None, :, :],
    ).reshape(c_a.shape[:-1] + (9, 3))
    all_axes = jnp.concatenate((u_axes, v_axes, cross_axes), axis=-2)  # (..., 15, 3)

    axis_sq = jnp.sum(all_axes * all_axes, axis=-1)
    valid_axis = axis_sq > (tolerance * tolerance)
    axis_norms = jnp.where(valid_axis, jnp.sqrt(jnp.where(valid_axis, axis_sq, 1.0)), 1.0)
    unit_axes = jnp.where(valid_axis[..., None], all_axes / axis_norms[..., None], 0.0)

    displacement = c_b - c_a
    center_proj = jnp.abs(contract("...ai,...i->...a", unit_axes, displacement))
    proj_a = contract(
        "...ak,...k->...a",
        jnp.abs(contract("...ai,...ki->...ak", unit_axes, u_axes)),
        h_a,
    )
    proj_b = contract(
        "...ak,...k->...a",
        jnp.abs(contract("...ai,...ki->...ak", unit_axes, v_axes)),
        h_b,
    )
    axis_gap = jnp.where(valid_axis, center_proj - (proj_a + proj_b), -jnp.inf)
    separation_bound = jnp.max(axis_gap, axis=-1)
    separated = separation_bound > 0.0
    return separated, separation_bound


def _octant_moment(
    a: float,
    b: float,
    c: float,
    p: float,
    q: float,
    alpha: int,
    beta: int,
    gamma: int,
) -> float:
    """Exact integral of x^alpha y^beta z^gamma over one positive superquadric octant."""
    log_beta_xy = (
        math.lgamma((alpha + 1.0) / p)
        + math.lgamma((beta + 1.0) / p)
        - math.lgamma((alpha + beta + 2.0) / p)
    )
    log_dirichlet = (
        math.lgamma((alpha + beta + 2.0) / q)
        + math.lgamma((gamma + 1.0) / q)
        - math.lgamma(1.0 + (alpha + beta + gamma + 3.0) / q)
    )
    prefactor = (a ** (alpha + 1)) * (b ** (beta + 1)) * (c ** (gamma + 1)) / (p * q * q)
    return prefactor * math.exp(log_beta_xy + log_dirichlet)


def _poly_superellipsoid_mass_properties(
    masses: np.ndarray,
    axes_pos: np.ndarray,
    axes_neg: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact octant-summed volume, geometric COM offset, and 3x3 COM inertia tensor."""
    count = masses.shape[0]
    volumes = np.zeros((count,), dtype=np.float64)
    com_offsets = np.zeros((count, 3), dtype=np.float64)
    inertias = np.zeros((count, 3, 3), dtype=np.float64)

    for index in range(count):
        p = float(first[index])
        q = float(second[index])
        vol = 0.0
        first_m = np.zeros((3,), dtype=np.float64)
        second_m = np.zeros((3, 3), dtype=np.float64)
        for sx in (-1, 1):
            a = float(axes_pos[index, 0] if sx > 0 else axes_neg[index, 0])
            for sy in (-1, 1):
                b = float(axes_pos[index, 1] if sy > 0 else axes_neg[index, 1])
                for sz in (-1, 1):
                    c = float(axes_pos[index, 2] if sz > 0 else axes_neg[index, 2])
                    vol += _octant_moment(a, b, c, p, q, 0, 0, 0)
                    first_m[0] += sx * _octant_moment(a, b, c, p, q, 1, 0, 0)
                    first_m[1] += sy * _octant_moment(a, b, c, p, q, 0, 1, 0)
                    first_m[2] += sz * _octant_moment(a, b, c, p, q, 0, 0, 1)
                    second_m[0, 0] += _octant_moment(a, b, c, p, q, 2, 0, 0)
                    second_m[1, 1] += _octant_moment(a, b, c, p, q, 0, 2, 0)
                    second_m[2, 2] += _octant_moment(a, b, c, p, q, 0, 0, 2)
                    m_xy = sx * sy * _octant_moment(a, b, c, p, q, 1, 1, 0)
                    m_xz = sx * sz * _octant_moment(a, b, c, p, q, 1, 0, 1)
                    m_yz = sy * sz * _octant_moment(a, b, c, p, q, 0, 1, 1)
                    second_m[0, 1] += m_xy
                    second_m[1, 0] += m_xy
                    second_m[0, 2] += m_xz
                    second_m[2, 0] += m_xz
                    second_m[1, 2] += m_yz
                    second_m[2, 1] += m_yz
        com = first_m / vol
        cov = second_m / vol - np.outer(com, com)
        inertia = float(masses[index]) * (np.trace(cov) * np.eye(3) - cov)
        volumes[index] = vol
        com_offsets[index] = com
        inertias[index] = 0.5 * (inertia + inertia.T)
    return volumes, com_offsets, inertias


@final
class PolySuperEllipsoidContactPlan(StrictModule, NonTrainableState):
    """Controls for warm-started 4x4 Podlozhnyuk KKT homotopy Newton contact."""

    iterations: int = eqx.field(static=True)
    homotopy_steps: int = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    use_obb_filter: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        iterations: int = 28,
        homotopy_steps: int = 4,
        residual_tolerance: float = 1.0e-9,
        use_obb_filter: bool = True,
        plan_id: str | None = None,
    ) -> None:
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, int)
            or iterations <= 0
        ):
            raise ValueError("iterations must be a positive integer.")
        if (
            isinstance(homotopy_steps, bool)
            or not isinstance(homotopy_steps, int)
            or homotopy_steps <= 0
        ):
            raise ValueError("homotopy_steps must be a positive integer.")
        tol = float(residual_tolerance)
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("residual_tolerance must be finite and strictly positive.")
        if not isinstance(use_obb_filter, bool):
            raise TypeError("use_obb_filter must be a bool.")
        generated = canonical_fingerprint(
            {
                "kind": "poly-superellipsoid-contact-plan",
                "iterations": iterations,
                "homotopy_steps": homotopy_steps,
                "residual_tolerance": tol,
                "use_obb_filter": use_obb_filter,
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.iterations = iterations
        self.homotopy_steps = homotopy_steps
        self.residual_tolerance = tol
        self.use_obb_filter = use_obb_filter
        self.plan_id = identifier


@final
class PolySuperEllipsoidSetPlan(AbstractRigidContactShapePlan):
    """Six-semi-axis asymmetric poly-superellipsoid shape population."""

    semi_axes_pos: Array
    semi_axes_neg: Array
    first_blockiness: Array
    second_blockiness: Array
    material_ids: Array
    fixed_mask: Array
    octant_blend_width: float = eqx.field(static=True)
    contact_geometry: PolySuperEllipsoidContactPlan
    plan_id: str = eqx.field(static=True)
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)

    def __init__(
        self,
        semi_axes_pos: ArrayLike,
        semi_axes_neg: ArrayLike,
        first_blockiness: ArrayLike,
        second_blockiness: ArrayLike,
        material_ids: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        octant_blend_width: float = 0.0,
        contact_geometry: PolySuperEllipsoidContactPlan | None = None,
        plan_id: str | None = None,
    ) -> None:
        a_pos = np.asarray(semi_axes_pos, dtype=np.float64)
        a_neg = np.asarray(semi_axes_neg, dtype=np.float64)
        first = np.asarray(first_blockiness, dtype=np.float64)
        second = np.asarray(second_blockiness, dtype=np.float64)
        material = np.asarray(material_ids)
        if a_pos.ndim != 2 or a_pos.shape[1] != 3 or a_pos.shape[0] == 0:
            raise ValueError("semi_axes_pos must have nonempty shape (body, 3).")
        count = a_pos.shape[0]
        if (
            a_neg.shape != (count, 3)
            or first.shape != (count,)
            or second.shape != (count,)
            or material.shape != (count,)
        ):
            raise ValueError("Poly-superellipsoid arrays must share body capacity.")
        blend = float(octant_blend_width)
        if (
            np.any(~np.isfinite(a_pos))
            or np.any(~np.isfinite(a_neg))
            or np.any(a_pos <= 0.0)
            or np.any(a_neg <= 0.0)
            or np.any(~np.isfinite(first))
            or np.any(~np.isfinite(second))
            or np.any(first < 2.0)
            or np.any(second < 2.0)
            or not np.isfinite(blend)
            or blend < 0.0
            or not np.issubdtype(material.dtype, np.integer)
            or np.any(material < 0)
        ):
            raise ValueError("Poly-superellipsoid shape/material parameters are invalid.")
        fixed = (
            np.zeros((count,), dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != (count,):
            raise ValueError("fixed_mask must have body-capacity shape.")
        geometry = (
            PolySuperEllipsoidContactPlan()
            if contact_geometry is None
            else contact_geometry
        )
        if not isinstance(geometry, PolySuperEllipsoidContactPlan):
            raise TypeError("contact_geometry must be a PolySuperEllipsoidContactPlan.")
        generated = canonical_fingerprint(
            {
                "kind": "poly-superellipsoid-set-plan",
                "contact_geometry": geometry.plan_id,
                "octant_blend_width": blend,
                "values": array_tree_fingerprint(
                    {
                        "semi_axes_pos": a_pos,
                        "semi_axes_neg": a_neg,
                        "first_blockiness": first,
                        "second_blockiness": second,
                        "material_ids": material,
                        "fixed_mask": fixed,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.semi_axes_pos = jnp.asarray(a_pos, dtype=jnp.float64)
        self.semi_axes_neg = jnp.asarray(a_neg, dtype=jnp.float64)
        self.first_blockiness = jnp.asarray(first, dtype=jnp.float64)
        self.second_blockiness = jnp.asarray(second, dtype=jnp.float64)
        self.material_ids = jnp.asarray(material, dtype=jnp.int32)
        self.fixed_mask = jnp.asarray(fixed, dtype=jnp.bool_)
        self.octant_blend_width = blend
        self.contact_geometry = geometry
        self.plan_id = identifier
        self.shape_kind = parse("superquadric", CompliantContactShapeKind, "shape_kind")

    def prepare(
        self, particles: ParticleDiscretization, /
    ) -> PreparedPolySuperEllipsoidSet:
        return PreparedPolySuperEllipsoidSet(self, particles)

    def rigid_body_plan(self, particles: ParticleDiscretization, /) -> RigidBodySetPlan:
        if (
            particles.ambient_dimension != 3
            or particles.capacity != self.semi_axes_pos.shape[0]
        ):
            raise ValueError(
                "Poly-superellipsoids require a matching three-dimensional population."
            )
        _, _, inertia = _poly_superellipsoid_mass_properties(
            np.asarray(particles.safe_masses, dtype=np.float64),
            np.asarray(self.semi_axes_pos, dtype=np.float64),
            np.asarray(self.semi_axes_neg, dtype=np.float64),
            np.asarray(self.first_blockiness, dtype=np.float64),
            np.asarray(self.second_blockiness, dtype=np.float64),
        )
        return RigidBodySetPlan(
            self.material_ids,
            inertia,
            fixed_mask=self.fixed_mask,
            name="poly-superellipsoid-rigid-bodies",
        )


@final
class PreparedPolySuperEllipsoidSet(AbstractPreparedRigidContactShape):
    plan: PolySuperEllipsoidSetPlan
    particles: ParticleDiscretization
    semi_axes_pos: Array
    semi_axes_neg: Array
    first_blockiness: Array
    second_blockiness: Array
    geometric_center_offsets: Array
    obb_local_centers: Array
    obb_half_extents: Array
    bounding_radii: Array
    material_ids: Array
    prepared_id: str = eqx.field(static=True)
    bodies: PreparedRigidBodySet
    volumes: Array

    @checked
    def __init__(
        self,
        plan: PolySuperEllipsoidSetPlan,
        particles: ParticleDiscretization,
        /,
    ) -> None:
        if particles.ambient_dimension != 3 or plan.semi_axes_pos.shape != (
            particles.capacity,
            3,
        ):
            raise ValueError(
                "Poly-superellipsoid plan requires matching 3D particle capacity."
            )
        active = particles.active_mask
        dtype = particles.safe_masses.dtype
        volumes, com_offsets, _ = _poly_superellipsoid_mass_properties(
            np.asarray(particles.safe_masses, dtype=np.float64),
            np.asarray(plan.semi_axes_pos, dtype=np.float64),
            np.asarray(plan.semi_axes_neg, dtype=np.float64),
            np.asarray(plan.first_blockiness, dtype=np.float64),
            np.asarray(plan.second_blockiness, dtype=np.float64),
        )
        a_pos = jnp.where(active[:, None], plan.semi_axes_pos.astype(dtype), 1.0)
        a_neg = jnp.where(active[:, None], plan.semi_axes_neg.astype(dtype), 1.0)
        com_offsets_arr = jnp.where(
            active[:, None], jnp.asarray(com_offsets, dtype=dtype), 0.0
        )
        max_com_extents = jnp.maximum(
            jnp.abs(a_pos - com_offsets_arr), jnp.abs(a_neg + com_offsets_arr)
        )
        self.plan = plan
        self.particles = particles
        self.semi_axes_pos = a_pos
        self.semi_axes_neg = a_neg
        self.first_blockiness = jnp.where(
            active, plan.first_blockiness.astype(dtype), 2.0
        )
        self.second_blockiness = jnp.where(
            active, plan.second_blockiness.astype(dtype), 2.0
        )
        self.geometric_center_offsets = com_offsets_arr
        self.obb_local_centers = 0.5 * (a_pos - a_neg) - com_offsets_arr
        self.obb_half_extents = 0.5 * (a_pos + a_neg)
        self.bounding_radii = jnp.where(active, _safe_norm(max_com_extents, axis=-1), 0.0)
        self.material_ids = jnp.where(active, plan.material_ids, 0)
        self.bodies = plan.rigid_body_plan(particles).prepare(particles)
        self.volumes = jnp.where(active, jnp.asarray(volumes, dtype=dtype), 0.0)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-poly-superellipsoid-set",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "bodies": self.bodies.prepared_id,
                "contact_measure": "point_force",
            }
        )

    @property
    def contact_material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.material_ids

    @property
    def shape_kind(self) -> CompliantContactShapeKind:
        return self.plan.shape_kind

    @property
    def shape_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return self.prepared_id

    @property
    def routes_per_pair(self) -> int:  # ty: ignore[incompatible-property-override]
        return 1

    def evaluate_signed_field_query(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        world_points: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> PosedSignedFieldQueryResult:
        """Refuse certification: the KKT witness is not a bounded SDF oracle."""
        _, _, scale, _ = posed_signed_field_coordinates(
            kinematics,
            body_indices,
            world_points,
            self.particles.active_mask,
            shape_scale=shape_scale,
        )
        return PosedSignedFieldQueryResult(
            jnp.full_like(scale, jnp.nan),
            jnp.full_like(scale, jnp.inf),
            jnp.full_like(scale, jnp.inf),
            jnp.zeros_like(scale, dtype=jnp.bool_),
            jnp.asarray(False, dtype=jnp.bool_),
            self.shape_id,
        )

    def pair_geometry(
        self,
        kinematics: RigidBodyKinematics,
        shape_scale: Array,
        pairs: ParticlePairRelation,
        pair_key_space: ParticlePairKeySpace,
        /,
        *,
        maximum_contact_routes: int,
        center_geometry: ParticlePairGeometry | None = None,
        distance_tolerance: float = 1.0e-12,
    ) -> RigidContactGeometryBatch:
        del center_geometry, distance_tolerance
        left, right = pairs.left_indices, pairs.right_indices
        witness = poly_superellipsoid_pair_contact(
            self.plan.contact_geometry,
            self,
            kinematics.position,
            kinematics.orientation,
            left,
            right,
            shape_scale=shape_scale,
        )
        keys = pair_key_space.keys(pairs)
        relative = (
            kinematics.velocity[left]
            + jnp.cross(kinematics.angular_velocity[left], witness.left_arm)
            - kinematics.velocity[right]
            - jnp.cross(kinematics.angular_velocity[right], witness.right_arm)
        )
        normal_velocity = jnp.sum(relative * witness.normal, axis=-1)
        valid = pairs.valid & witness.valid & ~witness.obb_rejected
        geometry = RigidContactGeometry(
            witness.normal,
            witness.gap,
            jnp.where(valid, witness.overlap, 0.0),
            witness.effective_radius,
            witness.contact_point,
            witness.left_arm,
            witness.right_arm,
            witness.left_arm,
            witness.right_arm,
            relative,
            normal_velocity,
            relative - normal_velocity[:, None] * witness.normal,
            kinematics.angular_velocity[left],
            kinematics.angular_velocity[right],
            keys.keys,
            jnp.zeros_like(left),
            jnp.zeros_like(right),
            valid,
            (~witness.valid).astype(jnp.int32),
            self.plan.contact_geometry.residual_tolerance - witness.residual,
            jnp.all(~pairs.valid | witness.valid),
            "rigid-contact:poly-superellipsoid-pair",
            left,
            right,
            witness.normal,
            jnp.ones_like(witness.gap),
            valid & (witness.effective_radius > 0.0),
            self.plan.contact_geometry.residual_tolerance - witness.residual,
            witness.residual,
        )
        return bounded_contact_geometry(
            geometry,
            keys,
            maximum_contact_routes,
            self.shape_id,
            left_material_ids=self.material_ids[left],
            right_material_ids=self.material_ids[right],
        )


@final
class PolySuperEllipsoidContactResult(StrictModule):
    normal: Array
    gap: Array
    overlap: Array
    contact_point: Array
    left_arm: Array
    right_arm: Array
    effective_radius: Array
    left_mean_curvature: Array
    left_gaussian_curvature: Array
    right_mean_curvature: Array
    right_gaussian_curvature: Array
    left_principal_curvature: Array
    right_principal_curvature: Array
    kkt_state: Array
    residual: Array
    obb_rejected: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


def _podlozhnyuk_newton_stage(
    res_fn: Callable[[Array], Array],
    z_init: Array,
    n_steps: int,
    residual_tolerance: float,
    /,
) -> Array:
    """Damped 4x4 Podlozhnyuk KKT Newton stage preserving lambda > 0."""
    dtype = z_init.dtype

    def step_body(_step: int, state: Array) -> Array:
        res = res_fn(state)
        merit = 0.5 * jnp.sum(res * res)
        jac = jax.jacfwd(res_fn)(state)
        solved = solve_small_linear(_SMALL_SOLVE_4, jac, res)
        damped_jac = jac + 1.0e-6 * jnp.eye(4, dtype=dtype)
        fallback = solve_small_linear(_SMALL_SOLVE_4, damped_jac, res)
        step = jnp.where(
            jnp.all(solved.successful) & jnp.all(jnp.isfinite(solved.value)),
            -solved.value,
            jnp.where(
                jnp.all(fallback.successful) & jnp.all(jnp.isfinite(fallback.value)),
                -fallback.value,
                jnp.zeros_like(state),
            ),
        )
        slope = jnp.dot(res, jac @ step)

        def ls_body(
            _ls: int, carry: tuple[Array, Array, Array]
        ) -> tuple[Array, Array, Array]:
            alpha, best, accepted = carry
            trial = state + alpha * step
            valid_lam = trial[3] > 1.0e-6
            t_res = res_fn(trial)
            t_merit = 0.5 * jnp.sum(t_res * t_res)
            ok = (
                ~accepted
                & valid_lam
                & jnp.isfinite(t_merit)
                & (t_merit <= merit + 1.0e-4 * alpha * jnp.minimum(slope, 0.0))
            )
            return 0.5 * alpha, jnp.where(ok, trial, best), accepted | ok

        _, candidate, accepted = jax.lax.fori_loop(
            0,
            14,
            ls_body,
            (
                jnp.asarray(1.0, dtype=dtype),
                state,
                jnp.asarray(False, dtype=jnp.bool_),
            ),
        )
        converged = _safe_norm(res) <= residual_tolerance * 0.1
        return jnp.where(converged | ~accepted, state, candidate)

    return jax.lax.fori_loop(0, n_steps, step_body, z_init)


def _podlozhnyuk_tangent_solve(linearize: Callable[[Array], Array], rhs: Array) -> Array:
    """Exact 4x4 KKT IFT tangent solve via phydrax.linalg."""
    basis = jnp.eye(4, dtype=rhs.dtype)
    matrix = jax.vmap(linearize)(basis).T

    def solve_branch(operator: Array, right: Array) -> Array:
        solved = solve_small_linear(_SMALL_SOLVE_4, operator, right)
        return jnp.where(
            jnp.all(solved.successful),
            solved.value,
            jnp.full_like(solved.value, jnp.nan),
        )

    return jax.lax.custom_linear_solve(
        linearize,
        rhs,
        solve=lambda _, right: solve_branch(matrix, right),
        transpose_solve=lambda _, right: solve_branch(matrix.T, right),
    )


def _poly_superellipsoid_world_field(
    x: Array,
    geom_center: Array,
    rot: Array,
    a_pos: Array,
    a_neg: Array,
    p_exp: Array,
    q_exp: Array,
    octant_blend_width: float,
    /,
) -> Array:
    local = contract("ji,j->i", rot, x - geom_center)
    return _poly_superellipsoid_local_field(
        local, a_pos, a_neg, p_exp, q_exp, octant_blend_width
    )


def _poly_superellipsoid_surface_and_curvature(
    contact_point: Array,
    normal: Array,
    f_a: Array,
    f_b: Array,
    g_a: Array,
    g_b: Array,
    left_geom_center: Array,
    left_rot: Array,
    left_a_pos: Array,
    left_a_neg: Array,
    left_p: Array,
    left_q: Array,
    right_geom_center: Array,
    right_rot: Array,
    right_a_pos: Array,
    right_a_neg: Array,
    right_p: Array,
    right_q: Array,
    r_l: Array,
    r_r: Array,
    /,
    *,
    octant_blend_width: float,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Trace normal/radial surface points and evaluate exact Goldman curvatures."""
    dtype = contact_point.dtype
    pot_val = 0.5 * (f_a + f_b)
    overlapping = pot_val < 0.0

    def overlap_rays(_: None) -> tuple[Array, Array, Array, Array]:
        t_a_init = jnp.maximum(-f_a / jnp.maximum(_safe_norm(g_a), 1.0e-12), 1.0e-6)
        t_b_init = jnp.maximum(-f_b / jnp.maximum(_safe_norm(g_b), 1.0e-12), 1.0e-6)
        t_a = _POLY_SQ_RAY_ROOT.solve(
            lambda t: _poly_superellipsoid_world_field(
                contact_point - t * normal,
                left_geom_center,
                left_rot,
                left_a_pos,
                left_a_neg,
                left_p,
                left_q,
                octant_blend_width,
            ),
            t_a_init,
        )
        t_b = _POLY_SQ_RAY_ROOT.solve(
            lambda t: _poly_superellipsoid_world_field(
                contact_point + t * normal,
                right_geom_center,
                right_rot,
                right_a_pos,
                right_a_neg,
                right_p,
                right_q,
                octant_blend_width,
            ),
            t_b_init,
        )
        depth = jnp.maximum(t_a + t_b, 0.0)
        return -depth, depth, contact_point - t_a * normal, contact_point + t_b * normal

    def separated_rays(_: None) -> tuple[Array, Array, Array, Array]:
        vec_a = contact_point - left_geom_center
        vec_b = contact_point - right_geom_center
        safe_va = jnp.where(_safe_norm(vec_a) > 1.0e-12, vec_a, -r_l * normal)
        safe_vb = jnp.where(_safe_norm(vec_b) > 1.0e-12, vec_b, r_r * normal)
        alpha_init = 1.0 / jnp.sqrt(jnp.maximum(1.0 + pot_val, 1.0))
        alpha_a = _POLY_SQ_RAY_ROOT.solve(
            lambda a: _poly_superellipsoid_world_field(
                left_geom_center + a * safe_va,
                left_geom_center,
                left_rot,
                left_a_pos,
                left_a_neg,
                left_p,
                left_q,
                octant_blend_width,
            ),
            alpha_init,
        )
        alpha_b = _POLY_SQ_RAY_ROOT.solve(
            lambda a: _poly_superellipsoid_world_field(
                right_geom_center + a * safe_vb,
                right_geom_center,
                right_rot,
                right_a_pos,
                right_a_neg,
                right_p,
                right_q,
                octant_blend_width,
            ),
            alpha_init,
        )
        surf_a_sep = left_geom_center + alpha_a * safe_va
        surf_b_sep = right_geom_center + alpha_b * safe_vb
        sep_gap = jnp.maximum(jnp.dot(surf_b_sep - surf_a_sep, -normal), 0.0)
        return sep_gap, jnp.asarray(0.0, dtype=dtype), surf_a_sep, surf_b_sep

    gap, overlap, surf_a, surf_b = jax.lax.cond(
        overlapping, overlap_rays, separated_rays, None
    )
    left_local_surf = contract("ji,j->i", left_rot, surf_a - left_geom_center)
    right_local_surf = contract("ji,j->i", right_rot, surf_b - right_geom_center)
    lm_k, lg_k, lp_k, l_curv_ok = poly_superellipsoid_curvature(
        left_local_surf,
        left_a_pos,
        left_a_neg,
        left_p,
        left_q,
        octant_blend_width=octant_blend_width,
    )
    rm_k, rg_k, rp_k, r_curv_ok = poly_superellipsoid_curvature(
        right_local_surf,
        right_a_pos,
        right_a_neg,
        right_p,
        right_q,
        octant_blend_width=octant_blend_width,
    )
    curv_sum = lm_k + rm_k
    effective_radius = jnp.where(
        curv_sum > 0.0, 1.0 / jnp.where(curv_sum > 0.0, curv_sum, 1.0), 0.0
    )
    return (
        gap,
        overlap,
        effective_radius,
        lm_k,
        lg_k,
        rm_k,
        rg_k,
        lp_k,
        rp_k,
        l_curv_ok,
        r_curv_ok,
    )


def _solve_podlozhnyuk_kkt_pair(
    left_pos: Array,
    left_rot: Array,
    left_a_pos: Array,
    left_a_neg: Array,
    left_com_offset: Array,
    left_p: Array,
    left_q: Array,
    right_pos: Array,
    right_rot: Array,
    right_a_pos: Array,
    right_a_neg: Array,
    right_com_offset: Array,
    right_p: Array,
    right_q: Array,
    warm_state: Array,
    has_warm: Array,
    /,
    *,
    octant_blend_width: float,
    iterations: int,
    homotopy_steps: int,
    residual_tolerance: float,
    use_obb_filter: bool,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    dtype = left_pos.dtype
    left_geom_center = left_pos - contract("ij,j->i", left_rot, left_com_offset)
    right_geom_center = right_pos - contract("ij,j->i", right_rot, right_com_offset)
    left_obb_c = left_pos + contract(
        "ij,j->i", left_rot, 0.5 * (left_a_pos - left_a_neg) - left_com_offset
    )
    right_obb_c = right_pos + contract(
        "ij,j->i", right_rot, 0.5 * (right_a_pos - right_a_neg) - right_com_offset
    )
    left_obb_h = 0.5 * (left_a_pos + left_a_neg)
    right_obb_h = 0.5 * (right_a_pos + right_a_neg)
    obb_sep, obb_gap = obb_sat_separated(
        left_obb_c, left_rot, left_obb_h, right_obb_c, right_rot, right_obb_h
    )
    obb_rejected = obb_sep if use_obb_filter else jnp.asarray(False, dtype=jnp.bool_)

    def world_field(
        x: Array,
        geom_center: Array,
        rot: Array,
        a_pos: Array,
        a_neg: Array,
        p_exp: Array,
        q_exp: Array,
    ) -> Array:
        return _poly_superellipsoid_world_field(
            x, geom_center, rot, a_pos, a_neg, p_exp, q_exp, octant_blend_width
        )

    def make_kkt_residual(s_hom: Array) -> Callable[[Array], Array]:
        lp = 2.0 + s_hom * (left_p - 2.0)
        lq = 2.0 + s_hom * (left_q - 2.0)
        rp = 2.0 + s_hom * (right_p - 2.0)
        rq = 2.0 + s_hom * (right_q - 2.0)

        def residual(state: Array) -> Array:
            x, lam = state[:3], state[3]
            f_a = world_field(
                x, left_geom_center, left_rot, left_a_pos, left_a_neg, lp, lq
            )
            f_b = world_field(
                x, right_geom_center, right_rot, right_a_pos, right_a_neg, rp, rq
            )
            g_a = jax.grad(world_field)(
                x, left_geom_center, left_rot, left_a_pos, left_a_neg, lp, lq
            )
            g_b = jax.grad(world_field)(
                x, right_geom_center, right_rot, right_a_pos, right_a_neg, rp, rq
            )
            return jnp.concatenate(
                (g_a + (lam * lam) * g_b, jnp.asarray([f_a - f_b], dtype=dtype))
            )

        return residual

    target_residual = make_kkt_residual(jnp.asarray(1.0, dtype=dtype))

    def solve_with_homotopy(residual_fn: Callable[[Array], Array], guess: Array) -> Array:
        del residual_fn
        stage_schedule = jnp.linspace(0.0, 1.0, homotopy_steps + 1, dtype=dtype)
        stage_iters = max(iterations // (homotopy_steps + 1), 8)

        def stage_body(idx: int, z_curr: Array) -> Array:
            return _podlozhnyuk_newton_stage(
                make_kkt_residual(stage_schedule[idx]),
                z_curr,
                stage_iters,
                residual_tolerance,
            )

        def run_cold(_: None) -> Array:
            sol = jax.lax.fori_loop(0, homotopy_steps + 1, stage_body, guess)
            return _podlozhnyuk_newton_stage(
                target_residual, sol, iterations, residual_tolerance
            )

        def try_warm(_: None) -> Array:
            warm_sol = _podlozhnyuk_newton_stage(
                target_residual, warm_state, iterations, residual_tolerance
            )
            warm_ok = _safe_norm(target_residual(warm_sol)) <= residual_tolerance
            return jax.lax.cond(warm_ok, lambda _: warm_sol, run_cold, None)

        return jax.lax.cond(has_warm, try_warm, run_cold, None)

    r_l, r_r = jnp.mean(left_obb_h), jnp.mean(right_obb_h)
    x0 = (r_r * left_obb_c + r_l * right_obb_c) / jnp.maximum(r_l + r_r, 1.0e-12)
    fallback_dir = left_pos - right_pos
    fallback_norm = _safe_norm(fallback_dir)
    fallback_unit = jnp.where(
        fallback_norm > 1.0e-30,
        fallback_dir / jnp.where(fallback_norm > 1.0e-30, fallback_norm, 1.0),
        jnp.asarray([1.0, 0.0, 0.0], dtype=dtype),
    )

    def skipped_branch(_: None) -> tuple[Array, ...]:
        zero = jnp.asarray(0.0, dtype=dtype)
        zero2 = jnp.zeros((2,), dtype=dtype)
        cold_state = jnp.concatenate((x0, jnp.asarray([1.0], dtype=dtype)))
        return (
            fallback_unit,
            obb_gap,
            zero,
            x0,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero2,
            zero2,
            cold_state,
            zero,
            jnp.asarray(True, dtype=jnp.bool_),
        )

    def active_branch(_: None) -> tuple[Array, ...]:
        two = jnp.asarray(2.0, dtype=dtype)
        g_a0 = jax.grad(world_field)(
            x0, left_geom_center, left_rot, left_a_pos, left_a_neg, two, two
        )
        g_b0 = jax.grad(world_field)(
            x0, right_geom_center, right_rot, right_a_pos, right_a_neg, two, two
        )
        lam0 = jnp.sqrt(
            jnp.clip(
                _safe_norm(g_a0) / jnp.maximum(_safe_norm(g_b0), 1.0e-12),
                1.0e-4,
                1.0e4,
            )
        )
        cold_guess = jnp.concatenate((x0, jnp.asarray([lam0], dtype=dtype)))
        kkt_state = custom_root(
            target_residual, cold_guess, solve_with_homotopy, _podlozhnyuk_tangent_solve
        )
        contact_point = kkt_state[:3]
        residual_norm = _safe_norm(target_residual(kkt_state))
        f_a = world_field(
            contact_point,
            left_geom_center,
            left_rot,
            left_a_pos,
            left_a_neg,
            left_p,
            left_q,
        )
        f_b = world_field(
            contact_point,
            right_geom_center,
            right_rot,
            right_a_pos,
            right_a_neg,
            right_p,
            right_q,
        )
        g_a = jax.grad(world_field)(
            contact_point,
            left_geom_center,
            left_rot,
            left_a_pos,
            left_a_neg,
            left_p,
            left_q,
        )
        g_b = jax.grad(world_field)(
            contact_point,
            right_geom_center,
            right_rot,
            right_a_pos,
            right_a_neg,
            right_p,
            right_q,
        )
        raw_normal = g_b - g_a
        raw_norm = _safe_norm(raw_normal)
        normal = jnp.where(
            raw_norm > 1.0e-14,
            raw_normal / jnp.where(raw_norm > 1.0e-14, raw_norm, 1.0),
            fallback_unit,
        )
        (
            gap,
            overlap,
            effective_radius,
            lm_k,
            lg_k,
            rm_k,
            rg_k,
            lp_k,
            rp_k,
            l_curv_ok,
            r_curv_ok,
        ) = _poly_superellipsoid_surface_and_curvature(
            contact_point,
            normal,
            f_a,
            f_b,
            g_a,
            g_b,
            left_geom_center,
            left_rot,
            left_a_pos,
            left_a_neg,
            left_p,
            left_q,
            right_geom_center,
            right_rot,
            right_a_pos,
            right_a_neg,
            right_p,
            right_q,
            r_l,
            r_r,
            octant_blend_width=octant_blend_width,
        )
        valid = (
            (residual_norm <= residual_tolerance * 100.0)
            & l_curv_ok
            & r_curv_ok
            & jnp.all(jnp.isfinite(contact_point))
            & jnp.all(jnp.isfinite(normal))
            & jnp.isfinite(gap)
        )
        return (
            normal,
            gap,
            overlap,
            contact_point,
            effective_radius,
            lm_k,
            lg_k,
            rm_k,
            rg_k,
            lp_k,
            rp_k,
            kkt_state,
            residual_norm,
            valid,
        )

    res = jax.lax.cond(obb_rejected, skipped_branch, active_branch, None)
    return (
        res[0],
        res[1],
        res[2],
        res[3],
        res[4],
        res[5],
        res[6],
        res[7],
        res[8],
        res[9],
        res[10],
        res[11],
        res[12],
        obb_rejected,
        res[13],
    )


def poly_superellipsoid_pair_contact(
    plan: PolySuperEllipsoidContactPlan,
    shapes: PreparedPolySuperEllipsoidSet,
    position: ArrayLike,
    orientation: ArrayLike,
    left_indices: ArrayLike,
    right_indices: ArrayLike,
    /,
    *,
    shape_scale: ArrayLike | None = None,
    warm_start: ArrayLike | None = None,
    active_mask: ArrayLike | None = None,
) -> PolySuperEllipsoidContactResult:
    """Resolve batched poly-superellipsoid contacts with OBB SAT, homotopy KKT, and IFT AD."""
    if not isinstance(plan, PolySuperEllipsoidContactPlan):
        raise TypeError("plan must be a PolySuperEllipsoidContactPlan.")
    if not isinstance(shapes, PreparedPolySuperEllipsoidSet):
        raise TypeError("shapes must be a PreparedPolySuperEllipsoidSet.")
    positions = jnp.asarray(position, dtype=shapes.semi_axes_pos.dtype)
    orientations = jnp.asarray(orientation, dtype=shapes.semi_axes_pos.dtype)
    left = jnp.asarray(left_indices, dtype=jnp.int32)
    right = jnp.asarray(right_indices, dtype=jnp.int32)
    if positions.shape != (shapes.particles.capacity, 3) or orientations.shape != (
        shapes.particles.capacity,
        4,
    ):
        raise ValueError("Poly-superellipsoid pose arrays do not match body capacity.")
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError(
            "Poly-superellipsoid pair indices must be matching rank-1 arrays."
        )

    rotations = quaternion_rotation_matrix(orientations)
    if shape_scale is None:
        a_pos = shapes.semi_axes_pos
        a_neg = shapes.semi_axes_neg
        com_offsets = shapes.geometric_center_offsets
    else:
        scale = jnp.asarray(shape_scale, dtype=positions.dtype)
        a_pos = shapes.semi_axes_pos * scale[:, None]
        a_neg = shapes.semi_axes_neg * scale[:, None]
        com_offsets = shapes.geometric_center_offsets * scale[:, None]

    pair_count = left.shape[0]
    if warm_start is None:
        warm = jnp.zeros((pair_count, 4), dtype=positions.dtype)
        has_warm = jnp.zeros((pair_count,), dtype=jnp.bool_)
    else:
        warm = jnp.asarray(warm_start, dtype=positions.dtype)
        if warm.shape != (pair_count, 4):
            raise ValueError("warm_start must have shape (pairs, 4).")
        has_warm = jnp.all(jnp.isfinite(warm), axis=-1) & (warm[:, 3] > 1.0e-6)

    def resolve_one(
        lp: Array,
        lr: Array,
        lap: Array,
        lan: Array,
        lcom: Array,
        lf: Array,
        ls: Array,
        rp: Array,
        rr: Array,
        rap: Array,
        ran: Array,
        rcom: Array,
        rf: Array,
        rs: Array,
        ws: Array,
        hw: Array,
    ) -> tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        return _solve_podlozhnyuk_kkt_pair(
            lp,
            lr,
            lap,
            lan,
            lcom,
            lf,
            ls,
            rp,
            rr,
            rap,
            ran,
            rcom,
            rf,
            rs,
            ws,
            hw,
            octant_blend_width=shapes.plan.octant_blend_width,
            iterations=plan.iterations,
            homotopy_steps=plan.homotopy_steps,
            residual_tolerance=plan.residual_tolerance,
            use_obb_filter=plan.use_obb_filter,
        )

    (
        normal,
        gap,
        overlap,
        contact_point,
        effective_radius,
        lm_k,
        lg_k,
        rm_k,
        rg_k,
        lp_k,
        rp_k,
        kkt_state,
        residual,
        obb_rejected,
        pair_valid,
    ) = jax.vmap(resolve_one)(
        positions[left],
        rotations[left],
        a_pos[left],
        a_neg[left],
        com_offsets[left],
        shapes.first_blockiness[left],
        shapes.second_blockiness[left],
        positions[right],
        rotations[right],
        a_pos[right],
        a_neg[right],
        com_offsets[right],
        shapes.first_blockiness[right],
        shapes.second_blockiness[right],
        warm,
        has_warm,
    )
    active = (
        shapes.particles.active_mask
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    valid = pair_valid & active[left] & active[right] & (left != right)
    return PolySuperEllipsoidContactResult(
        normal,
        gap,
        overlap,
        contact_point,
        contact_point - positions[left],
        contact_point - positions[right],
        effective_radius,
        lm_k,
        lg_k,
        rm_k,
        rg_k,
        lp_k,
        rp_k,
        kkt_state,
        residual,
        obb_rejected,
        valid,
        plan.plan_id,
    )


__all__ = [
    "PolySuperEllipsoidContactPlan",
    "PolySuperEllipsoidContactResult",
    "PolySuperEllipsoidSetPlan",
    "PreparedPolySuperEllipsoidSet",
    "PreparedSuperquadricSet",
    "SuperquadricContactPlan",
    "SuperquadricContactResult",
    "SuperquadricSetPlan",
    "obb_sat_separated",
    "poly_superellipsoid_curvature",
    "poly_superellipsoid_pair_contact",
    "superquadric_pair_contact",
]
