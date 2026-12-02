#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse
from ._core import ParticleDiscretization
from ._pair_state import (
    CLUMP_COMPONENT_INTERACTION,
    INTERACTION_KEY_WIDTH,
    ParticlePairKeys,
    ParticlePairKeySpace,
)
from ._pairwise import ParticlePairGeometry, ParticlePairRelation
from ._rigid_body import (
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from ._rigid_shape import (
    AbstractPreparedRigidContactShape,
    AbstractRigidContactShapePlan,
    bounded_contact_geometry,
    CompliantContactShapeKind,
    RigidContactGeometryBatch,
)
from ._signed_field import (
    exact_signed_field_result,
    posed_signed_field_coordinates,
    PosedSignedFieldQueryResult,
)


class SphereClumpTemplatePlan(StrictModule, NonTrainableState):
    component_offset: Array
    component_radius: Array
    component_mass: Array
    component_material: Array
    inertia_body: Array
    total_mass: float = eqx.field(static=True)
    bounding_radius: float = eqx.field(static=True)
    component_count: int = eqx.field(static=True)
    template_id: str = eqx.field(static=True)

    def __init__(
        self,
        component_offset: ArrayLike,
        component_radius: ArrayLike,
        component_mass: ArrayLike,
        component_material: ArrayLike,
        /,
        *,
        center_tolerance: float = 1.0e-12,
        template_id: str | None = None,
    ) -> None:
        offset = np.asarray(component_offset)
        radius = np.asarray(component_radius)
        mass = np.asarray(component_mass)
        material = np.asarray(component_material)
        if offset.ndim != 2 or offset.shape[1] not in (2, 3) or offset.shape[0] == 0:
            raise ValueError("component_offset must have shape (components,2|3).")
        count, dimension = offset.shape
        if (
            radius.shape != (count,)
            or mass.shape != (count,)
            or material.shape != (count,)
        ):
            raise ValueError("Clump component arrays must share component count.")
        if not np.issubdtype(material.dtype, np.integer):
            raise TypeError("component_material must contain integers.")
        if (
            np.any(~np.isfinite(offset))
            or np.any(~np.isfinite(radius))
            or np.any(~np.isfinite(mass))
            or np.any(radius <= 0.0)
            or np.any(mass <= 0.0)
            or np.any(material < 0)
        ):
            raise ValueError("Clump component geometry/material properties are invalid.")
        total = float(np.sum(mass))
        center = np.sum(mass[:, None] * offset, axis=0) / total
        if np.linalg.norm(center) > float(center_tolerance):
            raise ValueError("Clump component offsets must be centered at mass COM.")
        if dimension == 2:
            inertia = np.sum(0.5 * mass * radius**2 + mass * np.sum(offset**2, axis=-1))
        else:
            identity = np.eye(3)
            inertia = np.zeros((3, 3))
            for component_offset_, component_radius_, component_mass_ in zip(
                offset, radius, mass, strict=True
            ):
                local = 0.4 * component_mass_ * component_radius_**2 * identity
                norm_squared = float(component_offset_ @ component_offset_)
                parallel = component_mass_ * (
                    norm_squared * identity
                    - np.outer(component_offset_, component_offset_)
                )
                inertia = inertia + local + parallel
            if np.any(np.linalg.eigvalsh(inertia) <= 0.0):
                raise ValueError("Clump inertia must be positive definite.")
        bound = float(np.max(np.linalg.norm(offset, axis=-1) + radius))
        generated = canonical_fingerprint(
            {
                "kind": "sphere-clump-template",
                "values": array_tree_fingerprint(
                    {
                        "offset": offset,
                        "radius": radius,
                        "mass": mass,
                        "material": material,
                    }
                ),
            }
        )
        self.component_offset = jnp.asarray(offset)
        self.component_radius = jnp.asarray(radius)
        self.component_mass = jnp.asarray(mass)
        self.component_material = jnp.asarray(material, dtype=jnp.int32)
        self.inertia_body = jnp.asarray(inertia)
        self.total_mass = total
        self.bounding_radius = bound
        self.component_count = count
        self.template_id = generated if template_id is None else str(template_id)
        if not self.template_id:
            raise ValueError("template_id must be nonempty.")


@final
class RigidSphereClumpSetPlan(AbstractRigidContactShapePlan):
    templates: tuple[SphereClumpTemplatePlan, ...]
    owner_template_ids: Array
    owner_material_ids: Array
    fixed_mask: Array
    plan_id: str = eqx.field(static=True)
    shape_kind: CompliantContactShapeKind = eqx.field(static=True)

    def __init__(
        self,
        templates: Sequence[SphereClumpTemplatePlan],
        owner_template_ids: ArrayLike,
        owner_material_ids: ArrayLike,
        /,
        *,
        fixed_mask: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        templates_ = tuple(templates)
        if not templates_ or any(
            not isinstance(value, SphereClumpTemplatePlan) for value in templates_
        ):
            raise TypeError("templates must contain SphereClumpTemplatePlan values.")
        dimensions = {value.component_offset.shape[1] for value in templates_}
        if len(dimensions) != 1:
            raise ValueError("All clump templates must share ambient dimension.")
        template_ids = np.asarray(owner_template_ids)
        material_ids = np.asarray(owner_material_ids)
        if template_ids.ndim != 1 or material_ids.shape != template_ids.shape:
            raise ValueError("Owner template/material IDs must be matching vectors.")
        if not np.issubdtype(template_ids.dtype, np.integer) or not np.issubdtype(
            material_ids.dtype, np.integer
        ):
            raise TypeError("Owner template/material IDs must be integers.")
        if (
            np.any(template_ids < 0)
            or np.any(template_ids >= len(templates_))
            or np.any(material_ids < 0)
        ):
            raise ValueError("Owner template/material IDs are out of range.")
        fixed = (
            np.zeros(template_ids.shape, dtype=np.bool_)
            if fixed_mask is None
            else np.asarray(fixed_mask, dtype=np.bool_)
        )
        if fixed.shape != template_ids.shape:
            raise ValueError("fixed_mask must have owner-capacity shape.")
        generated = canonical_fingerprint(
            {
                "kind": "rigid-sphere-clump-set-plan",
                "templates": [value.template_id for value in templates_],
                "owners": array_tree_fingerprint(
                    {
                        "template_ids": template_ids,
                        "material_ids": material_ids,
                        "fixed": fixed,
                    }
                ),
            }
        )
        self.templates = templates_
        self.owner_template_ids = jnp.asarray(template_ids, dtype=jnp.int32)
        self.owner_material_ids = jnp.asarray(material_ids, dtype=jnp.int32)
        self.fixed_mask = jnp.asarray(fixed)
        self.shape_kind = parse("clump", CompliantContactShapeKind, "shape_kind")
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def rigid_body_plan(self, particles: ParticleDiscretization, /) -> RigidBodySetPlan:
        if self.owner_template_ids.shape != (particles.capacity,):
            raise ValueError("Clump owners must match particle capacity.")
        selected = np.asarray(self.owner_template_ids)
        masses = np.asarray(particles.safe_masses)
        expected = np.asarray([self.templates[index].total_mass for index in selected])
        active = np.asarray(particles.active_mask)
        if not np.allclose(masses[active], expected[active], rtol=1.0e-12, atol=1.0e-12):
            raise ValueError("Owner masses must equal selected clump template masses.")
        inertia = np.stack(
            [np.asarray(self.templates[index].inertia_body) for index in selected]
        )
        return RigidBodySetPlan(
            self.owner_material_ids,
            inertia,
            fixed_mask=self.fixed_mask,
            name="rigid-sphere-clump-bodies",
        )

    def prepare(
        self, particles: ParticleDiscretization, /
    ) -> PreparedRigidSphereClumpSet:
        return PreparedRigidSphereClumpSet(self, particles)


@final
class PreparedRigidSphereClumpSet(AbstractPreparedRigidContactShape):
    plan: RigidSphereClumpSetPlan
    bodies: PreparedRigidBodySet
    component_offset: Array
    component_radius: Array
    component_material: Array
    component_valid: Array
    bounding_radius: Array
    max_components: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    def __init__(
        self, plan: RigidSphereClumpSetPlan, particles: ParticleDiscretization, /
    ) -> None:
        if plan.owner_template_ids.shape != (particles.capacity,):
            raise ValueError("Clump owners must match particle capacity.")
        dimension = particles.ambient_dimension
        if any(value.component_offset.shape[1] != dimension for value in plan.templates):
            raise ValueError("Clump template dimension does not match particles.")
        bodies = plan.rigid_body_plan(particles).prepare(particles)
        maximum = max(value.component_count for value in plan.templates)
        template_count = len(plan.templates)
        offset = np.zeros((template_count, maximum, dimension))
        radius = np.ones((template_count, maximum))
        material = np.zeros((template_count, maximum), dtype=np.int32)
        valid = np.zeros((template_count, maximum), dtype=np.bool_)
        bounds = np.zeros((template_count,))
        for index, template in enumerate(plan.templates):
            count = template.component_count
            offset[index, :count] = np.asarray(template.component_offset)
            radius[index, :count] = np.asarray(template.component_radius)
            material[index, :count] = np.asarray(template.component_material)
            valid[index, :count] = True
            bounds[index] = template.bounding_radius
        selected = np.asarray(plan.owner_template_ids)
        self.plan = plan
        self.bodies = bodies
        self.component_offset = jnp.asarray(
            offset[selected], dtype=particles.safe_masses.dtype
        )
        self.component_radius = jnp.asarray(
            radius[selected], dtype=particles.safe_masses.dtype
        )
        self.component_material = jnp.asarray(material[selected], dtype=jnp.int32)
        self.component_valid = (
            jnp.asarray(valid[selected]) & particles.active_mask[:, None]
        )
        self.bounding_radius = jnp.where(
            particles.active_mask,
            jnp.asarray(bounds[selected], dtype=particles.safe_masses.dtype),
            0.0,
        )
        self.max_components = maximum
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-rigid-sphere-clump-set",
                "plan": plan.plan_id,
                "bodies": bodies.prepared_id,
                "max_components": maximum,
                "contact_measure": "point_force",
            }
        )

    @property
    def particles(self) -> ParticleDiscretization:
        return self.bodies.particles

    @property
    def material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.bodies.material_ids

    @property
    def contact_material_ids(self) -> Array:  # ty: ignore[incompatible-property-override]
        return jnp.where(self.component_valid, self.component_material, 0).reshape((-1,))

    @property
    def bounding_radii(self) -> Array:  # ty: ignore[incompatible-property-override]
        return self.bounding_radius

    @property
    def shape_kind(self) -> CompliantContactShapeKind:
        return self.plan.shape_kind

    @property
    def shape_id(self) -> str:  # ty: ignore[incompatible-property-override]
        return self.prepared_id

    @property
    def routes_per_pair(self) -> int:  # ty: ignore[incompatible-property-override]
        return self.max_components * self.max_components

    @property
    def volumes(self) -> Array:  # ty: ignore[incompatible-property-override]
        volume = (
            jnp.pi * self.component_radius**2
            if self.bodies.ambient_dimension == 2
            else (4.0 / 3.0) * jnp.pi * self.component_radius**3
        )
        return jnp.sum(jnp.where(self.component_valid, volume, 0.0), axis=-1)

    def evaluate_signed_field_query(
        self,
        kinematics: RigidBodyKinematics,
        body_indices: Array,
        world_points: Array,
        /,
        *,
        shape_scale: Array | None = None,
    ) -> PosedSignedFieldQueryResult:
        """Evaluate the exact unit-Lipschitz minimum of component sphere fields.

        Overlapping pebbles do not make this the Euclidean SDF of their union.
        Its sign, zero set, and spatial enclosure remain certified.
        """
        local, indices, scale, supported = posed_signed_field_coordinates(
            kinematics,
            body_indices,
            world_points,
            self.bodies.particles.active_mask,
            shape_scale=shape_scale,
        )

        def query(route: tuple[Array, Array]) -> Array:
            point, body = route
            component_value = (
                jnp.linalg.norm(point[None, :] - self.component_offset[body], axis=-1)
                - self.component_radius[body]
            )
            return jnp.min(
                jnp.where(self.component_valid[body], component_value, jnp.inf)
            )

        # Keep only one prepared maximum-component working set per query lane.
        value = scale * jax.lax.map(query, (local, indices))
        return exact_signed_field_result(value, supported, self.shape_id)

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
        from ._rigid_contact import clump_component_contact_geometry

        del center_geometry
        owner_keys = pair_key_space.keys(pairs)
        components = expand_clump_owner_pairs(
            self, kinematics, pairs, owner_keys.keys, shape_scale=shape_scale
        )
        geometry = clump_component_contact_geometry(
            components,
            kinematics.angular_velocity[components.left_owner],
            kinematics.angular_velocity[components.right_owner],
            distance_tolerance=distance_tolerance,
        )
        keys = ParticlePairKeys(
            components.component_pair_keys,
            components.valid,
            owner_keys.successful,
            owner_keys.key_space_id,
        )
        return bounded_contact_geometry(
            geometry,
            keys,
            maximum_contact_routes,
            self.shape_id,
            left_material_ids=components.left_material,
            right_material_ids=components.right_material,
        )

    def component_kinematics(
        self, kinematics: RigidBodyKinematics, /, *, shape_scale: Array | None = None
    ) -> ClumpComponentKinematics:
        scale = (
            jnp.ones((self.bodies.capacity,), dtype=self.component_offset.dtype)
            if shape_scale is None
            else shape_scale
        )
        if self.bodies.ambient_dimension == 2:
            angle = kinematics.orientation[:, 0]
            cosine = jnp.cos(angle)[:, None]
            sine = jnp.sin(angle)[:, None]
            offset = self.component_offset * scale[:, None, None]
            world_offset = jnp.stack(
                (
                    cosine * offset[..., 0] - sine * offset[..., 1],
                    sine * offset[..., 0] + cosine * offset[..., 1],
                ),
                axis=-1,
            )
            omega = kinematics.angular_velocity[:, :1]
            spin = jnp.stack(
                (-omega * world_offset[..., 1], omega * world_offset[..., 0]),
                axis=-1,
            )
        else:
            rotation = quaternion_rotation_matrix(kinematics.orientation)
            world_offset = contract(
                "...ij,...kj->...ki",
                rotation,
                self.component_offset * scale[:, None, None],
            )
            spin = jnp.cross(kinematics.angular_velocity[:, None, :], world_offset)
        position = kinematics.position[:, None, :] + world_offset
        velocity = kinematics.velocity[:, None, :] + spin
        return ClumpComponentKinematics(
            position,
            velocity,
            world_offset,
            self.component_radius * scale[:, None],
            self.component_material,
            self.component_valid,
        )


class ClumpComponentKinematics(StrictModule):
    position: Array
    velocity: Array
    owner_offset: Array
    radius: Array
    material: Array
    valid: Array


class ClumpComponentPairBatch(StrictModule):
    left_owner: Array
    right_owner: Array
    left_component: Array
    right_component: Array
    left_position: Array
    right_position: Array
    left_velocity: Array
    right_velocity: Array
    left_owner_offset: Array
    right_owner_offset: Array
    left_radius: Array
    right_radius: Array
    left_material: Array
    right_material: Array
    component_pair_keys: Array
    valid: Array


def expand_clump_owner_pairs(
    clumps: PreparedRigidSphereClumpSet,
    kinematics: RigidBodyKinematics,
    owner_pairs: ParticlePairRelation,
    owner_pair_keys: Array,
    /,
    *,
    shape_scale: Array | None = None,
) -> ClumpComponentPairBatch:
    if owner_pair_keys.shape != (owner_pairs.capacity, INTERACTION_KEY_WIDTH):
        raise ValueError("owner_pair_keys must use structured interaction identities.")
    components = clumps.component_kinematics(kinematics, shape_scale=shape_scale)
    capacity = owner_pairs.capacity
    maximum = clumps.max_components
    left_owner = jnp.repeat(owner_pairs.left_indices, maximum * maximum)
    right_owner = jnp.repeat(owner_pairs.right_indices, maximum * maximum)
    left_component = jnp.tile(
        jnp.repeat(jnp.arange(maximum, dtype=jnp.int32), maximum), capacity
    )
    right_component = jnp.tile(
        jnp.tile(jnp.arange(maximum, dtype=jnp.int32), maximum), capacity
    )
    owner_valid = jnp.repeat(owner_pairs.valid, maximum * maximum)
    valid = (
        owner_valid
        & (left_owner != right_owner)
        & components.valid[left_owner, left_component]
        & components.valid[right_owner, right_component]
    )
    owner_identity = jnp.repeat(
        owner_pair_keys.astype(jnp.int64), maximum * maximum, axis=0
    )
    pair_keys = jnp.stack(
        (
            jnp.full_like(left_component, CLUMP_COMPONENT_INTERACTION, dtype=jnp.int64),
            owner_identity[:, 1],
            owner_identity[:, 2],
            jnp.where(
                jnp.repeat(
                    owner_pairs.left_particle_ids < owner_pairs.right_particle_ids,
                    maximum * maximum,
                ),
                left_component,
                right_component,
            ).astype(jnp.int64),
            jnp.where(
                jnp.repeat(
                    owner_pairs.left_particle_ids < owner_pairs.right_particle_ids,
                    maximum * maximum,
                ),
                right_component,
                left_component,
            ).astype(jnp.int64),
        ),
        axis=-1,
    )
    return ClumpComponentPairBatch(
        left_owner,
        right_owner,
        left_component,
        right_component,
        components.position[left_owner, left_component],
        components.position[right_owner, right_component],
        components.velocity[left_owner, left_component],
        components.velocity[right_owner, right_component],
        components.owner_offset[left_owner, left_component],
        components.owner_offset[right_owner, right_component],
        components.radius[left_owner, left_component],
        components.radius[right_owner, right_component],
        components.material[left_owner, left_component],
        components.material[right_owner, right_component],
        jnp.where(valid[:, None], pair_keys, -jnp.ones_like(pair_keys)),
        valid,
    )


def reduce_clump_component_loads(
    clumps: PreparedRigidSphereClumpSet,
    component_pairs: ClumpComponentPairBatch,
    pair_force_on_left: Array,
    contact_point: Array,
    /,
) -> tuple[Array, Array]:
    force = jnp.where(component_pairs.valid[:, None], pair_force_on_left, 0.0)
    owner_force = jnp.zeros(
        (clumps.bodies.capacity, clumps.bodies.ambient_dimension), dtype=force.dtype
    )
    owner_force = owner_force.at[component_pairs.left_owner].add(force)
    owner_force = owner_force.at[component_pairs.right_owner].add(-force)
    left_arm = (
        contact_point - component_pairs.left_position + component_pairs.left_owner_offset
    )
    right_arm = (
        contact_point
        - component_pairs.right_position
        + component_pairs.right_owner_offset
    )
    if clumps.bodies.ambient_dimension == 2:
        left_torque = (left_arm[:, 0] * force[:, 1] - left_arm[:, 1] * force[:, 0])[
            :, None
        ]
        right_torque = (
            right_arm[:, 0] * (-force[:, 1]) - right_arm[:, 1] * (-force[:, 0])
        )[:, None]
    else:
        left_torque = jnp.cross(left_arm, force)
        right_torque = jnp.cross(right_arm, -force)
    owner_torque = jnp.zeros(
        (clumps.bodies.capacity, clumps.bodies.angular_dimension), dtype=force.dtype
    )
    owner_torque = owner_torque.at[component_pairs.left_owner].add(left_torque)
    owner_torque = owner_torque.at[component_pairs.right_owner].add(right_torque)
    return owner_force, owner_torque


@final
class OverlapCorrectedClumpProperties(StrictModule, NonTrainableState):
    """Overlap-corrected multisphere clump volume, COM, inertia, and per-pebble weights."""

    union_volume: Array
    total_mass: Array
    center_of_mass: Array
    inertia_com: Array
    volume_weights: Array
    sample_count: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    properties_id: str = eqx.field(static=True)


def _sobol_direction_numbers(dimension: int, bits: int = 32, /) -> np.ndarray:
    """Build classical Sobol direction numbers for up to 3 dimensions."""
    direction = np.zeros((dimension, bits), dtype=np.uint64)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    direction[0] = np.uint64(1) << shifts
    if dimension >= 2:
        m1 = np.ones((bits,), dtype=np.uint64)
        for k in range(1, bits):
            m1[k] = (m1[k - 1] << np.uint64(1)) ^ m1[k - 1]
        direction[1] = m1 << shifts
    if dimension >= 3:
        m2 = np.ones((bits,), dtype=np.uint64)
        m2[1] = np.uint64(3)
        for k in range(2, bits):
            m2[k] = (m2[k - 1] << np.uint64(1)) ^ (m2[k - 2] << np.uint64(2)) ^ m2[k - 2]
        direction[2] = m2 << shifts
    return direction


def _sobol_unit_points(count: int, dimension: int, /) -> np.ndarray:
    """Deterministic low-discrepancy Gray-code Sobol points in (0, 1)^dimension (D <= 3)."""
    bits = 32
    direction = _sobol_direction_numbers(dimension, bits)
    indices = np.arange(1, count + 1, dtype=np.uint64)
    gray = indices ^ (indices >> np.uint64(1))
    result = np.zeros((count, dimension), dtype=np.uint64)
    for bit in range(bits):
        mask = ((gray >> np.uint64(bit)) & np.uint64(1)) != 0
        if np.any(mask):
            result[mask] ^= direction[:, bit][None, :]
    return result.astype(np.float64) / float(1 << bits)


def _allocate_pebble_samples(
    pebble_volumes: np.ndarray, sample_count: int, /
) -> np.ndarray:
    """Allocate integer QMC sample budgets proportionally to pebble volumes."""
    pebble_count = pebble_volumes.shape[0]
    total_raw = float(np.sum(pebble_volumes))
    # Reserve 1 sample per pebble, then apportion remaining budget via largest remainder
    # so every pebble gets >= 1 sample and sum(alloc) == sample_count identically.
    surplus = sample_count - pebble_count
    ideal = surplus * (pebble_volumes / total_raw)
    base = np.floor(ideal).astype(np.int64)
    alloc = np.ones((pebble_count,), dtype=np.int64) + base
    remainder = int(sample_count - int(np.sum(alloc)))
    if remainder > 0:
        order = np.argsort(-(ideal - base), kind="mergesort")
        alloc[order[:remainder]] += 1
    return alloc


def _map_sobol_to_unit_ball(unit_points: np.ndarray, dimension: int, /) -> np.ndarray:
    """Measure-preserving map from (0, 1)^D to the D-dimensional unit ball."""
    if dimension == 2:
        radius = np.sqrt(unit_points[:, 0])
        angle = 2.0 * np.pi * unit_points[:, 1]
        return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)
    radius = np.cbrt(unit_points[:, 0])
    cos_theta = 1.0 - 2.0 * unit_points[:, 1]
    sin_theta = np.sqrt(np.maximum(1.0 - cos_theta * cos_theta, 0.0))
    phi = 2.0 * np.pi * unit_points[:, 2]
    return np.stack(
        (
            radius * sin_theta * np.cos(phi),
            radius * sin_theta * np.sin(phi),
            radius * cos_theta,
        ),
        axis=-1,
    )


def compute_overlap_corrected_clump_properties(
    centers: ArrayLike,
    radii: ArrayLike,
    density: float,
    /,
    *,
    sample_count: int = 8192,
) -> OverlapCorrectedClumpProperties:
    """Host-side Sobol QMC overlap-corrected multisphere volume, COM, inertia, and weights.

    Evaluates ``int_U g(x) dx = sum_k int_{B_k} (g(x) / m(x)) dx`` using
    deterministic Sobol quasi-Monte-Carlo samples inside each pebble ``B_k``,
    where ``m(x)`` is the exact overlap multiplicity at ``x``. Eliminates
    overlap double-counting while guaranteeing ``sum(volume_weights) == union_volume``.
    """
    centers_arr = np.asarray(centers, dtype=np.float64)
    radii_arr = np.asarray(radii, dtype=np.float64)
    rho = float(density)
    if (
        centers_arr.ndim != 2
        or centers_arr.shape[0] == 0
        or centers_arr.shape[1] not in (2, 3)
    ):
        raise ValueError("centers must have nonempty shape (pebbles, 2|3).")
    pebble_count, dimension = centers_arr.shape
    if radii_arr.shape != (pebble_count,):
        raise ValueError("radii must have shape (pebbles,).")
    if (
        np.any(~np.isfinite(centers_arr))
        or np.any(~np.isfinite(radii_arr))
        or np.any(radii_arr <= 0.0)
        or not np.isfinite(rho)
        or rho <= 0.0
    ):
        raise ValueError("centers, radii>0, and density>0 must be finite and valid.")
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count < pebble_count
    ):
        raise ValueError("sample_count must be an integer >= number of pebbles.")

    pebble_volumes = (
        np.pi * radii_arr**2 if dimension == 2 else (4.0 / 3.0) * np.pi * radii_arr**3
    )
    raw_alloc = _allocate_pebble_samples(pebble_volumes, sample_count)

    radii_sq = radii_arr * radii_arr
    volume_weights = np.zeros((pebble_count,), dtype=np.float64)
    sample_points_list: list[np.ndarray] = []
    sample_weights_list: list[np.ndarray] = []

    for pebble_idx in range(pebble_count):
        n_k = int(raw_alloc[pebble_idx])
        u_pts = _sobol_unit_points(n_k, dimension)
        ball_pts = _map_sobol_to_unit_ball(u_pts, dimension)
        world_pts = centers_arr[pebble_idx][None, :] + radii_arr[pebble_idx] * ball_pts
        diff = world_pts[:, None, :] - centers_arr[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        inside = dist_sq <= (radii_sq[None, :] * (1.0 + 1.0e-12))
        multiplicity = np.maximum(np.sum(inside, axis=-1), 1).astype(np.float64)
        weights_k = (pebble_volumes[pebble_idx] / float(n_k)) / multiplicity
        volume_weights[pebble_idx] = float(np.sum(weights_k))
        sample_points_list.append(world_pts)
        sample_weights_list.append(weights_k)

    all_points = np.concatenate(sample_points_list, axis=0)
    all_weights = np.concatenate(sample_weights_list, axis=0)
    union_volume = float(np.sum(volume_weights))
    total_mass = rho * union_volume
    center_of_mass = np.sum(all_weights[:, None] * all_points, axis=0) / union_volume
    offsets = all_points - center_of_mass[None, :]

    if dimension == 2:
        inertia_com = np.asarray(
            rho * float(np.sum(all_weights * np.sum(offsets * offsets, axis=-1))),
            dtype=np.float64,
        )
    else:
        r_sq = np.sum(offsets * offsets, axis=-1)
        cov = (offsets.T * all_weights[None, :]) @ offsets
        inertia_mat = rho * (float(np.sum(all_weights * r_sq)) * np.eye(3) - cov)
        inertia_com = 0.5 * (inertia_mat + inertia_mat.T)

    properties_id = canonical_fingerprint(
        {
            "kind": "overlap-corrected-clump-properties",
            "density": rho,
            "sample_count": sample_count,
            "dimension": dimension,
            "values": array_tree_fingerprint(
                {
                    "centers": centers_arr,
                    "radii": radii_arr,
                    "union_volume": union_volume,
                    "center_of_mass": center_of_mass,
                    "inertia_com": inertia_com,
                    "volume_weights": volume_weights,
                }
            ),
        }
    )
    return OverlapCorrectedClumpProperties(
        jnp.asarray(union_volume, dtype=jnp.float64),
        jnp.asarray(total_mass, dtype=jnp.float64),
        jnp.asarray(center_of_mass, dtype=jnp.float64),
        jnp.asarray(inertia_com, dtype=jnp.float64),
        jnp.asarray(volume_weights, dtype=jnp.float64),
        sample_count,
        dimension,
        properties_id,
    )


__all__ = [
    "ClumpComponentKinematics",
    "ClumpComponentPairBatch",
    "OverlapCorrectedClumpProperties",
    "PreparedRigidSphereClumpSet",
    "RigidSphereClumpSetPlan",
    "SphereClumpTemplatePlan",
    "compute_overlap_corrected_clump_properties",
    "expand_clump_owner_pairs",
    "reduce_clump_component_loads",
]
