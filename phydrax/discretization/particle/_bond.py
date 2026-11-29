#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.ein import contract

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._rigid_body import (
    _normalize_quaternion,
    _principal_angle,
    _quaternion_conjugate,
    _quaternion_increment,
    _quaternion_multiply,
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    RigidBodyKinematics,
)
from ._rigid_sphere import sphere_lever_torque, sphere_spin_velocity


@final
class FixedBondGraphPlan(StrictModule, NonTrainableState):
    left_particle_ids: Array
    right_particle_ids: Array
    bond_ids: Array
    anchor_left: Array
    anchor_right: Array
    rest_vector: Array
    rest_relative_orientation: Array
    cross_section: Array
    normal_stiffness: Array
    shear_stiffness: Array
    bending_stiffness: Array
    twisting_stiffness: Array
    damping: Array
    angular_damping: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        left_particle_ids: ArrayLike,
        right_particle_ids: ArrayLike,
        bond_ids: ArrayLike,
        anchor_left: ArrayLike,
        anchor_right: ArrayLike,
        rest_vector: ArrayLike,
        /,
        *,
        cross_section: ArrayLike,
        normal_stiffness: ArrayLike,
        shear_stiffness: ArrayLike,
        bending_stiffness: ArrayLike,
        twisting_stiffness: ArrayLike,
        damping: ArrayLike = 0.0,
        angular_damping: ArrayLike = 0.0,
        rest_relative_orientation: ArrayLike | None = None,
        plan_id: str | None = None,
    ) -> None:
        left = np.asarray(left_particle_ids)
        right = np.asarray(right_particle_ids)
        identifiers = np.asarray(bond_ids)
        if left.ndim != 1 or right.shape != left.shape or identifiers.shape != left.shape:
            raise ValueError("Bond endpoint and bond-ID arrays must be matching vectors.")
        if not all(
            np.issubdtype(value.dtype, np.integer) for value in (left, right, identifiers)
        ):
            raise TypeError("Bond endpoint and bond IDs must be integers.")
        count = left.size
        anchor_left_ = np.asarray(anchor_left)
        anchor_right_ = np.asarray(anchor_right)
        rest = np.asarray(rest_vector)
        if (
            anchor_left_.shape != anchor_right_.shape
            or anchor_left_.shape != rest.shape
            or anchor_left_.shape[0] != count
            or anchor_left_.ndim != 2
            or anchor_left_.shape[1] not in (2, 3)
        ):
            raise ValueError("Bond anchors/rest vectors must have shape (bonds,2|3).")
        dimension = anchor_left_.shape[1]
        if np.any(left == right) or np.unique(identifiers).size != count:
            raise ValueError("Bond IDs must be unique and endpoints distinct.")
        endpoint_pairs = np.sort(np.stack((left, right), axis=-1), axis=-1)
        if np.unique(endpoint_pairs, axis=0).shape[0] != count:
            raise ValueError("Duplicate unordered bond endpoints are not allowed.")
        geom_dtype = (
            rest.dtype if np.issubdtype(rest.dtype, np.floating) else np.dtype(np.float64)
        )
        if rest_relative_orientation is None:
            if dimension == 2:
                rest_rel = np.zeros((count, 1), dtype=geom_dtype)
            else:
                rest_rel = np.zeros((count, 4), dtype=geom_dtype)
                rest_rel[:, 0] = 1.0
        else:
            rest_rel = np.asarray(rest_relative_orientation, dtype=geom_dtype)
            expected_orientation = (count, 1) if dimension == 2 else (count, 4)
            if rest_rel.shape != expected_orientation or np.any(~np.isfinite(rest_rel)):
                raise ValueError(
                    "rest_relative_orientation must be finite with shape (bonds,1|4)."
                )
            if dimension == 3 and count > 0:
                norms = np.linalg.norm(rest_rel, axis=-1)
                if np.any(np.abs(norms - 1.0) > 1.0e-5):
                    raise ValueError(
                        "3-D rest_relative_orientation quaternions must have unit norm."
                    )
                rest_rel = rest_rel / norms[:, None]
                rest_rel = np.where(rest_rel[:, :1] < 0.0, -rest_rel, rest_rel)
        parameters = tuple(
            np.broadcast_to(np.asarray(value), (count,)).copy()
            for value in (
                cross_section,
                normal_stiffness,
                shear_stiffness,
                bending_stiffness,
                twisting_stiffness,
                damping,
                angular_damping,
            )
        )
        if (
            np.any(~np.isfinite(anchor_left_))
            or np.any(~np.isfinite(anchor_right_))
            or np.any(~np.isfinite(rest))
            or np.any(np.linalg.norm(rest, axis=-1) <= 0.0)
            or any(np.any(~np.isfinite(value)) for value in parameters)
            or any(np.any(value <= 0.0) for value in parameters[:5])
            or any(np.any(value < 0.0) for value in parameters[5:])
        ):
            raise ValueError(
                "Bond geometry and parameters must be finite and admissible."
            )
        generated = canonical_fingerprint(
            {
                "kind": "fixed-bond-graph-plan",
                "values": array_tree_fingerprint(
                    {
                        "left": left,
                        "right": right,
                        "bond_ids": identifiers,
                        "anchor_left": anchor_left_,
                        "anchor_right": anchor_right_,
                        "rest": rest,
                        "rest_relative_orientation": rest_rel,
                        "parameters": parameters,
                    }
                ),
            }
        )
        self.left_particle_ids = jnp.asarray(left, dtype=jnp.int64)
        self.right_particle_ids = jnp.asarray(right, dtype=jnp.int64)
        self.bond_ids = jnp.asarray(identifiers, dtype=jnp.int64)
        self.anchor_left = jnp.asarray(anchor_left_)
        self.anchor_right = jnp.asarray(anchor_right_)
        self.rest_vector = jnp.asarray(rest)
        self.rest_relative_orientation = jnp.asarray(rest_rel)
        (
            self.cross_section,
            self.normal_stiffness,
            self.shear_stiffness,
            self.bending_stiffness,
            self.twisting_stiffness,
            self.damping,
            self.angular_damping,
        ) = tuple(jnp.asarray(value) for value in parameters)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def prepare(self, bodies: PreparedRigidBodySet, /) -> PreparedFixedBondGraph:
        return PreparedFixedBondGraph(self, bodies)


@final
class PreparedFixedBondGraph(StrictModule, NonTrainableState):
    plan: FixedBondGraphPlan
    bodies: PreparedRigidBodySet
    left_indices: Array
    right_indices: Array
    rest_length: Array
    rest_direction: Array
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: FixedBondGraphPlan, bodies: PreparedRigidBodySet, /) -> None:
        if plan.anchor_left.shape[1] != bodies.ambient_dimension:
            raise ValueError("Bond dimension does not match rigid bodies.")
        sorted_ids = jnp.sort(bodies.particles.particle_ids)
        left_rank = jnp.searchsorted(sorted_ids, plan.left_particle_ids)
        right_rank = jnp.searchsorted(sorted_ids, plan.right_particle_ids)
        logical_order = jnp.argsort(bodies.particles.particle_ids)
        left_indices = logical_order[left_rank]
        right_indices = logical_order[right_rank]
        left_match = bodies.particles.particle_ids[left_indices] == plan.left_particle_ids
        right_match = (
            bodies.particles.particle_ids[right_indices] == plan.right_particle_ids
        )
        if not bool(np.all(np.asarray(left_match & right_match))):
            raise ValueError("Bond endpoint ID is absent from rigid-body support.")
        active = bodies.particles.active_mask
        if not bool(np.all(np.asarray(active[left_indices] & active[right_indices]))):
            raise ValueError("Bond endpoints must be active bodies.")
        rest_length = jnp.linalg.norm(plan.rest_vector, axis=-1)
        self.plan = plan
        self.bodies = bodies
        self.left_indices = left_indices.astype(jnp.int32)
        self.right_indices = right_indices.astype(jnp.int32)
        self.rest_length = rest_length
        self.rest_direction = plan.rest_vector / rest_length[:, None]
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-fixed-bond-graph",
                "plan": plan.plan_id,
                "bodies": bodies.prepared_id,
            }
        )

    @property
    def capacity(self) -> int:
        return self.left_indices.shape[0]

    def initialize_state(self, dtype: DTypeLike | None = None) -> DEMBondState:
        dtype_ = self.bodies.particles.safe_masses.dtype if dtype is None else dtype
        count = self.capacity
        return DEMBondState(
            jnp.ones((count,), dtype=jnp.bool_),
            jnp.zeros((count,), dtype=dtype_),
            jnp.zeros((count,), dtype=dtype_),
            -jnp.ones((count,), dtype=jnp.int32),
        )


@final
class DEMBondState(StrictModule):
    intact: Array
    damage: Array
    cumulative_fracture_energy: Array
    break_step: Array


@final
class DEMBondEvaluation(StrictModule):
    body_force: Array
    body_torque: Array
    bond_force: Array
    left_moment: Array
    right_moment: Array
    stored_energy: Array
    equivalent_loading: Array
    net_force: Array
    net_torque: Array
    successful: Array


def _rotate_local(orientation: Array, vector: Array, dimension: int, /) -> Array:
    if dimension == 2:
        angle = orientation[:, 0]
        cosine = jnp.cos(angle)
        sine = jnp.sin(angle)
        return jnp.stack(
            (
                cosine * vector[:, 0] - sine * vector[:, 1],
                sine * vector[:, 0] + cosine * vector[:, 1],
            ),
            axis=-1,
        )
    rotation = quaternion_rotation_matrix(orientation)
    return contract("...ij,...j->...i", rotation, vector)


def _quaternion_log(quaternion: Array, /) -> Array:
    """Smooth geodesic rotation vector of a scalar-first unit quaternion."""
    q = _normalize_quaternion(quaternion)
    vector = q[..., 1:]
    squared_norm = jnp.sum(vector * vector, axis=-1, keepdims=True)
    threshold = jnp.finfo(q.dtype).eps
    safe_norm = jnp.sqrt(jnp.maximum(squared_norm, threshold))
    exact_scale = 2.0 * jnp.arctan2(safe_norm, q[..., :1]) / safe_norm
    series_scale = 2.0 + squared_norm / 3.0 + 3.0 * squared_norm * squared_norm / 20.0
    scale = jnp.where(squared_norm > threshold, exact_scale, series_scale)
    return scale * vector


def _midpoint_tan_factor(rotation_vector: Array, /) -> Array:
    """Compute tan(||theta|| / 4) / (2 ||theta||) with smooth small-angle series."""
    squared = jnp.sum(rotation_vector * rotation_vector, axis=-1, keepdims=True)
    cutoff = jnp.asarray(1.0e-4, dtype=rotation_vector.dtype)
    safe_angle = jnp.sqrt(jnp.maximum(squared, cutoff))
    exact = jnp.tan(0.25 * safe_angle) / (2.0 * safe_angle)
    series = 0.125 + squared / 384.0 + squared * squared / 15360.0
    return jnp.where(squared > cutoff, exact, series)


def _so3_tangent_moment(rotation_vector: Array, nominal_moment: Array, /) -> Array:
    """Apply symmetric SO(3) midpoint inverse-Jacobian B_w(theta) to elastic moment."""
    squared = jnp.sum(rotation_vector * rotation_vector, axis=-1, keepdims=True)
    cutoff = jnp.asarray(1.0e-4, dtype=rotation_vector.dtype)
    safe_squared = jnp.maximum(squared, cutoff)
    half_angle = 0.5 * jnp.sqrt(safe_squared)
    exact = (half_angle / jnp.sin(half_angle) - 1.0) / safe_squared
    series = 1.0 / 24.0 + 7.0 * squared / 5760.0 + 31.0 * squared * squared / 967680.0
    beta = jnp.where(squared > cutoff, exact, series)
    return nominal_moment - beta * jnp.cross(
        rotation_vector, jnp.cross(rotation_vector, nominal_moment)
    )


def evaluate_bonds(
    bonds: PreparedFixedBondGraph,
    kinematics: RigidBodyKinematics,
    state: DEMBondState,
    /,
) -> DEMBondEvaluation:
    if not isinstance(bonds, PreparedFixedBondGraph):
        raise TypeError("bonds must be PreparedFixedBondGraph.")
    if not isinstance(state, DEMBondState):
        raise TypeError("state must be DEMBondState.")
    left = bonds.left_indices
    right = bonds.right_indices
    dimension = bonds.bodies.ambient_dimension
    dtype = kinematics.position.dtype
    anchor_left = bonds.plan.anchor_left.astype(dtype)
    anchor_right = bonds.plan.anchor_right.astype(dtype)
    rest_vector = bonds.plan.rest_vector.astype(dtype)
    rest_direction = bonds.rest_direction.astype(dtype)
    rest_rel = bonds.plan.rest_relative_orientation.astype(dtype)
    normal_stiffness = bonds.plan.normal_stiffness.astype(dtype)
    shear_stiffness = bonds.plan.shear_stiffness.astype(dtype)
    bending_stiffness = bonds.plan.bending_stiffness.astype(dtype)
    twisting_stiffness = bonds.plan.twisting_stiffness.astype(dtype)
    damping = bonds.plan.damping.astype(dtype)
    angular_damping = bonds.plan.angular_damping.astype(dtype)

    left_orientation = kinematics.orientation[left]
    right_orientation = kinematics.orientation[right]
    left_omega = kinematics.angular_velocity[left]
    right_omega = kinematics.angular_velocity[right]
    left_anchor_offset = _rotate_local(left_orientation, anchor_left, dimension)
    right_anchor_offset = _rotate_local(right_orientation, anchor_right, dimension)
    left_anchor = kinematics.position[left] + left_anchor_offset
    right_anchor = kinematics.position[right] + right_anchor_offset
    current_vector = right_anchor - left_anchor

    if dimension == 2:
        relative_rotation = _principal_angle(
            right_orientation - left_orientation - rest_rel
        )
        bond_orientation = left_orientation + 0.5 * relative_rotation
        corotated_rest = _rotate_local(bond_orientation, rest_vector, 2)
        corotated_axis = _rotate_local(bond_orientation, rest_direction, 2)
        bond_omega = 0.5 * (left_omega + right_omega)
        twist = jnp.zeros_like(relative_rotation)
        bend = relative_rotation
        elastic_moment = bending_stiffness[:, None] * bend
        theta_world = relative_rotation
    else:
        q_left = _normalize_quaternion(left_orientation)
        q_right = _normalize_quaternion(right_orientation)
        q_right_eff = _quaternion_multiply(q_right, _quaternion_conjugate(rest_rel))
        q_rel_body = _normalize_quaternion(
            _quaternion_multiply(_quaternion_conjugate(q_left), q_right_eff)
        )
        theta_body = _quaternion_log(q_rel_body)
        q_bond = _normalize_quaternion(
            _quaternion_multiply(q_left, _quaternion_increment(0.5 * theta_body))
        )
        rotation_bond = quaternion_rotation_matrix(q_bond)
        corotated_rest = contract("...ij,...j->...i", rotation_bond, rest_vector)
        corotated_axis = contract("...ij,...j->...i", rotation_bond, rest_direction)
        theta_world = contract("...ij,...j->...i", rotation_bond, theta_body)
        tan_factor = _midpoint_tan_factor(theta_world)
        bond_omega = 0.5 * (left_omega + right_omega) - tan_factor * jnp.cross(
            theta_world, right_omega - left_omega
        )
        twist_scalar = jnp.sum(theta_world * corotated_axis, axis=-1)
        twist = twist_scalar[:, None] * corotated_axis
        bend = theta_world - twist
        nominal_moment = (
            twisting_stiffness[:, None] * twist + bending_stiffness[:, None] * bend
        )
        elastic_moment = _so3_tangent_moment(theta_world, nominal_moment)

    displacement = current_vector - corotated_rest
    axial = jnp.sum(displacement * corotated_axis, axis=-1)
    shear = displacement - axial[:, None] * corotated_axis
    left_anchor_velocity = kinematics.velocity[left] + sphere_spin_velocity(
        left_omega, left_anchor_offset, dimension
    )
    right_anchor_velocity = kinematics.velocity[right] + sphere_spin_velocity(
        right_omega, right_anchor_offset, dimension
    )
    relative_velocity = (
        right_anchor_velocity
        - left_anchor_velocity
        - sphere_spin_velocity(bond_omega, current_vector, dimension)
    )
    force = (
        normal_stiffness[:, None] * axial[:, None] * corotated_axis
        + shear_stiffness[:, None] * shear
        + damping[:, None] * relative_velocity
    )
    moment = elastic_moment + angular_damping[:, None] * (right_omega - left_omega)
    scale = state.intact.astype(dtype) * (1.0 - state.damage.astype(dtype))
    force = scale[:, None] * force
    moment = scale[:, None] * moment
    body_force = jnp.zeros((bonds.bodies.capacity, dimension), dtype=dtype)
    body_force = body_force.at[left].add(force)
    body_force = body_force.at[right].add(-force)
    shear_couple = sphere_lever_torque(current_vector, force, dimension)
    if dimension == 2:
        couple_left = 0.5 * shear_couple
        couple_right = 0.5 * shear_couple
    else:
        tan_factor = _midpoint_tan_factor(theta_world)
        couple_cross = tan_factor * jnp.cross(theta_world, shear_couple)
        couple_left = 0.5 * shear_couple - couple_cross
        couple_right = 0.5 * shear_couple + couple_cross
    left_moment = (
        sphere_lever_torque(left_anchor_offset, force, dimension) + couple_left + moment
    )
    right_moment = (
        sphere_lever_torque(right_anchor_offset, -force, dimension)
        + couple_right
        - moment
    )
    body_torque = jnp.zeros(
        (bonds.bodies.capacity, bonds.bodies.angular_dimension), dtype=dtype
    )
    body_torque = body_torque.at[left].add(left_moment)
    body_torque = body_torque.at[right].add(right_moment)
    stored = (
        0.5
        * scale
        * (
            normal_stiffness * axial**2
            + shear_stiffness * jnp.sum(shear**2, axis=-1)
            + bending_stiffness * jnp.sum(bend**2, axis=-1)
            + twisting_stiffness * jnp.sum(twist**2, axis=-1)
        )
    )
    equivalent_squared = (
        axial**2
        + jnp.sum(shear**2, axis=-1)
        + jnp.sum(bend**2, axis=-1)
        + jnp.sum(twist**2, axis=-1)
    )
    equivalent_nonzero = equivalent_squared > 0.0
    equivalent = jnp.where(
        equivalent_nonzero,
        jnp.sqrt(jnp.where(equivalent_nonzero, equivalent_squared, 1.0)),
        0.0,
    )
    net_force = jnp.sum(body_force, axis=0)
    net_torque = jnp.sum(
        sphere_lever_torque(kinematics.position, body_force, dimension) + body_torque,
        axis=0,
    )
    successful = (
        jnp.all(jnp.isfinite(body_force))
        & jnp.all(jnp.isfinite(body_torque))
        & jnp.all(stored >= 0.0)
    )
    return DEMBondEvaluation(
        body_force,
        body_torque,
        force,
        left_moment,
        right_moment,
        stored,
        equivalent,
        net_force,
        net_torque,
        successful,
    )


@final
class MixedModeBondDamagePlan(StrictModule, NonTrainableState):
    initiation_loading: Array
    failure_loading: Array
    fracture_energy: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        initiation_loading: ArrayLike,
        failure_loading: ArrayLike,
        fracture_energy: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> None:
        initiation = np.asarray(initiation_loading)
        failure = np.asarray(failure_loading)
        energy = np.asarray(fracture_energy)
        if (
            initiation.shape != failure.shape
            or initiation.shape != energy.shape
            or initiation.ndim != 1
        ):
            raise ValueError("Damage parameters must be matching bond vectors.")
        if (
            np.any(~np.isfinite(initiation))
            or np.any(~np.isfinite(failure))
            or np.any(~np.isfinite(energy))
            or np.any(initiation <= 0.0)
            or np.any(failure <= initiation)
            or np.any(energy <= 0.0)
        ):
            raise ValueError("Damage initiation/failure/energy parameters are invalid.")
        generated = canonical_fingerprint(
            {
                "kind": "mixed-mode-bond-damage-plan",
                "values": array_tree_fingerprint(
                    {"initiation": initiation, "failure": failure, "energy": energy}
                ),
            }
        )
        self.initiation_loading = jnp.asarray(initiation)
        self.failure_loading = jnp.asarray(failure)
        self.fracture_energy = jnp.asarray(energy)
        self.plan_id = generated if plan_id is None else str(plan_id)
        if not self.plan_id:
            raise ValueError("plan_id must be nonempty.")

    def update(
        self,
        state: DEMBondState,
        evaluation: DEMBondEvaluation,
        step_index: Array,
        /,
    ) -> DEMBondState:
        if self.initiation_loading.shape != state.damage.shape:
            raise ValueError("Damage plan does not match bond state capacity.")
        trial = jnp.clip(
            (evaluation.equivalent_loading - self.initiation_loading)
            / (self.failure_loading - self.initiation_loading),
            0.0,
            1.0,
        )
        damage = jnp.maximum(state.damage, trial)
        increment = damage - state.damage
        intact = state.intact & (damage < 1.0)
        newly_broken = state.intact & ~intact
        break_step = jnp.where(newly_broken, step_index, state.break_step)
        fracture = state.cumulative_fracture_energy + increment * self.fracture_energy
        fracture = eqx.error_if(
            fracture,
            jnp.any(damage < state.damage)
            | jnp.any(fracture < state.cumulative_fracture_energy),
            "Bond damage and fracture energy must be irreversible.",
        )
        return DEMBondState(intact, damage, fracture, break_step)


__all__ = [
    "DEMBondEvaluation",
    "DEMBondState",
    "FixedBondGraphPlan",
    "MixedModeBondDamagePlan",
    "PreparedFixedBondGraph",
    "evaluate_bonds",
]
