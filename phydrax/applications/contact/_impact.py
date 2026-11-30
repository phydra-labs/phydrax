#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...discretization.contact._kinematics import ContactKinematicsEpoch
from ._cone import ContactConeResult


class RollingSpinningResistancePlan(StrictModule, NonTrainableState):
    rolling_coefficient: float = eqx.field(static=True)
    spinning_coefficient: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        rolling_coefficient: float,
        spinning_coefficient: float,
        regularization: float = 1.0e-10,
    ) -> None:
        rolling = float(rolling_coefficient)
        spinning = float(spinning_coefficient)
        regularization_ = float(regularization)
        if (
            any(not np.isfinite(value) or value < 0.0 for value in (rolling, spinning))
            or not np.isfinite(regularization_)
            or regularization_ <= 0.0
        ):
            raise ValueError("Rolling/spinning resistance parameters are invalid.")
        self.rolling_coefficient = rolling
        self.spinning_coefficient = spinning
        self.regularization = regularization_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "rolling-spinning-resistance-plan",
                "rolling": rolling.hex(),
                "spinning": spinning.hex(),
                "regularization": regularization_.hex(),
            }
        )


class RollingSpinningResistance(StrictModule):
    rolling_impulse: Array
    spinning_impulse: Array
    dissipated_work: Array
    cone_defect: Array
    finite: Array
    successful: Array
    plan_id: str = eqx.field(static=True)


def evaluate_rolling_spinning_resistance(
    plan: RollingSpinningResistancePlan,
    normal_impulse: ArrayLike,
    relative_angular_velocity: ArrayLike,
    normal: ArrayLike,
    effective_radius: ArrayLike,
    /,
) -> RollingSpinningResistance:
    if not isinstance(plan, RollingSpinningResistancePlan):
        raise TypeError("plan must be RollingSpinningResistancePlan.")
    impulse = jnp.asarray(normal_impulse)
    angular = jnp.asarray(relative_angular_velocity, dtype=impulse.dtype)
    normal_ = jnp.asarray(normal, dtype=impulse.dtype)
    radius = jnp.asarray(effective_radius, dtype=impulse.dtype)
    if angular.shape != normal_.shape or angular.shape[:-1] != impulse.shape:
        raise ValueError("Rolling/spinning kinematic shapes are invalid.")
    spinning_speed = jnp.sum(angular * normal_, axis=-1)
    rolling_velocity = angular - spinning_speed[..., None] * normal_
    rolling_norm = jnp.sqrt(
        jnp.sum(rolling_velocity * rolling_velocity, axis=-1) + plan.regularization**2
    )
    rolling_limit = plan.rolling_coefficient * jnp.maximum(impulse, 0.0) * radius
    spinning_limit = plan.spinning_coefficient * jnp.maximum(impulse, 0.0) * radius
    rolling_impulse = (
        -rolling_limit[..., None] * rolling_velocity / rolling_norm[..., None]
    )
    spinning_impulse = -spinning_limit * jnp.tanh(spinning_speed / plan.regularization)
    dissipated = -(
        jnp.sum(rolling_impulse * rolling_velocity, axis=-1)
        + spinning_impulse * spinning_speed
    )
    rolling_defect = jnp.maximum(
        jnp.sqrt(jnp.sum(rolling_impulse * rolling_impulse, axis=-1)) - rolling_limit,
        0.0,
    )
    spinning_defect = jnp.maximum(jnp.abs(spinning_impulse) - spinning_limit, 0.0)
    cone_defect = jnp.maximum(rolling_defect, spinning_defect)
    finite = (
        jnp.all(jnp.isfinite(rolling_impulse))
        & jnp.all(jnp.isfinite(spinning_impulse))
        & jnp.all(jnp.isfinite(dissipated))
    )
    successful = finite & jnp.all(dissipated >= -64.0 * jnp.finfo(impulse.dtype).eps)
    return RollingSpinningResistance(
        rolling_impulse,
        spinning_impulse,
        dissipated,
        cone_defect,
        finite,
        successful,
        plan.plan_id,
    )


class ContactImpulseAssembly(StrictModule):
    surface_impulse: Array
    surface_force: Array
    action_reaction_residual: Array
    dissipated_work: Array
    finite: Array
    successful: Array


def assemble_contact_impulses(
    kinematics: ContactKinematicsEpoch,
    result: ContactConeResult,
    positions: ArrayLike,
    step_size: ArrayLike,
    /,
) -> ContactImpulseAssembly:
    if not isinstance(kinematics, ContactKinematicsEpoch):
        raise TypeError("kinematics must be ContactKinematicsEpoch.")
    if not isinstance(result, ContactConeResult):
        raise TypeError("result must be ContactConeResult.")
    current = jnp.asarray(positions)
    if current.ndim != 2:
        raise ValueError("positions must have shape (vertices, ambient_dimension).")
    dt = jnp.asarray(step_size, dtype=current.dtype)
    if dt.shape != ():
        raise ValueError("step_size must be positive and scalar.")
    if not isinstance(dt, jax_core.Tracer) and not bool(
        np.isfinite(np.asarray(dt)) and np.asarray(dt) > 0.0
    ):
        raise ValueError("step_size must be positive and scalar.")
    step_valid = jnp.isfinite(dt) & (dt > 0.0)
    safe_dt = jnp.where(step_valid, dt, jnp.asarray(1.0, dtype=current.dtype))
    if result.impulse.ndim != 2:
        raise ValueError("result.impulse must have shape (blocks, width).")
    impulse_width = result.impulse.shape[1]
    total_capacity = sum(batch.capacity for batch in kinematics.batches)
    if result.impulse.shape[0] != total_capacity:
        raise ValueError(
            "result.impulse block count does not match kinematics route capacity."
        )
    for batch in kinematics.batches:
        expected_width = 1 + batch.tangential_velocity.shape[-1]
        if impulse_width != expected_width:
            raise ValueError(
                f"assemble_contact_impulses requires translational impulse width "
                f"{expected_width}, got {impulse_width}; higher-dimensional "
                "torsional or spatial impulses cannot be assembled into "
                "translational surface impulses alone."
            )
    surface_impulse = jnp.zeros_like(current)
    offset = 0
    zero = jnp.asarray(0.0, dtype=current.dtype)
    dissipated = zero
    for batch in kinematics.batches:
        stop = offset + batch.capacity
        impulse = result.impulse[offset:stop]
        tangent_world = jnp.sum(batch.tangent_basis * impulse[:, None, 1:], axis=-1)
        route_impulse = impulse[:, :1] * batch.normal + tangent_world
        route_impulse = jnp.where(batch.valid[:, None], route_impulse, zero)
        if current.shape[0] > 0:
            safe = jnp.clip(batch.vertex_indices, 0, current.shape[0] - 1)
            valid_vertex = (batch.vertex_indices >= 0) & (
                batch.vertex_indices < current.shape[0]
            )
            local = batch.coefficients[..., None] * route_impulse[:, None, :]
            local = jnp.where(valid_vertex[..., None], local, zero)
            surface_impulse = surface_impulse.at[safe.reshape((-1,))].add(
                local.reshape((-1, current.shape[1]))
            )
        valid_tangent_work = jnp.where(
            batch.valid[:, None],
            impulse[:, 1:] * batch.tangential_velocity,
            zero,
        )
        dissipated = dissipated - jnp.sum(valid_tangent_work)
        offset = stop
    force = jnp.where(step_valid, surface_impulse / safe_dt, zero)
    balance = jnp.sum(surface_impulse, axis=0)
    finite = (
        jnp.all(jnp.isfinite(surface_impulse))
        & jnp.all(jnp.isfinite(force))
        & jnp.all(jnp.isfinite(balance))
        & jnp.isfinite(dissipated)
    )
    return ContactImpulseAssembly(
        surface_impulse,
        force,
        balance,
        dissipated,
        finite,
        result.evidence.successful & finite & step_valid,
    )


__all__ = [
    "ContactImpulseAssembly",
    "RollingSpinningResistance",
    "RollingSpinningResistancePlan",
    "assemble_contact_impulses",
    "evaluate_rolling_spinning_resistance",
]
