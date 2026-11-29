#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import gather_patches
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..splatting import ParticleGridSplatState
from ._transfer import _radial_scale, APICGatherResult, gather_apic


class AbstractMPMVelocityTransferPlan(StrictModule, NonTrainableState):
    transfer_name: eqx.AbstractVar[str]
    requires_affine_state: eqx.AbstractVar[bool]
    uses_grid_delta: eqx.AbstractVar[bool]
    maximum_condition: eqx.AbstractVar[float]
    plan_id: eqx.AbstractVar[str]


class APICTransferPlan(AbstractMPMVelocityTransferPlan):
    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, *, maximum_condition: float = 1.0e8) -> None:
        condition = float(maximum_condition)
        if not np.isfinite(condition) or condition <= 1.0:
            raise ValueError("maximum_condition must be finite and greater than one.")
        self.transfer_name = "apic"
        self.requires_affine_state = True
        self.uses_grid_delta = False
        self.maximum_condition = condition
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-velocity-transfer",
                "name": "apic",
                "maximum_condition": condition,
            }
        )


class PICTransferPlan(AbstractMPMVelocityTransferPlan):
    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.transfer_name = "pic"
        self.requires_affine_state = False
        self.uses_grid_delta = False
        self.maximum_condition = np.inf
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-velocity-transfer", "name": "pic"}
        )


class FLIPTransferPlan(AbstractMPMVelocityTransferPlan):
    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.transfer_name = "flip"
        self.requires_affine_state = False
        self.uses_grid_delta = True
        self.maximum_condition = np.inf
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-velocity-transfer", "name": "flip"}
        )


class PICFLIPTransferPlan(AbstractMPMVelocityTransferPlan):
    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    pic_fraction: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, pic_fraction: float, /) -> None:
        fraction = float(pic_fraction)
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError("pic_fraction must lie in [0, 1].")
        self.transfer_name = "pic-flip"
        self.requires_affine_state = False
        self.uses_grid_delta = True
        self.maximum_condition = np.inf
        self.pic_fraction = fraction
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-velocity-transfer",
                "name": "pic-flip",
                "pic_fraction": fraction,
                "convention": "pic_fraction*PIC+(1-pic_fraction)*FLIP",
            }
        )


@final
class AFLIPTransferPlan(AbstractMPMVelocityTransferPlan):
    """APIC affine-momentum P2G paired with FLIP velocity-increment G2P."""

    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    flip_ratio: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        flip_ratio: float = 0.95,
        /,
        *,
        maximum_condition: float = 1.0e8,
    ) -> None:
        ratio = float(flip_ratio)
        if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("flip_ratio must lie in [0, 1].")
        condition = float(maximum_condition)
        if not np.isfinite(condition) or condition <= 1.0:
            raise ValueError("maximum_condition must be finite and greater than one.")
        self.transfer_name = "aflip"
        self.requires_affine_state = True
        self.uses_grid_delta = True
        self.maximum_condition = condition
        self.flip_ratio = ratio
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-velocity-transfer",
                "name": "aflip",
                "flip_ratio": ratio,
                "maximum_condition": condition,
            }
        )


@final
class ASFLIPTransferPlan(AbstractMPMVelocityTransferPlan):
    """Affine-Separable-FLIP (Fei et al. 2021) with stencil clamping and PIC advection."""

    transfer_name: str = eqx.field(static=True)
    requires_affine_state: bool = eqx.field(static=True)
    uses_grid_delta: bool = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    flip_ratio: float = eqx.field(static=True)
    separable_ratio: float = eqx.field(static=True)
    decoupled_pic_advection: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        flip_ratio: float = 0.95,
        /,
        *,
        separable_ratio: float = 0.95,
        decoupled_pic_advection: bool = True,
        maximum_condition: float = 1.0e8,
    ) -> None:
        ratio = float(flip_ratio)
        if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("flip_ratio must lie in [0, 1].")
        separable = float(separable_ratio)
        if not np.isfinite(separable) or not 0.0 <= separable <= 1.0:
            raise ValueError("separable_ratio must lie in [0, 1].")
        condition = float(maximum_condition)
        if not np.isfinite(condition) or condition <= 1.0:
            raise ValueError("maximum_condition must be finite and greater than one.")
        decoupled = bool(decoupled_pic_advection)
        self.transfer_name = "asflip"
        self.requires_affine_state = True
        self.uses_grid_delta = True
        self.maximum_condition = condition
        self.flip_ratio = ratio
        self.separable_ratio = separable
        self.decoupled_pic_advection = decoupled
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-velocity-transfer",
                "name": "asflip",
                "flip_ratio": ratio,
                "separable_ratio": separable,
                "decoupled_pic_advection": decoupled,
                "maximum_condition": condition,
            }
        )


class AbstractMPMAdvectionPlan(StrictModule, NonTrainableState):
    advection_name: eqx.AbstractVar[str]
    plan_id: eqx.AbstractVar[str]

    @abc.abstractmethod
    def velocity(
        self,
        transferred_velocity: Array,
        pic_velocity: Array,
        previous_velocity: Array,
        /,
    ) -> Array:
        raise NotImplementedError


class PICAdvectionPlan(AbstractMPMAdvectionPlan):
    advection_name: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.advection_name = "pic"
        self.plan_id = canonical_fingerprint({"kind": "mpm-advection", "name": "pic"})

    def velocity(
        self,
        transferred_velocity: Array,
        pic_velocity: Array,
        previous_velocity: Array,
        /,
    ) -> Array:
        del transferred_velocity, previous_velocity
        return pic_velocity


class TransferredVelocityAdvectionPlan(AbstractMPMAdvectionPlan):
    advection_name: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.advection_name = "transferred-velocity"
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-advection", "name": "transferred-velocity"}
        )

    def velocity(
        self,
        transferred_velocity: Array,
        pic_velocity: Array,
        previous_velocity: Array,
        /,
    ) -> Array:
        del pic_velocity, previous_velocity
        return transferred_velocity


class MidpointAdvectionPlan(AbstractMPMAdvectionPlan):
    advection_name: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.advection_name = "midpoint"
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-advection", "name": "midpoint"}
        )

    def velocity(
        self,
        transferred_velocity: Array,
        pic_velocity: Array,
        previous_velocity: Array,
        /,
    ) -> Array:
        del pic_velocity
        return 0.5 * (previous_velocity + transferred_velocity)


class MPMVelocityTransferResult(StrictModule):
    velocity: Array
    pic_velocity: Array
    advection_velocity: Array
    velocity_gradient: Array
    affine_velocity: Array
    condition_estimate: Array
    successful: Array


def _stencil_velocity_bounds(
    routes: ParticleGridSplatState,
    grid_velocity: Array,
    active: Array,
    /,
) -> tuple[Array, Array]:
    """Componentwise minimum and maximum grid velocity over each particle's stencil."""
    route_velocity, route_valid = gather_patches(grid_velocity, routes.stencil)
    if routes.radial_parity is not None:
        route_velocity = route_velocity * _radial_scale(
            routes.radial_parity, grid_velocity.shape[-1], route_velocity.dtype
        )
    valid = route_valid & active[:, None] & (routes.stencil.weights > 0.0)
    any_valid = jnp.any(valid, axis=1)
    zero = jnp.zeros((), dtype=route_velocity.dtype)
    minimum = jnp.min(jnp.where(valid[..., None], route_velocity, jnp.inf), axis=1)
    maximum = jnp.max(jnp.where(valid[..., None], route_velocity, -jnp.inf), axis=1)
    return (
        jnp.where(any_valid[:, None], minimum, zero),
        jnp.where(any_valid[:, None], maximum, zero),
    )


def apply_velocity_transfer(
    transfer: AbstractMPMVelocityTransferPlan,
    advection: AbstractMPMAdvectionPlan,
    routes: ParticleGridSplatState,
    grid_velocity_before: Array,
    grid_velocity_after: Array,
    particle_velocity: Array,
    active: Array,
    /,
) -> MPMVelocityTransferResult:
    if not isinstance(transfer, AbstractMPMVelocityTransferPlan):
        raise TypeError("transfer must be AbstractMPMVelocityTransferPlan.")
    if not isinstance(advection, AbstractMPMAdvectionPlan):
        raise TypeError("advection must be AbstractMPMAdvectionPlan.")
    dimension = grid_velocity_after.shape[-1]
    grid_after_flat = grid_velocity_after.reshape((-1, dimension))
    after: APICGatherResult = gather_apic(
        routes,
        grid_after_flat,
        active,
        transfer.maximum_condition if np.isfinite(transfer.maximum_condition) else 1.0e30,
    )
    pic = after.velocity
    if isinstance(transfer, APICTransferPlan):
        velocity = pic
        affine = after.affine_velocity
        successful = after.successful
    elif isinstance(transfer, PICTransferPlan):
        velocity = pic
        affine = jnp.zeros_like(after.affine_velocity)
        successful = jnp.all(jnp.isfinite(velocity))
    else:
        before = gather_apic(
            routes,
            grid_velocity_before.reshape((-1, dimension)),
            active,
            1.0e30,
        )
        flip = particle_velocity + (after.velocity - before.velocity)
        if isinstance(transfer, FLIPTransferPlan):
            velocity = jnp.where(active[:, None], flip, 0.0)
            affine = jnp.zeros_like(after.affine_velocity)
        elif isinstance(transfer, PICFLIPTransferPlan):
            fraction = transfer.pic_fraction
            velocity = jnp.where(
                active[:, None],
                fraction * pic + (1.0 - fraction) * flip,
                0.0,
            )
            affine = jnp.zeros_like(after.affine_velocity)
        elif isinstance(transfer, AFLIPTransferPlan):
            ratio = transfer.flip_ratio
            velocity = jnp.where(
                active[:, None],
                (1.0 - ratio) * pic + ratio * flip,
                0.0,
            )
            affine = after.affine_velocity
        elif isinstance(transfer, ASFLIPTransferPlan):
            ratio = transfer.flip_ratio
            separable = transfer.separable_ratio
            unclamped = (1.0 - ratio) * pic + ratio * flip
            minimum_velocity, maximum_velocity = _stencil_velocity_bounds(
                routes, grid_after_flat, active
            )
            clamped = jnp.clip(unclamped, minimum_velocity, maximum_velocity)
            velocity = jnp.where(
                active[:, None],
                (1.0 - separable) * unclamped + separable * clamped,
                0.0,
            )
            affine = after.affine_velocity
        else:
            raise TypeError(
                f"Unsupported MPM velocity transfer plan: {type(transfer).__name__}."
            )
        successful = (
            after.successful & before.successful & jnp.all(jnp.isfinite(velocity))
        )
    if isinstance(transfer, ASFLIPTransferPlan) and transfer.decoupled_pic_advection:
        advection_velocity = pic
    else:
        advection_velocity = advection.velocity(velocity, pic, particle_velocity)
    return MPMVelocityTransferResult(
        velocity,
        pic,
        advection_velocity,
        after.velocity_gradient,
        affine,
        after.condition_estimate,
        successful & jnp.all(jnp.isfinite(advection_velocity)),
    )


__all__ = [
    "AFLIPTransferPlan",
    "APICTransferPlan",
    "ASFLIPTransferPlan",
    "AbstractMPMAdvectionPlan",
    "AbstractMPMVelocityTransferPlan",
    "FLIPTransferPlan",
    "MPMVelocityTransferResult",
    "MidpointAdvectionPlan",
    "PICAdvectionPlan",
    "PICFLIPTransferPlan",
    "PICTransferPlan",
    "TransferredVelocityAdvectionPlan",
    "apply_velocity_transfer",
]
