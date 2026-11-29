#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
from collections.abc import Sequence
from numbers import Integral
from typing import Any, final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import GatherStencil
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..splatting import (
    ParticleGridSplatState,
    PreparedParticleGridSplat,
    SplatAssignmentState,
)
from ._moments_native import block_arena_scatter, compute_block_bucket_keys
from ._phases import update_deformation
from ._transfer import build_apic_route_payload
from ._types import MPMParticleState
from ._velocity_transfer import (
    AbstractMPMAdvectionPlan,
    AbstractMPMVelocityTransferPlan,
    apply_velocity_transfer,
    MPMVelocityTransferResult,
)


class AbstractExplicitMPMSchedule(StrictModule, NonTrainableState):
    """Static phase ordering for one explicit material-point attempt."""

    schedule_code: eqx.AbstractVar[int]
    stress_update: eqx.AbstractVar[str]
    second_momentum_extrapolation: eqx.AbstractVar[bool]
    schedule_id: eqx.AbstractVar[str]

    @property
    @abc.abstractmethod
    def common_name(self) -> str:
        raise NotImplementedError


class USLMPMSchedule(AbstractExplicitMPMSchedule):
    """Stress-last schedule without a second momentum extrapolation (USL-minus)."""

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.schedule_code = 0
        self.stress_update = "last"
        self.second_momentum_extrapolation = False
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "usl-minus",
                "stress_update": "last",
                "second_momentum_extrapolation": False,
            }
        )

    @property
    def common_name(self) -> str:
        return "usl-minus"


class USFMPMSchedule(AbstractExplicitMPMSchedule):
    """Update stress from the pre-force grid velocity before force integration."""

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.schedule_code = 1
        self.stress_update = "first"
        self.second_momentum_extrapolation = False
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "usf",
                "stress_update": "first",
                "second_momentum_extrapolation": False,
            }
        )

    @property
    def common_name(self) -> str:
        return "usf"


class MUSLMPMSchedule(AbstractExplicitMPMSchedule):
    """Classical stress-last schedule with pre-advection translational retransfer."""

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    second_route_time: str = eqx.field(static=True)
    second_transfer_mode: str = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.schedule_code = 2
        self.stress_update = "last"
        self.second_momentum_extrapolation = True
        self.second_route_time = "pre-advection"
        self.second_transfer_mode = "translational-momentum"
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "musl",
                "stress_update": "last",
                "second_momentum_extrapolation": True,
                "second_route_time": self.second_route_time,
                "second_transfer_mode": self.second_transfer_mode,
            }
        )

    @property
    def common_name(self) -> str:
        return "musl"


class AffineMUSLMPMSchedule(AbstractExplicitMPMSchedule):
    """Pre-advection MUSL with a second APIC affine momentum extrapolation."""

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    second_route_time: str = eqx.field(static=True)
    second_transfer_mode: str = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.schedule_code = 3
        self.stress_update = "last"
        self.second_momentum_extrapolation = True
        self.second_route_time = "pre-advection"
        self.second_transfer_mode = "apic-affine-momentum"
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "affine-musl",
                "stress_update": "last",
                "second_momentum_extrapolation": True,
                "second_route_time": self.second_route_time,
                "second_transfer_mode": self.second_transfer_mode,
            }
        )

    @property
    def common_name(self) -> str:
        return "affine-musl"


class PostAdvectionMUSLMPMSchedule(AbstractExplicitMPMSchedule):
    """MUSL with post-advection route/domain reconstruction."""

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    second_route_time: str = eqx.field(static=True)
    second_transfer_mode: str = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self, *, affine_transfer: bool = False) -> None:
        self.schedule_code = 4
        self.stress_update = "last"
        self.second_momentum_extrapolation = True
        self.second_route_time = "post-advection"
        self.second_transfer_mode = (
            "apic-affine-momentum" if affine_transfer else "translational-momentum"
        )
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "post-advection-musl",
                "stress_update": "last",
                "second_momentum_extrapolation": True,
                "second_route_time": self.second_route_time,
                "second_transfer_mode": self.second_transfer_mode,
            }
        )

    @property
    def common_name(self) -> str:
        return "post-advection-musl"


def _checked_block_extent(value: object, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("FusedG2P2GMPMSchedule block_shape extents must be integers.")
    extent = int(value)
    if extent <= 0:
        raise ValueError("FusedG2P2GMPMSchedule block_shape extents must be positive.")
    return extent


def _permute_routes(
    routes: ParticleGridSplatState, order: Array, /
) -> ParticleGridSplatState:
    """Reorder particle axis of one splat route state into 32-bit block-bucket order."""
    assignment = routes.assignment_state
    stencil = GatherStencil(
        indices=routes.stencil.indices[order],
        weights=routes.stencil.weights[order],
        source_size=routes.stencil.source_size,
        valid=routes.stencil.valid[order],
        support=routes.stencil.support[order],
        case_shape=routes.stencil.case_shape,
    )
    reordered_assignment = SplatAssignmentState(
        indices=assignment.indices[order],
        weights=assignment.weights[order],
        weight_gradients=assignment.weight_gradients[order],
        route_offsets=assignment.route_offsets[order],
        valid=assignment.valid[order],
        source_in_domain=assignment.source_in_domain[order],
        captured_fractions=assignment.captured_fractions[order],
        full_support=assignment.full_support[order],
        first_moments=assignment.first_moments[order],
        second_moments=assignment.second_moments[order],
        gradient_sums=assignment.gradient_sums[order],
    )
    return ParticleGridSplatState(
        stencil=stencil,
        assignment_state=reordered_assignment,
        source_active_mask=routes.source_active_mask[order],
        supported_mask=routes.supported_mask[order],
        truncated_support_mask=routes.truncated_support_mask[order],
        out_of_domain_mask=routes.out_of_domain_mask[order],
        invalid_geometry_mask=routes.invalid_geometry_mask[order],
        partition_sums=routes.partition_sums[order],
        minimum_route_weight=routes.minimum_route_weight,
        minimum_domain_margin=routes.minimum_domain_margin,
        valid_route_count=routes.valid_route_count,
        dropped_source_count=routes.dropped_source_count,
        invalid_geometry_count=routes.invalid_geometry_count,
        successful=routes.successful,
        prepared_id=routes.prepared_id,
        cell_average_gradients=(
            None
            if routes.cell_average_gradients is None
            else routes.cell_average_gradients[order]
        ),
        hoop_gradients=(
            None if routes.hoop_gradients is None else routes.hoop_gradients[order]
        ),
        radial_parity=(
            None if routes.radial_parity is None else routes.radial_parity[order]
        ),
        cell_average_hoop_gradients=(
            None
            if routes.cell_average_hoop_gradients is None
            else routes.cell_average_hoop_gradients[order]
        ),
    )


@final
class FusedG2P2GResult(StrictModule):
    """Output of one fused G2P -> constitutive -> block-arena P2G schedule pass."""

    particles: MPMParticleState
    grid_mass: Array
    grid_momentum: Array
    grid_internal_force: Array
    grid_external_force: Array
    gather_bucket_order: Array
    scatter_bucket_order: Array
    gather_block_keys: Array
    scatter_block_keys: Array
    successful: Array


@final
class FusedG2P2GMPMSchedule(AbstractExplicitMPMSchedule):
    """Fused G2P + constitutive + P2G schedule using delayed 32-bit block buckets.

    Sorts particles by 32-bit base block keys so each active ``block_shape`` tile
    reads its local ``(B + halo)^d`` neighborhood once during step-``n`` G2P,
    evaluates particle deformation and constitutive stress locally without
    intermediate global grid writes, and scatters step-``(n+1)`` mass, momentum,
    and internal/external forces through the block-arena primitive.
    """

    schedule_code: int = eqx.field(static=True)
    stress_update: str = eqx.field(static=True)
    second_momentum_extrapolation: bool = eqx.field(static=True)
    block_shape: int | tuple[int, ...] = eqx.field(static=True)
    halo_width: int = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(
        self,
        block_shape: int | Sequence[int] = 8,
        /,
        *,
        halo_width: int = 2,
    ) -> None:
        block_: int | tuple[int, ...]
        if isinstance(block_shape, Integral) and not isinstance(block_shape, bool):
            block_ = _checked_block_extent(block_shape)
        elif isinstance(block_shape, Sequence) and not isinstance(block_shape, str):
            block_ = tuple(_checked_block_extent(value) for value in block_shape)
            if not block_:
                raise ValueError("FusedG2P2GMPMSchedule block_shape must be non-empty.")
        else:
            raise TypeError(
                "block_shape must be a positive integer or a sequence of positive integers."
            )
        if isinstance(halo_width, bool) or not isinstance(halo_width, Integral):
            raise TypeError("halo_width must be a nonnegative integer.")
        halo = int(halo_width)
        if halo < 0:
            raise ValueError("halo_width must be nonnegative.")
        self.schedule_code = 5
        self.stress_update = "fused-g2p2g"
        self.second_momentum_extrapolation = False
        self.block_shape = block_
        self.halo_width = halo
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "mpm-explicit-schedule",
                "common_name": "fused-g2p2g",
                "stress_update": "fused-g2p2g",
                "second_momentum_extrapolation": False,
                "block_shape": block_ if isinstance(block_, int) else list(block_),
                "halo_width": halo,
            }
        )

    @property
    def common_name(self) -> str:
        return "fused-g2p2g"

    def resolved_block_shape(self, dimension: int, /) -> tuple[int, ...]:
        """Expand scalar or per-axis ``block_shape`` to the spatial dimension."""
        if isinstance(self.block_shape, int):
            return (self.block_shape,) * dimension
        if len(self.block_shape) != dimension:
            raise ValueError(
                "FusedG2P2GMPMSchedule block_shape must match the grid dimension."
            )
        return self.block_shape

    def compute_block_bucket_order(
        self,
        routes: ParticleGridSplatState,
        grid_shape: tuple[int, ...],
        active: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        """Compute delayed 32-bit block-bucket sort order and block keys."""
        block = self.resolved_block_shape(len(grid_shape))
        return compute_block_bucket_keys(
            routes.stencil.indices,
            routes.stencil.valid,
            grid_shape,
            block,
            active=active,
        )

    def bucketed_g2p(
        self,
        transfer: AbstractMPMVelocityTransferPlan,
        advection: AbstractMPMAdvectionPlan,
        routes: ParticleGridSplatState,
        grid_shape: tuple[int, ...],
        grid_velocity_before: Array,
        grid_velocity_after: Array,
        particle_velocity: Array,
        active: Array,
        /,
    ) -> tuple[MPMVelocityTransferResult, Array, Array]:
        """Execute G2P in 32-bit block-bucket order and restore canonical particle order."""
        gather_order, gather_keys = self.compute_block_bucket_order(
            routes, grid_shape, active
        )
        inv_gather = jnp.argsort(gather_order).astype(jnp.int32)
        routes_b = _permute_routes(routes, gather_order)
        g2p_b = apply_velocity_transfer(
            transfer,
            advection,
            routes_b,
            grid_velocity_before,
            grid_velocity_after,
            particle_velocity[gather_order],
            active[gather_order],
        )
        canonical = MPMVelocityTransferResult(
            velocity=g2p_b.velocity[inv_gather],
            pic_velocity=g2p_b.pic_velocity[inv_gather],
            advection_velocity=g2p_b.advection_velocity[inv_gather],
            velocity_gradient=g2p_b.velocity_gradient[inv_gather],
            affine_velocity=g2p_b.affine_velocity[inv_gather],
            condition_estimate=g2p_b.condition_estimate[inv_gather],
            successful=g2p_b.successful,
        )
        return canonical, gather_order, gather_keys

    def bucketed_p2g(
        self,
        routes: ParticleGridSplatState,
        grid_shape: tuple[int, ...],
        mass: Array,
        apic_payload: Array,
        active: Array,
        /,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        """Scatter mass and APIC route payload in block-bucket order via ``block_arena_scatter``."""
        dimension = len(grid_shape)
        block = self.resolved_block_shape(dimension)
        dtype = apic_payload.dtype
        target_size = 1
        for size in grid_shape:
            target_size *= size
        scatter_order, scatter_keys = self.compute_block_bucket_order(
            routes, grid_shape, active
        )
        route_mass = jnp.where(
            active[:, None] & routes.stencil.valid,
            routes.stencil.weights * mass[:, None],
            jnp.zeros((), dtype=dtype),
        )[..., None]
        combined = jnp.concatenate((route_mass, apic_payload), axis=-1)
        scattered_flat = block_arena_scatter(
            routes.stencil.indices[scatter_order],
            routes.stencil.valid[scatter_order],
            combined[scatter_order],
            scatter_keys[scatter_order],
            target_size=target_size,
            grid_shape=grid_shape,
            block_shape=block,
            halo=self.halo_width,
        )
        expected_grid = grid_shape + (dimension,)
        grid_mass = scattered_flat[:, 0].reshape(grid_shape)
        grid_momentum = scattered_flat[:, 1 : 1 + dimension].reshape(expected_grid)
        grid_internal_force = scattered_flat[
            :, 1 + dimension : 1 + 2 * dimension
        ].reshape(expected_grid)
        grid_external_force = scattered_flat[:, 1 + 2 * dimension :].reshape(
            expected_grid
        )
        return (
            grid_mass,
            grid_momentum,
            grid_internal_force,
            grid_external_force,
            scatter_order,
            scatter_keys,
            jnp.all(jnp.isfinite(scattered_flat)),
        )

    def fused_step(
        self,
        splat: PreparedParticleGridSplat,
        material: Any,
        transfer: AbstractMPMVelocityTransferPlan,
        advection: AbstractMPMAdvectionPlan,
        particles: MPMParticleState,
        grid_velocity_before: ArrayLike,
        grid_velocity_after: ArrayLike,
        mass: ArrayLike,
        step_size: ArrayLike,
        parameters: Any,
        /,
        *,
        time: ArrayLike = 0.0,
        routes: ParticleGridSplatState | None = None,
        assignment_input: object = None,
        external_acceleration: ArrayLike | None = None,
        active_mask: ArrayLike | None = None,
    ) -> FusedG2P2GResult:
        """Execute one fused step-n G2P, constitutive update, and step-(n+1) P2G."""
        if not splat.materialized_target:
            raise ValueError(
                "FusedG2P2GMPMSchedule.fused_step requires a materialized dense splat target."
            )
        dimension = splat.ambient_dimension
        self.resolved_block_shape(dimension)
        vel_before = jnp.asarray(grid_velocity_before)
        vel_after = jnp.asarray(grid_velocity_after, dtype=vel_before.dtype)
        dtype = vel_after.dtype
        expected_grid = splat.target_shape + (dimension,)
        if vel_before.shape != expected_grid or vel_after.shape != expected_grid:
            raise ValueError(f"Grid velocities must have shape {expected_grid}.")
        mass_arr = jnp.asarray(mass, dtype=dtype)
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        t = jnp.asarray(time, dtype=dtype).reshape(())
        active = splat.source_active_mask
        if active_mask is not None:
            active = active & jnp.asarray(active_mask, dtype=jnp.bool_)
        routes_n = (
            splat.build(
                particles.position,
                active_mask=active,
                assignment_input=assignment_input,
            )
            if routes is None
            else routes
        )
        g2p, gather_order, gather_keys = self.bucketed_g2p(
            transfer,
            advection,
            routes_n,
            splat.target_shape,
            vel_before,
            vel_after,
            particles.velocity,
            active,
        )
        next_pos = jnp.where(
            active[:, None],
            particles.position + dt * g2p.advection_velocity,
            jnp.zeros((), dtype=dtype),
        )
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=dtype), particles.deformation_gradient.shape
        )
        next_F = jnp.where(
            active[:, None, None],
            update_deformation(particles.deformation_gradient, g2p.velocity_gradient, dt),
            identity,
        )
        if particles.physical_deformation_gradient is None:
            next_physical_F: Array | None = None
        else:
            if (
                particles.physical_deformation_gradient.shape
                != particles.deformation_gradient.shape
            ):
                raise ValueError(
                    "FusedG2P2GMPMSchedule requires Cartesian physical_deformation_gradient "
                    "matching deformation_gradient shape."
                )
            next_physical_F = jnp.where(
                active[:, None, None],
                update_deformation(
                    particles.physical_deformation_gradient,
                    g2p.velocity_gradient,
                    dt,
                ),
                identity,
            )
        # Evaluate constitutive response in canonical particle order so arbitrary
        # particle-axis parameter leaves remain aligned without shape heuristics.
        density = mass_arr / jnp.where(
            active, particles.reference_volume, jnp.ones((), dtype=dtype)
        )
        response = material.evaluate(
            next_F,
            particles.material_state,
            density,
            parameters,
            t + dt,
            dt,
        )
        next_particles = MPMParticleState(
            position=next_pos,
            velocity=g2p.velocity,
            deformation_gradient=next_F,
            affine_velocity=g2p.affine_velocity,
            reference_volume=particles.reference_volume,
            first_piola=response.first_piola,
            reference_energy_density=response.reference_energy_density,
            maximum_wave_speed=response.maximum_wave_speed,
            material_state=response.trial_state,
            physical_deformation_gradient=next_physical_F,
        )

        next_assignment_input = splat.plan.assignment.update_input(
            next_particles.position,
            next_F if next_physical_F is None else next_physical_F,
            assignment_input,
        )
        routes_next = splat.build(
            next_particles.position,
            active_mask=active,
            assignment_input=next_assignment_input,
        )
        ext_accel = (
            jnp.zeros((splat.source_capacity, dimension), dtype=dtype)
            if external_acceleration is None
            else jnp.broadcast_to(
                jnp.asarray(external_acceleration, dtype=dtype),
                (splat.source_capacity, dimension),
            )
        )
        affine_for_p2g = (
            next_particles.affine_velocity
            if transfer.requires_affine_state
            else jnp.zeros_like(next_particles.affine_velocity)
        )
        apic_payload = build_apic_route_payload(
            routes_next,
            mass_arr,
            next_particles.velocity,
            affine_for_p2g,
            next_particles.reference_volume,
            next_particles.first_piola,
            next_particles.deformation_gradient,
            ext_accel,
            active,
            physical_deformation_gradient=next_particles.physical_deformation_gradient,
        )
        (
            grid_mass,
            grid_momentum,
            grid_internal_force,
            grid_external_force,
            scatter_order,
            scatter_keys,
            scatter_finite,
        ) = self.bucketed_p2g(
            routes_next, splat.target_shape, mass_arr, apic_payload, active
        )
        material_ok = jnp.all((~active) | (response.successful & response.admissible))
        successful = (
            routes_n.successful
            & g2p.successful
            & material_ok
            & routes_next.successful
            & scatter_finite
        )
        return FusedG2P2GResult(
            particles=next_particles,
            grid_mass=grid_mass,
            grid_momentum=grid_momentum,
            grid_internal_force=grid_internal_force,
            grid_external_force=grid_external_force,
            gather_bucket_order=gather_order,
            scatter_bucket_order=scatter_order,
            gather_block_keys=gather_keys,
            scatter_block_keys=scatter_keys,
            successful=successful,
        )


__all__ = [
    "AbstractExplicitMPMSchedule",
    "AffineMUSLMPMSchedule",
    "FusedG2P2GMPMSchedule",
    "FusedG2P2GResult",
    "MUSLMPMSchedule",
    "PostAdvectionMUSLMPMSchedule",
    "USFMPMSchedule",
    "USLMPMSchedule",
]
