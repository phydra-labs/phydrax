#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Total Lagrangian Material Point Method (TLMPM) with frozen reference routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._tree_math import tree_allfinite, tree_where
from ...linalg import (
    determinant_small_linear,
    GMRES,
    LinearSolvePolicy,
    SmallLinearSolvePlan,
    TolerancePolicy,
)
from ...nonlinear import (
    implicit_root_result,
    NewtonKrylov,
    NonlinearResult,
    NonlinearSystemProblem,
    NonlinearTermination,
)
from ...typing import checked
from ..splatting import ParticleGridSplatState, PreparedParticleGridSplat
from ._boundary import PrescribedGridVelocityPlan
from ._phases import advance_grid_velocity, MPMNormalizedGrid, normalize_grid_momentum
from ._schedule import (
    AbstractExplicitMPMSchedule,
    AffineMUSLMPMSchedule,
    FusedG2P2GMPMSchedule,
    PostAdvectionMUSLMPMSchedule,
    USFMPMSchedule,
    USLMPMSchedule,
)
from ._transfer import (
    _affine_route_velocity,
    _cross,
    apic_particle_kinetic_energy,
    gather_apic,
)
from ._types import MPMRunStatus
from ._velocity_transfer import (
    AbstractMPMAdvectionPlan,
    AbstractMPMVelocityTransferPlan,
    APICTransferPlan,
    apply_velocity_transfer,
    ASFLIPTransferPlan,
    FLIPTransferPlan,
    PICAdvectionPlan,
    TransferredVelocityAdvectionPlan,
)


type ExternalTLMPMAcceleration = Callable[[Array, Array, Array, Any], ArrayLike]

_STATUS_SUCCESS = int(MPMRunStatus.SUCCESS)
_STATUS_STABILITY_LIMIT = int(MPMRunStatus.STABILITY_LIMIT_EXCEEDED)
_STATUS_MATERIAL_REJECTED = int(MPMRunStatus.MATERIAL_REJECTED)
_STATUS_NONFINITE = int(MPMRunStatus.NONFINITE_STATE)
_STATUS_NONLINEAR_FAILED = int(MPMRunStatus.NONLINEAR_FAILED)


def _safe_sqrt(value: Array, /) -> Array:
    """Double-``where`` square root with zero derivative at nonpositive inputs."""
    zero = jnp.zeros((), dtype=value.dtype)
    one = jnp.ones((), dtype=value.dtype)
    positive = value > zero
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, one)), zero)


def _safe_norm(value: Array, /) -> Array:
    """AD-safe Euclidean norm that avoids ``0 / 0`` gradients at zero."""
    if value.ndim == 0:
        return _safe_sqrt(value * value)
    return _safe_sqrt(jnp.sum(value * value))


def _total_lagrangian_angular_momentum(
    position: Array,
    velocity: Array,
    deformation_gradient: Array,
    affine_velocity: Array,
    mass: Array,
    routes_ref: ParticleGridSplatState,
    active: Array,
    *,
    include_affine: bool,
) -> Array:
    """Total spatial angular momentum (orbital + reference-mapped affine spin)."""
    dimension = position.shape[-1]
    orbital = _cross(position, mass[:, None] * velocity, dimension)
    orbital_mask = active[..., None] if dimension == 3 else active
    total = compensated_sum(jnp.where(orbital_mask, orbital, 0.0), axis=0)
    if not include_affine:
        return total
    current_offsets = ein.contract(
        "pij,prj->pri", deformation_gradient, routes_ref.route_offsets
    )
    affine_route_vel = _affine_route_velocity(affine_velocity, routes_ref.route_offsets)
    route_momentum = (
        mass[:, None, None] * routes_ref.stencil.weights[..., None] * affine_route_vel
    )
    valid_mask = (active[:, None] & routes_ref.stencil.valid).reshape(
        routes_ref.stencil.valid.shape + (1,) * (dimension == 3)
    )
    spin = compensated_sum(
        jnp.where(
            valid_mask,
            _cross(current_offsets, route_momentum, dimension),
            0.0,
        ),
        axis=(0, 1),
    )
    return total + spin


def singular_value_cfl(
    deformation_gradient: ArrayLike,
    wave_speed: ArrayLike,
    minimum_spacing: ArrayLike,
    cfl_number: ArrayLike,
    active: ArrayLike,
    /,
) -> tuple[Array, Array]:
    """Compute exact singular-value CFL ``cfl * h_min * min_p(sigma_min(F_p) / c_p)``.

    Uses exact batched singular values rather than ``Re(lambda(F))``, remaining
    strictly positive and exact under arbitrary rigid rotations (including 90°
    and 180° rotations where ``Re(lambda(F)) <= 0``).
    """
    F = jnp.asarray(deformation_gradient)
    speed = jnp.asarray(wave_speed, dtype=F.dtype)
    active_mask = jnp.asarray(active, dtype=jnp.bool_)
    if F.ndim != 3 or F.shape[-1] != F.shape[-2]:
        raise ValueError("deformation_gradient must have shape (particles, d, d).")
    dimension = F.shape[-1]
    identity = jnp.broadcast_to(jnp.eye(dimension, dtype=F.dtype), F.shape)
    finite_F = jnp.all(jnp.isfinite(F), axis=(-2, -1))
    safe_F = jnp.where((active_mask & finite_F)[:, None, None], F, identity)
    singular_values = jnp.linalg.svd(safe_F, compute_uv=False)
    sigma_min = jnp.min(singular_values, axis=-1)
    sigma_min = jnp.where(active_mask & finite_F, sigma_min, jnp.inf)
    minimum_sigma = jnp.min(sigma_min, initial=jnp.inf)
    positive_speed = active_mask & jnp.isfinite(speed) & (speed > 0.0)
    safe_speed = jnp.where(positive_speed, speed, jnp.ones((), dtype=F.dtype))
    ratios = jnp.where(positive_speed, sigma_min / safe_speed, jnp.inf)
    dt_cfl = (
        jnp.asarray(cfl_number, dtype=F.dtype)
        * jnp.asarray(minimum_spacing, dtype=F.dtype)
        * jnp.min(ratios, initial=jnp.inf)
    )
    return dt_cfl, minimum_sigma


def _build_tlmpm_route_payload(
    routes_ref: ParticleGridSplatState,
    mass: Array,
    velocity: Array,
    affine_velocity: Array,
    reference_volume: Array,
    first_piola: Array | None,
    external_acceleration: Array,
    active: Array,
    /,
    *,
    include_affine: bool,
) -> Array:
    """Assemble reference-configuration route momentum and optional forces."""
    weights = routes_ref.stencil.weights
    if include_affine:
        route_vel = velocity[:, None, :] + _affine_route_velocity(
            affine_velocity, routes_ref.route_offsets
        )
    else:
        route_vel = jnp.broadcast_to(velocity[:, None, :], routes_ref.route_offsets.shape)
    route_momentum = weights[..., None] * mass[:, None, None] * route_vel
    external_force = (
        weights[..., None] * mass[:, None, None] * external_acceleration[:, None, :]
    )
    mask = active[:, None, None] & routes_ref.stencil.valid[..., None]
    if first_piola is None:
        channels = jnp.concatenate((route_momentum, external_force), axis=-1)
    else:
        internal_force = -reference_volume[:, None, None] * ein.contract(
            "pij,prj->pri", first_piola, routes_ref.weight_gradients
        )
        channels = jnp.concatenate(
            (route_momentum, internal_force, external_force), axis=-1
        )
    return jnp.where(mask, channels, jnp.zeros((), dtype=velocity.dtype))


@final
class TotalLagrangianMPMState(StrictModule):
    """Dynamic particle state for Total Lagrangian MPM."""

    position: Array
    velocity: Array
    deformation_gradient: Array
    affine_velocity: Array
    first_piola: Array
    reference_energy_density: Array
    maximum_wave_speed: Array
    material_state: Array
    time: Array
    accepted_step: Array
    last_status: Array


@final
class TotalLagrangianConservationLedger(StrictModule):
    """Exact linear/angular momentum and energy balance diagnostics for one step."""

    linear_momentum_before: Array
    linear_momentum_after: Array
    linear_momentum_defect: Array
    angular_momentum_before: Array
    angular_momentum_after: Array
    angular_momentum_defect: Array
    kinetic_energy_before: Array
    kinetic_energy_after: Array
    strain_energy_before: Array
    strain_energy_after: Array
    total_energy_before: Array
    total_energy_after: Array
    external_work: Array
    boundary_work: Array
    energy_balance_defect: Array


@final
class TotalLagrangianMPMStepResult(StrictModule):
    """Result of one explicit or implicit Total Lagrangian MPM step."""

    candidate_state: TotalLagrangianMPMState
    accepted_state: TotalLagrangianMPMState
    grid_velocity_before: Array
    grid_velocity_after: Array
    internal_force: Array
    external_force: Array
    cfl_step_limit: Array
    minimum_singular_value: Array
    minimum_jacobian: Array
    ledger: TotalLagrangianConservationLedger
    nonlinear_result: NonlinearResult | None
    successful: Array
    suggested_step: Array


@final
class TotalLagrangianMPMPlan(StrictModule, NonTrainableState):
    """Configuration plan for Total Lagrangian MPM (TLMPM)."""

    transfer: AbstractMPMVelocityTransferPlan
    advection: AbstractMPMAdvectionPlan
    schedule: AbstractExplicitMPMSchedule
    acoustic_cfl: float = eqx.field(static=True)
    advective_cfl: float = eqx.field(static=True)
    force_cfl: float = eqx.field(static=True)
    mass_tolerance_factor: float = eqx.field(static=True)
    enforce_cfl: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        transfer: AbstractMPMVelocityTransferPlan | None = None,
        /,
        *,
        advection: AbstractMPMAdvectionPlan | None = None,
        schedule: AbstractExplicitMPMSchedule | None = None,
        acoustic_cfl: float = 0.4,
        advective_cfl: float = 0.4,
        force_cfl: float = 0.25,
        mass_tolerance_factor: float = 32.0,
        enforce_cfl: bool = True,
    ) -> None:
        transfer_ = APICTransferPlan() if transfer is None else transfer
        if not isinstance(transfer_, AbstractMPMVelocityTransferPlan):
            raise TypeError("transfer must be AbstractMPMVelocityTransferPlan or None.")
        if advection is None:
            uses_pic_default = isinstance(transfer_, FLIPTransferPlan) or (
                isinstance(transfer_, ASFLIPTransferPlan)
                and transfer_.decoupled_pic_advection
            )
            advection_ = (
                PICAdvectionPlan()
                if uses_pic_default
                else TransferredVelocityAdvectionPlan()
            )
        else:
            advection_ = advection
        if not isinstance(advection_, AbstractMPMAdvectionPlan):
            raise TypeError("advection must be AbstractMPMAdvectionPlan or None.")
        if (
            isinstance(transfer_, ASFLIPTransferPlan)
            and transfer_.decoupled_pic_advection
            and not isinstance(advection_, PICAdvectionPlan)
        ):
            raise ValueError(
                "ASFLIPTransferPlan with decoupled_pic_advection=True requires "
                "PICAdvectionPlan (or advection=None); set "
                "decoupled_pic_advection=False to use another advection plan."
            )
        schedule_ = USLMPMSchedule() if schedule is None else schedule
        if not isinstance(schedule_, AbstractExplicitMPMSchedule):
            raise TypeError("schedule must be AbstractExplicitMPMSchedule or None.")
        if isinstance(schedule_, (PostAdvectionMUSLMPMSchedule, FusedG2P2GMPMSchedule)):
            raise ValueError(
                "Total Lagrangian MPM uses frozen reference routes and does not "
                "support post-advection or fused G2P2G schedules; use USL, USF, "
                "MUSL, or AffineMUSL."
            )
        values = tuple(
            float(value)
            for value in (
                acoustic_cfl,
                advective_cfl,
                force_cfl,
                mass_tolerance_factor,
            )
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("TLMPM CFL and mass-tolerance factors must be positive.")
        enforce = bool(enforce_cfl)
        self.transfer = transfer_
        self.advection = advection_
        self.schedule = schedule_
        self.acoustic_cfl = values[0]
        self.advective_cfl = values[1]
        self.force_cfl = values[2]
        self.mass_tolerance_factor = values[3]
        self.enforce_cfl = enforce
        self.plan_id = canonical_fingerprint(
            {
                "kind": "total-lagrangian-mpm-plan",
                "transfer": transfer_.plan_id,
                "advection": advection_.plan_id,
                "schedule": schedule_.schedule_id,
                "acoustic_cfl": values[0],
                "advective_cfl": values[1],
                "force_cfl": values[2],
                "mass_tolerance_factor": values[3],
                "enforce_cfl": enforce,
            }
        )

    def prepare(
        self,
        splat: PreparedParticleGridSplat,
        material: Any,
        reference_positions: ArrayLike,
        reference_volume: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        boundary: PrescribedGridVelocityPlan | None = None,
        external_acceleration: ExternalTLMPMAcceleration | None = None,
        external_acceleration_id: str | None = None,
    ) -> PreparedTotalLagrangianMPM:
        """Freeze reference routes and nodal masses at ``t = 0``."""
        return PreparedTotalLagrangianMPM(
            self,
            splat,
            material,
            reference_positions,
            reference_volume,
            active_mask=active_mask,
            boundary=boundary,
            external_acceleration=external_acceleration,
            external_acceleration_id=external_acceleration_id,
        )


@final
class PreparedTotalLagrangianResidual(StrictModule, NonTrainableState):
    """Pure backward-Euler nodal velocity residual on frozen TLMPM reference routes."""

    prepared: PreparedTotalLagrangianMPM
    state: TotalLagrangianMPMState
    step_size: Array
    parameters: Any
    external_acceleration: Array
    external_force: Array
    grid_velocity_before: Array
    initial_velocity: Array
    preparation_ok: Array

    def evaluate(self, grid_velocity: Array, /) -> tuple[Array, Array]:
        """Evaluate ``m_I (v_I - v_I^n) - dt * (f_I^int(v) + f_I^ext)`` and validity."""
        prepared = self.prepared
        dimension = prepared.dimension
        expected = prepared.splat.target_shape + (dimension,)
        if grid_velocity.shape != expected:
            raise ValueError(f"TLMPM residual grid_velocity must have shape {expected}.")
        dtype = grid_velocity.dtype
        active = prepared.active
        gathered = gather_apic(
            prepared.routes_ref,
            grid_velocity.reshape((-1, dimension)),
            active,
            (
                prepared.plan.transfer.maximum_condition
                if np.isfinite(prepared.plan.transfer.maximum_condition)
                else 1.0e30
            ),
        )
        identity = jnp.broadcast_to(
            jnp.eye(dimension, dtype=dtype),
            self.state.deformation_gradient.shape,
        )
        candidate_F = jnp.where(
            active[:, None, None],
            self.state.deformation_gradient + self.step_size * gathered.velocity_gradient,
            identity,
        )
        response, tangent_ok = prepared._evaluate_material(
            candidate_F,
            self.state.material_state,
            self.parameters,
            self.state.time + self.step_size,
            self.step_size,
            require_tangent=True,
        )
        internal_force, scatter_ok = prepared._scatter_internal_force(
            response.first_piola
        )
        force = internal_force + self.external_force
        residual = (
            prepared.grid_mass[..., None] * (grid_velocity - self.grid_velocity_before)
            - self.step_size * force
        )
        residual = jnp.where(prepared.grid_active[..., None], residual, grid_velocity)
        if prepared.boundary is not None:
            prescribed = prepared.boundary.values.astype(dtype)
            residual = jnp.where(
                prepared.boundary.mask, grid_velocity - prescribed, residual
            )
        material_ok = jnp.all((~active) | (response.successful & response.admissible))
        valid = (
            self.preparation_ok
            & gathered.successful
            & scatter_ok
            & material_ok
            & tangent_ok
            & jnp.all(jnp.isfinite(residual))
        )
        return residual, valid

    def __call__(
        self, grid_velocity: Array, arguments: object = None, /
    ) -> tuple[Array, Array]:
        del arguments
        return self.evaluate(grid_velocity)

    def residual_jvp(self, grid_velocity: Array, direction: Array, /) -> Array:
        """Exact matrix-free directional derivative of the TLMPM residual."""
        return jax.jvp(
            lambda value: self.evaluate(value)[0],
            (grid_velocity,),
            (direction,),
        )[1]


def _validate_tlmpm_preparation_inputs(
    splat: PreparedParticleGridSplat,
    material: Any,
    boundary: PrescribedGridVelocityPlan | None,
    external_acceleration: ExternalTLMPMAcceleration | None,
    external_acceleration_id: str | None,
    /,
) -> int:
    """Validate static preparation contracts for Total Lagrangian MPM."""
    from ...equations import AbstractMPMConstitutivePlan

    if not isinstance(material, AbstractMPMConstitutivePlan):
        raise TypeError("material must be an AbstractMPMConstitutivePlan.")
    if not splat.materialized_target:
        raise ValueError("Total Lagrangian MPM requires a materialized splat grid.")
    dimension = splat.ambient_dimension
    if dimension not in (1, 2, 3) or material.dimension != dimension:
        raise ValueError(
            "TLMPM splat and constitutive material dimensions must agree (1, 2, or 3)."
        )
    if boundary is not None:
        if not isinstance(boundary, PrescribedGridVelocityPlan):
            raise TypeError("boundary must be PrescribedGridVelocityPlan or None.")
        expected_mask = splat.target_shape + (dimension,)
        if boundary.mask.shape != expected_mask:
            raise ValueError(
                f"boundary mask must have shape {expected_mask}; got {boundary.mask.shape}."
            )
    if external_acceleration is not None and not callable(external_acceleration):
        raise TypeError("external_acceleration must be callable or None.")
    if external_acceleration is None and external_acceleration_id is not None:
        raise ValueError("external_acceleration_id requires external_acceleration.")
    if external_acceleration is not None and not external_acceleration_id:
        raise ValueError("external_acceleration requires a non-empty stable ID.")
    return dimension


@final
class PreparedTotalLagrangianMPM(StrictModule, NonTrainableState):
    """Prepared Total Lagrangian MPM runtime with frozen reference routes and mass."""

    plan: TotalLagrangianMPMPlan
    splat: PreparedParticleGridSplat
    material: Any
    boundary: PrescribedGridVelocityPlan | None
    external_acceleration: ExternalTLMPMAcceleration | None
    external_acceleration_id: str | None = eqx.field(static=True)
    reference_positions: Array
    reference_volume: Array
    mass: Array
    reference_density: Array
    active: Array
    routes_ref: ParticleGridSplatState
    grid_mass: Array
    grid_active: Array
    mass_tolerance: Array
    minimum_spacing: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: TotalLagrangianMPMPlan,
        splat: PreparedParticleGridSplat,
        material: Any,
        reference_positions: ArrayLike,
        reference_volume: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        boundary: PrescribedGridVelocityPlan | None = None,
        external_acceleration: ExternalTLMPMAcceleration | None = None,
        external_acceleration_id: str | None = None,
    ) -> None:
        dimension = _validate_tlmpm_preparation_inputs(
            splat,
            material,
            boundary,
            external_acceleration,
            external_acceleration_id,
        )
        particles = splat.physical_particles()
        dtype = particles.safe_masses.dtype
        ref_pos = jnp.asarray(reference_positions, dtype=dtype)
        ref_vol = jnp.asarray(reference_volume, dtype=dtype)
        capacity = splat.source_capacity
        if ref_pos.shape != (capacity, dimension):
            raise ValueError(
                f"reference_positions must have shape {(capacity, dimension)}."
            )
        if ref_vol.shape != (capacity,):
            raise ValueError(f"reference_volume must have shape {(capacity,)}.")
        active = splat.source_active_mask
        if active_mask is not None:
            runtime_active = jnp.asarray(active_mask, dtype=jnp.bool_)
            if runtime_active.shape != (capacity,):
                raise ValueError(f"active_mask must have shape {(capacity,)}.")
            active = active & runtime_active
        active_host = np.asarray(active, dtype=np.bool_)
        ref_vol_host = np.asarray(ref_vol, dtype=np.float64)
        if np.any(active_host & (~np.isfinite(ref_vol_host) | (ref_vol_host <= 0.0))):
            raise ValueError(
                "Active TLMPM reference_volume values must be finite and positive."
            )
        ref_pos = jnp.where(active[:, None], ref_pos, 0.0)
        ref_vol = jnp.where(active, ref_vol, 0.0)
        mass = jnp.where(active, particles.safe_masses.astype(dtype), 0.0)
        density = mass / jnp.where(active, ref_vol, 1.0)

        routes_ref = splat.build(ref_pos, active_mask=active)
        if not bool(np.asarray(routes_ref.successful)):
            raise ValueError(
                "Reference TLMPM positions failed splat geometry, support, or boundary checks."
            )
        mass_deposit = splat.deposit_content(routes_ref, mass)
        if not bool(np.asarray(mass_deposit.successful)):
            raise ValueError("Reference TLMPM nodal mass deposition failed.")
        grid_mass = mass_deposit.content
        normalized = normalize_grid_momentum(
            grid_mass,
            jnp.zeros(splat.target_shape + (dimension,), dtype=dtype),
            mass_tolerance_factor=plan.mass_tolerance_factor,
        )
        spacings = [
            float(np.min(np.diff(np.asarray(coords, dtype=np.float64))))
            for coords in splat.layout.coordinates_by_axis
        ]
        min_spacing = min(spacings)
        self.plan = plan
        self.splat = splat
        self.material = material
        self.boundary = boundary
        self.external_acceleration = external_acceleration
        self.external_acceleration_id = external_acceleration_id
        self.reference_positions = ref_pos
        self.reference_volume = ref_vol
        self.mass = mass
        self.reference_density = density
        self.active = active
        self.routes_ref = routes_ref
        self.grid_mass = grid_mass
        self.grid_active = normalized.active
        self.mass_tolerance = normalized.mass_tolerance
        self.minimum_spacing = min_spacing
        self.dimension = dimension
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-total-lagrangian-mpm",
                "plan": plan.plan_id,
                "splat": splat.prepared_id,
                "material": material.plan_id,
                "boundary": None if boundary is None else boundary.plan_id,
                "external_acceleration": external_acceleration_id,
                "reference_positions": array_tree_fingerprint(np.asarray(ref_pos)),
                "reference_volume": array_tree_fingerprint(np.asarray(ref_vol)),
            }
        )

    def _evaluate_material(
        self,
        deformation_gradient: Array,
        committed_state: Array,
        parameters: Any,
        time: Array,
        step_size: Array,
        /,
        *,
        require_tangent: bool = False,
    ) -> tuple[Any, Array]:
        from ...equations import AbstractImplicitMPMConstitutivePlan

        if require_tangent and isinstance(
            self.material, AbstractImplicitMPMConstitutivePlan
        ):
            linearized = self.material.evaluate_linearized(
                deformation_gradient,
                committed_state,
                self.reference_density,
                parameters,
                time,
                step_size,
            )
            tangent_ok = jnp.all((~self.active) | linearized.tangent_successful)
            return linearized.response, tangent_ok
        response = self.material.evaluate(
            deformation_gradient,
            committed_state,
            self.reference_density,
            parameters,
            time,
            step_size,
        )
        return response, jnp.asarray(True)

    def _external_acceleration(
        self,
        time: Array,
        position: Array,
        velocity: Array,
        external_arguments: Any,
        /,
    ) -> tuple[Array, Array]:
        dtype = position.dtype
        if self.external_acceleration is None:
            return jnp.zeros_like(position), jnp.asarray(True)
        raw = jnp.asarray(
            self.external_acceleration(time, position, velocity, external_arguments),
            dtype=dtype,
        )
        acceleration = jnp.broadcast_to(raw, position.shape)
        finite = jnp.all(
            jnp.where(self.active[:, None], jnp.isfinite(acceleration), True)
        )
        safe_accel = jnp.where(
            self.active[:, None] & jnp.isfinite(acceleration),
            acceleration,
            jnp.zeros((), dtype=dtype),
        )
        return safe_accel, finite

    def _scatter_internal_force(self, first_piola: Array, /) -> tuple[Array, Array]:
        internal_route = -self.reference_volume[:, None, None] * ein.contract(
            "pij,prj->pri", first_piola, self.routes_ref.weight_gradients
        )
        mask = self.active[:, None, None] & self.routes_ref.stencil.valid[..., None]
        payload = jnp.where(mask, internal_route, jnp.zeros((), dtype=first_piola.dtype))
        scattered = self.splat.scatter_route_payload(self.routes_ref, payload)
        return scattered.values, scattered.successful

    def _step_cfl_limit(
        self,
        deformation_gradient: Array,
        wave_speed: Array,
        particle_velocity: Array,
        maximum_grid_acceleration: Array,
        /,
    ) -> tuple[Array, Array]:
        """Combine singular-value acoustic, advective, and force CFL step bounds."""
        dtype = deformation_gradient.dtype
        acoustic_limit, min_sigma = self.singular_value_cfl(
            deformation_gradient, wave_speed
        )
        zero = jnp.zeros((), dtype=dtype)
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        infinite = jnp.asarray(jnp.inf, dtype=dtype)
        spacing = jnp.asarray(self.minimum_spacing, dtype=dtype)
        vel_sq = jnp.sum(particle_velocity * particle_velocity, axis=-1)
        max_speed = jnp.max(
            jnp.where(self.active, _safe_sqrt(vel_sq), zero), initial=zero
        )
        advective_limit = jnp.where(
            max_speed > zero,
            jnp.asarray(self.plan.advective_cfl, dtype=dtype)
            * spacing
            / jnp.maximum(max_speed, tiny),
            infinite,
        )
        force_limit = jnp.where(
            maximum_grid_acceleration > zero,
            jnp.asarray(self.plan.force_cfl, dtype=dtype)
            * _safe_sqrt(spacing / jnp.maximum(maximum_grid_acceleration, tiny)),
            infinite,
        )
        cfl_limit = jnp.minimum(acoustic_limit, jnp.minimum(advective_limit, force_limit))
        return cfl_limit, min_sigma

    def _boundary_torque(self, delta_velocity: Array, /) -> Array:
        """Compute nodal boundary impulse torque ``sum_I X_I x (m_I Delta v_I)``."""
        dim = self.dimension
        dtype = delta_velocity.dtype
        if dim == 1:
            return jnp.zeros((), dtype=dtype)
        axes = tuple(
            coords.astype(dtype) for coords in self.splat.layout.coordinates_by_axis
        )
        mesh = jnp.meshgrid(*axes, indexing="ij")
        coords_flat = jnp.stack(mesh, axis=-1).reshape((-1, dim))
        nodal_impulse = (self.grid_mass[..., None] * delta_velocity).reshape((-1, dim))
        return compensated_sum(_cross(coords_flat, nodal_impulse, dim), axis=0)

    def singular_value_cfl(
        self,
        deformation_gradient: ArrayLike,
        wave_speed: ArrayLike,
        /,
    ) -> tuple[Array, Array]:
        """Compute exact singular-value acoustic CFL limit and ``min sigma_min(F)``."""
        return singular_value_cfl(
            deformation_gradient,
            wave_speed,
            self.minimum_spacing,
            self.plan.acoustic_cfl,
            self.active,
        )

    def initialize_state(
        self,
        parameters: Any,
        /,
        *,
        position: ArrayLike | None = None,
        velocity: ArrayLike | None = None,
        deformation_gradient: ArrayLike | None = None,
        affine_velocity: ArrayLike | None = None,
        time: ArrayLike = 0.0,
    ) -> TotalLagrangianMPMState:
        """Create a consistent initial TLMPM state evaluated on reference routes."""
        dtype = self.reference_positions.dtype
        capacity = self.splat.source_capacity
        dim = self.dimension
        pos = (
            self.reference_positions
            if position is None
            else jnp.asarray(position, dtype=dtype)
        )
        vel = (
            jnp.zeros((capacity, dim), dtype=dtype)
            if velocity is None
            else jnp.asarray(velocity, dtype=dtype)
        )
        identity = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), (capacity, dim, dim))
        F = (
            identity
            if deformation_gradient is None
            else jnp.asarray(deformation_gradient, dtype=dtype)
        )
        affine = (
            jnp.zeros((capacity, dim, dim), dtype=dtype)
            if affine_velocity is None
            else jnp.asarray(affine_velocity, dtype=dtype)
        )
        if pos.shape != (capacity, dim) or vel.shape != (capacity, dim):
            raise ValueError(f"position and velocity must have shape {(capacity, dim)}.")
        if F.shape != (capacity, dim, dim) or affine.shape != (capacity, dim, dim):
            raise ValueError(
                f"deformation_gradient and affine_velocity must have shape {(capacity, dim, dim)}."
            )
        pos = jnp.where(self.active[:, None], pos, 0.0)
        vel = jnp.where(self.active[:, None], vel, 0.0)
        F = jnp.where(self.active[:, None, None], F, identity)
        affine = jnp.where(self.active[:, None, None], affine, 0.0)
        t0 = jnp.asarray(time, dtype=dtype).reshape(())
        history0 = self.material.initialize_state((capacity,), dtype)
        response, _ = self._evaluate_material(
            F, history0, parameters, t0, jnp.zeros((), dtype=dtype)
        )
        return TotalLagrangianMPMState(
            position=pos,
            velocity=vel,
            deformation_gradient=F,
            affine_velocity=affine,
            first_piola=response.first_piola,
            reference_energy_density=response.reference_energy_density,
            maximum_wave_speed=response.maximum_wave_speed,
            material_state=response.trial_state,
            time=t0,
            accepted_step=jnp.asarray(0, dtype=jnp.int32),
            last_status=jnp.asarray(_STATUS_SUCCESS, dtype=jnp.int32),
        )

    def _conservation_ledger(
        self,
        before: TotalLagrangianMPMState,
        after: TotalLagrangianMPMState,
        grid_vel_before: Array,
        grid_vel_after: Array,
        external_acceleration: Array,
        external_force: Array,
        boundary_impulse: Array,
        boundary_torque: Array,
        boundary_work: Array,
        dt: Array,
        /,
    ) -> TotalLagrangianConservationLedger:
        include_affine = self.plan.transfer.requires_affine_state
        dim = self.dimension
        dtype = before.position.dtype
        zero = jnp.zeros((), dtype=dtype)
        p_before = compensated_sum(
            jnp.where(self.active[:, None], self.mass[:, None] * before.velocity, zero),
            axis=0,
        )
        p_after = compensated_sum(
            jnp.where(self.active[:, None], self.mass[:, None] * after.velocity, zero),
            axis=0,
        )
        ext_impulse = dt * compensated_sum(external_force.reshape((-1, dim)), axis=0)
        p_defect = _safe_norm(p_after - p_before - ext_impulse - boundary_impulse)
        L_before = _total_lagrangian_angular_momentum(
            before.position,
            before.velocity,
            before.deformation_gradient,
            before.affine_velocity,
            self.mass,
            self.routes_ref,
            self.active,
            include_affine=include_affine,
        )
        L_after = _total_lagrangian_angular_momentum(
            after.position,
            after.velocity,
            after.deformation_gradient,
            after.affine_velocity,
            self.mass,
            self.routes_ref,
            self.active,
            include_affine=include_affine,
        )
        torque_mask = self.active[..., None] if dim == 3 else self.active
        ext_torque = dt * compensated_sum(
            jnp.where(
                torque_mask,
                _cross(
                    before.position,
                    self.mass[:, None] * external_acceleration,
                    dim,
                ),
                zero,
            ),
            axis=0,
        )
        L_defect = _safe_norm(L_after - L_before - ext_torque - boundary_torque)
        if include_affine:
            ke_before = apic_particle_kinetic_energy(
                self.mass,
                before.velocity,
                before.affine_velocity,
                self.routes_ref.second_moments,
                self.active,
            )
            ke_after = apic_particle_kinetic_energy(
                self.mass,
                after.velocity,
                after.affine_velocity,
                self.routes_ref.second_moments,
                self.active,
            )
        else:
            ke_before = compensated_sum(
                jnp.where(
                    self.active,
                    0.5 * self.mass * jnp.sum(before.velocity**2, axis=-1),
                    0.0,
                )
            )
            ke_after = compensated_sum(
                jnp.where(
                    self.active,
                    0.5 * self.mass * jnp.sum(after.velocity**2, axis=-1),
                    0.0,
                )
            )
        se_before = compensated_sum(
            jnp.where(
                self.active,
                self.reference_volume * before.reference_energy_density,
                0.0,
            )
        )
        se_after = compensated_sum(
            jnp.where(
                self.active,
                self.reference_volume * after.reference_energy_density,
                0.0,
            )
        )
        total_before = ke_before + se_before
        total_after = ke_after + se_after
        midpoint_grid_vel = 0.5 * (grid_vel_before + grid_vel_after)
        ext_work = dt * compensated_sum(
            jnp.sum(midpoint_grid_vel * external_force, axis=-1).reshape((-1,))
        )
        energy_defect = (total_after - total_before) - (ext_work + boundary_work)
        return TotalLagrangianConservationLedger(
            linear_momentum_before=p_before,
            linear_momentum_after=p_after,
            linear_momentum_defect=p_defect,
            angular_momentum_before=L_before,
            angular_momentum_after=L_after,
            angular_momentum_defect=L_defect,
            kinetic_energy_before=ke_before,
            kinetic_energy_after=ke_after,
            strain_energy_before=se_before,
            strain_energy_after=se_after,
            total_energy_before=total_before,
            total_energy_after=total_after,
            external_work=ext_work,
            boundary_work=boundary_work,
            energy_balance_defect=energy_defect,
        )

    def _p2g_reference(
        self,
        state: TotalLagrangianMPMState,
        external_accel: Array,
        /,
        *,
        include_internal_force: bool = True,
    ) -> tuple[Array, Array, Array, Array, Array]:
        dim = self.dimension
        payload = _build_tlmpm_route_payload(
            self.routes_ref,
            self.mass,
            state.velocity,
            state.affine_velocity,
            self.reference_volume,
            state.first_piola if include_internal_force else None,
            external_accel,
            self.active,
            include_affine=self.plan.transfer.requires_affine_state,
        )
        scattered = self.splat.scatter_route_payload(self.routes_ref, payload)
        momentum = scattered.values[..., :dim]
        if include_internal_force:
            internal_force = scattered.values[..., dim : 2 * dim]
            external_force = scattered.values[..., 2 * dim :]
        else:
            internal_force = jnp.zeros_like(momentum)
            external_force = scattered.values[..., dim : 2 * dim]
        denom = jnp.where(self.grid_active, self.grid_mass, 1.0)
        vel_before = jnp.where(
            self.grid_active[..., None], momentum / denom[..., None], 0.0
        )
        return vel_before, momentum, internal_force, external_force, scattered.successful

    def _apply_usf_schedule(
        self,
        state: TotalLagrangianMPMState,
        vel_before: Array,
        dt: Array,
        parameters: Any,
        identity: Array,
        /,
    ) -> tuple[Array, Any, Array, Array, Array]:
        dim = self.dimension
        vel_usf = vel_before
        boundary_ok = jnp.asarray(True)
        if self.boundary is not None:
            b_usf = self.boundary.apply(vel_usf, self.grid_mass, dt)
            vel_usf = b_usf.velocity
            boundary_ok = b_usf.successful
        pre_gather = gather_apic(
            self.routes_ref,
            vel_usf.reshape((-1, dim)),
            self.active,
            (
                self.plan.transfer.maximum_condition
                if np.isfinite(self.plan.transfer.maximum_condition)
                else 1.0e30
            ),
        )
        usf_deformation = jnp.where(
            self.active[:, None, None],
            state.deformation_gradient + dt * pre_gather.velocity_gradient,
            identity,
        )
        usf_response, _ = self._evaluate_material(
            usf_deformation,
            state.material_state,
            parameters,
            state.time + dt,
            dt,
        )
        internal_force, scatter_ok = self._scatter_internal_force(
            usf_response.first_piola
        )
        return (
            usf_deformation,
            usf_response,
            internal_force,
            pre_gather.successful & scatter_ok,
            boundary_ok,
        )

    def _apply_musl_schedule(
        self,
        transferred: Any,
        dt: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        dim = self.dimension
        affine_second = isinstance(self.plan.schedule, AffineMUSLMPMSchedule)
        zero_accel = jnp.zeros_like(transferred.velocity)
        second_payload = _build_tlmpm_route_payload(
            self.routes_ref,
            self.mass,
            transferred.velocity,
            transferred.affine_velocity,
            self.reference_volume,
            None,
            zero_accel,
            self.active,
            include_affine=affine_second,
        )
        second_scatter = self.splat.scatter_route_payload(self.routes_ref, second_payload)
        denom = jnp.where(self.grid_active, self.grid_mass, 1.0)
        second_vel = jnp.where(
            self.grid_active[..., None],
            second_scatter.values[..., :dim] / denom[..., None],
            0.0,
        )
        boundary_ok = jnp.asarray(True)
        if self.boundary is not None:
            b2 = self.boundary.apply(second_vel, self.grid_mass, dt)
            second_vel = b2.velocity
            boundary_ok = b2.successful
        second_gather = gather_apic(
            self.routes_ref,
            second_vel.reshape((-1, dim)),
            self.active,
            (
                self.plan.transfer.maximum_condition
                if np.isfinite(self.plan.transfer.maximum_condition)
                else 1.0e30
            ),
        )
        return (
            second_gather.velocity_gradient,
            second_scatter.successful & second_gather.successful,
            boundary_ok,
        )

    @checked
    def step(
        self,
        state: TotalLagrangianMPMState,
        step_size: ArrayLike,
        parameters: Any,
        /,
        *,
        external_arguments: Any = None,
    ) -> TotalLagrangianMPMStepResult:
        """Advance one explicit TLMPM step using frozen reference routes and masses."""
        dtype = state.position.dtype
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        dim = self.dimension
        identity = jnp.broadcast_to(
            jnp.eye(dim, dtype=dtype), state.deformation_gradient.shape
        )
        ext_accel, ext_ok = self._external_acceleration(
            state.time, state.position, state.velocity, external_arguments
        )
        is_usf = isinstance(self.plan.schedule, USFMPMSchedule)
        vel_before, momentum, internal_force, external_force, scatter_ok = (
            self._p2g_reference(state, ext_accel, include_internal_force=not is_usf)
        )
        schedule_ok = jnp.asarray(True)
        boundary_ok = jnp.asarray(True)
        usf_deformation: Array | None = None
        usf_response: Any = None
        if is_usf:
            (
                usf_deformation,
                usf_response,
                internal_force,
                schedule_ok,
                usf_boundary_ok,
            ) = self._apply_usf_schedule(state, vel_before, dt, parameters, identity)
            boundary_ok = boundary_ok & usf_boundary_ok

        normalized = MPMNormalizedGrid(
            self.grid_mass, momentum, vel_before, self.grid_active, self.mass_tolerance
        )
        advanced = advance_grid_velocity(normalized, internal_force, external_force, dt)
        grid_after = advanced.velocity
        boundary_impulse = jnp.zeros((dim,), dtype=dtype)
        boundary_torque = (
            jnp.zeros((3,), dtype=dtype) if dim == 3 else jnp.zeros((), dtype=dtype)
        )
        boundary_work = jnp.asarray(0.0, dtype=dtype)
        if self.boundary is not None:
            b_res = self.boundary.apply(grid_after, self.grid_mass, dt)
            delta_v = b_res.velocity - grid_after
            grid_after = b_res.velocity
            boundary_impulse = b_res.impulse
            boundary_torque = self._boundary_torque(delta_v)
            boundary_work = b_res.work
            boundary_ok = boundary_ok & b_res.successful

        transferred = apply_velocity_transfer(
            self.plan.transfer,
            self.plan.advection,
            self.routes_ref,
            vel_before,
            grid_after,
            state.velocity,
            self.active,
        )
        kinematic_grad = transferred.velocity_gradient
        if self.plan.schedule.second_momentum_extrapolation:
            kinematic_grad, musl_ok, musl_boundary_ok = self._apply_musl_schedule(
                transferred, dt
            )
            schedule_ok = schedule_ok & musl_ok
            boundary_ok = boundary_ok & musl_boundary_ok

        if usf_deformation is not None and usf_response is not None:
            next_F = usf_deformation
            response = usf_response
        else:
            next_F = jnp.where(
                self.active[:, None, None],
                state.deformation_gradient + dt * kinematic_grad,
                identity,
            )
            response, _ = self._evaluate_material(
                next_F, state.material_state, parameters, state.time + dt, dt
            )

        next_position = jnp.where(
            self.active[:, None],
            state.position + dt * transferred.advection_velocity,
            0.0,
        )
        cfl_limit, min_sigma = self._step_cfl_limit(
            next_F,
            response.maximum_wave_speed,
            transferred.velocity,
            advanced.maximum_acceleration,
        )
        det_F = determinant_small_linear(SmallLinearSolvePlan(dim), next_F)
        min_jacobian = jnp.min(jnp.where(self.active, det_F, jnp.inf), initial=jnp.inf)
        stable = (dt <= cfl_limit) if self.plan.enforce_cfl else jnp.asarray(True)
        material_ok = jnp.all(
            (~self.active) | (response.successful & response.admissible)
        )
        finite_dt = jnp.isfinite(dt) & (dt > 0.0)
        kinematic_ok = (min_sigma > 0.0) & (min_jacobian > 0.0)
        candidate = TotalLagrangianMPMState(
            position=next_position,
            velocity=transferred.velocity,
            deformation_gradient=next_F,
            affine_velocity=transferred.affine_velocity,
            first_piola=response.first_piola,
            reference_energy_density=response.reference_energy_density,
            maximum_wave_speed=response.maximum_wave_speed,
            material_state=response.trial_state,
            time=state.time + dt,
            accepted_step=state.accepted_step + jnp.asarray(1, dtype=jnp.int32),
            last_status=jnp.asarray(_STATUS_SUCCESS, dtype=jnp.int32),
        )
        ledger = self._conservation_ledger(
            state,
            candidate,
            vel_before,
            grid_after,
            ext_accel,
            external_force,
            boundary_impulse,
            boundary_torque,
            boundary_work,
            dt,
        )
        successful = (
            finite_dt
            & ext_ok
            & scatter_ok
            & schedule_ok
            & boundary_ok
            & transferred.successful
            & material_ok
            & kinematic_ok
            & stable
            & tree_allfinite(candidate)
        )
        failed_status = jnp.where(
            ~stable,
            jnp.asarray(_STATUS_STABILITY_LIMIT, dtype=jnp.int32),
            jnp.where(
                ~material_ok | ~kinematic_ok,
                jnp.asarray(_STATUS_MATERIAL_REJECTED, dtype=jnp.int32),
                jnp.asarray(_STATUS_NONFINITE, dtype=jnp.int32),
            ),
        )
        candidate = eqx.tree_at(
            lambda s: s.last_status,
            candidate,
            jnp.where(
                successful,
                jnp.asarray(_STATUS_SUCCESS, dtype=jnp.int32),
                failed_status,
            ),
        )
        accepted = tree_where(successful, candidate, state)
        suggested = jnp.minimum(cfl_limit, jnp.where(successful, dt, 0.5 * dt))
        return TotalLagrangianMPMStepResult(
            candidate_state=candidate,
            accepted_state=accepted,
            grid_velocity_before=vel_before,
            grid_velocity_after=grid_after,
            internal_force=internal_force,
            external_force=external_force,
            cfl_step_limit=cfl_limit,
            minimum_singular_value=min_sigma,
            minimum_jacobian=min_jacobian,
            ledger=ledger,
            nonlinear_result=None,
            successful=successful,
            suggested_step=suggested,
        )

    def prepare_residual(
        self,
        state: TotalLagrangianMPMState,
        step_size: ArrayLike,
        parameters: Any,
        /,
        *,
        external_arguments: Any = None,
    ) -> PreparedTotalLagrangianResidual:
        """Prepare the pure backward-Euler TLMPM residual on frozen reference routes."""
        dtype = state.position.dtype
        dt = jnp.asarray(step_size, dtype=dtype).reshape(())
        ext_accel, ext_ok = self._external_acceleration(
            state.time, state.position, state.velocity, external_arguments
        )
        vel_before, _, _, external_force, scatter_ok = self._p2g_reference(
            state, ext_accel, include_internal_force=False
        )
        initial_guess = vel_before
        boundary_init_ok = jnp.asarray(True)
        if self.boundary is not None:
            b_init = self.boundary.apply(initial_guess, self.grid_mass, dt)
            initial_guess = b_init.velocity
            boundary_init_ok = b_init.successful
        return PreparedTotalLagrangianResidual(
            prepared=self,
            state=state,
            step_size=dt,
            parameters=parameters,
            external_acceleration=ext_accel,
            external_force=external_force,
            grid_velocity_before=vel_before,
            initial_velocity=initial_guess,
            preparation_ok=ext_ok & scatter_ok & boundary_init_ok,
        )

    @staticmethod
    def _resolve_implicit_solver(
        method: Any, termination: NonlinearTermination | None, /
    ) -> tuple[NewtonKrylov, NonlinearTermination]:
        if method is None:
            nonlinear_method = NewtonKrylov(
                linear_policy=LinearSolvePolicy(
                    GMRES(restart=64),
                    tolerance=TolerancePolicy(
                        relative=1.0e-9,
                        absolute=1.0e-11,
                        max_steps=512,
                    ),
                )
            )
            termination_policy = (
                NonlinearTermination(maximum_steps=25, maximum_linear_iterations=512)
                if termination is None
                else termination
            )
        elif isinstance(method, NewtonKrylov):
            nonlinear_method = method
            termination_policy = (
                NonlinearTermination(maximum_steps=25, maximum_linear_iterations=512)
                if termination is None
                else termination
            )
        else:
            from ...solver import ImplicitMPMMethodPlan

            if not isinstance(method, ImplicitMPMMethodPlan):
                raise TypeError(
                    "method must be ImplicitMPMMethodPlan, NewtonKrylov, or None."
                )
            nonlinear_method = method.nonlinear_method
            termination_policy = (
                method.termination if termination is None else termination
            )
        if not isinstance(termination_policy, NonlinearTermination):
            raise TypeError("termination must be NonlinearTermination or None.")
        return nonlinear_method, termination_policy

    @checked
    def implicit_step(
        self,
        state: TotalLagrangianMPMState,
        step_size: ArrayLike,
        parameters: Any,
        /,
        *,
        method: Any = None,
        termination: NonlinearTermination | None = None,
        external_arguments: Any = None,
    ) -> TotalLagrangianMPMStepResult:
        """Advance one implicit backward-Euler TLMPM step via Newton-Krylov."""
        nonlinear_method, termination_policy = self._resolve_implicit_solver(
            method, termination
        )

        prepared_res = self.prepare_residual(
            state, step_size, parameters, external_arguments=external_arguments
        )
        dt = prepared_res.step_size
        dim = self.dimension
        dtype = state.position.dtype
        identity = jnp.broadcast_to(
            jnp.eye(dim, dtype=dtype), state.deformation_gradient.shape
        )
        problem = NonlinearSystemProblem(
            prepared_res,
            has_aux=True,
            validity=lambda current, value, auxiliary, args: auxiliary,
            problem_id="total-lagrangian-mpm-grid-velocity",
        )
        nonlinear = implicit_root_result(
            problem,
            prepared_res.initial_velocity,
            method=nonlinear_method,
            termination=termination_policy,
        )
        grid_after = nonlinear.state
        transferred = apply_velocity_transfer(
            self.plan.transfer,
            self.plan.advection,
            self.routes_ref,
            prepared_res.grid_velocity_before,
            grid_after,
            state.velocity,
            self.active,
        )
        next_F = jnp.where(
            self.active[:, None, None],
            state.deformation_gradient + dt * transferred.velocity_gradient,
            identity,
        )
        response, tangent_ok = self._evaluate_material(
            next_F,
            state.material_state,
            parameters,
            state.time + dt,
            dt,
            require_tangent=True,
        )
        internal_force, internal_scatter_ok = self._scatter_internal_force(
            response.first_piola
        )
        next_position = jnp.where(
            self.active[:, None],
            state.position + dt * transferred.advection_velocity,
            0.0,
        )
        safe_mass = jnp.where(self.grid_active, self.grid_mass, 1.0)
        grid_accel = jnp.where(
            self.grid_active[..., None],
            (internal_force + prepared_res.external_force) / safe_mass[..., None],
            0.0,
        )
        max_accel = jnp.max(
            jnp.where(
                self.grid_active,
                _safe_sqrt(jnp.sum(grid_accel * grid_accel, axis=-1)),
                jnp.zeros((), dtype=dtype),
            ),
            initial=jnp.zeros((), dtype=dtype),
        )
        cfl_limit, min_sigma = self._step_cfl_limit(
            next_F, response.maximum_wave_speed, transferred.velocity, max_accel
        )
        det_F = determinant_small_linear(SmallLinearSolvePlan(dim), next_F)
        min_jacobian = jnp.min(jnp.where(self.active, det_F, jnp.inf), initial=jnp.inf)
        boundary_impulse = jnp.zeros((dim,), dtype=dtype)
        boundary_torque = (
            jnp.zeros((3,), dtype=dtype) if dim == 3 else jnp.zeros((), dtype=dtype)
        )
        boundary_work = jnp.asarray(0.0, dtype=dtype)
        if self.boundary is not None:
            free_vel = prepared_res.grid_velocity_before + dt * grid_accel
            delta_v = jnp.where(self.boundary.mask, grid_after - free_vel, 0.0)
            boundary_impulse = compensated_sum(
                (self.grid_mass[..., None] * delta_v).reshape((-1, dim)), axis=0
            )
            boundary_torque = self._boundary_torque(delta_v)
            boundary_work = compensated_sum(
                (
                    0.5
                    * self.grid_mass
                    * (
                        jnp.sum(grid_after * grid_after, axis=-1)
                        - jnp.sum(free_vel * free_vel, axis=-1)
                    )
                    * jnp.any(self.boundary.mask, axis=-1)
                ).reshape((-1,))
            )
        candidate = TotalLagrangianMPMState(
            position=next_position,
            velocity=transferred.velocity,
            deformation_gradient=next_F,
            affine_velocity=transferred.affine_velocity,
            first_piola=response.first_piola,
            reference_energy_density=response.reference_energy_density,
            maximum_wave_speed=response.maximum_wave_speed,
            material_state=response.trial_state,
            time=state.time + dt,
            accepted_step=state.accepted_step + jnp.asarray(1, dtype=jnp.int32),
            last_status=jnp.asarray(_STATUS_SUCCESS, dtype=jnp.int32),
        )
        ledger = self._conservation_ledger(
            state,
            candidate,
            prepared_res.grid_velocity_before,
            grid_after,
            prepared_res.external_acceleration,
            prepared_res.external_force,
            boundary_impulse,
            boundary_torque,
            boundary_work,
            dt,
        )
        material_ok = jnp.all(
            (~self.active) | (response.successful & response.admissible)
        )
        kinematic_ok = (min_sigma > 0.0) & (min_jacobian > 0.0)
        finite_dt = jnp.isfinite(dt) & (dt > 0.0)
        successful = (
            finite_dt
            & prepared_res.preparation_ok
            & internal_scatter_ok
            & nonlinear.successful
            & transferred.successful
            & material_ok
            & tangent_ok
            & kinematic_ok
            & tree_allfinite(candidate)
        )
        failed_status = jnp.where(
            ~nonlinear.successful,
            jnp.asarray(_STATUS_NONLINEAR_FAILED, dtype=jnp.int32),
            jnp.where(
                ~material_ok | ~kinematic_ok,
                jnp.asarray(_STATUS_MATERIAL_REJECTED, dtype=jnp.int32),
                jnp.asarray(_STATUS_NONFINITE, dtype=jnp.int32),
            ),
        )
        candidate = eqx.tree_at(
            lambda s: s.last_status,
            candidate,
            jnp.where(
                successful,
                jnp.asarray(_STATUS_SUCCESS, dtype=jnp.int32),
                failed_status,
            ),
        )
        accepted = tree_where(successful, candidate, state)
        suggested = jnp.where(successful, dt, 0.5 * dt)
        return TotalLagrangianMPMStepResult(
            candidate_state=candidate,
            accepted_state=accepted,
            grid_velocity_before=prepared_res.grid_velocity_before,
            grid_velocity_after=grid_after,
            internal_force=internal_force,
            external_force=prepared_res.external_force,
            cfl_step_limit=cfl_limit,
            minimum_singular_value=min_sigma,
            minimum_jacobian=min_jacobian,
            ledger=ledger,
            nonlinear_result=nonlinear,
            successful=successful,
            suggested_step=suggested,
        )


__all__ = [
    "ExternalTLMPMAcceleration",
    "PreparedTotalLagrangianMPM",
    "PreparedTotalLagrangianResidual",
    "TotalLagrangianConservationLedger",
    "TotalLagrangianMPMPlan",
    "TotalLagrangianMPMState",
    "TotalLagrangianMPMStepResult",
    "singular_value_cfl",
]
