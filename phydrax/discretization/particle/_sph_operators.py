#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ...ein import contract
from ...typing import parse
from ._core import ParticleDiscretization
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy, ParticlePrecisionPolicy
from ._smoothing import AbstractSPHSmoothingKernel
from ._stabilization import SPHFirstOrderCorrectionState


VelocityGradientFormulation: TypeAlias = Literal["volume", "variational"]


@final
class SPHVelocityGradientState(StrictModule):
    """Single-pass SPH velocity-gradient and kinematic tensor state."""

    velocity_gradient: Array
    divergence: Array
    strain_rate: Array
    deviatoric_strain_rate: Array
    shear_rate: Array
    vorticity: Array


@final
class NonNewtonianWallShearState(StrictModule):
    """Per-particle wall proximity state for non-Newtonian tangential wall shear."""

    distance: Array
    normal: Array
    wall_velocity: Array
    fluid_velocity: Array
    apparent_viscosity: Array
    support_radius: float = eqx.field(static=True)
    minimum_distance: float = eqx.field(static=True)

    def __init__(
        self,
        distance: ArrayLike,
        normal: ArrayLike,
        wall_velocity: ArrayLike,
        fluid_velocity: ArrayLike,
        apparent_viscosity: ArrayLike,
        /,
        *,
        support_radius: float,
        minimum_distance: float = 1e-6,
    ) -> None:
        dist = jnp.asarray(distance)
        norm = jnp.asarray(normal, dtype=dist.dtype)
        wvel = jnp.asarray(wall_velocity, dtype=dist.dtype)
        fvel = jnp.asarray(fluid_velocity, dtype=dist.dtype)
        mu = jnp.asarray(apparent_viscosity, dtype=dist.dtype)
        if dist.ndim != 1:
            raise ValueError("Wall distance must have shape (particles,).")
        count = dist.shape[0]
        if norm.ndim != 2 or norm.shape[0] != count:
            raise ValueError("Wall normal must have shape (particles, dimension).")
        if wvel.shape != norm.shape or fvel.shape != norm.shape:
            raise ValueError("Wall and fluid velocities must match normal shape.")
        if mu.shape != (count,):
            raise ValueError("Wall apparent_viscosity must have shape (particles,).")
        radius = float(support_radius)
        min_dist = float(minimum_distance)
        if not isfinite(radius) or radius <= 0.0:
            raise ValueError("support_radius must be finite and positive.")
        if not isfinite(min_dist) or min_dist <= 0.0:
            raise ValueError("minimum_distance must be finite and positive.")
        self.distance = dist
        self.normal = norm
        self.wall_velocity = wvel
        self.fluid_velocity = fvel
        self.apparent_viscosity = mu
        self.support_radius = radius
        self.minimum_distance = min_dist


class SPHViscousForceResult(StrictModule):
    """Pairwise viscous force and kinetic-power evidence."""

    force: Array
    pair_force: Array
    pair_power: Array
    dissipation_rate: Array
    positive_power_defect: Array


def sph_summation_density(
    masses: ArrayLike,
    active_mask: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    /,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    """Evaluate self-inclusive SPH density from one unordered pair relation."""

    masses_ = precision.evaluation(masses)
    active = jnp.asarray(active_mask, dtype=jnp.bool_)
    valid = jnp.asarray(physical_pairs, dtype=jnp.bool_)
    pair_kernel = precision.evaluation(kernel.value(geometry.distance, smoothing_length))
    left_mass = masses_[pairs.left_indices]
    right_mass = masses_[pairs.right_indices]
    neighbor_density = scatter_pair_sum(
        pairs,
        right_mass * pair_kernel,
        left_mass * pair_kernel,
        size=int(particle_count),
        accumulation=execution.accumulation,
        valid=valid,
    )
    zero = jnp.asarray(0.0, dtype=pair_kernel.dtype)
    self_kernel = kernel.value(zero, smoothing_length)
    self_density = masses_ * self_kernel
    return precision.evaluation(jnp.where(active, self_density + neighbor_density, 0.0))


def sph_continuity_density_rate(
    masses: ArrayLike,
    velocity: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    /,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    """Evaluate the pair-once SPH continuity-density rate."""

    masses_ = precision.evaluation(masses)
    velocity_ = precision.evaluation(velocity)
    left = pairs.left_indices
    right = pairs.right_indices
    kernel_gradient = kernel.gradient(
        geometry.displacement,
        geometry.distance,
        smoothing_length,
    )
    velocity_difference = velocity_[left] - velocity_[right]
    pair_rate = jnp.sum(velocity_difference * kernel_gradient, axis=-1)
    return precision.output(
        scatter_pair_sum(
            pairs,
            masses_[right] * pair_rate,
            masses_[left] * pair_rate,
            size=int(particle_count),
            accumulation=execution.accumulation,
            valid=physical_pairs,
        )
    )


def sph_symmetric_pressure_gradient(
    masses: ArrayLike,
    density: ArrayLike,
    pressure: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    /,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> Array:
    """Return the conservative discrete pressure-potential gradient."""

    masses_ = precision.evaluation(masses)
    density_ = precision.evaluation(density)
    pressure_ = precision.evaluation(pressure)
    left = pairs.left_indices
    right = pairs.right_indices
    coefficient = (
        pressure_[left] / density_[left] ** 2 + pressure_[right] / density_[right] ** 2
    )
    kernel_gradient = kernel.gradient(
        geometry.displacement,
        geometry.distance,
        smoothing_length,
    )
    pair_gradient = (
        masses_[left, None]
        * masses_[right, None]
        * coefficient[:, None]
        * kernel_gradient
    )
    return precision.output(
        scatter_pair_exchange(
            pairs,
            precision.accumulation(pair_gradient),
            size=int(particle_count),
            accumulation=execution.accumulation,
            valid=physical_pairs,
        )
    )


def sph_morris_viscous_force(
    masses: ArrayLike,
    density: ArrayLike,
    velocity: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    kinematic_viscosity: ArrayLike,
    regularization: ArrayLike,
    /,
    *,
    particle_count: int,
    execution: ParticleExecutionPolicy,
    precision: ParticlePrecisionPolicy,
) -> SPHViscousForceResult:
    """Evaluate symmetric Morris viscosity and exact pair kinetic power."""

    masses_ = precision.evaluation(masses)
    density_ = precision.evaluation(density)
    velocity_ = precision.evaluation(velocity)
    viscosity = precision.evaluation(kinematic_viscosity)
    epsilon = precision.evaluation(regularization)
    left = pairs.left_indices
    right = pairs.right_indices
    displacement = geometry.displacement
    kernel_gradient = kernel.gradient(
        displacement,
        geometry.distance,
        smoothing_length,
    )
    radial_contraction = jnp.sum(displacement * kernel_gradient, axis=-1)
    velocity_difference = velocity_[left] - velocity_[right]
    dynamic_left = density_[left] * viscosity
    dynamic_right = density_[right] * viscosity
    denominator = (
        density_[left]
        * density_[right]
        * (geometry.distance**2 + epsilon * jnp.asarray(smoothing_length) ** 2)
    )
    scalar = (
        masses_[left]
        * masses_[right]
        * (dynamic_left + dynamic_right)
        * radial_contraction
        / denominator
    )
    pair_force = scalar[:, None] * velocity_difference
    valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    pair_force = jnp.where(valid[:, None], pair_force, 0.0)
    pair_power = jnp.where(
        valid,
        jnp.sum(velocity_difference * pair_force, axis=-1),
        0.0,
    )
    force = scatter_pair_exchange(
        pairs,
        precision.accumulation(pair_force),
        size=int(particle_count),
        accumulation=execution.accumulation,
        valid=valid,
    )
    pair_power_certified = precision.certification(pair_power)
    return SPHViscousForceResult(
        force=precision.output(force),
        pair_force=precision.output(pair_force),
        pair_power=pair_power_certified,
        dissipation_rate=-compensated_sum(pair_power_certified, where=valid),
        positive_power_defect=compensated_sum(
            jnp.maximum(pair_power_certified, 0.0), where=valid
        ),
    )


def _resolve_kernel_gradient_and_mask(
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel | None,
    smoothing_length: ArrayLike | None,
    physical_pairs: ArrayLike | None,
    kernel_gradient: ArrayLike | None,
    precision: ParticlePrecisionPolicy,
    /,
) -> tuple[Array, Array]:
    if kernel_gradient is not None:
        if kernel is not None or smoothing_length is not None:
            raise ValueError(
                "Supply either (kernel, smoothing_length) or kernel_gradient, not both."
            )
        grad_w = precision.evaluation(kernel_gradient)
        if grad_w.shape != geometry.displacement.shape:
            raise ValueError("kernel_gradient must match geometry.displacement shape.")
        base_valid = pairs.valid & geometry.valid
        valid = (
            base_valid
            if physical_pairs is None
            else base_valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
        )
        return grad_w, valid
    if kernel is None or smoothing_length is None:
        raise ValueError(
            "SPH differential operators require (kernel, smoothing_length) or kernel_gradient."
        )
    if not isinstance(kernel, AbstractSPHSmoothingKernel):
        raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
    grad_w = precision.evaluation(
        kernel.gradient(geometry.displacement, geometry.distance, smoothing_length)
    )
    if physical_pairs is None:
        support = kernel.support_radius(smoothing_length)
        valid = pairs.valid & geometry.valid & (geometry.distance < support)
    else:
        valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    return grad_w, valid


def _validated_active_density(
    density: Array,
    active: Array,
    /,
) -> Array:
    zero = jnp.asarray(0.0, dtype=density.dtype)
    one = jnp.asarray(1.0, dtype=density.dtype)
    invalid = jnp.any(
        jnp.where(active, (~jnp.isfinite(density)) | (density <= zero), False)
    )
    checked_density = eqx.error_if(
        density,
        invalid,
        "Active particle densities must be finite and positive.",
    )
    return jnp.where(active, checked_density, one)


def _vorticity_from_gradient(velocity_gradient: Array, dimension: int, /) -> Array:
    if dimension == 1:
        return jnp.zeros((velocity_gradient.shape[0],), dtype=velocity_gradient.dtype)
    if dimension == 2:
        return velocity_gradient[:, 1, 0] - velocity_gradient[:, 0, 1]
    if dimension == 3:
        return jnp.stack(
            (
                velocity_gradient[:, 2, 1] - velocity_gradient[:, 1, 2],
                velocity_gradient[:, 0, 2] - velocity_gradient[:, 2, 0],
                velocity_gradient[:, 1, 0] - velocity_gradient[:, 0, 1],
            ),
            axis=-1,
        )
    raise ValueError("SPH velocity gradient supports dimensions 1, 2, and 3.")


def _shear_rate_from_deviatoric(
    deviatoric: Array,
    active: Array,
    rate_regularization: float,
    /,
) -> Array:
    dtype = deviatoric.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    two_dd = two * jnp.sum(deviatoric * deviatoric, axis=(-2, -1))
    if rate_regularization > 0.0:
        eps = jnp.asarray(rate_regularization, dtype=dtype)
        return jnp.where(active, jnp.sqrt(two_dd + eps * eps), zero)
    positive = active & (two_dd > zero)
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, two_dd, one)), zero)


def _resolve_sph_policies(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    execution: ParticleExecutionPolicy | None,
    precision: ParticlePrecisionPolicy | None,
    /,
) -> tuple[ParticleExecutionPolicy, ParticlePrecisionPolicy]:
    if not isinstance(particles, ParticleDiscretization):
        raise TypeError("particles must be a ParticleDiscretization.")
    if not isinstance(pairs, ParticlePairRelation):
        raise TypeError("pairs must be a ParticlePairRelation.")
    if not isinstance(geometry, ParticlePairGeometry):
        raise TypeError("geometry must be a ParticlePairGeometry.")
    execution_ = ParticleExecutionPolicy() if execution is None else execution
    precision_ = ParticlePrecisionPolicy() if precision is None else precision
    if not isinstance(execution_, ParticleExecutionPolicy):
        raise TypeError("execution must be a ParticleExecutionPolicy or None.")
    if not isinstance(precision_, ParticlePrecisionPolicy):
        raise TypeError("precision must be a ParticlePrecisionPolicy or None.")
    return execution_, precision_


def _validate_gradient_correction(
    correction: SPHFirstOrderCorrectionState | None,
    formulation: VelocityGradientFormulation,
    count: int,
    dimension: int,
    /,
) -> None:
    if correction is None:
        return
    if not isinstance(correction, SPHFirstOrderCorrectionState):
        raise TypeError("correction must be an SPHFirstOrderCorrectionState or None.")
    if formulation != "volume":
        raise ValueError("First-order gradient correction requires formulation='volume'.")
    if correction.correction_matrix.shape != (count, dimension, dimension):
        raise ValueError(
            "correction_matrix must match (particles, dimension, dimension)."
        )


def sph_velocity_gradient(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    velocity: ArrayLike,
    density: ArrayLike,
    /,
    *,
    kernel: AbstractSPHSmoothingKernel | None = None,
    smoothing_length: ArrayLike | None = None,
    physical_pairs: ArrayLike | None = None,
    kernel_gradient: ArrayLike | None = None,
    correction: SPHFirstOrderCorrectionState | None = None,
    formulation: VelocityGradientFormulation = "volume",
    rate_regularization: float = 0.0,
    execution: ParticleExecutionPolicy | None = None,
    precision: ParticlePrecisionPolicy | None = None,
) -> SPHVelocityGradientState:
    """Evaluate velocity gradient and all kinematic tensors in one shared pair pass."""
    execution_, precision_ = _resolve_sph_policies(
        particles, pairs, geometry, execution, precision
    )
    formulation_ = parse(formulation, VelocityGradientFormulation, "formulation")
    reg = float(rate_regularization)
    if not isfinite(reg) or reg < 0.0:
        raise ValueError("rate_regularization must be finite and non-negative.")

    count = particles.capacity
    dimension = particles.ambient_dimension
    if dimension not in (1, 2, 3):
        raise ValueError("SPH velocity gradient supports dimensions 1, 2, and 3.")
    _validate_gradient_correction(correction, formulation_, count, dimension)
    velocity_ = precision_.evaluation(velocity)
    density_ = precision_.evaluation(density)
    if velocity_.shape != (count, dimension) or density_.shape != (count,):
        raise ValueError(
            "velocity and density shapes must match particle discretization."
        )

    grad_w, valid = _resolve_kernel_gradient_and_mask(
        pairs,
        geometry,
        kernel,
        smoothing_length,
        physical_pairs,
        kernel_gradient,
        precision_,
    )
    active = particles.active_mask
    masses_ = precision_.evaluation(particles.safe_masses)
    safe_density = _validated_active_density(density_, active)
    dtype = velocity_.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    left = pairs.left_indices
    right = pairs.right_indices
    # For pair (i, j): (v_j - v_i) otimes grad_i W_ij == (v_i - v_j) otimes grad_j W_ji.
    dv = velocity_[right] - velocity_[left]
    pair_outer = contract("ea,eb->eab", dv, grad_w)

    match formulation_:
        case "volume":
            volume = jnp.where(active, masses_ / safe_density, zero)
            raw_grad = scatter_pair_sum(
                pairs,
                precision_.accumulation(volume[right, None, None] * pair_outer),
                precision_.accumulation(volume[left, None, None] * pair_outer),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
            grad_v = precision_.evaluation(raw_grad)
            if correction is not None:
                corr = correction.correction_matrix.astype(dtype)
                grad_v = contract("nac,ncb->nab", grad_v, corr)
        case "variational":
            active_mass = jnp.where(active, masses_, zero)
            raw_grad = scatter_pair_sum(
                pairs,
                precision_.accumulation(active_mass[right, None, None] * pair_outer),
                precision_.accumulation(active_mass[left, None, None] * pair_outer),
                size=count,
                accumulation=execution_.accumulation,
                valid=valid,
            )
            grad_v = precision_.evaluation(raw_grad) / safe_density[:, None, None]
        case _:
            assert_never(formulation_)

    grad_v = jnp.where(active[:, None, None], grad_v, zero)
    divergence = jnp.trace(grad_v, axis1=-2, axis2=-1)
    half = jnp.asarray(0.5, dtype=dtype)
    strain_rate = half * (grad_v + jnp.swapaxes(grad_v, -1, -2))
    eye = jnp.eye(dimension, dtype=dtype)
    inv_dim = jnp.asarray(1.0 / dimension, dtype=dtype)
    deviatoric = strain_rate - (divergence * inv_dim)[:, None, None] * eye[None, :, :]
    shear_rate = _shear_rate_from_deviatoric(deviatoric, active, reg)
    vorticity = jnp.where(
        active if dimension < 3 else active[:, None],
        _vorticity_from_gradient(grad_v, dimension),
        zero,
    )
    return SPHVelocityGradientState(
        velocity_gradient=precision_.output(grad_v),
        divergence=precision_.output(divergence),
        strain_rate=precision_.output(strain_rate),
        deviatoric_strain_rate=precision_.output(deviatoric),
        shear_rate=precision_.output(shear_rate),
        vorticity=precision_.output(vorticity),
    )


def _wall_shear_contribution(
    wall_shear: NonNewtonianWallShearState,
    masses: Array,
    safe_density: Array,
    active: Array,
    precision: ParticlePrecisionPolicy,
    /,
) -> Array:
    dtype = safe_density.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    dist = precision.evaluation(wall_shear.distance)
    normal = precision.evaluation(wall_shear.normal)
    wall_vel = precision.evaluation(wall_shear.wall_velocity)
    fluid_vel = precision.evaluation(wall_shear.fluid_velocity)
    mu = precision.evaluation(wall_shear.apparent_viscosity)
    normal_norm_sq = jnp.sum(normal * normal, axis=-1)
    normal_valid = normal_norm_sq > zero
    unit_normal = jnp.where(
        normal_valid[:, None],
        normal / jnp.sqrt(jnp.where(normal_valid, normal_norm_sq, one))[:, None],
        zero,
    )
    rel_vel = fluid_vel - wall_vel
    tangential = rel_vel - jnp.sum(rel_vel * unit_normal, axis=-1)[:, None] * unit_normal
    radius = jnp.asarray(wall_shear.support_radius, dtype=dtype)
    min_dist = jnp.asarray(wall_shear.minimum_distance, dtype=dtype)
    inside = active & normal_valid & (dist < radius)
    q = jnp.clip(dist / radius, zero, one)
    taper = (one - q) ** 2 * (one + two * q)
    eff_dist = jnp.maximum(dist, min_dist)
    volume = jnp.where(active, masses / safe_density, zero)
    coeff = jnp.where(inside, volume * mu * taper / (eff_dist * radius), zero)
    return -coeff[:, None] * tangential


def _resolve_wall_shear_force(
    wall_shear: NonNewtonianWallShearState | None,
    wall_shear_force: ArrayLike | None,
    masses: Array,
    safe_density: Array,
    active: Array,
    count: int,
    dimension: int,
    precision: ParticlePrecisionPolicy,
    /,
) -> Array:
    if wall_shear is not None and wall_shear_force is not None:
        raise ValueError("Supply either wall_shear or wall_shear_force, not both.")
    dtype = safe_density.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if wall_shear is not None:
        if not isinstance(wall_shear, NonNewtonianWallShearState):
            raise TypeError("wall_shear must be a NonNewtonianWallShearState or None.")
        if wall_shear.normal.shape != (count, dimension):
            raise ValueError(
                "wall_shear geometry must match particle count and dimension."
            )
        return _wall_shear_contribution(
            wall_shear, masses, safe_density, active, precision
        )
    if wall_shear_force is not None:
        wall_force = precision.evaluation(wall_shear_force)
        if wall_force.shape != (count, dimension):
            raise ValueError("wall_shear_force must match (particles, dimension).")
        return jnp.where(active[:, None], wall_force, zero)
    return jnp.zeros((count, dimension), dtype=dtype)


def _sph_deviatoric_stress_pair_exchange(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    stress_tensor: ArrayLike,
    density: ArrayLike,
    /,
    *,
    kernel: AbstractSPHSmoothingKernel | None = None,
    smoothing_length: ArrayLike | None = None,
    physical_pairs: ArrayLike | None = None,
    kernel_gradient: ArrayLike | None = None,
    wall_shear: NonNewtonianWallShearState | None = None,
    wall_shear_force: ArrayLike | None = None,
    execution: ParticleExecutionPolicy | None = None,
    precision: ParticlePrecisionPolicy | None = None,
) -> tuple[Array, Array, Array, Array]:
    execution_, precision_ = _resolve_sph_policies(
        particles, pairs, geometry, execution, precision
    )
    count = particles.capacity
    dimension = particles.ambient_dimension
    stress = precision_.evaluation(stress_tensor)
    density_ = precision_.evaluation(density)
    if stress.shape != (count, dimension, dimension) or density_.shape != (count,):
        raise ValueError(
            "stress_tensor and density shapes must match particle discretization."
        )

    grad_w, valid = _resolve_kernel_gradient_and_mask(
        pairs,
        geometry,
        kernel,
        smoothing_length,
        physical_pairs,
        kernel_gradient,
        precision_,
    )
    active = particles.active_mask
    masses_ = precision_.evaluation(particles.safe_masses)
    safe_density = _validated_active_density(density_, active)
    dtype = stress.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    stress_over_rho2 = jnp.where(
        active[:, None, None],
        stress / (safe_density * safe_density)[:, None, None],
        zero,
    )
    left = pairs.left_indices
    right = pairs.right_indices
    valid = valid & active[left] & active[right]
    pair_stress = stress_over_rho2[left] + stress_over_rho2[right]
    pair_scale = masses_[left] * masses_[right]
    pair_force = pair_scale[:, None] * contract("eab,eb->ea", pair_stress, grad_w)
    pair_force = jnp.where(valid[:, None], pair_force, zero)
    fluid_force = scatter_pair_exchange(
        pairs,
        precision_.accumulation(pair_force),
        size=count,
        accumulation=execution_.accumulation,
        valid=valid,
    )
    wall_force = _resolve_wall_shear_force(
        wall_shear,
        wall_shear_force,
        masses_,
        safe_density,
        active,
        count,
        dimension,
        precision_,
    )
    total_force = precision_.evaluation(fluid_force) + wall_force
    return (
        precision_.output(total_force),
        precision_.output(pair_force),
        precision_.output(wall_force),
        valid,
    )


def sph_deviatoric_stress_divergence(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    stress_tensor: ArrayLike,
    density: ArrayLike,
    /,
    *,
    kernel: AbstractSPHSmoothingKernel | None = None,
    smoothing_length: ArrayLike | None = None,
    physical_pairs: ArrayLike | None = None,
    kernel_gradient: ArrayLike | None = None,
    wall_shear: NonNewtonianWallShearState | None = None,
    wall_shear_force: ArrayLike | None = None,
    execution: ParticleExecutionPolicy | None = None,
    precision: ParticlePrecisionPolicy | None = None,
) -> Array:
    """Compute pairwise conservative stress divergence m_i m_j (tau_i/rho_i^2 + tau_j/rho_j^2) gradW_ij."""
    force, _, _, _ = _sph_deviatoric_stress_pair_exchange(
        particles,
        pairs,
        geometry,
        stress_tensor,
        density,
        kernel=kernel,
        smoothing_length=smoothing_length,
        physical_pairs=physical_pairs,
        kernel_gradient=kernel_gradient,
        wall_shear=wall_shear,
        wall_shear_force=wall_shear_force,
        execution=execution,
        precision=precision,
    )
    return force


__all__ = [
    "NonNewtonianWallShearState",
    "SPHVelocityGradientState",
    "SPHViscousForceResult",
    "VelocityGradientFormulation",
    "sph_continuity_density_rate",
    "sph_deviatoric_stress_divergence",
    "sph_morris_viscous_force",
    "sph_summation_density",
    "sph_symmetric_pressure_gradient",
    "sph_velocity_gradient",
]
