#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax.ein import contract

from ..._fingerprint import canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import parse
from ._core import ParticleDiscretization
from ._moment_regularization import invert_regularized_moment_matrix
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy
from ._smoothing import AbstractSPHSmoothingKernel


FreeSurfaceDiffusionPolicy: TypeAlias = Literal[
    "disable", "one-sided-corrected", "smooth-taper"
]
ArtificialViscosityActivation: TypeAlias = Literal[
    "approaching-only", "always", "smooth-approach"
]
MomentRegularizationMode: TypeAlias = Literal["tikhonov", "cubic-ridge"]


@final
class SPHKernelNormalizationState(StrictModule):
    completeness: Array
    inverse_completeness: Array
    deficient_mask: Array


@final
class SPHFirstOrderCorrectionState(StrictModule):
    moment_matrix: Array
    correction_matrix: Array
    condition_estimate: Array
    residual_norm: Array
    successful: Array


@final
class SPHFirstOrderGradientCorrectionPlan(StrictModule, NonTrainableState):
    regularization: float = eqx.field(static=True)
    maximum_condition: float = eqx.field(static=True)
    regularization_mode: MomentRegularizationMode = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        regularization: float = 1e-10,
        maximum_condition: float = 1e10,
        regularization_mode: MomentRegularizationMode = "tikhonov",
        quality_target: float = 0.1,
    ) -> None:
        mode = parse(regularization_mode, MomentRegularizationMode, "regularization_mode")
        reg = float(regularization)
        max_cond = float(maximum_condition)
        target = float(quality_target)
        if not isfinite(reg) or reg < 0.0 or not isfinite(max_cond) or max_cond <= 1.0:
            raise ValueError("SPH correction regularization/condition are invalid.")
        if not isfinite(target) or not (0.0 < target < 1.0):
            raise ValueError("quality_target must be finite and in (0, 1).")
        self.regularization = reg
        self.maximum_condition = max_cond
        self.regularization_mode = mode
        self.quality_target = target
        payload: dict[str, object] = {
            "kind": "sph-first-order-gradient-correction",
            "regularization": regularization,
            "maximum_condition": maximum_condition,
        }
        if mode != "tikhonov":
            payload["regularization_mode"] = mode
            payload["quality_target"] = target
        self.plan_id = canonical_fingerprint(payload)


def sph_kernel_normalization(
    particles: ParticleDiscretization,
    density: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
    *,
    minimum_completeness: float = 0.2,
) -> SPHKernelNormalizationState:
    density_ = jnp.asarray(density)
    volume = particles.safe_masses / density_
    valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    weights = kernel.value(geometry.distance, smoothing_length)
    left = pairs.left_indices
    right = pairs.right_indices
    neighbors = scatter_pair_sum(
        pairs,
        volume[right] * weights,
        volume[left] * weights,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    self_value = volume * kernel.value(jnp.asarray(0.0, weights.dtype), smoothing_length)
    completeness = jnp.where(particles.active_mask, self_value + neighbors, 1.0)
    deficient = particles.active_mask & (completeness < minimum_completeness)
    inverse = 1.0 / jnp.where(deficient, 1.0, completeness)
    return SPHKernelNormalizationState(completeness, inverse, deficient)


def sph_first_order_correction(
    plan: SPHFirstOrderGradientCorrectionPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
) -> SPHFirstOrderCorrectionState:
    density_ = jnp.asarray(density)
    volume = particles.safe_masses / density_
    valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    gradient = kernel.gradient(geometry.displacement, geometry.distance, smoothing_length)
    outer = contract("ei,ej->eij", geometry.displacement, gradient)
    left = pairs.left_indices
    right = pairs.right_indices
    moment = scatter_pair_sum(
        pairs,
        -volume[right, None, None] * outer,
        -volume[left, None, None] * outer,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    dimension = particles.ambient_dimension
    eye = jnp.eye(dimension, dtype=moment.dtype)
    solve_plan = SmallLinearSolvePlan(
        dimension,
        singular_tolerance=max(plan.regularization, 1e-14),
        maximum_condition=plan.maximum_condition,
        refinement_iterations=1,
    )
    match plan.regularization_mode:
        case "tikhonov":
            regularized = moment + plan.regularization * eye[None, :, :]
            result = solve_small_linear(
                solve_plan,
                regularized,
                jnp.broadcast_to(eye, regularized.shape),
            )
            correction = result.value
            residual_norm = result.residual_norm
            condition = result.condition_estimate
            successful = jnp.where(particles.active_mask, result.successful, True)
            correction = jnp.where(successful[:, None, None], correction, eye)
        case "cubic-ridge":
            trace_floor = max(plan.regularization, 1e-12)
            inverse_result = invert_regularized_moment_matrix(
                moment,
                quality_target=plan.quality_target,
                minimum_trace_scale=trace_floor,
                minimum_unscaled_trace=trace_floor,
                solve_plan=solve_plan,
            )
            residual_norm = inverse_result.solve.residual_norm
            condition = inverse_result.solve.condition_estimate
            successful = jnp.where(particles.active_mask, inverse_result.successful, True)
            correction = jnp.where(
                (particles.active_mask & inverse_result.successful)[:, None, None],
                inverse_result.inverse,
                eye,
            )
        case _:
            assert_never(plan.regularization_mode)
    return SPHFirstOrderCorrectionState(
        moment, correction, condition, residual_norm, successful
    )


class AbstractSPHDensityDiffusionPlan(StrictModule, NonTrainableState):
    delta: eqx.AbstractVar[float]
    regularization: eqx.AbstractVar[float]
    plan_id: eqx.AbstractVar[str]


@final
class MolteniColagrossiDensityDiffusionPlan(AbstractSPHDensityDiffusionPlan):
    delta: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, delta: float = 0.1, /, *, regularization: float = 0.01) -> None:
        if delta < 0.0 or regularization <= 0.0:
            raise ValueError("Density diffusion parameters are invalid.")
        self.delta = float(delta)
        self.regularization = float(regularization)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "molteni-colagrossi-density-diffusion",
                "delta": delta,
                "regularization": regularization,
            }
        )


@final
class AntuonoDeltaSPHDiffusionPlan(AbstractSPHDensityDiffusionPlan):
    correction: SPHFirstOrderGradientCorrectionPlan
    delta: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    free_surface_policy: FreeSurfaceDiffusionPolicy = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        delta: float = 0.1,
        /,
        *,
        regularization: float = 0.01,
        correction: SPHFirstOrderGradientCorrectionPlan | None = None,
        free_surface_policy: FreeSurfaceDiffusionPolicy = "disable",
    ) -> None:
        if delta < 0.0 or regularization <= 0.0:
            raise ValueError("Density diffusion parameters are invalid.")
        free_surface_policy = parse(
            free_surface_policy, FreeSurfaceDiffusionPolicy, "free_surface_policy"
        )
        self.delta = float(delta)
        self.regularization = float(regularization)
        self.correction = (
            SPHFirstOrderGradientCorrectionPlan() if correction is None else correction
        )
        self.free_surface_policy = free_surface_policy
        self.plan_id = canonical_fingerprint(
            {
                "kind": "antuono-delta-sph-density-diffusion",
                "delta": self.delta,
                "regularization": self.regularization,
                "correction": self.correction.plan_id,
                "free_surface_policy": free_surface_policy,
            }
        )


@final
class SPHDensityDiffusionResult(StrictModule):
    rate: Array
    variance_rate: Array
    positive_variance_defect: Array
    correction_successful: Array


def _antuono_pair_gradient_correction(
    plan: AntuonoDeltaSPHDiffusionPlan,
    corrected_gradient: Array,
    correction_successful: Array,
    left: Array,
    right: Array,
    free_surface_weight: ArrayLike | None,
    /,
) -> Array:
    match plan.free_surface_policy:
        case "one-sided-corrected":
            support = correction_successful.astype(corrected_gradient.dtype)
            if free_surface_weight is not None:
                weight = jnp.clip(
                    jnp.asarray(free_surface_weight, dtype=corrected_gradient.dtype),
                    0.0,
                    1.0,
                )
                support = support * (1.0 - weight)
            s_left = support[left]
            s_right = support[right]
            s_sum = s_left + s_right
            s_max = jnp.maximum(s_left, s_right)
            safe_sum = jnp.where(s_sum > 0.0, s_sum, 1.0)
            blended = (2.0 * s_max / safe_sum)[:, None] * (
                s_left[:, None] * corrected_gradient[left]
                + s_right[:, None] * corrected_gradient[right]
            )
            return jnp.where((s_sum > 0.0)[:, None], blended, 0.0)
        case "disable" | "smooth-taper":
            return corrected_gradient[left] + corrected_gradient[right]
        case _:
            assert_never(plan.free_surface_policy)


def sph_density_diffusion_rate(
    plan: AbstractSPHDensityDiffusionPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    sound_speed: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
    *,
    free_surface_weight: ArrayLike | None = None,
) -> SPHDensityDiffusionResult:
    density_ = jnp.asarray(density)
    sound = jnp.asarray(sound_speed)
    volume = particles.safe_masses / density_
    valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    left = pairs.left_indices
    right = pairs.right_indices
    gradient = kernel.gradient(geometry.displacement, geometry.distance, smoothing_length)
    denominator = geometry.distance**2 + plan.regularization * smoothing_length**2
    base_vector = (
        2.0
        * (density_[right] - density_[left])[:, None]
        * (-geometry.displacement)
        / denominator[:, None]
    )
    correction_successful = jnp.ones((particles.capacity,), dtype=jnp.bool_)
    if isinstance(plan, AntuonoDeltaSPHDiffusionPlan):
        correction = sph_first_order_correction(
            plan.correction,
            particles,
            density_,
            pairs,
            geometry,
            valid,
            kernel,
            smoothing_length,
            execution,
        )
        raw_gradient = scatter_pair_sum(
            pairs,
            volume[right, None] * (density_[right] - density_[left])[:, None] * gradient,
            volume[left, None]
            * (density_[left] - density_[right])[:, None]
            * (-gradient),
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        corrected_gradient = contract(
            "nij,nj->ni", correction.correction_matrix, raw_gradient
        )
        pair_correction = _antuono_pair_gradient_correction(
            plan,
            corrected_gradient,
            correction.successful,
            left,
            right,
            free_surface_weight,
        )
        base_vector = base_vector - pair_correction
        correction_successful = correction.successful
    # base_vector is symmetric under i <-> j while grad_i W_ij is antisymmetric,
    # so pair_diffusion is antisymmetric and right_rate must carry the opposite sign
    # for exact discrete volume-weighted conservation sum_i V_i * rate_i == 0.
    pair_diffusion = jnp.sum(base_vector * gradient, axis=-1)
    pair_scale = 0.5 * (sound[left] + sound[right]) * smoothing_length
    left_rate = plan.delta * pair_scale * volume[right] * pair_diffusion
    right_rate = -plan.delta * pair_scale * volume[left] * pair_diffusion
    if free_surface_weight is not None and isinstance(plan, AntuonoDeltaSPHDiffusionPlan):
        weight = jnp.asarray(free_surface_weight, dtype=density_.dtype)
        match plan.free_surface_policy:
            case "disable":
                left_rate = jnp.where(weight[left] > 0.5, 0.0, left_rate)
                right_rate = jnp.where(weight[right] > 0.5, 0.0, right_rate)
            case "smooth-taper":
                left_rate = (1.0 - weight[left]) * left_rate
                right_rate = (1.0 - weight[right]) * right_rate
            case "one-sided-corrected":
                pass
            case _:
                assert_never(plan.free_surface_policy)
    rate = scatter_pair_sum(
        pairs,
        left_rate,
        right_rate,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    active = particles.active_mask
    active_count = jnp.maximum(
        jnp.sum(active, dtype=density_.dtype), jnp.asarray(1.0, dtype=density_.dtype)
    )
    mean_density = compensated_sum(density_, where=active) / active_count
    centered = jnp.where(active, density_ - mean_density, 0.0)
    variance_rate = 2.0 * compensated_sum(centered * rate, where=active)
    return SPHDensityDiffusionResult(
        rate,
        variance_rate,
        jnp.maximum(variance_rate, 0.0),
        correction_successful,
    )


@final
class MonaghanArtificialViscosityPlan(StrictModule, NonTrainableState):
    alpha: float = eqx.field(static=True)
    beta: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    activation: ArtificialViscosityActivation = eqx.field(static=True)
    smooth_sharpness: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        alpha: float,
        /,
        *,
        beta: float = 0.0,
        regularization: float = 0.01,
        activation: ArtificialViscosityActivation = "approaching-only",
        smooth_sharpness: float = 50.0,
    ) -> None:
        if alpha < 0.0 or beta < 0.0 or regularization <= 0.0:
            raise ValueError("Artificial-viscosity coefficients are invalid.")
        activation = parse(activation, ArtificialViscosityActivation, "activation")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.regularization = float(regularization)
        self.activation = activation
        self.smooth_sharpness = float(smooth_sharpness)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "monaghan-artificial-viscosity",
                "alpha": alpha,
                "beta": beta,
                "regularization": regularization,
                "activation": activation,
                "smooth_sharpness": smooth_sharpness,
            }
        )


@final
class ArtificialViscosityResult(StrictModule):
    force: Array
    pair_power: Array
    dissipation_rate: Array
    positive_power_defect: Array
    active_pairs: Array


def sph_artificial_viscosity_force(
    plan: MonaghanArtificialViscosityPlan,
    particles: ParticleDiscretization,
    density: ArrayLike,
    sound_speed: ArrayLike,
    velocity: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
) -> ArtificialViscosityResult:
    density_ = jnp.asarray(density)
    sound = jnp.asarray(sound_speed)
    velocity_ = jnp.asarray(velocity)
    left = pairs.left_indices
    right = pairs.right_indices
    velocity_difference = velocity_[left] - velocity_[right]
    radial_velocity = jnp.sum(velocity_difference * geometry.displacement, axis=-1)
    mu = (
        smoothing_length
        * radial_velocity
        / (geometry.distance**2 + plan.regularization * smoothing_length**2)
    )
    pi = (-plan.alpha * 0.5 * (sound[left] + sound[right]) * mu + plan.beta * mu**2) / (
        0.5 * (density_[left] + density_[right])
    )
    match plan.activation:
        case "approaching-only":
            activation = radial_velocity < 0.0
            weight = activation.astype(pi.dtype)
        case "always":
            activation = jnp.ones_like(radial_velocity, dtype=jnp.bool_)
            weight = jnp.ones_like(pi)
        case "smooth-approach":
            weight = jax.nn.sigmoid(-plan.smooth_sharpness * radial_velocity)
            activation = weight > 0.5
        case _:
            assert_never(plan.activation)
    physical = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    valid = physical & activation
    gradient = kernel.gradient(geometry.displacement, geometry.distance, smoothing_length)
    pair_force = (
        -(particles.safe_masses[left] * particles.safe_masses[right] * pi * weight)[
            :, None
        ]
        * gradient
    )
    pair_force = jnp.where(physical[:, None], pair_force, 0.0)
    force = scatter_pair_exchange(
        pairs,
        pair_force,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=physical,
    )
    pair_power = jnp.sum(velocity_difference * pair_force, axis=-1)
    return ArtificialViscosityResult(
        force,
        pair_power,
        -compensated_sum(pair_power, where=physical),
        compensated_sum(jnp.maximum(pair_power, 0.0), where=physical),
        jnp.sum(valid.astype(jnp.int32)),
    )


def shepard_renormalized_density(
    particles: ParticleDiscretization,
    density: ArrayLike,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    physical_pairs: ArrayLike,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: float,
    execution: ParticleExecutionPolicy,
    /,
) -> tuple[Array, Array]:
    density_ = jnp.asarray(density)
    valid = pairs.valid & jnp.asarray(physical_pairs, dtype=jnp.bool_)
    weights = kernel.value(geometry.distance, smoothing_length)
    left = pairs.left_indices
    right = pairs.right_indices
    self_weight = kernel.value(jnp.asarray(0.0, weights.dtype), smoothing_length)
    numerator = particles.safe_masses * self_weight + scatter_pair_sum(
        pairs,
        particles.safe_masses[right] * weights,
        particles.safe_masses[left] * weights,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    denominator = particles.safe_masses / density_ * self_weight + scatter_pair_sum(
        pairs,
        particles.safe_masses[right] / density_[right] * weights,
        particles.safe_masses[left] / density_[left] * weights,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    candidate = numerator / jnp.where(denominator > 0.0, denominator, 1.0)
    successful = particles.active_mask & (denominator > 0.0) & jnp.isfinite(candidate)
    return jnp.where(successful, candidate, density_), successful


__all__ = [
    "AbstractSPHDensityDiffusionPlan",
    "AntuonoDeltaSPHDiffusionPlan",
    "ArtificialViscosityResult",
    "MolteniColagrossiDensityDiffusionPlan",
    "MomentRegularizationMode",
    "MonaghanArtificialViscosityPlan",
    "SPHDensityDiffusionResult",
    "SPHFirstOrderCorrectionState",
    "SPHFirstOrderGradientCorrectionPlan",
    "SPHKernelNormalizationState",
    "shepard_renormalized_density",
    "sph_artificial_viscosity_force",
    "sph_density_diffusion_rate",
    "sph_first_order_correction",
    "sph_kernel_normalization",
]
