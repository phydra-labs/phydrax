#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite, log
from typing import assert_never, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import (
    DenseLinearOperator,
    determinant_small_linear,
    OperatorProperties,
    SmallLinearSolvePlan,
    solve_small_linear,
)
from ...linalg.eigen import Eigenproblem, self_adjoint_spectrum
from ...typing import parse
from ._adaptive_h_root import (
    AdaptiveHRootPlan,
    AdaptiveSmoothingWeightMode,
    solve_adaptive_h_root,
)
from ._core import ParticleDiscretization
from ._moment_regularization import regularize_moment_matrix_cubic
from ._pairwise import (
    ParticlePairGeometry,
    ParticlePairRelation,
    scatter_pair_exchange,
    scatter_pair_sum,
)
from ._precision import ParticleExecutionPolicy
from ._smoothing import AbstractSPHSmoothingKernel


_SELF_ADJOINT_PROPERTIES = OperatorProperties(
    self_adjoint=True,
    evidence={"self_adjoint": "construction"},
)


@final
class AlgebraicSmoothingLengthPlan(StrictModule, NonTrainableState):
    """Algebraic smoothing-length map for mass-density or number-density weights."""

    eta: float = eqx.field(static=True)
    minimum_h: float = eqx.field(static=True)
    maximum_h: float = eqx.field(static=True)
    weight_mode: AdaptiveSmoothingWeightMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        eta: float,
        minimum_h: float,
        maximum_h: float,
        /,
        *,
        weight_mode: AdaptiveSmoothingWeightMode = "mass-density",
    ) -> None:
        eta_ = float(eta)
        minimum = float(minimum_h)
        maximum = float(maximum_h)
        mode = parse(weight_mode, AdaptiveSmoothingWeightMode, "weight_mode")
        if (
            not isfinite(eta_)
            or eta_ <= 0.0
            or not isfinite(minimum)
            or minimum <= 0.0
            or not isfinite(maximum)
            or maximum < minimum
        ):
            raise ValueError("Adaptive smoothing-length parameters are invalid.")
        self.eta = eta_
        self.minimum_h = minimum
        self.maximum_h = maximum
        self.weight_mode = mode
        payload: dict[str, object] = {
            "kind": "algebraic-smoothing-length",
            "eta": eta_,
            "minimum_h": minimum,
            "maximum_h": maximum,
        }
        if mode != "mass-density":
            payload["weight_mode"] = mode
        self.plan_id = canonical_fingerprint(payload)

    def evaluate(
        self,
        particles: ParticleDiscretization,
        density: ArrayLike,
        /,
        *,
        number_density: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        density_ = jnp.asarray(density)
        dtype = density_.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inv_dim = one / jnp.asarray(particles.ambient_dimension, dtype=dtype)
        eta = jnp.asarray(self.eta, dtype=dtype)
        match self.weight_mode:
            case "mass-density":
                safe_rho = jnp.where(density_ > zero, density_, one)
                raw = eta * (particles.safe_masses.astype(dtype) / safe_rho) ** inv_dim
            case "number-density-unequal-mass":
                num_ = (
                    density_
                    if number_density is None
                    else jnp.asarray(number_density, dtype=dtype)
                )
                safe_num = jnp.where(num_ > zero, num_, one)
                raw = eta * safe_num ** (-inv_dim)
            case unknown:
                assert_never(unknown)
        bounded = jnp.clip(
            raw,
            jnp.asarray(self.minimum_h, dtype=dtype),
            jnp.asarray(self.maximum_h, dtype=dtype),
        )
        return bounded, particles.active_mask & (bounded != raw)


@final
class CoupledSummationSmoothingLengthPlan(StrictModule, NonTrainableState):
    """Coupled iterative smoothing-length plan for equal or unequal particle masses."""

    eta: float = eqx.field(static=True)
    minimum_h: float = eqx.field(static=True)
    maximum_h: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    relaxation: float = eqx.field(static=True)
    weight_mode: AdaptiveSmoothingWeightMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        eta: float,
        minimum_h: float,
        maximum_h: float,
        /,
        *,
        maximum_iterations: int = 20,
        tolerance: float = 1e-8,
        relaxation: float = 0.7,
        weight_mode: AdaptiveSmoothingWeightMode = "mass-density",
    ) -> None:
        if isinstance(maximum_iterations, bool) or not isinstance(
            maximum_iterations, int
        ):
            raise ValueError("maximum_iterations must be a positive integer.")
        eta_ = float(eta)
        min_h = float(minimum_h)
        max_h = float(maximum_h)
        tol = float(tolerance)
        relax = float(relaxation)
        mode = parse(weight_mode, AdaptiveSmoothingWeightMode, "weight_mode")
        if (
            not isfinite(eta_)
            or eta_ <= 0.0
            or not isfinite(min_h)
            or min_h <= 0.0
            or not isfinite(max_h)
            or max_h < min_h
        ):
            raise ValueError("Coupled smoothing-length bounds are invalid.")
        if (
            maximum_iterations <= 0
            or not isfinite(tol)
            or tol <= 0.0
            or not isfinite(relax)
            or not 0.0 < relax <= 1.0
        ):
            raise ValueError("Coupled smoothing solve parameters are invalid.")
        self.eta = eta_
        self.minimum_h = min_h
        self.maximum_h = max_h
        self.maximum_iterations = maximum_iterations
        self.tolerance = tol
        self.relaxation = relax
        self.weight_mode = mode
        payload: dict[str, object] = {
            "kind": "coupled-summation-smoothing-length",
            "eta": eta,
            "minimum_h": minimum_h,
            "maximum_h": maximum_h,
            "maximum_iterations": maximum_iterations,
            "tolerance": tolerance,
            "relaxation": relaxation,
        }
        if mode != "mass-density":
            payload["weight_mode"] = mode
        self.plan_id = canonical_fingerprint(payload)

    def evaluate(
        self,
        particles: ParticleDiscretization,
        density: ArrayLike,
        /,
        *,
        number_density: ArrayLike | None = None,
    ) -> tuple[Array, Array]:
        density_ = jnp.asarray(density)
        dtype = density_.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        inv_dim = one / jnp.asarray(particles.ambient_dimension, dtype=dtype)
        eta = jnp.asarray(self.eta, dtype=dtype)
        match self.weight_mode:
            case "mass-density":
                safe_rho = jnp.where(density_ > zero, density_, one)
                raw = eta * (particles.safe_masses.astype(dtype) / safe_rho) ** inv_dim
            case "number-density-unequal-mass":
                num_ = (
                    density_
                    if number_density is None
                    else jnp.asarray(number_density, dtype=dtype)
                )
                safe_num = jnp.where(num_ > zero, num_, one)
                raw = eta * safe_num ** (-inv_dim)
            case unknown:
                assert_never(unknown)
        bounded = jnp.clip(
            raw,
            jnp.asarray(self.minimum_h, dtype=dtype),
            jnp.asarray(self.maximum_h, dtype=dtype),
        )
        return bounded, particles.active_mask & (bounded != raw)


@final
class AdaptiveSmoothingLengthState(StrictModule):
    """Per-particle adaptive smoothing state including two-kernel grad-h factors."""

    smoothing_length: Array
    density: Array
    omega: Array
    residual: Array
    iterations: Array
    converged: Array
    bound_active: Array
    number_density: Array
    omega_tilde: Array
    zeta: Array
    weight_mode: AdaptiveSmoothingWeightMode = eqx.field(static=True)


def variable_h_density(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Evaluate self-inclusive gather mass density rho_i = sum_j m_j W(r_ij, h_i)."""
    h = jnp.asarray(smoothing_length)
    dtype = h.dtype
    left = pairs.left_indices
    right = pairs.right_indices
    active = particles.active_mask
    valid = (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < kernel.support_factor * jnp.maximum(h[left], h[right]))
    )
    left_weight = kernel.value(geometry.distance, h[left])
    right_weight = kernel.value(geometry.distance, h[right])
    masses = particles.safe_masses.astype(dtype)
    density = scatter_pair_sum(
        pairs,
        masses[right] * left_weight,
        masses[left] * right_weight,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    self_weight = kernel.value(jnp.zeros_like(h), h)
    zero = jnp.asarray(0.0, dtype=dtype)
    return jnp.where(
        active,
        density + masses * self_weight,
        zero,
    )


def variable_h_number_density(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    smoothing_length: ArrayLike,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Evaluate self-inclusive gather number density n_i = sum_j W(r_ij, h_i)."""
    h = jnp.asarray(smoothing_length)
    dtype = h.dtype
    left = pairs.left_indices
    right = pairs.right_indices
    active = particles.active_mask
    valid = (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < kernel.support_factor * jnp.maximum(h[left], h[right]))
    )
    left_weight = kernel.value(geometry.distance, h[left])
    right_weight = kernel.value(geometry.distance, h[right])
    number_density = scatter_pair_sum(
        pairs,
        left_weight,
        right_weight,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )
    self_weight = kernel.value(jnp.zeros_like(h), h)
    zero = jnp.asarray(0.0, dtype=dtype)
    return jnp.where(active, number_density + self_weight, zero)


def _compute_grad_h_factors(
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    h: Array,
    rho: Array,
    number_density: Array,
    execution: ParticleExecutionPolicy,
    /,
) -> tuple[Array, Array, Array]:
    """Compute exact (omega, omega_tilde, zeta) variational grad-h factors."""
    dtype = h.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    dim = jnp.asarray(particles.ambient_dimension, dtype=dtype)
    active = particles.active_mask
    left = pairs.left_indices
    right = pairs.right_indices
    valid = (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < kernel.support_factor * jnp.maximum(h[left], h[right]))
    )
    derivative_left = kernel.smoothing_length_derivative(geometry.distance, h[left])
    derivative_right = kernel.smoothing_length_derivative(geometry.distance, h[right])
    self_derivative = kernel.smoothing_length_derivative(jnp.zeros_like(h), h)
    masses = particles.safe_masses.astype(dtype)

    drho_dh = (
        scatter_pair_sum(
            pairs,
            masses[right] * derivative_left,
            masses[left] * derivative_right,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        + masses * self_derivative
    )
    dn_dh = (
        scatter_pair_sum(
            pairs,
            derivative_left,
            derivative_right,
            size=particles.capacity,
            accumulation=execution.accumulation,
            valid=valid,
        )
        + self_derivative
    )
    safe_rho = jnp.where(active & (rho > zero), rho, one)
    safe_n = jnp.where(active & (number_density > zero), number_density, one)
    omega = jnp.where(active, one + (h / (dim * safe_rho)) * drho_dh, one)
    omega_tilde = jnp.where(active, one + (h / (dim * safe_n)) * dn_dh, one)
    zeta = jnp.where(active, -(h / (dim * safe_n)) * drho_dh, zero)
    return omega, omega_tilde, zeta


def _solve_coupled_root_state(
    root_plan: AdaptiveHRootPlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    h0: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Solve coupled adaptive smoothing lengths via safeguarded Newton-bisection."""
    dtype = h0.dtype
    active = particles.active_mask
    eta = jnp.asarray(root_plan.eta, dtype=dtype)
    dim = jnp.asarray(root_plan.dimension, dtype=dtype)
    masses = particles.safe_masses.astype(dtype)

    def active_density(current_h: Array) -> Array:
        raw = variable_h_density(particles, pairs, geometry, kernel, current_h, execution)
        inactive_target = masses * (eta / current_h) ** dim
        return jnp.where(active, raw, inactive_target)

    def active_number_density(current_h: Array) -> Array:
        raw = variable_h_number_density(
            particles, pairs, geometry, kernel, current_h, execution
        )
        inactive_target = (eta / current_h) ** dim
        return jnp.where(active, raw, inactive_target)

    root = solve_adaptive_h_root(
        root_plan,
        masses,
        active_density,
        h0,
        number_density_function=active_number_density,
    )
    h = root.smoothing_length
    rho = variable_h_density(particles, pairs, geometry, kernel, h, execution)
    num = variable_h_number_density(particles, pairs, geometry, kernel, h, execution)
    bound = active & root.bound_active
    return h, rho, num, root.residual, root.iterations, root.converged, bound


def _solve_coupled_summation_state(
    plan: CoupledSummationSmoothingLengthPlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    h0: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    match plan.weight_mode:
        case "mass-density":
            relax = jnp.asarray(plan.relaxation, dtype=h0.dtype)
            one_minus = jnp.asarray(1.0 - plan.relaxation, dtype=h0.dtype)
            zero = jnp.asarray(0.0, dtype=h0.dtype)

            def body(
                _: Array, carry: tuple[Array, Array, Array]
            ) -> tuple[Array, Array, Array]:
                current_h, _, step_count = carry
                current_rho = variable_h_density(
                    particles, pairs, geometry, kernel, current_h, execution
                )
                target, _ = plan.evaluate(particles, current_rho)
                next_h = one_minus * current_h + relax * target
                step_residual = jnp.max(
                    jnp.where(particles.active_mask, jnp.abs(next_h - current_h), zero)
                )
                return (
                    next_h,
                    step_residual,
                    step_count + jnp.asarray(1, dtype=jnp.int32),
                )

            h, residual, iterations = jax.lax.fori_loop(
                0,
                plan.maximum_iterations,
                body,
                (
                    h0,
                    jnp.asarray(jnp.inf, dtype=h0.dtype),
                    jnp.asarray(0, dtype=jnp.int32),
                ),
            )
            rho = variable_h_density(particles, pairs, geometry, kernel, h, execution)
            num = variable_h_number_density(
                particles, pairs, geometry, kernel, h, execution
            )
            converged = residual <= jnp.asarray(plan.tolerance, dtype=h.dtype)
            bound = particles.active_mask & (
                (h <= plan.minimum_h) | (h >= plan.maximum_h)
            )
            return h, rho, num, residual, iterations, converged, bound
        case "number-density-unequal-mass":
            root_plan = AdaptiveHRootPlan(
                plan.eta,
                particles.ambient_dimension,
                plan.minimum_h,
                plan.maximum_h,
                tolerance=plan.tolerance,
                maximum_iterations=plan.maximum_iterations,
                weight_mode=plan.weight_mode,
            )
            return _solve_coupled_root_state(
                root_plan, particles, pairs, geometry, kernel, execution, h0
            )
        case unknown:
            assert_never(unknown)


def _solve_algebraic_state(
    plan: AlgebraicSmoothingLengthPlan,
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    density: ArrayLike | None,
    number_density: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    match plan.weight_mode:
        case "mass-density":
            if density is None:
                raise ValueError("Algebraic smoothing length requires density.")
            rho = jnp.asarray(density)
            h, bound = plan.evaluate(particles, rho)
            num = (
                variable_h_number_density(
                    particles, pairs, geometry, kernel, h, execution
                )
                if number_density is None
                else jnp.asarray(number_density, dtype=h.dtype)
            )
        case "number-density-unequal-mass":
            if number_density is None and density is None:
                raise ValueError(
                    "Algebraic number-density smoothing length requires "
                    "number_density or density."
                )
            num = jnp.asarray(density if number_density is None else number_density)
            h, bound = plan.evaluate(particles, num, number_density=num)
            rho = (
                variable_h_density(particles, pairs, geometry, kernel, h, execution)
                if density is None
                else jnp.asarray(density, dtype=h.dtype)
            )
        case unknown:
            assert_never(unknown)
    residual = jnp.zeros((), dtype=h.dtype)
    iterations = jnp.zeros((), dtype=jnp.int32)
    converged = jnp.asarray(True, dtype=jnp.bool_)
    return h, rho, num, residual, iterations, converged, bound


def adaptive_smoothing_state(
    plan: (
        AlgebraicSmoothingLengthPlan
        | CoupledSummationSmoothingLengthPlan
        | AdaptiveHRootPlan
    ),
    particles: ParticleDiscretization,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
    *,
    density: ArrayLike | None = None,
    number_density: ArrayLike | None = None,
    initial_h: ArrayLike | None = None,
) -> AdaptiveSmoothingLengthState:
    """Evaluate adaptive smoothing lengths and exact grad-h factors."""
    coord_dtype = jnp.dtype(particles.plan.coordinate_dtype)
    default_h0 = jnp.full(
        (particles.capacity,),
        0.5 * (plan.minimum_h + plan.maximum_h),
        dtype=coord_dtype,
    )
    h0 = default_h0 if initial_h is None else jnp.asarray(initial_h)

    if isinstance(plan, AdaptiveHRootPlan):
        if plan.dimension != particles.ambient_dimension:
            raise ValueError(
                "AdaptiveHRootPlan dimension must match particle ambient dimension."
            )
        h, rho, num, residual, iterations, converged, bound = _solve_coupled_root_state(
            plan, particles, pairs, geometry, kernel, execution, h0
        )
    elif isinstance(plan, CoupledSummationSmoothingLengthPlan):
        h, rho, num, residual, iterations, converged, bound = (
            _solve_coupled_summation_state(
                plan, particles, pairs, geometry, kernel, execution, h0
            )
        )
    elif isinstance(plan, AlgebraicSmoothingLengthPlan):
        h, rho, num, residual, iterations, converged, bound = _solve_algebraic_state(
            plan, particles, pairs, geometry, kernel, execution, density, number_density
        )
    else:
        raise TypeError(
            "plan must be an AlgebraicSmoothingLengthPlan, "
            "CoupledSummationSmoothingLengthPlan, or AdaptiveHRootPlan."
        )

    omega, omega_tilde, zeta = _compute_grad_h_factors(
        particles, pairs, geometry, kernel, h, rho, num, execution
    )
    return AdaptiveSmoothingLengthState(
        h,
        rho,
        omega,
        residual,
        iterations,
        converged,
        bound,
        num,
        omega_tilde,
        zeta,
        plan.weight_mode,
    )


def variable_h_pressure_gradient(
    particles: ParticleDiscretization,
    density: ArrayLike,
    pressure: ArrayLike,
    adaptive: AdaptiveSmoothingLengthState,
    pairs: ParticlePairRelation,
    geometry: ParticlePairGeometry,
    kernel: AbstractSPHSmoothingKernel,
    execution: ParticleExecutionPolicy,
    /,
) -> Array:
    """Evaluate exact variational variable-h pressure gradient for both weight modes."""
    density_ = jnp.asarray(density)
    dtype = density_.dtype
    pressure_ = jnp.asarray(pressure, dtype=dtype)
    h = adaptive.smoothing_length.astype(dtype)
    active = particles.active_mask
    left = pairs.left_indices
    right = pairs.right_indices
    valid = (
        pairs.valid
        & geometry.valid
        & active[left]
        & active[right]
        & (geometry.distance < kernel.support_factor * jnp.maximum(h[left], h[right]))
    )
    left_gradient = kernel.gradient(geometry.displacement, geometry.distance, h[left])
    right_gradient = kernel.gradient(geometry.displacement, geometry.distance, h[right])
    masses = particles.safe_masses.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    safe_rho = jnp.where(active & (density_ > zero), density_, one)

    match adaptive.weight_mode:
        case "mass-density":
            omega = adaptive.omega.astype(dtype)
            safe_omega = jnp.where(jnp.abs(omega) > 1e-14, omega, one)
            pair_gradient = (
                masses[left, None]
                * masses[right, None]
                * (
                    pressure_[left, None]
                    / (safe_omega[left, None] * safe_rho[left, None] ** 2)
                    * left_gradient
                    + pressure_[right, None]
                    / (safe_omega[right, None] * safe_rho[right, None] ** 2)
                    * right_gradient
                )
            )
        case "number-density-unequal-mass":
            omega_tilde = adaptive.omega_tilde.astype(dtype)
            zeta = adaptive.zeta.astype(dtype)
            safe_ot = jnp.where(jnp.abs(omega_tilde) > 1e-14, omega_tilde, one)
            coupling_left = masses[right] + zeta[left] / safe_ot[left]
            coupling_right = masses[left] + zeta[right] / safe_ot[right]
            pair_gradient = (
                masses[left, None]
                * (pressure_[left, None] / safe_rho[left, None] ** 2)
                * coupling_left[:, None]
                * left_gradient
                + masses[right, None]
                * (pressure_[right, None] / safe_rho[right, None] ** 2)
                * coupling_right[:, None]
                * right_gradient
            )
        case unknown:
            assert_never(unknown)

    return scatter_pair_exchange(
        pairs,
        pair_gradient,
        size=particles.capacity,
        accumulation=execution.accumulation,
        valid=valid,
    )


@final
class OwenASPHTensorPlan(StrictModule, NonTrainableState):
    """Owen (2014) anisotropic tensor-smoothing ASPH plan with SPD & anisotropy bounds."""

    dimension: int = eqx.field(static=True)
    minimum_h: float = eqx.field(static=True)
    maximum_h: float = eqx.field(static=True)
    maximum_anisotropy: float = eqx.field(static=True)
    quality_target: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        minimum_h: float,
        maximum_h: float,
        /,
        *,
        maximum_anisotropy: float = 4.0,
        quality_target: float = 0.1,
    ) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise ValueError("OwenASPHTensorPlan dimension must be 1, 2, or 3.")
        if dimension not in (1, 2, 3):
            raise ValueError("OwenASPHTensorPlan supports dimensions 1, 2, and 3.")
        min_h = float(minimum_h)
        max_h = float(maximum_h)
        max_aniso = float(maximum_anisotropy)
        target = float(quality_target)
        if (
            not isfinite(min_h)
            or min_h <= 0.0
            or not isfinite(max_h)
            or max_h < min_h
            or not isfinite(max_aniso)
            or max_aniso < 1.0
            or not isfinite(target)
            or not (0.0 < target < 1.0)
        ):
            raise ValueError("OwenASPHTensorPlan parameters are invalid.")
        self.dimension = dimension
        self.minimum_h = min_h
        self.maximum_h = max_h
        self.maximum_anisotropy = max_aniso
        self.quality_target = target
        self.plan_id = canonical_fingerprint(
            {
                "kind": "owen-asph-tensor-plan",
                "dimension": dimension,
                "minimum_h": min_h,
                "maximum_h": max_h,
                "maximum_anisotropy": max_aniso,
                "quality_target": target,
            }
        )


@final
class OwenASPHTensorState(StrictModule):
    """Per-particle SPD smoothing tensor H_i and psi^H gradient-norm diagnostics."""

    smoothing_tensor: Array
    determinant: Array
    effective_h: Array
    principal_scales: Array
    anisotropy_ratio: Array
    psi_gradient_norm: Array
    successful: Array


def asph_kernel_value_and_gradient(
    kernel: AbstractSPHSmoothingKernel,
    displacement: ArrayLike,
    smoothing_tensor: ArrayLike,
    /,
) -> tuple[Array, Array, Array]:
    """Evaluate anisotropic ASPH kernel W(r, H), grad_r W(r, H), and psi^H = H r."""
    if not isinstance(kernel, AbstractSPHSmoothingKernel):
        raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
    disp = jnp.asarray(displacement)
    if not jnp.issubdtype(disp.dtype, jnp.inexact):
        disp = disp.astype(jnp.float64)
    dtype = disp.dtype
    tensor = jnp.asarray(smoothing_tensor, dtype=dtype)
    dim = kernel.dimension
    if disp.ndim < 1 or disp.shape[-1] != dim:
        raise ValueError("displacement must end in kernel dimension.")
    if tensor.shape != disp.shape[:-1] + (dim, dim):
        raise ValueError("smoothing_tensor must have shape (*batch, d, d).")

    psi_h = contract("...ab,...b->...a", tensor, disp)
    eta_sq = jnp.sum(psi_h * psi_h, axis=-1)
    positive = eta_sq > jnp.asarray(0.0, dtype=dtype)
    eta = jnp.where(
        positive,
        jnp.sqrt(jnp.where(positive, eta_sq, jnp.asarray(1.0, dtype=dtype))),
        jnp.asarray(0.0, dtype=dtype),
    )
    unit_h = jnp.ones(eta.shape, dtype=dtype)
    det_h = determinant_small_linear(SmallLinearSolvePlan(dim), tensor)
    value = det_h * kernel.value(eta, unit_h)
    grad_eta = kernel.gradient(psi_h, eta, unit_h)
    gradient = det_h[..., None] * contract("...ba,...b->...a", tensor, grad_eta)
    return value, gradient, psi_h


def _bound_principal_scales(
    raw_scales: Array,
    minimum_scale: Array,
    maximum_scale: Array,
    maximum_anisotropy: float,
    target_h: Array | None,
    /,
) -> Array:
    """Smoothly enforce determinant/volume and anisotropy ratio bounds in log space."""
    dtype = raw_scales.dtype
    dim = raw_scales.shape[-1]
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    safe_scales = jnp.maximum(raw_scales, jnp.finfo(dtype).tiny)
    log_s = jnp.log(safe_scales)
    mean_log = jnp.mean(log_s, axis=-1, keepdims=True)
    dev = log_s - mean_log

    if target_h is not None:
        safe_target = jnp.maximum(target_h, jnp.finfo(dtype).tiny)
        mean_log = -jnp.log(safe_target)[..., None]

    min_log = jnp.log(minimum_scale)
    max_log = jnp.log(maximum_scale)
    mean_log = jnp.clip(mean_log, min_log, max_log)

    if dim == 1 or maximum_anisotropy <= 1.0:
        bounded_dev = jnp.zeros_like(dev)
    else:
        log_r_max = jnp.asarray(log(maximum_anisotropy), dtype=dtype)
        spread = jnp.max(dev, axis=-1, keepdims=True) - jnp.min(
            dev, axis=-1, keepdims=True
        )
        exceeds = spread > log_r_max
        safe_spread = jnp.where(exceeds, spread, one)
        # Preserve admissible tensors exactly; clamp only when spread > log(R_max).
        factor = jnp.where(exceeds, log_r_max / safe_spread, one)
        bounded_dev = factor * dev

    # Also ensure every individual eigenvalue respects [minimum_scale, maximum_scale].
    headroom_hi = jnp.maximum(max_log - mean_log, zero)
    headroom_lo = jnp.maximum(mean_log - min_log, zero)
    max_pos = jnp.max(jnp.maximum(bounded_dev, zero), axis=-1, keepdims=True)
    max_neg = jnp.max(jnp.maximum(-bounded_dev, zero), axis=-1, keepdims=True)
    scale_hi = jnp.where(
        max_pos > headroom_hi,
        headroom_hi / jnp.where(max_pos > zero, max_pos, one),
        one,
    )
    scale_lo = jnp.where(
        max_neg > headroom_lo,
        headroom_lo / jnp.where(max_neg > zero, max_neg, one),
        one,
    )
    box_factor = jnp.minimum(scale_hi, scale_lo)
    bounded_log = jnp.clip(mean_log + box_factor * bounded_dev, min_log, max_log)
    return jnp.exp(bounded_log)


def evaluate_owen_asph_tensor(
    plan: OwenASPHTensorPlan,
    smoothing_tensor: ArrayLike,
    velocity_gradient: ArrayLike,
    dt: ArrayLike,
    /,
    *,
    target_h: ArrayLike | None = None,
    active_mask: ArrayLike | None = None,
) -> OwenASPHTensorState:
    """Evolve Owen (2014) SPD ASPH smoothing tensor H_i under velocity gradient grad v."""
    if not isinstance(plan, OwenASPHTensorPlan):
        raise TypeError("plan must be an OwenASPHTensorPlan.")
    h_in = jnp.asarray(smoothing_tensor)
    if not jnp.issubdtype(h_in.dtype, jnp.inexact):
        h_in = h_in.astype(jnp.float64)
    dtype = h_in.dtype
    dim = plan.dimension
    if h_in.ndim != 3 or h_in.shape[1:] != (dim, dim):
        raise ValueError("smoothing_tensor must have shape (particles, d, d).")
    count = h_in.shape[0]
    vel_grad = jnp.asarray(velocity_gradient, dtype=dtype)
    if vel_grad.shape != (count, dim, dim):
        raise ValueError("velocity_gradient must have shape (particles, d, d).")
    dt_val = jnp.asarray(dt, dtype=dtype)
    if dt_val.ndim not in (0, 1) or (dt_val.ndim == 1 and dt_val.shape != (count,)):
        raise ValueError("dt must be scalar or shape (particles,).")
    target_h_arr = None if target_h is None else jnp.asarray(target_h, dtype=dtype)
    if target_h_arr is not None and target_h_arr.shape != (count,):
        raise ValueError("target_h must have shape (particles,).")
    active = (
        jnp.ones((count,), dtype=jnp.bool_)
        if active_mask is None
        else jnp.asarray(active_mask, dtype=jnp.bool_)
    )
    if active.shape != (count,):
        raise ValueError("active_mask must have shape (particles,).")

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    eye = jnp.broadcast_to(jnp.eye(dim, dtype=dtype), (count, dim, dim))

    h_sym = half * (h_in + jnp.swapaxes(h_in, -1, -2))
    dt_b = dt_val[:, None, None] if dt_val.ndim == 1 else dt_val
    step_grad = dt_b * vel_grad
    # 2nd-order Padé/Taylor deformation increment: exact for pure shear, SPD-safe.
    deformation = eye + step_grad + half * (step_grad @ step_grad)

    # Solve F^T X = H^T => X^T = H F^{-1}, so G_trial = X^T^T X^T = F^{-T} H^2 F^{-1}.
    solve_plan = SmallLinearSolvePlan(dim)
    solve_res = solve_small_linear(
        solve_plan,
        jnp.swapaxes(deformation, -1, -2),
        h_sym,
    )
    h_deformed = jnp.swapaxes(solve_res.value, -1, -2)
    metric_trial = contract("...ki,...kj->...ij", h_deformed, h_deformed)
    metric_trial = half * (metric_trial + jnp.swapaxes(metric_trial, -1, -2))

    # Smooth cubic-ridge regularization guarantees positive-definite conditioning.
    reg = regularize_moment_matrix_cubic(
        metric_trial,
        quality_target=plan.quality_target,
    )
    metric_reg = half * (
        reg.regularized_matrix + jnp.swapaxes(reg.regularized_matrix, -1, -2)
    )

    min_scale = one / jnp.asarray(plan.maximum_h, dtype=dtype)
    max_scale = one / jnp.asarray(plan.minimum_h, dtype=dtype)

    if dim == 1:
        raw_scales = jnp.sqrt(jnp.maximum(metric_reg[:, 0, 0], min_scale * min_scale))[
            :, None
        ]
        bounded_scales = _bound_principal_scales(
            raw_scales, min_scale, max_scale, plan.maximum_anisotropy, target_h_arr
        )
        h_new = bounded_scales[:, :, None]
        spec_ok = jnp.all(jnp.isfinite(bounded_scales), axis=-1)
    else:
        spectrum = self_adjoint_spectrum(
            Eigenproblem(
                DenseLinearOperator(metric_reg, properties=_SELF_ADJOINT_PROPERTIES)
            )
        )
        raw_scales = jnp.sqrt(jnp.maximum(spectrum.eigenvalues, min_scale * min_scale))
        bounded_scales = _bound_principal_scales(
            raw_scales, min_scale, max_scale, plan.maximum_anisotropy, target_h_arr
        )
        vectors = spectrum.eigenvectors
        h_new = contract("...ik,...k,...jk->...ij", vectors, bounded_scales, vectors)
        h_new = half * (h_new + jnp.swapaxes(h_new, -1, -2))
        spec_ok = spectrum.successful

    default_scale = jnp.asarray(2.0 / (plan.minimum_h + plan.maximum_h), dtype=dtype)
    h_new = jnp.where(active[:, None, None], h_new, default_scale * eye)
    bounded_scales = jnp.where(active[:, None], bounded_scales, default_scale)

    det_h = jnp.prod(bounded_scales, axis=-1)
    effective_h = det_h ** (-one / jnp.asarray(dim, dtype=dtype))
    anisotropy = jnp.max(bounded_scales, axis=-1) / jnp.maximum(
        jnp.min(bounded_scales, axis=-1), jnp.finfo(dtype).tiny
    )
    # Owen psi^H gradient-norm support: Frobenius norm of H_i @ grad(v_i).
    hl = h_new @ vel_grad
    hl_sq = jnp.sum(hl * hl, axis=(-2, -1))
    hl_pos = active & (hl_sq > zero)
    psi_grad_norm = jnp.where(
        hl_pos,
        jnp.sqrt(jnp.where(hl_pos, hl_sq, one)),
        zero,
    )
    successful = ~active | (
        solve_res.successful
        & reg.successful
        & spec_ok
        & jnp.all(jnp.isfinite(h_new), axis=(-2, -1))
        & (det_h > zero)
    )
    return OwenASPHTensorState(
        smoothing_tensor=h_new,
        determinant=det_h,
        effective_h=effective_h,
        principal_scales=bounded_scales,
        anisotropy_ratio=anisotropy,
        psi_gradient_norm=psi_grad_norm,
        successful=successful,
    )


__all__ = [
    "AdaptiveSmoothingLengthState",
    "AdaptiveSmoothingWeightMode",
    "AlgebraicSmoothingLengthPlan",
    "CoupledSummationSmoothingLengthPlan",
    "OwenASPHTensorPlan",
    "OwenASPHTensorState",
    "adaptive_smoothing_state",
    "asph_kernel_value_and_gradient",
    "evaluate_owen_asph_tensor",
    "variable_h_density",
    "variable_h_number_density",
    "variable_h_pressure_gradient",
]
