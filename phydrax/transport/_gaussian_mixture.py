#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core

import phydrax.ein as ein

from .._dtype_names import inexact_result_type
from .._strict import StrictModule
from .._validation import finite_real_scalar
from ..integration._targets import weighted
from ..linalg import hermitian_sqrt, HermitianSpectrum
from ..ml.mixture import GaussianMixtureModel
from ._costs import PrecomputedCost
from ._problem import discrete_problem
from ._results import AbstractBalancedTransportPlan, AbstractBalancedTransportSolver


@final
class GaussianMixtureTransportProblem(StrictModule):
    source: GaussianMixtureModel
    target: GaussianMixtureModel
    component_costs: Array
    component_valid: Array
    mass_tolerance: float = eqx.field(static=True)


@final
class GaussianMixtureTransportResult(StrictModule):
    problem: GaussianMixtureTransportProblem
    component_plan: AbstractBalancedTransportPlan
    coupling: Array
    objective: Array
    valid: Array
    status: Array
    approximation_kind: str = eqx.field(static=True)
    bounded_non_claim: str = eqx.field(static=True)


def _common_inexact_dtype(*dtypes: np.dtype[Any]) -> np.dtype[Any]:
    joined = jax.dtypes.canonicalize_dtype(np.result_type(*dtypes))
    return joined if jnp.issubdtype(joined, jnp.inexact) else inexact_result_type()


def _gaussian_w2_cost_matrix(
    source_means: Array,
    source_covariances: Array,
    target_means: Array,
    target_covariances: Array,
    tolerance: float,
    /,
) -> tuple[Array, Array]:
    common_dtype = _common_inexact_dtype(
        source_means.dtype,
        source_covariances.dtype,
        target_means.dtype,
        target_covariances.dtype,
    )
    left_means = (
        source_means
        if source_means.dtype == common_dtype
        else source_means.astype(common_dtype)
    )
    right_means = (
        target_means
        if target_means.dtype == common_dtype
        else target_means.astype(common_dtype)
    )
    left_cov = (
        source_covariances
        if source_covariances.dtype == common_dtype
        else source_covariances.astype(common_dtype)
    )
    right_cov = (
        target_covariances
        if target_covariances.dtype == common_dtype
        else target_covariances.astype(common_dtype)
    )

    # Precompute source square roots (K_1) and target PSD spectra (K_2) once
    # rather than repeating both inside the K_1 x K_2 cross loop.
    source_sqrt = hermitian_sqrt(left_cov, tolerance=tolerance)
    target_spec = HermitianSpectrum(
        jax.lax.stop_gradient(right_cov),
        tolerance=tolerance,
    )
    target_tol = jnp.asarray(tolerance, dtype=target_spec.minimum_eigenvalue.dtype)
    target_valid = jax.lax.stop_gradient(
        target_spec.valid & (target_spec.minimum_eigenvalue >= -target_tol)
    )

    half = jnp.asarray(0.5, dtype=common_dtype)
    right_sym = half * (right_cov + jnp.swapaxes(right_cov, -1, -2))
    raw_inner = (
        source_sqrt.value[:, None, :, :]
        @ right_sym[None, :, :, :]
        @ source_sqrt.value[:, None, :, :]
    )
    inner = half * (raw_inner + jnp.swapaxes(raw_inner, -1, -2))
    cross_sqrt = hermitian_sqrt(inner, tolerance=tolerance)

    tr_left = jnp.trace(left_cov, axis1=-2, axis2=-1)[:, None]
    tr_right = jnp.trace(right_cov, axis1=-2, axis2=-1)[None, :]
    tr_cross = jnp.trace(cross_sqrt.value, axis1=-2, axis2=-1)
    two = jnp.asarray(2.0, dtype=common_dtype)
    raw_cov_sq = tr_left + tr_right - two * tr_cross

    dimension = left_cov.shape[-1]
    scale = jnp.maximum(tr_left + tr_right, jnp.asarray(1.0, dtype=common_dtype))
    sqrt_eps = jnp.sqrt(jnp.asarray(jnp.finfo(common_dtype).eps, dtype=common_dtype))
    eps_scale = jnp.asarray(dimension, dtype=common_dtype) * sqrt_eps
    tol_arr = jnp.asarray(tolerance, dtype=common_dtype)
    roundoff_guard = jnp.maximum(
        tol_arr * scale,
        jnp.asarray(4.0, dtype=common_dtype) * eps_scale * scale,
    )

    cov_valid = jax.lax.stop_gradient(
        source_sqrt.valid[:, None]
        & target_valid[None, :]
        & cross_sqrt.valid
        & jnp.isfinite(raw_cov_sq)
        & (raw_cov_sq >= -roundoff_guard)
    )
    zero = jnp.asarray(0.0, dtype=common_dtype)
    nan = jnp.asarray(jnp.nan, dtype=common_dtype)
    cov_distance_sq = jnp.where(cov_valid, jnp.maximum(raw_cov_sq, zero), nan)

    diff = left_means[:, None, :] - right_means[None, :, :]
    mean_distance_sq = ein.contract("ijk,ijk->ij", diff, diff)
    value = mean_distance_sq + cov_distance_sq
    valid = jax.lax.stop_gradient(cov_valid & jnp.isfinite(value))
    return jnp.where(valid, jnp.maximum(value, zero), nan), valid


def gaussian_mixture_transport_problem(
    source: GaussianMixtureModel,
    target: GaussianMixtureModel,
    /,
    *,
    mass_tolerance: float = 1.0e-8,
) -> GaussianMixtureTransportProblem:
    """Build finite Gaussian-component W2 costs for two existing GMMs."""
    if not isinstance(source, GaussianMixtureModel) or not isinstance(
        target, GaussianMixtureModel
    ):
        raise TypeError("source and target must be GaussianMixtureModel values.")
    if source.case_shape or target.case_shape:
        raise ValueError("Gaussian mixture transport requires one case per problem.")
    if source.in_size != target.in_size:
        raise ValueError("Gaussian mixture event dimensions differ.")
    if source.covariance.ndim != 3 or target.covariance.ndim != 3:
        raise ValueError("Gaussian mixture transport requires explicit full covariances.")
    tolerance = finite_real_scalar(mass_tolerance, "mass_tolerance")
    if tolerance < 0.0:
        raise ValueError("mass_tolerance must be finite and nonnegative.")

    costs, valid = _gaussian_w2_cost_matrix(
        source.means,
        source.covariance,
        target.means,
        target.covariance,
        tolerance,
    )
    return GaussianMixtureTransportProblem(
        source=source,
        target=target,
        component_costs=costs,
        component_valid=valid,
        mass_tolerance=tolerance,
    )


def solve_gaussian_mixture_transport(
    problem: GaussianMixtureTransportProblem,
    solver: AbstractBalancedTransportSolver,
    /,
) -> GaussianMixtureTransportResult:
    """Transport component masses and report the induced mixture-W2 upper bound."""
    if not isinstance(problem, GaussianMixtureTransportProblem):
        raise TypeError("problem must be a GaussianMixtureTransportProblem.")
    if not isinstance(solver, AbstractBalancedTransportSolver):
        raise TypeError("solver must be a balanced finite transport solver.")

    all_valid = jnp.all(problem.component_valid)
    component_costs = problem.component_costs
    if not isinstance(all_valid, jax_core.Tracer):
        if not bool(all_valid):
            raise ValueError("At least one Gaussian component covariance is not PSD.")
    else:
        component_costs = eqx.error_if(
            component_costs,
            ~all_valid,
            "At least one Gaussian component covariance is not PSD.",
        )

    transport_dtype = _common_inexact_dtype(
        component_costs.dtype,
        problem.source.means.dtype,
        problem.source.mixing_weights.dtype,
        problem.target.means.dtype,
        problem.target.mixing_weights.dtype,
    )
    source_means = (
        problem.source.means
        if problem.source.means.dtype == transport_dtype
        else problem.source.means.astype(transport_dtype)
    )
    source_weights = (
        problem.source.mixing_weights
        if problem.source.mixing_weights.dtype == transport_dtype
        else problem.source.mixing_weights.astype(transport_dtype)
    )
    target_means = (
        problem.target.means
        if problem.target.means.dtype == transport_dtype
        else problem.target.means.astype(transport_dtype)
    )
    target_weights = (
        problem.target.mixing_weights
        if problem.target.mixing_weights.dtype == transport_dtype
        else problem.target.mixing_weights.astype(transport_dtype)
    )
    costs_typed = (
        component_costs
        if component_costs.dtype == transport_dtype
        else component_costs.astype(transport_dtype)
    )

    source_target = weighted(
        source_means,
        jnp.log(source_weights),
        normalized=True,
        independent=False,
        sample_axes=0,
        provenance="gaussian-mixture-source-components",
    )
    target_target = weighted(
        target_means,
        jnp.log(target_weights),
        normalized=True,
        independent=False,
        sample_axes=0,
        provenance="gaussian-mixture-target-components",
    )
    represented = discrete_problem(
        source_target,
        target_target,
        cost=PrecomputedCost(costs_typed, cost_id="gaussian-component-w2"),
        mass_tolerance=problem.mass_tolerance,
    )
    component_plan = solver(represented)
    coupling = component_plan.dense_plan()
    objective_dtype = _common_inexact_dtype(coupling.dtype, costs_typed.dtype)
    coupling_typed = (
        coupling
        if coupling.dtype == objective_dtype
        else coupling.astype(objective_dtype)
    )
    costs_for_objective = (
        costs_typed
        if costs_typed.dtype == objective_dtype
        else costs_typed.astype(objective_dtype)
    )
    objective = ein.contract("ij,ij->", coupling_typed, costs_for_objective)
    single = problem.source.out_size == 1 and problem.target.out_size == 1
    valid = component_plan.converged & jnp.isfinite(objective)
    return GaussianMixtureTransportResult(
        problem=problem,
        component_plan=component_plan,
        coupling=coupling,
        objective=objective,
        valid=valid,
        status=jnp.where(
            valid,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
        ),
        approximation_kind=(
            "exact-single-gaussian-w2"
            if single
            else "gaussian-component-coupling-upper-bound"
        ),
        bounded_non_claim=(
            "For multiple components this is the component-coupling Gaussian-W2 "
            "upper bound, not the exact Wasserstein distance between mixture densities."
        ),
    )


__all__ = [
    "GaussianMixtureTransportProblem",
    "GaussianMixtureTransportResult",
    "gaussian_mixture_transport_problem",
    "solve_gaussian_mixture_transport",
]
