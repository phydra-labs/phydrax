#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Wasserstein scenario reduction, MaxEnt entropy pooling, and generative scenarios."""

from __future__ import annotations

from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.axes as cx

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import (
    canonical_identifier,
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
)
from ...domain import DomainFunction
from ...integration._targets import DiscreteMeasureTarget
from ...observation import (
    CholeskyCovarianceAction,
    CoordinateLayout,
    PrecisionCovarianceAction,
)
from ...transport._barycenters import (
    BarycenterResult,
    fixed_support_barycenter_problem,
    FreeSupportBarycenter,
    FreeSupportBarycenterResult,
    SinkhornBarycenter,
)
from ...transport._costs import (
    AbstractGroundCost,
    SquaredEuclideanCost,
    WeightedSquaredEuclideanCost,
)
from ...transport._problem import discrete_problem
from ...transport._results import SinkhornResult
from ...transport._sinkhorn import Sinkhorn
from ...transport.continuous import ConditionalContinuousFlowLaw, ContinuousFlowLaw
from ...transport.diffusion import (
    ClassifierFreeGuidance,
    GuidedScoreField,
    PotentialGuidance,
    ReverseDiffusion,
    ScoreContext,
    TimeConditionedLikelihoodGuidance,
)
from ...typing import checked, parse, PRNGKey
from ...uq._ensemble_reweighting import (
    EnsembleObservablePlan,
    EnsembleReweightingResult,
    EnsembleSupport,
    EnsembleSupportPolicy,
    reweight_ensemble,
)
from ..core import (
    FinanceEvidenceBinding,
    FinancialScenarioSet,
    PhysicalLaw,
    StressLaw,
)
from ..core._identifiers import _token
from ._scenarios import reduce_scenarios


type WassersteinReductionMethod = Literal[
    "free_support_barycenter", "fixed_support_sinkhorn"
]
type GenerativeTransportModel = (
    ContinuousFlowLaw | ConditionalContinuousFlowLaw | ReverseDiffusion
)
type GenerativeScenarioLaw = PhysicalLaw | StressLaw
type MaxEntCovarianceAction = CholeskyCovarianceAction | PrecisionCovarianceAction


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _nonnegative_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _default_scenario_evidence(
    law_id: str,
    subject_id: str,
    route: str,
    /,
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "scenario-data-evidence", "law_id": law_id}),),
        (
            canonical_fingerprint(
                {"kind": "scenario-model-evidence", "subject_id": subject_id}
            ),
        ),
        (canonical_fingerprint({"kind": "scenario-numerical-evidence", "route": route}),),
        (
            canonical_fingerprint(
                {"kind": "scenario-use-evidence", "pricing_law_relabeling": False}
            ),
        ),
    )


def _discrete_measure(
    points: Array,
    weights: Array,
    /,
    *,
    axis: str,
    provenance: str,
) -> DiscreteMeasureTarget:
    return DiscreteMeasureTarget(
        points,
        cx.AxisArray(weights, dims=(axis,)),
        axes=axis,
        normalized=True,
        provenance=provenance,
    )


def _default_sinkhorn_epsilon(
    source_points: Array,
    target_points: Array,
    cost: AbstractGroundCost,
    /,
) -> float:
    cost_matrix = np.asarray(jax.device_get(cost.matrix(source_points, target_points)))
    positive = cost_matrix[cost_matrix > 0.0]
    if positive.size == 0:
        return 1.0e-3
    scale = float(np.mean(positive))
    return max(0.05 * scale, 1.0e-6)


@final
class WassersteinScenarioReductionResult(StrictModule):
    """Optimal-transport scenario reduction with exact Wasserstein distortion."""

    scenarios: FinancialScenarioSet
    transport_cost: Array
    wasserstein_distance: Array
    entropic_objective: Array
    nearest_distortion: Array
    coupling: Array
    transport_result: SinkhornResult
    barycenter_result: BarycenterResult | FreeSupportBarycenterResult
    converged: Array
    method: WassersteinReductionMethod = eqx.field(static=True)
    source_numeric_id: str = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)


def _active_scenario_arrays(
    scenarios: FinancialScenarioSet,
    /,
) -> tuple[np.ndarray, Array, Array, Array]:
    active_host = np.flatnonzero(np.asarray(jax.device_get(scenarios.scenario_active)))
    active_idx = jnp.asarray(active_host, dtype=jnp.int32)
    values = scenarios.values[active_idx].astype(jnp.float64)
    weights = scenarios.weights[active_idx].astype(jnp.float64)
    valid = scenarios.valid[active_idx]
    return active_host, values, weights, valid


def _build_reduced_scenario_set(
    scenarios: FinancialScenarioSet,
    reduced_points: Array,
    reduced_weights: Array,
    reduced_valid: Array,
    numeric_id: str,
    /,
) -> tuple[FinancialScenarioSet, Array, Array, Array]:
    weights_host = np.asarray(jax.device_get(reduced_weights), dtype=np.float64)
    retained_host = np.flatnonzero(np.isfinite(weights_host) & (weights_host > 0.0))
    if retained_host.size == 0:
        raise ValueError(
            "Wasserstein reduction retained no positive-probability scenarios."
        )
    all_retained = retained_host.size == weights_host.size
    retained_idx = jnp.asarray(retained_host, dtype=jnp.int32)
    kept_weights = reduced_weights[retained_idx]
    kept_weights = kept_weights / jnp.sum(kept_weights)
    kept_valid = reduced_valid[retained_idx]
    kept_values = reduced_points[retained_idx].reshape(
        (retained_host.size, scenarios.time_capacity, scenarios.factor_count)
    )
    kept_values = jnp.where(kept_valid[..., None], kept_values, 0.0)
    reduced = FinancialScenarioSet(
        kept_values,
        kept_weights,
        scenarios.times.astype(jnp.float64),
        kept_valid,
        scenarios.law,
        scenarios.semantic_id,
        numeric_id,
    )
    return (
        reduced,
        kept_values.reshape((retained_host.size, -1)),
        kept_weights,
        jnp.asarray(all_retained, dtype=jnp.bool_),
    )


def _wasserstein_distance_for_cost(
    transport_cost: Array,
    ground_cost: AbstractGroundCost,
    /,
) -> Array:
    nonnegative = jnp.maximum(
        transport_cost, jnp.asarray(0.0, dtype=transport_cost.dtype)
    )
    if isinstance(ground_cost, (SquaredEuclideanCost, WeightedSquaredEuclideanCost)):
        return jnp.sqrt(nonnegative)
    return nonnegative


def _solve_wasserstein_barycenter(
    method: WassersteinReductionMethod,
    source_measure: DiscreteMeasureTarget,
    init_support: DiscreteMeasureTarget,
    active_valid: Array,
    init_valid: Array,
    requested: int,
    time_capacity: int,
    /,
    *,
    ground_cost: AbstractGroundCost,
    epsilon: float,
    inner_steps: int,
    outer_steps: int,
    tolerance: float,
) -> tuple[BarycenterResult | FreeSupportBarycenterResult, Array, Array, Array]:
    barycenter_problem = fixed_support_barycenter_problem(
        (source_measure,),
        init_support,
        measure_weights=jnp.asarray([1.0], dtype=jnp.float64),
        cost=ground_cost,
    )
    inner_barycenter = SinkhornBarycenter(
        epsilon,
        max_iterations=inner_steps,
        tolerance=tolerance,
        early_stop=True,
    )
    match method:
        case "free_support_barycenter":
            free_solver = FreeSupportBarycenter(
                inner_barycenter,
                max_iterations=outer_steps,
                tolerance=tolerance,
            )
            free_result = free_solver(barycenter_problem)
            return (
                free_result,
                free_result.barycenter.problem.support_points,
                free_result.barycenter.probabilities,
                jnp.broadcast_to(active_valid[0:1], (requested, time_capacity)),
            )
        case "fixed_support_sinkhorn":
            fixed_result = inner_barycenter(barycenter_problem)
            return (
                fixed_result,
                fixed_result.problem.support_points,
                fixed_result.probabilities,
                init_valid,
            )
        case _:
            assert_never(method)


@checked
def reduce_scenarios_wasserstein(
    scenarios: FinancialScenarioSet,
    count: int,
    /,
    *,
    numeric_id: str,
    method: WassersteinReductionMethod = "free_support_barycenter",
    cost: AbstractGroundCost | None = None,
    epsilon: float | None = None,
    max_iterations: int = 500,
    outer_iterations: int = 25,
    tolerance: float = 1.0e-6,
    evidence: FinanceEvidenceBinding | None = None,
) -> WassersteinScenarioReductionResult:
    """Reduce a scenario set via native Sinkhorn/barycenter OT preserving its law."""
    requested = positive_integer(count, "count")
    resolved_method = parse(method, WassersteinReductionMethod, "method")
    resolved_numeric_id = _token(numeric_id, "numeric_id")
    inner_steps = positive_integer(max_iterations, "max_iterations")
    outer_steps = positive_integer(outer_iterations, "outer_iterations")
    resolved_tol = _positive_real(tolerance, "tolerance")
    ground_cost: AbstractGroundCost = SquaredEuclideanCost() if cost is None else cost
    if resolved_method == "free_support_barycenter" and not isinstance(
        ground_cost, (SquaredEuclideanCost, WeightedSquaredEuclideanCost)
    ):
        raise TypeError(
            "method='free_support_barycenter' requires SquaredEuclideanCost or "
            "WeightedSquaredEuclideanCost."
        )

    active_host, active_values, active_weights, active_valid = _active_scenario_arrays(
        scenarios
    )
    if requested > active_host.size:
        raise ValueError("count cannot exceed the number of active scenarios.")
    if resolved_method == "free_support_barycenter":
        valid_host = np.asarray(jax.device_get(active_valid))
        if not bool(np.all(valid_host == valid_host[0:1])):
            raise ValueError(
                "method='free_support_barycenter' requires uniform active time horizons "
                "across active scenarios; use method='fixed_support_sinkhorn' instead."
            )

    init_id = f"{resolved_numeric_id}:init"
    if init_id == scenarios.semantic_id:
        init_id = f"{resolved_numeric_id}:ot-init"
    seed_reduction = reduce_scenarios(scenarios, requested, numeric_id=init_id)
    source_points = active_values.reshape((active_host.size, -1))
    init_points = seed_reduction.scenarios.values.astype(jnp.float64).reshape(
        (requested, -1)
    )
    resolved_eps = (
        _default_sinkhorn_epsilon(source_points, init_points, ground_cost)
        if epsilon is None
        else _positive_real(epsilon, "epsilon")
    )
    source_measure = _discrete_measure(
        source_points,
        active_weights,
        axis="source_scenario",
        provenance=f"scenario-source:{scenarios.numeric_id}",
    )
    init_support = _discrete_measure(
        init_points,
        seed_reduction.scenarios.weights.astype(jnp.float64),
        axis="reduced_scenario",
        provenance=f"scenario-init:{init_id}",
    )
    barycenter_result, reduced_points, reduced_weights, reduced_valid = (
        _solve_wasserstein_barycenter(
            resolved_method,
            source_measure,
            init_support,
            active_valid,
            seed_reduction.scenarios.valid,
            requested,
            scenarios.time_capacity,
            ground_cost=ground_cost,
            epsilon=resolved_eps,
            inner_steps=inner_steps,
            outer_steps=outer_steps,
            tolerance=resolved_tol,
        )
    )
    reduced_set, kept_points, kept_weights, all_retained = _build_reduced_scenario_set(
        scenarios,
        reduced_points,
        reduced_weights,
        reduced_valid,
        resolved_numeric_id,
    )
    reduced_measure = _discrete_measure(
        kept_points,
        kept_weights,
        axis="reduced_scenario",
        provenance=f"scenario-reduced:{resolved_numeric_id}",
    )
    ot_problem = discrete_problem(source_measure, reduced_measure, cost=ground_cost)
    sinkhorn = Sinkhorn(
        resolved_eps,
        max_iterations=inner_steps,
        tolerance=resolved_tol,
        early_stop=True,
    )
    transport_result = sinkhorn(ot_problem)
    cost_matrix = ot_problem.cost_matrix()
    nearest_distortion = jnp.sum(active_weights * jnp.min(cost_matrix, axis=1))
    transport_cost = transport_result.transport_cost
    wasserstein_distance = _wasserstein_distance_for_cost(transport_cost, ground_cost)
    converged = barycenter_result.converged & transport_result.converged & all_retained
    resolved_evidence = (
        _default_scenario_evidence(
            scenarios.law.law_id,
            resolved_numeric_id,
            f"wasserstein-reduction:{resolved_method}",
        )
        if evidence is None
        else evidence
    )
    return WassersteinScenarioReductionResult(
        scenarios=reduced_set,
        transport_cost=transport_cost,
        wasserstein_distance=wasserstein_distance,
        entropic_objective=transport_result.regularized_cost,
        nearest_distortion=nearest_distortion,
        coupling=transport_result.dense_plan(),
        transport_result=transport_result,
        barycenter_result=barycenter_result,
        converged=converged,
        method=resolved_method,
        source_numeric_id=scenarios.numeric_id,
        evidence=resolved_evidence,
    )


@final
class MaxEntScenarioTiltResult(StrictModule):
    """Meucci-style MaxEnt/KL moment-matched scenario weights and UQ certificates."""

    scenarios: FinancialScenarioSet
    weights: Array
    likelihood_ratio: Array
    predicted_moments: Array
    target_moments: Array
    moment_residuals: Array
    max_moment_residual: Array
    relative_entropy: Array
    effective_sample_size: Array
    effective_sample_fraction: Array
    within_convex_support: Array
    support_valid: Array
    converged: Array
    reweighting_result: EnsembleReweightingResult
    source_numeric_id: str = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)


def _validate_maxent_inputs(
    scenarios: FinancialScenarioSet,
    observables: ArrayLike,
    target_moments: ArrayLike,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active_host = np.flatnonzero(np.asarray(jax.device_get(scenarios.scenario_active)))
    if active_host.size < 2:
        raise ValueError(
            "MaxEnt scenario tilting requires at least two active scenarios."
        )
    obs_raw = jnp.asarray(observables)
    target_raw = jnp.asarray(target_moments)
    if jnp.issubdtype(obs_raw.dtype, jnp.complexfloating) or jnp.issubdtype(
        target_raw.dtype, jnp.complexfloating
    ):
        raise TypeError("observables and target_moments must be real-valued.")
    obs_host = np.asarray(jax.device_get(obs_raw.astype(jnp.float64)))
    target_host = np.asarray(jax.device_get(target_raw.astype(jnp.float64)))
    if obs_host.ndim == 1:
        obs_host = obs_host[:, None]
    if obs_host.ndim != 2 or obs_host.shape[0] != scenarios.scenario_capacity:
        raise ValueError(
            "observables must have shape (scenario_capacity, num_observables)."
        )
    if target_host.ndim == 0:
        target_host = target_host.reshape((1,))
    if target_host.ndim != 1 or target_host.shape[0] != obs_host.shape[1]:
        raise ValueError("target_moments must match the observable dimension.")
    active_obs = obs_host[active_host]
    if not np.all(np.isfinite(active_obs)) or not np.all(np.isfinite(target_host)):
        raise ValueError("Active observables and target_moments must be finite.")
    return active_host, active_obs, target_host


def _resolve_maxent_covariance(
    active_obs: np.ndarray,
    observable_names: Sequence[str] | None,
    covariance: MaxEntCovarianceAction | None,
    /,
) -> MaxEntCovarianceAction:
    obs_count = active_obs.shape[1]
    if covariance is not None:
        if covariance.layout.size != obs_count:
            raise ValueError("covariance layout must match the observable dimension.")
        return covariance
    names = (
        tuple(f"observable_{idx}" for idx in range(obs_count))
        if observable_names is None
        else tuple(
            canonical_identifier(name, "observable_names") for name in observable_names
        )
    )
    if len(names) != obs_count:
        raise ValueError("observable_names must contain one name per observable.")
    layout = CoordinateLayout(names)
    scales = np.maximum(np.std(active_obs, axis=0), 1.0e-8)
    diag = jnp.diag(jnp.asarray(scales, dtype=jnp.float64))
    return CholeskyCovarianceAction(diag, layout)


def _build_tilted_scenario_set(
    scenarios: FinancialScenarioSet,
    active_host: np.ndarray,
    active_tilted: Array,
    numeric_id: str,
    /,
) -> FinancialScenarioSet:
    values_raw, valid_raw, tilted_raw = jax.device_get(
        (scenarios.values, scenarios.valid, active_tilted)
    )
    values_host = np.asarray(values_raw, dtype=np.float64)
    valid_host = np.asarray(valid_raw, dtype=np.bool_)
    tilted_host = np.asarray(tilted_raw, dtype=np.float64)
    retained_local = np.flatnonzero(np.isfinite(tilted_host) & (tilted_host > 0.0))
    if retained_local.size == 0:
        raise ValueError(
            "MaxEnt scenario tilting retained no finite positive-probability scenarios."
        )
    retained_global = active_host[retained_local]
    compact_values = np.zeros_like(values_host)
    compact_valid = np.zeros_like(valid_host)
    compact_weights = np.zeros((scenarios.scenario_capacity,), dtype=np.float64)
    kept_count = retained_global.size
    compact_values[:kept_count] = values_host[retained_global]
    compact_valid[:kept_count] = valid_host[retained_global]
    kept_w = tilted_host[retained_local]
    compact_weights[:kept_count] = kept_w / np.sum(kept_w)
    return FinancialScenarioSet(
        jnp.asarray(compact_values, dtype=jnp.float64),
        jnp.asarray(compact_weights, dtype=jnp.float64),
        scenarios.times.astype(jnp.float64),
        jnp.asarray(compact_valid, dtype=jnp.bool_),
        scenarios.law,
        scenarios.semantic_id,
        numeric_id,
    )


@checked
def tilt_scenarios_maxent(
    scenarios: FinancialScenarioSet,
    observables: ArrayLike,
    target_moments: ArrayLike,
    /,
    *,
    numeric_id: str,
    observable_names: Sequence[str] | None = None,
    covariance: MaxEntCovarianceAction | None = None,
    regularization: float = 1.0e-10,
    minimum_effective_sample_size: float | None = None,
    minimum_effective_sample_fraction: float = 0.05,
    maximum_iterations: int = 200,
    gradient_tolerance: float = 1.0e-12,
    evidence: FinanceEvidenceBinding | None = None,
) -> MaxEntScenarioTiltResult:
    """Compute MaxEnt/KL moment-matched scenario weights via `reweight_ensemble`."""
    resolved_numeric_id = _token(numeric_id, "numeric_id")
    theta = _positive_real(regularization, "regularization")
    min_frac = _positive_real(
        minimum_effective_sample_fraction, "minimum_effective_sample_fraction"
    )
    if min_frac >= 1.0:
        raise ValueError("minimum_effective_sample_fraction must lie in (0, 1).")
    steps = positive_integer(maximum_iterations, "maximum_iterations")
    grad_tol = _positive_real(gradient_tolerance, "gradient_tolerance")

    active_host, active_obs, target_host = _validate_maxent_inputs(
        scenarios, observables, target_moments
    )
    active_count = active_host.size
    min_ess = (
        min(max(1.0 + 1.0e-6, min_frac * active_count), active_count - 1.0e-6)
        if minimum_effective_sample_size is None
        else _positive_real(
            minimum_effective_sample_size, "minimum_effective_sample_size"
        )
    )
    prior_weights = np.asarray(jax.device_get(scenarios.weights), dtype=np.float64)[
        active_host
    ]
    log_prior = np.log(prior_weights)
    support = EnsembleSupport(
        log_prior,
        "empirical",
        f"scenario-support:{scenarios.numeric_id}",
    )
    cov_action = _resolve_maxent_covariance(active_obs, observable_names, covariance)
    plan = EnsembleObservablePlan(
        active_obs,
        target_host,
        cov_action,
        f"maxent-moments:{resolved_numeric_id}",
        source_ids=(scenarios.law.law_id,),
        case_ids=(scenarios.semantic_id,),
        parent_ids=(scenarios.numeric_id,),
        usage="calibration",
    )
    policy = EnsembleSupportPolicy(min_ess, min_frac)
    reweight_result = reweight_ensemble(
        support,
        plan,
        regularization=theta,
        support_policy=policy,
        maximum_iterations=steps,
        gradient_tolerance=grad_tol,
    )
    raw_tilted = jnp.exp(reweight_result.log_weights)
    tilted_sum = jnp.sum(raw_tilted)
    tilted_valid = jnp.isfinite(tilted_sum) & (tilted_sum > 0.0)
    active_tilted = jnp.where(
        tilted_valid,
        raw_tilted / jnp.where(tilted_valid, tilted_sum, 1.0),
        jnp.zeros_like(raw_tilted),
    )
    full_weights = jnp.zeros((scenarios.scenario_capacity,), dtype=jnp.float64)
    active_idx = jnp.asarray(active_host, dtype=jnp.int32)
    full_weights = full_weights.at[active_idx].set(active_tilted)
    prior_full = scenarios.weights.astype(jnp.float64)
    safe_prior = jnp.where(prior_full > 0.0, prior_full, 1.0)
    likelihood_ratio = jnp.where(prior_full > 0.0, full_weights / safe_prior, 0.0)
    tilted_scenarios = _build_tilted_scenario_set(
        scenarios, active_host, active_tilted, resolved_numeric_id
    )
    predicted = reweight_result.predicted_observables
    target_arr = jnp.asarray(target_host, dtype=jnp.float64)
    residuals = predicted - target_arr
    resolved_evidence = (
        _default_scenario_evidence(
            scenarios.law.law_id,
            resolved_numeric_id,
            "maxent-entropy-pooling",
        )
        if evidence is None
        else evidence
    )
    return MaxEntScenarioTiltResult(
        scenarios=tilted_scenarios,
        weights=full_weights,
        likelihood_ratio=likelihood_ratio,
        predicted_moments=predicted,
        target_moments=target_arr,
        moment_residuals=residuals,
        max_moment_residual=jnp.max(jnp.abs(residuals)),
        relative_entropy=reweight_result.relative_entropy,
        effective_sample_size=reweight_result.effective_sample_size,
        effective_sample_fraction=reweight_result.effective_sample_fraction,
        within_convex_support=reweight_result.convex_support.within_support,
        support_valid=reweight_result.support_valid,
        converged=reweight_result.optimization_evidence.converged,
        reweighting_result=reweight_result,
        source_numeric_id=scenarios.numeric_id,
        evidence=resolved_evidence,
    )


@final
class _GuidedScoreDomainCallable(StrictModule):
    guided_score: GuidedScoreField
    context_labels: tuple[str, ...] = eqx.field(static=True)

    def __call__(
        self,
        state: Array,
        time: Array,
        *context_values: Array,
        key: PRNGKey | None = None,
    ) -> Array:
        context = ScoreContext(
            {
                label: value
                for label, value in zip(self.context_labels, context_values, strict=True)
            }
        )
        return self.guided_score(state, time, context=context, key=key)


def _guided_context_labels(guided_score: GuidedScoreField, /) -> tuple[str, ...]:
    base = guided_score.base
    labels: list[str] = list(base.context_labels)
    for item in guided_score.guidance:
        if isinstance(item, (TimeConditionedLikelihoodGuidance, PotentialGuidance)):
            for name in item.context_labels:
                if name not in labels:
                    labels.append(name)
        elif isinstance(item, ClassifierFreeGuidance):
            for name in (
                item.unconditional.context_labels + item.conditional.context_labels
            ):
                if name not in labels:
                    labels.append(name)
    return tuple(labels)


def _bind_guided_reverse_diffusion(
    reverse: ReverseDiffusion,
    guided_score: GuidedScoreField,
    /,
) -> ReverseDiffusion:
    base = guided_score.base
    context_labels = _guided_context_labels(guided_score)
    deps = (base.state_label, base.time_label, *context_labels)
    evaluator = _GuidedScoreDomainCallable(guided_score, context_labels)
    guided_function = DomainFunction(
        domain=base.function.domain,
        deps=deps,
        func=evaluator,
    )
    return ReverseDiffusion(
        reverse.process,
        guided_function,
        reverse.terminal_reference,
        score_id=guided_score.guided_score_id,
        dt0=reverse.dt0,
        wiener_tolerance=reverse.wiener_tolerance,
        state_label=base.state_label,
        time_label=base.time_label,
        context_labels=context_labels,
        solver=reverse.solver,
        stepsize_controller=reverse.stepsize_controller,
        adjoint=reverse.adjoint,
        rtol=reverse.rtol,
        atol=reverse.atol,
        max_steps=reverse.max_steps,
        precision=reverse.precision,
    )


def _generator_event_shape(generator: GenerativeTransportModel, /) -> tuple[int, ...]:
    if isinstance(generator, (ContinuousFlowLaw, ConditionalContinuousFlowLaw)):
        return tuple(generator.event_shape)
    return tuple(generator.process.state_shape)


def _generator_identity(generator: GenerativeTransportModel, /) -> str:
    if isinstance(generator, ConditionalContinuousFlowLaw):
        return generator.flow_law.flow_id
    if isinstance(generator, ContinuousFlowLaw):
        return generator.flow_id
    return generator.transport_id


def _validate_factor_indices(
    indices: Sequence[int],
    factor_count: int,
    name: str,
    /,
) -> tuple[int, ...]:
    resolved = tuple(nonnegative_integer(index, name) for index in indices)
    if any(index >= factor_count for index in resolved):
        raise ValueError(f"{name} indices must be strictly less than factor_count.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name} indices must be unique.")
    return tuple(sorted(resolved))


@final
class GenerativeScenarioAdapter(StrictModule):
    """Binds a continuous-flow or reverse-diffusion generator to a P- or stress law."""

    generator: GenerativeTransportModel
    guided_score: GuidedScoreField | None
    times: Array
    law: GenerativeScenarioLaw = eqx.field(static=True)
    factor_count: int = eqx.field(static=True)
    semantic_id: str = eqx.field(static=True)
    positive_factor_indices: tuple[int, ...] = eqx.field(static=True)
    monotone_decreasing_time_indices: tuple[int, ...] = eqx.field(static=True)
    arbitrage_tolerance: float = eqx.field(static=True)
    adapter_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        generator: GenerativeTransportModel,
        law: GenerativeScenarioLaw,
        /,
        *,
        times: ArrayLike,
        factor_count: int,
        semantic_id: str,
        guided_score: GuidedScoreField | None = None,
        positive_factor_indices: Sequence[int] = (),
        monotone_decreasing_time_indices: Sequence[int] = (),
        arbitrage_tolerance: float = 1.0e-9,
        adapter_id: str | None = None,
    ) -> None:
        if guided_score is not None and not isinstance(generator, ReverseDiffusion):
            raise TypeError(
                "guided_score is supported only when generator is ReverseDiffusion."
            )
        raw_times = jnp.asarray(times)
        if jnp.issubdtype(raw_times.dtype, jnp.complexfloating):
            raise TypeError("times must be real-valued.")
        times_arr = raw_times.astype(jnp.float64)
        if times_arr.ndim != 1 or times_arr.shape[0] == 0:
            raise ValueError("times must be a non-empty one-dimensional vector.")
        times_host = np.asarray(jax.device_get(times_arr))
        if not np.all(np.isfinite(times_host)) or (
            times_host.size > 1 and np.any(np.diff(times_host) <= 0.0)
        ):
            raise ValueError("times must be finite and strictly increasing.")

        factors = positive_integer(factor_count, "factor_count")
        time_count = times_arr.shape[0]
        event_shape = _generator_event_shape(generator)
        if event_shape not in ((time_count, factors), (time_count * factors,)):
            raise ValueError(
                f"Generator event shape {event_shape} is incompatible with "
                f"(time_count={time_count}, factor_count={factors})."
            )
        resolved_semantic = _token(semantic_id, "semantic_id")
        pos_indices = _validate_factor_indices(
            positive_factor_indices, factors, "positive_factor_indices"
        )
        mono_indices = _validate_factor_indices(
            monotone_decreasing_time_indices,
            factors,
            "monotone_decreasing_time_indices",
        )
        tol = _nonnegative_real(arbitrage_tolerance, "arbitrage_tolerance")
        resolved_adapter_id = (
            canonical_fingerprint(
                {
                    "kind": "finance-generative-scenario-adapter",
                    "generator_id": _generator_identity(generator),
                    "guided_score_id": (
                        None if guided_score is None else guided_score.guided_score_id
                    ),
                    "law_id": law.law_id,
                    "law_type": type(law).__name__,
                    "time_count": time_count,
                    "factor_count": factors,
                    "semantic_id": resolved_semantic,
                    "positive_factor_indices": list(pos_indices),
                    "monotone_decreasing_time_indices": list(mono_indices),
                    "arbitrage_tolerance": tol,
                }
            )
            if adapter_id is None
            else canonical_identifier(adapter_id, "adapter_id")
        )
        self.generator = generator
        self.guided_score = guided_score
        self.times = jax.lax.stop_gradient(times_arr)
        self.law = law
        self.factor_count = factors
        self.semantic_id = resolved_semantic
        self.positive_factor_indices = pos_indices
        self.monotone_decreasing_time_indices = mono_indices
        self.arbitrage_tolerance = tol
        self.adapter_id = resolved_adapter_id

    @property
    def time_count(self) -> int:
        return self.times.shape[0]


@final
class GenerativeScenarioAudit(StrictModule):
    """Post-sample finiteness, positivity, and static-monotonicity audit evidence."""

    all_finite: Array
    positivity_violation: Array
    minimum_positive_factor: Array
    positivity_passed: Array
    monotonicity_violation: Array
    monotonicity_passed: Array
    passed: Array
    positivity_checked: bool = eqx.field(static=True)
    monotonicity_checked: bool = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)


@final
class GenerativeScenarioResult(StrictModule):
    """Generated `FinancialScenarioSet` under P- or stress law with audit evidence."""

    scenarios: FinancialScenarioSet
    audit: GenerativeScenarioAudit
    generator_valid: Array
    generator_successful: Array
    accepted: Array
    context_id: str = eqx.field(static=True)
    generator_id: str = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)


def _audit_generated_paths(
    active_values: Array,
    adapter: GenerativeScenarioAdapter,
    generator_successful: Array,
    /,
) -> GenerativeScenarioAudit:
    all_finite = jnp.all(jnp.isfinite(active_values))
    tol = jnp.asarray(adapter.arbitrage_tolerance, dtype=jnp.float64)
    pos_checked = bool(adapter.positive_factor_indices)
    if pos_checked:
        pos_idx = jnp.asarray(adapter.positive_factor_indices, dtype=jnp.int32)
        pos_slice = active_values[:, :, pos_idx]
        min_pos = jnp.min(pos_slice)
        pos_violation = jnp.maximum(-min_pos, 0.0)
        pos_passed = all_finite & (min_pos > 0.0)
    else:
        min_pos = jnp.asarray(jnp.inf, dtype=jnp.float64)
        pos_violation = jnp.asarray(0.0, dtype=jnp.float64)
        pos_passed = jnp.asarray(True, dtype=jnp.bool_)

    mono_checked = bool(adapter.monotone_decreasing_time_indices) and (
        adapter.time_count > 1
    )
    if mono_checked:
        mono_idx = jnp.asarray(adapter.monotone_decreasing_time_indices, dtype=jnp.int32)
        mono_slice = active_values[:, :, mono_idx]
        increases = jnp.diff(mono_slice, axis=1)
        mono_violation = jnp.maximum(jnp.max(increases), 0.0)
        mono_passed = all_finite & (mono_violation <= tol)
    else:
        mono_violation = jnp.asarray(0.0, dtype=jnp.float64)
        mono_passed = jnp.asarray(True, dtype=jnp.bool_)

    passed = generator_successful & all_finite & pos_passed & mono_passed
    return GenerativeScenarioAudit(
        all_finite=all_finite,
        positivity_violation=pos_violation,
        minimum_positive_factor=min_pos,
        positivity_passed=pos_passed,
        monotonicity_violation=mono_violation,
        monotonicity_passed=mono_passed,
        passed=passed,
        positivity_checked=pos_checked,
        monotonicity_checked=mono_checked,
        tolerance=adapter.arbitrage_tolerance,
    )


def _sample_from_generator(
    adapter: GenerativeScenarioAdapter,
    key: PRNGKey,
    count: int,
    context: ScoreContext | None,
    /,
) -> tuple[Array, Array, Array, str, str]:
    generator = adapter.generator
    if isinstance(generator, ConditionalContinuousFlowLaw):
        if context is not None:
            raise ValueError(
                "ConditionalContinuousFlowLaw carries a fixed context; omit context."
            )
        sample = generator.flow_law.sample_with_diagnostics(key, (count,))
        return (
            sample.final_states.astype(jnp.float64),
            sample.valid,
            sample.successful,
            generator.context_id,
            generator.flow_law.flow_id,
        )
    if isinstance(generator, ContinuousFlowLaw):
        if context is not None:
            raise ValueError(
                "Unconditional ContinuousFlowLaw does not accept ScoreContext."
            )
        sample = generator.sample_with_diagnostics(key, (count,))
        return (
            sample.final_states.astype(jnp.float64),
            sample.valid,
            sample.successful,
            "unconditional",
            generator.flow_id,
        )
    active_reverse = (
        generator
        if adapter.guided_score is None
        else _bind_guided_reverse_diffusion(generator, adapter.guided_score)
    )
    diff_result = active_reverse.sample_with_diagnostics(key, (count,), context=context)
    return (
        diff_result.final_states.astype(jnp.float64),
        diff_result.valid,
        diff_result.successful,
        diff_result.context_id,
        active_reverse.transport_id,
    )


@checked
def sample_conditional_scenarios(
    adapter: GenerativeScenarioAdapter,
    key: PRNGKey,
    num_scenarios: int,
    /,
    *,
    numeric_id: str,
    context: ScoreContext | None = None,
    evidence: FinanceEvidenceBinding | None = None,
) -> GenerativeScenarioResult:
    """Sample a `FinancialScenarioSet` under explicit P- or stress law with audit."""
    count = positive_integer(num_scenarios, "num_scenarios")
    resolved_numeric_id = _token(numeric_id, "numeric_id")
    raw_states, gen_valid, gen_successful, context_id, generator_id = (
        _sample_from_generator(adapter, key, count, context)
    )
    paths = raw_states.reshape((count, adapter.time_count, adapter.factor_count))
    row_finite = jnp.all(jnp.isfinite(paths), axis=(1, 2))
    row_usable = gen_valid & row_finite
    usable_host = np.flatnonzero(np.asarray(jax.device_get(row_usable)))
    if usable_host.size == 0:
        raise ValueError(
            "Generative scenario model produced no finite valid realizations."
        )
    usable_idx = jnp.asarray(usable_host, dtype=jnp.int32)
    active_paths = paths[usable_idx]
    kept_count = usable_host.size
    compact_values = (
        jnp.zeros((count, adapter.time_count, adapter.factor_count), dtype=jnp.float64)
        .at[:kept_count]
        .set(active_paths)
    )
    compact_valid = (
        jnp.zeros((count, adapter.time_count), dtype=jnp.bool_)
        .at[:kept_count, :]
        .set(True)
    )
    compact_weights = (
        jnp.zeros((count,), dtype=jnp.float64).at[:kept_count].set(1.0 / kept_count)
    )
    scenarios = FinancialScenarioSet(
        compact_values,
        compact_weights,
        adapter.times,
        compact_valid,
        adapter.law,
        adapter.semantic_id,
        resolved_numeric_id,
    )
    all_rows_ok = gen_successful & jnp.all(row_usable)
    audit = _audit_generated_paths(active_paths, adapter, all_rows_ok)
    accepted = all_rows_ok & audit.passed
    resolved_evidence = (
        _default_scenario_evidence(
            adapter.law.law_id,
            adapter.adapter_id,
            f"generative-scenarios:{context_id}",
        )
        if evidence is None
        else evidence
    )
    return GenerativeScenarioResult(
        scenarios=scenarios,
        audit=audit,
        generator_valid=row_usable,
        generator_successful=all_rows_ok,
        accepted=accepted,
        context_id=context_id,
        generator_id=generator_id,
        evidence=resolved_evidence,
    )


__all__ = [
    "GenerativeScenarioAdapter",
    "GenerativeScenarioAudit",
    "GenerativeScenarioLaw",
    "GenerativeScenarioResult",
    "GenerativeTransportModel",
    "MaxEntCovarianceAction",
    "MaxEntScenarioTiltResult",
    "WassersteinReductionMethod",
    "WassersteinScenarioReductionResult",
    "reduce_scenarios_wasserstein",
    "sample_conditional_scenarios",
    "tilt_scenarios_maxent",
]
