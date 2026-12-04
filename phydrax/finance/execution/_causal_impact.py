#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Causal market-impact deconfounding and off-policy execution evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...causal import (
    AssignmentKind,
    AssumptionDisposition,
    AssumptionKind,
    AssumptionLedger,
    binary_instrument_late,
    bounded_bias_sensitivity,
    CausalAssumption,
    CausalDAG,
    CausalDataset,
    CausalEstimate,
    CausalProblem,
    CausalQuery,
    CausalSchema,
    CausalStudyDesign,
    CausalVariable,
    CrossFittedNuisanceResult,
    e_value,
    estimate_aipw,
    EstimationStatus,
    EstimatorKind,
    evaluate_overlap,
    fit_cross_fitted_nuisance,
    fit_marginal_structural_model,
    IdentificationCertificate,
    identify_causal_effect,
    issue_identification_certificate,
    NuisancePlan,
    OverlapPolicy,
    OverlapResult,
    SensitivityResult,
    TargetPopulation,
    tmle_ate,
    TreatmentContrast,
    TreatmentRegime,
    VariableScale,
)
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    LinearSolvePolicy,
    LinearSystem,
    prepare,
    solve,
)
from ...ml import AbstractRecipe, FeatureSchema, MLBatch, TargetSchema
from ...ml.linear import LogisticRegressionRecipe, RidgeRecipe
from ...ml.model_selection import KFoldPlan
from ...typing import checked, parse, PRNGKey
from ..core import FinanceEvidenceBinding, PhysicalLaw


type ImpactEstimatorKind = Literal["aipw", "tmle", "msm", "iv"]
type OutcomeAggregation = Literal["sum", "terminal"]
type MSMModelKind = Literal["cumulative", "per_slice"]

_RESERVED_COLUMNS = frozenset({"execution_action", "price_change"})
_EVALUE_SMD_SCALE = 0.91


def _validate_confidence(confidence_level: float) -> float:
    level = float(confidence_level)
    if not isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must lie strictly in (0, 1).")
    return level


def _validate_positive_margin(value: float, name: str) -> float:
    resolved = float(value)
    if not isfinite(resolved) or not 0.0 < resolved < 0.5:
        raise ValueError(f"{name} must lie strictly in (0, 0.5).")
    return resolved


def _validate_finite_scalar_float(value: float, name: str) -> float:
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{name} must be finite.")
    return resolved


def _as_real_array(value: ArrayLike, name: str) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{name} must be real-valued numeric.")
    return array.astype(inexact_result_type(array))


def _as_int_array(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if array.dtype == jnp.dtype(jnp.bool_) or not jnp.issubdtype(
        array.dtype, jnp.integer
    ):
        raise TypeError(f"{name} must be an integer array.")
    return array


def _as_timestamp_array(value: ArrayLike, name: str, /) -> Array:
    array = _as_int_array(value, name)
    if array.dtype == jnp.dtype(jnp.uint64) and np.any(
        np.asarray(array) > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{name} values must fit in signed 64-bit nanoseconds.")
    return array.astype(jnp.int64)


def _validate_covariate_names(
    names: Sequence[str] | None,
    count: int,
) -> tuple[str, ...]:
    if names is None:
        return tuple(f"covariate_{index}" for index in range(count))
    if isinstance(names, (str, bytes)):
        raise TypeError("covariate_names must be a sequence of strings.")
    resolved = tuple(str(item).strip() for item in names)
    if len(resolved) != count:
        raise ValueError("covariate_names length must match pre_trade_covariates.")
    if any(not item for item in resolved) or len(set(resolved)) != count:
        raise ValueError("covariate_names must be unique non-empty identifiers.")
    if any(item in _RESERVED_COLUMNS for item in resolved):
        raise ValueError("covariate_names cannot use reserved execution column names.")
    return resolved


def _validate_instrument(
    instrument: ArrayLike | None,
    n_slices: int,
    active: np.ndarray,
) -> Array | None:
    if instrument is None:
        return None
    raw = jnp.asarray(instrument)
    if raw.shape != (n_slices,):
        raise ValueError("instrument must have shape (n_slices,).")
    host = np.asarray(raw)
    if raw.dtype == jnp.dtype(jnp.bool_):
        return raw
    if not np.all(np.isfinite(host[active])) or not np.all(
        (host[active] == 0) | (host[active] == 1)
    ):
        raise ValueError("instrument must be binary (bool or 0/1) on active slices.")
    return jnp.asarray(host.astype(np.bool_), dtype=jnp.bool_)


def _validate_slice_arrays(
    pre_trade_covariates: ArrayLike,
    signed_trade_sizes: ArrayLike,
    post_trade_price_changes: ArrayLike,
    valid_mask: ArrayLike | None,
) -> tuple[Array, Array, Array, Array, np.ndarray]:
    covariates = _as_real_array(pre_trade_covariates, "pre_trade_covariates")
    sizes = _as_real_array(signed_trade_sizes, "signed_trade_sizes")
    changes = _as_real_array(post_trade_price_changes, "post_trade_price_changes")
    if covariates.ndim != 2 or covariates.shape[0] < 1 or covariates.shape[1] < 1:
        raise ValueError(
            "pre_trade_covariates must have nonempty shape (n_slices, n_covariates)."
        )
    n_slices = covariates.shape[0]
    if sizes.shape != (n_slices,) or changes.shape != (n_slices,):
        raise ValueError(
            "signed_trade_sizes and post_trade_price_changes must have shape (n_slices,)."
        )
    common_dtype = jnp.result_type(covariates.dtype, sizes.dtype, changes.dtype)
    covariates = covariates.astype(common_dtype)
    sizes = sizes.astype(common_dtype)
    changes = changes.astype(common_dtype)
    if valid_mask is None:
        mask = jnp.ones((n_slices,), dtype=jnp.bool_)
    else:
        mask = jnp.asarray(valid_mask)
        if mask.shape != (n_slices,) or mask.dtype != jnp.dtype(jnp.bool_):
            raise TypeError("valid_mask must be a boolean vector of length n_slices.")
    active = np.asarray(mask)
    if not bool(np.any(active)):
        raise ValueError("valid_mask must retain at least one active execution slice.")
    if (
        not np.all(np.isfinite(np.asarray(covariates)[active]))
        or not np.all(np.isfinite(np.asarray(sizes)[active]))
        or not np.all(np.isfinite(np.asarray(changes)[active]))
    ):
        raise ValueError("Active execution slice arrays must be finite.")
    return covariates, sizes, changes, mask, active


def _validate_slice_clocks_and_episodes(
    *,
    n_slices: int,
    active: np.ndarray,
    instrument: ArrayLike | None,
    slice_times_ns: ArrayLike | None,
    available_times_ns: ArrayLike | None,
    episode_ids: ArrayLike | None,
) -> tuple[Array | None, Array | None, Array | None, Array | None]:
    inst = _validate_instrument(instrument, n_slices, active)
    slice_t = (
        None
        if slice_times_ns is None
        else _as_timestamp_array(slice_times_ns, "slice_times_ns")
    )
    avail_t = (
        None
        if available_times_ns is None
        else _as_timestamp_array(available_times_ns, "available_times_ns")
    )
    episodes = None if episode_ids is None else _as_int_array(episode_ids, "episode_ids")
    if slice_t is not None and slice_t.shape != (n_slices,):
        raise ValueError("slice_times_ns must have shape (n_slices,).")
    if avail_t is not None and avail_t.shape != (n_slices,):
        raise ValueError("available_times_ns must have shape (n_slices,).")
    if episodes is not None and episodes.shape != (n_slices,):
        raise ValueError("episode_ids must have shape (n_slices,).")
    if slice_t is not None and avail_t is not None:
        if np.any(np.asarray(avail_t)[active] > np.asarray(slice_t)[active]):
            raise ValueError(
                "Point-in-time violation: available_times_ns exceeds slice_times_ns."
            )
    return inst, slice_t, avail_t, episodes


@final
class CausalImpactDataset(StrictModule):
    """Point-in-time bitemporal execution slices bound to a PhysicalLaw.

    All fields are strictly abstract and venue-agnostic: pre-trade covariates
    are validated to satisfy point-in-time availability (``available_times_ns <=
    slice_times_ns``) when both clocks are supplied.
    """

    pre_trade_covariates: Array
    signed_trade_sizes: Array
    post_trade_price_changes: Array
    valid_mask: Array
    instrument: Array | None
    slice_times_ns: Array | None
    available_times_ns: Array | None
    episode_ids: Array | None
    covariate_names: tuple[str, ...] = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    n_slices: int = eqx.field(static=True)
    n_covariates: int = eqx.field(static=True)
    dataset_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        pre_trade_covariates: ArrayLike,
        signed_trade_sizes: ArrayLike,
        post_trade_price_changes: ArrayLike,
        law: PhysicalLaw,
        evidence: FinanceEvidenceBinding,
        valid_mask: ArrayLike | None = None,
        instrument: ArrayLike | None = None,
        slice_times_ns: ArrayLike | None = None,
        available_times_ns: ArrayLike | None = None,
        episode_ids: ArrayLike | None = None,
        covariate_names: Sequence[str] | None = None,
    ) -> None:
        covariates, sizes, changes, mask, active = _validate_slice_arrays(
            pre_trade_covariates,
            signed_trade_sizes,
            post_trade_price_changes,
            valid_mask,
        )
        n_slices, n_covariates = covariates.shape
        inst, slice_t, avail_t, episodes = _validate_slice_clocks_and_episodes(
            n_slices=n_slices,
            active=active,
            instrument=instrument,
            slice_times_ns=slice_times_ns,
            available_times_ns=available_times_ns,
            episode_ids=episode_ids,
        )
        names = _validate_covariate_names(covariate_names, n_covariates)
        payload = {
            "kind": "causal-impact-dataset",
            "covariate_names": names,
            "covariates": covariates,
            "signed_trade_sizes": sizes,
            "post_trade_price_changes": changes,
            "valid_mask": mask,
            "instrument": inst,
            "slice_times_ns": slice_t,
            "available_times_ns": avail_t,
            "episode_ids": episodes,
            "law_id": law.law_id,
            "evidence_id": evidence.binding_id,
        }
        self.pre_trade_covariates = covariates
        self.signed_trade_sizes = sizes
        self.post_trade_price_changes = changes
        self.valid_mask = mask
        self.instrument = inst
        self.slice_times_ns = slice_t
        self.available_times_ns = avail_t
        self.episode_ids = episodes
        self.covariate_names = names
        self.law = law
        self.evidence = evidence
        self.n_slices = n_slices
        self.n_covariates = n_covariates
        self.dataset_id = canonical_fingerprint(payload)


@final
class CausalImpactEstimate(StrictModule):
    """Causal price-impact estimate with overlap, E-value, and PhysicalLaw provenance."""

    effect: Array
    standard_error: Array
    interval_lower: Array
    interval_upper: Array
    e_value: Array
    e_value_ci: Array
    exposure_contrast: Array
    per_unit_impact: Array
    effective_sample_size: Array
    successful: Array
    overlap: OverlapResult | None
    causal_estimate: CausalEstimate | None
    influence: Array | None
    msm_coefficients: Array | None
    first_stage: Array | None
    reduced_form: Array | None
    estimator: ImpactEstimatorKind = eqx.field(static=True)
    identification_basis: str = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    dataset_id: str = eqx.field(static=True)
    certificate_id: str | None = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


@final
class OffPolicyExecutionResult(StrictModule):
    """Dynamic off-policy execution value with bounded-bias confounding sensitivity."""

    policy_value: Array
    observed_value: Array
    value_gain: Array
    adherence_rate: Array
    effective_sample_size: Array
    sensitivity: SensitivityResult
    successful: Array
    outcome_aggregation: OutcomeAggregation = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    dataset_id: str = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _default_assumptions() -> AssumptionLedger:
    return AssumptionLedger(
        CausalAssumption(
            kind=kind,
            disposition=AssumptionDisposition.DECLARED,
            statement=f"Declared {kind.value} for point-in-time execution impact analysis.",
        )
        for kind in (
            AssumptionKind.CONSISTENCY,
            AssumptionKind.POSITIVITY,
            AssumptionKind.NO_INTERFERENCE,
            AssumptionKind.CAUSAL_MARKOV,
        )
    )


def _default_nuisance_plan() -> NuisancePlan:
    return NuisancePlan(
        outcome_recipe=RidgeRecipe(alpha=1.0e-5, fit_intercept=True),
        propensity_recipe=LogisticRegressionRecipe(
            l2_strength=1.0e-2,
            fit_intercept=True,
            max_iterations=1000,
            tolerance=1.0e-7,
        ),
        split_plan=KFoldPlan(5, shuffle=False),
    )


def _default_overlap_policy() -> OverlapPolicy:
    return OverlapPolicy(
        minimum_propensity=0.01,
        maximum_inverse_weight=100.0,
        minimum_effective_sample_size=10.0,
    )


def _compute_e_values(
    effect: Array,
    interval_lower: Array,
    interval_upper: Array,
    active_outcomes: Array,
    successful: Array,
) -> tuple[Array, Array]:
    dtype = effect.dtype
    sd = jnp.std(active_outcomes, ddof=1)
    valid = successful & jnp.isfinite(effect) & jnp.isfinite(sd) & (sd > 0.0)
    safe_sd = jnp.where(valid, sd, jnp.asarray(1.0, dtype=dtype))
    safe_effect = jnp.where(valid, jnp.abs(effect), jnp.asarray(0.0, dtype=dtype))
    point_rr = jnp.exp(jnp.minimum(_EVALUE_SMD_SCALE * safe_effect / safe_sd, 50.0))
    ev_point = jnp.where(valid, e_value(point_rr), jnp.asarray(jnp.nan, dtype=dtype))
    ci_bound = jnp.where(
        interval_lower > 0.0,
        interval_lower,
        jnp.where(interval_upper < 0.0, -interval_upper, jnp.asarray(0.0, dtype=dtype)),
    )
    ci_valid = valid & jnp.isfinite(ci_bound)
    safe_ci = jnp.where(ci_valid, ci_bound, jnp.asarray(0.0, dtype=dtype))
    ci_rr = jnp.exp(jnp.minimum(_EVALUE_SMD_SCALE * safe_ci / safe_sd, 50.0))
    ev_ci = jnp.where(ci_valid, e_value(ci_rr), jnp.asarray(jnp.nan, dtype=dtype))
    return ev_point, ev_ci


def _influence_standard_error(
    influence: Array,
    episode_ids: Array | None,
    active_mask: Array,
) -> tuple[Array, Array]:
    """Compute IID or cluster-robust (by episode_ids) SE from an active influence vector."""
    dtype = influence.dtype
    n_active = influence.shape[0]
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    if episode_ids is None:
        if n_active < 2:
            return nan_scalar, jnp.asarray(False, dtype=jnp.bool_)
        se = jnp.std(influence, ddof=1) / jnp.sqrt(
            jnp.asarray(float(n_active), dtype=dtype)
        )
        return se, jnp.isfinite(se)
    active_episodes = np.asarray(episode_ids)[np.asarray(active_mask)]
    unique_clusters, inverse = np.unique(active_episodes, return_inverse=True)
    n_clusters = unique_clusters.size
    if n_clusters < 2:
        return nan_scalar, jnp.asarray(False, dtype=jnp.bool_)
    contribution = influence / jnp.asarray(float(n_active), dtype=dtype)
    cluster_totals = (
        jnp.zeros((n_clusters,), dtype=dtype)
        .at[jnp.asarray(inverse, dtype=jnp.int32)]
        .add(contribution)
    )
    cluster_totals = cluster_totals - jnp.mean(cluster_totals)
    scale = jnp.asarray(float(n_clusters) / float(n_clusters - 1), dtype=dtype)
    se = jnp.sqrt(scale * jnp.sum(jnp.square(cluster_totals)))
    return se, jnp.isfinite(se)


def _adjusted_exposure_contrast(
    dataset: CausalImpactDataset,
    *,
    schema: CausalSchema,
    graph: CausalDAG,
    covariate_columns: tuple[Array, ...],
    clean_action: Array,
    nuisance: CrossFittedNuisanceResult,
    overlap: OverlapResult,
    nuisance_plan: NuisancePlan,
    overlap_policy: OverlapPolicy,
    key: PRNGKey,
) -> Array:
    """Compute AIPW covariate-adjusted exposure contrast E[D(1) - D(0)] for Wald per-unit impact."""
    dtype = dataset.signed_trade_sizes.dtype
    if not bool(np.asarray(nuisance.successful)) or not bool(
        np.asarray(overlap.successful)
    ):
        return jnp.asarray(jnp.nan, dtype=dtype)
    clean_exposure = jnp.where(dataset.valid_mask, dataset.signed_trade_sizes, 0.0)
    exposure_dataset = CausalDataset(
        schema=schema,
        values=covariate_columns + (clean_action, clean_exposure),
        sample_mask=dataset.valid_mask,
        cluster_id=dataset.episode_ids,
    )
    exposure_design = CausalStudyDesign(
        schema=schema,
        assignment_kind=AssignmentKind.OBSERVATIONAL,
        assignment_variable="execution_action",
        exposure_variable="execution_action",
        source_population_id=dataset.law.law_id,
        assumptions=_default_assumptions(),
        no_interference=True,
        known_assignment_probability=nuisance.propensity_active,
    )
    exposure_query = CausalQuery(
        schema=schema,
        outcome_variable="price_change",
        contrast=TreatmentContrast(
            active=TreatmentRegime(exposure_variable="execution_action", value=1),
            reference=TreatmentRegime(exposure_variable="execution_action", value=0),
        ),
        population=TargetPopulation(source_population_id=dataset.law.law_id),
    )
    exposure_problem = CausalProblem(
        dataset=exposure_dataset,
        design=exposure_design,
        query=exposure_query,
    )
    exposure_id = identify_causal_effect(
        exposure_problem,
        graph,
        adjustment_set=dataset.covariate_names,
    )
    exposure_cert = issue_identification_certificate(exposure_id, exposure_problem)
    exposure_nuisance = fit_cross_fitted_nuisance(
        exposure_problem,
        exposure_cert,
        nuisance_plan,
        key=key,
    )
    exposure_overlap = evaluate_overlap(
        exposure_problem,
        exposure_nuisance,
        overlap_policy,
    )
    exposure_est = estimate_aipw(
        exposure_problem,
        exposure_cert,
        exposure_nuisance,
        exposure_overlap,
    )
    return jnp.where(
        exposure_est.successful,
        exposure_est.effect.astype(dtype),
        jnp.asarray(jnp.nan, dtype=dtype),
    )


def _prepare_slice_nuisance(
    dataset: CausalImpactDataset,
    *,
    nuisance_plan: NuisancePlan | None,
    overlap_policy: OverlapPolicy | None,
    treatment_threshold: float,
    known_propensity: ArrayLike | None,
    key: PRNGKey,
) -> tuple[
    CausalProblem,
    IdentificationCertificate,
    CrossFittedNuisanceResult,
    OverlapResult,
    Array,
    Array,
]:
    threshold = _validate_finite_scalar_float(treatment_threshold, "treatment_threshold")
    action_bool = dataset.signed_trade_sizes > threshold
    action_int = action_bool.astype(jnp.int32)
    covariate_vars = tuple(
        CausalVariable(name=name, scale=VariableScale.CONTINUOUS)
        for name in dataset.covariate_names
    )
    schema = CausalSchema(
        covariate_vars
        + (
            CausalVariable(name="execution_action", scale=VariableScale.BINARY),
            CausalVariable(name="price_change", scale=VariableScale.CONTINUOUS),
        )
    )
    directed_edges = (
        tuple((name, "execution_action") for name in dataset.covariate_names)
        + tuple((name, "price_change") for name in dataset.covariate_names)
        + (("execution_action", "price_change"),)
    )
    graph = CausalDAG(schema=schema, directed_edges=directed_edges)
    covariate_columns = tuple(
        jnp.where(dataset.valid_mask, dataset.pre_trade_covariates[:, idx], 0.0)
        for idx in range(dataset.n_covariates)
    )
    clean_outcome = jnp.where(dataset.valid_mask, dataset.post_trade_price_changes, 0.0)
    clean_action = jnp.where(
        dataset.valid_mask, action_int, jnp.asarray(0, dtype=jnp.int32)
    )
    causal_dataset = CausalDataset(
        schema=schema,
        values=covariate_columns + (clean_action, clean_outcome),
        sample_mask=dataset.valid_mask,
        cluster_id=dataset.episode_ids,
    )
    known = None if known_propensity is None else jnp.asarray(known_propensity)
    design = CausalStudyDesign(
        schema=schema,
        assignment_kind=AssignmentKind.OBSERVATIONAL,
        assignment_variable="execution_action",
        exposure_variable="execution_action",
        source_population_id=dataset.law.law_id,
        assumptions=_default_assumptions(),
        no_interference=True,
        known_assignment_probability=known,
    )
    query = CausalQuery(
        schema=schema,
        outcome_variable="price_change",
        contrast=TreatmentContrast(
            active=TreatmentRegime(exposure_variable="execution_action", value=1),
            reference=TreatmentRegime(exposure_variable="execution_action", value=0),
        ),
        population=TargetPopulation(source_population_id=dataset.law.law_id),
    )
    problem = CausalProblem(dataset=causal_dataset, design=design, query=query)
    identification = identify_causal_effect(
        problem,
        graph,
        adjustment_set=dataset.covariate_names,
    )
    certificate = issue_identification_certificate(identification, problem)
    plan = _default_nuisance_plan() if nuisance_plan is None else nuisance_plan
    policy = _default_overlap_policy() if overlap_policy is None else overlap_policy
    nuisance = fit_cross_fitted_nuisance(problem, certificate, plan, key=key)
    overlap = evaluate_overlap(problem, nuisance, policy)
    exposure_contrast = _adjusted_exposure_contrast(
        dataset,
        schema=schema,
        graph=graph,
        covariate_columns=covariate_columns,
        clean_action=clean_action,
        nuisance=nuisance,
        overlap=overlap,
        nuisance_plan=plan,
        overlap_policy=policy,
        key=key,
    )
    return problem, certificate, nuisance, overlap, action_bool, exposure_contrast


def _build_impact_estimate(
    *,
    estimator: ImpactEstimatorKind,
    effect: Array,
    standard_error: Array,
    interval_lower: Array,
    interval_upper: Array,
    e_val: Array,
    e_val_ci: Array,
    exposure_contrast: Array,
    per_unit_impact: Array,
    effective_sample_size: Array,
    successful: Array,
    overlap: OverlapResult | None,
    causal_estimate: CausalEstimate | None,
    influence: Array | None,
    msm_coefficients: Array | None,
    first_stage: Array | None,
    reduced_form: Array | None,
    identification_basis: str,
    dataset: CausalImpactDataset,
    certificate_id: str | None,
    reason: str,
) -> CausalImpactEstimate:
    payload = {
        "kind": "causal-impact-estimate",
        "estimator": estimator,
        "effect": effect,
        "standard_error": standard_error,
        "e_value": e_val,
        "successful": successful,
        "identification_basis": identification_basis,
        "dataset_id": dataset.dataset_id,
        "certificate_id": certificate_id,
        "law_id": dataset.law.law_id,
        "evidence_id": dataset.evidence.binding_id,
        "reason": reason,
    }
    return CausalImpactEstimate(
        effect=effect,
        standard_error=standard_error,
        interval_lower=interval_lower,
        interval_upper=interval_upper,
        e_value=e_val,
        e_value_ci=e_val_ci,
        exposure_contrast=exposure_contrast,
        per_unit_impact=per_unit_impact,
        effective_sample_size=effective_sample_size,
        successful=successful,
        overlap=overlap,
        causal_estimate=causal_estimate,
        influence=influence,
        msm_coefficients=msm_coefficients,
        first_stage=first_stage,
        reduced_form=reduced_form,
        estimator=estimator,
        identification_basis=identification_basis,
        law=dataset.law,
        evidence=dataset.evidence,
        dataset_id=dataset.dataset_id,
        certificate_id=certificate_id,
        reason=reason,
        result_id=canonical_fingerprint(payload),
    )


@checked
def estimate_impact_aipw(
    dataset: CausalImpactDataset,
    /,
    *,
    nuisance_plan: NuisancePlan | None = None,
    overlap_policy: OverlapPolicy | None = None,
    treatment_threshold: float = 0.0,
    confidence_level: float = 0.95,
    known_propensity: ArrayLike | None = None,
    key: PRNGKey,
) -> CausalImpactEstimate:
    """Cross-fitted doubly robust AIPW estimation of causal price impact."""

    confidence = _validate_confidence(confidence_level)
    problem, certificate, nuisance, overlap, _, contrast = _prepare_slice_nuisance(
        dataset,
        nuisance_plan=nuisance_plan,
        overlap_policy=overlap_policy,
        treatment_threshold=treatment_threshold,
        known_propensity=known_propensity,
        key=key,
    )
    estimate = estimate_aipw(
        problem,
        certificate,
        nuisance,
        overlap,
        confidence_level=confidence,
    )
    active_outcomes = dataset.post_trade_price_changes[dataset.valid_mask]
    successful = estimate.successful
    ev_point, ev_ci = _compute_e_values(
        estimate.effect,
        estimate.interval_lower,
        estimate.interval_upper,
        active_outcomes,
        successful,
    )
    valid_unit = successful & jnp.isfinite(contrast) & (jnp.abs(contrast) > 0.0)
    per_unit = jnp.where(
        valid_unit,
        estimate.effect / jnp.where(valid_unit, contrast, 1.0),
        jnp.asarray(jnp.nan, dtype=estimate.effect.dtype),
    )
    ess = jnp.minimum(
        overlap.active_effective_sample_size,
        overlap.reference_effective_sample_size,
    )
    reason = (
        "Cross-fitted AIPW impact estimation succeeded."
        if bool(np.asarray(successful))
        else f"Cross-fitted AIPW failed with status {EstimationStatus(int(np.asarray(estimate.status))).name}."
    )
    return _build_impact_estimate(
        estimator="aipw",
        effect=estimate.effect,
        standard_error=estimate.standard_error,
        interval_lower=estimate.interval_lower,
        interval_upper=estimate.interval_upper,
        e_val=ev_point,
        e_val_ci=ev_ci,
        exposure_contrast=contrast,
        per_unit_impact=per_unit,
        effective_sample_size=ess,
        successful=successful,
        overlap=overlap,
        causal_estimate=estimate,
        influence=estimate.influence,
        msm_coefficients=None,
        first_stage=None,
        reduced_form=None,
        identification_basis=certificate.basis.value,
        dataset=dataset,
        certificate_id=certificate.certificate_id,
        reason=reason,
    )


@checked
def estimate_impact_tmle(
    dataset: CausalImpactDataset,
    /,
    *,
    nuisance_plan: NuisancePlan | None = None,
    overlap_policy: OverlapPolicy | None = None,
    treatment_threshold: float = 0.0,
    confidence_level: float = 0.95,
    known_propensity: ArrayLike | None = None,
    key: PRNGKey,
) -> CausalImpactEstimate:
    """One-step TMLE estimation of causal price impact with influence-curve SE."""

    confidence = _validate_confidence(confidence_level)
    policy = _default_overlap_policy() if overlap_policy is None else overlap_policy
    _, certificate, nuisance, overlap, action_bool, contrast = _prepare_slice_nuisance(
        dataset,
        nuisance_plan=nuisance_plan,
        overlap_policy=policy,
        treatment_threshold=treatment_threshold,
        known_propensity=known_propensity,
        key=key,
    )
    dtype = dataset.post_trade_price_changes.dtype
    ess = jnp.minimum(
        overlap.active_effective_sample_size,
        overlap.reference_effective_sample_size,
    )
    if not bool(np.asarray(nuisance.successful)) or not bool(
        np.asarray(overlap.successful)
    ):
        nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
        reason = (
            "Cross-fitted nuisance estimation failed prior to TMLE targeting."
            if not bool(np.asarray(nuisance.successful))
            else "Finite-sample overlap check failed prior to TMLE targeting."
        )
        return _build_impact_estimate(
            estimator="tmle",
            effect=nan_scalar,
            standard_error=nan_scalar,
            interval_lower=nan_scalar,
            interval_upper=nan_scalar,
            e_val=nan_scalar,
            e_val_ci=nan_scalar,
            exposure_contrast=contrast,
            per_unit_impact=nan_scalar,
            effective_sample_size=ess,
            successful=jnp.asarray(False, dtype=jnp.bool_),
            overlap=overlap,
            causal_estimate=None,
            influence=None,
            msm_coefficients=None,
            first_stage=None,
            reduced_form=None,
            identification_basis=certificate.basis.value,
            dataset=dataset,
            certificate_id=certificate.certificate_id,
            reason=reason,
        )
    active = dataset.valid_mask
    active_outcomes = dataset.post_trade_price_changes[active]
    active_treatment = action_bool[active]
    propensity = nuisance.propensity_active[active]
    tmle_res = tmle_ate(
        active_outcomes,
        active_treatment,
        nuisance.outcome_active[active],
        nuisance.outcome_reference[active],
        propensity,
        minimum_probability=policy.minimum_propensity,
    )
    standard_error, cluster_ok = _influence_standard_error(
        tmle_res.influence_curve,
        dataset.episode_ids,
        active,
    )
    quantile = jax.scipy.special.ndtri(0.5 + confidence / 2.0)
    lower = tmle_res.treatment_effect - quantile * standard_error
    upper = tmle_res.treatment_effect + quantile * standard_error
    successful = tmle_res.successful & cluster_ok & jnp.isfinite(standard_error)
    effect = jnp.where(
        successful, tmle_res.treatment_effect, jnp.asarray(jnp.nan, dtype=dtype)
    )
    lower = jnp.where(successful, lower, jnp.asarray(jnp.nan, dtype=dtype))
    upper = jnp.where(successful, upper, jnp.asarray(jnp.nan, dtype=dtype))
    ev_point, ev_ci = _compute_e_values(
        effect,
        lower,
        upper,
        active_outcomes,
        successful,
    )
    valid_unit = successful & jnp.isfinite(contrast) & (jnp.abs(contrast) > 0.0)
    per_unit = jnp.where(
        valid_unit,
        effect / jnp.where(valid_unit, contrast, 1.0),
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    reason = (
        "One-step cross-fitted TMLE impact estimation succeeded."
        if bool(np.asarray(successful))
        else (
            "Insufficient active episodes for cluster-robust TMLE standard error."
            if not bool(np.asarray(cluster_ok))
            else "TMLE targeting produced non-finite influence or standard error."
        )
    )
    return _build_impact_estimate(
        estimator="tmle",
        effect=effect,
        standard_error=standard_error,
        interval_lower=lower,
        interval_upper=upper,
        e_val=ev_point,
        e_val_ci=ev_ci,
        exposure_contrast=contrast,
        per_unit_impact=per_unit,
        effective_sample_size=ess,
        successful=successful,
        overlap=overlap,
        causal_estimate=None,
        influence=tmle_res.influence_curve,
        msm_coefficients=None,
        first_stage=None,
        reduced_form=None,
        identification_basis=certificate.basis.value,
        dataset=dataset,
        certificate_id=certificate.certificate_id,
        reason=reason,
    )


def _assemble_longitudinal_panel(
    dataset: CausalImpactDataset,
    *,
    outcome_aggregation: OutcomeAggregation,
    treatment_threshold: float,
) -> tuple[Array, Array, Array]:
    active_idx = np.flatnonzero(np.asarray(dataset.valid_mask))
    covariates_host = np.asarray(dataset.pre_trade_covariates)
    sizes_host = np.asarray(dataset.signed_trade_sizes)
    changes_host = np.asarray(dataset.post_trade_price_changes)
    times_host = (
        None if dataset.slice_times_ns is None else np.asarray(dataset.slice_times_ns)
    )
    if dataset.episode_ids is None:
        cov_panel = covariates_host[active_idx][:, None, :]
        action_panel = (sizes_host[active_idx] > treatment_threshold)[:, None]
        outcome_vec = changes_host[active_idx]
        return (
            jnp.asarray(cov_panel, dtype=dataset.pre_trade_covariates.dtype),
            jnp.asarray(action_panel, dtype=jnp.bool_),
            jnp.asarray(outcome_vec, dtype=dataset.post_trade_price_changes.dtype),
        )
    ep_host = np.asarray(dataset.episode_ids)[active_idx]
    unique_episodes = np.unique(ep_host)
    grouped_rows: list[np.ndarray] = []
    expected_length: int | None = None
    for episode in unique_episodes:
        rows = active_idx[ep_host == episode]
        if times_host is not None:
            order = np.argsort(times_host[rows], kind="mergesort")
            rows = rows[order]
            ep_times = times_host[rows]
            if np.any(ep_times[1:] <= ep_times[:-1]):
                raise ValueError(
                    "Longitudinal slice_times_ns must be strictly increasing within each episode."
                )
        if expected_length is None:
            expected_length = rows.size
        elif rows.size != expected_length:
            raise ValueError(
                "Longitudinal estimation requires equal slice counts per active episode."
            )
        grouped_rows.append(rows)
    row_matrix = np.stack(grouped_rows, axis=0)
    cov_panel = covariates_host[row_matrix]
    action_panel = sizes_host[row_matrix] > treatment_threshold
    outcome_panel = changes_host[row_matrix]
    match outcome_aggregation:
        case "sum":
            outcome_vec = np.sum(outcome_panel, axis=1)
        case "terminal":
            outcome_vec = outcome_panel[:, -1]
        case _ as unreachable:
            assert_never(unreachable)
    return (
        jnp.asarray(cov_panel, dtype=dataset.pre_trade_covariates.dtype),
        jnp.asarray(action_panel, dtype=jnp.bool_),
        jnp.asarray(outcome_vec, dtype=dataset.post_trade_price_changes.dtype),
    )


def _validate_sorted_episode_alignment(dataset: CausalImpactDataset, owner: str) -> None:
    if dataset.episode_ids is None:
        return
    active_idx = np.flatnonzero(np.asarray(dataset.valid_mask))
    ep_host = np.asarray(dataset.episode_ids)[active_idx]
    _, first_idx = np.unique(ep_host, return_index=True)
    first_appearance = ep_host[np.sort(first_idx)]
    sorted_episodes = np.unique(ep_host)
    if not np.array_equal(first_appearance, sorted_episodes):
        raise ValueError(
            f"{owner} requires dataset.episode_ids to appear in sorted ascending episode "
            "order to preserve alignment with assembled longitudinal panels."
        )


def _validate_uncensored_mask(
    uncensored: ArrayLike | None,
    expected_shape: tuple[int, int],
) -> Array | None:
    if uncensored is None:
        return None
    raw = jnp.asarray(uncensored)
    if raw.dtype != jnp.dtype(jnp.bool_):
        raise TypeError("uncensored must have boolean dtype.")
    if raw.shape != expected_shape:
        raise ValueError(f"uncensored must have shape {expected_shape}; got {raw.shape}.")
    host = np.asarray(raw)
    if expected_shape[1] > 1 and bool(np.any(host[:, 1:] & (~host[:, :-1]))):
        raise ValueError("uncensored must be monotone non-increasing across time steps.")
    if not bool(np.all(np.any(host, axis=0))):
        raise ValueError(
            "uncensored must retain at least one uncensored episode at every time step."
        )
    return raw


def _validate_binary_actions(
    actions: ArrayLike,
    expected_shape: tuple[int, int],
    name: str,
) -> Array:
    raw = jnp.asarray(actions)
    if raw.ndim == 1 and expected_shape[1] == 1 and raw.shape == (expected_shape[0],):
        raw = raw[:, None]
    if raw.shape != expected_shape:
        raise ValueError(
            f"{name} must align with the episode treatment shape {expected_shape}."
        )
    if raw.dtype == jnp.dtype(jnp.bool_):
        return raw
    if jnp.issubdtype(raw.dtype, jnp.integer):
        host = np.asarray(raw)
        if not np.all((host == 0) | (host == 1)):
            raise ValueError(f"{name} integer entries must be strictly 0 or 1.")
        return raw.astype(jnp.bool_)
    raise TypeError(f"{name} must have boolean or binary 0/1 integer dtype.")


def _fit_sequential_propensity(
    covariates: Array,
    treatments: Array,
    *,
    include_covariates: bool,
    recipe: AbstractRecipe,
    key: PRNGKey,
    uncensored: Array | None = None,
) -> tuple[Array, bool]:
    n_cases, n_times, _ = covariates.shape
    dtype = covariates.dtype
    probs: list[Array] = []
    target_schema = TargetSchema("binary", class_labels=(0, 1))
    neutral = jnp.asarray(0.5, dtype=dtype)
    for step in range(n_times):
        target = treatments[:, step].astype(jnp.int32)
        unc_step = (
            jnp.ones((n_cases,), dtype=jnp.bool_)
            if uncensored is None
            else uncensored[:, step]
        )
        if not include_covariates and step == 0:
            active_f = unc_step.astype(dtype)
            rate = jnp.sum(treatments[:, step].astype(dtype) * active_f) / jnp.maximum(
                jnp.sum(active_f), jnp.asarray(1.0, dtype=dtype)
            )
            probs.append(jnp.where(unc_step, rate, neutral))
            continue
        blocks: list[Array] = []
        if step > 0:
            blocks.append(treatments[:, :step].astype(dtype))
        if include_covariates:
            blocks.append(covariates[:, : step + 1, :].reshape((n_cases, -1)))
        features = jnp.concatenate(blocks, axis=1)
        feature_schema = FeatureSchema(
            tuple(f"h_{idx}" for idx in range(features.shape[1]))
        )
        fit = recipe.fit_batch(
            MLBatch(
                features,
                target,
                sample_mask=unc_step,
                feature_schema=feature_schema,
                target_schema=target_schema,
            ),
            key=jax.random.fold_in(key, step),
        )
        if not bool(np.asarray(fit.valid)):
            return jnp.full((n_cases, n_times), jnp.nan, dtype=dtype), False
        predicted = jax.vmap(fit.model)(features).reshape((n_cases,)).astype(dtype)
        probs.append(jnp.where(unc_step, predicted, neutral))
    return jnp.stack(probs, axis=1), True


def _propensities_within_margin(values: Array, minimum: float) -> bool:
    host = np.asarray(values)
    return bool(
        np.all(np.isfinite(host))
        and np.all(host >= minimum)
        and np.all(host <= 1.0 - minimum)
    )


def _msm_sandwich_influence_and_se(
    design: Array,
    weights: Array,
    residuals: Array,
    contrast_vec: Array,
) -> tuple[Array, Array, Array]:
    dtype = design.dtype
    n_cases = design.shape[0]
    normal = design.T @ (weights[:, None] * design)
    score = design * (weights * residuals)[:, None]
    prepared = prepare(
        LinearSystem(DenseLinearOperator(normal)),
        LinearSolvePolicy(DenseLU()),
    )
    solved = solve(prepared, contrast_vec)
    influence_raw = score @ solved.value
    influence = jnp.asarray(float(n_cases), dtype=dtype) * influence_raw
    variance = jnp.sum(jnp.square(influence_raw))
    valid = (
        jnp.all(solved.successful)
        & jnp.all(jnp.isfinite(influence))
        & jnp.isfinite(variance)
        & (variance >= 0.0)
    )
    standard_error = jnp.where(
        valid,
        jnp.sqrt(jnp.maximum(variance, jnp.asarray(0.0, dtype=dtype))),
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    influence_out = jnp.where(valid, influence, jnp.asarray(jnp.nan, dtype=dtype))
    return influence_out, standard_error, valid


def _resolve_msm_propensities(
    dataset: CausalImpactDataset,
    covariates: Array,
    treatments: Array,
    dtype: jnp.dtype,
    *,
    numerator_propensity: ArrayLike | None,
    denominator_propensity: ArrayLike | None,
    uncensored_mask: Array | None,
    propensity_recipe: AbstractRecipe | None,
    key: PRNGKey | None,
) -> tuple[Array, Array, bool]:
    if numerator_propensity is not None or denominator_propensity is not None:
        _validate_sorted_episode_alignment(dataset, "Supplied MSM propensity arrays")
    recipe = (
        LogisticRegressionRecipe(
            l2_strength=1.0e-2,
            fit_intercept=True,
            max_iterations=1000,
            tolerance=1.0e-7,
        )
        if propensity_recipe is None
        else propensity_recipe
    )
    fit_key = jax.random.key(0) if key is None else key
    if numerator_propensity is None:
        num_prop, num_ok = _fit_sequential_propensity(
            covariates,
            treatments,
            include_covariates=False,
            recipe=recipe,
            key=jax.random.fold_in(fit_key, 1),
            uncensored=uncensored_mask,
        )
    else:
        num_prop = _as_real_array(numerator_propensity, "numerator_propensity").astype(
            dtype
        )
        if num_prop.shape != treatments.shape:
            raise ValueError(
                f"numerator_propensity must have shape {treatments.shape}; got {num_prop.shape}."
            )
        num_ok = True
    if denominator_propensity is None:
        den_prop, den_ok = _fit_sequential_propensity(
            covariates,
            treatments,
            include_covariates=True,
            recipe=recipe,
            key=jax.random.fold_in(fit_key, 2),
            uncensored=uncensored_mask,
        )
    else:
        den_prop = _as_real_array(
            denominator_propensity, "denominator_propensity"
        ).astype(dtype)
        if den_prop.shape != treatments.shape:
            raise ValueError(
                f"denominator_propensity must have shape {treatments.shape}; got {den_prop.shape}."
            )
        den_ok = True
    return num_prop, den_prop, num_ok and den_ok


def _build_msm_design(
    treatments: Array,
    kind: MSMModelKind,
    dtype: jnp.dtype,
) -> tuple[Array, Array, Array]:
    n_cases, n_times = treatments.shape
    treat_float = treatments.astype(dtype)
    match kind:
        case "cumulative":
            design = jnp.stack(
                (jnp.ones((n_cases,), dtype=dtype), jnp.sum(treat_float, axis=1)),
                axis=1,
            )
            contrast_vec = jnp.asarray((0.0, 1.0), dtype=dtype)
            exposure_unit = jnp.asarray(1.0, dtype=dtype)
        case "per_slice":
            design = jnp.concatenate(
                (jnp.ones((n_cases, 1), dtype=dtype), treat_float),
                axis=1,
            )
            contrast_vec = jnp.concatenate(
                (jnp.zeros((1,), dtype=dtype), jnp.ones((n_times,), dtype=dtype))
            )
            exposure_unit = jnp.asarray(float(n_times), dtype=dtype)
        case _ as unreachable:
            assert_never(unreachable)
    return design, contrast_vec, exposure_unit


def _msm_propensity_failure(
    dataset: CausalImpactDataset,
    dtype: jnp.dtype,
) -> CausalImpactEstimate:
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    return _build_impact_estimate(
        estimator="msm",
        effect=nan_scalar,
        standard_error=nan_scalar,
        interval_lower=nan_scalar,
        interval_upper=nan_scalar,
        e_val=nan_scalar,
        e_val_ci=nan_scalar,
        exposure_contrast=jnp.asarray(1.0, dtype=dtype),
        per_unit_impact=nan_scalar,
        effective_sample_size=nan_scalar,
        successful=jnp.asarray(False, dtype=jnp.bool_),
        overlap=None,
        causal_estimate=None,
        influence=None,
        msm_coefficients=None,
        first_stage=None,
        reduced_form=None,
        identification_basis="marginal_structural_model_iptw",
        dataset=dataset,
        certificate_id=None,
        reason="Longitudinal propensity model failed or violated positivity margin.",
    )


@checked
def estimate_impact_msm(
    dataset: CausalImpactDataset,
    /,
    *,
    model_kind: MSMModelKind = "cumulative",
    outcome_aggregation: OutcomeAggregation = "sum",
    treatment_threshold: float = 0.0,
    confidence_level: float = 0.95,
    minimum_probability: float = 1.0e-4,
    numerator_propensity: ArrayLike | None = None,
    denominator_propensity: ArrayLike | None = None,
    uncensored: ArrayLike | None = None,
    propensity_recipe: AbstractRecipe | None = None,
    key: PRNGKey | None = None,
) -> CausalImpactEstimate:
    """Fit a longitudinal MSM for multi-slice time-varying confounding.

    ``uncensored`` restricts the fit to complete episodes. Treatment weights
    do not correct informative censoring.
    """

    kind = parse(model_kind, MSMModelKind, "model_kind")
    agg = parse(outcome_aggregation, OutcomeAggregation, "outcome_aggregation")
    threshold = _validate_finite_scalar_float(treatment_threshold, "treatment_threshold")
    confidence = _validate_confidence(confidence_level)
    min_prob = _validate_positive_margin(minimum_probability, "minimum_probability")
    covariates, treatments, outcomes = _assemble_longitudinal_panel(
        dataset,
        outcome_aggregation=agg,
        treatment_threshold=threshold,
    )
    dtype = outcomes.dtype
    if uncensored is not None:
        _validate_sorted_episode_alignment(dataset, "uncensored")
    uncensored_mask = _validate_uncensored_mask(
        uncensored, (treatments.shape[0], treatments.shape[1])
    )
    num_prop, den_prop, prop_ok = _resolve_msm_propensities(
        dataset,
        covariates,
        treatments,
        dtype,
        numerator_propensity=numerator_propensity,
        denominator_propensity=denominator_propensity,
        uncensored_mask=uncensored_mask,
        propensity_recipe=propensity_recipe,
        key=key,
    )
    if (
        not prop_ok
        or not _propensities_within_margin(num_prop, min_prob)
        or not _propensities_within_margin(den_prop, min_prob)
    ):
        return _msm_propensity_failure(dataset, dtype)
    design, contrast_vec, exposure_unit = _build_msm_design(treatments, kind, dtype)
    msm_res = fit_marginal_structural_model(
        design,
        outcomes,
        treatments,
        num_prop,
        den_prop,
        uncensored=uncensored_mask,
        minimum_probability=min_prob,
    )
    influence, standard_error, se_valid = _msm_sandwich_influence_and_se(
        design,
        msm_res.stabilized_weights,
        msm_res.residuals,
        contrast_vec,
    )
    effect = jnp.dot(contrast_vec, msm_res.coefficients)
    quantile = jax.scipy.special.ndtri(0.5 + confidence / 2.0)
    lower = effect - quantile * standard_error
    upper = effect + quantile * standard_error
    successful = msm_res.successful & se_valid & jnp.isfinite(effect)
    ev_point, ev_ci = _compute_e_values(effect, lower, upper, outcomes, successful)
    per_unit = jnp.where(
        successful,
        effect / exposure_unit,
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    reason = (
        "Longitudinal MSM impact estimation succeeded."
        if bool(np.asarray(successful))
        else "Longitudinal MSM estimation failed effective-sample or solver admissibility."
    )
    return _build_impact_estimate(
        estimator="msm",
        effect=effect,
        standard_error=standard_error,
        interval_lower=lower,
        interval_upper=upper,
        e_val=ev_point,
        e_val_ci=ev_ci,
        exposure_contrast=exposure_unit,
        per_unit_impact=per_unit,
        effective_sample_size=msm_res.effective_sample_size,
        successful=successful,
        overlap=None,
        causal_estimate=None,
        influence=influence,
        msm_coefficients=msm_res.coefficients,
        first_stage=None,
        reduced_form=None,
        identification_basis="marginal_structural_model_iptw",
        dataset=dataset,
        certificate_id=msm_res.result_id,
        reason=reason,
    )


@checked
def estimate_impact_iv(
    dataset: CausalImpactDataset,
    /,
    *,
    minimum_first_stage: float = 1.0e-6,
    confidence_level: float = 0.95,
) -> CausalImpactEstimate:
    """Instrumental-variable Wald LATE for exogenous flow instruments."""

    if dataset.instrument is None:
        raise ValueError("estimate_impact_iv requires dataset.instrument to be supplied.")
    confidence = _validate_confidence(confidence_level)
    min_stage = _validate_finite_scalar_float(minimum_first_stage, "minimum_first_stage")
    if min_stage <= 0.0:
        raise ValueError("minimum_first_stage must be strictly positive.")
    active = dataset.valid_mask
    outcomes = dataset.post_trade_price_changes[active]
    exposure = dataset.signed_trade_sizes[active]
    inst = dataset.instrument[active]
    dtype = outcomes.dtype
    iv_res = binary_instrument_late(
        outcomes,
        exposure,
        inst,
        minimum_first_stage=min_stage,
    )
    n_active = outcomes.shape[0]
    inst_float = inst.astype(dtype)
    z_centered = inst_float - jnp.mean(inst_float)
    cov_zd = jnp.mean(z_centered * (exposure - jnp.mean(exposure)))
    valid_cov = iv_res.successful & (n_active > 1) & (jnp.abs(cov_zd) > 0.0)
    safe_late = jnp.where(valid_cov, iv_res.late, jnp.asarray(0.0, dtype=dtype))
    safe_cov = jnp.where(valid_cov, cov_zd, jnp.asarray(1.0, dtype=dtype))
    residual = (outcomes - jnp.mean(outcomes)) - safe_late * (
        exposure - jnp.mean(exposure)
    )
    influence = jnp.where(
        valid_cov,
        z_centered * residual / safe_cov,
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    raw_se, cluster_ok = _influence_standard_error(influence, dataset.episode_ids, active)
    valid_est = valid_cov & cluster_ok & jnp.isfinite(raw_se)
    standard_error = jnp.where(valid_est, raw_se, jnp.asarray(jnp.nan, dtype=dtype))
    effect = jnp.where(valid_est, iv_res.late, jnp.asarray(jnp.nan, dtype=dtype))
    quantile = jax.scipy.special.ndtri(0.5 + confidence / 2.0)
    lower = effect - quantile * standard_error
    upper = effect + quantile * standard_error
    successful = valid_est & jnp.isfinite(effect) & jnp.isfinite(standard_error)
    # Scale per-unit LATE and CI by |first_stage| (exposure shift) so E-values are
    # dimensionless and invariant to trade-size unit rescaling.
    exposure_scale = jnp.abs(iv_res.first_stage)
    ev_point, ev_ci = _compute_e_values(
        effect * exposure_scale,
        lower * exposure_scale,
        upper * exposure_scale,
        outcomes,
        successful,
    )
    reason = (
        "Instrumental-variable Wald LATE impact estimation succeeded."
        if bool(np.asarray(successful))
        else (
            "Insufficient active episodes for cluster-robust IV standard error."
            if bool(np.asarray(valid_cov)) and not bool(np.asarray(cluster_ok))
            else "Weak or degenerate first stage prevented valid IV LATE estimation."
        )
    )
    return _build_impact_estimate(
        estimator="iv",
        effect=effect,
        standard_error=standard_error,
        interval_lower=lower,
        interval_upper=upper,
        e_val=ev_point,
        e_val_ci=ev_ci,
        exposure_contrast=iv_res.first_stage,
        per_unit_impact=effect,
        effective_sample_size=jnp.asarray(float(n_active), dtype=dtype),
        successful=successful,
        overlap=None,
        causal_estimate=None,
        influence=influence,
        msm_coefficients=None,
        first_stage=iv_res.first_stage,
        reduced_form=iv_res.reduced_form,
        identification_basis="binary_instrument_wald_late",
        dataset=dataset,
        certificate_id=None,
        reason=reason,
    )


def _resolve_behavior_propensity(
    dataset: CausalImpactDataset,
    covariates: Array,
    observed_actions: Array,
    dtype: jnp.dtype,
    *,
    behavior_propensity: ArrayLike | None,
    propensity_recipe: AbstractRecipe | None,
    key: PRNGKey | None,
) -> tuple[Array, bool]:
    n_cases, n_times = observed_actions.shape
    if behavior_propensity is None:
        recipe = (
            LogisticRegressionRecipe(
                l2_strength=1.0e-2,
                fit_intercept=True,
                max_iterations=1000,
                tolerance=1.0e-7,
            )
            if propensity_recipe is None
            else propensity_recipe
        )
        prop_key = jax.random.key(0) if key is None else key
        return _fit_sequential_propensity(
            covariates,
            observed_actions,
            include_covariates=True,
            recipe=recipe,
            key=prop_key,
        )
    _validate_sorted_episode_alignment(dataset, "behavior_propensity")
    propensities = _as_real_array(behavior_propensity, "behavior_propensity").astype(
        dtype
    )
    if propensities.ndim == 1 and n_times == 1 and propensities.shape == (n_cases,):
        propensities = propensities[:, None]
    if propensities.shape != observed_actions.shape:
        raise ValueError(
            f"behavior_propensity must have shape {observed_actions.shape}; "
            f"got {propensities.shape}."
        )
    return propensities, True


def _compute_logspace_ipw_statistics(
    outcomes: Array,
    observed_actions: Array,
    recommended: Array,
    propensities: Array,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Compute overflow-safe log-space Hajek IPW policy value, ESS, influence, and SE."""
    dtype = outcomes.dtype
    n_cases = outcomes.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    selected = jnp.where(observed_actions, propensities, 1.0 - propensities)
    adherent = jnp.all(observed_actions == recommended, axis=1)
    log_inv_prop = -jnp.sum(jnp.log(selected), axis=1)
    any_adherent = jnp.any(adherent)
    max_log_w = jnp.where(
        any_adherent,
        jnp.max(jnp.where(adherent, log_inv_prop, jnp.asarray(-jnp.inf, dtype=dtype))),
        zero,
    )
    scaled_weights = jnp.where(adherent, jnp.exp(log_inv_prop - max_log_w), zero)
    weight_sum = jnp.sum(scaled_weights)
    weight_sq_sum = jnp.sum(jnp.square(scaled_weights))
    has_mass = any_adherent & (weight_sum > zero)
    safe_sum = jnp.where(has_mass, weight_sum, jnp.asarray(1.0, dtype=dtype))
    policy_val = jnp.where(
        has_mass, jnp.sum(scaled_weights * outcomes) / safe_sum, nan_scalar
    )
    adherence = jnp.mean(adherent.astype(dtype))
    ess = jnp.where(
        weight_sq_sum > zero,
        jnp.square(weight_sum) / jnp.maximum(weight_sq_sum, jnp.finfo(dtype).tiny),
        zero,
    )
    norm_weights = jnp.asarray(float(n_cases), dtype=dtype) * scaled_weights / safe_sum
    influence = jnp.where(
        has_mass,
        norm_weights * (outcomes - jnp.where(has_mass, policy_val, zero)),
        jnp.full((n_cases,), jnp.nan, dtype=dtype),
    )
    if n_cases >= 2:
        se = jnp.where(
            has_mass,
            jnp.std(influence, ddof=1)
            / jnp.sqrt(jnp.asarray(float(n_cases), dtype=dtype)),
            nan_scalar,
        )
    else:
        se = nan_scalar
    return policy_val, adherence, ess, influence, se, has_mass


def _off_policy_failure_result(
    dataset: CausalImpactDataset,
    observed_mean: Array,
    agg: OutcomeAggregation,
    bias_bound: float,
    n_cases: int,
) -> OffPolicyExecutionResult:
    dtype = observed_mean.dtype
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    estimate_stub = _off_policy_estimate_stub(
        dataset=dataset,
        policy_value=nan_scalar,
        observed_mean=observed_mean,
        standard_error=nan_scalar,
        influence=jnp.full((n_cases,), jnp.nan, dtype=dtype),
        successful=False,
    )
    sensitivity = bounded_bias_sensitivity(
        estimate_stub,
        absolute_bias_bound=bias_bound,
    )
    return OffPolicyExecutionResult(
        policy_value=nan_scalar,
        observed_value=observed_mean,
        value_gain=nan_scalar,
        adherence_rate=jnp.asarray(0.0, dtype=dtype),
        effective_sample_size=jnp.asarray(0.0, dtype=dtype),
        sensitivity=sensitivity,
        successful=jnp.asarray(False, dtype=jnp.bool_),
        outcome_aggregation=agg,
        law=dataset.law,
        evidence=dataset.evidence,
        dataset_id=dataset.dataset_id,
        reason="Behavior propensity model failed or violated positivity margin.",
        result_id=canonical_fingerprint(
            {
                "kind": "off-policy-execution-result",
                "dataset_id": dataset.dataset_id,
                "successful": False,
                "bias_bound": bias_bound,
            }
        ),
    )


@checked
def evaluate_off_policy_execution(
    dataset: CausalImpactDataset,
    recommended_actions: ArrayLike,
    /,
    *,
    behavior_propensity: ArrayLike | None = None,
    absolute_bias_bound: float = 0.0,
    outcome_aggregation: OutcomeAggregation = "sum",
    treatment_threshold: float = 0.0,
    minimum_probability: float = 1.0e-4,
    propensity_recipe: AbstractRecipe | None = None,
    key: PRNGKey | None = None,
) -> OffPolicyExecutionResult:
    """Evaluate a dynamic counterfactual execution policy with bounded-bias sensitivity."""

    agg = parse(outcome_aggregation, OutcomeAggregation, "outcome_aggregation")
    threshold = _validate_finite_scalar_float(treatment_threshold, "treatment_threshold")
    min_prob = _validate_positive_margin(minimum_probability, "minimum_probability")
    bias_bound = _validate_finite_scalar_float(absolute_bias_bound, "absolute_bias_bound")
    if bias_bound < 0.0:
        raise ValueError("absolute_bias_bound must be non-negative.")
    _validate_sorted_episode_alignment(dataset, "recommended_actions")
    covariates, observed_actions, outcomes = _assemble_longitudinal_panel(
        dataset,
        outcome_aggregation=agg,
        treatment_threshold=threshold,
    )
    dtype = outcomes.dtype
    n_cases = observed_actions.shape[0]
    recommended = _validate_binary_actions(
        recommended_actions,
        (n_cases, observed_actions.shape[1]),
        "recommended_actions",
    )
    propensities, prop_ok = _resolve_behavior_propensity(
        dataset,
        covariates,
        observed_actions,
        dtype,
        behavior_propensity=behavior_propensity,
        propensity_recipe=propensity_recipe,
        key=key,
    )
    observed_mean = jnp.mean(outcomes)
    if not prop_ok or not _propensities_within_margin(propensities, min_prob):
        return _off_policy_failure_result(
            dataset, observed_mean, agg, bias_bound, n_cases
        )
    policy_val, adherence, ess, influence, standard_error, has_mass = (
        _compute_logspace_ipw_statistics(
            outcomes, observed_actions, recommended, propensities
        )
    )
    successful = jnp.isfinite(policy_val) & has_mass
    gain = jnp.where(
        successful, policy_val - observed_mean, jnp.asarray(jnp.nan, dtype=dtype)
    )
    estimate_stub = _off_policy_estimate_stub(
        dataset=dataset,
        policy_value=policy_val,
        observed_mean=observed_mean,
        standard_error=standard_error,
        influence=influence,
        successful=bool(np.asarray(successful)),
    )
    sensitivity = bounded_bias_sensitivity(
        estimate_stub,
        absolute_bias_bound=bias_bound,
    )
    reason = (
        "Dynamic off-policy execution evaluation succeeded."
        if bool(np.asarray(successful))
        else "No logged execution trajectories adhered to the recommended dynamic regime."
    )
    payload = {
        "kind": "off-policy-execution-result",
        "dataset_id": dataset.dataset_id,
        "policy_value": policy_val,
        "observed_value": observed_mean,
        "adherence_rate": adherence,
        "effective_sample_size": ess,
        "sensitivity_id": sensitivity.result_id,
        "successful": successful,
        "law_id": dataset.law.law_id,
        "evidence_id": dataset.evidence.binding_id,
    }
    return OffPolicyExecutionResult(
        policy_value=policy_val,
        observed_value=observed_mean,
        value_gain=gain,
        adherence_rate=adherence,
        effective_sample_size=ess,
        sensitivity=sensitivity,
        successful=successful,
        outcome_aggregation=agg,
        law=dataset.law,
        evidence=dataset.evidence,
        dataset_id=dataset.dataset_id,
        reason=reason,
        result_id=canonical_fingerprint(payload),
    )


def _off_policy_estimate_stub(
    *,
    dataset: CausalImpactDataset,
    policy_value: Array,
    observed_mean: Array,
    standard_error: Array,
    influence: Array,
    successful: bool,
) -> CausalEstimate:
    dtype = policy_value.dtype
    quantile = jnp.asarray(jax.scipy.special.ndtri(0.975), dtype=dtype)
    ci_valid = jnp.asarray(successful, dtype=jnp.bool_) & jnp.isfinite(standard_error)
    lower = jnp.where(
        ci_valid,
        policy_value - quantile * standard_error,
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    upper = jnp.where(
        ci_valid,
        policy_value + quantile * standard_error,
        jnp.asarray(jnp.nan, dtype=dtype),
    )
    status = EstimationStatus.SUCCESS if successful else EstimationStatus.NONFINITE
    stub_id = canonical_fingerprint(
        {
            "kind": "off-policy-dynamic-regime-estimate",
            "dataset_id": dataset.dataset_id,
            "policy_value": policy_value,
            "standard_error": standard_error,
            "status": int(status),
        }
    )
    return CausalEstimate(
        status=jnp.asarray(int(status), dtype=jnp.int32),
        active_mean=policy_value,
        reference_mean=observed_mean,
        effect=policy_value,
        standard_error=standard_error,
        interval_lower=lower,
        interval_upper=upper,
        influence=influence,
        estimator_kind=EstimatorKind.IPW,
        certificate_id=dataset.dataset_id,
        data_id=dataset.dataset_id,
        nuisance_id="dynamic-regime-propensity",
        overlap_id="dynamic-regime-positivity",
        uncertainty_basis="dynamic-regime-ipw-hajek-influence",
        result_id=stub_id,
    )


__all__ = [
    "CausalImpactDataset",
    "CausalImpactEstimate",
    "ImpactEstimatorKind",
    "MSMModelKind",
    "OffPolicyExecutionResult",
    "OutcomeAggregation",
    "estimate_impact_aipw",
    "estimate_impact_iv",
    "estimate_impact_msm",
    "estimate_impact_tmle",
    "evaluate_off_policy_execution",
]
