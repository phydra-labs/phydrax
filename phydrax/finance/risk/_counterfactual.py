#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Identifiability-gated counterfactual stress testing bound to StressLaw."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...causal import (
    abduct_factual,
    AssignmentKind,
    AssumptionDisposition,
    AssumptionKind,
    AssumptionLedger,
    baseline_regime,
    build_intervention_regime,
    CausalADMG,
    CausalAssumption,
    CausalDAG,
    CausalDataset,
    CausalProblem,
    CausalQuery,
    CausalSchema,
    CausalStudyDesign,
    CausalVariable,
    compile_finite_scm,
    CompiledFiniteSCM,
    CounterfactualStatus,
    descendants,
    DeterministicMechanism,
    evaluate_counterfactual,
    evaluate_finite_effect,
    FactualObservation,
    finite_observed_law_from_scm,
    FiniteConditionalMechanism,
    GraphicalIdentificationResult,
    HedgeWitness,
    IdentificationBasis,
    IdentificationResult,
    IdentificationStatus,
    identify_causal_effect,
    identify_conditional_distribution,
    InvertibleNoiseMechanism,
    issue_identification_certificate,
    latent_project,
    MechanismRegime,
    PerfectIntervention,
    SCMPlan,
    SoftMechanismIntervention,
    TargetPopulation,
    TreatmentContrast,
    TreatmentRegime,
    VariableObservability,
    VariableScale,
)
from ...typing import checked
from ..core import FinanceEvidenceBinding, StressLaw


type StressIntervention = PerfectIntervention | SoftMechanismIntervention
type StressGraph = CausalDAG | CausalADMG
type StressSCM = SCMPlan | CompiledFiniteSCM


def _canonical_name(value: str, owner: str) -> str:
    resolved = str(value).strip()
    if not resolved:
        raise ValueError(f"{owner} must be a non-empty string.")
    return resolved


def _validate_interventions(
    interventions: Sequence[StressIntervention],
    outcome_variable: str,
) -> tuple[StressIntervention, ...]:
    items = tuple(interventions)
    if not items:
        raise ValueError("CounterfactualStressPlan requires at least one intervention.")
    targets: list[str] = []
    for item in items:
        if not isinstance(item, (PerfectIntervention, SoftMechanismIntervention)):
            raise TypeError(
                "CounterfactualStressPlan interventions must be PerfectIntervention "
                "or SoftMechanismIntervention."
            )
        if item.variable == outcome_variable:
            raise ValueError(
                "Counterfactual stress interventions cannot directly target outcome_variable."
            )
        targets.append(item.variable)
    if len(set(targets)) != len(targets):
        raise ValueError("Each risk variable may be intervened on at most once.")
    return tuple(sorted(items, key=lambda item: item.variable))


def _validate_pnl_spec(
    outcome_variable: str,
    pnl_variables: Sequence[str] | None,
    pnl_weights: ArrayLike | None,
    pnl_intercept: ArrayLike,
) -> tuple[tuple[str, ...], Array, Array]:
    if pnl_variables is None:
        variables = (outcome_variable,)
    else:
        if isinstance(pnl_variables, (str, bytes)):
            raise TypeError("pnl_variables must be a sequence of variable names.")
        variables = tuple(
            _canonical_name(name, "pnl_variables entry") for name in pnl_variables
        )
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("pnl_variables must be nonempty with unique variable names.")
    if pnl_weights is None:
        weights = jnp.ones((len(variables),), dtype=jnp.float64)
    else:
        raw_weights = jnp.asarray(pnl_weights)
        if jnp.issubdtype(
            raw_weights.dtype, jnp.complexfloating
        ) or raw_weights.dtype == jnp.dtype(jnp.bool_):
            raise TypeError("pnl_weights must be real-valued.")
        weights = raw_weights.astype(inexact_result_type(raw_weights))
        if weights.shape != (len(variables),):
            raise ValueError("pnl_weights must align with pnl_variables.")
        if not np.all(np.isfinite(np.asarray(weights))):
            raise ValueError("pnl_weights must be finite.")
    raw_intercept = jnp.asarray(pnl_intercept)
    if jnp.issubdtype(
        raw_intercept.dtype, jnp.complexfloating
    ) or raw_intercept.dtype == jnp.dtype(jnp.bool_):
        raise TypeError("pnl_intercept must be real-valued.")
    intercept = raw_intercept.astype(weights.dtype)
    if intercept.shape != () or not bool(np.isfinite(np.asarray(intercept))):
        raise ValueError("pnl_intercept must be a finite scalar.")
    return variables, weights, intercept


@final
class CounterfactualStressPlan(StrictModule):
    """Counterfactual stress specification bound strictly to a StressLaw."""

    interventions: tuple[StressIntervention, ...]
    pnl_weights: Array
    pnl_intercept: Array
    outcome_variable: str = eqx.field(static=True)
    pnl_variables: tuple[str, ...] = eqx.field(static=True)
    adjustment_set: tuple[str, ...] | None = eqx.field(static=True)
    law: StressLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        outcome_variable: str,
        interventions: Sequence[StressIntervention],
        law: StressLaw,
        evidence: FinanceEvidenceBinding,
        pnl_variables: Sequence[str] | None = None,
        pnl_weights: ArrayLike | None = None,
        pnl_intercept: ArrayLike = 0.0,
        adjustment_set: Sequence[str] | None = None,
    ) -> None:
        outcome = _canonical_name(outcome_variable, "outcome_variable")
        ordered_interventions = _validate_interventions(interventions, outcome)
        variables, weights, intercept = _validate_pnl_spec(
            outcome,
            pnl_variables,
            pnl_weights,
            pnl_intercept,
        )
        if adjustment_set is None:
            canonical_adjustment: tuple[str, ...] | None = None
        else:
            if isinstance(adjustment_set, (str, bytes)):
                raise TypeError("adjustment_set must be a sequence of variable names.")
            canonical_adjustment = tuple(
                sorted(
                    {
                        _canonical_name(item, "adjustment_set entry")
                        for item in adjustment_set
                    }
                )
            )
        payload = {
            "kind": "counterfactual-stress-plan",
            "outcome_variable": outcome,
            "intervention_ids": [item.intervention_id for item in ordered_interventions],
            "pnl_variables": variables,
            "pnl_weights": weights,
            "pnl_intercept": intercept,
            "adjustment_set": canonical_adjustment,
            "law_id": law.law_id,
            "evidence_id": evidence.binding_id,
        }
        self.interventions = ordered_interventions
        self.pnl_weights = weights
        self.pnl_intercept = intercept
        self.outcome_variable = outcome
        self.pnl_variables = variables
        self.adjustment_set = canonical_adjustment
        self.law = law
        self.evidence = evidence
        self.plan_id = canonical_fingerprint(payload)


@final
class CounterfactualStressResult(StrictModule):
    """Identifiability-gated counterfactual stress outcome under StressLaw provenance."""

    counterfactual_values: tuple[Array, ...]
    factual_pnl: Array
    counterfactual_pnl: Array
    pnl_delta: Array
    expected_pnl_delta: Array
    worst_pnl_delta: Array
    baseline_probabilities: Array | None
    counterfactual_probabilities: Array | None
    identifiable: bool = eqx.field(static=True)
    successful: bool = eqx.field(static=True)
    identification_status: IdentificationStatus = eqx.field(static=True)
    identification_basis: IdentificationBasis | None = eqx.field(static=True)
    hedge_witness: HedgeWitness | None = eqx.field(static=True)
    counterfactual_status: CounterfactualStatus | None = eqx.field(static=True)
    outcome_variable: str = eqx.field(static=True)
    schema: CausalSchema = eqx.field(static=True)
    law: StressLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def counterfactual_value(self, name: str, /) -> Array:
        """Return counterfactual scenario realizations for one declared variable."""

        if not self.counterfactual_values:
            raise ValueError(
                "Counterfactual scenario values are unavailable for this stress result."
            )
        return self.counterfactual_values[self.schema.index(name)]


def _stress_assumptions() -> AssumptionLedger:
    return AssumptionLedger(
        CausalAssumption(
            kind=kind,
            disposition=AssumptionDisposition.DECLARED,
            statement=f"Declared {kind.value} for identifiability-gated counterfactual stress.",
        )
        for kind in (
            AssumptionKind.CONSISTENCY,
            AssumptionKind.POSITIVITY,
            AssumptionKind.NO_INTERFERENCE,
            AssumptionKind.CAUSAL_MARKOV,
        )
    )


def _minimal_schema_dataset(
    schema: CausalSchema,
    factual: FactualObservation | None,
) -> CausalDataset:
    if factual is not None and factual.schema.schema_id == schema.schema_id:
        values: list[Array] = []
        for variable, raw in zip(schema.variables, factual.values, strict=True):
            if variable.scale in {
                VariableScale.BINARY,
                VariableScale.CATEGORICAL,
                VariableScale.ORDINAL,
            }:
                values.append(jnp.asarray(raw, dtype=jnp.int32))
            else:
                values.append(jnp.asarray(raw))
        return CausalDataset(schema=schema, values=tuple(values))
    values = []
    for variable in schema.variables:
        shape = (2,) + variable.event_shape
        if variable.scale in {
            VariableScale.BINARY,
            VariableScale.CATEGORICAL,
            VariableScale.ORDINAL,
        }:
            base = jnp.asarray((0, 1), dtype=jnp.int32).reshape(
                (2,) + (1,) * len(variable.event_shape)
            )
            values.append(jnp.broadcast_to(base, shape))
        else:
            base = jnp.asarray((0.0, 1.0), dtype=jnp.float64).reshape(
                (2,) + (1,) * len(variable.event_shape)
            )
            values.append(jnp.broadcast_to(base, shape))
    return CausalDataset(schema=schema, values=tuple(values))


@dataclass(frozen=True, slots=True)
class _IdentifiabilityGateResult:
    identified: bool
    status: IdentificationStatus
    basis: IdentificationBasis | None
    witness: HedgeWitness | None
    reason: str
    single_identification: IdentificationResult | None
    single_problem: CausalProblem | None


def _contrast_for_perfect_intervention(
    schema: CausalSchema,
    intervention: PerfectIntervention,
) -> TreatmentContrast:
    variable = schema.variable(intervention.variable)
    host = np.asarray(intervention.value)
    if variable.cardinality is not None:
        cardinality = variable.cardinality
        if host.ndim != 0:
            raise ValueError(
                f"Finite intervention on {intervention.variable!r} must be scalar."
            )
        active_int = int(host)
        if active_int < 0 or active_int >= cardinality:
            raise ValueError(
                f"Intervention value {active_int} leaves support [0, {cardinality})."
            )
        reference_int = 0 if active_int != 0 else 1
        return TreatmentContrast(
            active=TreatmentRegime(
                exposure_variable=intervention.variable,
                value=active_int,
            ),
            reference=TreatmentRegime(
                exposure_variable=intervention.variable,
                value=reference_int,
            ),
        )
    active_float = float(host) if host.ndim == 0 else float(np.mean(host))
    reference_float = 0.0 if active_float != 0.0 else 1.0
    return TreatmentContrast(
        active=TreatmentRegime(
            exposure_variable=intervention.variable,
            value=active_float,
        ),
        reference=TreatmentRegime(
            exposure_variable=intervention.variable,
            value=reference_float,
        ),
    )


def _build_identification_problem(
    schema: CausalSchema,
    plan: CounterfactualStressPlan,
    intervention: PerfectIntervention,
    outcome_variable: str,
    factual: FactualObservation | None,
) -> CausalProblem:
    dataset = _minimal_schema_dataset(schema, factual)
    design = CausalStudyDesign(
        schema=schema,
        assignment_kind=AssignmentKind.OBSERVATIONAL,
        assignment_variable=intervention.variable,
        exposure_variable=intervention.variable,
        source_population_id=plan.law.law_id,
        assumptions=_stress_assumptions(),
        no_interference=True,
    )
    query = CausalQuery(
        schema=schema,
        outcome_variable=outcome_variable,
        contrast=_contrast_for_perfect_intervention(schema, intervention),
        population=TargetPopulation(source_population_id=plan.law.law_id),
    )
    return CausalProblem(dataset=dataset, design=design, query=query)


def _to_observed_admg(graph: StressGraph) -> CausalADMG:
    if isinstance(graph, CausalADMG):
        return graph
    has_latent = any(
        variable.observability is VariableObservability.LATENT
        for variable in graph.schema.variables
    )
    if has_latent:
        return latent_project(graph)
    return CausalADMG(
        schema=graph.schema,
        directed_edges=graph.directed_edges,
        bidirected_edges=(),
    )


def _district_of_variable(admg: CausalADMG, target: str) -> tuple[str, ...]:
    adjacency: dict[str, set[str]] = {name: set() for name in admg.schema.names}
    for left, right in admg.bidirected_edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    component: set[str] = set()
    stack = [target]
    while stack:
        node = stack.pop()
        if node in component:
            continue
        component.add(node)
        stack.extend(adjacency[node] - component)
    return tuple(sorted(component))


def _identify_joint_distribution(
    admg: CausalADMG,
    *,
    outcomes: tuple[str, ...],
    interventions: tuple[str, ...],
) -> GraphicalIdentificationResult:
    """Certify joint P(outcomes | do(interventions)) via IDC with an isolated anchor."""
    existing = set(admg.schema.names)
    anchor = "__joint_id_anchor__"
    while anchor in existing:
        anchor = f"_{anchor}"
    augmented_schema = CausalSchema(
        admg.schema.variables + (CausalVariable(name=anchor, scale=VariableScale.BINARY),)
    )
    augmented_admg = CausalADMG(
        schema=augmented_schema,
        directed_edges=admg.directed_edges,
        bidirected_edges=admg.bidirected_edges,
    )
    return identify_conditional_distribution(
        augmented_admg,
        outcomes=outcomes,
        interventions=interventions,
        conditioned=(anchor,),
    )


def _identify_single_target(
    graph: StressGraph,
    has_latent: bool,
    plan: CounterfactualStressPlan,
    intervention: PerfectIntervention,
    target_var: str,
    factual: FactualObservation | None,
) -> tuple[IdentificationResult, CausalProblem]:
    problem = _build_identification_problem(
        graph.schema,
        plan,
        intervention,
        target_var,
        factual,
    )
    result = identify_causal_effect(
        problem,
        graph,
        adjustment_set=plan.adjustment_set,
    )
    if (
        result.status is IdentificationStatus.AMBIGUOUS
        and plan.adjustment_set is None
        and result.adjustment_sets
    ):
        result = identify_causal_effect(
            problem,
            graph,
            adjustment_set=result.adjustment_sets[0],
        )
    if (
        not result.identified
        and isinstance(graph, CausalDAG)
        and has_latent
        and plan.adjustment_set is None
    ):
        projected = latent_project(graph)
        proj_problem = _build_identification_problem(
            projected.schema,
            plan,
            intervention,
            target_var,
            None,
        )
        proj_result = identify_causal_effect(proj_problem, projected)
        if (
            proj_result.status is IdentificationStatus.AMBIGUOUS
            and proj_result.adjustment_sets
        ):
            proj_result = identify_causal_effect(
                proj_problem,
                projected,
                adjustment_set=proj_result.adjustment_sets[0],
            )
        return proj_result, proj_problem
    return result, problem


def _gate_soft_interventions(
    admg: CausalADMG,
    plan: CounterfactualStressPlan,
    intervention_vars: tuple[str, ...],
    target_pnl_vars: tuple[str, ...],
) -> _IdentifiabilityGateResult:
    if plan.adjustment_set is not None:
        return _IdentifiabilityGateResult(
            identified=False,
            status=IdentificationStatus.UNSUPPORTED,
            basis=None,
            witness=None,
            reason=(
                "Explicit backdoor adjustment_set is only valid for single atomic "
                "PerfectIntervention queries, not SoftMechanismIntervention."
            ),
            single_identification=None,
            single_problem=None,
        )
    observed_names = set(admg.schema.names)
    soft_parents: set[str] = set()
    for item in plan.interventions:
        if not isinstance(item, SoftMechanismIntervention):
            continue
        if item.mechanism.output != item.variable:
            return _IdentifiabilityGateResult(
                identified=False,
                status=IdentificationStatus.UNSUPPORTED,
                basis=None,
                witness=None,
                reason=(
                    f"SoftMechanismIntervention mechanism output {item.mechanism.output!r} "
                    f"does not match target variable {item.variable!r}."
                ),
                single_identification=None,
                single_problem=None,
            )
        desc = set(descendants(admg, (item.variable,)))
        for parent in item.mechanism.parents:
            if parent not in observed_names:
                return _IdentifiabilityGateResult(
                    identified=False,
                    status=IdentificationStatus.NOT_IDENTIFIED,
                    basis=None,
                    witness=None,
                    reason=(
                        f"SoftMechanismIntervention on {item.variable!r} depends on "
                        f"unobserved or undeclared parent {parent!r}."
                    ),
                    single_identification=None,
                    single_problem=None,
                )
            if parent == item.variable or parent in desc:
                return _IdentifiabilityGateResult(
                    identified=False,
                    status=IdentificationStatus.UNSUPPORTED,
                    basis=None,
                    witness=None,
                    reason=(
                        f"SoftMechanismIntervention on {item.variable!r} introduces a "
                        f"causal cycle via descendant parent {parent!r}."
                    ),
                    single_identification=None,
                    single_problem=None,
                )
            soft_parents.add(parent)
        if isinstance(item.mechanism, InvertibleNoiseMechanism):
            district = _district_of_variable(admg, item.variable)
            if len(district) > 1:
                return _IdentifiabilityGateResult(
                    identified=False,
                    status=IdentificationStatus.NOT_IDENTIFIED,
                    basis=None,
                    witness=HedgeWitness(district=district, graph_id=admg.graph_id),
                    reason=(
                        f"Abductive SoftMechanismIntervention on {item.variable!r} reuses "
                        "exogenous noise that is confounded by a latent bidirected district."
                    ),
                    single_identification=None,
                    single_problem=None,
                )
    intervention_set = set(intervention_vars)
    joint_outcomes = tuple(
        name
        for name in admg.schema.names
        if name in (set(target_pnl_vars) | soft_parents) - intervention_set
    )
    joint_res = _identify_joint_distribution(
        admg,
        outcomes=joint_outcomes,
        interventions=intervention_vars,
    )
    if not joint_res.identified:
        return _IdentifiabilityGateResult(
            identified=False,
            status=joint_res.status,
            basis=None,
            witness=joint_res.witness,
            reason=joint_res.reason,
            single_identification=None,
            single_problem=None,
        )
    return _IdentifiabilityGateResult(
        identified=True,
        status=IdentificationStatus.IDENTIFIED,
        basis=IdentificationBasis.GENERAL_ID,
        witness=None,
        reason="Soft-mechanism counterfactual stress query jointly identified.",
        single_identification=None,
        single_problem=None,
    )


def _check_identifiability_gate(
    graph: StressGraph,
    plan: CounterfactualStressPlan,
    factual: FactualObservation | None,
) -> _IdentifiabilityGateResult:
    referenced = (
        {plan.outcome_variable}
        | set(plan.pnl_variables)
        | {item.variable for item in plan.interventions}
    )
    for name in sorted(referenced):
        if graph.schema.variable(name).observability is VariableObservability.LATENT:
            return _IdentifiabilityGateResult(
                identified=False,
                status=IdentificationStatus.NOT_IDENTIFIED,
                basis=None,
                witness=None,
                reason=f"Counterfactual stress variable {name!r} is latent and unobserved.",
                single_identification=None,
                single_problem=None,
            )
    has_latent = any(
        variable.observability is VariableObservability.LATENT
        for variable in graph.schema.variables
    )
    admg = _to_observed_admg(graph)
    intervention_vars = tuple(item.variable for item in plan.interventions)
    intervention_set = set(intervention_vars)
    target_pnl_vars = tuple(
        name
        for name in admg.schema.names
        if name in (set(plan.pnl_variables) | {plan.outcome_variable}) - intervention_set
    )
    if any(isinstance(item, SoftMechanismIntervention) for item in plan.interventions):
        return _gate_soft_interventions(admg, plan, intervention_vars, target_pnl_vars)

    if len(plan.interventions) > 1:
        if plan.adjustment_set is not None:
            return _IdentifiabilityGateResult(
                identified=False,
                status=IdentificationStatus.UNSUPPORTED,
                basis=None,
                witness=None,
                reason=(
                    "Single-exposure adjustment_set cannot certify joint multi-intervention "
                    "counterfactual stress queries."
                ),
                single_identification=None,
                single_problem=None,
            )
        joint_res = _identify_joint_distribution(
            admg,
            outcomes=target_pnl_vars,
            interventions=intervention_vars,
        )
        if not joint_res.identified:
            return _IdentifiabilityGateResult(
                identified=False,
                status=joint_res.status,
                basis=None,
                witness=joint_res.witness,
                reason=joint_res.reason,
                single_identification=None,
                single_problem=None,
            )
        return _IdentifiabilityGateResult(
            identified=True,
            status=IdentificationStatus.IDENTIFIED,
            basis=IdentificationBasis.GENERAL_ID,
            witness=None,
            reason="Joint multi-intervention counterfactual stress query identified.",
            single_identification=None,
            single_problem=None,
        )

    single_intervention = plan.interventions[0]
    if not isinstance(single_intervention, PerfectIntervention):
        raise TypeError("Expected PerfectIntervention on atomic identifiability branch.")
    outcome_result: IdentificationResult | None = None
    outcome_problem: CausalProblem | None = None
    for target_var in target_pnl_vars:
        res, prob = _identify_single_target(
            graph,
            has_latent,
            plan,
            single_intervention,
            target_var,
            factual,
        )
        if not res.identified:
            return _IdentifiabilityGateResult(
                identified=False,
                status=res.status,
                basis=None,
                witness=res.witness,
                reason=res.reason,
                single_identification=res,
                single_problem=prob,
            )
        if target_var == plan.outcome_variable:
            outcome_result = res
            outcome_problem = prob
    if len(target_pnl_vars) > 1:
        joint_res = _identify_joint_distribution(
            admg,
            outcomes=target_pnl_vars,
            interventions=intervention_vars,
        )
        if not joint_res.identified:
            return _IdentifiabilityGateResult(
                identified=False,
                status=joint_res.status,
                basis=None,
                witness=joint_res.witness,
                reason=joint_res.reason,
                single_identification=None,
                single_problem=None,
            )
    if outcome_result is None or outcome_problem is None:
        raise ValueError("Identifiability gate could not resolve outcome_variable.")
    return _IdentifiabilityGateResult(
        identified=True,
        status=outcome_result.status,
        basis=outcome_result.basis,
        witness=None,
        reason=outcome_result.reason,
        single_identification=outcome_result,
        single_problem=outcome_problem,
    )


def _fail_closed_result(
    *,
    graph: StressGraph,
    plan: CounterfactualStressPlan,
    identifiable: bool,
    identification_status: IdentificationStatus,
    identification_basis: IdentificationBasis | None,
    hedge_witness: HedgeWitness | None,
    counterfactual_status: CounterfactualStatus | None,
    reason: str,
) -> CounterfactualStressResult:
    nan_scalar = jnp.asarray(jnp.nan, dtype=plan.pnl_weights.dtype)
    payload = {
        "kind": "counterfactual-stress-result",
        "identifiable": identifiable,
        "successful": False,
        "identification_status": identification_status.value,
        "identification_basis": (
            None if identification_basis is None else identification_basis.value
        ),
        "witness_id": None if hedge_witness is None else hedge_witness.witness_id,
        "counterfactual_status": (
            None if counterfactual_status is None else int(counterfactual_status)
        ),
        "plan_id": plan.plan_id,
        "graph_id": graph.graph_id,
        "law_id": plan.law.law_id,
        "evidence_id": plan.evidence.binding_id,
        "reason": reason,
    }
    return CounterfactualStressResult(
        counterfactual_values=(),
        factual_pnl=nan_scalar,
        counterfactual_pnl=nan_scalar,
        pnl_delta=nan_scalar,
        expected_pnl_delta=nan_scalar,
        worst_pnl_delta=nan_scalar,
        baseline_probabilities=None,
        counterfactual_probabilities=None,
        identifiable=identifiable,
        successful=False,
        identification_status=identification_status,
        identification_basis=identification_basis,
        hedge_witness=hedge_witness,
        counterfactual_status=counterfactual_status,
        outcome_variable=plan.outcome_variable,
        schema=graph.schema,
        law=plan.law,
        evidence=plan.evidence,
        plan_id=plan.plan_id,
        graph_id=graph.graph_id,
        reason=reason,
        result_id=canonical_fingerprint(payload),
    )


def _evaluate_affine_pnl(
    schema: CausalSchema,
    values: tuple[Array, ...],
    plan: CounterfactualStressPlan,
) -> Array:
    selected = jnp.stack(
        tuple(
            values[schema.index(name)].astype(plan.pnl_weights.dtype)
            for name in plan.pnl_variables
        ),
        axis=-1,
    )
    return jnp.sum(selected * plan.pnl_weights, axis=-1) + plan.pnl_intercept


def _evaluate_soft_counterfactual(
    regime: MechanismRegime,
    factual: FactualObservation,
    noises: tuple[Array, ...],
) -> tuple[CounterfactualStatus, tuple[Array, ...], str]:
    count = factual.values[0].shape[0]
    replacements = {item.variable: item for item in regime.interventions.interventions}
    noise_by_output = {
        mechanism.output: noise
        for mechanism, noise in zip(regime.baseline.mechanisms, noises, strict=True)
    }
    values: dict[str, Array] = {}
    for node in regime.graph.topological_order:
        intervention = replacements.get(node)
        variable = regime.graph.schema.variable(node)
        if isinstance(intervention, PerfectIntervention):
            value = jnp.asarray(intervention.value)
            if value.shape == variable.event_shape:
                value = jnp.broadcast_to(value, (count,) + variable.event_shape)
        else:
            mechanism = (
                regime.baseline.mechanism(node)
                if intervention is None
                else (
                    intervention.mechanism
                    if isinstance(intervention, SoftMechanismIntervention)
                    else None
                )
            )
            if mechanism is None:
                return (
                    CounterfactualStatus.INTERVENTION_UNSUPPORTED,
                    (),
                    f"Unsupported intervention on {node!r}.",
                )
            parents = tuple(values[parent] for parent in mechanism.parents)
            if isinstance(mechanism, InvertibleNoiseMechanism):
                value = mechanism.evaluate(parents, noise_by_output[node])
            elif isinstance(mechanism, DeterministicMechanism):
                value = mechanism.evaluate(parents)
            else:
                return (
                    CounterfactualStatus.ABDUCTION_UNSUPPORTED,
                    (),
                    f"Soft-intervention mechanism {node!r} lacks exact abductive evaluation.",
                )
        if value.shape != (count,) + variable.event_shape:
            return (
                CounterfactualStatus.INVALID_FACTUAL,
                (),
                f"Counterfactual mechanism {node!r} returned an invalid shape.",
            )
        values[node] = value
    ordered = tuple(values[name] for name in regime.graph.schema.names)
    if not all(np.all(np.isfinite(np.asarray(val))) for val in ordered):
        return (
            CounterfactualStatus.NONFINITE,
            (),
            "Soft-intervention counterfactual execution produced non-finite values.",
        )
    return (
        CounterfactualStatus.SUCCESS,
        ordered,
        "Counterfactual evaluated under soft mechanism intervention with abducted noise.",
    )


def _evaluate_continuous_scm_stress(
    graph: StressGraph,
    scm: SCMPlan,
    plan: CounterfactualStressPlan,
    gate: _IdentifiabilityGateResult,
    factual: FactualObservation | None,
) -> CounterfactualStressResult:
    if factual is None:
        raise ValueError(
            "FactualObservation is required for abductive continuous-SCM counterfactual stress."
        )
    if factual.schema.schema_id != scm.graph.schema.schema_id:
        raise ValueError("factual observation schema must match scm schema.")
    abduction = abduct_factual(scm, factual)
    if not abduction.successful:
        return _fail_closed_result(
            graph=graph,
            plan=plan,
            identifiable=True,
            identification_status=gate.status,
            identification_basis=gate.basis,
            hedge_witness=None,
            counterfactual_status=abduction.status,
            reason=abduction.reason,
        )
    regime = build_intervention_regime(scm, plan.interventions)
    all_perfect = all(
        isinstance(item, PerfectIntervention) for item in plan.interventions
    )
    if all_perfect:
        cf = evaluate_counterfactual(regime, factual, abduction)
        cf_status = cf.status
        cf_values = cf.values
        cf_reason = cf.reason
    else:
        cf_status, cf_values, cf_reason = _evaluate_soft_counterfactual(
            regime,
            factual,
            abduction.noises,
        )
    if cf_status is not CounterfactualStatus.SUCCESS:
        return _fail_closed_result(
            graph=graph,
            plan=plan,
            identifiable=True,
            identification_status=gate.status,
            identification_basis=gate.basis,
            hedge_witness=None,
            counterfactual_status=cf_status,
            reason=cf_reason,
        )
    factual_pnl = _evaluate_affine_pnl(scm.graph.schema, factual.values, plan)
    cf_pnl = _evaluate_affine_pnl(scm.graph.schema, cf_values, plan)
    delta = cf_pnl - factual_pnl
    expected_delta = jnp.mean(delta)
    worst_delta = jnp.min(delta)
    payload = {
        "kind": "counterfactual-stress-result",
        "identifiable": True,
        "successful": True,
        "identification_status": gate.status.value,
        "identification_basis": (None if gate.basis is None else gate.basis.value),
        "plan_id": plan.plan_id,
        "graph_id": graph.graph_id,
        "regime_id": regime.regime_id,
        "factual_id": factual.factual_id,
        "expected_pnl_delta": expected_delta,
        "worst_pnl_delta": worst_delta,
        "law_id": plan.law.law_id,
        "evidence_id": plan.evidence.binding_id,
    }
    return CounterfactualStressResult(
        counterfactual_values=cf_values,
        factual_pnl=factual_pnl,
        counterfactual_pnl=cf_pnl,
        pnl_delta=delta,
        expected_pnl_delta=expected_delta,
        worst_pnl_delta=worst_delta,
        baseline_probabilities=None,
        counterfactual_probabilities=None,
        identifiable=True,
        successful=True,
        identification_status=gate.status,
        identification_basis=gate.basis,
        hedge_witness=None,
        counterfactual_status=cf_status,
        outcome_variable=plan.outcome_variable,
        schema=scm.graph.schema,
        law=plan.law,
        evidence=plan.evidence,
        plan_id=plan.plan_id,
        graph_id=graph.graph_id,
        reason=cf_reason,
        result_id=canonical_fingerprint(payload),
    )


def _finite_state_pnl(
    schema: CausalSchema,
    cardinalities: tuple[int, ...],
    plan: CounterfactualStressPlan,
) -> Array:
    grid = np.indices(cardinalities, dtype=np.float64)
    pnl = np.full(cardinalities, float(np.asarray(plan.pnl_intercept)), dtype=np.float64)
    weights = np.asarray(plan.pnl_weights, dtype=np.float64)
    for name, weight in zip(plan.pnl_variables, weights, strict=True):
        pnl = pnl + weight * grid[schema.index(name)]
    return jnp.asarray(pnl, dtype=plan.pnl_weights.dtype)


def _evaluate_finite_scm_plan_stress(
    graph: StressGraph,
    scm: SCMPlan,
    plan: CounterfactualStressPlan,
    gate: _IdentifiabilityGateResult,
) -> CounterfactualStressResult:
    base_compiled = compile_finite_scm(baseline_regime(scm))
    base_law = finite_observed_law_from_scm(base_compiled)
    cf_regime = build_intervention_regime(scm, plan.interventions)
    cf_compiled = compile_finite_scm(cf_regime)
    cf_law = finite_observed_law_from_scm(cf_compiled)
    state_pnl = _finite_state_pnl(scm.graph.schema, base_law.cardinalities, plan)
    base_probs = base_law.probabilities.astype(plan.pnl_weights.dtype)
    cf_probs = cf_law.probabilities.astype(plan.pnl_weights.dtype)
    factual_expected = jnp.sum(base_probs * state_pnl)
    cf_expected = jnp.sum(cf_probs * state_pnl)
    expected_delta = cf_expected - factual_expected
    # Distributional (Rung-2) finite-SCM evaluation identifies expected interventional PnL
    # delta; pathwise worst-case scenario delta requires Rung-3 abductive noise coupling.
    worst_delta = jnp.asarray(jnp.nan, dtype=plan.pnl_weights.dtype)
    payload = {
        "kind": "counterfactual-stress-result",
        "identifiable": True,
        "successful": True,
        "identification_status": gate.status.value,
        "identification_basis": (None if gate.basis is None else gate.basis.value),
        "plan_id": plan.plan_id,
        "graph_id": graph.graph_id,
        "regime_id": cf_regime.regime_id,
        "expected_pnl_delta": expected_delta,
        "law_id": plan.law.law_id,
        "evidence_id": plan.evidence.binding_id,
    }
    return CounterfactualStressResult(
        counterfactual_values=(),
        factual_pnl=factual_expected,
        counterfactual_pnl=cf_expected,
        pnl_delta=expected_delta,
        expected_pnl_delta=expected_delta,
        worst_pnl_delta=worst_delta,
        baseline_probabilities=base_probs,
        counterfactual_probabilities=cf_probs,
        identifiable=True,
        successful=True,
        identification_status=gate.status,
        identification_basis=gate.basis,
        hedge_witness=None,
        counterfactual_status=CounterfactualStatus.SUCCESS,
        outcome_variable=plan.outcome_variable,
        schema=scm.graph.schema,
        law=plan.law,
        evidence=plan.evidence,
        plan_id=plan.plan_id,
        graph_id=graph.graph_id,
        reason="Finite SCM counterfactual stress distribution evaluated successfully.",
        result_id=canonical_fingerprint(payload),
    )


def _evaluate_compiled_finite_scm_stress(
    graph: StressGraph,
    compiled: CompiledFiniteSCM,
    plan: CounterfactualStressPlan,
    gate: _IdentifiabilityGateResult,
) -> CounterfactualStressResult:
    if len(plan.interventions) != 1 or not isinstance(
        plan.interventions[0], PerfectIntervention
    ):
        raise ValueError(
            "CompiledFiniteSCM stress evaluation supports a single PerfectIntervention; "
            "pass an SCMPlan for multi-intervention or soft-mechanism regimes."
        )
    if plan.pnl_variables != (plan.outcome_variable,):
        raise ValueError(
            "CompiledFiniteSCM stress evaluation requires pnl_variables == (outcome_variable,)."
        )
    if gate.single_identification is None or gate.single_problem is None:
        raise ValueError(
            "CompiledFiniteSCM stress evaluation requires a single-intervention certificate."
        )
    base_law = finite_observed_law_from_scm(compiled)
    certificate = issue_identification_certificate(
        gate.single_identification, gate.single_problem
    )
    finite_effect = evaluate_finite_effect(certificate, gate.single_problem, base_law)
    if not finite_effect.successful:
        return _fail_closed_result(
            graph=graph,
            plan=plan,
            identifiable=True,
            identification_status=gate.status,
            identification_basis=gate.basis,
            hedge_witness=None,
            counterfactual_status=CounterfactualStatus.INVALID_FACTUAL,
            reason=finite_effect.reason,
        )
    outcome_idx = compiled.schema.index(plan.outcome_variable)
    base_probs = base_law.probabilities.astype(plan.pnl_weights.dtype)
    sum_axes = tuple(axis for axis in range(base_probs.ndim) if axis != outcome_idx)
    outcome_marginal = jnp.sum(base_probs, axis=sum_axes) if sum_axes else base_probs
    states = jnp.arange(
        base_law.cardinalities[outcome_idx],
        dtype=plan.pnl_weights.dtype,
    )
    factual_outcome_mean = jnp.sum(outcome_marginal * states)
    weight = plan.pnl_weights[0]
    factual_pnl = plan.pnl_intercept + weight * factual_outcome_mean
    cf_pnl = plan.pnl_intercept + weight * finite_effect.active_mean.astype(
        plan.pnl_weights.dtype
    )
    delta = cf_pnl - factual_pnl
    # Distributional (Rung-2) finite-effect evaluation identifies expected interventional
    # PnL delta only; pathwise worst-case scenario delta is unavailable without abduction.
    worst_delta = jnp.asarray(jnp.nan, dtype=plan.pnl_weights.dtype)
    payload = {
        "kind": "counterfactual-stress-result",
        "identifiable": True,
        "successful": True,
        "identification_status": gate.status.value,
        "identification_basis": (None if gate.basis is None else gate.basis.value),
        "plan_id": plan.plan_id,
        "graph_id": graph.graph_id,
        "compilation_id": compiled.compilation_id,
        "expected_pnl_delta": delta,
        "law_id": plan.law.law_id,
        "evidence_id": plan.evidence.binding_id,
    }
    return CounterfactualStressResult(
        counterfactual_values=(),
        factual_pnl=factual_pnl,
        counterfactual_pnl=cf_pnl,
        pnl_delta=delta,
        expected_pnl_delta=delta,
        worst_pnl_delta=worst_delta,
        baseline_probabilities=base_probs,
        counterfactual_probabilities=None,
        identifiable=True,
        successful=True,
        identification_status=gate.status,
        identification_basis=gate.basis,
        hedge_witness=None,
        counterfactual_status=CounterfactualStatus.SUCCESS,
        outcome_variable=plan.outcome_variable,
        schema=compiled.schema,
        law=plan.law,
        evidence=plan.evidence,
        plan_id=plan.plan_id,
        graph_id=graph.graph_id,
        reason="Compiled finite SCM stress effect identified and evaluated successfully.",
        result_id=canonical_fingerprint(payload),
    )


@checked
def evaluate_counterfactual_stress(
    graph: StressGraph,
    scm: StressSCM,
    plan: CounterfactualStressPlan,
    /,
    *,
    factual: FactualObservation | None = None,
) -> CounterfactualStressResult:
    """Gate stress evaluation on graphical identifiability before execution.

    Non-identifiable causal graphs fail closed without emitting PnL numbers.
    Direct mechanism interventions and pathwise abduction require an SCM with
    the same directed graph and no bidirected confounding in the gate graph.
    A finite observational factorization with a different graph can instead
    evaluate a supported atomic effect through the identification certificate.
    """

    graph.schema.index(plan.outcome_variable)
    for item in plan.interventions:
        graph.schema.index(item.variable)
    for name in plan.pnl_variables:
        graph.schema.index(name)
    scm_schema = scm.graph.schema if isinstance(scm, SCMPlan) else scm.schema
    if scm_schema.schema_id != graph.schema.schema_id:
        raise ValueError("graph and scm schemas must match exactly.")
    gate = _check_identifiability_gate(graph, plan, factual)
    if not gate.identified:
        return _fail_closed_result(
            graph=graph,
            plan=plan,
            identifiable=False,
            identification_status=gate.status,
            identification_basis=None,
            hedge_witness=gate.witness,
            counterfactual_status=None,
            reason=gate.reason,
        )
    if isinstance(scm, CompiledFiniteSCM):
        return _evaluate_compiled_finite_scm_stress(graph, scm, plan, gate)
    is_finite_scm = all(
        isinstance(mechanism, FiniteConditionalMechanism) for mechanism in scm.mechanisms
    )
    same_causal_graph = scm.graph.directed_edges == graph.directed_edges and not (
        isinstance(graph, CausalADMG) and graph.bidirected_edges
    )
    if not same_causal_graph:
        if is_finite_scm:
            observed = compile_finite_scm(baseline_regime(scm))
            return _evaluate_compiled_finite_scm_stress(graph, observed, plan, gate)
        return _fail_closed_result(
            graph=graph,
            plan=plan,
            identifiable=False,
            identification_status=IdentificationStatus.UNSUPPORTED,
            identification_basis=None,
            hedge_witness=None,
            counterfactual_status=None,
            reason=(
                "Pathwise stress requires an SCM matching the gate graph's directed "
                "edges and cannot reuse abducted noise under bidirected confounding."
            ),
        )
    if is_finite_scm:
        return _evaluate_finite_scm_plan_stress(graph, scm, plan, gate)
    return _evaluate_continuous_scm_stress(graph, scm, plan, gate, factual)


__all__ = [
    "CounterfactualStressPlan",
    "CounterfactualStressResult",
    "StressGraph",
    "StressIntervention",
    "StressSCM",
    "evaluate_counterfactual_stress",
]
