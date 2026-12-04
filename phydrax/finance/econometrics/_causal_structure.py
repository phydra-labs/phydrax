#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Causal financial structure discovery, factor falsification, transportability, and survival."""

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
    aalen_johansen,
    AbstractConditionalIndependenceTest,
    CausalCPDAG,
    CausalDAG,
    CausalDataset,
    CausalPAG,
    CausalPDAG,
    CausalSchema,
    CausalVariable,
    ConservativeFCIPlan,
    discover_conservative_fci,
    discover_ges,
    discover_pc_stable,
    DiscoveryBackgroundKnowledge,
    DiscoveryResourcePolicy,
    DiscoveryResult,
    EndpointMark,
    falsify_dag_local_markov,
    FisherZTest,
    GESPlan,
    GraphFalsificationResult,
    GraphFalsificationStatus,
    KernelConditionalIndependenceTest,
    OrientationEvidence,
    OverlapPolicy,
    OverlapStatus,
    PCStablePlan,
    transportability_weights,
    VariableScale,
)
from ...ml import AbstractRecipe, FeatureSchema, MLBatch, TargetSchema
from ...ml.linear import LogisticRegressionRecipe
from ...typing import checked, parse, PRNGKey
from ..core import FinanceEvidenceBinding, PhysicalLaw


type DiscoveryAlgorithm = Literal["conservative_fci", "pc_stable", "ges"]
type CITestKind = Literal["fisher_z", "kernel_ci"]


def _positive_int(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _positive_float(value: float, name: str) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _as_real_matrix(value: ArrayLike, name: str) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a nonempty 2D array.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{name} must be real-valued numeric.")
    return array.astype(inexact_result_type(array))


def _as_real_vector(value: ArrayLike, name: str, dtype: jnp.dtype) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{name} must be real-valued numeric.")
    return array.astype(dtype)


def _validate_unique_names(names: Sequence[str], owner: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise TypeError(f"{owner} must be a sequence of strings.")
    resolved = tuple(str(item).strip() for item in names)
    if not resolved or any(not item for item in resolved):
        raise ValueError(f"{owner} must contain non-empty names.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{owner} must contain unique names.")
    return resolved


def _validate_bool_mask(
    mask: ArrayLike | None,
    length: int,
    name: str,
) -> Array:
    if mask is None:
        return jnp.ones((length,), dtype=jnp.bool_)
    resolved = jnp.asarray(mask)
    if resolved.shape != (length,) or resolved.dtype != jnp.dtype(jnp.bool_):
        raise TypeError(f"{name} must be a boolean vector of length {length}.")
    if not bool(np.any(np.asarray(resolved))):
        raise ValueError(f"{name} must retain at least one active observation.")
    return resolved


@final
class CausalStructurePlan(StrictModule):
    """Configuration for temporally admissible financial causal structure discovery."""

    algorithm: DiscoveryAlgorithm = eqx.field(static=True)
    ci_test_kind: CITestKind = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    kernel_bandwidth: float = eqx.field(static=True)
    kernel_ridge: float = eqx.field(static=True)
    kernel_permutations: int = eqx.field(static=True)
    max_lag: int = eqx.field(static=True)
    maximum_conditioning_depth: int = eqx.field(static=True)
    maximum_ci_tests: int = eqx.field(static=True)
    maximum_extensions: int = eqx.field(static=True)
    ges_penalty_discount: float = eqx.field(static=True)
    ges_maximum_steps: int = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        law: PhysicalLaw,
        evidence: FinanceEvidenceBinding,
        algorithm: DiscoveryAlgorithm = "conservative_fci",
        ci_test_kind: CITestKind = "fisher_z",
        alpha: float = 0.05,
        kernel_bandwidth: float = 1.0,
        kernel_ridge: float = 1.0e-3,
        kernel_permutations: int = 199,
        max_lag: int = 0,
        maximum_conditioning_depth: int = 3,
        maximum_ci_tests: int = 10_000,
        maximum_extensions: int = 4_096,
        ges_penalty_discount: float = 1.0,
        ges_maximum_steps: int = 100,
    ) -> None:
        parsed_algorithm = parse(algorithm, DiscoveryAlgorithm, "algorithm")
        parsed_ci = parse(ci_test_kind, CITestKind, "ci_test_kind")
        alpha_val = float(alpha)
        if not isfinite(alpha_val) or not 0.0 < alpha_val < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1).")
        bandwidth = _positive_float(kernel_bandwidth, "kernel_bandwidth")
        ridge = _positive_float(kernel_ridge, "kernel_ridge")
        perms = _positive_int(kernel_permutations, "kernel_permutations", minimum=19)
        lag = _positive_int(max_lag, "max_lag", minimum=0)
        depth = _positive_int(
            maximum_conditioning_depth,
            "maximum_conditioning_depth",
            minimum=0,
        )
        ci_limit = _positive_int(maximum_ci_tests, "maximum_ci_tests", minimum=1)
        ext_limit = _positive_int(maximum_extensions, "maximum_extensions", minimum=1)
        penalty = _positive_float(ges_penalty_discount, "ges_penalty_discount")
        ges_steps = _positive_int(ges_maximum_steps, "ges_maximum_steps", minimum=1)
        payload = {
            "kind": "causal-structure-plan",
            "algorithm": parsed_algorithm,
            "ci_test_kind": parsed_ci,
            "alpha": alpha_val,
            "kernel_bandwidth": bandwidth,
            "kernel_ridge": ridge,
            "kernel_permutations": perms,
            "max_lag": lag,
            "maximum_conditioning_depth": depth,
            "maximum_ci_tests": ci_limit,
            "maximum_extensions": ext_limit,
            "ges_penalty_discount": penalty,
            "ges_maximum_steps": ges_steps,
            "law_id": law.law_id,
            "evidence_id": evidence.binding_id,
        }
        self.algorithm = parsed_algorithm
        self.ci_test_kind = parsed_ci
        self.alpha = alpha_val
        self.kernel_bandwidth = bandwidth
        self.kernel_ridge = ridge
        self.kernel_permutations = perms
        self.max_lag = lag
        self.maximum_conditioning_depth = depth
        self.maximum_ci_tests = ci_limit
        self.maximum_extensions = ext_limit
        self.ges_penalty_discount = penalty
        self.ges_maximum_steps = ges_steps
        self.law = law
        self.evidence = evidence
        self.plan_id = canonical_fingerprint(payload)


@final
class CausalStructureResult(StrictModule):
    """Discovered causal factor graph with temporal precedence provenance."""

    discovery: DiscoveryResult = eqx.field(static=True)
    graph: CausalCPDAG | CausalPDAG | CausalPAG = eqx.field(static=True)
    schema: CausalSchema = eqx.field(static=True)
    background_knowledge: DiscoveryBackgroundKnowledge = eqx.field(static=True)
    temporal_orientations: tuple[OrientationEvidence, ...] = eqx.field(static=True)
    future_to_past_violations: tuple[tuple[str, str], ...] = eqx.field(static=True)
    temporally_admissible: bool = eqx.field(static=True)
    successful: bool = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


@final
class CausalFactorFalsificationResult(StrictModule):
    """Local-Markov falsification outcome for a hypothesized factor DAG."""

    falsification: GraphFalsificationResult = eqx.field(static=True)
    status: GraphFalsificationStatus = eqx.field(static=True)
    rejected: bool = eqx.field(static=True)
    tested_implications: int = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


@final
class TransportabilityReport(StrictModule):
    """Regime-shift importance weights with ESS and overlap admissibility diagnostics."""

    weights: Array
    normalized_weights: Array
    target_probability: Array
    source_probability: Array
    effective_sample_size: Array
    effective_sample_ratio: Array
    maximum_weight: Array
    minimum_probability: Array
    overlap_status: Array
    successful: Array
    source_law: PhysicalLaw = eqx.field(static=True)
    target_law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


@final
class CompetingRisksSurvivalResult(StrictModule):
    """Aalen-Johansen survival and cause-specific cumulative incidence curves."""

    times: Array
    survival: Array
    cumulative_incidence: Array
    total_incidence: Array
    conservation_residual: Array
    at_risk_count: int = eqx.field(static=True)
    event_counts: tuple[int, ...] = eqx.field(static=True)
    censored_count: int = eqx.field(static=True)
    cause_names: tuple[str, ...] = eqx.field(static=True)
    law: PhysicalLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def incidence_for(self, cause_name: str, /) -> Array:
        """Return the cumulative incidence trajectory for one declared cause."""

        if cause_name not in self.cause_names:
            raise KeyError(f"Unknown competing risk cause {cause_name!r}.")
        return self.cumulative_incidence[:, self.cause_names.index(cause_name)]


def _build_discovery_dataset(
    observations: ArrayLike,
    variable_names: Sequence[str],
    *,
    max_lag: int,
    temporal_tiers: Sequence[int] | None,
    valid_mask: ArrayLike | None,
) -> tuple[CausalSchema, CausalDataset]:
    matrix = _as_real_matrix(observations, "observations")
    names = _validate_unique_names(variable_names, "variable_names")
    n_rows, n_vars = matrix.shape
    if len(names) != n_vars:
        raise ValueError("variable_names length must match observations column count.")
    mask = _validate_bool_mask(valid_mask, n_rows, "valid_mask")
    host_matrix = np.asarray(matrix)
    host_mask = np.asarray(mask)
    if max_lag > 0 and temporal_tiers is not None:
        raise ValueError(
            "Supply either plan.max_lag > 0 or explicit temporal_tiers, not both."
        )
    if max_lag > 0:
        if n_rows <= max_lag:
            raise ValueError("observations must have more rows than plan.max_lag.")
        window_valid = np.ones((n_rows - max_lag,), dtype=np.bool_)
        for offset in range(max_lag + 1):
            window_valid &= host_mask[offset : n_rows - max_lag + offset]
        if not bool(np.any(window_valid)):
            raise ValueError(
                "No complete lagged windows remain after applying valid_mask."
            )
        variables: list[CausalVariable] = []
        columns: list[Array] = []
        for lag in range(max_lag, -1, -1):
            tier = max_lag - lag
            start = max_lag - lag
            end = n_rows - lag
            slice_block = host_matrix[start:end, :]
            if not np.all(np.isfinite(slice_block[window_valid])):
                raise ValueError("Active lagged observations must be finite.")
            for col_idx, base_name in enumerate(names):
                col_name = base_name if lag == 0 else f"{base_name}_lag{lag}"
                variables.append(
                    CausalVariable(
                        name=col_name,
                        scale=VariableScale.CONTINUOUS,
                        temporal_tier=tier,
                    )
                )
                clean = np.where(window_valid, slice_block[:, col_idx], 0.0)
                columns.append(jnp.asarray(clean, dtype=matrix.dtype))
        schema = CausalSchema(tuple(variables))
        dataset = CausalDataset(
            schema=schema,
            values=tuple(columns),
            sample_mask=jnp.asarray(window_valid, dtype=jnp.bool_),
        )
        return schema, dataset

    if temporal_tiers is not None:
        tiers = tuple(temporal_tiers)
        if len(tiers) != n_vars:
            raise ValueError("temporal_tiers length must match variable_names.")
        resolved_tiers: tuple[int | None, ...] = tuple(
            _positive_int(tier, "temporal_tiers entry", minimum=0) for tier in tiers
        )
    else:
        resolved_tiers = tuple(None for _ in names)
    if not np.all(np.isfinite(host_matrix[host_mask])):
        raise ValueError("Active observations must be finite.")
    variables = [
        CausalVariable(
            name=name,
            scale=VariableScale.CONTINUOUS,
            temporal_tier=tier,
        )
        for name, tier in zip(names, resolved_tiers, strict=True)
    ]
    schema = CausalSchema(tuple(variables))
    columns = [
        jnp.where(mask, matrix[:, col_idx], jnp.asarray(0.0, dtype=matrix.dtype))
        for col_idx in range(n_vars)
    ]
    dataset = CausalDataset(schema=schema, values=tuple(columns), sample_mask=mask)
    return schema, dataset


def _temporal_forbidden_orientations(
    schema: CausalSchema,
) -> tuple[tuple[str, str], ...]:
    forbidden: list[tuple[str, str]] = []
    for source in schema.variables:
        if source.temporal_tier is None:
            continue
        for target in schema.variables:
            if target.temporal_tier is None:
                continue
            if source.temporal_tier > target.temporal_tier:
                forbidden.append((source.name, target.name))
    return tuple(forbidden)


def _build_ci_test(plan: CausalStructurePlan) -> AbstractConditionalIndependenceTest:
    match plan.ci_test_kind:
        case "fisher_z":
            return FisherZTest(alpha=plan.alpha)
        case "kernel_ci":
            return KernelConditionalIndependenceTest(
                alpha=plan.alpha,
                bandwidth=plan.kernel_bandwidth,
                ridge=plan.kernel_ridge,
                permutations=plan.kernel_permutations,
            )
        case _ as unreachable:
            assert_never(unreachable)


def _canonical_edge_key(
    schema: CausalSchema, left: str, right: str
) -> tuple[tuple[str, str], int, int]:
    if schema.index(left) < schema.index(right):
        return (left, right), 0, 1
    return (right, left), 1, 0


def _apply_pag_temporal_and_required_marks(
    discovery: DiscoveryResult,
    schema: CausalSchema,
    knowledge: DiscoveryBackgroundKnowledge,
) -> tuple[
    dict[tuple[str, str], list[EndpointMark]],
    list[OrientationEvidence],
    list[tuple[str, str]],
]:
    if not isinstance(discovery.graph, CausalPAG):
        raise TypeError("Expected CausalPAG from conservative FCI discovery.")
    endpoints: dict[tuple[str, str], list[EndpointMark]] = {}
    temporal_evidence: list[OrientationEvidence] = []
    conflicts: list[tuple[str, str]] = []
    for left, left_mark, right, right_mark in discovery.graph.endpoint_edges:
        left_tier = schema.variable(left).temporal_tier
        right_tier = schema.variable(right).temporal_tier
        # Surface existing directed future-to-past edges without silently converting <- to <->.
        if (
            left_tier is not None
            and right_tier is not None
            and left_tier < right_tier
            and left_mark is EndpointMark.ARROW
            and right_mark is EndpointMark.TAIL
        ):
            endpoints[(left, right)] = [left_mark, right_mark]
            conflicts.append((right, left))
            continue
        if (
            left_tier is not None
            and right_tier is not None
            and right_tier < left_tier
            and right_mark is EndpointMark.ARROW
            and left_mark is EndpointMark.TAIL
        ):
            endpoints[(left, right)] = [left_mark, right_mark]
            conflicts.append((left, right))
            continue
        marks = [EndpointMark.CIRCLE, EndpointMark.CIRCLE]
        if left_tier is not None and right_tier is not None and left_tier != right_tier:
            if left_tier < right_tier:
                marks[1] = EndpointMark.ARROW
                temporal_evidence.append(
                    OrientationEvidence(left, right, "temporal_precedence", ())
                )
            else:
                marks[0] = EndpointMark.ARROW
                temporal_evidence.append(
                    OrientationEvidence(right, left, "temporal_precedence", ())
                )
        endpoints[(left, right)] = marks
    for src, tgt in knowledge.required_orientations:
        key, src_side, tgt_side = _canonical_edge_key(schema, src, tgt)
        if key in endpoints:
            endpoints[key][src_side] = EndpointMark.TAIL
            endpoints[key][tgt_side] = EndpointMark.ARROW
            temporal_evidence.append(
                OrientationEvidence(src, tgt, "required_orientation", ())
            )
    return endpoints, temporal_evidence, conflicts


def _apply_pag_colliders(
    discovery: DiscoveryResult,
    schema: CausalSchema,
    endpoints: dict[tuple[str, str], list[EndpointMark]],
    conflicts: list[tuple[str, str]],
) -> tuple[set[tuple[str, str, str]], dict[tuple[str, str], set[str]]]:
    collider_triples: set[tuple[str, str, str]] = set()
    for item in discovery.orientation_evidence:
        if item.rule != "unshielded_collider":
            continue
        key, _, mid_side = _canonical_edge_key(schema, item.source, item.target)
        if key not in endpoints:
            continue
        if endpoints[key][mid_side] is EndpointMark.TAIL:
            conflicts.append((item.source, item.target))
        else:
            endpoints[key][mid_side] = EndpointMark.ARROW
        for other in item.premises:
            outer = (
                (item.source, other)
                if schema.index(item.source) < schema.index(other)
                else (other, item.source)
            )
            collider_triples.add((outer[0], item.target, outer[1]))

    separators: dict[tuple[str, str], set[str]] = {}
    for sep in discovery.separation_evidence:
        sep_key, _, _ = _canonical_edge_key(schema, sep.left, sep.right)
        separators[sep_key] = set(sep.conditioned)
    return collider_triples, separators


def _pag_r1_orientation_step(
    schema: CausalSchema,
    endpoints: dict[tuple[str, str], list[EndpointMark]],
    neighbors: dict[str, list[str]],
    collider_triples: set[tuple[str, str, str]],
    separators: dict[tuple[str, str], set[str]],
    forbidden_set: set[tuple[str, str]],
    temporal_evidence: list[OrientationEvidence],
    conflicts: list[tuple[str, str]],
) -> bool:
    """Apply one sweep of FCI Rule R1 after temporal precedence, surfacing conflicts."""
    changed = False
    for middle in schema.names:
        adj = neighbors[middle]
        incoming = [
            left
            for left in adj
            if endpoints[_canonical_edge_key(schema, left, middle)[0]][
                _canonical_edge_key(schema, left, middle)[2]
            ]
            is EndpointMark.ARROW
        ]
        for left in incoming:
            for right in adj:
                if right == left:
                    continue
                pair_lr, _, _ = _canonical_edge_key(schema, left, right)
                if pair_lr in endpoints:
                    continue
                triple = (pair_lr[0], middle, pair_lr[1])
                if triple in collider_triples or middle not in separators.get(
                    pair_lr, ()
                ):
                    continue
                key_mr, mid_side_mr, right_side_mr = _canonical_edge_key(
                    schema, middle, right
                )
                if endpoints[key_mr][mid_side_mr] is not EndpointMark.CIRCLE:
                    continue
                mid_tier = schema.variable(middle).temporal_tier
                right_tier = schema.variable(right).temporal_tier
                if (
                    mid_tier is not None
                    and right_tier is not None
                    and mid_tier > right_tier
                ) or (middle, right) in forbidden_set:
                    conflicts.append((middle, right))
                    continue
                endpoints[key_mr][mid_side_mr] = EndpointMark.TAIL
                endpoints[key_mr][right_side_mr] = EndpointMark.ARROW
                temporal_evidence.append(
                    OrientationEvidence(middle, right, "fci_r1_after_temporal", (left,))
                )
                changed = True
    return changed


def _apply_pag_colliders_and_r1_closure(
    discovery: DiscoveryResult,
    schema: CausalSchema,
    knowledge: DiscoveryBackgroundKnowledge,
    endpoints: dict[tuple[str, str], list[EndpointMark]],
    temporal_evidence: list[OrientationEvidence],
    conflicts: list[tuple[str, str]],
) -> None:
    collider_triples, separators = _apply_pag_colliders(
        discovery, schema, endpoints, conflicts
    )
    forbidden_set = set(knowledge.forbidden_orientations)
    neighbors: dict[str, list[str]] = {name: [] for name in schema.names}
    for u, v in endpoints:
        neighbors[u].append(v)
        neighbors[v].append(u)

    while _pag_r1_orientation_step(
        schema,
        endpoints,
        neighbors,
        collider_triples,
        separators,
        forbidden_set,
        temporal_evidence,
        conflicts,
    ):
        pass


def _enforce_pag_temporal_precedence(
    discovery: DiscoveryResult,
    schema: CausalSchema,
    knowledge: DiscoveryBackgroundKnowledge | None = None,
) -> tuple[CausalPAG, tuple[OrientationEvidence, ...], tuple[tuple[str, str], ...]]:
    resolved_knowledge = (
        DiscoveryBackgroundKnowledge(schema=schema) if knowledge is None else knowledge
    )
    endpoints, temporal_evidence, conflicts = _apply_pag_temporal_and_required_marks(
        discovery, schema, resolved_knowledge
    )
    _apply_pag_colliders_and_r1_closure(
        discovery, schema, resolved_knowledge, endpoints, temporal_evidence, conflicts
    )
    updated_edges = tuple(
        (left, marks[0], right, marks[1])
        for (left, right), marks in sorted(
            endpoints.items(),
            key=lambda item: (schema.index(item[0][0]), schema.index(item[0][1])),
        )
    )
    unique_conflicts = tuple(dict.fromkeys(conflicts))
    provenance = canonical_fingerprint(
        {
            "kind": "temporally-oriented-pag",
            "discovery_result_id": discovery.result_id,
            "temporal_orientations": [
                (item.source, item.target, item.rule) for item in temporal_evidence
            ],
            "conflicts": unique_conflicts,
        }
    )
    oriented = CausalPAG(
        schema=schema,
        endpoint_edges=updated_edges,
        provenance_id=provenance,
    )
    return oriented, tuple(temporal_evidence), unique_conflicts


def _find_future_to_past_violations(
    graph: CausalCPDAG | CausalPDAG | CausalPAG,
    schema: CausalSchema,
) -> tuple[tuple[str, str], ...]:
    violations: list[tuple[str, str]] = []
    if isinstance(graph, CausalPAG):
        for left, left_mark, right, right_mark in graph.endpoint_edges:
            left_tier = schema.variable(left).temporal_tier
            right_tier = schema.variable(right).temporal_tier
            if left_tier is None or right_tier is None or left_tier == right_tier:
                continue
            if left_tier > right_tier and left_mark is not EndpointMark.ARROW:
                violations.append((left, right))
            elif right_tier > left_tier and right_mark is not EndpointMark.ARROW:
                violations.append((right, left))
        return tuple(violations)
    for source, target in graph.directed_edges:
        source_tier = schema.variable(source).temporal_tier
        target_tier = schema.variable(target).temporal_tier
        if (
            source_tier is not None
            and target_tier is not None
            and source_tier > target_tier
        ):
            violations.append((source, target))
    return tuple(violations)


@checked
def discover_financial_causal_graph(
    observations: ArrayLike,
    variable_names: Sequence[str],
    plan: CausalStructurePlan,
    /,
    *,
    temporal_tiers: Sequence[int] | None = None,
    valid_mask: ArrayLike | None = None,
    required_adjacencies: Sequence[tuple[str, str]] = (),
    forbidden_adjacencies: Sequence[tuple[str, str]] = (),
    required_orientations: Sequence[tuple[str, str]] = (),
    forbidden_orientations: Sequence[tuple[str, str]] = (),
    key: PRNGKey | None = None,
) -> CausalStructureResult:
    """Discover a financial causal graph with automatic temporal-precedence constraints."""

    if plan.ci_test_kind == "kernel_ci" and plan.algorithm != "ges" and key is None:
        raise ValueError(
            "KernelConditionalIndependenceTest discovery requires an explicit JAX PRNG key."
        )
    schema, dataset = _build_discovery_dataset(
        observations,
        variable_names,
        max_lag=plan.max_lag,
        temporal_tiers=temporal_tiers,
        valid_mask=valid_mask,
    )
    temporal_forbidden = _temporal_forbidden_orientations(schema)
    merged_forbidden = tuple(forbidden_orientations) + temporal_forbidden
    knowledge = DiscoveryBackgroundKnowledge(
        schema=schema,
        required_adjacencies=required_adjacencies,
        forbidden_adjacencies=forbidden_adjacencies,
        required_orientations=required_orientations,
        forbidden_orientations=merged_forbidden,
    )
    resources = DiscoveryResourcePolicy(
        maximum_ci_tests=plan.maximum_ci_tests,
        maximum_conditioning_depth=plan.maximum_conditioning_depth,
        maximum_extensions=plan.maximum_extensions,
    )
    temporal_orientations: tuple[OrientationEvidence, ...] = ()
    orientation_conflicts: tuple[tuple[str, str], ...] = ()
    match plan.algorithm:
        case "conservative_fci":
            ci_test = _build_ci_test(plan)
            fci_plan = ConservativeFCIPlan(
                ci_test=ci_test,
                knowledge=knowledge,
                resources=resources,
            )
            discovery = discover_conservative_fci(dataset, fci_plan, key=key)
            graph, temporal_orientations, orientation_conflicts = (
                _enforce_pag_temporal_precedence(discovery, schema, knowledge)
            )
        case "pc_stable":
            ci_test = _build_ci_test(plan)
            pc_plan = PCStablePlan(
                ci_test=ci_test,
                knowledge=knowledge,
                resources=resources,
            )
            discovery = discover_pc_stable(dataset, pc_plan, key=key)
            graph = discovery.graph
            temporal_orientations = tuple(
                item
                for item in discovery.orientation_evidence
                if item.rule == "temporal_tier"
            )
        case "ges":
            has_knowledge = bool(
                knowledge.required_adjacencies
                or knowledge.forbidden_adjacencies
                or knowledge.required_orientations
                or knowledge.forbidden_orientations
                or temporal_tiers is not None
                or plan.max_lag > 0
            )
            if has_knowledge:
                raise ValueError(
                    "GES discovery does not support background knowledge or temporal-tier "
                    "constraints; use algorithm='pc_stable' or algorithm='conservative_fci'."
                )
            ges_plan = GESPlan(
                penalty_discount=plan.ges_penalty_discount,
                maximum_steps=plan.ges_maximum_steps,
                resources=resources,
            )
            discovery = discover_ges(dataset, ges_plan)
            graph = discovery.graph
        case _ as unreachable:
            assert_never(unreachable)
    graph_violations = _find_future_to_past_violations(graph, schema)
    violations = tuple(dict.fromkeys(graph_violations + orientation_conflicts))
    temporally_admissible = len(violations) == 0
    successful = discovery.successful and temporally_admissible
    payload = {
        "kind": "causal-structure-result",
        "discovery_id": discovery.result_id,
        "graph_id": graph.graph_id,
        "knowledge_id": knowledge.knowledge_id,
        "violations": violations,
        "successful": successful,
        "law_id": plan.law.law_id,
        "evidence_id": plan.evidence.binding_id,
        "plan_id": plan.plan_id,
    }
    return CausalStructureResult(
        discovery=discovery,
        graph=graph,
        schema=schema,
        background_knowledge=knowledge,
        temporal_orientations=temporal_orientations,
        future_to_past_violations=violations,
        temporally_admissible=temporally_admissible,
        successful=successful,
        law=plan.law,
        evidence=plan.evidence,
        plan_id=plan.plan_id,
        result_id=canonical_fingerprint(payload),
    )


@checked
def falsify_causal_factor_graph(
    observations: ArrayLike,
    graph: CausalDAG,
    law: PhysicalLaw,
    evidence: FinanceEvidenceBinding,
    /,
    *,
    ci_test: AbstractConditionalIndependenceTest | None = None,
    valid_mask: ArrayLike | None = None,
    maximum_tests: int = 10_000,
    key: PRNGKey | None = None,
) -> CausalFactorFalsificationResult:
    """Test local-Markov conditional-independence implications of a factor DAG."""

    matrix = _as_real_matrix(observations, "observations")
    n_rows, n_vars = matrix.shape
    if n_vars != len(graph.schema.variables):
        raise ValueError(
            "observations column count must match graph.schema variable count."
        )
    mask = _validate_bool_mask(valid_mask, n_rows, "valid_mask")
    if not np.all(np.isfinite(np.asarray(matrix)[np.asarray(mask)])):
        raise ValueError("Active observations must be finite.")
    max_tests = _positive_int(maximum_tests, "maximum_tests", minimum=1)
    columns = tuple(
        jnp.where(mask, matrix[:, col_idx], jnp.asarray(0.0, dtype=matrix.dtype))
        for col_idx in range(n_vars)
    )
    dataset = CausalDataset(schema=graph.schema, values=columns, sample_mask=mask)
    resolved_test = FisherZTest(alpha=0.05) if ci_test is None else ci_test
    falsification = falsify_dag_local_markov(
        dataset,
        graph,
        resolved_test,
        maximum_tests=max_tests,
        key=key,
    )
    rejected = falsification.status is GraphFalsificationStatus.REJECTED
    payload = {
        "kind": "causal-factor-falsification-result",
        "falsification_id": falsification.result_id,
        "status": falsification.status.value,
        "law_id": law.law_id,
        "evidence_id": evidence.binding_id,
    }
    return CausalFactorFalsificationResult(
        falsification=falsification,
        status=falsification.status,
        rejected=rejected,
        tested_implications=falsification.tested_implications,
        reason=falsification.reason,
        law=law,
        evidence=evidence,
        result_id=canonical_fingerprint(payload),
    )


def _estimate_domain_probabilities(
    source_active: Array,
    target_active: Array,
    *,
    recipe: AbstractRecipe,
    key: PRNGKey,
) -> tuple[Array, Array, bool]:
    n_source = source_active.shape[0]
    n_target = target_active.shape[0]
    dtype = source_active.dtype
    pooled_x = jnp.concatenate((source_active, target_active), axis=0)
    pooled_y = jnp.concatenate(
        (
            jnp.zeros((n_source,), dtype=jnp.int32),
            jnp.ones((n_target,), dtype=jnp.int32),
        ),
        axis=0,
    )
    feature_schema = FeatureSchema(
        tuple(f"factor_{idx}" for idx in range(source_active.shape[1]))
    )
    target_schema = TargetSchema("binary", class_labels=(0, 1))
    fit = recipe.fit_batch(
        MLBatch(
            pooled_x,
            pooled_y,
            feature_schema=feature_schema,
            target_schema=target_schema,
        ),
        key=key,
    )
    if not bool(np.asarray(fit.valid)):
        nan_vec = jnp.full((n_source,), jnp.nan, dtype=dtype)
        return nan_vec, nan_vec, False
    p_target = jax.vmap(fit.model)(source_active).reshape((n_source,)).astype(dtype)
    prior_target = jnp.full(
        (n_source,),
        float(n_target) / float(n_source + n_target),
        dtype=dtype,
    )
    return p_target, prior_target, True


def _transportability_failure(
    *,
    n_source: int,
    dtype: jnp.dtype,
    target_prob: Array,
    source_prob: Array,
    min_prob_observed: Array,
    overlap_status: OverlapStatus,
    source_law: PhysicalLaw,
    target_law: PhysicalLaw,
    evidence: FinanceEvidenceBinding,
    policy: OverlapPolicy,
    reason: str,
) -> TransportabilityReport:
    nan_vec = jnp.full((n_source,), jnp.nan, dtype=dtype)
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    status = jnp.asarray(int(overlap_status), dtype=jnp.int32)
    payload = {
        "kind": "transportability-report",
        "overlap_status": int(overlap_status),
        "successful": False,
        "source_law_id": source_law.law_id,
        "target_law_id": target_law.law_id,
        "evidence_id": evidence.binding_id,
        "policy_id": policy.policy_id,
        "reason": reason,
    }
    return TransportabilityReport(
        weights=nan_vec,
        normalized_weights=nan_vec,
        target_probability=target_prob,
        source_probability=source_prob,
        effective_sample_size=nan_scalar,
        effective_sample_ratio=nan_scalar,
        maximum_weight=nan_scalar,
        minimum_probability=min_prob_observed,
        overlap_status=status,
        successful=jnp.asarray(False, dtype=jnp.bool_),
        source_law=source_law,
        target_law=target_law,
        evidence=evidence,
        policy_id=policy.policy_id,
        reason=reason,
        result_id=canonical_fingerprint(payload),
    )


def _prepare_transportability_covariates(
    source_covariates: ArrayLike,
    target_covariates: ArrayLike,
    source_law: PhysicalLaw,
    target_law: PhysicalLaw,
    source_valid_mask: ArrayLike | None,
    target_valid_mask: ArrayLike | None,
) -> tuple[Array, Array, jnp.dtype]:
    if source_law.factor_layout_id != target_law.factor_layout_id:
        raise ValueError(
            "Regime transportability requires matching factor_layout_id across PhysicalLaws."
        )
    source_mat = _as_real_matrix(source_covariates, "source_covariates")
    target_mat = _as_real_matrix(target_covariates, "target_covariates")
    if source_mat.shape[1] != target_mat.shape[1]:
        raise ValueError("source_covariates and target_covariates must match columns.")
    dtype = jnp.result_type(source_mat.dtype, target_mat.dtype)
    source_mat = source_mat.astype(dtype)
    target_mat = target_mat.astype(dtype)
    source_mask = _validate_bool_mask(
        source_valid_mask, source_mat.shape[0], "source_valid_mask"
    )
    target_mask = _validate_bool_mask(
        target_valid_mask, target_mat.shape[0], "target_valid_mask"
    )
    source_active = source_mat[source_mask]
    target_active = target_mat[target_mask]
    if not np.all(np.isfinite(np.asarray(source_active))) or not np.all(
        np.isfinite(np.asarray(target_active))
    ):
        raise ValueError("Active source and target covariates must be finite.")
    return source_active, target_active, dtype


def _resolve_transportability_probabilities(
    source_active: Array,
    target_active: Array,
    dtype: jnp.dtype,
    *,
    target_probability: ArrayLike | None,
    source_probability: ArrayLike | None,
    domain_recipe: AbstractRecipe | None,
    key: PRNGKey | None,
) -> tuple[Array, Array, bool]:
    if (target_probability is None) != (source_probability is None):
        raise ValueError(
            "target_probability and source_probability must be supplied together or omitted together."
        )
    n_source = source_active.shape[0]
    if target_probability is not None and source_probability is not None:
        p_target = _as_real_vector(target_probability, "target_probability", dtype)
        p_source = _as_real_vector(source_probability, "source_probability", dtype)
        if p_target.shape != (n_source,) or p_source.shape != (n_source,):
            raise ValueError(
                "Supplied transport probabilities must have shape (n_active_source,)."
            )
        return p_target, p_source, True
    recipe = (
        LogisticRegressionRecipe(
            l2_strength=1.0e-2,
            fit_intercept=True,
            max_iterations=1000,
            tolerance=1.0e-7,
        )
        if domain_recipe is None
        else domain_recipe
    )
    fit_key = jax.random.key(0) if key is None else key
    return _estimate_domain_probabilities(
        source_active,
        target_active,
        recipe=recipe,
        key=fit_key,
    )


def _build_transportability_report(
    p_target: Array,
    p_source: Array,
    fit_ok: bool,
    dtype: jnp.dtype,
    *,
    source_law: PhysicalLaw,
    target_law: PhysicalLaw,
    evidence: FinanceEvidenceBinding,
    policy: OverlapPolicy,
) -> TransportabilityReport:
    n_source = p_target.shape[0]
    min_prob_val = jnp.minimum(
        jnp.min(jnp.minimum(p_target, 1.0 - p_target)),
        jnp.min(jnp.minimum(p_source, 1.0 - p_source)),
    )
    target_host = np.asarray(p_target)
    source_host = np.asarray(p_source)
    probs_finite = bool(
        np.all(np.isfinite(target_host)) and np.all(np.isfinite(source_host))
    )
    probs_in_unit = bool(
        probs_finite
        and np.all(target_host > 0.0)
        and np.all(target_host < 1.0)
        and np.all(source_host > 0.0)
        and np.all(source_host < 1.0)
    )
    if not fit_ok or not probs_in_unit:
        return _transportability_failure(
            n_source=n_source,
            dtype=dtype,
            target_prob=p_target,
            source_prob=p_source,
            min_prob_observed=min_prob_val,
            overlap_status=OverlapStatus.PROPENSITY_OUT_OF_RANGE,
            source_law=source_law,
            target_law=target_law,
            evidence=evidence,
            policy=policy,
            reason="Domain-membership probability estimation failed or exited (0, 1).",
        )
    if float(np.asarray(min_prob_val)) < policy.minimum_propensity:
        return _transportability_failure(
            n_source=n_source,
            dtype=dtype,
            target_prob=p_target,
            source_prob=p_source,
            min_prob_observed=min_prob_val,
            overlap_status=OverlapStatus.MINIMUM_PROPENSITY,
            source_law=source_law,
            target_law=target_law,
            evidence=evidence,
            policy=policy,
            reason="Regime shift violates minimum positivity margin for transportability.",
        )
    raw_weights = transportability_weights(
        p_target,
        p_source,
        minimum_probability=policy.minimum_propensity,
    )
    weight_sum = jnp.sum(raw_weights)
    normalized = raw_weights / weight_sum
    ess = (weight_sum * weight_sum) / jnp.sum(raw_weights * raw_weights)
    ess_ratio = ess / jnp.asarray(float(n_source), dtype=dtype)
    max_weight = jnp.max(raw_weights)
    if float(np.asarray(max_weight)) > policy.maximum_inverse_weight:
        status_enum = OverlapStatus.MAXIMUM_WEIGHT
        reason = "Transportability weight exceeded maximum_inverse_weight limit."
    elif float(np.asarray(ess)) < policy.minimum_effective_sample_size:
        status_enum = OverlapStatus.MINIMUM_EFFECTIVE_SAMPLE
        reason = "Transportability effective sample size fell below threshold."
    else:
        status_enum = OverlapStatus.SUCCESS
        reason = "Regime transportability weights satisfied positivity and ESS checks."
    successful = jnp.asarray(status_enum is OverlapStatus.SUCCESS, dtype=jnp.bool_)
    payload = {
        "kind": "transportability-report",
        "overlap_status": int(status_enum),
        "successful": bool(status_enum is OverlapStatus.SUCCESS),
        "effective_sample_size": ess,
        "maximum_weight": max_weight,
        "minimum_probability": min_prob_val,
        "source_law_id": source_law.law_id,
        "target_law_id": target_law.law_id,
        "evidence_id": evidence.binding_id,
        "policy_id": policy.policy_id,
    }
    return TransportabilityReport(
        weights=raw_weights,
        normalized_weights=normalized,
        target_probability=p_target,
        source_probability=p_source,
        effective_sample_size=ess,
        effective_sample_ratio=ess_ratio,
        maximum_weight=max_weight,
        minimum_probability=min_prob_val,
        overlap_status=jnp.asarray(int(status_enum), dtype=jnp.int32),
        successful=successful,
        source_law=source_law,
        target_law=target_law,
        evidence=evidence,
        policy_id=policy.policy_id,
        reason=reason,
        result_id=canonical_fingerprint(payload),
    )


@checked
def evaluate_regime_transportability(
    source_covariates: ArrayLike,
    target_covariates: ArrayLike,
    source_law: PhysicalLaw,
    target_law: PhysicalLaw,
    evidence: FinanceEvidenceBinding,
    /,
    *,
    source_valid_mask: ArrayLike | None = None,
    target_valid_mask: ArrayLike | None = None,
    target_probability: ArrayLike | None = None,
    source_probability: ArrayLike | None = None,
    overlap_policy: OverlapPolicy | None = None,
    domain_recipe: AbstractRecipe | None = None,
    key: PRNGKey | None = None,
) -> TransportabilityReport:
    """Compute regime-shift importance weights with ESS and overlap diagnostics."""
    source_active, target_active, dtype = _prepare_transportability_covariates(
        source_covariates,
        target_covariates,
        source_law,
        target_law,
        source_valid_mask,
        target_valid_mask,
    )
    policy = (
        OverlapPolicy(
            minimum_propensity=0.01,
            maximum_inverse_weight=100.0,
            minimum_effective_sample_size=10.0,
        )
        if overlap_policy is None
        else overlap_policy
    )
    p_target, p_source, fit_ok = _resolve_transportability_probabilities(
        source_active,
        target_active,
        dtype,
        target_probability=target_probability,
        source_probability=source_probability,
        domain_recipe=domain_recipe,
        key=key,
    )
    return _build_transportability_report(
        p_target,
        p_source,
        fit_ok,
        dtype,
        source_law=source_law,
        target_law=target_law,
        evidence=evidence,
        policy=policy,
    )


@checked
def estimate_competing_risks_survival(
    event_times: ArrayLike,
    event_types: ArrayLike,
    cause_names: Sequence[str],
    law: PhysicalLaw,
    evidence: FinanceEvidenceBinding,
    /,
    *,
    valid_mask: ArrayLike | None = None,
) -> CompetingRisksSurvivalResult:
    """Estimate Aalen-Johansen survival and cause-specific cumulative incidence."""

    names = _validate_unique_names(cause_names, "cause_names")
    cause_count = len(names)
    times = jnp.asarray(event_times)
    types = jnp.asarray(event_types)
    if times.ndim != 1 or times.shape[0] < 1:
        raise ValueError("event_times must be a nonempty 1D array.")
    if jnp.issubdtype(times.dtype, jnp.complexfloating) or times.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError("event_times must be real-valued.")
    if (
        types.shape != times.shape
        or types.dtype == jnp.dtype(jnp.bool_)
        or not jnp.issubdtype(types.dtype, jnp.integer)
    ):
        raise TypeError("event_types must be an integer array aligned with event_times.")
    mask = _validate_bool_mask(valid_mask, times.shape[0], "valid_mask")
    active_host_mask = np.asarray(mask)
    active_times = np.asarray(times, dtype=np.float64)[active_host_mask]
    active_types = np.asarray(types, dtype=np.int64)[active_host_mask]
    if not np.all(np.isfinite(active_times)) or np.any(active_times < 0.0):
        raise ValueError("Active event_times must be finite and nonnegative.")
    if np.any(active_types < 0) or np.any(active_types > cause_count):
        raise ValueError(
            "Active event_types must be 0 (censored) or in 1..len(cause_names)."
        )
    aj = aalen_johansen(active_times, active_types, cause_count=cause_count)
    if aj.times.size == 0:
        cif = jnp.zeros((0, cause_count), dtype=jnp.float64)
        surv = jnp.zeros((0,), dtype=jnp.float64)
        total_inc = jnp.zeros((0,), dtype=jnp.float64)
        residual = jnp.asarray(0.0, dtype=jnp.float64)
    else:
        cif = aj.cumulative_incidence.astype(jnp.float64)
        surv = aj.survival.astype(jnp.float64)
        total_inc = jnp.sum(cif, axis=1)
        residual = jnp.max(jnp.abs(surv + total_inc - 1.0))
    event_counts = tuple(
        int(np.count_nonzero(active_types == cause))
        for cause in range(1, cause_count + 1)
    )
    censored_count = int(np.count_nonzero(active_types == 0))
    at_risk_count = active_times.size
    payload = {
        "kind": "competing-risks-survival-result",
        "cause_names": names,
        "at_risk_count": at_risk_count,
        "event_counts": event_counts,
        "censored_count": censored_count,
        "times": aj.times,
        "survival": surv,
        "cumulative_incidence": cif,
        "law_id": law.law_id,
        "evidence_id": evidence.binding_id,
    }
    return CompetingRisksSurvivalResult(
        times=aj.times.astype(jnp.float64),
        survival=surv,
        cumulative_incidence=cif,
        total_incidence=total_inc,
        conservation_residual=residual,
        at_risk_count=at_risk_count,
        event_counts=event_counts,
        censored_count=censored_count,
        cause_names=names,
        law=law,
        evidence=evidence,
        result_id=canonical_fingerprint(payload),
    )


__all__ = [
    "CITestKind",
    "CausalFactorFalsificationResult",
    "CausalStructurePlan",
    "CausalStructureResult",
    "CompetingRisksSurvivalResult",
    "DiscoveryAlgorithm",
    "TransportabilityReport",
    "discover_financial_causal_graph",
    "estimate_competing_risks_survival",
    "evaluate_regime_transportability",
    "falsify_causal_factor_graph",
]
