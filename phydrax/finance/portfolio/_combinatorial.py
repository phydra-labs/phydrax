#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Combinatorial portfolio selection, capacitated allocation, and differentiable discrete layers.

Composes :mod:`phydrax.combinatorial` directly for exact discrete optimization
and end-to-end differentiable discrete decisions:

- Exact top-k cardinality selection (:class:`StableCardinalityOracle`).
- Capacitated order/lot-to-bucket assignment (:class:`CapacitatedAuction`).
- Integral rebalancing, funding, and collateral flows
  (:class:`CycleCancelingMinCostFlow`).
- First-order discrete differentiation via :func:`blackbox_solution`
  (:class:`BlackboxInterpolation`) and :func:`perturbed_combinatorial_solution`
  (:class:`PerturbedCombinatorialPolicy`, Perturbed-Optimizer and I-MLE).
"""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..._validation import positive_integer
from ...combinatorial import (
    blackbox_solution,
    BlackboxInterpolation,
    CapacitatedAssignmentSpace,
    CapacitatedAuction,
    CapacitatedFlowSpace,
    CardinalitySpace,
    CombinatorialCertificate,
    CombinatorialCertification,
    CombinatorialResult,
    CycleCancelingMinCostFlow,
    EpsilonScale,
    LinearCombinatorialProblem,
    PerturbationNoiseKind,
    perturbed_combinatorial_solution,
    PerturbedCombinatorialPolicy,
    solve_combinatorial,
    StableCardinalityOracle,
)
from ...sparse import EdgeRelation, RowRelation
from ...typing import checked, parse, PRNGKey, PyTree


type CombinatorialDiffMode = Literal["blackbox", "perturbed", "imle"]
type PerturbedOnlyDiffMode = Literal["perturbed", "imle"]


def _as_real_floating(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if not (
        jnp.issubdtype(array.dtype, jnp.floating)
        or jnp.issubdtype(array.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    return array


def _single_array(value: PyTree[Array], name: str, /) -> Array:
    if not isinstance(value, Array):
        raise TypeError(f"{name} expected a single Array leaf.")
    return value


@final
class CardinalitySelectionSpec(StrictModule):
    """Exact fixed-cardinality security selection problem specification."""

    space: CardinalitySpace
    oracle: StableCardinalityOracle
    asset_count: int = eqx.field(static=True)
    selection_count: int = eqx.field(static=True)

    def __init__(
        self,
        asset_count: int,
        selection_count: int,
        *,
        valid: ArrayLike | None = None,
        maximum_items: int | None = None,
    ) -> None:
        size = positive_integer(asset_count, "asset_count")
        space = CardinalitySpace(size, selection_count, valid=valid)
        limit = (
            max(size, 65_536)
            if maximum_items is None
            else positive_integer(maximum_items, "maximum_items")
        )
        self.space = space
        self.oracle = StableCardinalityOracle(maximum_items=limit)
        self.asset_count = space.size
        self.selection_count = space.count


@final
class CapacitatedAllocationSpec(StrictModule):
    """Capacitated site-to-bucket assignment specification with count bounds."""

    space: CapacitatedAssignmentSpace
    method: CapacitatedAuction
    site_count: int = eqx.field(static=True)
    bucket_count: int = eqx.field(static=True)
    candidate_width: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        candidates: RowRelation,
        lower_counts: ArrayLike,
        upper_counts: ArrayLike,
        *,
        epsilon_schedule: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4),
        epsilon_scale: EpsilonScale = "value-range",
        maximum_rounds: int = 10_000,
        maximum_routes: int = 50_000_000,
    ) -> None:
        space = CapacitatedAssignmentSpace(candidates, lower_counts, upper_counts)
        method = CapacitatedAuction(
            epsilon_schedule=epsilon_schedule,
            epsilon_scale=epsilon_scale,
            maximum_rounds=maximum_rounds,
            maximum_routes=maximum_routes,
        )
        self.space = space
        self.method = method
        self.site_count = space.site_count
        self.bucket_count = space.label_count
        self.candidate_width = space.candidate_width


@final
class RebalanceFlowSpec(StrictModule):
    """Integral capacitated rebalancing / collateral flow network specification."""

    space: CapacitatedFlowSpace
    method: CycleCancelingMinCostFlow
    vertex_count: int = eqx.field(static=True)
    edge_count: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        relation: EdgeRelation,
        balances: ArrayLike,
        capacities: ArrayLike,
        *,
        maximum_iterations: int = 10_000,
        maximum_vertices: int | None = None,
        maximum_edges: int | None = None,
    ) -> None:
        space = CapacitatedFlowSpace(relation, balances, capacities)
        max_v = (
            max(space.vertex_count, 4_096)
            if maximum_vertices is None
            else positive_integer(maximum_vertices, "maximum_vertices")
        )
        max_e = (
            max(space.edge_count, 32_768)
            if maximum_edges is None
            else positive_integer(maximum_edges, "maximum_edges")
        )
        method = CycleCancelingMinCostFlow(
            maximum_iterations=maximum_iterations,
            maximum_vertices=max_v,
            maximum_edges=max_e,
        )
        self.space = space
        self.method = method
        self.vertex_count = space.vertex_count
        self.edge_count = space.edge_count


@final
class CombinatorialAllocationResult(StrictModule):
    """Certified combinatorial allocation with primal features and optimality witness."""

    features: Array
    objective: Array
    success: Array
    optimality_proven: Array
    certificate: CombinatorialCertificate
    result: CombinatorialResult


def _build_perturbed_policy(
    mode: PerturbedOnlyDiffMode,
    *,
    sigma: float,
    num_samples: int,
    imle_lambda: float,
    noise: PerturbationNoiseKind,
    certification: CombinatorialCertification | None,
) -> PerturbedCombinatorialPolicy:
    estimator: Literal["perturbed-optimizer", "i-mle"] = (
        "perturbed-optimizer" if mode == "perturbed" else "i-mle"
    )
    return PerturbedCombinatorialPolicy(
        sigma=sigma,
        num_samples=num_samples,
        noise=noise,
        estimator=estimator,
        imle_lambda=imle_lambda,
        certification=certification,
    )


def _wrap_result(
    result: CombinatorialResult,
    /,
    *,
    negate_objective: bool = False,
) -> CombinatorialAllocationResult:
    features = _single_array(result.features, "combinatorial features")
    raw_objective = jnp.asarray(result.objective_value)
    objective = -raw_objective if negate_objective else raw_objective
    return CombinatorialAllocationResult(
        features=features,
        objective=objective,
        success=jnp.asarray(result.success, dtype=jnp.bool_),
        optimality_proven=jnp.asarray(
            result.certificate.optimality_proven, dtype=jnp.bool_
        ),
        certificate=result.certificate,
        result=result,
    )


@checked
def solve_cardinality_selection(
    spec: CardinalitySelectionSpec,
    scores: ArrayLike,
    *,
    certification: CombinatorialCertification | None = None,
) -> CombinatorialAllocationResult:
    """Select exactly ``spec.selection_count`` eligible assets maximizing linear scores."""
    score_arr = _as_real_floating(scores, "scores")
    if score_arr.shape[-1:] != (spec.asset_count,):
        raise ValueError(
            f"scores must end with axis length {spec.asset_count}; got {score_arr.shape}."
        )
    problem = LinearCombinatorialProblem(
        spec.space,
        -score_arr,
        problem_id="finance-cardinality-selection",
    )
    solved = solve_combinatorial(problem, spec.oracle, certification=certification)
    return _wrap_result(solved, negate_objective=True)


@checked
def solve_capacitated_allocation(
    spec: CapacitatedAllocationSpec,
    utilities: ArrayLike,
    *,
    certification: CombinatorialCertification | None = None,
) -> CombinatorialAllocationResult:
    """Assign sites to capacitated buckets maximizing linear utilities under count bounds."""
    util_arr = _as_real_floating(utilities, "utilities")
    expected_tail = (spec.site_count, spec.candidate_width)
    if util_arr.shape[-2:] != expected_tail:
        raise ValueError(
            f"utilities must end with shape {expected_tail}; got {util_arr.shape}."
        )
    problem = LinearCombinatorialProblem(
        spec.space,
        -util_arr,
        problem_id="finance-capacitated-allocation",
    )
    solved = solve_combinatorial(problem, spec.method, certification=certification)
    return _wrap_result(solved, negate_objective=True)


@checked
def solve_rebalance_flow(
    spec: RebalanceFlowSpec,
    edge_costs: ArrayLike,
    *,
    certification: CombinatorialCertification | None = None,
) -> CombinatorialAllocationResult:
    """Compute an exact minimum-cost integral flow satisfying vertex balances and capacities."""
    cost_arr = _as_real_floating(edge_costs, "edge_costs")
    if cost_arr.shape[-1:] != (spec.edge_count,):
        raise ValueError(
            f"edge_costs must end with axis length {spec.edge_count}; got {cost_arr.shape}."
        )
    problem = LinearCombinatorialProblem(
        spec.space,
        cost_arr,
        problem_id="finance-rebalance-flow",
    )
    solved = solve_combinatorial(problem, spec.method, certification=certification)
    return _wrap_result(solved, negate_objective=False)


@checked
def differentiable_cardinality_selection(
    spec: CardinalitySelectionSpec,
    scores: ArrayLike,
    *,
    diff_mode: CombinatorialDiffMode = "blackbox",
    lambda_: float = 0.5,
    sigma: float = 0.25,
    num_samples: int = 32,
    imle_lambda: float = 0.5,
    noise: PerturbationNoiseKind = "gaussian",
    key: PRNGKey | None = None,
    certification: CombinatorialCertification | None = None,
) -> Array:
    """Differentiable top-k selection mapping linear scores to indicator features."""
    mode = parse(diff_mode, CombinatorialDiffMode, "diff_mode")
    score_arr = _as_real_floating(scores, "scores")
    if score_arr.shape[-1:] != (spec.asset_count,):
        raise ValueError(
            f"scores must end with axis length {spec.asset_count}; got {score_arr.shape}."
        )
    # Ineligible assets are excluded from every feasible cardinality selection; stopping
    # gradients on invalid coordinates removes finite-sample MC variance on provably-zero derivatives.
    masked_scores = jnp.where(
        spec.space.valid, score_arr, jax.lax.stop_gradient(score_arr)
    )
    problem = LinearCombinatorialProblem(
        spec.space,
        -masked_scores,
        problem_id="finance-diff-cardinality-selection",
    )
    match mode:
        case "blackbox":
            policy = BlackboxInterpolation(lambda_, certification=certification)
            return _single_array(
                blackbox_solution(problem, spec.oracle, policy=policy),
                "differentiable_cardinality_selection",
            )
        case "perturbed" | "imle":
            if key is None:
                raise ValueError(f"diff_mode={mode!r} requires an explicit PRNGKey.")
            p_policy = _build_perturbed_policy(
                mode,
                sigma=sigma,
                num_samples=num_samples,
                imle_lambda=imle_lambda,
                noise=noise,
                certification=certification,
            )
            return _single_array(
                perturbed_combinatorial_solution(
                    problem, spec.oracle, key, policy=p_policy
                ),
                "differentiable_cardinality_selection",
            )
        case unreachable:
            assert_never(unreachable)


@checked
def differentiable_capacitated_allocation(
    spec: CapacitatedAllocationSpec,
    utilities: ArrayLike,
    *,
    key: PRNGKey,
    diff_mode: PerturbedOnlyDiffMode = "perturbed",
    sigma: float = 0.25,
    num_samples: int = 32,
    imle_lambda: float = 0.5,
    noise: PerturbationNoiseKind = "gaussian",
    certification: CombinatorialCertification | None = None,
) -> Array:
    """Differentiable capacitated lot-to-bucket allocation via perturbed/I-MLE gradients."""
    mode = parse(diff_mode, PerturbedOnlyDiffMode, "diff_mode")
    util_arr = _as_real_floating(utilities, "utilities")
    expected_tail = (spec.site_count, spec.candidate_width)
    if util_arr.shape[-2:] != expected_tail:
        raise ValueError(
            f"utilities must end with shape {expected_tail}; got {util_arr.shape}."
        )
    problem = LinearCombinatorialProblem(
        spec.space,
        -util_arr,
        problem_id="finance-diff-capacitated-allocation",
    )
    p_policy = _build_perturbed_policy(
        mode,
        sigma=sigma,
        num_samples=num_samples,
        imle_lambda=imle_lambda,
        noise=noise,
        certification=certification,
    )
    return _single_array(
        perturbed_combinatorial_solution(problem, spec.method, key, policy=p_policy),
        "differentiable_capacitated_allocation",
    )


@checked
def differentiable_rebalance_flow(
    spec: RebalanceFlowSpec,
    edge_costs: ArrayLike,
    *,
    diff_mode: CombinatorialDiffMode = "blackbox",
    lambda_: float = 0.5,
    sigma: float = 0.25,
    num_samples: int = 32,
    imle_lambda: float = 0.5,
    noise: PerturbationNoiseKind = "gaussian",
    key: PRNGKey | None = None,
    certification: CombinatorialCertification | None = None,
) -> Array:
    """Differentiable integral minimum-cost rebalancing/funding flow layer."""
    mode = parse(diff_mode, CombinatorialDiffMode, "diff_mode")
    cost_arr = _as_real_floating(edge_costs, "edge_costs")
    if cost_arr.shape[-1:] != (spec.edge_count,):
        raise ValueError(
            f"edge_costs must end with axis length {spec.edge_count}; got {cost_arr.shape}."
        )
    problem = LinearCombinatorialProblem(
        spec.space,
        cost_arr,
        problem_id="finance-diff-rebalance-flow",
    )
    match mode:
        case "blackbox":
            policy = BlackboxInterpolation(lambda_, certification=certification)
            return _single_array(
                blackbox_solution(problem, spec.method, policy=policy),
                "differentiable_rebalance_flow",
            )
        case "perturbed" | "imle":
            if key is None:
                raise ValueError(f"diff_mode={mode!r} requires an explicit PRNGKey.")
            p_policy = _build_perturbed_policy(
                mode,
                sigma=sigma,
                num_samples=num_samples,
                imle_lambda=imle_lambda,
                noise=noise,
                certification=certification,
            )
            return _single_array(
                perturbed_combinatorial_solution(
                    problem, spec.method, key, policy=p_policy
                ),
                "differentiable_rebalance_flow",
            )
        case unreachable:
            assert_never(unreachable)


__all__ = [
    "CapacitatedAllocationSpec",
    "CardinalitySelectionSpec",
    "CombinatorialAllocationResult",
    "CombinatorialDiffMode",
    "PerturbedOnlyDiffMode",
    "RebalanceFlowSpec",
    "differentiable_capacitated_allocation",
    "differentiable_cardinality_selection",
    "differentiable_rebalance_flow",
    "solve_capacitated_allocation",
    "solve_cardinality_selection",
    "solve_rebalance_flow",
]
