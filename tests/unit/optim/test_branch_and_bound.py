# Copyright © 2026 PHYDRA, Inc. All rights reserved.

from typing import Any

import phydrax as phx


class _BoundedLeaves(phx.optim.AbstractBranchAndBoundProblem):
    sibling_bound: float

    def __init__(self, sibling_bound: Any) -> None:
        self.sibling_bound = sibling_bound
        self.problem_id = "frontier-certification"

    def root(self) -> str:
        return "root"

    def node_id(self, node: Any) -> Any:
        return node

    def evaluate(self, node: Any) -> Any:
        bound = {
            "root": self.sibling_bound,
            "candidate": 1.0,
            "sibling": self.sibling_bound,
        }[node]
        lower = phx.optim.BranchBoundEvidence(
            bound,
            certified=True,
            certificate_id=f"{node}:bound",
        )
        if node == "root":
            return phx.optim.BranchNodeEvaluation(lower_bound=lower)
        objective = 2.0 if node == "candidate" else self.sibling_bound
        return phx.optim.BranchNodeEvaluation(
            lower_bound=lower,
            candidate=phx.optim.BranchCandidate(
                node,
                objective,
                certificate_id=f"{node}:candidate",
            ),
            terminal=True,
        )

    def branch(self, node: Any, evaluation: Any) -> Any:
        del node, evaluation
        return ("candidate", "sibling")


def test_dominated_frontier_proves_optimality_without_positive_gap_claim() -> None:
    result = phx.optim.branch_and_bound(_BoundedLeaves(2.0))
    assert result.successful
    assert result.objective == 2.0
    assert result.global_lower_bound == 2.0
    assert result.absolute_gap == 0.0


def test_positive_gap_retains_unresolved_competitor_and_is_not_exact() -> None:
    result = phx.optim.branch_and_bound(
        _BoundedLeaves(1.5),
        policy=phx.optim.BranchAndBoundPolicy(absolute_gap=0.5),
    )
    assert not result.successful
    assert result.status == phx.optim.BranchAndBoundStatus.GAP_REACHED
    assert result.objective == 2.0
    assert result.global_lower_bound == 1.5
    assert result.absolute_gap == 0.5
    assert int(result.frontier_size) == 1


def test_failed_node_prevents_global_success_without_discarding_incumbent() -> None:
    result = phx.optim.branch_and_bound(_FailedSibling())

    assert result.status == phx.optim.BranchAndBoundStatus.EVALUATION_FAILURE
    assert result.incumbent == "candidate"
    assert result.objective == 2.0
    assert not result.search_complete
    assert not result.successful


class _FailedSibling(phx.optim.AbstractBranchAndBoundProblem):
    problem_id = "failed-sibling"

    def __init__(self) -> None:
        self.problem_id = "failed-sibling"

    def root(self) -> str:
        return "root"

    def node_id(self, node: Any) -> Any:
        return node

    def evaluate(self, node: Any) -> Any:
        if node == "root":
            return phx.optim.BranchNodeEvaluation(
                lower_bound=phx.optim.BranchBoundEvidence(
                    0.0,
                    certified=True,
                    certificate_id="root-bound",
                )
            )
        if node == "candidate":
            return phx.optim.BranchNodeEvaluation(
                lower_bound=phx.optim.BranchBoundEvidence(
                    1.0,
                    certified=True,
                    certificate_id="candidate-bound",
                ),
                candidate=phx.optim.BranchCandidate(
                    node,
                    2.0,
                    certificate_id="candidate-audit",
                ),
                terminal=True,
            )
        return phx.optim.BranchNodeEvaluation(
            lower_bound=phx.optim.BranchBoundEvidence(
                1.5,
                certified=True,
                certificate_id="failed-bound",
            ),
            failure=phx.optim.BranchNodeFailure(
                "deliberate-failure",
                "The sibling could not be evaluated.",
            ),
        )

    def branch(self, node: Any, evaluation: Any) -> Any:
        del node, evaluation
        return ("candidate", "failed")


class _NegativeInfiniteRoot(phx.optim.AbstractBranchAndBoundProblem):
    problem_id = "negative-infinite-root"

    def __init__(self) -> None:
        self.problem_id = "negative-infinite-root"

    def root(self) -> str:
        return "root"

    def node_id(self, node: Any) -> Any:
        return node

    def evaluate(self, node: Any) -> Any:
        return phx.optim.BranchNodeEvaluation(
            lower_bound=phx.optim.BranchBoundEvidence(
                float("-inf"),
                certified=True,
                certificate_id="universal-bound",
            ),
            candidate=phx.optim.BranchCandidate(
                node,
                1.0,
                certificate_id="finite-candidate",
            ),
            terminal=True,
        )

    # ty: ignore[incompatible-method-override]
    def branch(self, node: Any, evaluation: Any) -> None:
        raise AssertionError((node, evaluation))


class _InfeasibleRoot(phx.optim.AbstractBranchAndBoundProblem):
    problem_id = "infeasible-root"

    def __init__(self) -> None:
        self.problem_id = "infeasible-root"

    def root(self) -> str:
        return "root"

    def node_id(self, node: Any) -> Any:
        return node

    def evaluate(self, node: Any) -> Any:
        del node
        return phx.optim.BranchNodeEvaluation.proven_infeasible("root-infeasibility")

    # ty: ignore[incompatible-method-override]
    def branch(self, node: Any, evaluation: Any) -> None:
        raise AssertionError((node, evaluation))


def test_negative_infinite_bound_is_not_infeasibility() -> None:
    result = phx.optim.branch_and_bound(_NegativeInfiniteRoot())

    assert result.status == phx.optim.BranchAndBoundStatus.OPTIMAL
    assert result.objective == 1.0
    assert result.successful


def test_only_certified_infeasible_root_reports_infeasible() -> None:
    result = phx.optim.branch_and_bound(_InfeasibleRoot())

    assert result.status == phx.optim.BranchAndBoundStatus.INFEASIBLE
    assert result.incumbent is None
    assert result.search_complete
    assert not result.successful


def test_node_budget_prevents_eager_child_evaluations() -> None:
    problem = _CountedBinaryTree()
    result = phx.optim.branch_and_bound(
        problem,
        policy=phx.optim.BranchAndBoundPolicy(maximum_nodes=1),
    )

    assert problem.evaluated == ["root"]
    assert int(result.explored_nodes) == 1
    assert result.status == phx.optim.BranchAndBoundStatus.WORK_LIMIT


class _CountedBinaryTree(phx.optim.AbstractBranchAndBoundProblem):
    problem_id = "counted-binary-tree"
    evaluated: list[str]

    def __init__(self) -> None:
        self.evaluated = []

    def root(self) -> str:
        return "root"

    def node_id(self, node: Any) -> Any:
        return node

    def evaluate(self, node: Any) -> Any:
        self.evaluated.append(node)
        return phx.optim.BranchNodeEvaluation(
            lower_bound=phx.optim.BranchBoundEvidence(
                0.0,
                certified=True,
                certificate_id=f"{node}:bound",
            ),
            terminal=node != "root",
        )

    def branch(self, node: Any, evaluation: Any) -> Any:
        del node, evaluation
        return ("left", "right")
