#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax.numpy as jnp
import pytest

import phydrax as phx


def test_causal_interventions_use_native_uq_batch_selection() -> None:
    schema = phx.causal.CausalSchema(
        (phx.causal.CausalVariable(name="action", scale=phx.causal.VariableScale.BINARY),)
    )
    scm = phx.causal.SCMPlan(
        graph=phx.causal.CausalDAG(schema=schema, directed_edges=()),
        exogenous_independence=True,
        mechanisms=(
            phx.causal.FiniteConditionalMechanism(
                output="action",
                parents=(),
                probabilities=jnp.asarray([0.5, 0.5]),
            ),
        ),
    )
    candidates = tuple(
        phx.causal.CausalInterventionCandidate(
            regime=phx.causal.build_intervention_regime(
                scm,
                (phx.causal.PerfectIntervention(variable="action", value=value),),
            ),
            observation_plan_id="observe-action",
            cost=1.0,
            feasibility_group="binary-action",
            prediction_source_id="finite-scm",
        )
        for value in (0, 1)
    )
    utility = phx.uq.ExpectedUtilityResult(
        expected_utility=jnp.asarray([0.1, 0.8]),
        estimator_standard_error=jnp.zeros((2,)),
        estimator_bias_bound=jnp.zeros((2,)),
        valid=jnp.ones((2,), dtype="bool"),
        candidates=tuple(candidate.candidate for candidate in candidates),
        model_ids=("finite-scm",),
        utility_target="parameter",
        method_id="exact-fixture",
        approximation="exact",
        error_basis="none",
    )
    constraints = phx.uq.ExperimentalBatchConstraints(1.0, 1)

    plan = phx.causal.select_causal_intervention_batch(
        candidates,
        utility,
        constraints,
        objective_id="action-information",
        model_ids=("finite-scm",),
        analysis_id="causal-design-fixture",
    )

    assert plan.selected_candidate_ids == (candidates[1].candidate_id,)
    assert plan.candidate_content_ids == tuple(
        candidate.candidate.candidate_content_id for candidate in candidates
    )


@pytest.mark.parametrize("maximum_ci_tests", (1, 2), ids=("budget", "ci_failure"))
def test_discovery_preserves_successful_partial_evidence(maximum_ci_tests: int) -> None:
    causal = phx.causal
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("x", "y", "z", "w"))
    )
    x = jnp.tile(jnp.asarray([-1, -1, 1, 1], dtype=jnp.float32), 32)
    z = jnp.tile(jnp.asarray([-1, 1, -1, 1], dtype=jnp.float32), 32)
    dataset = causal.CausalDataset(schema=schema, values=(x, x + z, z, jnp.zeros_like(x)))
    knowledge = causal.DiscoveryBackgroundKnowledge(
        schema=schema,
        required_adjacencies=(("x", "y"), ("y", "z")),
        forbidden_adjacencies=(("y", "w"), ("z", "w")),
    )
    resources = causal.DiscoveryResourcePolicy(
        maximum_conditioning_depth=0, maximum_ci_tests=maximum_ci_tests
    )
    test = causal.FisherZTest()
    pc = causal.discover_pc_stable(
        dataset,
        causal.PCStablePlan(ci_test=test, knowledge=knowledge, resources=resources),
    )
    fci = causal.discover_conservative_fci(
        dataset,
        causal.ConservativeFCIPlan(
            ci_test=test, knowledge=knowledge, resources=resources
        ),
    )

    # X-Z independently separates before the X-W query fails or cannot run.
    assert pc.ci_tests == fci.ci_tests == maximum_ci_tests
    status = (
        causal.DiscoveryStatus.RESOURCE_EXHAUSTED
        if maximum_ci_tests == 1
        else causal.DiscoveryStatus.CI_FAILED
    )
    assert pc.status is fci.status is status
    reason = "maximum_ci_tests" if maximum_ci_tests == 1 else "DEGENERATE"
    assert reason in pc.reason and reason in fci.reason
    assert pc.separation_evidence == fci.separation_evidence
    (separation,) = pc.separation_evidence
    assert (separation.left, separation.right, separation.conditioned) == ("x", "z", ())
    assert isinstance(pc.graph, causal.CausalPDAG)
    assert pc.graph.directed_edges == (("x", "y"), ("z", "y"))
    assert pc.graph.undirected_edges == (("x", "w"),)
    assert pc.orientation_evidence == (
        causal.OrientationEvidence("x", "y", "unshielded_collider", ("x", "y", "z")),
        causal.OrientationEvidence("z", "y", "unshielded_collider", ("x", "y", "z")),
    )
    assert isinstance(fci.graph, causal.CausalPAG)
    circle, arrow = causal.EndpointMark.CIRCLE, causal.EndpointMark.ARROW
    assert fci.graph.endpoint_edges == (
        ("x", circle, "y", arrow),
        ("x", circle, "w", circle),
        ("y", arrow, "z", circle),
    )
    assert fci.orientation_evidence == (
        causal.OrientationEvidence("x", "y", "unshielded_collider", ("z",)),
        causal.OrientationEvidence("z", "y", "unshielded_collider", ("x",)),
    )
