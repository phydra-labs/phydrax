#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax import causal
from phydrax.ml.linear import OLSRecipe
from phydrax.ml.model_selection import KFoldPlan


def _assumptions() -> causal.AssumptionLedger:
    return causal.AssumptionLedger(
        causal.CausalAssumption(
            kind=kind,
            disposition=causal.AssumptionDisposition.DECLARED,
            statement=f"Declared {kind.value} for the synthetic study.",
        )
        for kind in (
            causal.AssumptionKind.CONSISTENCY,
            causal.AssumptionKind.POSITIVITY,
            causal.AssumptionKind.NO_INTERFERENCE,
            causal.AssumptionKind.CAUSAL_MARKOV,
        )
    )


def _finite_problem() -> Any:
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="z", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="t", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="y", scale=causal.VariableScale.BINARY),
        )
    )
    graph = causal.CausalDAG(
        schema=schema,
        directed_edges=(("z", "t"), ("z", "y"), ("t", "y")),
    )
    mechanisms = (
        causal.FiniteConditionalMechanism(
            output="z", parents=(), probabilities=jnp.asarray([0.5, 0.5])
        ),
        causal.FiniteConditionalMechanism(
            output="t",
            parents=("z",),
            probabilities=jnp.asarray([[0.8, 0.2], [0.2, 0.8]]),
        ),
        causal.FiniteConditionalMechanism(
            output="y",
            parents=("z", "t"),
            probabilities=jnp.asarray(
                [
                    [[0.9, 0.1], [0.5, 0.5]],
                    [[0.7, 0.3], [0.1, 0.9]],
                ]
            ),
        ),
    )
    scm = causal.SCMPlan(graph=graph, mechanisms=mechanisms, exogenous_independence=True)
    compiled = causal.compile_finite_scm(causal.baseline_regime(scm))
    law = causal.finite_observed_law_from_scm(compiled)
    assignments = np.indices((2, 2, 2)).reshape(3, -1).T
    repeats = np.maximum(
        np.rint(np.asarray(law.probabilities).reshape(-1) * 1000), 1
    ).astype("int64")
    rows = np.repeat(assignments, repeats, axis=0)
    dataset = causal.CausalDataset(
        schema=schema,
        values=tuple(jnp.asarray(rows[:, index], dtype=jnp.int32) for index in range(3)),
    )
    design = causal.CausalStudyDesign(
        schema=schema,
        assignment_kind=causal.AssignmentKind.OBSERVATIONAL,
        assignment_variable="t",
        exposure_variable="t",
        source_population_id="finite-population",
        assumptions=_assumptions(),
        no_interference=True,
    )
    query = causal.CausalQuery(
        schema=schema,
        outcome_variable="y",
        contrast=causal.TreatmentContrast(
            active=causal.TreatmentRegime(exposure_variable="t", value=1),
            reference=causal.TreatmentRegime(exposure_variable="t", value=0),
        ),
        population=causal.TargetPopulation(source_population_id="finite-population"),
    )
    return (
        causal.CausalProblem(dataset=dataset, design=design, query=query),
        graph,
        scm,
        law,
    )


def test_graph_separation_adjustment_and_finite_identification() -> None:
    problem, graph, _, law = _finite_problem()

    backdoor = causal.enumerate_adjustment_sets(graph, treatment="t", outcome="y")
    assert backdoor == (("z",),)
    assert causal.d_separated(
        causal.CausalDAG(
            schema=graph.schema,
            directed_edges=(("z", "t"), ("z", "y")),
        ),
        ("t",),
        ("y",),
        ("z",),
    ).separated

    identified = causal.identify_causal_effect(problem, graph, adjustment_set=("z",))
    certificate = causal.issue_identification_certificate(identified, problem)
    result = causal.evaluate_finite_effect(certificate, problem, law)

    assert result.successful
    assert float(result.active_mean) == pytest.approx(0.7)
    assert float(result.reference_mean) == pytest.approx(0.2)
    assert float(result.effect) == pytest.approx(0.5)


def test_latent_projection_and_perfect_intervention_cut_confounding() -> None:
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(
                name="u",
                observability=causal.VariableObservability.LATENT,
                scale=causal.VariableScale.BINARY,
            ),
            causal.CausalVariable(name="x", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="y", scale=causal.VariableScale.BINARY),
        )
    )
    dag = causal.CausalDAG(
        schema=schema,
        directed_edges=(("u", "x"), ("u", "y"), ("x", "y")),
    )
    projection = causal.latent_project(dag)
    assert projection.directed_edges == (("x", "y"),)
    assert projection.bidirected_edges == (("x", "y"),)

    intervened = causal.intervene_graph(projection, ("x",))
    assert isinstance(intervened, causal.CausalADMG)
    assert intervened.directed_edges == (("x", "y"),)
    assert intervened.bidirected_edges == ()


def test_counterfactual_reuses_abducted_exogenous_state() -> None:
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="x"),
            causal.CausalVariable(name="y"),
        )
    )
    graph = causal.CausalDAG(schema=schema, directed_edges=(("x", "y"),))
    root = causal.InvertibleNoiseMechanism(
        output="x",
        parents=(),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: noise,
        inverse=lambda parents, value: value,
        semantic_ids=("root-noise", "root-forward", "root-inverse"),
        numeric_ids=("root-noise-r0", "root-forward-r0", "root-inverse-r0"),
    )
    child = causal.InvertibleNoiseMechanism(
        output="y",
        parents=("x",),
        noise_sampler=lambda key, n: jax.random.normal(key, (n,)),
        forward=lambda parents, noise: parents[0] + noise,
        inverse=lambda parents, value: value - parents[0],
        semantic_ids=("child-noise", "child-forward", "child-inverse"),
        numeric_ids=("child-noise-r0", "child-forward-r0", "child-inverse-r0"),
    )
    with pytest.raises(ValueError, match="Correlated exogenous"):
        causal.SCMPlan(
            graph=graph,
            mechanisms=(root, child),
            exogenous_independence=False,
        )
    scm = causal.SCMPlan(
        graph=graph, mechanisms=(root, child), exogenous_independence=True
    )
    factual = causal.FactualObservation(
        schema=schema,
        values=(jnp.asarray([1.0]), jnp.asarray([3.0])),
    )
    abduction = causal.abduct_factual(scm, factual)
    regime = causal.build_intervention_regime(
        scm,
        (causal.PerfectIntervention(variable="x", value=2.0),),
    )
    counterfactual = causal.evaluate_counterfactual(regime, factual, abduction)

    assert counterfactual.successful
    assert np.asarray(counterfactual.value("x")) == pytest.approx([2.0])
    assert np.asarray(counterfactual.value("y")) == pytest.approx([4.0])


def test_cross_fitted_aipw_and_archive_round_trip(tmp_path: Any) -> None:
    n = 120
    z = np.tile(np.asarray([-1.0, -1.0, 1.0, 1.0]), n // 4)
    treatment = np.arange(n) % 2
    outcome = 2.0 * treatment + z
    schema = causal.CausalSchema(
        (
            causal.CausalVariable(name="z"),
            causal.CausalVariable(name="t", scale=causal.VariableScale.BINARY),
            causal.CausalVariable(name="y"),
        )
    )
    dataset = causal.CausalDataset(
        schema=schema,
        values=(jnp.asarray(z), jnp.asarray(treatment), jnp.asarray(outcome)),
    )
    design = causal.CausalStudyDesign(
        schema=schema,
        assignment_kind=causal.AssignmentKind.RANDOMIZED,
        assignment_variable="t",
        exposure_variable="t",
        source_population_id="trial",
        assumptions=_assumptions(),
        no_interference=True,
        known_assignment_probability=jnp.full((n,), 0.5),
    )
    query = causal.CausalQuery(
        schema=schema,
        outcome_variable="y",
        contrast=causal.TreatmentContrast(
            active=causal.TreatmentRegime(exposure_variable="t", value=1),
            reference=causal.TreatmentRegime(exposure_variable="t", value=0),
        ),
        population=causal.TargetPopulation(source_population_id="trial"),
    )
    problem = causal.CausalProblem(dataset=dataset, design=design, query=query)
    identification = causal.identify_causal_effect(problem, None)
    certificate = causal.issue_identification_certificate(identification, problem)
    nuisance = causal.fit_cross_fitted_nuisance(
        problem,
        certificate,
        causal.NuisancePlan(
            outcome_recipe=OLSRecipe(fit_intercept=False),
            split_plan=KFoldPlan(3, shuffle=False),
        ),
        key=jax.random.key(7),
    )
    overlap = causal.evaluate_overlap(
        problem,
        nuisance,
        causal.OverlapPolicy(minimum_effective_sample_size=20),
    )
    estimate = causal.estimate_aipw(problem, certificate, nuisance, overlap)

    assert bool(estimate.successful)
    assert float(estimate.effect) == pytest.approx(2.0, abs=1e-8)
    assert np.all(np.asarray(nuisance.fold_assignment) >= 0)

    failed_overlap = causal.evaluate_overlap(
        problem,
        nuisance,
        causal.OverlapPolicy(
            minimum_propensity=0.6,
            minimum_effective_sample_size=20,
        ),
    )
    assert failed_overlap.status == int(causal.OverlapStatus.MINIMUM_PROPENSITY)
    failed_estimate = causal.estimate_aipw(
        problem,
        certificate,
        nuisance,
        failed_overlap,
    )
    assert not bool(failed_estimate.successful)

    g_computation = causal.estimate_g_computation(
        problem,
        certificate,
        nuisance,
        overlap,
    )
    assessment = causal.assess_causal_estimate(
        g_computation,
        certificate,
        (causal.overlap_diagnostic(overlap),),
    )
    assert assessment.status is causal.CausalQualificationStatus.INCONCLUSIVE

    destination = tmp_path / "effect.phydrax"
    causal.export_causal_estimate(destination, estimate)
    restored = causal.read_causal_estimate(destination)
    assert restored.result_id == estimate.result_id
    assert float(restored.effect) == pytest.approx(float(estimate.effect))

    failed_destination = tmp_path / "failed-effect.phydrax"
    causal.export_causal_estimate(failed_destination, failed_estimate)
    restored_failure = causal.read_causal_estimate(failed_destination)
    assert restored_failure.result_id == failed_estimate.result_id
    assert not bool(restored_failure.successful)


def test_pc_stable_returns_equivalence_class() -> None:
    rng = np.random.default_rng(9)
    n = 1200
    x = rng.normal(size=n)
    y = 0.9 * x + rng.normal(scale=0.7, size=n)
    z = 0.9 * y + rng.normal(scale=0.7, size=n)
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("x", "y", "z"))
    )
    dataset = causal.CausalDataset(
        schema=schema,
        values=(jnp.asarray(x), jnp.asarray(y), jnp.asarray(z)),
    )
    knowledge = causal.DiscoveryBackgroundKnowledge(schema=schema)
    result = causal.discover_pc_stable(
        dataset,
        causal.PCStablePlan(
            ci_test=causal.FisherZTest(alpha=0.001),
            knowledge=knowledge,
            resources=causal.DiscoveryResourcePolicy(
                maximum_conditioning_depth=1,
                maximum_ci_tests=100,
            ),
        ),
    )

    assert result.successful
    assert isinstance(result.graph, causal.CausalCPDAG)
    assert result.graph.undirected_edges == (("x", "y"), ("y", "z"))
    assert result.graph.directed_edges == ()

    true_graph = causal.CausalDAG(
        schema=schema,
        directed_edges=(("x", "y"), ("y", "z")),
    )
    wrong_graph = causal.CausalDAG(
        schema=schema,
        directed_edges=(("x", "y"), ("x", "z")),
    )
    assert (
        causal.falsify_dag_local_markov(
            dataset,
            true_graph,
            causal.FisherZTest(alpha=0.001),
        ).status
        is causal.GraphFalsificationStatus.NOT_REJECTED
    )
    assert (
        causal.falsify_dag_local_markov(
            dataset,
            wrong_graph,
            causal.FisherZTest(alpha=0.001),
        ).status
        is causal.GraphFalsificationStatus.REJECTED
    )


def _discovery_noise(dimensions: int) -> tuple[jax.Array, ...]:
    # Balanced sign columns have zero cross-covariance without sampling noise.
    signs = np.asarray(
        tuple(itertools.product((-1.0, 1.0), repeat=dimensions)), dtype=np.float32
    )
    return tuple(jnp.asarray(row) for row in np.tile(signs.T, (1, 16)))


def _discover_fixture(
    dataset: causal.CausalDataset,
    knowledge: causal.DiscoveryBackgroundKnowledge,
    *,
    depth: int = 1,
) -> causal.DiscoveryResult:
    return causal.discover_pc_stable(
        dataset,
        causal.PCStablePlan(
            ci_test=causal.FisherZTest(alpha=0.001),
            knowledge=knowledge,
            resources=causal.DiscoveryResourcePolicy(maximum_conditioning_depth=depth),
        ),
    )


@pytest.mark.parametrize(
    ("premise", "forbid_gap"),
    (("required", True), ("tier", True), ("required", False)),
)
def test_pc_meek_r1_requires_observed_noncollider(premise: str, forbid_gap: bool) -> None:
    schema = causal.CausalSchema(
        tuple(
            causal.CausalVariable(
                name=name, temporal_tier=tier if premise == "tier" else None
            )
            for name, tier in (("x", 0), ("y", 1), ("z", 1))
        )
    )
    x, noise_y, noise_z = _discovery_noise(3)
    y = x + noise_y
    dataset = causal.CausalDataset(schema=schema, values=(x, y, y + noise_z))
    result = _discover_fixture(
        dataset,
        causal.DiscoveryBackgroundKnowledge(
            schema=schema,
            required_orientations=(("x", "y"),) if premise == "required" else (),
            forbidden_adjacencies=(("x", "z"),) if forbid_gap else (),
        ),
    )
    rule = "background_knowledge" if premise == "required" else "temporal_tier"
    knowledge_orientation = causal.OrientationEvidence("x", "y", rule, ())
    if forbid_gap:
        assert result.status is causal.DiscoveryStatus.AMBIGUOUS
        assert "lacks separation evidence" in result.reason
        assert isinstance(result.graph, causal.CausalPDAG)
        assert result.graph.directed_edges == (("x", "y"),)
        assert result.graph.undirected_edges == (("y", "z"),)
        assert result.separation_evidence == ()
        assert result.orientation_evidence == (knowledge_orientation,)
        assert result.ci_tests == (2 if premise == "required" else 4)
    else:
        assert result.status is causal.DiscoveryStatus.SUCCESS
        assert isinstance(result.graph, causal.CausalCPDAG)
        assert result.graph.directed_edges == (("x", "y"), ("y", "z"))
        assert result.graph.undirected_edges == ()
        (separation,) = result.separation_evidence
        assert (separation.left, separation.right, separation.conditioned) == (
            "x",
            "z",
            ("y",),
        )
        assert result.orientation_evidence == (
            knowledge_orientation,
            causal.OrientationEvidence("y", "z", "meek_r1", ("x",)),
        )
        assert result.ci_tests == 4


@pytest.mark.parametrize("constraint", ("reverse_required", "forbidden", "opposing_tier"))
def test_pc_refuses_entire_conflicting_collider_proposal(constraint: str) -> None:
    temporal = constraint == "opposing_tier"
    schema = causal.CausalSchema(
        tuple(
            causal.CausalVariable(name=name, temporal_tier=tier if temporal else None)
            for name, tier in (("x", 1), ("y", 0), ("z", 0))
        )
    )
    x, noise, z = _discovery_noise(3)
    dataset = causal.CausalDataset(schema=schema, values=(x, x + z + noise, z))
    result = _discover_fixture(
        dataset,
        causal.DiscoveryBackgroundKnowledge(
            schema=schema,
            required_orientations=(("y", "x"),)
            if constraint == "reverse_required"
            else (),
            forbidden_orientations=(("x", "y"),) if constraint == "forbidden" else (),
        ),
        depth=0,
    )
    assert result.status is causal.DiscoveryStatus.AMBIGUOUS
    assert "inconsistent" in result.reason
    assert isinstance(result.graph, causal.CausalPDAG)
    (separation,) = result.separation_evidence
    assert (separation.left, separation.right, separation.conditioned) == ("x", "z", ())
    assert result.ci_tests == (2 if constraint == "reverse_required" else 3)
    if constraint == "forbidden":
        assert result.graph.directed_edges == ()
        assert result.graph.undirected_edges == (("x", "y"), ("y", "z"))
        assert result.orientation_evidence == ()
    else:
        assert result.graph.directed_edges == (("y", "x"),)
        assert result.graph.undirected_edges == (("y", "z"),)
        rule = "temporal_tier" if temporal else "background_knowledge"
        assert result.orientation_evidence == (
            causal.OrientationEvidence("y", "x", rule, ()),
        )


@pytest.mark.parametrize("forbid_gap", (True, False))
def test_pc_keeps_required_marks_distinct_from_noncollider_evidence(
    forbid_gap: bool,
) -> None:
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("x", "y", "z"))
    )
    x, noise_y, noise_z = _discovery_noise(3)
    y = x + noise_y
    dataset = causal.CausalDataset(schema=schema, values=(x, y, y + noise_z))
    required = (("x", "y"), ("z", "y"))
    result = _discover_fixture(
        dataset,
        causal.DiscoveryBackgroundKnowledge(
            schema=schema,
            required_orientations=required,
            forbidden_adjacencies=(("x", "z"),) if forbid_gap else (),
        ),
    )
    assert isinstance(result.graph, (causal.CausalCPDAG, causal.CausalPDAG))
    assert result.graph.directed_edges == required
    assert result.graph.undirected_edges == ()
    assert result.orientation_evidence == tuple(
        causal.OrientationEvidence(left, right, "background_knowledge", ())
        for left, right in required
    )
    if forbid_gap:
        assert result.status is causal.DiscoveryStatus.SUCCESS
        assert isinstance(result.graph, causal.CausalCPDAG)
        assert result.ci_tests == 0
        assert result.separation_evidence == ()
    else:
        assert result.status is causal.DiscoveryStatus.AMBIGUOUS
        assert "inconsistent" in result.reason
        assert isinstance(result.graph, causal.CausalPDAG)
        assert result.ci_tests == 2
        (separation,) = result.separation_evidence
        assert (separation.left, separation.right, separation.conditioned) == (
            "x",
            "z",
            ("y",),
        )


@pytest.mark.parametrize("forbid_gap", (True, False))
def test_pc_meek_r3_requires_observed_noncollider(forbid_gap: bool) -> None:
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("x", "t", "d", "c"))
    )
    x, noise_c, noise_d, noise_t = _discovery_noise(4)
    c, d = x + noise_c, x + noise_d
    dataset = causal.CausalDataset(schema=schema, values=(x, c + d + noise_t, d, c))
    result = _discover_fixture(
        dataset,
        causal.DiscoveryBackgroundKnowledge(
            schema=schema,
            required_adjacencies=(("x", "t"), ("x", "d"), ("x", "c")),
            required_orientations=(("c", "t"), ("d", "t")),
            forbidden_adjacencies=(("c", "d"),) if forbid_gap else (),
        ),
    )
    background = (
        causal.OrientationEvidence("d", "t", "background_knowledge", ()),
        causal.OrientationEvidence("c", "t", "background_knowledge", ()),
    )
    if forbid_gap:
        assert result.status is causal.DiscoveryStatus.AMBIGUOUS
        assert "lacks separation evidence" in result.reason
        assert isinstance(result.graph, causal.CausalPDAG)
        assert result.graph.directed_edges == (("d", "t"), ("c", "t"))
        assert result.graph.undirected_edges == (("x", "t"), ("x", "d"), ("x", "c"))
        assert result.separation_evidence == ()
        assert result.orientation_evidence == background
        assert result.ci_tests == 0
    else:
        # t -> x would force d -> x and c -> x to avoid cycles, violating
        # the observed noncollider. R3 can orient x -> t without necessarily
        # obtaining a completion certificate for the remaining partial graph.
        assert result.status is causal.DiscoveryStatus.AMBIGUOUS
        assert "did not produce a completed PDAG" in result.reason
        assert isinstance(result.graph, causal.CausalPDAG)
        assert result.graph.directed_edges == (("x", "t"), ("d", "t"), ("c", "t"))
        assert result.graph.undirected_edges == (("x", "d"), ("x", "c"))
        (separation,) = result.separation_evidence
        assert (separation.left, separation.right, separation.conditioned) == (
            "d",
            "c",
            ("x",),
        )
        triple = ("d", "t", "c")
        assert result.orientation_evidence == (
            *background,
            causal.OrientationEvidence("d", "t", "unshielded_collider", triple),
            causal.OrientationEvidence("c", "t", "unshielded_collider", triple),
            causal.OrientationEvidence("x", "t", "meek_r3", ("d", "c")),
        )
        assert result.ci_tests == 2


def test_pc_meek_r2_path_survives_an_unresolved_triple() -> None:
    schema = causal.CausalSchema(
        tuple(causal.CausalVariable(name=name) for name in ("x", "y", "z", "w"))
    )
    dataset = causal.CausalDataset(schema=schema, values=_discovery_noise(4))
    result = _discover_fixture(
        dataset,
        causal.DiscoveryBackgroundKnowledge(
            schema=schema,
            required_adjacencies=(("x", "z"), ("y", "w")),
            required_orientations=(("x", "y"), ("y", "z")),
            forbidden_adjacencies=(("x", "w"), ("z", "w")),
        ),
    )
    assert result.status is causal.DiscoveryStatus.AMBIGUOUS
    assert "lacks separation evidence" in result.reason
    assert isinstance(result.graph, causal.CausalPDAG)
    assert result.graph.directed_edges == (("x", "y"), ("x", "z"), ("y", "z"))
    assert result.graph.undirected_edges == (("y", "w"),)
    assert result.ci_tests == 0
    assert result.separation_evidence == ()
    assert result.orientation_evidence == (
        causal.OrientationEvidence("x", "y", "background_knowledge", ()),
        causal.OrientationEvidence("y", "z", "background_knowledge", ()),
        causal.OrientationEvidence("x", "z", "meek_r2", ("y",)),
    )


@pytest.mark.parametrize("ridge", (1e-3, 1e-8))
@pytest.mark.parametrize("constant_condition", (False, True))
def test_kernel_ci_matches_dense_residual_reference(
    ridge: float, constant_condition: bool
) -> None:
    rng = np.random.default_rng(412)
    values = rng.normal(size=(17, 3))
    if constant_condition:
        values[:, 2] = 1.0
    schema = causal.CausalSchema(
        tuple(
            causal.CausalVariable(name=name, scale=causal.VariableScale.CONTINUOUS)
            for name in ("x", "y", "z")
        )
    )
    dataset = causal.CausalDataset(
        schema=schema, values=tuple(jnp.asarray(values[:, index]) for index in range(3))
    )
    test = causal.KernelConditionalIndependenceTest(
        bandwidth=0.9, ridge=ridge, permutations=19
    )
    key = jax.random.key(39)
    observed = test.test(dataset, "x", "y", ("z",), key=key)
    centered = values - values.mean(axis=0, keepdims=True)
    kernels = [
        np.exp(-((column[:, None] - column[None, :]) ** 2) / (2 * 0.9**2))
        for column in centered.T
    ]
    identity = np.eye(values.shape[0])
    residual = identity - kernels[2] @ np.linalg.solve(
        kernels[2] + ridge * identity, identity
    )
    centering = identity - np.ones_like(identity) / values.shape[0]
    left = centering @ residual @ kernels[0] @ residual.T @ centering
    right = centering @ residual @ kernels[1] @ residual.T @ centering
    statistic = np.sum(left * right) / values.shape[0] ** 2
    permuted = []
    for permutation_key in jax.random.split(key, test.permutations):
        permutation = np.asarray(jax.random.permutation(permutation_key, values.shape[0]))
        permuted.append(
            np.sum(left * right[np.ix_(permutation, permutation)]) / values.shape[0] ** 2
        )
    p_value = (1 + np.sum(np.asarray(permuted) >= statistic)) / (test.permutations + 1)
    assert observed.status is causal.CIStatus.SUCCESS
    np.testing.assert_allclose(observed.statistic, statistic, rtol=2e-6, atol=1e-11)
    assert observed.p_value == p_value
    assert observed.independent == (p_value > test.alpha)
