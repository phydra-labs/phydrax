"""Static typing contracts for Wave 6 PGM inference, combinatorial allocation, and optim solvers."""

from typing import assert_type

import jax
import jax.numpy as jnp
from jax import Array

from phydrax.combinatorial import (
    ContiguousPartitionSpace,
    ExactContiguousPartition,
    HybridRidingPeaks,
    IncrementalGramState,
    initialize_incremental_gram,
    LinearCombinatorialProblem,
    OrthogonalityPairingPlan,
    OrthogonalityPairingResult,
    perturbed_combinatorial_solution,
    PerturbedCombinatorialPolicy,
    SinkhornAssignmentPlan,
    SinkhornAssignmentResult,
    solve_combinatorial,
    solve_sinkhorn_assignment,
    update_dirty_rows,
)
from phydrax.optim import (
    AlphaFairAllocationPlan,
    AlphaFairAllocationResult,
    solve_alpha_fair_allocation,
    solve_wmmse_beamforming,
    WMMSEBeamformingPlan,
    WMMSEBeamformingResult,
)
from phydrax.pgm import (
    BinaryTrellisSpec,
    build_quasi_cyclic_parity_graph,
    convolutional_trellis,
    CRCSCLPolarPlan,
    DiscreteVariableGroup,
    EvenParityFactorGroup,
    ExpectationPropagationPlan,
    ExpectationPropagationResult,
    FastSSCPolarPlan,
    ImplicitLLRBeliefPropagationResult,
    IterativeTurboPlan,
    IterativeTurboResult,
    LLRBeliefPropagationPlan,
    LLRBeliefPropagationResult,
    MMSEPICPlan,
    MMSEPICResult,
    parity_graph_from_matrix,
    ParityCheckGraph,
    polar_code_from_bhattacharyya,
    polar_encode,
    PolarBeliefPropagationPlan,
    PolarCodeSpec,
    PolarDecodeResult,
    prepare_llr_belief_propagation,
    PreparedLLRBeliefPropagation,
    QuasiCyclicLiftingSpec,
    run_implicit_llr_belief_propagation,
    run_llr_belief_propagation,
    TrellisBCJRPlan,
    TrellisBCJRResult,
    TrellisViterbiPlan,
    TrellisViterbiResult,
    VariableSelection,
    WeightedLLRBeliefPropagation,
)


def pgm_wave6_public_contracts(llrs: Array, h_mat: Array, y_vec: Array) -> None:
    bits = DiscreteVariableGroup("b", shape=(4,), num_states=2)
    parity = EvenParityFactorGroup((VariableSelection.all(bits),))
    assert_type(parity, EvenParityFactorGroup)

    qc_spec = QuasiCyclicLiftingSpec(jnp.zeros((2, 4), dtype=jnp.int32), 2)
    assert_type(qc_spec, QuasiCyclicLiftingSpec)
    qc_graph = build_quasi_cyclic_parity_graph(qc_spec)
    assert_type(qc_graph, ParityCheckGraph)

    pgraph = parity_graph_from_matrix(jnp.ones((2, 4), dtype=jnp.int32))
    llr_plan = LLRBeliefPropagationPlan(rule="boxplus-tanh", schedule="layered")
    prep = prepare_llr_belief_propagation(pgraph, llr_plan)
    assert_type(prep, PreparedLLRBeliefPropagation)
    llr_res = run_llr_belief_propagation(prep, llrs)
    assert_type(llr_res, LLRBeliefPropagationResult)

    w_bp = WeightedLLRBeliefPropagation(prep)
    w_res = w_bp(llrs)
    assert_type(w_res, LLRBeliefPropagationResult)

    imp_res = run_implicit_llr_belief_propagation(prep, llrs)
    assert_type(imp_res, ImplicitLLRBeliefPropagationResult)

    # Deliberate static misuse of closed selector
    # ty: ignore[invalid-argument-type]
    LLRBeliefPropagationPlan(rule="invalid-rule")

    pspec = polar_code_from_bhattacharyya(8, 4)
    assert_type(pspec, PolarCodeSpec)
    assert_type(polar_encode(pspec, jnp.zeros((4,), dtype=jnp.int32)), Array)
    assert_type(PolarBeliefPropagationPlan(pspec).decode(llrs), PolarDecodeResult)
    assert_type(FastSSCPolarPlan(pspec).decode(llrs), PolarDecodeResult)
    assert_type(CRCSCLPolarPlan(pspec, list_size=4).decode(llrs), PolarDecodeResult)

    trellis = convolutional_trellis((0o7, 0o5))
    assert_type(trellis, BinaryTrellisSpec)
    bcjr = TrellisBCJRPlan(trellis)
    assert_type(bcjr.decode(h_mat), TrellisBCJRResult)
    assert_type(TrellisViterbiPlan(trellis).decode(h_mat), TrellisViterbiResult)
    component = TrellisBCJRPlan(
        convolutional_trellis((0o7, 0o5), feedback=0o7, terminated=False)
    )
    turbo = IterativeTurboPlan(component, component, jnp.arange(4, dtype=jnp.int32))
    assert_type(turbo.decode(llrs, llrs, llrs), IterativeTurboResult)

    ep = ExpectationPropagationPlan(prior_kind="discrete")
    assert_type(
        ep.solve(h_mat, y_vec, 0.1, support=jnp.asarray([-1.0, 1.0])),
        ExpectationPropagationResult,
    )
    pic = MMSEPICPlan()
    assert_type(pic.solve(h_mat, y_vec, 0.1), MMSEPICResult)


def allocation_wave6_public_contracts(costs: Array, vecs: Array, channels: Array) -> None:
    space = ContiguousPartitionSpace(3, 6)
    problem = LinearCombinatorialProblem(space, costs)
    exact = ExactContiguousPartition()
    rp = HybridRidingPeaks()
    solve_combinatorial(problem, exact)
    solve_combinatorial(problem, rp)

    gram = initialize_incremental_gram(vecs)
    assert_type(gram, IncrementalGramState)
    gram2 = update_dirty_rows(gram, jnp.asarray([0], dtype=jnp.int32), vecs[:1])
    assert_type(gram2, IncrementalGramState)
    pairing = OrthogonalityPairingPlan(scoring_mode="sinr-sum-rate")
    assert_type(pairing.pair(gram2), OrthogonalityPairingResult)

    # Deliberate static misuse of closed selector
    # ty: ignore[invalid-argument-type]
    OrthogonalityPairingPlan(scoring_mode="unknown-mode")

    sinkhorn = SinkhornAssignmentPlan(differentiation="implicit")
    assert_type(solve_sinkhorn_assignment(sinkhorn, costs), SinkhornAssignmentResult)

    p_policy = PerturbedCombinatorialPolicy(
        noise="gaussian", estimator="perturbed-optimizer"
    )
    perturbed_combinatorial_solution(problem, exact, jax.random.key(0), policy=p_policy)

    af_plan = AlphaFairAllocationPlan(alpha=1.0)
    assert_type(
        solve_alpha_fair_allocation(af_plan, jnp.ones((4,), dtype=jnp.float64), 10.0),
        AlphaFairAllocationResult,
    )

    wmmse = WMMSEBeamformingPlan()
    assert_type(
        solve_wmmse_beamforming(wmmse, channels, 1.0, 0.1), WMMSEBeamformingResult
    )
