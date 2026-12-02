from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _finite_difference(
    fn: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    tangent: jax.Array,
    eps: float = 1e-6,
) -> jax.Array:
    return (fn(x + eps * tangent) - fn(x - eps * tangent)) / (2.0 * eps)


def test_even_parity_factor_group_matches_variable_elimination_and_enumeration() -> None:
    bits = phx.pgm.DiscreteVariableGroup("b", shape=(5,), num_states=2)
    unary_llrs = jnp.asarray([0.8, -0.4, 1.2, -0.7, 0.5], dtype=jnp.float64)
    unary = phx.pgm.DenseTableFactorGroup(
        (phx.pgm.VariableSelection.all(bits),),
        jnp.stack([0.5 * unary_llrs, -0.5 * unary_llrs], axis=-1),
    )
    # Tree of two parity checks: (0, 1, 2) and (2, 3, 4) sharing bit 2
    parity = phx.pgm.EvenParityFactorGroup(
        (
            phx.pgm.VariableSelection(bits, jnp.asarray([0, 2], dtype=jnp.int32)),
            phx.pgm.VariableSelection(bits, jnp.asarray([1, 3], dtype=jnp.int32)),
            phx.pgm.VariableSelection(bits, jnp.asarray([2, 4], dtype=jnp.int32)),
        )
    )
    graph = phx.pgm.DiscreteFactorGraph((bits,), (unary, parity))

    exact = phx.pgm.enumerate_factor_graph(graph)
    ve = phx.pgm.variable_elimination(phx.pgm.plan_variable_elimination(graph))

    prepared_sp = phx.pgm.prepare_belief_propagation(
        graph, phx.pgm.SumProductBeliefPropagation()
    )
    sp = phx.pgm.run_belief_propagation(
        prepared_sp, phx.pgm.initialize_belief_propagation(prepared_sp)
    )
    assert prepared_sp.forest
    assert isinstance(sp, phx.pgm.SumProductBeliefPropagationResult)
    assert bool(sp.successful)
    assert jnp.allclose(
        jnp.exp(sp.variable_log_probabilities.values),
        exact.variable_probabilities.values,
        atol=1e-10,
    )
    assert float(sp.log_normalizer) == pytest.approx(
        float(exact.log_normalizer), abs=1e-10
    )
    assert float(ve.log_normalizer) == pytest.approx(
        float(exact.log_normalizer), abs=1e-10
    )

    prepared_mp = phx.pgm.prepare_belief_propagation(
        graph, phx.pgm.MaxProductBeliefPropagation()
    )
    mp = phx.pgm.run_belief_propagation(
        prepared_mp, phx.pgm.initialize_belief_propagation(prepared_mp)
    )
    assert isinstance(mp, phx.pgm.MaxProductBeliefPropagationResult)
    assert bool(mp.successful)
    assert jnp.array_equal(mp.map_assignment, exact.map_assignment)
    assert float(mp.map_log_score) == pytest.approx(float(exact.map_log_score), abs=1e-10)


@pytest.mark.strict_jax
def test_even_parity_high_degree_d24_avoids_dense_materialization(tmp_path: Path) -> None:
    degree = 24
    bits = phx.pgm.DiscreteVariableGroup("b", shape=(degree,), num_states=2)
    llrs = jnp.linspace(-1.0, 1.5, degree, dtype=jnp.float64)
    unary = phx.pgm.DenseTableFactorGroup(
        (phx.pgm.VariableSelection.all(bits),),
        jnp.stack([0.5 * llrs, -0.5 * llrs], axis=-1),
    )
    parity = phx.pgm.EvenParityFactorGroup(
        tuple(
            phx.pgm.VariableSelection(bits, jnp.asarray([idx], dtype=jnp.int32))
            for idx in range(degree)
        )
    )
    graph = phx.pgm.DiscreteFactorGraph((bits,), (unary, parity))

    prepared = phx.pgm.prepare_belief_propagation(
        graph, phx.pgm.SumProductBeliefPropagation()
    )
    # Must NOT materialize 2^24 table
    assert prepared.factor_evidence[1].dense_elements == 0
    sp = phx.pgm.run_belief_propagation(
        prepared, phx.pgm.initialize_belief_propagation(prepared)
    )
    assert isinstance(sp, phx.pgm.SumProductBeliefPropagationResult)
    assert bool(sp.successful)
    assert jnp.all(jnp.isfinite(sp.variable_log_probabilities.values))
    assert jnp.isfinite(sp.log_normalizer)

    # Max-product MAP must satisfy even parity on all 24 bits
    prepared_mp = phx.pgm.prepare_belief_propagation(
        graph, phx.pgm.MaxProductBeliefPropagation()
    )
    mp = phx.pgm.run_belief_propagation(
        prepared_mp, phx.pgm.initialize_belief_propagation(prepared_mp)
    )
    assert isinstance(mp, phx.pgm.MaxProductBeliefPropagationResult)
    assert bool(mp.successful)
    assert int(jnp.sum(mp.map_assignment) % 2) == 0

    # Smooth dual LP and Gibbs also avoid 2^24 dense materialization
    dual = phx.pgm.solve_smooth_dual_lp(
        prepared, phx.pgm.SmoothDualLP(num_steps=10, learning_rate=0.05, temperature=0.2)
    )
    assert jnp.isfinite(dual.upper_bound)

    gibbs_plan = phx.pgm.prepare_chromatic_gibbs(graph)
    assert gibbs_plan.factor_evidence[1].dense_elements == 0
    init_state = phx.pgm.initialize_gibbs(
        gibbs_plan, jnp.zeros((2, degree), dtype=jnp.int32)
    )
    next_state, info = phx.pgm.gibbs_sweep(gibbs_plan, init_state, jax.random.key(0))
    assert bool(jnp.all(info.valid))
    assert jnp.all((jnp.sum(next_state.positions, axis=-1) % 2) == 0)

    # Checkpoint round-trip
    ckpt_path = tmp_path / "parity24.npz"
    phx.pgm.write_factor_graph_checkpoint(
        ckpt_path, graph, belief_state=sp.state, belief_prepared=prepared
    )
    restored = phx.pgm.read_factor_graph_checkpoint(ckpt_path)
    assert restored.graph.structure_id == graph.structure_id


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "rule",
    ["boxplus-tanh", "boxplus-phi", "min-sum", "normalized-min-sum", "offset-min-sum"],
)
def test_unary_parity_check_enforces_zero(rule: phx.pgm.LLRCheckUpdateRule) -> None:
    # Include a wider check to exercise padded unary rows.
    graph = phx.pgm.ParityCheckGraph(((0,), (1, 2)), 3)
    plan = phx.pgm.LLRBeliefPropagationPlan(rule=rule, llr_clip=12, max_iterations=1)
    prepared = phx.pgm.prepare_llr_belief_propagation(graph, plan)
    result = jax.jit(phx.pgm.run_llr_belief_propagation)(
        prepared, jnp.asarray([-5.0, 2.0, 2.0])
    )
    assert bool(result.syndrome_satisfied)
    assert float(result.posterior_llrs[0]) == pytest.approx(7.0)


@pytest.mark.strict_jax
def test_weighted_layered_bp_applies_variable_edge_weights() -> None:
    graph = phx.pgm.ParityCheckGraph(((0, 1), (1, 2)), 3)
    plan = phx.pgm.LLRBeliefPropagationPlan(
        rule="min-sum", schedule="layered", max_iterations=1, stop_on_syndrome=False
    )
    prepared = phx.pgm.prepare_llr_belief_propagation(graph, plan)
    weighted = phx.pgm.WeightedLLRBeliefPropagation(
        prepared, variable_edge_weights=jnp.asarray([[0.5, 2.0, 3.0, 4.0]])
    )
    result = jax.jit(lambda llrs: weighted(llrs))(jnp.asarray([1.0, 2.0, 3.0]))
    # First check adds [1, 2] to nodes 0, 1. The second sees [4, 3]
    # and adds [9, 16] to nodes 1, 2.
    np.testing.assert_allclose(result.posterior_llrs, [2.0, 13.0, 19.0])


@pytest.mark.strict_jax
def test_boxplus_phi_preserves_large_messages_and_zero_input_derivative() -> None:
    graph = phx.pgm.ParityCheckGraph(((0, 1, 2),), 3)
    plan = phx.pgm.LLRBeliefPropagationPlan(rule="boxplus-phi", max_iterations=1)
    prepared = phx.pgm.prepare_llr_belief_propagation(graph, plan)

    def check_messages(llrs: jax.Array) -> jax.Array:
        return phx.pgm.run_llr_belief_propagation(prepared, llrs).c2v_messages

    llrs = jnp.asarray([0.0, 20.0, 20.0], dtype=jnp.float32)
    direction = jnp.asarray([1.0, 0.0, 0.0], dtype=llrs.dtype)
    messages, tangent = jax.jvp(check_messages, (llrs,), (direction,))
    np.testing.assert_allclose(messages, [20 - np.log(2), 0, 0], atol=2e-6)
    np.testing.assert_allclose(tangent, [0, np.tanh(10), np.tanh(10)], atol=2e-6)
    gradient = jax.grad(lambda x: jnp.sum(check_messages(x)))(llrs)
    np.testing.assert_allclose(gradient, [2 * np.tanh(10), 0.5, 0.5], atol=2e-6)


@pytest.mark.strict_jax
@pytest.mark.parametrize("rule", ["boxplus-tanh", "boxplus-phi"])
def test_llr_bp_exact_match_with_sum_product_on_tree_code(
    rule: phx.pgm.LLRCheckUpdateRule,
) -> None:
    # Tree parity-check matrix: 2 checks over 5 variables sharing variable 2
    h_mat = np.asarray(
        [
            [1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1],
        ],
        dtype=np.int32,
    )
    pgraph = phx.pgm.parity_graph_from_matrix(h_mat)
    channel_llrs = jnp.asarray([1.1, -0.6, 0.3, -1.4, 0.9], dtype=jnp.float64)

    dfg = pgraph.to_discrete_factor_graph()
    evidence = phx.pgm.pack_evidence(
        dfg, {"bits": jnp.stack([0.5 * channel_llrs, -0.5 * channel_llrs], axis=-1)}
    )
    sp_prep = phx.pgm.prepare_belief_propagation(
        dfg, phx.pgm.SumProductBeliefPropagation()
    )
    sp_res = phx.pgm.run_belief_propagation(
        sp_prep, phx.pgm.initialize_belief_propagation(sp_prep, evidence=evidence)
    )
    assert isinstance(sp_res, phx.pgm.SumProductBeliefPropagationResult)
    sp_probs = sp_res.variable_log_probabilities.values.reshape((5, 2))
    expected_llrs = sp_probs[:, 0] - sp_probs[:, 1]

    plan = phx.pgm.LLRBeliefPropagationPlan(
        rule=rule, schedule="flooding", max_iterations=6, stop_on_syndrome=False
    )
    prep = phx.pgm.prepare_llr_belief_propagation(pgraph, plan)
    llr_res = phx.pgm.run_llr_belief_propagation(prep, channel_llrs)

    assert bool(llr_res.valid)
    assert jnp.allclose(llr_res.posterior_llrs, expected_llrs, atol=1e-9)


@pytest.mark.strict_jax
def test_llr_min_sum_variants_monotonicity_and_extreme_stability() -> None:
    h_mat = np.asarray([[1, 1, 1, 1]], dtype=np.int32)
    pgraph = phx.pgm.parity_graph_from_matrix(h_mat)
    llrs = jnp.asarray([3.0, 2.5, 4.0, 1.5], dtype=jnp.float64)

    ms = phx.pgm.run_llr_belief_propagation(
        phx.pgm.prepare_llr_belief_propagation(
            pgraph,
            phx.pgm.LLRBeliefPropagationPlan(
                rule="min-sum", max_iterations=1, stop_on_syndrome=False
            ),
        ),
        llrs,
    )
    nms = phx.pgm.run_llr_belief_propagation(
        phx.pgm.prepare_llr_belief_propagation(
            pgraph,
            phx.pgm.LLRBeliefPropagationPlan(
                rule="normalized-min-sum",
                normalization_factor=0.75,
                max_iterations=1,
                stop_on_syndrome=False,
            ),
        ),
        llrs,
    )
    oms = phx.pgm.run_llr_belief_propagation(
        phx.pgm.prepare_llr_belief_propagation(
            pgraph,
            phx.pgm.LLRBeliefPropagationPlan(
                rule="offset-min-sum",
                offset=0.5,
                max_iterations=1,
                stop_on_syndrome=False,
            ),
        ),
        llrs,
    )
    # Normalized and offset min-sum attenuate check-to-variable magnitudes relative to raw min-sum
    assert jnp.all(jnp.abs(nms.extrinsic_llrs) <= jnp.abs(ms.extrinsic_llrs) + 1e-12)
    assert jnp.all(jnp.abs(oms.extrinsic_llrs) <= jnp.abs(ms.extrinsic_llrs) + 1e-12)
    assert jnp.allclose(nms.extrinsic_llrs, 0.75 * ms.extrinsic_llrs, atol=1e-12)

    # Extreme LLRs (±1e4) and all-zero LLRs must never produce NaN/Inf under any rule
    extreme = jnp.asarray([1e4, -1e4, 1e4, -1e4], dtype=jnp.float64)
    zeros = jnp.zeros((4,), dtype=jnp.float64)
    rules: tuple[phx.pgm.LLRCheckUpdateRule, ...] = (
        "boxplus-tanh",
        "boxplus-phi",
        "min-sum",
        "normalized-min-sum",
        "offset-min-sum",
    )
    for rule in rules:
        prep = phx.pgm.prepare_llr_belief_propagation(
            pgraph, phx.pgm.LLRBeliefPropagationPlan(rule=rule, max_iterations=3)
        )
        res_ext = phx.pgm.run_llr_belief_propagation(prep, extreme)
        res_zero = phx.pgm.run_llr_belief_propagation(prep, zeros)
        assert bool(res_ext.valid)
        assert jnp.all(jnp.isfinite(res_ext.posterior_llrs))
        assert bool(res_zero.valid)
        assert jnp.all(jnp.isfinite(res_zero.posterior_llrs))
        assert jnp.allclose(res_zero.extrinsic_llrs, 0.0, atol=1e-12)


@pytest.mark.strict_jax
def test_qc_lifting_layered_convergence_early_exit_and_alist() -> None:
    # (7, 4) Hamming parity-check matrix + alist round-trip
    h_hamming = np.asarray(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int32,
    )
    alist = """7 3
3 4
1 1 2 1 2 2 3
4 4 4
1 0 0
2 0 0
1 2 0
3 0 0
1 3 0
2 3 0
1 2 3
1 3 5 7
2 3 6 7
4 5 6 7
"""
    g_mat = phx.pgm.parity_graph_from_matrix(h_hamming)
    g_alist = phx.pgm.parity_graph_from_alist(alist)
    assert g_mat.graph_id == g_alist.graph_id

    # Zero-error codeword -> early syndrome exit at iteration 1
    prep_flood = phx.pgm.prepare_llr_belief_propagation(
        g_mat,
        phx.pgm.LLRBeliefPropagationPlan(
            rule="boxplus-tanh",
            schedule="flooding",
            max_iterations=15,
            stop_on_syndrome=True,
        ),
    )
    clean = jnp.full((7,), 4.0, dtype=jnp.float64)
    res_clean = phx.pgm.run_llr_belief_propagation(prep_flood, clean)
    assert bool(res_clean.syndrome_satisfied)
    assert int(res_clean.iterations_used) == 1
    assert jnp.array_equal(res_clean.hard_bits, jnp.zeros((7,), dtype=jnp.int32))

    # Quasi-cyclic lifting with puncturing & shortening + layered vs flooding
    base = np.asarray(
        [
            [0, 1, 2, 0, -1, 1],
            [1, 0, -1, 2, 0, 0],
            [-1, 2, 0, 1, 1, 2],
        ],
        dtype=np.int32,
    )
    spec = phx.pgm.QuasiCyclicLiftingSpec(
        base, 4, punctured_columns=(0,), shortened_columns=(5,)
    )
    qc_graph = phx.pgm.build_quasi_cyclic_parity_graph(spec)
    assert qc_graph.num_checks == 12
    assert qc_graph.num_variables == 24
    assert len(qc_graph.layer_check_indices) == 3

    # All-zero codeword with single corrupted non-punctured bit (plus corrupted punctured/shortened inputs)
    rx = (
        jnp.full((24,), 3.0, dtype=jnp.float64)
        .at[4]
        .set(-1.2)
        .at[0]
        .set(-5.0)
        .at[20]
        .set(-5.0)
    )
    prep_f = phx.pgm.prepare_llr_belief_propagation(
        qc_graph,
        phx.pgm.LLRBeliefPropagationPlan(
            rule="boxplus-tanh", schedule="flooding", max_iterations=20
        ),
    )
    prep_l = phx.pgm.prepare_llr_belief_propagation(
        qc_graph,
        phx.pgm.LLRBeliefPropagationPlan(
            rule="boxplus-tanh", schedule="layered", max_iterations=20
        ),
    )
    res_f = phx.pgm.run_llr_belief_propagation(prep_f, rx)
    res_l = phx.pgm.run_llr_belief_propagation(prep_l, rx)
    assert bool(res_f.syndrome_satisfied)
    assert bool(res_l.syndrome_satisfied)
    assert int(res_l.iterations_used) <= int(res_f.iterations_used)
    # Shortened bits must be decoded as 0 despite negative raw channel input
    assert jnp.array_equal(res_l.hard_bits[20:24], jnp.zeros((4,), dtype=jnp.int32))


@pytest.mark.strict_jax
def test_weighted_and_implicit_llr_bp_jvp_vjp_match_finite_differences() -> None:
    h_mat = np.asarray(
        [
            [1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 0],
            [1, 0, 0, 0, 1, 1],
        ],
        dtype=np.int32,
    )
    pgraph = phx.pgm.parity_graph_from_matrix(h_mat)
    llrs = jnp.asarray([1.4, 0.9, -0.5, 1.1, 0.7, 1.3], dtype=jnp.float64)

    # 1. WeightedLLRBeliefPropagation (checkpointed_scan) JVP & VJP
    prep = phx.pgm.prepare_llr_belief_propagation(
        pgraph,
        phx.pgm.LLRBeliefPropagationPlan(
            rule="boxplus-tanh",
            schedule="flooding",
            max_iterations=4,
            stop_on_syndrome=False,
        ),
    )
    w0 = jnp.full((4, pgraph.num_edges), 0.85, dtype=jnp.float64)
    dw = jnp.linspace(-0.1, 0.1, 4 * pgraph.num_edges, dtype=jnp.float64).reshape(
        w0.shape
    )

    def weighted_loss(c_weights: jax.Array) -> jax.Array:
        m = phx.pgm.WeightedLLRBeliefPropagation(
            prep, check_edge_weights=c_weights, checkpoint_mode="step"
        )
        out = m(llrs)
        return jnp.sum(out.posterior_llrs**2)

    _, jvp_val = jax.jvp(weighted_loss, (w0,), (dw,))
    grad_w = jax.grad(weighted_loss)(w0)
    fd_w = _finite_difference(weighted_loss, w0, dw)
    assert float(jvp_val) == pytest.approx(float(fd_w), rel=1e-5, abs=1e-6)
    assert float(jnp.sum(grad_w * dw)) == pytest.approx(float(fd_w), rel=1e-5, abs=1e-6)

    # 2. Implicit LLR BP via phydrax.nonlinear.implicit_root_result JVP & VJP
    imp_prep = phx.pgm.prepare_llr_belief_propagation(
        pgraph,
        phx.pgm.LLRBeliefPropagationPlan(
            rule="boxplus-tanh", schedule="flooding", max_iterations=30, damping=0.7
        ),
    )
    e_weights = jnp.full((pgraph.num_edges,), 0.6, dtype=jnp.float64)
    d_llrs = jnp.asarray([0.1, -0.2, 0.15, -0.05, 0.08, -0.12], dtype=jnp.float64)

    def implicit_loss(ch_in: jax.Array) -> jax.Array:
        res = phx.pgm.run_implicit_llr_belief_propagation(
            imp_prep, ch_in, edge_weights=e_weights
        )
        return jnp.sum(jnp.sin(res.inference.posterior_llrs))

    res_imp = phx.pgm.run_implicit_llr_belief_propagation(
        imp_prep, llrs, edge_weights=e_weights
    )
    assert bool(res_imp.nonlinear.successful)
    assert bool(res_imp.inference.valid)

    _, imp_jvp = jax.jvp(implicit_loss, (llrs,), (d_llrs,))
    imp_grad = jax.grad(implicit_loss)(llrs)
    imp_fd = _finite_difference(implicit_loss, llrs, d_llrs)
    assert float(imp_jvp) == pytest.approx(float(imp_fd), rel=1e-5, abs=1e-6)
    assert float(jnp.sum(imp_grad * d_llrs)) == pytest.approx(
        float(imp_fd), rel=1e-5, abs=1e-6
    )


@pytest.mark.strict_jax
def test_implicit_layered_bp_on_repetition_tree() -> None:
    graph = phx.pgm.ParityCheckGraph(((0, 1), (1, 2)), 3)
    prepared = phx.pgm.prepare_llr_belief_propagation(
        graph, phx.pgm.LLRBeliefPropagationPlan(schedule="layered", rule="boxplus-phi")
    )
    solve = jax.jit(
        lambda llrs: phx.pgm.run_implicit_llr_belief_propagation(prepared, llrs).inference
    )
    llrs = jnp.asarray([1.0, 2.0, 3.0])
    result = solve(llrs)
    assert bool(result.valid)
    np.testing.assert_allclose(result.posterior_llrs, [6.0, 6.0, 6.0], atol=1e-8)
    _, tangent = jax.jvp(
        lambda x: solve(x).posterior_llrs, (llrs,), (jnp.asarray([1.0, 0.0, 0.0]),)
    )
    np.testing.assert_allclose(tangent, [1.0, 1.0, 1.0], atol=1e-8)
