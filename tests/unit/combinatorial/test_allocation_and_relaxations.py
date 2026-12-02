import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


pytestmark = pytest.mark.strict_jax


def _brute_force_contiguous_partition(costs: np.ndarray, max_active: int) -> float:
    u_count, r_count = costs.shape
    best = np.inf
    for seq in itertools.product(range(u_count), repeat=r_count):
        seen: set[int] = set()
        valid = True
        prev = -1
        for a in seq:
            if a != prev:
                if a in seen:
                    valid = False
                    break
                seen.add(a)
                prev = a
        if valid and len(seen) <= max_active:
            val = float(sum(costs[a, r] for r, a in enumerate(seq)))
            if val < best:
                best = val
    return best


def test_contiguous_partition_exact_dp_riding_peaks_edge_cases_and_blackbox() -> None:
    rng = np.random.default_rng(12)
    costs = jnp.asarray(rng.normal(0.0, 2.0, size=(4, 6)), dtype=jnp.float64)
    space = phx.combinatorial.ContiguousPartitionSpace(4, 6, max_active_agents=3)
    problem = phx.combinatorial.LinearCombinatorialProblem(space, costs)

    exact_method = phx.combinatorial.ExactContiguousPartition()
    exact_res = phx.combinatorial.solve_combinatorial(problem, exact_method)
    brute_opt = _brute_force_contiguous_partition(np.asarray(costs), 3)

    assert bool(exact_res.success)
    assert float(exact_res.objective_value) == pytest.approx(brute_opt, abs=1e-11)
    assert bool(space.audit(exact_res.decision).feasible)

    # HybridRidingPeaks guarantees complete, disjoint contiguous partition [0, R)
    rp_method = phx.combinatorial.HybridRidingPeaks(refinement_sweeps=2)
    rp_res = phx.combinatorial.solve_combinatorial(problem, rp_method)
    assert bool(rp_res.valid)
    assert bool(space.audit(rp_res.decision).feasible)
    assert float(rp_res.objective_value) >= brute_opt - 1e-11

    # Single-agent and more-agents-than-blocks edge cases
    single_space = phx.combinatorial.ContiguousPartitionSpace(1, 5)
    single_prob = phx.combinatorial.LinearCombinatorialProblem(
        single_space, jnp.ones((1, 5), dtype=jnp.float64) * -2.0
    )
    single_exact = phx.combinatorial.solve_combinatorial(single_prob, exact_method)
    single_rp = phx.combinatorial.solve_combinatorial(single_prob, rp_method)
    assert bool(single_exact.success) and bool(single_rp.valid)
    assert jnp.array_equal(
        single_exact.decision.assignments, jnp.zeros((5,), dtype=jnp.int32)
    )
    assert jnp.array_equal(
        single_rp.decision.assignments, jnp.zeros((5,), dtype=jnp.int32)
    )

    wide_space = phx.combinatorial.ContiguousPartitionSpace(6, 3)
    wide_costs = jnp.asarray(rng.normal(size=(2, 6, 3)), dtype=jnp.float64)
    wide_prob = phx.combinatorial.LinearCombinatorialProblem(wide_space, wide_costs)
    wide_exact = phx.combinatorial.solve_combinatorial(wide_prob, exact_method)
    wide_rp = phx.combinatorial.solve_combinatorial(wide_prob, rp_method)
    assert bool(wide_exact.all_success)
    assert bool(jnp.all(wide_rp.valid))
    assert bool(jnp.all(wide_space.audit(wide_rp.decision).feasible))

    # Compatibility with BlackboxInterpolation surrogate pullback
    bb_policy = phx.combinatorial.BlackboxInterpolation(1.0)
    grad_bb = jax.grad(
        lambda c: jnp.sum(
            phx.combinatorial.blackbox_solution(
                phx.combinatorial.LinearCombinatorialProblem(space, c),
                exact_method,
                policy=bb_policy,
            )
            * jnp.ones_like(c)
        )
    )(costs)
    assert grad_bb.shape == costs.shape
    assert jnp.all(jnp.isfinite(grad_bb))


def test_incremental_gram_dirty_updates_zero_norm_and_orthogonality_pairing() -> None:
    rng = np.random.default_rng(21)
    vecs = jnp.asarray(
        rng.normal(size=(8, 6)) + 1j * rng.normal(size=(8, 6)), dtype=jnp.complex128
    )
    # Include an exact zero-norm vector to verify zero-norm guard
    vecs = vecs.at[5].set(jnp.zeros((6,), dtype=jnp.complex128))
    state = phx.combinatorial.initialize_incremental_gram(vecs)
    full_gram = phx.combinatorial.unpack_gram_matrix(state)
    assert jnp.all(jnp.isfinite(full_gram))
    assert float(full_gram[5, 5]) == 0.0
    assert jnp.allclose(full_gram[5, :], 0.0)

    # Update dirty rows [1, 5, 6] and verify bitwise equality against full recomputation
    dirty = jnp.asarray([1, 5, 6], dtype=jnp.int32)
    new_rows = jnp.asarray(
        rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6)), dtype=jnp.complex128
    )
    updated_state = phx.combinatorial.update_dirty_rows(state, dirty, new_rows)
    recomputed_state = phx.combinatorial.initialize_incremental_gram(
        vecs.at[dirty].set(new_rows)
    )
    assert jnp.array_equal(updated_state.gram_packed, recomputed_state.gram_packed)
    assert jnp.array_equal(updated_state.norms, recomputed_state.norms)

    # OrthogonalityPairingPlan: structured orthonormal pairs + correlated clusters
    eye4 = jnp.eye(4, dtype=jnp.float64)
    # 6 entities: 0..3 mutually orthogonal; 4 almost parallel to 0; 5 almost parallel to 1
    ent_vecs = jnp.stack(
        [
            eye4[0],
            eye4[1],
            eye4[2],
            eye4[3],
            eye4[0] + 0.05 * eye4[1],
            eye4[1] + 0.05 * eye4[2],
        ],
        axis=0,
    )
    g_state = phx.combinatorial.initialize_incremental_gram(ent_vecs)
    weights = jnp.asarray([5.0, 4.0, 3.0, 2.0, 4.5, 3.5], dtype=jnp.float64)
    layers = jnp.asarray([2, 1, 1, 2, 1, 1], dtype=jnp.int32)

    for mode in ("linear-weight", "sinr-sum-rate"):
        plan = phx.combinatorial.OrthogonalityPairingPlan(
            correlation_threshold=0.2,
            max_group_size=3,
            max_layers_per_group=4,
            scoring_mode=mode,
        )
        res = plan.pair(g_state, weights=weights, entity_layers=layers)
        assert bool(res.valid)
        assert float(res.max_within_group_correlation) <= 0.2 + 1e-12
        # Verify per-group layer cap <= 4
        for g_idx in range(res.group_members.shape[0]):
            members = res.group_members[g_idx][res.group_valid[g_idx]]
            if members.size > 0:
                assert int(jnp.sum(layers[members])) <= 4
                # Verify pairwise orthogonality inside group
                sub_gram = phx.combinatorial.unpack_gram_matrix(g_state)[members][
                    :, members
                ]
                off = sub_gram - jnp.diag(jnp.diag(sub_gram))
                assert float(jnp.max(off)) <= 0.2 + 1e-12


@pytest.mark.parametrize("diff_mode", ["unrolled", "implicit"])
def test_sinkhorn_marginals_and_exact_jvp_vjp(
    diff_mode: phx.combinatorial.SinkhornDifferentiationMode,
) -> None:
    rng = np.random.default_rng(77)
    costs = jnp.asarray(rng.uniform(0.1, 2.0, size=(4, 5)), dtype=jnp.float64)
    row_m = jnp.asarray([1.0, 1.5, 0.8, 1.7], dtype=jnp.float64)
    col_m = jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
    plan = phx.combinatorial.SinkhornAssignmentPlan(
        epsilon=0.2, max_iterations=300, tolerance=1e-11, differentiation=diff_mode
    )
    res = phx.combinatorial.solve_sinkhorn_assignment(
        plan, costs, row_marginals=row_m, col_marginals=col_m
    )
    assert bool(res.valid)
    assert bool(res.converged)
    assert float(res.marginal_error) < 1e-8
    assert jnp.allclose(jnp.sum(res.transport, axis=-1), row_m, atol=1e-8)
    assert jnp.allclose(jnp.sum(res.transport, axis=-2), col_m, atol=1e-8)

    d_c = jnp.asarray(rng.normal(0.0, 0.1, size=costs.shape), dtype=jnp.float64)
    weight_mat = jnp.asarray(rng.normal(size=costs.shape), dtype=jnp.float64)

    def loss_fn(c_in: jax.Array) -> jax.Array:
        out = phx.combinatorial.solve_sinkhorn_assignment(
            plan, c_in, row_marginals=row_m, col_marginals=col_m
        )
        return jnp.sum(weight_mat * out.transport)

    _, jvp_val = jax.jvp(loss_fn, (costs,), (d_c,))
    grad_c = jax.grad(loss_fn)(costs)
    fd = (loss_fn(costs + 1e-6 * d_c) - loss_fn(costs - 1e-6 * d_c)) / 2e-6
    assert float(jvp_val) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)
    assert float(jnp.sum(grad_c * d_c)) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)


def test_perturbed_combinatorial_unbiased_gradient_and_imle() -> None:
    # 2-agent, 1-block contiguous partition space: analytical Gaussian-perturbed gradient is exact!
    # For costs (c0, c1) with Z ~ N(0, I_2), P(y = [[1], [0]]) = P(c0 + sigma z0 < c1 + sigma z1)
    # = Phi((c1 - c0) / (sqrt(2) * sigma)).
    # d P(y0=1) / d c0 = -phi((c1 - c0) / (sqrt(2) * sigma)) / (sqrt(2) * sigma).
    space = phx.combinatorial.ContiguousPartitionSpace(2, 1)
    oracle = phx.combinatorial.ExactContiguousPartition()
    costs = jnp.asarray([[0.2], [0.6]], dtype=jnp.float64)
    sigma = 0.5
    z_arg = (float(costs[1, 0]) - float(costs[0, 0])) / (np.sqrt(2.0) * sigma)
    exact_d_c0 = -float(np.exp(-0.5 * z_arg**2) / np.sqrt(2.0 * np.pi)) / (
        np.sqrt(2.0) * sigma
    )
    exact_grad = jnp.asarray([[exact_d_c0], [-exact_d_c0]], dtype=jnp.float64)

    policy = phx.combinatorial.PerturbedCombinatorialPolicy(
        sigma=sigma, num_samples=4096, noise="gaussian", estimator="perturbed-optimizer"
    )
    key = jax.random.key(123)
    grad_po = jax.grad(
        lambda c: phx.combinatorial.perturbed_combinatorial_solution(
            phx.combinatorial.LinearCombinatorialProblem(space, c),
            oracle,
            key,
            policy=policy,
        )[0, 0]
    )(costs)
    assert jnp.allclose(grad_po, exact_grad, atol=0.03)

    # Also verify Gumbel noise and I-MLE estimator run cleanly and produce finite aligned descent direction
    imle_policy = phx.combinatorial.PerturbedCombinatorialPolicy(
        sigma=0.3, num_samples=64, noise="gumbel", estimator="i-mle", imle_lambda=0.5
    )
    grad_imle = jax.grad(
        lambda c: phx.combinatorial.perturbed_combinatorial_solution(
            phx.combinatorial.LinearCombinatorialProblem(space, c),
            oracle,
            jax.random.key(456),
            policy=imle_policy,
        )[0, 0]
    )(costs)
    assert jnp.all(jnp.isfinite(grad_imle))
    assert float(grad_imle[0, 0]) < 0.0
    assert float(grad_imle[1, 0]) > 0.0
