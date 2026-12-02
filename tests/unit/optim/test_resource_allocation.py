from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def test_alpha_fair_allocation_limits_box_bounds_and_implicit_derivatives() -> None:
    weights = jnp.asarray([1.0, 2.0, 4.0, 3.0], dtype=jnp.float64)
    budget = jnp.asarray(10.0, dtype=jnp.float64)

    # 1. alpha = 1.0 (proportional fairness): exact closed form x_i = P * w_i / sum(w)
    pf_plan = phx.optim.AlphaFairAllocationPlan(alpha=1.0)
    pf_res = phx.optim.solve_alpha_fair_allocation(pf_plan, weights, budget)
    expected_pf = budget * weights / jnp.sum(weights)
    assert bool(pf_res.valid)
    assert bool(pf_res.budget_active)
    assert jnp.allclose(pf_res.allocation, expected_pf, atol=1e-10)
    assert float(pf_res.budget_residual) < 1e-10

    # 2. alpha -> 0 (max-sum): concentrates power on highest-weight user (index 2)
    sum_res = phx.optim.solve_alpha_fair_allocation(
        phx.optim.AlphaFairAllocationPlan(alpha=0.05), weights, budget
    )
    assert bool(sum_res.valid)
    expected_small_alpha = budget * (weights**20.0) / jnp.sum(weights**20.0)
    assert jnp.allclose(sum_res.allocation, expected_small_alpha, atol=1e-9)
    assert float(sum_res.allocation[2]) > 9.96

    # 3. alpha -> inf (max-min fairness): approaches equal allocation P / N = 2.5
    mm_res = phx.optim.solve_alpha_fair_allocation(
        phx.optim.AlphaFairAllocationPlan(alpha=50.0), weights, budget
    )
    assert bool(mm_res.valid)
    assert jnp.allclose(
        mm_res.allocation, jnp.full((4,), 2.5, dtype=jnp.float64), atol=0.05
    )

    # 4. Box constraints & batched execution
    lo = jnp.asarray([1.5, 0.0, 0.0, 0.0], dtype=jnp.float64)
    hi = jnp.asarray([5.0, 5.0, 3.0, 5.0], dtype=jnp.float64)
    box_res = phx.optim.solve_alpha_fair_allocation(
        phx.optim.AlphaFairAllocationPlan(alpha=2.0),
        jnp.stack([weights, weights * 1.5], axis=0),
        jnp.asarray([10.0, 8.0], dtype=jnp.float64),
        lower_bounds=lo,
        upper_bounds=hi,
    )
    assert bool(jnp.all(box_res.valid))
    assert jnp.all(box_res.allocation >= lo - 1e-10)
    assert jnp.all(box_res.allocation <= hi + 1e-10)
    assert jnp.allclose(
        jnp.sum(box_res.allocation, axis=-1), jnp.asarray([10.0, 8.0]), atol=1e-9
    )

    # 5. Exact implicit differentiation (JVP & VJP) wrt weights and budget for alpha=2.0 with box bounds
    plan2 = phx.optim.AlphaFairAllocationPlan(alpha=2.0)
    dw = jnp.asarray([0.05, -0.08, 0.04, 0.02], dtype=jnp.float64)
    db = jnp.asarray(0.1, dtype=jnp.float64)
    probe = jnp.asarray([0.3, -0.5, 0.7, 1.1], dtype=jnp.float64)

    def objective(params: tuple[jax.Array, jax.Array]) -> jax.Array:
        w_in, b_in = params
        out = phx.optim.solve_alpha_fair_allocation(
            plan2, w_in, b_in, lower_bounds=lo, upper_bounds=hi
        )
        return jnp.sum(probe * out.allocation)

    _, jvp_val = jax.jvp(objective, ((weights, budget),), ((dw, db),))
    grad_w, grad_b = jax.grad(objective)((weights, budget))
    eps = 1e-6
    fd = (
        objective((weights + eps * dw, budget + eps * db))
        - objective((weights - eps * dw, budget - eps * db))
    ) / (2.0 * eps)
    assert float(jvp_val) == pytest.approx(float(fd), rel=1e-6, abs=1e-7)
    assert float(jnp.sum(grad_w * dw) + grad_b * db) == pytest.approx(
        float(fd), rel=1e-6, abs=1e-7
    )


def test_alpha_fair_allocation_tiny_budget_and_active_lower_bounds() -> None:
    plan = phx.optim.AlphaFairAllocationPlan(alpha=1.0)
    weights = jnp.asarray([1.0, 4.0])
    budget = jnp.asarray(1e-14)
    solve = jax.jit(lambda b: phx.optim.solve_alpha_fair_allocation(plan, weights, b))
    tiny = solve(budget)
    assert bool(tiny.valid)
    assert bool(tiny.budget_active)
    np.testing.assert_allclose(tiny.allocation, [2e-15, 8e-15], rtol=1e-12, atol=0)

    pinned = phx.optim.solve_alpha_fair_allocation(
        plan, weights, 3.0, lower_bounds=jnp.asarray([1.0, 2.0])
    )
    assert bool(pinned.valid)
    assert bool(pinned.budget_active)
    np.testing.assert_array_equal(pinned.allocation, [1.0, 2.0])
    assert float(pinned.dual_multiplier) == pytest.approx(2.0)


def test_wmmse_beamforming_monotonic_ascent_power_constraint_and_single_user_capacity() -> (
    None
):
    # 1. Single-user MISO analytical capacity check: R* = log(1 + P * ||h||^2 / sigma2)
    h_su = jnp.asarray(
        [[[1.0 + 0.5j, -0.7 + 0.2j, 0.3 - 0.8j, 0.4 + 0.6j]]], dtype=jnp.complex128
    )
    p_budget = 2.5
    sigma2 = 0.25
    su_plan = phx.optim.WMMSEBeamformingPlan(max_iterations=15, tolerance=1e-10)
    su_res = phx.optim.solve_wmmse_beamforming(su_plan, h_su, p_budget, sigma2)
    expected_rate = float(
        np.log1p(p_budget * float(jnp.sum(jnp.abs(h_su) ** 2)) / sigma2)
    )
    assert bool(su_res.valid)
    assert bool(su_res.monotonic)
    assert float(su_res.power_violation) <= 1e-8
    assert float(su_res.weighted_sum_rate) == pytest.approx(
        expected_rate, rel=1e-6, abs=1e-6
    )

    # 2. Multi-cell interfering MU-MIMO (B=2 cells, K=4 users, N_r=2, N_t=4, d=1)
    rng = np.random.default_rng(99)
    channels = jnp.asarray(
        (rng.normal(size=(4, 2, 2, 4)) + 1j * rng.normal(size=(4, 2, 2, 4)))
        / np.sqrt(2.0),
        dtype=jnp.complex128,
    )
    # Strengthen direct links slightly for clear interference regime
    user_cells = jnp.asarray([0, 0, 1, 1], dtype=jnp.int32)
    for k in range(4):
        channels = channels.at[k, int(user_cells[k])].multiply(1.5)
    weights = jnp.asarray([1.0, 1.5, 1.2, 0.8], dtype=jnp.float64)
    budgets = jnp.asarray([2.0, 2.5], dtype=jnp.float64)
    noises = jnp.asarray([0.1, 0.1, 0.15, 0.15], dtype=jnp.float64)

    plan = phx.optim.WMMSEBeamformingPlan(max_iterations=25, tolerance=1e-8)
    res = phx.optim.solve_wmmse_beamforming(
        plan,
        channels,
        budgets,
        noises,
        user_weights=weights,
        user_cells=user_cells,
        num_streams=1,
    )
    assert bool(res.valid)
    assert bool(res.monotonic)
    assert float(res.power_violation) <= 1e-7
    assert jnp.all(res.power_used <= budgets + 1e-7)
    assert float(res.objective_history[-1]) > float(res.objective_history[0])


def test_wmmse_regularization_preserves_rate_and_small_power_budget() -> None:
    plan = phx.optim.WMMSEBeamformingPlan(max_iterations=3, regularization=0.1)
    power = 1e-14
    result = phx.optim.solve_wmmse_beamforming(
        plan,
        jnp.asarray([[[1e7]]]),
        power,
        1.0,
        initial_beamformers=jnp.ones((1, 1, 1)),
    )
    assert bool(result.valid & result.monotonic)
    assert float(result.power_used[0]) == pytest.approx(power, rel=1e-8, abs=0)
    np.testing.assert_allclose(result.objective_history, np.log(2.0), rtol=1e-8)

    # At high SNR the MSE itself rounds to zero if evaluated by subtraction.
    high_snr = phx.optim.solve_wmmse_beamforming(plan, jnp.asarray([[[1e9]]]), 1.0, 1.0)
    assert bool(high_snr.valid)
    assert float(high_snr.weighted_sum_rate) == pytest.approx(np.log1p(1e18))


def test_wmmse_preserves_weak_interference_next_to_strong_desired_signal() -> None:
    plan = phx.optim.WMMSEBeamformingPlan(max_iterations=1)
    cell_ids = jnp.asarray([1, 0], dtype=jnp.int32)
    noise = jnp.asarray([1.0, 0.5])
    initial = jnp.ones((2, 1, 1), dtype=jnp.float64)

    def solve(cross: jax.Array) -> phx.optim.WMMSEBeamformingResult:
        channels = jnp.asarray([[0.0, 1e9], [2.0, 0.75]]).at[0, 0].set(cross)
        return phx.optim.solve_wmmse_beamforming(
            plan,
            channels[..., None, None],
            1.0,
            noise,
            user_cells=cell_ids,
            initial_beamformers=initial,
        )

    cross = jnp.asarray(0.5)
    result = jax.jit(solve)(cross)
    assert bool(result.valid)
    init_interf = 1 + float(cross) ** 2
    expected_init = np.log1p(1e18 / init_interf) + np.log1p(4 / (0.5 + 0.75**2))
    assert float(result.objective_history[0]) == pytest.approx(expected_init, abs=1e-12)

    powers = np.square(np.abs(np.asarray(result.beamformers)[:, 0, 0]))
    desired = np.asarray([1e18, 4.0]) * powers
    interf = np.asarray(noise) + np.asarray([float(cross) ** 2, 0.75**2]) * powers[::-1]
    np.testing.assert_allclose(result.user_rates, np.log1p(desired / interf), rtol=1e-12)

    grad = jax.grad(lambda gain: solve(gain).objective_history[0])(cross)
    expected_grad = -1e18 * 2 * float(cross) / (init_interf * (init_interf + 1e18))
    assert float(grad) == pytest.approx(expected_grad, abs=1e-12)


def test_wmmse_rejects_lossy_user_labels_and_stream_counts() -> None:
    plan = phx.optim.WMMSEBeamformingPlan(max_iterations=1)
    channels = jnp.ones((2, 2, 1, 1))

    with pytest.raises(TypeError):
        phx.optim.solve_wmmse_beamforming(
            plan, channels, 1.0, 1.0, user_cells=jnp.asarray([0.5, 1.0])
        )
    for invalid_streams in (True, cast(int, 1.5)):
        with pytest.raises(TypeError):
            phx.optim.solve_wmmse_beamforming(
                plan,
                channels,
                1.0,
                1.0,
                user_cells=jnp.asarray([0, 1]),
                num_streams=invalid_streams,
            )

    solve = jax.jit(
        lambda cells: phx.optim.solve_wmmse_beamforming(
            plan, channels, 1.0, 1.0, user_cells=cells
        )
    )
    wrapped = solve(jnp.asarray([2**32, 1], dtype=jnp.int64))
    assert not bool(wrapped.valid)
    assert int(wrapped.iterations_used) == 0
