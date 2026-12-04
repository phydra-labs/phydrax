#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for multi-asset transient execution control and belief-LQG execution."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.backends import clarabel_availability
from phydrax.control.games._information import GaussianBelief
from phydrax.control.stochastic._belief_lqg import CentralizedLQGStatus
from phydrax.dynamics import DiscreteStepContext, TimeGrid
from phydrax.finance.core import PhysicalLaw, PricingLaw
from phydrax.finance.execution._impact import (
    AlmgrenChrissModel,
    obizhaeva_wang_path,
    ObizhaevaWangModel,
    solve_almgren_chriss_schedule,
    TransientPropagatorModel,
)
from phydrax.finance.execution._optimal_transient import (
    _finalize_execution_result,
    diagnose_multi_asset_manipulation,
    ManipulationCertificateStatus,
    MultiAssetTransientPropagator,
    PartialInfoExecutionProblem,
    propagate_multi_asset_impact,
    rollout_partial_info_execution,
    solve_partial_info_execution_control,
    solve_transient_execution_control,
    TransientExecutionPlan,
)
from phydrax.finance.execution._order_flow import (
    diagnose_queue_intensities,
    queue_reactive_jump_process,
    QueueReactiveModel,
)
from phydrax.optim import ConvexProgramStatus


def _analytic_obizhaeva_wang_schedule(
    initial_inventory: float,
    num_steps: int,
    dt: float,
    depth: float,
    resilience: float,
) -> tuple[np.ndarray, float]:
    """Closed-form discrete Obizhaeva-Wang optimal liquidation schedule and cost."""

    decay = float(np.exp(-resilience * dt))
    denom = 2.0 + (num_steps - 2) * (1.0 - decay)
    schedule = np.full(num_steps, -initial_inventory * (1.0 - decay) / denom)
    schedule[0] = -initial_inventory / denom
    schedule[-1] = -initial_inventory / denom
    cost = 0.5 * (initial_inventory * initial_inventory / depth) * (1.0 + decay) / denom
    return schedule, cost


def _evaluate_execution_schedule_cost(
    propagator: MultiAssetTransientPropagator,
    time_grid: TimeGrid,
    initial_inventory: Array,
    trade_schedule: Array,
    covariance: Array,
    risk_aversion: float,
    power_exponent: float | None = None,
) -> float:
    """Independently evaluate total expected execution cost of any schedule."""

    path = propagate_multi_asset_impact(propagator, trade_schedule, time_grid)
    if power_exponent is None or power_exponent == 2.0:
        temp_cost = path.temporary_cost
    else:
        diag = jnp.diag(propagator.temporary_impact)
        temp_cost = jnp.sum(diag[None, :] * (jnp.abs(trade_schedule) ** power_exponent))
    impact = path.transient_cost + temp_cost + path.permanent_cost
    inventory = initial_inventory[None, :] + jnp.cumsum(trade_schedule, axis=0)
    durations = time_grid.durations
    risk = risk_aversion * jnp.sum(
        durations * jnp.einsum("ti,ij,tj->t", inventory, covariance, inventory)
    )
    return float(np.asarray(impact + risk))


def _evaluate_open_loop_realized_costs(
    problem: PartialInfoExecutionProblem,
    trade_schedule: Array,
    latent_drift_paths: Array,
    impact_process_noise: Array,
    initial_impact_states: Array,
) -> np.ndarray:
    """Evaluate realized cost of an open-loop schedule on identical noise paths."""

    prop = problem.propagator
    num_steps = problem.time_grid.num_steps
    num_assets = prop.num_assets
    num_comp = prop.num_components
    durations = np.asarray(problem.time_grid.durations, dtype=np.float64)
    amplitudes = np.asarray(prop.amplitudes, dtype=np.float64)
    g0 = np.sum(amplitudes, axis=0)
    decays = np.exp(
        -durations[:, None] * np.asarray(prop.decay_rates, dtype=np.float64)[None, :]
    )
    eta = np.asarray(prop.temporary_impact, dtype=np.float64)
    gamma = np.asarray(prop.permanent_impact, dtype=np.float64)
    cov = np.asarray(problem.covariance, dtype=np.float64)
    term_cov = np.asarray(problem.terminal_covariance, dtype=np.float64)
    q0 = np.asarray(problem.initial_inventory, dtype=np.float64)
    q_term = np.asarray(problem.terminal_inventory, dtype=np.float64)
    targets = np.asarray(problem.target_inventory_path[1:], dtype=np.float64)
    trades = np.asarray(trade_schedule, dtype=np.float64)
    drifts = np.asarray(latent_drift_paths, dtype=np.float64)
    y_noise = np.asarray(impact_process_noise, dtype=np.float64)
    y0_batch = np.asarray(initial_impact_states, dtype=np.float64)

    batch_size = drifts.shape[0]
    totals = np.zeros(batch_size, dtype=np.float64)
    for b in range(batch_size):
        q = q0.copy()
        y = y0_batch[b].reshape((num_comp, num_assets)).copy()
        cost = 0.0
        for t in range(num_steps):
            v_t = trades[t]
            pre_impact = np.sum(np.einsum("kij,kj->ki", amplitudes, y), axis=0)
            cost += float(v_t @ (pre_impact + 0.5 * (g0 @ v_t)))
            cost += float(v_t @ (eta @ v_t))
            q = q + v_t
            err = q - targets[t]
            cost += problem.risk_aversion * durations[t] * float(err @ (cov @ err))
            cost -= durations[t] * float(q @ drifts[b, t])
            y = decays[t, :, None] * (y + v_t[None, :]) + y_noise[b, t].reshape(
                (num_comp, num_assets)
            )
        dq = q - q0
        cost += 0.5 * float(dq @ (gamma @ dq))
        terr = q - q_term
        cost += problem.terminal_penalty_weight * float(terr @ (term_cov @ terr))
        totals[b] = cost
    return totals


def test_obizhaeva_wang_exact_analytic_discrete_optimum() -> None:
    num_steps = 10
    dt = 0.2
    depth = 2.5
    resilience = 1.4
    initial_inventory = 12.0
    grid = TimeGrid(
        jnp.arange(num_steps + 1, dtype=jnp.float64) * dt,
        time_id="ow-uniform",
    )
    ow_model = ObizhaevaWangModel(
        depth=depth,
        resilience=resilience,
        maximum_trade_quantity=100.0,
        model_id="ow-analytic",
    )

    exact_schedule, exact_cost = _analytic_obizhaeva_wang_schedule(
        initial_inventory, num_steps, dt, depth, resilience
    )

    result = solve_transient_execution_control(
        ow_model,
        grid,
        initial_inventory,
        plan=TransientExecutionPlan(
            solver_tolerance=1.0e-11,
            plan_id="ow-dense-qp",
        ),
    )

    assert bool(result.converged)
    assert int(result.solver_status) == int(ConvexProgramStatus.OPTIMAL)
    assert bool(result.manipulation_evidence.manipulation_free)
    assert result.live_trading is False

    trades = np.asarray(result.trade_schedule[:, 0], dtype=np.float64)
    np.testing.assert_allclose(trades, exact_schedule, rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose(trades[0], trades[-1], rtol=0.0, atol=1.0e-10)
    np.testing.assert_allclose(trades[1:-1], trades[1], rtol=0.0, atol=1.0e-10)
    assert abs(trades[0]) > abs(trades[1])
    np.testing.assert_allclose(
        float(result.total_expected_cost), exact_cost, rtol=0.0, atol=1.0e-10
    )
    np.testing.assert_allclose(
        float(result.impact_cost), exact_cost, rtol=0.0, atol=1.0e-10
    )
    np.testing.assert_allclose(
        np.asarray(result.inventory_trajectory[-1]),
        np.zeros((1,), dtype=np.float64),
        atol=1.0e-10,
    )

    ow_path = obizhaeva_wang_path(ow_model, grid, result.trade_schedule[:, 0])
    np.testing.assert_allclose(
        float(result.transient_impact_cost),
        float(ow_path.execution_cost),
        rtol=0.0,
        atol=1.0e-11,
    )


def test_obizhaeva_wang_exact_analytic_discrete_optimum_clarabel_parity() -> None:
    availability = clarabel_availability()
    if not availability.available:
        pytest.skip(availability.reason)
    num_steps = 10
    dt = 0.2
    depth = 2.5
    resilience = 1.4
    initial_inventory = 12.0
    grid = TimeGrid(
        jnp.arange(num_steps + 1, dtype=jnp.float64) * dt,
        time_id="ow-uniform",
    )
    exact_schedule, exact_cost = _analytic_obizhaeva_wang_schedule(
        initial_inventory, num_steps, dt, depth, resilience
    )
    scalar_prop = TransientPropagatorModel(
        jnp.asarray([1.0 / depth], dtype=jnp.float64),
        jnp.asarray([resilience], dtype=jnp.float64),
        model_id="scalar-transient",
    )
    scalar_result = solve_transient_execution_control(
        scalar_prop,
        grid,
        jnp.asarray([initial_inventory], dtype=jnp.float64),
        plan=TransientExecutionPlan(
            solver_backend="clarabel",
            solver_tolerance=1.0e-10,
            plan_id="ow-clarabel",
        ),
    )
    assert bool(scalar_result.converged)
    np.testing.assert_allclose(
        np.asarray(scalar_result.trade_schedule[:, 0], dtype=np.float64),
        exact_schedule,
        rtol=0.0,
        atol=1.0e-7,
    )
    np.testing.assert_allclose(
        float(scalar_result.total_expected_cost), exact_cost, rtol=0.0, atol=1.0e-9
    )


def test_multi_asset_propagator_scan_jit_and_quadratic_identity() -> None:
    grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.6, 1.0, 1.5], dtype=jnp.float64),
        time_id="nonuniform-grid",
    )
    g1 = jnp.asarray([[0.8, 0.25], [0.25, 0.7]], dtype=jnp.float64)
    g2 = jnp.asarray([[0.3, -0.1], [-0.1, 0.4]], dtype=jnp.float64)
    eta = jnp.asarray([[0.2, 0.05], [0.05, 0.15]], dtype=jnp.float64)
    gamma = jnp.asarray([[0.12, 0.04], [0.04, 0.1]], dtype=jnp.float64)
    propagator = MultiAssetTransientPropagator(
        jnp.stack((g1, g2), axis=0),
        jnp.asarray([2.0, 0.5], dtype=jnp.float64),
        temporary_impact=eta,
        permanent_impact=gamma,
        asset_ids=("alpha_asset", "beta_asset"),
        model_id="two-factor-cross",
    )
    trades = jnp.asarray(
        [[-2.0, 0.5], [-1.5, -0.8], [-1.0, 0.2], [-0.5, -0.4]],
        dtype=jnp.float64,
    )

    jitted_path = jax.jit(propagate_multi_asset_impact)(propagator, trades, grid)

    times = np.asarray(grid.times[:-1], dtype=np.float64)
    trades_np = np.asarray(trades, dtype=np.float64)
    expected_transient = 0.0
    g_zero = np.asarray(propagator.kernel(0.0), dtype=np.float64)
    for i in range(grid.num_steps):
        expected_transient += 0.5 * float(trades_np[i] @ (g_zero @ trades_np[i]))
        for j in range(i):
            kernel_ij = np.asarray(
                propagator.kernel(times[i] - times[j]), dtype=np.float64
            )
            expected_transient += float(trades_np[i] @ (kernel_ij @ trades_np[j]))
    expected_temp = float(
        np.sum(np.einsum("ti,ij,tj->t", trades_np, np.asarray(eta), trades_np))
    )
    net = np.sum(trades_np, axis=0)
    expected_perm = 0.5 * float(net @ (np.asarray(gamma) @ net))

    np.testing.assert_allclose(
        float(jitted_path.transient_cost), expected_transient, atol=1.0e-12
    )
    np.testing.assert_allclose(
        float(jitted_path.temporary_cost), expected_temp, atol=1.0e-12
    )
    np.testing.assert_allclose(
        float(jitted_path.permanent_cost), expected_perm, atol=1.0e-12
    )
    np.testing.assert_allclose(
        float(jitted_path.total_impact_cost),
        expected_transient + expected_temp + expected_perm,
        atol=1.0e-12,
    )

    grad_fn = jax.grad(
        lambda v: propagate_multi_asset_impact(propagator, v, grid).total_impact_cost
    )
    grad_val = grad_fn(trades)
    assert bool(jnp.all(jnp.isfinite(grad_val)))
    assert grad_val.shape == trades.shape


def test_multi_asset_manipulation_certificate_psd_and_fail_closed() -> None:
    grid = TimeGrid(jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64), time_id="audit-grid")

    valid_model = MultiAssetTransientPropagator(
        jnp.asarray(
            [
                [[1.0, 0.35], [0.35, 0.9]],
                [[0.4, -0.15], [-0.15, 0.5]],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([1.8, 0.4], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.1, 0.0], [0.0, 0.1]], dtype=jnp.float64),
        model_id="psd-cross",
    )
    valid_ev = diagnose_multi_asset_manipulation(valid_model, grid)
    assert bool(valid_ev.manipulation_free)
    assert int(valid_ev.status) == int(ManipulationCertificateStatus.MANIPULATION_FREE)
    assert float(valid_ev.minimum_eigenvalue) > 0.0
    assert float(valid_ev.symmetry_residual) <= 1.0e-12

    asymmetric_model = MultiAssetTransientPropagator(
        jnp.asarray([[[1.0, 2.5], [-2.5, 1.0]]], dtype=jnp.float64),
        jnp.asarray([0.8], dtype=jnp.float64),
        model_id="asymmetric-cross",
    )
    asym_ev = diagnose_multi_asset_manipulation(asymmetric_model, grid)
    assert not bool(asym_ev.manipulation_free)
    assert int(asym_ev.status) == int(ManipulationCertificateStatus.ASYMMETRIC_KERNEL)
    assert float(asym_ev.symmetry_residual) > 1.0
    assert float(asym_ev.minimum_eigenvalue) < 0.0

    indefinite_model = MultiAssetTransientPropagator(
        jnp.asarray([[[1.0, 1.8], [1.8, 1.0]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        model_id="indefinite-cross",
    )
    indef_ev = diagnose_multi_asset_manipulation(indefinite_model, grid)
    assert not bool(indef_ev.manipulation_free)
    assert int(indef_ev.status) == int(ManipulationCertificateStatus.INDEFINITE_KERNEL)
    assert float(indef_ev.minimum_eigenvalue) < -0.5

    refused = solve_transient_execution_control(
        asymmetric_model,
        grid,
        jnp.asarray([5.0, 2.0], dtype=jnp.float64),
    )
    assert not bool(refused.converged)
    assert not bool(refused.manipulation_evidence.manipulation_free)
    assert int(refused.solver_status) == int(ConvexProgramStatus.INVALID_PROBLEM)
    assert refused.solver_result is None
    assert refused.live_trading is False


def test_multi_asset_cross_impact_bounds_hedging_and_target_tracking() -> None:
    num_steps = 8
    grid = TimeGrid(
        jnp.linspace(0.0, 2.0, num_steps + 1, dtype=jnp.float64),
        time_id="multi-grid",
    )
    cross_prop = MultiAssetTransientPropagator(
        jnp.asarray([[[1.0, 0.55], [0.55, 0.9]]], dtype=jnp.float64),
        jnp.asarray([1.2], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.15, 0.0], [0.0, 0.15]], dtype=jnp.float64),
        permanent_impact=jnp.asarray([[0.05, 0.02], [0.02, 0.05]], dtype=jnp.float64),
        model_id="correlated-two-asset",
    )
    covariance = jnp.asarray([[0.4, 0.32], [0.32, 0.4]], dtype=jnp.float64)
    q0 = jnp.asarray([10.0, 0.0], dtype=jnp.float64)
    q_term = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    plan = TransientExecutionPlan(
        risk_aversion=0.5,
        solver_tolerance=1.0e-10,
        plan_id="cross-hedge",
    )
    physical_law = PhysicalLaw(
        "synthetic_p_law",
        "authored-synthetic-test",
        "two-asset-factors",
        "discrete-grid-filtration",
    )

    hedged = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=plan,
        terminal_inventory=q_term,
        covariance=covariance,
        physical_law=physical_law,
    )
    frozen_second = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=plan,
        terminal_inventory=q_term,
        covariance=covariance,
        trade_lower_bounds=jnp.asarray([-np.inf, 0.0], dtype=jnp.float64),
        trade_upper_bounds=jnp.asarray([np.inf, 0.0], dtype=jnp.float64),
    )

    assert bool(hedged.converged)
    assert bool(frozen_second.converged)
    assert hedged.physical_law_id == "synthetic_p_law"
    assert hedged.live_trading is False
    # Cross-impact + correlation induce dynamic round-trip hedging on asset 1.
    asset1_trades = np.asarray(hedged.trade_schedule[:, 1], dtype=np.float64)
    assert float(np.max(np.abs(asset1_trades))) > 1.0e-2
    np.testing.assert_allclose(float(np.sum(asset1_trades)), 0.0, atol=1.0e-8)
    assert (
        float(hedged.total_expected_cost)
        < float(frozen_second.total_expected_cost) - 1.0e-3
    )

    # Enforce strict box participation bounds and inventory limits.
    bounded = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=plan,
        terminal_inventory=q_term,
        covariance=covariance,
        trade_lower_bounds=jnp.asarray([-1.6, -0.5], dtype=jnp.float64),
        trade_upper_bounds=jnp.asarray([0.2, 0.5], dtype=jnp.float64),
        inventory_lower_bounds=jnp.asarray([0.0, -0.6], dtype=jnp.float64),
        inventory_upper_bounds=jnp.asarray([10.0, 0.6], dtype=jnp.float64),
    )
    assert bool(bounded.converged)
    b_trades = np.asarray(bounded.trade_schedule, dtype=np.float64)
    b_inv = np.asarray(bounded.inventory_trajectory, dtype=np.float64)
    assert float(np.min(b_trades[:, 0])) >= -1.6 - 1.0e-7
    assert float(np.max(b_trades[:, 0])) <= 0.2 + 1.0e-7
    assert float(np.min(b_trades[:, 1])) >= -0.5 - 1.0e-7
    assert float(np.max(b_trades[:, 1])) <= 0.5 + 1.0e-7
    assert float(np.min(b_inv[:, 0])) >= -1.0e-7
    assert float(np.max(b_inv[:, 0])) <= 10.0 + 1.0e-7
    assert float(np.min(b_inv[:, 1])) >= -0.6 - 1.0e-7
    assert float(np.max(b_inv[:, 1])) <= 0.6 + 1.0e-7
    np.testing.assert_allclose(b_inv[-1], np.zeros((2,), dtype=np.float64), atol=1.0e-7)

    # Caller-supplied positive drift slows liquidation and lowers expected cost.
    positive_drift = jnp.full((num_steps, 2), 1.5, dtype=jnp.float64)
    with_drift = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=plan,
        terminal_inventory=q_term,
        covariance=covariance,
        expected_drift=positive_drift,
    )
    assert bool(with_drift.converged)
    assert float(with_drift.drift_gain) > 0.0
    assert float(jnp.mean(with_drift.inventory_trajectory[1:-1, 0])) > float(
        jnp.mean(hedged.inventory_trajectory[1:-1, 0])
    )
    assert float(with_drift.total_expected_cost) < float(hedged.total_expected_cost)

    # Soft dynamic target tracking moves toward the target and tightens with weight.
    target_path = jnp.stack(
        (
            jnp.linspace(10.0, 2.0, num_steps + 1, dtype=jnp.float64),
            jnp.linspace(0.0, 3.0, num_steps + 1, dtype=jnp.float64),
        ),
        axis=-1,
    )
    tracked = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=TransientExecutionPlan(
            risk_aversion=2.0,
            terminal_mode="soft",
            terminal_penalty_weight=15.0,
            solver_tolerance=1.0e-10,
            plan_id="soft-tracking",
        ),
        target_inventory_path=target_path,
        covariance=covariance,
    )
    tight_tracked = solve_transient_execution_control(
        cross_prop,
        grid,
        q0,
        plan=TransientExecutionPlan(
            risk_aversion=2.0,
            terminal_mode="soft",
            terminal_penalty_weight=200.0,
            solver_tolerance=1.0e-10,
            plan_id="tight-soft-tracking",
        ),
        target_inventory_path=target_path,
        covariance=covariance,
    )
    assert bool(tracked.converged)
    assert bool(tight_tracked.converged)
    initial_gap = float(jnp.linalg.norm(q0 - target_path[-1]))
    moderate_gap = float(
        jnp.linalg.norm(tracked.inventory_trajectory[-1] - target_path[-1])
    )
    tight_gap = float(
        jnp.linalg.norm(tight_tracked.inventory_trajectory[-1] - target_path[-1])
    )
    assert tight_gap < moderate_gap < 0.2 * initial_gap
    assert tight_gap < 0.15

    pricing_law = PricingLaw(
        "synthetic_q_law",
        "authored-test",
        "two-asset-factors",
        "discrete-grid-filtration",
        "risk-neutral",
        "cash-account",
        "uncollateralized",
    )
    with pytest.raises(TypeError):
        solve_transient_execution_control(
            cross_prop,
            grid,
            q0,
            physical_law=pricing_law,  # ty: ignore[invalid-argument-type]
        )


def test_power_cone_three_halves_temporary_impact_beats_twap() -> None:
    availability = clarabel_availability()
    if not availability.available:
        pytest.skip(availability.reason)
    num_steps = 8
    grid = TimeGrid(
        jnp.linspace(0.0, 2.0, num_steps + 1, dtype=jnp.float64),
        time_id="power-grid",
    )
    propagator = MultiAssetTransientPropagator(
        jnp.asarray([[[0.7, 0.25], [0.25, 0.65]]], dtype=jnp.float64),
        jnp.asarray([1.3], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.5, 0.0], [0.0, 0.4]], dtype=jnp.float64),
        permanent_impact=jnp.asarray([[0.05, 0.01], [0.01, 0.04]], dtype=jnp.float64),
        model_id="power-law-cross",
    )
    covariance = jnp.asarray([[0.6, 0.35], [0.35, 0.5]], dtype=jnp.float64)
    q0 = jnp.asarray([12.0, 8.0], dtype=jnp.float64)
    q_term = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    lower = jnp.asarray([-3.0, -2.5], dtype=jnp.float64)
    upper = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    power_exponent = 1.5
    risk_aversion = 0.8

    result = solve_transient_execution_control(
        propagator,
        grid,
        q0,
        plan=TransientExecutionPlan(
            risk_aversion=risk_aversion,
            power_exponent=power_exponent,
            solver_backend="auto",
            solver_tolerance=1.0e-8,
            maximum_iterations=300,
            plan_id="power-cone-3-2",
        ),
        terminal_inventory=q_term,
        covariance=covariance,
        trade_lower_bounds=lower,
        trade_upper_bounds=upper,
    )

    assert bool(result.converged)
    assert result.solver_backend == "clarabel"
    assert int(result.solver_status) == int(ConvexProgramStatus.OPTIMAL)
    assert result.solver_result is not None
    assert float(result.solver_result.kkt_residual_norm) < 1.0e-6
    assert result.live_trading is False

    trades = np.asarray(result.trade_schedule, dtype=np.float64)
    assert float(np.min(trades[:, 0])) >= -3.0 - 1.0e-6
    assert float(np.max(trades[:, 0])) <= 1.0 + 1.0e-6
    assert float(np.min(trades[:, 1])) >= -2.5 - 1.0e-6
    assert float(np.max(trades[:, 1])) <= 1.0 + 1.0e-6
    np.testing.assert_allclose(
        np.asarray(result.inventory_trajectory[-1], dtype=np.float64),
        np.zeros((2,), dtype=np.float64),
        atol=1.0e-6,
    )

    expected_temp_cost = float(
        np.sum(np.array([0.5, 0.4])[None, :] * (np.abs(trades) ** power_exponent))
    )
    np.testing.assert_allclose(
        float(result.temporary_impact_cost), expected_temp_cost, rtol=1.0e-9, atol=1.0e-9
    )

    twap = jnp.broadcast_to((q_term - q0)[None, :] / num_steps, (num_steps, 2))
    twap_cost = _evaluate_execution_schedule_cost(
        propagator,
        grid,
        q0,
        twap,
        covariance,
        risk_aversion,
        power_exponent=power_exponent,
    )
    assert float(result.total_expected_cost) < twap_cost - 0.1

    # Verify first-order KKT stationarity on an unconstrained 1-asset 3/2-power problem.
    scalar_prop = MultiAssetTransientPropagator(
        jnp.asarray([[[0.5]]], dtype=jnp.float64),
        jnp.asarray([1.1], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.8]], dtype=jnp.float64),
        model_id="scalar-power",
    )
    unconstrained = solve_transient_execution_control(
        scalar_prop,
        grid,
        jnp.asarray([10.0], dtype=jnp.float64),
        plan=TransientExecutionPlan(
            risk_aversion=0.2,
            power_exponent=1.5,
            solver_tolerance=1.0e-9,
            plan_id="scalar-power-kkt",
        ),
        covariance=jnp.asarray([[0.5]], dtype=jnp.float64),
    )
    assert bool(unconstrained.converged)

    def _scalar_objective(schedule: Array) -> Array:
        path = propagate_multi_asset_impact(scalar_prop, schedule, grid)
        temp = 0.8 * jnp.sum(jnp.abs(schedule) ** 1.5)
        inv = 10.0 + jnp.cumsum(schedule[:, 0])
        risk = 0.2 * 0.5 * jnp.sum(grid.durations * inv * inv)
        return path.transient_cost + temp + risk

    grad = np.asarray(jax.grad(_scalar_objective)(unconstrained.trade_schedule)[:, 0])
    np.testing.assert_allclose(grad, np.mean(grad), rtol=0.0, atol=1.0e-5)

    # Fail-closed validation checks for invalid power-law configurations.
    with pytest.raises(ValueError, match="power_exponent"):
        TransientExecutionPlan(power_exponent=1.0)
    with pytest.raises(ValueError, match="conic optimization"):
        solve_transient_execution_control(
            propagator,
            grid,
            q0,
            plan=TransientExecutionPlan(power_exponent=1.5, solver_backend="dense_qp"),
        )
    nondiag = MultiAssetTransientPropagator(
        jnp.asarray([[[0.7, 0.1], [0.1, 0.7]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.5, 0.1], [0.1, 0.5]], dtype=jnp.float64),
        model_id="nondiag-temp",
    )
    with pytest.raises(ValueError, match="diagonal temporary_impact"):
        solve_transient_execution_control(
            nondiag,
            grid,
            q0,
            plan=TransientExecutionPlan(power_exponent=1.5),
        )


def test_partial_info_lqg_matches_deterministic_qp_in_noiseless_limit() -> None:
    num_steps = 6
    dt = 0.25
    grid = TimeGrid(
        jnp.arange(num_steps + 1, dtype=jnp.float64) * dt,
        time_id="lqg-det-grid",
    )
    propagator = MultiAssetTransientPropagator(
        jnp.asarray(
            [
                [[0.6, 0.2], [0.2, 0.5]],
                [[0.25, -0.05], [-0.05, 0.3]],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([1.6, 0.45], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.2, 0.03], [0.03, 0.18]], dtype=jnp.float64),
        permanent_impact=jnp.asarray([[0.08, 0.02], [0.02, 0.07]], dtype=jnp.float64),
        model_id="lqg-det-prop",
    )
    q0 = jnp.asarray([8.0, -4.0], dtype=jnp.float64)
    q_term = jnp.asarray([1.0, 0.5], dtype=jnp.float64)
    covariance = jnp.asarray([[0.5, 0.15], [0.15, 0.4]], dtype=jnp.float64)
    phi = jnp.asarray([[0.85, 0.05], [0.0, 0.8]], dtype=jnp.float64)
    bias = jnp.asarray([0.1, -0.05], dtype=jnp.float64)
    mu0 = jnp.asarray([0.9, -0.6], dtype=jnp.float64)
    risk_aversion = 0.7
    term_weight = 12.0

    # Generate deterministic AR(1) drift trajectory for QP reference.
    drift_list = []
    mu = mu0
    for _ in range(num_steps):
        drift_list.append(mu)
        mu = phi @ mu + bias
    expected_drift = jnp.stack(drift_list, axis=0)

    qp_result = solve_transient_execution_control(
        propagator,
        grid,
        q0,
        plan=TransientExecutionPlan(
            risk_aversion=risk_aversion,
            terminal_mode="soft",
            terminal_penalty_weight=term_weight,
            solver_tolerance=1.0e-12,
            plan_id="det-soft-qp",
        ),
        terminal_inventory=q_term,
        expected_drift=expected_drift,
        covariance=covariance,
    )

    lqg_problem = PartialInfoExecutionProblem(
        propagator,
        grid,
        q0,
        covariance,
        risk_aversion,
        phi,
        jnp.zeros((2, 2), dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        0.5 * jnp.eye(2, dtype=jnp.float64),
        mu0,
        jnp.zeros((2, 2), dtype=jnp.float64),
        terminal_inventory=q_term,
        terminal_penalty_weight=term_weight,
        drift_bias=bias,
        problem_id="lqg-det-match",
    )
    lqg_result = solve_partial_info_execution_control(lqg_problem)

    assert bool(qp_result.converged)
    assert bool(lqg_result.valid)
    assert int(lqg_result.status) == int(CentralizedLQGStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(lqg_result.expected_trade_schedule, dtype=np.float64),
        np.asarray(qp_result.trade_schedule, dtype=np.float64),
        rtol=0.0,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        float(lqg_result.expected_execution_cost),
        float(qp_result.total_expected_cost),
        rtol=0.0,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        float(lqg_result.estimation_cost_premium), 0.0, atol=1.0e-10
    )

    zero_obs = jnp.zeros((num_steps, 2), dtype=jnp.float64)
    zero_proc = jnp.zeros(
        (num_steps, lqg_problem.lqg_problem.process_noise_size), dtype=jnp.float64
    )
    rollout = rollout_partial_info_execution(lqg_problem, lqg_result, zero_obs, zero_proc)
    np.testing.assert_allclose(
        float(rollout.total_realized_cost),
        float(lqg_result.expected_execution_cost),
        rtol=0.0,
        atol=1.0e-11,
    )


def test_partial_info_lqg_kalman_filter_and_belief_policy_beats_twap() -> None:
    num_steps = 10
    dt = 0.2
    grid = TimeGrid(
        jnp.arange(num_steps + 1, dtype=jnp.float64) * dt,
        time_id="lqg-stoch-grid",
    )
    propagator = MultiAssetTransientPropagator(
        jnp.asarray([[[0.35, 0.1], [0.1, 0.3]]], dtype=jnp.float64),
        jnp.asarray([1.5], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.12, 0.0], [0.0, 0.12]], dtype=jnp.float64),
        permanent_impact=jnp.asarray([[0.03, 0.01], [0.01, 0.03]], dtype=jnp.float64),
        model_id="lqg-stoch-prop",
    )
    q0 = jnp.asarray([10.0, 6.0], dtype=jnp.float64)
    q_term = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    covariance = jnp.asarray([[0.45, 0.15], [0.15, 0.4]], dtype=jnp.float64)
    phi = jnp.asarray([[0.92, 0.0], [0.0, 0.9]], dtype=jnp.float64)
    q_mu = jnp.asarray([[1.8, 0.3], [0.3, 1.5]], dtype=jnp.float64)
    q_y = jnp.asarray([[0.05, 0.01], [0.01, 0.05]], dtype=jnp.float64)
    h_mu = jnp.eye(2, dtype=jnp.float64)
    v_mu_tight = jnp.asarray([[0.15, 0.0], [0.0, 0.15]], dtype=jnp.float64)
    v_mu_noisy = jnp.asarray([[8.0, 0.0], [0.0, 8.0]], dtype=jnp.float64)
    v_y = jnp.asarray([[0.08, 0.0], [0.0, 0.08]], dtype=jnp.float64)
    mu0_mean = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    mu0_cov = jnp.asarray([[2.5, 0.4], [0.4, 2.2]], dtype=jnp.float64)
    y0_cov = jnp.asarray([[0.04, 0.0], [0.0, 0.04]], dtype=jnp.float64)
    risk_aversion = 0.5
    term_weight = 15.0

    problem = PartialInfoExecutionProblem(
        propagator,
        grid,
        q0,
        covariance,
        risk_aversion,
        phi,
        q_mu,
        h_mu,
        v_mu_tight,
        mu0_mean,
        mu0_cov,
        terminal_inventory=q_term,
        terminal_penalty_weight=term_weight,
        impact_process_covariance=q_y,
        impact_observation_covariance=v_y,
        initial_impact_covariance=y0_cov,
        problem_id="lqg-joint-filtering",
    )
    noisy_problem = PartialInfoExecutionProblem(
        propagator,
        grid,
        q0,
        covariance,
        risk_aversion,
        phi,
        q_mu,
        h_mu,
        v_mu_noisy,
        mu0_mean,
        mu0_cov,
        terminal_inventory=q_term,
        terminal_penalty_weight=term_weight,
        impact_process_covariance=q_y,
        impact_observation_covariance=v_y,
        initial_impact_covariance=y0_cov,
        problem_id="lqg-high-noise",
    )

    result = solve_partial_info_execution_control(problem)
    noisy_result = solve_partial_info_execution_control(noisy_problem)

    assert bool(result.valid)
    assert bool(result.lqg_result.valid)
    assert int(result.status) == int(CentralizedLQGStatus.SUCCESS)
    assert result.live_trading is False
    assert bool(result.lqg_result.innovation_positive_definite)
    assert bool(result.lqg_result.covariance_positive_semidefinite)
    assert bool(result.lqg_result.covariance_symmetric)

    # Kalman posterior drift covariance is strictly tighter than prior prediction.
    pred_drift_cov = np.asarray(result.predicted_covariances[:, 4:, 4:], dtype=np.float64)
    post_drift_cov = np.asarray(result.posterior_covariances[:, 4:, 4:], dtype=np.float64)
    for step in range(num_steps):
        assert float(np.min(np.linalg.eigvalsh(post_drift_cov[step]))) > 0.0
        assert float(np.trace(post_drift_cov[step])) < float(
            np.trace(pred_drift_cov[step])
        )

    # More informative observations strictly reduce optimal expected execution cost.
    assert (
        float(result.expected_execution_cost)
        < float(noisy_result.expected_execution_cost) - 1.0
    )

    # Exact LQG separation principle: estimation_cost_premium >= 0 ALWAYS and equals
    # partial-info expected cost minus full-info stochastic expected cost.
    assert float(result.estimation_cost_premium) > 0.0
    assert float(noisy_result.estimation_cost_premium) > float(
        result.estimation_cost_premium
    )
    assert result.trade_emission is False
    for prob_i, res_i in ((problem, result), (noisy_problem, noisy_result)):
        lqg = prob_i.lqg_problem
        det_val = res_i.lqg_result.deterministic_result.value
        s_mats = det_val.matrices
        m0 = lqg.initial_belief.mean
        p0 = lqg.initial_belief.covariance
        det_j0 = (
            0.5 * float(m0 @ (s_mats[0] @ m0))
            + float(det_val.linear[0] @ m0)
            + float(det_val.constants[0])
        )
        full_info_lqg = (
            det_j0
            + 0.5 * float(jnp.trace(s_mats[0] @ p0))
            + 0.5
            * float(
                jnp.sum(jnp.einsum("tij,tji->t", s_mats[1:], lqg.process_covariances))
            )
        )
        full_info_exec = full_info_lqg - float(res_i.cost_offset)
        np.testing.assert_allclose(
            float(res_i.estimation_cost_premium),
            float(res_i.expected_execution_cost) - full_info_exec,
            rtol=1.0e-10,
            atol=1.0e-10,
        )

    # Pure-JAX batched Monte Carlo rollout using modern jax.random.key.
    batch_size = 512
    key = jax.random.key(20261203)
    k_init, k_obs, k_proc = jax.random.split(key, 3)

    init_mean = problem.lqg_problem.initial_belief.mean
    chol_y0 = jnp.linalg.cholesky(y0_cov)
    chol_mu0 = jnp.linalg.cholesky(mu0_cov)
    z_y0 = jax.random.normal(k_init, (batch_size, 2), dtype=jnp.float64) @ chol_y0.T
    k_mu0, _ = jax.random.split(k_init)
    z_mu0 = jax.random.normal(k_mu0, (batch_size, 2), dtype=jnp.float64) @ chol_mu0.T
    initial_states = jnp.concatenate(
        (
            jnp.broadcast_to(q0[None, :], (batch_size, 2)),
            z_y0,
            mu0_mean[None, :] + z_mu0,
        ),
        axis=-1,
    )

    obs_cov = problem.lqg_problem.measurement_covariances[0]
    chol_obs = jnp.linalg.cholesky(obs_cov)
    obs_noise = (
        jax.random.normal(
            k_obs, (batch_size, num_steps, obs_cov.shape[0]), dtype=jnp.float64
        )
        @ chol_obs.T
    )

    proc_cov = problem.lqg_problem.process_noise_covariances[0]
    chol_proc = jnp.linalg.cholesky(proc_cov)
    proc_noise = (
        jax.random.normal(
            k_proc, (batch_size, num_steps, proc_cov.shape[0]), dtype=jnp.float64
        )
        @ chol_proc.T
    )

    jitted_rollout = jax.jit(rollout_partial_info_execution)
    rollout = jitted_rollout(
        problem,
        result,
        obs_noise,
        proc_noise,
        initial_state=initial_states,
    )
    assert rollout.live_trading is False
    assert rollout.trade_schedule.shape == (batch_size, num_steps, 2)
    assert rollout.filtered_drift_trajectory.shape == (batch_size, num_steps, 2)

    # Check BeliefFeedbackPolicy.action agrees exactly with step-0 rollout action.
    step0_post_mean = rollout.posterior_means[0, 0]
    step0_belief = GaussianBelief(
        step0_post_mean,
        result.posterior_covariances[0],
        belief_id=problem.lqg_problem.initial_belief.belief_id,
    )
    step0_context = DiscreteStepContext(grid.times[0], grid.times[1], 0)
    policy_action = result.policy.action(step0_context, step0_belief)
    np.testing.assert_allclose(
        np.asarray(policy_action, dtype=np.float64),
        np.asarray(rollout.trade_schedule[0, 0], dtype=np.float64),
        atol=1.0e-12,
    )

    # Realized sample mean agrees with exact analytic expected_execution_cost.
    lqg_realized = np.asarray(rollout.total_realized_cost, dtype=np.float64)
    lqg_mean = float(np.mean(lqg_realized))
    lqg_se = float(np.std(lqg_realized, ddof=1) / np.sqrt(batch_size))
    assert abs(lqg_mean - float(result.expected_execution_cost)) < 4.0 * lqg_se

    # BeliefFeedbackPolicy achieves strictly lower realized cost than naive TWAP.
    twap_schedule = jnp.broadcast_to((q_term - q0)[None, :] / num_steps, (num_steps, 2))
    twap_realized = _evaluate_open_loop_realized_costs(
        problem,
        twap_schedule,
        rollout.latent_drift_trajectory,
        proc_noise[:, :, :2],
        initial_states[:, 2:4],
    )
    twap_mean = float(np.mean(twap_realized))
    improvement = twap_mean - lqg_mean
    paired_se = float(np.std(twap_realized - lqg_realized, ddof=1) / np.sqrt(batch_size))
    assert improvement > 0.0
    assert improvement > 5.0 * paired_se
    assert init_mean.shape == (6,)


def test_fail_closed_validation_and_infeasibility_boundaries() -> None:
    grid = TimeGrid(jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64), time_id="bounds-grid")
    ow_tight = ObizhaevaWangModel(
        depth=2.0,
        resilience=1.0,
        maximum_trade_quantity=1.0,
        model_id="ow-tight",
    )
    # Four steps with |v_t| <= 1.0 cannot liquidate Q = 10.0; solver fails closed.
    infeasible = solve_transient_execution_control(ow_tight, grid, 10.0)
    assert not bool(infeasible.converged)
    assert infeasible.live_trading is False

    # Terminal inventory contradicting hard inventory bounds raises ValueError.
    with pytest.raises(ValueError, match="terminal_inventory violates inventory bounds"):
        solve_transient_execution_control(
            ow_tight,
            grid,
            2.0,
            terminal_inventory=0.0,
            inventory_lower_bounds=0.5,
        )

    asym_prop = MultiAssetTransientPropagator(
        jnp.asarray([[[1.0, 0.9], [-0.9, 1.0]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        model_id="asym-lqg",
    )
    with pytest.raises(ValueError, match="symmetric"):
        PartialInfoExecutionProblem(
            asym_prop,
            grid,
            jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
            0.5,
            0.9 * jnp.eye(2, dtype=jnp.float64),
            0.1 * jnp.eye(2, dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
            0.2 * jnp.eye(2, dtype=jnp.float64),
            jnp.zeros((2,), dtype=jnp.float64),
            0.5 * jnp.eye(2, dtype=jnp.float64),
        )

    valid_prop = MultiAssetTransientPropagator(
        jnp.asarray([[[0.5]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        model_id="valid-lqg-1d",
    )
    pricing_law = PricingLaw(
        "synthetic_q_law",
        "authored-test",
        "one-asset",
        "discrete-grid",
        "risk-neutral",
        "cash",
        "uncollateralized",
    )
    with pytest.raises(TypeError):
        PartialInfoExecutionProblem(
            valid_prop,
            grid,
            1.0,
            1.0,
            0.5,
            0.9,
            0.1,
            1.0,
            0.2,
            0.0,
            0.5,
            physical_law=pricing_law,  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="strictly positive"):
        PartialInfoExecutionProblem(
            valid_prop,
            grid,
            1.0,
            1.0,
            0.0,
            0.9,
            0.1,
            1.0,
            0.2,
            0.0,
            0.5,
        )


def test_almgren_chriss_large_kappa_horizon_avoids_sinh_overflow() -> None:
    grid = TimeGrid(jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64), time_id="ac-large")
    # kappa * T = sqrt(1e6 * 1.0 / 1.0) * 2.0 = 2000 >> 710 (float64 sinh overflow limit).
    model = AlmgrenChrissModel(
        volatility=1.0,
        risk_aversion=1.0e6,
        temporary_impact=1.0,
        permanent_impact=0.05,
        model_id="ac-extreme-kappa",
    )
    qty = jnp.asarray(10.0, dtype=jnp.float64)
    schedule = jax.jit(lambda q: solve_almgren_chriss_schedule(model, grid, q))(qty)
    assert bool(jnp.all(jnp.isfinite(schedule.inventory)))
    assert bool(jnp.all(jnp.isfinite(schedule.trading_rates)))
    assert bool(jnp.isfinite(schedule.objective))
    np.testing.assert_allclose(float(schedule.inventory[0]), 10.0, atol=1.0e-12)
    np.testing.assert_allclose(float(schedule.inventory[-1]), 0.0, atol=1.0e-12)
    assert bool(jnp.all(schedule.inventory >= 0.0))
    assert bool(jnp.all(jnp.diff(schedule.inventory) <= 0.0))
    assert float(schedule.conservation_residual) < 1.0e-11
    grad_obj = jax.grad(
        lambda q: solve_almgren_chriss_schedule(model, grid, q).objective
    )(qty)
    assert bool(jnp.isfinite(grad_obj))


@pytest.mark.strict_jax
def test_queue_reactive_model_jit_compatible_and_zero_queue_vjp_finite() -> None:
    model = QueueReactiveModel(
        jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        jnp.asarray([[0.5, -0.5], [-0.25, 0.25]], dtype=jnp.float64),
        jnp.asarray([[0.3], [-0.2]], dtype=jnp.float64),
        jnp.asarray([[-1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64),
        model_id="queue-jit",
    )
    q_zero = jnp.asarray([0.0, 0.0], dtype=jnp.float64)
    action = jnp.asarray([0.1], dtype=jnp.float64)

    jitted_int = jax.jit(lambda m, q, a: m.intensities(q, a))
    vals_zero = jitted_int(model, q_zero, action)
    assert bool(jnp.all(jnp.isfinite(vals_zero)))
    assert vals_zero.dtype == jnp.float64

    # Reverse-mode VJP at zero total queue must be finite (no 0/0 NaN).
    grad_q = jax.jit(jax.grad(lambda q: jnp.sum(model.intensities(q, action))))(q_zero)
    assert bool(jnp.all(jnp.isfinite(grad_q)))
    np.testing.assert_allclose(np.asarray(grad_q), np.zeros((2,)), atol=1.0e-12)

    jitted_apply = jax.jit(lambda m, q, c: m.apply_channel(q, c))
    next_q = jitted_apply(
        model,
        jnp.asarray([0.0, 2.0], dtype=jnp.float64),
        jnp.asarray(0, dtype=jnp.int32),
    )
    np.testing.assert_array_equal(next_q, jnp.asarray([0.0, 2.0], dtype=jnp.float64))

    evidence = jax.jit(diagnose_queue_intensities)(
        model,
        jnp.asarray([[2.0, 1.0], [0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.1], [-0.1]], dtype=jnp.float64),
    )
    assert bool(evidence.passed)

    jump_proc = queue_reactive_jump_process(model, process_id="queue-jump-jit")
    rate_val = jax.jit(jump_proc.intensity_fn)(
        jnp.asarray(0.0, dtype=jnp.float64),
        q_zero,
        (action, None),
    )
    assert bool(jnp.all(jnp.isfinite(rate_val)))
    jumped_q = jax.jit(jump_proc.jump_fn)(
        jnp.asarray([0.0, 2.0], dtype=jnp.float64),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float64),
        (action, None),
    )
    np.testing.assert_array_equal(jumped_q, jnp.asarray([0.0, 2.0], dtype=jnp.float64))


def test_queue_reactive_model_unifies_mixed_input_dtypes() -> None:
    model = QueueReactiveModel(
        jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        jnp.asarray([[0.5, -0.5], [-0.25, 0.25]], dtype=jnp.float64),
        jnp.asarray([[0.3], [-0.2]], dtype=jnp.float64),
        jnp.asarray([[-1.0, 0.0], [0.0, -1.0]], dtype=jnp.float64),
        model_id="queue-mixed-dtype",
    )
    q_f32 = jnp.asarray([0.0, 0.0], dtype=jnp.float32)
    action_f64 = jnp.asarray([0.1], dtype=jnp.float64)
    vals = jax.jit(lambda m, q, a: m.intensities(q, a))(model, q_f32, action_f64)
    assert bool(jnp.all(jnp.isfinite(vals)))
    assert vals.dtype == jnp.float64


def test_transient_execution_nonfinite_primal_fails_closed_without_crashing() -> None:
    grid = TimeGrid(jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64), time_id="nan-grid")
    prop = MultiAssetTransientPropagator(
        jnp.asarray([[[0.5]]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.1]], dtype=jnp.float64),
        model_id="nan-primal-prop",
    )
    plan = TransientExecutionPlan(plan_id="nan-primal-plan")
    ev = diagnose_multi_asset_manipulation(prop, grid)
    dtype = jnp.dtype(jnp.float64)
    base = solve_transient_execution_control(prop, grid, 5.0, plan=plan)
    assert base.solver_result is not None
    nan_primal = jnp.full((grid.num_steps,), jnp.nan, dtype=dtype)
    # Inject a NaN primal with failed status to verify FailurePolicy("status") never crashes.
    failed_solve = eqx.tree_at(
        lambda r: (r.primal, r.valid, r.status),
        base.solver_result,
        (
            nan_primal,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(int(ConvexProgramStatus.NUMERICAL_FAILURE), dtype=jnp.int32),
        ),
    )
    result = _finalize_execution_result(
        prop,
        grid,
        failed_solve,
        jnp.asarray([5.0], dtype=dtype),
        jnp.asarray([0.0], dtype=dtype),
        jnp.zeros((grid.num_steps + 1, 1), dtype=dtype),
        jnp.zeros((grid.num_steps, 1), dtype=dtype),
        jnp.eye(1, dtype=dtype),
        None,
        ev,
        plan,
        False,
        jnp.diag(prop.temporary_impact),
        "dense_qp",
        None,
        dtype,
    )
    assert not bool(result.converged)
    assert result.live_trading is False
    assert result.trade_emission is False
    assert bool(jnp.isnan(result.total_expected_cost))
    assert bool(jnp.all(jnp.isnan(result.inventory_trajectory)))
