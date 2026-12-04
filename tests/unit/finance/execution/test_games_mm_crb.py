#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.control.games._information import (
    CommonInformationBayesEvidence,
    GaussianBelief,
)
from phydrax.control.games._multiplicative_lq import (
    FiniteHorizonMultiplicativeLQFeedbackNashResult,
)
from phydrax.dynamics import TimeGrid
from phydrax.finance.core import PhysicalLaw, PricingLaw
from phydrax.finance.execution._asymmetric_mm import (
    BayesianMarketMakingProblem,
    GreekHedgeBandSpec,
    GreekTensorMarketMakingProblem,
    solve_bayesian_market_making,
    solve_greek_tensor_market_making,
    TwoDealerCompetitionSpec,
)
from phydrax.finance.execution._crowding_crb import (
    CrowdingEquilibriumMode,
    MultiDeskCrowdingProblem,
    solve_crb_vs_crowding_equilibrium,
)
from phydrax.finance.execution._market_making import (
    AvellanedaStoikovPlan,
    GLFTPlan,
    solve_avellaneda_stoikov_reference,
    solve_glft_reference,
)


def _physical_law() -> PhysicalLaw:
    return PhysicalLaw(
        "synthetic-p-law",
        "authored-synthetic-test-fixture",
        "factor-layout-1",
        "filtration-1",
    )


def _pricing_law() -> PricingLaw:
    return PricingLaw(
        "synthetic-q-law",
        "authored-synthetic-test-fixture",
        "factor-layout-1",
        "filtration-1",
        "risk-neutral",
        "money-market",
        "uncollateralized",
    )


def test_bayesian_market_making_widens_spreads_monotonically_with_informed_probability() -> (
    None
):
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64),
        time_id="bayesian-mm-grid",
    )
    spread_grid = jnp.linspace(0.4, 2.0, 33, dtype=jnp.float64)
    prior_belief = GaussianBelief(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([[0.04]], dtype=jnp.float64),
        belief_id="drift-prior-1d",
    )

    priors = (0.0, 0.25, 0.5, 0.75, 1.0)
    initial_spreads: list[float] = []
    results = []
    for prior in priors:
        problem = BayesianMarketMakingProblem(
            time_grid,
            spread_grid,
            initial_informed_probability=prior,
            uninformed_signal_probability=0.2,
            informed_signal_probability=0.8,
            adverse_selection_cost=0.8,
            risk_aversion=0.1,
            volatility=0.2,
            arrival_scale=5.0,
            arrival_decay=1.5,
            initial_drift_belief=prior_belief,
            drift_observation_noise=0.5,
            physical_law=_physical_law(),
            problem_id=f"bayesian-mm-prior-{prior}",
        )
        result = solve_bayesian_market_making(problem)
        results.append(result)
        assert bool(result.valid)
        assert bool(result.game_result.valid)
        assert isinstance(result.bayes_evidence, CommonInformationBayesEvidence)
        assert bool(jnp.all(result.bayes_evidence.common_belief_consistent))
        assert float(jnp.max(result.bayes_evidence.common_belief_residuals)) < 1.0e-12
        assert float(jnp.max(result.bayes_evidence.normalization_residuals)) < 1.0e-12
        assert result.candidate_evaluation_only is True
        assert result.live_trading is False
        assert result.trade_emission is False
        assert result.physical_law_id == "synthetic-p-law"
        initial_spreads.append(float(result.initial_stage_half_spread))

    # Spread widens strictly monotonically from prior=0 to prior=1.
    for left, right in zip(initial_spreads[:-1], initial_spreads[1:], strict=True):
        assert right > left

    # Along the interior prior=0.5 posterior lattice, more aggressive fills imply
    # higher informed belief and monotonically nondecreasing equilibrium spreads.
    interior = results[2]
    for stage in range(1, time_grid.num_steps):
        reachable_posteriors = np.asarray(
            interior.posterior_informed_probabilities[stage, : stage + 1]
        )
        reachable_spreads = np.asarray(
            interior.equilibrium_half_spreads[stage, : stage + 1]
        )
        reachable_widening = np.asarray(
            interior.adverse_selection_spread_widening[stage, : stage + 1]
        )
        assert np.all(np.diff(reachable_posteriors) > 0.0)
        assert np.all(np.diff(reachable_spreads) >= 0.0)
        assert reachable_spreads[-1] > reachable_spreads[0]
        assert np.all(reachable_widening >= 0.0)

    # Kalman GaussianBelief variance contracts strictly across quoting stages.
    variances = [
        float(belief.covariance[0, 0]) for belief in interior.posterior_drift_beliefs
    ]
    assert len(variances) == time_grid.num_times
    assert all(
        right < left for left, right in zip(variances[:-1], variances[1:], strict=True)
    )


def test_bayesian_market_making_rejects_pricing_law_and_invalid_selector() -> None:
    time_grid = TimeGrid(jnp.asarray([0.0, 1.0], dtype=jnp.float64), time_id="mm-1")
    spread_grid = jnp.asarray([0.5, 1.0], dtype=jnp.float64)

    with pytest.raises(TypeError):
        BayesianMarketMakingProblem(
            time_grid,
            spread_grid,
            initial_informed_probability=0.5,
            adverse_selection_cost=0.5,
            # ty: ignore[invalid-argument-type]
            physical_law=_pricing_law(),
        )

    with pytest.raises(ValueError, match="tie_break"):
        BayesianMarketMakingProblem(
            time_grid,
            spread_grid,
            initial_informed_probability=0.5,
            adverse_selection_cost=0.5,
            # ty: ignore[invalid-argument-type]
            tie_break="invalid",
        )


def test_greek_tensor_single_asset_recovers_avellaneda_stoikov_and_glft_exact_limits() -> (
    None
):
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64),
        time_id="single-asset-limit",
    )
    inv_grid = jnp.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=jnp.float64)
    gamma = 0.15
    sigma = 0.25
    arrival_scale = 4.0
    arrival_decay = 1.4

    as_ref = solve_avellaneda_stoikov_reference(
        AvellanedaStoikovPlan(
            risk_aversion=gamma,
            volatility=sigma,
            arrival_scale=arrival_scale,
            arrival_decay=arrival_decay,
            inventory_bound=2.5,
            plan_id="as-limit-ref",
        ),
        time_grid,
        inv_grid,
    )
    as_greek_problem = GreekTensorMarketMakingProblem(
        time_grid,
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([[sigma * sigma]], dtype=jnp.float64),
        inv_grid[:, None],
        risk_aversion=gamma,
        arrival_scale=arrival_scale,
        arrival_decay=arrival_decay,
        adverse_selection_widening=0.0,
        model="avellaneda_stoikov",
        greek_names=("delta",),
        instrument_ids=("asset_0",),
        problem_id="greek-as-limit",
    )
    as_greek = solve_greek_tensor_market_making(as_greek_problem)
    assert bool(as_greek.valid)
    assert bool(as_greek.admissible)
    np.testing.assert_allclose(
        as_greek.reservation_price_adjustments[..., 0],
        as_ref.reservation_price_adjustment,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        as_greek.bid_offsets[..., 0], as_ref.bid_offsets, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        as_greek.ask_offsets[..., 0], as_ref.ask_offsets, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        as_greek.bid_intensities[..., 0],
        as_ref.bid_intensities,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    glft_ref = solve_glft_reference(
        GLFTPlan(
            risk_aversion=gamma,
            volatility=sigma,
            arrival_scale=arrival_scale,
            arrival_decay=arrival_decay,
            inventory_bound=2.5,
            benchmark_tolerance=1.0e-6,
            plan_id="glft-limit-ref",
        ),
        time_grid,
        inv_grid,
    )
    glft_greek_problem = GreekTensorMarketMakingProblem(
        time_grid,
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([[sigma * sigma]], dtype=jnp.float64),
        inv_grid[:, None],
        risk_aversion=gamma,
        arrival_scale=arrival_scale,
        arrival_decay=arrival_decay,
        adverse_selection_widening=0.0,
        model="glft",
        greek_names=("delta",),
        instrument_ids=("asset_0",),
        problem_id="greek-glft-limit",
    )
    glft_greek = solve_greek_tensor_market_making(glft_greek_problem)
    assert bool(glft_greek.valid)
    np.testing.assert_allclose(
        glft_greek.reservation_price_adjustments[..., 0],
        glft_ref.reservation_price_adjustment,
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        glft_greek.bid_offsets[..., 0], glft_ref.bid_offsets, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        glft_greek.ask_offsets[..., 0], glft_ref.ask_offsets, rtol=1.0e-12, atol=1.0e-12
    )


def test_greek_tensor_multi_asset_cross_greek_correlation_skews_hedged_quotes() -> None:
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64),
        time_id="multi-greek-grid",
    )
    # 4 Greeks (Delta, Gamma, Vega, Vanna) across 2 instruments (underlying + option).
    sensitivities = jnp.asarray(
        [
            [1.0, 0.6],  # Delta
            [0.0, 0.25],  # Gamma
            [0.0, 0.8],  # Vega
            [0.0, 0.15],  # Vanna
        ],
        dtype=jnp.float64,
    )
    # Correlated Greek risk covariance (Delta-Vega spot-vol correlation = -0.3).
    cov_pos = jnp.asarray(
        [
            [0.04, 0.002, 0.012, 0.001],
            [0.002, 0.02, 0.004, 0.002],
            [0.012, 0.004, 0.05, 0.003],
            [0.001, 0.002, 0.003, 0.01],
        ],
        dtype=jnp.float64,
    )
    # Hold +2.0 units of instrument 0 and 0.0 units of instrument 1.
    inventory = jnp.asarray([2.0, 0.0], dtype=jnp.float64)

    for model in ("avellaneda_stoikov", "glft"):
        problem = GreekTensorMarketMakingProblem(
            time_grid,
            sensitivities,
            cov_pos,
            inventory,
            risk_aversion=0.2,
            arrival_scale=jnp.asarray([5.0, 4.0], dtype=jnp.float64),
            arrival_decay=jnp.asarray([1.5, 1.3], dtype=jnp.float64),
            model=model,
            greek_names=("delta", "gamma", "vega", "vanna"),
            instrument_ids=("underlying", "option_strike_a"),
            problem_id=f"multi-greek-{model}",
        )
        result = solve_greek_tensor_market_making(problem)
        assert bool(result.valid)
        assert result.portfolio_greeks.shape == (4,)
        expected_var = float(result.portfolio_greeks @ cov_pos @ result.portfolio_greeks)
        np.testing.assert_allclose(
            result.portfolio_risk_variance, expected_var, rtol=1.0e-12
        )
        # Positive cross-risk Omega_{01} > 0 causes instrument 1 (zero inventory!)
        # to skew reservation price downward so ask tightens to sell cross-hedge.
        assert float(result.inventory_risk_matrix[0, 1]) > 0.0
        assert float(result.reservation_price_adjustments[0, 0]) < 0.0
        assert float(result.reservation_price_adjustments[0, 1]) < 0.0
        assert float(result.bid_offsets[0, 1]) > float(result.ask_offsets[0, 1])

    # Flipping instrument 1's sensitivity sign flips the cross-hedging skew direction.
    neg_sens = sensitivities.at[:, 1].set(-sensitivities[:, 1])
    neg_result = solve_greek_tensor_market_making(
        GreekTensorMarketMakingProblem(
            time_grid,
            neg_sens,
            cov_pos,
            inventory,
            risk_aversion=0.2,
            arrival_scale=jnp.asarray([5.0, 4.0], dtype=jnp.float64),
            arrival_decay=jnp.asarray([1.5, 1.3], dtype=jnp.float64),
            model="avellaneda_stoikov",
            problem_id="multi-greek-neg-corr",
        )
    )
    assert float(neg_result.inventory_risk_matrix[0, 1]) < 0.0
    assert float(neg_result.reservation_price_adjustments[0, 1]) > 0.0
    assert float(neg_result.bid_offsets[0, 1]) < float(neg_result.ask_offsets[0, 1])


def test_greek_tensor_coupled_impulse_qvi_and_two_dealer_hjb_converge() -> None:
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.1, 0.2], dtype=jnp.float64),
        time_id="coupled-mm-grid",
    )
    sensitivities = jnp.asarray([[1.0, 0.5], [0.0, 0.4]], dtype=jnp.float64)
    cov = jnp.asarray([[0.09, 0.015], [0.015, 0.04]], dtype=jnp.float64)
    inventory = jnp.asarray([1.0, -0.5], dtype=jnp.float64)

    tight_cost_spec = GreekHedgeBandSpec(
        exposure_bound=1.0,
        num_exposure_points=11,
        num_time_steps=8,
        fixed_hedge_cost=0.05,
        proportional_hedge_cost=0.01,
        terminal_penalty=1.0,
        exposure_diffusion_scale=0.1,
        impulse_targets=jnp.asarray([0.0], dtype=jnp.float64),
        spec_id="hedge-band-low-cost",
    )
    high_cost_spec = GreekHedgeBandSpec(
        exposure_bound=1.0,
        num_exposure_points=11,
        num_time_steps=8,
        fixed_hedge_cost=0.20,
        proportional_hedge_cost=0.01,
        terminal_penalty=1.0,
        exposure_diffusion_scale=0.1,
        impulse_targets=jnp.asarray([0.0], dtype=jnp.float64),
        spec_id="hedge-band-high-cost",
    )
    dealer_quotes = (
        jnp.asarray([0.4, 0.65, 0.9, 1.2], dtype=jnp.float64),
        jnp.asarray([0.4, 0.65, 0.9, 1.2], dtype=jnp.float64),
    )
    comp_spec = TwoDealerCompetitionSpec(
        dealer_quotes,
        inventory_bound=1.0,
        num_inventory_points=7,
        num_time_steps=4,
        competition_intensity=2.0,
        inventory_diffusion=0.05,
        inventory_mean_reversion=0.05,
        terminal_penalty=0.25,
        update="gauss_seidel",
        maximum_iterations=20,
        spec_id="two-dealer-competitive",
    )
    monopoly_spec = TwoDealerCompetitionSpec(
        dealer_quotes,
        inventory_bound=1.0,
        num_inventory_points=7,
        num_time_steps=4,
        competition_intensity=0.0,
        inventory_diffusion=0.05,
        inventory_mean_reversion=0.05,
        terminal_penalty=0.25,
        update="gauss_seidel",
        maximum_iterations=20,
        spec_id="two-dealer-uncoupled",
    )

    low_res = solve_greek_tensor_market_making(
        GreekTensorMarketMakingProblem(
            time_grid,
            sensitivities,
            cov,
            inventory,
            risk_aversion=0.5,
            arrival_scale=5.0,
            arrival_decay=1.5,
            hedge_band_spec=tight_cost_spec,
            competition_spec=comp_spec,
            physical_law=_physical_law(),
            problem_id="greek-coupled-low",
        )
    )
    high_res = solve_greek_tensor_market_making(
        GreekTensorMarketMakingProblem(
            time_grid,
            sensitivities,
            cov,
            inventory,
            risk_aversion=0.5,
            arrival_scale=5.0,
            arrival_decay=1.5,
            hedge_band_spec=high_cost_spec,
            competition_spec=monopoly_spec,
            physical_law=_physical_law(),
            problem_id="greek-coupled-high",
        )
    )

    assert bool(low_res.valid)
    assert bool(high_res.valid)
    assert low_res.candidate_evaluation_only is True
    assert low_res.live_trading is False
    assert low_res.trade_emission is False

    # Native ImpulseQVIResult checks: complementarity, refinement, and no-trade band.
    qvi = low_res.hedge_band_result
    assert qvi is not None
    assert bool(qvi.successful)
    assert bool(qvi.evidence.complementarity_passed)
    assert bool(qvi.evidence.refinement_passed)
    assert float(qvi.evidence.maximum_complementarity_residual) < 1.0e-10
    center = qvi.spatial_grid.num_points // 2
    assert not bool(qvi.intervention_region[0, center])
    assert bool(qvi.intervention_region[0, 1])
    assert bool(qvi.intervention_region[0, -2])
    assert low_res.hedge_no_trade_widths is not None
    assert high_res.hedge_no_trade_widths is not None
    assert float(high_res.hedge_no_trade_widths[0]) >= float(
        low_res.hedge_no_trade_widths[0]
    )
    assert float(low_res.hedge_no_trade_widths[0]) > 0.0

    # Native DiscreteCoupledHJBResult checks: local feedback fixed point & competition tightening.
    comp_hjb = low_res.competition_result
    mono_hjb = high_res.competition_result
    assert comp_hjb is not None
    assert mono_hjb is not None
    assert bool(comp_hjb.successful)
    assert bool(comp_hjb.local_feedback_fixed_point)
    assert float(comp_hjb.evidence.maximum_own_action_hamiltonian_gap) == 0.0
    assert bool(comp_hjb.evidence.refinement_passed)
    assert bool(mono_hjb.successful)
    # Bertrand competition (beta > 0) tightens dealer quotes relative to beta = 0.
    assert float(jnp.mean(comp_hjb.selected_actions)) <= float(
        jnp.mean(mono_hjb.selected_actions)
    )


def _crowding_problem(
    *,
    num_desks: int = 3,
    cross_impact: float = 0.6,
    permanent_impact: float = 0.3,
    crowding_risk: float = 0.2,
    aggregate_flow_cap: float | None = None,
    desk_flow_cap: float | None = None,
    multiplicative_state_volatility: float = 0.0,
    multiplicative_control_volatility: float = 0.0,
    nonlinear_impact_weight: float = 0.0,
    problem_id: str = "crowding-test",
) -> MultiDeskCrowdingProblem:
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64),
        time_id=f"{problem_id}:grid",
    )
    return MultiDeskCrowdingProblem(
        time_grid,
        jnp.full((num_desks,), 2.0, dtype=jnp.float64),
        own_impact=1.0,
        cross_impact=cross_impact,
        permanent_impact=permanent_impact,
        inventory_risk=1.5,
        crowding_risk=crowding_risk,
        terminal_penalty=5.0,
        aggregate_flow_cap=aggregate_flow_cap,
        desk_flow_cap=desk_flow_cap,
        multiplicative_state_volatility=multiplicative_state_volatility,
        multiplicative_control_volatility=multiplicative_control_volatility,
        nonlinear_impact_weight=nonlinear_impact_weight,
        common_noise_shocks=jnp.asarray([0.0, 0.4], dtype=jnp.float64),
        common_noise_probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        num_mfg_particles=6,
        physical_law=_physical_law(),
        problem_id=problem_id,
    )


@pytest.mark.parametrize(
    "mode",
    [
        "open_loop_gne",
        "feedback_nash",
        "common_noise_mfg",
        "constrained_mfg",
        "ilq_feedback",
    ],
    ids=[
        "open-loop-gne",
        "feedback-nash",
        "common-noise-mfg",
        "constrained-mfg",
        "ilq-feedback",
    ],
)
def test_crowding_equilibrium_all_modes_show_poa_and_pigouvian_cost_reduction(
    mode: CrowdingEquilibriumMode,
) -> None:
    problem = _crowding_problem(
        aggregate_flow_cap=1.6 if mode in ("open_loop_gne", "constrained_mfg") else None,
        nonlinear_impact_weight=0.25 if mode == "ilq_feedback" else 0.0,
        problem_id=f"crowding-{mode}",
    )
    result = solve_crb_vs_crowding_equilibrium(
        problem,
        mode=mode,
        audit_best_responses=(mode == "open_loop_gne"),
    )

    assert bool(result.valid)
    assert result.mode == mode
    assert result.candidate_evaluation_only is True
    assert result.live_trading is False
    assert result.trade_emission is False
    assert result.physical_law_id == "synthetic-p-law"

    # Strictly positive Price of Anarchy & crowding tax under crowding externality.
    assert float(result.crb_total_cost) > 0.0
    assert float(result.selfish_total_cost) > float(result.crb_total_cost)
    assert float(result.price_of_anarchy) > 1.0
    assert float(result.crowding_tax) > 0.0

    # Pigouvian CRB internalization transfer prices strictly reduce execution cost.
    assert float(jnp.max(jnp.abs(result.pigouvian_transfer_prices))) > 0.0
    assert float(result.internalized_total_cost) < float(result.selfish_total_cost)
    assert float(result.internalized_cost_reduction) > 0.0
    assert float(result.internalized_total_cost) >= float(result.crb_total_cost) - 1.0e-5


def test_open_loop_gne_kkt_evidence_shared_cap_and_zero_externality_limit() -> None:
    # With shared cap + best-response audit.
    constrained = _crowding_problem(
        aggregate_flow_cap=1.5,
        desk_flow_cap=2.0,
        problem_id="gne-constrained",
    )
    res = solve_crb_vs_crowding_equilibrium(
        constrained, mode="open_loop_gne", audit_best_responses=True
    )
    assert bool(res.valid)
    gne = res.open_loop_gne_result
    assert gne is not None
    assert bool(gne.original_kkt_valid)
    assert bool(gne.best_response_audit_complete)
    assert float(gne.original_kkt_residual) < 1.0e-6
    assert float(gne.global_gne_gap_bound) < 1.0e-5
    assert res.crb_qp_result is not None
    assert bool(res.crb_qp_result.valid)
    # Aggregate cap respected by both selfish GNE and CRB QP.
    assert float(jnp.max(jnp.mean(res.selfish_controls, axis=-1))) <= 1.5 + 1.0e-6
    assert float(jnp.max(jnp.mean(res.crb_controls, axis=-1))) <= 1.5 + 1.0e-6
    # Open-loop Pigouvian transfer prices recover the exact CRB total cost.
    np.testing.assert_allclose(
        res.internalized_total_cost, res.crb_total_cost, rtol=1.0e-5, atol=1.0e-5
    )

    # Zero-externality limit: PoA == 1.0 and Pigouvian transfer prices vanish.
    decoupled = _crowding_problem(
        cross_impact=0.0,
        permanent_impact=0.0,
        crowding_risk=0.0,
        problem_id="gne-decoupled",
    )
    dec_res = solve_crb_vs_crowding_equilibrium(decoupled, mode="open_loop_gne")
    assert bool(dec_res.valid)
    np.testing.assert_allclose(dec_res.price_of_anarchy, 1.0, rtol=1.0e-7, atol=1.0e-7)
    np.testing.assert_allclose(dec_res.crowding_tax, 0.0, atol=1.0e-7)
    np.testing.assert_allclose(dec_res.pigouvian_transfer_prices, 0.0, atol=1.0e-7)


def test_feedback_nash_multiplicative_noise_and_ilq_lq_limit() -> None:
    # Multiplicative volatility + impact noise predatory feedback liquidation.
    mult_problem = _crowding_problem(
        multiplicative_state_volatility=0.15,
        multiplicative_control_volatility=0.10,
        problem_id="feedback-mult-noise",
    )
    mult_res = solve_crb_vs_crowding_equilibrium(mult_problem, mode="feedback_nash")
    assert bool(mult_res.valid)
    assert isinstance(
        mult_res.feedback_nash_result,
        FiniteHorizonMultiplicativeLQFeedbackNashResult,
    )
    assert bool(mult_res.feedback_nash_result.valid)
    assert float(mult_res.price_of_anarchy) > 1.0
    assert float(mult_res.internalized_total_cost) < float(mult_res.selfish_total_cost)

    # Zero nonlinear weight in iLQ matches open-loop LQ nominal Nash & CRB exactly.
    det_problem = _crowding_problem(
        nonlinear_impact_weight=0.0, problem_id="ilq-lq-match"
    )
    ol_res = solve_crb_vs_crowding_equilibrium(det_problem, mode="open_loop_gne")
    ilq_res = solve_crb_vs_crowding_equilibrium(det_problem, mode="ilq_feedback")
    assert bool(ol_res.valid)
    assert bool(ilq_res.valid)
    assert ilq_res.ilq_feedback_result is not None
    assert ilq_res.crb_ilq_result is not None
    assert (
        float(ilq_res.ilq_feedback_result.diagnostics.final_stationarity_infinity)
        < 1.0e-7
    )
    np.testing.assert_allclose(
        ilq_res.selfish_controls, ol_res.selfish_controls, rtol=1.0e-6, atol=1.0e-6
    )
    np.testing.assert_allclose(
        ilq_res.crb_controls, ol_res.crb_controls, rtol=1.0e-6, atol=1.0e-6
    )
    np.testing.assert_allclose(
        ilq_res.internalized_total_cost,
        ilq_res.crb_total_cost,
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_common_noise_and_constrained_mfg_native_evidence_and_fire_sale_sensitivity() -> (
    None
):
    cn_problem = _crowding_problem(problem_id="cn-mfg-evidence")
    cn_res = solve_crb_vs_crowding_equilibrium(cn_problem, mode="common_noise_mfg")
    assert bool(cn_res.valid)
    assert cn_res.common_noise_mfg_result is not None
    assert bool(cn_res.common_noise_mfg_result.converged)
    assert cn_res.crb_mfc_result is not None
    assert bool(cn_res.crb_mfc_result.valid)
    assert float(cn_res.crb_mfc_result.measure_adjoint_infinity_norm) < 1.0e-10
    assert float(cn_res.crb_mfc_result.stationarity_infinity_norm) < 1.0e-10
    assert cn_res.fire_sale_diagnostics is not None
    assert float(cn_res.fire_sale_diagnostics.fire_sale_cost_sensitivity) > 0.0
    assert float(cn_res.fire_sale_diagnostics.scenario_selfish_costs[1]) > float(
        cn_res.fire_sale_diagnostics.scenario_selfish_costs[0]
    )

    cmfg_problem = _crowding_problem(
        aggregate_flow_cap=1.6, problem_id="cmfg-kkt-evidence"
    )
    cmfg_res = solve_crb_vs_crowding_equilibrium(cmfg_problem, mode="constrained_mfg")
    assert bool(cmfg_res.valid)
    cmfg = cmfg_res.constrained_mfg_result
    assert cmfg is not None
    assert bool(cmfg.converged)
    assert float(cmfg.final_original_kkt_residual) < 1.0e-5
    assert float(cmfg.final_population_primal_violation) < 1.0e-6
    assert float(cmfg.final_dual_violation) < 1.0e-6
    assert float(cmfg.final_complementarity_residual) < 1.0e-6
    assert cmfg_res.crb_mfc_result is not None
    assert bool(cmfg_res.crb_mfc_result.valid)


def test_crowding_problem_and_solver_validation_guards() -> None:
    time_grid = TimeGrid(jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64), time_id="g")

    with pytest.raises(ValueError, match="cross_impact"):
        MultiDeskCrowdingProblem(
            time_grid,
            jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            own_impact=1.0,
            cross_impact=1.0,
        )

    with pytest.raises(TypeError):
        MultiDeskCrowdingProblem(
            time_grid,
            jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            # ty: ignore[invalid-argument-type]
            physical_law=_pricing_law(),
        )

    problem = _crowding_problem(aggregate_flow_cap=None, problem_id="no-cap")
    with pytest.raises(ValueError, match="aggregate_flow_cap"):
        solve_crb_vs_crowding_equilibrium(problem, mode="constrained_mfg")

    with pytest.raises(ValueError, match="mode"):
        solve_crb_vs_crowding_equilibrium(
            problem,
            # ty: ignore[invalid-argument-type]
            mode="invalid_mode",
        )

    with pytest.raises(ValueError, match="damping"):
        solve_crb_vs_crowding_equilibrium(problem, mode="common_noise_mfg", damping=0.0)
    with pytest.raises(ValueError, match="damping"):
        solve_crb_vs_crowding_equilibrium(problem, mode="common_noise_mfg", damping=1.5)


def test_bayesian_mm_drift_observations_skew_quotes_and_widen_spreads() -> None:
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64),
        time_id="bayesian-drift-obs-grid",
    )
    spread_grid = jnp.linspace(0.4, 2.5, 43, dtype=jnp.float64)
    prior_belief = GaussianBelief(
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([[0.5]], dtype=jnp.float64),
        belief_id="drift-prior-obs",
    )
    problem = BayesianMarketMakingProblem(
        time_grid,
        spread_grid,
        initial_informed_probability=0.4,
        uninformed_signal_probability=0.2,
        informed_signal_probability=0.8,
        adverse_selection_cost=0.5,
        risk_aversion=0.1,
        volatility=0.2,
        arrival_scale=5.0,
        arrival_decay=1.5,
        initial_drift_belief=prior_belief,
        drift_observation_noise=0.1,
        physical_law=_physical_law(),
        problem_id="bayesian-drift-obs",
    )
    zero_obs = jnp.zeros((4, 1), dtype=jnp.float64)
    pos_obs = jnp.full((4, 1), 1.5, dtype=jnp.float64)
    neg_obs = jnp.full((4, 1), -1.5, dtype=jnp.float64)

    res_zero = solve_bayesian_market_making(problem, drift_observations=zero_obs)
    res_pos = solve_bayesian_market_making(problem, drift_observations=pos_obs)
    res_neg = solve_bayesian_market_making(problem, drift_observations=neg_obs)

    assert bool(res_zero.valid) and bool(res_pos.valid) and bool(res_neg.valid)
    np.testing.assert_allclose(res_zero.drift_quote_skews, 0.0, atol=1.0e-12)
    assert bool(jnp.all(res_pos.drift_quote_skews > 0.0))
    assert bool(jnp.all(res_neg.drift_quote_skews < 0.0))
    # Positive drift raises reservation price: bid tightens relative to ask.
    assert bool(
        jnp.all(res_pos.equilibrium_bid_offsets < res_pos.equilibrium_ask_offsets)
    )
    # Negative drift lowers reservation price: bid widens relative to ask.
    assert bool(
        jnp.all(res_neg.equilibrium_bid_offsets > res_neg.equilibrium_ask_offsets)
    )
    # Directional drift genuinely affects equilibrium half-spreads relative to zero drift.
    assert float(jnp.mean(res_pos.equilibrium_half_spreads)) > float(
        jnp.mean(res_zero.equilibrium_half_spreads)
    )
    np.testing.assert_allclose(
        res_pos.equilibrium_bid_offsets + res_pos.equilibrium_ask_offsets,
        res_pos.equilibrium_full_spreads,
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_two_dealer_competition_hjb_couples_quotes_to_inventory_and_time() -> None:
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64),
        time_id="hjb-coupled-inv-time",
    )
    dealer_quotes = (
        jnp.asarray([0.35, 0.50, 0.65, 0.85], dtype=jnp.float64),
        jnp.asarray([0.35, 0.50, 0.65, 0.85], dtype=jnp.float64),
    )
    spec = TwoDealerCompetitionSpec(
        dealer_quotes,
        inventory_bound=1.0,
        num_inventory_points=7,
        num_time_steps=8,
        competition_intensity=1.0,
        inventory_diffusion=0.05,
        inventory_mean_reversion=0.05,
        terminal_penalty=0.05,
        maximum_iterations=25,
        spec_id="two-dealer-inv-time-coupling",
    )
    problem = GreekTensorMarketMakingProblem(
        time_grid,
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([0.5], dtype=jnp.float64),
        risk_aversion=3.0,
        arrival_scale=3.0,
        arrival_decay=1.5,
        competition_spec=spec,
        physical_law=_physical_law(),
        problem_id="mm-hjb-inv-time",
    )
    result = solve_greek_tensor_market_making(problem)
    assert bool(result.valid)
    hjb = result.competition_result
    assert hjb is not None
    assert bool(hjb.successful)
    actions_p0 = np.asarray(hjb.selected_actions[0], dtype=np.float64)
    center = actions_p0.shape[1] // 2
    # At t=0, outer inventory quotes tighten strictly relative to q=0 center quote.
    assert actions_p0[0, 0] < actions_p0[0, center]
    assert actions_p0[0, -1] < actions_p0[0, center]
    # Across time-to-horizon, early-stage outer quotes tighten relative to near-maturity quotes.
    assert actions_p0[0, 0] < actions_p0[-1, 0]


def test_multiplicative_feedback_asymmetric_crb_costs_and_damped_strong_impact_mfg() -> (
    None
):
    time_grid = TimeGrid(
        jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=jnp.float64),
        time_id="asym-crb-grid",
    )
    asym_mult = MultiDeskCrowdingProblem(
        time_grid,
        jnp.asarray([4.0, 1.0], dtype=jnp.float64),
        own_impact=1.0,
        cross_impact=0.5,
        permanent_impact=0.25,
        inventory_risk=1.2,
        crowding_risk=0.2,
        terminal_penalty=4.0,
        multiplicative_state_volatility=0.15,
        multiplicative_control_volatility=0.10,
        physical_law=_physical_law(),
        problem_id="asym-mult-crb",
    )
    mult_res = solve_crb_vs_crowding_equilibrium(asym_mult, mode="feedback_nash")
    assert bool(mult_res.valid)
    # True per-desk CRB expected costs reflect asymmetric inventories and sum exactly to crb_total.
    assert float(mult_res.crb_desk_costs[0]) > float(mult_res.crb_desk_costs[1])
    np.testing.assert_allclose(
        float(jnp.sum(mult_res.crb_desk_costs)),
        float(mult_res.crb_total_cost),
        rtol=1.0e-11,
        atol=1.0e-11,
    )

    # Strong cross/permanent impact converges reliably under default damping=0.5.
    strong_impact = MultiDeskCrowdingProblem(
        time_grid,
        jnp.asarray([4.0, 1.0], dtype=jnp.float64),
        own_impact=1.0,
        cross_impact=0.92,
        permanent_impact=0.9,
        inventory_risk=1.5,
        crowding_risk=0.8,
        terminal_penalty=5.0,
        aggregate_flow_cap=2.0,
        common_noise_shocks=jnp.asarray([0.0, 0.5], dtype=jnp.float64),
        common_noise_probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        physical_law=_physical_law(),
        problem_id="strong-impact-damped",
    )
    cn_strong = solve_crb_vs_crowding_equilibrium(
        strong_impact, mode="common_noise_mfg", damping=0.5, maximum_iterations=60
    )
    cmfg_strong = solve_crb_vs_crowding_equilibrium(
        strong_impact, mode="constrained_mfg", damping=0.5, maximum_iterations=60
    )
    assert bool(cn_strong.valid)
    assert float(cn_strong.price_of_anarchy) >= 1.0
    assert bool(cmfg_strong.valid)
    assert float(cmfg_strong.price_of_anarchy) >= 1.0

    # High terminal penalty driving q_unit -> 0 stays finite via guarded divisions.
    high_tp = MultiDeskCrowdingProblem(
        time_grid,
        jnp.asarray([2.0, 2.0], dtype=jnp.float64),
        own_impact=0.05,
        cross_impact=0.02,
        permanent_impact=0.01,
        inventory_risk=20.0,
        crowding_risk=1.0,
        terminal_penalty=1000.0,
        aggregate_flow_cap=5.0,
        common_noise_shocks=jnp.asarray([0.0, 0.2], dtype=jnp.float64),
        common_noise_probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        physical_law=_physical_law(),
        problem_id="high-tp-q-unit-guard",
    )
    htp_res = solve_crb_vs_crowding_equilibrium(
        high_tp, mode="common_noise_mfg", damping=0.5
    )
    assert bool(htp_res.valid)
    assert bool(jnp.isfinite(htp_res.price_of_anarchy))
