#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import warnings
from math import erf, exp, log, sqrt

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax import config as pxconfig


pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))

from phydrax.finance.contracts._options import BermudanPayoff, OptionType
from phydrax.finance.core import PhysicalLaw, PricingLaw, StressLaw
from phydrax.finance.exposure._bsde import (
    NonlinearXVABSDEPlan,
    solve_nonlinear_xva_bsde,
)
from phydrax.finance.models._diffusion import BlackScholesModel
from phydrax.finance.valuation._analytic import evaluate_black_scholes_european
from phydrax.finance.valuation._exercise import (
    evaluate_bermudan_lsm,
    evaluate_primal_dual_bermudan,
    evaluate_reflected_bsde,
    LSMDiagnostics,
    LSMPlan,
    LSMProblem,
    MultiAssetGBMTransition,
    prepare_reflected_bsde,
    PrimalDualBermudanPlan,
    ReflectedBSDEDiagnostics,
    ReflectedBSDEPlan,
)
from phydrax.finance.valuation._monte_carlo import MonteCarloPathBatch
from phydrax.finance.valuation._tensor import (
    complete_volatility_cube_tt,
    solve_tensor_pde_valuation,
    TensorPDEValuationPlan,
    VolatilityCubeCompletionPlan,
)
from phydrax.stochastic._bsde import BSDEPathBatch
from phydrax.stochastic._path_dependent_bsde import ReflectedPathDependentBSDEProblem


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _pricing_law(law_id: str = "synthetic-q-law") -> PricingLaw:
    return PricingLaw(
        law_id,
        "synthetic authored risk-neutral law",
        "synthetic-factors",
        "synthetic-filtration",
        "risk-neutral-measure",
        "money-market-numeraire",
        "clean-csa",
    )


def _geometric_basket_call_analytic(
    s1: float,
    s2: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    q1: float = 0.0,
    q2: float = 0.0,
) -> float:
    """Closed-form Black-Scholes price for 2-asset geometric average call."""
    sigma_g = 0.5 * sqrt(sigma1**2 + sigma2**2 + 2.0 * rho * sigma1 * sigma2)
    q_g = 0.5 * (q1 + q2) + 0.25 * (sigma1**2 + sigma2**2) - 0.5 * sigma_g**2
    spot_g = sqrt(s1 * s2)
    vol_t = sigma_g * sqrt(maturity)
    d1 = (log(spot_g / strike) + (rate - q_g + 0.5 * sigma_g**2) * maturity) / vol_t
    d2 = d1 - vol_t
    return spot_g * exp(-q_g * maturity) * _norm_cdf(d1) - strike * exp(
        -rate * maturity
    ) * _norm_cdf(d2)


def _margrabe_exchange_analytic(
    s1: float,
    s2: float,
    maturity: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    q1: float = 0.0,
    q2: float = 0.0,
) -> float:
    """Closed-form Margrabe (1978) exchange option price E[exp(-rT) max(S1 - S2, 0)]."""
    sigma_m = sqrt(sigma1**2 + sigma2**2 - 2.0 * rho * sigma1 * sigma2)
    vol_t = sigma_m * sqrt(maturity)
    d1 = (log(s1 / s2) + (q2 - q1 + 0.5 * sigma_m**2) * maturity) / vol_t
    d2 = d1 - vol_t
    return s1 * exp(-q1 * maturity) * _norm_cdf(d1) - s2 * exp(
        -q2 * maturity
    ) * _norm_cdf(d2)


def _bermudan_put_crr_reference(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    exercise_steps: int,
    substeps_per_interval: int = 80,
) -> float:
    """Independent Cox-Ross-Rubinstein binomial tree oracle for 1D Bermudan put."""
    total_steps = exercise_steps * substeps_per_interval
    dt = maturity / total_steps
    u = exp(sigma * sqrt(dt))
    d = 1.0 / u
    disc = exp(-rate * dt)
    p = (exp(rate * dt) - d) / (u - d)
    indices = np.arange(total_steps + 1, dtype=np.float64)
    spots_t = spot * (u**indices) * (d ** (total_steps - indices))
    values = np.maximum(strike - spots_t, 0.0)
    for step in range(total_steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if step > 0 and (step % substeps_per_interval == 0):
            idx = np.arange(step + 1, dtype=np.float64)
            spots_s = spot * (u**idx) * (d ** (step - idx))
            values = np.maximum(values, np.maximum(strike - spots_s, 0.0))
    return float(values[0])


def test_tensor_pde_1d_tt_and_qtt_match_black_scholes_and_tighten_with_refinement() -> (
    None
):
    law = _pricing_law("bs-1d-q")
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.05, 0.20
    analytic = float(
        evaluate_black_scholes_european(
            BlackScholesModel(vol),
            spot,
            strike,
            maturity,
            rate,
            option_type=OptionType.PUT,
        ).value
    )

    def put_payoff(s: Array) -> Array:
        return jnp.maximum(strike - s[0], 0.0)

    coarse_plan = TensorPDEValuationPlan(
        (32,),
        ((-1.2, 1.2),),
        time_steps=16,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        max_rank=6,
        enrichment_rank=3,
        sweeps=3,
        relative_tolerance=1.0e-7,
    )
    fine_plan = TensorPDEValuationPlan(
        (64,),
        ((-1.2, 1.2),),
        time_steps=32,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        max_rank=6,
        enrichment_rank=3,
        sweeps=3,
        relative_tolerance=1.0e-7,
    )
    coarse = solve_tensor_pde_valuation(
        coarse_plan,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=put_payoff,
        pricing_law=law,
    )
    fine = solve_tensor_pde_valuation(
        fine_plan,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=put_payoff,
        pricing_law=law,
    )

    coarse_err = abs(float(coarse.value) - analytic)
    fine_err = abs(float(fine.value) - analytic)
    assert bool(coarse.converged)
    assert bool(fine.converged)
    assert fine_err < 2.0e-2
    assert fine_err < coarse_err
    assert float(fine.max_step_relative_residual) < 1.0e-6
    assert fine.candidate_only is True
    assert fine.live_trading is False
    # Absent holdout validation fails closed on candidate acceptance.
    assert not bool(fine.candidate.accepted)

    # QTT route with binary quantics + AMEn + independent holdout validation.
    qtt_plan = TensorPDEValuationPlan(
        (64,),
        ((-1.2, 1.2),),
        time_steps=24,
        route="qtt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        projection_method="qtt_svd",
        max_rank=12,
        enrichment_rank=6,
        sweeps=4,
        relative_tolerance=1.0e-6,
    )
    grid_nodes = jnp.linspace(-1.2, 1.2, 64, dtype=jnp.float64)
    val_idx = jnp.asarray([[24], [30], [32], [36], [40]], dtype=jnp.int32)
    val_spots = spot * jnp.exp(grid_nodes[val_idx[:, 0]])
    val_refs = evaluate_black_scholes_european(
        BlackScholesModel(vol),
        val_spots,
        strike,
        maturity,
        rate,
        option_type=OptionType.PUT,
    ).value
    qtt_res = solve_tensor_pde_valuation(
        qtt_plan,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=put_payoff,
        pricing_law=law,
        validation_indices=val_idx,
        validation_reference_values=val_refs,
    )
    assert bool(qtt_res.converged)
    assert qtt_res.quantics_layout is not None
    assert abs(float(qtt_res.value) - analytic) < 2.0e-2
    assert bool(jnp.isfinite(qtt_res.quadrature_integral))
    assert qtt_res.candidate.evidence.validation is not None
    assert bool(qtt_res.candidate.evidence.validation.independent)
    assert float(qtt_res.candidate.evidence.validation.relative_error) < 1.0e-2
    assert bool(qtt_res.candidate.accepted)


def test_tensor_pde_2d_multi_asset_geometric_basket_and_margrabe_match_analytic() -> None:
    law = _pricing_law("bs-2d-q")
    s1, s2, strike, maturity, rate = 10.0, 10.0, 10.0, 1.0, 0.04
    sigma1, sigma2, rho = 0.20, 0.25, 0.40
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)
    analytic_basket = _geometric_basket_call_analytic(
        s1, s2, strike, maturity, rate, sigma1, sigma2, rho
    )
    analytic_margrabe = _margrabe_exchange_analytic(s1, s2, maturity, sigma1, sigma2, rho)

    def geom_basket_call(s: Array) -> Array:
        return jnp.maximum(jnp.sqrt(s[0] * s[1]) - strike, 0.0)

    def margrabe_payoff(s: Array) -> Array:
        return jnp.maximum(s[0] - s[1], 0.0)

    coarse_2d = TensorPDEValuationPlan(
        (16, 16),
        ((-1.1, 1.1), (-1.1, 1.1)),
        time_steps=8,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        projection_method="tt_svd",
        max_rank=14,
        enrichment_rank=6,
        sweeps=2,
        relative_tolerance=2.0e-4,
    )
    fine_2d = TensorPDEValuationPlan(
        (24, 24),
        ((-1.1, 1.1), (-1.1, 1.1)),
        time_steps=12,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        projection_method="tt_svd",
        max_rank=16,
        enrichment_rank=8,
        sweeps=2,
        relative_tolerance=2.0e-4,
    )
    res_coarse = solve_tensor_pde_valuation(
        coarse_2d,
        spots=jnp.asarray([s1, s2], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([sigma1, sigma2], dtype=jnp.float64),
        correlation=corr,
        payoff=geom_basket_call,
        pricing_law=law,
    )
    res_basket = solve_tensor_pde_valuation(
        fine_2d,
        spots=jnp.asarray([s1, s2], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([sigma1, sigma2], dtype=jnp.float64),
        correlation=corr,
        payoff=geom_basket_call,
        pricing_law=law,
    )
    coarse_err = abs(float(res_coarse.value) - analytic_basket)
    fine_err = abs(float(res_basket.value) - analytic_basket)
    assert bool(res_coarse.converged)
    assert bool(res_basket.converged)
    assert fine_err < 2.0e-2
    assert fine_err < coarse_err
    assert fine_err / analytic_basket < 1.0e-2
    assert len(res_basket.observed_ranks) == 1
    assert float(res_basket.max_step_relative_residual) < 2.0e-4

    plan_als_2d = TensorPDEValuationPlan(
        (24, 24),
        ((-1.1, 1.1), (-1.1, 1.1)),
        time_steps=12,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="als",
        projection_method="tt_svd",
        max_rank=16,
        enrichment_rank=4,
        sweeps=2,
        relative_tolerance=2.0e-4,
        symmetrize=False,
    )
    res_margrabe = solve_tensor_pde_valuation(
        plan_als_2d,
        spots=jnp.asarray([s1, s2], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([sigma1, sigma2], dtype=jnp.float64),
        correlation=corr,
        payoff=margrabe_payoff,
        pricing_law=law,
    )
    assert bool(res_margrabe.converged)
    assert abs(float(res_margrabe.value) - analytic_margrabe) < 2.0e-2
    assert abs(float(res_margrabe.value) - analytic_margrabe) / analytic_margrabe < 1.0e-2

    # TT-cross payoff projection on 2D geometric basket call.
    plan_cross_2d = TensorPDEValuationPlan(
        (16, 16),
        ((-1.1, 1.1), (-1.1, 1.1)),
        time_steps=10,
        route="tt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        projection_method="tt_cross",
        max_rank=12,
        enrichment_rank=6,
        sweeps=2,
        relative_tolerance=1.0e-3,
        tt_cross_budget=256,
        tt_cross_holdout=4,
    )
    res_cross = solve_tensor_pde_valuation(
        plan_cross_2d,
        spots=jnp.asarray([s1, s2], dtype=jnp.float64),
        maturity=maturity,
        rate=rate,
        volatilities=jnp.asarray([sigma1, sigma2], dtype=jnp.float64),
        correlation=corr,
        payoff=geom_basket_call,
        pricing_law=law,
    )
    assert bool(res_cross.converged)
    assert abs(float(res_cross.value) - analytic_basket) < 2.0e-2
    assert bool(jnp.isfinite(res_cross.terminal_projection_error))

    # Forward Fokker-Planck density evolution on 1D matches Black-Scholes put.
    fp_plan = TensorPDEValuationPlan(
        (64,),
        ((-1.2, 1.2),),
        time_steps=20,
        route="tt",
        pde_kind="fokker_planck",
        time_scheme="implicit_euler",
        solve_method="amen",
        max_rank=6,
        enrichment_rank=3,
        sweeps=3,
        relative_tolerance=1.0e-6,
    )
    fp_res = solve_tensor_pde_valuation(
        fp_plan,
        spots=jnp.asarray([100.0], dtype=jnp.float64),
        maturity=1.0,
        rate=0.05,
        volatilities=jnp.asarray([0.20], dtype=jnp.float64),
        payoff=lambda s: jnp.maximum(100.0 - s[0], 0.0),
        pricing_law=law,
    )
    analytic_put = float(
        evaluate_black_scholes_european(
            BlackScholesModel(0.20), 100.0, 100.0, 1.0, 0.05, option_type=OptionType.PUT
        ).value
    )
    assert bool(fp_res.converged)
    assert abs(float(fp_res.quadrature_integral) - 1.0) < 2.0e-2
    assert abs(float(fp_res.value) - analytic_put) < 0.15


def test_volatility_cube_tt_completion_reconstructs_and_audits_arbitrage() -> None:
    rng = np.random.default_rng(2026)
    num_u, num_t, num_k = 5, 6, 9
    expiries = np.asarray([0.25, 0.5, 1.0, 1.5, 2.0, 3.0], dtype=np.float64)
    log_moneyness = np.linspace(-0.4, 0.4, num_k, dtype=np.float64)
    base_levels = np.asarray([0.16, 0.19, 0.22, 0.25, 0.28], dtype=np.float64)

    # Low-rank smooth arbitrage-free synthetic volatility cube: (U, T, K).
    term_factor = 1.0 + 0.08 * np.exp(-0.7 * expiries)
    skew_factor = -0.10 * log_moneyness + 0.25 * (log_moneyness**2)
    true_cube = (
        base_levels[:, None, None] * term_factor[None, :, None]
        + 0.12 * base_levels[:, None, None] * skew_factor[None, None, :]
        + 0.015
        * np.outer(np.linspace(0.8, 1.2, num_u), np.sqrt(expiries))[:, :, None]
        * (log_moneyness**2)[None, None, :]
    )
    # Observe 55% of entries, hold out the remaining 45%.
    observed_mask = rng.random((num_u, num_t, num_k)) < 0.55
    holdout_mask = ~observed_mask
    plan = VolatilityCubeCompletionPlan(
        (num_u, num_t, num_k),
        max_rank=4,
        sweeps=10,
        relative_tolerance=1.0e-2,
        regularization=1.0e-8,
    )
    result = complete_volatility_cube_tt(
        plan,
        true_cube,
        observed_mask,
        expiries,
        holdout_mask=holdout_mask,
        pricing_law=_pricing_law("vol-cube-q"),
    )
    assert bool(result.converged)
    assert float(result.holdout_rmse) < 1.0e-2
    assert float(result.training_rmse) < 1.0e-2
    assert bool(result.positivity_passed)
    assert bool(result.calendar_monotonicity_passed)
    assert bool(result.arbitrage_free)
    assert result.observed_ranks == (4, 4)
    assert result.candidate_only is True
    assert result.live_trading is False

    # Deliberately calendar-inverted cube fails static-arbitrage audit.
    inverted_cube = true_cube.copy()
    inverted_cube[:, -1, :] = 0.05
    inverted = complete_volatility_cube_tt(
        plan,
        inverted_cube,
        np.ones((num_u, num_t, num_k), dtype=np.bool_),
        expiries,
    )
    assert not bool(inverted.calendar_monotonicity_passed)
    assert float(inverted.max_calendar_violation) > 0.0
    assert not bool(inverted.arbitrage_free)


def test_primal_dual_bermudan_1d_put_brackets_binomial_reference() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.06, 0.20
    num_exercise = 10
    times = jnp.linspace(0.0, maturity, num_exercise + 1, dtype=jnp.float64)
    exercise_mask = jnp.ones((num_exercise + 1,), dtype=jnp.bool_).at[0].set(False)
    ref = _bermudan_put_crr_reference(
        spot, strike, maturity, rate, vol, exercise_steps=num_exercise
    )
    transition = MultiAssetGBMTransition(rate, jnp.asarray([vol], dtype=jnp.float64))
    plan = PrimalDualBermudanPlan(
        basis="interaction",
        polynomial_degree=3,
        training_paths=4096,
        primal_paths=4096,
        dual_outer_paths=256,
        dual_inner_paths=128,
        martingale_confidence=0.99,
        antithetic=True,
    )
    result = evaluate_primal_dual_bermudan(
        jnp.asarray([spot], dtype=jnp.float64),
        times,
        exercise_mask,
        BermudanPayoff(strike, OptionType.PUT),
        rate,
        transition,
        plan,
        key=jr.key(202601),
        pricing_law=_pricing_law("bermudan-1d-q"),
    )

    lower = float(result.lower_bound)
    upper = float(result.upper_bound)
    lower_se = float(result.lower_standard_error)
    upper_se = float(result.upper_standard_error)
    gap = float(result.duality_gap)

    assert bool(result.regression_successful)
    assert result.martingale_diagnostics.passed
    assert lower - 3.0 * lower_se <= ref <= upper + 3.0 * upper_se
    assert abs(gap) < 0.03 * ref
    mg_se = float(result.martingale_diagnostics.standard_errors[0, 0, 0])
    assert abs(float(result.martingale_mean)) <= 3.0 * mg_se
    assert bool(result.evidence.finite)
    assert bool(result.evidence.exercise_consistent)
    assert result.candidate_only is True
    assert result.live_trading is False


def test_primal_dual_bermudan_2d_max_call_produces_certified_bracket() -> None:
    spots = jnp.asarray([100.0, 100.0], dtype=jnp.float64)
    strike, maturity, rate = 100.0, 1.0, 0.05
    vols = jnp.asarray([0.20, 0.20], dtype=jnp.float64)
    divs = jnp.asarray([0.10, 0.10], dtype=jnp.float64)
    corr = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    num_exercise = 6
    times = jnp.linspace(0.0, maturity, num_exercise + 1, dtype=jnp.float64)
    exercise_mask = jnp.ones((num_exercise + 1,), dtype=jnp.bool_).at[0].set(False)
    transition = MultiAssetGBMTransition(
        rate, vols, dividend_yields=divs, correlation=corr
    )
    plan = PrimalDualBermudanPlan(
        basis="interaction",
        polynomial_degree=3,
        training_paths=4096,
        primal_paths=4096,
        dual_outer_paths=192,
        dual_inner_paths=96,
        martingale_confidence=0.99,
        antithetic=True,
    )

    def max_call_payoff(s: Array) -> Array:
        return jnp.maximum(jnp.max(s) - strike, 0.0)

    result = evaluate_primal_dual_bermudan(
        spots,
        times,
        exercise_mask,
        max_call_payoff,
        rate,
        transition,
        plan,
        key=jr.key(202602),
        pricing_law=_pricing_law("bermudan-2d-q"),
    )

    lower = float(result.lower_bound)
    upper = float(result.upper_bound)
    tol = 3.0 * float(result.point_standard_error) + 1.0e-2
    assert bool(result.regression_successful)
    assert result.martingale_diagnostics.passed
    assert lower <= upper + tol
    assert float(result.duality_gap) < 0.05 * float(result.point_estimate)
    assert lower > 0.0
    assert bool(result.evidence.converged)


def test_nonlinear_xva_bsde_linear_limit_and_bergman_asymmetric_funding() -> None:
    law = _pricing_law("xva-bsde-q")
    spot, strike, maturity, vol = 100.0, 100.0, 1.0, 0.20
    r_l = 0.02
    r_b = 0.08
    analytic_clean = float(
        evaluate_black_scholes_european(
            BlackScholesModel(vol),
            spot,
            strike,
            maturity,
            r_l,
            option_type=OptionType.CALL,
        ).value
    )
    # Exact Bergman (1995) nonlinear call price equals Black-Scholes at borrowing rate r_b.
    analytic_bergman = float(
        evaluate_black_scholes_european(
            BlackScholesModel(vol),
            spot,
            strike,
            maturity,
            r_b,
            option_type=OptionType.CALL,
        ).value
    )

    def call_payoff(s: Array) -> Array:
        return jnp.maximum(s[0] - strike, 0.0)

    plan = NonlinearXVABSDEPlan(
        driver_route="brownian",
        solver_route="deep_bsde",
        funding_mode="bergman",
        time_steps=16,
        training_paths=1024,
        validation_paths=1024,
        num_iter=250,
        learning_rate=3.0e-2,
        hidden_width=24,
        hidden_depth=2,
        sampling_mode="fixed",
    )

    # 1) Linear zero-spread limit matches analytic Black-Scholes call closely.
    linear_res = solve_nonlinear_xva_bsde(
        plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_l,
        analytic_linear_reference=analytic_clean,
        key=jr.key(202603),
    )
    assert linear_res.linear_limit_active is True
    assert linear_res.linear_limit_validation_error is not None
    assert bool(linear_res.converged)
    assert float(linear_res.linear_limit_validation_error) < 0.35
    assert linear_res.initial_control.shape == (1,)
    assert float(linear_res.initial_control[0]) > 0.0
    assert linear_res.candidate_only is True
    assert linear_res.live_trading is False

    # 2) Asymmetric borrowing/lending spread (r_b > r_l) increases nonlinear Bergman value.
    bergman_res = solve_nonlinear_xva_bsde(
        plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_b,
        analytic_linear_reference=analytic_clean,
        key=jr.key(202603),
    )
    assert bergman_res.linear_limit_active is False
    assert bergman_res.linear_limit_validation_error is None
    assert bool(bergman_res.converged)
    assert float(bergman_res.initial_value) > float(linear_res.initial_value) + 1.0
    assert float(bergman_res.xva_adjustment) > float(linear_res.xva_adjustment) + 1.0
    assert abs(float(bergman_res.initial_value) - analytic_bergman) < 0.8


def test_nonlinear_xva_bsde_jump_to_default_and_mean_field_deep_splitting_routes() -> (
    None
):
    law = _pricing_law("xva-jump-mf-q")
    spot, strike, maturity, vol, rate = 100.0, 100.0, 1.0, 0.20, 0.03

    def call_payoff(s: Array) -> Array:
        return jnp.maximum(s[0] - strike, 0.0)

    # 1) Jump-to-default / wrong-way risk BSDE route composing JumpBSDEProblem.
    jump_plan = NonlinearXVABSDEPlan(
        driver_route="jump_to_default",
        solver_route="deep_bsde",
        funding_mode="fva_asymmetric",
        time_steps=12,
        training_paths=256,
        validation_paths=256,
        num_iter=120,
        learning_rate=2.0e-2,
        hidden_width=16,
        hidden_depth=2,
        jump_max_events=12,
        sampling_mode="fixed",
    )
    jump_res = solve_nonlinear_xva_bsde(
        jump_plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=rate,
        rate_borrowing=0.05,
        counterparty_recovery=0.40,
        jump_intensity=0.08,
        wrong_way_sensitivity=0.50,
        key=jr.key(202604),
    )
    assert bool(jump_res.converged)
    assert jump_res.jump_evaluation is not None
    assert jump_res.jump_diagnostics is not None
    assert jump_res.jump_diagnostics.passed
    assert bool(jnp.isfinite(jump_res.jump_diagnostics.local_residual_rms))
    assert bool(jnp.isfinite(jump_res.jump_diagnostics.global_residual_rms))
    # Counterparty jump-to-default + uncollateralized FCA reduces derivative value.
    assert float(jump_res.xva_adjustment) < 0.0

    # 2) Mean-field systemic spread feedback solved via native deep splitting.
    mf_plan = NonlinearXVABSDEPlan(
        driver_route="mean_field",
        solver_route="deep_splitting",
        funding_mode="bergman",
        time_steps=6,
        training_paths=256,
        validation_paths=256,
        num_iter=120,
        learning_rate=2.0e-2,
        hidden_width=16,
        hidden_depth=1,
        sampling_mode="fixed",
    )
    mf_res = solve_nonlinear_xva_bsde(
        mf_plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=rate,
        rate_borrowing=0.05,
        mean_field_feedback=0.10,
        key=jr.key(202605),
    )
    assert bool(mf_res.converged)
    assert mf_res.deep_splitting_result is not None
    assert mf_res.mean_field_id is not None
    assert mf_res.mean_field_terminal_mean is not None
    assert bool(jnp.isfinite(mf_res.initial_value))
    assert bool(jnp.isfinite(mf_res.terminal_rmse))
    assert mf_res.candidate_only is True
    assert mf_res.live_trading is False


def test_pricing_law_separation_refuses_physical_and_stress_laws() -> None:
    physical = PhysicalLaw("p-law", "synthetic p-law", "factors", "filtration")
    stress = StressLaw("s-law", "synthetic stress-law", "factors", "filtration")
    pde_plan = TensorPDEValuationPlan((16,), ((-1.0, 1.0),), time_steps=4)
    xva_plan = NonlinearXVABSDEPlan(
        time_steps=4, training_paths=16, validation_paths=16, num_iter=5
    )

    for bad_law in (physical, stress):
        with pytest.raises(TypeError):
            solve_tensor_pde_valuation(
                pde_plan,
                spots=jnp.asarray([100.0], dtype=jnp.float64),
                maturity=1.0,
                rate=0.03,
                volatilities=jnp.asarray([0.2], dtype=jnp.float64),
                payoff=lambda s: jnp.maximum(s[0] - 100.0, 0.0),
                # ty: ignore[invalid-argument-type]
                pricing_law=bad_law,
            )
        with pytest.raises(TypeError):
            solve_nonlinear_xva_bsde(
                xva_plan,
                # ty: ignore[invalid-argument-type]
                bad_law,
                spots=jnp.asarray([100.0], dtype=jnp.float64),
                maturity=1.0,
                volatilities=jnp.asarray([0.2], dtype=jnp.float64),
                payoff=lambda s: jnp.maximum(s[0] - 100.0, 0.0),
                rate_lending=0.03,
            )


def test_fva_asymmetric_piterbarg_collateral_and_jump_no_double_counting() -> None:
    law = _pricing_law("xva-fva-piterbarg-q")
    spot, strike, maturity, vol = 100.0, 100.0, 1.0, 0.20
    r_l, r_c, r_b = 0.02, 0.06, 0.08
    bs_rl = float(
        evaluate_black_scholes_european(
            BlackScholesModel(vol),
            spot,
            strike,
            maturity,
            r_l,
            option_type=OptionType.CALL,
        ).value
    )
    # Under Piterbarg / Burgard-Kjaer with repo drift r_l:
    # - collateral_fraction=1.0 discounts at r_c -> exp(-(r_c - r_l) * T) * BS(r_l).
    # - collateral_fraction=0.0 discounts positive call asset at r_b -> exp(-(r_b - r_l) * T) * BS(r_l).
    exact_coll = exp(-(r_c - r_l) * maturity) * bs_rl
    exact_uncoll = exp(-(r_b - r_l) * maturity) * bs_rl

    def call_payoff(s: Array) -> Array:
        return jnp.maximum(s[0] - strike, 0.0)

    plan_coll = NonlinearXVABSDEPlan(
        driver_route="brownian",
        solver_route="deep_bsde",
        funding_mode="fva_asymmetric",
        collateral_fraction=1.0,
        time_steps=10,
        training_paths=512,
        validation_paths=512,
        num_iter=140,
        learning_rate=3.0e-2,
        hidden_width=16,
        hidden_depth=2,
        sampling_mode="fixed",
    )
    res_coll = solve_nonlinear_xva_bsde(
        plan_coll,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_b,
        collateral_rate=r_c,
        analytic_linear_reference=bs_rl,
        key=jr.key(202611),
    )
    assert bool(res_coll.converged)
    assert abs(float(res_coll.initial_value) - exact_coll) < 0.35
    assert float(res_coll.xva_adjustment) < -0.15

    plan_uncoll = NonlinearXVABSDEPlan(
        driver_route="brownian",
        solver_route="deep_bsde",
        funding_mode="fva_asymmetric",
        collateral_fraction=0.0,
        time_steps=10,
        training_paths=512,
        validation_paths=512,
        num_iter=140,
        learning_rate=3.0e-2,
        hidden_width=16,
        hidden_depth=2,
        sampling_mode="fixed",
    )
    res_uncoll = solve_nonlinear_xva_bsde(
        plan_uncoll,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_b,
        collateral_rate=r_c,
        analytic_linear_reference=bs_rl,
        key=jr.key(202611),
    )
    assert bool(res_uncoll.converged)
    assert abs(float(res_uncoll.initial_value) - exact_uncoll) < 0.35
    # Uncollateralized borrowing spread (8%) discounts more strongly than 6% collateral rate.
    assert float(res_uncoll.initial_value) < float(res_coll.initial_value)

    # Default key=None works and tight linear_limit_tolerance enforces convergence failure.
    tight_plan = NonlinearXVABSDEPlan(
        driver_route="brownian",
        solver_route="deep_bsde",
        funding_mode="bergman",
        time_steps=6,
        training_paths=64,
        validation_paths=64,
        num_iter=10,
        linear_limit_tolerance=1.0e-9,
        sampling_mode="fixed",
    )
    tight_res = solve_nonlinear_xva_bsde(
        tight_plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_l,
        analytic_linear_reference=bs_rl,
    )
    assert tight_res.linear_limit_active is True
    assert not bool(tight_res.converged)

    # Jump-to-default audit base BSDE driver must NOT double-count jump compensator.
    jump_plan = NonlinearXVABSDEPlan(
        driver_route="jump_to_default",
        solver_route="deep_bsde",
        funding_mode="fva_asymmetric",
        time_steps=6,
        training_paths=128,
        validation_paths=128,
        num_iter=30,
        jump_max_events=8,
        sampling_mode="fixed",
    )
    jump_res = solve_nonlinear_xva_bsde(
        jump_plan,
        law,
        spots=jnp.asarray([spot], dtype=jnp.float64),
        maturity=maturity,
        volatilities=jnp.asarray([vol], dtype=jnp.float64),
        payoff=call_payoff,
        rate_lending=r_l,
        rate_borrowing=r_b,
        counterparty_recovery=0.40,
        jump_intensity=0.25,
        wrong_way_sensitivity=0.0,
        key=jr.key(202612),
    )
    assert jump_res.jump_evaluation is not None
    # Base BSDE driver values must equal pure funding (-r_l*y - (r_b - r_l)*max(y, 0))
    # WITHOUT duplicating jump_charge; jump compensators live strictly on JumpBSDEEvaluation.
    y_eval = jump_res.jump_evaluation.base.values[:, :-1, 0]
    expected_base_driver = -r_l * y_eval - (r_b - r_l) * jnp.maximum(y_eval, 0.0)
    np.testing.assert_allclose(
        np.asarray(jump_res.jump_evaluation.base.generator_values[:, :, 0]),
        np.asarray(expected_base_driver),
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert float(jnp.max(jnp.abs(jump_res.jump_evaluation.compensator_increments))) > 0.0


def test_bermudan_lsm_exercise_counts_and_reflected_bsde_residual() -> None:
    # 1) LSM exercise_counts must sum strictly to valid path count, use int32, and support t=0,
    #    with zero dtype-promotion errors or warnings under strict JAX promotion.
    spot, strike, rate, vol = 100.0, 105.0, 0.05, 0.20
    num_paths, num_steps = 256, 4
    times = jnp.linspace(0.0, 1.0, num_steps + 1, dtype=jnp.float64)
    dt = 1.0 / num_steps
    z = jr.normal(jr.key(777), (num_paths, num_steps), dtype=jnp.float64)
    log_inc = (rate - 0.5 * vol**2) * dt + vol * sqrt(dt) * z
    spots = spot * jnp.exp(
        jnp.concatenate(
            (jnp.zeros((num_paths, 1), dtype=jnp.float64), jnp.cumsum(log_inc, axis=1)),
            axis=1,
        )
    )
    batch = MonteCarloPathBatch(
        times,
        spots[:, :, None],
        jnp.ones((num_paths, num_steps + 1), dtype=jnp.bool_),
        path_id="synthetic-lsm-paths",
    )
    # Include immediate exercise at t=0 as well as intermediate/terminal dates.
    mask = jnp.ones((num_steps + 1,), dtype=jnp.bool_)
    payoff = BermudanPayoff(strike, OptionType.PUT)
    problem = LSMProblem(batch, mask, payoff, rate)
    with (
        pxconfig.context(pxconfig.NumericsConfig(dtype_promotion="strict")),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error")
        lsm_res = evaluate_bermudan_lsm(problem, LSMPlan())
    assert isinstance(lsm_res.diagnostics, LSMDiagnostics)
    assert lsm_res.diagnostics.exercise_counts.dtype == jnp.int32
    assert int(jnp.sum(lsm_res.diagnostics.exercise_counts)) == num_paths
    assert bool(lsm_res.evidence.converged)

    # 2) Reflected BSDE dynamic_residual must be genuine (non-tautological, nonzero).
    bsde_times = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64)
    bsde_dt = bsde_times[1] - bsde_times[0]
    dw = jr.normal(jr.key(778), (256, 8, 1), dtype=jnp.float64) * jnp.sqrt(bsde_dt)
    x_paths = jnp.concatenate(
        (jnp.zeros((256, 1, 1), dtype=jnp.float64), jnp.cumsum(dw, axis=1)), axis=1
    )
    bsde_batch = BSDEPathBatch(
        bsde_times,
        x_paths,
        dw,
        sample_shape=(256,),
        state_shape=(1,),
        noise_shape=(1,),
        path_id="synthetic-rbsde-paths",
        process_id="synthetic-bm",
    )

    def _features(t_prefix: Array, x_prefix: Array, _args: object) -> Array:
        del t_prefix
        x_now = x_prefix[-1, 0]
        return jnp.asarray([x_now, x_now**2], dtype=jnp.float64)

    def _gen(
        t: Array, x_p: Array, feat: Array, y: Array, z_val: Array, _args: object
    ) -> Array:
        del t, x_p, feat, z_val
        return -0.04 * y

    def _term(t_p: Array, x_p: Array, _args: object) -> Array:
        del t_p
        return jnp.asarray([jnp.maximum(0.2 - x_p[-1, 0], 0.0)], dtype=jnp.float64)

    def _lower(t_p: Array, x_p: Array, feat: Array, _args: object) -> Array:
        del t_p, feat
        return jnp.asarray([jnp.maximum(0.2 - x_p[-1, 0], 0.0)], dtype=jnp.float64)

    prob = ReflectedPathDependentBSDEProblem(
        lambda _k: bsde_batch,
        _features,
        _gen,
        _term,
        state_shape=(1,),
        noise_shape=(1,),
        regression_state_shape=(2,),
        output_shape=(1,),
        problem_id="synthetic-rbsde",
        process_id="synthetic-bm",
        lower_obstacle=_lower,
    )
    r_loose = evaluate_reflected_bsde(
        prepare_reflected_bsde(
            prob, bsde_batch, ReflectedBSDEPlan(residual_tolerance=1.0)
        )
    )
    assert isinstance(r_loose.diagnostics, ReflectedBSDEDiagnostics)
    assert float(r_loose.diagnostics.maximum_dynamic_residual) > 1.0e-4
    assert bool(r_loose.evidence.converged)

    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError), match="residual tolerances"
    ):
        evaluate_reflected_bsde(
            prepare_reflected_bsde(
                prob, bsde_batch, ReflectedBSDEPlan(residual_tolerance=1.0e-12)
            )
        )


def test_volatility_cube_completion_butterfly_convexity_audit() -> None:
    num_u, num_t, num_k = 2, 3, 7
    expiries = np.array([0.25, 0.5, 1.0], dtype=np.float64)
    log_moneyness = np.linspace(-0.30, 0.30, num_k, dtype=np.float64)
    base_levels = np.array([0.18, 0.24], dtype=np.float64)
    smooth_cube = (
        base_levels[:, None, None]
        * (1.0 + 0.05 * (log_moneyness**2)[None, None, :])
        * np.ones((1, num_t, 1), dtype=np.float64)
    )
    plan = VolatilityCubeCompletionPlan(
        (num_u, num_t, num_k), max_rank=4, sweeps=10, relative_tolerance=1.0e-2
    )
    all_obs = np.ones((num_u, num_t, num_k), dtype=np.bool_)
    ok_res = complete_volatility_cube_tt(
        plan,
        smooth_cube,
        all_obs,
        expiries,
        log_moneyness=log_moneyness,
        pricing_law=_pricing_law("vol-cube-bfly-q"),
    )
    assert ok_res.butterfly_audited is True
    assert bool(ok_res.butterfly_convexity_passed)
    assert float(ok_res.max_butterfly_violation) == 0.0
    assert bool(ok_res.arbitrage_free)

    # Sharp concave spike at ATM breaks Durrleman butterfly convexity g(k) >= 0.
    spiked = smooth_cube.copy()
    spiked[:, :, 3] = 0.55
    bad_res = complete_volatility_cube_tt(
        plan,
        spiked,
        all_obs,
        expiries,
        log_moneyness=log_moneyness,
    )
    assert bad_res.butterfly_audited is True
    assert not bool(bad_res.butterfly_convexity_passed)
    assert float(bad_res.max_butterfly_violation) > 0.0
    assert not bool(bad_res.arbitrage_free)


def test_tensor_pde_plan_rejects_mismatched_route_and_projection() -> None:
    with pytest.raises(ValueError, match="projection_method='tt_svd'"):
        TensorPDEValuationPlan(
            (8, 8),
            ((-1.0, 1.0), (-1.0, 1.0)),
            time_steps=2,
            route="qtt",
            projection_method="tt_svd",
        )
    with pytest.raises(ValueError, match="projection_method='qtt_svd'"):
        TensorPDEValuationPlan(
            (8, 8),
            ((-1.0, 1.0), (-1.0, 1.0)),
            time_steps=2,
            route="tt",
            projection_method="qtt_svd",
        )
