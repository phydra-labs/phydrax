#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest
from jax import Array

from phydrax.finance.core import PhysicalLaw, PricingLaw, StressLaw
from phydrax.finance.models import BlackScholesModel
from phydrax.finance.risk._rare_events import (
    estimate_tilted_rare_event_probability,
    FinancialRareEventSpec,
    predict_rare_event_committor,
    RareEventPathPlan,
    sample_financial_rare_events,
)
from phydrax.finance.valuation._analytic import evaluate_black_scholes_european
from phydrax.finance.valuation._cubature import (
    CubatureValuationPlan,
    evaluate_recombined_wiener_cubature,
    prepare_wiener_cubature_paths,
)
from phydrax.finance.valuation._types import ValuationStatus
from phydrax.stochastic.path_sampling import PathBuffer


def _pricing_law() -> PricingLaw:
    return PricingLaw(
        "synthetic-q-law",
        "authored synthetic benchmark",
        "multi-asset-log-spot",
        "discrete-filtration",
        "risk-neutral",
        "money-market",
        "clean-ois",
    )


def _physical_law() -> PhysicalLaw:
    return PhysicalLaw(
        "synthetic-p-law",
        "authored synthetic benchmark",
        "risk-state-factors",
        "discrete-filtration",
    )


def _stress_law() -> StressLaw:
    return StressLaw(
        "synthetic-stress-law",
        "authored synthetic stress scenario",
        "risk-state-factors",
        "discrete-filtration",
    )


def _analytic_margrabe(
    s1: float,
    s2: float,
    vol1: float,
    vol2: float,
    rho: float,
    maturity: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    vol_eff = math.sqrt(vol1 * vol1 + vol2 * vol2 - 2.0 * rho * vol1 * vol2)
    root_t = math.sqrt(maturity)
    d1 = (math.log(s1 / s2) + 0.5 * vol_eff * vol_eff * maturity) / (vol_eff * root_t)
    d2 = d1 - vol_eff * root_t
    nd1 = float(jsp.special.ndtr(d1))
    nd2 = float(jsp.special.ndtr(d2))
    pdf1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    price = s1 * nd1 - s2 * nd2
    delta = np.asarray([nd1, -nd2], dtype=np.float64)
    gamma11 = pdf1 / (s1 * vol_eff * root_t)
    gamma12 = -pdf1 / (s2 * vol_eff * root_t)
    gamma22 = (s1 * pdf1) / (s2 * s2 * vol_eff * root_t)
    hessian = np.asarray([[gamma11, gamma12], [gamma12, gamma22]], dtype=np.float64)
    return price, delta, hessian


def _analytic_geometric_basket_call(
    s1: float,
    s2: float,
    strike: float,
    rate: float,
    vol1: float,
    vol2: float,
    rho: float,
    maturity: float,
) -> float:
    vol_g = 0.5 * math.sqrt(vol1 * vol1 + vol2 * vol2 + 2.0 * rho * vol1 * vol2)
    mu_g = rate - 0.25 * (vol1 * vol1 + vol2 * vol2) + 0.5 * vol_g * vol_g
    g0 = math.sqrt(s1 * s2)
    root_t = math.sqrt(maturity)
    d1 = (math.log(g0 / strike) + (mu_g + 0.5 * vol_g * vol_g) * maturity) / (
        vol_g * root_t
    )
    d2 = d1 - vol_g * root_t
    return math.exp(-rate * maturity) * (
        g0 * math.exp(mu_g * maturity) * float(jsp.special.ndtr(d1))
        - strike * float(jsp.special.ndtr(d2))
    )


def _reflection_principle_finite_horizon(
    barrier: float,
    drift: float,
    sigma: float,
    horizon: float,
) -> float:
    root_t = math.sqrt(horizon)
    term1 = float(jsp.special.ndtr((-barrier + drift * horizon) / (sigma * root_t)))
    term2 = math.exp(2.0 * drift * barrier / (sigma * sigma)) * float(
        jsp.special.ndtr((-barrier - drift * horizon) / (sigma * root_t))
    )
    return term1 + term2


def _two_barrier_hitting_probability(
    x: float,
    lower: float,
    upper: float,
    drift: float,
    sigma: float,
) -> float:
    coef = -2.0 * drift / (sigma * sigma)
    return (math.exp(coef * x) - math.exp(coef * lower)) / (
        math.exp(coef * upper) - math.exp(coef * lower)
    )


# ---------------------------------------------------------------------------
# WS-9B: Recombined Lyons--Victoir Wiener Cubature & Smooth AAD Greeks
# ---------------------------------------------------------------------------


def test_prepare_wiener_cubature_paths_certifies_signatures_and_guards_degrees() -> None:
    path_3 = prepare_wiener_cubature_paths(2, signature_degree=3, gaussian_degree=3)
    path_5 = prepare_wiener_cubature_paths(2, signature_degree=3, gaussian_degree=5)
    path_7 = prepare_wiener_cubature_paths(1, signature_degree=3, gaussian_degree=7)

    assert path_3.noise_dimension == 2
    assert path_3.signature_degree == 3
    assert path_3.gaussian_degree == 3
    assert float(jnp.max(path_3.signature_residuals)) < 1.0e-12

    assert path_5.noise_dimension == 2
    assert path_5.signature_degree == 3
    assert path_5.gaussian_degree == 5
    assert float(jnp.max(path_5.signature_residuals)) < 1.0e-12

    assert path_7.noise_dimension == 1
    assert path_7.signature_degree == 3
    assert path_7.gaussian_degree >= 7
    assert float(jnp.max(path_7.signature_residuals)) < 1.0e-12

    with pytest.raises(ValueError, match="signature_degree cannot exceed"):
        prepare_wiener_cubature_paths(2, signature_degree=4, gaussian_degree=3)

    with pytest.raises(ValueError, match="signature_degree=3"):
        prepare_wiener_cubature_paths(2, signature_degree=4, gaussian_degree=5)

    with pytest.raises(ValueError, match="signature_degree=3"):
        prepare_wiener_cubature_paths(2, signature_degree=5, gaussian_degree=7)


def test_recombined_cubature_smooth_polynomial_and_exponential_payoffs_and_aad() -> None:
    law = _pricing_law()
    plan = CubatureValuationPlan(
        law,
        time_steps=5,
        recombination_mode="moment_recombine",
        recombination_degree=6,
        signature_degree=3,
        gaussian_degree=5,
        terminal_smoothing="none",
        compute_greeks=True,
        compute_vega=True,
    )
    spots = jnp.asarray([100.0, 90.0], dtype=jnp.float64)
    vols = jnp.asarray([0.22, 0.18], dtype=jnp.float64)
    divs = jnp.asarray([0.01, 0.02], dtype=jnp.float64)
    rho = 0.4
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)
    rate = 0.04
    maturity = 1.0

    # Smooth 2D geometric basket forward: E[exp(-rT) * sqrt(S1_T * S2_T)]
    def geom_forward(s: Array) -> Array:
        return jnp.sqrt(s[:, 0] * s[:, 1])

    result = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        rate,
        maturity,
        geom_forward,
        dividend_yields=divs,
        correlation=corr,
    )

    s1, s2 = 100.0, 90.0
    v1, v2 = 0.22, 0.18
    q1, q2 = 0.01, 0.02
    mu_g = 0.5 * (rate - q1 - 0.5 * v1 * v1) + 0.5 * (rate - q2 - 0.5 * v2 * v2)
    var_g = 0.25 * (v1 * v1 + v2 * v2 + 2.0 * rho * v1 * v2)
    factor = math.exp(-rate * maturity + (mu_g + 0.5 * var_g) * maturity)
    exact_price = math.sqrt(s1 * s2) * factor
    exact_delta = np.asarray(
        [0.5 * math.sqrt(s2 / s1) * factor, 0.5 * math.sqrt(s1 / s2) * factor],
        dtype=np.float64,
    )
    exact_gamma = np.asarray(
        [
            [
                -0.25 * math.sqrt(s2) / (s1**1.5) * factor,
                0.25 / math.sqrt(s1 * s2) * factor,
            ],
            [
                0.25 / math.sqrt(s1 * s2) * factor,
                -0.25 * math.sqrt(s1) / (s2**1.5) * factor,
            ],
        ],
        dtype=np.float64,
    )
    exact_vega = np.asarray(
        [
            exact_price * maturity * (-0.25 * v1 + 0.25 * rho * v2),
            exact_price * maturity * (-0.25 * v2 + 0.25 * rho * v1),
        ],
        dtype=np.float64,
    )

    assert bool(result.successful)
    assert result.support_tier == "candidate"
    assert result.candidate_only is True
    assert result.live_trading is False
    assert result.delta is not None
    assert result.gamma is not None
    assert result.vega is not None

    np.testing.assert_allclose(float(result.price), exact_price, rtol=1.0e-7, atol=1.0e-7)
    np.testing.assert_allclose(result.delta, exact_delta, rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(result.gamma, exact_gamma, rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(result.vega, exact_vega, rtol=1.0e-5, atol=1.0e-6)

    # Verify Tchakaloff coreset compression and machine-precision moment preservation.
    recomb = result.recombination
    assert bool(recomb.all_valid)
    assert int(recomb.compressed_count) < int(recomb.expanded_count)
    assert float(recomb.max_compression_ratio) > 3.0
    assert float(recomb.max_moment_residual) < 1.0e-10


def test_recombined_cubature_1d_black_scholes_call_and_smooth_aad_greeks() -> None:
    law = _pricing_law()
    spot, strike, rate, vol, maturity = 100.0, 100.0, 0.05, 0.2, 1.0
    bs_model = BlackScholesModel(vol)
    analytic = evaluate_black_scholes_european(
        bs_model,
        spot,
        strike,
        maturity,
        rate,
        pricing_law=law,
    )
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * maturity) / (
        vol * math.sqrt(maturity)
    )
    exact_price = float(analytic.value)
    exact_delta = float(jsp.special.ndtr(d1))
    pdf1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    exact_gamma = pdf1 / (spot * vol * math.sqrt(maturity))
    exact_vega = spot * pdf1 * math.sqrt(maturity)

    plan = CubatureValuationPlan(
        law,
        time_steps=5,
        recombination_mode="moment_recombine",
        recombination_degree=8,
        signature_degree=3,
        gaussian_degree=5,
        terminal_smoothing="gaussian_kernel",
        terminal_kernel_fraction=0.4,
        quadrature_nodes_per_axis=128,
        quadrature_sigma_radius=7.0,
        compute_greeks=True,
        compute_vega=True,
    )

    result = evaluate_recombined_wiener_cubature(
        plan,
        jnp.asarray([spot], dtype=jnp.float64),
        jnp.asarray([vol], dtype=jnp.float64),
        rate,
        maturity,
        lambda s: jnp.maximum(s[:, 0] - strike, 0.0),
    )

    assert bool(result.successful)
    assert result.delta is not None
    assert result.gamma is not None
    assert result.vega is not None
    assert abs(float(result.price) - exact_price) / exact_price < 5.0e-4
    assert abs(float(result.delta[0]) - exact_delta) < 1.0e-3
    assert abs(float(result.gamma[0, 0]) - exact_gamma) < 5.0e-4
    assert abs(float(result.vega[0]) - exact_vega) / exact_vega < 5.0e-3
    assert int(result.recombination.compressed_count) < int(
        result.recombination.expanded_count
    )
    assert float(result.recombination.max_moment_residual) < 1.0e-10


def test_recombined_cubature_2d_margrabe_and_geometric_basket_with_cross_gamma() -> None:
    law = _pricing_law()
    s1, s2 = 100.0, 95.0
    v1, v2, rho = 0.25, 0.20, 0.5
    rate, maturity = 0.04, 1.0
    strike = 98.0

    exact_margrabe, exact_delta, exact_hessian = _analytic_margrabe(
        s1, s2, v1, v2, rho, maturity
    )
    exact_geom = _analytic_geometric_basket_call(
        s1, s2, strike, rate, v1, v2, rho, maturity
    )

    plan = CubatureValuationPlan(
        law,
        time_steps=5,
        recombination_mode="moment_recombine",
        recombination_degree=6,
        signature_degree=3,
        gaussian_degree=5,
        terminal_smoothing="gaussian_kernel",
        terminal_kernel_fraction=0.5,
        quadrature_nodes_per_axis=72,
        quadrature_sigma_radius=6.5,
        compute_greeks=True,
    )
    spots = jnp.asarray([s1, s2], dtype=jnp.float64)
    vols = jnp.asarray([v1, v2], dtype=jnp.float64)
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)

    margrabe_res = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        rate,
        maturity,
        lambda s: jnp.maximum(s[:, 0] - s[:, 1], 0.0),
        correlation=corr,
    )
    geom_res = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        rate,
        maturity,
        lambda s: jnp.maximum(jnp.sqrt(s[:, 0] * s[:, 1]) - strike, 0.0),
        correlation=corr,
    )

    assert bool(margrabe_res.successful)
    assert bool(geom_res.successful)
    assert margrabe_res.delta is not None
    assert margrabe_res.gamma is not None

    assert abs(float(margrabe_res.price) - exact_margrabe) / exact_margrabe < 5.0e-4
    assert abs(float(geom_res.price) - exact_geom) / exact_geom < 1.0e-3
    np.testing.assert_allclose(margrabe_res.delta, exact_delta, atol=2.0e-3)
    np.testing.assert_allclose(margrabe_res.gamma, exact_hessian, atol=2.0e-4)
    # Cross-Gamma must be symmetric and strictly negative for an exchange option.
    np.testing.assert_allclose(
        float(margrabe_res.gamma[0, 1]),
        float(margrabe_res.gamma[1, 0]),
        atol=1.0e-12,
    )
    assert float(margrabe_res.gamma[0, 1]) < 0.0

    recomb = margrabe_res.recombination
    assert bool(recomb.all_valid)
    assert int(recomb.compressed_count) < int(recomb.expanded_count)
    assert float(recomb.max_compression_ratio) > 3.0
    assert float(recomb.max_moment_residual) < 1.0e-10


def test_cubature_unrecombined_custom_step_and_contract_boundaries() -> None:
    law = _pricing_law()
    unrecomb_plan = CubatureValuationPlan(
        law,
        time_steps=3,
        recombination_mode="none",
        signature_degree=3,
        gaussian_degree=3,
        terminal_smoothing="none",
        compute_greeks=False,
    )

    def custom_log_step(
        log_states: Array,
        increments: Array,
        segment_widths: Array,
        dt: Array,
    ) -> Array:
        total_w = jnp.sum(segment_widths)
        total_z = jnp.sum(increments, axis=1)
        return (
            log_states[:, None, :]
            + (0.03 - 0.5 * 0.2 * 0.2) * dt * total_w
            + 0.2 * jnp.sqrt(dt) * total_z[None, :, :]
        )

    res = evaluate_recombined_wiener_cubature(
        unrecomb_plan,
        jnp.asarray([50.0], dtype=jnp.float64),
        jnp.asarray([0.2], dtype=jnp.float64),
        0.03,
        1.0,
        lambda s: s[:, 0],
        custom_step=custom_log_step,
    )
    assert bool(res.successful)
    np.testing.assert_allclose(float(res.price), 50.0, rtol=1.0e-4)
    assert int(res.recombination.compressed_count) == int(
        res.recombination.expanded_count
    )

    with pytest.raises(TypeError):
        CubatureValuationPlan(
            # ty: ignore[invalid-argument-type]
            _physical_law(),
        )

    with pytest.raises(ValueError, match="recombination_mode"):
        CubatureValuationPlan(
            law,
            # ty: ignore[invalid-argument-type]
            recombination_mode="unsupported",
        )


@pytest.mark.parametrize("recombination_degree", [1, 4])
def test_cubature_reports_mass_lost_by_a_nonfinite_custom_branch(
    recombination_degree: int,
) -> None:
    # Four of the five paths remain, exercising compression or direct retention
    # depending on whether the degree allows four states in the retained support.
    plan = CubatureValuationPlan(
        _pricing_law(),
        time_steps=1,
        recombination_degree=recombination_degree,
        gaussian_degree=7,
        compute_greeks=False,
    )
    paths = prepare_wiener_cubature_paths(1, gaussian_degree=7)

    def custom_step(states: Array, increments: Array, _widths: Array, dt: Array) -> Array:
        children = states[:, None, :] + jnp.sqrt(dt) * increments[:, 0, :]
        return children.at[:, 0, :].set(jnp.nan)

    result = evaluate_recombined_wiener_cubature(
        plan,
        100.0,
        0.2,
        0.0,
        1.0,
        lambda s: s[:, 0],
        cubature_paths=paths,
        custom_step=custom_step,
    )
    assert not result.successful
    assert result.valuation.evidence.status is ValuationStatus.NOT_CONVERGED
    np.testing.assert_allclose(result.recombination.mass_errors, [paths.weights[0]])


# ---------------------------------------------------------------------------
# WS-9C: Financial Rare-Event Path Sampling (RETIS/TIS/TPS), Committor, Tilting
# ---------------------------------------------------------------------------


def test_retis_and_tilted_girsanov_match_reflection_principle_and_monotonic_committor() -> (
    None
):
    law = _physical_law()
    mu = -1.5
    sigma = 1.0
    dt = 0.08
    sd = sigma * math.sqrt(dt)
    a_bound = 0.0
    b_bound = 3.0
    interfaces = (0.3, 1.0, 1.7, 2.3)

    # Exact discrete-time BGK two-barrier crossing probability and continuous reflection principle.
    bgk = 0.5826 * sd
    exact_discrete_crossing = _two_barrier_hitting_probability(
        interfaces[0] + bgk,
        a_bound - bgk,
        b_bound + bgk,
        mu,
        sigma,
    )
    assert 1.0e-5 <= exact_discrete_crossing <= 1.0e-3

    spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([mu], dtype=jnp.float64),
        covariance=jnp.asarray([[sigma * sigma]], dtype=jnp.float64),
        time_step=dt,
        calm_threshold=a_bound,
        crisis_threshold=b_bound,
        interfaces=interfaces,
        use_stationary_a_density=True,
    )
    plan = RareEventPathPlan(
        sampler="retis",
        move_kind="one-way-shooting",
        path_capacity=128,
        num_rounds=36,
        steps_per_round=15,
        burn_in_steps=120,
        flux_trajectories=160,
        flux_steps=48,
        uncertainty_method="moving_block_bootstrap",
        uncertainty_block_length=16,
        uncertainty_resamples=256,
    )
    retis_result = sample_financial_rare_events(
        spec,
        plan,
        key=jax.random.key(99),
    )

    assert bool(retis_result.successful)
    assert retis_result.support_tier == "candidate"
    assert retis_result.candidate_only is True
    assert retis_result.live_trading is False
    assert float(retis_result.reactive_flux.flux) > 0.0
    assert bool(retis_result.rate_factorization.valid)
    assert float(retis_result.rate_factorization.rate) > 0.0
    assert float(retis_result.exchange_acceptance_rate) > 0.05
    assert jnp.isfinite(retis_result.probability_standard_error)
    assert all(bool(item.valid) for item in retis_result.crossing_uncertainties)

    p_retis = float(retis_result.crossing_probability)
    assert 1.0e-5 <= p_retis <= 1.0e-3
    assert abs(p_retis - exact_discrete_crossing) / exact_discrete_crossing < 0.45

    # Committor early-warning field must increase monotonically from q(A) ~ 0 to q(B) ~ 1.
    probe_states = jnp.asarray([[-0.2], [0.5], [1.5], [2.5], [3.2]], dtype=jnp.float64)
    q_values = predict_rare_event_committor(retis_result, spec, probe_states)
    assert bool(jnp.all(jnp.isfinite(q_values)))
    assert float(q_values[0]) < 0.15
    assert float(q_values[-1]) > 0.85
    assert bool(jnp.all(jnp.diff(q_values) > 0.0))

    # Independent Girsanov exponential-tilting cross-check against exact reflection principle.
    horizon_steps = 125  # T = 10.0
    horizon = horizon_steps * dt
    barrier_from_x0 = b_bound - (-0.1)
    exact_reflection = _reflection_principle_finite_horizon(
        barrier_from_x0,
        mu,
        sigma,
        horizon,
    )
    assert 1.0e-5 <= exact_reflection <= 1.0e-3

    tilted = estimate_tilted_rare_event_probability(
        spec,
        key=jax.random.key(101),
        horizon_steps=horizon_steps,
        num_paths=4096,
        brownian_bridge_correction=True,
        stop_tilt_at_hit=True,
    )
    assert bool(tilted.successful)
    assert tilted.support_tier == "candidate"
    assert tilted.candidate_only is True
    assert tilted.live_trading is False
    assert abs(float(tilted.probability) - exact_reflection) / exact_reflection < 0.12
    assert float(tilted.crude_mc_variance_ratio) > 50.0
    assert float(tilted.effective_sample_size) > 500.0


def test_multi_asset_drawdown_cascade_tis_and_margin_spiral_tps() -> None:
    stress_law = _stress_law()
    # 2-asset correlated drawdown cascade: positive drift keeps calm state near 0;
    # large drawdown -0.5*(x1 + x2) >= 2.2 is a rare tail event.
    cov = jnp.asarray([[0.64, 0.32], [0.32, 0.64]], dtype=jnp.float64)
    drawdown_spec = FinancialRareEventSpec(
        stress_law,
        scenario_kind="drawdown_cascade",
        initial_state=jnp.asarray([0.15, 0.15], dtype=jnp.float64),
        drift=jnp.asarray([0.6, 0.6], dtype=jnp.float64),
        covariance=cov,
        time_step=0.08,
        calm_threshold=0.0,
        crisis_threshold=2.0,
        interfaces=(0.25, 0.85, 1.45),
    )
    tis_plan = RareEventPathPlan(
        sampler="tis",
        move_kind="one-way-shooting",
        path_capacity=128,
        num_rounds=24,
        steps_per_round=15,
        burn_in_steps=60,
        flux_trajectories=96,
        flux_steps=40,
        uncertainty_method="block_means",
        uncertainty_block_length=15,
    )
    tis_result = sample_financial_rare_events(
        drawdown_spec,
        tis_plan,
        key=jax.random.key(202),
    )

    assert bool(tis_result.successful)
    assert tis_result.sampler == "tis"
    assert tis_result.scenario_kind == "drawdown_cascade"
    assert 0.0 < float(tis_result.crossing_probability) < 0.1
    assert bool(tis_result.rate_factorization.valid)
    assert jnp.isfinite(tis_result.most_probable_log_weight)
    crisis_path = tis_result.most_probable_crisis_path
    assert bool(crisis_path.valid())
    coords = drawdown_spec.order_parameter(crisis_path.positions)
    last_idx = int(crisis_path.length) - 1
    assert float(coords[0]) < drawdown_spec.calm_threshold
    assert float(coords[last_idx]) >= drawdown_spec.crisis_threshold
    probe = jnp.asarray([[0.2, 0.2], [-0.8, -0.8], [-2.4, -2.4]], dtype=jnp.float64)
    q_dd = predict_rare_event_committor(tis_result, drawdown_spec, probe)
    assert float(q_dd[0]) < float(q_dd[1]) < float(q_dd[2])

    # Multi-asset margin spiral with nonlinear feedback under TPS.
    spiral_spec = FinancialRareEventSpec(
        stress_law,
        scenario_kind="margin_spiral",
        initial_state=jnp.asarray([0.15, 0.15], dtype=jnp.float64),
        drift=jnp.asarray([0.6, 0.6], dtype=jnp.float64),
        covariance=cov,
        time_step=0.08,
        calm_threshold=0.0,
        crisis_threshold=1.8,
        interfaces=(0.25, 1.0),
        feedback_strength=0.15,
    )
    tps_plan = RareEventPathPlan(
        sampler="tps",
        move_kind="one-way-shooting",
        path_capacity=96,
        num_rounds=12,
        steps_per_round=10,
        burn_in_steps=30,
        flux_trajectories=64,
        flux_steps=32,
        committor_shoot_trials=12,
    )
    tps_result = sample_financial_rare_events(
        spiral_spec,
        tps_plan,
        key=jax.random.key(303),
    )

    assert bool(tps_result.successful)
    assert tps_result.sampler == "tps"
    assert tps_result.scenario_kind == "margin_spiral"
    assert bool(tps_result.committor.valid)
    # TPS samples conditioned reactive paths and does not estimate P(B | lambda_0).
    assert bool(jnp.isnan(tps_result.crossing_probability))
    assert bool(jnp.all(jnp.isnan(tps_result.conditional_crossing_probabilities)))
    assert bool(jnp.isnan(tps_result.probability_standard_error))
    assert bool(jnp.isnan(tps_result.log_probability_standard_error))
    assert bool(jnp.isnan(tps_result.rate_factorization.rate))
    assert bool(jnp.isnan(tps_result.rate_factorization.log_rate))
    assert not bool(tps_result.rate_factorization.valid)
    assert tps_result.crossing_uncertainties == ()
    spiral_path = tps_result.most_probable_crisis_path
    spiral_coords = spiral_spec.order_parameter(spiral_path.positions)
    assert float(spiral_coords[0]) < spiral_spec.calm_threshold
    assert (
        float(spiral_coords[int(spiral_path.length) - 1]) >= spiral_spec.crisis_threshold
    )


def test_correlated_default_tilting_and_law_separation_contracts() -> None:
    law = _physical_law()
    cov = jnp.asarray([[0.36, 0.20], [0.20, 0.36]], dtype=jnp.float64)
    default_spec = FinancialRareEventSpec(
        law,
        scenario_kind="correlated_default",
        initial_state=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        drift=jnp.asarray([0.6, 0.6], dtype=jnp.float64),
        covariance=cov,
        time_step=0.1,
        calm_threshold=0.0,
        crisis_threshold=2.0,
        interfaces=(0.3, 1.1),
    )
    tilted = estimate_tilted_rare_event_probability(
        default_spec,
        key=jax.random.key(404),
        horizon_steps=50,
        num_paths=2048,
    )
    assert bool(tilted.successful)
    assert float(tilted.probability) > 0.0
    assert float(tilted.hit_fraction_proposal) > 0.1
    assert tilted.most_probable_crisis_path.shape == (51, 2)

    # PricingLaw (Q) must be refused on P/Stress rare-event specifications.
    with pytest.raises(TypeError):
        FinancialRareEventSpec(
            # ty: ignore[invalid-argument-type]
            _pricing_law(),
            scenario_kind="drawdown_cascade",
            initial_state=jnp.asarray([0.1], dtype=jnp.float64),
            drift=jnp.asarray([0.5], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.1,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.5, 1.2),
        )

    with pytest.raises(ValueError, match="sampler"):
        RareEventPathPlan(
            # ty: ignore[invalid-argument-type]
            sampler="invalid",
        )


def test_cubature_dynamic_valuation_status_and_invalid_inputs() -> None:
    law = _pricing_law()
    plan = CubatureValuationPlan(
        law,
        time_steps=3,
        recombination_mode="moment_recombine",
        recombination_degree=4,
        signature_degree=3,
        gaussian_degree=5,
        terminal_smoothing="none",
        compute_greeks=True,
    )
    spots = jnp.asarray([100.0, 95.0], dtype=jnp.float64)
    vols = jnp.asarray([0.2, 0.25], dtype=jnp.float64)
    non_pd_corr = jnp.asarray([[1.0, 1.5], [1.5, 1.0]], dtype=jnp.float64)

    bad_corr_res = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        0.04,
        1.0,
        lambda s: jnp.sqrt(s[:, 0] * s[:, 1]),
        correlation=non_pd_corr,
    )
    assert not bool(bad_corr_res.valid)
    assert not bool(bad_corr_res.successful)
    assert not bool(bad_corr_res.valuation.successful)
    assert not bool(bad_corr_res.valuation.evidence.inputs_admissible)
    assert bad_corr_res.valuation.evidence.status is ValuationStatus.INVALID_INPUT
    assert bool(jnp.isnan(bad_corr_res.price))
    assert bad_corr_res.delta is not None
    assert bool(jnp.all(jnp.isnan(bad_corr_res.delta)))

    # Non-finite payoff on valid market inputs must report NONFINITE_RESULT.
    nan_payoff_res = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        0.04,
        1.0,
        lambda s: jnp.full((s.shape[0],), jnp.nan, dtype=jnp.float64),
    )
    assert not bool(nan_payoff_res.successful)
    assert bool(nan_payoff_res.valuation.evidence.inputs_admissible)
    assert not bool(nan_payoff_res.valuation.evidence.finite)
    assert nan_payoff_res.valuation.evidence.status is ValuationStatus.NONFINITE_RESULT

    # Impossibly tight moment tolerance on a recombining step must report NOT_CONVERGED.
    tight_plan = CubatureValuationPlan(
        law,
        time_steps=5,
        recombination_mode="moment_recombine",
        recombination_degree=4,
        signature_degree=3,
        gaussian_degree=5,
        terminal_smoothing="none",
        maximum_moment_error=0.0,
        compute_greeks=False,
    )
    unconverged_res = evaluate_recombined_wiener_cubature(
        tight_plan,
        spots,
        vols,
        0.04,
        1.0,
        lambda s: jnp.sqrt(s[:, 0] * s[:, 1]),
    )
    assert not bool(unconverged_res.successful)
    assert bool(unconverged_res.valuation.evidence.inputs_admissible)
    assert bool(unconverged_res.valuation.evidence.finite)
    assert not bool(unconverged_res.valuation.evidence.converged)
    assert unconverged_res.valuation.evidence.status is ValuationStatus.NOT_CONVERGED

    # Valid run reports SUCCESS.
    ok_res = evaluate_recombined_wiener_cubature(
        plan,
        spots,
        vols,
        0.04,
        1.0,
        lambda s: jnp.sqrt(s[:, 0] * s[:, 1]),
    )
    assert bool(ok_res.successful)
    assert ok_res.valuation.evidence.status is ValuationStatus.SUCCESS

    # @checked refuses non-callable payoff and custom_step.
    with pytest.raises(TypeError):
        evaluate_recombined_wiener_cubature(
            plan,
            spots,
            vols,
            0.04,
            1.0,
            # ty: ignore[invalid-argument-type]
            123,
        )
    with pytest.raises(TypeError):
        evaluate_recombined_wiener_cubature(
            plan,
            spots,
            vols,
            0.04,
            1.0,
            lambda s: s[:, 0],
            # ty: ignore[invalid-argument-type]
            custom_step=123,
        )


def test_cubature_direct_bypass_when_expanded_within_capacity() -> None:
    law = _pricing_law()
    # In 2D with degree 6 (retained_capacity = 28) and gaussian_degree=3 (4 cubature paths),
    # 2 steps produce 4 and 16 particles <= 28, so recombination is bypassed completely.
    recomb_plan = CubatureValuationPlan(
        law,
        time_steps=2,
        recombination_mode="moment_recombine",
        recombination_degree=6,
        signature_degree=3,
        gaussian_degree=3,
        terminal_smoothing="none",
        compute_greeks=True,
        compute_vega=True,
    )
    exact_plan = CubatureValuationPlan(
        law,
        time_steps=2,
        recombination_mode="none",
        signature_degree=3,
        gaussian_degree=3,
        terminal_smoothing="none",
        compute_greeks=True,
        compute_vega=True,
    )
    spots = jnp.asarray([100.0, 90.0], dtype=jnp.float64)
    vols = jnp.asarray([0.22, 0.18], dtype=jnp.float64)
    corr = jnp.asarray([[1.0, 0.35], [0.35, 1.0]], dtype=jnp.float64)

    def payoff(s: Array) -> Array:
        return jnp.sqrt(s[:, 0] * s[:, 1])

    recomb_res = evaluate_recombined_wiener_cubature(
        recomb_plan, spots, vols, 0.04, 1.0, payoff, correlation=corr
    )
    exact_res = evaluate_recombined_wiener_cubature(
        exact_plan, spots, vols, 0.04, 1.0, payoff, correlation=corr
    )

    assert bool(recomb_res.successful)
    assert not bool(jnp.any(recomb_res.recombination.recombination_applied))
    assert float(recomb_res.recombination.max_moment_residual) == 0.0
    assert int(recomb_res.recombination.compressed_count) == int(
        recomb_res.recombination.expanded_count
    )
    assert recomb_res.delta is not None and exact_res.delta is not None
    assert recomb_res.gamma is not None and exact_res.gamma is not None
    assert recomb_res.vega is not None and exact_res.vega is not None
    np.testing.assert_allclose(
        float(recomb_res.price), float(exact_res.price), rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        recomb_res.delta, exact_res.delta, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        recomb_res.gamma, exact_res.gamma, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        recomb_res.vega, exact_res.vega, rtol=1.0e-12, atol=1.0e-12
    )


def test_basin_flux_prevents_recrossing_double_count_and_normalizes_by_a_time() -> None:
    law = _physical_law()
    dt = 0.1

    # State = [x, phase]; phase advances by dt per step.
    # Trajectory starts in A (x = -0.2 < calm=0.0), crosses lam0 = 0.5 on step 1
    # (x: -0.2 -> 0.2 -> 0.6), then bounces between 0.3 and 0.6 twice WITHOUT returning
    # below calm = 0.0. Only 1 crossing and 2 steps in state A may be counted per trajectory.
    def oscillating_drift(state: Array) -> Array:
        phase = state[1]
        dx = jnp.where(
            phase < 0.15,
            4.0,
            jnp.where(
                phase < 0.25,
                -3.0,
                jnp.where(
                    phase < 0.35,
                    3.0,
                    jnp.where(
                        phase < 0.45,
                        -3.0,
                        jnp.where(phase < 0.55, 3.0, 0.0),
                    ),
                ),
            ),
        )
        return jnp.asarray([dx, 1.0], dtype=jnp.float64)

    spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.2, 0.0], dtype=jnp.float64),
        drift=jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0e-16, 0.0], [0.0, 1.0e-16]], dtype=jnp.float64),
        time_step=dt,
        calm_threshold=0.0,
        crisis_threshold=3.0,
        interfaces=(0.5, 1.5),
        asset_weights=jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        drift_fn=oscillating_drift,
    )
    seed_positions = jnp.asarray(
        [[-0.2, 0.0], [0.6, 0.1], [1.8, 0.2], [3.2, 0.3]],
        dtype=jnp.float64,
    )
    seed_times = jnp.arange(4, dtype=jnp.float64) * dt
    seed_path = PathBuffer.from_trajectory(seed_positions, seed_times, capacity=16)
    plan = RareEventPathPlan(
        sampler="tps",
        move_kind="one-way-shooting",
        path_capacity=16,
        num_rounds=2,
        steps_per_round=3,
        burn_in_steps=1,
        flux_trajectories=4,
        flux_steps=10,
        committor_shoot_trials=2,
    )
    result = sample_financial_rare_events(
        spec,
        plan,
        key=jax.random.key(505),
        initial_paths=(seed_path,),
    )
    flux_est = result.reactive_flux
    assert bool(flux_est.valid)
    # 1 true first-crossing per trajectory (not 3 per trajectory).
    assert int(flux_est.crossing_count) == 4
    # 2 steps in overall state A per trajectory (total time = 4 * 2 * 0.1 = 0.8, not 4.0).
    np.testing.assert_allclose(float(flux_est.observation_time), 0.8, rtol=1.0e-12)
    np.testing.assert_allclose(float(flux_est.flux), 5.0, rtol=1.0e-12)


def test_stationary_a_density_validation_and_weighted_scale() -> None:
    law = _physical_law()

    # Unsupported state_dim > 1 must fail explicitly instead of silently falling back.
    with pytest.raises(ValueError, match="1D"):
        FinancialRareEventSpec(
            law,
            scenario_kind="barrier_knock_in",
            initial_state=jnp.asarray([-0.2, -0.2], dtype=jnp.float64),
            drift=jnp.asarray([-1.0, -1.0], dtype=jnp.float64),
            covariance=jnp.eye(2, dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            use_stationary_a_density=True,
        )

    # Custom drift_fn must fail explicitly with use_stationary_a_density=True.
    with pytest.raises(ValueError, match="drift_fn"):
        FinancialRareEventSpec(
            law,
            scenario_kind="barrier_knock_in",
            initial_state=jnp.asarray([-0.2], dtype=jnp.float64),
            drift=jnp.asarray([-1.0], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            use_stationary_a_density=True,
            drift_fn=lambda s: -s - 1.0,
        )

    # Non-restoring drift (mu_lambda >= 0) must fail explicitly.
    with pytest.raises(ValueError, match="restoring drift"):
        FinancialRareEventSpec(
            law,
            scenario_kind="barrier_knock_in",
            initial_state=jnp.asarray([-0.2], dtype=jnp.float64),
            drift=jnp.asarray([0.5], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            use_stationary_a_density=True,
        )

    with pytest.raises(ValueError, match="restoring drift"):
        FinancialRareEventSpec(
            law,
            scenario_kind="drawdown_cascade",
            initial_state=jnp.asarray([0.2], dtype=jnp.float64),
            drift=jnp.asarray([-0.5], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            use_stationary_a_density=True,
        )

    # Non-PD covariance must raise ValueError via phydrax.linalg Cholesky verification.
    with pytest.raises(ValueError, match="positive definite"):
        FinancialRareEventSpec(
            law,
            scenario_kind="drawdown_cascade",
            initial_state=jnp.asarray([0.2, 0.2], dtype=jnp.float64),
            drift=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0, 2.0], [2.0, 1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
        )

    # @checked enforces callable order_parameter_fn and drift_fn.
    with pytest.raises(TypeError):
        FinancialRareEventSpec(
            law,
            scenario_kind="barrier_knock_in",
            initial_state=jnp.asarray([-0.2], dtype=jnp.float64),
            drift=jnp.asarray([-1.0], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            # ty: ignore[invalid-argument-type]
            order_parameter_fn=42,
        )
    with pytest.raises(TypeError):
        FinancialRareEventSpec(
            law,
            scenario_kind="barrier_knock_in",
            initial_state=jnp.asarray([-0.2], dtype=jnp.float64),
            drift=jnp.asarray([-1.0], dtype=jnp.float64),
            covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
            time_step=0.08,
            calm_threshold=0.0,
            crisis_threshold=2.0,
            interfaces=(0.3, 1.0),
            # ty: ignore[invalid-argument-type]
            drift_fn=42,
        )

    # Weighted 1D specification with restoring drift (mu_lambda < 0) must be scale-invariant
    # with respect to asset_weights under use_stationary_a_density=True.
    weight = 2.5
    unit_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([-1.5], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
        asset_weights=jnp.asarray([1.0], dtype=jnp.float64),
        time_step=0.08,
        calm_threshold=0.0,
        crisis_threshold=1.5,
        interfaces=(0.3, 0.9),
        use_stationary_a_density=True,
    )
    weighted_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([-1.5], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
        asset_weights=jnp.asarray([weight], dtype=jnp.float64),
        time_step=0.08,
        calm_threshold=0.0,
        crisis_threshold=1.5 * weight,
        interfaces=(0.3 * weight, 0.9 * weight),
        use_stationary_a_density=True,
    )
    weighted_plan = RareEventPathPlan(
        sampler="tis",
        move_kind="one-way-shooting",
        path_capacity=96,
        num_rounds=16,
        steps_per_round=10,
        burn_in_steps=30,
        flux_trajectories=64,
        flux_steps=32,
    )
    unit_res = sample_financial_rare_events(
        unit_spec,
        weighted_plan,
        key=jax.random.key(606),
    )
    weighted_res = sample_financial_rare_events(
        weighted_spec,
        weighted_plan,
        key=jax.random.key(606),
    )
    assert bool(unit_res.successful)
    assert bool(weighted_res.successful)
    assert 0.0 < float(weighted_res.crossing_probability) < 0.25
    np.testing.assert_allclose(
        float(weighted_res.crossing_probability),
        float(unit_res.crossing_probability),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        float(weighted_res.most_probable_log_weight),
        float(unit_res.most_probable_log_weight),
        rtol=1.0e-10,
        atol=1.0e-10,
    )


def test_tilted_brownian_bridge_weight_scaling_and_edge_cases() -> None:
    law = _physical_law()
    mu = -1.5
    sigma = 1.0
    dt = 0.25  # Coarse dt where Brownian bridge correction is essential.
    horizon_steps = 40
    horizon = horizon_steps * dt
    weight = 3.0
    x0 = -0.1
    barrier_x = 3.0
    exact_reflection = _reflection_principle_finite_horizon(
        barrier_x - x0,
        mu,
        sigma,
        horizon,
    )
    weighted_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([x0], dtype=jnp.float64),
        drift=jnp.asarray([mu], dtype=jnp.float64),
        covariance=jnp.asarray([[sigma * sigma]], dtype=jnp.float64),
        asset_weights=jnp.asarray([weight], dtype=jnp.float64),
        time_step=dt,
        calm_threshold=0.0,
        crisis_threshold=barrier_x * weight,
        interfaces=(0.3 * weight, 1.5 * weight),
    )
    tilted_weighted = estimate_tilted_rare_event_probability(
        weighted_spec,
        key=jax.random.key(707),
        horizon_steps=horizon_steps,
        num_paths=4096,
        brownian_bridge_correction=True,
        stop_tilt_at_hit=True,
    )
    assert bool(tilted_weighted.successful)
    assert (
        abs(float(tilted_weighted.probability) - exact_reflection) / exact_reflection
        < 0.15
    )

    # Brownian bridge correction must be refused when order_parameter_fn is provided.
    custom_op_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([-1.5], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
        time_step=0.1,
        calm_threshold=0.0,
        crisis_threshold=2.0,
        interfaces=(0.5, 1.2),
        order_parameter_fn=lambda s: s[..., 0] ** 3 + s[..., 0],
    )
    with pytest.raises(ValueError, match="order_parameter_fn"):
        estimate_tilted_rare_event_probability(
            custom_op_spec,
            key=jax.random.key(708),
            horizon_steps=20,
            num_paths=64,
            brownian_bridge_correction=True,
        )

    # num_paths < 2 must raise ValueError (ddof=1 requires at least 2 paths).
    with pytest.raises(ValueError, match="at least 2"):
        estimate_tilted_rare_event_probability(
            weighted_spec,
            key=jax.random.key(709),
            horizon_steps=10,
            num_paths=1,
        )

    # Zero hitting paths must return NaN most_probable_crisis_path and valid=False.
    impossible_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-1.0], dtype=jnp.float64),
        drift=jnp.asarray([-2.0], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0e-4]], dtype=jnp.float64),
        time_step=0.05,
        calm_threshold=0.0,
        crisis_threshold=50.0,
        interfaces=(1.0, 10.0),
    )
    zero_hit = estimate_tilted_rare_event_probability(
        impossible_spec,
        key=jax.random.key(710),
        horizon_steps=5,
        num_paths=16,
        tilt_control=jnp.asarray([0.0], dtype=jnp.float64),
    )
    assert not bool(zero_hit.valid)
    assert not bool(zero_hit.successful)
    assert float(zero_hit.hit_fraction_proposal) == 0.0
    assert bool(jnp.all(jnp.isnan(zero_hit.most_probable_crisis_path)))

    # Under zero tilt (where Girsanov log(dP/dQ) == 0 identically), most_probable_crisis_path
    # must still pick the hitting trajectory with highest actual target transition log-density.
    easy_spec = FinancialRareEventSpec(
        law,
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([0.0], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
        time_step=0.1,
        calm_threshold=0.0,
        crisis_threshold=0.4,
        interfaces=(0.1, 0.25),
    )
    zero_tilt_res = estimate_tilted_rare_event_probability(
        easy_spec,
        key=jax.random.key(711),
        horizon_steps=12,
        num_paths=128,
        tilt_control=jnp.asarray([0.0], dtype=jnp.float64),
    )
    assert bool(zero_tilt_res.successful)
    best_traj = zero_tilt_res.most_probable_crisis_path
    assert best_traj.shape == (13, 1)
    assert bool(jnp.all(jnp.isfinite(best_traj)))
    assert float(jnp.max(easy_spec.order_parameter(best_traj))) >= 0.4
    # Recompute target transition sum of squared increments for the chosen trajectory:
    # the most probable zero-drift hitting path must have small action (close to the
    # minimum-action straight ramp to the barrier: (0.5)^2 / (12 * 0.1) ~ 0.21).
    increments = jnp.diff(best_traj[:, 0])
    scaled_action = float(jnp.sum(increments * increments) / (2.0 * easy_spec.time_step))
    assert scaled_action < 3.5


def test_tilted_rare_event_estimate_refuses_nonfinite_paths() -> None:
    spec = FinancialRareEventSpec(
        _physical_law(),
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1]),
        drift=jnp.asarray([0.0]),
        covariance=jnp.asarray([[1.0]]),
        time_step=0.1,
        calm_threshold=0.0,
        crisis_threshold=0.2,
        interfaces=(0.1,),
        drift_fn=lambda state: jnp.where(state < -0.35, jnp.nan, 0.0),
    )
    result = estimate_tilted_rare_event_probability(
        spec,
        key=jax.random.key(712),
        horizon_steps=3,
        num_paths=48,
        tilt_control=jnp.asarray([0.0]),
    )
    assert not bool(result.successful)
    assert bool(jnp.any(result.measure_change.valid))
    assert bool(jnp.any(~result.measure_change.valid))
    assert bool(jnp.isnan(result.probability))
    assert bool(jnp.isnan(result.standard_error))
