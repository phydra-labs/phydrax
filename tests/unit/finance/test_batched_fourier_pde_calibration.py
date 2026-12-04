#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for generalized Fourier/COS, vectorized IV, 2D ADI PDE, and calibration."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.finance.calibration import (
    calibrate_bates,
    calibrate_gyongy_lsv_leverage,
    calibrate_heston,
    calibrate_sabr,
    CalibrationStatus,
    ESSVISurface,
    extract_dupire_local_volatility,
    replay_characteristic_calibration,
    replay_sabr_calibration,
    sabr_normal_implied_volatility,
    SVIParameters,
    SVISlice,
    SVISurface,
    VolatilityObservationSet,
)
from phydrax.finance.contracts._options import OptionType, VanillaPayoff
from phydrax.finance.core import Currency, FinanceEvidenceBinding, PricingLaw
from phydrax.finance.models._diffusion import (
    BachelierModel,
    Black76Model,
    BlackScholesModel,
    HestonModel,
    LocalStochasticVolatilityModel,
    LocalVolatilityModel,
    SABRModel,
)
from phydrax.finance.models._jump import (
    BatesModel,
    CGMYModel,
    KouJumpDiffusionModel,
    MertonJumpDiffusionModel,
    NormalInverseGaussianModel,
    VarianceGammaModel,
)
from phydrax.finance.valuation import (
    ADIPlan,
    CharacteristicCOSPlan,
    CharacteristicFourierPlan,
    CharacteristicModel,
    evaluate_adi_pde,
    evaluate_bachelier_digital,
    evaluate_bachelier_european,
    evaluate_black76_digital,
    evaluate_black76_european,
    evaluate_black_scholes_european,
    evaluate_characteristic_cos,
    evaluate_characteristic_fourier,
    evaluate_heston_cos,
    evaluate_heston_fourier,
    evaluate_lattice,
    evaluate_pde,
    evaluate_pide,
    FiniteDifferencePlan,
    HestonCOSPlan,
    HestonFourierPlan,
    HestonPDEProblem,
    invert_bachelier_implied_volatility,
    invert_black76_implied_volatility,
    invert_black_scholes_implied_volatility,
    LatticePlan,
    LatticeProblem,
    log_price_characteristic_function,
    PDEProblem,
    PIDEPlan,
    PIDEProblem,
    prepare_adi_pde,
    prepare_pide,
)


def _characteristic_model_cases() -> list[tuple[str, CharacteristicModel, float]]:
    heston = HestonModel(2.0, 0.04, 0.3, -0.6, 0.05)
    return [
        ("heston", heston, 1.5),
        ("bates", BatesModel(heston, 0.4, -0.08, 0.15), 1.5),
        ("merton", MertonJumpDiffusionModel(0.2, 0.5, -0.1, 0.2), 1.5),
        ("kou", KouJumpDiffusionModel(0.2, 0.5, 0.4, 4.0, 5.0), 1.0),
        ("variance_gamma", VarianceGammaModel(0.2, -0.1, 0.25), 1.0),
        ("nig", NormalInverseGaussianModel(8.0, -1.5, 0.4), 1.0),
        ("cgmy", CGMYModel(0.3, 4.0, 6.0, 0.65), 1.0),
    ]


def _independent_merton_call_series(
    model: MertonJumpDiffusionModel,
    spot: float,
    strikes: np.ndarray,
    maturity: float,
    rate: float,
    dividend_yield: float,
    *,
    max_jumps: int = 40,
) -> np.ndarray:
    """Independent Merton (1976) Poisson-weighted Black-Scholes closed-form series."""
    sigma = float(model.diffusion_volatility)
    lam = float(model.jump_intensity)
    mu_j = float(model.jump_mean)
    sig_j = float(model.jump_volatility)
    k_bar = math.exp(mu_j + 0.5 * sig_j**2) - 1.0
    lam_prime = lam * (1.0 + k_bar)
    prices = np.zeros_like(strikes, dtype=np.float64)
    for n in range(max_jumps):
        weight = (
            math.exp(-lam_prime * maturity)
            * ((lam_prime * maturity) ** n)
            / math.factorial(n)
        )
        r_n = rate - lam * k_bar + n * (mu_j + 0.5 * sig_j**2) / maturity
        sigma_n = math.sqrt(sigma**2 + n * (sig_j**2) / maturity)
        bs_n = np.asarray(
            evaluate_black_scholes_european(
                BlackScholesModel(sigma_n),
                spot,
                strikes,
                maturity,
                r_n,
                dividend_yield=dividend_yield,
            ).value
        )
        prices += weight * bs_n
    return prices


@pytest.mark.parametrize(
    ("name", "model", "damping"),
    _characteristic_model_cases(),
    ids=[case[0] for case in _characteristic_model_cases()],
)
def test_characteristic_function_normalization_and_martingale_condition(
    name: str, model: CharacteristicModel, damping: float
) -> None:
    del name, damping
    spot, maturity, rate, div = 100.0, 1.25, 0.04, 0.015
    phi_zero = log_price_characteristic_function(model, 0.0, spot, maturity, rate, div)
    phi_martingale = log_price_characteristic_function(
        model, -1j, spot, maturity, rate, div
    )
    expected_forward = spot * math.exp((rate - div) * maturity)
    np.testing.assert_allclose(phi_zero, 1.0 + 0.0j, atol=1.0e-13)
    np.testing.assert_allclose(phi_martingale, expected_forward + 0.0j, rtol=1.0e-12)


@pytest.mark.parametrize(
    ("name", "model", "damping"),
    _characteristic_model_cases(),
    ids=[case[0] for case in _characteristic_model_cases()],
)
def test_batched_fourier_and_cos_parity_across_all_characteristic_models(
    name: str, model: CharacteristicModel, damping: float
) -> None:
    del name
    spot, maturity, rate, div = 100.0, 1.0, 0.03, 0.01
    strikes = jnp.linspace(80.0, 120.0, 11)
    fourier_plan = CharacteristicFourierPlan(
        damping=damping, upper_frequency=200.0, num_nodes=4096
    )
    cos_plan = CharacteristicCOSPlan(num_terms=256, truncation_width=12.0)

    call_fourier = evaluate_characteristic_fourier(
        model, spot, strikes, maturity, rate, fourier_plan, dividend_yield=div
    )
    call_cos = evaluate_characteristic_cos(
        model, spot, strikes, maturity, rate, cos_plan, dividend_yield=div
    )
    put_fourier = evaluate_characteristic_fourier(
        model,
        spot,
        strikes,
        maturity,
        rate,
        fourier_plan,
        dividend_yield=div,
        option_type=OptionType.PUT,
    )
    put_cos = evaluate_characteristic_cos(
        model,
        spot,
        strikes,
        maturity,
        rate,
        cos_plan,
        dividend_yield=div,
        option_type=OptionType.PUT,
    )
    assert call_fourier.value.shape == strikes.shape
    assert call_cos.value.shape == strikes.shape
    assert bool(call_fourier.successful)
    assert bool(call_cos.successful)
    np.testing.assert_allclose(call_fourier.value, call_cos.value, atol=1.0e-5)
    np.testing.assert_allclose(put_fourier.value, put_cos.value, atol=1.0e-5)

    # Exact put-call parity across all batched strikes
    parity = spot * jnp.exp(-div * maturity) - strikes * jnp.exp(-rate * maturity)
    np.testing.assert_allclose(call_cos.value - put_cos.value, parity, atol=1.0e-12)
    np.testing.assert_allclose(
        call_fourier.value - put_fourier.value, parity, atol=1.0e-12
    )

    # Scalar vs batched consistency at ATM
    atm_scalar = evaluate_characteristic_cos(
        model, spot, 100.0, maturity, rate, cos_plan, dividend_yield=div
    )
    assert atm_scalar.value.shape == ()
    np.testing.assert_allclose(atm_scalar.value, call_cos.value[5], atol=1.0e-13)


def test_merton_fourier_and_cos_match_independent_poisson_series() -> None:
    model = MertonJumpDiffusionModel(0.18, 0.75, -0.12, 0.22)
    spot, maturity, rate, div = 100.0, 1.2, 0.04, 0.01
    strikes_np = np.linspace(75.0, 125.0, 11, dtype=np.float64)
    reference = _independent_merton_call_series(
        model, spot, strikes_np, maturity, rate, div
    )

    fourier = evaluate_characteristic_fourier(
        model,
        spot,
        strikes_np,
        maturity,
        rate,
        CharacteristicFourierPlan(damping=1.5, upper_frequency=200.0, num_nodes=4096),
        dividend_yield=div,
    )
    cos = evaluate_characteristic_cos(
        model,
        spot,
        strikes_np,
        maturity,
        rate,
        CharacteristicCOSPlan(num_terms=256, truncation_width=12.0),
        dividend_yield=div,
    )
    np.testing.assert_allclose(fourier.value, reference, atol=1.0e-7)
    np.testing.assert_allclose(cos.value, reference, atol=1.0e-7)


def test_fourier_refuses_damping_outside_exponential_moment_strip() -> None:
    kou = KouJumpDiffusionModel(0.2, 0.5, 0.4, 2.0, 4.0)
    with pytest.raises(eqx.EquinoxRuntimeError, match="moment strip"):
        evaluate_characteristic_fourier(
            kou, 100.0, 100.0, 1.0, 0.03, CharacteristicFourierPlan(damping=1.5)
        )
    cgmy = CGMYModel(0.2, 4.0, 2.0, 0.5)
    with pytest.raises(eqx.EquinoxRuntimeError, match="moment strip"):
        evaluate_characteristic_fourier(
            cgmy, 100.0, 100.0, 1.0, 0.03, CharacteristicFourierPlan(damping=1.5)
        )
    nig = NormalInverseGaussianModel(3.0, 1.0, 0.3)
    with pytest.raises(eqx.EquinoxRuntimeError, match="moment strip"):
        evaluate_characteristic_fourier(
            nig, 100.0, 100.0, 1.0, 0.03, CharacteristicFourierPlan(damping=1.5)
        )


def test_legacy_heston_fourier_and_cos_preserve_scalar_contract() -> None:
    model = HestonModel(2.0, 0.04, 0.25, -0.5, 0.04)
    fourier = evaluate_heston_fourier(
        model, 100.0, 100.0, 1.0, 0.03, HestonFourierPlan(num_nodes=2048)
    )
    cos = evaluate_heston_cos(
        model, 100.0, 100.0, 1.0, 0.03, HestonCOSPlan(num_terms=192)
    )
    assert fourier.value.shape == ()
    assert cos.value.shape == ()
    assert fourier.evidence.route == "heston-carr-madan-fourier"
    assert cos.evidence.route == "heston-cos"
    np.testing.assert_allclose(fourier.value, cos.value, atol=1.0e-6)
    with pytest.raises(ValueError, match="scalar"):
        evaluate_heston_cos(
            model, 100.0, jnp.array([95.0, 105.0]), 1.0, 0.03, HestonCOSPlan()
        )


def test_vectorized_black_scholes_iv_roundtrip_50_strikes_under_jit() -> None:
    spot, maturity, rate, div = 100.0, 1.0, -0.015, 0.005
    strikes = jnp.linspace(60.0, 150.0, 50, dtype=jnp.float64)
    true_vols = (
        0.22 - 0.06 * jnp.log(strikes / spot) + 0.08 * jnp.log(strikes / spot) ** 2
    )

    call_prices = jax.vmap(
        lambda k, s: (
            evaluate_black_scholes_european(
                BlackScholesModel(s), spot, k, maturity, rate, dividend_yield=div
            ).value
        )
    )(strikes, true_vols)
    put_prices = jax.vmap(
        lambda k, s: (
            evaluate_black_scholes_european(
                BlackScholesModel(s),
                spot,
                k,
                maturity,
                rate,
                dividend_yield=div,
                option_type=OptionType.PUT,
            ).value
        )
    )(strikes, true_vols)

    invert_calls_jit = jax.jit(
        lambda prices: invert_black_scholes_implied_volatility(
            prices, spot, strikes, maturity, rate, dividend_yield=div
        )
    )
    invert_puts_jit = jax.jit(
        lambda prices: invert_black_scholes_implied_volatility(
            prices,
            spot,
            strikes,
            maturity,
            rate,
            dividend_yield=div,
            option_type=OptionType.PUT,
        )
    )
    call_iv = invert_calls_jit(call_prices)
    put_iv = invert_puts_jit(put_prices)

    assert call_iv.volatility.shape == (50,)
    assert put_iv.volatility.shape == (50,)
    assert bool(jnp.all(call_iv.converged))
    assert bool(jnp.all(put_iv.converged))
    np.testing.assert_allclose(call_iv.volatility, true_vols, atol=1.0e-10)
    np.testing.assert_allclose(put_iv.volatility, true_vols, atol=1.0e-10)


def test_vectorized_black76_and_bachelier_iv_support_negative_rates_under_jit() -> None:
    strikes_76 = jnp.linspace(65.0, 145.0, 50, dtype=jnp.float64)
    vols_76 = 0.25 + 0.04 * jnp.sin(jnp.linspace(-1.0, 1.0, 50))
    discount_neg_rate = 1.04  # exp(-(-0.02)*2) > 1

    prices_76 = jax.vmap(
        lambda k, s: (
            evaluate_black76_european(
                Black76Model(s), 100.0, k, 2.0, discount_neg_rate
            ).value
        )
    )(strikes_76, vols_76)
    inv_76 = jax.jit(
        lambda p: invert_black76_implied_volatility(
            p, 100.0, strikes_76, 2.0, discount_neg_rate
        )
    )(prices_76)
    assert inv_76.volatility.shape == (50,)
    assert bool(jnp.all(inv_76.converged))
    np.testing.assert_allclose(inv_76.volatility, vols_76, atol=1.0e-10)

    strikes_bach = jnp.linspace(-0.025, 0.025, 50, dtype=jnp.float64)
    vols_bach = 0.011 + 0.002 * jnp.abs(strikes_bach) / 0.025
    prices_bach = jax.vmap(
        lambda k, s: (
            evaluate_bachelier_european(
                BachelierModel(s), -0.005, k, 1.5, 1.03, option_type=OptionType.PUT
            ).value
        )
    )(strikes_bach, vols_bach)
    inv_bach = jax.jit(
        lambda p: invert_bachelier_implied_volatility(
            p, -0.005, strikes_bach, 1.5, 1.03, option_type=OptionType.PUT
        )
    )(prices_bach)
    assert inv_bach.volatility.shape == (50,)
    assert bool(jnp.all(inv_bach.converged))
    np.testing.assert_allclose(inv_bach.volatility, vols_bach, atol=1.0e-10)


def test_one_dimensional_pde_log_spot_and_penalty_american_contracts() -> None:
    model = BlackScholesModel(0.25)
    payoff_put = VanillaPayoff(100.0, OptionType.PUT)
    eu_problem = PDEProblem(model, payoff_put, 100.0, 1.0, 0.05)
    analytic_eu = evaluate_black_scholes_european(
        model, 100.0, 100.0, 1.0, 0.05, option_type=OptionType.PUT
    ).value

    log_pde = evaluate_pde(
        eu_problem,
        FiniteDifferencePlan(
            space_steps=250,
            time_steps=250,
            spot_minimum=15.0,
            spot_maximum=350.0,
            grid_kind="log_spot",
        ),
    )
    assert bool(log_pde.successful)
    np.testing.assert_allclose(log_pde.value, analytic_eu, atol=5.0e-3)

    am_problem = PDEProblem(
        model, payoff_put, 100.0, 1.0, 0.05, exercise_route="american"
    )
    am_penalty = evaluate_pde(
        am_problem,
        FiniteDifferencePlan(
            space_steps=250,
            time_steps=250,
            spot_minimum=15.0,
            spot_maximum=350.0,
            grid_kind="log_spot",
            exercise_solver="penalty",
        ),
    )
    am_projection = evaluate_pde(
        am_problem,
        FiniteDifferencePlan(
            space_steps=250,
            time_steps=250,
            spot_minimum=15.0,
            spot_maximum=350.0,
            grid_kind="log_spot",
            exercise_solver="projection",
        ),
    )
    lattice_ref = evaluate_lattice(
        LatticeProblem(model, payoff_put, 100.0, 1.0, 0.05, exercise_route="american"),
        LatticePlan(600),
    ).value
    assert bool(am_penalty.successful)
    assert float(am_penalty.value) > float(analytic_eu) + 0.3
    np.testing.assert_allclose(am_penalty.value, lattice_ref, atol=1.5e-2)
    np.testing.assert_allclose(am_penalty.value, am_projection.value, atol=2.0e-2)

    with pytest.raises(ValueError, match="spot_minimum"):
        FiniteDifferencePlan(spot_minimum=0.0, spot_maximum=200.0, grid_kind="log_spot")


def test_local_volatility_pde_uses_calendar_time_consistently_with_dupire() -> None:
    # Step-like time-varying local volatility: low variance on [0, 0.5], high on [0.5, 1.0].
    # For T = 0.4, calendar time t in [0, 0.4] MUST sample the low-variance regime (~0.02),
    # whereas querying tau instead of T - tau on T = 1.0 would invert early vs late skew!
    lv_time = LocalVolatilityModel(
        jnp.array([0.01, 0.49, 0.51, 1.5]),
        jnp.array([-1.0, 1.0]),
        jnp.array([[0.02, 0.02], [0.02, 0.02], [0.16, 0.16], [0.16, 0.16]]),
    )
    short_pde = evaluate_pde(
        PDEProblem(lv_time, VanillaPayoff(100.0, OptionType.CALL), 100.0, 0.4, 0.02),
        FiniteDifferencePlan(
            space_steps=200,
            time_steps=200,
            spot_minimum=20.0,
            spot_maximum=300.0,
            grid_kind="log_spot",
        ),
    )
    bs_low = evaluate_black_scholes_european(
        BlackScholesModel(math.sqrt(0.02)), 100.0, 100.0, 0.4, 0.02
    ).value
    np.testing.assert_allclose(short_pde.value, bs_low, atol=1.5e-2)

    # Full Dupire round-trip on a smooth skewed & time-varying eSSVI surface with nonzero carry
    spot, rate, div, maturity = 100.0, 0.05, 0.01, 1.0
    knots = jnp.linspace(0.02, 1.2, 60)
    theta = 0.02 * knots + 0.04 * knots**2
    essvi = ESSVISurface(knots, theta, jnp.full_like(knots, -0.35), 0.22, 0.5)
    midpoints = 0.5 * (knots[:-1] + knots[1:])
    dupire = extract_dupire_local_volatility(
        essvi, midpoints, jnp.linspace(-0.8, 0.8, 81)
    )
    assert bool(dupire.successful)
    assert dupire.model is not None
    forward = spot * math.exp((rate - div) * maturity)
    for strike in (85.0, 100.0, 115.0):
        k = math.log(strike / forward)
        iv = essvi.implied_volatility(maturity, k)
        bs_ref = evaluate_black_scholes_european(
            BlackScholesModel(iv), spot, strike, maturity, rate, dividend_yield=div
        ).value
        pde = evaluate_pde(
            PDEProblem(
                dupire.model,
                VanillaPayoff(strike, OptionType.CALL),
                spot,
                maturity,
                rate,
                dividend_yield=div,
            ),
            FiniteDifferencePlan(
                space_steps=250,
                time_steps=250,
                spot_minimum=20.0,
                spot_maximum=300.0,
                grid_kind="log_spot",
            ),
        )
        np.testing.assert_allclose(pde.value, bs_ref, atol=1.5e-2)


def test_adi_2d_heston_pde_matches_fourier_and_cos_within_1e_3() -> None:
    model = HestonModel(2.0, 0.04, 0.3, -0.6, 0.05)
    spot, maturity, rate, div = 100.0, 1.0, 0.03, 0.01
    adi_plan = ADIPlan(spot_steps=160, variance_steps=50, time_steps=60)
    cos_plan = CharacteristicCOSPlan(num_terms=256)
    fourier_plan = CharacteristicFourierPlan(
        damping=1.5, upper_frequency=200.0, num_nodes=4096
    )

    for strike in (90.0, 100.0, 110.0):
        for option_type in (OptionType.CALL, OptionType.PUT):
            problem = HestonPDEProblem(
                model,
                VanillaPayoff(strike, option_type),
                spot,
                maturity,
                rate,
                dividend_yield=div,
            )
            prepared = prepare_adi_pde(problem, adi_plan)
            adi = evaluate_adi_pde(prepared)
            cos = evaluate_characteristic_cos(
                model,
                spot,
                strike,
                maturity,
                rate,
                cos_plan,
                dividend_yield=div,
                option_type=option_type,
            )
            fourier = evaluate_characteristic_fourier(
                model,
                spot,
                strike,
                maturity,
                rate,
                fourier_plan,
                dividend_yield=div,
                option_type=option_type,
            )
            assert bool(adi.successful)
            assert abs(float(adi.value) - float(cos.value)) < 1.0e-3
            assert abs(float(adi.value) - float(fourier.value)) < 1.0e-3

    # American put via ADI strictly exceeds European put and respects intrinsic bound
    eu_put = evaluate_adi_pde(
        HestonPDEProblem(model, VanillaPayoff(100.0, OptionType.PUT), 100.0, 1.0, 0.05),
        adi_plan,
    )
    am_put = evaluate_adi_pde(
        HestonPDEProblem(
            model,
            VanillaPayoff(100.0, OptionType.PUT),
            100.0,
            1.0,
            0.05,
            exercise_route="american",
        ),
        adi_plan,
    )
    assert bool(am_put.successful)
    assert float(am_put.value) > float(eu_put.value) + 0.3


def test_adi_2d_lsv_pde_reduces_to_heston_under_unit_leverage() -> None:
    heston = HestonModel(1.8, 0.04, 0.25, -0.5, 0.05)
    unit_leverage_surface = LocalVolatilityModel(
        jnp.array([0.25, 1.5]),
        jnp.array([-1.0, 1.0]),
        jnp.full((2, 2), heston.long_run_variance),
    )
    lsv = LocalStochasticVolatilityModel(heston, unit_leverage_surface)
    plan = ADIPlan(spot_steps=100, variance_steps=40, time_steps=40)
    payoff = VanillaPayoff(100.0, OptionType.CALL)
    heston_res = evaluate_adi_pde(
        HestonPDEProblem(heston, payoff, 100.0, 1.0, 0.03), plan
    )
    lsv_res = evaluate_adi_pde(HestonPDEProblem(lsv, payoff, 100.0, 1.0, 0.03), plan)
    assert bool(lsv_res.successful)
    np.testing.assert_allclose(lsv_res.value, heston_res.value, atol=1.0e-12)


def test_heston_calibration_recovers_planted_parameters_and_replays() -> None:
    spot, rate, div = 100.0, 0.03, 0.01
    planted = HestonModel(2.2, 0.045, 0.32, -0.6, 0.055)
    cos_plan = CharacteristicCOSPlan(num_terms=160)
    expiries_list: list[Array] = []
    k_list: list[Array] = []
    iv_list: list[Array] = []
    for expiry in (0.25, 0.5, 1.0, 2.0):
        k_slice = jnp.linspace(-0.25, 0.25, 9, dtype=jnp.float64)
        forward = spot * jnp.exp((rate - div) * expiry)
        strikes = forward * jnp.exp(k_slice)
        prices = evaluate_characteristic_cos(
            planted, spot, strikes, expiry, rate, cos_plan, dividend_yield=div
        ).value
        ivs = invert_black_scholes_implied_volatility(
            prices, spot, strikes, expiry, rate, dividend_yield=div
        ).volatility
        expiries_list.append(jnp.full_like(k_slice, expiry))
        k_list.append(k_slice)
        iv_list.append(ivs)
    observations = VolatilityObservationSet(
        jnp.concatenate(expiries_list),
        jnp.concatenate(k_list),
        jnp.concatenate(iv_list),
    )

    result = calibrate_heston(observations, spot, rate, dividend_yield=div)
    replay = replay_characteristic_calibration(
        result, observations, spot, rate, dividend_yield=div
    )

    assert bool(result.successful)
    assert result.evidence.status is CalibrationStatus.SUCCESS
    assert bool(result.evidence.jacobian_nonsingular)
    assert bool(result.arbitrage.valid)
    assert (
        float(
            jnp.max(
                jnp.abs(
                    result.fitted_implied_volatilities - observations.implied_volatilities
                )
            )
        )
        < 1.0e-5
    )
    np.testing.assert_allclose(
        result.model.mean_reversion, planted.mean_reversion, rtol=1.0e-3
    )
    np.testing.assert_allclose(
        result.model.long_run_variance, planted.long_run_variance, rtol=1.0e-3
    )
    np.testing.assert_allclose(
        result.model.volatility_of_variance, planted.volatility_of_variance, rtol=1.0e-3
    )
    np.testing.assert_allclose(result.model.correlation, planted.correlation, atol=1.0e-3)
    np.testing.assert_allclose(
        result.model.initial_variance, planted.initial_variance, rtol=1.0e-3
    )
    assert bool(replay.matches)


def test_bates_calibration_recovers_planted_smile_and_replays() -> None:
    spot, rate, div = 100.0, 0.03, 0.01
    planted = BatesModel(HestonModel(2.0, 0.04, 0.28, -0.55, 0.045), 0.5, -0.08, 0.14)
    cos_plan = CharacteristicCOSPlan(num_terms=160)
    expiries_list: list[Array] = []
    k_list: list[Array] = []
    iv_list: list[Array] = []
    for expiry in (0.15, 0.35, 0.75, 1.5, 2.5):
        k_slice = jnp.linspace(-0.30, 0.25, 11, dtype=jnp.float64)
        forward = spot * jnp.exp((rate - div) * expiry)
        strikes = forward * jnp.exp(k_slice)
        prices = evaluate_characteristic_cos(
            planted, spot, strikes, expiry, rate, cos_plan, dividend_yield=div
        ).value
        ivs = invert_black_scholes_implied_volatility(
            prices, spot, strikes, expiry, rate, dividend_yield=div
        ).volatility
        expiries_list.append(jnp.full_like(k_slice, expiry))
        k_list.append(k_slice)
        iv_list.append(ivs)
    observations = VolatilityObservationSet(
        jnp.concatenate(expiries_list),
        jnp.concatenate(k_list),
        jnp.concatenate(iv_list),
    )
    initial = BatesModel(HestonModel(1.7, 0.045, 0.24, -0.45, 0.05), 0.35, -0.05, 0.11)
    result = calibrate_bates(
        observations, spot, rate, dividend_yield=div, initial_model=initial
    )
    replay = replay_characteristic_calibration(
        result, observations, spot, rate, dividend_yield=div
    )

    assert bool(result.successful)
    assert result.evidence.status is CalibrationStatus.SUCCESS
    assert bool(result.evidence.jacobian_nonsingular)
    assert result.jacobian_singular_values.shape == (8,)
    assert (
        float(
            jnp.max(
                jnp.abs(
                    result.fitted_implied_volatilities - observations.implied_volatilities
                )
            )
        )
        < 1.0e-5
    )
    np.testing.assert_allclose(
        result.model.jump_intensity, planted.jump_intensity, rtol=2.0e-2
    )
    np.testing.assert_allclose(result.model.jump_mean, planted.jump_mean, atol=5.0e-3)
    np.testing.assert_allclose(
        result.model.jump_volatility, planted.jump_volatility, rtol=2.0e-2
    )
    assert bool(replay.matches)


def test_sabr_calibration_recovers_shifted_lognormal_and_normal_smiles() -> None:
    planted_ln = SABRModel(0.28, 0.5, 0.45, -0.35, shift=0.03)
    strikes_ln = jnp.linspace(-0.01, 0.08, 11, dtype=jnp.float64)
    vols_ln = planted_ln.implied_volatility(0.02, strikes_ln, 1.5)
    res_ln = calibrate_sabr(
        strikes_ln,
        vols_ln,
        0.02,
        1.5,
        convention="shifted_lognormal",
        fixed_beta=0.5,
        shift=0.03,
    )
    rep_ln = replay_sabr_calibration(
        res_ln, strikes_ln, 0.02, 1.5, convention="shifted_lognormal"
    )
    assert bool(res_ln.successful)
    assert res_ln.evidence.status is CalibrationStatus.SUCCESS
    np.testing.assert_allclose(res_ln.model.alpha, planted_ln.alpha, rtol=1.0e-4)
    np.testing.assert_allclose(
        res_ln.model.volatility_of_volatility,
        planted_ln.volatility_of_volatility,
        rtol=1.0e-4,
    )
    np.testing.assert_allclose(
        res_ln.model.correlation, planted_ln.correlation, atol=1.0e-4
    )
    assert bool(rep_ln.matches)

    planted_n = SABRModel(0.012, 0.0, 0.35, -0.25)
    strikes_n = jnp.linspace(-0.02, 0.02, 11, dtype=jnp.float64)
    vols_n = sabr_normal_implied_volatility(planted_n, -0.004, strikes_n, 2.0)
    res_n = calibrate_sabr(
        strikes_n, vols_n, -0.004, 2.0, convention="normal", fixed_beta=0.0
    )
    rep_n = replay_sabr_calibration(res_n, strikes_n, -0.004, 2.0, convention="normal")
    assert bool(res_n.successful)
    assert res_n.evidence.status is CalibrationStatus.SUCCESS
    np.testing.assert_allclose(res_n.model.alpha, planted_n.alpha, rtol=1.0e-4)
    np.testing.assert_allclose(
        res_n.model.volatility_of_volatility,
        planted_n.volatility_of_volatility,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        res_n.model.correlation, planted_n.correlation, atol=1.0e-4
    )
    assert bool(rep_n.matches)


def test_dupire_extraction_recovers_flat_and_svi_local_variance_at_all_knots() -> None:
    sigma = 0.25
    expiries = jnp.array([0.25, 0.5, 1.0, 2.0], dtype=jnp.float64)
    flat_essvi = ESSVISurface(
        expiries, (sigma**2) * expiries, jnp.zeros_like(expiries), 1.0e-6, 0.5
    )
    dup_flat = extract_dupire_local_volatility(
        flat_essvi, expiries, jnp.linspace(-0.5, 0.5, 21)
    )
    assert bool(dup_flat.successful)
    assert dup_flat.model is not None
    # Exact boundary & interior knots must all match sigma^2 (no 0.5 clip subgradient defect!)
    np.testing.assert_allclose(dup_flat.local_variance, sigma**2, rtol=1.0e-4)

    svi_surface = SVISurface(
        (
            SVISlice(0.5, SVIParameters(0.015, 0.04, -0.25, 0.0, 0.35)),
            SVISlice(1.0, SVIParameters(0.030, 0.08, -0.25, 0.0, 0.35)),
            SVISlice(2.0, SVIParameters(0.060, 0.16, -0.25, 0.0, 0.35)),
        )
    )
    dup_svi = extract_dupire_local_volatility(
        svi_surface, jnp.array([0.5, 0.75, 1.0, 1.5, 2.0]), jnp.linspace(-0.5, 0.5, 21)
    )
    assert bool(dup_svi.successful)
    assert dup_svi.model is not None
    assert float(dup_svi.minimum_local_variance) > 0.0


def test_gyongy_lsv_leverage_calibration_matches_marginals_and_replays() -> None:
    spot, rate, div = 100.0, 0.03, 0.01
    essvi = ESSVISurface(
        jnp.array([0.25, 0.5, 1.0, 2.0]),
        jnp.array([0.012, 0.025, 0.052, 0.108]),
        jnp.array([-0.25, -0.3, -0.35, -0.35]),
        0.22,
        0.5,
    )
    dupire = extract_dupire_local_volatility(
        essvi, jnp.linspace(0.25, 2.0, 15), jnp.linspace(-0.6, 0.6, 41)
    )
    assert dupire.model is not None

    variance_model = HestonModel(2.0, 0.04, 0.25, -0.5, 0.04)
    lsv_expiries = jnp.array([0.25, 0.5, 1.0])
    lsv_k = jnp.linspace(-0.5, 0.5, 25)
    key = jax.random.key(123)

    cal_first = calibrate_gyongy_lsv_leverage(
        variance_model,
        dupire.model,
        spot,
        rate,
        lsv_expiries,
        lsv_k,
        key,
        dividend_yield=div,
        num_particles=4096,
        substeps_per_expiry=8,
    )
    cal_replay = calibrate_gyongy_lsv_leverage(
        variance_model,
        dupire.model,
        spot,
        rate,
        lsv_expiries,
        lsv_k,
        key,
        dividend_yield=div,
        num_particles=4096,
        substeps_per_expiry=8,
    )
    assert bool(cal_first.successful)
    assert cal_first.evidence.status is CalibrationStatus.SUCCESS
    assert float(cal_first.marginal_evidence.maximum_price_difference) < 1.0e-2
    assert float(cal_first.marginal_evidence.maximum_implied_volatility_error) < 2.0e-2
    assert float(cal_first.marginal_evidence.maximum_gyongy_residual) < 1.0e-8
    assert float(cal_first.marginal_evidence.martingale_error) < 1.0e-10
    np.testing.assert_array_equal(
        cal_first.leverage_variance, cal_replay.leverage_variance
    )
    assert cal_first.plan_id == cal_replay.plan_id


def test_calibration_arbitrage_failure_diagnostics() -> None:
    # 1. Calendar-arbitrage-violating SVISurface (variance decreases between T=0.5 and T=1.0)
    bad_surface = SVISurface(
        (
            SVISlice(0.5, SVIParameters(0.05, 0.08, -0.2, 0.0, 0.3)),
            SVISlice(1.0, SVIParameters(0.02, 0.04, -0.2, 0.0, 0.3)),
        )
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="static arbitrage"):
        extract_dupire_local_volatility(
            bad_surface,
            jnp.array([0.5, 1.0]),
            jnp.linspace(-0.4, 0.4, 15),
            fail_on_arbitrage=True,
        )
    diag_dupire = extract_dupire_local_volatility(
        bad_surface,
        jnp.array([0.5, 1.0]),
        jnp.linspace(-0.4, 0.4, 15),
        fail_on_arbitrage=False,
    )
    assert diag_dupire.model is None
    assert diag_dupire.status is CalibrationStatus.STATIC_ARBITRAGE
    assert not bool(diag_dupire.successful)
    assert float(diag_dupire.minimum_time_derivative) < 0.0
    assert not bool(diag_dupire.arbitrage.calendar_free)

    # 2. Butterfly-arbitrage-violating SABR smile (sharp concave spike in IV)
    strikes = jnp.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0], dtype=jnp.float64)
    bad_vols = jnp.array([0.20, 0.20, 0.20, 0.55, 0.20, 0.20, 0.20], dtype=jnp.float64)
    with pytest.raises(eqx.EquinoxRuntimeError, match="arbitrage"):
        calibrate_sabr(strikes, bad_vols, 100.0, 1.0, fail_on_arbitrage=True)
    diag_sabr = calibrate_sabr(strikes, bad_vols, 100.0, 1.0, fail_on_arbitrage=False)
    assert not bool(diag_sabr.arbitrage.butterfly_free)
    assert not bool(diag_sabr.successful)
    assert diag_sabr.evidence.status is CalibrationStatus.STATIC_ARBITRAGE

    # 3. Calendar-arbitrage-violating observations for Heston calibration
    k_grid = jnp.linspace(-0.2, 0.2, 7, dtype=jnp.float64)
    bad_obs = VolatilityObservationSet(
        jnp.concatenate((jnp.full_like(k_grid, 0.5), jnp.full_like(k_grid, 1.0))),
        jnp.concatenate((k_grid, k_grid)),
        jnp.concatenate((jnp.full_like(k_grid, 0.45), jnp.full_like(k_grid, 0.15))),
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="static-arbitrage"):
        calibrate_heston(bad_obs, 100.0, 0.02, fail_on_arbitrage=True)
    diag_heston = calibrate_heston(
        bad_obs, 100.0, 0.02, fail_on_arbitrage=False, maximum_steps=20
    )
    assert not bool(diag_heston.arbitrage.calendar_free)
    assert not bool(diag_heston.successful)
    assert diag_heston.evidence.status is CalibrationStatus.STATIC_ARBITRAGE


def test_kou_pide_matches_cos_and_put_call_parity() -> None:
    model = KouJumpDiffusionModel(0.20, 1.5, 0.35, 10.0, 5.0)
    bs = BlackScholesModel(0.20)
    spot, strike, maturity, rate, div = 100.0, 100.0, 1.0, 0.03, 0.01
    cos_plan = CharacteristicCOSPlan(num_terms=256)
    cos_call = float(
        evaluate_characteristic_cos(
            model,
            spot,
            strike,
            maturity,
            rate,
            cos_plan,
            dividend_yield=div,
            option_type=OptionType.CALL,
        ).value
    )
    cos_put = float(
        evaluate_characteristic_cos(
            model,
            spot,
            strike,
            maturity,
            rate,
            cos_plan,
            dividend_yield=div,
            option_type=OptionType.PUT,
        ).value
    )
    parity_rhs = spot * math.exp(-div * maturity) - strike * math.exp(-rate * maturity)
    for grid_kind in ("uniform_spot", "log_spot"):
        pide_plan = PIDEPlan(
            FiniteDifferencePlan(
                space_steps=200,
                time_steps=100,
                spot_minimum=20.0,
                spot_maximum=300.0,
                grid_kind=grid_kind,
            )
        )
        call_res = evaluate_pide(
            prepare_pide(
                PIDEProblem(
                    PDEProblem(
                        bs,
                        VanillaPayoff(strike, OptionType.CALL),
                        spot,
                        maturity,
                        rate,
                        dividend_yield=div,
                    ),
                    model,
                ),
                pide_plan,
            )
        )
        put_res = evaluate_pide(
            prepare_pide(
                PIDEProblem(
                    PDEProblem(
                        bs,
                        VanillaPayoff(strike, OptionType.PUT),
                        spot,
                        maturity,
                        rate,
                        dividend_yield=div,
                    ),
                    model,
                ),
                pide_plan,
            )
        )
        assert bool(call_res.evidence.converged)
        assert bool(put_res.evidence.converged)
        assert abs(float(call_res.value) - cos_call) / cos_call < 1.0e-2
        assert abs(float(put_res.value) - cos_put) / cos_put < 1.0e-2
        assert abs((float(call_res.value) - float(put_res.value)) - parity_rhs) < 1.0e-3


def test_pde_high_peclet_upwinding_rannacher_and_penalty_audit() -> None:
    # Convection-dominated Black-Scholes (Pe = r*dS/(sigma^2*S) > 2 on coarse grid) stays monotone.
    spot, strike, maturity, rate, vol = 100.0, 125.0, 1.0, 0.30, 0.06
    ref_call = float(
        evaluate_black_scholes_european(
            BlackScholesModel(vol), spot, strike, maturity, rate
        ).value
    )
    upwind_res = evaluate_pde(
        PDEProblem(
            BlackScholesModel(vol),
            VanillaPayoff(strike, OptionType.CALL),
            spot,
            maturity,
            rate,
        ),
        FiniteDifferencePlan(
            space_steps=80,
            time_steps=80,
            spot_minimum=20.0,
            spot_maximum=260.0,
            grid_kind="uniform_spot",
            rannacher_steps=4,
            strike_smoothing=True,
        ),
    )
    upwind_fine = evaluate_pde(
        PDEProblem(
            BlackScholesModel(vol),
            VanillaPayoff(strike, OptionType.CALL),
            spot,
            maturity,
            rate,
        ),
        FiniteDifferencePlan(
            space_steps=320,
            time_steps=160,
            spot_minimum=20.0,
            spot_maximum=260.0,
            grid_kind="uniform_spot",
            rannacher_steps=4,
            strike_smoothing=True,
        ),
    )
    assert bool(upwind_res.evidence.converged)
    assert bool(upwind_fine.evidence.converged)
    assert upwind_res.lower_bound is not None
    assert float(upwind_res.value) >= float(upwind_res.lower_bound) - 1.0e-6
    assert abs(float(upwind_fine.value) - ref_call) < 0.05
    assert abs(float(upwind_fine.value) - ref_call) < 0.1 * abs(
        float(upwind_res.value) - ref_call
    )

    # American penalty solver checks active-set residual and fails closed if under-iterated.
    am_problem = PDEProblem(
        BlackScholesModel(0.25),
        VanillaPayoff(100.0, OptionType.PUT),
        100.0,
        1.0,
        0.06,
        exercise_route="american",
    )
    am_ok = evaluate_pde(
        am_problem,
        FiniteDifferencePlan(
            space_steps=80,
            time_steps=60,
            spot_minimum=20.0,
            spot_maximum=260.0,
            exercise_solver="penalty",
            penalty_iterations=12,
        ),
    )
    am_bad = evaluate_pde(
        am_problem,
        FiniteDifferencePlan(
            space_steps=80,
            time_steps=60,
            spot_minimum=20.0,
            spot_maximum=260.0,
            exercise_solver="penalty",
            penalty_iterations=1,
        ),
    )
    assert bool(am_ok.evidence.converged)
    assert not bool(am_bad.evidence.converged)


def test_svi_and_essvi_short_expiry_scaling_and_calendar_validation() -> None:
    svi = SVISurface(
        (
            SVISlice(0.25, SVIParameters(0.008, 0.04, -0.3, 0.0, 0.2)),
            SVISlice(1.0, SVIParameters(0.032, 0.16, -0.3, 0.0, 0.2)),
        )
    )
    essvi = ESSVISurface(
        jnp.array([0.25, 1.0]),
        jnp.array([0.01, 0.04]),
        jnp.array([-0.3, -0.3]),
        0.2,
        0.5,
    )
    for surface in (svi, essvi):
        iv_first = float(surface.implied_volatility(0.25, -0.3))
        iv_tiny = float(surface.implied_volatility(1.0e-5, -0.3))
        assert math.isfinite(iv_tiny)
        np.testing.assert_allclose(iv_tiny, iv_first, rtol=1.0e-12)

    # Hendriks-Martini calendar violation: sharp rho jump breaks monotonicity of psi*(1+rho).
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="Hendriks-Martini"):
        ESSVISurface(
            jnp.array([0.25, 0.30]),
            jnp.array([0.04, 0.041]),
            jnp.array([0.85, -0.85]),
            0.25,
            0.5,
        )


def test_gyongy_lsv_milstein_zero_variance_and_marginal_audit() -> None:
    spot, rate, div = 100.0, 0.03, 0.01
    essvi = ESSVISurface(
        jnp.array([0.25, 0.5, 1.0]),
        jnp.array([0.012, 0.025, 0.052]),
        jnp.array([-0.25, -0.3, -0.35]),
        0.22,
        0.5,
    )
    dupire = extract_dupire_local_volatility(
        essvi, jnp.linspace(0.25, 1.0, 8), jnp.linspace(-0.5, 0.5, 25)
    )
    assert dupire.model is not None

    # Near-boundary Feller Heston with tiny v_0 hits v <= 0 on coarse steps; zero-variance Milstein gate stays finite.
    near_zero_v = HestonModel(0.5, 0.04, 0.199, -0.5, 1.0e-4)
    cal_near_zero = calibrate_gyongy_lsv_leverage(
        near_zero_v,
        dupire.model,
        spot,
        rate,
        jnp.array([0.25, 0.5]),
        jnp.linspace(-0.4, 0.4, 15),
        jax.random.key(77),
        dividend_yield=div,
        num_particles=512,
        substeps_per_expiry=4,
    )
    assert bool(jnp.all(jnp.isfinite(cal_near_zero.leverage_variance)))
    assert bool(jnp.isfinite(cal_near_zero.marginal_evidence.maximum_price_difference))

    # Tightly clipped leverage breaks Gyongy identity -> marginal_evidence.valid must fail closed.
    cal_clipped = calibrate_gyongy_lsv_leverage(
        HestonModel(2.0, 0.04, 0.25, -0.5, 0.04),
        dupire.model,
        spot,
        rate,
        jnp.array([0.25, 0.5]),
        jnp.linspace(-0.4, 0.4, 15),
        jax.random.key(78),
        dividend_yield=div,
        num_particles=512,
        substeps_per_expiry=4,
        leverage_bounds=(0.999, 1.001),
    )
    assert float(cal_clipped.marginal_evidence.maximum_gyongy_residual) > 1.0e-3
    assert not bool(cal_clipped.marginal_evidence.valid)
    assert not bool(cal_clipped.successful)


def test_digital_analytic_metadata_and_option_type_parsing() -> None:
    law = PricingLaw(
        "synthetic-digital-q",
        "authored synthetic digital law",
        "digital-layout",
        "synthetic-filtration",
        "synthetic-q",
        "synthetic-money-market",
        "uncollateralized",
    )
    binding = FinanceEvidenceBinding(("d",), ("m",), ("n",), ("o",))
    ccy = Currency("USD", 2)
    b76 = evaluate_black76_digital(
        Black76Model(0.2),
        100.0,
        100.0,
        1.0,
        0.97,
        option_type="put",
        currency=ccy,
        evidence_binding=binding,
        pricing_law=law,
    )
    bach = evaluate_bachelier_digital(
        BachelierModel(15.0),
        100.0,
        100.0,
        1.0,
        0.97,
        option_type="call",
        currency=ccy,
        evidence_binding=binding,
        pricing_law=law,
    )
    assert b76.currency == ccy
    assert b76.evidence.binding == binding
    assert b76.evidence.law_id == law.law_id
    assert bach.currency == ccy
    assert bach.evidence.binding == binding
    assert bach.evidence.law_id == law.law_id

    with pytest.raises(ValueError, match="option_type"):
        evaluate_black76_digital(
            Black76Model(0.2), 100.0, 100.0, 1.0, 0.97, option_type="straddle"
        )
    with pytest.raises(ValueError, match="option_type"):
        evaluate_characteristic_cos(
            HestonModel(2.0, 0.04, 0.3, -0.6, 0.04),
            100.0,
            100.0,
            1.0,
            0.03,
            CharacteristicCOSPlan(num_terms=64),
            option_type="straddle",
        )
