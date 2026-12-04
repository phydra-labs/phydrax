#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for rough SOE lifts, fractional Riccati CF, PDV, and signature volatility."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax.finance.core import PricingLaw
from phydrax.finance.models._diffusion import HestonModel
from phydrax.finance.models._rates import (
    cir_zero_coupon_bond,
    CIRModel,
    FiniteFactorHJMModel,
    LiborMarketModel,
    simulate_hjm_paths,
    simulate_lmm_paths,
)
from phydrax.finance.models._rough import (
    _volterra_fbm_covariance,
    evaluate_signature_volatility_cubature,
    fit_markovian_rough_lift,
    MarkovianRoughLift,
    PathDependentVolatilityModel,
    rough_heston_characteristic_function,
    RoughBergomiModel,
    RoughHestonModel,
    RoughPathBatch,
    SignatureCubatureEvaluation,
    SignatureVolatilityModel,
    simulate_pdv_paths,
    simulate_rough_bergomi_paths,
    simulate_rough_heston_paths,
    simulate_signature_volatility_paths,
)
from phydrax.finance.valuation._analytic import invert_black_scholes_implied_volatility
from phydrax.finance.valuation._fourier import heston_log_price_characteristic_function
from phydrax.integration._rules import GaussianCubatureRule
from phydrax.stochastic._cubature_path import straight_wiener_cubature_path
from phydrax.stochastic._wiener import WienerRealization


def _lewis_call_price(
    model: RoughHestonModel,
    *,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend_yield: float = 0.0,
    num_steps: int = 96,
) -> float:
    """Independent damped Fourier call price via the Lewis contour ``u - 0.5i``."""
    u_grid = jnp.linspace(1.0e-6, 100.0, 500, dtype=jnp.float64)
    du = u_grid[1] - u_grid[0]
    trap_weights = jnp.ones_like(u_grid).at[0].set(0.5).at[-1].set(0.5) * du
    phi_shifted = rough_heston_characteristic_function(
        model,
        u_grid - 0.5j,
        maturity,
        rate=rate,
        dividend_yield=dividend_yield,
        num_steps=num_steps,
    )
    integrand = jnp.real(
        jnp.exp(-1j * u_grid * jnp.log(strike / spot)) * phi_shifted / (u_grid**2 + 0.25)
    )
    carry = spot * jnp.exp(-dividend_yield * maturity)
    discount = jnp.exp(-rate * maturity)
    price = carry - (jnp.sqrt(spot * strike) * discount / jnp.pi) * jnp.sum(
        trap_weights * integrand
    )
    return float(price)


def test_markovian_rough_lift_monotonic_l2_decay_and_positivity() -> None:
    lifts = [fit_markovian_rough_lift(0.1, 1.0, num_factors=k) for k in (4, 8, 12)]
    for lift, expected_k in zip(lifts, (4, 8, 12), strict=True):
        assert isinstance(lift, MarkovianRoughLift)
        assert lift.num_factors == expected_k
        assert bool(lift.converged)
        assert lift.weights.shape == (expected_k,)
        assert lift.mean_reversions.shape == (expected_k,)
        assert bool(jnp.all(lift.weights > 0.0))
        assert bool(jnp.all(lift.mean_reversions > 0.0))
        assert bool(jnp.all(jnp.diff(lift.mean_reversions) > 0.0))
        assert float(lift.l2_kernel_error) > 0.0
        assert float(lift.max_grid_error) > 0.0

    l2_errors = [float(lift.l2_kernel_error) for lift in lifts]
    rel_errors = [float(lift.relative_l2_error) for lift in lifts]
    assert l2_errors[0] > l2_errors[1] > l2_errors[2]
    assert rel_errors[0] > rel_errors[1] > rel_errors[2]
    assert rel_errors[1] < 1.0e-2
    assert rel_errors[2] < 1.0e-3

    # Verify pointwise approximation and kernel L^2 variance integral on [min_time, T].
    lift_8 = lifts[1]
    probe = jnp.geomspace(float(lift_8.min_time), 1.0, 32, dtype=jnp.float64)
    approx = lift_8.evaluate(probe)
    exact = lift_8.exact_kernel(probe)
    assert jnp.allclose(approx, exact, rtol=2.5e-2, atol=3.0e-2)

    # Independent stretched-grid quadrature resolving the fastest exponential scale.
    u_quad = jnp.linspace(0.0, 1.0, 4097, dtype=jnp.float64)
    t_quad = u_quad**4
    k_vals = lift_8.evaluate(t_quad)
    quad_var = jnp.trapezoid((k_vals**2) * 4.0 * (u_quad**3), u_quad)
    assert jnp.isclose(lift_8.kernel_l2_variance(1.0), quad_var, rtol=1.0e-7)

    # Scale invariance of relative L^2 error with horizon T.
    lift_short = fit_markovian_rough_lift(0.25, 0.25, num_factors=8)
    lift_long = fit_markovian_rough_lift(0.25, 2.0, num_factors=8)
    assert jnp.isclose(
        lift_short.relative_l2_error, lift_long.relative_l2_error, rtol=1.0e-2
    )
    assert float(lift_short.relative_l2_error) < 1.0e-2


def test_rough_heston_characteristic_function_heston_limit_and_identities() -> None:
    lam, theta, nu, rho, v0 = 1.5, 0.04, 0.3, -0.7, 0.04
    maturity, rate, dividend = 1.0, 0.03, 0.01

    classical = HestonModel(lam, theta, nu, rho, v0)
    near_markov = RoughHestonModel(0.99999, lam, theta, nu, rho, v0)
    u_vec = jnp.array([0.0, 0.5, 1.0, 2.5, 5.0, -3.0, -1j, 1.5 - 0.5j])

    cf_exact = heston_log_price_characteristic_function(
        classical, u_vec, 1.0, maturity, rate, dividend
    )
    cf_rough = rough_heston_characteristic_function(
        near_markov,
        u_vec,
        maturity,
        rate=rate,
        dividend_yield=dividend,
        num_steps=64,
    )
    assert cf_rough.shape == u_vec.shape
    assert float(jnp.max(jnp.abs(cf_exact - cf_rough))) < 1.0e-4

    # Genuine rough Heston (H = 0.1 -> alpha = 0.6): core CF axioms & stability.
    rough_model = RoughHestonModel(0.6, lam, theta, nu, rho, v0)
    real_u = jnp.linspace(-40.0, 40.0, 81, dtype=jnp.float64)
    phi_real = rough_heston_characteristic_function(
        rough_model,
        real_u,
        maturity,
        rate=rate,
        dividend_yield=dividend,
        num_steps=64,
    )
    assert bool(jnp.all(jnp.isfinite(phi_real)))
    assert bool(jnp.all(jnp.abs(phi_real) <= 1.0 + 1.0e-12))
    # Hermitian symmetry: phi(-u) == conj(phi(u)) for real u.
    assert jnp.allclose(phi_real[::-1], jnp.conj(phi_real), atol=1.0e-12)

    phi_zero = rough_heston_characteristic_function(
        rough_model, 0.0, maturity, rate=rate, dividend_yield=dividend
    )
    assert jnp.isclose(phi_zero, 1.0 + 0.0j, atol=1.0e-12)

    phi_martingale = rough_heston_characteristic_function(
        rough_model, -1j, maturity, rate=rate, dividend_yield=dividend
    )
    expected_forward = jnp.exp((rate - dividend) * maturity)
    assert jnp.isclose(phi_martingale, expected_forward, rtol=1.0e-12, atol=1.0e-12)

    # 2D frequency grid preservation and pure-JAX jit/grad differentiability.
    u_2d = jnp.array([[0.5, 1.0], [2.0, -1.5]], dtype=jnp.complex128)
    jitted_cf = jax.jit(
        lambda v0_val: jnp.real(
            rough_heston_characteristic_function(
                RoughHestonModel(0.6, lam, theta, nu, rho, v0_val),
                u_2d,
                maturity,
                rate=rate,
                num_steps=32,
            )
        )
    )
    val_2d = jitted_cf(jnp.asarray(v0, dtype=jnp.float64))
    assert val_2d.shape == (2, 2)
    grad_v0 = jax.grad(lambda v0_val: jnp.sum(jitted_cf(v0_val)))(
        jnp.asarray(v0, dtype=jnp.float64)
    )
    assert bool(jnp.isfinite(grad_v0)) and abs(float(grad_v0)) > 1.0e-4


def test_rough_bergomi_soe_vs_exact_cholesky_martingale_and_forward_variance() -> None:
    times_curve = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float64)
    xi0_curve = jnp.array([0.03, 0.04, 0.05], dtype=jnp.float64)
    model = RoughBergomiModel(0.15, 1.2, -0.7, times_curve, xi0_curve)
    spot, rate, horizon = 100.0, 0.02, 0.5
    num_steps, num_paths = 32, 8192

    lift = fit_markovian_rough_lift(model.hurst, horizon, num_factors=8)
    soe_batch = simulate_rough_bergomi_paths(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        num_steps=num_steps,
        num_paths=num_paths,
        key=jr.key(7),
        lift=lift,
        method="soe",
    )
    chol_batch = simulate_rough_bergomi_paths(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        num_steps=num_steps,
        num_paths=num_paths,
        key=jr.key(11),
        method="exact_cholesky",
    )

    for batch, expected_method in (
        (soe_batch, "soe"),
        (chol_batch, "exact_cholesky"),
    ):
        assert isinstance(batch, RoughPathBatch)
        assert batch.candidate_only is True
        assert batch.method == expected_method
        assert batch.spot_paths.shape == (num_paths, num_steps + 1)
        assert batch.variance_paths.shape == (num_paths, num_steps + 1)
        assert batch.integrated_variance.shape == (num_paths,)
        assert bool(jnp.all(batch.valid))
        assert bool(jnp.all(batch.variance_paths > 0.0))

        # Forward variance expectation E[V_t] ~= xi0(t) across the curve.
        target_xi0 = model.forward_variance(batch.times)
        empirical_xi0 = jnp.mean(batch.variance_paths, axis=0)
        assert float(jnp.max(jnp.abs(empirical_xi0 - target_xi0))) < 4.5e-3

        # Spot martingale E[S_T exp(-rT)] ~= S_0.
        disc_spot = batch.spot_paths[:, -1] * jnp.exp(-rate * horizon)
        se_spot = float(jnp.std(disc_spot) / np.sqrt(num_paths))
        assert abs(float(jnp.mean(disc_spot)) - spot) < 4.0 * se_spot + 0.5

    assert soe_batch.factor_states is not None
    assert soe_batch.factor_states.shape == (num_paths, num_steps + 1, 8)
    assert soe_batch.lift_error is not None
    assert chol_batch.factor_states is None
    assert chol_batch.lift_error is None

    # Compare ATM call price between SOE lift and exact Cholesky reference.
    soe_call = jnp.exp(-rate * horizon) * jnp.maximum(
        soe_batch.spot_paths[:, -1] - spot, 0.0
    )
    chol_call = jnp.exp(-rate * horizon) * jnp.maximum(
        chol_batch.spot_paths[:, -1] - spot, 0.0
    )
    combined_se = float(
        jnp.sqrt(jnp.var(soe_call) / num_paths + jnp.var(chol_call) / num_paths)
    )
    assert abs(float(jnp.mean(soe_call)) - float(jnp.mean(chol_call))) < (
        4.0 * combined_se + 0.15
    )


def test_rough_bergomi_short_dated_atm_skew_steeper_for_rougher_hurst() -> None:
    spot, rate, horizon = 100.0, 0.0, 0.05
    num_steps, num_paths = 32, 16384
    dk = 0.03
    strikes = jnp.array([spot * np.exp(-dk), spot * np.exp(dk)], dtype=jnp.float64)
    times_curve = jnp.array([0.0, 1.0], dtype=jnp.float64)
    xi0_curve = jnp.array([0.04, 0.04], dtype=jnp.float64)

    skews: dict[float, float] = {}
    for hurst in (0.1, 0.4):
        model = RoughBergomiModel(hurst, 1.6, -0.75, times_curve, xi0_curve)
        batch = simulate_rough_bergomi_paths(
            model,
            spot=spot,
            rate=rate,
            horizon=horizon,
            num_steps=num_steps,
            num_paths=num_paths,
            key=jr.key(101),
            method="soe",
        )
        s_t = batch.spot_paths[:, -1]
        # Control-variate spot renormalization preserves exact ATM forward at zero rate.
        s_t_adj = s_t * (spot / jnp.mean(s_t))
        call_prices = jnp.mean(
            jnp.maximum(s_t_adj[:, None] - strikes[None, :], 0.0), axis=0
        )
        iv_res = invert_black_scholes_implied_volatility(
            call_prices, spot, strikes, horizon, rate
        )
        assert bool(jnp.all(iv_res.converged))
        iv = iv_res.volatility
        skews[hurst] = float((iv[1] - iv[0]) / (2.0 * dk))

    assert skews[0.1] < 0.0
    assert skews[0.4] < 0.0
    assert skews[0.1] < 1.35 * skews[0.4]


def test_rough_heston_simulation_agrees_with_characteristic_function() -> None:
    model = RoughHestonModel(0.65, 1.5, 0.04, 0.2, -0.7, 0.04)
    spot, strike, rate, horizon = 100.0, 100.0, 0.02, 0.5
    num_steps, num_paths = 128, 16384

    fourier_call = _lewis_call_price(
        model,
        spot=spot,
        strike=strike,
        maturity=horizon,
        rate=rate,
        num_steps=96,
    )
    lift = fit_markovian_rough_lift(model.hurst, horizon, num_factors=8)
    batch = simulate_rough_heston_paths(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        num_steps=num_steps,
        num_paths=num_paths,
        key=jr.key(42),
        lift=lift,
    )
    assert isinstance(batch, RoughPathBatch)
    assert batch.candidate_only is True
    assert bool(jnp.all(batch.valid))
    assert bool(jnp.all(batch.variance_paths >= 0.0))
    assert bool(jnp.all(batch.spot_paths > 0.0))

    disc_spot = batch.spot_paths[:, -1] * jnp.exp(-rate * horizon)
    se_spot = float(jnp.std(disc_spot) / np.sqrt(num_paths))
    assert abs(float(jnp.mean(disc_spot)) - spot) < 4.0 * se_spot + 0.5

    payoffs = jnp.exp(-rate * horizon) * jnp.maximum(
        batch.spot_paths[:, -1] - strike, 0.0
    )
    mc_call = float(jnp.mean(payoffs))
    mc_se = float(jnp.std(payoffs) / np.sqrt(num_paths))
    assert abs(mc_call - fourier_call) < max(4.0 * mc_se, 0.15)

    # Pure-JAX jit + grad w.r.t. initial variance.
    def _mean_terminal_var(v0_val: Array) -> Array:
        m = RoughHestonModel(0.65, 1.5, 0.04, 0.2, -0.7, v0_val)
        sim = simulate_rough_heston_paths(
            m,
            spot=spot,
            rate=rate,
            horizon=horizon,
            num_steps=16,
            num_paths=128,
            key=jr.key(5),
            lift=lift,
        )
        return jnp.mean(sim.integrated_variance)

    grad_v0 = jax.jit(jax.grad(_mean_terminal_var))(jnp.asarray(0.04, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_v0)) and float(grad_v0) > 0.0


def test_path_dependent_volatility_jit_grad_positivity_and_martingale() -> None:
    model = PathDependentVolatilityModel(
        0.08,
        -0.30,
        0.65,
        return_decays=(25.0, 3.0),
        return_mix=0.4,
        squared_decays=(25.0, 3.0),
        squared_mix=0.4,
        initial_squared_factors=(0.04, 0.04),
    )
    spot, rate, horizon = 100.0, 0.02, 0.5
    num_steps, num_paths = 64, 8192

    batch = simulate_pdv_paths(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        num_steps=num_steps,
        num_paths=num_paths,
        key=jr.key(19),
    )
    assert isinstance(batch, RoughPathBatch)
    assert batch.candidate_only is True
    assert batch.hurst is None
    assert batch.factor_states is not None
    assert batch.factor_states.shape == (num_paths, num_steps + 1, 4)
    assert bool(jnp.all(batch.valid))
    assert bool(jnp.all(batch.variance_paths > 0.0))
    # Squared-return factors stay strictly non-negative unconditionally.
    assert bool(jnp.all(batch.factor_states[:, :, 2:] >= 0.0))

    disc_spot = batch.spot_paths[:, -1] * jnp.exp(-rate * horizon)
    se_spot = float(jnp.std(disc_spot) / np.sqrt(num_paths))
    assert abs(float(jnp.mean(disc_spot)) - spot) < 4.0 * se_spot + 0.5

    # Leverage feedback: negative beta_1 produces negative return-volatility correlation.
    log_returns = jnp.diff(jnp.log(batch.spot_paths), axis=1)[:, :-1]
    next_vols = jnp.sqrt(batch.variance_paths[:, 1:-1])
    ret_centered = log_returns - jnp.mean(log_returns)
    vol_centered = next_vols - jnp.mean(next_vols)
    corr_rv = jnp.sum(ret_centered * vol_centered) / jnp.sqrt(
        jnp.sum(ret_centered**2) * jnp.sum(vol_centered**2)
    )
    assert float(corr_rv) < -0.05

    # Pure-JAX jit + grad w.r.t. (beta_0, beta_1, beta_2) verified against finite diff.
    def _objective(betas: Array) -> Array:
        m = PathDependentVolatilityModel(betas[0], betas[1], betas[2])
        sim = simulate_pdv_paths(
            m,
            spot=spot,
            rate=rate,
            horizon=horizon,
            num_steps=24,
            num_paths=128,
            key=jr.key(23),
        )
        return jnp.mean(sim.integrated_variance)

    betas0 = jnp.array([0.08, -0.30, 0.65], dtype=jnp.float64)
    grad_fn = jax.jit(jax.grad(_objective))
    grads = grad_fn(betas0)
    assert bool(jnp.all(jnp.isfinite(grads)))
    assert float(grads[0]) > 0.0
    assert float(grads[2]) > 0.0

    eps = 1.0e-5
    for idx in range(3):
        shift = jnp.zeros_like(betas0).at[idx].set(eps)
        fd = (_objective(betas0 + shift) - _objective(betas0 - shift)) / (2.0 * eps)
        assert jnp.isclose(grads[idx], fd, rtol=1.0e-4, atol=1.0e-6)


def test_signature_volatility_mc_cubature_and_grad() -> None:
    depth = 2
    n_weights = SignatureVolatilityModel.required_weight_count(depth, noise_dimension=1)
    assert n_weights == 7
    # Signature basis order for (t, W_t): [1, t, W, t^2/2, int t dW, int W dt, W^2/2].
    ell = jnp.array([0.20, 0.03, -0.05, 0.01, -0.02, 0.01, 0.04], dtype=jnp.float64)
    model = SignatureVolatilityModel(
        ell, depth=depth, noise_dimension=1, correlation=-0.6
    )
    assert model.feature_size == n_weights

    spot, rate, horizon = 100.0, 0.02, 0.5
    num_steps, num_paths = 48, 8192

    batch = simulate_signature_volatility_paths(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        num_steps=num_steps,
        num_paths=num_paths,
        key=jr.key(31),
    )
    assert isinstance(batch, RoughPathBatch)
    assert batch.candidate_only is True
    assert batch.hurst is None
    assert batch.factor_states is not None
    assert batch.factor_states.shape == (num_paths, num_steps + 1, n_weights)
    assert bool(jnp.all(batch.valid))
    assert bool(jnp.all(batch.variance_paths > 0.0))

    disc_spot = batch.spot_paths[:, -1] * jnp.exp(-rate * horizon)
    se_spot = float(jnp.std(disc_spot) / np.sqrt(num_paths))
    assert abs(float(jnp.mean(disc_spot)) - spot) < 4.0 * se_spot + 0.5

    # Deterministic cubature: default 1D (conditional Romano-Touzi) and 2D joint.
    cub_default = evaluate_signature_volatility_cubature(
        model, spot=spot, rate=rate, horizon=horizon
    )
    assert isinstance(cub_default, SignatureCubatureEvaluation)
    assert cub_default.candidate_only is True
    assert cub_default.includes_orthogonal_driver is False
    assert bool(jnp.all(cub_default.variance_paths > 0.0))
    assert bool(jnp.all(cub_default.residual_variance > 0.0))
    assert abs(float(cub_default.expected_discounted_spot) - spot) < 0.2

    cub_2d_data = straight_wiener_cubature_path(GaussianCubatureRule(2, 3).prepared)
    cub_joint = evaluate_signature_volatility_cubature(
        model,
        spot=spot,
        rate=rate,
        horizon=horizon,
        cubature=cub_2d_data,
    )
    assert cub_joint.includes_orthogonal_driver is True
    assert jnp.allclose(cub_joint.residual_variance, 0.0)
    assert abs(float(cub_joint.expected_discounted_spot) - spot) < 0.2

    # Constant-volatility signature reduces to exact constant variance = ell[0]**2.
    ell_const = jnp.zeros((n_weights,), dtype=jnp.float64).at[0].set(0.22)
    const_model = SignatureVolatilityModel(ell_const, depth=depth)
    cub_const = evaluate_signature_volatility_cubature(
        const_model, spot=spot, rate=rate, horizon=horizon
    )
    assert jnp.isclose(cub_const.expected_variance, 0.22**2, rtol=1.0e-10)
    assert jnp.isclose(cub_const.expected_discounted_spot, spot, rtol=1.0e-10)

    # Pure-JAX jit + grad w.r.t. signature linear weights ell through MC and cubature.
    def _mc_obj(weights: Array) -> Array:
        m = SignatureVolatilityModel(weights, depth=depth, correlation=-0.6)
        sim = simulate_signature_volatility_paths(
            m,
            spot=spot,
            rate=rate,
            horizon=horizon,
            num_steps=16,
            num_paths=128,
            key=jr.key(37),
        )
        return jnp.mean(sim.integrated_variance)

    def _cub_obj(weights: Array) -> Array:
        m = SignatureVolatilityModel(weights, depth=depth, correlation=-0.6)
        ev = evaluate_signature_volatility_cubature(
            m,
            spot=spot,
            rate=rate,
            horizon=horizon,
            cubature=cub_2d_data,
        )
        return ev.expected_variance

    grad_mc = jax.jit(jax.grad(_mc_obj))(ell)
    grad_cub = jax.jit(jax.grad(_cub_obj))(ell)
    assert bool(jnp.all(jnp.isfinite(grad_mc)))
    assert bool(jnp.all(jnp.isfinite(grad_cub)))
    assert float(grad_mc[0]) > 0.0
    assert float(grad_cub[0]) > 0.0
    # Higher-order signature weights carry non-zero sensitivities in cubature too.
    assert float(jnp.linalg.norm(grad_cub[1:])) > 1.0e-4

    eps = 1.0e-5
    for idx in (0, 1, 2, 6):
        shift = jnp.zeros_like(ell).at[idx].set(eps)
        fd = (_cub_obj(ell + shift) - _cub_obj(ell - shift)) / (2.0 * eps)
        assert jnp.isclose(grad_cub[idx], fd, rtol=1.0e-4, atol=1.0e-7)


def test_fail_closed_contracts_and_legacy_key_refusal() -> None:
    model_rb = RoughBergomiModel(
        0.1, 1.2, -0.7, jnp.array([0.0, 1.0]), jnp.array([0.04, 0.04])
    )
    lift_rb = fit_markovian_rough_lift(0.1, 1.0, num_factors=4)

    with pytest.raises(ValueError, match="method"):
        simulate_rough_bergomi_paths(
            model_rb,
            spot=100.0,
            rate=0.0,
            horizon=0.5,
            num_steps=8,
            num_paths=16,
            key=jr.key(0),
            method="unknown",  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="lift is only accepted"):
        simulate_rough_bergomi_paths(
            model_rb,
            spot=100.0,
            rate=0.0,
            horizon=0.5,
            num_steps=8,
            num_paths=16,
            key=jr.key(0),
            lift=lift_rb,
            method="exact_cholesky",
        )

    # Mismatched lift hurst fails closed.
    wrong_lift = fit_markovian_rough_lift(0.35, 1.0, num_factors=4)
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="hurst"):
        simulate_rough_bergomi_paths(
            model_rb,
            spot=100.0,
            rate=0.0,
            horizon=0.5,
            num_steps=8,
            num_paths=16,
            key=jr.key(0),
            lift=wrong_lift,
            method="soe",
        )

    # Legacy PRNGKey is refused by @checked PRNGKey contract.
    with pytest.raises((TypeError, ValueError)):
        simulate_rough_bergomi_paths(
            model_rb,
            spot=100.0,
            rate=0.0,
            horizon=0.5,
            num_steps=8,
            num_paths=16,
            key=jr.PRNGKey(0),
        )

    # SignatureVolatilityModel validates weight count and cubature dimension.
    with pytest.raises(ValueError, match="length"):
        SignatureVolatilityModel(jnp.ones((3,), dtype=jnp.float64), depth=2)

    sig_model = SignatureVolatilityModel(
        jnp.array([0.2, 0.0, 0.0], dtype=jnp.float64), depth=1, noise_dimension=1
    )
    bad_cubature = straight_wiener_cubature_path(GaussianCubatureRule(3, 3).prepared)
    with pytest.raises(ValueError, match="noise_dimension"):
        evaluate_signature_volatility_cubature(
            sig_model,
            spot=100.0,
            rate=0.0,
            horizon=0.5,
            cubature=bad_cubature,
        )


def test_volterra_fbm_ultra_rough_hurst_finite_and_accurate() -> None:
    times = jnp.linspace(0.05, 1.0, 12, dtype=jnp.float64)
    for hurst in (0.015, 0.02):
        cov = _volterra_fbm_covariance(times, jnp.asarray(hurst, dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(cov)))
        np.testing.assert_allclose(
            np.asarray(jnp.diag(cov)),
            np.asarray(times ** (2.0 * hurst)),
            rtol=1.0e-12,
        )
        eigvals = jnp.linalg.eigvalsh(cov)
        assert float(jnp.min(eigvals)) > 0.0

        rb = RoughBergomiModel(
            hurst,
            1.1,
            -0.6,
            jnp.asarray([0.0, 1.0], dtype=jnp.float64),
            jnp.asarray([0.04, 0.04], dtype=jnp.float64),
        )
        batch = simulate_rough_bergomi_paths(
            rb,
            spot=100.0,
            rate=0.02,
            horizon=0.5,
            num_steps=8,
            num_paths=32,
            key=jr.key(101),
            method="exact_cholesky",
        )
        assert bool(jnp.all(batch.valid))
        assert bool(jnp.all(jnp.isfinite(batch.spot_paths)))
        assert bool(jnp.all(batch.spot_paths > 0.0))
        assert bool(jnp.all(jnp.isfinite(batch.variance_paths)))


def test_markovian_rough_lift_propagates_lm_failure_and_cubature_validation() -> None:
    unconverged = fit_markovian_rough_lift(0.1, 1.0, num_factors=8, max_steps=1)
    assert not bool(unconverged.converged)

    with pytest.raises((ValueError, eqx.EquinoxRuntimeError)):
        SignatureCubatureEvaluation(
            times=jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64),
            weights=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            spot_paths=jnp.asarray(
                [[100.0, -1.0, 102.0], [100.0, 99.0, 101.0]], dtype=jnp.float64
            ),
            variance_paths=jnp.full((2, 3), 0.04, dtype=jnp.float64),
            integrated_variance=jnp.full((2,), 0.04, dtype=jnp.float64),
            residual_variance=jnp.zeros((2,), dtype=jnp.float64),
            expected_variance=0.04,
            expected_discounted_spot=100.0,
            signature_features=jnp.ones((2, 3, 3), dtype=jnp.float64),
            cubature_path_id="synthetic-cubature",
            signature_degree=3,
            includes_orthogonal_driver=True,
        )
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError)):
        SignatureCubatureEvaluation(
            times=jnp.asarray([0.0, 0.5, 0.5], dtype=jnp.float64),
            weights=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
            spot_paths=jnp.full((2, 3), 100.0, dtype=jnp.float64),
            variance_paths=jnp.full((2, 3), 0.04, dtype=jnp.float64),
            integrated_variance=jnp.full((2,), 0.04, dtype=jnp.float64),
            residual_variance=jnp.zeros((2,), dtype=jnp.float64),
            expected_variance=0.04,
            expected_discounted_spot=100.0,
            signature_features=jnp.ones((2, 3, 3), dtype=jnp.float64),
            cubature_path_id="synthetic-cubature",
            signature_degree=3,
            includes_orthogonal_driver=True,
        )


def test_rates_cir_large_horizon_hjm_frozen_expired_and_lmm_log_euler() -> None:
    # 1) CIR ZCB stays overflow-free for large gamma * tau (~1000).
    cir_law = PricingLaw(
        "synthetic-cir-q",
        "authored synthetic CIR law",
        "cir-short-rate",
        "synthetic-filtration",
        "synthetic-q",
        "synthetic-money-market",
        "uncollateralized",
    )
    cir = CIRModel(
        10.0,
        0.04,
        0.2,
        currency_id="USD",
        state_layout_id="cir-short-rate",
        model_id="synthetic-cir",
    )
    zcb = cir_zero_coupon_bond(cir, cir_law, 0.04, 0.0, 100.0)
    assert bool(jnp.isfinite(zcb))
    assert 0.0 < float(zcb) < 1.0
    # Steady-state long-horizon yield approaches 2*kappa*theta / (kappa + gamma).
    gamma = float(jnp.sqrt(10.0**2 + 2.0 * 0.2**2))
    asymp_yield = 2.0 * 10.0 * 0.04 / (10.0 + gamma)
    np.testing.assert_allclose(-float(jnp.log(zcb)) / 100.0, asymp_yield, rtol=1.0e-2)

    # 2) HJM keeps expired maturities T_m <= t_n strictly frozen during simulation.
    tenors = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)
    hjm_law = PricingLaw(
        "synthetic-hjm-q",
        "authored synthetic HJM law",
        "hjm-curve",
        "synthetic-filtration",
        "hjm-q",
        "synthetic-money-market",
        "uncollateralized",
    )
    hjm = FiniteFactorHJMModel(
        tenors,
        jnp.full((5, 2), 0.015, dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        factor_ids=("f1", "f2"),
        currency_id="USD",
        pricing_measure_id="hjm-q",
        state_layout_id="hjm-curve",
        model_id="synthetic-hjm",
    )
    hjm_realization = WienerRealization(
        jr.key(202),
        (2,),
        support=(0.0, 2.0),
        sample_shape=(32,),
        tolerance=1.0e-3,
        noise_id="synthetic-hjm-noise",
        label="synthetic-hjm-noise",
    )
    hjm_batch = simulate_hjm_paths(
        hjm, hjm_law, hjm_realization, tenors, jnp.full((5,), 0.03, dtype=jnp.float64)
    )
    assert bool(jnp.all(hjm_batch.valid))
    for step_idx in range(4):
        expired_slice = hjm_batch.values[:, step_idx + 1, : step_idx + 1]
        prev_slice = hjm_batch.values[:, step_idx, : step_idx + 1]
        np.testing.assert_array_equal(np.asarray(expired_slice), np.asarray(prev_slice))

    # 3) High-vol displaced LMM stays strictly above -displacement via log-Euler without crashing.
    lmm_tenors = jnp.asarray([0.0, 0.5, 1.0, 1.5, 2.0], dtype=jnp.float64)
    lmm_law = PricingLaw(
        "synthetic-lmm-q",
        "authored synthetic LMM law",
        "lmm-forwards",
        "synthetic-filtration",
        "lmm-terminal-q",
        "terminal-zcb",
        "uncollateralized",
    )
    displacements = jnp.full((4,), 0.01, dtype=jnp.float64)
    lmm = LiborMarketModel(
        lmm_tenors,
        displacements,
        jnp.full((4, 1), 0.85, dtype=jnp.float64),
        jnp.ones((1, 1), dtype=jnp.float64),
        factor_ids=("f1",),
        measure="terminal",
        currency_id="USD",
        pricing_measure_id="lmm-terminal-q",
        state_layout_id="lmm-forwards",
        model_id="synthetic-lmm",
    )
    lmm_realization = WienerRealization(
        jr.key(203),
        (1,),
        support=(0.0, 1.5),
        sample_shape=(128,),
        tolerance=1.0e-3,
        noise_id="synthetic-lmm-noise",
        label="synthetic-lmm-noise",
    )
    obs = jnp.asarray([0.0, 0.5, 1.0, 1.5], dtype=jnp.float64)
    lmm_batch = simulate_lmm_paths(
        lmm,
        lmm_law,
        lmm_realization,
        obs,
        jnp.full((4,), 0.03, dtype=jnp.float64),
        (0, 1, 2),
    )
    assert bool(jnp.all(lmm_batch.valid))
    assert bool(jnp.all(jnp.isfinite(lmm_batch.values)))
    assert bool(jnp.all(lmm_batch.values > -displacements[None, None, :]))
