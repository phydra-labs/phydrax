#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import pytest
from jax import Array

from phydrax._strict import StrictModule
from phydrax.finance.core import PricingLaw
from phydrax.finance.models import BlackScholesModel
from phydrax.finance.valuation._analytic import (
    evaluate_black_scholes_digital,
    evaluate_black_scholes_european,
)
from phydrax.finance.valuation._sensitivity import (
    brownian_bridge_barrier_survival_probabilities,
    evaluate_hybrid_mc_greeks,
    evaluate_implicit_greeks,
    evaluate_sparse_book_greeks,
    GreekRequest,
    PortfolioBookValuation,
    prepare_sparse_book_greeks,
)


class _MultiAssetOptionBook(StrictModule):
    """Block-sparse multi-currency book: asset i touches (spot_i, vol_i, rate_c(i))."""

    strikes: Array
    maturities: Array
    asset_indices: tuple[int, ...]
    currency_indices: tuple[int, ...]
    num_assets: int
    num_currencies: int

    def __call__(self, factors: Array) -> Array:
        spots = factors[: self.num_assets]
        vols = factors[self.num_assets : 2 * self.num_assets]
        rates = factors[2 * self.num_assets :]
        pvs = []
        for idx, asset in enumerate(self.asset_indices):
            s = spots[asset]
            v = vols[asset]
            r = rates[self.currency_indices[asset]]
            k = self.strikes[idx]
            t = self.maturities[idx]
            sqrt_t = jnp.sqrt(t)
            vol_t = v * sqrt_t
            d1 = (jnp.log(s / k) + (r + 0.5 * v * v) * t) / vol_t
            d2 = d1 - vol_t
            pv = s * jsp.ndtr(d1) - k * jnp.exp(-r * t) * jsp.ndtr(d2)
            pvs.append(pv)
        return jnp.stack(pvs)


def _law() -> PricingLaw:
    return PricingLaw(
        "synthetic-book-q",
        "authored synthetic multi-asset book law",
        "multi-asset-layout",
        "synthetic-filtration",
        "synthetic-q",
        "synthetic-money-market",
        "uncollateralized",
    )


def test_sparse_book_jacobian_and_cross_greek_hessian_match_dense() -> None:
    num_assets = 8
    num_currencies = 4
    asset_indices = tuple(i // 2 for i in range(2 * num_assets))
    currency_indices = tuple(i // 2 for i in range(num_assets))
    strikes = jnp.asarray(
        [95.0 if i % 2 == 0 else 105.0 for i in range(2 * num_assets)], dtype=jnp.float64
    )
    maturities = jnp.asarray(
        [0.5 if i % 2 == 0 else 1.25 for i in range(2 * num_assets)], dtype=jnp.float64
    )
    evaluator = _MultiAssetOptionBook(
        strikes=strikes,
        maturities=maturities,
        asset_indices=asset_indices,
        currency_indices=currency_indices,
        num_assets=num_assets,
        num_currencies=num_currencies,
    )
    position_ids = tuple(f"pos-{i}" for i in range(2 * num_assets))
    factor_names = (
        tuple(f"spot-{i}" for i in range(num_assets))
        + tuple(f"vol-{i}" for i in range(num_assets))
        + tuple(f"rate-{c}" for c in range(num_currencies))
    )
    book = PortfolioBookValuation(
        evaluator, position_ids, factor_names, _law(), book_id="synthetic-sparse-book"
    )
    factors = jnp.concatenate(
        (
            jnp.full((num_assets,), 100.0, dtype=jnp.float64),
            jnp.linspace(0.18, 0.32, num_assets, dtype=jnp.float64),
            jnp.linspace(0.02, 0.05, num_currencies, dtype=jnp.float64),
        )
    )
    plan = prepare_sparse_book_greeks(book, factors, include_hessian=True)
    # Chromatic compression: 20 risk factors compressed far below dense column count
    assert plan.jacobian_colors < book.factor_count
    assert plan.hessian_colors is not None
    assert plan.hessian_colors < book.factor_count

    result = evaluate_sparse_book_greeks(
        plan, factors, verify_key=jax.random.key(7), num_verify_probes=4
    )
    assert bool(result.evidence.finite)
    assert result.jacobian_verification is not None and bool(
        result.jacobian_verification.passed
    )
    assert result.hessian_verification is not None and bool(
        result.hessian_verification.passed
    )

    dense_jac = jax.jacrev(evaluator)(factors)
    dense_hess = jax.hessian(lambda x: jnp.sum(evaluator(x)))(factors)
    np.testing.assert_allclose(
        np.asarray(result.position_jacobian.as_dense()),
        np.asarray(dense_jac),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        np.asarray(result.portfolio_gradient),
        np.asarray(jnp.sum(dense_jac, axis=0)),
        rtol=1.0e-11,
        atol=1.0e-11,
    )
    assert result.portfolio_hessian is not None
    np.testing.assert_allclose(
        np.asarray(result.portfolio_hessian.as_dense()),
        np.asarray(dense_hess),
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    # Cross-Greeks (vanna: d^2 V / dS_i dvol_i) are non-zero and captured off-diagonal
    hess_mat = np.asarray(result.portfolio_hessian.as_dense())
    assert abs(float(hess_mat[0, num_assets])) > 1.0e-3


def test_hybrid_mc_likelihood_ratio_digital_delta_and_vega() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.03, 0.25
    key = jax.random.key(42)
    z = jax.random.normal(key, shape=(60_000,), dtype=jnp.float64)
    params = jnp.asarray([spot, vol], dtype=jnp.float64)

    def digital_payoff(p: Array, draws: Array) -> Array:
        s0, sigma = p[0], p[1]
        st = s0 * jnp.exp(
            (rate - 0.5 * sigma * sigma) * maturity + sigma * jnp.sqrt(maturity) * draws
        )
        return jnp.exp(-rate * maturity) * (st > strike).astype(jnp.float64)

    def bs_score(p: Array, draws: Array) -> Array:
        s0, sigma = p[0], p[1]
        d_logp_ds0 = draws / (s0 * sigma * jnp.sqrt(maturity))
        d_logp_dsigma = (draws * draws - 1.0) / sigma - draws * jnp.sqrt(maturity)
        return jnp.stack((d_logp_ds0, d_logp_dsigma), axis=-1)

    res = evaluate_hybrid_mc_greeks(
        "likelihood_ratio",
        params,
        z,
        _law(),
        payoff_fn=digital_payoff,
        score_fn=bs_score,
    )
    ref_fn = lambda p: (
        evaluate_black_scholes_digital(
            BlackScholesModel(p[1]), p[0], strike, maturity, rate
        ).value
    )
    ref_val, ref_grad = jax.value_and_grad(ref_fn)(params)
    np.testing.assert_allclose(
        float(res.value), float(ref_val), atol=4.0 * float(res.standard_error)
    )
    assert np.all(
        np.abs(np.asarray(res.gradient) - np.asarray(ref_grad))
        <= 4.5 * np.asarray(res.gradient_standard_error)
    )


def test_hybrid_mc_pathwise_and_brownian_bridge_barrier() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.02, 0.2
    params = jnp.asarray([spot, vol], dtype=jnp.float64)
    z = jax.random.normal(jax.random.key(11), shape=(20_000,), dtype=jnp.float64)

    def call_payoff(p: Array, draws: Array) -> Array:
        s0, sigma = p[0], p[1]
        st = s0 * jnp.exp(
            (rate - 0.5 * sigma * sigma) * maturity + sigma * jnp.sqrt(maturity) * draws
        )
        return jnp.exp(-rate * maturity) * jnp.maximum(st - strike, 0.0)

    pw = evaluate_hybrid_mc_greeks("pathwise", params, z, _law(), payoff_fn=call_payoff)
    ref_call = lambda p: (
        evaluate_black_scholes_european(
            BlackScholesModel(p[1]), p[0], strike, maturity, rate
        ).value
    )
    _, ref_grad = jax.value_and_grad(ref_call)(params)
    assert np.all(
        np.abs(np.asarray(pw.gradient) - np.asarray(ref_grad))
        <= 4.5 * np.asarray(pw.gradient_standard_error)
    )

    # Brownian-bridge barrier smooth Delta/Vega (up-and-out call)
    steps = 16
    dt = maturity / steps
    z_steps = jax.random.normal(
        jax.random.key(99), shape=(4_000, steps), dtype=jnp.float64
    )
    barrier = 135.0

    def barrier_sim(p: Array, z_row: Array) -> tuple[Array, Array]:
        s0, sigma = p[0], p[1]
        increments = (rate - 0.5 * sigma * sigma) * dt + sigma * jnp.sqrt(dt) * z_row
        log_path = jnp.concatenate(
            (jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(increments))
        )
        path = s0 * jnp.exp(log_path)
        payoff = jnp.exp(-rate * maturity) * jnp.maximum(path[-1] - strike, 0.0)
        return path, payoff

    bb = evaluate_hybrid_mc_greeks(
        "brownian_bridge_barrier",
        params,
        z_steps,
        _law(),
        barrier_path_fn=barrier_sim,
        barrier=barrier,
        volatility_index=1,
        dt=dt,
        barrier_side="up",
        knock_in=False,
    )
    assert bool(bb.finite)
    assert float(bb.value) > 0.0
    # Verify survival probabilities lie in [0, 1] and equal 0 if breached
    surv = brownian_bridge_barrier_survival_probabilities(
        jnp.asarray([[108.0, 112.0, 111.0], [108.0, 120.0, 111.0]], dtype=jnp.float64),
        115.0,
        vol,
        dt,
        side="up",
    )
    assert 0.0 < float(surv[0]) < 1.0
    assert float(surv[1]) == 0.0


def test_hybrid_mc_pathwise_2d_multistep_asian_payoff() -> None:
    spot, strike, maturity, rate, vol = 100.0, 100.0, 1.0, 0.03, 0.25
    steps = 8
    dt = maturity / steps
    params = jnp.asarray([spot, vol], dtype=jnp.float64)
    z_2d = jax.random.normal(jax.random.key(55), shape=(2048, steps), dtype=jnp.float64)

    def asian_payoff(p: Array, draws: Array) -> Array:
        s0, sigma = p[0], p[1]
        log_inc = (rate - 0.5 * sigma * sigma) * dt + sigma * jnp.sqrt(dt) * draws
        paths = s0 * jnp.exp(jnp.cumsum(log_inc, axis=-1))
        avg_spot = jnp.mean(paths, axis=-1)
        return jnp.exp(-rate * maturity) * jnp.maximum(avg_spot - strike, 0.0)

    res = evaluate_hybrid_mc_greeks(
        "pathwise", params, z_2d, _law(), payoff_fn=asian_payoff
    )
    assert bool(res.finite)
    assert res.gradient.shape == (2,)
    assert res.gradient_standard_error.shape == (2,)
    # Compare against central finite difference on identical 2D draws.
    eps = 1.0e-6
    fd = jnp.asarray(
        [
            (
                jnp.mean(asian_payoff(params.at[i].add(eps), z_2d))
                - jnp.mean(asian_payoff(params.at[i].add(-eps), z_2d))
            )
            / (2.0 * eps)
            for i in range(2)
        ],
        dtype=jnp.float64,
    )
    np.testing.assert_allclose(
        np.asarray(res.gradient), np.asarray(fd), rtol=1.0e-5, atol=1.0e-6
    )


def test_hybrid_mc_and_implicit_greeks_validation_and_singularity() -> None:
    params = jnp.asarray([100.0, 0.2], dtype=jnp.float64)
    z_steps = jax.random.normal(jax.random.key(66), shape=(16, 4), dtype=jnp.float64)

    def _dummy_barrier(p: Array, z_row: Array) -> tuple[Array, Array]:
        path = jnp.full((5,), p[0], dtype=jnp.float64) + 0.0 * jnp.sum(z_row)
        return path, jnp.asarray(1.0, dtype=jnp.float64)

    for bad_idx in (-1, 2):
        with pytest.raises(ValueError, match="volatility_index"):
            evaluate_hybrid_mc_greeks(
                "brownian_bridge_barrier",
                params,
                z_steps,
                _law(),
                barrier_path_fn=_dummy_barrier,
                barrier=120.0,
                volatility_index=bad_idx,
                dt=0.25,
            )
    with pytest.raises(TypeError, match="volatility_index"):
        evaluate_hybrid_mc_greeks(
            "brownian_bridge_barrier",
            params,
            z_steps,
            _law(),
            barrier_path_fn=_dummy_barrier,
            barrier=120.0,
            volatility_index=True,
            dt=0.25,
        )

    with pytest.raises((ValueError, eqx.EquinoxRuntimeError)):
        brownian_bridge_barrier_survival_probabilities(
            jnp.asarray([[100.0, -5.0]], dtype=jnp.float64),
            120.0,
            0.2,
            0.25,
            side="up",
        )
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError)):
        brownian_bridge_barrier_survival_probabilities(
            jnp.asarray([[100.0, 105.0]], dtype=jnp.float64),
            120.0,
            0.0,
            0.25,
            side="up",
        )

    # Implicit Greeks refuses second_order_names explicitly and guards singular Jacobian.
    with pytest.raises(ValueError, match="second_order_names"):
        evaluate_implicit_greeks(
            jnp.eye(2, dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
            jnp.ones((2,), dtype=jnp.float64),
            jnp.zeros((2,), dtype=jnp.float64),
            GreekRequest(("q0", "q1"), second_order_names=("q0",)),
            valuation_id="synthetic-implicit-second-order",
        )
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="singular"):
        evaluate_implicit_greeks(
            jnp.zeros((2, 2), dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
            jnp.ones((2,), dtype=jnp.float64),
            jnp.zeros((2,), dtype=jnp.float64),
            GreekRequest(("q0", "q1")),
            valuation_id="synthetic-implicit-singular",
        )
