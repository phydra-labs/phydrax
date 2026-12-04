#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for joint index-vol calibration, incremental factor graphs, and IFT Greeks."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

from phydrax.finance.calibration._calibration import CalibrationStatus
from phydrax.finance.calibration._joint_surface import (
    calibrate_joint_index_vol_surface,
    CalibratedQuoteGreekResult,
    evaluate_calibrated_quote_greeks,
    evaluate_joint_index_vol_model,
    IncrementalCalibrationState,
    IncrementalQuoteUpdateResult,
    JointIndexVolatilityCalibrationPlan,
    JointIndexVolatilityCalibrationResult,
    JointIndexVolatilityQuotes,
    prepare_incremental_surface_calibration,
    update_incremental_quote,
)
from phydrax.finance.calibration._surface import (
    SVIParameters,
    VolatilityObservationSet,
)
from phydrax.finance.core._evidence import FinanceEvidenceBinding
from phydrax.finance.core._laws import PhysicalLaw, PricingLaw, StressLaw
from phydrax.finance.models._diffusion import BlackScholesModel
from phydrax.finance.models._rough import (
    fit_markovian_rough_lift,
    PathDependentVolatilityModel,
    RoughBergomiModel,
    SignatureVolatilityModel,
)
from phydrax.finance.valuation._analytic import evaluate_black_scholes_european
from phydrax.integration._rules import GaussianCubatureRule
from phydrax.linalg import GeneralizedLSMR, LinearSolvePolicy, TolerancePolicy
from phydrax.optim import (
    DenseNewtonDogleg,
    IncrementalFactorUpdate,
    least_squares,
    LevenbergMarquardt,
    minimize,
    OptimizationTermination,
)
from phydrax.stochastic._cubature_path import straight_wiener_cubature_path


def _pricing_law() -> PricingLaw:
    return PricingLaw(
        "synthetic-vol-surface-q",
        "authored synthetic risk-neutral law for joint calibration tests",
        "joint-index-vol-layout",
        "synthetic-filtration",
        "synthetic-q",
        "synthetic-money-market",
        "uncollateralized",
    )


def _physical_law() -> PhysicalLaw:
    return PhysicalLaw(
        "synthetic-p",
        "authored synthetic physical law",
        "joint-index-vol-layout",
        "synthetic-filtration",
    )


def _stress_law() -> StressLaw:
    return StressLaw(
        "synthetic-stress",
        "authored synthetic stress law",
        "joint-index-vol-layout",
        "synthetic-filtration",
    )


def _evidence_binding() -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        ("synthetic-quote-strip",),
        ("synthetic-vol-model",),
        ("synthetic-lm-ift",),
        ("candidate-research-only",),
    )


def _synthetic_strip_grid() -> tuple[Array, Array, Array, Array, Array]:
    spot = 100.0
    rate = 0.02
    expiries_list = [0.10, 0.35]
    moneyness = np.array([-0.10, -0.05, 0.0, 0.05, 0.10], dtype=np.float64)
    idx_exp: list[float] = []
    idx_k: list[float] = []
    for expiry in expiries_list:
        fwd = spot * float(np.exp(rate * expiry))
        for k_val in moneyness:
            idx_exp.append(expiry)
            idx_k.append(fwd * float(np.exp(k_val)))
    vf_exp = jnp.asarray([0.08, 0.25], dtype=jnp.float64)
    vo_exp = jnp.asarray([0.08, 0.08, 0.25, 0.25], dtype=jnp.float64)
    vo_k = jnp.asarray([0.17, 0.21, 0.18, 0.22], dtype=jnp.float64)
    return (
        jnp.asarray(idx_exp, dtype=jnp.float64),
        jnp.asarray(idx_k, dtype=jnp.float64),
        vf_exp,
        vo_exp,
        vo_k,
    )


def test_joint_rough_bergomi_index_and_vol_index_calibration() -> None:
    law = _pricing_law()
    binding = _evidence_binding()
    spot, rate = 100.0, 0.02
    idx_exp, idx_k, vf_exp, vo_exp, vo_k = _synthetic_strip_grid()
    window = 30.0 / 365.0
    crn_key = jr.key(17)

    true_model = RoughBergomiModel(
        0.14,
        1.35,
        -0.72,
        jnp.asarray([0.0, 0.60], dtype=jnp.float64),
        jnp.asarray([0.032, 0.044], dtype=jnp.float64),
    )
    truth = evaluate_joint_index_vol_model(
        true_model,
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        vol_index_future_expiries=vf_exp,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_window=window,
        num_paths=512,
        num_steps=32,
        num_soe_factors=12,
        key=crn_key,
    )
    quotes = JointIndexVolatilityQuotes(
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=truth.index_implied_volatilities,
        vol_index_future_expiries=vf_exp,
        vol_index_futures=truth.vol_index_futures,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=truth.vol_index_option_prices,
        vol_index_option_weights=jnp.full((vo_exp.size,), 4.0, dtype=jnp.float64),
        vol_index_window=window,
    )
    init_model = RoughBergomiModel(
        0.24,
        1.00,
        -0.50,
        jnp.asarray([0.0, 0.60], dtype=jnp.float64),
        jnp.asarray([0.050, 0.058], dtype=jnp.float64),
    )
    plan = JointIndexVolatilityCalibrationPlan(
        "rough_bergomi",
        law,
        num_paths=512,
        num_steps=32,
        num_soe_factors=12,
        maximum_steps=60,
        tolerance=1.0e-7,
        initial_damping=1.0e-2,
    )
    result = calibrate_joint_index_vol_surface(
        plan, quotes, init_model, key=crn_key, evidence_binding=binding
    )

    assert isinstance(result, JointIndexVolatilityCalibrationResult)
    assert isinstance(result.model, RoughBergomiModel)
    assert result.candidate_only is True
    assert result.live_trading is False
    assert result.pricing_law_id == law.law_id
    assert result.evidence_binding == binding
    assert result.status is CalibrationStatus.SUCCESS
    assert bool(result.converged)
    assert bool(result.arbitrage.valid)
    assert float(result.index_iv_rmse) < 1.0e-4
    assert float(result.vol_index_future_rmse) < 1.0e-4
    assert float(result.vol_index_option_rmse) < 1.0e-4

    # Verify rough-Bergomi parameter recovery and rough ATM skew power-law diagnostic.
    assert abs(float(result.model.hurst) - float(true_model.hurst)) < 1.5e-2
    assert (
        abs(
            float(result.model.volatility_of_variance)
            - float(true_model.volatility_of_variance)
        )
        < 5.0e-2
    )
    assert abs(float(result.model.correlation) - float(true_model.correlation)) < 2.0e-2
    np.testing.assert_allclose(
        np.asarray(result.model.forward_variance_values),
        np.asarray(true_model.forward_variance_values),
        rtol=2.5e-2,
        atol=1.0e-3,
    )
    assert bool(jnp.all(result.atm_skews < 0.0))
    assert bool(jnp.isfinite(result.atm_skew_power_law_exponent))
    assert float(result.atm_skew_power_law_exponent) < -0.10

    # Verify fit against quotes from an independent fit_markovian_rough_lift.
    horizon_total = float(jnp.maximum(jnp.max(idx_exp), jnp.max(vf_exp) + window))
    opt_lift = fit_markovian_rough_lift(true_model.hurst, horizon_total, num_factors=8)
    indep_eval = evaluate_joint_index_vol_model(
        true_model,
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        vol_index_future_expiries=vf_exp,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_window=window,
        num_paths=1024,
        num_steps=32,
        key=jr.key(99),
        lift=opt_lift,
    )
    indep_quotes = JointIndexVolatilityQuotes(
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=indep_eval.index_implied_volatilities,
        vol_index_future_expiries=vf_exp,
        vol_index_futures=indep_eval.vol_index_futures,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=indep_eval.vol_index_option_prices,
        vol_index_window=window,
    )
    indep_res = calibrate_joint_index_vol_surface(
        plan, indep_quotes, init_model, key=crn_key
    )
    assert bool(indep_res.arbitrage.valid)
    assert float(indep_res.index_iv_rmse) < 5.0e-3
    assert float(indep_res.vol_index_future_rmse) < 5.0e-3


def test_joint_signature_vol_and_pdv_calibration() -> None:
    law = _pricing_law()
    spot, rate = 100.0, 0.02
    idx_exp, idx_k, vf_exp, vo_exp, vo_k = _synthetic_strip_grid()
    window = 30.0 / 365.0
    key_sig = jr.key(29)

    # 1) SignatureVolatilityModel via MC with fixed CRN (depth 1: 3 weights + rho).
    true_sig = SignatureVolatilityModel(
        jnp.asarray([0.20, 0.03, -0.05], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.65,
    )
    sig_truth = evaluate_joint_index_vol_model(
        true_sig,
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        vol_index_future_expiries=vf_exp,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_window=window,
        num_paths=512,
        num_steps=32,
        key=key_sig,
    )
    sig_quotes = JointIndexVolatilityQuotes(
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=sig_truth.index_implied_volatilities,
        vol_index_future_expiries=vf_exp,
        vol_index_futures=sig_truth.vol_index_futures,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=sig_truth.vol_index_option_prices,
        vol_index_option_weights=jnp.full((vo_exp.size,), 4.0, dtype=jnp.float64),
        vol_index_window=window,
    )
    init_sig = SignatureVolatilityModel(
        jnp.asarray([0.26, -0.01, -0.02], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.35,
    )
    sig_plan = JointIndexVolatilityCalibrationPlan(
        "signature_vol",
        law,
        num_paths=512,
        num_steps=32,
        signature_depth=1,
        signature_mode="mc",
        maximum_steps=60,
        tolerance=1.0e-7,
    )
    sig_res = calibrate_joint_index_vol_surface(
        sig_plan, sig_quotes, init_sig, key=key_sig
    )
    assert isinstance(sig_res.model, SignatureVolatilityModel)
    assert sig_res.candidate_only is True
    assert sig_res.live_trading is False
    assert bool(sig_res.converged)
    assert bool(sig_res.arbitrage.valid)
    assert float(sig_res.index_iv_rmse) < 1.0e-4
    assert float(sig_res.vol_index_future_rmse) < 1.0e-4
    assert float(sig_res.vol_index_option_rmse) < 1.0e-4
    np.testing.assert_allclose(
        np.asarray(sig_res.model.signature_weights),
        np.asarray(true_sig.signature_weights),
        rtol=2.5e-2,
        atol=5.0e-3,
    )

    # 2) SignatureVolatilityModel via deterministic 1D Romano-Touzi Wiener cubature.
    cubature_1d = straight_wiener_cubature_path(GaussianCubatureRule(1, 3).prepared)
    cub_truth = evaluate_joint_index_vol_model(
        true_sig,
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        vol_index_future_expiries=vf_exp,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_window=window,
        cubature=cubature_1d,
        substeps_per_segment=4,
    )
    cub_quotes = JointIndexVolatilityQuotes(
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=cub_truth.index_implied_volatilities,
        vol_index_future_expiries=vf_exp,
        vol_index_futures=cub_truth.vol_index_futures,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=cub_truth.vol_index_option_prices,
        vol_index_window=window,
    )
    cub_plan = JointIndexVolatilityCalibrationPlan(
        "signature_vol",
        law,
        signature_depth=1,
        signature_mode="cubature",
        substeps_per_segment=4,
        maximum_steps=60,
        tolerance=1.0e-8,
    )
    cub_res = calibrate_joint_index_vol_surface(
        cub_plan, cub_quotes, init_sig, key=key_sig, cubature=cubature_1d
    )
    assert bool(cub_res.converged)
    assert bool(cub_res.arbitrage.valid)
    assert float(cub_res.index_iv_rmse) < 1.0e-5
    assert float(cub_res.vol_index_future_rmse) < 1.0e-5

    # 3) PathDependentVolatilityModel joint calibration smoke & accuracy check.
    key_pdv = jr.key(41)
    true_pdv = PathDependentVolatilityModel(
        0.08,
        -0.14,
        0.58,
        return_decays=(20.0, 3.0),
        squared_decays=(20.0, 3.0),
        initial_squared_factors=(0.04, 0.04),
    )
    pdv_truth = evaluate_joint_index_vol_model(
        true_pdv,
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        vol_index_future_expiries=vf_exp,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_window=window,
        num_paths=512,
        num_steps=32,
        key=key_pdv,
    )
    pdv_quotes = JointIndexVolatilityQuotes(
        spot=spot,
        rate=rate,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=pdv_truth.index_implied_volatilities,
        vol_index_future_expiries=vf_exp,
        vol_index_futures=pdv_truth.vol_index_futures,
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=pdv_truth.vol_index_option_prices,
        vol_index_option_weights=jnp.full((vo_exp.size,), 4.0, dtype=jnp.float64),
        vol_index_window=window,
    )
    init_pdv = PathDependentVolatilityModel(
        0.11,
        -0.08,
        0.46,
        return_decays=(20.0, 3.0),
        squared_decays=(20.0, 3.0),
        initial_squared_factors=(0.04, 0.04),
    )
    pdv_plan = JointIndexVolatilityCalibrationPlan(
        "pdv",
        law,
        num_paths=512,
        num_steps=32,
        maximum_steps=60,
        tolerance=1.0e-7,
    )
    pdv_res = calibrate_joint_index_vol_surface(
        pdv_plan, pdv_quotes, init_pdv, key=key_pdv
    )
    assert isinstance(pdv_res.model, PathDependentVolatilityModel)
    assert pdv_res.candidate_only is True
    assert pdv_res.live_trading is False
    assert bool(pdv_res.converged)
    assert bool(pdv_res.arbitrage.valid)
    assert float(pdv_res.index_iv_rmse) < 1.0e-4
    assert float(pdv_res.vol_index_future_rmse) < 1.0e-4
    assert abs(float(pdv_res.model.beta_0) - float(true_pdv.beta_0)) < 1.5e-2
    assert abs(float(pdv_res.model.beta_1) - float(true_pdv.beta_1)) < 2.0e-2
    assert abs(float(pdv_res.model.beta_2) - float(true_pdv.beta_2)) < 2.5e-2


def _three_expiry_svi_observations() -> VolatilityObservationSet:
    expiries_grid = (0.25, 0.50, 1.00)
    svi_specs = (
        SVIParameters(0.006, 0.055, -0.55, 0.01, 0.16),
        SVIParameters(0.014, 0.075, -0.50, 0.015, 0.19),
        SVIParameters(0.030, 0.105, -0.45, 0.02, 0.23),
    )
    k_grid = jnp.linspace(-0.28, 0.28, 7, dtype=jnp.float64)
    exp_list: list[Array] = []
    k_list: list[Array] = []
    iv_list: list[Array] = []
    for expiry, params in zip(expiries_grid, svi_specs, strict=True):
        w = params.total_variance(k_grid)
        exp_list.append(jnp.full_like(k_grid, expiry))
        k_list.append(k_grid)
        iv_list.append(jnp.sqrt(w / expiry))
    return VolatilityObservationSet(
        jnp.concatenate(exp_list),
        jnp.concatenate(k_list),
        jnp.concatenate(iv_list),
    )


def _cold_svi_initial(
    slice_count: int, quote_entries: Array, slice_indices: tuple[int, ...]
) -> Array:
    idx_arr = jnp.asarray(slice_indices, dtype=jnp.int32)
    target_w = quote_entries[:, 1]
    weights = quote_entries[:, 2]
    thetas = jnp.stack(
        tuple(
            jnp.sum(jnp.where(idx_arr == idx, weights * target_w, 0.0))
            / jnp.sum(jnp.where(idx_arr == idx, weights, 0.0))
            for idx in range(slice_count)
        )
    )
    raw = jnp.zeros((slice_count, 5), dtype=jnp.float64)
    raw = raw.at[:, 0].set(jnp.log(jnp.expm1(0.8 * thetas)))
    raw = raw.at[:, 1].set(jnp.log(jnp.expm1(0.1 * thetas + 1.0e-4)))
    raw = raw.at[:, 4].set(jnp.log(jnp.expm1(jnp.full_like(thetas, 0.2))))
    return raw


def test_incremental_factor_graph_single_quote_update_matches_cold_batch() -> None:
    law = _pricing_law()
    binding = _evidence_binding()
    obs = _three_expiry_svi_observations()

    state = prepare_incremental_surface_calibration(
        obs,
        law,
        calendar_weight=10.0,
        relinearization_threshold=1.0e-4,
        maximum_steps=250,
        tolerance=1.0e-12,
        evidence_binding=binding,
    )
    assert isinstance(state, IncrementalCalibrationState)
    assert state.slice_count == 3
    assert state.quote_count == 21
    assert state.candidate_only is True
    assert state.live_trading is False
    assert bool(state.arbitrage.valid)
    assert int(state.incremental_graph.update_count) == 0

    # Perturb one quote on expiry 1 (quotes 7..13 belong to slice_1).
    target_quote = 8
    bumped_iv = float(obs.implied_volatilities[target_quote]) + 0.0025
    update_res = update_incremental_quote(
        state,
        quote_index=target_quote,
        implied_volatility=bumped_iv,
    )
    assert isinstance(update_res, IncrementalQuoteUpdateResult)
    assert isinstance(update_res.factor_update, IncrementalFactorUpdate)
    assert update_res.candidate_only is True
    assert update_res.live_trading is False
    assert update_res.pricing_law_id == law.law_id
    assert bool(update_res.converged)
    assert bool(update_res.arbitrage.valid)
    assert update_res.reoptimized_block_ids == ("slice_1",)

    # Verify IncrementalFactorUpdate evidence identifies ONLY slice_1 and quote_8.
    fu = update_res.factor_update
    assert fu.topology_changed is False
    assert int(fu.update_count) == 1
    assert np.array_equal(
        np.asarray(fu.affected_parameters), np.array([False, True, False])
    )
    assert np.array_equal(
        np.asarray(fu.relinearized_parameters), np.array([False, True, False])
    )
    changed_indices = np.flatnonzero(np.asarray(fu.changed_factors))
    assert changed_indices.tolist() == [target_quote]

    # Untouched slices 0 and 2 must be bit-identical.
    np.testing.assert_array_equal(
        np.asarray(update_res.raw_parameters[0]), np.asarray(state.raw_parameters[0])
    )
    np.testing.assert_array_equal(
        np.asarray(update_res.raw_parameters[2]), np.asarray(state.raw_parameters[2])
    )

    # Compare warm incremental solve to a cold full-surface batch least_squares solve.
    graph = update_res.state.incremental_graph.prepared.graph
    cold_init = _cold_svi_initial(
        3, update_res.state.quote_entries, update_res.state.quote_slice_indices
    )
    lm_policy = LevenbergMarquardt(
        initial_damping=1.0e-3,
        linear_policy=LinearSolvePolicy(
            GeneralizedLSMR(),
            tolerance=TolerancePolicy(relative=1.0e-11, absolute=1.0e-13, max_steps=256),
        ),
    )
    cold_opt = least_squares(
        graph.as_least_squares_problem(),
        cold_init,
        method=lm_policy,
        termination=OptimizationTermination(
            absolute_optimality=1.0e-12,
            relative_optimality=0.0,
            absolute_step=1.0e-14,
            relative_step=1.0e-14,
            maximum_steps=250,
        ),
        args=update_res.state.quote_entries,
    )
    assert bool(cold_opt.successful)
    np.testing.assert_allclose(
        np.asarray(update_res.raw_parameters),
        np.asarray(cold_opt.parameters),
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    # Now add a newly arrived quote on expiry 2 (slice_2) via add_incremental_factor.
    new_k = 0.04
    base_iv_2 = float(update_res.surface.implied_volatility(1.00, new_k))
    added_res = update_incremental_quote(
        update_res.state,
        expiry=1.00,
        log_moneyness=new_k,
        implied_volatility=base_iv_2 + 0.004,
    )
    assert bool(added_res.converged)
    assert added_res.factor_update.topology_changed is True
    assert int(added_res.factor_update.update_count) == 2
    assert added_res.state.quote_count == 22
    assert added_res.reoptimized_block_ids == ("slice_2",)
    assert np.array_equal(
        np.asarray(added_res.factor_update.affected_parameters),
        np.array([False, False, True]),
    )
    assert bool(added_res.factor_update.changed_factors[-1])

    graph_22 = added_res.state.incremental_graph.prepared.graph
    cold_init_22 = _cold_svi_initial(
        3, added_res.state.quote_entries, added_res.state.quote_slice_indices
    )
    cold_opt_22 = least_squares(
        graph_22.as_least_squares_problem(),
        cold_init_22,
        method=lm_policy,
        termination=OptimizationTermination(
            absolute_optimality=1.0e-12,
            relative_optimality=0.0,
            absolute_step=1.0e-14,
            relative_step=1.0e-14,
            maximum_steps=250,
        ),
        args=added_res.state.quote_entries,
    )
    np.testing.assert_allclose(
        np.asarray(added_res.raw_parameters),
        np.asarray(cold_opt_22.parameters),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_ift_calibrated_quote_greeks_match_bump_and_recalibrate_svi() -> None:
    law = _pricing_law()
    binding = _evidence_binding()
    k_obs = jnp.linspace(-0.30, 0.30, 9, dtype=jnp.float64)
    expiry = jnp.asarray(0.50, dtype=jnp.float64)
    spot = jnp.asarray(100.0, dtype=jnp.float64)
    rate = jnp.asarray(0.02, dtype=jnp.float64)

    def _svi_w(raw: Array, k: Array) -> Array:
        a = jax.nn.softplus(raw[0])
        b = jax.nn.softplus(raw[1]) + 1.0e-10
        rho = 0.999 * jnp.tanh(raw[2])
        m = raw[3]
        sig = jax.nn.softplus(raw[4]) + 1.0e-10
        s = k - m
        return a + b * (rho * s + jnp.sqrt(s**2 + sig**2))

    true_params = SVIParameters(0.015, 0.08, -0.55, 0.02, 0.18)
    # Non-zero overdetermined noise ensures the full 2nd-order IFT Hessian term is active.
    noise = jnp.asarray(
        [2.0e-4, -1.0e-4, 3.0e-4, -2.0e-4, 1.0e-4, -3.0e-4, 2.0e-4, -1.0e-4, 1.0e-4],
        dtype=jnp.float64,
    )
    quotes_iv = jnp.sqrt((true_params.total_variance(k_obs) + noise) / expiry)

    def _residual(raw: Array, q_iv: Array) -> Array:
        return _svi_w(raw, k_obs) - (q_iv**2) * expiry

    def _book_valuation(raw: Array, q_iv: Array) -> Array:
        vol_call = jnp.sqrt(_svi_w(raw, jnp.asarray(-0.12, dtype=jnp.float64)) / expiry)
        vol_put = jnp.sqrt(_svi_w(raw, jnp.asarray(0.18, dtype=jnp.float64)) / expiry)
        k_call = spot * jnp.exp(rate * expiry - 0.12)
        k_put = spot * jnp.exp(rate * expiry + 0.18)
        c_val = evaluate_black_scholes_european(
            BlackScholesModel(vol_call), spot, k_call, expiry, rate, option_type="call"
        ).value
        p_val = evaluate_black_scholes_european(
            BlackScholesModel(vol_put), spot, k_put, expiry, rate, option_type="put"
        ).value
        return c_val + 0.75 * p_val + 0.25 * q_iv[4]

    init_raw = jnp.asarray([-4.0, -2.5, -0.5, 0.0, -1.5], dtype=jnp.float64)
    result = evaluate_calibrated_quote_greeks(
        _residual,
        _book_valuation,
        init_raw,
        quotes_iv,
        law,
        route="implicit_stationarity",
        tolerance=1.0e-12,
        valuation_id="synthetic-svi-book-ift",
        evidence_binding=binding,
    )
    assert isinstance(result, CalibratedQuoteGreekResult)
    assert result.candidate_only is True
    assert result.live_trading is False
    assert result.pricing_law_id == law.law_id
    assert result.evidence_binding == binding
    assert bool(result.converged)
    assert float(result.residual_norm) > 1.0e-4
    assert float(result.jacobian_min_singular_value) > 0.0
    assert float(result.jacobian_condition_number) > 1.0
    assert result.implicit_greek_result is not None

    # Exact central finite-difference bump-and-recalibrate oracle across every quote.
    lm = LevenbergMarquardt(
        initial_damping=1.0e-3,
        linear_policy=LinearSolvePolicy(
            GeneralizedLSMR(),
            tolerance=TolerancePolicy(relative=1.0e-11, absolute=1.0e-13, max_steps=256),
        ),
    )
    term_lm = OptimizationTermination(
        absolute_optimality=1.0e-10,
        relative_optimality=0.0,
        absolute_step=1.0e-13,
        relative_step=1.0e-13,
        maximum_steps=150,
    )
    term_nt = OptimizationTermination(
        absolute_optimality=1.0e-14,
        relative_optimality=0.0,
        absolute_step=1.0e-15,
        relative_step=1.0e-15,
        maximum_steps=50,
    )

    @jax.jit
    def _recalibrate_and_price(q_vec: Array) -> Array:
        r1 = least_squares(
            _residual,
            result.calibrated_parameters,
            method=lm,
            termination=term_lm,
            args=q_vec,
        )
        r2 = minimize(
            lambda p, args: 0.5 * jnp.sum(_residual(p, args) ** 2),
            r1.parameters,
            method=DenseNewtonDogleg(),
            termination=term_nt,
            args=q_vec,
        )
        return _book_valuation(r2.parameters, q_vec)

    step = 1.0e-6
    fd_sens = jnp.stack(
        tuple(
            (
                _recalibrate_and_price(quotes_iv.at[j].add(step))
                - _recalibrate_and_price(quotes_iv.at[j].add(-step))
            )
            / (2.0 * step)
            for j in range(quotes_iv.size)
        )
    )
    np.testing.assert_allclose(
        np.asarray(result.quote_sensitivities),
        np.asarray(fd_sens),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_ift_implicit_least_squares_route_matches_bump_and_recalibrate_curve() -> None:
    law = _pricing_law()
    tenors = jnp.asarray([0.5, 1.0, 2.0, 3.0, 5.0, 10.0], dtype=jnp.float64)
    tau = 2.0
    factor_1 = (1.0 - jnp.exp(-tenors / tau)) / (tenors / tau)
    factor_2 = factor_1 - jnp.exp(-tenors / tau)

    def _zero_rate(theta: Array, t: Array) -> Array:
        f1 = (1.0 - jnp.exp(-t / tau)) / (t / tau)
        f2 = f1 - jnp.exp(-t / tau)
        return theta[0] + theta[1] * f1 + theta[2] * f2

    true_theta = jnp.asarray([0.045, -0.012, 0.008], dtype=jnp.float64)
    quotes = (
        true_theta[0]
        + true_theta[1] * factor_1
        + true_theta[2] * factor_2
        + jnp.asarray([2.0e-4, -1.5e-4, 1.0e-4, -2.0e-4, 1.5e-4, -1.0e-4])
    )
    cf_times = jnp.asarray([1.5, 4.0, 7.5], dtype=jnp.float64)
    cf_amounts = jnp.asarray([5.0, 5.0, 105.0], dtype=jnp.float64)

    def _residual(theta: Array, q: Array) -> Array:
        return _zero_rate(theta, tenors) - q

    def _bond_book(theta: Array, q: Array) -> Array:
        rates = _zero_rate(theta, cf_times)
        return jnp.sum(cf_amounts * jnp.exp(-rates * cf_times)) + 10.0 * q[0]

    init_theta = jnp.asarray([0.03, 0.0, 0.0], dtype=jnp.float64)
    ils_res = evaluate_calibrated_quote_greeks(
        _residual,
        _bond_book,
        init_theta,
        quotes,
        law,
        route="implicit_least_squares",
        tolerance=1.0e-11,
        valuation_id="synthetic-curve-book-ils",
    )
    stat_res = evaluate_calibrated_quote_greeks(
        _residual,
        _bond_book,
        init_theta,
        quotes,
        law,
        route="implicit_stationarity",
        tolerance=1.0e-11,
        valuation_id="synthetic-curve-book-stat",
    )
    assert bool(ils_res.converged)
    assert bool(stat_res.converged)
    np.testing.assert_allclose(
        np.asarray(ils_res.quote_sensitivities),
        np.asarray(stat_res.quote_sensitivities),
        rtol=1.0e-7,
        atol=1.0e-7,
    )

    term_nt = OptimizationTermination(
        absolute_optimality=1.0e-15,
        relative_optimality=0.0,
        absolute_step=1.0e-15,
        relative_step=1.0e-15,
        maximum_steps=40,
    )

    @jax.jit
    def _price_curve(q: Array) -> Array:
        opt = minimize(
            lambda th, args: 0.5 * jnp.sum(_residual(th, args) ** 2),
            ils_res.calibrated_parameters,
            method=DenseNewtonDogleg(),
            termination=term_nt,
            args=q,
        )
        return _bond_book(opt.parameters, q)

    step = 1.0e-6
    fd = jnp.stack(
        tuple(
            (_price_curve(quotes.at[j].add(step)) - _price_curve(quotes.at[j].add(-step)))
            / (2.0 * step)
            for j in range(quotes.size)
        )
    )
    np.testing.assert_allclose(
        np.asarray(ils_res.quote_sensitivities),
        np.asarray(fd),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_fail_closed_pricing_law_and_selector_contracts() -> None:
    p_law = _physical_law()
    s_law = _stress_law()
    q_law = _pricing_law()
    obs = _three_expiry_svi_observations()

    with pytest.raises(TypeError):
        JointIndexVolatilityCalibrationPlan(
            "rough_bergomi",
            p_law,  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(TypeError):
        JointIndexVolatilityCalibrationPlan(
            "signature_vol",
            s_law,  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="model_kind"):
        JointIndexVolatilityCalibrationPlan(
            "unknown_model",  # ty: ignore[invalid-argument-type]
            q_law,
        )

    with pytest.raises(TypeError):
        prepare_incremental_surface_calibration(
            obs,
            p_law,  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(TypeError):
        evaluate_calibrated_quote_greeks(
            lambda th, q: th - q,
            lambda th, q: jnp.sum(th + q),
            jnp.ones((2,), dtype=jnp.float64),
            jnp.ones((2,), dtype=jnp.float64),
            s_law,  # ty: ignore[invalid-argument-type]
        )

    with pytest.raises(ValueError, match="route"):
        evaluate_calibrated_quote_greeks(
            lambda th, q: th - q,
            lambda th, q: jnp.sum(th + q),
            jnp.ones((2,), dtype=jnp.float64),
            jnp.ones((2,), dtype=jnp.float64),
            q_law,
            route="bad_route",  # ty: ignore[invalid-argument-type]
        )

    # Mismatched model kind and initial model fail closed with TypeError.
    plan = JointIndexVolatilityCalibrationPlan("rough_bergomi", q_law, num_paths=64)
    idx_exp, idx_k, vf_exp, vo_exp, vo_k = _synthetic_strip_grid()
    quotes = JointIndexVolatilityQuotes(
        spot=100.0,
        rate=0.02,
        index_expiries=idx_exp,
        index_strikes=idx_k,
        index_implied_volatilities=jnp.full((idx_exp.size,), 0.20, dtype=jnp.float64),
        vol_index_future_expiries=vf_exp,
        vol_index_futures=jnp.full((vf_exp.size,), 0.20, dtype=jnp.float64),
        vol_index_option_expiries=vo_exp,
        vol_index_option_strikes=vo_k,
        vol_index_option_prices=jnp.full((vo_exp.size,), 0.01, dtype=jnp.float64),
    )
    wrong_model = PathDependentVolatilityModel(0.08, -0.2, 0.5)
    with pytest.raises(TypeError, match="RoughBergomiModel"):
        calibrate_joint_index_vol_surface(plan, quotes, wrong_model, key=jr.key(0))

    # Legacy PRNGKey is refused by @checked PRNGKey boundary.
    rb_model = RoughBergomiModel(
        0.15, 1.2, -0.7, jnp.asarray([0.0, 1.0]), jnp.asarray([0.04, 0.04])
    )
    with pytest.raises((TypeError, ValueError)):
        calibrate_joint_index_vol_surface(plan, quotes, rb_model, key=jr.PRNGKey(0))


def test_cubature_vix_is_ft_measurable_and_exact_for_linear_sig_vol() -> None:
    # Linear depth-1 SignatureVolatilityModel: sigma_t = l0 + l1*t + l2*W_t (well above floor).
    l0, l1, l2 = 0.25, 0.04, 0.08
    model = SignatureVolatilityModel(
        jnp.asarray([l0, l1, l2], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.5,
        volatility_floor=1.0e-5,
        floor_smoothness=1.0e-5,
    )
    cubature = straight_wiener_cubature_path(GaussianCubatureRule(1, 3).prepared)
    expiry = 0.50
    window = 0.25
    ev = evaluate_joint_index_vol_model(
        model,
        spot=100.0,
        rate=0.02,
        index_expiries=jnp.asarray([expiry], dtype=jnp.float64),
        index_strikes=jnp.asarray([100.0], dtype=jnp.float64),
        vol_index_future_expiries=jnp.asarray([expiry], dtype=jnp.float64),
        vol_index_window=window,
        cubature=cubature,
        substeps_per_segment=4,
    )
    # Closed-form F_T-measurable conditional VIX_T^2 on outer cubature endpoints W_T = sqrt(T)*omega:
    # (1/Delta) int_0^Delta [ (l0 + l1*(T + s) + l2*W_T)^2 + l2^2 * s ] ds
    # = a^2 + a*l1*Delta + (l1^2 * Delta^2)/3 + (l2^2 * Delta)/2, where a = l0 + l1*T + l2*W_T.
    w_t = jnp.sqrt(expiry) * jnp.sum(cubature.increments[:, :, 0], axis=1)
    a = l0 + l1 * expiry + l2 * w_t
    exact_vix_sq = (
        a**2 + a * l1 * window + (l1**2) * (window**2) / 3.0 + 0.5 * (l2**2) * window
    )
    exact_future = float(jnp.sum(cubature.weights * jnp.sqrt(exact_vix_sq)))
    np.testing.assert_allclose(
        float(ev.vol_index_futures[0]), exact_future, rtol=1.0e-10, atol=1.0e-12
    )


def test_joint_evaluation_aligns_nonuniform_expiries_without_variance_shrinkage() -> None:
    sigma = 0.20
    flat_sig = SignatureVolatilityModel(
        jnp.asarray([sigma, 0.0, 0.0], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=0.0,
    )
    # Non-grid-aligned expiries on coarse num_steps=8 must land directly on grid knots.
    ev = evaluate_joint_index_vol_model(
        flat_sig,
        spot=100.0,
        rate=0.02,
        index_expiries=jnp.asarray([0.37, 0.73], dtype=jnp.float64),
        index_strikes=jnp.asarray([100.0, 100.0], dtype=jnp.float64),
        vol_index_future_expiries=jnp.asarray([0.37], dtype=jnp.float64),
        vol_index_window=0.10,
        num_paths=4096,
        num_steps=8,
        key=jr.key(303),
    )
    np.testing.assert_allclose(
        np.asarray(ev.index_implied_volatilities), sigma, atol=1.0e-2
    )


def test_incremental_prepare_refuses_unconverged_and_ift_conditions_stationarity_hessian() -> (
    None
):
    law = _pricing_law()
    obs = _three_expiry_svi_observations()
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="converge"):
        prepare_incremental_surface_calibration(
            obs,
            law,
            maximum_steps=1,
            tolerance=1.0e-15,
        )

    # For implicit_stationarity, jacobian_condition_number must audit the actual IFT operator H_tt.
    q = jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64)

    def _res(theta: Array, quotes: Array) -> Array:
        return jnp.asarray(
            [
                theta[0] - quotes[0],
                10.0 * (theta[1] - quotes[1]),
                theta[0] + theta[1] - quotes[2],
            ],
            dtype=jnp.float64,
        )

    def _val(theta: Array, quotes: Array) -> Array:
        return jnp.sum(theta**2) + jnp.sum(quotes)

    res = evaluate_calibrated_quote_greeks(
        _res,
        _val,
        jnp.zeros((2,), dtype=jnp.float64),
        q,
        law,
        route="implicit_stationarity",
        tolerance=1.0e-12,
    )
    assert bool(res.converged)
    assert res.implicit_greek_result is not None
    assert res.implicit_greek_result.evidence.condition_estimate is not None
    np.testing.assert_allclose(
        float(res.jacobian_condition_number),
        float(res.implicit_greek_result.evidence.condition_estimate),
        rtol=1.0e-10,
    )
