#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Synthetic institutional benchmark: Options desk calibration, arbitrage, sparse Greeks & IREE.

100% synthetic, CC0 authored provenance, zero real-market data or proprietary alpha.
Reports preparation, first solve, warm solve, replay, and working-set bytes
separately; correctness and deterministic replay alone decide acceptance.
"""

from __future__ import annotations

import argparse
import atexit
import json
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, final

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np

import phydrax as phx
from phydrax import config as pxconfig, StrictModule
from phydrax.algebraic import SparsePolynomialSystem
from phydrax.execution import CompiledPipelinePlan, PipelineEdgeSpec, PipelineStageSpec
from phydrax.integration import GaussianCubatureRule
from phydrax.stochastic import straight_wiener_cubature_path


_SUITES = (
    "joint_sig_vol_calibration_incremental_and_ift",
    "sos_bounds_and_hodge_graph_arbitrage",
    "sparse_book_cross_greeks_and_batched_fourier",
    "compiled_iree_stablehlo_deployment_pipeline",
)


def _synchronize(value: Any, /) -> Any:
    for leaf in jax.tree.leaves(value):
        if isinstance(leaf, jax.Array):
            leaf.block_until_ready()
    return value


def _working_set_bytes(value: Any, /) -> int:
    total = 0
    for leaf in jax.tree.leaves(value):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            total += leaf.nbytes
    return total


def _pricing_law(name: str, /) -> phx.finance.PricingLaw:
    return phx.finance.PricingLaw(
        name,
        "synthetic-cc0",
        "options-desk-factors",
        "benchmark-filtration",
        "risk-neutral-q",
        "synthetic-money-market",
        "ois-collateral",
    )


def _evidence(tag: str, /) -> phx.finance.FinanceEvidenceBinding:
    return phx.finance.FinanceEvidenceBinding(
        (f"synthetic-cc0:{tag}",),
        (f"synthetic-model:{tag}",),
        (f"native-solver:{tag}",),
        ("benchmark-candidate-only",),
    )


@final
class _MultiAssetOptionBook(StrictModule):
    """Block-sparse synthetic multi-currency book for chromatic JAXPR cross-Greeks."""

    strikes: jax.Array
    maturities: jax.Array
    asset_indices: tuple[int, ...]
    currency_indices: tuple[int, ...]
    num_assets: int
    num_currencies: int

    def __call__(self, factors: jax.Array) -> jax.Array:
        spots = factors[: self.num_assets]
        vols = factors[self.num_assets : 2 * self.num_assets]
        rates = factors[2 * self.num_assets :]
        # Static per-position indexing preserves exact JAXPR sparsity for chromatic coloring.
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
            pvs.append(s * jsp.ndtr(d1) - k * jnp.exp(-r * t) * jsp.ndtr(d2))
        return jnp.stack(pvs)


@final
class _SVISurfaceKernel(StrictModule):
    """Pure single-entry-function SVI kernel for StableHLO + IREE static-ABI export."""

    level: jax.Array
    slope: jax.Array
    correlation: jax.Array
    center: jax.Array
    width: jax.Array
    expiry: jax.Array

    def __call__(self, log_moneyness: jax.Array) -> jax.Array:
        shifted = log_moneyness - self.center
        total_var = self.level + self.slope * (
            self.correlation * shifted + jnp.sqrt(shifted**2 + self.width**2)
        )
        return jnp.sqrt(total_var / self.expiry)


def _prepare_joint_calibration_incremental_and_ift() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-joint-cal-q")
    binding = _evidence("joint-cal")
    spot, rate, window = 100.0, 0.02, 30.0 / 365.0
    idx_exp = jnp.asarray([0.15, 0.15, 0.15, 0.40, 0.40, 0.40], dtype=jnp.float64)
    idx_k = jnp.asarray([94.0, 100.0, 106.0, 92.0, 100.0, 108.0], dtype=jnp.float64)
    vf_exp = jnp.asarray([0.15, 0.40], dtype=jnp.float64)
    vo_exp = jnp.asarray([0.15, 0.40], dtype=jnp.float64)
    vo_k = jnp.asarray([0.20, 0.21], dtype=jnp.float64)

    # 1) Joint Signature-Vol calibration via deterministic 1D Romano-Touzi cubature.
    true_sig = phx.finance.models.SignatureVolatilityModel(
        jnp.asarray([0.20, 0.03, -0.05], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.65,
    )
    cubature_1d = straight_wiener_cubature_path(GaussianCubatureRule(1, 3).prepared)
    cub_truth = phx.finance.calibration.evaluate_joint_index_vol_model(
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
    cub_quotes = phx.finance.calibration.JointIndexVolatilityQuotes(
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
    init_sig = phx.finance.models.SignatureVolatilityModel(
        jnp.asarray([0.24, 0.00, -0.02], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.45,
    )
    sig_plan = phx.finance.calibration.JointIndexVolatilityCalibrationPlan(
        "signature_vol",
        law,
        signature_depth=1,
        signature_mode="cubature",
        substeps_per_segment=4,
        maximum_steps=50,
        tolerance=1.0e-7,
    )

    # 2) 3-expiry incremental factor-graph SVI surface setup.
    slice_expiries = (0.25, 0.50, 1.00)
    base_slices = (
        phx.finance.calibration.SVISlice(
            0.25, phx.finance.calibration.SVIParameters(0.008, 0.04, -0.45, 0.0, 0.14)
        ),
        phx.finance.calibration.SVISlice(
            0.50, phx.finance.calibration.SVIParameters(0.016, 0.07, -0.50, 0.01, 0.18)
        ),
        phx.finance.calibration.SVISlice(
            1.00, phx.finance.calibration.SVIParameters(0.032, 0.11, -0.52, 0.02, 0.22)
        ),
    )
    k_grid = jnp.linspace(-0.24, 0.24, 7, dtype=jnp.float64)
    obs_exp = jnp.concatenate(
        tuple(jnp.full((7,), t, dtype=jnp.float64) for t in slice_expiries)
    )
    obs_k = jnp.tile(k_grid, 3)
    obs_iv = jnp.concatenate(
        tuple(
            jnp.sqrt(sl.parameters.total_variance(k_grid) / sl.expiry)
            for sl in base_slices
        )
    )
    obs_set = phx.finance.calibration.VolatilityObservationSet(
        obs_exp,
        obs_k,
        obs_iv,
    )
    inc_state = phx.finance.calibration.prepare_incremental_surface_calibration(
        obs_set,
        law,
        evidence_binding=binding,
    )
    bumped_iv = float(obs_iv[8]) + 0.0025

    # 3) Overdetermined noisy SVI slice for IFT calibrated-quote Greeks.
    k_ift = jnp.linspace(-0.25, 0.25, 7, dtype=jnp.float64)
    t_ift = jnp.asarray(0.50, dtype=jnp.float64)
    svi_true = phx.finance.calibration.SVIParameters(0.015, 0.08, -0.55, 0.02, 0.18)
    noise = jnp.asarray(
        [2.0e-4, -1.0e-4, 3.0e-4, -2.0e-4, 1.0e-4, -2.0e-4, 1.0e-4],
        dtype=jnp.float64,
    )
    q_iv_ift = jnp.sqrt((svi_true.total_variance(k_ift) + noise) / t_ift)
    init_raw = jnp.asarray([-4.0, -2.5, -0.5, 0.0, -1.5], dtype=jnp.float64)

    def _svi_w(raw: jax.Array, k: jax.Array) -> jax.Array:
        a = jax.nn.softplus(raw[0])
        b = jax.nn.softplus(raw[1]) + 1.0e-10
        rho = 0.999 * jnp.tanh(raw[2])
        m = raw[3]
        sig = jax.nn.softplus(raw[4]) + 1.0e-10
        s = k - m
        return a + b * (rho * s + jnp.sqrt(s**2 + sig**2))

    def _residual(raw: jax.Array, q_iv: jax.Array) -> jax.Array:
        return _svi_w(raw, k_ift) - (q_iv**2) * t_ift

    def _book_val(raw: jax.Array, q_iv: jax.Array) -> jax.Array:
        vol_c = jnp.sqrt(_svi_w(raw, jnp.asarray(-0.10, dtype=jnp.float64)) / t_ift)
        k_c = jnp.asarray(spot, dtype=jnp.float64) * jnp.exp(rate * t_ift - 0.10)
        return (
            phx.finance.valuation.evaluate_black_scholes_european(
                phx.finance.models.BlackScholesModel(vol_c),
                spot,
                k_c,
                t_ift,
                rate,
                option_type="call",
            ).value
            + 0.2 * q_iv[3]
        )

    ws = _working_set_bytes((idx_exp, idx_k, obs_iv, q_iv_ift))

    cal_key = jax.random.key(29)

    def solve() -> jax.Array:
        cal = phx.finance.calibration.calibrate_joint_index_vol_surface(
            sig_plan,
            cub_quotes,
            init_sig,
            key=cal_key,
            cubature=cubature_1d,
            evidence_binding=binding,
        )
        upd = phx.finance.calibration.update_incremental_quote(
            inc_state,
            quote_index=8,
            implied_volatility=bumped_iv,
        )
        ift = phx.finance.calibration.evaluate_calibrated_quote_greeks(
            _residual,
            _book_val,
            init_raw,
            q_iv_ift,
            law,
            route="implicit_stationarity",
            tolerance=1.0e-12,
            valuation_id="benchmark-svi-ift",
            evidence_binding=binding,
        )
        untouched_delta = jnp.max(
            jnp.abs(upd.raw_parameters[0] - inc_state.raw_parameters[0])
        ) + jnp.max(jnp.abs(upd.raw_parameters[2] - inc_state.raw_parameters[2]))
        ok = (
            bool(cal.converged)
            and bool(cal.arbitrage.valid)
            and bool(upd.converged)
            and upd.reoptimized_block_ids == ("slice_1",)
            and bool(ift.converged)
            and float(ift.jacobian_min_singular_value) > 0.0
        )
        return jnp.asarray(
            [
                cal.index_iv_rmse,
                untouched_delta,
                jnp.linalg.norm(ift.quote_sensitivities),
                1.0 if ok else 0.0,
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] < 1.0e-4
            and out[1] == 0.0
            and out[2] > 0.0
        )

    return solve, check, ws


def _prepare_sos_and_hodge_arbitrage() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-arb-q")
    ev = _evidence("sos-hodge")
    # Order-2 Moment-SOS dispersion payoff (A - B)^2 with exact model-free bounds [0.25, 2.25].
    payoff = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("dispersion",),
        (0, 0, 0),
        ((2, 0), (1, 1), (0, 2)),
        jnp.asarray([1.0, -2.0, 1.0], dtype=jnp.float64),
    )
    moments = SparsePolynomialSystem.from_coo(
        ("A", "B"),
        ("EA", "EB", "EA2", "EB2"),
        (0, 1, 2, 3),
        ((1, 0), (0, 1), (2, 0), (0, 2)),
        jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64),
    )
    sos_problem = phx.finance.arbitrage.MomentArbitrageProblem(
        payoff,
        law,
        moment_polynomials=moments,
        moment_values=jnp.asarray([1.0, 1.0, 2.0, 1.25], dtype=jnp.float64),
        support_lower=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
        support_upper=jnp.asarray([3.0, 3.0], dtype=jnp.float64),
        relaxation_order=2,
    )
    # Planted triangular arbitrage graph with bottleneck capacity 4 and fees 0.01/edge.
    sources = jnp.asarray([0, 1, 2], dtype=jnp.int32)
    targets = jnp.asarray([1, 2, 0], dtype=jnp.int32)
    ratios = jnp.exp(jnp.asarray([0.05, 0.05, 0.05], dtype=jnp.float64))
    graph = phx.finance.arbitrage.RelativePricingGraph(
        ("A", "B", "C"),
        sources,
        targets,
        ratios,
        edge_fees=jnp.asarray([0.01, 0.01, 0.01], dtype=jnp.float64),
        edge_capacities=jnp.asarray([10, 4, 7], dtype=jnp.int32),
    )
    ws = _working_set_bytes((ratios, sources, targets))

    def solve() -> jax.Array:
        sos = phx.finance.arbitrage.solve_sos_model_free_bounds(sos_problem, ev)
        hodge = phx.finance.arbitrage.decompose_pricing_graph_hodge(graph)
        arb = phx.finance.arbitrage.extract_capacitated_graph_arbitrage(graph)
        bound_err = jnp.maximum(
            jnp.abs(sos.lower_bound - 0.25),
            jnp.abs(sos.upper_bound - 2.25),
        )
        ok = (
            bool(sos.accepted)
            and bool(hodge.valid)
            and bool(arb.accepted)
            and bool(arb.arbitrage_detected)
        )
        return jnp.asarray(
            [
                bound_err,
                hodge.orthogonality_residual,
                arb.net_log_profit,
                1.0 if ok else 0.0,
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] < 1.0e-4
            and out[1] < 1.0e-11
            and abs(out[2] - 0.48) < 1.0e-9
        )

    return solve, check, ws


def _prepare_sparse_book_and_fourier() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-book-q")
    num_assets, num_currencies = 10, 5
    asset_indices = tuple(i // 2 for i in range(2 * num_assets))
    currency_indices = tuple(i // 2 for i in range(num_assets))
    strikes = jnp.asarray(
        [95.0 if i % 2 == 0 else 105.0 for i in range(2 * num_assets)],
        dtype=jnp.float64,
    )
    maturities = jnp.asarray(
        [0.5 if i % 2 == 0 else 1.25 for i in range(2 * num_assets)],
        dtype=jnp.float64,
    )
    evaluator = _MultiAssetOptionBook(
        strikes=strikes,
        maturities=maturities,
        asset_indices=asset_indices,
        currency_indices=currency_indices,
        num_assets=num_assets,
        num_currencies=num_currencies,
    )
    book = phx.finance.valuation.PortfolioBookValuation(
        evaluator,
        tuple(f"pos-{i}" for i in range(2 * num_assets)),
        tuple(f"spot-{i}" for i in range(num_assets))
        + tuple(f"vol-{i}" for i in range(num_assets))
        + tuple(f"rate-{c}" for c in range(num_currencies)),
        law,
        book_id="benchmark-sparse-book",
    )
    factors = jnp.concatenate(
        (
            jnp.full((num_assets,), 100.0, dtype=jnp.float64),
            jnp.linspace(0.18, 0.32, num_assets, dtype=jnp.float64),
            jnp.linspace(0.02, 0.05, num_currencies, dtype=jnp.float64),
        )
    )
    book_plan = phx.finance.valuation.prepare_sparse_book_greeks(
        book, factors, include_hessian=True
    )
    verify_key = jax.random.key(7)

    # Batched 32-strike Heston COS strip pricing.
    heston = phx.finance.models.HestonModel(2.0, 0.04, 0.3, -0.6, 0.05)
    strip_strikes = jnp.linspace(75.0, 125.0, 32, dtype=jnp.float64)
    cos_plan = phx.finance.valuation.CharacteristicCOSPlan(
        num_terms=128, truncation_width=10.0
    )
    ws = _working_set_bytes((factors, strikes, maturities, strip_strikes))

    def solve() -> jax.Array:
        greeks = phx.finance.valuation.evaluate_sparse_book_greeks(
            book_plan, factors, verify_key=verify_key, num_verify_probes=4
        )
        cos_res = phx.finance.valuation.evaluate_characteristic_cos(
            heston, 100.0, strip_strikes, 1.0, 0.03, cos_plan
        )
        hess_op = greeks.portfolio_hessian
        vanna_0 = (
            jnp.abs(hess_op.as_dense()[0, num_assets])
            if hess_op is not None
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        monotone_calls = bool(jnp.all(jnp.diff(cos_res.value) <= 1.0e-10))
        ok = (
            bool(greeks.evidence.finite)
            and greeks.jacobian_verification is not None
            and bool(greeks.jacobian_verification.passed)
            and greeks.hessian_verification is not None
            and bool(greeks.hessian_verification.passed)
            and book_plan.jacobian_colors < book.factor_count
            and book_plan.hessian_colors is not None
            and book_plan.hessian_colors < book.factor_count
            and monotone_calls
        )
        return jnp.asarray(
            [
                float(book_plan.jacobian_colors),
                float(
                    book_plan.hessian_colors
                    if book_plan.hessian_colors is not None
                    else -1
                ),
                vanna_0,
                1.0 if ok else 0.0,
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] < 25.0
            and out[1] < 25.0
            and out[2] > 1.0e-3
        )

    return solve, check, ws


def _prepare_compiled_deployment() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-deploy-q")
    ev = _evidence("deploy")
    kernel = _SVISurfaceKernel(
        level=jnp.asarray(0.02, dtype=jnp.float64),
        slope=jnp.asarray(0.15, dtype=jnp.float64),
        correlation=jnp.asarray(-0.4, dtype=jnp.float64),
        center=jnp.asarray(0.01, dtype=jnp.float64),
        width=jnp.asarray(0.2, dtype=jnp.float64),
        expiry=jnp.asarray(0.5, dtype=jnp.float64),
    )
    strikes = jnp.linspace(-0.4, 0.4, 17, dtype=jnp.float64)
    stablehlo_spec = phx.finance.deployment.FinanceDeploymentSpec(
        deployment_id="benchmark-svi-stablehlo",
        target="stablehlo",
        law=law,
        evidence=ev,
        input_names=("log_moneyness",),
        output_names=("implied_volatility",),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    iree_spec = phx.finance.deployment.FinanceDeploymentSpec(
        deployment_id="benchmark-svi-iree",
        target="iree",
        law=law,
        evidence=ev,
        input_names=("log_moneyness",),
        output_names=("implied_volatility",),
        rtol=1.0e-6,
        atol=1.0e-8,
    )

    def stage_shift(k: jax.Array, params: jax.Array | None) -> jax.Array:
        shift = jnp.asarray(0.0, dtype=jnp.float64) if params is None else params
        return k + shift

    def stage_svi(k: jax.Array, _params: jax.Array | None) -> jax.Array:
        return kernel(k)

    pipe_plan = CompiledPipelinePlan(
        "benchmark-svi-pipeline",
        (
            PipelineStageSpec("shift", fn=stage_shift, estimated_latency_ns=1_000_000),
            PipelineStageSpec("svi", fn=stage_svi, estimated_latency_ns=1_000_000),
        ),
        (PipelineEdgeSpec("shift-to-svi", "shift", "svi"),),
        execution_mode="eager-jax",
    )
    pipe_spec = phx.finance.deployment.FinancePipelineSpec(
        pipe_plan,
        law=law,
        evidence=ev,
        latency_budget_ns=5_000_000_000,
    )
    prepared_pipe = phx.finance.deployment.prepare_finance_pipeline(
        pipe_spec,
        warmup_inputs={"shift": strikes},
        warmup_params={"shift": jnp.asarray(0.01, dtype=jnp.float64)},
    )
    tmpdir = tempfile.TemporaryDirectory(prefix="phydrax-bench-iree-")
    atexit.register(tmpdir.cleanup)
    out_path = Path(tmpdir.name) / "svi_kernel"
    hlo = phx.finance.deployment.export_finance_callable(
        kernel, (strikes,), stablehlo_spec
    )
    iree_art = phx.finance.deployment.export_finance_callable(
        kernel, (strikes,), iree_spec, path=out_path
    )
    exe = phx.finance.deployment.load_finance_artifact(iree_art)
    strikes_host = np.asarray(strikes, dtype=np.float64)
    ref_out = np.asarray(kernel(strikes), dtype=np.float64)
    pipe_ref = kernel(strikes + 0.02)
    ws = _working_set_bytes((strikes, strikes_host, ref_out, pipe_ref))

    def solve() -> jax.Array:
        # Keep tmpdir referenced across warm/replay calls until process exit.
        _ = tmpdir.name
        iree_out = np.asarray(exe(strikes_host), dtype=np.float64)
        iree_err = float(np.max(np.abs(iree_out - ref_out)))
        pipe_res = phx.finance.deployment.execute_finance_pipeline(
            prepared_pipe,
            {"shift": strikes},
            dynamic_params={"shift": jnp.asarray(0.02, dtype=jnp.float64)},
            step_index=1,
        )
        pipe_err = float(jnp.max(jnp.abs(pipe_res.outputs["svi"] - pipe_ref)))
        ok = (
            bool(hlo.parity.passed)
            and bool(iree_art.parity.passed)
            and bool(pipe_res.within_latency_budget)
            and (not hlo.spec.live_trading)
            and (not iree_art.spec.live_trading)
        )
        return jnp.asarray(
            [
                hlo.parity.maximum_absolute_error,
                iree_err,
                pipe_err,
                1.0 if ok else 0.0,
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] <= 1.0e-12
            and out[1] <= 1.0e-6
            and out[2] <= 1.0e-12
        )

    return solve, check, ws


_PREPARERS: dict[
    str,
    Callable[
        [],
        tuple[Callable[[], jax.Array], Callable[[np.ndarray], bool], int],
    ],
] = {
    "joint_sig_vol_calibration_incremental_and_ift": _prepare_joint_calibration_incremental_and_ift,
    "sos_bounds_and_hodge_graph_arbitrage": _prepare_sos_and_hodge_arbitrage,
    "sparse_book_cross_greeks_and_batched_fourier": _prepare_sparse_book_and_fourier,
    "compiled_iree_stablehlo_deployment_pipeline": _prepare_compiled_deployment,
}


def run_suite(name: str, *, repeats: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    solve, check, working_set_bytes = _PREPARERS[name]()
    prep_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    first = _synchronize(solve())
    first_seconds = time.perf_counter() - t1

    warm_samples: list[float] = []
    warm_last = first
    for _ in range(repeats):
        ts = time.perf_counter()
        warm_last = _synchronize(solve())
        warm_samples.append(time.perf_counter() - ts)

    tr = time.perf_counter()
    replay = _synchronize(solve())
    replay_seconds = time.perf_counter() - tr

    first_host = np.asarray(first, dtype=np.float64)
    warm_host = np.asarray(warm_last, dtype=np.float64)
    replay_host = np.asarray(replay, dtype=np.float64)
    max_replay_err = float(
        max(
            np.max(np.abs(first_host - replay_host)),
            np.max(np.abs(warm_host - replay_host)),
        )
    )
    correctness_passed = check(first_host) and check(replay_host)
    replay_passed = max_replay_err <= 1.0e-10
    return {
        "suite": name,
        "preparation": {"seconds": prep_seconds},
        "first_solve": {"seconds": first_seconds},
        "warm_solve": {
            "repeats": repeats,
            "samples_seconds": warm_samples,
            "mean_seconds": float(np.mean(warm_samples)),
        },
        "replay": {"seconds": replay_seconds},
        "working_set_bytes": working_set_bytes,
        "result": [float(v) for v in first_host],
        "maximum_replay_error": max_replay_err,
        "correctness_passed": correctness_passed,
        "replay_passed": replay_passed,
        "passed": bool(correctness_passed and replay_passed),
    }


def run(suites: Sequence[str], *, repeats: int = 2) -> dict[str, object]:
    """Execute selected options-desk calibration, arbitrage, Greeks, and deployment suites."""
    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    selected = tuple(suites)
    if not selected or any(name not in _SUITES for name in selected):
        raise ValueError("suites must name supported benchmark suites.")
    if len(set(selected)) != len(selected):
        raise ValueError("suites must not contain duplicates.")
    results = [run_suite(name, repeats=repeats) for name in selected]
    return {
        "benchmark": "finance-options-desk-pipeline",
        "provenance": "synthetic-cc0-authored",
        "live_trading": False,
        "acceptance_basis": "correctness-and-replay-only",
        "passed": all(bool(item["passed"]) for item in results),
        "suites": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic institutional options-desk calibration, arbitrage, Greeks, and IREE benchmark."
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=_SUITES,
        dest="suites",
        help="Subset of suites to run (default: all).",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Warm solve repeats.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    selected = _SUITES if args.suites is None else tuple(args.suites)
    report = run(selected, repeats=args.repeats)
    encoded = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
