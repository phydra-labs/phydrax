#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Synthetic institutional benchmark: High-D exotics via QTT-AMEn, Cubature, Bermudan & ACI.

100% synthetic, CC0 authored provenance, zero real-market data or proprietary alpha.
Reports preparation, first solve, warm solve, replay, and working-set bytes
separately; correctness and deterministic replay alone decide acceptance.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

import phydrax as phx
from phydrax import config as pxconfig


_SUITES = (
    "qtt_amen_multi_asset_pde",
    "recombined_wiener_cubature_aad_greeks",
    "primal_dual_bermudan_multi_asset",
    "adaptive_conformal_exotic_envelope",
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
        "multi-asset-spot",
        "spot-filtration",
        "risk-neutral",
        "synthetic-usd-mm",
        "synthetic-ois",
    )


def _physical_law(name: str, /) -> phx.finance.PhysicalLaw:
    return phx.finance.PhysicalLaw(
        name,
        "synthetic-cc0",
        "exotic-error-stream",
        "conformal-monitoring",
    )


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _geom_basket_call_analytic(
    s1: float,
    s2: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma1: float,
    sigma2: float,
    rho: float,
) -> float:
    sigma_g = 0.5 * math.sqrt(sigma1**2 + sigma2**2 + 2.0 * rho * sigma1 * sigma2)
    q_eff = 0.25 * (sigma1**2 + sigma2**2) - 0.5 * sigma_g**2
    g0 = math.sqrt(s1 * s2)
    vol_t = sigma_g * math.sqrt(maturity)
    d1 = (math.log(g0 / strike) + (rate - q_eff + 0.5 * sigma_g**2) * maturity) / vol_t
    d2 = d1 - vol_t
    return g0 * math.exp(-q_eff * maturity) * _norm_cdf(d1) - strike * math.exp(
        -rate * maturity
    ) * _norm_cdf(d2)


def _prepare_qtt_amen_pde() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-qtt-pde-q")
    s1, s2, strike, maturity, rate = 10.0, 10.0, 10.0, 1.0, 0.04
    sigma1, sigma2, rho = 0.20, 0.25, 0.40
    exact = _geom_basket_call_analytic(
        s1, s2, strike, maturity, rate, sigma1, sigma2, rho
    )
    spots = jnp.asarray([s1, s2], dtype=jnp.float64)
    vols = jnp.asarray([sigma1, sigma2], dtype=jnp.float64)
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)
    plan = phx.finance.valuation.TensorPDEValuationPlan(
        (32, 32),
        ((-1.1, 1.1), (-1.1, 1.1)),
        time_steps=12,
        route="qtt",
        time_scheme="crank_nicolson",
        solve_method="amen",
        projection_method="qtt_svd",
        max_rank=16,
        enrichment_rank=8,
        sweeps=2,
        relative_tolerance=2.0e-4,
    )

    def payoff(s: jax.Array) -> jax.Array:
        return jnp.maximum(jnp.sqrt(s[0] * s[1]) - strike, 0.0)

    ws = _working_set_bytes((spots, vols, corr))

    def solve() -> jax.Array:
        res = phx.finance.valuation.solve_tensor_pde_valuation(
            plan,
            spots=spots,
            maturity=maturity,
            rate=rate,
            volatilities=vols,
            correlation=corr,
            payoff=payoff,
            pricing_law=law,
        )
        return jnp.asarray(
            [
                res.value,
                jnp.abs(res.value - exact) / exact,
                res.max_step_relative_residual,
                res.converged.astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[1] < 1.5e-2
            and out[2] < 5.0e-4
        )

    return solve, check, ws


def _prepare_cubature_greeks() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    law = _pricing_law("benchmark-cubature-q")
    spots = jnp.asarray([100.0, 90.0], dtype=jnp.float64)
    vols = jnp.asarray([0.22, 0.18], dtype=jnp.float64)
    divs = jnp.asarray([0.01, 0.02], dtype=jnp.float64)
    rho = 0.4
    corr = jnp.asarray([[1.0, rho], [rho, 1.0]], dtype=jnp.float64)
    rate = 0.04
    maturity = 1.0
    mu_g = 0.5 * (rate - 0.01 - 0.5 * 0.22**2) + 0.5 * (rate - 0.02 - 0.5 * 0.18**2)
    var_g = 0.25 * (0.22**2 + 0.18**2 + 2.0 * rho * 0.22 * 0.18)
    factor = math.exp(-rate * maturity + (mu_g + 0.5 * var_g) * maturity)
    exact_price = math.sqrt(100.0 * 90.0) * factor
    exact_cross_gamma = 0.25 / math.sqrt(100.0 * 90.0) * factor

    plan = phx.finance.valuation.CubatureValuationPlan(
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

    def geom_forward(s: jax.Array) -> jax.Array:
        return jnp.sqrt(s[:, 0] * s[:, 1])

    ws = _working_set_bytes((spots, vols, divs, corr))

    def solve() -> jax.Array:
        res = phx.finance.valuation.evaluate_recombined_wiener_cubature(
            plan,
            spots,
            vols,
            rate,
            maturity,
            geom_forward,
            dividend_yields=divs,
            correlation=corr,
        )
        cross_gamma = (
            jnp.asarray(jnp.nan, dtype=jnp.float64)
            if res.gamma is None
            else res.gamma[0, 1]
        )
        return jnp.asarray(
            [
                res.price,
                jnp.abs(res.price - exact_price) / exact_price,
                jnp.abs(cross_gamma - exact_cross_gamma) / exact_cross_gamma,
                res.recombination.max_moment_residual,
                (res.successful & res.recombination.all_valid).astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[4] == 1.0
            and out[1] < 1.0e-6
            and out[2] < 1.0e-5
            and out[3] < 1.0e-10
        )

    return solve, check, ws


def _prepare_primal_dual_bermudan() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    num_assets = 5
    spots = jnp.full((num_assets,), 100.0, dtype=jnp.float64)
    strike, maturity, rate = 100.0, 1.0, 0.05
    vols = jnp.full((num_assets,), 0.20, dtype=jnp.float64)
    divs = jnp.full((num_assets,), 0.08, dtype=jnp.float64)
    corr = 0.7 * jnp.eye(num_assets, dtype=jnp.float64) + 0.3 * jnp.ones(
        (num_assets, num_assets), dtype=jnp.float64
    )
    times = jnp.linspace(0.0, maturity, 6, dtype=jnp.float64)
    exercise_mask = jnp.ones((6,), dtype=jnp.bool_).at[0].set(False)
    transition = phx.finance.valuation.MultiAssetGBMTransition(
        rate, vols, dividend_yields=divs, correlation=corr
    )
    plan = phx.finance.valuation.PrimalDualBermudanPlan(
        basis="interaction",
        polynomial_degree=2,
        training_paths=2048,
        primal_paths=2048,
        dual_outer_paths=128,
        dual_inner_paths=64,
        martingale_confidence=0.99,
        antithetic=True,
    )
    law = _pricing_law("benchmark-bermudan-5d-q")
    key = jr.key(202605)

    def max_call_payoff(s: jax.Array) -> jax.Array:
        return jnp.maximum(jnp.max(s) - strike, 0.0)

    ws = _working_set_bytes((spots, vols, divs, corr, times))

    def solve() -> jax.Array:
        res = phx.finance.valuation.evaluate_primal_dual_bermudan(
            spots,
            times,
            exercise_mask,
            max_call_payoff,
            rate,
            transition,
            plan,
            key=key,
            pricing_law=law,
        )
        ok = (
            res.regression_successful
            & res.martingale_diagnostics.passed
            & res.evidence.finite
            & (res.lower_bound <= res.upper_bound + 3.0 * res.point_standard_error + 0.05)
        )
        return jnp.asarray(
            [
                res.lower_bound,
                res.upper_bound,
                res.duality_gap,
                ok.astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] > 0.0
            and out[1] >= out[0] - 0.5
        )

    return solve, check, ws


def _prepare_adaptive_conformal() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(7)
    n_steps = 400
    centers = np.zeros(n_steps, dtype=np.float64)
    # Regime shift in valuation-surrogate error scale halfway through stream.
    scales = np.concatenate(
        (np.full(n_steps // 2, 0.15), np.full(n_steps - n_steps // 2, 0.45))
    )
    targets = rng.normal(loc=0.0, scale=scales)
    plan = phx.finance.risk.FinancialConformalPlan(
        _physical_law("benchmark-aci-p"),
        mode="adaptive_aci",
        alpha=0.10,
        step_size=0.05,
        window_size=40,
    )
    c_arr = jnp.asarray(centers, dtype=jnp.float64)
    t_arr = jnp.asarray(targets, dtype=jnp.float64)
    ws = _working_set_bytes((c_arr, t_arr))

    def solve() -> jax.Array:
        res = phx.finance.risk.evaluate_adaptive_conformal_path(plan, c_arr, t_arr)
        miscov = res.miscoverage_indicators
        if miscov is None:
            raise ValueError(
                "Adaptive conformal path produced no miscoverage indicators."
            )
        covered = 1.0 - miscov.astype(jnp.float64)
        post_shift_cov = jnp.mean(covered[n_steps // 2 :])
        overall_cov = jnp.mean(covered)
        return jnp.asarray(
            [overall_cov, post_shift_cov, res.valid.astype(jnp.float64)],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[2] == 1.0
            and 0.80 <= out[0] <= 0.98
            and 0.78 <= out[1] <= 0.98
        )

    return solve, check, ws


_PREPARERS: dict[
    str,
    Callable[[], tuple[Callable[[], jax.Array], Callable[[np.ndarray], bool], int]],
] = {
    "qtt_amen_multi_asset_pde": _prepare_qtt_amen_pde,
    "recombined_wiener_cubature_aad_greeks": _prepare_cubature_greeks,
    "primal_dual_bermudan_multi_asset": _prepare_primal_dual_bermudan,
    "adaptive_conformal_exotic_envelope": _prepare_adaptive_conformal,
}


def _run_suite(name: str, *, repeats: int) -> dict[str, object]:
    t0 = time.perf_counter()
    operation, verifier, working_set_bytes = _PREPARERS[name]()
    prep_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    first = _synchronize(operation())
    first_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    replay = _synchronize(operation())
    replay_seconds = time.perf_counter() - t0

    warm_samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _synchronize(operation())
        warm_samples.append(time.perf_counter() - t0)

    first_host = np.asarray(first, dtype=np.float64)
    replay_host = np.asarray(replay, dtype=np.float64)
    replay_error = float(np.max(np.abs(replay_host - first_host)))
    correctness_passed = verifier(first_host)
    replay_passed = bool(np.all(np.isfinite(replay_host)) and replay_error <= 1.0e-10)
    return {
        "suite": name,
        "correctness_passed": correctness_passed,
        "replay_passed": replay_passed,
        "passed": correctness_passed and replay_passed,
        "maximum_replay_error": replay_error,
        "working_set_bytes": working_set_bytes,
        "result": first_host.tolist(),
        "preparation": {"seconds": prep_seconds},
        "first_solve": {"seconds": first_seconds},
        "replay": {"seconds": replay_seconds},
        "warm_solve": {
            "repeats": repeats,
            "samples_seconds": warm_samples,
            "mean_seconds": float(np.mean(warm_samples)),
        },
    }


def run(suites: Sequence[str], *, repeats: int = 1) -> dict[str, object]:
    """Execute selected high-D exotics and conformal benchmark suites."""
    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    selected = tuple(suites)
    if not selected or any(name not in _SUITES for name in selected):
        raise ValueError("suites must name supported benchmark suites.")
    if len(set(selected)) != len(selected):
        raise ValueError("suites must not contain duplicates.")
    records = [_run_suite(name, repeats=repeats) for name in selected]
    return {
        "benchmark": "finance-high-dim-exotics",
        "provenance": "synthetic-cc0-authored",
        "live_trading": False,
        "acceptance_basis": "correctness-and-replay-only",
        "suites": records,
        "passed": all(bool(item["passed"]) for item in records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic benchmark for QTT-AMEn, Cubature, Primal-Dual Bermudan & ACI."
    )
    parser.add_argument("--suite", action="append", choices=_SUITES, dest="suites")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    selected = _SUITES if args.suites is None else tuple(args.suites)
    report = run(selected, repeats=args.repeats)
    payload = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
