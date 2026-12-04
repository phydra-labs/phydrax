#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Synthetic institutional benchmark: Sparse 2,000-asset PowerCone, KKT VJP, CPCV & DP holdout.

100% synthetic, CC0 authored provenance, zero real-market data or proprietary alpha.
Reports preparation, first solve, warm solve, replay, and working-set bytes
separately; correctness and deterministic replay alone decide acceptance.
"""

from __future__ import annotations

import argparse
import json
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
from phydrax.linalg import FailurePolicy
from phydrax.optim import ClarabelInteriorPoint, ConvexSolvePolicy, ConvexTermination
from phydrax.privacy import (
    NeighboringRelation,
    PrivacyBudget,
    PrivacyDefinition,
    PrivacyUnit,
    PrivateDataScope,
)


_SUITES = (
    "sparse_2000_asset_factor_power_impact",
    "differentiable_kkt_decision_focused_loop",
    "cpcv_pbo_eprocess_validation",
    "dp_reusable_holdout_and_rie_covariance",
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


def _physical_law(name: str, /) -> phx.finance.PhysicalLaw:
    return phx.finance.PhysicalLaw(
        name,
        "synthetic-cc0",
        "multi-asset-universe",
        "benchmark-rebalance",
    )


def _evidence(tag: str, /) -> phx.finance.FinanceEvidenceBinding:
    return phx.finance.FinanceEvidenceBinding(
        (f"synthetic-cc0:{tag}",),
        (f"synthetic-model:{tag}",),
        (f"native-solver:{tag}",),
        ("benchmark-candidate-only",),
    )


def _prepare_sparse_factor_power_impact() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(2026)
    # 1) Institutional-scale 2,000-asset sparse factor + PowerCone compilation check
    n_large, k_large = 2000, 12
    ids_large = tuple(f"syn:{i:04d}" for i in range(n_large))
    mu_large = jnp.asarray(rng.normal(0.05, 0.02, size=n_large), dtype=jnp.float64)
    loadings_large = jnp.asarray(
        rng.normal(0.0, 0.15, size=(n_large, k_large)), dtype=jnp.float64
    )
    f_cov_large = jnp.asarray(
        0.04 * np.eye(k_large, dtype=np.float64)
        + 0.005 * np.ones((k_large, k_large), dtype=np.float64)
    )
    idio_large = jnp.asarray(rng.uniform(0.01, 0.04, size=n_large), dtype=jnp.float64)
    w0_large = jnp.full((n_large,), 1.0 / n_large, dtype=jnp.float64)
    law_large = _physical_law("benchmark-2000-asset-p")
    forecast_large = phx.finance.portfolio.ForecastLaw(
        ids_large,
        mu_large,
        None,
        law=law_large,
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence("sparse-2000"),
        factor_loadings=loadings_large,
        factor_covariance=f_cov_large,
        idiosyncratic_variance=idio_large,
    )
    prob_large = phx.finance.portfolio.PortfolioProblem(
        forecast_large,
        phx.finance.portfolio.MeanVarianceObjective(2.0, return_weight=1.0),
        phx.finance.portfolio.PortfolioConstraints(
            lower_weights=jnp.zeros(n_large, dtype=jnp.float64),
            upper_weights=jnp.full((n_large,), 0.02, dtype=jnp.float64),
        ),
        problem_id="benchmark-2000-power",
        decision_time_ns=2,
        current_weights=w0_large,
        impact_term=phx.finance.portfolio.PowerImpactTerm(
            jnp.full((n_large,), 0.05, dtype=jnp.float64),
            exponent=1.5,
        ),
    )

    # 2) Active 400-asset sparse factor + PowerCone solve on Clarabel
    n_solve, k_solve = 400, 8
    ids_solve = tuple(f"syn-s:{i:04d}" for i in range(n_solve))
    mu_solve = jnp.asarray(rng.normal(0.06, 0.025, size=n_solve), dtype=jnp.float64)
    loadings_solve = jnp.asarray(
        rng.normal(0.0, 0.12, size=(n_solve, k_solve)), dtype=jnp.float64
    )
    f_cov_solve = jnp.asarray(0.03 * np.eye(k_solve, dtype=np.float64))
    idio_solve = jnp.asarray(rng.uniform(0.015, 0.035, size=n_solve), dtype=jnp.float64)
    w0_solve = jnp.full((n_solve,), 1.0 / n_solve, dtype=jnp.float64)
    forecast_solve = phx.finance.portfolio.ForecastLaw(
        ids_solve,
        mu_solve,
        None,
        law=_physical_law("benchmark-400-asset-p"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence("sparse-400"),
        factor_loadings=loadings_solve,
        factor_covariance=f_cov_solve,
        idiosyncratic_variance=idio_solve,
    )
    prob_solve = phx.finance.portfolio.PortfolioProblem(
        forecast_solve,
        phx.finance.portfolio.MeanVarianceObjective(2.0, return_weight=1.0),
        phx.finance.portfolio.PortfolioConstraints(
            lower_weights=jnp.zeros(n_solve, dtype=jnp.float64),
            upper_weights=jnp.full((n_solve,), 0.05, dtype=jnp.float64),
        ),
        problem_id="benchmark-400-power",
        decision_time_ns=2,
        current_weights=w0_solve,
        impact_term=phx.finance.portfolio.PowerImpactTerm(
            jnp.full((n_solve,), 0.05, dtype=jnp.float64),
            exponent=1.5,
        ),
    )
    policy = ConvexSolvePolicy(
        ClarabelInteriorPoint(presolve=False),
        termination=ConvexTermination(
            absolute=1.0e-7, relative=1.0e-7, maximum_steps=200
        ),
        failure=FailurePolicy("status"),
    )
    compiled_large = phx.finance.portfolio.compile_portfolio_problem(
        prob_large, lowering="sparse"
    )
    compiled_solve = phx.finance.portfolio.compile_portfolio_problem(
        prob_solve, lowering="sparse"
    )
    large_var_count = float(compiled_large.plan.variable_count)
    ws = _working_set_bytes(
        (
            mu_large,
            loadings_large,
            idio_large,
            mu_solve,
            loadings_solve,
            idio_solve,
            compiled_solve,
        )
    )

    def solve() -> jax.Array:
        solved = phx.finance.portfolio.solve_portfolio_problem(
            compiled_solve,
            policy=policy,
            feasibility_tolerance=1.0e-4,
        )
        budget_err = jnp.abs(jnp.sum(solved.decision.weights) - 1.0)
        return jnp.asarray(
            [
                large_var_count,
                budget_err,
                solved.certificate.primal_residual,
                solved.certificate.certified.astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[0] >= 2000.0
            and out[3] == 1.0
            and out[1] < 1.0e-4
            and out[2] < 1.0e-4
        )

    return solve, check, ws


def _prepare_differentiable_kkt_loop() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(7)
    n_assets = 8
    ids = tuple(f"asset:{i}" for i in range(n_assets))
    factor = rng.normal(0.0, 0.15, size=(n_assets, 2))
    cov = factor @ factor.T + 0.04 * np.eye(n_assets, dtype=np.float64)
    realized_next = jnp.asarray(
        [0.06, 0.04, 0.02, 0.01, -0.01, -0.02, -0.03, 0.05], dtype=jnp.float64
    )
    stream = jnp.asarray(rng.normal(0.0, 0.2, size=(n_assets, 6, 2)), dtype=jnp.float64)
    times = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)
    sig_encoder = phx.finance.econometrics.StreamingSignatureEncoder(
        2, depth=2, include_time=True
    )
    ranker = phx.finance.econometrics.CrossSectionalRankTransform(
        mode="sinkhorn", temperature=0.35
    )
    forecast = phx.finance.portfolio.ForecastLaw(
        ids,
        jnp.zeros((n_assets,), dtype=jnp.float64),
        jnp.asarray(cov, dtype=jnp.float64),
        law=_physical_law("benchmark-diff-kkt-p"),
        as_of_time_ns=1,
        available_time_ns=2,
        evidence=_evidence("diff-kkt"),
    )
    problem = phx.finance.portfolio.PortfolioProblem(
        forecast,
        phx.finance.portfolio.MeanVarianceObjective(2.0, return_weight=1.0),
        phx.finance.portfolio.PortfolioConstraints(
            lower_weights=jnp.zeros((n_assets,), dtype=jnp.float64),
            upper_weights=jnp.full((n_assets,), 0.4, dtype=jnp.float64),
        ),
        problem_id="benchmark-diff-kkt",
        decision_time_ns=2,
    )
    layer = phx.finance.portfolio.prepare_differentiable_portfolio(
        problem, mode="qp_implicit"
    )
    sig_feats = sig_encoder.encode_stream(stream, times=times).final_output
    theta0 = jnp.linspace(-0.15, 0.15, sig_feats.shape[-1], dtype=jnp.float64)
    ws = _working_set_bytes((stream, sig_feats, realized_next))

    def loss_fn(theta: jax.Array) -> jax.Array:
        raw_scores = sig_feats @ theta
        ranked = ranker(raw_scores)
        weights = layer(0.05 * ranked)
        return -jnp.dot(weights, realized_next) + 0.01 * jnp.sum(theta**2)

    val_and_grad = jax.value_and_grad(loss_fn)

    @jax.jit
    def run_steps(theta_init: jax.Array) -> jax.Array:
        l0, g0 = val_and_grad(theta_init)

        def step(carry: jax.Array, _: None) -> tuple[jax.Array, None]:
            _, grad = val_and_grad(carry)
            return carry - 0.5 * grad, None

        theta_final, _ = jax.lax.scan(step, theta_init, None, length=12)
        l_final = loss_fn(theta_final)
        return jnp.asarray(
            [l0, l_final, jnp.linalg.norm(g0)],
            dtype=jnp.float64,
        )

    def solve() -> jax.Array:
        return run_steps(theta0)

    def check(out: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(out)) and out[2] > 0.0 and out[1] < out[0])

    return solve, check, ws


def _prepare_cpcv_pbo_eprocess() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(123)
    n_obs, n_trials = 120, 20
    # 19 null synthetic streams + 1 planted strong positive synthetic stream.
    panel = rng.normal(0.0, 0.02, size=(n_obs, n_trials))
    panel[:, 0] += 0.008
    panel_arr = jnp.asarray(panel, dtype=jnp.float64)
    law = _physical_law("benchmark-cpcv-p")
    plan = phx.finance.econometrics.CPCVPlan(n_groups=6, n_test_groups=2, embargo_bars=2)
    prepared = phx.finance.econometrics.prepare_cpcv_from_indices(
        n_obs, plan, label_horizon=2, step_ns=100
    )
    seq_spec = phx.finance.econometrics.SequentialTestSpec(
        law,
        null_mean=0.0,
        alpha=0.05,
        scale_bound=0.2,
        method="ons",
        alternative="greater",
    )
    ws = _working_set_bytes(panel_arr)

    def solve() -> jax.Array:
        cpcv_res = phx.finance.econometrics.evaluate_cpcv(prepared, panel_arr, law=law)
        pbo = phx.finance.econometrics.probability_of_backtest_overfitting(
            cpcv_res.is_scores, cpcv_res.oos_scores
        )
        dsr = phx.finance.econometrics.deflated_sharpe_ratio(
            panel_arr[:, 0], num_trials=n_trials
        )
        eproc = phx.finance.econometrics.evaluate_e_process_path(
            jnp.clip(panel_arr[:, 0], -0.19, 0.19), seq_spec
        )
        return jnp.asarray(
            [
                pbo.pbo,
                dsr.dsr,
                eproc.final_state.max_e_value,
                (pbo.valid & dsr.valid & eproc.valid).astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and 0.0 <= out[0] <= 0.35
            and out[1] > 0.5
            and out[2] > 1.0
        )

    return solve, check, ws


def _prepare_dp_holdout_and_rie() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(99)
    p, n = 60, 120
    # Synthetic spiked population covariance.
    factors = rng.normal(0.0, 0.35, size=(p, 3))
    true_cov = factors @ factors.T + 0.25 * np.eye(p, dtype=np.float64)
    samples = rng.multivariate_normal(np.zeros(p), true_cov, size=n)
    sample_cov = (samples.T @ samples) / n
    sample_err = float(np.linalg.norm(sample_cov - true_cov, ord="fro"))
    law = _physical_law("benchmark-rie-p")
    rie_def = phx.finance.econometrics.RIECleaningDefinition()

    holdout_data = jnp.asarray(rng.uniform(0.2, 0.8, size=(200,)), dtype=jnp.float64)
    scope = PrivateDataScope(
        "benchmark-synthetic-holdout",
        PrivacyDefinition(
            PrivacyUnit("holdout-observation"),
            NeighboringRelation.ADD_OR_REMOVE_ONE,
        ),
    )
    budget = PrivacyBudget(epsilon=2.0, delta=1.0e-5)
    h_spec = phx.finance.qualification.ReusableHoldoutSpec(
        scope,
        budget,
        mechanism="gaussian",
        threshold=0.05,
        noise_scale=0.02,
        minimum_holdout_size=199,
    )
    k0, k1, k2 = jr.split(jr.key(2026), 3)
    sample_cov_arr = jnp.asarray(sample_cov, dtype=jnp.float64)
    true_cov_arr = jnp.asarray(true_cov, dtype=jnp.float64)
    ws = _working_set_bytes((sample_cov_arr, holdout_data))

    def solve() -> jax.Array:
        rie = phx.finance.econometrics.clean_covariance_rie(
            sample_cov_arr, n, rie_def, law
        )
        rie_err = jnp.linalg.norm(rie.covariance.matrix - true_cov_arr, ord="fro")
        ledger = phx.finance.qualification.create_reusable_holdout(
            holdout_data, h_spec, key=k0
        )
        ledger, r1 = phx.finance.qualification.query_reusable_holdout(
            ledger, 0.50, key=k1, evaluator=lambda d: d
        )
        ledger, r2 = phx.finance.qualification.query_reusable_holdout(
            ledger, 0.52, key=k2, evaluator=lambda d: d
        )
        budget_ok = (
            (r2.epsilon_spent >= r1.epsilon_spent)
            and (r2.epsilon_spent <= budget.epsilon + 1.0e-9)
            and (not ledger.public_release_allowed)
        )
        return jnp.asarray(
            [
                sample_err,
                rie_err,
                r2.epsilon_spent,
                1.0 if (bool(rie.valid) and budget_ok) else 0.0,
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[1] < out[0]
            and out[2] > 0.0
        )

    return solve, check, ws


_PREPARERS: dict[
    str,
    Callable[[], tuple[Callable[[], jax.Array], Callable[[np.ndarray], bool], int]],
] = {
    "sparse_2000_asset_factor_power_impact": _prepare_sparse_factor_power_impact,
    "differentiable_kkt_decision_focused_loop": _prepare_differentiable_kkt_loop,
    "cpcv_pbo_eprocess_validation": _prepare_cpcv_pbo_eprocess,
    "dp_reusable_holdout_and_rie_covariance": _prepare_dp_holdout_and_rie,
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
    """Execute selected differentiable portfolio & validation benchmark suites."""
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
        "benchmark": "finance-differentiable-portfolio",
        "provenance": "synthetic-cc0-authored",
        "live_trading": False,
        "acceptance_basis": "correctness-and-replay-only",
        "suites": records,
        "passed": all(bool(item["passed"]) for item in records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic benchmark for sparse PowerCone portfolios, KKT VJP, CPCV & DP holdout."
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
