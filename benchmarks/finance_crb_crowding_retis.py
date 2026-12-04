#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Synthetic institutional benchmark: Causal impact, transient control, CRB crowding & RETIS.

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
import numpy as np

import phydrax as phx
from phydrax import config as pxconfig


_SUITES = (
    "causal_impact_deconfounding",
    "multi_asset_transient_power_control",
    "crb_vs_crowding_common_noise_mfg",
    "retis_crisis_cascade_committor",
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
        "multi-desk-benchmark",
        "benchmark-decision",
    )


def _evidence(tag: str, /) -> phx.finance.FinanceEvidenceBinding:
    return phx.finance.FinanceEvidenceBinding(
        (f"synthetic-cc0-data:{tag}",),
        (f"synthetic-model:{tag}",),
        (f"native-solver:{tag}",),
        ("benchmark-candidate-only",),
    )


def _prepare_causal_impact() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    rng = np.random.default_rng(42)
    n_slices = 1200
    true_impact = 0.75
    drift = rng.uniform(-1.5, 1.5, size=n_slices)
    vol = rng.uniform(-1.5, 1.5, size=n_slices)
    covariates = np.column_stack((drift, vol))
    propensity = 1.0 / (1.0 + np.exp(-(1.4 * drift - 0.5 * vol)))
    action = (rng.uniform(size=n_slices) < propensity).astype(np.float64)
    price_change = (
        true_impact * action
        + 2.5 * drift
        + 0.6 * vol
        + rng.normal(scale=0.25, size=n_slices)
    )
    slice_times = np.arange(1, n_slices + 1, dtype=np.int64) * 1_000_000
    available_times = slice_times - 10_000
    dataset = phx.finance.execution.CausalImpactDataset(
        pre_trade_covariates=covariates,
        signed_trade_sizes=action,
        post_trade_price_changes=price_change,
        slice_times_ns=slice_times,
        available_times_ns=available_times,
        covariate_names=("pre_drift", "pre_vol"),
        law=_physical_law("benchmark-causal-impact-p"),
        evidence=_evidence("causal-impact"),
    )
    key = jax.random.key(11)
    ws = _working_set_bytes(dataset)

    def solve() -> jax.Array:
        aipw = phx.finance.execution.estimate_impact_aipw(dataset, key=key)
        tmle = phx.finance.execution.estimate_impact_tmle(dataset, key=key)
        return jnp.asarray(
            [
                aipw.effect,
                tmle.effect,
                aipw.successful.astype(jnp.float64),
                tmle.successful.astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[2] == 1.0
            and out[3] == 1.0
            and abs(out[0] - true_impact) < 0.08
            and abs(out[1] - true_impact) < 0.08
        )

    return solve, check, ws


def _prepare_transient_power_control() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    grid = phx.dynamics.TimeGrid(
        jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64),
        time_id="benchmark-transient-grid",
    )
    g1 = jnp.asarray(
        [
            [0.60, 0.15, 0.08, 0.04],
            [0.15, 0.55, 0.12, 0.05],
            [0.08, 0.12, 0.50, 0.10],
            [0.04, 0.05, 0.10, 0.45],
        ],
        dtype=jnp.float64,
    )
    g2 = jnp.asarray(
        [
            [0.20, 0.04, 0.02, 0.01],
            [0.04, 0.18, 0.03, 0.01],
            [0.02, 0.03, 0.16, 0.02],
            [0.01, 0.01, 0.02, 0.15],
        ],
        dtype=jnp.float64,
    )
    eta = jnp.diag(jnp.asarray([0.12, 0.10, 0.11, 0.09], dtype=jnp.float64))
    propagator = phx.finance.execution.MultiAssetTransientPropagator(
        jnp.stack((g1, g2), axis=0),
        jnp.asarray([1.2, 4.0], dtype=jnp.float64),
        temporary_impact=eta,
        model_id="benchmark-4asset-prop",
    )
    initial_inv = jnp.asarray([10.0, -8.0, 6.0, -5.0], dtype=jnp.float64)
    risk_cov = 0.04 * jnp.eye(4, dtype=jnp.float64) + 0.01 * jnp.ones(
        (4, 4), dtype=jnp.float64
    )
    plan = phx.finance.execution.TransientExecutionPlan(
        solver_backend="clarabel",
        power_exponent=1.5,
        risk_aversion=0.25,
        solver_tolerance=1.0e-8,
        plan_id="benchmark-powercone-exec",
    )
    ws = _working_set_bytes((propagator, grid.times, initial_inv, risk_cov))

    def solve() -> jax.Array:
        res = phx.finance.execution.solve_transient_execution_control(
            propagator,
            grid,
            initial_inv,
            covariance=risk_cov,
            plan=plan,
            physical_law=_physical_law("benchmark-transient-p"),
        )
        terminal_norm = jnp.linalg.norm(res.inventory_trajectory[-1])
        return jnp.asarray(
            [
                res.total_expected_cost,
                terminal_norm,
                res.converged.astype(jnp.float64),
                res.manipulation_evidence.manipulation_free.astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[2] == 1.0
            and out[3] == 1.0
            and out[0] > 0.0
            and out[1] < 1.0e-5
        )

    return solve, check, ws


def _prepare_crb_crowding() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    time_grid = phx.dynamics.TimeGrid(
        jnp.linspace(0.0, 1.0, 5, dtype=jnp.float64),
        time_id="benchmark-crb-grid",
    )
    problem = phx.finance.execution.MultiDeskCrowdingProblem(
        time_grid,
        jnp.full((4,), 2.0, dtype=jnp.float64),
        own_impact=1.0,
        cross_impact=0.6,
        permanent_impact=0.3,
        inventory_risk=1.5,
        crowding_risk=0.2,
        terminal_penalty=5.0,
        common_noise_shocks=jnp.asarray([0.0, 0.4], dtype=jnp.float64),
        common_noise_probabilities=jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        num_mfg_particles=6,
        physical_law=_physical_law("benchmark-crb-p"),
        problem_id="benchmark-crb-crowding",
    )
    ws = _working_set_bytes(problem)

    def solve() -> jax.Array:
        gne = phx.finance.execution.solve_crb_vs_crowding_equilibrium(
            problem, mode="open_loop_gne"
        )
        mfg = phx.finance.execution.solve_crb_vs_crowding_equilibrium(
            problem, mode="common_noise_mfg"
        )
        return jnp.asarray(
            [
                gne.price_of_anarchy,
                gne.crowding_tax,
                mfg.price_of_anarchy,
                (gne.valid & mfg.valid).astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[3] == 1.0
            and out[0] > 1.0
            and out[1] > 0.0
            and out[2] >= 1.0
        )

    return solve, check, ws


def _prepare_retis_crisis() -> tuple[
    Callable[[], jax.Array],
    Callable[[np.ndarray], bool],
    int,
]:
    spec = phx.finance.risk.FinancialRareEventSpec(
        _physical_law("benchmark-retis-p"),
        scenario_kind="barrier_knock_in",
        initial_state=jnp.asarray([-0.1], dtype=jnp.float64),
        drift=jnp.asarray([-1.5], dtype=jnp.float64),
        covariance=jnp.asarray([[1.0]], dtype=jnp.float64),
        time_step=0.08,
        calm_threshold=0.0,
        crisis_threshold=3.0,
        interfaces=(0.3, 1.0, 1.7, 2.3),
        use_stationary_a_density=True,
    )
    plan = phx.finance.risk.RareEventPathPlan(
        sampler="retis",
        move_kind="one-way-shooting",
        path_capacity=128,
        num_rounds=24,
        steps_per_round=12,
        burn_in_steps=80,
        flux_trajectories=128,
        flux_steps=40,
        uncertainty_method="moving_block_bootstrap",
        uncertainty_block_length=12,
        uncertainty_resamples=128,
    )
    probes = jnp.asarray([[-0.2], [0.5], [1.5], [2.5], [3.2]], dtype=jnp.float64)
    key = jax.random.key(99)
    ws = _working_set_bytes((spec, probes))

    def solve() -> jax.Array:
        res = phx.finance.risk.sample_financial_rare_events(spec, plan, key=key)
        q_vals = phx.finance.risk.predict_rare_event_committor(res, spec, probes)
        monotone = jnp.all(jnp.diff(q_vals) >= -1.0e-6)
        return jnp.asarray(
            [
                res.crossing_probability,
                res.reactive_flux.flux,
                q_vals[0],
                q_vals[-1],
                (res.successful & monotone).astype(jnp.float64),
            ],
            dtype=jnp.float64,
        )

    def check(out: np.ndarray) -> bool:
        return bool(
            np.all(np.isfinite(out))
            and out[4] == 1.0
            and 1.0e-6 <= out[0] <= 1.0e-2
            and out[1] > 0.0
            and out[2] < 0.25
            and out[3] > 0.75
        )

    return solve, check, ws


_PREPARERS: dict[
    str,
    Callable[[], tuple[Callable[[], jax.Array], Callable[[np.ndarray], bool], int]],
] = {
    "causal_impact_deconfounding": _prepare_causal_impact,
    "multi_asset_transient_power_control": _prepare_transient_power_control,
    "crb_vs_crowding_common_noise_mfg": _prepare_crb_crowding,
    "retis_crisis_cascade_committor": _prepare_retis_crisis,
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
    """Execute selected synthetic CRB/crowding/causal/RETIS benchmark suites."""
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
        "benchmark": "finance-crb-crowding-retis",
        "provenance": "synthetic-cc0-authored",
        "live_trading": False,
        "acceptance_basis": "correctness-and-replay-only",
        "suites": records,
        "passed": all(bool(item["passed"]) for item in records),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Synthetic benchmark for causal impact, transient control, CRB crowding & RETIS."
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
