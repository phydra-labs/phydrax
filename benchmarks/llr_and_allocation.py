#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for LLR belief propagation and resource allocation.

Covers three coupled discrete/continuous decision-making substrates:

1. ``llr-belief-propagation`` (:mod:`phydrax.pgm`): scaling over quasi-cyclic
   parity-graph lifting factor and codeword batch size comparing ``layered`` vs
   ``flooding`` schedules of :class:`~phydrax.pgm.LLRBeliefPropagationPlan`.
2. ``contiguous-partition-and-pairing`` (:mod:`phydrax.combinatorial`): scaling
   over resource-block count comparing :class:`~phydrax.combinatorial.HybridRidingPeaks`
   against :class:`~phydrax.combinatorial.ExactContiguousPartition`, plus
   :class:`~phydrax.combinatorial.OrthogonalityPairingPlan` and incremental
   dirty-row Gram updates (:func:`~phydrax.combinatorial.update_dirty_rows`).
3. ``alpha-fair-allocation`` (:mod:`phydrax.optim`): scaling over batch block
   count and user count for box-constrained :func:`~phydrax.optim.solve_alpha_fair_allocation`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._memory import fitted_scaling_exponent
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax.combinatorial import (
    ContiguousPartitionSpace,
    ExactContiguousPartition,
    HybridRidingPeaks,
    IncrementalGramState,
    initialize_incremental_gram,
    LinearCombinatorialProblem,
    OrthogonalityPairingPlan,
    OrthogonalityScoringMode,
    solve_combinatorial,
    update_dirty_rows,
)
from phydrax.optim import (
    AlphaFairAllocationPlan,
    solve_alpha_fair_allocation,
)
from phydrax.pgm import (
    build_quasi_cyclic_parity_graph,
    LLRBeliefPropagationPlan,
    LLRCheckUpdateRule,
    LLRScheduleKind,
    prepare_llr_belief_propagation,
    PreparedLLRBeliefPropagation,
    QuasiCyclicLiftingSpec,
    run_llr_belief_propagation,
)


_T = TypeVar("_T")
type BenchmarkSection = Literal["llr", "combinatorial", "alpha-fair"]

_ALL_SECTIONS: tuple[BenchmarkSection, ...] = ("llr", "combinatorial", "alpha-fair")
_QC_BASE_MATRIX = np.asarray(
    [
        [0, 1, 2, -1, 0, -1, 1, 2],
        [1, -1, 0, 1, 2, 0, -1, 1],
        [-1, 2, 1, 0, -1, 1, 2, 0],
        [2, 0, -1, 2, 1, 2, 0, -1],
    ],
    dtype=np.int32,
)
_LLR_ES_N0_DB = 0.0


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the LLR and allocation benchmark."""

    sections: tuple[BenchmarkSection, ...]
    lifting_factors: tuple[int, ...]
    llr_batch_sizes: tuple[int, ...]
    llr_rule: LLRCheckUpdateRule
    llr_max_iterations: int
    partition_blocks: tuple[int, ...]
    partition_agents: int
    max_exact_agents: int
    pairing_entities: tuple[int, ...]
    pairing_feature_dim: int
    alpha_fair_batches: tuple[int, ...]
    alpha_fair_users: tuple[int, ...]
    seed: int
    smoke: bool
    warmup: int
    repeats: int
    output_json: Path | None


def _compiler_record(compiled: _CompiledExecutable) -> dict[str, Any]:
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "flops": evidence.flops,
        "bytes_accessed": evidence.bytes_accessed,
        "argument_bytes": evidence.argument_bytes,
        "output_bytes": evidence.output_bytes,
        "temporary_bytes": evidence.temporary_bytes,
        "generated_code_bytes": evidence.generated_code_bytes,
        "source": evidence.source,
        "estimated_device_memory_bytes": evidence.estimated_device_memory_bytes,
        "unavailable_reason": evidence.unavailable_reason,
    }


def _measure_compiled_phase(
    phase: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
) -> tuple[_T, dict[str, Any]]:
    dynamic, static = eqx.partition(payload, eqx.is_array)

    def _entry(leaves: Any) -> _T:
        return fn(eqx.combine(leaves, static))

    jitted = jax.jit(_entry)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(dynamic),
        lambda lowered: lowered.compile(),
    )
    result, execution = measure_repeated(
        lambda: compiled(dynamic),
        warmup=warmup,
        repeats=repeats,
    )
    return result, {
        "phase": phase,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }


def _benchmark_llr_section(config: BenchmarkConfig) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    schedules: tuple[LLRScheduleKind, ...] = ("layered", "flooding")

    for lifting in config.lifting_factors:
        spec = QuasiCyclicLiftingSpec(_QC_BASE_MATRIX, lifting)
        graph, graph_build_seconds = measure_synchronized(
            lambda s=spec: build_quasi_cyclic_parity_graph(s)
        )

        prepared_by_schedule: dict[
            LLRScheduleKind, tuple[PreparedLLRBeliefPropagation, float]
        ] = {}
        for schedule in schedules:
            plan = LLRBeliefPropagationPlan(
                rule=config.llr_rule,
                schedule=schedule,
                max_iterations=config.llr_max_iterations,
                normalization_factor=0.75,
                stop_on_syndrome=True,
            )
            prepared, prep_s = measure_synchronized(
                lambda g=graph, p=plan: prepare_llr_belief_propagation(g, p)
            )
            prepared_by_schedule[schedule] = (prepared, prep_s)

        for batch_size in config.llr_batch_sizes:
            rng = np.random.default_rng(config.seed + 73 * lifting + batch_size)
            # For all-zero BPSK over AWGN, L | bit=0 ~ N(mu, 2 * mu).
            llr_mean = 4.0 * 10.0 ** (_LLR_ES_N0_DB / 10.0)
            llrs_host = rng.normal(
                llr_mean, np.sqrt(2.0 * llr_mean), size=(batch_size, graph.num_variables)
            )
            channel_llrs = jnp.asarray(llrs_host, dtype=jnp.float64)
            channel_ber = float(np.mean(llrs_host < 0.0))

            schedule_records: dict[str, dict[str, Any]] = {}
            for schedule in schedules:
                prepared, prep_s = prepared_by_schedule[schedule]

                def _run_llr(
                    args: tuple[PreparedLLRBeliefPropagation, Array],
                ) -> tuple[Array, Array, Array, Array]:
                    prep, ch = args
                    res = run_llr_belief_propagation(prep, ch)
                    return (
                        res.posterior_llrs,
                        res.syndrome_satisfied,
                        res.iterations_used,
                        res.valid,
                    )

                (post, syn_ok, iters, valid), phase = _measure_compiled_phase(
                    f"llr_bp_{schedule}",
                    _run_llr,
                    (prepared, channel_llrs),
                    warmup=config.warmup,
                    repeats=config.repeats,
                )
                host_post = np.asarray(post)
                all_valid = bool(np.all(np.asarray(valid)))
                all_finite = bool(np.all(np.isfinite(host_post)))
                bit_errors = host_post < 0.0
                med_ms = phase["execution"]["median_ms"]
                bits_per_s = (
                    None
                    if med_ms is None or med_ms <= 0.0
                    else (batch_size * graph.num_variables) / (med_ms * 1.0e-3)
                )
                schedule_records[schedule] = {
                    "prepare_seconds": prep_s,
                    "prepared_logical_bytes": logical_array_bytes(prepared),
                    "prepared_id": prepared.prepared_id,
                    "run": phase,
                    "bits_per_second": bits_per_s,
                    "diagnostics": {
                        "all_valid": all_valid,
                        "all_finite": all_finite,
                        "bit_error_rate": (
                            float(np.mean(bit_errors)) if all_valid else None
                        ),
                        "frame_error_rate": (
                            float(np.mean(np.any(bit_errors, axis=-1)))
                            if all_valid
                            else None
                        ),
                        "syndrome_satisfaction_rate": float(
                            np.mean(np.asarray(syn_ok, dtype=np.float64))
                        ),
                        "mean_iterations_used": float(
                            np.mean(np.asarray(iters, dtype=np.float64))
                        ),
                    },
                }

            layered_ms = schedule_records["layered"]["run"]["execution"]["median_ms"]
            flooding_ms = schedule_records["flooding"]["run"]["execution"]["median_ms"]
            records.append(
                {
                    "lifting_factor": lifting,
                    "num_variables": graph.num_variables,
                    "num_checks": graph.num_checks,
                    "num_edges": graph.num_edges,
                    "num_layers": len(graph.layer_check_indices),
                    "batch_size": batch_size,
                    "rule": config.llr_rule,
                    "max_iterations": config.llr_max_iterations,
                    "channel_bit_error_rate": channel_ber,
                    "graph_build_seconds": graph_build_seconds,
                    "graph_id": graph.graph_id,
                    "schedules": schedule_records,
                    "flooding_over_layered_ratio": (
                        None
                        if layered_ms is None or flooding_ms is None or layered_ms <= 0.0
                        else flooding_ms / layered_ms
                    ),
                }
            )
    return records


def _benchmark_combinatorial_section(config: BenchmarkConfig) -> dict[str, Any]:
    partition_records: list[dict[str, Any]] = []
    num_agents = config.partition_agents
    exact_method = ExactContiguousPartition(max_agents=config.max_exact_agents)
    hybrid_method = HybridRidingPeaks(refinement_sweeps=2)

    for num_blocks in config.partition_blocks:
        max_active = min(num_agents, num_blocks)
        space = ContiguousPartitionSpace(
            num_agents, num_blocks, max_active_agents=max_active
        )
        rng = np.random.default_rng(config.seed + 313 * num_blocks + num_agents)
        costs = jnp.asarray(
            rng.normal(0.0, 1.5, size=(num_agents, num_blocks)),
            dtype=jnp.float64,
        )

        def _run_hybrid(c_mat: Array) -> tuple[Array, Array, Array]:
            prob = LinearCombinatorialProblem(space, c_mat)
            res = solve_combinatorial(prob, hybrid_method)
            feasible = space.audit(res.decision).feasible
            return res.objective_value, res.valid, feasible

        (hyb_obj, hyb_valid, hyb_feas), hyb_phase = _measure_compiled_phase(
            "hybrid_riding_peaks",
            _run_hybrid,
            costs,
            warmup=config.warmup,
            repeats=config.repeats,
        )
        hyb_obj_val = float(np.asarray(hyb_obj))
        hyb_ok = bool(np.asarray(hyb_valid & hyb_feas))

        exact_entry: dict[str, Any]
        exact_obj_val: float | None = None
        if num_agents <= config.max_exact_agents:

            def _run_exact(c_mat: Array) -> tuple[Array, Array, Array]:
                prob = LinearCombinatorialProblem(space, c_mat)
                res = solve_combinatorial(prob, exact_method)
                feasible = space.audit(res.decision).feasible
                return res.objective_value, res.success, feasible

            (ex_obj, ex_ok, ex_feas), ex_phase = _measure_compiled_phase(
                "exact_contiguous_partition",
                _run_exact,
                costs,
                warmup=config.warmup,
                repeats=config.repeats,
            )
            exact_obj_val = float(np.asarray(ex_obj))
            exact_ok = bool(np.asarray(ex_ok & ex_feas))
            exact_entry = {
                "skipped": False,
                "run": ex_phase,
                "diagnostics": {
                    "objective_value": exact_obj_val if exact_ok else None,
                    "success": bool(np.asarray(ex_ok)),
                    "feasible": bool(np.asarray(ex_feas)),
                },
            }
            if not exact_ok:
                exact_obj_val = None
        else:
            exact_entry = {
                "skipped": True,
                "skipped_reason": (
                    f"num_agents={num_agents} exceeds max_exact_agents={config.max_exact_agents}"
                ),
            }

        rel_gap: float | None = None
        speedup: float | None = None
        if exact_obj_val is not None and hyb_ok:
            rel_gap = (hyb_obj_val - exact_obj_val) / max(1.0, abs(exact_obj_val))
            ex_ms = exact_entry["run"]["execution"]["median_ms"]
            hyb_ms = hyb_phase["execution"]["median_ms"]
            if ex_ms is not None and hyb_ms is not None and hyb_ms > 0.0:
                speedup = ex_ms / hyb_ms

        partition_records.append(
            {
                "num_agents": num_agents,
                "num_blocks": num_blocks,
                "max_active_agents": max_active,
                "space_structure_id": space.structure_id,
                "hybrid_riding_peaks": {
                    "run": hyb_phase,
                    "diagnostics": {
                        "objective_value": hyb_obj_val if hyb_ok else None,
                        "valid": bool(np.asarray(hyb_valid)),
                        "feasible": bool(np.asarray(hyb_feas)),
                    },
                },
                "exact_contiguous_partition": exact_entry,
                "hybrid_relative_optimality_gap": rel_gap,
                "hybrid_over_exact_speedup": speedup,
            }
        )

    pairing_records: list[dict[str, Any]] = []
    scoring_modes: tuple[OrthogonalityScoringMode, ...] = (
        "linear-weight",
        "sinr-sum-rate",
    )
    for num_entities in config.pairing_entities:
        rng = np.random.default_rng(config.seed + 509 * num_entities)
        feat_dim = config.pairing_feature_dim
        raw_vecs = rng.normal(size=(num_entities, feat_dim)) + 1j * rng.normal(
            size=(num_entities, feat_dim)
        )
        vecs = jnp.asarray(raw_vecs, dtype=jnp.complex128)
        weights = jnp.asarray(
            rng.uniform(0.5, 5.0, size=(num_entities,)), dtype=jnp.float64
        )
        layers = jnp.asarray(rng.integers(1, 3, size=(num_entities,)), dtype=jnp.int32)
        dirty_count = max(1, num_entities // 4)
        dirty_idx = jnp.arange(dirty_count, dtype=jnp.int32)
        dirty_vecs = jnp.asarray(
            rng.normal(size=(dirty_count, feat_dim))
            + 1j * rng.normal(size=(dirty_count, feat_dim)),
            dtype=jnp.complex128,
        )

        gram_state, gram_init_phase = _measure_compiled_phase(
            "initialize_incremental_gram",
            lambda v: initialize_incremental_gram(v),
            vecs,
            warmup=config.warmup,
            repeats=config.repeats,
        )

        def _dirty_update(
            args: tuple[IncrementalGramState, Array, Array],
        ) -> IncrementalGramState:
            st, idx, upd = args
            return update_dirty_rows(st, idx, upd)

        updated_state, gram_dirty_phase = _measure_compiled_phase(
            "update_dirty_rows",
            _dirty_update,
            (gram_state, dirty_idx, dirty_vecs),
            warmup=config.warmup,
            repeats=config.repeats,
        )

        mode_records: dict[str, dict[str, Any]] = {}
        for mode in scoring_modes:
            plan = OrthogonalityPairingPlan(
                correlation_threshold=0.35,
                max_group_size=min(4, num_entities),
                max_layers_per_group=6,
                scoring_mode=mode,
            )

            def _run_pair(
                args: tuple[OrthogonalityPairingPlan, IncrementalGramState, Array, Array],
            ) -> tuple[Array, Array, Array, Array]:
                p, st, w, lyr = args
                res = p.pair(st, weights=w, entity_layers=lyr)
                return (
                    res.group_scores,
                    res.max_within_group_correlation,
                    res.num_groups_used,
                    res.valid,
                )

            (scores, max_corr, n_groups, valid), pair_phase = _measure_compiled_phase(
                f"orthogonality_pairing_{mode}",
                _run_pair,
                (plan, updated_state, weights, layers),
                warmup=config.warmup,
                repeats=config.repeats,
            )
            mode_records[mode] = {
                "plan_id": plan.plan_id,
                "run": pair_phase,
                "diagnostics": {
                    "valid": bool(np.asarray(valid)),
                    "num_groups_used": int(np.asarray(n_groups)),
                    "max_within_group_correlation": float(np.asarray(max_corr)),
                    "total_group_score": float(
                        np.sum(np.asarray(scores, dtype=np.float64))
                    ),
                },
            }

        init_ms = gram_init_phase["execution"]["median_ms"]
        dirty_ms = gram_dirty_phase["execution"]["median_ms"]
        pairing_records.append(
            {
                "num_entities": num_entities,
                "feature_dim": feat_dim,
                "dirty_row_count": dirty_count,
                "gram_state_logical_bytes": logical_array_bytes(gram_state),
                "gram_initialize": gram_init_phase,
                "gram_dirty_update": gram_dirty_phase,
                "dirty_update_speedup": (
                    None
                    if init_ms is None or dirty_ms is None or dirty_ms <= 0.0
                    else init_ms / dirty_ms
                ),
                "scoring_modes": mode_records,
            }
        )

    return {
        "contiguous_partition": partition_records,
        "orthogonality_pairing": pairing_records,
    }


def _benchmark_alpha_fair_section(config: BenchmarkConfig) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    alphas: tuple[float, ...] = (1.0, 2.0)

    for batch_size in config.alpha_fair_batches:
        for num_users in config.alpha_fair_users:
            rng = np.random.default_rng(config.seed + 911 * batch_size + num_users)
            weights = jnp.asarray(
                rng.uniform(0.5, 8.0, size=(batch_size, num_users)),
                dtype=jnp.float64,
            )
            budgets = jnp.asarray(
                rng.uniform(0.6 * num_users, 1.4 * num_users, size=(batch_size,)),
                dtype=jnp.float64,
            )
            lower = jnp.full((num_users,), 0.05, dtype=jnp.float64)
            upper = jnp.full((num_users,), 3.0, dtype=jnp.float64)

            alpha_records: dict[str, dict[str, Any]] = {}
            for alpha in alphas:
                plan = AlphaFairAllocationPlan(
                    alpha=alpha, bisection_steps=64, tolerance=1.0e-12
                )

                def _run_alpha(
                    args: tuple[AlphaFairAllocationPlan, Array, Array, Array, Array],
                ) -> tuple[Array, Array, Array, Array]:
                    p, w, b, lo, hi = args
                    res = solve_alpha_fair_allocation(
                        p, w, b, lower_bounds=lo, upper_bounds=hi
                    )
                    return res.allocation, res.utility, res.budget_residual, res.valid

                (alloc, util, res_err, valid), phase = _measure_compiled_phase(
                    f"alpha_fair_{alpha:g}",
                    _run_alpha,
                    (plan, weights, budgets, lower, upper),
                    warmup=config.warmup,
                    repeats=config.repeats,
                )
                med_ms = phase["execution"]["median_ms"]
                problems_per_s = (
                    None
                    if med_ms is None or med_ms <= 0.0
                    else batch_size / (med_ms * 1.0e-3)
                )
                alpha_records[f"alpha_{alpha:g}"] = {
                    "alpha": alpha,
                    "plan_id": plan.plan_id,
                    "run": phase,
                    "problems_per_second": problems_per_s,
                    "diagnostics": {
                        "all_valid": bool(np.all(np.asarray(valid, dtype=np.bool_))),
                        "all_finite": bool(
                            np.all(np.isfinite(np.asarray(alloc, dtype=np.float64)))
                            and np.all(np.isfinite(np.asarray(util, dtype=np.float64)))
                        ),
                        "max_budget_residual": float(
                            np.max(np.asarray(res_err, dtype=np.float64))
                        ),
                    },
                }

            records.append(
                {
                    "batch_size": batch_size,
                    "num_users": num_users,
                    "variants": alpha_records,
                }
            )
    return records


def _capacity_scaling_summary(
    sections_output: dict[str, Any],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    llr_records: list[dict[str, Any]] = sections_output.get("llr_belief_propagation", [])
    if len(config.lifting_factors) >= 2 and llr_records:
        largest_batch = max(config.llr_batch_sizes)
        subset = sorted(
            (r for r in llr_records if r["batch_size"] == largest_batch),
            key=lambda item: int(item["num_edges"]),
        )
        edges = [int(r["num_edges"]) for r in subset]
        for schedule in ("layered", "flooding"):
            temps = [
                r["schedules"][schedule]["run"]["compiler"]["temporary_bytes"]
                for r in subset
            ]
            if len(edges) >= 2 and all(isinstance(v, int) and v > 0 for v in temps):
                summary[f"llr_{schedule}_temp_bytes_exponent_vs_edges"] = (
                    fitted_scaling_exponent(edges, [int(v) for v in temps])
                )

    af_records: list[dict[str, Any]] = sections_output.get("alpha_fair_allocation", [])
    if len(config.alpha_fair_users) >= 2 and af_records:
        largest_batch = max(config.alpha_fair_batches)
        subset = sorted(
            (r for r in af_records if r["batch_size"] == largest_batch),
            key=lambda item: int(item["num_users"]),
        )
        users = [int(r["num_users"]) for r in subset]
        temps = [
            r["variants"]["alpha_2"]["run"]["compiler"]["temporary_bytes"] for r in subset
        ]
        if len(users) >= 2 and all(isinstance(v, int) and v > 0 for v in temps):
            summary["alpha_fair_temp_bytes_exponent_vs_users"] = fitted_scaling_exponent(
                users, [int(v) for v in temps]
            )
    return summary


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal single-capacity smoke sweep across all sections.",
    )
    parser.add_argument(
        "--sections",
        choices=("llr", "combinatorial", "alpha-fair"),
        nargs="+",
        default=None,
        help="Sections to run (default: llr combinatorial alpha-fair).",
    )
    parser.add_argument("--lifting-factors", type=int, nargs="+", default=None)
    parser.add_argument("--llr-batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument(
        "--llr-rule",
        choices=(
            "boxplus-tanh",
            "boxplus-phi",
            "min-sum",
            "normalized-min-sum",
            "offset-min-sum",
        ),
        default="normalized-min-sum",
    )
    parser.add_argument("--llr-max-iterations", type=int, default=None)
    parser.add_argument("--partition-blocks", type=int, nargs="+", default=None)
    parser.add_argument("--partition-agents", type=int, default=None)
    parser.add_argument("--max-exact-agents", type=int, default=10)
    parser.add_argument("--pairing-entities", type=int, nargs="+", default=None)
    parser.add_argument("--pairing-feature-dim", type=int, default=8)
    parser.add_argument("--alpha-fair-batches", type=int, nargs="+", default=None)
    parser.add_argument("--alpha-fair-users", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    sections: tuple[BenchmarkSection, ...] = (
        _ALL_SECTIONS if args.sections is None else tuple(args.sections)
    )
    lifting_factors = (
        ((8,) if args.smoke else (8, 32, 128))
        if args.lifting_factors is None
        else tuple(args.lifting_factors)
    )
    llr_batch_sizes = (
        ((4,) if args.smoke else (4, 32, 128))
        if args.llr_batch_sizes is None
        else tuple(args.llr_batch_sizes)
    )
    llr_max_iterations = (
        (6 if args.smoke else 15)
        if args.llr_max_iterations is None
        else args.llr_max_iterations
    )
    partition_blocks = (
        ((8,) if args.smoke else (8, 32, 64))
        if args.partition_blocks is None
        else tuple(args.partition_blocks)
    )
    partition_agents = (
        (5 if args.smoke else 6)
        if args.partition_agents is None
        else args.partition_agents
    )
    pairing_entities = (
        ((8,) if args.smoke else (8, 16, 32))
        if args.pairing_entities is None
        else tuple(args.pairing_entities)
    )
    alpha_fair_batches = (
        ((4,) if args.smoke else (4, 32, 128))
        if args.alpha_fair_batches is None
        else tuple(args.alpha_fair_batches)
    )
    alpha_fair_users = (
        ((16,) if args.smoke else (16, 64, 256))
        if args.alpha_fair_users is None
        else tuple(args.alpha_fair_users)
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not 1 <= args.max_exact_agents <= 18:
        raise ValueError("max_exact_agents must be in [1, 18].")
    for name, values in (
        ("lifting_factors", lifting_factors),
        ("llr_batch_sizes", llr_batch_sizes),
        ("alpha_fair_batches", alpha_fair_batches),
        ("alpha_fair_users", alpha_fair_users),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"{name} must be distinct for scaling analysis.")
    if any(z < 4 for z in lifting_factors):
        raise ValueError("lifting_factors must be >= 4 for the base protograph.")
    if (
        any(b < 1 for b in llr_batch_sizes)
        or llr_max_iterations < 1
        or any(r < 1 for r in partition_blocks)
        or partition_agents < 1
        or any(e < 2 for e in pairing_entities)
        or args.pairing_feature_dim < 1
        or any(b < 1 for b in alpha_fair_batches)
        or any(u < 2 for u in alpha_fair_users)
        or args.warmup < 0
        or repeats < 1
    ):
        raise ValueError("Invalid capacity or timing configuration.")
    return BenchmarkConfig(
        sections=sections,
        lifting_factors=lifting_factors,
        llr_batch_sizes=llr_batch_sizes,
        llr_rule=args.llr_rule,
        llr_max_iterations=llr_max_iterations,
        partition_blocks=partition_blocks,
        partition_agents=partition_agents,
        max_exact_agents=args.max_exact_agents,
        pairing_entities=pairing_entities,
        pairing_feature_dim=args.pairing_feature_dim,
        alpha_fair_batches=alpha_fair_batches,
        alpha_fair_users=alpha_fair_users,
        seed=args.seed,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    sections_output: dict[str, Any] = {}
    if "llr" in config.sections:
        sections_output["llr_belief_propagation"] = _benchmark_llr_section(config)
    if "combinatorial" in config.sections:
        sections_output["combinatorial_allocation"] = _benchmark_combinatorial_section(
            config
        )
    if "alpha-fair" in config.sections:
        sections_output["alpha_fair_allocation"] = _benchmark_alpha_fair_section(config)
    return {
        "benchmark": "llr_and_allocation",
        "smoke": config.smoke,
        "environment": capture_environment().to_dict(),
        "configuration": {
            "sections": list(config.sections),
            "lifting_factors": list(config.lifting_factors),
            "llr_batch_sizes": list(config.llr_batch_sizes),
            "llr_rule": config.llr_rule,
            "llr_max_iterations": config.llr_max_iterations,
            "llr_bpsk_es_n0_db": _LLR_ES_N0_DB,
            "partition_blocks": list(config.partition_blocks),
            "partition_agents": config.partition_agents,
            "max_exact_agents": config.max_exact_agents,
            "pairing_entities": list(config.pairing_entities),
            "pairing_feature_dim": config.pairing_feature_dim,
            "alpha_fair_batches": list(config.alpha_fair_batches),
            "alpha_fair_users": list(config.alpha_fair_users),
            "warmup": config.warmup,
            "seed": config.seed,
            "repeats": config.repeats,
        },
        "capacity_scaling": _capacity_scaling_summary(sections_output, config),
        "sections": sections_output,
    }


def main(argv: list[str] | None = None) -> None:
    config = _parse_args(argv)
    payload = run_benchmark(config)
    if config.output_json is not None:
        write_json_atomic(config.output_json, payload)
    else:
        print(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
