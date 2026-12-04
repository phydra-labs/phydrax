#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated CPU sparse linear-algebra scaling benchmark.

Compares native ``phydrax-compute`` kernels against pure-Python/JAX fallbacks on
2D or 3D Poisson and convection-diffusion CSR systems for:

1. Approximate minimum degree (AMD) ordering;
2. Supernodal Cholesky symbolic analysis, JIT lower/compile, warm factor, and solve;
3. ILU(0) symbolic analysis, JIT lower/compile, warm factor, and level-scheduled SpTRSV;
4. Pairwise aggregation and smoothed aggregation (SA) AMG hierarchy setup.

Run ``--sizes 64 144 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import phydrax.linalg as la
import phydrax.sparse as spx
from benchmarks._io import write_json_atomic
from benchmarks._memory import host_allocation_peak
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    DurationDistribution,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_paired_alternating,
    measure_repeated,
    measure_synchronized,
)
from phydrax import _config_state as config_state, config as pxconfig
from phydrax._compute import _runtime as compute_runtime, compute_identity, load_compute
from phydrax._compute._sparse import sparse_cpu_available, sparse_cpu_ffi_available


EVIDENCE_FIELDS: tuple[str, ...] = (
    "backend",
    "environment",
    "command",
    "configuration",
    "native_compute",
    "records",
)
_DISABLED_COMPUTE_SENTINEL = "/__phydrax_benchmark_disabled__/libphydrax_compute.so"


def _finite(value: float, /) -> float | None:
    return float(value) if math.isfinite(value) else None


def _speedup(fallback_ms: float | None, native_ms: float | None, /) -> float | None:
    if (
        fallback_ms is None
        or native_ms is None
        or native_ms <= 0.0
        or not math.isfinite(fallback_ms)
        or not math.isfinite(native_ms)
    ):
        return None
    return fallback_ms / native_ms


def _normalize_cost_analysis(raw: object, /) -> Mapping[str, float] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, list) and raw and isinstance(raw[0], Mapping):
        return raw[0]
    return None


def _compiler_payload(
    compiled: Any, /, *, source: str, opaque_custom_calls: bool
) -> dict[str, Any]:
    evidence = compiler_evidence(
        _normalize_cost_analysis(compiled.cost_analysis()),
        compiled.memory_analysis(),
        source=source,
        unavailable_reason="XLA cost or memory analysis unavailable for compiled executable.",
        opaque_custom_calls=opaque_custom_calls,
    )
    payload = asdict(evidence)
    payload["estimated_device_memory_bytes"] = evidence.estimated_device_memory_bytes
    return payload


@contextmanager
def _compute_execution_mode(use_native: bool, /) -> Generator[None, None, None]:
    """Run inside either the active native compute library or forced fallback."""
    if use_native:
        yield
        return
    previous_env = os.environ.get("PHYDRAX_COMPUTE_LIBRARY")
    with config_state._LOCK:
        had_config = "compute" in config_state._STATE.libraries
        previous_config = config_state._STATE.libraries.get("compute")
    pxconfig.configure(
        pxconfig.ProviderConfig(library_paths={"compute": _DISABLED_COMPUTE_SENTINEL})
    )
    os.environ["PHYDRAX_COMPUTE_LIBRARY"] = _DISABLED_COMPUTE_SENTINEL
    if compute_runtime.compute_available():
        raise RuntimeError(
            "Failed to disable native phydrax-compute library for fallback benchmark."
        )
    try:
        yield
    finally:
        if previous_env is None:
            os.environ.pop("PHYDRAX_COMPUTE_LIBRARY", None)
        else:
            os.environ["PHYDRAX_COMPUTE_LIBRARY"] = previous_env
        if had_config:
            pxconfig.configure(
                pxconfig.ProviderConfig(library_paths={"compute": previous_config})
            )
        else:
            with config_state._LOCK:
                config_state._STATE.libraries.pop("compute", None)


def _grid_side(target_vertices: int, dimension: int, /) -> int:
    raw = round(target_vertices ** (1.0 / dimension))
    return max(4, raw)


def _build_poisson_operators(
    target_vertices: int,
    dimension: int,
    /,
) -> tuple[
    spx.SparseCoordinateOperator,
    spx.SparseCoordinateOperator,
    tuple[int, ...],
    int,
    int,
]:
    """Assemble SPD Poisson and nonsymmetric convection-diffusion CSR operators."""
    side = _grid_side(target_vertices, dimension)
    grid_shape = (side,) * dimension
    n = side**dimension
    diag_val = float(2 * dimension)

    if dimension == 2:
        grid = np.arange(n, dtype=np.int32).reshape((side, side))
        diag_idx = grid.ravel()
        rows_parts = [diag_idx]
        cols_parts = [diag_idx]
        spd_parts = [np.full((n,), diag_val, dtype=np.float64)]
        gen_parts = [np.full((n,), diag_val + 0.15, dtype=np.float64)]
        for axis_pairs, drift in (
            ((grid[:, :-1].ravel(), grid[:, 1:].ravel()), 0.12),
            ((grid[:-1, :].ravel(), grid[1:, :].ravel()), 0.08),
        ):
            left, right = axis_pairs
            count = left.shape[0]
            rows_parts.extend((left, right))
            cols_parts.extend((right, left))
            spd_parts.extend(
                (
                    np.full((count,), -1.0, dtype=np.float64),
                    np.full((count,), -1.0, dtype=np.float64),
                )
            )
            gen_parts.extend(
                (
                    np.full((count,), -1.0 + drift, dtype=np.float64),
                    np.full((count,), -1.0 - drift, dtype=np.float64),
                )
            )
    else:
        grid = np.arange(n, dtype=np.int32).reshape((side, side, side))
        diag_idx = grid.ravel()
        rows_parts = [diag_idx]
        cols_parts = [diag_idx]
        spd_parts = [np.full((n,), diag_val, dtype=np.float64)]
        gen_parts = [np.full((n,), diag_val + 0.15, dtype=np.float64)]
        for axis_pairs, drift in (
            ((grid[:, :, :-1].ravel(), grid[:, :, 1:].ravel()), 0.12),
            ((grid[:, :-1, :].ravel(), grid[:, 1:, :].ravel()), 0.08),
            ((grid[:-1, :, :].ravel(), grid[1:, :, :].ravel()), 0.05),
        ):
            left, right = axis_pairs
            count = left.shape[0]
            rows_parts.extend((left, right))
            cols_parts.extend((right, left))
            spd_parts.extend(
                (
                    np.full((count,), -1.0, dtype=np.float64),
                    np.full((count,), -1.0, dtype=np.float64),
                )
            )
            gen_parts.extend(
                (
                    np.full((count,), -1.0 + drift, dtype=np.float64),
                    np.full((count,), -1.0 - drift, dtype=np.float64),
                )
            )

    rows = np.concatenate(rows_parts)
    cols = np.concatenate(cols_parts)
    spd_vals = np.concatenate(spd_parts)
    gen_vals = np.concatenate(gen_parts)

    order = np.lexsort((cols, rows))
    rows = rows[order]
    cols = cols[order]
    spd_vals = spd_vals[order]
    gen_vals = gen_vals[order]

    relation = spx.EdgeRelation(cols, rows, source_size=n, target_size=n)
    space = la.ArraySpace((n,), dtype=jnp.float64)
    spd_props = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
    )
    spd_op = spx.SparseCoordinateOperator(
        relation,
        jnp.asarray(spd_vals, dtype=jnp.float64),
        source=space,
        target=space,
        properties=spd_props,
    )
    gen_op = spx.SparseCoordinateOperator(
        relation,
        jnp.asarray(gen_vals, dtype=jnp.float64),
        source=space,
        target=space,
    )
    return spd_op, gen_op, grid_shape, n, rows.shape[0]


def _prepare_mode(
    spd_op: spx.SparseCoordinateOperator,
    gen_op: spx.SparseCoordinateOperator,
    rhs: jax.Array,
    *,
    use_native: bool,
    has_ffi: bool,
) -> dict[str, Any]:
    """Prepare, compile, and capture synchronized cold timings and memory evidence."""
    mode_label = "native" if use_native else "fallback"
    uses_ffi = use_native and has_ffi
    amd_policy = la.SparseOrderingPolicy("approximate-minimum-degree")
    chol_policy = la.SparseFactorizationPolicy(
        "cholesky",
        ordering="approximate-minimum-degree",
        fill_level=None,
    )
    ilu_policy = la.SparseFactorizationPolicy(
        "lu",
        ordering="natural",
        fill_level=0,
    )
    materialization = la.MaterializationPolicy(
        max_entries=10_000_000,
        max_bytes=256 * 1024 * 1024,
        max_workspace_bytes=256 * 1024 * 1024,
    )
    smoother = la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0)
    coarse_solver = la.DenseInversePreconditionerBuilder()
    pw_builder = la.PairwiseAggregationHierarchyBuilder(
        la.PairwiseAggregationPolicy(minimum_coarse_size=16),
        smoother,
        coarse_solver,
    )
    sa_builder = la.SmoothedAggregationHierarchyBuilder(
        la.SmoothedAggregationPolicy(minimum_coarse_size=16),
        smoother,
        coarse_solver,
    )

    with _compute_execution_mode(use_native):
        # 1. AMD ordering
        amd_cold, amd_cold_s = measure_synchronized(
            lambda: la.prepare_sparse_ordering(spd_op, amd_policy)
        )
        _, amd_host_peak = host_allocation_peak(
            lambda: la.prepare_sparse_ordering(spd_op, amd_policy)
        )

        # 2. Supernodal Cholesky analyze + JIT lower/compile + cold factor/solve
        chol_plan, chol_analyze_s = measure_synchronized(
            lambda: la.prepare_sparse_factorization(spd_op, chol_policy)
        )
        _, chol_analyze_host_peak = host_allocation_peak(
            lambda: la.prepare_sparse_factorization(spd_op, chol_policy)
        )

        def _chol_factor(
            operator: spx.SparseCoordinateOperator,
        ) -> la.PreparedSparseFactorization:
            return la.refresh_sparse_factorization(chol_plan, operator)

        chol_factor_jit = jax.jit(_chol_factor)
        chol_factor_compiled, chol_factor_comp = measure_lower_and_compile(
            lambda: chol_factor_jit.lower(spd_op),
            lambda lowered: lowered.compile(),
        )
        chol_factor_compiler = _compiler_payload(
            chol_factor_compiled,
            source=f"xla-sparse-supernodal-factor-{mode_label}",
            opaque_custom_calls=uses_ffi,
        )
        chol_factor, chol_factor_cold_s = measure_synchronized(
            lambda: chol_factor_compiled(spd_op)
        )

        def _chol_solve(
            factor: la.PreparedSparseFactorization,
            vector: jax.Array,
        ) -> la.SparseFactorizationSolveResult:
            return factor.solve(vector)

        chol_solve_jit = jax.jit(_chol_solve)
        chol_solve_compiled, chol_solve_comp = measure_lower_and_compile(
            lambda: chol_solve_jit.lower(chol_factor, rhs),
            lambda lowered: lowered.compile(),
        )
        chol_solve_compiler = _compiler_payload(
            chol_solve_compiled,
            source=f"xla-sparse-supernodal-solve-{mode_label}",
            opaque_custom_calls=uses_ffi,
        )
        chol_sol, chol_solve_cold_s = measure_synchronized(
            lambda: chol_solve_compiled(chol_factor, rhs)
        )
        rhs_norm = float(jnp.linalg.norm(rhs))
        chol_rel_res = float(jnp.linalg.norm(spd_op.mv(chol_sol.value) - rhs)) / max(
            rhs_norm, 1.0e-30
        )

        # 3. ILU(0) analyze + JIT lower/compile + cold factor + SpTRSV
        ilu_plan, ilu_analyze_s = measure_synchronized(
            lambda: la.prepare_sparse_factorization(gen_op, ilu_policy)
        )
        _, ilu_analyze_host_peak = host_allocation_peak(
            lambda: la.prepare_sparse_factorization(gen_op, ilu_policy)
        )

        def _ilu_factor(
            operator: spx.SparseCoordinateOperator,
        ) -> la.PreparedSparseFactorization:
            return la.refresh_sparse_factorization(ilu_plan, operator)

        ilu_factor_jit = jax.jit(_ilu_factor)
        ilu_factor_compiled, ilu_factor_comp = measure_lower_and_compile(
            lambda: ilu_factor_jit.lower(gen_op),
            lambda lowered: lowered.compile(),
        )
        ilu_factor_compiler = _compiler_payload(
            ilu_factor_compiled,
            source=f"xla-sparse-ilu0-factor-{mode_label}",
            opaque_custom_calls=uses_ffi,
        )
        ilu_factor, ilu_factor_cold_s = measure_synchronized(
            lambda: ilu_factor_compiled(gen_op)
        )

        elimination = ilu_plan.elimination
        if elimination is None:
            raise RuntimeError("ILU(0) plan unexpectedly omitted elimination schedule.")
        lower_analysis = elimination.lower_analysis
        lower_values = ilu_factor.factor_values[elimination.lower_positions]

        def _sptrsv(
            values: jax.Array,
            vector: jax.Array,
        ) -> la.SparseTriangularSolveResult:
            return la.solve_sparse_triangular(lower_analysis, values, vector)

        sptrsv_jit = jax.jit(_sptrsv)
        sptrsv_compiled, sptrsv_comp = measure_lower_and_compile(
            lambda: sptrsv_jit.lower(lower_values, rhs),
            lambda lowered: lowered.compile(),
        )
        sptrsv_compiler = _compiler_payload(
            sptrsv_compiled,
            source=f"xla-sparse-sptrsv-{mode_label}",
            opaque_custom_calls=uses_ffi,
        )
        sptrsv_sol, sptrsv_cold_s = measure_synchronized(
            lambda: sptrsv_compiled(lower_values, rhs)
        )

        # 4. Pairwise AMG and Smoothed Aggregation AMG setup
        pw_pre, pw_cold_s = measure_synchronized(
            lambda: pw_builder.prepare(spd_op, materialization=materialization)
        )
        _, pw_host_peak = host_allocation_peak(
            lambda: pw_builder.prepare(spd_op, materialization=materialization)
        )
        sa_pre, sa_cold_s = measure_synchronized(
            lambda: sa_builder.prepare(spd_op, materialization=materialization)
        )
        _, sa_host_peak = host_allocation_peak(
            lambda: sa_builder.prepare(spd_op, materialization=materialization)
        )

    pw_levels = (
        len(pw_pre.hierarchy.levels)
        if isinstance(pw_pre, la.MultigridPreconditioner)
        else 1
    )
    sa_levels = (
        len(sa_pre.hierarchy.levels)
        if isinstance(sa_pre, la.MultigridPreconditioner)
        else 1
    )

    def _run_amd() -> la.PreparedSparseOrdering:
        with _compute_execution_mode(use_native):
            return la.prepare_sparse_ordering(spd_op, amd_policy)

    def _run_chol_factor() -> la.PreparedSparseFactorization:
        with _compute_execution_mode(use_native):
            return chol_factor_compiled(spd_op)

    def _run_chol_solve() -> la.SparseFactorizationSolveResult:
        with _compute_execution_mode(use_native):
            return chol_solve_compiled(chol_factor, rhs)

    def _run_ilu_factor() -> la.PreparedSparseFactorization:
        with _compute_execution_mode(use_native):
            return ilu_factor_compiled(gen_op)

    def _run_sptrsv() -> la.SparseTriangularSolveResult:
        with _compute_execution_mode(use_native):
            return sptrsv_compiled(lower_values, rhs)

    def _run_pw() -> la.AbstractPreconditioner:
        with _compute_execution_mode(use_native):
            return pw_builder.prepare(spd_op, materialization=materialization)

    def _run_sa() -> la.AbstractPreconditioner:
        with _compute_execution_mode(use_native):
            return sa_builder.prepare(spd_op, materialization=materialization)

    return {
        "runners": {
            "amd_ordering": _run_amd,
            "chol_factor": _run_chol_factor,
            "chol_solve": _run_chol_solve,
            "ilu0_factor": _run_ilu_factor,
            "sptrsv": _run_sptrsv,
            "amg_pairwise": _run_pw,
            "amg_sa": _run_sa,
        },
        "meta": {
            "amd_cold_s": amd_cold_s,
            "amd_work": amd_cold.work,
            "amd_logical_bytes": logical_array_bytes(amd_cold),
            "amd_host_peak": amd_host_peak,
            "chol_analyze_s": chol_analyze_s,
            "chol_analyze_host_peak": chol_analyze_host_peak,
            "chol_factor_nnz": chol_plan.factor_nnz,
            "chol_plan_logical_bytes": logical_array_bytes(chol_plan),
            "chol_factor_comp": chol_factor_comp,
            "chol_factor_compiler": chol_factor_compiler,
            "chol_factor_cold_s": chol_factor_cold_s,
            "chol_factor_logical_bytes": logical_array_bytes(chol_factor),
            "chol_solve_comp": chol_solve_comp,
            "chol_solve_compiler": chol_solve_compiler,
            "chol_solve_cold_s": chol_solve_cold_s,
            "chol_sol_logical_bytes": logical_array_bytes(chol_sol),
            "chol_factor_status": int(np.asarray(chol_factor.status)),
            "chol_solve_status": int(np.asarray(chol_sol.status)),
            "chol_rel_res": chol_rel_res,
            "chol_execution_path": (
                "cpu_xla_ffi"
                if uses_ffi
                else ("pure_callback_c_abi" if use_native else "pure_callback_python")
            ),
            "ilu_analyze_s": ilu_analyze_s,
            "ilu_analyze_host_peak": ilu_analyze_host_peak,
            "ilu_factor_nnz": ilu_plan.factor_nnz,
            "ilu_plan_logical_bytes": logical_array_bytes(ilu_plan),
            "ilu_factor_comp": ilu_factor_comp,
            "ilu_factor_compiler": ilu_factor_compiler,
            "ilu_factor_cold_s": ilu_factor_cold_s,
            "ilu_factor_logical_bytes": logical_array_bytes(ilu_factor),
            "ilu_status": int(np.asarray(ilu_factor.status)),
            "sptrsv_levels": lower_analysis.number_levels,
            "sptrsv_comp": sptrsv_comp,
            "sptrsv_compiler": sptrsv_compiler,
            "sptrsv_cold_s": sptrsv_cold_s,
            "sptrsv_sol_logical_bytes": logical_array_bytes(sptrsv_sol),
            "sptrsv_status": int(np.asarray(sptrsv_sol.status)),
            "ilu_sptrsv_execution_path": ("cpu_xla_ffi" if uses_ffi else "jax_fallback"),
            "pw_cold_s": pw_cold_s,
            "pw_levels": pw_levels,
            "pw_logical_bytes": logical_array_bytes(pw_pre),
            "pw_host_peak": pw_host_peak,
            "sa_cold_s": sa_cold_s,
            "sa_levels": sa_levels,
            "sa_logical_bytes": logical_array_bytes(sa_pre),
            "sa_host_peak": sa_host_peak,
        },
        "artifacts": {
            "amd_permutation": np.asarray(amd_cold.permutation, dtype=np.int32),
            "chol_solution": np.asarray(chol_sol.value, dtype=np.float64),
            "ilu0_values": np.asarray(ilu_factor.factor_values, dtype=np.float64),
            "sptrsv_solution": np.asarray(sptrsv_sol.value, dtype=np.float64),
        },
    }


def _build_mode_record(
    meta: Mapping[str, Any],
    warm: Mapping[str, DurationDistribution],
    /,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "amd_ordering": {
            "cold_ms": 1_000.0 * meta["amd_cold_s"],
            "warm": warm["amd_ordering"].to_milliseconds_dict(),
            "work": meta["amd_work"],
            "logical_output_bytes": meta["amd_logical_bytes"],
            "host_allocation_peak_bytes": meta["amd_host_peak"],
        },
        "supernodal_cholesky": {
            "execution_path": meta["chol_execution_path"],
            "analyze_ms": 1_000.0 * meta["chol_analyze_s"],
            "analyze_host_allocation_peak_bytes": meta["chol_analyze_host_peak"],
            "factor_nnz": meta["chol_factor_nnz"],
            "logical_plan_bytes": meta["chol_plan_logical_bytes"],
            "factor_lowering_ms": 1_000.0 * meta["chol_factor_comp"].lowering_seconds,
            "factor_compile_ms": 1_000.0 * meta["chol_factor_comp"].compilation_seconds,
            "factor_cold_ms": 1_000.0 * meta["chol_factor_cold_s"],
            "factor_warm": warm["chol_factor"].to_milliseconds_dict(),
            "factor_compiler": meta["chol_factor_compiler"],
            "logical_factor_bytes": meta["chol_factor_logical_bytes"],
            "solve_lowering_ms": 1_000.0 * meta["chol_solve_comp"].lowering_seconds,
            "solve_compile_ms": 1_000.0 * meta["chol_solve_comp"].compilation_seconds,
            "solve_cold_ms": 1_000.0 * meta["chol_solve_cold_s"],
            "solve_warm": warm["chol_solve"].to_milliseconds_dict(),
            "solve_compiler": meta["chol_solve_compiler"],
            "logical_solution_bytes": meta["chol_sol_logical_bytes"],
            "factor_status": meta["chol_factor_status"],
            "solve_status": meta["chol_solve_status"],
            "relative_residual": _finite(meta["chol_rel_res"]),
        },
        "ilu0_and_sptrsv": {
            "execution_path": meta["ilu_sptrsv_execution_path"],
            "ilu0_analyze_ms": 1_000.0 * meta["ilu_analyze_s"],
            "ilu0_analyze_host_allocation_peak_bytes": meta["ilu_analyze_host_peak"],
            "ilu0_factor_nnz": meta["ilu_factor_nnz"],
            "logical_plan_bytes": meta["ilu_plan_logical_bytes"],
            "ilu0_lowering_ms": 1_000.0 * meta["ilu_factor_comp"].lowering_seconds,
            "ilu0_compile_ms": 1_000.0 * meta["ilu_factor_comp"].compilation_seconds,
            "ilu0_cold_ms": 1_000.0 * meta["ilu_factor_cold_s"],
            "ilu0_warm": warm["ilu0_factor"].to_milliseconds_dict(),
            "ilu0_compiler": meta["ilu_factor_compiler"],
            "logical_factor_bytes": meta["ilu_factor_logical_bytes"],
            "ilu0_status": meta["ilu_status"],
            "sptrsv_levels": meta["sptrsv_levels"],
            "sptrsv_lowering_ms": 1_000.0 * meta["sptrsv_comp"].lowering_seconds,
            "sptrsv_compile_ms": 1_000.0 * meta["sptrsv_comp"].compilation_seconds,
            "sptrsv_cold_ms": 1_000.0 * meta["sptrsv_cold_s"],
            "sptrsv_warm": warm["sptrsv"].to_milliseconds_dict(),
            "sptrsv_compiler": meta["sptrsv_compiler"],
            "logical_solution_bytes": meta["sptrsv_sol_logical_bytes"],
            "sptrsv_status": meta["sptrsv_status"],
        },
        "amg_setup": {
            "pairwise": {
                "cold_ms": 1_000.0 * meta["pw_cold_s"],
                "warm": warm["amg_pairwise"].to_milliseconds_dict(),
                "levels": meta["pw_levels"],
                "logical_prepared_bytes": meta["pw_logical_bytes"],
                "host_allocation_peak_bytes": meta["pw_host_peak"],
            },
            "smoothed_aggregation": {
                "cold_ms": 1_000.0 * meta["sa_cold_s"],
                "warm": warm["amg_sa"].to_milliseconds_dict(),
                "levels": meta["sa_levels"],
                "logical_prepared_bytes": meta["sa_logical_bytes"],
                "host_allocation_peak_bytes": meta["sa_host_peak"],
            },
        },
    }


def _measure_size(
    target_vertices: int,
    *,
    dimension: int,
    warmup: int,
    repeats: int,
    seed: int,
    has_native: bool,
    has_ffi: bool,
) -> dict[str, Any]:
    spd_op, gen_op, grid_shape, n, nnz = _build_poisson_operators(
        target_vertices, dimension
    )
    rng = np.random.default_rng(seed + n)
    rhs = jnp.asarray(rng.standard_normal((n,), dtype=np.float64), dtype=jnp.float64)

    fallback_prep = _prepare_mode(
        spd_op,
        gen_op,
        rhs,
        use_native=False,
        has_ffi=False,
    )
    phase_names = (
        "amd_ordering",
        "chol_factor",
        "chol_solve",
        "ilu0_factor",
        "sptrsv",
        "amg_pairwise",
        "amg_sa",
    )

    if has_native:
        native_prep = _prepare_mode(
            spd_op,
            gen_op,
            rhs,
            use_native=True,
            has_ffi=has_ffi,
        )
        fallback_warm: dict[str, DurationDistribution] = {}
        native_warm: dict[str, DurationDistribution] = {}
        paired_schedules: dict[str, list[list[str]]] = {}
        for phase in phase_names:
            _, paired = measure_paired_alternating(
                [
                    ("fallback", fallback_prep["runners"][phase]),
                    ("native", native_prep["runners"][phase]),
                ],
                warmup=warmup,
                repeats=repeats,
            )
            fallback_warm[phase] = paired.distributions["fallback"]
            native_warm[phase] = paired.distributions["native"]
            paired_schedules[phase] = [list(order) for order in paired.order_schedule]

        fallback_rec = _build_mode_record(fallback_prep["meta"], fallback_warm)
        native_rec = _build_mode_record(native_prep["meta"], native_warm)
        fallback_art = fallback_prep["artifacts"]
        native_art = native_prep["artifacts"]

        comparison: dict[str, Any] = {
            "pairing": "alternating",
            "paired_order_schedules": paired_schedules,
            "ffi_speedups_status": (
                "available" if has_ffi else "N/A (sparse CPU XLA FFI unavailable)"
            ),
            "amd_permutation_exact_match": bool(
                np.array_equal(
                    native_art["amd_permutation"], fallback_art["amd_permutation"]
                )
            ),
            "chol_solution_max_abs_diff": _finite(
                float(
                    np.max(
                        np.abs(
                            native_art["chol_solution"] - fallback_art["chol_solution"]
                        )
                    )
                )
            ),
            "ilu0_values_max_abs_diff": _finite(
                float(
                    np.max(
                        np.abs(native_art["ilu0_values"] - fallback_art["ilu0_values"])
                    )
                )
            ),
            "sptrsv_solution_max_abs_diff": _finite(
                float(
                    np.max(
                        np.abs(
                            native_art["sptrsv_solution"]
                            - fallback_art["sptrsv_solution"]
                        )
                    )
                )
            ),
            "speedup": {
                "amd_ordering_warm": _speedup(
                    fallback_rec["amd_ordering"]["warm"]["median_ms"],
                    native_rec["amd_ordering"]["warm"]["median_ms"],
                ),
                "supernodal_analyze": _speedup(
                    fallback_rec["supernodal_cholesky"]["analyze_ms"],
                    native_rec["supernodal_cholesky"]["analyze_ms"],
                ),
                "supernodal_factor_warm": (
                    _speedup(
                        fallback_rec["supernodal_cholesky"]["factor_warm"]["median_ms"],
                        native_rec["supernodal_cholesky"]["factor_warm"]["median_ms"],
                    )
                    if has_ffi
                    else None
                ),
                "supernodal_solve_warm": (
                    _speedup(
                        fallback_rec["supernodal_cholesky"]["solve_warm"]["median_ms"],
                        native_rec["supernodal_cholesky"]["solve_warm"]["median_ms"],
                    )
                    if has_ffi
                    else None
                ),
                "ilu0_analyze": _speedup(
                    fallback_rec["ilu0_and_sptrsv"]["ilu0_analyze_ms"],
                    native_rec["ilu0_and_sptrsv"]["ilu0_analyze_ms"],
                ),
                "ilu0_warm": (
                    _speedup(
                        fallback_rec["ilu0_and_sptrsv"]["ilu0_warm"]["median_ms"],
                        native_rec["ilu0_and_sptrsv"]["ilu0_warm"]["median_ms"],
                    )
                    if has_ffi
                    else None
                ),
                "sptrsv_warm": (
                    _speedup(
                        fallback_rec["ilu0_and_sptrsv"]["sptrsv_warm"]["median_ms"],
                        native_rec["ilu0_and_sptrsv"]["sptrsv_warm"]["median_ms"],
                    )
                    if has_ffi
                    else None
                ),
                "amg_pairwise_warm": _speedup(
                    fallback_rec["amg_setup"]["pairwise"]["warm"]["median_ms"],
                    native_rec["amg_setup"]["pairwise"]["warm"]["median_ms"],
                ),
                "amg_sa_warm": _speedup(
                    fallback_rec["amg_setup"]["smoothed_aggregation"]["warm"][
                        "median_ms"
                    ],
                    native_rec["amg_setup"]["smoothed_aggregation"]["warm"]["median_ms"],
                ),
            },
        }
    else:
        fallback_warm = {}
        for phase in phase_names:
            _, dist = measure_repeated(
                fallback_prep["runners"][phase],
                warmup=warmup,
                repeats=repeats,
            )
            fallback_warm[phase] = dist
        fallback_rec = _build_mode_record(fallback_prep["meta"], fallback_warm)
        native_rec = {
            "status": "unavailable",
            "reason": "Install phydrax[compute] or set PHYDRAX_COMPUTE_LIBRARY.",
        }
        comparison = {"status": "native-unavailable"}

    return {
        "requested_size": target_vertices,
        "dimension": dimension,
        "grid_shape": list(grid_shape),
        "vertices": n,
        "nnz": nnz,
        "logical_input_bytes": {
            "spd_operator": logical_array_bytes(spd_op),
            "nonsymmetric_operator": logical_array_bytes(gen_op),
            "rhs": logical_array_bytes(rhs),
        },
        "native": native_rec,
        "fallback": fallback_rec,
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[400, 1600, 4900, 10000],
        help="Target vertex counts N (mapped to nearest side^d Poisson grid).",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        choices=(2, 3),
        default=2,
        help="Poisson grid spatial dimension (2 or 3).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.warmup < 0 or args.repeats < 1 or any(size < 16 for size in args.sizes):
        raise ValueError("Require sizes >= 16, warmup >= 0, and repeats >= 1.")

    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    driver = Path(__file__).resolve()
    identity = capture_benchmark_identity(driver.parents[1], driver, EVIDENCE_FIELDS)
    has_native = sparse_cpu_available()
    has_ffi = sparse_cpu_ffi_available()
    compute_lib = load_compute() if has_native else None

    sizes = sorted(set(args.sizes))
    records = [
        _measure_size(
            size,
            dimension=args.dimension,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            has_native=has_native,
            has_ffi=has_ffi,
        )
        for size in sizes
    ]

    payload: dict[str, Any] = {
        "identity": identity.to_dict(),
        "backend": jax.default_backend(),
        "environment": capture_environment().to_dict(),
        "command": [sys.executable, *sys.argv],
        "configuration": {
            "sizes": sizes,
            "dimension": args.dimension,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "dtype": "float64",
        },
        "native_compute": {
            "sparse_cpu_available": has_native,
            "sparse_cpu_ffi_available": has_ffi,
            "identity": compute_identity() if has_native else None,
            "version": None if compute_lib is None else compute_lib.version,
            "build_hash": None if compute_lib is None else compute_lib.build_hash,
            "blas_registered": (
                None if compute_lib is None else compute_lib.blas_registered
            ),
            "has_xla_ffi": None if compute_lib is None else compute_lib.has_xla_ffi,
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
