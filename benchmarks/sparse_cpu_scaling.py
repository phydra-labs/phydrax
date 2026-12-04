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
import time
from collections.abc import Generator
from contextlib import contextmanager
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
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax import config as pxconfig
from phydrax._compute import _runtime as compute_runtime
from phydrax._compute._sparse import sparse_cpu_available, sparse_cpu_ffi_available


EVIDENCE_FIELDS: tuple[str, ...] = (
    "backend",
    "environment",
    "command",
    "configuration",
    "native_compute",
    "records",
)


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


def _no_sync(_value: object, /) -> None:
    return None


@contextmanager
def _compute_execution_mode(use_native: bool, /) -> Generator[None, None, None]:
    """Run inside either the active native compute library or forced fallback."""
    if use_native:
        yield
        return
    previous = os.environ.get("PHYDRAX_COMPUTE_LIBRARY")
    os.environ["PHYDRAX_COMPUTE_LIBRARY"] = (
        "/__phydrax_benchmark_disabled__/libphydrax_compute.so"
    )
    compute_runtime._resolve.cache_clear()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PHYDRAX_COMPUTE_LIBRARY", None)
        else:
            os.environ["PHYDRAX_COMPUTE_LIBRARY"] = previous
        compute_runtime._resolve.cache_clear()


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


def _benchmark_mode(
    spd_op: spx.SparseCoordinateOperator,
    gen_op: spx.SparseCoordinateOperator,
    rhs: jax.Array,
    *,
    use_native: bool,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Measure all sparse CPU phases under either native or fallback execution."""
    with _compute_execution_mode(use_native):
        # 1. AMD ordering
        amd_policy = la.SparseOrderingPolicy("approximate-minimum-degree")
        t0 = time.perf_counter()
        amd_cold = la.prepare_sparse_ordering(spd_op, amd_policy)
        amd_cold_s = time.perf_counter() - t0
        _, amd_warm = measure_repeated(
            lambda: la.prepare_sparse_ordering(spd_op, amd_policy),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

        # 2. Supernodal Cholesky analyze + warm factor/solve
        chol_policy = la.SparseFactorizationPolicy(
            "cholesky",
            ordering="approximate-minimum-degree",
            fill_level=None,
        )
        t0 = time.perf_counter()
        chol_plan = la.prepare_sparse_factorization(spd_op, chol_policy)
        chol_analyze_s = time.perf_counter() - t0

        def _chol_factor(
            operator: spx.SparseCoordinateOperator,
        ) -> la.PreparedSparseFactorization:
            return la.refresh_sparse_factorization(chol_plan, operator)

        chol_factor_jit = jax.jit(_chol_factor)
        chol_factor_compiled, chol_factor_comp = measure_lower_and_compile(
            lambda: chol_factor_jit.lower(spd_op),
            lambda lowered: lowered.compile(),
        )
        chol_factor, chol_factor_warm = measure_repeated(
            lambda: chol_factor_compiled(spd_op),
            warmup=warmup,
            repeats=repeats,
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
        chol_sol, chol_solve_warm = measure_repeated(
            lambda: chol_solve_compiled(chol_factor, rhs),
            warmup=warmup,
            repeats=repeats,
        )
        rhs_norm = float(jnp.linalg.norm(rhs))
        chol_rel_res = float(jnp.linalg.norm(spd_op.mv(chol_sol.value) - rhs)) / max(
            rhs_norm, 1.0e-30
        )

        # 3. ILU(0) analyze + warm factor + level-scheduled SpTRSV
        ilu_policy = la.SparseFactorizationPolicy(
            "lu",
            ordering="natural",
            fill_level=0,
        )
        t0 = time.perf_counter()
        ilu_plan = la.prepare_sparse_factorization(gen_op, ilu_policy)
        ilu_analyze_s = time.perf_counter() - t0

        def _ilu_factor(
            operator: spx.SparseCoordinateOperator,
        ) -> la.PreparedSparseFactorization:
            return la.refresh_sparse_factorization(ilu_plan, operator)

        ilu_factor_jit = jax.jit(_ilu_factor)
        ilu_factor_compiled, ilu_factor_comp = measure_lower_and_compile(
            lambda: ilu_factor_jit.lower(gen_op),
            lambda lowered: lowered.compile(),
        )
        ilu_factor, ilu_factor_warm = measure_repeated(
            lambda: ilu_factor_compiled(gen_op),
            warmup=warmup,
            repeats=repeats,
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
        sptrsv_sol, sptrsv_warm = measure_repeated(
            lambda: sptrsv_compiled(lower_values, rhs),
            warmup=warmup,
            repeats=repeats,
        )

        # 4. Pairwise AMG and Smoothed Aggregation AMG setup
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
        t0 = time.perf_counter()
        pw_pre = pw_builder.prepare(spd_op, materialization=materialization)
        pw_cold_s = time.perf_counter() - t0
        _, pw_warm = measure_repeated(
            lambda: pw_builder.prepare(spd_op, materialization=materialization),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

        sa_builder = la.SmoothedAggregationHierarchyBuilder(
            la.SmoothedAggregationPolicy(minimum_coarse_size=16),
            smoother,
            coarse_solver,
        )
        t0 = time.perf_counter()
        sa_pre = sa_builder.prepare(spd_op, materialization=materialization)
        sa_cold_s = time.perf_counter() - t0
        _, sa_warm = measure_repeated(
            lambda: sa_builder.prepare(spd_op, materialization=materialization),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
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

    record: dict[str, Any] = {
        "status": "ok",
        "amd_ordering": {
            "cold_ms": 1_000.0 * amd_cold_s,
            "warm": amd_warm.to_milliseconds_dict(),
            "work": amd_cold.work,
        },
        "supernodal_cholesky": {
            "analyze_ms": 1_000.0 * chol_analyze_s,
            "factor_nnz": chol_plan.factor_nnz,
            "factor_lowering_ms": 1_000.0 * chol_factor_comp.lowering_seconds,
            "factor_compile_ms": 1_000.0 * chol_factor_comp.compilation_seconds,
            "factor_warm": chol_factor_warm.to_milliseconds_dict(),
            "solve_lowering_ms": 1_000.0 * chol_solve_comp.lowering_seconds,
            "solve_compile_ms": 1_000.0 * chol_solve_comp.compilation_seconds,
            "solve_warm": chol_solve_warm.to_milliseconds_dict(),
            "factor_status": int(np.asarray(chol_factor.status)),
            "solve_status": int(np.asarray(chol_sol.status)),
            "relative_residual": _finite(chol_rel_res),
        },
        "ilu0_and_sptrsv": {
            "ilu0_analyze_ms": 1_000.0 * ilu_analyze_s,
            "ilu0_factor_nnz": ilu_plan.factor_nnz,
            "ilu0_lowering_ms": 1_000.0 * ilu_factor_comp.lowering_seconds,
            "ilu0_compile_ms": 1_000.0 * ilu_factor_comp.compilation_seconds,
            "ilu0_warm": ilu_factor_warm.to_milliseconds_dict(),
            "ilu0_status": int(np.asarray(ilu_factor.status)),
            "sptrsv_levels": lower_analysis.number_levels,
            "sptrsv_lowering_ms": 1_000.0 * sptrsv_comp.lowering_seconds,
            "sptrsv_compile_ms": 1_000.0 * sptrsv_comp.compilation_seconds,
            "sptrsv_warm": sptrsv_warm.to_milliseconds_dict(),
            "sptrsv_status": int(np.asarray(sptrsv_sol.status)),
        },
        "amg_setup": {
            "pairwise": {
                "cold_ms": 1_000.0 * pw_cold_s,
                "warm": pw_warm.to_milliseconds_dict(),
                "levels": pw_levels,
            },
            "smoothed_aggregation": {
                "cold_ms": 1_000.0 * sa_cold_s,
                "warm": sa_warm.to_milliseconds_dict(),
                "levels": sa_levels,
            },
        },
    }
    artifacts: dict[str, Any] = {
        "amd_permutation": np.asarray(amd_cold.permutation, dtype=np.int32),
        "chol_solution": np.asarray(chol_sol.value, dtype=np.float64),
        "ilu0_values": np.asarray(ilu_factor.factor_values, dtype=np.float64),
        "sptrsv_solution": np.asarray(sptrsv_sol.value, dtype=np.float64),
    }
    return record, artifacts


def _measure_size(
    target_vertices: int,
    *,
    dimension: int,
    warmup: int,
    repeats: int,
    seed: int,
    has_native: bool,
) -> dict[str, Any]:
    spd_op, gen_op, grid_shape, n, nnz = _build_poisson_operators(
        target_vertices, dimension
    )
    rng = np.random.default_rng(seed + n)
    rhs = jnp.asarray(rng.standard_normal((n,), dtype=np.float64), dtype=jnp.float64)

    fallback_rec, fallback_art = _benchmark_mode(
        spd_op,
        gen_op,
        rhs,
        use_native=False,
        warmup=warmup,
        repeats=repeats,
    )
    if has_native:
        native_rec, native_art = _benchmark_mode(
            spd_op,
            gen_op,
            rhs,
            use_native=True,
            warmup=warmup,
            repeats=repeats,
        )
        comparison: dict[str, Any] = {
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
                "supernodal_factor_warm": _speedup(
                    fallback_rec["supernodal_cholesky"]["factor_warm"]["median_ms"],
                    native_rec["supernodal_cholesky"]["factor_warm"]["median_ms"],
                ),
                "supernodal_solve_warm": _speedup(
                    fallback_rec["supernodal_cholesky"]["solve_warm"]["median_ms"],
                    native_rec["supernodal_cholesky"]["solve_warm"]["median_ms"],
                ),
                "ilu0_analyze": _speedup(
                    fallback_rec["ilu0_and_sptrsv"]["ilu0_analyze_ms"],
                    native_rec["ilu0_and_sptrsv"]["ilu0_analyze_ms"],
                ),
                "ilu0_warm": _speedup(
                    fallback_rec["ilu0_and_sptrsv"]["ilu0_warm"]["median_ms"],
                    native_rec["ilu0_and_sptrsv"]["ilu0_warm"]["median_ms"],
                ),
                "sptrsv_warm": _speedup(
                    fallback_rec["ilu0_and_sptrsv"]["sptrsv_warm"]["median_ms"],
                    native_rec["ilu0_and_sptrsv"]["sptrsv_warm"]["median_ms"],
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

    sizes = sorted(set(args.sizes))
    records = [
        _measure_size(
            size,
            dimension=args.dimension,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            has_native=has_native,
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
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
