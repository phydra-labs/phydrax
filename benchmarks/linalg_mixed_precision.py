#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated scaling benchmarks for mixed-precision linear solvers and refinement."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import phydrax.linalg as la
from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator


@jax.jit
def _solve_value(
    state_rhs: tuple[la.PreparedLinearSolve, jax.Array],
) -> jax.Array:
    prepared, rhs = state_rhs
    return la.solve(prepared, rhs).value


def _json_float(value: float, /) -> float | None:
    return value if math.isfinite(value) else None


def _normalize_cost_analysis(raw: object, /) -> Mapping[str, float] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, list) and raw and isinstance(raw[0], Mapping):
        return raw[0]
    return None


def _make_dense_system(
    size: int,
    condition: float,
    seed: int,
    /,
) -> tuple[
    la.LinearSystem,
    jax.Array,
    Callable[[np.ndarray], np.ndarray],
    np.ndarray,
    float,
]:
    rng = np.random.default_rng(seed)
    q1, _ = np.linalg.qr(rng.standard_normal((size, size)))
    q2, _ = np.linalg.qr(rng.standard_normal((size, size)))
    singular_values = np.geomspace(1.0, condition, size)
    matrix_np = (q1 * singular_values[None, :]) @ q2.T
    cond_1 = float(np.linalg.cond(matrix_np, p=1))
    x_exact = rng.standard_normal(size)
    rhs_np = matrix_np @ x_exact
    operator = la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))

    def matvec(vector: np.ndarray) -> np.ndarray:
        return np.asarray(matrix_np @ vector, dtype=np.float64)

    return (
        la.LinearSystem(operator),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        matvec,
        x_exact,
        cond_1,
    )


def _make_poisson_2d_csr(
    grid_n: int,
    /,
    *,
    anisotropic_scale: bool = False,
) -> tuple[
    la.LinearSystem,
    jax.Array,
    Callable[[np.ndarray], np.ndarray],
    np.ndarray,
]:
    n = grid_n * grid_n
    index = np.arange(n, dtype=np.int32).reshape((grid_n, grid_n))
    row_parts = [index.ravel()]
    col_parts = [index.ravel()]
    val_parts = [np.full(n, 4.0, dtype=np.float64)]
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        src = index[
            max(dr, 0) : grid_n + min(dr, 0),
            max(dc, 0) : grid_n + min(dc, 0),
        ].ravel()
        dst = index[
            max(-dr, 0) : grid_n + min(-dr, 0),
            max(-dc, 0) : grid_n + min(-dc, 0),
        ].ravel()
        row_parts.append(dst)
        col_parts.append(src)
        val_parts.append(np.full(src.size, -1.0, dtype=np.float64))
    row_arr = np.concatenate(row_parts)
    col_arr = np.concatenate(col_parts)
    val_arr = np.concatenate(val_parts)
    if anisotropic_scale:
        row_scale = np.geomspace(1e-4, 1e4, n, dtype=np.float64)
        col_scale = np.geomspace(1e3, 1e-3, n, dtype=np.float64)
        val_arr = val_arr * row_scale[row_arr] * col_scale[col_arr]
    sparse_csr = sp.csr_matrix((val_arr, (row_arr, col_arr)), shape=(n, n))
    rng = np.random.default_rng(7)
    x_exact = rng.standard_normal(n)
    rhs_np = np.asarray(sparse_csr @ x_exact, dtype=np.float64)
    space = la.ArraySpace((n,), dtype=jnp.float64)
    relation = EdgeRelation(
        jnp.asarray(col_arr, dtype=jnp.int32),
        jnp.asarray(row_arr, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    properties = (
        la.OperatorProperties()
        if anisotropic_scale
        else la.OperatorProperties(self_adjoint=True, positive_definite=True)
    )
    operator = SparseCoordinateOperator(
        relation,
        jnp.asarray(val_arr, dtype=jnp.float64),
        source=space,
        target=space,
        properties=properties,
    )

    def matvec(vector: np.ndarray) -> np.ndarray:
        return np.asarray(sparse_csr @ vector, dtype=np.float64)

    return (
        la.LinearSystem(operator),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        matvec,
        x_exact,
    )


def _measure_policy(
    problem: la.LinearSystem,
    rhs: jax.Array,
    policy: la.LinearSolvePolicy,
    matvec: Callable[[np.ndarray], np.ndarray],
    x_exact: np.ndarray,
    repeats: int,
    /,
    *,
    source: str,
) -> dict[str, Any]:
    planned, plan_seconds = measure_host(lambda: la.plan(problem, policy))
    prepared, prepare_seconds = measure_synchronized(lambda: la.prepare(problem, planned))
    prepared_bytes = logical_array_bytes(prepared)
    compiled, compile_timing = measure_lower_and_compile(
        lambda: _solve_value.lower((prepared, rhs)),
        lambda lowered: lowered.compile(),
    )
    evidence = compiler_evidence(
        _normalize_cost_analysis(compiled.cost_analysis()),
        compiled.memory_analysis(),
        source=source,
    )
    value, solve_dist = measure_repeated(
        lambda: compiled((prepared, rhs)),
        warmup=1,
        repeats=repeats,
    )
    full_result = la.solve(prepared, rhs)
    val_np = np.asarray(jax.device_get(value), dtype=np.float64)
    rhs_np = np.asarray(jax.device_get(rhs), dtype=np.float64)
    rel_res = float(
        np.linalg.norm(matvec(val_np) - rhs_np)
        / max(float(np.linalg.norm(rhs_np)), 1e-300)
    )
    rel_err = float(
        np.linalg.norm(val_np - x_exact) / max(float(np.linalg.norm(x_exact)), 1e-300)
    )
    estimate = planned.candidates[-1]
    return {
        "admissible": True,
        "status": int(jax.device_get(full_result.status)),
        "successful": bool(jax.device_get(full_result.successful)),
        "iterations": int(jax.device_get(full_result.diagnostics.iterations)),
        "refinement_steps": int(jax.device_get(full_result.diagnostics.refinement_steps)),
        "active_tier": (
            None
            if full_result.refinement is None
            else int(jax.device_get(full_result.refinement.active_tier))
        ),
        "plan_seconds": plan_seconds,
        "prepare_seconds": prepare_seconds,
        "lowering_seconds": compile_timing.lowering_seconds,
        "compile_seconds": compile_timing.compilation_seconds,
        "warmed_solve": solve_dist.to_seconds_dict(),
        "compiler": asdict(evidence),
        "prepared_logical_bytes": prepared_bytes,
        "planned_factorization_bytes": estimate.factorization_bytes,
        "planned_preconditioner_bytes": estimate.preconditioner_storage_bytes,
        "relative_residual_f64": _json_float(rel_res),
        "residual_finite": math.isfinite(rel_res),
        "relative_error_f64": _json_float(rel_err),
        "error_finite": math.isfinite(rel_err),
    }


def _dense_suite(size: int, repeats: int, /) -> dict[str, Any]:
    out: dict[str, Any] = {}
    automatic_f32_limit = 0.1 / float(np.finfo(np.float32).eps)
    for label, cond in (("kappa_1e4", 1e4), ("kappa_1e10", 1e10)):
        problem, rhs, matvec, x_exact, cond_1 = _make_dense_system(size, cond, 11)
        configs = {
            "dense_lu_f64": la.LinearSolvePolicy(
                la.DenseLU(),
                tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14),
                differentiation=la.DifferentiationPolicy("none"),
            ),
            "mixed_precision_lu_f32": la.LinearSolvePolicy(
                la.DenseLU(),
                precision=la.MixedPrecisionPolicy(
                    factorization_dtype="float32",
                    maximum_refinement_steps=8,
                ),
                tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14),
                differentiation=la.DifferentiationPolicy("none"),
                failure=la.FailurePolicy("status"),
            ),
            "ir_f32_lu_factor_only": la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    child_dtype="float32",
                    reuse_direct_factors_only=True,
                ),
                tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14, max_steps=8),
                differentiation=la.DifferentiationPolicy("none"),
                failure=la.FailurePolicy("status"),
            ),
            "ir_f32_gmres_ir": la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    child_dtype="float32",
                    gmres_fallback=la.GMRES(restart=min(size, 24)),
                    reuse_direct_factors_only=True,
                ),
                tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14, max_steps=4),
                differentiation=la.DifferentiationPolicy("none"),
                failure=la.FailurePolicy("status"),
            ),
            "lsp_builder_f32_gmres": la.LinearSolvePolicy(
                la.GMRES(restart=min(size, 24)),
                preconditioning=la.PreconditioningPolicy(
                    la.LinearSolvePreconditionerBuilder(
                        la.LinearSolvePolicy(la.DenseLU())
                    ),
                    side="right",
                ),
                precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
                tolerance=la.TolerancePolicy(
                    relative=1e-12, absolute=1e-14, max_steps=32
                ),
                differentiation=la.DifferentiationPolicy("none"),
                failure=la.FailurePolicy("status"),
            ),
        }
        records: dict[str, Any] = {}
        for name, pol in configs.items():
            if name == "mixed_precision_lu_f32" and cond_1 > automatic_f32_limit:
                records[name] = {
                    "admissible": False,
                    "status": None,
                    "successful": False,
                    "reason": (
                        f"1-norm condition {cond_1:.6g} exceeds float32 mixed-precision "
                        f"LU automatic limit {automatic_f32_limit:.6g}"
                    ),
                }
                continue
            records[name] = _measure_policy(
                problem,
                rhs,
                pol,
                matvec,
                x_exact,
                repeats,
                source=f"dense-{size}-{label}-{name}",
            )
        out[label] = records
    return out


def _sparse_lowered_preconditioner_suite(grid_n: int, repeats: int, /) -> dict[str, Any]:
    problem, rhs, matvec, x_exact = _make_poisson_2d_csr(grid_n)
    configs = {
        "gmres_ilu_f64": la.LinearSolvePolicy(
            la.GMRES(restart=24),
            preconditioning=la.PreconditioningPolicy(
                la.ILUPreconditionerBuilder(), side="right"
            ),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-13, max_steps=120),
            differentiation=la.DifferentiationPolicy("none"),
        ),
        "gmres_ilu_f32": la.LinearSolvePolicy(
            la.GMRES(restart=24),
            preconditioning=la.PreconditioningPolicy(
                la.ILUPreconditionerBuilder(), side="right"
            ),
            precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-13, max_steps=120),
            differentiation=la.DifferentiationPolicy("none"),
        ),
        "gmres_ilu_f16": la.LinearSolvePolicy(
            la.GMRES(restart=24),
            preconditioning=la.PreconditioningPolicy(
                la.ILUPreconditionerBuilder(), side="right"
            ),
            precision=la.MixedPrecisionPolicy(preconditioner_dtype="float16"),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-13, max_steps=120),
            differentiation=la.DifferentiationPolicy("none"),
        ),
        "ir_bounded_gmres_f32": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(
                    la.GMRES(restart=12),
                    preconditioning=la.PreconditioningPolicy(
                        la.ILUPreconditionerBuilder(), side="right"
                    ),
                    tolerance=la.TolerancePolicy(
                        relative=1e-3, absolute=1e-4, max_steps=12
                    ),
                ),
                child_dtype="float32",
            ),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-13, max_steps=10),
            differentiation=la.DifferentiationPolicy("none"),
        ),
    }
    return {
        name: _measure_policy(
            problem,
            rhs,
            pol,
            matvec,
            x_exact,
            repeats,
            source=f"sparse-{grid_n}-{name}",
        )
        for name, pol in configs.items()
    }


def _sparse_equilibration_suite(grid_n: int, repeats: int, /) -> dict[str, Any]:
    problem, rhs, matvec, x_exact = _make_poisson_2d_csr(grid_n, anisotropic_scale=True)
    no_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.GMRES(restart=24),
                preconditioning=la.PreconditioningPolicy(
                    la.ILUPreconditionerBuilder(), side="right"
                ),
                tolerance=la.TolerancePolicy(relative=1e-4, absolute=1e-5, max_steps=40),
            ),
            child_dtype="float32",
            equilibration=la.EquilibrationPolicy(
                "ruiz",
                max_steps=8,
                diagnose_condition=False,
                materialization=no_mat,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=10),
        materialization=no_mat,
        differentiation=la.DifferentiationPolicy("none"),
    )
    return {
        "sparse_ruiz_o_nnz_ir_f32": _measure_policy(
            problem,
            rhs,
            policy,
            matvec,
            x_exact,
            repeats,
            source=f"sparse-eq-{grid_n}-ruiz-ir-f32",
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dense-sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[8, 16, 24])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    repeats = 2 if args.smoke else args.repeats
    dense_sizes = [16, 32] if args.smoke else list(args.dense_sizes)
    grid_sizes = [6, 8] if args.smoke else list(args.grid_sizes)
    dense_records: list[dict[str, Any]] = []
    for size in dense_sizes:
        dense_records.append({"size": size, "cases": _dense_suite(size, repeats)})
        jax.clear_caches()
    sparse_prec_records: list[dict[str, Any]] = []
    sparse_eq_records: list[dict[str, Any]] = []
    for grid_n in grid_sizes:
        sparse_prec_records.append(
            {
                "grid_n": grid_n,
                "dimension": grid_n * grid_n,
                "cases": _sparse_lowered_preconditioner_suite(grid_n, repeats),
            }
        )
        sparse_eq_records.append(
            {
                "grid_n": grid_n,
                "dimension": grid_n * grid_n,
                "cases": _sparse_equilibration_suite(grid_n, repeats),
            }
        )
        jax.clear_caches()
    evidence_fields = (
        "environment",
        "identity",
        "configuration",
        "dense_mixed_precision",
        "sparse_lowered_preconditioners",
        "sparse_equilibration_ir",
    )
    project_root = Path(__file__).resolve().parents[1]
    payload = {
        "environment": capture_environment().to_dict(),
        "identity": capture_benchmark_identity(
            project_root,
            Path(__file__),
            evidence_fields,
        ).to_dict(),
        "configuration": {
            "dense_sizes": dense_sizes,
            "grid_sizes": grid_sizes,
            "repeats": repeats,
            "smoke": bool(args.smoke),
        },
        "dense_mixed_precision": dense_records,
        "sparse_lowered_preconditioners": sparse_prec_records,
        "sparse_equilibration_ir": sparse_eq_records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
