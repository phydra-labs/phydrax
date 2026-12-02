#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated scaling benchmark for pairwise vs smoothed aggregation multigrid.

Varies the 3D anisotropic elliptic grid capacity `N = n^3` and measures
host/prepared setup, lowering, compilation, warmed solve execution, operator
complexity, logical retained/output bytes, and compiler temporary/code bytes
separately across:

- `SmoothedAggregationHierarchyBuilder` with `PCG`
- `PairwiseAggregationHierarchyBuilder(merge_levels=2)` with `PCG`
- `PairwiseAggregationHierarchyBuilder(merge_levels=2)` with Rayleigh-Jacobi
  coarse-correction scaling under `FGMRES`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
)


la = phx.linalg
sp = phx.sparse


def _anisotropic_3d_poisson(
    side: int,
    *,
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 100.0),
) -> tuple[sp.SparseCoordinateOperator, jax.Array]:
    n = side**3
    idx = np.arange(n, dtype=np.int32).reshape(side, side, side)
    kx, ky, kz = anisotropy
    diag = np.full(n, 2.0 * (kx + ky + kz), dtype=np.float64)
    src_parts: list[np.ndarray] = [np.arange(n, dtype=np.int32)]
    dst_parts: list[np.ndarray] = [np.arange(n, dtype=np.int32)]
    val_parts: list[np.ndarray] = [diag]

    for axis, coeff in ((0, kx), (1, ky), (2, kz)):
        if side <= 1:
            continue
        if axis == 0:
            left = idx[:-1, :, :].ravel()
            right = idx[1:, :, :].ravel()
        elif axis == 1:
            left = idx[:, :-1, :].ravel()
            right = idx[:, 1:, :].ravel()
        else:
            left = idx[:, :, :-1].ravel()
            right = idx[:, :, 1:].ravel()
        neg = np.full(left.shape, -coeff, dtype=np.float64)
        src_parts.extend((left, right))
        dst_parts.extend((right, left))
        val_parts.extend((neg, neg))

    rows = np.concatenate(src_parts)
    cols = np.concatenate(dst_parts)
    vals = np.concatenate(val_parts)
    order = np.lexsort((cols, rows))
    relation = sp.EdgeRelation(
        jnp.asarray(cols[order], dtype=jnp.int32),
        jnp.asarray(rows[order], dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space = la.ArraySpace((n,), dtype=jnp.float64)
    operator = sp.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals[order], dtype=jnp.float64),
        source=space,
        target=space,
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )
    coords = np.linspace(0.0, 1.0, side, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    rhs = jnp.asarray(
        (np.sin(np.pi * gx) * np.sin(np.pi * gy) * np.sin(np.pi * gz) + 0.1).ravel(),
        dtype=jnp.float64,
    )
    return operator, rhs


def _benchmark_route(
    name: str,
    operator: sp.SparseCoordinateOperator,
    rhs: jax.Array,
    policy: la.LinearSolvePolicy,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    problem = la.LinearSystem(operator)
    setup_start = time.perf_counter()
    prepared = la.prepare(problem, policy)
    jax.block_until_ready(prepared)
    setup_seconds = time.perf_counter() - setup_start

    solve_fn = jax.jit(lambda b: la.solve(prepared, b))

    compiled, compilation = measure_lower_and_compile(
        lambda: solve_fn.lower(rhs),
        lambda lowered: lowered.compile(),
    )
    result, execution = measure_repeated(
        lambda: compiled(rhs),
        warmup=warmup,
        repeats=repeats,
    )
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    precond = prepared.preconditioning_state
    op_complexity = None
    grid_complexity = None
    num_levels = None
    if precond is not None and isinstance(precond.action, la.MultigridPreconditioner):
        diag = precond.action.hierarchy.diagnostics
        op_complexity = (
            None if diag.operator_complexity is None else float(diag.operator_complexity)
        )
        grid_complexity = float(diag.grid_complexity)
        num_levels = len(diag.level_dimensions)

    return {
        "route": name,
        "setup_seconds": setup_seconds,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "status": int(result.status),
        "steps": int(result.diagnostics.iterations),
        "relative_residual": float(result.diagnostics.relative_residual),
        "operator_complexity": op_complexity,
        "grid_complexity": grid_complexity,
        "num_levels": num_levels,
        "retained_prepared_bytes": logical_array_bytes(prepared),
        "logical_output_bytes": logical_array_bytes(result.value),
        "compiler": {
            "flops": evidence.flops,
            "temporary_bytes": evidence.temporary_bytes,
            "generated_code_bytes": evidence.generated_code_bytes,
            "argument_bytes": evidence.argument_bytes,
            "output_bytes": evidence.output_bytes,
            "unavailable_reason": evidence.unavailable_reason,
        },
    }


def _cases(
    sides: tuple[int, ...],
    *,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    tol = la.TolerancePolicy(relative=1e-8, absolute=1e-10, max_steps=120)
    resources = la.SolveResourcePolicy(
        workspace_bytes=2 * 1024**3,
        preconditioner_bytes=1024**3,
    )
    for side in sides:
        operator, rhs = _anisotropic_3d_poisson(side)
        spd_precond = la.PreconditionerProperties(
            linear=True,
            stationary=True,
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "linear": "construction",
                "stationary": "construction",
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        )
        sa_builder = la.SmoothedAggregationHierarchyBuilder(
            la.SmoothedAggregationPolicy(
                max_levels=8,
                minimum_coarse_size=16,
                pre_smoothing=1,
                post_smoothing=1,
            ),
            la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
            la.DenseInversePreconditionerBuilder(),
            properties=spd_precond,
            refresh_mode="reuse-symbolic-sparse-products",
        )
        pw_builder = la.PairwiseAggregationHierarchyBuilder(
            la.PairwiseAggregationPolicy(
                merge_levels=2,
                max_levels=8,
                minimum_coarse_size=16,
                pre_smoothing=1,
                post_smoothing=1,
            ),
            la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
            la.DenseInversePreconditionerBuilder(),
            properties=spd_precond,
            refresh_mode="reuse-symbolic-sparse-products",
        )
        pw_rj_builder = la.PairwiseAggregationHierarchyBuilder(
            la.PairwiseAggregationPolicy(
                merge_levels=2,
                max_levels=8,
                minimum_coarse_size=16,
                pre_smoothing=1,
                post_smoothing=1,
            ),
            la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
            la.DenseInversePreconditionerBuilder(),
            cycle_policy=la.MultigridCyclePolicy(
                "v", coarse_correction_scaling="rayleigh-jacobi"
            ),
            refresh_mode="reuse-symbolic-sparse-products",
        )
        routes = [
            (
                "smoothed-aggregation-pcg",
                la.LinearSolvePolicy(
                    la.PCG(),
                    tolerance=tol,
                    preconditioning=la.PreconditioningPolicy(sa_builder, side="left"),
                    resources=resources,
                    failure=la.FailurePolicy("status"),
                ),
            ),
            (
                "pairwise-m2-pcg",
                la.LinearSolvePolicy(
                    la.PCG(),
                    tolerance=tol,
                    preconditioning=la.PreconditioningPolicy(pw_builder, side="left"),
                    resources=resources,
                    failure=la.FailurePolicy("status"),
                ),
            ),
            (
                "pairwise-m2-rayleigh-jacobi-fgmres",
                la.LinearSolvePolicy(
                    la.FGMRES(restart=30),
                    tolerance=tol,
                    preconditioning=la.PreconditioningPolicy(pw_rj_builder, side="right"),
                    resources=resources,
                    failure=la.FailurePolicy("status"),
                ),
            ),
        ]
        records = [
            _benchmark_route(name, operator, rhs, policy, warmup=warmup, repeats=repeats)
            for name, policy in routes
        ]
        cases.append(
            {
                "side": side,
                "num_dofs": side**3,
                "routes": records,
            }
        )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sides", nargs="+", type=int, default=[8, 12, 16, 20])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if any(side < 4 for side in arguments.sides):
        raise ValueError("Grid sides must be at least 4.")
    cases = _cases(
        tuple(arguments.sides),
        warmup=arguments.warmup,
        repeats=arguments.repeats,
    )
    passed = all(
        route["status"] == int(la.LinearSolveStatus.SUCCESS)
        for case in cases
        for route in case["routes"]
    )
    payload = {
        "environment": capture_environment().to_dict(),
        "cases": cases,
        "passed": passed,
    }
    encoded = json.dumps(payload, allow_nan=False, indent=2)
    if arguments.output is not None:
        arguments.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
