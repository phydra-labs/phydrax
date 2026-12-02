#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated benchmark for factored block-tridiagonal line solves.

Compares LDU block cyclic reduction (`method="cyclic-reduction"`) against
sequential block Thomas (`method="thomas"`) across line lengths and block
sizes typical of 2D/3D compressible Euler, Navier-Stokes, and RANS wall-normal
line-implicit preconditioners. Separates lowering, compilation, factorization,
primal back-solve, and exact transpose (adjoint) solve phases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, get_args

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax as phx
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
)


la = phx.linalg


def _make_diagonally_dominant_lines(
    batch: int,
    length: int,
    block_size: int,
    seed: int = 0,
) -> tuple[Array, Array, Array, Array]:
    rng = np.random.default_rng(seed)
    lower = rng.normal(scale=0.15, size=(batch, length, block_size, block_size))
    upper = rng.normal(scale=0.15, size=(batch, length, block_size, block_size))
    lower[:, 0, :, :] = 0.0
    upper[:, -1, :, :] = 0.0
    diag_noise = rng.normal(scale=0.1, size=(batch, length, block_size, block_size))
    eye = np.eye(block_size, dtype=np.float64)[None, None, :, :]
    diagonal = 4.0 * eye + diag_noise
    rhs = rng.normal(size=(batch, length, block_size))
    return (
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.asarray(diagonal, dtype=jnp.float64),
        jnp.asarray(upper, dtype=jnp.float64),
        jnp.asarray(rhs, dtype=jnp.float64),
    )


def _timed_phase(
    name: str,
    function: Any,
    arguments: tuple[Any, ...],
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    compiled, compilation = measure_lower_and_compile(
        lambda: function.lower(*arguments),
        lambda lowered: lowered.compile(),
    )
    value, execution = measure_repeated(
        lambda: compiled(*arguments),
        warmup=warmup,
        repeats=repeats,
    )
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "name": name,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "logical_output_bytes": logical_array_bytes(value),
        "compiler": {
            "flops": evidence.flops,
            "bytes_accessed": evidence.bytes_accessed,
            "argument_bytes": evidence.argument_bytes,
            "output_bytes": evidence.output_bytes,
            "temporary_bytes": evidence.temporary_bytes,
            "generated_code_bytes": evidence.generated_code_bytes,
            "unavailable_reason": evidence.unavailable_reason,
        },
    }


def _validate_controls(
    batch: int,
    lengths: tuple[int, ...],
    block_sizes: tuple[int, ...],
    warmup: int,
    repeats: int,
) -> None:
    if batch < 1:
        raise ValueError("batch must be >= 1.")
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("lengths must be non-empty positive integers.")
    if not block_sizes or any(size < 1 for size in block_sizes):
        raise ValueError("block_sizes must be non-empty positive integers.")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1.")


def run_benchmark(
    *,
    batch: int,
    lengths: tuple[int, ...],
    block_sizes: tuple[int, ...],
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    _validate_controls(batch, lengths, block_sizes, warmup, repeats)
    methods: tuple[la.TridiagonalLineMethod, ...] = get_args(la.TridiagonalLineMethod)
    records: list[dict[str, Any]] = []
    for length in lengths:
        for block_size in block_sizes:
            lower, diagonal, upper, rhs = _make_diagonally_dominant_lines(
                batch, length, block_size
            )
            methods_data: dict[str, Any] = {}
            for method in methods:
                factor_fn = jax.jit(
                    lambda lo, di, up, m=method: la.factor_block_tridiagonal(
                        lo, di, up, axis=-3, method=m
                    )
                )
                factor_timing = _timed_phase(
                    f"factor-{method}",
                    factor_fn,
                    (lower, diagonal, upper),
                    warmup=warmup,
                    repeats=repeats,
                )
                factor = la.factor_block_tridiagonal(
                    lower, diagonal, upper, axis=-3, method=method
                )
                primal_fn = jax.jit(
                    lambda f, b: (
                        la.solve_factored_block_tridiagonal(f, b, adjoint=False).value
                    )
                )
                adjoint_fn = jax.jit(
                    lambda f, b: (
                        la.solve_factored_block_tridiagonal(f, b, adjoint=True).value
                    )
                )
                primal_timing = _timed_phase(
                    f"solve-primal-{method}",
                    primal_fn,
                    (factor, rhs),
                    warmup=warmup,
                    repeats=repeats,
                )
                adjoint_timing = _timed_phase(
                    f"solve-adjoint-{method}",
                    adjoint_fn,
                    (factor, rhs),
                    warmup=warmup,
                    repeats=repeats,
                )
                methods_data[method] = {
                    "factor": factor_timing,
                    "solve_primal": primal_timing,
                    "solve_adjoint": adjoint_timing,
                }
            records.append(
                {
                    "batch": batch,
                    "line_length": length,
                    "block_size": block_size,
                    "methods": methods_data,
                }
            )
    return {
        "benchmark": "block_tridiagonal_lines",
        "environment": capture_environment().to_dict(),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lengths", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[1, 4, 5])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    payload = run_benchmark(
        batch=args.batch,
        lengths=tuple(args.lengths),
        block_sizes=tuple(args.block_sizes),
        warmup=args.warmup,
        repeats=args.repeats,
    )
    rendered = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
