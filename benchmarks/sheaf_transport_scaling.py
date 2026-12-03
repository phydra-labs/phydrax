#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated fiber-dimension scaling benchmark for sheaf edge transports.

Sweeps fiber dimension ``d`` across a configurable ladder (default ``12, 32, 64,
128, 256``) and compares two matrix-free ``SO(d)`` transport families against
their dense ``(E, d, d)`` counterparts on identical mathematical operators:

1. ``CirculantOrthogonalTransport`` (matrix-free ``rfft``/``irfft`` action) vs
   ``FixedMatrixEdgeTransport`` (materialized ``(E, d, d)`` dense blocks via
   ``as_dense_blocks``).
2. ``LowRankCayleyTransport`` (matrix-free Woodbury ``SO(d)`` solve at rank ``r``)
   vs ``DenseOrthogonalTransport`` (dense ``(E, d, d)`` Cayley map via
   ``OrthogonalTransform``).

For every ``(variant, d)`` entry, host lowering, XLA compilation, steady-state
warmed execution (synchronized with ``block_until_ready``), compiler temporary,
output, argument, and generated code bytes from ``compiled.memory_analysis()``,
and logical retained bytes across all array leaves in the transport PyTree are
measured and serialized separately.

Use ``--fiber-dims 12 --edges 8 --warmup 1 --repeats 1`` for a quick smoke run,
and ``--output <path>.json`` to write canonical JSON atomically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, assert_never, get_args, Literal, TypeAlias, TypedDict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._memory import (
    evaluate_memory_gate,
    fitted_scaling_exponent,
    host_allocation_peak,
    MemoryGatePolicy,
    process_peak_rss_bytes,
)
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    synchronize,
)
from phydrax import config as pxconfig, ein
from phydrax.graph import (
    AbstractEdgeTransport,
    CirculantOrthogonalTransport,
    DenseOrthogonalTransport,
    FixedMatrixEdgeTransport,
    LowRankCayleyTransport,
)
from phydrax.typing import parse


BenchmarkDTypeName: TypeAlias = Literal["float32", "float64"]
TransportVariant: TypeAlias = Literal[
    "circulant_orthogonal",
    "fixed_matrix_dense",
    "low_rank_cayley",
    "dense_orthogonal",
]
ComparisonPairName: TypeAlias = Literal[
    "circulant_vs_fixed_dense",
    "low_rank_cayley_vs_dense_orthogonal",
]

DEFAULT_FIBER_DIMS: tuple[int, ...] = (12, 32, 64, 128, 256)
EVIDENCE_FIELDS: tuple[str, ...] = (
    "environment",
    "command",
    "configuration",
    "entries",
    "summaries",
    "process_peak_rss_bytes",
)


def _resolve_dtype(name: BenchmarkDTypeName, /) -> jnp.dtype:
    match name:
        case "float32":
            return jnp.dtype(jnp.float32)
        case "float64":
            return jnp.dtype(jnp.float64)
        case _:
            assert_never(name)


def _finite_float(value: float, /) -> float | None:
    return value if math.isfinite(value) else None


def _safe_ratio(numerator: float | None, denominator: float | None, /) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return _finite_float(numerator / denominator)


def _safe_int_exponent(
    capacities: Sequence[int],
    values: Sequence[int | None],
    /,
) -> float | None:
    if len(capacities) < 2 or any(value is None or value <= 0 for value in values):
        return None
    resolved = [value for value in values if value is not None]
    return fitted_scaling_exponent(capacities, resolved)


def _safe_float_exponent(
    capacities: Sequence[int],
    values: Sequence[float | None],
    /,
) -> float | None:
    if len(capacities) < 2 or any(value is None or value <= 0.0 for value in values):
        return None
    # Convert positive seconds to integer nanoseconds to reuse the shared log-log fitter.
    scaled = [
        max(1, round(value * 1_000_000_000.0)) for value in values if value is not None
    ]
    return fitted_scaling_exponent(capacities, scaled)


def _max_abs_diff(first: Array, second: Array, /) -> float | None:
    lhs = np.asarray(jax.device_get(first))
    rhs = np.asarray(jax.device_get(second))
    return _finite_float(float(np.max(np.abs(lhs - rhs))))


def _positive_int(value: int, name: str, /) -> int:
    if value < 1:
        raise ValueError(f"{name} must be positive; got {value}.")
    return value


def _nonnegative_int(value: int, name: str, /) -> int:
    if value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value}.")
    return value


@dataclass(frozen=True, slots=True)
class _BenchmarkConfig:
    fiber_dims: tuple[int, ...]
    num_edges: int
    channels: int
    rank: int
    dtype_name: BenchmarkDTypeName
    dtype: jnp.dtype
    warmup: int
    repeats: int
    seed: int
    output: Path | None

    def to_record_dict(self, driver: Path, /) -> dict[str, Any]:
        return {
            "driver": str(driver),
            "cwd": str(Path.cwd()),
            "pythonpath": os.environ.get("PYTHONPATH"),
            "fiber_dims": list(self.fiber_dims),
            "num_edges": self.num_edges,
            "channels": self.channels,
            "rank": self.rank,
            "dtype": self.dtype_name,
            "warmup": self.warmup,
            "repeats": self.repeats,
            "seed": self.seed,
            "backend": jax.default_backend(),
            "output": None if self.output is None else str(self.output.resolve()),
        }


def _build_inputs(
    num_edges: int,
    fiber_dim: int,
    channels: int,
    dtype: jnp.dtype,
    seed: int,
    /,
) -> Array:
    values = jr.normal(jr.key(seed), (num_edges, fiber_dim, channels), dtype=dtype)
    return synchronize(values)


def _build_circulant_pair(
    num_edges: int,
    fiber_dim: int,
    dtype: jnp.dtype,
    seed: int,
    /,
) -> tuple[CirculantOrthogonalTransport, FixedMatrixEdgeTransport]:
    num_free = (fiber_dim - 1) // 2
    pi = jnp.asarray(math.pi, dtype=dtype)
    phases = jr.uniform(
        jr.key(seed),
        (num_edges, num_free),
        dtype=dtype,
        minval=-pi,
        maxval=pi,
    )
    circulant = CirculantOrthogonalTransport(phases, fiber_dim=fiber_dim)
    required_bytes = max(
        64 * 1024 * 1024,
        num_edges * fiber_dim * fiber_dim * dtype.itemsize,
    )
    dense_blocks = circulant.as_dense_blocks(dtype=dtype, max_bytes=required_bytes)
    fixed_dense = FixedMatrixEdgeTransport(
        dense_blocks,
        is_unitary=True,
        verify_unitary=False,
    )
    synchronize((circulant, fixed_dense))
    return circulant, fixed_dense


def _build_cayley_pair(
    num_edges: int,
    fiber_dim: int,
    rank: int,
    dtype: jnp.dtype,
    seed: int,
    /,
) -> tuple[LowRankCayleyTransport, DenseOrthogonalTransport]:
    key_left, key_right = jr.split(jr.key(seed), 2)
    scale = jnp.asarray(0.5 / math.sqrt(fiber_dim * rank), dtype=dtype)
    left = scale * jr.normal(key_left, (num_edges, fiber_dim, rank), dtype=dtype)
    right = scale * jr.normal(key_right, (num_edges, fiber_dim, rank), dtype=dtype)
    low_rank = LowRankCayleyTransport(left, right)

    # LowRankCayleyTransport applies (I + S_lr)^{-1} (I - S_lr) with S_lr = U V^T - V U^T.
    # OrthogonalTransform(parameterization="cayley") applies (I - 0.5 S)^{-1} (I + 0.5 S),
    # so S = -2 S_lr = 2 (V U^T - U V^T) produces the identical SO(d) operator.
    two = jnp.asarray(2.0, dtype=dtype)
    skew_dense = two * (
        ein.contract("eir,ejr->eij", right, left)
        - ein.contract("eir,ejr->eij", left, right)
    )
    row, col = jnp.tril_indices(fiber_dim, k=-1)
    raw_coordinates = skew_dense[:, row, col]
    dense_orthogonal = DenseOrthogonalTransport(
        raw_coordinates,
        fiber_dim=fiber_dim,
        parameterization="cayley",
    )
    synchronize((low_rank, dense_orthogonal))
    return low_rank, dense_orthogonal


class _BenchmarkEntry(TypedDict):
    variant: TransportVariant
    comparison_pair: ComparisonPairName
    fiber_dim: int
    num_edges: int
    channels: int
    rank: int | None
    lower_seconds: float
    compile_seconds: float
    warm_median_seconds: float
    warm: dict[str, Any]
    compiler_argument_bytes: int | None
    compiler_temp_bytes: int | None
    compiler_output_bytes: int | None
    compiler_code_bytes: int | None
    compiler: dict[str, Any]
    logical_retained_bytes: int
    logical_input_bytes: int
    logical_output_bytes: int
    host_compile_peak_bytes: int
    output_finite: bool
    parity_max_abs_error: float | None


def _measure_transport(
    transport: AbstractEdgeTransport,
    values: Array,
    *,
    variant: TransportVariant,
    comparison_pair: ComparisonPairName,
    fiber_dim: int,
    num_edges: int,
    channels: int,
    rank: int | None,
    warmup: int,
    repeats: int,
) -> tuple[Array, _BenchmarkEntry]:
    """Measure lowering, compile, warm median, compiler memory, and retained bytes."""
    dynamic_transport, static_transport = eqx.partition(transport, eqx.is_array)

    def apply_transport(dynamic: AbstractEdgeTransport, x: Array) -> Array:
        return eqx.combine(dynamic, static_transport).apply(x)

    jitted = jax.jit(apply_transport)
    (compiled, timing), host_compile_peak_bytes = host_allocation_peak(
        lambda: measure_lower_and_compile(
            lambda: jitted.lower(dynamic_transport, values),
            lambda lowered: lowered.compile(),
        )
    )
    result, warm = measure_repeated(
        lambda: compiled(dynamic_transport, values),
        warmup=warmup,
        repeats=repeats,
    )
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source=f"xla-sheaf-transport-{variant}",
        unavailable_reason="Compiler cost or memory estimates unavailable.",
    )
    compiler_payload = asdict(evidence)
    compiler_payload["estimated_device_memory_bytes"] = (
        evidence.estimated_device_memory_bytes
    )
    warm_median = warm.median_seconds
    if warm_median is None:
        raise RuntimeError("Repeated execution produced no timing samples.")

    entry: _BenchmarkEntry = {
        "variant": variant,
        "comparison_pair": comparison_pair,
        "fiber_dim": fiber_dim,
        "num_edges": num_edges,
        "channels": channels,
        "rank": rank,
        "lower_seconds": timing.lowering_seconds,
        "compile_seconds": timing.compilation_seconds,
        "warm_median_seconds": warm_median,
        "warm": warm.to_seconds_dict(),
        "compiler_argument_bytes": evidence.argument_bytes,
        "compiler_temp_bytes": evidence.temporary_bytes,
        "compiler_output_bytes": evidence.output_bytes,
        "compiler_code_bytes": evidence.generated_code_bytes,
        "compiler": compiler_payload,
        "logical_retained_bytes": logical_array_bytes(transport),
        "logical_input_bytes": values.nbytes,
        "logical_output_bytes": logical_array_bytes(result),
        "host_compile_peak_bytes": host_compile_peak_bytes,
        "output_finite": bool(jnp.all(jnp.isfinite(result))),
        "parity_max_abs_error": None,
    }
    return result, entry


def _run_fiber_dim(
    fiber_dim: int,
    config: _BenchmarkConfig,
    /,
) -> list[_BenchmarkEntry]:
    values = _build_inputs(
        config.num_edges,
        fiber_dim,
        config.channels,
        config.dtype,
        config.seed + 1000 + fiber_dim,
    )

    circulant, fixed_dense = _build_circulant_pair(
        config.num_edges,
        fiber_dim,
        config.dtype,
        config.seed + 2000 + fiber_dim,
    )
    circulant_out, circulant_entry = _measure_transport(
        circulant,
        values,
        variant="circulant_orthogonal",
        comparison_pair="circulant_vs_fixed_dense",
        fiber_dim=fiber_dim,
        num_edges=config.num_edges,
        channels=config.channels,
        rank=None,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    jax.clear_caches()

    fixed_out, fixed_entry = _measure_transport(
        fixed_dense,
        values,
        variant="fixed_matrix_dense",
        comparison_pair="circulant_vs_fixed_dense",
        fiber_dim=fiber_dim,
        num_edges=config.num_edges,
        channels=config.channels,
        rank=None,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    jax.clear_caches()

    circulant_parity = _max_abs_diff(circulant_out, fixed_out)
    circulant_entry["parity_max_abs_error"] = circulant_parity
    fixed_entry["parity_max_abs_error"] = circulant_parity
    del circulant, fixed_dense, circulant_out, fixed_out

    low_rank, dense_orthogonal = _build_cayley_pair(
        config.num_edges,
        fiber_dim,
        config.rank,
        config.dtype,
        config.seed + 3000 + fiber_dim,
    )
    low_rank_out, low_rank_entry = _measure_transport(
        low_rank,
        values,
        variant="low_rank_cayley",
        comparison_pair="low_rank_cayley_vs_dense_orthogonal",
        fiber_dim=fiber_dim,
        num_edges=config.num_edges,
        channels=config.channels,
        rank=config.rank,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    jax.clear_caches()

    dense_out, dense_entry = _measure_transport(
        dense_orthogonal,
        values,
        variant="dense_orthogonal",
        comparison_pair="low_rank_cayley_vs_dense_orthogonal",
        fiber_dim=fiber_dim,
        num_edges=config.num_edges,
        channels=config.channels,
        rank=None,
        warmup=config.warmup,
        repeats=config.repeats,
    )
    jax.clear_caches()

    cayley_parity = _max_abs_diff(low_rank_out, dense_out)
    low_rank_entry["parity_max_abs_error"] = cayley_parity
    dense_entry["parity_max_abs_error"] = cayley_parity
    return [circulant_entry, fixed_entry, low_rank_entry, dense_entry]


def _summarize_variant(series: Sequence[_BenchmarkEntry], /) -> dict[str, Any]:
    ordered = sorted(series, key=lambda item: item["fiber_dim"])
    dims = [item["fiber_dim"] for item in ordered]
    retained: list[int | None] = [item["logical_retained_bytes"] for item in ordered]
    temps: list[int | None] = [item["compiler_temp_bytes"] for item in ordered]
    outputs: list[int | None] = [item["compiler_output_bytes"] for item in ordered]
    codes: list[int | None] = [item["compiler_code_bytes"] for item in ordered]
    lowers = [item["lower_seconds"] for item in ordered]
    compiles = [item["compile_seconds"] for item in ordered]
    warm_medians: list[float | None] = [item["warm_median_seconds"] for item in ordered]
    return {
        "fiber_dims": dims,
        "lower_seconds": lowers,
        "compile_seconds": compiles,
        "warm_median_seconds": warm_medians,
        "compiler_temp_bytes": temps,
        "compiler_output_bytes": outputs,
        "compiler_code_bytes": codes,
        "logical_retained_bytes": retained,
        "logical_retained_bytes_exponent": _safe_int_exponent(dims, retained),
        "compiler_temp_bytes_exponent": _safe_int_exponent(dims, temps),
        "warm_median_exponent": _safe_float_exponent(dims, warm_medians),
    }


def _optional_memory_gate(
    capacities: Sequence[int],
    baseline_values: Sequence[int | None],
    candidate_values: Sequence[int | None],
    /,
) -> dict[str, Any] | None:
    if len(capacities) < 2:
        return None
    if any(value is None for value in baseline_values) or any(
        value is None for value in candidate_values
    ):
        return None
    resolved_base = [value for value in baseline_values if value is not None]
    resolved_cand = [value for value in candidate_values if value is not None]
    return evaluate_memory_gate(
        capacities,
        resolved_base,
        resolved_cand,
        MemoryGatePolicy(),
    ).to_dict()


def _summarize_pair(
    candidate_rows: Sequence[_BenchmarkEntry],
    baseline_rows: Sequence[_BenchmarkEntry],
    /,
) -> dict[str, Any]:
    cand_ordered = sorted(candidate_rows, key=lambda item: item["fiber_dim"])
    base_ordered = sorted(baseline_rows, key=lambda item: item["fiber_dim"])
    dims = [item["fiber_dim"] for item in cand_ordered]
    cand_retained: list[int | None] = [
        item["logical_retained_bytes"] for item in cand_ordered
    ]
    base_retained: list[int | None] = [
        item["logical_retained_bytes"] for item in base_ordered
    ]
    cand_temps: list[int | None] = [item["compiler_temp_bytes"] for item in cand_ordered]
    base_temps: list[int | None] = [item["compiler_temp_bytes"] for item in base_ordered]
    speedups = [
        _safe_ratio(base["warm_median_seconds"], cand["warm_median_seconds"])
        for cand, base in zip(cand_ordered, base_ordered, strict=True)
    ]
    retained_ratios = [
        _safe_ratio(
            float(base["logical_retained_bytes"]),
            float(cand["logical_retained_bytes"]),
        )
        for cand, base in zip(cand_ordered, base_ordered, strict=True)
    ]
    temp_ratios = [
        _safe_ratio(
            None if base is None else float(base),
            None if cand is None else float(cand),
        )
        for cand, base in zip(cand_temps, base_temps, strict=True)
    ]
    parities = [
        item["parity_max_abs_error"]
        for item in cand_ordered
        if item["parity_max_abs_error"] is not None
    ]
    return {
        "fiber_dims": dims,
        "warm_speedup_baseline_over_candidate": speedups,
        "retained_bytes_ratio_baseline_over_candidate": retained_ratios,
        "compiler_temp_bytes_ratio_baseline_over_candidate": temp_ratios,
        "retained_memory_gate": _optional_memory_gate(dims, base_retained, cand_retained),
        "compiler_temp_memory_gate": _optional_memory_gate(dims, base_temps, cand_temps),
        "max_parity_abs_error": max(parities) if parities else None,
    }


def _summarize_entries(entries: Sequence[_BenchmarkEntry], /) -> dict[str, Any]:
    by_variant: dict[TransportVariant, list[_BenchmarkEntry]] = {
        variant: [] for variant in get_args(TransportVariant)
    }
    for entry in entries:
        variant = parse(entry["variant"], TransportVariant, "variant")
        by_variant[variant].append(entry)

    variants_summary = {
        variant: _summarize_variant(series) for variant, series in by_variant.items()
    }
    pairs_summary: dict[ComparisonPairName, dict[str, Any]] = {
        "circulant_vs_fixed_dense": _summarize_pair(
            by_variant["circulant_orthogonal"],
            by_variant["fixed_matrix_dense"],
        ),
        "low_rank_cayley_vs_dense_orthogonal": _summarize_pair(
            by_variant["low_rank_cayley"],
            by_variant["dense_orthogonal"],
        ),
    }
    return {
        "variants": variants_summary,
        "pairs": pairs_summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fiber-dims",
        type=int,
        nargs="+",
        default=DEFAULT_FIBER_DIMS,
        help="Fiber dimensions d to sweep (default: 12 32 64 128 256; each d >= 3).",
    )
    parser.add_argument(
        "--edges",
        type=int,
        default=64,
        help="Number of directed graph edges E (default: 64).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=8,
        help="Trailing payload channels C per edge fiber (default: 8).",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help="Factor rank r for LowRankCayleyTransport (default: 4).",
    )
    parser.add_argument(
        "--dtype",
        choices=get_args(BenchmarkDTypeName),
        default="float64",
        help="Floating precision for transport parameters and payloads (default: float64).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of synchronized warmup calls before timing (default: 2).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of synchronized timed executions per variant (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base PRNG seed for deterministic fixture generation (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination path for canonical JSON output.",
    )
    return parser


def _resolve_config(args: argparse.Namespace, /) -> _BenchmarkConfig:
    dims = tuple(sorted(set(args.fiber_dims)))
    if not dims:
        raise ValueError("fiber_dims must contain at least one fiber dimension.")
    if any(dim < 3 for dim in dims):
        raise ValueError(
            f"All fiber dimensions must satisfy d >= 3 for circulant transport; got {dims!r}."
        )
    dtype_name = parse(args.dtype, BenchmarkDTypeName, "dtype")
    return _BenchmarkConfig(
        fiber_dims=dims,
        num_edges=_positive_int(args.edges, "edges"),
        channels=_positive_int(args.channels, "channels"),
        rank=_positive_int(args.rank, "rank"),
        dtype_name=dtype_name,
        dtype=_resolve_dtype(dtype_name),
        warmup=_nonnegative_int(args.warmup, "warmup"),
        repeats=_positive_int(args.repeats, "repeats"),
        seed=args.seed,
        output=args.output,
    )


def run_benchmark(config: _BenchmarkConfig, /) -> dict[str, Any]:
    """Execute the full fiber-dimension scaling sweep and return the canonical record."""
    driver = Path(__file__).resolve()
    identity = capture_benchmark_identity(driver.parents[1], driver, EVIDENCE_FIELDS)
    entries: list[_BenchmarkEntry] = []
    for fiber_dim in config.fiber_dims:
        entries.extend(_run_fiber_dim(fiber_dim, config))
    summaries = _summarize_entries(entries)
    return {
        "identity": identity.to_dict(),
        "environment": capture_environment().to_dict(),
        "command": [sys.executable, *sys.argv],
        "configuration": config.to_record_dict(driver),
        "entries": entries,
        "summaries": summaries,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
    }


def main() -> None:
    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    config = _resolve_config(_build_arg_parser().parse_args())
    record = run_benchmark(config)
    if config.output is not None:
        write_json_atomic(config.output, record)
        print(json.dumps(record["summaries"], allow_nan=False, indent=2, sort_keys=True))
    else:
        print(json.dumps(record, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
