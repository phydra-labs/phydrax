#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for CAD-Native Transformer Operator (CANTO).

Measures host lowering, XLA compilation, cold first execution, steady-state warmed
execution, compiler temporary/output/argument/code bytes, and logical retained array
bytes separately across two scaling axes:

1. Geometry patch count sweep comparing exact full patch self-attention against
   fixed-budget ``PerceiverPool`` compression (``num_geometry_latents``).
2. Query point count sweep across ``query_chunk_size`` settings verifying bounded
   decoder workspace bytes and linear query-time scaling.

Use ``--quick`` for a fast CI/smoke profile and ``--output`` to write canonical JSON.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import (
    Any,
    assert_never,
    get_args,
    Literal,
    Protocol,
    runtime_checkable,
    TypeAlias,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array

from phydrax.nn.operator import (
    CANTO,
    FunctionSamples,
    NURBSPatchSamples,
    OperatorBatch,
)
from phydrax.typing import parse

from ._io import write_json_atomic
from ._memory import (
    evaluate_memory_gate,
    fitted_scaling_exponent,
    host_allocation_peak,
    MemoryGatePolicy,
    process_peak_rss_bytes,
)
from ._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)


BenchmarkDTypeName: TypeAlias = Literal["float32", "float64"]
PatchRoute: TypeAlias = Literal["exact_full", "perceiver_compressed"]


class _CompiledCall(Protocol):
    compiled: jax.stages.Compiled

    def __call__(self, model: CANTO, batch: OperatorBatch) -> Array: ...


class _LoweredCall(Protocol):
    def compile(self) -> _CompiledCall: ...


@runtime_checkable
class _LoweringEntry(Protocol):
    def __call__(self, model: CANTO, batch: OperatorBatch) -> Array: ...

    def lower(self, model: CANTO, batch: OperatorBatch) -> _LoweredCall: ...


def _require_entry(function: Callable[[CANTO, OperatorBatch], Array]) -> _LoweringEntry:
    if not isinstance(function, _LoweringEntry):
        raise TypeError("CANTO scaling measurement requires a filter_jit lowering entry.")
    return function


def _resolve_dtype(name: BenchmarkDTypeName) -> jnp.dtype:
    match name:
        case "float32":
            return jnp.dtype(jnp.float32)
        case "float64":
            return jnp.dtype(jnp.float64)
        case _:
            assert_never(name)


def _make_nurbs_batch(
    *,
    num_patches: int,
    query_count: int,
    dtype: jnp.dtype,
    seed: int,
    max_ctrl: int = 9,
    max_knots: int = 6,
) -> OperatorBatch:
    """Construct a deterministic batched multi-patch CAD input and 3D query cloud."""
    keys = jr.split(jr.key(seed), 5)
    prefix = (1, num_patches)
    control_points = jr.normal(keys[0], prefix + (max_ctrl, 3), dtype=dtype)
    control_weights = jnp.asarray(1.0, dtype=dtype) + jnp.asarray(
        0.5, dtype=dtype
    ) * jax.nn.sigmoid(jr.normal(keys[1], prefix + (max_ctrl,), dtype=dtype))
    control_param_coords = jax.nn.sigmoid(
        jr.normal(keys[2], prefix + (max_ctrl, 2), dtype=dtype)
    )
    control_mask = jnp.ones(prefix + (max_ctrl,), dtype=jnp.bool_)

    base_knots = jnp.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=dtype)
    if max_knots != 6:
        base_knots = jnp.linspace(0.0, 1.0, max_knots, dtype=dtype)
    knot_u = jnp.broadcast_to(base_knots, prefix + (max_knots,))
    knot_v = jnp.broadcast_to(base_knots, prefix + (max_knots,))
    knot_mask = jnp.ones(prefix + (max_knots,), dtype=jnp.bool_)

    degrees = jnp.broadcast_to(
        jnp.asarray([2, 2], dtype=jnp.int32),
        prefix + (2,),
    )
    patch_mask = jnp.ones(prefix, dtype=jnp.bool_)
    patch_measure = jnp.broadcast_to(
        jnp.linspace(0.5, 1.5, num_patches, dtype=dtype),
        prefix,
    )
    patches = NURBSPatchSamples(
        control_points=control_points,
        control_weights=control_weights,
        control_param_coords=control_param_coords,
        control_mask=control_mask,
        knot_vectors=(knot_u, knot_v),
        knot_masks=(knot_mask, knot_mask),
        degrees=degrees,
        patch_mask=patch_mask,
        patch_measure=patch_measure,
        dtype=dtype,
    )
    query_coords = jr.normal(keys[3], (1, query_count, 3), dtype=dtype)
    query_mask = jnp.ones((1, query_count), dtype=jnp.bool_)
    queries = FunctionSamples(
        values=None,
        coordinates=query_coords,
        mask=query_mask,
        dtype=dtype,
    )
    return OperatorBatch(
        inputs={"geometry": patches},
        queries={"query": queries},
        case_axes=("case",),
    )


def _build_canto_model(
    *,
    width: int,
    num_heads: int,
    physics_depth: int,
    decoder_depth: int,
    control_latents: int,
    knot_latents: int,
    num_geometry_latents: int | None,
    query_chunk_size: int | None,
    dtype: jnp.dtype,
    seed: int,
) -> CANTO:
    return CANTO(
        coord_dim=3,
        param_dim=2,
        surface_out_channels="scalar",
        width=width,
        geometry_depth=0,
        physics_depth=physics_depth,
        decoder_depth=decoder_depth,
        num_heads=num_heads,
        feed_forward_multiplier=2.0,
        control_latents=control_latents,
        knot_latents=knot_latents,
        num_geometry_latents=num_geometry_latents,
        use_rotary=True,
        query_chunk_size=query_chunk_size,
        dtype=dtype,
        key=jr.key(seed),
    )


def _measure_canto_case(
    model: CANTO,
    batch: OperatorBatch,
    *,
    warmup: int,
    repeats: int,
    compile_only: bool,
) -> dict[str, Any]:
    """Measure lowering, compile, cold execution, warm execution, and memory evidence."""

    def forward(candidate: CANTO, inputs: OperatorBatch) -> Array:
        return candidate(inputs)

    entry = _require_entry(eqx.filter_jit(forward))
    (compiled, timing), host_compile_peak_bytes = host_allocation_peak(
        lambda: measure_lower_and_compile(
            lambda: entry.lower(model, batch),
            lambda lowered: lowered.compile(),
        )
    )
    evidence = compiler_evidence(
        compiled.compiled.cost_analysis(),
        compiled.compiled.memory_analysis(),
        source="xla-canto-operator-scaling",
        unavailable_reason="Compiler cost or memory estimates unavailable.",
    )
    compiler_payload = asdict(evidence)
    compiler_payload["estimated_device_memory_bytes"] = (
        evidence.estimated_device_memory_bytes
    )

    logical_model_bytes = logical_array_bytes(model)
    logical_input_bytes = logical_array_bytes(batch)
    logical_retained_bytes = logical_array_bytes((model, batch))

    first_execution_seconds: float | None = None
    warm_payload: dict[str, Any] | None = None
    logical_output_bytes: int | None = None
    output_finite: bool | None = None
    checksum: float | None = None

    if not compile_only:
        _, first_execution_seconds = measure_synchronized(lambda: compiled(model, batch))
        result, warm = measure_repeated(
            lambda: compiled(model, batch),
            warmup=warmup,
            repeats=repeats,
        )
        warm_payload = warm.to_seconds_dict()
        logical_output_bytes = logical_array_bytes(result)
        output_finite = bool(jnp.all(jnp.isfinite(result)))
        checksum = float(jnp.sum(result))

    return {
        "lowering_seconds": timing.lowering_seconds,
        "compilation_seconds": timing.compilation_seconds,
        "cold_compile_seconds": timing.lowering_seconds + timing.compilation_seconds,
        "first_execution_seconds": first_execution_seconds,
        "warm": warm_payload,
        "compiler": compiler_payload,
        "logical_model_bytes": logical_model_bytes,
        "logical_input_bytes": logical_input_bytes,
        "logical_retained_bytes": logical_retained_bytes,
        "logical_output_bytes": logical_output_bytes,
        "host_compile_peak_bytes": host_compile_peak_bytes,
        "compile_only": compile_only,
        "output_finite": output_finite,
        "checksum": checksum,
    }


def _safe_int_exponent(
    capacities: Sequence[int],
    values: Sequence[int | None],
) -> float | None:
    if len(capacities) < 2 or any(value is None or value <= 0 for value in values):
        return None
    resolved = [value for value in values if value is not None]
    return fitted_scaling_exponent(capacities, resolved)


def _safe_float_exponent(
    capacities: Sequence[int],
    values: Sequence[float | None],
) -> float | None:
    if len(capacities) < 2 or any(value is None or value <= 0.0 for value in values):
        return None
    # Scale positive seconds to integer nanoseconds so the shared log-log fitter
    # computes the exact same slope without duplicating least-squares code.
    scaled = [
        max(1, round(value * 1_000_000_000.0)) for value in values if value is not None
    ]
    return fitted_scaling_exponent(capacities, scaled)


def _run_patch_sweep(
    *,
    patch_counts: Sequence[int],
    num_geometry_latents: int,
    query_count: int,
    width: int,
    num_heads: int,
    physics_depth: int,
    decoder_depth: int,
    control_latents: int,
    knot_latents: int,
    dtype: jnp.dtype,
    warmup: int,
    repeats: int,
    compile_only: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    routes: tuple[tuple[PatchRoute, int | None], ...] = (
        ("exact_full", None),
        ("perceiver_compressed", num_geometry_latents),
    )
    for num_patches in patch_counts:
        batch = _make_nurbs_batch(
            num_patches=num_patches,
            query_count=query_count,
            dtype=dtype,
            seed=1000 + num_patches,
        )
        for route, latents in routes:
            model = _build_canto_model(
                width=width,
                num_heads=num_heads,
                physics_depth=physics_depth,
                decoder_depth=decoder_depth,
                control_latents=control_latents,
                knot_latents=knot_latents,
                num_geometry_latents=latents,
                query_chunk_size=None,
                dtype=dtype,
                seed=2000,
            )
            record = _measure_canto_case(
                model,
                batch,
                warmup=warmup,
                repeats=repeats,
                compile_only=compile_only,
            )
            record.update(
                sweep="patch_count",
                route=route,
                num_patches=num_patches,
                num_geometry_latents=latents,
                query_count=query_count,
                query_chunk_size=None,
            )
            rows.append(record)
            jax.clear_caches()
    return rows


def _run_query_sweep(
    *,
    query_counts: Sequence[int],
    query_chunk_sizes: Sequence[int | None],
    num_patches: int,
    width: int,
    num_heads: int,
    physics_depth: int,
    decoder_depth: int,
    control_latents: int,
    knot_latents: int,
    dtype: jnp.dtype,
    warmup: int,
    repeats: int,
    compile_only: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query_count in query_counts:
        batch = _make_nurbs_batch(
            num_patches=num_patches,
            query_count=query_count,
            dtype=dtype,
            seed=3000 + query_count,
        )
        for chunk_size in query_chunk_sizes:
            model = _build_canto_model(
                width=width,
                num_heads=num_heads,
                physics_depth=physics_depth,
                decoder_depth=decoder_depth,
                control_latents=control_latents,
                knot_latents=knot_latents,
                num_geometry_latents=None,
                query_chunk_size=chunk_size,
                dtype=dtype,
                seed=4000,
            )
            record = _measure_canto_case(
                model,
                batch,
                warmup=warmup,
                repeats=repeats,
                compile_only=compile_only,
            )
            record.update(
                sweep="query_count",
                chunk_label="unchunked" if chunk_size is None else f"chunk_{chunk_size}",
                num_patches=num_patches,
                num_geometry_latents=None,
                query_count=query_count,
                query_chunk_size=chunk_size,
            )
            rows.append(record)
            jax.clear_caches()
    return rows


def _summarize_patch_sweep(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_route: dict[str, list[dict[str, Any]]] = {
        "exact_full": [],
        "perceiver_compressed": [],
    }
    for row in rows:
        by_route[row["route"]].append(row)

    routes_summary: dict[str, Any] = {}
    for route, series in by_route.items():
        ordered = sorted(series, key=lambda item: item["num_patches"])
        capacities = [item["num_patches"] for item in ordered]
        temps: list[int | None] = [
            item["compiler"]["temporary_bytes"] for item in ordered
        ]
        flops: list[int | None] = [item["compiler"]["flops"] for item in ordered]
        warm_medians: list[float | None] = [
            None if item["warm"] is None else item["warm"]["median_seconds"]
            for item in ordered
        ]
        routes_summary[route] = {
            "num_patches": capacities,
            "temporary_bytes": temps,
            "flops": flops,
            "warm_median_seconds": warm_medians,
            "temporary_bytes_exponent": _safe_int_exponent(capacities, temps),
            "flops_exponent": _safe_int_exponent(capacities, flops),
            "warm_median_exponent": _safe_float_exponent(capacities, warm_medians),
        }

    exact_rows = sorted(by_route["exact_full"], key=lambda item: item["num_patches"])
    perceiver_rows = sorted(
        by_route["perceiver_compressed"], key=lambda item: item["num_patches"]
    )
    capacities = [item["num_patches"] for item in exact_rows]
    exact_temps = [item["compiler"]["temporary_bytes"] for item in exact_rows]
    perceiver_temps = [item["compiler"]["temporary_bytes"] for item in perceiver_rows]
    memory_gate: dict[str, Any] | None = None
    if (
        len(capacities) >= 2
        and all(value is not None for value in exact_temps)
        and all(value is not None for value in perceiver_temps)
    ):
        memory_gate = evaluate_memory_gate(
            capacities,
            [value for value in exact_temps if value is not None],
            [value for value in perceiver_temps if value is not None],
            MemoryGatePolicy(),
        ).to_dict()

    return {
        "routes": routes_summary,
        "perceiver_vs_exact_memory_gate": memory_gate,
    }


def _summarize_query_series(series: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(series, key=lambda item: item["query_count"])
    chunk_size: int | None = ordered[0]["query_chunk_size"]
    capacities = [item["query_count"] for item in ordered]
    temps: list[int | None] = [item["compiler"]["temporary_bytes"] for item in ordered]
    outputs: list[int | None] = [item["compiler"]["output_bytes"] for item in ordered]
    warm_medians: list[float | None] = [
        None if item["warm"] is None else item["warm"]["median_seconds"]
        for item in ordered
    ]
    bounded_capacities = (
        [cap for cap in capacities if cap >= chunk_size] if chunk_size is not None else []
    )
    bounded_temps = (
        [
            item["compiler"]["temporary_bytes"]
            for item in ordered
            if item["query_count"] >= chunk_size
        ]
        if chunk_size is not None
        else []
    )
    finite_temps = [value for value in temps if value is not None]
    return {
        "query_chunk_size": chunk_size,
        "query_counts": capacities,
        "temporary_bytes": temps,
        "output_bytes": outputs,
        "warm_median_seconds": warm_medians,
        "max_temporary_bytes": max(finite_temps) if finite_temps else None,
        "temporary_bytes_exponent": _safe_int_exponent(capacities, temps),
        "bounded_regime_temporary_bytes_exponent": _safe_int_exponent(
            bounded_capacities, bounded_temps
        ),
        "warm_median_exponent": _safe_float_exponent(capacities, warm_medians),
    }


def _build_chunk_memory_gates(
    series_summary: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    unchunked = series_summary.get("unchunked")
    if unchunked is None:
        return {}
    base_caps: list[int] = unchunked["query_counts"]
    base_temps: list[int | None] = unchunked["temporary_bytes"]
    if len(base_caps) < 2 or any(value is None for value in base_temps):
        return {}
    resolved_base = [value for value in base_temps if value is not None]
    chunk_gates: dict[str, Any] = {}
    for label, entry in series_summary.items():
        if label == "unchunked" or entry["query_counts"] != base_caps:
            continue
        cand_temps: list[int | None] = entry["temporary_bytes"]
        if any(value is None for value in cand_temps):
            continue
        resolved_cand = [value for value in cand_temps if value is not None]
        chunk_gates[label] = evaluate_memory_gate(
            base_caps,
            resolved_base,
            resolved_cand,
            MemoryGatePolicy(),
        ).to_dict()
    return chunk_gates


def _summarize_query_sweep(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["chunk_label"], []).append(row)
    series_summary = {
        label: _summarize_query_series(series) for label, series in grouped.items()
    }
    return {
        "chunk_policies": series_summary,
        "chunk_vs_unchunked_memory_gates": _build_chunk_memory_gates(series_summary),
    }


def _parse_chunk_sizes(values: Sequence[str]) -> tuple[int | None, ...]:
    parsed: list[int | None] = []
    for raw in values:
        normalized = raw.strip().lower()
        if normalized in ("none", "unchunked"):
            parsed.append(None)
        else:
            size = int(normalized)
            if size <= 0:
                raise ValueError("query_chunk_size entries must be positive or 'none'.")
            parsed.append(size)
    return tuple(parsed)


@dataclass(frozen=True, slots=True)
class _BenchmarkConfig:
    quick: bool
    compile_only: bool
    dtype_name: BenchmarkDTypeName
    dtype: jnp.dtype
    width: int
    num_heads: int
    physics_depth: int
    decoder_depth: int
    control_latents: int
    knot_latents: int
    patch_counts: tuple[int, ...]
    num_geometry_latents: int
    patch_sweep_query_count: int
    query_counts: tuple[int, ...]
    query_chunk_sizes: tuple[int | None, ...]
    query_sweep_num_patches: int
    warmup: int
    repeats: int
    output: Path

    def to_record_dict(self) -> dict[str, Any]:
        return {
            "quick": self.quick,
            "compile_only": self.compile_only,
            "dtype": self.dtype_name,
            "width": self.width,
            "num_heads": self.num_heads,
            "geometry_depth": 0,
            "physics_depth": self.physics_depth,
            "decoder_depth": self.decoder_depth,
            "control_latents": self.control_latents,
            "knot_latents": self.knot_latents,
            "patch_counts": list(self.patch_counts),
            "num_geometry_latents": self.num_geometry_latents,
            "patch_sweep_query_count": self.patch_sweep_query_count,
            "query_counts": list(self.query_counts),
            "query_chunk_sizes": list(self.query_chunk_sizes),
            "query_sweep_num_patches": self.query_sweep_num_patches,
            "warmup": self.warmup,
            "repeats": self.repeats,
        }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a compact CI/smoke sweep over smaller patch and query sizes.",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Measure lowering, compilation, and compiler memory without execution.",
    )
    parser.add_argument(
        "--patch-counts",
        type=int,
        nargs="+",
        default=None,
        help="Patch counts for the geometry scaling sweep (default: 16 64 256).",
    )
    parser.add_argument(
        "--num-geometry-latents",
        type=int,
        default=None,
        help="PerceiverPool latent count for compressed geometry route (default: 32).",
    )
    parser.add_argument(
        "--query-counts",
        type=int,
        nargs="+",
        default=None,
        help="Query counts for the decoder scaling sweep (default: 4096 16384 65536).",
    )
    parser.add_argument(
        "--query-chunk-sizes",
        type=str,
        nargs="+",
        default=None,
        help="Decoder query chunk sizes or 'none' (default: 2048 8192 none).",
    )
    parser.add_argument(
        "--dtype",
        choices=get_args(BenchmarkDTypeName),
        default="float32",
        help="Floating precision for CANTO parameters and inputs (default: float32).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_suffix(".json"),
        help="Destination path for canonical JSON benchmark output.",
    )
    return parser


_QUICK_DEFAULTS: dict[str, Any] = {
    "width": 24,
    "num_heads": 2,
    "control_latents": 2,
    "knot_latents": 1,
    "patch_counts": (8, 16, 32),
    "num_geometry_latents": 8,
    "patch_sweep_query_count": 64,
    "query_counts": (128, 256, 512),
    "query_chunk_sizes": (64, 128, None),
    "query_sweep_num_patches": 8,
    "repeats": 1,
}
_FULL_DEFAULTS: dict[str, Any] = {
    "width": 64,
    "num_heads": 4,
    "control_latents": 4,
    "knot_latents": 2,
    "patch_counts": (16, 64, 256),
    "num_geometry_latents": 32,
    "patch_sweep_query_count": 256,
    "query_counts": (4096, 16384, 65536),
    "query_chunk_sizes": (2048, 8192, None),
    "query_sweep_num_patches": 32,
    "repeats": 3,
}


def _resolve_benchmark_config(args: argparse.Namespace) -> _BenchmarkConfig:
    quick = bool(args.quick)
    defaults = _QUICK_DEFAULTS if quick else _FULL_DEFAULTS
    dtype_name = parse(args.dtype, BenchmarkDTypeName, "dtype")
    return _BenchmarkConfig(
        quick=quick,
        compile_only=bool(args.compile_only),
        dtype_name=dtype_name,
        dtype=_resolve_dtype(dtype_name),
        width=defaults["width"],
        num_heads=defaults["num_heads"],
        physics_depth=2,
        decoder_depth=2,
        control_latents=defaults["control_latents"],
        knot_latents=defaults["knot_latents"],
        patch_counts=(
            tuple(args.patch_counts)
            if args.patch_counts is not None
            else defaults["patch_counts"]
        ),
        num_geometry_latents=(
            args.num_geometry_latents
            if args.num_geometry_latents is not None
            else defaults["num_geometry_latents"]
        ),
        patch_sweep_query_count=defaults["patch_sweep_query_count"],
        query_counts=(
            tuple(args.query_counts)
            if args.query_counts is not None
            else defaults["query_counts"]
        ),
        query_chunk_sizes=(
            _parse_chunk_sizes(args.query_chunk_sizes)
            if args.query_chunk_sizes is not None
            else defaults["query_chunk_sizes"]
        ),
        query_sweep_num_patches=defaults["query_sweep_num_patches"],
        warmup=args.warmup,
        repeats=args.repeats if args.repeats is not None else defaults["repeats"],
        output=args.output,
    )


def main() -> None:
    config = _resolve_benchmark_config(_build_arg_parser().parse_args())
    patch_rows = _run_patch_sweep(
        patch_counts=config.patch_counts,
        num_geometry_latents=config.num_geometry_latents,
        query_count=config.patch_sweep_query_count,
        width=config.width,
        num_heads=config.num_heads,
        physics_depth=config.physics_depth,
        decoder_depth=config.decoder_depth,
        control_latents=config.control_latents,
        knot_latents=config.knot_latents,
        dtype=config.dtype,
        warmup=config.warmup,
        repeats=config.repeats,
        compile_only=config.compile_only,
    )
    query_rows = _run_query_sweep(
        query_counts=config.query_counts,
        query_chunk_sizes=config.query_chunk_sizes,
        num_patches=config.query_sweep_num_patches,
        width=config.width,
        num_heads=config.num_heads,
        physics_depth=config.physics_depth,
        decoder_depth=config.decoder_depth,
        control_latents=config.control_latents,
        knot_latents=config.knot_latents,
        dtype=config.dtype,
        warmup=config.warmup,
        repeats=config.repeats,
        compile_only=config.compile_only,
    )
    summaries = {
        "patch_sweep": _summarize_patch_sweep(patch_rows),
        "query_sweep": _summarize_query_sweep(query_rows),
    }

    evidence_fields = (
        "environment",
        "configuration",
        "patch_sweep",
        "query_sweep",
        "summaries",
        "process_peak_rss_bytes",
    )
    record: dict[str, Any] = {
        "identity": capture_benchmark_identity(
            Path.cwd(), Path(__file__).resolve(), evidence_fields
        ).to_dict(),
        "environment": capture_environment().to_dict(),
        "configuration": config.to_record_dict(),
        "patch_sweep": patch_rows,
        "query_sweep": query_rows,
        "summaries": summaries,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
    }
    write_json_atomic(config.output, record)
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
