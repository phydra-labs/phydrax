#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated benchmark for quantized two-level subgrid SDFs and narrowphase.

Compares a dense ``float32`` trilinear SDF grid against narrow-band two-level
``PreparedQuantizedSubgridSDF`` (``subgrid_size=6``) across ``float32``,
``uint16``, and ``uint8`` quantization modes on:

1. Host build duration, logical memory bytes, compression ratio, and
   near-surface distance accuracy against the analytic ``Torus`` oracle.
2. Batched SDF value + gradient query throughput (dense trilinear baseline vs.
   ``sample_quantized_subgrid_sdf``).
3. Batched analytic-simplex SDF narrowphase throughput (``triangle_sdf_contact``
   and ``tetrahedron_sdf_contact`` against ``SubgridSDFContactGeometry``).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args, Protocol, TypeAliasType, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.discretization.contact import (
    SDFNarrowphasePolicy,
    SubgridSDFContactGeometry,
    tetrahedron_sdf_contact,
    triangle_sdf_contact,
)
from phydrax.discretization.spatial import (
    build_quantized_subgrid_sdf,
    PreparedQuantizedSubgridSDF,
    QuantizedSubgridSDFPlan,
    sample_quantized_subgrid_sdf,
    SDFSubgridQuantization,
)
from phydrax.geometry import CompiledGeometry, Torus


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the quantized subgrid SDF benchmark."""

    coarse_sizes: tuple[int, ...]
    subgrid_size: int
    query_count: int
    simplex_count: int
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
        "unavailable_reason": evidence.unavailable_reason,
    }


def _measure_compiled_phase(
    name: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
    work_items: int,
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
    median_s = execution.median_seconds
    throughput = None if median_s is None or median_s <= 0.0 else work_items / median_s
    record: dict[str, Any] = {
        "phase": name,
        "work_items": work_items,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "items_per_second": throughput,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _build_dense_float32_sdf(
    geometry: CompiledGeometry,
    *,
    fine_cells: int,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[Array, Array, Array]:
    axes = [
        np.linspace(float(lower[d]), float(upper[d]), fine_cells + 1, dtype=np.float64)
        for d in range(3)
    ]
    gx, gy, gz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = np.stack((gx, gy, gz), axis=-1).reshape((-1, 3))
    eval_fn = jax.jit(lambda p: geometry.signed_distance(p))
    chunk = 16384
    chunks: list[np.ndarray] = []
    for start in range(0, pts.shape[0], chunk):
        block = jnp.asarray(pts[start : start + chunk], dtype=jnp.float64)
        chunks.append(np.asarray(eval_fn(block), dtype=np.float32))
    grid = np.concatenate(chunks, axis=0).reshape(
        (fine_cells + 1, fine_cells + 1, fine_cells + 1)
    )
    spacing = (upper - lower) / np.asarray(fine_cells, dtype=np.float64)
    return (
        jnp.asarray(grid, dtype=jnp.float32),
        jnp.asarray(lower, dtype=jnp.float32),
        jnp.asarray(spacing, dtype=jnp.float32),
    )


def _sample_dense_trilinear(
    args: tuple[Array, Array, Array, Array],
) -> tuple[Array, Array]:
    grid, lower, spacing, points = args
    pts = points.astype(jnp.float32)
    shape = jnp.asarray(
        (grid.shape[0] - 2, grid.shape[1] - 2, grid.shape[2] - 2), dtype=jnp.int32
    )
    rel = (pts - lower[None, :]) / spacing[None, :]
    idx = jnp.clip(
        jnp.floor(rel).astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        shape[None, :],
    )
    t = jnp.clip(
        rel - idx.astype(jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    ix, iy, iz = idx[:, 0], idx[:, 1], idx[:, 2]
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    omx = jnp.asarray(1.0, dtype=jnp.float32) - tx
    omy = jnp.asarray(1.0, dtype=jnp.float32) - ty
    omz = jnp.asarray(1.0, dtype=jnp.float32) - tz

    c000 = grid[ix, iy, iz]
    c100 = grid[ix + 1, iy, iz]
    c010 = grid[ix, iy + 1, iz]
    c110 = grid[ix + 1, iy + 1, iz]
    c001 = grid[ix, iy, iz + 1]
    c101 = grid[ix + 1, iy, iz + 1]
    c011 = grid[ix, iy + 1, iz + 1]
    c111 = grid[ix + 1, iy + 1, iz + 1]

    c00 = c000 * omx + c100 * tx
    c10 = c010 * omx + c110 * tx
    c01 = c001 * omx + c101 * tx
    c11 = c011 * omx + c111 * tx
    c0 = c00 * omy + c10 * ty
    c1 = c01 * omy + c11 * ty
    dist = c0 * omz + c1 * tz

    gx = (
        ((c100 - c000) * omy + (c110 - c010) * ty) * omz
        + ((c101 - c001) * omy + (c111 - c011) * ty) * tz
    ) / spacing[0]
    gy = ((c10 - c00) * omz + (c11 - c01) * tz) / spacing[1]
    gz = (c1 - c0) / spacing[2]
    return dist, jnp.stack((gx, gy, gz), axis=-1)


def _generate_simplices(
    count: int,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    seed: int,
) -> tuple[Array, Array, Array, Array]:
    rng = np.random.default_rng(seed)
    centers = rng.uniform(0.75 * lower, 0.75 * upper, size=(count, 3)).astype(np.float64)
    scale = 0.14
    v0 = centers + rng.uniform(-scale, scale, size=(count, 3)).astype(np.float64)
    v1 = centers + rng.uniform(-scale, scale, size=(count, 3)).astype(np.float64)
    v2 = centers + rng.uniform(-scale, scale, size=(count, 3)).astype(np.float64)
    v3 = centers + rng.uniform(-scale, scale, size=(count, 3)).astype(np.float64)
    return (
        jnp.asarray(v0, dtype=jnp.float64),
        jnp.asarray(v1, dtype=jnp.float64),
        jnp.asarray(v2, dtype=jnp.float64),
        jnp.asarray(v3, dtype=jnp.float64),
    )


def _benchmark_resolution(
    geometry: CompiledGeometry,
    coarse_n: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    lower = np.asarray((-1.25, -1.25, -0.55), dtype=np.float64)
    upper = np.asarray((1.25, 1.25, 0.55), dtype=np.float64)
    fine_cells = coarse_n * config.subgrid_size

    rng = np.random.default_rng(42 + coarse_n)
    query_pts = jnp.asarray(
        rng.uniform(lower * 0.92, upper * 0.92, size=(config.query_count, 3)),
        dtype=jnp.float64,
    )
    exact_dist = np.asarray(
        jax.jit(lambda p: geometry.signed_distance(p))(query_pts),
        dtype=np.float64,
    )
    near_mask = np.abs(exact_dist) <= 0.12

    (dense_grid, dense_lower, dense_spacing), dense_build_s = measure_host(
        lambda: _build_dense_float32_sdf(
            geometry,
            fine_cells=fine_cells,
            lower=lower,
            upper=upper,
        )
    )
    dense_bytes = logical_array_bytes(dense_grid)
    (dense_dist, _dense_grad), dense_query_record = _measure_compiled_phase(
        "dense_float32_trilinear_query",
        _sample_dense_trilinear,
        (dense_grid, dense_lower, dense_spacing, query_pts),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=config.query_count,
    )
    dense_near_err = float(
        np.max(
            np.abs(
                np.asarray(dense_dist, dtype=np.float64)[near_mask]
                - exact_dist[near_mask]
            )
        )
    )

    v0, v1, v2, v3 = _generate_simplices(
        config.simplex_count,
        lower=lower,
        upper=upper,
        seed=900 + coarse_n,
    )
    narrow_policy = SDFNarrowphasePolicy(
        contact_distance=0.05,
        triangle_refinement_levels=1,
        triangle_max_candidates=4,
        pgd_iterations=16,
    )

    quant_records: dict[str, Any] = {}
    quant_target = (
        SDFSubgridQuantization.__value__
        if isinstance(SDFSubgridQuantization, TypeAliasType)
        else SDFSubgridQuantization
    )
    quantizations: tuple[SDFSubgridQuantization, ...] = get_args(quant_target)
    if not quantizations:
        raise RuntimeError("SDFSubgridQuantization must declare literal options.")
    for quant in quantizations:
        plan = QuantizedSubgridSDFPlan(
            coarse_dims=(coarse_n, coarse_n, coarse_n),
            subgrid_size=config.subgrid_size,
            quantization=quant,
            narrow_band_relative=0.08,
            linearity_tolerance=1.0e-5,
            lower_bound=lower,
            upper_bound=upper,
        )
        sdf, build_s = measure_host(
            lambda p=plan: build_quantized_subgrid_sdf(geometry, p)
        )
        sdf_bytes = logical_array_bytes(sdf)
        contact_geom = SubgridSDFContactGeometry(sdf)

        def _query_fn(
            args: tuple[PreparedQuantizedSubgridSDF, Array],
        ) -> tuple[Array, Array]:
            s_obj, pts = args
            out = sample_quantized_subgrid_sdf(s_obj, pts)
            return out.distance, out.used_subgrid

        (q_dist, q_used_sg), q_record = _measure_compiled_phase(
            f"sample_quantized_subgrid_sdf_{quant}",
            _query_fn,
            (sdf, query_pts),
            warmup=config.warmup,
            repeats=config.repeats,
            work_items=config.query_count,
        )

        def _tri_fn(
            args: tuple[SubgridSDFContactGeometry, Array, Array, Array],
        ) -> tuple[Array, Array, Array]:
            g_obj, a, b, c = args
            out = triangle_sdf_contact(g_obj, a, b, c, policy=narrow_policy)
            return out.signed_distance, out.active, out.culled

        (_tri_dist, tri_active, tri_culled), tri_record = _measure_compiled_phase(
            f"triangle_sdf_contact_{quant}",
            _tri_fn,
            (contact_geom, v0, v1, v2),
            warmup=config.warmup,
            repeats=config.repeats,
            work_items=config.simplex_count,
        )

        def _tet_fn(
            args: tuple[SubgridSDFContactGeometry, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array]:
            g_obj, a, b, c, d = args
            out = tetrahedron_sdf_contact(g_obj, a, b, c, d, policy=narrow_policy)
            return out.signed_distance, out.active, out.culled

        (_tet_dist, tet_active, tet_culled), tet_record = _measure_compiled_phase(
            f"tetrahedron_sdf_contact_{quant}",
            _tet_fn,
            (contact_geom, v0, v1, v2, v3),
            warmup=config.warmup,
            repeats=config.repeats,
            work_items=config.simplex_count,
        )

        near_err = float(
            np.max(
                np.abs(
                    np.asarray(q_dist, dtype=np.float64)[near_mask]
                    - exact_dist[near_mask]
                )
            )
        )
        quant_records[quant] = {
            "host_build_seconds": build_s,
            "logical_bytes": sdf_bytes,
            "dense_to_quantized_bytes_ratio": float(dense_bytes)
            / float(max(sdf_bytes, 1)),
            "evidence_compression_ratio": sdf.evidence.compression_ratio,
            "coarse_cells": sdf.evidence.coarse_cells,
            "active_blocks": sdf.evidence.active_blocks,
            "pruned_outside_band_blocks": sdf.evidence.pruned_outside_band_blocks,
            "pruned_linear_blocks": sdf.evidence.pruned_linear_blocks,
            "quantization_error_bound": sdf.quantization_error_bound,
            "near_surface_max_error": near_err,
            "subgrid_hit_fraction": float(
                np.mean(np.asarray(q_used_sg, dtype=np.float64))
            ),
            "triangle_active_count": int(np.sum(np.asarray(tri_active, dtype=np.int32))),
            "triangle_culled_count": int(np.sum(np.asarray(tri_culled, dtype=np.int32))),
            "tetrahedron_active_count": int(
                np.sum(np.asarray(tet_active, dtype=np.int32))
            ),
            "tetrahedron_culled_count": int(
                np.sum(np.asarray(tet_culled, dtype=np.int32))
            ),
            "phases": {
                "sample_quantized_subgrid_sdf": q_record,
                "triangle_sdf_contact": tri_record,
                "tetrahedron_sdf_contact": tet_record,
            },
        }

    return {
        "coarse_dims": [coarse_n, coarse_n, coarse_n],
        "subgrid_size": config.subgrid_size,
        "effective_fine_cells": [fine_cells, fine_cells, fine_cells],
        "dense_float32_baseline": {
            "host_build_seconds": dense_build_s,
            "logical_bytes": dense_bytes,
            "near_surface_max_error": dense_near_err,
            "query": dense_query_record,
        },
        "quantized_subgrid": quant_records,
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke configuration (coarse=6, S=6).",
    )
    parser.add_argument("--coarse-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--subgrid-size", type=int, default=6)
    parser.add_argument("--query-count", type=int, default=None)
    parser.add_argument("--simplex-count", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    coarse_sizes = (
        ((6,) if args.smoke else (8, 12))
        if args.coarse_sizes is None
        else tuple(args.coarse_sizes)
    )
    query_count = (
        (2048 if args.smoke else 32768) if args.query_count is None else args.query_count
    )
    simplex_count = (
        (64 if args.smoke else 512) if args.simplex_count is None else args.simplex_count
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not coarse_sizes or any(c < 2 for c in coarse_sizes):
        raise ValueError("coarse_sizes must contain integers >= 2.")
    if args.subgrid_size < 2 or query_count < 1 or simplex_count < 1:
        raise ValueError(
            "subgrid_size >= 2, query_count >= 1, and simplex_count >= 1 required."
        )
    if args.warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1.")
    return BenchmarkConfig(
        coarse_sizes=coarse_sizes,
        subgrid_size=args.subgrid_size,
        query_count=query_count,
        simplex_count=simplex_count,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    geometry = Torus((0.0, 0.0, 0.0), 0.30, 0.75).compile()
    records = [
        _benchmark_resolution(geometry, coarse_n, config)
        for coarse_n in config.coarse_sizes
    ]
    return {
        "benchmark": "sdf_subgrid_narrowphase",
        "smoke": config.smoke,
        "environment": capture_environment().to_dict(),
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    config = _parse_args(argv)
    payload = run_benchmark(config)
    if config.output_json is not None:
        write_json_atomic(config.output_json, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
