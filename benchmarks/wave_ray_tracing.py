#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for oriented-triangle wave ray tracing.

Compares available execution routes across mesh triangle counts and ray batch sizes:

1. ``jax-bvh-while-loop``: JIT-compiled JAX ``while_loop`` BVH traversal via
   :func:`phydrax.geometry.intersect_triangle_rays`.
2. ``jax-exhaustive``: JIT-compiled JAX exhaustive Möller–Trumbore baseline.
3. ``native-meshcore-host``: Layer-0 native ``meshcore`` host BVH ray query
   dispatched automatically by :func:`phydrax.geometry.intersect_triangle_rays`
   on concrete binary64 inputs.
4. ``native-cuda``: compiled device-side BVH traversal with JAX hit refinement.

Separates host BVH preparation, JAX lowering, XLA compilation, warmed steady-state
execution, compiler memory/cost analysis, logical retained bytes, and cross-route
numerical parity diagnostics.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._memory import fitted_scaling_exponent, host_allocation_peak
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax._cuda_native import cuda_component_status
from phydrax._execution_device import device_platform
from phydrax._meshcore import meshcore_available
from phydrax.geometry import (
    intersect_triangle_rays,
    prepare_triangle_ray_query,
    PreparedTriangleRayQuery,
    TriangleRayIntersectionResult,
    TriangleRayQueryPlan,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the wave ray-tracing benchmark."""

    grid_sizes: tuple[int, ...]
    ray_counts: tuple[int, ...]
    leaf_size: int
    traversal_stack_capacity: int
    max_exhaustive_pairs: int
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
        "estimated_device_memory_bytes": evidence.estimated_device_memory_bytes,
        "unavailable_reason": evidence.unavailable_reason,
    }


def _measure_compiled_route(
    route: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
    ray_count: int,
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
    rays_per_s = None if median_s is None or median_s <= 0.0 else ray_count / median_s
    record: dict[str, Any] = {
        "route": route,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "rays_per_second": rays_per_s,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _corrugated_surface_mesh(
    grid_size: int,
    /,
    *,
    extent: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic nondegenerate 2*G*G-triangle surface mesh."""
    xs = np.linspace(0.0, extent, grid_size + 1, dtype=np.float64)
    ys = np.linspace(0.0, extent, grid_size + 1, dtype=np.float64)
    xv, yv = np.meshgrid(xs, ys, indexing="ij")
    zv = 0.25 * np.sin(np.pi * xv / extent) * np.cos(np.pi * yv / extent)
    vertices = np.stack((xv, yv, zv), axis=-1).reshape((-1, 3))

    row_stride = grid_size + 1
    ii, jj = np.meshgrid(
        np.arange(grid_size, dtype=np.int32),
        np.arange(grid_size, dtype=np.int32),
        indexing="ij",
    )
    v00 = ii * row_stride + jj
    v10 = (ii + 1) * row_stride + jj
    v01 = ii * row_stride + (jj + 1)
    v11 = (ii + 1) * row_stride + (jj + 1)
    tri_a = np.stack((v00, v10, v11), axis=-1).reshape((-1, 3))
    tri_b = np.stack((v00, v11, v01), axis=-1).reshape((-1, 3))
    triangles = np.concatenate((tri_a, tri_b), axis=0).astype(np.int32, copy=False)
    entity_ids = np.zeros((triangles.shape[0],), dtype=np.int32)
    return vertices, triangles, entity_ids


def _ray_batch(
    ray_count: int,
    seed: int,
    /,
    *,
    extent: float = 10.0,
) -> tuple[Array, Array]:
    """Generate deterministic rays illuminating the corrugated reflector mesh."""
    rng = np.random.default_rng(seed)
    margin = 0.05 * extent
    orig_xy = rng.uniform(margin, extent - margin, size=(ray_count, 2))
    orig_z = np.full((ray_count, 1), 4.0, dtype=np.float64)
    origins = np.concatenate((orig_xy, orig_z), axis=-1)

    target_xy = np.clip(
        orig_xy + rng.normal(0.0, 0.2 * extent, size=(ray_count, 2)),
        margin,
        extent - margin,
    )
    target_z = np.zeros((ray_count, 1), dtype=np.float64)
    targets = np.concatenate((target_xy, target_z), axis=-1)
    directions = targets - origins
    return (
        jnp.asarray(origins, dtype=jnp.float64),
        jnp.asarray(directions, dtype=jnp.float64),
    )


def _ray_diagnostics(result: TriangleRayIntersectionResult) -> dict[str, Any]:
    successful = np.asarray(result.successful, dtype=np.bool_)
    distances = np.asarray(result.intersection.distances, dtype=np.float64)
    steps = np.asarray(result.traversal_steps, dtype=np.int32)
    tests = np.asarray(result.triangle_tests, dtype=np.int32)
    hit_distances = distances[successful]
    return {
        "ray_count": int(successful.shape[0]),
        "hit_count": int(np.sum(successful)),
        "hit_fraction": float(np.mean(successful)),
        "all_hits_finite": bool(np.all(np.isfinite(hit_distances))),
        "mean_traversal_steps": float(np.mean(steps)),
        "max_traversal_steps": int(np.max(steps)),
        "mean_triangle_tests": float(np.mean(tests)),
        "max_triangle_tests": int(np.max(tests)),
    }


def _parity_record(
    candidate: TriangleRayIntersectionResult,
    reference: TriangleRayIntersectionResult,
) -> dict[str, Any]:
    cand_status = np.asarray(candidate.status, dtype=np.int32)
    ref_status = np.asarray(reference.status, dtype=np.int32)
    status_exact = bool(np.array_equal(cand_status, ref_status))
    both_hit = np.asarray(candidate.successful, dtype=np.bool_) & np.asarray(
        reference.successful, dtype=np.bool_
    )
    if np.any(both_hit):
        cand_d = np.asarray(candidate.intersection.distances, dtype=np.float64)[both_hit]
        ref_d = np.asarray(reference.intersection.distances, dtype=np.float64)[both_hit]
        max_abs_diff = float(np.max(np.abs(cand_d - ref_d)))
    else:
        max_abs_diff = 0.0
    return {
        "status_exact_match": status_exact,
        "max_distance_abs_diff": max_abs_diff,
    }


def _benchmark_mesh(
    grid_size: int,
    config: BenchmarkConfig,
    *,
    native_available: bool,
    cuda_refusal: str | None,
) -> list[dict[str, Any]]:
    vertices, triangles, entity_ids = _corrugated_surface_mesh(grid_size)
    triangle_count = triangles.shape[0]
    vertex_count = vertices.shape[0]

    bvh_plan = TriangleRayQueryPlan(
        vertices,
        triangles,
        entity_ids=entity_ids,
        leaf_size=config.leaf_size,
        traversal_stack_capacity=config.traversal_stack_capacity,
        acceleration="bvh",
    )
    (prepared_bvh, bvh_prepare_peak_bytes), bvh_prepare_seconds = measure_host(
        lambda: host_allocation_peak(lambda: prepare_triangle_ray_query(bvh_plan))
    )

    exh_plan = TriangleRayQueryPlan(
        vertices,
        triangles,
        entity_ids=entity_ids,
        leaf_size=config.leaf_size,
        traversal_stack_capacity=config.traversal_stack_capacity,
        acceleration="exhaustive",
    )
    prepared_exh, exh_prepare_seconds = measure_host(
        lambda: prepare_triangle_ray_query(exh_plan)
    )
    cuda_plan = None
    cuda_prepare_seconds = None
    if cuda_refusal is None:
        cuda_plan, cuda_prepare_seconds = measure_host(
            lambda: prepare_triangle_ray_query(
                TriangleRayQueryPlan(
                    vertices,
                    triangles,
                    entity_ids=entity_ids,
                    leaf_size=config.leaf_size,
                    traversal_stack_capacity=config.traversal_stack_capacity,
                    acceleration="native-cuda",
                )
            )
        )

    def _run_query(
        args: tuple[PreparedTriangleRayQuery, Array, Array],
    ) -> TriangleRayIntersectionResult:
        prep, orig, direc = args
        return intersect_triangle_rays(prep, orig, direc)

    records: list[dict[str, Any]] = []
    for ray_count in config.ray_counts:
        origins, directions = _ray_batch(
            ray_count, config.seed + 1009 * grid_size + ray_count
        )

        # 1. Compiled JAX while_loop BVH route (traced inputs force JAX traversal).
        bvh_result, bvh_route = _measure_compiled_route(
            "jax-bvh-while-loop",
            _run_query,
            (prepared_bvh, origins, directions),
            warmup=config.warmup,
            repeats=config.repeats,
            ray_count=ray_count,
        )
        bvh_route["diagnostics"] = _ray_diagnostics(bvh_result)

        # 2. Compiled JAX exhaustive baseline (guarded for very large pair counts).
        exh_result: TriangleRayIntersectionResult | None = None
        exh_route: dict[str, Any]
        exh_med_ms: float | None = None
        pair_count = triangle_count * ray_count
        if pair_count <= config.max_exhaustive_pairs:
            exh_result, exh_route = _measure_compiled_route(
                "jax-exhaustive",
                _run_query,
                (prepared_exh, origins, directions),
                warmup=config.warmup,
                repeats=config.repeats,
                ray_count=ray_count,
            )
            exh_route["diagnostics"] = _ray_diagnostics(exh_result)
            exh_med_ms = exh_route["execution"]["median_ms"]
        else:
            exh_route = {
                "route": "jax-exhaustive",
                "skipped": True,
                "skipped_reason": (
                    f"triangle_count * ray_count = {pair_count} exceeds "
                    f"max_exhaustive_pairs = {config.max_exhaustive_pairs}"
                ),
            }

        # 3. Layer-0 native meshcore host BVH ray query (concrete float64 dispatch).
        native_result: TriangleRayIntersectionResult | None = None
        native_route: dict[str, Any]
        nat_med_ms: float | None = None
        if native_available and origins.dtype == jnp.dtype(jnp.float64):
            native_result, native_exec = measure_repeated(
                lambda: intersect_triangle_rays(prepared_bvh, origins, directions),
                warmup=config.warmup,
                repeats=config.repeats,
            )
            _, native_host_peak_bytes = host_allocation_peak(
                lambda: intersect_triangle_rays(prepared_bvh, origins, directions)
            )
            native_median_s = native_exec.median_seconds
            native_rays_per_s = (
                None
                if native_median_s is None or native_median_s <= 0.0
                else ray_count / native_median_s
            )
            native_exec_ms = native_exec.to_milliseconds_dict()
            nat_med_ms = native_exec_ms["median_ms"]
            native_route = {
                "route": "native-meshcore-host",
                "available": True,
                "execution": native_exec_ms,
                "rays_per_second": native_rays_per_s,
                "host_allocation_peak_bytes": native_host_peak_bytes,
                "input_logical_bytes": logical_array_bytes((origins, directions)),
                "output_logical_bytes": logical_array_bytes(native_result),
                "diagnostics": _ray_diagnostics(native_result),
            }
        else:
            native_route = {
                "route": "native-meshcore-host",
                "available": False,
                "unavailable_reason": (
                    "phydrax-meshcore library unavailable"
                    if not native_available
                    else "native host ray query requires float64 (x64) precision"
                ),
            }

        parity: dict[str, Any] = {}
        cuda_route: dict[str, Any]
        if cuda_plan is None:
            cuda_route = {
                "route": "native-cuda",
                "available": False,
                "unavailable_reason": cuda_refusal,
            }
        else:
            result, cuda_route = _measure_compiled_route(
                "native-cuda",
                _run_query,
                (cuda_plan, origins, directions),
                warmup=config.warmup,
                repeats=config.repeats,
                ray_count=ray_count,
            )
            cuda_route["available"] = True
            cuda_route["diagnostics"] = _ray_diagnostics(result)
            parity["native_cuda_vs_jax_bvh"] = _parity_record(result, bvh_result)
            if exh_result is not None:
                parity["native_cuda_vs_exhaustive"] = _parity_record(result, exh_result)
        if exh_result is not None:
            parity["jax_bvh_vs_exhaustive"] = _parity_record(bvh_result, exh_result)
            if native_result is not None:
                parity["native_meshcore_vs_exhaustive"] = _parity_record(
                    native_result, exh_result
                )
        if native_result is not None:
            parity["jax_bvh_vs_native_meshcore"] = _parity_record(
                bvh_result, native_result
            )

        bvh_med_ms: float | None = bvh_route["execution"]["median_ms"]
        speedups = {
            "jax_bvh_over_exhaustive": (
                None
                if exh_med_ms is None or bvh_med_ms is None or bvh_med_ms <= 0.0
                else exh_med_ms / bvh_med_ms
            ),
            "native_meshcore_over_jax_bvh": (
                None
                if nat_med_ms is None or bvh_med_ms is None or nat_med_ms <= 0.0
                else bvh_med_ms / nat_med_ms
            ),
            "native_meshcore_over_exhaustive": (
                None
                if nat_med_ms is None or exh_med_ms is None or nat_med_ms <= 0.0
                else exh_med_ms / nat_med_ms
            ),
        }

        records.append(
            {
                "grid_size": grid_size,
                "vertex_count": vertex_count,
                "triangle_count": triangle_count,
                "ray_count": ray_count,
                "leaf_size": config.leaf_size,
                "bvh_node_count": prepared_bvh.node_count,
                "bvh_required_stack_capacity": prepared_bvh.required_stack_capacity,
                "bvh_storage_bytes": prepared_bvh.storage_bytes,
                "prepared_logical_bytes": logical_array_bytes(prepared_bvh),
                "host_prepare_bvh_seconds": bvh_prepare_seconds,
                "host_prepare_bvh_peak_bytes": bvh_prepare_peak_bytes,
                "host_prepare_exhaustive_seconds": exh_prepare_seconds,
                "host_prepare_native_cuda_seconds": cuda_prepare_seconds,
                "bvh_plan_id": bvh_plan.plan_id,
                "routes": {
                    "jax_bvh_while_loop": bvh_route,
                    "jax_exhaustive": exh_route,
                    "native_meshcore_host": native_route,
                    "native_cuda": cuda_route,
                },
                "speedups": speedups,
                "parity": parity,
            }
        )
    return records


def _capacity_scaling_summary(
    records: list[dict[str, Any]],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if len(config.grid_sizes) >= 2:
        largest_rays = max(config.ray_counts)
        slice_tri = sorted(
            (r for r in records if r["ray_count"] == largest_rays),
            key=lambda item: int(item["triangle_count"]),
        )
        tri_counts = [int(r["triangle_count"]) for r in slice_tri]
        bvh_temps = [
            r["routes"]["jax_bvh_while_loop"]["compiler"]["temporary_bytes"]
            for r in slice_tri
        ]
        exh_temps = [
            r["routes"]["jax_exhaustive"]["compiler"]["temporary_bytes"]
            for r in slice_tri
            if "compiler" in r["routes"]["jax_exhaustive"]
        ]
        summary["at_ray_count"] = largest_rays
        summary["triangle_counts"] = tri_counts
        if all(isinstance(v, int) and v > 0 for v in bvh_temps):
            summary["jax_bvh_temp_bytes_exponent_vs_triangles"] = fitted_scaling_exponent(
                tri_counts, [int(v) for v in bvh_temps]
            )
        if len(exh_temps) == len(tri_counts) and all(
            isinstance(v, int) and v > 0 for v in exh_temps
        ):
            summary["jax_exhaustive_temp_bytes_exponent_vs_triangles"] = (
                fitted_scaling_exponent(tri_counts, [int(v) for v in exh_temps])
            )
    return summary


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal single-capacity smoke sweep (grid=4 -> 32 tris, 64 rays).",
    )
    parser.add_argument(
        "--grid-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Mesh grid sizes G (producing 2*G*G triangles; default: 4 for --smoke, else 8 16 32).",
    )
    parser.add_argument(
        "--ray-counts",
        type=int,
        nargs="+",
        default=None,
        help="Ray batch sizes (default: 64 for --smoke, else 256 1024 4096).",
    )
    parser.add_argument("--leaf-size", type=int, default=8)
    parser.add_argument("--stack-capacity", type=int, default=64)
    parser.add_argument("--max-exhaustive-pairs", type=int, default=16_000_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    grid_sizes = (
        ((4,) if args.smoke else (8, 16, 32))
        if args.grid_sizes is None
        else tuple(args.grid_sizes)
    )
    ray_counts = (
        ((64,) if args.smoke else (256, 1024, 4096))
        if args.ray_counts is None
        else tuple(args.ray_counts)
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not grid_sizes or any(g < 1 for g in grid_sizes):
        raise ValueError("grid_sizes must contain positive integers.")
    if not ray_counts or any(n < 1 for n in ray_counts):
        raise ValueError("ray_counts must contain positive integers.")
    if (
        args.leaf_size < 1
        or args.stack_capacity < 1
        or args.max_exhaustive_pairs < 1
        or args.warmup < 0
        or repeats < 1
    ):
        raise ValueError(
            "leaf_size, stack_capacity, max_exhaustive_pairs, repeats >= 1 and warmup >= 0 required."
        )
    return BenchmarkConfig(
        grid_sizes=grid_sizes,
        ray_counts=ray_counts,
        leaf_size=args.leaf_size,
        traversal_stack_capacity=args.stack_capacity,
        max_exhaustive_pairs=args.max_exhaustive_pairs,
        seed=args.seed,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    native_available = bool(meshcore_available())
    cuda_refusal: str | None = "CUDA is not the active JAX backend"
    if device_platform(jax.local_devices()[0]) == "cuda":
        available, reason, _, _ = cuda_component_status("ray_trace")
        cuda_refusal = None if available else reason
    records: list[dict[str, Any]] = []
    for grid_size in config.grid_sizes:
        records.extend(
            _benchmark_mesh(
                grid_size,
                config,
                native_available=native_available,
                cuda_refusal=cuda_refusal,
            )
        )
    return {
        "benchmark": "wave_ray_tracing",
        "smoke": config.smoke,
        "native_meshcore_available": native_available,
        "environment": capture_environment().to_dict(),
        "configuration": {
            "grid_sizes": list(config.grid_sizes),
            "ray_counts": list(config.ray_counts),
            "leaf_size": config.leaf_size,
            "traversal_stack_capacity": config.traversal_stack_capacity,
            "max_exhaustive_pairs": config.max_exhaustive_pairs,
            "warmup": config.warmup,
            "repeats": config.repeats,
        },
        "capacity_scaling": _capacity_scaling_summary(records, config),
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
