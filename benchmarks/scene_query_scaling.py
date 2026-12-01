#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for unified pure-JAX scene queries.

Measures host BVH preparation, JAX lowering, XLA compilation, and warmed
steady-state execution across scene shape counts for ``PreparedSceneQuery``:

1. ``raycast`` (``mode="closest-block"``) across mixed static and dynamic shapes.
2. ``sweep`` (local-range convex-core sweep).
3. ``sweep`` with ``1e6 m`` long-range origin-offset AABB clipping.
4. ``overlap`` multi-touch sphere probes.
"""

from __future__ import annotations

import argparse
import json
import math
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
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.geometry import (
    ConvexCoreParameters,
    prepare_scene_query,
    PreparedSceneQuery,
    SceneQueryPlan,
    SceneShapeEntry,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the scene-query scaling benchmark."""

    shape_counts: tuple[int, ...]
    query_count: int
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
        "queries_per_second": throughput,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _build_scene_entries_and_poses(
    shape_count: int,
) -> tuple[tuple[SceneShapeEntry, ...], Array, np.ndarray]:
    side = max(1, math.ceil(shape_count ** (1.0 / 3.0)))
    spacing = 2.5
    prototypes = (
        ConvexCoreParameters.box((0.45, 0.45, 0.45), margin=0.05),
        ConvexCoreParameters.point(margin=0.45),
        ConvexCoreParameters.segment(half_length=0.35, margin=0.20),
        ConvexCoreParameters.cylinder(radius=0.35, half_height=0.40, margin=0.05),
    )
    centers = np.empty((shape_count, 3), dtype=np.float64)
    poses = np.zeros((shape_count, 7), dtype=np.float64)
    poses[:, 3] = 1.0  # unit identity quaternion (w, x, y, z)
    entries: list[SceneShapeEntry] = []
    for idx in range(shape_count):
        ix = idx % side
        iy = (idx // side) % side
        iz = idx // (side * side)
        cx = (ix - 0.5 * (side - 1)) * spacing
        cy = (iy - 0.5 * (side - 1)) * spacing
        cz = (iz - 0.5 * (side - 1)) * spacing
        centers[idx] = (cx, cy, cz)
        poses[idx, :3] = (cx, cy, cz)
        entries.append(
            SceneShapeEntry.from_convex_core(
                prototypes[idx % len(prototypes)],
                actor_index=idx,
                shape_id=idx + 1,
                is_static=(idx % 4 != 0),
            )
        )
    return tuple(entries), jnp.asarray(poses, dtype=jnp.float64), centers


def _build_query_batches(
    centers: np.ndarray,
    query_count: int,
    *,
    seed: int,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    rng = np.random.default_rng(seed)
    n_shapes = centers.shape[0]
    targets = centers[rng.integers(0, n_shapes, size=(query_count,))]
    jitter = rng.uniform(-0.15, 0.15, size=(query_count, 3)).astype(np.float64)
    aim = targets + jitter

    scene_extent = float(np.max(np.abs(centers))) + 4.0
    local_orig = np.column_stack(
        (
            np.full((query_count,), -scene_extent - 5.0, dtype=np.float64),
            aim[:, 1],
            aim[:, 2],
        )
    )
    local_dir = np.tile(np.asarray((1.0, 0.0, 0.0), dtype=np.float64), (query_count, 1))
    local_max_d = np.full((query_count,), 2.0 * scene_extent + 15.0, dtype=np.float64)

    local_start_poses = np.zeros((query_count, 7), dtype=np.float64)
    local_start_poses[:, :3] = local_orig
    local_start_poses[:, 3] = 1.0

    far_distance = 1.0e6
    far_start_poses = np.zeros((query_count, 7), dtype=np.float64)
    far_start_poses[:, 0] = -far_distance
    far_start_poses[:, 1] = aim[:, 1]
    far_start_poses[:, 2] = aim[:, 2]
    far_start_poses[:, 3] = 1.0
    far_max_d = np.full(
        (query_count,), far_distance + scene_extent + 10.0, dtype=np.float64
    )

    overlap_poses = np.zeros((query_count, 7), dtype=np.float64)
    overlap_poses[:, :3] = targets + rng.uniform(-0.35, 0.35, size=(query_count, 3))
    overlap_poses[:, 3] = 1.0

    return (
        jnp.asarray(local_orig, dtype=jnp.float64),
        jnp.asarray(local_dir, dtype=jnp.float64),
        jnp.asarray(local_max_d, dtype=jnp.float64),
        jnp.asarray(local_start_poses, dtype=jnp.float64),
        jnp.asarray(far_start_poses, dtype=jnp.float64),
        jnp.asarray(far_max_d, dtype=jnp.float64),
        jnp.asarray(overlap_poses, dtype=jnp.float64),
        jnp.asarray(aim[:, 0] + far_distance, dtype=jnp.float64),
    )


def _benchmark_scene_scale(
    shape_count: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    entries, poses, centers = _build_scene_entries_and_poses(shape_count)
    scene, prepare_seconds = measure_host(
        lambda: prepare_scene_query(
            SceneQueryPlan(
                entries,
                initial_poses=poses,
                max_touches=4,
                traversal_stack_capacity=64,
            )
        )
    )
    (
        ray_orig,
        ray_dir,
        ray_max_d,
        local_sweep_poses,
        far_sweep_poses,
        far_max_d,
        overlap_poses,
        _expected_far,
    ) = _build_query_batches(centers, config.query_count, seed=300 + shape_count)
    swept_sphere = ConvexCoreParameters.point(margin=0.25)
    probe_sphere = ConvexCoreParameters.point(margin=0.40)

    def _raycast(
        args: tuple[PreparedSceneQuery, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        sc, orig, dirs, max_d, p = args
        res = sc.raycast(orig, dirs, max_d, p, mode="closest-block")
        return res.hit, res.distance, res.stack_overflow

    (ray_hit, ray_dist, ray_sov), ray_record = _measure_compiled_phase(
        "raycast",
        _raycast,
        (scene, ray_orig, ray_dir, ray_max_d, poses),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=config.query_count,
    )

    def _sweep(
        args: tuple[
            PreparedSceneQuery,
            ConvexCoreParameters,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array, Array]:
        sc, core, start_p, dirs, max_d, p = args
        res = sc.sweep(core, start_p, dirs, max_d, p, mode="closest-block")
        return res.hit, res.distance, res.stack_overflow

    (sw_hit, sw_dist, sw_sov), sw_local_record = _measure_compiled_phase(
        "sweep_local",
        _sweep,
        (scene, swept_sphere, local_sweep_poses, ray_dir, ray_max_d, poses),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=config.query_count,
    )
    (far_hit, far_dist, far_sov), sw_far_record = _measure_compiled_phase(
        "sweep_long_range_1e6m",
        _sweep,
        (scene, swept_sphere, far_sweep_poses, ray_dir, far_max_d, poses),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=config.query_count,
    )

    def _overlap(
        args: tuple[PreparedSceneQuery, ConvexCoreParameters, Array, Array],
    ) -> tuple[Array, Array, Array]:
        sc, core, q_poses, p = args
        res = sc.overlap(core, q_poses, p)
        return res.overlaps, res.touch_count, res.stack_overflow

    (ov_hit, ov_counts, ov_sov), ov_record = _measure_compiled_phase(
        "overlap",
        _overlap,
        (scene, probe_sphere, overlap_poses, poses),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=config.query_count,
    )

    ray_hit_arr = np.asarray(ray_hit, dtype=np.bool_)
    far_hit_arr = np.asarray(far_hit, dtype=np.bool_)
    return {
        "shape_count": shape_count,
        "query_count": config.query_count,
        "host_prepare_seconds": prepare_seconds,
        "scene_logical_bytes": logical_array_bytes(scene),
        "phases": {
            "raycast": ray_record,
            "sweep_local": sw_local_record,
            "sweep_long_range_1e6m": sw_far_record,
            "overlap": ov_record,
        },
        "diagnostics": {
            "raycast_hit_fraction": float(np.mean(ray_hit_arr.astype(np.float64))),
            "raycast_mean_hit_distance": (
                float(np.mean(np.asarray(ray_dist, dtype=np.float64)[ray_hit_arr]))
                if np.any(ray_hit_arr)
                else 0.0
            ),
            "raycast_stack_overflows": int(np.sum(np.asarray(ray_sov, dtype=np.int32))),
            "sweep_local_hit_fraction": float(
                np.mean(np.asarray(sw_hit, dtype=np.float64))
            ),
            "sweep_local_stack_overflows": int(
                np.sum(np.asarray(sw_sov, dtype=np.int32))
            ),
            "sweep_long_range_hit_fraction": float(
                np.mean(far_hit_arr.astype(np.float64))
            ),
            "sweep_long_range_mean_hit_distance": (
                float(np.mean(np.asarray(far_dist, dtype=np.float64)[far_hit_arr]))
                if np.any(far_hit_arr)
                else 0.0
            ),
            "sweep_long_range_stack_overflows": int(
                np.sum(np.asarray(far_sov, dtype=np.int32))
            ),
            "overlap_hit_fraction": float(np.mean(np.asarray(ov_hit, dtype=np.float64))),
            "overlap_mean_touches": float(
                np.mean(np.asarray(ov_counts, dtype=np.float64))
            ),
            "overlap_stack_overflows": int(np.sum(np.asarray(ov_sov, dtype=np.int32))),
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke configuration (N=16 shapes, Q=32 queries).",
    )
    parser.add_argument(
        "--shape-counts",
        type=int,
        nargs="+",
        default=None,
        help="Scene shape counts (default: 16 for --smoke, else 100 1000 10000).",
    )
    parser.add_argument("--query-count", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    counts = (
        ((16,) if args.smoke else (100, 1000, 10000))
        if args.shape_counts is None
        else tuple(args.shape_counts)
    )
    query_count = (
        (32 if args.smoke else 256) if args.query_count is None else args.query_count
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not counts or any(c < 1 for c in counts):
        raise ValueError("shape_counts must contain positive integers.")
    if query_count < 1 or args.warmup < 0 or repeats < 1:
        raise ValueError("query_count >= 1, warmup >= 0, and repeats >= 1 required.")
    return BenchmarkConfig(
        shape_counts=counts,
        query_count=query_count,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records = [
        _benchmark_scene_scale(shape_count, config) for shape_count in config.shape_counts
    ]
    return {
        "benchmark": "scene_query_scaling",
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
