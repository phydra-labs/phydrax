#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated benchmark for Yu-Turk particle anisotropy and isosurface extraction.

Sweeps particle counts and measures host preparation, JAX lowering, XLA
compilation, and warmed steady-state execution for:

1. ``YuTurkAnisotropyPlan.evaluate`` (anisotropic neighborhood covariance +
   Laplacian position smoothing).
2. ``PreparedSparseIsosurfaceExtraction.extract_from_particles`` across both
   ``"marching-cubes"`` and ``"dual-contouring"`` algorithms with Taubin
   non-shrinking surface smoothing and area-weighted vertex normals.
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
from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.particle import (
    IsosurfaceAlgorithm,
    PreparedSparseIsosurfaceExtraction,
    SparseIsosurfaceExtractionPlan,
    YuTurkAnisotropyPlan,
    YuTurkAnisotropyState,
)
from phydrax.discretization.spatial import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for particle isosurface extraction."""

    particle_counts: tuple[int, ...]
    grid_n: int
    block_n: int
    smoothing_iterations: int
    vertex_capacity: int
    triangle_capacity: int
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
    particle_count: int,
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
    particles_per_s = (
        None if median_s is None or median_s <= 0.0 else particle_count / median_s
    )
    record: dict[str, Any] = {
        "phase": name,
        "particle_count": particle_count,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "particles_per_second": particles_per_s,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _generate_droplet_particles(
    particle_count: int,
    *,
    radius: float = 0.22,
    seed: int = 42,
) -> Array:
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(particle_count, 3)).astype(np.float64)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1.0e-12)
    radii = radius * (rng.uniform(0.0, 1.0, size=(particle_count, 1)) ** (1.0 / 3.0))
    pts = 0.5 + dirs * radii
    return jnp.asarray(pts, dtype=jnp.float64)


def _build_sparse_grid(
    *,
    grid_n: int,
    block_n: int,
) -> tuple[HaloSparseBlockTopologyPlan, HaloSparseBlockTopologyState]:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
            UniformCellAxisSpec(grid_n, periodic=False),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    g = grid_n // block_n
    coords = jnp.asarray(
        [[x, y, z] for x in range(g) for y in range(g) for z in range(g)],
        dtype=jnp.int32,
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        coords.shape[0],
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=1,
        default_boundary_mode="ambient",
    )
    state = halo_plan.build_from_block_coordinates(coords)
    return halo_plan, state


def _benchmark_particle_count(
    particle_count: int,
    halo_plan: HaloSparseBlockTopologyPlan,
    state: HaloSparseBlockTopologyState,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    positions = _generate_droplet_particles(
        particle_count,
        radius=0.22,
        seed=200 + particle_count,
    )
    # Scale support radius smoothly with particle density so neighbor counts stay healthy.
    particle_spacing = (4.0 * 3.141592653589793 / 3.0 * (0.22**3) / particle_count) ** (
        1.0 / 3.0
    )
    support_radius = max(0.06, min(0.14, 1.8 * particle_spacing))
    aniso_plan = YuTurkAnisotropyPlan(
        support_radius,
        position_smoothing_lambda=0.8,
        minimum_neighbors=6,
    )

    def _eval_aniso(args: tuple[YuTurkAnisotropyPlan, Array]) -> YuTurkAnisotropyState:
        plan, pos = args
        return plan.evaluate(pos)

    aniso_state, aniso_record = _measure_compiled_phase(
        "yu_turk_anisotropy",
        _eval_aniso,
        (aniso_plan, positions),
        warmup=config.warmup,
        repeats=config.repeats,
        particle_count=particle_count,
    )

    alg_target = (
        IsosurfaceAlgorithm.__value__
        if isinstance(IsosurfaceAlgorithm, TypeAliasType)
        else IsosurfaceAlgorithm
    )
    algorithms: tuple[IsosurfaceAlgorithm, ...] = get_args(alg_target)
    if not algorithms:
        raise RuntimeError("IsosurfaceAlgorithm must declare literal options.")
    extraction_records: dict[str, Any] = {}
    for alg in algorithms:
        ext_plan = SparseIsosurfaceExtractionPlan(
            halo_plan,
            algorithm=alg,
            particle_radius=support_radius,
            blend_smoothness=0.02,
            vertex_capacity=config.vertex_capacity,
            triangle_capacity=config.triangle_capacity,
            smoothing_iterations=config.smoothing_iterations,
            taubin_lambda=0.5,
            taubin_mu=-0.53,
        )
        extractor, prep_s = measure_host(ext_plan.prepare)

        def _extract(
            args: tuple[
                PreparedSparseIsosurfaceExtraction,
                HaloSparseBlockTopologyState,
                Array,
                YuTurkAnisotropyState,
            ],
        ) -> tuple[Array, Array, Array, Array, Array]:
            ext, st, pos, aniso = args
            mesh, _sdf = ext.extract_from_particles(st, pos, anisotropy=aniso)
            return (
                mesh.vertex_count,
                mesh.triangle_count,
                mesh.capacity_sufficient,
                mesh.successful,
                mesh.vertices,
            )

        (v_cnt, t_cnt, cap_ok, ext_ok, _verts), ext_record = _measure_compiled_phase(
            f"extract_{alg}",
            _extract,
            (extractor, state, positions, aniso_state),
            warmup=config.warmup,
            repeats=config.repeats,
            particle_count=particle_count,
        )
        median_s = ext_record["execution"]["median_ms"]
        tri_count_int = int(np.asarray(t_cnt))
        tris_per_s = (
            None
            if median_s is None or median_s <= 0.0
            else tri_count_int / (median_s / 1_000.0)
        )
        extraction_records[alg] = {
            "host_prepare_seconds": prep_s,
            "smoothing_iterations": config.smoothing_iterations,
            "vertex_count": int(np.asarray(v_cnt)),
            "triangle_count": tri_count_int,
            "capacity_sufficient": bool(np.asarray(cap_ok)),
            "successful": bool(np.asarray(ext_ok)),
            "triangles_per_second": tris_per_s,
            "phase": ext_record,
        }

    return {
        "particle_count": particle_count,
        "grid_n": config.grid_n,
        "block_n": config.block_n,
        "support_radius": support_radius,
        "anisotropy": {
            "successful": bool(np.asarray(aniso_state.successful)),
            "isotropic_fallback_count": int(
                np.sum(np.asarray(aniso_state.isotropic_fallback, dtype=np.int32))
            ),
            "mean_neighbor_count": float(
                np.mean(np.asarray(aniso_state.neighbor_count, dtype=np.float64))
            ),
            "phase": aniso_record,
        },
        "extraction": extraction_records,
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke configuration (P=64, 12^3 grid).",
    )
    parser.add_argument(
        "--particle-counts",
        type=int,
        nargs="+",
        default=None,
        help="Particle counts (default: 64 for --smoke, else 128 512 1024).",
    )
    parser.add_argument("--grid-n", type=int, default=None)
    parser.add_argument("--block-n", type=int, default=4)
    parser.add_argument("--smoothing-iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    counts = (
        ((64,) if args.smoke else (128, 512, 1024))
        if args.particle_counts is None
        else tuple(args.particle_counts)
    )
    grid_n = (12 if args.smoke else 16) if args.grid_n is None else args.grid_n
    smoothing_iterations = (
        (4 if args.smoke else 6)
        if args.smoothing_iterations is None
        else args.smoothing_iterations
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    vertex_capacity = 4096 if args.smoke else 8192
    triangle_capacity = 8192 if args.smoke else 16384
    if not counts or any(p < 8 for p in counts):
        raise ValueError("particle_counts must contain integers >= 8.")
    if grid_n < args.block_n or grid_n % args.block_n != 0:
        raise ValueError("grid_n must be a positive multiple of block_n.")
    if smoothing_iterations < 0 or args.warmup < 0 or repeats < 1:
        raise ValueError("smoothing_iterations >= 0, warmup >= 0, repeats >= 1 required.")
    return BenchmarkConfig(
        particle_counts=counts,
        grid_n=grid_n,
        block_n=args.block_n,
        smoothing_iterations=smoothing_iterations,
        vertex_capacity=vertex_capacity,
        triangle_capacity=triangle_capacity,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    (halo_plan, state), grid_build_s = measure_host(
        lambda: _build_sparse_grid(grid_n=config.grid_n, block_n=config.block_n)
    )
    records = [
        _benchmark_particle_count(particle_count, halo_plan, state, config)
        for particle_count in config.particle_counts
    ]
    return {
        "benchmark": "particle_isosurface_extraction",
        "smoke": config.smoke,
        "grid_build_seconds": grid_build_s,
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
