#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated scaling benchmark for 3-D MRS hydrodynamics and 4-D spline tables.

Sweeps force-node counts across three microrobotics hydrodynamic routes:

1. Free-space MRS (`BodyFrameMRSCache` cached evaluation vs. uncached live geometry).
2. Tube-confined MRS (`CircularTubeStokesWall3D` spline table with
   ``wall_refinement=1`` vs. ``wall_refinement=2``).
3. 4-D ``SplineTablePlan`` primal+VJP differentiation with
   ``recomputed_in_reverse=True`` vs. ``recomputed_in_reverse=False``.

Each case reports phase-separated lowering, compilation, warmed steady-state
execution, XLA compiler cost/memory analysis, and host ``tracemalloc`` peaks.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._memory import host_allocation_peak, process_peak_rss_bytes
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)

# Benchmarks the internal N-D spline substrate directly for 4-D VJP recomputation.
from phydrax._interpolation import (
    PreparedSplineTable,
    SplineAxisSpec,
    SplineTablePlan,
)
from phydrax.geometry import (
    Capsule,
    CompiledGeometry,
    ParameterId,
    PreparedSurfaceDiscretization,
    SurfaceQuadraturePlan,
)
from phydrax.operators.integral.layer_potential import (
    CircularTubeStokesWall3D,
    generate_unit_tube_stokes_table,
)
from phydrax.solver import MRSHydrodynamicResistancePlan


_DEFAULT_COUNTS = "128,338,512,1152"
_QUICK_COUNTS = "32,64"


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the MRS and spline-table scaling sweep."""

    counts: tuple[int, ...]
    quick: bool
    radius: float
    tube_radius: float
    viscosity: float
    blob_ratio: float
    quadrature_refinement: int
    chunk_size: int
    warmup: int
    repeats: int
    spline_query_scale: int
    output: Path | None


def _parse_counts(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("counts must specify at least one positive integer.")
    values = tuple(int(part) for part in parts)
    if any(value < 8 for value in values):
        raise ValueError("Each force-node target count must be at least 8.")
    return values


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


def _compiler_record(compiled: _CompiledExecutable) -> dict[str, object]:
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
    }


def _build_sphere_discretization(
    target_nodes: int,
    radius: float,
    quadrature_refinement: int,
    chunk_size: int,
) -> tuple[CompiledGeometry, CompiledGeometry, PreparedSurfaceDiscretization, float]:
    area = 4.0 * math.pi * radius * radius
    spacing = math.sqrt(area / float(target_nodes))
    sphere = Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, radius, feature_id="bench_sphere"
    ).compile()
    perturbed_sphere = sphere.with_parameters(
        {ParameterId("bench_sphere", "radius"): radius * (1.0 + 1.0e-6)}
    )
    discretization = SurfaceQuadraturePlan(
        spacing,
        mode="separated-quadrature",
        quadrature_refinement=quadrature_refinement,
        chunk_size=chunk_size,
    ).prepare(sphere)
    return sphere, perturbed_sphere, discretization, spacing


def _benchmark_free_space_mrs(
    target_nodes: int,
    config: BenchmarkConfig,
    *,
    cached: bool,
) -> dict[str, object]:
    (
        (sphere, perturbed_sphere, disc, spacing),
        prep_host_peak,
    ) = host_allocation_peak(
        lambda: _build_sphere_discretization(
            target_nodes,
            config.radius,
            config.quadrature_refinement,
            config.chunk_size,
        )
    )
    plan, plan_seconds = measure_host(
        lambda: MRSHydrodynamicResistancePlan(
            sphere,
            disc,
            viscosity=config.viscosity,
            blob_ratio=config.blob_ratio,
            formulation="separated-quadrature",
        )
    )
    position = jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64)
    orientation = jnp.eye(3, dtype=jnp.float64)
    live_geom = sphere if cached else perturbed_sphere
    payload_objects: tuple[
        MRSHydrodynamicResistancePlan, Array, Array, CompiledGeometry
    ] = (plan, position, orientation, live_geom)
    dynamic, static = eqx.partition(payload_objects, eqx.is_array)

    def _evaluate(
        leaves: tuple[MRSHydrodynamicResistancePlan, Array, Array, CompiledGeometry],
    ) -> tuple[Array, Array, Array, Array]:
        plan_, pos_, rot_, geom_ = eqx.combine(leaves, static)
        result = plan_.evaluate(
            pos_,
            rot_,
            geometry=None if cached else geom_,
        )
        return (
            result.resistance_6x6,
            result.is_spd,
            result.symmetry_defect,
            result.admissibility.globally_eligible,
        )

    jitted = jax.jit(_evaluate)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(dynamic), lambda lowered: lowered.compile()
    )
    (r_mat, is_spd, sym_defect, eligible), execution = measure_repeated(
        lambda: compiled(dynamic), warmup=config.warmup, repeats=config.repeats
    )
    return {
        "suite": "free-space-mrs",
        "mode": "cached" if cached else "uncached",
        "target_nodes": target_nodes,
        "actual_force_nodes": disc.num_force_nodes,
        "actual_quad_points": disc.num_quad_points,
        "spacing": spacing,
        "plan_id": plan.plan_id,
        "host_preparation": {
            "discretization_peak_bytes": prep_host_peak,
            "plan_build_seconds": plan_seconds,
        },
        "compilation": {
            "lowering_seconds": compilation.lowering_seconds,
            "compilation_seconds": compilation.compilation_seconds,
        },
        "compiler": _compiler_record(compiled),
        "execution": execution.to_seconds_dict(),
        "memory": {
            "input_logical_bytes": logical_array_bytes(dynamic),
            "output_logical_bytes": logical_array_bytes(r_mat),
        },
        "physics": {
            "is_spd": bool(np.asarray(is_spd)),
            "admissible": bool(np.asarray(eligible)),
            "symmetry_defect": float(np.asarray(sym_defect)),
            "resistance_zz": float(np.asarray(r_mat)[2, 2]),
        },
    }


def _build_tube_wall(
    tube_radius: float,
    quick: bool,
) -> tuple[CircularTubeStokesWall3D, dict[str, object]]:
    rho_knots = np.linspace(0.0, 0.65, 5 if quick else 7, dtype=np.float64)
    dphi_knots = np.linspace(0.0, math.pi, 5 if quick else 7, dtype=np.float64)
    dz_knots = np.linspace(0.0, 2.0, 6 if quick else 9, dtype=np.float64)
    n_max = 6 if quick else 10
    n_k = 16 if quick else 28

    def _build() -> CircularTubeStokesWall3D:
        table, _report = generate_unit_tube_stokes_table(
            rho_knots=rho_knots,
            dphi_knots=dphi_knots,
            dz_knots=dz_knots,
            n_max=n_max,
            n_k=n_k,
            verify=False,
        )
        return CircularTubeStokesWall3D(
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            tube_radius,
            table=table,
        )

    (wall, host_peak), elapsed = measure_host(lambda: host_allocation_peak(_build))
    return wall, {
        "tube_radius": tube_radius,
        "grid_shape": [
            rho_knots.size,
            rho_knots.size,
            dphi_knots.size,
            dz_knots.size,
        ],
        "n_max": n_max,
        "n_k": n_k,
        "build_seconds": elapsed,
        "host_peak_bytes": host_peak,
        "table_logical_bytes": logical_array_bytes(wall.table),
    }


def _benchmark_tube_mrs(
    target_nodes: int,
    config: BenchmarkConfig,
    tube_wall: CircularTubeStokesWall3D,
    *,
    wall_refinement: int,
) -> dict[str, object]:
    sphere, _perturbed, disc, spacing = _build_sphere_discretization(
        target_nodes,
        config.radius,
        config.quadrature_refinement,
        config.chunk_size,
    )
    plan, plan_seconds = measure_host(
        lambda: MRSHydrodynamicResistancePlan(
            sphere,
            disc,
            viscosity=config.viscosity,
            blob_ratio=config.blob_ratio,
            wall=tube_wall,
            wall_refinement=wall_refinement,
            formulation="separated-quadrature",
        )
    )
    position = jnp.asarray((0.15 * config.tube_radius, 0.0, 0.0), dtype=jnp.float64)
    orientation = jnp.eye(3, dtype=jnp.float64)
    dynamic, static = eqx.partition((plan, position, orientation), eqx.is_array)

    def _evaluate(
        leaves: tuple[MRSHydrodynamicResistancePlan, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        plan_, pos_, rot_ = eqx.combine(leaves, static)
        result = plan_.evaluate(pos_, rot_)
        return (
            result.resistance_6x6,
            result.is_spd,
            result.symmetry_defect,
            result.admissibility.globally_eligible,
        )

    jitted = jax.jit(_evaluate)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(dynamic), lambda lowered: lowered.compile()
    )
    (r_mat, is_spd, sym_defect, eligible), execution = measure_repeated(
        lambda: compiled(dynamic), warmup=config.warmup, repeats=config.repeats
    )
    return {
        "suite": "tube-confined-mrs",
        "wall_refinement": wall_refinement,
        "target_nodes": target_nodes,
        "actual_force_nodes": disc.num_force_nodes,
        "actual_quad_points": disc.num_quad_points,
        "spacing": spacing,
        "plan_id": plan.plan_id,
        "host_preparation": {
            "plan_build_seconds": plan_seconds,
        },
        "compilation": {
            "lowering_seconds": compilation.lowering_seconds,
            "compilation_seconds": compilation.compilation_seconds,
        },
        "compiler": _compiler_record(compiled),
        "execution": execution.to_seconds_dict(),
        "memory": {
            "input_logical_bytes": logical_array_bytes(dynamic),
            "output_logical_bytes": logical_array_bytes(r_mat),
        },
        "physics": {
            "is_spd": bool(np.asarray(is_spd)),
            "admissible": bool(np.asarray(eligible)),
            "symmetry_defect": float(np.asarray(sym_defect)),
            "resistance_zz": float(np.asarray(r_mat)[2, 2]),
        },
    }


def _build_spline_table_4d(
    grid_shape: tuple[int, int, int, int],
    *,
    recomputed_in_reverse: bool,
) -> tuple[PreparedSplineTable, int]:
    n0, n1, n2, n3 = grid_shape
    k0 = np.linspace(0.0, 0.8, n0, dtype=np.float64)
    k1 = np.linspace(0.0, 0.8, n1, dtype=np.float64)
    k2 = np.linspace(0.0, math.pi, n2, dtype=np.float64)
    k3 = np.linspace(0.0, 2.0, n3, dtype=np.float64)

    def _prepare() -> PreparedSplineTable:
        g0, g1, g2, g3 = np.meshgrid(k0, k1, k2, k3, indexing="ij")
        base = (
            np.cos(1.3 * g0) * np.exp(-0.5 * g3)
            + 0.4 * np.sin(0.9 * g1) * np.cos(g2)
            + 0.25 * g0 * g1
        )
        # (n0, n1, n2, n3, 3, 3) matrix payload matching 4-D Stokes wall kernels
        eye_offsets = np.arange(1, 10, dtype=np.float64).reshape((3, 3)) * 0.1
        values = base[..., None, None] + eye_offsets[None, None, None, None, :, :]
        axes = (
            SplineAxisSpec(k0, scheme="cubic-natural"),
            SplineAxisSpec(k1, scheme="cubic-natural"),
            SplineAxisSpec(k2, scheme="cubic-natural"),
            SplineAxisSpec(k3, scheme="cubic-natural"),
        )
        return SplineTablePlan(
            axes,
            values,
            recomputed_in_reverse=recomputed_in_reverse,
        ).prepare()

    return host_allocation_peak(_prepare)


def _benchmark_spline_table_vjp(
    target_nodes: int,
    config: BenchmarkConfig,
    *,
    recomputed_in_reverse: bool,
) -> dict[str, object]:
    grid_shape = (5, 5, 6, 6) if config.quick else (7, 7, 8, 9)
    query_count = target_nodes * config.spline_query_scale
    (table, prep_host_peak), prep_seconds = measure_host(
        lambda: _build_spline_table_4d(
            grid_shape, recomputed_in_reverse=recomputed_in_reverse
        )
    )
    rng = np.random.default_rng(2026 + target_nodes)
    q0 = jnp.asarray(rng.uniform(0.05, 0.75, size=(query_count,)), dtype=jnp.float64)
    q1 = jnp.asarray(rng.uniform(0.05, 0.75, size=(query_count,)), dtype=jnp.float64)
    q2 = jnp.asarray(
        rng.uniform(0.1, math.pi - 0.1, size=(query_count,)), dtype=jnp.float64
    )
    q3 = jnp.asarray(rng.uniform(0.05, 1.95, size=(query_count,)), dtype=jnp.float64)
    queries = (q0, q1, q2, q3)
    table_dynamic, table_static = eqx.partition(table, eqx.is_array)

    def _loss(
        q0_: Array,
        q1_: Array,
        q2_: Array,
        q3_: Array,
        table_leaves: PreparedSplineTable,
    ) -> Array:
        table_ = eqx.combine(table_leaves, table_static)
        evaluated = table_.evaluate((q0_, q1_, q2_, q3_))
        return jnp.sum(evaluated.values * evaluated.values)

    value_and_grad = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3)))
    compiled, compilation = measure_lower_and_compile(
        lambda: value_and_grad.lower(q0, q1, q2, q3, table_dynamic),
        lambda lowered: lowered.compile(),
    )
    (loss_val, grads), execution = measure_repeated(
        lambda: compiled(q0, q1, q2, q3, table_dynamic),
        warmup=config.warmup,
        repeats=config.repeats,
    )

    def _traced_call() -> Array:
        val, _g = compiled(q0, q1, q2, q3, table_dynamic)
        jax.block_until_ready(val)
        return val

    _, host_exec_peak = host_allocation_peak(_traced_call)
    grad_norm = float(np.sqrt(sum(float(jnp.sum(g * g)) for g in grads)))
    return {
        "suite": "spline-table-4d-vjp",
        "recomputed_in_reverse": recomputed_in_reverse,
        "target_nodes": target_nodes,
        "query_count": query_count,
        "grid_shape": list(grid_shape),
        "plan_id": table.plan_id,
        "host_preparation": {
            "prepare_seconds": prep_seconds,
            "prepare_peak_bytes": prep_host_peak,
        },
        "compilation": {
            "lowering_seconds": compilation.lowering_seconds,
            "compilation_seconds": compilation.compilation_seconds,
        },
        "compiler": _compiler_record(compiled),
        "execution": execution.to_seconds_dict(),
        "memory": {
            "table_logical_bytes": logical_array_bytes(table_dynamic),
            "query_logical_bytes": logical_array_bytes(queries),
            "grad_logical_bytes": logical_array_bytes(grads),
            "host_exec_peak_bytes": host_exec_peak,
        },
        "physics": {
            "finite": bool(
                np.isfinite(float(np.asarray(loss_val))) and math.isfinite(grad_norm)
            ),
            "loss_value": float(np.asarray(loss_val)),
            "grad_l2_norm": grad_norm,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase-separated scaling benchmark for free-space MRS, tube-confined "
            "MRS, and 4-D SplineTablePlan reverse differentiation."
        ),
    )
    parser.add_argument(
        "--counts",
        type=str,
        default=None,
        help=(
            "Comma-separated target MRS force-node counts "
            f"(default: {_DEFAULT_COUNTS}, or {_QUICK_COUNTS} with --quick)."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a compact smoke sweep with small node counts and repeats.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.5,
        help="Sphere radius in meters (default: 0.5).",
    )
    parser.add_argument(
        "--tube-radius",
        type=float,
        default=2.5,
        help="Circular tube confinement radius in meters (default: 2.5).",
    )
    parser.add_argument(
        "--viscosity",
        type=float,
        default=1.0,
        help="Dynamic viscosity in Pa*s (default: 1.0).",
    )
    parser.add_argument(
        "--blob-ratio",
        type=float,
        default=0.25,
        help="MRS blob-radius to spacing ratio (default: 0.25).",
    )
    parser.add_argument(
        "--quadrature-refinement",
        type=int,
        default=None,
        help="Separated-quadrature refinement factor (default: 2, or 1 with --quick).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32,
        help="Surface discretization quadrature chunk size (default: 32).",
    )
    parser.add_argument(
        "--spline-query-scale",
        type=int,
        default=None,
        help=(
            "Multiplier from target node count to 4-D spline VJP query batch size "
            "(default: 16, or 4 with --quick)."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Warmup iterations per case (default: 1).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Measured steady-state iterations per case (default: 5, or 1 with --quick).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path (defaults to stdout).",
    )
    return parser


def _validate_config(config: BenchmarkConfig) -> None:
    if config.radius <= 0.0 or config.tube_radius <= config.radius:
        raise ValueError("Require 0 < radius < tube_radius.")
    if config.viscosity <= 0.0 or config.blob_ratio <= 0.0:
        raise ValueError("viscosity and blob_ratio must be positive.")
    if (
        config.quadrature_refinement < 1
        or config.chunk_size < 1
        or config.spline_query_scale < 1
    ):
        raise ValueError(
            "quadrature_refinement, chunk_size, and spline_query_scale must be >= 1."
        )
    if config.warmup < 0 or config.repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be >= 1.")


def _resolve_config(args: argparse.Namespace) -> BenchmarkConfig:
    quick = bool(args.quick)
    raw_counts = (
        args.counts
        if args.counts is not None
        else (_QUICK_COUNTS if quick else _DEFAULT_COUNTS)
    )
    quad_ref = (
        int(args.quadrature_refinement)
        if args.quadrature_refinement is not None
        else (1 if quick else 2)
    )
    spline_query_scale = (
        int(args.spline_query_scale)
        if args.spline_query_scale is not None
        else (4 if quick else 16)
    )
    warmup = int(args.warmup) if args.warmup is not None else 1
    repeats = int(args.repeats) if args.repeats is not None else (1 if quick else 5)
    config = BenchmarkConfig(
        counts=_parse_counts(raw_counts),
        quick=quick,
        radius=float(args.radius),
        tube_radius=float(args.tube_radius),
        viscosity=float(args.viscosity),
        blob_ratio=float(args.blob_ratio),
        quadrature_refinement=quad_ref,
        chunk_size=int(args.chunk_size),
        warmup=warmup,
        repeats=repeats,
        spline_query_scale=spline_query_scale,
        output=args.output,
    )
    _validate_config(config)
    return config


def main() -> None:
    config = _resolve_config(_build_parser().parse_args())
    tube_wall, tube_table_record = _build_tube_wall(config.tube_radius, config.quick)

    cases: list[dict[str, object]] = []
    for count in config.counts:
        cases.append(_benchmark_free_space_mrs(count, config, cached=True))
        cases.append(_benchmark_free_space_mrs(count, config, cached=False))
        cases.append(_benchmark_tube_mrs(count, config, tube_wall, wall_refinement=1))
        cases.append(_benchmark_tube_mrs(count, config, tube_wall, wall_refinement=2))
        cases.append(
            _benchmark_spline_table_vjp(count, config, recomputed_in_reverse=True)
        )
        cases.append(
            _benchmark_spline_table_vjp(count, config, recomputed_in_reverse=False)
        )

    payload: dict[str, object] = {
        "environment": capture_environment().to_dict(),
        "configuration": {
            "counts": list(config.counts),
            "quick": config.quick,
            "radius": config.radius,
            "tube_radius": config.tube_radius,
            "viscosity": config.viscosity,
            "blob_ratio": config.blob_ratio,
            "quadrature_refinement": config.quadrature_refinement,
            "chunk_size": config.chunk_size,
            "spline_query_scale": config.spline_query_scale,
            "warmup": config.warmup,
            "repeats": config.repeats,
        },
        "tube_wall_table": tube_table_record,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
        "cases": cases,
    }
    if config.output is None:
        print(json.dumps(payload, indent=2))
    else:
        write_json_atomic(config.output, payload)


if __name__ == "__main__":
    main()
