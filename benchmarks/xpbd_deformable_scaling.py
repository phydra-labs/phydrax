#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for substepped XPBD tetrahedral and cloth solvers.

Measures host preparation (including graph coloring), JAX lowering, XLA
compilation, and warmed steady-state batched step latency across mesh sizes and
parallel batched worlds (``jax.vmap`` over worlds) for:

1. ``PreparedXPBDTetrahedral`` (register-local 5-tet-per-hex voxel topology).
2. ``PreparedXPBDShellCloth`` (discrete-shell membrane + dihedral hinge cloth).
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
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.applications.solid_mechanics import (
    PreparedXPBDShellCloth,
    PreparedXPBDTetrahedral,
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
    XPBDShellClothState,
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
    XPBDTetrahedralState,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the XPBD deformable scaling benchmark."""

    world_counts: tuple[int, ...]
    tet_grids: tuple[tuple[int, int, int], ...]
    cloth_grids: tuple[tuple[int, int], ...]
    substeps: int
    solver_iterations: int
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
    world_count: int,
    element_count: int,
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
    worlds_per_s = None if median_s is None or median_s <= 0.0 else world_count / median_s
    elem_steps_per_s = (
        None
        if median_s is None or median_s <= 0.0
        else (world_count * element_count) / median_s
    )
    per_world_ms = None if median_s is None else (1_000.0 * median_s) / float(world_count)
    record: dict[str, Any] = {
        "phase": name,
        "world_count": world_count,
        "element_count": element_count,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "per_world_median_ms": per_world_ms,
        "worlds_per_second": worlds_per_s,
        "element_steps_per_second": elem_steps_per_s,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _voxel_hex_grid(
    nx: int,
    ny: int,
    nz: int,
    spacing: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    coords: list[tuple[float, float, float]] = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                coords.append((i * spacing, j * spacing, k * spacing))

    def _vid(i: int, j: int, k: int) -> int:
        return (k * (ny + 1) + j) * (nx + 1) + i

    hexes: list[list[int]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                hexes.append(
                    [
                        _vid(i, j, k),
                        _vid(i + 1, j, k),
                        _vid(i, j + 1, k),
                        _vid(i + 1, j + 1, k),
                        _vid(i, j, k + 1),
                        _vid(i + 1, j, k + 1),
                        _vid(i, j + 1, k + 1),
                        _vid(i + 1, j + 1, k + 1),
                    ]
                )
    return np.asarray(coords, dtype=np.float64), np.asarray(hexes, dtype=np.int32)


def _cloth_tri_grid(
    nx: int,
    ny: int,
    lx: float = 1.0,
    ly: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    coords: list[tuple[float, float, float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            coords.append((lx * i / nx, ly * j / ny, 0.0))

    def _vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            v00 = _vid(i, j)
            v10 = _vid(i + 1, j)
            v01 = _vid(i, j + 1)
            v11 = _vid(i + 1, j + 1)
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return np.asarray(coords, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _benchmark_tet_mesh(
    grid: tuple[int, int, int],
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    nx, ny, nz = grid
    coords, hexes = _voxel_hex_grid(nx, ny, nz)
    fixed = coords[:, 0] <= 1.0e-12
    material = XPBDTetrahedralMaterial(
        5.0e4,
        0.30,
        1000.0,
        constitutive="co-rotational-arap",
        rayleigh_damping=0.005,
        linear_damping=2.0,
    )
    plan = XPBDTetrahedralPlan(
        coords,
        hexes,
        material,
        topology="voxel-hex-5tet",
        fixed_mask=fixed,
        substeps=config.substeps,
        solver_iterations=config.solver_iterations,
    )
    prepared, prepare_seconds = measure_host(plan.prepare)
    base_state = prepared.initial_state()
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    gravity = jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64)

    records: list[dict[str, Any]] = []
    for world_count in config.world_counts:
        rng = np.random.default_rng(100 + world_count + nx * 13)
        vel_pert = jnp.asarray(
            rng.normal(scale=0.05, size=(world_count,) + base_state.velocities.shape),
            dtype=jnp.float64,
        )
        batched_state = jax.vmap(
            lambda dv: prepared.initial_state(velocities=base_state.velocities + dv)
        )(vel_pert)

        def _batched_step(
            args: tuple[PreparedXPBDTetrahedral, XPBDTetrahedralState, Array, Array],
        ) -> tuple[Array, Array, Array]:
            prep, states, step_dt, accel = args

            def _one(st: XPBDTetrahedralState) -> tuple[Array, Array, Array]:
                nxt, ev = prep.step(st, step_dt, external_acceleration=accel)
                return nxt.positions, ev.finite, ev.min_determinant

            return jax.vmap(_one)(states)

        (_pos_out, finite_out, min_det_out), phase_record = _measure_compiled_phase(
            "xpbd_tetrahedral_step",
            _batched_step,
            (prepared, batched_state, dt, gravity),
            warmup=config.warmup,
            repeats=config.repeats,
            world_count=world_count,
            element_count=prepared.tet_count,
        )
        records.append(
            {
                "solver": "xpbd-tetrahedral",
                "mesh_grid": [nx, ny, nz],
                "vertex_count": prepared.vertex_count,
                "element_count": prepared.tet_count,
                "world_count": world_count,
                "substeps": config.substeps,
                "solver_iterations": config.solver_iterations,
                "host_prepare_seconds": prepare_seconds,
                "prepared_logical_bytes": logical_array_bytes(prepared),
                "step": phase_record,
                "diagnostics": {
                    "all_finite": bool(np.all(np.asarray(finite_out, dtype=np.bool_))),
                    "min_jacobian_determinant": float(
                        np.min(np.asarray(min_det_out, dtype=np.float64))
                    ),
                },
            }
        )
    return records


def _benchmark_cloth_mesh(
    grid: tuple[int, int],
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    nx, ny = grid
    coords, tris = _cloth_tri_grid(nx, ny)
    fixed = coords[:, 1] >= 1.0 - 1.0e-12
    material = XPBDShellClothMaterial.isotropic(
        2.0e4,
        0.25,
        thickness=0.005,
        density=300.0,
        in_plane_damping=2.0,
        bending_damping=1.0,
        linear_damping=1.0,
    )
    plan = XPBDShellClothPlan(
        coords,
        tris,
        material,
        fixed_mask=fixed,
        substeps=config.substeps,
        solver_iterations=config.solver_iterations,
    )
    prepared, prepare_seconds = measure_host(plan.prepare)
    base_state = prepared.initial_state()
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    gravity = jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64)

    records: list[dict[str, Any]] = []
    for world_count in config.world_counts:
        rng = np.random.default_rng(500 + world_count + nx * 17)
        vel_pert = jnp.asarray(
            rng.normal(scale=0.05, size=(world_count,) + base_state.velocities.shape),
            dtype=jnp.float64,
        )
        batched_state = jax.vmap(
            lambda dv: prepared.initial_state(velocities=base_state.velocities + dv)
        )(vel_pert)

        def _batched_step(
            args: tuple[PreparedXPBDShellCloth, XPBDShellClothState, Array, Array],
        ) -> tuple[Array, Array, Array]:
            prep, states, step_dt, accel = args

            def _one(st: XPBDShellClothState) -> tuple[Array, Array, Array]:
                nxt, ev = prep.step(st, step_dt, external_acceleration=accel)
                return nxt.positions, ev.finite, ev.max_constraint_residual

            return jax.vmap(_one)(states)

        (_pos_out, finite_out, max_res_out), phase_record = _measure_compiled_phase(
            "xpbd_shell_cloth_step",
            _batched_step,
            (prepared, batched_state, dt, gravity),
            warmup=config.warmup,
            repeats=config.repeats,
            world_count=world_count,
            element_count=prepared.triangle_count,
        )
        records.append(
            {
                "solver": "xpbd-shell-cloth",
                "mesh_grid": [nx, ny],
                "vertex_count": prepared.vertex_count,
                "element_count": prepared.triangle_count,
                "hinge_count": prepared.hinge_count,
                "world_count": world_count,
                "substeps": config.substeps,
                "solver_iterations": config.solver_iterations,
                "host_prepare_seconds": prepare_seconds,
                "prepared_logical_bytes": logical_array_bytes(prepared),
                "step": phase_record,
                "diagnostics": {
                    "all_finite": bool(np.all(np.asarray(finite_out, dtype=np.bool_))),
                    "max_constraint_residual": float(
                        np.max(np.asarray(max_res_out, dtype=np.float64))
                    ),
                },
            }
        )
    return records


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke sweep (small meshes, W in {1, 4}).",
    )
    parser.add_argument(
        "--world-counts",
        type=int,
        nargs="+",
        default=None,
        help="Batched world counts (default: 1 4 for --smoke, else 1 64 512).",
    )
    parser.add_argument("--substeps", type=int, default=None)
    parser.add_argument("--solver-iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    world_counts = (
        ((1, 4) if args.smoke else (1, 64, 512))
        if args.world_counts is None
        else tuple(args.world_counts)
    )
    tet_grids = ((2, 2, 2),) if args.smoke else ((3, 3, 3), (5, 5, 4))
    cloth_grids = ((4, 4),) if args.smoke else ((6, 6), (10, 10))
    substeps = (2 if args.smoke else 4) if args.substeps is None else args.substeps
    solver_iterations = (
        (4 if args.smoke else 6)
        if args.solver_iterations is None
        else args.solver_iterations
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not world_counts or any(w < 1 for w in world_counts):
        raise ValueError("world_counts must contain positive integers.")
    if substeps < 1 or solver_iterations < 1 or args.warmup < 0 or repeats < 1:
        raise ValueError(
            "substeps, solver_iterations, repeats >= 1 and warmup >= 0 required."
        )
    return BenchmarkConfig(
        world_counts=world_counts,
        tet_grids=tet_grids,
        cloth_grids=cloth_grids,
        substeps=substeps,
        solver_iterations=solver_iterations,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for tet_grid in config.tet_grids:
        records.extend(_benchmark_tet_mesh(tet_grid, config))
    for cloth_grid in config.cloth_grids:
        records.extend(_benchmark_cloth_mesh(cloth_grid, config))
    return {
        "benchmark": "xpbd_deformable_scaling",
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
