#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for rigid bond stress and island splitting.

Measures host preparation, JAX lowering, XLA compilation, and warmed
steady-state execution across chunk counts for:

1. ``PreparedBondStressGraph`` (``solve_bond_stress``) 6-DOF quasi-static
   matrix-free equilibrium stress solve under gravity and lateral load.
2. ``PreparedSupportGraph`` (``split_support_graph_islands``) pure-JAX
   pointer-jumping connected-component island splitting and 2-level LOD
   visibility expansion after a structural bond cut.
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
from phydrax.discretization.particle import (
    BondStressGraphPlan,
    BondStressMaterialPlan,
    BondStressSolverPolicy,
    FixedBondGraphPlan,
    ParticleSetPlan,
    PreparedBondStressGraph,
    PreparedSupportGraph,
    RigidBodyKinematics,
    RigidBodySetPlan,
    solve_bond_stress,
    split_support_graph_islands,
    SupportGraphHierarchyPlan,
    SupportGraphState,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for bond stress and island splitting."""

    chunk_counts: tuple[int, ...]
    max_iterations: int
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
    items_per_s = None if median_s is None or median_s <= 0.0 else work_items / median_s
    record: dict[str, Any] = {
        "phase": name,
        "work_items": work_items,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "items_per_second": items_per_s,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _lattice_dimensions(chunk_count: int) -> tuple[int, int, int]:
    nz = max(2, round((chunk_count / 4.0) ** (1.0 / 3.0)))
    xy_plane = math.ceil(chunk_count / nz)
    nx = max(1, math.ceil(math.sqrt(xy_plane)))
    ny = max(1, math.ceil(xy_plane / nx))
    return nx, ny, nz


def _build_chunk_lattice(
    chunk_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = _lattice_dimensions(chunk_count)
    index_map: dict[tuple[int, int, int], int] = {}
    positions = np.empty((chunk_count, 3), dtype=np.float64)
    grounded = np.zeros((chunk_count,), dtype=np.bool_)

    cursor = 0
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                if cursor >= chunk_count:
                    break
                index_map[(ix, iy, iz)] = cursor
                positions[cursor] = (float(ix), float(iy), float(iz))
                grounded[cursor] = iz == 0
                cursor += 1
            if cursor >= chunk_count:
                break
        if cursor >= chunk_count:
            break

    left_list: list[int] = []
    right_list: list[int] = []
    cut_mask_list: list[bool] = []
    for (ix, iy, iz), u in index_map.items():
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nbr = index_map.get((ix + dx, iy + dy, iz + dz))
            if nbr is not None:
                left_list.append(u)
                right_list.append(nbr)
                # Sever all vertical bonds leaving the grounded z=0 layer to detach upper block.
                cut_mask_list.append(not (iz == 0 and dz == 1))

    left = np.asarray(left_list, dtype=np.int32)
    right = np.asarray(right_list, dtype=np.int32)
    intact_after_cut = np.asarray(cut_mask_list, dtype=np.bool_)
    return positions, grounded, left, right, intact_after_cut


def _prepare_bond_stress_system(
    positions: np.ndarray,
    grounded: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    *,
    max_iterations: int,
) -> tuple[PreparedBondStressGraph, RigidBodyKinematics]:
    chunk_count = positions.shape[0]
    bond_count = left.shape[0]
    body_ids = jnp.arange(1, chunk_count + 1, dtype=jnp.int64)
    masses = jnp.full((chunk_count,), 2.0, dtype=jnp.float64)
    particles = ParticleSetPlan(body_ids, masses, ambient_dimension=3).prepare()
    inertias = jnp.broadcast_to(
        0.4 * jnp.eye(3, dtype=jnp.float64)[None, :, :],
        (chunk_count, 3, 3),
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((chunk_count,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray(grounded, dtype=jnp.bool_),
    ).prepare(particles)
    orientations = jnp.broadcast_to(
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)[None, :],
        (chunk_count, 4),
    )
    kinematics = bodies.kinematics(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.zeros((chunk_count, 3), dtype=jnp.float64),
        orientations,
        jnp.zeros((chunk_count, 3), dtype=jnp.float64),
    )

    centroids = 0.5 * (positions[left] + positions[right])
    rest = positions[right] - positions[left]
    anchor_left = (centroids - 0.5 * rest) - positions[left]
    anchor_right = (centroids + 0.5 * rest) - positions[right]
    bond_plan = FixedBondGraphPlan(
        (left + 1).astype(np.int64),
        (right + 1).astype(np.int64),
        np.arange(1000, 1000 + bond_count, dtype=np.int64),
        anchor_left,
        anchor_right,
        rest,
        cross_section=np.full((bond_count,), 0.5, dtype=np.float64),
        normal_stiffness=1.0e6,
        shear_stiffness=5.0e5,
        bending_stiffness=1.0e5,
        twisting_stiffness=1.0e5,
    )
    material = BondStressMaterialPlan(1.0e6, 2.0e6, lever_arm_diameter=0.5)
    policy = BondStressSolverPolicy(
        tolerance=1.0e-6,
        max_iterations=max_iterations,
        linear_solver="lsmr",
    )
    prepared = BondStressGraphPlan(bond_plan, material, policy=policy).prepare(bodies)
    return prepared, kinematics


def _prepare_support_graph(
    chunk_count: int,
    grounded: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
) -> PreparedSupportGraph:
    group_count = max(1, min(chunk_count, round(math.sqrt(chunk_count))))
    total_chunks = 1 + group_count + chunk_count
    chunk_ids = np.arange(total_chunks, dtype=np.int64)
    parents = np.full((total_chunks,), -1, dtype=np.int32)
    parents[1 : 1 + group_count] = 0
    for idx in range(chunk_count):
        parents[1 + group_count + idx] = 1 + (idx % group_count)
    support_mask = np.zeros((total_chunks,), dtype=np.bool_)
    support_mask[1 + group_count :] = True

    bond_count = left.shape[0]
    bond_ids = np.arange(1000, 1000 + bond_count, dtype=np.int64)
    bond_distances = np.ones((bond_count,), dtype=np.float64)
    return SupportGraphHierarchyPlan(
        chunk_ids,
        parents,
        support_mask,
        left,
        right,
        bond_ids,
        world_bonded_mask=grounded,
        bond_distances=bond_distances,
    ).prepare()


def _benchmark_chunk_count(
    chunk_count: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    positions, grounded, left, right, intact_after_cut = _build_chunk_lattice(chunk_count)
    bond_count = left.shape[0]

    (prepared_stress, kinematics), stress_prep_s = measure_host(
        lambda: _prepare_bond_stress_system(
            positions,
            grounded,
            left,
            right,
            max_iterations=config.max_iterations,
        )
    )
    prepared_support, support_prep_s = measure_host(
        lambda: _prepare_support_graph(chunk_count, grounded, left, right)
    )
    support_state0 = prepared_support.initialize_state()

    gravity = jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64)
    ext_force = np.zeros((chunk_count, 3), dtype=np.float64)
    ext_force[~grounded, 0] = 25.0
    ext_force_jnp = jnp.asarray(ext_force, dtype=jnp.float64)
    intact_mask = jnp.asarray(intact_after_cut, dtype=jnp.bool_)

    def _solve_stress(
        args: tuple[PreparedBondStressGraph, RigidBodyKinematics, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        prep, kin, grav, force = args
        res = solve_bond_stress(prep, kin, external_force=force, gravity=grav)
        return (
            res.successful,
            res.converged,
            res.iterations,
            res.linear_residual,
            res.angular_residual,
            res.overstressed_mask,
            res.bond_force,
        )

    (
        (st_ok, st_conv, st_iters, st_lin_res, st_ang_res, st_over, _st_force),
        stress_record,
    ) = _measure_compiled_phase(
        "solve_bond_stress",
        _solve_stress,
        (prepared_stress, kinematics, gravity, ext_force_jnp),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=bond_count,
    )

    def _split_islands(
        args: tuple[PreparedSupportGraph, SupportGraphState, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        prep, st, intact = args
        res = split_support_graph_islands(prep, st, intact)
        return (
            res.successful,
            res.did_split,
            res.island_count,
            res.newly_unsupported_mask,
            res.visible_chunk_mask,
        )

    (sp_ok, sp_did, sp_islands, sp_unsup, sp_vis), split_record = _measure_compiled_phase(
        "split_support_graph_islands",
        _split_islands,
        (prepared_support, support_state0, intact_mask),
        warmup=config.warmup,
        repeats=config.repeats,
        work_items=chunk_count,
    )

    return {
        "chunk_count": chunk_count,
        "bond_count": bond_count,
        "grounded_chunk_count": int(np.sum(grounded)),
        "host_preparation": {
            "bond_stress_prepare_seconds": stress_prep_s,
            "support_graph_prepare_seconds": support_prep_s,
            "bond_stress_logical_bytes": logical_array_bytes(prepared_stress),
            "support_graph_logical_bytes": logical_array_bytes(prepared_support),
        },
        "phases": {
            "solve_bond_stress": stress_record,
            "split_support_graph_islands": split_record,
        },
        "diagnostics": {
            "bond_stress_successful": bool(np.asarray(st_ok)),
            "bond_stress_converged": bool(np.asarray(st_conv)),
            "bond_stress_iterations": int(np.asarray(st_iters)),
            "bond_stress_linear_residual": float(np.asarray(st_lin_res)),
            "bond_stress_angular_residual": float(np.asarray(st_ang_res)),
            "bond_stress_overstressed_bonds": int(
                np.sum(np.asarray(st_over, dtype=np.int32))
            ),
            "island_split_successful": bool(np.asarray(sp_ok)),
            "island_did_split": bool(np.asarray(sp_did)),
            "island_count": int(np.asarray(sp_islands)),
            "newly_unsupported_chunks": int(np.sum(np.asarray(sp_unsup, dtype=np.int32))),
            "visible_lod_chunks": int(np.sum(np.asarray(sp_vis, dtype=np.int32))),
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke configuration (N=8 chunks).",
    )
    parser.add_argument(
        "--chunk-counts",
        type=int,
        nargs="+",
        default=None,
        help="Chunk counts (default: 8 for --smoke, else 32 256 2048).",
    )
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    counts = (
        ((8,) if args.smoke else (32, 256, 2048))
        if args.chunk_counts is None
        else tuple(args.chunk_counts)
    )
    max_iters = (
        (64 if args.smoke else 128)
        if args.max_iterations is None
        else args.max_iterations
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not counts or any(n < 2 for n in counts):
        raise ValueError("chunk_counts must contain integers >= 2.")
    if max_iters < 1 or args.warmup < 0 or repeats < 1:
        raise ValueError("max_iterations >= 1, warmup >= 0, and repeats >= 1 required.")
    return BenchmarkConfig(
        chunk_counts=counts,
        max_iterations=max_iters,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records = [
        _benchmark_chunk_count(chunk_count, config) for chunk_count in config.chunk_counts
    ]
    return {
        "benchmark": "bond_stress_and_island_splitting",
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
