#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for sparse halo-block MAC fluid operators.

Sweeps active sparse block fraction across a 3-D tiled domain and measures host
preparation, JAX lowering, XLA compilation, and warmed steady-state execution
for:

1. ``HaloSparseBlockTopologyPlan`` 26-neighbor halo exchange (``sync_block_halos``).
2. ``PreparedSparseMACAdvection`` clamped MacCormack scalar advection.
3. ``PreparedSparseMultigridPoisson`` V-cycle multigrid velocity projection.

Reports active-fraction memory savings versus a dense 3-D grid, divergence
reduction ratios, and active voxel throughput.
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
from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.finite_volume import (
    PreparedSparseMACAdvection,
    PreparedSparseMultigridPoisson,
    SparseMACAdvectionPlan,
    SparseMultigridPoissonPlan,
)
from phydrax.discretization.spatial import (
    HaloSparseBlockTopologyPlan,
    HaloSparseBlockTopologyState,
    sync_block_halos,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the sparse MAC multigrid benchmark."""

    grid_n: int
    block_n: int
    active_fractions: tuple[float, ...]
    vcycles: int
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
    active_voxels: int,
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
    voxels_per_s = (
        None if median_s is None or median_s <= 0.0 else active_voxels / median_s
    )
    record: dict[str, Any] = {
        "phase": name,
        "active_voxels": active_voxels,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "active_voxels_per_second": voxels_per_s,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _select_centered_blocks(blocks_per_axis: int, fraction: float) -> np.ndarray:
    total = blocks_per_axis**3
    target = max(1, min(total, round(fraction * total)))
    coords = np.asarray(
        [
            (x, y, z)
            for x in range(blocks_per_axis)
            for y in range(blocks_per_axis)
            for z in range(blocks_per_axis)
        ],
        dtype=np.int32,
    )
    center = 0.5 * (blocks_per_axis - 1)
    dist2 = np.sum((coords.astype(np.float64) - center) ** 2, axis=-1)
    order = np.argsort(dist2, kind="stable")
    return coords[order[:target]]


def _build_sparse_topology(
    *,
    grid_n: int,
    block_n: int,
    active_coords: np.ndarray,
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
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        active_coords.shape[0],
        layout=index_space.primary_entity_layout,
    )
    halo_plan = HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=1,
        default_boundary_mode="ambient",
    )
    state = halo_plan.build_from_block_coordinates(
        jnp.asarray(active_coords, dtype=jnp.int32)
    )
    return halo_plan, state


def _benchmark_fraction(
    fraction: float,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    blocks_per_axis = config.grid_n // config.block_n
    total_blocks = blocks_per_axis**3
    active_coords = _select_centered_blocks(blocks_per_axis, fraction)
    active_blocks = active_coords.shape[0]
    active_voxels = active_blocks * (config.block_n**3)

    (halo_plan, state), topo_build_s = measure_host(
        lambda: _build_sparse_topology(
            grid_n=config.grid_n,
            block_n=config.block_n,
            active_coords=active_coords,
        )
    )
    advection, adv_prep_s = measure_host(
        lambda: SparseMACAdvectionPlan(
            halo_plan,
            scheme="maccormack",
            sampling_mode="halo-local",
        ).prepare()
    )
    poisson, pois_prep_s = measure_host(
        lambda: SparseMultigridPoissonPlan(
            halo_plan,
            boundary_mode="ambient",
            smoother="red-black-gauss-seidel",
            outer_solver="stationary-cycle",
            cycles=config.vcycles,
            relative_tolerance=1.0e-5,
        ).prepare(state)
    )

    xyz = state.voxel_coordinates(dtype=jnp.float64)
    two_pi = 2.0 * math.pi
    r2 = (xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.5) ** 2 + (xyz[..., 2] - 0.5) ** 2
    scalar = jnp.exp(-r2 / jnp.asarray(2.0 * 0.16 * 0.16, dtype=jnp.float64))
    velocity = jnp.stack(
        (
            jnp.sin(two_pi * xyz[..., 0]) * jnp.cos(two_pi * xyz[..., 1]),
            jnp.sin(two_pi * xyz[..., 1]) * jnp.cos(two_pi * xyz[..., 2]),
            jnp.sin(two_pi * xyz[..., 2]) * jnp.cos(two_pi * xyz[..., 0]),
        ),
        axis=-1,
    )
    dt = jnp.asarray(0.5 / float(config.grid_n), dtype=jnp.float64)

    def _halo_sync(args: tuple[HaloSparseBlockTopologyState, Array]) -> Array:
        st, field = args
        return sync_block_halos(st, field, ambient_value=0.0, boundary_mode="ambient")

    padded_out, halo_record = _measure_compiled_phase(
        "halo_sync",
        _halo_sync,
        (state, scalar),
        warmup=config.warmup,
        repeats=config.repeats,
        active_voxels=active_voxels,
    )

    def _advect(
        args: tuple[
            PreparedSparseMACAdvection,
            HaloSparseBlockTopologyState,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array, Array]:
        adv, st, field, vel, step_dt = args
        res = adv.advect_scalar(st, field, vel, step_dt)
        return res.values, res.successful, res.max_cfl

    (_adv_val, adv_ok, adv_cfl), adv_record = _measure_compiled_phase(
        "sparse_mac_advection",
        _advect,
        (advection, state, scalar, velocity, dt),
        warmup=config.warmup,
        repeats=config.repeats,
        active_voxels=active_voxels,
    )

    def _project(
        args: tuple[PreparedSparseMultigridPoisson, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        pois, vel, step_dt = args
        res = pois.project_velocity(vel, dt=step_dt, density=1.0)
        return (
            res.projected_velocity,
            res.successful,
            res.converged,
            res.divergence_before_l2,
            res.divergence_after_l2,
        )

    (_proj_vel, pois_ok, pois_conv, div_before, div_after), pois_record = (
        _measure_compiled_phase(
            "sparse_multigrid_poisson",
            _project,
            (poisson, velocity, dt),
            warmup=config.warmup,
            repeats=config.repeats,
            active_voxels=active_voxels,
        )
    )

    dense_scalar_bytes = (config.grid_n**3) * np.dtype(np.float64).itemsize
    sparse_scalar_bytes = logical_array_bytes(scalar)
    div_b = float(np.asarray(div_before))
    div_a = float(np.asarray(div_after))
    div_ratio = div_a / div_b if div_b > 0.0 else 0.0

    return {
        "requested_active_fraction": fraction,
        "actual_active_fraction": float(active_blocks) / float(total_blocks),
        "grid_n": config.grid_n,
        "block_n": config.block_n,
        "total_blocks": total_blocks,
        "active_blocks": active_blocks,
        "active_voxels": active_voxels,
        "multigrid_levels": poisson.level_count,
        "host_preparation": {
            "topology_build_seconds": topo_build_s,
            "advection_prepare_seconds": adv_prep_s,
            "poisson_prepare_seconds": pois_prep_s,
        },
        "memory": {
            "dense_scalar_field_bytes": dense_scalar_bytes,
            "sparse_scalar_field_bytes": sparse_scalar_bytes,
            "sparse_padded_field_bytes": logical_array_bytes(padded_out),
            "dense_to_sparse_scalar_ratio": float(dense_scalar_bytes)
            / float(max(sparse_scalar_bytes, 1)),
            "poisson_prepared_bytes": logical_array_bytes(poisson),
        },
        "phases": {
            "halo_sync": halo_record,
            "mac_advection": adv_record,
            "multigrid_poisson": pois_record,
        },
        "diagnostics": {
            "advection_successful": bool(np.asarray(adv_ok)),
            "advection_max_cfl": float(np.asarray(adv_cfl)),
            "poisson_successful": bool(np.asarray(pois_ok)),
            "poisson_converged": bool(np.asarray(pois_conv)),
            "divergence_before_l2": div_b,
            "divergence_after_l2": div_a,
            "divergence_reduction_ratio": div_ratio,
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke sweep (16^3 grid, active fractions 0.25 and 1.0).",
    )
    parser.add_argument("--grid-n", type=int, default=None)
    parser.add_argument("--block-n", type=int, default=4)
    parser.add_argument("--active-fractions", type=float, nargs="+", default=None)
    parser.add_argument("--vcycles", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    grid_n = (16 if args.smoke else 32) if args.grid_n is None else args.grid_n
    fractions = (
        ((0.25, 1.0) if args.smoke else (0.10, 0.25, 0.50, 0.75, 1.00))
        if args.active_fractions is None
        else tuple(args.active_fractions)
    )
    vcycles = (6 if args.smoke else 8) if args.vcycles is None else args.vcycles
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if grid_n < args.block_n or grid_n % args.block_n != 0:
        raise ValueError("grid_n must be a positive multiple of block_n.")
    if not fractions or any(not (0.0 < f <= 1.0) for f in fractions):
        raise ValueError("active_fractions must lie in (0, 1].")
    if vcycles < 1 or args.warmup < 0 or repeats < 1:
        raise ValueError("vcycles >= 1, warmup >= 0, and repeats >= 1 required.")
    return BenchmarkConfig(
        grid_n=grid_n,
        block_n=args.block_n,
        active_fractions=fractions,
        vcycles=vcycles,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records = [
        _benchmark_fraction(fraction, config) for fraction in config.active_fractions
    ]
    return {
        "benchmark": "sparse_mac_multigrid_scaling",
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
