#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated scaling benchmark for zero-host-sync device-sparse radar DSP.

Measures host plan preparation, JAX lowering, XLA compilation, warmed steady-state
execution, compiler memory/cost analysis, and logical retained bytes across
range-Doppler grid dimensions and array snapshot counts for the fused chain:

    Range-Doppler CFAR cascade -> device-sparse gather -> DOA (MVDR / MUSIC / ESPRIT) -> Masked DBSCAN

Every stage operates strictly on fixed-capacity masked device tensors without host
synchronization inside the compiled executable.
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
from benchmarks._memory import fitted_scaling_exponent
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.sensing import (
    CFARPlan,
    CFARStatus,
    DBSCANStatus,
    DOAMethod,
    MaskedDBSCANPlan,
    RangeDopplerCFARCascadePlan,
    SpatialSpectrumPlan,
    ula_steering_matrix,
)


_T = TypeVar("_T")
_DEFAULT_DOA_METHODS: tuple[DOAMethod, ...] = ("mvdr", "music", "esprit-1d")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the device-sparse radar DSP benchmark."""

    grid_sizes: tuple[int, ...]
    snapshot_counts: tuple[int, ...]
    doa_methods: tuple[DOAMethod, ...]
    num_elements: int
    max_detections: int
    max_clusters: int
    angle_grid_size: int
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


def _measure_compiled_phase(
    phase: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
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
    return result, {
        "phase": phase,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }


def _synthesize_radar_datacube(
    range_bins: int,
    doppler_bins: int,
    num_elements: int,
    snapshot_count: int,
    seed: int,
) -> tuple[Array, Array]:
    """Synthesize a (R, D, M, K) complex array datacube with two clustered targets."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(2.0)
    noise_re = rng.normal(
        0.0, scale, size=(range_bins, doppler_bins, num_elements, snapshot_count)
    )
    noise_im = rng.normal(
        0.0, scale, size=(range_bins, doppler_bins, num_elements, snapshot_count)
    )
    cube = (noise_re + 1j * noise_im).astype(np.complex128)

    # Inject two spatially distinct multi-cell target clusters with known ULA azimuths.
    r0 = max(6, range_bins // 3)
    d0 = max(6, doppler_bins // 3)
    r1 = min(range_bins - 7, (2 * range_bins) // 3)
    d1 = min(doppler_bins - 7, (2 * doppler_bins) // 3)
    targets: tuple[tuple[int, int, float, float], ...] = (
        (r0, d0, -0.25, 18.0),
        (r0 + 1, d0, -0.24, 15.0),
        (r0, d0 + 1, -0.26, 14.0),
        (r1, d1, 0.30, 18.0),
        (r1 + 1, d1, 0.31, 15.0),
        (r1, d1 + 1, 0.29, 14.0),
    )
    angles_all = np.asarray([t[2] for t in targets], dtype=np.float64)
    steering_all = np.asarray(ula_steering_matrix(angles_all, num_elements))
    for idx, (rb, db, _az, amp) in enumerate(targets):
        src_re = rng.normal(0.0, scale, size=(snapshot_count,))
        src_im = rng.normal(0.0, scale, size=(snapshot_count,))
        source = amp * (src_re + 1j * src_im)
        cube[rb, db] = cube[rb, db] + np.outer(steering_all[:, idx], source)

    cube_jax = jnp.asarray(cube, dtype=jnp.complex128)
    rd_power = jnp.mean(jnp.real(cube_jax * jnp.conj(cube_jax)), axis=(-2, -1)).astype(
        jnp.float64
    )
    return cube_jax, rd_power


def _build_plans(
    doa_method: DOAMethod,
    config: BenchmarkConfig,
) -> tuple[
    RangeDopplerCFARCascadePlan, SpatialSpectrumPlan, MaskedDBSCANPlan, Array | None
]:
    doppler_cfar = CFARPlan(
        variant="ca",
        guard_cells=1,
        training_cells=4,
        false_alarm_rate=1.0e-4,
        max_detections=config.max_detections,
        boundary="circular",
    )
    range_cfar = CFARPlan(
        variant="ca",
        guard_cells=1,
        training_cells=4,
        false_alarm_rate=1.0e-4,
        max_detections=config.max_detections,
        boundary="clip",
    )
    cfar_plan = RangeDopplerCFARCascadePlan(
        doppler_cfar,
        range_cfar,
        max_detections=config.max_detections,
        peak_suppression=False,
    )
    doa_plan = SpatialSpectrumPlan(
        method=doa_method,
        num_sources=1,
        max_sources=1,
        forward_backward=True,
        shrinkage="diagonal-loading",
        diagonal_loading=1.0e-4,
    )
    dbscan_plan = MaskedDBSCANPlan(
        eps=0.18,
        min_points=2,
        metric="euclidean",
        max_clusters=config.max_clusters,
    )
    angles_rad: Array | None = (
        None
        if doa_method == "esprit-1d"
        else jnp.linspace(-1.0, 1.0, config.angle_grid_size, dtype=jnp.float64)
    )
    return cfar_plan, doa_plan, dbscan_plan, angles_rad


def _benchmark_cell(
    grid_size: int,
    snapshot_count: int,
    config: BenchmarkConfig,
) -> list[dict[str, Any]]:
    range_bins = grid_size
    doppler_bins = grid_size
    cube, rd_power = _synthesize_radar_datacube(
        range_bins,
        doppler_bins,
        config.num_elements,
        snapshot_count,
        config.seed + 131 * grid_size + 17 * snapshot_count,
    )
    inv_r = jnp.asarray(1.0 / float(max(range_bins - 1, 1)), dtype=jnp.float64)
    inv_d = jnp.asarray(1.0 / float(max(doppler_bins - 1, 1)), dtype=jnp.float64)

    records: list[dict[str, Any]] = []
    for doa_method in config.doa_methods:
        (cfar_plan, doa_plan, dbscan_plan, angles_rad), plan_prepare_seconds = (
            measure_host(lambda m=doa_method: _build_plans(m, config))
        )

        # Stage 1 standalone: Range-Doppler CFAR cascade.
        def _stage_cfar(
            args: tuple[RangeDopplerCFARCascadePlan, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array]:
            plan, power_map = args
            det = plan.detect(power_map, input_is_power=True)
            return (
                det.valid_mask,
                det.indices,
                det.snr_linear,
                det.valid_count,
                det.overflow,
                det.status,
            )

        cfar_out, cfar_stage = _measure_compiled_phase(
            "cfar_cascade",
            _stage_cfar,
            (cfar_plan, rd_power),
            warmup=config.warmup,
            repeats=config.repeats,
        )
        valid_mask_ref, indices_ref, snr_ref, _, _, _ = cfar_out
        sparse_snaps_ref = cube[indices_ref[:, 0], indices_ref[:, 1]]

        # Stage 2 standalone: Device-sparse DOA on fixed-capacity gathered snapshots.
        def _stage_doa(
            args: tuple[SpatialSpectrumPlan, Array, Array, Array | None],
        ) -> tuple[Array, Array]:
            plan, snaps, mask, grid = args
            doa = plan.estimate_sparse(snaps, mask, angles_rad=grid)
            return doa.azimuths_rad, doa.successful

        doa_out, doa_stage = _measure_compiled_phase(
            f"doa_sparse_{doa_method}",
            _stage_doa,
            (doa_plan, sparse_snaps_ref, valid_mask_ref, angles_rad),
            warmup=config.warmup,
            repeats=config.repeats,
        )
        az_ref, _ = doa_out
        features_ref = jnp.stack(
            (
                indices_ref[:, 0].astype(jnp.float64) * inv_r,
                indices_ref[:, 1].astype(jnp.float64) * inv_d,
                az_ref[:, 0],
            ),
            axis=-1,
        )

        # Stage 3 standalone: Fixed-capacity Masked DBSCAN clustering.
        def _stage_dbscan(
            args: tuple[MaskedDBSCANPlan, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array]:
            plan, pts, mask, wts = args
            res = plan.cluster(pts, valid_mask=mask, weights=wts)
            return (
                res.labels,
                res.cluster_count,
                res.cluster_centroids,
                res.overflow,
                res.status,
            )

        _, dbscan_stage = _measure_compiled_phase(
            "masked_dbscan",
            _stage_dbscan,
            (dbscan_plan, features_ref, valid_mask_ref, snr_ref),
            warmup=config.warmup,
            repeats=config.repeats,
        )

        # Fused zero-host-sync end-to-end pipeline: CFAR -> gather -> DOA -> DBSCAN.
        def _fused_pipeline(
            args: tuple[
                RangeDopplerCFARCascadePlan,
                SpatialSpectrumPlan,
                MaskedDBSCANPlan,
                Array,
                Array | None,
            ],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
            c_plan, d_plan, cl_plan, datacube, grid = args
            power_map = jnp.mean(
                jnp.real(datacube * jnp.conj(datacube)), axis=(-2, -1)
            ).astype(jnp.float64)
            det = c_plan.detect(power_map, input_is_power=True)
            gathered = datacube[det.indices[:, 0], det.indices[:, 1]]
            doa = d_plan.estimate_sparse(gathered, det.valid_mask, angles_rad=grid)
            pts = jnp.stack(
                (
                    det.indices[:, 0].astype(jnp.float64) * inv_r,
                    det.indices[:, 1].astype(jnp.float64) * inv_d,
                    doa.azimuths_rad[:, 0],
                ),
                axis=-1,
            )
            clusters = cl_plan.cluster(
                pts, valid_mask=det.valid_mask, weights=det.snr_linear
            )
            return (
                det.valid_count,
                det.overflow,
                det.status,
                doa.azimuths_rad,
                doa.successful,
                clusters.cluster_count,
                clusters.cluster_centroids,
                clusters.status,
            )

        fused_out, fused_stage = _measure_compiled_phase(
            f"fused_cfar_{doa_method}_dbscan",
            _fused_pipeline,
            (cfar_plan, doa_plan, dbscan_plan, cube, angles_rad),
            warmup=config.warmup,
            repeats=config.repeats,
        )
        (
            valid_count,
            cfar_overflow,
            cfar_status,
            azimuths_rad,
            doa_successful,
            cluster_count,
            cluster_centroids,
            dbscan_status,
        ) = fused_out

        fused_median_s = fused_stage["execution"]["median_ms"]
        cells_per_s = (
            None
            if fused_median_s is None or fused_median_s <= 0.0
            else (range_bins * doppler_bins) / (fused_median_s * 1.0e-3)
        )
        records.append(
            {
                "range_bins": range_bins,
                "doppler_bins": doppler_bins,
                "grid_cells": range_bins * doppler_bins,
                "num_elements": config.num_elements,
                "snapshot_count": snapshot_count,
                "max_detections": config.max_detections,
                "max_clusters": config.max_clusters,
                "doa_method": doa_method,
                "angle_grid_size": (
                    0 if doa_method == "esprit-1d" else config.angle_grid_size
                ),
                "host_plan_prepare_seconds": plan_prepare_seconds,
                "datacube_logical_bytes": logical_array_bytes(cube),
                "plan_ids": {
                    "cfar": cfar_plan.plan_id,
                    "doa": doa_plan.plan_id,
                    "dbscan": dbscan_plan.plan_id,
                },
                "fused_pipeline": fused_stage,
                "fused_cells_per_second": cells_per_s,
                "stages": {
                    "cfar_cascade": cfar_stage,
                    "doa_sparse": doa_stage,
                    "masked_dbscan": dbscan_stage,
                },
                "diagnostics": {
                    "cfar_valid_count": int(np.asarray(valid_count)),
                    "cfar_overflow": bool(np.asarray(cfar_overflow)),
                    "cfar_status_ok": int(np.asarray(cfar_status))
                    == int(CFARStatus.SUCCESS),
                    "doa_all_successful": bool(
                        np.all(np.asarray(doa_successful, dtype=np.bool_))
                    ),
                    "dbscan_cluster_count": int(np.asarray(cluster_count)),
                    "dbscan_status_ok": int(np.asarray(dbscan_status))
                    == int(DBSCANStatus.SUCCESS),
                    "all_outputs_finite": bool(
                        np.all(np.isfinite(np.asarray(azimuths_rad, dtype=np.float64)))
                        and np.all(
                            np.isfinite(np.asarray(cluster_centroids, dtype=np.float64))
                        )
                    ),
                },
            }
        )
    return records


def _capacity_scaling_summary(
    records: list[dict[str, Any]],
    config: BenchmarkConfig,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    if len(config.grid_sizes) >= 2:
        largest_snaps = max(config.snapshot_counts)
        grid_exponents: dict[str, float] = {}
        for method in config.doa_methods:
            subset = sorted(
                (
                    r
                    for r in records
                    if r["doa_method"] == method and r["snapshot_count"] == largest_snaps
                ),
                key=lambda item: int(item["grid_cells"]),
            )
            cells = [int(r["grid_cells"]) for r in subset]
            temps = [r["fused_pipeline"]["compiler"]["temporary_bytes"] for r in subset]
            if len(cells) >= 2 and all(isinstance(v, int) and v > 0 for v in temps):
                grid_exponents[method] = fitted_scaling_exponent(
                    cells, [int(v) for v in temps]
                )
        if grid_exponents:
            summary["fused_temp_bytes_exponent_vs_grid_cells"] = grid_exponents
            summary["grid_scaling_snapshot_count"] = largest_snaps
    return summary


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a minimal single-capacity smoke sweep (32x32 grid, 16 snapshots).",
    )
    parser.add_argument(
        "--grid-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Square range/Doppler grid sizes N (N x N; default: 32 for --smoke, else 32 64 96).",
    )
    parser.add_argument(
        "--snapshot-counts",
        type=int,
        nargs="+",
        default=None,
        help="Array snapshot counts K (default: 16 for --smoke, else 16 32 64).",
    )
    parser.add_argument(
        "--doa-methods",
        choices=_DEFAULT_DOA_METHODS,
        nargs="+",
        default=None,
        help="Defaults to mvdr and music on accelerators; CPU also benchmarks esprit-1d.",
    )
    parser.add_argument("--num-elements", type=int, default=8)
    parser.add_argument("--max-detections", type=int, default=None)
    parser.add_argument("--max-clusters", type=int, default=8)
    parser.add_argument("--angle-grid-size", type=int, default=181)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    grid_sizes = (
        ((32,) if args.smoke else (32, 64, 96))
        if args.grid_sizes is None
        else tuple(args.grid_sizes)
    )
    snapshot_counts = (
        ((16,) if args.smoke else (16, 32, 64))
        if args.snapshot_counts is None
        else tuple(args.snapshot_counts)
    )
    cpu = jax.default_backend() == "cpu"
    doa_methods: tuple[DOAMethod, ...] = (
        tuple(method for method in _DEFAULT_DOA_METHODS if cpu or method != "esprit-1d")
        if args.doa_methods is None
        else tuple(args.doa_methods)
    )
    if not cpu and "esprit-1d" in doa_methods:
        parser.error("esprit-1d requires the CPU Schur provider; use JAX_PLATFORMS=cpu")
    max_detections = (
        (16 if args.smoke else 32) if args.max_detections is None else args.max_detections
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not grid_sizes or any(g < 16 for g in grid_sizes):
        raise ValueError("grid_sizes must contain integers >= 16.")
    if not snapshot_counts or any(k < 4 for k in snapshot_counts):
        raise ValueError("snapshot_counts must contain integers >= 4.")
    if (
        args.num_elements < 4
        or max_detections < 4
        or args.max_clusters < 2
        or args.angle_grid_size < 16
        or args.warmup < 0
        or repeats < 1
    ):
        raise ValueError("Invalid array, capacity, or timing configuration.")
    return BenchmarkConfig(
        grid_sizes=grid_sizes,
        snapshot_counts=snapshot_counts,
        doa_methods=doa_methods,
        num_elements=args.num_elements,
        max_detections=max_detections,
        max_clusters=args.max_clusters,
        angle_grid_size=args.angle_grid_size,
        seed=args.seed,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for grid_size in config.grid_sizes:
        for snapshot_count in config.snapshot_counts:
            records.extend(_benchmark_cell(grid_size, snapshot_count, config))
    return {
        "benchmark": "radar_sparse_dsp",
        "smoke": config.smoke,
        "environment": capture_environment().to_dict(),
        "configuration": {
            "grid_sizes": list(config.grid_sizes),
            "snapshot_counts": list(config.snapshot_counts),
            "doa_methods": list(config.doa_methods),
            "num_elements": config.num_elements,
            "max_detections": config.max_detections,
            "max_clusters": config.max_clusters,
            "angle_grid_size": config.angle_grid_size,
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
