#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated persistent homology and diagram distance scaling benchmark.

Compares native ``phydrax-compute`` TDA kernels against pure-Python/JAX
fallbacks on Vietoris-Rips filtrations over deterministic point clouds for:

1. ``reduce_columns`` (F_2 boundary matrix reduction up to ``max_dimension``);
2. ``compute_h0_persistence_union_find`` (elder-rule H0 persistence);
3. ``diagram_bottleneck_distance`` (exact L-infinity matching threshold on H0 diagrams);
4. ``diagram_wasserstein_distance`` (2-Wasserstein bipartite assignment on H0 diagrams).

Run ``--sizes 16 24 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jax
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import phydrax.topology as topo
from benchmarks._io import write_json_atomic
from benchmarks._memory import host_allocation_peak
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    DurationDistribution,
    logical_array_bytes,
    measure_paired_alternating,
    measure_repeated,
    measure_synchronized,
)
from phydrax import _config_state as config_state, config as pxconfig
from phydrax._compute import _runtime as compute_runtime, compute_identity, load_compute
from phydrax._compute._tda import tda_compute_available
from phydrax.topology import (
    _persistence as topo_persistence,
    _reduction as topo_reduction,
)


EVIDENCE_FIELDS: tuple[str, ...] = (
    "backend",
    "environment",
    "command",
    "configuration",
    "native_compute",
    "records",
)
_DISABLED_COMPUTE_SENTINEL = "/__phydrax_benchmark_disabled__/libphydrax_compute.so"


def _finite(value: float, /) -> float | None:
    return float(value) if math.isfinite(value) else None


def _speedup(fallback_ms: float | None, native_ms: float | None, /) -> float | None:
    if (
        fallback_ms is None
        or native_ms is None
        or native_ms <= 0.0
        or not math.isfinite(fallback_ms)
        or not math.isfinite(native_ms)
    ):
        return None
    return fallback_ms / native_ms


@contextmanager
def _compute_execution_mode(use_native: bool, /) -> Generator[None, None, None]:
    """Run inside either the active native compute library or forced fallback."""
    if use_native:
        yield
        return
    previous_env = os.environ.get("PHYDRAX_COMPUTE_LIBRARY")
    with config_state._LOCK:
        had_config = "compute" in config_state._STATE.libraries
        previous_config = config_state._STATE.libraries.get("compute")
    pxconfig.configure(
        pxconfig.ProviderConfig(library_paths={"compute": _DISABLED_COMPUTE_SENTINEL})
    )
    os.environ["PHYDRAX_COMPUTE_LIBRARY"] = _DISABLED_COMPUTE_SENTINEL
    if compute_runtime.compute_available():
        raise RuntimeError(
            "Failed to disable native phydrax-compute library for fallback benchmark."
        )
    try:
        yield
    finally:
        if previous_env is None:
            os.environ.pop("PHYDRAX_COMPUTE_LIBRARY", None)
        else:
            os.environ["PHYDRAX_COMPUTE_LIBRARY"] = previous_env
        if had_config:
            pxconfig.configure(
                pxconfig.ProviderConfig(library_paths={"compute": previous_config})
            )
        else:
            with config_state._LOCK:
                config_state._STATE.libraries.pop("compute", None)


def _simplex_diameters(
    points: np.ndarray,
    simplices: tuple[jax.Array, ...],
    /,
) -> list[np.ndarray]:
    values: list[np.ndarray] = []
    for degree, array in enumerate(simplices):
        indices = np.asarray(array, dtype=np.int32)
        if degree == 0:
            values.append(np.zeros((indices.shape[0],), dtype=np.float64))
            continue
        coords = points[indices]
        diffs = coords[:, :, None, :] - coords[:, None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        values.append(np.max(dists, axis=(1, 2)))
    return values


def _build_vr_filtration(
    points: np.ndarray,
    radius: float,
    max_dimension: int,
    source_id: str,
    /,
) -> tuple[topo.CellFiltration, topo.CellSubcomplex, list[int]]:
    vr_policy = topo.PointCloudComplexPolicy(
        maximum_dimension=max_dimension,
        maximum_simplices=200_000,
    )
    vr = topo.vietoris_rips_complex(points, radius, policy=vr_policy)
    subcomplex = topo.CellSubcomplex.full(vr.topology)
    diameters = _simplex_diameters(points, vr.simplices)
    filtration = topo.CellFiltration(subcomplex, diameters, source_id=source_id)
    counts = [np.asarray(arr).shape[0] for arr in vr.simplices]
    return filtration, subcomplex, counts


def _prepare_mode(
    filtration_a: topo.CellFiltration,
    columns: list[dict[int, int]],
    field: topo.PrimeField,
    policy: topo.TopologyResourcePolicy,
    diagram_a: topo.PersistenceDiagram,
    diagram_b: topo.PersistenceDiagram,
    *,
    use_native: bool,
) -> dict[str, Any]:
    """Capture synchronized cold runs, host allocation peaks, and runner callables."""

    def _run_reduce() -> Any:
        with _compute_execution_mode(use_native):
            return topo_reduction.reduce_columns(
                columns,
                field,
                policy,
                track_transformations=False,
            )

    def _run_h0() -> topo.PersistenceDiagram:
        with _compute_execution_mode(use_native):
            return topo.compute_h0_persistence_union_find(filtration_a)

    def _run_bottleneck() -> Any:
        with _compute_execution_mode(use_native):
            return topo.diagram_bottleneck_distance(diagram_a, diagram_b)

    def _run_wasserstein() -> Any:
        with _compute_execution_mode(use_native):
            return topo.diagram_wasserstein_distance(
                diagram_a, diagram_b, order=2.0, ground_order=2.0
            )

    red_cold, red_cold_s = measure_synchronized(_run_reduce)
    _, red_host_peak = host_allocation_peak(_run_reduce)

    h0_cold, h0_cold_s = measure_synchronized(_run_h0)
    _, h0_host_peak = host_allocation_peak(_run_h0)

    bn_cold, bn_cold_s = measure_synchronized(_run_bottleneck)
    _, bn_host_peak = host_allocation_peak(_run_bottleneck)

    ws_cold, ws_cold_s = measure_synchronized(_run_wasserstein)
    _, ws_host_peak = host_allocation_peak(_run_wasserstein)

    return {
        "runners": {
            "reduce_columns": _run_reduce,
            "h0_union_find": _run_h0,
            "bottleneck_distance": _run_bottleneck,
            "wasserstein_distance": _run_wasserstein,
        },
        "meta": {
            "red_cold_s": red_cold_s,
            "red_pivot_count": len(red_cold.pivot_to_column),
            "red_operations": red_cold.stats.operations,
            "red_host_peak": red_host_peak,
            "h0_cold_s": h0_cold_s,
            "h0_interval_count": h0_cold.interval_count,
            "h0_logical_bytes": logical_array_bytes(h0_cold),
            "h0_host_peak": h0_host_peak,
            "bn_cold_s": bn_cold_s,
            "bn_distance": _finite(float(np.asarray(bn_cold.distance))),
            "bn_valid": bool(np.asarray(bn_cold.valid)),
            "bn_logical_bytes": logical_array_bytes(bn_cold),
            "bn_host_peak": bn_host_peak,
            "ws_cold_s": ws_cold_s,
            "ws_distance": _finite(float(np.asarray(ws_cold.distance))),
            "ws_valid": bool(np.asarray(ws_cold.valid)),
            "ws_logical_bytes": logical_array_bytes(ws_cold),
            "ws_host_peak": ws_host_peak,
        },
        "artifacts": {
            "pivots": dict(red_cold.pivot_to_column),
            "h0_births": np.asarray(h0_cold.birth_values, dtype=np.float64),
            "h0_deaths": np.asarray(h0_cold.death_values, dtype=np.float64),
            "bottleneck": float(np.asarray(bn_cold.distance)),
            "wasserstein": float(np.asarray(ws_cold.distance)),
        },
    }


def _build_mode_record(
    meta: Mapping[str, Any],
    warm: Mapping[str, DurationDistribution],
    /,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "reduce_columns": {
            "cold_ms": 1_000.0 * meta["red_cold_s"],
            "warm": warm["reduce_columns"].to_milliseconds_dict(),
            "pivot_count": meta["red_pivot_count"],
            "operations": meta["red_operations"],
            "host_allocation_peak_bytes": meta["red_host_peak"],
        },
        "h0_union_find": {
            "cold_ms": 1_000.0 * meta["h0_cold_s"],
            "warm": warm["h0_union_find"].to_milliseconds_dict(),
            "interval_count": meta["h0_interval_count"],
            "logical_output_bytes": meta["h0_logical_bytes"],
            "host_allocation_peak_bytes": meta["h0_host_peak"],
        },
        "bottleneck_distance": {
            "cold_ms": 1_000.0 * meta["bn_cold_s"],
            "warm": warm["bottleneck_distance"].to_milliseconds_dict(),
            "distance": meta["bn_distance"],
            "valid": meta["bn_valid"],
            "logical_output_bytes": meta["bn_logical_bytes"],
            "host_allocation_peak_bytes": meta["bn_host_peak"],
        },
        "wasserstein_distance": {
            "cold_ms": 1_000.0 * meta["ws_cold_s"],
            "warm": warm["wasserstein_distance"].to_milliseconds_dict(),
            "distance": meta["ws_distance"],
            "valid": meta["ws_valid"],
            "logical_output_bytes": meta["ws_logical_bytes"],
            "host_allocation_peak_bytes": meta["ws_host_peak"],
        },
    }


def _measure_size(
    num_points: int,
    *,
    radius: float,
    max_dimension: int,
    warmup: int,
    repeats: int,
    seed: int,
    has_native: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + num_points)
    # Sample stratified noisy points on a unit circle so both clouds are connected,
    # yield nontrivial Vietoris-Rips boundary matrices up to max_dimension for
    # reduce_columns, and produce finite, nontrivial H0 persistence diagrams for
    # the bottleneck and 2-Wasserstein distance benchmarks below.
    step = 2.0 * math.pi / num_points
    base_angles = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
    angles = base_angles + rng.uniform(-0.25 * step, 0.25 * step, size=(num_points,))
    noise_a = rng.normal(0.0, 0.05, size=(num_points, 2))
    points_a = np.column_stack((np.cos(angles), np.sin(angles))) + noise_a
    points_b = points_a + rng.normal(0.0, 0.03, size=points_a.shape)
    effective_radius = max(radius, 3.0 * math.sin(0.5 * step) + 0.25)

    field = topo.PrimeField(2)
    policy = topo.TopologyResourcePolicy(
        max_cells=500_000,
        max_boundary_nonzeros=5_000_000,
        max_reduction_entries=10_000_000,
        max_operations=200_000_000,
    )

    def _prepare_inputs() -> tuple[
        topo.CellFiltration,
        topo.CellFiltration,
        list[int],
        list[dict[int, int]],
        int,
        topo.PersistenceDiagram,
        topo.PersistenceDiagram,
    ]:
        filt_a, sub_a, counts = _build_vr_filtration(
            points_a, effective_radius, max_dimension, f"vr-a-{num_points}"
        )
        filt_b, _, _ = _build_vr_filtration(
            points_b, effective_radius, max_dimension, f"vr-b-{num_points}"
        )
        order_global = topo_persistence._ordered_cells(filt_a, sub_a.layout)[0]
        cols, nnz = topo_persistence._filtered_columns(
            sub_a, sub_a.layout, order_global, field, policy
        )
        diag_a = topo.compute_h0_persistence_union_find(filt_a)
        diag_b = topo.compute_h0_persistence_union_find(filt_b)
        return filt_a, filt_b, counts, cols, nnz, diag_a, diag_b

    (
        (
            filtration_a,
            filtration_b,
            simplex_counts,
            columns,
            boundary_nnz,
            diagram_a,
            diagram_b,
        ),
        prep_seconds,
    ) = measure_synchronized(_prepare_inputs)

    fallback_prep = _prepare_mode(
        filtration_a,
        columns,
        field,
        policy,
        diagram_a,
        diagram_b,
        use_native=False,
    )
    phase_names = (
        "reduce_columns",
        "h0_union_find",
        "bottleneck_distance",
        "wasserstein_distance",
    )

    if has_native:
        native_prep = _prepare_mode(
            filtration_a,
            columns,
            field,
            policy,
            diagram_a,
            diagram_b,
            use_native=True,
        )
        fallback_warm: dict[str, DurationDistribution] = {}
        native_warm: dict[str, DurationDistribution] = {}
        paired_schedules: dict[str, list[list[str]]] = {}
        for phase in phase_names:
            _, paired = measure_paired_alternating(
                [
                    ("fallback", fallback_prep["runners"][phase]),
                    ("native", native_prep["runners"][phase]),
                ],
                warmup=warmup,
                repeats=repeats,
            )
            fallback_warm[phase] = paired.distributions["fallback"]
            native_warm[phase] = paired.distributions["native"]
            paired_schedules[phase] = [list(order) for order in paired.order_schedule]

        fallback_rec = _build_mode_record(fallback_prep["meta"], fallback_warm)
        native_rec = _build_mode_record(native_prep["meta"], native_warm)
        fallback_art = fallback_prep["artifacts"]
        native_art = native_prep["artifacts"]

        comparison: dict[str, Any] = {
            "pairing": "alternating",
            "paired_order_schedules": paired_schedules,
            "pivots_exact_match": native_art["pivots"] == fallback_art["pivots"],
            "h0_deaths_max_abs_diff": _finite(
                float(
                    np.max(
                        np.abs(native_art["h0_deaths"] - fallback_art["h0_deaths"]),
                        initial=0.0,
                    )
                )
            ),
            "bottleneck_abs_diff": _finite(
                abs(native_art["bottleneck"] - fallback_art["bottleneck"])
            ),
            "wasserstein_abs_diff": _finite(
                abs(native_art["wasserstein"] - fallback_art["wasserstein"])
            ),
            "speedup": {
                "reduce_columns_warm": _speedup(
                    fallback_rec["reduce_columns"]["warm"]["median_ms"],
                    native_rec["reduce_columns"]["warm"]["median_ms"],
                ),
                "h0_union_find_warm": _speedup(
                    fallback_rec["h0_union_find"]["warm"]["median_ms"],
                    native_rec["h0_union_find"]["warm"]["median_ms"],
                ),
                "bottleneck_distance_warm": _speedup(
                    fallback_rec["bottleneck_distance"]["warm"]["median_ms"],
                    native_rec["bottleneck_distance"]["warm"]["median_ms"],
                ),
                "wasserstein_distance_warm": _speedup(
                    fallback_rec["wasserstein_distance"]["warm"]["median_ms"],
                    native_rec["wasserstein_distance"]["warm"]["median_ms"],
                ),
            },
        }
    else:
        fallback_warm = {}
        for phase in phase_names:
            _, dist = measure_repeated(
                fallback_prep["runners"][phase],
                warmup=warmup,
                repeats=repeats,
            )
            fallback_warm[phase] = dist
        fallback_rec = _build_mode_record(fallback_prep["meta"], fallback_warm)
        native_rec = {
            "status": "unavailable",
            "reason": "Install phydrax[compute] or set PHYDRAX_COMPUTE_LIBRARY.",
        }
        comparison = {"status": "native-unavailable"}

    return {
        "num_points": num_points,
        "radius": effective_radius,
        "simplex_counts": simplex_counts,
        "total_cells": sum(simplex_counts),
        "boundary_nnz": boundary_nnz,
        "diagram_degree": 0,
        "diagram_intervals": [diagram_a.interval_count, diagram_b.interval_count],
        "preparation_ms": 1_000.0 * prep_seconds,
        "logical_input_bytes": {
            "points_a": logical_array_bytes(points_a),
            "points_b": logical_array_bytes(points_b),
            "filtration_a": logical_array_bytes(filtration_a),
            "filtration_b": logical_array_bytes(filtration_b),
            "diagram_a": logical_array_bytes(diagram_a),
            "diagram_b": logical_array_bytes(diagram_b),
        },
        "native": native_rec,
        "fallback": fallback_rec,
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[24, 48, 80],
        help="Point-cloud vertex counts N for Vietoris-Rips filtrations.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.75,
        help="Vietoris-Rips connectivity radius on noisy unit-circle clouds.",
    )
    parser.add_argument(
        "--max-dimension",
        type=int,
        default=2,
        help="Maximum simplex dimension for Vietoris-Rips complex.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if (
        args.warmup < 0
        or args.repeats < 1
        or args.radius <= 0.0
        or args.max_dimension < 1
        or any(size < 6 for size in args.sizes)
    ):
        raise ValueError(
            "Require sizes >= 6, radius > 0, max_dimension >= 1, warmup >= 0, repeats >= 1."
        )

    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    driver = Path(__file__).resolve()
    identity = capture_benchmark_identity(driver.parents[1], driver, EVIDENCE_FIELDS)
    has_native = tda_compute_available()
    compute_lib = load_compute() if has_native else None

    sizes = sorted(set(args.sizes))
    records = [
        _measure_size(
            size,
            radius=args.radius,
            max_dimension=args.max_dimension,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            has_native=has_native,
        )
        for size in sizes
    ]

    payload: dict[str, Any] = {
        "identity": identity.to_dict(),
        "backend": jax.default_backend(),
        "environment": capture_environment().to_dict(),
        "command": [sys.executable, *sys.argv],
        "configuration": {
            "sizes": sizes,
            "radius": args.radius,
            "max_dimension": args.max_dimension,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "dtype": "float64",
        },
        "native_compute": {
            "tda_compute_available": has_native,
            "identity": compute_identity() if has_native else None,
            "version": None if compute_lib is None else compute_lib.version,
            "build_hash": None if compute_lib is None else compute_lib.build_hash,
            "blas_registered": (
                None if compute_lib is None else compute_lib.blas_registered
            ),
            "has_xla_ffi": None if compute_lib is None else compute_lib.has_xla_ffi,
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
