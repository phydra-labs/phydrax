#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated persistent homology and diagram distance scaling benchmark.

Compares native ``phydrax-compute`` TDA kernels against pure-Python/JAX
fallbacks on Vietoris-Rips filtrations over deterministic point clouds for:

1. ``reduce_columns`` (F_2 boundary matrix reduction);
2. ``compute_h0_persistence_union_find`` (elder-rule H0 persistence);
3. ``diagram_bottleneck_distance`` (exact L-infinity matching threshold);
4. ``diagram_wasserstein_distance`` (2-Wasserstein bipartite assignment).

Run ``--sizes 16 24 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Generator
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
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    measure_repeated,
)
from phydrax import config as pxconfig
from phydrax._compute import _runtime as compute_runtime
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


def _no_sync(_value: object, /) -> None:
    return None


@contextmanager
def _compute_execution_mode(use_native: bool, /) -> Generator[None, None, None]:
    """Run inside either the active native compute library or forced fallback."""
    if use_native:
        yield
        return
    previous = os.environ.get("PHYDRAX_COMPUTE_LIBRARY")
    os.environ["PHYDRAX_COMPUTE_LIBRARY"] = (
        "/__phydrax_benchmark_disabled__/libphydrax_compute.so"
    )
    compute_runtime._resolve.cache_clear()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PHYDRAX_COMPUTE_LIBRARY", None)
        else:
            os.environ["PHYDRAX_COMPUTE_LIBRARY"] = previous
        compute_runtime._resolve.cache_clear()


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
    counts = [int(np.asarray(arr).shape[0]) for arr in vr.simplices]
    return filtration, subcomplex, counts


def _benchmark_mode(
    filtration_a: topo.CellFiltration,
    columns: list[dict[int, int]],
    field: topo.PrimeField,
    policy: topo.TopologyResourcePolicy,
    diagram_a: topo.PersistenceDiagram,
    diagram_b: topo.PersistenceDiagram,
    *,
    use_native: bool,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with _compute_execution_mode(use_native):
        # 1. Column reduction
        t0 = time.perf_counter()
        red_cold = topo_reduction.reduce_columns(
            columns,
            field,
            policy,
            track_transformations=False,
        )
        red_cold_s = time.perf_counter() - t0
        _, red_warm = measure_repeated(
            lambda: topo_reduction.reduce_columns(
                columns,
                field,
                policy,
                track_transformations=False,
            ),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

        # 2. H0 union-find persistence
        t0 = time.perf_counter()
        h0_cold = topo.compute_h0_persistence_union_find(filtration_a)
        h0_cold_s = time.perf_counter() - t0
        _, h0_warm = measure_repeated(
            lambda: topo.compute_h0_persistence_union_find(filtration_a),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

        # 3. Diagram bottleneck distance
        t0 = time.perf_counter()
        bn_cold = topo.diagram_bottleneck_distance(diagram_a, diagram_b)
        bn_cold_s = time.perf_counter() - t0
        _, bn_warm = measure_repeated(
            lambda: topo.diagram_bottleneck_distance(diagram_a, diagram_b),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

        # 4. Diagram 2-Wasserstein distance
        t0 = time.perf_counter()
        ws_cold = topo.diagram_wasserstein_distance(
            diagram_a, diagram_b, order=2.0, ground_order=2.0
        )
        ws_cold_s = time.perf_counter() - t0
        _, ws_warm = measure_repeated(
            lambda: topo.diagram_wasserstein_distance(
                diagram_a, diagram_b, order=2.0, ground_order=2.0
            ),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )

    record: dict[str, Any] = {
        "status": "ok",
        "reduce_columns": {
            "cold_ms": 1_000.0 * red_cold_s,
            "warm": red_warm.to_milliseconds_dict(),
            "pivot_count": len(red_cold.pivot_to_column),
            "operations": red_cold.stats.operations,
        },
        "h0_union_find": {
            "cold_ms": 1_000.0 * h0_cold_s,
            "warm": h0_warm.to_milliseconds_dict(),
            "interval_count": h0_cold.interval_count,
        },
        "bottleneck_distance": {
            "cold_ms": 1_000.0 * bn_cold_s,
            "warm": bn_warm.to_milliseconds_dict(),
            "distance": _finite(float(np.asarray(bn_cold.distance))),
            "valid": bool(np.asarray(bn_cold.valid)),
        },
        "wasserstein_distance": {
            "cold_ms": 1_000.0 * ws_cold_s,
            "warm": ws_warm.to_milliseconds_dict(),
            "distance": _finite(float(np.asarray(ws_cold.distance))),
            "valid": bool(np.asarray(ws_cold.valid)),
        },
    }
    artifacts: dict[str, Any] = {
        "pivots": dict(red_cold.pivot_to_column),
        "h0_births": np.asarray(h0_cold.birth_values, dtype=np.float64),
        "h0_deaths": np.asarray(h0_cold.death_values, dtype=np.float64),
        "bottleneck": float(np.asarray(bn_cold.distance)),
        "wasserstein": float(np.asarray(ws_cold.distance)),
    }
    return record, artifacts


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
    # Sample stratified noisy points on a unit circle so both clouds are connected
    # and yield finite, nontrivial H0/H1 persistence diagrams at every size N.
    step = 2.0 * math.pi / num_points
    base_angles = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
    angles = base_angles + rng.uniform(-0.25 * step, 0.25 * step, size=(num_points,))
    noise_a = rng.normal(0.0, 0.05, size=(num_points, 2))
    points_a = np.column_stack((np.cos(angles), np.sin(angles))) + noise_a
    points_b = points_a + rng.normal(0.0, 0.03, size=points_a.shape)
    effective_radius = max(radius, 3.0 * math.sin(0.5 * step) + 0.25)

    t_prep = time.perf_counter()
    filtration_a, sub_a, simplex_counts = _build_vr_filtration(
        points_a, effective_radius, max_dimension, f"vr-a-{num_points}"
    )
    filtration_b, _, _ = _build_vr_filtration(
        points_b, effective_radius, max_dimension, f"vr-b-{num_points}"
    )
    field = topo.PrimeField(2)
    policy = topo.TopologyResourcePolicy(
        max_cells=500_000,
        max_boundary_nonzeros=5_000_000,
        max_reduction_entries=10_000_000,
        max_operations=200_000_000,
    )
    order_global = topo_persistence._ordered_cells(filtration_a, sub_a.layout)[0]
    columns, boundary_nnz = topo_persistence._filtered_columns(
        sub_a, sub_a.layout, order_global, field, policy
    )
    diagram_a = topo.compute_h0_persistence_union_find(filtration_a)
    diagram_b = topo.compute_h0_persistence_union_find(filtration_b)
    prep_seconds = time.perf_counter() - t_prep

    fallback_rec, fallback_art = _benchmark_mode(
        filtration_a,
        columns,
        field,
        policy,
        diagram_a,
        diagram_b,
        use_native=False,
        warmup=warmup,
        repeats=repeats,
    )
    if has_native:
        native_rec, native_art = _benchmark_mode(
            filtration_a,
            columns,
            field,
            policy,
            diagram_a,
            diagram_b,
            use_native=True,
            warmup=warmup,
            repeats=repeats,
        )
        comparison: dict[str, Any] = {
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
        "diagram_intervals": [diagram_a.interval_count, diagram_b.interval_count],
        "preparation_ms": 1_000.0 * prep_seconds,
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
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
