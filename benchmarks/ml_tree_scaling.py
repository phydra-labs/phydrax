#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated ML host tree and clustering scaling benchmark.

Compares native ``phydrax-compute`` host ML kernels against pure-Python/JAX
fallbacks across configurable sample counts ``N`` for:

1. Hard CART regression (``DecisionTreeRegressor``);
2. Gradient-boosted decision trees (``GradientBoostingRegressor``);
3. Ward agglomerative clustering (``AgglomerativeClustering``);
4. Density-based clustering (``DBSCAN``).

Run ``--sizes 48 96 --repeats 2`` for a fast smoke check.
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
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import phydrax.ml as ml
import phydrax.ml.clustering as ml_clustering
import phydrax.ml.tree as ml_tree
from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    measure_repeated,
)
from phydrax import config as pxconfig
from phydrax._compute import _runtime as compute_runtime
from phydrax._compute._ml import ml_compute_available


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


def _generate_dataset(
    num_samples: int,
    num_features: int,
    num_clusters: int,
    seed: int,
    /,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed + num_samples)
    centers = rng.uniform(-3.0, 3.0, size=(num_clusters, num_features))
    assignments = np.arange(num_samples, dtype=np.int32) % num_clusters
    features_np = centers[assignments] + rng.normal(
        0.0, 0.45, size=(num_samples, num_features)
    )
    targets_np = (
        np.sin(features_np[:, 0])
        + 0.5 * features_np[:, 1 % num_features]
        - 0.25 * (features_np[:, 2 % num_features] ** 2)
        + 0.05 * rng.standard_normal((num_samples,), dtype=np.float64)
    )
    features = jnp.asarray(features_np, dtype=jnp.float64)
    targets = jnp.asarray(targets_np, dtype=jnp.float64)
    # Use a compact 4D projection for density/agglomerative geometry.
    cluster_features = jnp.asarray(
        features_np[:, : min(4, num_features)], dtype=jnp.float64
    )
    return features, targets, cluster_features


def _benchmark_mode(
    features: jax.Array,
    targets: jax.Array,
    cluster_features: jax.Array,
    *,
    max_depth: int,
    n_estimators: int,
    num_clusters: int,
    dbscan_radius: float,
    use_native: bool,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    num_samples = features.shape[0]
    dbscan_workspace = max(4 * 1024 * 1024, num_samples * num_samples * 16 + 1024 * 1024)

    cart_recipe = ml_tree.DecisionTreeRegressor(max_depth=max_depth)
    gbdt_recipe = ml_tree.GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=min(max_depth, 4),
    )
    agg_recipe = ml_clustering.AgglomerativeClustering(num_clusters, linkage="ward")
    dbscan_recipe = ml_clustering.DBSCAN(
        min(num_samples, max(num_clusters * 2, 16)),
        num_samples,
        radius=dbscan_radius,
        minimum_samples=4.0,
        workspace_bytes=dbscan_workspace,
    )

    with _compute_execution_mode(use_native):
        # 1. Hard CART
        t0 = time.perf_counter()
        cart_cold = ml.fit(cart_recipe, features, targets)
        cart_cold_s = time.perf_counter() - t0
        _, cart_warm = measure_repeated(
            lambda: ml.fit(cart_recipe, features, targets),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )
        cart_pred = np.asarray(cart_cold.model(features), dtype=np.float64)
        cart_mse = float(
            np.mean((cart_pred - np.asarray(targets, dtype=np.float64)) ** 2)
        )

        # 2. GBDT
        t0 = time.perf_counter()
        gbdt_cold = ml.fit(gbdt_recipe, features, targets)
        gbdt_cold_s = time.perf_counter() - t0
        _, gbdt_warm = measure_repeated(
            lambda: ml.fit(gbdt_recipe, features, targets),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )
        gbdt_pred = np.asarray(gbdt_cold.model(features), dtype=np.float64)
        gbdt_mse = float(
            np.mean((gbdt_pred - np.asarray(targets, dtype=np.float64)) ** 2)
        )

        # 3. Agglomerative clustering
        t0 = time.perf_counter()
        agg_cold = ml.fit(agg_recipe, cluster_features)
        agg_cold_s = time.perf_counter() - t0
        _, agg_warm = measure_repeated(
            lambda: ml.fit(agg_recipe, cluster_features),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )
        agg_objective = float(np.asarray(agg_cold.diagnostics.objective))

        # 4. DBSCAN
        t0 = time.perf_counter()
        db_cold = ml.fit(dbscan_recipe, cluster_features)
        db_cold_s = time.perf_counter() - t0
        _, db_warm = measure_repeated(
            lambda: ml.fit(dbscan_recipe, cluster_features),
            warmup=warmup,
            repeats=repeats,
            synchronizer=_no_sync,
        )
        db_active_clusters = int(
            np.count_nonzero(np.asarray(db_cold.diagnostics.active_clusters))
        )
        db_objective = float(np.asarray(db_cold.diagnostics.objective))

    record: dict[str, Any] = {
        "status": "ok",
        "cart": {
            "cold_ms": 1_000.0 * cart_cold_s,
            "warm": cart_warm.to_milliseconds_dict(),
            "train_mse": _finite(cart_mse),
        },
        "gbdt": {
            "cold_ms": 1_000.0 * gbdt_cold_s,
            "warm": gbdt_warm.to_milliseconds_dict(),
            "train_mse": _finite(gbdt_mse),
        },
        "agglomerative": {
            "cold_ms": 1_000.0 * agg_cold_s,
            "warm": agg_warm.to_milliseconds_dict(),
            "valid": bool(np.asarray(agg_cold.diagnostics.valid)),
            "objective": _finite(agg_objective),
        },
        "dbscan": {
            "cold_ms": 1_000.0 * db_cold_s,
            "warm": db_warm.to_milliseconds_dict(),
            "valid": bool(np.asarray(db_cold.diagnostics.valid)),
            "active_clusters": db_active_clusters,
            "objective": _finite(db_objective),
        },
    }
    artifacts: dict[str, Any] = {
        "cart_pred": cart_pred,
        "gbdt_pred": gbdt_pred,
        "agg_objective": agg_objective,
        "db_active_clusters": db_active_clusters,
        "db_objective": db_objective,
    }
    return record, artifacts


def _measure_size(
    num_samples: int,
    *,
    num_features: int,
    max_depth: int,
    n_estimators: int,
    num_clusters: int,
    dbscan_radius: float,
    warmup: int,
    repeats: int,
    seed: int,
    has_native: bool,
) -> dict[str, Any]:
    t_prep = time.perf_counter()
    features, targets, cluster_features = _generate_dataset(
        num_samples, num_features, num_clusters, seed
    )
    prep_seconds = time.perf_counter() - t_prep

    fallback_rec, fallback_art = _benchmark_mode(
        features,
        targets,
        cluster_features,
        max_depth=max_depth,
        n_estimators=n_estimators,
        num_clusters=num_clusters,
        dbscan_radius=dbscan_radius,
        use_native=False,
        warmup=warmup,
        repeats=repeats,
    )
    if has_native:
        native_rec, native_art = _benchmark_mode(
            features,
            targets,
            cluster_features,
            max_depth=max_depth,
            n_estimators=n_estimators,
            num_clusters=num_clusters,
            dbscan_radius=dbscan_radius,
            use_native=True,
            warmup=warmup,
            repeats=repeats,
        )
        comparison: dict[str, Any] = {
            "cart_pred_max_abs_diff": _finite(
                float(np.max(np.abs(native_art["cart_pred"] - fallback_art["cart_pred"])))
            ),
            "gbdt_pred_max_abs_diff": _finite(
                float(np.max(np.abs(native_art["gbdt_pred"] - fallback_art["gbdt_pred"])))
            ),
            "agglomerative_objective_abs_diff": _finite(
                abs(native_art["agg_objective"] - fallback_art["agg_objective"])
            ),
            "dbscan_active_clusters_match": (
                native_art["db_active_clusters"] == fallback_art["db_active_clusters"]
            ),
            "dbscan_objective_abs_diff": _finite(
                abs(native_art["db_objective"] - fallback_art["db_objective"])
            ),
            "speedup": {
                "cart_warm": _speedup(
                    fallback_rec["cart"]["warm"]["median_ms"],
                    native_rec["cart"]["warm"]["median_ms"],
                ),
                "gbdt_warm": _speedup(
                    fallback_rec["gbdt"]["warm"]["median_ms"],
                    native_rec["gbdt"]["warm"]["median_ms"],
                ),
                "agglomerative_warm": _speedup(
                    fallback_rec["agglomerative"]["warm"]["median_ms"],
                    native_rec["agglomerative"]["warm"]["median_ms"],
                ),
                "dbscan_warm": _speedup(
                    fallback_rec["dbscan"]["warm"]["median_ms"],
                    native_rec["dbscan"]["warm"]["median_ms"],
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
        "num_samples": num_samples,
        "num_features": num_features,
        "cluster_features": cluster_features.shape[1],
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
        default=[128, 384, 768],
        help="Sample counts N for host tree and clustering scaling.",
    )
    parser.add_argument("--features", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--dbscan-radius", type=float, default=1.2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if (
        args.warmup < 0
        or args.repeats < 1
        or args.features < 2
        or args.max_depth < 1
        or args.n_estimators < 1
        or args.clusters < 2
        or args.dbscan_radius <= 0.0
        or any(size <= args.clusters for size in args.sizes)
    ):
        raise ValueError("Invalid ML benchmark configuration arguments.")

    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    driver = Path(__file__).resolve()
    identity = capture_benchmark_identity(driver.parents[1], driver, EVIDENCE_FIELDS)
    has_native = ml_compute_available()

    sizes = sorted(set(args.sizes))
    records = [
        _measure_size(
            size,
            num_features=args.features,
            max_depth=args.max_depth,
            n_estimators=args.n_estimators,
            num_clusters=args.clusters,
            dbscan_radius=args.dbscan_radius,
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
            "features": args.features,
            "max_depth": args.max_depth,
            "n_estimators": args.n_estimators,
            "clusters": args.clusters,
            "dbscan_radius": args.dbscan_radius,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "dtype": "float64",
        },
        "native_compute": {
            "ml_compute_available": has_native,
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
