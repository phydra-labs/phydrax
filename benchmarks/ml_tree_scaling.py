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

For the pure-JAX fallback paths of ``AgglomerativeClustering`` and ``DBSCAN``,
JIT lowering, XLA compilation, compiler memory/cost analysis, and warmed
compiled execution are measured separately so compiled JAX performance is
compared cleanly against native C++ kernels without per-call tracing overhead.

Run ``--sizes 48 96 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import equinox as eqx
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
from benchmarks._memory import host_allocation_peak
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    DurationDistribution,
    logical_array_bytes,
    measure_lower_and_compile,
    measure_paired_alternating,
    measure_repeated,
    measure_synchronized,
)
from phydrax import _config_state as config_state, config as pxconfig
from phydrax._compute import _runtime as compute_runtime, compute_identity, load_compute
from phydrax._compute._ml import ml_compute_available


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


def _normalize_cost_analysis(raw: object, /) -> Mapping[str, float] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, list) and raw and isinstance(raw[0], Mapping):
        return raw[0]
    return None


def _compiler_payload(compiled: Any, /, *, source: str) -> dict[str, Any]:
    evidence = compiler_evidence(
        _normalize_cost_analysis(compiled.cost_analysis()),
        compiled.memory_analysis(),
        source=source,
        unavailable_reason="XLA cost or memory analysis unavailable for compiled executable.",
    )
    payload = asdict(evidence)
    payload["estimated_device_memory_bytes"] = evidence.estimated_device_memory_bytes
    return payload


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


def _prepare_mode(
    features: jax.Array,
    targets: jax.Array,
    cluster_features: jax.Array,
    *,
    max_depth: int,
    n_estimators: int,
    num_clusters: int,
    dbscan_radius: float,
    use_native: bool,
) -> dict[str, Any]:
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

    def _run_cart() -> Any:
        with _compute_execution_mode(use_native):
            return ml.fit(cart_recipe, features, targets)

    def _run_gbdt() -> Any:
        with _compute_execution_mode(use_native):
            return ml.fit(gbdt_recipe, features, targets)

    with _compute_execution_mode(use_native):
        # 1. Hard CART (host-looped JAX fallback or native C ABI)
        cart_cold, cart_cold_s = measure_synchronized(_run_cart)
        _, cart_host_peak = host_allocation_peak(_run_cart)
        cart_pred = np.asarray(cart_cold.model(features), dtype=np.float64)
        cart_mse = float(
            np.mean((cart_pred - np.asarray(targets, dtype=np.float64)) ** 2)
        )

        # 2. GBDT (host-looped JAX fallback or native C ABI)
        gbdt_cold, gbdt_cold_s = measure_synchronized(_run_gbdt)
        _, gbdt_host_peak = host_allocation_peak(_run_gbdt)
        gbdt_pred = np.asarray(gbdt_cold.model(features), dtype=np.float64)
        gbdt_mse = float(
            np.mean((gbdt_pred - np.asarray(targets, dtype=np.float64)) ** 2)
        )

        # 3. Agglomerative clustering (separate JIT lower/compile on JAX fallback)
        agg_runner: Callable[[], Any]
        if use_native:

            def _run_agg_native() -> Any:
                with _compute_execution_mode(True):
                    return ml.fit(agg_recipe, cluster_features)

            agg_runner = _run_agg_native
            agg_cold, agg_cold_s = measure_synchronized(agg_runner)
            _, agg_host_peak = host_allocation_peak(agg_runner)
            agg_lowering_ms: float | None = None
            agg_compile_ms: float | None = None
            agg_compiler: dict[str, Any] | None = None
            agg_exec_model = "native_compute_c_abi"
        else:
            agg_jit = jax.jit(lambda x: eqx.filter(ml.fit(agg_recipe, x), eqx.is_array))
            agg_compiled, agg_comp = measure_lower_and_compile(
                lambda: agg_jit.lower(cluster_features),
                lambda lowered: lowered.compile(),
            )
            agg_compiler = _compiler_payload(
                agg_compiled, source="xla-ml-agglomerative-fallback"
            )

            def _run_agg_fallback() -> Any:
                return agg_compiled(cluster_features)

            agg_runner = _run_agg_fallback
            agg_cold, agg_cold_s = measure_synchronized(agg_runner)
            _, agg_host_peak = host_allocation_peak(agg_runner)
            agg_lowering_ms = 1_000.0 * agg_comp.lowering_seconds
            agg_compile_ms = 1_000.0 * agg_comp.compilation_seconds
            agg_exec_model = "compiled_jax"

        agg_objective = float(np.asarray(agg_cold.diagnostics.objective))

        # 4. DBSCAN (separate JIT lower/compile on JAX fallback)
        db_runner: Callable[[], Any]
        if use_native:

            def _run_dbscan_native() -> Any:
                with _compute_execution_mode(True):
                    return ml.fit(dbscan_recipe, cluster_features)

            db_runner = _run_dbscan_native
            db_cold, db_cold_s = measure_synchronized(db_runner)
            _, db_host_peak = host_allocation_peak(db_runner)
            db_lowering_ms: float | None = None
            db_compile_ms: float | None = None
            db_compiler: dict[str, Any] | None = None
            db_exec_model = "native_compute_c_abi"
        else:
            db_jit = jax.jit(lambda x: eqx.filter(ml.fit(dbscan_recipe, x), eqx.is_array))
            db_compiled, db_comp = measure_lower_and_compile(
                lambda: db_jit.lower(cluster_features),
                lambda lowered: lowered.compile(),
            )
            db_compiler = _compiler_payload(db_compiled, source="xla-ml-dbscan-fallback")

            def _run_dbscan_fallback() -> Any:
                return db_compiled(cluster_features)

            db_runner = _run_dbscan_fallback
            db_cold, db_cold_s = measure_synchronized(db_runner)
            _, db_host_peak = host_allocation_peak(db_runner)
            db_lowering_ms = 1_000.0 * db_comp.lowering_seconds
            db_compile_ms = 1_000.0 * db_comp.compilation_seconds
            db_exec_model = "compiled_jax"

        db_active_clusters = int(
            np.count_nonzero(np.asarray(db_cold.diagnostics.active_clusters))
        )
        db_objective = float(np.asarray(db_cold.diagnostics.objective))

    tree_exec_model = "native_compute_c_abi" if use_native else "host_looped_jax"
    return {
        "runners": {
            "cart": _run_cart,
            "gbdt": _run_gbdt,
            "agglomerative": agg_runner,
            "dbscan": db_runner,
        },
        "meta": {
            "cart_exec_model": tree_exec_model,
            "cart_cold_s": cart_cold_s,
            "cart_mse": cart_mse,
            "cart_logical_bytes": logical_array_bytes(cart_cold),
            "cart_host_peak": cart_host_peak,
            "gbdt_exec_model": tree_exec_model,
            "gbdt_cold_s": gbdt_cold_s,
            "gbdt_mse": gbdt_mse,
            "gbdt_logical_bytes": logical_array_bytes(gbdt_cold),
            "gbdt_host_peak": gbdt_host_peak,
            "agg_exec_model": agg_exec_model,
            "agg_lowering_ms": agg_lowering_ms,
            "agg_compile_ms": agg_compile_ms,
            "agg_compiler": agg_compiler,
            "agg_cold_s": agg_cold_s,
            "agg_valid": bool(np.asarray(agg_cold.diagnostics.valid)),
            "agg_objective": agg_objective,
            "agg_logical_bytes": logical_array_bytes(agg_cold),
            "agg_host_peak": agg_host_peak,
            "db_exec_model": db_exec_model,
            "db_lowering_ms": db_lowering_ms,
            "db_compile_ms": db_compile_ms,
            "db_compiler": db_compiler,
            "db_cold_s": db_cold_s,
            "db_valid": bool(np.asarray(db_cold.diagnostics.valid)),
            "db_active_clusters": db_active_clusters,
            "db_objective": db_objective,
            "db_logical_bytes": logical_array_bytes(db_cold),
            "db_host_peak": db_host_peak,
        },
        "artifacts": {
            "cart_pred": cart_pred,
            "gbdt_pred": gbdt_pred,
            "agg_objective": agg_objective,
            "db_active_clusters": db_active_clusters,
            "db_objective": db_objective,
        },
    }


def _build_mode_record(
    meta: Mapping[str, Any],
    warm: Mapping[str, DurationDistribution],
    /,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "cart": {
            "execution_model": meta["cart_exec_model"],
            "cold_ms": 1_000.0 * meta["cart_cold_s"],
            "warm": warm["cart"].to_milliseconds_dict(),
            "train_mse": _finite(meta["cart_mse"]),
            "logical_output_bytes": meta["cart_logical_bytes"],
            "host_allocation_peak_bytes": meta["cart_host_peak"],
        },
        "gbdt": {
            "execution_model": meta["gbdt_exec_model"],
            "cold_ms": 1_000.0 * meta["gbdt_cold_s"],
            "warm": warm["gbdt"].to_milliseconds_dict(),
            "train_mse": _finite(meta["gbdt_mse"]),
            "logical_output_bytes": meta["gbdt_logical_bytes"],
            "host_allocation_peak_bytes": meta["gbdt_host_peak"],
        },
        "agglomerative": {
            "execution_model": meta["agg_exec_model"],
            "lowering_ms": meta["agg_lowering_ms"],
            "compile_ms": meta["agg_compile_ms"],
            "compiler": meta["agg_compiler"],
            "cold_ms": 1_000.0 * meta["agg_cold_s"],
            "warm": warm["agglomerative"].to_milliseconds_dict(),
            "valid": meta["agg_valid"],
            "objective": _finite(meta["agg_objective"]),
            "logical_output_bytes": meta["agg_logical_bytes"],
            "host_allocation_peak_bytes": meta["agg_host_peak"],
        },
        "dbscan": {
            "execution_model": meta["db_exec_model"],
            "lowering_ms": meta["db_lowering_ms"],
            "compile_ms": meta["db_compile_ms"],
            "compiler": meta["db_compiler"],
            "cold_ms": 1_000.0 * meta["db_cold_s"],
            "warm": warm["dbscan"].to_milliseconds_dict(),
            "valid": meta["db_valid"],
            "active_clusters": meta["db_active_clusters"],
            "objective": _finite(meta["db_objective"]),
            "logical_output_bytes": meta["db_logical_bytes"],
            "host_allocation_peak_bytes": meta["db_host_peak"],
        },
    }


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
    (features, targets, cluster_features), prep_seconds = measure_synchronized(
        lambda: _generate_dataset(num_samples, num_features, num_clusters, seed)
    )

    fallback_prep = _prepare_mode(
        features,
        targets,
        cluster_features,
        max_depth=max_depth,
        n_estimators=n_estimators,
        num_clusters=num_clusters,
        dbscan_radius=dbscan_radius,
        use_native=False,
    )
    phase_names = ("cart", "gbdt", "agglomerative", "dbscan")

    if has_native:
        native_prep = _prepare_mode(
            features,
            targets,
            cluster_features,
            max_depth=max_depth,
            n_estimators=n_estimators,
            num_clusters=num_clusters,
            dbscan_radius=dbscan_radius,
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
        "num_samples": num_samples,
        "num_features": num_features,
        "cluster_features": cluster_features.shape[1],
        "preparation_ms": 1_000.0 * prep_seconds,
        "logical_input_bytes": {
            "features": logical_array_bytes(features),
            "targets": logical_array_bytes(targets),
            "cluster_features": logical_array_bytes(cluster_features),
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
    compute_lib = load_compute() if has_native else None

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
