#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated 1D/2D/3D Type-1 and Type-2 NUFFT scaling benchmark.

Compares native JAX ``"gridded"`` and exact ``"direct"`` nonuniform Fourier
transform routes against the optional ``"finufft"`` route (``phydrax[nufft]``)
across 1D, 2D, and 3D transforms with separate plan preparation, JIT lowering,
JIT compilation, synchronized cold execution, and alternating-order warmed
execution timings.

Note on preparation amortization: ``route="gridded"`` amortizes gridding/kernel
table preparation inside ``PreparedNonuniformFourier`` across repeated
executions, whereas ``route="finufft"`` executes through a host callback that
constructs a fresh ``finufft.Plan`` (and sets nonuniform points) on every call.

When ``finufft`` is not installed, the ``"finufft"`` route is skipped gracefully
with an explicit availability status note rather than failing.

Run ``--sizes 64 128 --dimensions 1 2 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
from phydrax import config as pxconfig
from phydrax._spectral._nonuniform_fourier import (
    NonuniformFourierPlan,
    NonuniformFourierRoute,
    NonuniformFourierType,
    PreparedNonuniformFourier,
)
from phydrax.backends import cufinufft_availability, nufft_availability


EVIDENCE_FIELDS: tuple[str, ...] = (
    "backend",
    "environment",
    "command",
    "configuration",
    "nufft_provider",
    "records",
)
_ROUTE_AMORTIZATION_NOTES: Mapping[NonuniformFourierRoute, str] = {
    "gridded": (
        "Amortizes gridding kernel, oversampled FFT grid, and deconvolution weights "
        "in PreparedNonuniformFourier across executions."
    ),
    "direct": (
        "Amortizes integer mode lattice preparation in PreparedNonuniformFourier "
        "across executions."
    ),
    "finufft": (
        "Constructs a fresh finufft.Plan and sets nonuniform points inside the "
        "host callback on every execution; plan setup is not amortized across calls."
    ),
}


def _finite(value: float, /) -> float | None:
    return float(value) if math.isfinite(value) else None


def _speedup(baseline_ms: float | None, candidate_ms: float | None, /) -> float | None:
    if (
        baseline_ms is None
        or candidate_ms is None
        or candidate_ms <= 0.0
        or not math.isfinite(baseline_ms)
        or not math.isfinite(candidate_ms)
    ):
        return None
    return baseline_ms / candidate_ms


def _normalize_cost_analysis(raw: object, /) -> Mapping[str, float] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, list) and raw and isinstance(raw[0], Mapping):
        return raw[0]
    return None


def _compiler_payload(
    compiled: Any, /, *, source: str, opaque_custom_calls: bool
) -> dict[str, Any]:
    evidence = compiler_evidence(
        _normalize_cost_analysis(compiled.cost_analysis()),
        compiled.memory_analysis(),
        source=source,
        unavailable_reason="XLA cost or memory analysis unavailable for compiled executable.",
        opaque_custom_calls=opaque_custom_calls,
    )
    payload = asdict(evidence)
    payload["estimated_device_memory_bytes"] = evidence.estimated_device_memory_bytes
    return payload


def _mode_shape_for_size(num_points: int, dimension: int, /) -> tuple[int, ...]:
    if dimension == 1:
        return (num_points,)
    side = max(4, round(num_points ** (1.0 / dimension)))
    return (side,) * dimension


def _relative_l2_error(actual: jax.Array, reference: jax.Array, /) -> float | None:
    diff = np.asarray(actual) - np.asarray(reference)
    denom = float(np.linalg.norm(np.asarray(reference)))
    if denom == 0.0:
        return _finite(float(np.linalg.norm(diff)))
    return _finite(float(np.linalg.norm(diff)) / denom)


def _prepare_route(
    mode_shape: tuple[int, ...],
    transform_type: NonuniformFourierType,
    route: NonuniformFourierRoute,
    coordinates: jax.Array,
    payload: jax.Array,
    *,
    tolerance: float,
) -> dict[str, Any]:
    plan_tolerance = None if route == "direct" else tolerance

    def _build_prepared() -> PreparedNonuniformFourier:
        plan = NonuniformFourierPlan(
            mode_shape,
            transform_type,
            route=route,
            tolerance=plan_tolerance,
        )
        return PreparedNonuniformFourier(plan, dtype=jnp.float64)

    prepared, prep_seconds = measure_synchronized(_build_prepared)
    _, prep_host_peak = host_allocation_peak(_build_prepared)

    apply_fn: Callable[[jax.Array, jax.Array], jax.Array]
    if transform_type == 1:

        def _apply_type1(pts: jax.Array, vals: jax.Array) -> jax.Array:
            return prepared.type1(pts, vals)

        apply_fn = _apply_type1
    else:

        def _apply_type2(pts: jax.Array, vals: jax.Array) -> jax.Array:
            return prepared.type2(pts, vals)

        apply_fn = _apply_type2

    jitted = jax.jit(apply_fn)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(coordinates, payload),
        lambda lowered: lowered.compile(),
    )
    compiler = _compiler_payload(
        compiled,
        source=f"xla-nufft-type{transform_type}-{len(mode_shape)}d-{route}",
        opaque_custom_calls=(route == "finufft"),
    )
    cold_output, cold_seconds = measure_synchronized(
        lambda: compiled(coordinates, payload)
    )
    grid_evidence = prepared.evidence

    def _run() -> jax.Array:
        return compiled(coordinates, payload)

    return {
        "runner": _run,
        "output": cold_output,
        "meta": {
            "route": route,
            "provider": prepared.provider_name or "jax",
            "preparation_amortized": route != "finufft",
            "amortization_note": _ROUTE_AMORTIZATION_NOTES[route],
            "preparation_ms": 1_000.0 * prep_seconds,
            "preparation_host_allocation_peak_bytes": prep_host_peak,
            "logical_prepared_bytes": logical_array_bytes(prepared),
            "lowering_ms": 1_000.0 * compilation.lowering_seconds,
            "compile_ms": 1_000.0 * compilation.compilation_seconds,
            "cold_ms": 1_000.0 * cold_seconds,
            "compiler": compiler,
            "logical_output_bytes": logical_array_bytes(cold_output),
            "output_shape": list(cold_output.shape),
            "grid_points": None if grid_evidence is None else grid_evidence.grid_points,
            "kernel_width": None if grid_evidence is None else grid_evidence.kernel_width,
        },
    }


def _build_route_record(
    meta: Mapping[str, Any],
    warm: DurationDistribution,
    /,
) -> dict[str, Any]:
    return {
        "status": "ok",
        "route": meta["route"],
        "provider": meta["provider"],
        "preparation_amortized": meta["preparation_amortized"],
        "amortization_note": meta["amortization_note"],
        "preparation_ms": meta["preparation_ms"],
        "preparation_host_allocation_peak_bytes": meta[
            "preparation_host_allocation_peak_bytes"
        ],
        "logical_prepared_bytes": meta["logical_prepared_bytes"],
        "lowering_ms": meta["lowering_ms"],
        "compile_ms": meta["compile_ms"],
        "cold_ms": meta["cold_ms"],
        "warm": warm.to_milliseconds_dict(),
        "compiler": meta["compiler"],
        "logical_output_bytes": meta["logical_output_bytes"],
        "output_shape": meta["output_shape"],
        "grid_points": meta["grid_points"],
        "kernel_width": meta["kernel_width"],
    }


def _measure_case(
    num_points: int,
    dimension: int,
    transform_type: NonuniformFourierType,
    *,
    tolerance: float,
    max_direct_work: int,
    warmup: int,
    repeats: int,
    seed: int,
    finufft_ready: bool,
    finufft_skip_reason: str,
) -> dict[str, Any]:
    mode_shape = _mode_shape_for_size(num_points, dimension)
    total_modes = math.prod(mode_shape)
    direct_work = num_points * total_modes

    rng = np.random.default_rng(
        seed + 1009 * dimension + 37 * transform_type + num_points
    )
    coords = jnp.asarray(
        rng.uniform(-math.pi, math.pi, size=(num_points, dimension)),
        dtype=jnp.float64,
    )
    if transform_type == 1:
        re = rng.standard_normal((num_points,), dtype=np.float64)
        im = rng.standard_normal((num_points,), dtype=np.float64)
    else:
        re = rng.standard_normal(mode_shape, dtype=np.float64)
        im = rng.standard_normal(mode_shape, dtype=np.float64)
    payload = jnp.asarray(re + 1j * im, dtype=jnp.complex128)

    prepared_routes: dict[str, dict[str, Any]] = {}
    active_entries: list[tuple[str, Callable[[], jax.Array]]] = []

    gridded_prep = _prepare_route(
        mode_shape,
        transform_type,
        "gridded",
        coords,
        payload,
        tolerance=tolerance,
    )
    prepared_routes["gridded"] = gridded_prep
    active_entries.append(("gridded", gridded_prep["runner"]))

    if direct_work <= max_direct_work:
        direct_prep = _prepare_route(
            mode_shape,
            transform_type,
            "direct",
            coords,
            payload,
            tolerance=tolerance,
        )
        prepared_routes["direct"] = direct_prep
        active_entries.append(("direct", direct_prep["runner"]))

    if finufft_ready:
        finufft_prep = _prepare_route(
            mode_shape,
            transform_type,
            "finufft",
            coords,
            payload,
            tolerance=tolerance,
        )
        prepared_routes["finufft"] = finufft_prep
        active_entries.append(("finufft", finufft_prep["runner"]))

    warm_by_route: dict[str, DurationDistribution] = {}
    paired_schedule: list[list[str]] | None = None
    if len(active_entries) >= 2:
        _, paired = measure_paired_alternating(
            active_entries,
            warmup=warmup,
            repeats=repeats,
        )
        for name, _ in active_entries:
            warm_by_route[name] = paired.distributions[name]
        paired_schedule = [list(order) for order in paired.order_schedule]
    else:
        only_name, only_runner = active_entries[0]
        _, dist = measure_repeated(only_runner, warmup=warmup, repeats=repeats)
        warm_by_route[only_name] = dist

    gridded_rec = _build_route_record(
        prepared_routes["gridded"]["meta"], warm_by_route["gridded"]
    )
    gridded_out: jax.Array = prepared_routes["gridded"]["output"]

    direct_out: jax.Array | None = None
    direct_rec: dict[str, Any]
    if "direct" in prepared_routes:
        direct_rec = _build_route_record(
            prepared_routes["direct"]["meta"], warm_by_route["direct"]
        )
        direct_out = prepared_routes["direct"]["output"]
    else:
        direct_rec = {
            "status": "skipped",
            "route": "direct",
            "reason": (
                f"Direct work {direct_work} exceeds --max-direct-work={max_direct_work}."
            ),
        }

    finufft_out: jax.Array | None = None
    finufft_rec: dict[str, Any]
    if "finufft" in prepared_routes:
        finufft_rec = _build_route_record(
            prepared_routes["finufft"]["meta"], warm_by_route["finufft"]
        )
        finufft_out = prepared_routes["finufft"]["output"]
    else:
        finufft_rec = {
            "status": "skipped",
            "route": "finufft",
            "reason": finufft_skip_reason,
            "preparation_amortized": False,
            "amortization_note": _ROUTE_AMORTIZATION_NOTES["finufft"],
        }

    comparison: dict[str, Any] = {
        "pairing": "alternating" if paired_schedule is not None else "single-route",
        "paired_order_schedule": paired_schedule,
        "gridded_vs_direct_rel_l2": (
            None if direct_out is None else _relative_l2_error(gridded_out, direct_out)
        ),
        "finufft_vs_direct_rel_l2": (
            None
            if direct_out is None or finufft_out is None
            else _relative_l2_error(finufft_out, direct_out)
        ),
        "finufft_vs_gridded_rel_l2": (
            None if finufft_out is None else _relative_l2_error(finufft_out, gridded_out)
        ),
        "speedup_gridded_over_direct": (
            None
            if direct_rec["status"] != "ok"
            else _speedup(
                direct_rec["warm"]["median_ms"],
                gridded_rec["warm"]["median_ms"],
            )
        ),
        "speedup_finufft_over_gridded": (
            None
            if finufft_rec["status"] != "ok"
            else _speedup(
                gridded_rec["warm"]["median_ms"],
                finufft_rec["warm"]["median_ms"],
            )
        ),
        "finufft_comparison_note": (
            "route='finufft' constructs a fresh finufft.Plan per execution whereas "
            "route='gridded' amortizes preparation in PreparedNonuniformFourier."
        ),
    }

    return {
        "dimension": dimension,
        "transform_type": transform_type,
        "num_points": num_points,
        "mode_shape": list(mode_shape),
        "total_modes": total_modes,
        "direct_work": direct_work,
        "logical_input_bytes": {
            "coordinates": logical_array_bytes(coords),
            "payload": logical_array_bytes(payload),
        },
        "routes": {
            "gridded": gridded_rec,
            "direct": direct_rec,
            "finufft": finufft_rec,
        },
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[256, 1024, 4096],
        help="Nonuniform point counts M (matched with mode shapes N^d).",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        nargs="+",
        choices=(1, 2, 3),
        default=[1, 2, 3],
        help="Spatial dimensions to benchmark (subset of {1, 2, 3}).",
    )
    parser.add_argument("--tolerance", type=float, default=1.0e-6)
    parser.add_argument(
        "--max-direct-work",
        type=int,
        default=2_000_000,
        help="Maximum M * prod(mode_shape) admitted for exact direct reference.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if (
        args.warmup < 0
        or args.repeats < 1
        or args.tolerance <= 0.0
        or args.max_direct_work < 1
        or any(size < 8 for size in args.sizes)
    ):
        raise ValueError(
            "Require sizes >= 8, tolerance > 0, max_direct_work >= 1, warmup >= 0, repeats >= 1."
        )

    pxconfig.configure(pxconfig.RuntimeConfig(enable_x64=True))
    driver = Path(__file__).resolve()
    identity = capture_benchmark_identity(driver.parents[1], driver, EVIDENCE_FIELDS)

    cpu_avail = nufft_availability()
    gpu_avail = cufinufft_availability()
    finufft_ready = cpu_avail.available or gpu_avail.available
    finufft_skip_reason = (
        cpu_avail.reason
        or cpu_avail.requirement
        or "Install phydrax[nufft] to enable route='finufft'."
    )
    merged_versions = {
        **dict(cpu_avail.versions),
        **dict(gpu_avail.versions),
    }

    sizes = sorted(set(args.sizes))
    dimensions = sorted(set(args.dimensions))
    transform_types: tuple[NonuniformFourierType, ...] = (1, 2)
    records: list[dict[str, Any]] = []
    for dimension in dimensions:
        for size in sizes:
            for transform_type in transform_types:
                records.append(
                    _measure_case(
                        size,
                        dimension,
                        transform_type,
                        tolerance=args.tolerance,
                        max_direct_work=args.max_direct_work,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        seed=args.seed,
                        finufft_ready=finufft_ready,
                        finufft_skip_reason=finufft_skip_reason,
                    )
                )

    payload: dict[str, Any] = {
        "identity": identity.to_dict(),
        "backend": jax.default_backend(),
        "environment": capture_environment().to_dict(),
        "command": [sys.executable, *sys.argv],
        "configuration": {
            "sizes": sizes,
            "dimensions": dimensions,
            "tolerance": args.tolerance,
            "max_direct_work": args.max_direct_work,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "dtype": "float64",
            "route_amortization_notes": dict(_ROUTE_AMORTIZATION_NOTES),
        },
        "nufft_provider": {
            "finufft_available": cpu_avail.available,
            "cufinufft_available": gpu_avail.available,
            "finufft_reason": cpu_avail.reason,
            "cufinufft_reason": gpu_avail.reason,
            "versions": merged_versions,
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
