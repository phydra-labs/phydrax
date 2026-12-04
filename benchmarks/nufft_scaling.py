#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phase-separated 1D/2D/3D Type-1 and Type-2 NUFFT scaling benchmark.

Compares native JAX ``"gridded"`` and exact ``"direct"`` nonuniform Fourier
transform routes against the optional ``"finufft"`` route (``phydrax[nufft]``)
across 1D, 2D, and 3D transforms with separate plan preparation, JIT lowering,
JIT compilation, and warmed execution timings.

When ``finufft`` is not installed, the ``"finufft"`` route is skipped gracefully
with an explicit availability status note rather than failing.

Run ``--sizes 64 128 --dimensions 1 2 --repeats 2`` for a fast smoke check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_benchmark_identity,
    capture_environment,
    measure_lower_and_compile,
    measure_repeated,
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


def _benchmark_route(
    mode_shape: tuple[int, ...],
    transform_type: NonuniformFourierType,
    route: NonuniformFourierRoute,
    coordinates: jax.Array,
    payload: jax.Array,
    *,
    tolerance: float,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], jax.Array]:
    plan_tolerance = None if route == "direct" else tolerance

    t_prep = time.perf_counter()
    plan = NonuniformFourierPlan(
        mode_shape,
        transform_type,
        route=route,
        tolerance=plan_tolerance,
    )
    prepared = PreparedNonuniformFourier(plan, dtype=jnp.float64)
    prep_seconds = time.perf_counter() - t_prep

    if transform_type == 1:

        def _apply(pts: jax.Array, vals: jax.Array) -> jax.Array:
            return prepared.type1(pts, vals)

    else:

        def _apply(pts: jax.Array, vals: jax.Array) -> jax.Array:
            return prepared.type2(pts, vals)

    jitted = jax.jit(_apply)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(coordinates, payload),
        lambda lowered: lowered.compile(),
    )
    output, execution = measure_repeated(
        lambda: compiled(coordinates, payload),
        warmup=warmup,
        repeats=repeats,
    )
    grid_evidence = prepared.evidence
    record: dict[str, Any] = {
        "status": "ok",
        "route": route,
        "preparation_ms": 1_000.0 * prep_seconds,
        "lowering_ms": 1_000.0 * compilation.lowering_seconds,
        "compile_ms": 1_000.0 * compilation.compilation_seconds,
        "warm": execution.to_milliseconds_dict(),
        "output_shape": list(output.shape),
        "grid_points": None if grid_evidence is None else grid_evidence.grid_points,
        "kernel_width": None if grid_evidence is None else grid_evidence.kernel_width,
    }
    return record, output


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

    gridded_rec, gridded_out = _benchmark_route(
        mode_shape,
        transform_type,
        "gridded",
        coords,
        payload,
        tolerance=tolerance,
        warmup=warmup,
        repeats=repeats,
    )

    direct_out: jax.Array | None = None
    direct_rec: dict[str, Any]
    if direct_work <= max_direct_work:
        direct_rec, direct_out = _benchmark_route(
            mode_shape,
            transform_type,
            "direct",
            coords,
            payload,
            tolerance=tolerance,
            warmup=warmup,
            repeats=repeats,
        )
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
    if finufft_ready:
        finufft_rec, finufft_out = _benchmark_route(
            mode_shape,
            transform_type,
            "finufft",
            coords,
            payload,
            tolerance=tolerance,
            warmup=warmup,
            repeats=repeats,
        )
    else:
        finufft_rec = {
            "status": "skipped",
            "route": "finufft",
            "reason": finufft_skip_reason,
        }

    comparison: dict[str, Any] = {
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
    }

    return {
        "dimension": dimension,
        "transform_type": transform_type,
        "num_points": num_points,
        "mode_shape": list(mode_shape),
        "total_modes": total_modes,
        "direct_work": direct_work,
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

    sizes = sorted(set(args.sizes))
    dimensions = sorted(set(args.dimensions))
    records: list[dict[str, Any]] = []
    for dimension in dimensions:
        for size in sizes:
            for transform_type in (1, 2):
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
        },
        "nufft_provider": {
            "finufft_available": cpu_avail.available,
            "cufinufft_available": gpu_avail.available,
            "finufft_reason": cpu_avail.reason,
            "cufinufft_reason": gpu_avail.reason,
            "versions": dict(cpu_avail.versions),
        },
        "records": records,
    }
    if args.output is not None:
        write_json_atomic(args.output, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
