#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated narrowphase benchmark for Minkowski-rounded convex cores.

Measures host preparation, JAX lowering, XLA compilation, and warmed steady-state
execution across pair counts for:

1. ``ConvexCorePack`` heterogeneous device-pack support, AABB, and contact-face
   queries (``jax.vmap`` over packed cores).
2. Batched ``jax.vmap`` ``convex_core_proximity`` (GJK + EPA + Danskin bounds).
3. Batched ``jax.vmap`` ``convex_core_contact_manifold`` (proximity + face
   clipping + 4-point manifold reduction).

Compares fast analytic ``sphere-capsule`` pairs against ``general-convex``
(box vs. Gauss-map polytope and heterogeneous 5-kind packs).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never, get_args, Literal, Protocol, TypeAliasType, TypeVar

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
from phydrax.discretization.contact import (
    ContactManifoldClipPolicy,
    convex_core_contact_manifold,
)
from phydrax.geometry import (
    convex_core_pack_aabb,
    convex_core_pack_contact_face,
    convex_core_pack_support,
    convex_core_proximity,
    ConvexCorePack,
    ConvexCoreParameters,
    EPAPolicy,
    GJKPolicy,
)


type PairFamily = Literal["sphere-capsule", "general-convex"]

_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the convex-core narrowphase benchmark."""

    pair_counts: tuple[int, ...]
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
    throughput = None if median_s is None or median_s <= 0.0 else work_items / median_s
    record: dict[str, Any] = {
        "phase": name,
        "work_items": work_items,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "items_per_second": throughput,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _octahedron_mesh(scale: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    vertices = scale * np.asarray(
        (
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 4),
            (2, 1, 4),
            (1, 3, 4),
            (3, 0, 4),
            (2, 0, 5),
            (1, 2, 5),
            (3, 1, 5),
            (0, 3, 5),
        ),
        dtype=np.int32,
    )
    return vertices, faces


def _rodrigues_rotations(
    axes: np.ndarray,
    angles: np.ndarray,
) -> np.ndarray:
    norms = np.linalg.norm(axes, axis=-1, keepdims=True)
    u = axes / np.maximum(norms, 1.0e-12)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c = np.cos(angles)
    s = np.sin(angles)
    omc = 1.0 - c
    n = axes.shape[0]
    rot = np.empty((n, 3, 3), dtype=np.float64)
    rot[:, 0, 0] = c + ux * ux * omc
    rot[:, 0, 1] = ux * uy * omc - uz * s
    rot[:, 0, 2] = ux * uz * omc + uy * s
    rot[:, 1, 0] = uy * ux * omc + uz * s
    rot[:, 1, 1] = c + uy * uy * omc
    rot[:, 1, 2] = uy * uz * omc - ux * s
    rot[:, 2, 0] = uz * ux * omc - uy * s
    rot[:, 2, 1] = uz * uy * omc + ux * s
    rot[:, 2, 2] = c + uz * uz * omc
    return rot


def _generate_pair_poses(
    pair_count: int,
    *,
    nominal_offset: float,
    seed: int,
) -> tuple[Array, Array, Array, Array]:
    rng = np.random.default_rng(seed)
    pos_a = rng.uniform(-2.0, 2.0, size=(pair_count, 3)).astype(np.float64)
    # Mix separated (+0.08), grazing (0.0), margin-overlap (-0.04), and shallow overlap (-0.09).
    deltas = np.asarray((0.08, 0.0, -0.04, -0.09), dtype=np.float64)
    offsets = nominal_offset + deltas[np.arange(pair_count, dtype=np.int32) % 4]
    raw_dir = rng.normal(size=(pair_count, 3)).astype(np.float64)
    raw_dir = raw_dir / np.maximum(
        np.linalg.norm(raw_dir, axis=-1, keepdims=True), 1.0e-12
    )
    pos_b = pos_a + offsets[:, None] * raw_dir

    axes_a = rng.normal(size=(pair_count, 3)).astype(np.float64)
    angles_a = rng.uniform(-math.pi, math.pi, size=(pair_count,)).astype(np.float64)
    axes_b = rng.normal(size=(pair_count, 3)).astype(np.float64)
    angles_b = rng.uniform(-math.pi, math.pi, size=(pair_count,)).astype(np.float64)
    rot_a = _rodrigues_rotations(axes_a, angles_a)
    rot_b = _rodrigues_rotations(axes_b, angles_b)
    return (
        jnp.asarray(pos_a, dtype=jnp.float64),
        jnp.asarray(rot_a, dtype=jnp.float64),
        jnp.asarray(pos_b, dtype=jnp.float64),
        jnp.asarray(rot_b, dtype=jnp.float64),
    )


def _build_family_cores(
    family: PairFamily,
    pair_count: int,
) -> tuple[ConvexCoreParameters, ConvexCoreParameters, list[ConvexCoreParameters], float]:
    match family:
        case "sphere-capsule":
            sphere = ConvexCoreParameters.point(margin=0.25)
            capsule = ConvexCoreParameters.segment(half_length=0.40, margin=0.20)
            pack_cores = [
                sphere if (idx % 2 == 0) else capsule for idx in range(2 * pair_count)
            ]
            return sphere, capsule, pack_cores, 0.55
        case "general-convex":
            ov, of = _octahedron_mesh(0.40)
            box = ConvexCoreParameters.box((0.35, 0.30, 0.40), margin=0.06)
            poly = ConvexCoreParameters.polytope(ov, of, margin=0.06, cook_gauss_map=True)
            ellipsoid = ConvexCoreParameters.ellipsoid((0.35, 0.28, 0.32), margin=0.05)
            cylinder = ConvexCoreParameters.cylinder(0.30, 0.38, margin=0.05)
            cone = ConvexCoreParameters.cone(0.32, 0.38, margin=0.05)
            prototypes = (box, poly, ellipsoid, cylinder, cone)
            pack_cores = [
                prototypes[idx % len(prototypes)] for idx in range(2 * pair_count)
            ]
            return box, poly, pack_cores, 0.78
        case unreachable:
            assert_never(unreachable)


def _benchmark_family_case(
    family: PairFamily,
    pair_count: int,
    *,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    core_a, core_b, pack_cores, nominal_offset = _build_family_cores(family, pair_count)
    pack, pack_build_seconds = measure_host(lambda: ConvexCorePack.from_cores(pack_cores))
    pos_a, rot_a, pos_b, rot_b = _generate_pair_poses(
        pair_count,
        nominal_offset=nominal_offset,
        seed=100 + pair_count,
    )
    indices = jnp.arange(2 * pair_count, dtype=jnp.int32)
    rng = np.random.default_rng(700 + pair_count)
    directions = jnp.asarray(
        rng.normal(size=(2 * pair_count, 3)),
        dtype=jnp.float64,
    )
    all_positions = jnp.concatenate((pos_a, pos_b), axis=0)
    all_rotations = jnp.concatenate((rot_a, rot_b), axis=0)

    gjk_policy = GJKPolicy(max_iterations=32, tolerance=1.0e-9, relative_tolerance=1.0e-8)
    epa_policy = EPAPolicy(
        max_iterations=32, max_vertices=48, max_faces=96, tolerance=1.0e-5
    )
    clip_policy = ContactManifoldClipPolicy(
        max_polygon_vertices=16,
        speculative_distance=0.10,
    )

    def _pack_queries(
        args: tuple[ConvexCorePack, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array]:
        p, idx, dirs, positions, rotations = args

        def _one(
            i: Array, d: Array, pos: Array, rot: Array
        ) -> tuple[Array, Array, Array]:
            aabb = convex_core_pack_aabb(p, i, pos, rot)
            sup = convex_core_pack_support(p, i, d, include_margin=True)
            _fv, f_count, _fn = convex_core_pack_contact_face(
                p, i, d, include_margin=True
            )
            return aabb, sup, f_count

        return jax.vmap(_one)(idx, dirs, positions, rotations)

    pack_out, pack_record = _measure_compiled_phase(
        "pack_aabb_support_face",
        _pack_queries,
        (pack, indices, directions, all_positions, all_rotations),
        warmup=warmup,
        repeats=repeats,
        work_items=2 * pair_count,
    )

    def _batched_proximity(
        args: tuple[
            ConvexCoreParameters,
            ConvexCoreParameters,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array, Array]:
        ca, cb, pa, ra, pb, rb = args

        def _one(
            p1: Array, r1: Array, p2: Array, r2: Array
        ) -> tuple[Array, Array, Array]:
            res = convex_core_proximity(
                ca,
                p1,
                r1,
                cb,
                p2,
                r2,
                gjk_policy=gjk_policy,
                epa_policy=epa_policy,
            )
            return res.signed_distance, res.used_epa, res.admissibility.eligible

        return jax.vmap(_one)(pa, ra, pb, rb)

    (prox_dist, prox_epa, prox_ok), prox_record = _measure_compiled_phase(
        "convex_core_proximity",
        _batched_proximity,
        (core_a, core_b, pos_a, rot_a, pos_b, rot_b),
        warmup=warmup,
        repeats=repeats,
        work_items=pair_count,
    )

    def _batched_manifold(
        args: tuple[
            ConvexCoreParameters,
            ConvexCoreParameters,
            Array,
            Array,
            Array,
            Array,
        ],
    ) -> tuple[Array, Array, Array]:
        ca, cb, pa, ra, pb, rb = args

        def _one(
            p1: Array, r1: Array, p2: Array, r2: Array
        ) -> tuple[Array, Array, Array]:
            man = convex_core_contact_manifold(
                ca,
                p1,
                r1,
                cb,
                p2,
                r2,
                gjk_policy=gjk_policy,
                epa_policy=epa_policy,
                clip_policy=clip_policy,
            )
            return (
                man.num_contacts,
                man.clip_overflow,
                man.proximity_admissibility.eligible,
            )

        return jax.vmap(_one)(pa, ra, pb, rb)

    (man_counts, man_overflow, man_ok), man_record = _measure_compiled_phase(
        "convex_core_contact_manifold",
        _batched_manifold,
        (core_a, core_b, pos_a, rot_a, pos_b, rot_b),
        warmup=warmup,
        repeats=repeats,
        work_items=pair_count,
    )

    return {
        "pair_family": family,
        "pair_count": pair_count,
        "pack_core_count": pack.count,
        "pack_build_seconds": pack_build_seconds,
        "pack_logical_bytes": logical_array_bytes(pack),
        "phases": {
            "pack_aabb_support_face": pack_record,
            "convex_core_proximity": prox_record,
            "convex_core_contact_manifold": man_record,
        },
        "diagnostics": {
            "pack_mean_face_vertices": float(np.mean(np.asarray(pack_out[2]))),
            "proximity_mean_signed_distance": float(np.mean(np.asarray(prox_dist))),
            "proximity_epa_fraction": float(
                np.mean(np.asarray(prox_epa, dtype=np.float64))
            ),
            "proximity_eligible_fraction": float(
                np.mean(np.asarray(prox_ok, dtype=np.float64))
            ),
            "manifold_mean_contacts": float(np.mean(np.asarray(man_counts))),
            "manifold_overflow_count": int(
                np.sum(np.asarray(man_overflow, dtype=np.int32))
            ),
            "manifold_eligible_fraction": float(
                np.mean(np.asarray(man_ok, dtype=np.float64))
            ),
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke sweep (N=16) for fast verification.",
    )
    parser.add_argument(
        "--pair-counts",
        type=int,
        nargs="+",
        default=None,
        help="Explicit pair counts to benchmark (default: 16 for --smoke, else 64 512 4096).",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.pair_counts is None:
        counts = (16,) if args.smoke else (64, 512, 4096)
    else:
        counts = tuple(args.pair_counts)
    if not counts or any(c < 1 for c in counts):
        raise ValueError("pair_counts must contain positive integers.")
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if args.warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1.")
    return BenchmarkConfig(
        pair_counts=counts,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def _pair_families() -> tuple[PairFamily, ...]:
    target = PairFamily.__value__ if isinstance(PairFamily, TypeAliasType) else PairFamily
    families: tuple[PairFamily, ...] = get_args(target)
    if not families:
        raise RuntimeError("PairFamily must declare at least one literal option.")
    return families


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    families = _pair_families()
    records = [
        _benchmark_family_case(
            family,
            pair_count,
            warmup=config.warmup,
            repeats=config.repeats,
        )
        for pair_count in config.pair_counts
        for family in families
    ]
    return {
        "benchmark": "convex_core_narrowphase",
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
