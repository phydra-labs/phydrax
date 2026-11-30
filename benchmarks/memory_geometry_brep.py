"""G2 BRep compiler evidence for nearest cutover, winding, and NURBS quadrature scaling.

Run baseline before editing consumers, then candidate with the same box capacities.
Prepared topology and required outputs are recorded separately from compiler scratch.
The dynamic candidate includes refitting, not only an already-refitted query.
Nearest scan scratch follows Q*(k+log2(F)); dynamic refit is a separate prepared
topology phase, with combined compiler bytes still subject to the fraction gate.
The ``nurbs_quadrature`` route separately measures host ``untrim_brep_model``,
``prepare_nurbs_patch_split``, and ``prepare_nurbs_quadrature`` preparation alongside
compiled ``NURBSQuadraturePlan.evaluate`` execution across patch capacities.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import (
    Any,
    assert_never,
    get_args,
    Literal,
    Protocol,
    runtime_checkable,
    TypeAlias,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax import SpatialCoordinateContract
from phydrax.geometry.brep import (
    brep_extrusion,
    BRepModel,
    BSplineSurfacePatch,
    NURBSQuadraturePlan,
    NURBSQuadratureState,
    PlanarProfile,
    prepare_nurbs_patch_split,
    prepare_nurbs_quadrature,
    PreparedNURBSPatchSplit,
    ProfileLoop,
    ProfilePlane,
    untrim_brep_model,
)
from phydrax.geometry.simplicial import TriangleBVH, TriangleMesh
from phydrax.geometry.simplicial._mesh import _closest_points_on_triangles
from phydrax.typing import parse

from ._io import write_json_atomic
from ._memory import (
    evaluate_memory_gate,
    fitted_scaling_exponent,
    host_allocation_peak,
    MemoryGatePolicy,
    process_peak_rss_bytes,
)
from ._runtime import (
    capture_benchmark_identity,
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)


EVIDENCE_FIELDS = ("environment", "identity", "route", "cases", "gates")


GeometryBRepBenchmarkRoute: TypeAlias = Literal[
    "baseline", "candidate", "nurbs_quadrature"
]


def box_mesh(count: int) -> TriangleMesh:
    """Independent closed unit boxes with consistent outward face orientation."""
    corners = np.asarray(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    shifts = np.zeros((count, 1, 3), dtype=np.float64)
    shifts[:, 0, 0] = 2.0 * np.arange(count)
    return TriangleMesh(
        (corners[None] + shifts).reshape((-1, 3)),
        (faces[None] + 8 * np.arange(count, dtype=np.int32)[:, None, None]).reshape(
            (-1, 3)
        ),
    )


def dense_nearest(vertices: Array, faces: Array, points: Array) -> tuple[Array, ...]:
    """Existing fixed-topology nearest plus full second-distance sort."""
    triangles = vertices[faces]
    closest_by_face = jax.vmap(_closest_points_on_triangles, in_axes=(0, None))(
        points, triangles
    )
    squared = jnp.sum((closest_by_face - points[:, None]) ** 2, axis=-1)
    face = jnp.argmin(squared, axis=-1).astype(jnp.int32)
    closest = jnp.take_along_axis(closest_by_face, face[:, None, None], axis=1)[:, 0]
    triangle = triangles[face]
    normal = jnp.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
    second = jnp.sort(squared, axis=-1)[:, 1]
    return closest, normal, face, second


def candidate_nearest(tree: TriangleBVH, points: Array) -> tuple[Array, ...]:
    """Select IDs only through traversal; differentiate selected projections outside it."""
    selected = jax.lax.stop_gradient(tree.nearest_faces(points, k=2).items)
    triangles = tree.vertices[tree.faces[selected]]
    closest = jax.vmap(_closest_points_on_triangles)(points, triangles)
    second = jnp.sum((closest[:, 1] - points) ** 2, axis=-1)
    triangle = triangles[:, 0]
    normal = jnp.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normal = normal / jnp.linalg.norm(normal, axis=-1, keepdims=True)
    return closest[:, 0], normal, selected[:, 0], second


def candidate_dynamic_nearest(
    tree: TriangleBVH, vertices: Array, points: Array
) -> tuple[Array, ...]:
    return candidate_nearest(tree.refit(vertices), points)


def dense_winding(vertices: Array, faces: Array, points: Array) -> Array:
    """Existing BRep solid-angle reduction, normalized for independent sign evidence."""
    triangles = vertices[faces]
    first = triangles[:, 0] - points[:, None]
    second = triangles[:, 1] - points[:, None]
    third = triangles[:, 2] - points[:, None]
    numerator = jnp.sum(first * jnp.cross(second, third), axis=-1)
    denominator = (
        jnp.linalg.norm(first, axis=-1)
        * jnp.linalg.norm(second, axis=-1)
        * jnp.linalg.norm(third, axis=-1)
        + jnp.sum(first * second, axis=-1) * jnp.linalg.norm(third, axis=-1)
        + jnp.sum(second * third, axis=-1) * jnp.linalg.norm(first, axis=-1)
        + jnp.sum(third * first, axis=-1) * jnp.linalg.norm(second, axis=-1)
    )
    return jnp.sum(2.0 * jnp.arctan2(numerator, denominator), axis=-1) / (4.0 * jnp.pi)


def candidate_winding(tree: TriangleBVH, points: Array) -> Array:
    return tree.winding_number(points).values


def candidate_dynamic_winding(tree: TriangleBVH, vertices: Array, points: Array) -> Array:
    return candidate_winding(tree.refit(vertices), points)


def trimmed_plate_brep() -> BRepModel:
    """Watertight extruded plate with a central square hole (16 untrimmed patches)."""
    xy = ProfilePlane((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    outer = ProfileLoop.polygon(((0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)))
    hole = ProfileLoop.polygon(((1.0, 1.0), (1.0, 3.0), (3.0, 3.0), (3.0, 1.0)))
    return brep_extrusion(
        PlanarProfile(xy, outer, (hole,)),
        (0.0, 0.0, 1.0),
        coordinate_contract=SpatialCoordinateContract.si(),
    )


def candidate_nurbs_split_quadrature(
    split: PreparedNURBSPatchSplit,
    plan: NURBSQuadraturePlan,
    patches: tuple[BSplineSurfacePatch, ...],
) -> NURBSQuadratureState:
    """Evaluate per-span NURBS surface quadrature through exact Boehm splitting."""
    return plan.evaluate(split.apply_patches(patches), compute_curvatures=False)


def candidate_nurbs_split_quadrature_curvatures(
    split: PreparedNURBSPatchSplit,
    plan: NURBSQuadraturePlan,
    patches: tuple[BSplineSurfacePatch, ...],
) -> NURBSQuadratureState:
    """Evaluate per-span NURBS quadrature with native 2x2 shape-operator curvatures."""
    return plan.evaluate(split.apply_patches(patches), compute_curvatures=True)


class _Compiled(Protocol):
    compiled: jax.stages.Compiled

    def __call__(self, *arguments: Any) -> Any: ...


class _Lowered(Protocol):
    def compile(self) -> _Compiled: ...


@runtime_checkable
class _Entry(Protocol):
    def lower(self, *arguments: Any) -> _Lowered: ...


def _measure(
    function: Callable[..., Any],
    arguments: tuple[Any, ...],
    repeats: int,
    *,
    source: str = "jax-compiled-brep-query",
) -> dict[str, Any]:
    entry = eqx.filter_jit(function)
    if not isinstance(entry, _Entry):
        raise TypeError("BRep memory measurement requires a lowering entry.")
    executable, timing = measure_lower_and_compile(
        lambda: entry.lower(*arguments), lambda lowered: lowered.compile()
    )
    result, warm = measure_repeated(
        lambda: executable(*arguments), warmup=1, repeats=repeats
    )
    evidence = compiler_evidence(
        executable.compiled.cost_analysis(),
        executable.compiled.memory_analysis(),
        source=source,
        unavailable_reason="Compiler did not supply all cost or memory estimates.",
    )
    return {
        "lowering_seconds": timing.lowering_seconds,
        "compilation_seconds": timing.compilation_seconds,
        "warm": warm.to_seconds_dict(),
        "compiler": asdict(evidence),
        "output_bytes": logical_array_bytes(result),
        "argument_payload_bytes": logical_array_bytes(arguments),
    }


def _measure_host_phase[T](operation: Callable[[], T]) -> tuple[T, dict[str, Any]]:
    """Measure host preparation duration, traced allocation peak, and retained bytes."""
    value, elapsed_seconds = measure_host(operation)
    _, host_peak_bytes = host_allocation_peak(operation)
    return value, {
        "preparation_seconds": elapsed_seconds,
        "host_preparation_peak_bytes": host_peak_bytes,
        "retained_bytes": logical_array_bytes(value),
    }


def _safe_scaling_exponent(capacities: list[int], values: list[int]) -> float | None:
    if len(capacities) < 2 or any(value <= 0 for value in values):
        return None
    return fitted_scaling_exponent(capacities, values)


def _nurbs_quadrature_gates(cases: list[dict[str, Any]]) -> dict[str, Any]:
    quadrature_points = [int(case["quadrature_points"]) for case in cases]
    plan_retained = [
        int(case["quadrature_preparation"]["retained_bytes"]) for case in cases
    ]
    result: dict[str, Any] = {
        "quadrature_preparation": {
            "retained_bytes": plan_retained,
            "retained_scaling_exponent": _safe_scaling_exponent(
                quadrature_points, plan_retained
            ),
            "phase": "host-nurbs-quadrature-preparation",
        }
    }
    for name, phase in (
        ("evaluate", "nurbs-quadrature-evaluate"),
        ("evaluate_curvatures", "nurbs-quadrature-evaluate-curvatures"),
    ):
        temp_raw = [case[name]["compiler"]["temporary_bytes"] for case in cases]
        temp_ints = [
            value
            for value in temp_raw
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        temp_bytes = temp_ints if len(temp_ints) == len(temp_raw) else []
        out_bytes = [int(case[name]["output_bytes"]) for case in cases]
        ratios = (
            [
                later / max(earlier, 1)
                for earlier, later in zip(temp_bytes, temp_bytes[1:])
            ]
            if temp_bytes
            else []
        )
        result[name] = {
            "temporary_bytes": temp_bytes,
            "temporary_doubling_ratios": ratios,
            "temporary_scaling_exponent": _safe_scaling_exponent(
                quadrature_points, temp_bytes
            ),
            "output_bytes": out_bytes,
            "output_scaling_exponent": _safe_scaling_exponent(
                quadrature_points, out_bytes
            ),
            "smallest_warm_seconds": cases[0][name]["warm"]["median_seconds"],
            "largest_warm_seconds": cases[-1][name]["warm"]["median_seconds"],
            "phase": phase,
            "timing_acceptance": "deferred-serialized-wave",
        }
    return result


def _run_box_cases(
    *,
    boxes: list[int],
    num_points: int,
    repeats: int,
    candidate: bool,
) -> list[dict[str, Any]]:
    if len(boxes) < 4 or any(b != 2 * a for a, b in zip(boxes, boxes[1:])):
        raise ValueError("Box capacities must double and contain at least four cases.")
    cases: list[dict[str, Any]] = []
    for count in boxes:
        mesh = box_mesh(count)
        points = jnp.asarray(
            np.random.default_rng(72).uniform(-0.25, 1.25, (num_points, 3)),
            dtype=jnp.float64,
        )
        case: dict[str, Any] = {
            "boxes": count,
            "faces": mesh.faces.shape[0],
            "vertices": mesh.vertices.shape[0],
            "points": num_points,
        }
        if not candidate:
            case["nearest"] = _measure(
                dense_nearest, (mesh.vertices, mesh.faces, points), repeats
            )
            case["winding"] = _measure(
                dense_winding, (mesh.vertices, mesh.faces, points), repeats
            )
            case["logical_pair_workspace_bytes"] = (
                num_points * mesh.faces.shape[0] * 3 * 8
            )
        else:
            tree, peak = host_allocation_peak(lambda: TriangleBVH(mesh))
            case["prepared_topology_bytes"] = logical_array_bytes(tree)
            case["host_preparation_peak_bytes"] = peak
            case["nearest"] = _measure(candidate_nearest, (tree, points), repeats)
            case["nearest_dynamic"] = _measure(
                candidate_dynamic_nearest, (tree, mesh.vertices, points), repeats
            )
            case["winding"] = _measure(candidate_winding, (tree, points), repeats)
            case["winding_dynamic"] = _measure(
                candidate_dynamic_winding, (tree, mesh.vertices, points), repeats
            )
        cases.append(case)
        jax.clear_caches()
    return cases


def _run_nurbs_quadrature_cases(
    patch_capacities: list[int],
    quadrature_order: int,
    repeats: int,
) -> list[dict[str, Any]]:
    if len(patch_capacities) < 2 or any(
        later <= earlier for earlier, later in zip(patch_capacities, patch_capacities[1:])
    ):
        raise ValueError(
            "Patch capacities must be strictly increasing and contain at least two cases."
        )
    if quadrature_order < 1:
        raise ValueError("quadrature_order must be at least one.")
    model = trimmed_plate_brep()
    cases: list[dict[str, Any]] = []
    for capacity in patch_capacities:
        atlas, untrim_phase = _measure_host_phase(lambda: untrim_brep_model(model))
        if capacity < atlas.num_patches:
            raise ValueError(
                f"Patch capacity {capacity} must be at least the base atlas patch count "
                f"({atlas.num_patches})."
            )
        split, split_phase = _measure_host_phase(
            lambda: prepare_nurbs_patch_split(
                atlas, strategy="area_balanced", target_patches=capacity
            )
        )
        plan, quad_phase = _measure_host_phase(
            lambda: prepare_nurbs_quadrature(
                split, rule="gauss_legendre", order=quadrature_order
            )
        )
        untrim_phase.update(
            {
                "base_patches": atlas.num_patches,
                "pool_points": atlas.num_pool_points,
                "accepted": atlas.evidence.accepted,
                "watertight": atlas.evidence.watertight,
            }
        )
        split_phase["children"] = split.num_children
        quad_phase["points"] = plan.num_points
        case: dict[str, Any] = {
            "patches": split.num_children,
            "quadrature_order": quadrature_order,
            "quadrature_points": plan.num_points,
            "untrim": untrim_phase,
            "split_preparation": split_phase,
            "quadrature_preparation": quad_phase,
            "evaluate": _measure(
                candidate_nurbs_split_quadrature,
                (split, plan, atlas.patches),
                repeats,
                source="jax-compiled-nurbs-quadrature",
            ),
            "evaluate_curvatures": _measure(
                candidate_nurbs_split_quadrature_curvatures,
                (split, plan, atlas.patches),
                repeats,
                source="jax-compiled-nurbs-quadrature",
            ),
        }
        cases.append(case)
        jax.clear_caches()
    return cases


def _logarithmic_scan_fit(
    capacities: list[int], temporary_bytes: list[int], points: int
) -> dict[str, Any]:
    """Fit the prepared nearest scan's declared Q*(k+log F) scratch envelope."""
    logarithms = np.log2(np.asarray(capacities, dtype=np.float64))
    values = np.asarray(temporary_bytes, dtype=np.float64)
    design = np.column_stack((np.ones_like(logarithms), logarithms))
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    predicted = design @ coefficients
    residuals = values - predicted
    normalized = values / (points * (2.0 + logarithms))
    normalized_ratios = normalized[1:] / normalized[:-1]
    return {
        "formula": "O(Q*(k+log2(F))), k=2; prepared topology/output excluded",
        "intercept_bytes": float(coefficients[0]),
        "bytes_per_log2_face": float(coefficients[1]),
        "predicted_bytes": predicted.tolist(),
        "residual_bytes": residuals.tolist(),
        "relative_residuals": (residuals / np.maximum(values, 1.0)).tolist(),
        "normalized_bytes": normalized.tolist(),
        "normalized_doubling_ratios": normalized_ratios.tolist(),
        "pass": len(capacities) >= 4
        and bool(np.all(normalized_ratios <= 1.25))
        and bool(np.all(np.abs(residuals) <= 0.25 * np.maximum(values, 1.0))),
    }


def _gates(baseline: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    capacities = [case["faces"] for case in cases]
    result: dict[str, Any] = {}
    for operation in ("nearest", "winding"):
        baseline_bytes = [
            case[operation]["compiler"]["temporary_bytes"] for case in baseline["cases"]
        ]
        for suffix in ("", "_dynamic"):
            name = operation + suffix
            candidate_bytes = [
                case[name]["compiler"]["temporary_bytes"] for case in cases
            ]
            gate = evaluate_memory_gate(
                capacities, baseline_bytes, candidate_bytes, MemoryGatePolicy()
            )
            ratios = [
                later / max(earlier, 1)
                for earlier, later in zip(candidate_bytes, candidate_bytes[1:])
            ]
            scaling_pass = all(ratio <= 1.25 for ratio in ratios)
            log_fit = (
                _logarithmic_scan_fit(
                    capacities,
                    [case["nearest"]["compiler"]["temporary_bytes"] for case in cases],
                    cases[0]["points"],
                )
                if operation == "nearest"
                else None
            )
            if log_fit is not None:
                scaling_pass = log_fit["pass"]
            base_time = baseline["cases"][0][operation]["warm"]["median_seconds"]
            candidate_time = cases[0][name]["warm"]["median_seconds"]
            result[name] = {
                "memory_gate": gate.to_dict(),
                "candidate_doubling_ratios": ratios,
                "candidate_scaling_exponent": fitted_scaling_exponent(
                    capacities, candidate_bytes
                ),
                "fixed_scan_axis_scaling_pass": scaling_pass,
                "logarithmic_scan_fit": log_fit,
                "phase": "refit-plus-query" if suffix else "prepared-query-scan",
                "scaling_scope": "prepared-query-scan; dynamic refit is a separate topology phase"
                if operation == "nearest"
                else "fixed-scan-axis",
                "smallest_dense_warm_seconds": base_time,
                "smallest_candidate_warm_seconds": candidate_time,
                "smallest_warm_ratio": candidate_time / base_time,
                "timing_acceptance": "deferred-serialized-wave",
                "decision": "adopt"
                if gate.decision == "adopt" and scaling_pass
                else "retain-baseline",
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--route", choices=get_args(GeometryBRepBenchmarkRoute), required=True
    )
    parser.add_argument("--boxes", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--points", type=int, default=32)
    parser.add_argument(
        "--patch-capacities", type=int, nargs="+", default=[16, 32, 64, 128]
    )
    parser.add_argument("--quadrature-order", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path(__file__).with_name("memory_geometry_brep_baseline.json"),
    )
    args = parser.parse_args()
    route = parse(args.route, GeometryBRepBenchmarkRoute, "route")
    match route:
        case "baseline":
            destination = args.output or Path(__file__).with_name(
                "memory_geometry_brep_baseline.json"
            )
            cases = _run_box_cases(
                boxes=args.boxes,
                num_points=args.points,
                repeats=args.repeats,
                candidate=False,
            )
            configuration: dict[str, Any] = {
                "boxes": args.boxes,
                "points": args.points,
                "repeats": args.repeats,
            }
            gates: dict[str, Any] = {}
        case "candidate":
            destination = args.output or Path(__file__).with_name(
                "memory_geometry_brep.json"
            )
            cases = _run_box_cases(
                boxes=args.boxes,
                num_points=args.points,
                repeats=args.repeats,
                candidate=True,
            )
            configuration = {
                "boxes": args.boxes,
                "points": args.points,
                "repeats": args.repeats,
            }
            gates = _gates(json.loads(args.baseline.read_text()), cases)
        case "nurbs_quadrature":
            destination = args.output or Path(__file__).with_name(
                "memory_geometry_brep_nurbs_quadrature.json"
            )
            cases = _run_nurbs_quadrature_cases(
                args.patch_capacities, args.quadrature_order, args.repeats
            )
            configuration = {
                "patch_capacities": args.patch_capacities,
                "quadrature_order": args.quadrature_order,
                "repeats": args.repeats,
            }
            gates = _nurbs_quadrature_gates(cases)
        case _:
            assert_never(route)

    record = {
        "identity": capture_benchmark_identity(
            Path(__file__).parents[1], Path(__file__), EVIDENCE_FIELDS
        ).to_dict(),
        "environment": capture_environment().to_dict(),
        "route": route,
        "configuration": configuration,
        "cases": cases,
        "process_peak_rss_bytes": process_peak_rss_bytes(),
        "gates": gates,
    }
    write_json_atomic(destination, record)
    print(
        json.dumps(
            {
                "output": str(destination),
                "gates": record["gates"],
                "peak_rss_bytes": record["process_peak_rss_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
