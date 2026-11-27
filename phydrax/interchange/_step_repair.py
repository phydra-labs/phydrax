#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Opt-in STEP/IGES topology repairs and displacement-bounded B-Rep healing.

``StepRepairPolicy`` preserves exact geometry-preserving repairs with zero
carrier or tolerance changes. ``StepHealingPolicy`` adds explicit, opt-in,
displacement-bounded industrial healing backed by native C++20 interval-jet
p-curve recovery and topology healing kernels, producing auditable
``BRepHealingEvidence`` or failing closed with structured ``BRepHealingFailure``
and surface-mesh fallback handoff.
"""

from __future__ import annotations

import inspect
from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import isfinite, pi
from numbers import Real
from typing import final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._physical import SpatialCoordinateContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..geometry._atlas import TrimDomain
from ..geometry.brep._boolean_core import PeriodicPCurve
from ..geometry.brep._constructors import (
    _check_solid_edge_balance,
    _face_trim_domain,
    assemble_brep_model,
    BRepTessellationPolicy,
)
from ..geometry.brep._exact import fraction_up
from ..geometry.brep._measure import brep_shell_volume_sign, BRepMeasureRefusal
from ..geometry.brep._model import (
    _brep_model_source_revision,
    _validate_conic_endpoint_lifts,
    _validate_conic_phase_endpoint_lifts,
    _validate_curve_trim_domains,
    _validate_degenerate_coedge_poles,
    _validate_exact_line_face_bindings,
    _validate_native_period_patch_bindings,
    BRepGeometry,
    BRepImportReport,
    BRepModel,
    BRepSourceBindingProof,
)
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    OffsetSurface,
    PlanePatch,
    SpherePatch,
    surface_differential,
    SurfaceIsoparametricCurve,
    TorusPatch,
)
from ..geometry.brep._placed import PlacedSurface
from ..geometry.surface._repair import SurfaceRepairPolicy
from ..typing import parse
from ._cad import (
    _bind_stage_face_gap_bounds,
    CadInterchangeError,
    CadRefusal,
    CadStage,
    certify_brep_coedge_face_gap_bounds,
    certify_curve_pair_hausdorff_interval,
    certify_curve_plane_gap_interval,
    certify_curve_surface_gap_interval,
    curve_parameter,
    natural_box,
    recover_pcurve,
    refuse,
    StagedCoedge,
    StagedFace,
)
from ._report import AdapterLoss


if TYPE_CHECKING:
    from .._meshcore import CadModel, NativeBrepSession


type _Point3 = tuple[Fraction, Fraction, Fraction]
type _Plane = tuple[_Point3, _Point3, int]
type _ConvexShell = tuple[
    tuple[_Point3, ...],
    tuple[_Plane, ...],
    tuple[tuple[_Point3, _Point3], ...],
]

BRepHealingAction: TypeAlias = Literal[
    "preserved",
    "pcurve-recovered",
    "vertex-merged",
    "edge-stitched",
    "micro-edge-collapsed",
    "sliver-face-removed",
    "seam-normalized",
    "shell-oriented",
    "face-capped",
    "refused",
]

BRepHealingDefectKind: TypeAlias = Literal[
    "vertex-gap",
    "edge-gap",
    "open-edge",
    "pcurve-recovery-failed",
    "micro-edge-uncollapsed",
    "sliver-face-unremoved",
    "seam-unresolved",
    "shell-orientation-unresolved",
    "cap-unresolved",
    "tolerance-exceeded",
    "irrecoverable-topology",
]

BRepHealingEntityKind: TypeAlias = Literal[
    "vertex",
    "edge",
    "coedge",
    "face",
    "shell",
    "solid",
]

_TWO_PI = 2.0 * pi
_MESH_FALLBACK_GUIDANCE = (
    "Use handoff_unhealed_brep_to_surface_mesh(failure.stage, tolerance=...) "
    "followed by phydrax.geometry.surface.repair_surface_mesh or "
    "phydrax.meshing.SurfaceEnvelopeSource for irreparably dirty geometry."
)
_GL4_NODES = np.asarray(
    (
        0.069431844202973712,
        0.330009478207571867,
        0.669990521792428133,
        0.930568155797026288,
    ),
    dtype=np.float64,
)
_GL4_WEIGHTS = np.asarray(
    (
        0.173927422568726929,
        0.326072577431273071,
        0.326072577431273071,
        0.173927422568726929,
    ),
    dtype=np.float64,
)
_PROBE_RAY_DIRECTIONS: tuple[tuple[float, float, float], ...] = (
    (0.5773502691896257, 0.6180339887498949, 0.5335714223523482),
    (-0.7310585786300049, 0.4142135623730951, 0.5421802979521984),
    (0.31622776601683794, -0.816496580927726, 0.48304589153964794),
)


def _require_bool(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool; got {value!r}")
    return value


def _require_nonnegative_finite(value: object, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real; got {value!r}")
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative; got {value!r}")
    return result


def _require_nonnegative_int(value: object, name: str, /) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int):
        raise TypeError(f"{name} must be a nonnegative int; got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value!r}")
    return value


# ------------------------------------------------------- Legacy Exact Repair


@final
class StepRepairPolicy(StrictModule):
    """Permit only named geometry-preserving repairs.

    All switches default to false. Face-sense repair supports closed convex
    linear polyhedra with rational supporting-plane evidence. Seam insertion
    supports coaxial cylinder bands and native sphere/torus natural charts.
    Other families refuse explicitly. No switch permits moving geometry,
    fitting a repair, or growing tolerance.
    """

    add_missing_seams: bool = eqx.field(static=True)
    reverse_inverted_shells: bool = eqx.field(static=True)
    orient_face_senses: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        add_missing_seams: bool = False,
        reverse_inverted_shells: bool = False,
        orient_face_senses: bool = False,
    ) -> None:
        for value in (add_missing_seams, reverse_inverted_shells, orient_face_senses):
            if not isinstance(value, bool):
                raise TypeError(
                    f"StepRepairPolicy.switches must be bool values; got {value!r}"
                )
        self.add_missing_seams = add_missing_seams
        self.reverse_inverted_shells = reverse_inverted_shells
        self.orient_face_senses = orient_face_senses


def repair_record(entity: str, reason: str, /) -> AdapterLoss:
    """Retain the source entity and the proof authorizing its repair."""
    return AdapterLoss(
        f"geometry.step-repairs.{entity}",
        "import",
        "transformed",
        reason,
        changes_interpretation=False,
    )


def supporting_plane_sense(
    patch: PlanePatch,
    points: tuple[np.ndarray, ...],
    label: str,
    /,
) -> int:
    """Prove outward coorientation of a convex linear shell, using rational dots."""
    sides = _plane_sides(patch, points)
    if sides and all(value <= 0 for value in sides) and any(value < 0 for value in sides):
        return 1
    if sides and all(value >= 0 for value in sides) and any(value > 0 for value in sides):
        return -1
    raise refuse(
        "unsupported-entity",
        label,
        "Face-sense repair requires a strict rational supporting plane of a convex linear shell; "
        "nonconvex, degenerate, curved, or unresolved outward tests refuse.",
    )


def _plane_sides(
    patch: PlanePatch, points: tuple[np.ndarray, ...], /
) -> tuple[Fraction, ...]:
    first = tuple(Fraction(float(value)) for value in np.asarray(patch.first_axis))
    second = tuple(Fraction(float(value)) for value in np.asarray(patch.second_axis))
    origin = tuple(Fraction(float(value)) for value in np.asarray(patch.origin))
    normal = tuple(
        first[(axis + 1) % 3] * second[(axis + 2) % 3]
        - first[(axis + 2) % 3] * second[(axis + 1) % 3]
        for axis in range(3)
    )
    return tuple(
        sum(
            (
                (Fraction(float(point[axis])) - origin[axis]) * normal[axis]
                for axis in range(3)
            ),
            Fraction(0),
        )
        for point in points
    )


def _assemble(
    model: BRepModel,
    geometry: BRepGeometry,
    /,
    *,
    tessellation: BRepTessellationPolicy | None = None,
) -> BRepModel:
    return assemble_brep_model(
        geometry,
        model.patches,
        model.parameter_bounds,
        model.orientation,
        model.physical_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=model.report.import_policy_id,
        converted_surface_count=model.report.converted_surface_count,
        curve_surface_tolerance=model.report.curve_surface_tolerance,
        curve_surface_scale=model.report.curve_surface_scale,
        tessellation=tessellation,
        trim_domains=model.trim_domains,
    )


def _shell_polyhedron(
    model: BRepModel, geometry: BRepGeometry, shell: int, /
) -> _ConvexShell:
    vertex_ids = tuple(
        sorted(
            {
                vertex
                for face in geometry.shell_faces[shell]
                for loop in geometry.face_loops[face]
                for coedge in loop
                for vertex in geometry.edge_vertices[geometry.coedge_edges[coedge]]
            }
        )
    )
    if not vertex_ids:
        raise ValueError(f"Shell {shell} has no source vertices.")
    exact_points = geometry.vertex_exact_points
    points_list: list[_Point3] = []
    for vertex in vertex_ids:
        exact_point = exact_points[vertex]
        if exact_point is not None:
            points_list.append((exact_point[0], exact_point[1], exact_point[2]))
        else:
            point = np.asarray(geometry.vertex_points[vertex])
            points_list.append(
                (
                    Fraction.from_float(float(point[0])),
                    Fraction.from_float(float(point[1])),
                    Fraction.from_float(float(point[2])),
                )
            )
    points: tuple[_Point3, ...] = tuple(points_list)
    point_by_vertex = dict(zip(vertex_ids, points, strict=True))
    planes: list[_Plane] = []
    edge_ids: set[tuple[int, int]] = set()

    def vector(first: _Point3, second: _Point3, /) -> _Point3:
        return (
            second[0] - first[0],
            second[1] - first[1],
            second[2] - first[2],
        )

    def cross(first: _Point3, second: _Point3, /) -> _Point3:
        return (
            first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0],
        )

    def dot(first: _Point3, second: _Point3, /) -> Fraction:
        return sum(
            (first[axis] * second[axis] for axis in range(3)),
            Fraction(0),
        )

    for face in geometry.shell_faces[shell]:
        patch = model.patches[face]
        if not isinstance(patch, PlanePatch):
            raise ValueError(
                f"Convex STEP shell repair requires plane faces; got face {face}."
            )
        loops = geometry.face_loops[face]
        if len(loops) != 1 or len(loops[0]) < 3:
            raise ValueError(
                f"Convex STEP shell repair requires one simple face loop; got face {face}."
            )
        polygon: list[int] = []
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            curve_index = geometry.edge_curves[edge]
            if curve_index < 0 or not isinstance(geometry.curves[curve_index], LineCurve):
                raise ValueError(
                    f"Convex STEP shell repair requires linear edges; got edge {edge}."
                )
            first_vertex, second_vertex = geometry.edge_vertices[edge]
            start, _ = (
                (first_vertex, second_vertex)
                if geometry.coedge_senses[coedge] > 0
                else (second_vertex, first_vertex)
            )
            polygon.append(start)
            edge_ids.add(
                (min(first_vertex, second_vertex), max(first_vertex, second_vertex))
            )
        origin_values = np.asarray(patch.origin)
        origin: _Point3 = (
            Fraction.from_float(float(origin_values[0])),
            Fraction.from_float(float(origin_values[1])),
            Fraction.from_float(float(origin_values[2])),
        )
        first_axis_values = np.asarray(patch.first_axis)
        first_axis: _Point3 = (
            Fraction.from_float(float(first_axis_values[0])),
            Fraction.from_float(float(first_axis_values[1])),
            Fraction.from_float(float(first_axis_values[2])),
        )
        second_axis_values = np.asarray(patch.second_axis)
        second_axis: _Point3 = (
            Fraction.from_float(float(second_axis_values[0])),
            Fraction.from_float(float(second_axis_values[1])),
            Fraction.from_float(float(second_axis_values[2])),
        )
        normal = cross(first_axis, second_axis)
        if not any(normal):
            raise ValueError(f"Plane face {face} has a degenerate normal.")
        face_points = tuple(point_by_vertex[vertex] for vertex in polygon)
        if any(dot(vector(origin, point), normal) != 0 for point in face_points):
            raise ValueError(
                f"Plane face {face} does not contain its exact source loop vertices."
            )
        turns = []
        for index in range(len(face_points)):
            first = vector(
                face_points[index], face_points[(index + 1) % len(face_points)]
            )
            second = vector(
                face_points[(index + 1) % len(face_points)],
                face_points[(index + 2) % len(face_points)],
            )
            turn = dot(cross(first, second), normal)
            if turn:
                turns.append(1 if turn > 0 else -1)
        if not turns or len(set(turns)) != 1:
            raise ValueError(f"Plane face {face} is not a convex nondegenerate polygon.")
        sides = {
            1 if side > 0 else -1
            for point in points
            if (side := dot(vector(origin, point), normal)) != 0
        }
        if len(sides) != 1:
            raise ValueError(
                f"Plane face {face} is not a strict convex-shell supporting plane."
            )
        planes.append((origin, normal, next(iter(sides))))
    edges = tuple(
        (point_by_vertex[first], point_by_vertex[second])
        for first, second in sorted(edge_ids)
    )
    return points, tuple(planes), edges


def _strictly_inside(points: tuple[_Point3, ...], planes: tuple[_Plane, ...], /) -> bool:
    for origin, normal, interior_sign in planes:
        for point in points:
            side = sum(
                ((point[axis] - origin[axis]) * normal[axis] for axis in range(3)),
                Fraction(0),
            )
            if side == 0 or (1 if side > 0 else -1) != interior_sign:
                return False
    return True


def _shells_separated(first: _ConvexShell, second: _ConvexShell, /) -> bool:
    first_points, first_planes, first_edges = first
    second_points, second_planes, second_edges = second
    axes = [plane[1] for plane in (*first_planes, *second_planes)]
    for first_edge in first_edges:
        first_direction = tuple(
            first_edge[1][axis] - first_edge[0][axis] for axis in range(3)
        )
        for second_edge in second_edges:
            second_direction = tuple(
                second_edge[1][axis] - second_edge[0][axis] for axis in range(3)
            )
            axis = (
                first_direction[1] * second_direction[2]
                - first_direction[2] * second_direction[1],
                first_direction[2] * second_direction[0]
                - first_direction[0] * second_direction[2],
                first_direction[0] * second_direction[1]
                - first_direction[1] * second_direction[0],
            )
            if any(axis):
                axes.append(axis)
    for axis in axes:
        first_projection = tuple(
            sum(
                (point[index] * axis[index] for index in range(3)),
                Fraction(0),
            )
            for point in first_points
        )
        second_projection = tuple(
            sum(
                (point[index] * axis[index] for index in range(3)),
                Fraction(0),
            )
            for point in second_points
        )
        if max(first_projection) < min(second_projection) or max(second_projection) < min(
            first_projection
        ):
            return True
    return False


def _shell_nesting_depth(
    model: BRepModel,
    geometry: BRepGeometry,
    shell: int,
    shells: tuple[int, ...],
    /,
) -> int:
    polyhedra = {item: _shell_polyhedron(model, geometry, item) for item in shells}
    source_points = polyhedra[shell][0]
    depth = 0
    for other in shells:
        if other == shell:
            continue
        other_points, other_planes, _ = polyhedra[other]
        source_inside = _strictly_inside(source_points, other_planes)
        other_inside = _strictly_inside(other_points, polyhedra[shell][1])
        if source_inside and other_inside:
            raise ValueError("Two source shells have identical strict containment.")
        if source_inside:
            depth += 1
        elif not other_inside and not _shells_separated(
            polyhedra[shell], polyhedra[other]
        ):
            raise ValueError(
                f"Shells {shell} and {other} overlap or touch without strict nesting."
            )
    return depth


def _shell_reversal_record(
    policy: StepRepairPolicy, label: str, volume_sign: int, depth: int, /
) -> AdapterLoss | None:
    if volume_sign not in (-1, 1):
        raise ValueError(f"Shell {label} has no certified nonzero volume sign.")
    expected_positive = depth % 2 == 0
    if (volume_sign > 0) == expected_positive:
        return None
    if not policy.reverse_inverted_shells:
        raise refuse(
            "inverted-shell",
            label,
            f"Certified signed volume sign {volume_sign} disagrees with "
            f"nesting depth {depth} ({'outer' if expected_positive else 'cavity'}); "
            "enable StepRepairPolicy(reverse_inverted_shells=True).",
        )
    return repair_record(
        label,
        f"Reversed shell: certified signed volume sign {volume_sign} "
        f"has the wrong sign at certified nesting depth {depth}; carriers and tolerance unchanged.",
    )


def repair_shells(
    model: BRepModel,
    policy: StepRepairPolicy,
    labels: tuple[str, ...],
    /,
) -> tuple[BRepModel, tuple[AdapterLoss, ...]]:
    """Reverse only shells whose certified sign disagrees with strict nesting."""
    geometry = model.geometry
    if not geometry.solid_shells:
        return model, ()
    volume_signs = tuple(
        brep_shell_volume_sign(model, shell) for shell in range(len(geometry.shell_faces))
    )
    signs = list(geometry.shell_orientations)
    repairs: list[AdapterLoss] = []
    for shells in geometry.solid_shells:
        shell_group = tuple(shells)
        for shell in shell_group:
            depth = _shell_nesting_depth(model, geometry, shell, shell_group)
            record = _shell_reversal_record(
                policy, labels[shell], volume_signs[shell], depth
            )
            if record is not None:
                signs[shell] = tuple(-sign for sign in signs[shell])
                repairs.append(record)
    if not repairs:
        return model, ()
    tessellation = None
    if model.tessellation is not None:
        tessellation = BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    return (
        _assemble(
            model,
            replace(geometry, shell_orientations=tuple(signs)),
            tessellation=tessellation,
        ),
        tuple(repairs),
    )


def audit_shells(
    model: BRepModel,
    policy: StepRepairPolicy,
    labels: tuple[str, ...],
    /,
) -> tuple[BRepModel, tuple[AdapterLoss, ...], tuple[str, ...]]:
    """Audit source shell signs; unresolved unsupported evidence stays explicit."""
    try:
        repaired, records = repair_shells(model, policy, labels)
        return repaired, records, ()
    except CadInterchangeError as error:
        if error.refusal.reason == "inverted-shell" or policy.reverse_inverted_shells:
            raise
        reason = str(error)
    except (NotImplementedError, ValueError) as error:
        if policy.reverse_inverted_shells:
            raise refuse("unsupported-entity", "shells", str(error)) from error
        reason = str(error)
    return (
        model,
        (),
        tuple(f"orientation_unresolved {label}: {reason}" for label in labels),
    )


def _cylinder_ring(
    stage: CadStage,
    patch: CylinderPatch,
    edge: int,
    label: str,
    axis: tuple[Fraction, ...],
    origin: tuple[Fraction, ...],
    component: int,
    /,
) -> tuple[float, int, int]:
    """Prove one full cylinder boundary circle and its authored seam endpoint."""
    curve = stage.curves[stage.edge_curves[edge]]
    if (
        not isinstance(curve, CircleCurve)
        or stage.edge_ranges[edge] != (0.0, 2 * np.pi)
        or stage.edge_vertices[edge][0] != stage.edge_vertices[edge][1]
        or not np.array_equal(curve.first_axis, patch.first_axis)
        or not np.array_equal(curve.second_axis, patch.second_axis)
        or float(curve.radius) != float(patch.radius)
    ):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam bounds must share the native circle frame and radius.",
        )
    center = tuple(Fraction(float(x)) for x in np.asarray(curve.center))
    height = (center[component] - origin[component]) / axis[component]
    vertex = stage.edge_vertices[edge][0]
    expected = tuple(
        center[i] + Fraction(float(patch.radius)) * Fraction(float(patch.first_axis[i]))
        for i in range(3)
    )
    if (
        any(center[i] != origin[i] + height * axis[i] for i in range(3))
        or Fraction(float(height)) != height
        or any(
            Fraction(float(stage.vertices[vertex][i])) != expected[i] for i in range(3)
        )
    ):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam endpoints lack rational axial incidence; geometry-moving repair refuses.",
        )
    return float(height), edge, vertex


def add_cylinder_seam(
    stage: CadStage,
    patch: CylinderPatch,
    loops: list[list[StagedCoedge]],
    label: str,
    /,
) -> list[StagedCoedge]:
    """Join two authored full axial circle bounds with one longitudinal seam."""
    if len(loops) != 2 or any(len(loop) != 1 for loop in loops):
        raise refuse(
            "unsupported-entity",
            label,
            "Cylinder seam repair requires exactly two full circle bounds.",
        )
    rings: list[tuple[float, int, int]] = []
    axis = tuple(Fraction(float(x)) for x in np.asarray(patch.axis))
    origin = tuple(Fraction(float(x)) for x in np.asarray(patch.origin))
    component = next((i for i, value in enumerate(axis) if value), None)
    if component is None:
        raise refuse("unsupported-entity", label, "Cylinder axis is degenerate.")
    for loop in loops:
        rings.append(
            _cylinder_ring(stage, patch, loop[0].edge, label, axis, origin, component)
        )
    rings.sort()
    (lower, bottom, start), (upper, top, end) = rings
    if not lower < upper:
        raise refuse(
            "unsupported-entity", label, "Cylinder seam requires distinct axial bounds."
        )
    seam_curve = SurfaceIsoparametricCurve(patch, 0, 0.0, parameter_range=(lower, upper))
    seam = stage.edge(seam_curve, start, end, label, parameter_range=(lower, upper))
    source = LineCurve((0.0, 0.0), (0.0, 1.0))
    for edge in (bottom, top):
        stage.native_phase(edge, patch, 0)
    # The file supplies none of these p-curves; the repair constructs them.
    return [
        StagedCoedge(
            bottom, 1, LineCurve((0.0, lower), (1.0, 0.0)), label, origin="absent"
        ),
        StagedCoedge(
            seam, 1, PeriodicPCurve(source, patch, (1, 0)), label, origin="absent"
        ),
        StagedCoedge(
            top, -1, LineCurve((0.0, upper), (1.0, 0.0)), label, origin="absent"
        ),
        StagedCoedge(
            seam, -1, PeriodicPCurve(source, patch, (0, 0)), label, origin="absent"
        ),
    ]


# ---------------------------------------------- Audited Industrial Healing API


@final
class StepHealingPolicy(StrictModule, NonTrainableState):
    """Explicit opt-in, displacement-bounded industrial STEP/IGES healing policy.

    Every destructive or geometry-moving switch defaults to ``False`` and
    ``max_healing_tolerance`` defaults to ``0.0`` so default construction is a
    zero-displacement audit policy. Enabling any geometry-moving switch requires
    a strictly positive finite ``max_healing_tolerance``.
    """

    add_missing_seams: bool = eqx.field(static=True)
    reverse_inverted_shells: bool = eqx.field(static=True)
    orient_face_senses: bool = eqx.field(static=True)
    recover_general_pcurves: bool = eqx.field(static=True)
    stitch_gapped_topology: bool = eqx.field(static=True)
    collapse_micro_edges: bool = eqx.field(static=True)
    min_edge_length: float = eqx.field(static=True)
    remove_sliver_faces: bool = eqx.field(static=True)
    normalize_periodic_seams: bool = eqx.field(static=True)
    orient_general_shells: bool = eqx.field(static=True)
    cap_missing_faces: bool = eqx.field(static=True)
    max_healing_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        add_missing_seams: bool = False,
        reverse_inverted_shells: bool = False,
        orient_face_senses: bool = False,
        recover_general_pcurves: bool = False,
        stitch_gapped_topology: bool = False,
        collapse_micro_edges: bool = False,
        min_edge_length: float = 0.0,
        remove_sliver_faces: bool = False,
        normalize_periodic_seams: bool = False,
        orient_general_shells: bool = False,
        cap_missing_faces: bool = False,
        max_healing_tolerance: float = 0.0,
    ) -> None:
        add_seams = _require_bool(
            add_missing_seams, "StepHealingPolicy.add_missing_seams"
        )
        rev_shells = _require_bool(
            reverse_inverted_shells, "StepHealingPolicy.reverse_inverted_shells"
        )
        orient_faces = _require_bool(
            orient_face_senses, "StepHealingPolicy.orient_face_senses"
        )
        rec_pcurves = _require_bool(
            recover_general_pcurves, "StepHealingPolicy.recover_general_pcurves"
        )
        stitch = _require_bool(
            stitch_gapped_topology, "StepHealingPolicy.stitch_gapped_topology"
        )
        collapse = _require_bool(
            collapse_micro_edges, "StepHealingPolicy.collapse_micro_edges"
        )
        slivers = _require_bool(
            remove_sliver_faces, "StepHealingPolicy.remove_sliver_faces"
        )
        norm_seams = _require_bool(
            normalize_periodic_seams, "StepHealingPolicy.normalize_periodic_seams"
        )
        orient_gen = _require_bool(
            orient_general_shells, "StepHealingPolicy.orient_general_shells"
        )
        cap_faces = _require_bool(
            cap_missing_faces, "StepHealingPolicy.cap_missing_faces"
        )
        max_tol = _require_nonnegative_finite(
            max_healing_tolerance, "StepHealingPolicy.max_healing_tolerance"
        )
        min_len = _require_nonnegative_finite(
            min_edge_length, "StepHealingPolicy.min_edge_length"
        )
        moves_geometry = any((rec_pcurves, stitch, collapse, slivers, cap_faces))
        if moves_geometry and max_tol == 0.0:
            raise ValueError(
                "StepHealingPolicy geometry-moving switches require a strictly positive "
                "max_healing_tolerance."
            )
        if collapse and min_len > max_tol:
            raise ValueError(
                "StepHealingPolicy.min_edge_length must not exceed max_healing_tolerance "
                f"when collapse_micro_edges is enabled; got min_edge_length={min_len}, "
                f"max_healing_tolerance={max_tol}."
            )
        self.add_missing_seams = add_seams
        self.reverse_inverted_shells = rev_shells
        self.orient_face_senses = orient_faces
        self.recover_general_pcurves = rec_pcurves
        self.stitch_gapped_topology = stitch
        self.collapse_micro_edges = collapse
        self.min_edge_length = min_len
        self.remove_sliver_faces = slivers
        self.normalize_periodic_seams = norm_seams
        self.orient_general_shells = orient_gen
        self.cap_missing_faces = cap_faces
        self.max_healing_tolerance = max_tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "step-healing-policy",
                "add_missing_seams": add_seams,
                "reverse_inverted_shells": rev_shells,
                "orient_face_senses": orient_faces,
                "recover_general_pcurves": rec_pcurves,
                "stitch_gapped_topology": stitch,
                "collapse_micro_edges": collapse,
                "min_edge_length": min_len,
                "remove_sliver_faces": slivers,
                "normalize_periodic_seams": norm_seams,
                "orient_general_shells": orient_gen,
                "cap_missing_faces": cap_faces,
                "max_healing_tolerance": max_tol,
            }
        )

    @classmethod
    def industrial_solid(
        cls,
        *,
        max_healing_tolerance: float = 1.0e-3,
        min_edge_length: float | None = None,
        cap_missing_faces: bool = True,
    ) -> StepHealingPolicy:
        """Canonical opt-in preset for dirty industrial STEP/IGES solid ingestion."""
        tol = _require_nonnegative_finite(
            max_healing_tolerance, "StepHealingPolicy.max_healing_tolerance"
        )
        if tol <= 0.0:
            raise ValueError(
                "StepHealingPolicy.industrial_solid requires a positive max_healing_tolerance."
            )
        edge_len = 0.25 * tol if min_edge_length is None else float(min_edge_length)
        return cls(
            add_missing_seams=True,
            reverse_inverted_shells=True,
            orient_face_senses=True,
            recover_general_pcurves=True,
            stitch_gapped_topology=True,
            collapse_micro_edges=edge_len > 0.0,
            min_edge_length=edge_len,
            remove_sliver_faces=True,
            normalize_periodic_seams=True,
            orient_general_shells=True,
            cap_missing_faces=cap_missing_faces,
            max_healing_tolerance=tol,
        )

    @property
    def changes_geometry(self) -> bool:
        return any(
            (
                self.recover_general_pcurves,
                self.stitch_gapped_topology,
                self.collapse_micro_edges,
                self.remove_sliver_faces,
                self.cap_missing_faces,
            )
        )

    @property
    def any_healing_enabled(self) -> bool:
        return any(
            (
                self.add_missing_seams,
                self.reverse_inverted_shells,
                self.orient_face_senses,
                self.recover_general_pcurves,
                self.stitch_gapped_topology,
                self.collapse_micro_edges,
                self.remove_sliver_faces,
                self.normalize_periodic_seams,
                self.orient_general_shells,
                self.cap_missing_faces,
            )
        )

    def to_step_repair_policy(self) -> StepRepairPolicy:
        return StepRepairPolicy(
            add_missing_seams=self.add_missing_seams,
            reverse_inverted_shells=self.reverse_inverted_shells,
            orient_face_senses=self.orient_face_senses,
        )


@final
class BRepHealingEntityRecord(StrictModule, NonTrainableState):
    """Per-entity ancestry, action, and certified displacement upper bound."""

    source_entity: str = eqx.field(static=True)
    target_entity: str | None = eqx.field(static=True)
    entity_kind: BRepHealingEntityKind = eqx.field(static=True)
    action: BRepHealingAction = eqx.field(static=True)
    displacement_bound: float = eqx.field(static=True)
    detail: str = eqx.field(static=True)

    def __init__(
        self,
        source_entity: str,
        target_entity: str | None,
        entity_kind: BRepHealingEntityKind,
        action: BRepHealingAction,
        displacement_bound: float,
        detail: str = "",
    ) -> None:
        if not isinstance(source_entity, str) or not source_entity:
            raise ValueError("BRepHealingEntityRecord.source_entity must be nonempty.")
        if target_entity is not None and (
            not isinstance(target_entity, str) or not target_entity
        ):
            raise ValueError(
                "BRepHealingEntityRecord.target_entity must be nonempty or None."
            )
        kind_ = parse(
            entity_kind, BRepHealingEntityKind, "BRepHealingEntityRecord.entity_kind"
        )
        action_ = parse(action, BRepHealingAction, "BRepHealingEntityRecord.action")
        bound = _require_nonnegative_finite(
            displacement_bound, "BRepHealingEntityRecord.displacement_bound"
        )
        if not isinstance(detail, str):
            raise TypeError("BRepHealingEntityRecord.detail must be a string.")
        self.source_entity = source_entity
        self.target_entity = target_entity
        self.entity_kind = kind_
        self.action = action_
        self.displacement_bound = bound
        self.detail = detail


@final
class BRepHealingDefect(StrictModule, NonTrainableState):
    """Structured per-entity defect when healing refuses or flags an issue."""

    source_entity: str = eqx.field(static=True)
    defect_kind: BRepHealingDefectKind = eqx.field(static=True)
    measured_violation: float = eqx.field(static=True)
    tolerance_limit: float = eqx.field(static=True)
    message: str = eqx.field(static=True)
    recommended_fallback: str = eqx.field(static=True)

    def __init__(
        self,
        source_entity: str,
        defect_kind: BRepHealingDefectKind,
        measured_violation: float,
        tolerance_limit: float,
        message: str,
        *,
        recommended_fallback: str = _MESH_FALLBACK_GUIDANCE,
    ) -> None:
        if not isinstance(source_entity, str) or not source_entity:
            raise ValueError("BRepHealingDefect.source_entity must be nonempty.")
        kind_ = parse(defect_kind, BRepHealingDefectKind, "BRepHealingDefect.defect_kind")
        if isinstance(measured_violation, (bool, np.bool_)) or not isinstance(
            measured_violation, Real
        ):
            raise TypeError(
                "BRepHealingDefect.measured_violation must be a nonnegative real."
            )
        violation = float(measured_violation)
        if np.isnan(violation) or violation < 0.0:
            raise ValueError(
                "BRepHealingDefect.measured_violation must be nonnegative and non-NaN."
            )
        limit = _require_nonnegative_finite(
            tolerance_limit, "BRepHealingDefect.tolerance_limit"
        )
        if not isinstance(message, str) or not message:
            raise ValueError("BRepHealingDefect.message must be nonempty.")
        if not isinstance(recommended_fallback, str) or not recommended_fallback:
            raise ValueError("BRepHealingDefect.recommended_fallback must be nonempty.")
        self.source_entity = source_entity
        self.defect_kind = kind_
        self.measured_violation = violation
        self.tolerance_limit = limit
        self.message = message
        self.recommended_fallback = recommended_fallback


@final
class BRepHealingEvidence(StrictModule, NonTrainableState):
    """Complete certified audit trail of an opt-in B-Rep healing pass."""

    source_revision: str = eqx.field(static=True)
    healed_revision: str = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)
    entity_map: tuple[BRepHealingEntityRecord, ...] = eqx.field(static=True)
    max_vertex_displacement: float = eqx.field(static=True)
    max_edge_displacement: float = eqx.field(static=True)
    max_face_displacement: float = eqx.field(static=True)
    max_displacement: float = eqx.field(static=True)
    recovered_pcurves: int = eqx.field(static=True)
    stitched_edges: int = eqx.field(static=True)
    merged_vertices: int = eqx.field(static=True)
    collapsed_micro_edges: int = eqx.field(static=True)
    removed_sliver_faces: int = eqx.field(static=True)
    normalized_seams: int = eqx.field(static=True)
    flipped_shells: int = eqx.field(static=True)
    capped_faces: int = eqx.field(static=True)
    defects: tuple[BRepHealingDefect, ...] = eqx.field(static=True)
    changes_interpretation: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        source_revision: str,
        healed_revision: str,
        policy_id: str,
        entity_map: Sequence[BRepHealingEntityRecord],
        max_vertex_displacement: float,
        max_edge_displacement: float,
        max_face_displacement: float,
        recovered_pcurves: int = 0,
        stitched_edges: int = 0,
        merged_vertices: int = 0,
        collapsed_micro_edges: int = 0,
        removed_sliver_faces: int = 0,
        normalized_seams: int = 0,
        flipped_shells: int = 0,
        capped_faces: int = 0,
        defects: Sequence[BRepHealingDefect] = (),
        changes_interpretation: bool = False,
    ) -> None:
        if not isinstance(source_revision, str) or not source_revision:
            raise ValueError("BRepHealingEvidence.source_revision must be nonempty.")
        if not isinstance(healed_revision, str) or not healed_revision:
            raise ValueError("BRepHealingEvidence.healed_revision must be nonempty.")
        if not isinstance(policy_id, str) or not policy_id:
            raise ValueError("BRepHealingEvidence.policy_id must be nonempty.")
        records = tuple(entity_map)
        if any(not isinstance(item, BRepHealingEntityRecord) for item in records):
            raise TypeError(
                "BRepHealingEvidence.entity_map must contain BRepHealingEntityRecord items."
            )
        defect_rows = tuple(defects)
        if any(not isinstance(item, BRepHealingDefect) for item in defect_rows):
            raise TypeError(
                "BRepHealingEvidence.defects must contain BRepHealingDefect items."
            )
        v_disp = _require_nonnegative_finite(
            max_vertex_displacement, "BRepHealingEvidence.max_vertex_displacement"
        )
        e_disp = _require_nonnegative_finite(
            max_edge_displacement, "BRepHealingEvidence.max_edge_displacement"
        )
        f_disp = _require_nonnegative_finite(
            max_face_displacement, "BRepHealingEvidence.max_face_displacement"
        )
        max_disp = max(v_disp, e_disp, f_disp)
        counts = (
            _require_nonnegative_int(
                recovered_pcurves, "BRepHealingEvidence.recovered_pcurves"
            ),
            _require_nonnegative_int(
                stitched_edges, "BRepHealingEvidence.stitched_edges"
            ),
            _require_nonnegative_int(
                merged_vertices, "BRepHealingEvidence.merged_vertices"
            ),
            _require_nonnegative_int(
                collapsed_micro_edges, "BRepHealingEvidence.collapsed_micro_edges"
            ),
            _require_nonnegative_int(
                removed_sliver_faces, "BRepHealingEvidence.removed_sliver_faces"
            ),
            _require_nonnegative_int(
                normalized_seams, "BRepHealingEvidence.normalized_seams"
            ),
            _require_nonnegative_int(
                flipped_shells, "BRepHealingEvidence.flipped_shells"
            ),
            _require_nonnegative_int(capped_faces, "BRepHealingEvidence.capped_faces"),
        )
        changes = _require_bool(
            changes_interpretation, "BRepHealingEvidence.changes_interpretation"
        )
        self.source_revision = source_revision
        self.healed_revision = healed_revision
        self.policy_id = policy_id
        self.entity_map = records
        self.max_vertex_displacement = v_disp
        self.max_edge_displacement = e_disp
        self.max_face_displacement = f_disp
        self.max_displacement = max_disp
        (
            self.recovered_pcurves,
            self.stitched_edges,
            self.merged_vertices,
            self.collapsed_micro_edges,
            self.removed_sliver_faces,
            self.normalized_seams,
            self.flipped_shells,
            self.capped_faces,
        ) = counts
        self.defects = defect_rows
        self.changes_interpretation = changes
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "brep-healing-evidence",
                "source_revision": source_revision,
                "healed_revision": healed_revision,
                "policy_id": policy_id,
                "max_vertex_displacement": float(v_disp).hex(),
                "max_edge_displacement": float(e_disp).hex(),
                "max_face_displacement": float(f_disp).hex(),
                "max_displacement": float(max_disp).hex(),
                "counts": list(counts),
                "changes_interpretation": changes,
                "entity_map": [
                    [
                        row.source_entity,
                        row.target_entity,
                        row.entity_kind,
                        row.action,
                        float(row.displacement_bound).hex(),
                    ]
                    for row in records
                ],
                "defects": [
                    [
                        item.source_entity,
                        item.defect_kind,
                        float(item.measured_violation).hex()
                        if isfinite(item.measured_violation)
                        else "inf",
                        float(item.tolerance_limit).hex(),
                    ]
                    for item in defect_rows
                ],
            }
        )


class BRepHealingFailure(CadInterchangeError):
    """Fail-closed B-Rep healing refusal carrying offending entities and fallback."""

    defects: tuple[BRepHealingDefect, ...]
    mesh_fallback_hint: str
    stage: CadStage | None

    def __init__(
        self,
        message: str,
        /,
        *,
        defects: Sequence[BRepHealingDefect] = (),
        entity: str = "DATA",
        chain: Sequence[str] = (),
        mesh_fallback_hint: str = _MESH_FALLBACK_GUIDANCE,
        stage: CadStage | None = None,
    ) -> None:
        defect_tuple = tuple(defects)
        if any(not isinstance(item, BRepHealingDefect) for item in defect_tuple):
            raise TypeError(
                "BRepHealingFailure.defects must contain BRepHealingDefect values."
            )
        if not isinstance(mesh_fallback_hint, str) or not mesh_fallback_hint:
            raise ValueError("BRepHealingFailure.mesh_fallback_hint must be nonempty.")
        self.defects = defect_tuple
        self.mesh_fallback_hint = mesh_fallback_hint
        self.stage = stage
        summary_entities = ", ".join(
            dict.fromkeys(item.source_entity for item in defect_tuple[:8])
        )
        detail = message
        if summary_entities:
            detail = f"{detail} Offending entities: {summary_entities}."
        detail = f"{detail} Fallback: {mesh_fallback_hint}"
        super().__init__(
            CadRefusal("inconsistent-geometry", entity, tuple(chain), detail)
        )


@final
class CertifiedPCurveRecovery(StrictModule, NonTrainableState):
    """Interval-certified 2D B-spline p-curve recovered by native meshcore."""

    pcurve: BSplineCurve
    certified_max_gap: float = eqx.field(static=True)
    crosses_seam: bool = eqx.field(static=True)
    touches_pole: bool = eqx.field(static=True)

    def __init__(
        self,
        pcurve: BSplineCurve,
        certified_max_gap: float,
        *,
        crosses_seam: bool = False,
        touches_pole: bool = False,
    ) -> None:
        if not isinstance(pcurve, BSplineCurve) or pcurve.ambient_dimension != 2:
            raise TypeError("CertifiedPCurveRecovery.pcurve must be a 2D BSplineCurve.")
        gap = _require_nonnegative_finite(
            certified_max_gap, "CertifiedPCurveRecovery.certified_max_gap"
        )
        self.pcurve = pcurve
        self.certified_max_gap = gap
        self.crosses_seam = _require_bool(
            crosses_seam, "CertifiedPCurveRecovery.crosses_seam"
        )
        self.touches_pole = _require_bool(
            touches_pole, "CertifiedPCurveRecovery.touches_pole"
        )


@final
class UnhealedBRepMeshHandoff(StrictModule, NonTrainableState):
    """Triangle soup and repair recommendation extracted from an unhealed B-Rep."""

    vertices: np.ndarray
    triangles: np.ndarray
    tolerance: float = eqx.field(static=True)
    source_face_labels: tuple[str, ...] = eqx.field(static=True)
    triangle_face_indices: np.ndarray
    recommended_repair_policy: SurfaceRepairPolicy = eqx.field(static=True)
    fallback_guidance: str = eqx.field(static=True)
    handoff_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tolerance: float,
        source_face_labels: Sequence[str],
        triangle_face_indices: np.ndarray,
        recommended_repair_policy: SurfaceRepairPolicy,
        fallback_guidance: str = _MESH_FALLBACK_GUIDANCE,
    ) -> None:
        pts = np.ascontiguousarray(vertices, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        face_ids = np.ascontiguousarray(triangle_face_indices, dtype=np.int32)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
            raise ValueError("UnhealedBRepMeshHandoff.vertices must be finite (V, 3).")
        if tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError("UnhealedBRepMeshHandoff.triangles must have shape (T, 3).")
        if face_ids.ndim != 1 or face_ids.shape[0] != tris.shape[0]:
            raise ValueError(
                "UnhealedBRepMeshHandoff.triangle_face_indices must align with triangles."
            )
        tol = _require_nonnegative_finite(tolerance, "UnhealedBRepMeshHandoff.tolerance")
        if not isinstance(recommended_repair_policy, SurfaceRepairPolicy):
            raise TypeError(
                "UnhealedBRepMeshHandoff.recommended_repair_policy must be SurfaceRepairPolicy."
            )
        labels = tuple(str(label) for label in source_face_labels)
        pts.setflags(write=False)
        tris.setflags(write=False)
        face_ids.setflags(write=False)
        self.vertices = pts
        self.triangles = tris
        self.tolerance = tol
        self.source_face_labels = labels
        self.triangle_face_indices = face_ids
        self.recommended_repair_policy = recommended_repair_policy
        self.fallback_guidance = fallback_guidance
        self.handoff_id = canonical_fingerprint(
            {
                "kind": "unhealed-brep-mesh-handoff",
                "vertex_count": pts.shape[0],
                "triangle_count": tris.shape[0],
                "tolerance": float(tol).hex(),
                "policy": recommended_repair_policy.policy_id,
                "faces": list(labels),
            }
        )


# ------------------------------------ Kernel 1: Certified P-Curve Recovery


def _unwrap_surface_base(patch: AbstractSurfacePatch, /) -> AbstractSurfacePatch:
    current = patch
    while isinstance(current, (OffsetSurface, PlacedSurface)):
        current = (
            current.base if isinstance(current, OffsetSurface) else current.definition
        )
    return current


def _curve_sample_bbox(curve: AbstractCurve, t0: float, t1: float, /) -> np.ndarray:
    ts = np.linspace(t0, t1, 17, dtype=np.float64)
    pts = np.asarray(curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64)
    return np.stack((np.min(pts, axis=0), np.max(pts, axis=0)), axis=0)


def _surface_uv_bounds_for_curve(
    surface: AbstractSurfacePatch,
    curve: AbstractCurve,
    t0: float,
    t1: float,
    uv_bounds: tuple[tuple[float, float], tuple[float, float]] | np.ndarray | None,
    /,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    periods = tuple(0.0 if p is None else float(p) for p in surface.periods)
    periods_pair = (periods[0], periods[1])
    if uv_bounds is not None:
        arr = np.asarray(uv_bounds, dtype=np.float64)
        if arr.shape != (2, 2) or not np.all(np.isfinite(arr)):
            raise ValueError("uv_bounds must have finite shape (2, 2).")
        return (
            (float(arr[0, 0]), float(arr[0, 1])),
            (
                float(arr[1, 0]),
                float(arr[1, 1]),
            ),
            periods_pair,
        )

    nat = natural_box(surface)
    bbox = _curve_sample_bbox(curve, t0, t1)
    corners = np.asarray(
        [
            (bbox[ix, 0], bbox[iy, 1], bbox[iz, 2])
            for ix in (0, 1)
            for iy in (0, 1)
            for iz in (0, 1)
        ],
        dtype=np.float64,
    )
    extent = max(1.0, float(np.linalg.norm(bbox[1] - bbox[0])))
    base = _unwrap_surface_base(surface)
    lo = [float(nat[0, 0]), float(nat[0, 1])]
    hi = [float(nat[1, 0]), float(nat[1, 1])]

    if isinstance(base, PlanePatch):
        origin = np.asarray(base.origin, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        basis = np.stack((e1, e2), axis=1)
        gram = basis.T @ basis
        rel = corners - origin[None, :]
        uv_corners = np.linalg.solve(gram, (rel @ basis).T).T
        margin = 0.25 * extent + 1.0
        lo = [
            float(np.min(uv_corners[:, 0])) - margin,
            float(np.min(uv_corners[:, 1])) - margin,
        ]
        hi = [
            float(np.max(uv_corners[:, 0])) + margin,
            float(np.max(uv_corners[:, 1])) + margin,
        ]
    elif isinstance(base, (CylinderPatch, ConePatch)):
        origin = np.asarray(base.origin, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        proj = (corners - origin[None, :]) @ axis / float(axis @ axis)
        margin = 0.5 * extent + 1.0
        lo = [0.0, float(np.min(proj)) - margin]
        hi = [_TWO_PI, float(np.max(proj)) + margin]
    elif isinstance(base, SpherePatch):
        lo = [0.0, -0.5 * pi]
        hi = [_TWO_PI, 0.5 * pi]
    elif isinstance(base, TorusPatch):
        lo = [0.0, 0.0]
        hi = [_TWO_PI, _TWO_PI]
    else:
        for axis in (0, 1):
            if not isfinite(lo[axis]) or not isfinite(hi[axis]):
                if periods_pair[axis] > 0.0:
                    lo[axis] = 0.0
                    hi[axis] = periods_pair[axis]
                else:
                    span = max(10.0, 4.0 * extent + 2.0 * float(np.linalg.norm(bbox[0])))
                    lo[axis] = -span
                    hi[axis] = span

    return (lo[0], lo[1]), (hi[0], hi[1]), periods_pair


def _effective_healing_tol(stage: CadStage, policy: StepHealingPolicy, /) -> float:
    """Authoritative absolute healing tolerance (never inflated by large part scale)."""
    if policy.max_healing_tolerance > 0.0:
        return float(policy.max_healing_tolerance)
    return float(stage.tolerance)


def _entity_model_with_coefficient_bounds(
    surfaces: tuple[AbstractSurfacePatch, ...],
    curves: tuple[AbstractCurve, ...],
    /,
) -> tuple[CadModel, np.ndarray, np.ndarray]:
    """Build a native ``CadModel`` together with exact outward-rounded coefficient bounds."""
    from ..discretization._exact_algebraic_geometry import coefficient_endpoint
    from ..meshing.providers._native_cad_bundle import (
        _coefficient_sources,
        _computed_coefficient_intervals,
        _issues,
        _NodeBank,
        _ragged,
        _Tables,
        CadBundleSupportError,
    )

    bank = _NodeBank()
    tables = _Tables(np.zeros((1, 3), dtype=np.float64))
    for surface in surfaces:
        tables.surfaces.append(surface)
        tables.surface_nodes.append(bank.node(surface))
        tables.surface_orientations.append(1)
    for curve in curves:
        tables.curve_nodes.append(bank.node(curve))
        tables.curve_corners.append((0, 0))
        tables.curve_ranges.append((0.0, 1.0))
    found = _issues(bank, [*tables.surface_nodes, *tables.curve_nodes], [])
    if found:
        raise CadBundleSupportError("; ".join(found))
    cad_model = tables.model(bank)
    real_offsets, reals = _ragged(bank.reals, np.float64)
    lower = np.full(reals.shape, -np.inf, dtype=np.float64)
    upper = np.full(reals.shape, np.inf, dtype=np.float64)
    for entity in bank._entities:
        index = bank._memo[id(entity)]
        first, last = int(real_offsets[index]), int(real_offsets[index + 1])
        computed = _computed_coefficient_intervals(bank, entity, index)
        if computed is not None:
            for node, intervals in computed.items():
                node_first = int(real_offsets[node])
                if len(intervals) != int(real_offsets[node + 1]) - node_first:
                    raise ValueError(
                        "CAD exact coefficient count does not match its native node."
                    )
                for offset, (lo, hi) in enumerate(intervals):
                    lower[node_first + offset] = coefficient_endpoint(
                        lo, upper=False, saturate=True
                    )
                    upper[node_first + offset] = coefficient_endpoint(
                        hi, upper=True, saturate=True
                    )
            continue
        exact = _coefficient_sources(entity, reals[first:last])
        if exact is None:
            continue
        if len(exact) != last - first:
            raise ValueError(
                "CAD exact coefficient count does not match its native node."
            )
        for offset, value in enumerate(exact):
            lower[first + offset] = coefficient_endpoint(
                value, upper=False, saturate=True
            )
            upper[first + offset] = coefficient_endpoint(value, upper=True, saturate=True)
    return cad_model, lower, upper


def recover_certified_pcurve_native(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    surface: AbstractSurfacePatch,
    uv_bounds: tuple[tuple[float, float], tuple[float, float]] | np.ndarray | None = None,
    *,
    max_healing_tolerance: float,
    min_samples: int = 17,
    max_samples: int = 257,
    degree: int = 3,
    cert_max_depth: int = 10,
    source_entity: str = "pcurve",
) -> CertifiedPCurveRecovery:
    """Recover an interval-certified 2D B-spline p-curve lifting ``curve`` onto ``surface``."""
    from .._meshcore import cad_recover_pcurve

    tol = _require_nonnegative_finite(
        max_healing_tolerance, "recover_certified_pcurve_native.max_healing_tolerance"
    )
    if tol <= 0.0:
        raise ValueError(
            "recover_certified_pcurve_native.max_healing_tolerance must be positive."
        )
    first, last = float(t0), float(t1)
    if not (isfinite(first) and isfinite(last) and first < last):
        raise ValueError(
            f"recover_certified_pcurve_native requires finite t0 < t1; got ({t0!r}, {t1!r})."
        )
    uv_lo, uv_hi, periods = _surface_uv_bounds_for_curve(
        surface, curve, first, last, uv_bounds
    )
    cad_model, coeff_lo, coeff_hi = _entity_model_with_coefficient_bounds(
        (surface,), (curve,)
    )
    surface_node = int(cad_model.surface_nodes[0])
    curve_node = int(cad_model.curve_nodes[0])
    result = cad_recover_pcurve(
        cad_model,
        curve_node,
        first,
        last,
        surface_node,
        uv_lo,
        uv_hi,
        periods,
        max_healing_tolerance=tol,
        min_samples=min_samples,
        max_samples=max_samples,
        degree=degree,
        cert_max_depth=cert_max_depth,
        coeff_lo=coeff_lo,
        coeff_hi=coeff_hi,
    )
    if (
        result.status != 0
        or not isfinite(result.certified_max_gap)
        or result.certified_max_gap > tol
        or result.ctrl_uv.shape[0] < 2
    ):
        defect_kind: BRepHealingDefectKind = (
            "tolerance-exceeded" if result.status == 1 else "pcurve-recovery-failed"
        )
        defect = BRepHealingDefect(
            source_entity,
            defect_kind,
            result.certified_max_gap
            if isfinite(result.certified_max_gap)
            else float("inf"),
            tol,
            f"Certified p-curve recovery failed on {type(surface).__name__} for "
            f"{type(curve).__name__} (status={result.status}, "
            f"certified_max_gap={result.certified_max_gap:.3e} > tol={tol:.3e}).",
        )
        raise BRepHealingFailure(
            defect.message,
            defects=(defect,),
            entity=source_entity,
        )
    ctrl_uv = np.asarray(result.ctrl_uv, dtype=np.float64)
    knots = np.asarray(result.knots, dtype=np.float64)
    weights = np.ones((ctrl_uv.shape[0],), dtype=np.float64)
    pcurve = BSplineCurve(ctrl_uv, weights, knots, int(result.degree))
    return CertifiedPCurveRecovery(
        pcurve,
        float(result.certified_max_gap),
        crosses_seam=bool(result.crosses_seam),
        touches_pole=bool(result.touches_pole),
    )


# ----------------------------------------- Geometry & Projection Utilities


def _plane_frame_uv(
    patch: PlanePatch, points: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points orthogonally onto ``PlanePatch``; return (uv, normal_offsets)."""
    origin = np.asarray(patch.origin, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    basis = np.stack((e1, e2), axis=1)
    gram = basis.T @ basis
    rel = points - origin[None, :]
    uv = np.linalg.solve(gram, (rel @ basis).T).T
    lifted = origin[None, :] + uv @ basis.T
    offsets = np.linalg.norm(points - lifted, axis=1)
    return uv, offsets


def _project_curve_to_plane(
    patch: PlanePatch,
    curve: AbstractCurve,
    t0: float,
    t1: float,
    *,
    max_tolerance: float,
    source_entity: str,
) -> tuple[AbstractCurve, float]:
    """Project a 3D curve onto a ``PlanePatch`` and certify continuous normal offset."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        pts = np.asarray(
            curve.evaluate(jnp.asarray((t0, t1), dtype=np.float64)), dtype=np.float64
        )
        uv, offsets = _plane_frame_uv(patch, pts)
        gap = max(
            float(np.max(offsets)),
            certify_curve_plane_gap_interval(
                curve, patch, t0, t1, target_tolerance=max_tolerance
            ),
        )
        if gap > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                gap,
                max_tolerance,
                f"Linear edge deviates from PlanePatch by {gap:.3e} > {max_tolerance:.3e}.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        span = t1 - t0
        if abs(span) <= 1.0e-15:
            return LineCurve(uv[0], np.asarray((1.0, 0.0), dtype=np.float64)), gap
        direction = (uv[1] - uv[0]) / span
        origin_uv = uv[0] - t0 * direction
        return LineCurve(origin_uv, direction), gap
    if isinstance(curve, BSplineCurve):
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        weights = np.asarray(curve.weights, dtype=np.float64)
        uv_ctrl, offsets = _plane_frame_uv(patch, ctrl)
        pcurve = BSplineCurve(
            uv_ctrl,
            weights,
            np.asarray(curve.knots, dtype=np.float64),
            curve.degree,
        )
        hull_gap = float(np.max(offsets))
        if np.all(weights > 0.0) and hull_gap == 0.0:
            gap = 0.0
        else:
            gap = certify_curve_surface_gap_interval(
                curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
            )
        if gap > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                gap,
                max_tolerance,
                f"B-spline edge deviates from PlanePatch by {gap:.3e} > {max_tolerance:.3e}.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        return pcurve, gap
    try:
        exact = recover_pcurve(patch, curve, None)
        gap = certify_curve_surface_gap_interval(
            curve, exact, patch, t0, t1, target_tolerance=max_tolerance
        )
        if gap <= max_tolerance:
            return exact, gap
    except ValueError:
        pass
    recovered = recover_certified_pcurve_native(
        curve,
        t0,
        t1,
        patch,
        max_healing_tolerance=max_tolerance,
        source_entity=source_entity,
    )
    return recovered.pcurve, recovered.certified_max_gap


def _refit_edge_curve_to_vertices(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    max_tolerance: float,
    source_entity: str = "edge",
) -> tuple[AbstractCurve, float, float, float]:
    """Refit or realign an edge's 3D carrier to healed endpoint coordinates.

    Returns ``(new_curve, new_t0, new_t1, certified_max_curve_displacement)``.
    """
    ends = np.asarray(
        curve.evaluate(jnp.asarray((t0, t1), dtype=np.float64)), dtype=np.float64
    )
    d0 = float(np.linalg.norm(ends[0] - p0))
    d1 = float(np.linalg.norm(ends[1] - p1))
    if max(d0, d1) == 0.0:
        return curve, t0, t1, 0.0

    if isinstance(curve, (LineCurve, ExactLineCurve)):
        chord = p1 - p0
        length = float(np.linalg.norm(chord))
        if length > 0.0:
            return LineCurve(p0.copy(), chord / length), 0.0, length, max(d0, d1)
        # Collapsed to a single vertex: verify original line segment length <= max_tolerance.
        orig_len = float(np.linalg.norm(ends[1] - ends[0]))
        disp = max(d0, d1, orig_len)
        if disp > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                disp,
                max_tolerance,
                f"Degenerate zero-length line refit exceeds tolerance ({disp:.3e} > {max_tolerance:.3e}).",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        return curve, t0, t0, disp

    if isinstance(curve, BSplineCurve):
        ctrl = np.array(curve.control_points, dtype=np.float64, copy=True)
        knots = np.asarray(curve.knots, dtype=np.float64)
        degree = curve.degree
        clamped = bool(
            np.all(knots[: degree + 1] == t0) and np.all(knots[-degree - 1 :] == t1)
        )
        if clamped and ctrl.shape[0] >= 2:
            delta0 = p0 - ctrl[0]
            delta1 = p1 - ctrl[-1]
            s = np.linspace(0.0, 1.0, ctrl.shape[0], dtype=np.float64)[:, None]
            ctrl = ctrl + (1.0 - s) * delta0[None, :] + s * delta1[None, :]
            new_curve = BSplineCurve(
                ctrl, np.asarray(curve.weights, dtype=np.float64), knots, degree
            )
            disp = max(
                float(np.linalg.norm(delta0)),
                float(np.linalg.norm(delta1)),
                certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, new_curve, t0, t1, target_tolerance=max_tolerance
                ),
            )
            if disp > max_tolerance:
                defect = BRepHealingDefect(
                    source_entity,
                    "tolerance-exceeded",
                    disp,
                    max_tolerance,
                    f"B-spline refit interior displacement {disp:.3e} exceeds tolerance {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=source_entity
                )
            return new_curve, t0, t1, disp

    if isinstance(curve, (CircleCurve, EllipseCurve)):
        orig_span = t1 - t0
        if (
            float(np.linalg.norm(p1 - p0)) <= 1.0e-15
            and abs(orig_span - _TWO_PI) <= 1.0e-9
        ):
            return curve, t0, t0 + _TWO_PI, max(d0, d1)
        new_t0, g0 = curve_parameter(curve, p0)
        new_t1, g1 = curve_parameter(curve, p1)
        if max(g0, g1) <= max_tolerance:
            k0 = round((t0 - new_t0) / _TWO_PI)
            new_t0 += k0 * _TWO_PI
            k1 = round((t1 - new_t1) / _TWO_PI)
            new_t1 += k1 * _TWO_PI
            if new_t1 <= new_t0:
                # Only wrap by +2*pi when the original span was a major arc closer to
                # (new_t1 + 2*pi - new_t0) than to 0; never flip a minor arc into its
                # complementary arc across the circle.
                wrapped_span = (new_t1 + _TWO_PI) - new_t0
                if (
                    orig_span > pi
                    and wrapped_span <= _TWO_PI + 1.0e-9
                    and abs(wrapped_span - orig_span) < abs(orig_span)
                ):
                    new_t1 += _TWO_PI
                elif float(np.linalg.norm(p1 - p0)) <= 1.0e-15 and orig_span <= pi:
                    const_pt = LineCurve(p0.copy(), np.zeros(3, dtype=np.float64))
                    collapse_disp = certify_curve_pair_hausdorff_interval(
                        curve, t0, t1, const_pt, 0.0, 1.0, target_tolerance=max_tolerance
                    )
                    if collapse_disp <= max_tolerance:
                        return curve, new_t0, new_t0, max(g0, g1, d0, d1, collapse_disp)
                    defect = BRepHealingDefect(
                        source_entity,
                        "tolerance-exceeded",
                        collapse_disp,
                        max_tolerance,
                        f"Collapsed conic arc interior deviates by {collapse_disp:.3e} > {max_tolerance:.3e}.",
                    )
                    raise BRepHealingFailure(
                        defect.message, defects=(defect,), entity=source_entity
                    )
                else:
                    defect = BRepHealingDefect(
                        source_entity,
                        "tolerance-exceeded",
                        float("inf"),
                        max_tolerance,
                        "Conic endpoint snapping inverted arc parameter order; refusing complementary +2pi arc flip.",
                    )
                    raise BRepHealingFailure(
                        defect.message, defects=(defect,), entity=source_entity
                    )
            if new_t1 - new_t0 <= _TWO_PI + 1.0e-9:
                arc_disp = certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, curve, new_t0, new_t1, target_tolerance=max_tolerance
                )
                total_disp = max(g0, g1, d0, d1, arc_disp)
                if total_disp <= max_tolerance:
                    return curve, new_t0, new_t1, total_disp
                defect = BRepHealingDefect(
                    source_entity,
                    "tolerance-exceeded",
                    total_disp,
                    max_tolerance,
                    f"Conic arc refit displacement {total_disp:.3e} exceeds tolerance {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=source_entity
                )

    if max(d0, d1) > max_tolerance:
        defect = BRepHealingDefect(
            source_entity,
            "tolerance-exceeded",
            max(d0, d1),
            max_tolerance,
            f"Edge carrier {type(curve).__name__} cannot be refitted within tolerance "
            f"({max(d0, d1):.3e} > {max_tolerance:.3e}).",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity=source_entity)
    return curve, t0, t1, max(d0, d1)


def _eval_curve_np(curve: AbstractCurve, ts: np.ndarray, /) -> np.ndarray:
    """Evaluate a 2D/3D curve at 1D float64 ``ts`` without unnecessary JAX dispatch for lines."""
    if isinstance(curve, LineCurve):
        origin = np.asarray(curve.origin, dtype=np.float64)
        direction = np.asarray(curve.direction, dtype=np.float64)
        return origin[None, :] + ts[:, None] * direction[None, :]
    return np.asarray(curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64)


def _signed_uv_area(stage: CadStage, loop: Sequence[StagedCoedge], /) -> float:
    pts: list[np.ndarray] = []
    for coedge in loop:
        if coedge.pcurve is None:
            return 0.0
        first, last = stage.edge_ranges[coedge.edge]
        if isinstance(coedge.pcurve, (LineCurve, ExactLineCurve)):
            t_start = first if coedge.sense > 0 else last
            uv = _eval_curve_np(coedge.pcurve, np.asarray((t_start,), dtype=np.float64))
        else:
            ts = np.linspace(first, last, 17, dtype=np.float64)
            if coedge.sense < 0:
                ts = ts[::-1]
            uv = _eval_curve_np(coedge.pcurve, ts[:-1])
        pts.append(uv.reshape((-1, 2)))
    if not pts:
        return 0.0
    poly = np.concatenate(pts, axis=0)
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _reverse_staged_loop(loop: Sequence[StagedCoedge], /) -> list[StagedCoedge]:
    return [replace(c, sense=-c.sense) for c in reversed(loop)]


def _provenance_maps(
    stage: CadStage, /
) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    v_labels: dict[int, str] = {}
    e_labels: dict[int, str] = {}
    f_labels: dict[int, str] = {}
    for key, value in stage.provenance:
        kind, _, idx_str = key.partition(":")
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        if kind == "vertex":
            v_labels[idx] = value
        elif kind == "edge":
            e_labels[idx] = value
        elif kind == "face":
            f_labels[idx] = value
    return v_labels, e_labels, f_labels


def _stage_revision_fingerprint(stage: CadStage, source_digest: str, /) -> str:
    return canonical_fingerprint(
        {
            "kind": "cad-stage-source",
            "source_digest": source_digest,
            "vertices": len(stage.vertices),
            "edges": len(stage.edge_curves),
            "faces": len(stage.faces),
            "shells": len(stage.shells),
            "solids": len(stage.solids),
        }
    )


# ----------------------------- Kernel 2a: Pre-Healing Seam & T-Junction Passes


def _surface_point_to_uv(
    patch: AbstractSurfacePatch,
    point: np.ndarray,
    /,
) -> tuple[float, float] | None:
    base = _unwrap_surface_base(patch)
    if isinstance(base, CylinderPatch):
        rel = point - np.asarray(base.origin, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        u = float(np.arctan2(float(rel @ e2), float(rel @ e1))) % _TWO_PI
        v = float(rel @ axis) / float(axis @ axis)
        return u, v
    if isinstance(base, ConePatch):
        rel = point - np.asarray(base.origin, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        u = float(np.arctan2(float(rel @ e2), float(rel @ e1))) % _TWO_PI
        v = float(rel @ axis) / float(axis @ axis)
        return u, v
    if isinstance(base, TorusPatch):
        rel = point - np.asarray(base.center, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        x = float(rel @ e1)
        y = float(rel @ e2)
        z = float(rel @ axis)
        u = float(np.arctan2(y, x)) % _TWO_PI
        rho = float(np.hypot(x, y)) - float(base.major_radius)
        v = float(np.arctan2(z, rho)) % _TWO_PI
        return u, v
    return None


def _split_stage_edge_at_parameters(
    stage: CadStage,
    edge_idx: int,
    split_items: Sequence[tuple[float, int]],
    e_labels: dict[int, str],
    /,
) -> list[int]:
    """Split ``edge_idx`` at ordered interior ``(param, vertex_idx)`` points."""
    curve_idx = stage.edge_curves[edge_idx]
    t0, t1 = stage.edge_ranges[edge_idx]
    v_start, v_end = stage.edge_vertices[edge_idx]
    ordered = sorted(split_items, key=lambda item: item[0])
    chain_params = [t0, *(item[0] for item in ordered), t1]
    chain_verts = [v_start, *(item[1] for item in ordered), v_end]
    label = e_labels.get(edge_idx, f"edge:{edge_idx}")

    stage.native_phases.pop(edge_idx, None)
    new_edges: list[int] = []
    for seg_i in range(len(chain_params) - 1):
        a, b = chain_params[seg_i], chain_params[seg_i + 1]
        va, vb = chain_verts[seg_i], chain_verts[seg_i + 1]
        if seg_i == 0:
            child = edge_idx
            stage.edge_ranges[child] = (a, b)
            stage.edge_vertices[child] = (va, vb)
        else:
            child = len(stage.edge_curves)
            stage.edge_curves.append(curve_idx)
            stage.edge_ranges.append((a, b))
            stage.edge_vertices.append((va, vb))
            sub_label = f"{label}:split:{seg_i}"
            stage.provenance.append((f"edge:{child}", sub_label))
            e_labels[child] = sub_label
        new_edges.append(child)

    for face in stage.faces:
        updated_loops: list[list[StagedCoedge]] = []
        for loop in face.loops:
            new_loop: list[StagedCoedge] = []
            for coedge in loop:
                if coedge.edge != edge_idx:
                    new_loop.append(coedge)
                    continue
                seq = new_edges if coedge.sense > 0 else list(reversed(new_edges))
                for child in seq:
                    new_loop.append(replace(coedge, edge=child))
            updated_loops.append(new_loop)
        face.loops = updated_loops
    return new_edges


def _insert_periodic_band_seams(
    stage: CadStage,
    policy: StepHealingPolicy,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> int:
    """Insert missing seams on shifted-phase or split periodic band faces."""
    if not (policy.add_missing_seams or policy.normalize_periodic_seams):
        return 0
    seams_added = 0
    tol = max(stage.tolerance, policy.max_healing_tolerance)

    for face_idx, face in enumerate(stage.faces):
        patch = face.patch
        if patch.periods[0] is None:
            continue
        if len(face.loops) == 0:
            if isinstance(_unwrap_surface_base(patch), (SpherePatch, TorusPatch)):
                face.loops = [stage.natural_loop(patch, face.label)]
                face.outer_known = True
                seams_added += 1
                records.append(
                    BRepHealingEntityRecord(
                        face.label,
                        f"face:{face_idx}",
                        "face",
                        "seam-normalized",
                        0.0,
                        "Added missing natural periodic seam.",
                    )
                )
            continue
        if len(face.loops) != 2:
            continue
        if not isinstance(
            _unwrap_surface_base(patch), (CylinderPatch, ConePatch, TorusPatch)
        ):
            continue
        # Preserve bands that CadStage._periodic_band or _split_periodic_bands
        # already resolves cleanly with zero displacement and exact source roots.
        try:
            if stage._periodic_band(face) is not None:
                continue
        except (CadInterchangeError, ValueError):
            pass
        if all(len(loop) == 1 for loop in face.loops):
            rings = [loop[0] for loop in face.loops]
            if all(
                stage.edge_curves[r.edge] >= 0
                and stage.edge_vertices[r.edge][0] == stage.edge_vertices[r.edge][1]
                and stage.edge_ranges[r.edge][1] == stage.edge_ranges[r.edge][0] + _TWO_PI
                and stage._ring_frame_phase(
                    patch, stage.curves[stage.edge_curves[r.edge]]
                )
                is not None
                for r in rings
            ):
                continue
        # Check if exact cylinder seam already succeeds first.
        if isinstance(patch, CylinderPatch) and all(
            len(loop) == 1 for loop in face.loops
        ):
            try:
                face.loops = [add_cylinder_seam(stage, patch, face.loops, face.label)]
                face.outer_known = True
                seams_added += 1
                records.append(
                    BRepHealingEntityRecord(
                        face.label,
                        f"face:{face_idx}",
                        "face",
                        "seam-normalized",
                        0.0,
                        "Added exact coaxial cylinder seam.",
                    )
                )
                continue
            except CadInterchangeError:
                pass

        # General shifted-phase periodic band on Cylinder / Cone / Torus:
        # Locate seam vertex on loop 0 and find or split matching u-angle vertex on loop 1.
        loop0, loop1 = face.loops[0], face.loops[1]
        if not loop0 or not loop1:
            continue
        c0 = loop0[0]
        v0 = stage.edge_vertices[c0.edge][0 if c0.sense > 0 else 1]
        uv0 = _surface_point_to_uv(patch, stage.vertices[v0])
        if uv0 is None:
            continue
        u_seam, v_coord0 = uv0

        # Find or split matching vertex at u_seam on loop 1.
        v1_match: int | None = None
        v_coord1: float | None = None
        split_target: tuple[int, float, np.ndarray] | None = None
        for c1 in loop1:
            va = stage.edge_vertices[c1.edge][0 if c1.sense > 0 else 1]
            uv_a = _surface_point_to_uv(patch, stage.vertices[va])
            if uv_a is not None:
                du = abs(((uv_a[0] - u_seam + pi) % _TWO_PI) - pi)
                if du <= 1.0e-7:
                    v1_match = va
                    v_coord1 = uv_a[1]
                    break
        if v1_match is None:
            # Find which edge of loop 1 passes through u_seam and split it.
            for c1 in loop1:
                ei = c1.edge
                ci = stage.edge_curves[ei]
                if ci < 0:
                    continue
                curve = stage.curves[ci]
                t0_e, t1_e = stage.edge_ranges[ei]
                mid_pt = np.asarray(
                    curve.evaluate(jnp.asarray(0.5 * (t0_e + t1_e), dtype=np.float64)),
                    dtype=np.float64,
                )
                uv_mid = _surface_point_to_uv(patch, mid_pt)
                if uv_mid is None:
                    continue
                v_cand = uv_mid[1]
                target_pt = np.asarray(
                    patch.evaluate(jnp.asarray((u_seam, v_cand), dtype=np.float64)),
                    dtype=np.float64,
                )
                t_hit, gap = curve_parameter(curve, target_pt)
                if gap <= max(tol, 1.0e-6):
                    period = curve.period
                    if period is not None:
                        t_hit = t0_e + ((t_hit - t0_e) % period)
                    if t0_e + 1.0e-9 < t_hit < t1_e - 1.0e-9:
                        split_target = (ei, t_hit, target_pt)
                        v_coord1 = v_cand
                        break
            if split_target is not None:
                split_ei, t_hit, target_pt = split_target
                v1_match = stage.vertex(target_pt, f"{face.label}:seam-split")
                _split_stage_edge_at_parameters(
                    stage, split_ei, [(t_hit, v1_match)], e_labels
                )
                loop0, loop1 = face.loops[0], face.loops[1]

        if v1_match is None or v_coord1 is None or abs(v_coord1 - v_coord0) <= 1.0e-12:
            continue

        # Rotate loop0 to start at v0, loop1 to start at v1_match.
        pos0 = next(
            (
                i
                for i, c in enumerate(loop0)
                if stage.edge_vertices[c.edge][0 if c.sense > 0 else 1] == v0
            ),
            None,
        )
        pos1 = next(
            (
                i
                for i, c in enumerate(loop1)
                if stage.edge_vertices[c.edge][0 if c.sense > 0 else 1] == v1_match
            ),
            None,
        )
        if pos0 is None or pos1 is None:
            continue
        ring0 = loop0[pos0:] + loop0[:pos0]
        ring1 = loop1[pos1:] + loop1[:pos1]

        # Build seam isoline between v_coord0 and v_coord1 at u = u_seam.
        lower_v, upper_v = sorted((v_coord0, v_coord1))
        increasing = v_coord0 < v_coord1
        seam_curve = SurfaceIsoparametricCurve(
            patch, 0, u_seam, parameter_range=(lower_v, upper_v)
        )
        seam_start = v0 if increasing else v1_match
        seam_end = v1_match if increasing else v0
        seam_label = f"{face.label}:healed-seam"
        seam_edge = stage.edge(
            seam_curve,
            seam_start,
            seam_end,
            seam_label,
            parameter_range=(lower_v, upper_v),
        )
        e_labels[seam_edge] = seam_label
        seam_source = LineCurve((u_seam, 0.0), (0.0, 1.0))

        # Recover p-curves on ring0 / ring1 to determine which side of seam goes up.
        ring0_u_inc = True
        first_c0 = ring0[0]
        if stage.edge_curves[first_c0.edge] >= 0:
            t_a, t_b = stage.edge_ranges[first_c0.edge]
            t_probe = (
                t_a + 0.1 * (t_b - t_a) if first_c0.sense > 0 else t_b - 0.1 * (t_b - t_a)
            )
            pt_probe = np.asarray(
                stage.curves[stage.edge_curves[first_c0.edge]].evaluate(
                    jnp.asarray(t_probe, dtype=np.float64)
                ),
                dtype=np.float64,
            )
            uv_probe = _surface_point_to_uv(patch, pt_probe)
            if uv_probe is not None:
                du = (uv_probe[0] - u_seam) % _TWO_PI
                ring0_u_inc = du < pi

        seam_sense = 1 if increasing else -1
        sheet_after_r0 = PeriodicPCurve(seam_source, patch, (1 if ring0_u_inc else 0, 0))
        sheet_after_r1 = PeriodicPCurve(seam_source, patch, (0 if ring0_u_inc else 1, 0))
        # Clear stale p-curves on split rings so recovery computes shifted-sheet p-curves cleanly.
        for ring in (ring0, ring1):
            for co in ring:
                e_idx = co.edge
                c_idx = stage.edge_curves[e_idx]
                if (
                    c_idx >= 0
                    and stage.edge_vertices[e_idx][0] == stage.edge_vertices[e_idx][1]
                    and isinstance(stage.curves[c_idx], (CircleCurve, EllipseCurve))
                ):
                    r0, r1 = stage.edge_ranges[e_idx]
                    if abs((r1 - r0) - _TWO_PI) <= 1.0e-9:
                        if abs(r0) <= 1.0e-12 or abs(r0 - _TWO_PI) <= 1.0e-12:
                            r0 = 0.0
                        elif r0 < 0.0 or r0 >= _TWO_PI:
                            r0 = r0 % _TWO_PI
                        stage.edge_ranges[e_idx] = (r0, r0 + _TWO_PI)
                        stage.native_phase(
                            e_idx, None, None, rational=Fraction.from_float(r0)
                        )
        clean_r0 = [replace(c, pcurve=None) for c in ring0]
        clean_r1 = [replace(c, pcurve=None) for c in ring1]
        face.loops = [
            [
                *clean_r0,
                StagedCoedge(
                    seam_edge, seam_sense, sheet_after_r0, seam_label, origin="absent"
                ),
                *clean_r1,
                StagedCoedge(
                    seam_edge, -seam_sense, sheet_after_r1, seam_label, origin="absent"
                ),
            ]
        ]
        face.outer_known = True
        seams_added += 1
        records.append(
            BRepHealingEntityRecord(
                face.label,
                f"face:{face_idx}",
                "face",
                "seam-normalized",
                0.0,
                f"Inserted shifted-phase periodic seam at u={u_seam:.6g}.",
            )
        )
    return seams_added


def _split_t_junction_open_edges(
    stage: CadStage,
    max_tolerance: float,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[float, dict[int, float]]:
    """Split open edges where another boundary vertex lands strictly inside the edge."""
    if max_tolerance <= 0.0:
        return 0.0, {}
    edge_uses: dict[int, int] = defaultdict(int)
    for face in stage.faces:
        for loop in face.loops:
            for coedge in loop:
                edge_uses[coedge.edge] += 1
    open_edges = [
        e
        for e, count in sorted(edge_uses.items())
        if count == 1
        and stage.edge_curves[e] >= 0
        and stage.edge_vertices[e][0] != stage.edge_vertices[e][1]
    ]
    if len(open_edges) < 2:
        return 0.0, {}
    bverts = sorted({v for e in open_edges for v in stage.edge_vertices[e]})
    max_disp = 0.0
    split_vertex_disp: dict[int, float] = {}
    splits_by_edge: dict[int, list[tuple[float, int]]] = {}
    for e in open_edges:
        va, vb = stage.edge_vertices[e]
        pa, pb = stage.vertices[va], stage.vertices[vb]
        curve = stage.curves[stage.edge_curves[e]]
        t0, t1 = stage.edge_ranges[e]
        span = t1 - t0
        if span <= 0.0:
            continue
        box = _curve_sample_bbox(curve, t0, t1)
        lo = box[0] - max_tolerance
        hi = box[1] + max_tolerance
        found: list[tuple[float, int]] = []
        for vc in bverts:
            if vc in (va, vb):
                continue
            pc = stage.vertices[vc]
            if np.any(pc < lo) or np.any(pc > hi):
                continue
            if (
                float(np.linalg.norm(pc - pa)) <= max_tolerance
                or float(np.linalg.norm(pc - pb)) <= max_tolerance
            ):
                continue
            try:
                t_hit, gap = curve_parameter(curve, pc)
            except (TypeError, ValueError):
                continue
            if gap > max_tolerance:
                continue
            if curve.period is not None:
                t_hit = t0 + ((t_hit - t0) % curve.period)
            if t0 + 1.0e-9 * span < t_hit < t1 - 1.0e-9 * span:
                found.append((t_hit, vc))
                max_disp = max(max_disp, gap)
                split_vertex_disp[vc] = max(split_vertex_disp.get(vc, 0.0), gap)
        if found:
            splits_by_edge[e] = found

    for e, split_items in sorted(splits_by_edge.items()):
        # Deduplicate split parameters within 1e-9.
        split_items.sort(key=lambda item: item[0])
        deduped: list[tuple[float, int]] = []
        for t_hit, vc in split_items:
            if not deduped or abs(t_hit - deduped[-1][0]) > 1.0e-9:
                deduped.append((t_hit, vc))
        if deduped:
            _split_stage_edge_at_parameters(stage, e, deduped, e_labels)
            edge_split_disp = max(
                (split_vertex_disp.get(vc, 0.0) for _, vc in deduped), default=0.0
            )
            records.append(
                BRepHealingEntityRecord(
                    e_labels.get(e, f"edge:{e}"),
                    f"edge:{e}",
                    "edge",
                    "edge-stitched",
                    edge_split_disp,
                    f"Split open T-junction edge at {len(deduped)} interior boundary vertices.",
                )
            )
    return max_disp, split_vertex_disp


# ------------------------------- Kernel 1b: Stage P-Curve Recovery Pass


def _recover_missing_stage_pcurves(
    stage: CadStage,
    policy: StepHealingPolicy,
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, float, bool]:
    """Recover missing p-curves across all staged faces, failing closed if uncertified."""
    recovered_count = 0
    max_gap = 0.0
    has_curved_native = False
    tol = _effective_healing_tol(stage, policy)

    for face_idx, face in enumerate(stage.faces):
        for loop_idx, loop in enumerate(face.loops):
            for co_idx, coedge in enumerate(loop):
                if coedge.pcurve is not None:
                    continue
                edge = coedge.edge
                curve_idx = stage.edge_curves[edge]
                if curve_idx < 0:
                    continue
                curve = stage.curves[curve_idx]
                t0, t1 = stage.edge_ranges[edge]
                # Try exact native algebraic p-curve first (zero gap).
                try:
                    exact_pc = recover_pcurve(face.patch, curve, None)
                    loop[co_idx] = replace(coedge, pcurve=exact_pc, origin="recovered")
                    continue
                except ValueError:
                    pass
                if not policy.recover_general_pcurves:
                    continue
                if isinstance(face.patch, PlanePatch):
                    pc, gap = _project_curve_to_plane(
                        face.patch,
                        curve,
                        t0,
                        t1,
                        max_tolerance=tol,
                        source_entity=coedge.label,
                    )
                    loop[co_idx] = replace(coedge, pcurve=pc, origin="recovered")
                    recovered_count += 1
                    max_gap = max(max_gap, gap)
                    records.append(
                        BRepHealingEntityRecord(
                            coedge.label,
                            f"coedge:{face_idx}:{loop_idx}:{co_idx}",
                            "coedge",
                            "pcurve-recovered",
                            gap,
                            "Projected missing planar p-curve within tolerance.",
                        )
                    )
                    continue
                rec = recover_certified_pcurve_native(
                    curve,
                    t0,
                    t1,
                    face.patch,
                    max_healing_tolerance=policy.max_healing_tolerance,
                    source_entity=coedge.label,
                )
                loop[co_idx] = replace(coedge, pcurve=rec.pcurve, origin="recovered")
                recovered_count += 1
                max_gap = max(max_gap, rec.certified_max_gap)
                has_curved_native = True
                records.append(
                    BRepHealingEntityRecord(
                        coedge.label,
                        f"coedge:{face_idx}:{loop_idx}:{co_idx}",
                        "coedge",
                        "pcurve-recovered",
                        rec.certified_max_gap,
                        f"Native certified p-curve recovery (crosses_seam={rec.crosses_seam}, "
                        f"touches_pole={rec.touches_pole}).",
                    )
                )
            if face.patch.periods[0] is not None or face.patch.periods[1] is not None:
                _align_loop_periodic_pcurves(stage, face, loop)
    return recovered_count, max_gap, has_curved_native


def _align_loop_periodic_pcurves(
    stage: CadStage,
    face: StagedFace,
    loop: list[StagedCoedge],
    /,
) -> None:
    """Shift consecutive periodic p-curves in ``loop`` onto one continuous sheet."""
    periods = face.patch.periods
    if periods[0] is None and periods[1] is None:
        return
    prev_end: np.ndarray | None = None
    for idx, coedge in enumerate(loop):
        if coedge.pcurve is None:
            continue
        t0, t1 = stage.edge_ranges[coedge.edge]
        ends = np.asarray(
            coedge.pcurve.evaluate(jnp.asarray((t0, t1), dtype=np.float64)),
            dtype=np.float64,
        )
        if coedge.sense < 0:
            ends = ends[::-1]
        if prev_end is not None:
            shift = np.zeros(2, dtype=np.float64)
            for axis, period in enumerate(periods):
                if period is not None:
                    k = round((prev_end[axis] - ends[0, axis]) / period)
                    if k != 0:
                        shift[axis] = k * period
            if np.any(shift != 0.0):
                shifted = stage._shift_pcurve(coedge.pcurve, face.patch, shift)
                loop[idx] = replace(coedge, pcurve=shifted)
                ends = ends + shift
        prev_end = ends[1]


# ---------------------- Kernel 2/3/4: Native C++20 Topology Healing Session


def _build_stage_cad_model_and_maps(
    stage: CadStage, /
) -> tuple[
    CadModel | None,
    list[int],
    list[int],
    dict[int, list[int]],
    dict[int, list[int]],
]:
    """Build native ``CadModel`` + node maps for all stage surfaces and 3D curves."""
    from ..meshing.providers._native_cad_bundle import (
        _issues,
        _NodeBank,
        _Tables,
        CadBundleSupportError,
    )

    ne = len(stage.edge_curves)
    nf = len(stage.faces)
    bank = _NodeBank()
    tables = _Tables(np.zeros((1, 3), dtype=np.float64))
    face_cad_nodes: list[int] = [-1] * nf
    edge_cad_nodes: list[int] = [-1] * ne
    face_node_to_orig: dict[int, list[int]] = defaultdict(list)
    edge_node_to_orig: dict[int, list[int]] = defaultdict(list)
    try:
        for fi, face in enumerate(stage.faces):
            snode = bank.node(face.patch)
            tables.surfaces.append(face.patch)
            tables.surface_nodes.append(snode)
            tables.surface_orientations.append(1)
            face_cad_nodes[fi] = snode
            face_node_to_orig[snode].append(fi)
        for ei, cidx in enumerate(stage.edge_curves):
            if cidx < 0:
                continue
            curve = stage.curves[cidx]
            cnode = bank.node(curve)
            tables.curve_nodes.append(cnode)
            tables.curve_corners.append((0, 0))
            tables.curve_ranges.append(stage.edge_ranges[ei])
            edge_cad_nodes[ei] = cnode
            edge_node_to_orig[cnode].append(ei)
        found = _issues(bank, [*tables.surface_nodes, *tables.curve_nodes], [])
        if found:
            return None, [], [], {}, {}
        return (
            tables.model(bank),
            edge_cad_nodes,
            face_cad_nodes,
            dict(edge_node_to_orig),
            dict(face_node_to_orig),
        )
    except (CadBundleSupportError, TypeError, ValueError):
        return None, [], [], {}, {}


def _marshal_stage_to_native_session(
    stage: CadStage,
    /,
) -> tuple[
    NativeBrepSession,
    list[int],
    dict[int, list[int]] | None,
    dict[int, list[int]] | None,
]:
    """Build a ``NativeBrepSession`` from ``CadStage`` with 3D-aligned loops."""
    from .._meshcore import NativeBrepSession

    nv = len(stage.vertices)
    ne = len(stage.edge_curves)
    nf = len(stage.faces)

    vp = np.asarray(stage.vertices, dtype=np.float64).reshape((nv, 3))
    ev = np.asarray(stage.edge_vertices, dtype=np.int32).reshape((ne, 2))
    er = np.asarray(stage.edge_ranges, dtype=np.float64).reshape((ne, 2))
    ed = np.asarray(
        [1 if stage.edge_curves[e] < 0 else 0 for e in range(ne)], dtype=np.uint8
    )

    supports_cad_model = (
        "cad_model" in inspect.signature(NativeBrepSession.from_topology).parameters
    )
    cad_model: CadModel | None = None
    edge_node_to_orig: dict[int, list[int]] | None = None
    face_node_to_orig: dict[int, list[int]] | None = None
    if supports_cad_model:
        (
            cad_model,
            edge_cad_nodes,
            face_cad_nodes,
            edge_map,
            face_map,
        ) = _build_stage_cad_model_and_maps(stage)
        if cad_model is not None:
            ecn = np.asarray(edge_cad_nodes, dtype=np.int32)
            face_surface_nodes_arr = np.asarray(face_cad_nodes, dtype=np.int32)
            edge_node_to_orig = edge_map
            face_node_to_orig = face_map
        else:
            ecn = np.asarray(
                [-1 if stage.edge_curves[e] < 0 else e for e in range(ne)],
                dtype=np.int32,
            )
            face_surface_nodes_arr = np.arange(nf, dtype=np.int32)
    else:
        ecn = np.asarray(
            [-1 if stage.edge_curves[e] < 0 else e for e in range(ne)], dtype=np.int32
        )
        face_surface_nodes_arr = np.arange(nf, dtype=np.int32)

    # Effective shell-face orientation for each face (default +1 if unshelled).
    face_shell_orient = [1] * nf
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        sh_orients = stage.shell_orientations.get(sh_idx, [1] * len(sh_faces))
        for fi, so in zip(sh_faces, sh_orients, strict=True):
            face_shell_orient[fi] = int(so)

    ce_edges: list[int] = []
    ce_senses: list[int] = []
    ce_uv_offsets: list[int] = [0]
    ce_uv_pts: list[np.ndarray] = []
    loop_faces: list[int] = []
    loop_co_offsets: list[int] = [0]
    loop_is_outer: list[int] = []
    face_orients: list[int] = []
    face_loop_offsets: list[int] = [0]
    face_periods = np.zeros((nf, 2), dtype=np.float64)
    face_uv_domains = np.zeros((nf, 4), dtype=np.float64)
    face_is_planar = np.zeros((nf,), dtype=np.uint8)
    face_plane_normals = np.zeros((nf, 3), dtype=np.float64)
    face_plane_offsets = np.zeros((nf,), dtype=np.float64)
    face_bboxes = np.zeros((nf, 6), dtype=np.float64)

    for fi, face in enumerate(stage.faces):
        eff = 1 if (face.orientation * face_shell_orient[fi]) >= 0 else -1
        face_orients.append(1)
        for axis, p in enumerate(face.patch.periods):
            face_periods[fi, axis] = 0.0 if p is None else float(p)

        has_curved_boundary = False
        all_uv: list[np.ndarray] = []
        all_3d: list[np.ndarray] = []
        for li, raw_loop in enumerate(face.loops):
            loop = raw_loop if eff > 0 else _reverse_staged_loop(raw_loop)
            for coedge in loop:
                ce_edges.append(coedge.edge)
                ce_senses.append(1 if coedge.sense > 0 else -1)
                t0, t1 = stage.edge_ranges[coedge.edge]
                ts = np.linspace(t0, t1, 5, dtype=np.float64)
                if coedge.sense < 0:
                    ts = ts[::-1]
                if coedge.pcurve is not None:
                    uvs = _eval_curve_np(coedge.pcurve, ts).reshape((-1, 2))
                    ce_uv_pts.append(uvs)
                    all_uv.append(uvs)
                    ce_uv_offsets.append(ce_uv_offsets[-1] + uvs.shape[0])
                else:
                    ce_uv_offsets.append(ce_uv_offsets[-1])
                cidx = stage.edge_curves[coedge.edge]
                if cidx >= 0:
                    curve = stage.curves[cidx]
                    if not isinstance(curve, (LineCurve, ExactLineCurve)):
                        has_curved_boundary = True
                    pts3 = _eval_curve_np(curve, ts).reshape((-1, 3))
                    all_3d.append(pts3)
                else:
                    all_3d.append(
                        vp[
                            stage.edge_vertices[coedge.edge][0] : stage.edge_vertices[
                                coedge.edge
                            ][0]
                            + 1
                        ]
                    )
            loop_faces.append(fi)
            loop_co_offsets.append(len(ce_edges))
            loop_is_outer.append(1 if li == 0 else 0)
        face_loop_offsets.append(len(loop_faces))

        if all_uv:
            uv_cat = np.concatenate(all_uv, axis=0)
            face_uv_domains[fi] = (
                float(np.min(uv_cat[:, 0])),
                float(np.max(uv_cat[:, 0])),
                float(np.min(uv_cat[:, 1])),
                float(np.max(uv_cat[:, 1])),
            )
        else:
            nat = natural_box(face.patch)
            face_uv_domains[fi] = (
                float(nat[0, 0]) if isfinite(float(nat[0, 0])) else 0.0,
                float(nat[1, 0]) if isfinite(float(nat[1, 0])) else 1.0,
                float(nat[0, 1]) if isfinite(float(nat[0, 1])) else 0.0,
                float(nat[1, 1]) if isfinite(float(nat[1, 1])) else 1.0,
            )

        # Protect <=2-edge planar curved lenses/disks from vertex-only Case A sliver deletion
        # in the native session; genuine curved slivers are verified continuously in Python.
        is_two_edge_curved_lens = (
            len(face.loops) == 1 and len(face.loops[0]) <= 2 and has_curved_boundary
        )
        if isinstance(face.patch, PlanePatch) and not is_two_edge_curved_lens:
            face_is_planar[fi] = 1
            e1 = np.asarray(face.patch.first_axis, dtype=np.float64)
            e2 = np.asarray(face.patch.second_axis, dtype=np.float64)
            n = np.cross(e1, e2)
            n_norm = float(np.linalg.norm(n))
            if n_norm > 0.0:
                n = (eff * n) / n_norm
            face_plane_normals[fi] = n
            face_plane_offsets[fi] = float(
                n @ np.asarray(face.patch.origin, dtype=np.float64)
            )
        if all_3d:
            p_cat = np.concatenate(all_3d, axis=0)
            face_bboxes[fi, :3] = np.min(p_cat, axis=0)
            face_bboxes[fi, 3:] = np.max(p_cat, axis=0)

    uv_flat = (
        np.concatenate(ce_uv_pts, axis=0)
        if ce_uv_pts
        else np.zeros((0, 2), dtype=np.float64)
    )
    kwargs: dict[str, object] = {
        "vertex_points": vp,
        "edge_vertices": ev,
        "coedge_edges": np.asarray(ce_edges, dtype=np.int32),
        "coedge_senses": np.asarray(ce_senses, dtype=np.int8),
        "loop_faces": np.asarray(loop_faces, dtype=np.int32),
        "loop_coedge_offsets": np.asarray(loop_co_offsets, dtype=np.int64),
        "loop_is_outer": np.asarray(loop_is_outer, dtype=np.uint8),
        "face_orientations": np.asarray(face_orients, dtype=np.int8),
        "face_loop_offsets": np.asarray(face_loop_offsets, dtype=np.int64),
        "edge_curve_nodes": ecn,
        "edge_ranges": er,
        "edge_degenerate": ed,
        "coedge_uv_offsets": np.asarray(ce_uv_offsets, dtype=np.int64),
        "coedge_uv_points": uv_flat,
        "face_surface_nodes": face_surface_nodes_arr,
        "face_periods": face_periods,
        "face_uv_domains": face_uv_domains,
        "face_is_planar": face_is_planar,
        "face_plane_normals": face_plane_normals,
        "face_plane_offsets": face_plane_offsets,
        "face_bboxes": face_bboxes,
        "reconstruct_shells": True,
    }
    if supports_cad_model and cad_model is not None:
        kwargs["cad_model"] = cad_model
    session = NativeBrepSession.from_topology(**kwargs)  # ty: ignore[invalid-argument-type]
    return session, face_shell_orient, edge_node_to_orig, face_node_to_orig


def _resolve_orig_edge_index(
    orig_stage: CadStage,
    raw_node: int,
    t0: float,
    t1: float,
    p0: np.ndarray,
    p1: np.ndarray,
    edge_node_to_orig: dict[int, list[int]] | None,
    /,
) -> int:
    """Resolve exported ``edge_curve_nodes[ei]`` back to original stage edge index."""
    if raw_node < 0:
        return -1
    if edge_node_to_orig is None:
        return raw_node
    cands = edge_node_to_orig.get(raw_node)
    if not cands:
        raise ValueError(
            f"Exported edge curve node {raw_node} has no original edge provenance."
        )
    if len(cands) == 1:
        return cands[0]
    best_e = cands[0]
    best_score = float("inf")
    for cand in cands:
        ot0, ot1 = orig_stage.edge_ranges[cand]
        ov0, ov1 = orig_stage.edge_vertices[cand]
        op0, op1 = orig_stage.vertices[ov0], orig_stage.vertices[ov1]
        range_err = abs(ot0 - t0) + abs(ot1 - t1)
        fwd_err = float(np.linalg.norm(op0 - p0) + np.linalg.norm(op1 - p1))
        rev_err = float(np.linalg.norm(op0 - p1) + np.linalg.norm(op1 - p0))
        score = range_err + min(fwd_err, rev_err)
        if score < best_score:
            best_score = score
            best_e = cand
    return best_e


def _resolve_orig_face_index(
    orig_stage: CadStage,
    raw_node: int,
    used_orig_faces: set[int],
    face_orig_edges: set[int],
    face_node_to_orig: dict[int, list[int]] | None,
    /,
) -> int:
    """Resolve exported ``face_surface_nodes[fi]`` back to original stage face index."""
    if face_node_to_orig is None:
        return raw_node
    cands = face_node_to_orig.get(raw_node)
    if not cands:
        raise ValueError(
            f"Exported face surface node {raw_node} has no original face provenance."
        )
    if len(cands) == 1:
        return cands[0]
    best_f = cands[0]
    best_score = (-1, -1)
    for cand in cands:
        orig_edges = {co.edge for loop in orig_stage.faces[cand].loops for co in loop}
        overlap = len(orig_edges & face_orig_edges)
        fresh = 1 if cand not in used_orig_faces else 0
        score = (fresh, overlap)
        if score > best_score:
            best_score = score
            best_f = cand
    return best_f


def _select_matching_pcurve(
    cands: list[tuple[int, AbstractCurve, str]],
    sense: int,
    target_uv_mid: np.ndarray | None,
    edge_range_pair: tuple[float, float],
    /,
) -> AbstractCurve:
    """Pick the matching sheet p-curve for a coedge (distinguishing seam sides)."""
    if len(cands) == 1:
        return cands[0][1]
    if target_uv_mid is not None:
        mid_t = 0.5 * (edge_range_pair[0] + edge_range_pair[1])
        best_pc = cands[0][1]
        best_dist = float("inf")
        ts = np.asarray((mid_t,), dtype=np.float64)
        for _, pc, _ in cands:
            uv = _eval_curve_np(pc, ts).reshape((2,))
            dist = float(np.linalg.norm(uv - target_uv_mid))
            if dist < best_dist:
                best_dist = dist
                best_pc = pc
        return best_pc
    for cand_sense, pc, _ in cands:
        if cand_sense == sense:
            return pc
    return cands[0][1]


def _audit_stitched_curved_edge_deviation(
    orig_curve: AbstractCurve,
    ot0: float,
    ot1: float,
    kept_curve: AbstractCurve,
    kt0: float,
    kt1: float,
    reversed_kept: bool,
    tol: float,
    src_label: str,
    /,
) -> float:
    """Verify a dropped curved edge stitched onto ``kept_curve`` stays within ``tol``."""
    # First check interior sample distances to kept_curve (independent of parameterization).
    sample_ts = np.linspace(ot0, ot1, 9, dtype=np.float64)[1:-1]
    sample_pts = _eval_curve_np(orig_curve, sample_ts).reshape((-1, 3))
    max_sample_dist = 0.0
    for pt in sample_pts:
        try:
            t_hit, gap = curve_parameter(kept_curve, pt)
            if kept_curve.period is not None:
                t_hit = kt0 + ((t_hit - kt0) % kept_curve.period)
            if not (kt0 - 1.0e-9 <= t_hit <= kt1 + 1.0e-9):
                ends = _eval_curve_np(
                    kept_curve, np.asarray((kt0, kt1), dtype=np.float64)
                )
                gap = min(
                    float(np.linalg.norm(pt - ends[0])),
                    float(np.linalg.norm(pt - ends[1])),
                )
        except (TypeError, ValueError):
            dense = _eval_curve_np(
                kept_curve, np.linspace(kt0, kt1, 65, dtype=np.float64)
            )
            gap = float(np.min(np.linalg.norm(dense - pt[None, :], axis=1)))
        max_sample_dist = max(max_sample_dist, gap)
        if gap > tol:
            defect = BRepHealingDefect(
                src_label,
                "tolerance-exceeded",
                gap,
                tol,
                f"Curved edge {src_label} deviates by {gap:.3e} > {tol:.3e} from stitched target curve.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=src_label)
    # Sound continuous upper bound on same-parameterized deviation when it agrees.
    try:
        cont_sep = certify_curve_pair_hausdorff_interval(
            orig_curve,
            ot0,
            ot1,
            kept_curve,
            kt0,
            kt1,
            reversed_b=reversed_kept,
            target_tolerance=tol,
        )
    except ValueError:
        cont_sep = float("inf")
    if cont_sep <= tol:
        return max(max_sample_dist, cont_sep)
    # If point-to-curve samples all passed <= tol, still require continuous certification
    # unless the two curves are strictly reparameterized copies (different curve types).
    if type(orig_curve) is type(kept_curve):
        defect = BRepHealingDefect(
            src_label,
            "tolerance-exceeded",
            cont_sep if isfinite(cont_sep) else max_sample_dist,
            tol,
            f"Continuous separation of stitched curved edge {src_label} ({cont_sep:.3e}) exceeds {tol:.3e}.",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity=src_label)
    return max_sample_dist


def _unmarshal_healed_topology(
    orig_stage: CadStage,
    topo: object,
    policy: StepHealingPolicy,
    e_labels: dict[int, str],
    v_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    edge_node_to_orig: dict[int, list[int]] | None = None,
    face_node_to_orig: dict[int, list[int]] | None = None,
    /,
) -> tuple[CadStage, float, float, bool, dict[str, dict[int, int]]]:
    """Rebuild a ``CadStage`` from healed ``NativeBrepTopology`` and refit carriers."""
    from .._meshcore import NativeBrepTopology

    if not isinstance(topo, NativeBrepTopology):
        raise TypeError("Expected NativeBrepTopology from NativeBrepSession.")

    tol = _effective_healing_tol(orig_stage, policy)
    healed = CadStage(
        orig_stage.scale,
        orig_stage.fit_policy,
        relative_geometric_tolerance=orig_stage.relative_geometric_tolerance,
        healing_tolerance=policy.max_healing_tolerance,
    )
    healed.assembly_graph = orig_stage.assembly_graph
    healed.natural_boundaries = orig_stage.natural_boundaries

    nv = int(topo.vertex_points.shape[0])
    ne = int(topo.edge_vertices.shape[0])
    vp_new = np.asarray(topo.vertex_points, dtype=np.float64).reshape((nv, 3))

    # First resolve each healed edge's original stage edge index.
    edge_orig_idx: list[int] = []
    for ei in range(ne):
        v0, v1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        raw_node = int(topo.edge_curve_nodes[ei])
        is_deg = bool(topo.edge_degenerate[ei]) or raw_node < 0
        if is_deg:
            edge_orig_idx.append(-1)
        else:
            orig_ei = _resolve_orig_edge_index(
                orig_stage,
                raw_node,
                float(topo.edge_ranges[ei, 0]),
                float(topo.edge_ranges[ei, 1]),
                vp_new[v0],
                vp_new[v1],
                edge_node_to_orig,
            )
            edge_orig_idx.append(orig_ei)

    # Reconstruct exact vertex provenance across compaction (Audit B 2.14 / A 2.2):
    # first from surviving edge endpoints, then nearest-coordinate matching for merged vertices.
    orig_v_to_healed: dict[int, int] = {}
    healed_v_to_origs: dict[int, list[int]] = defaultdict(list)
    for ei, orig_ei in enumerate(edge_orig_idx):
        if orig_ei < 0:
            continue
        hv0, hv1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        ov0, ov1 = orig_stage.edge_vertices[orig_ei]
        op0, op1 = orig_stage.vertices[ov0], orig_stage.vertices[ov1]
        fwd = float(np.linalg.norm(vp_new[hv0] - op0) + np.linalg.norm(vp_new[hv1] - op1))
        rev = float(np.linalg.norm(vp_new[hv0] - op1) + np.linalg.norm(vp_new[hv1] - op0))
        pairs = ((ov0, hv0), (ov1, hv1)) if fwd <= rev else ((ov0, hv1), (ov1, hv0))
        for ov, hv in pairs:
            if ov not in orig_v_to_healed:
                orig_v_to_healed[ov] = hv
                if ov not in healed_v_to_origs[hv]:
                    healed_v_to_origs[hv].append(ov)
    for ov, op in enumerate(orig_stage.vertices):
        if ov in orig_v_to_healed or nv == 0:
            continue
        dists = np.linalg.norm(vp_new - op[None, :], axis=1)
        best_hv = int(np.argmin(dists))
        if float(dists[best_hv]) <= max(2.0 * tol, 1.0e-9):
            orig_v_to_healed[ov] = best_hv
            if ov not in healed_v_to_origs[best_hv]:
                healed_v_to_origs[best_hv].append(ov)

    for vi in range(nv):
        orig_vs = sorted(healed_v_to_origs.get(vi, ()))
        if orig_vs:
            label = v_labels.get(orig_vs[0], f"vertex:{orig_vs[0]}")
        else:
            label = f"vertex:{vi}"
        healed.vertex(vp_new[vi], label)

    max_edge_disp = 0.0
    max_face_disp = 0.0
    has_curved_native = False
    edge_refitted = [False] * ne
    healed_e_labels: dict[int, str] = {}
    orig_e_to_healed: dict[int, int] = {}

    for ei in range(ne):
        v0, v1 = int(topo.edge_vertices[ei, 0]), int(topo.edge_vertices[ei, 1])
        orig_ei = edge_orig_idx[ei]
        is_deg = bool(topo.edge_degenerate[ei]) or orig_ei < 0
        if is_deg:
            t0 = float(topo.edge_ranges[ei, 0])
            t1 = float(topo.edge_ranges[ei, 1])
            healed.degenerate(v0, t0, t1)
            healed_e_labels[ei] = f"degenerate:{ei}"
            continue
        orig_e_to_healed[orig_ei] = ei
        orig_curve = orig_stage.curves[orig_stage.edge_curves[orig_ei]]
        orig_t0, orig_t1 = orig_stage.edge_ranges[orig_ei]
        p0, p1 = healed.vertices[v0], healed.vertices[v1]
        label = e_labels.get(orig_ei, f"edge:{orig_ei}")
        new_curve, new_t0, new_t1, e_disp = _refit_edge_curve_to_vertices(
            orig_curve,
            orig_t0,
            orig_t1,
            p0,
            p1,
            max_tolerance=tol,
            source_entity=label,
        )
        if e_disp > tol and policy.max_healing_tolerance > 0.0:
            defect = BRepHealingDefect(
                label,
                "tolerance-exceeded",
                e_disp,
                tol,
                f"Healed edge displacement {e_disp:.3e} exceeds tolerance {tol:.3e}.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=label)
        if new_curve is not orig_curve or new_t0 != orig_t0 or new_t1 != orig_t1:
            edge_refitted[ei] = True
        max_edge_disp = max(max_edge_disp, e_disp)
        if (
            v0 == v1
            and isinstance(new_curve, (CircleCurve, EllipseCurve))
            and abs((new_t1 - new_t0) - _TWO_PI) <= 1.0e-9
        ):
            if abs(new_t0) <= 1.0e-12 or abs(new_t0 - _TWO_PI) <= 1.0e-12:
                new_t0 = 0.0
            elif new_t0 < 0.0 or new_t0 >= _TWO_PI:
                new_t0 = new_t0 % _TWO_PI
            new_t1 = new_t0 + _TWO_PI
        healed.curves.append(new_curve)
        healed.edge_curves.append(len(healed.curves) - 1)
        healed.edge_ranges.append((new_t0, new_t1))
        healed.edge_vertices.append((v0, v1))
        healed.provenance.append((f"edge:{ei}", label))
        healed_e_labels[ei] = label
        if (
            v0 == v1
            and isinstance(new_curve, (CircleCurve, EllipseCurve))
            and new_t1 == new_t0 + _TWO_PI
        ):
            if orig_ei in orig_stage.native_phases and not edge_refitted[ei]:
                orig_patch, orig_axis, orig_rat = orig_stage.native_phases[orig_ei]
                if new_t0 == float(orig_rat) and 0.0 <= float(orig_rat) < _TWO_PI:
                    healed.native_phase(ei, orig_patch, orig_axis, rational=orig_rat)
                else:
                    healed.native_phase(
                        ei, None, None, rational=Fraction.from_float(new_t0)
                    )
            else:
                healed.native_phase(ei, None, None, rational=Fraction.from_float(new_t0))

    # Audit every dropped original curved edge against its surviving stitched/collapsed target
    # (Audit A 1.2 / B 2.10): prevents endpoint-only stitching of bowed opposing arcs/splines.
    healed_edges_by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ei in range(ne):
        if healed.edge_curves[ei] >= 0:
            hv0, hv1 = healed.edge_vertices[ei]
            key = (min(hv0, hv1), max(hv0, hv1))
            healed_edges_by_pair[key].append(ei)
    for orig_ei, cidx in enumerate(orig_stage.edge_curves):
        if cidx < 0 or orig_ei in orig_e_to_healed:
            continue
        ov0, ov1 = orig_stage.edge_vertices[orig_ei]
        hv0 = orig_v_to_healed.get(ov0)
        hv1 = orig_v_to_healed.get(ov1)
        if hv0 is None or hv1 is None:
            continue
        orig_curve = orig_stage.curves[cidx]
        ot0, ot1 = orig_stage.edge_ranges[orig_ei]
        src_label = e_labels.get(orig_ei, f"edge:{orig_ei}")
        if hv0 == hv1:
            if not isinstance(orig_curve, (LineCurve, ExactLineCurve)):
                const_pt = LineCurve(
                    healed.vertices[hv0].copy(), np.zeros(3, dtype=np.float64)
                )
                c_disp = certify_curve_pair_hausdorff_interval(
                    orig_curve, ot0, ot1, const_pt, 0.0, 1.0, target_tolerance=tol
                )
                if c_disp > tol:
                    defect = BRepHealingDefect(
                        src_label,
                        "tolerance-exceeded",
                        c_disp,
                        tol,
                        f"Collapsed curved edge {src_label} deviates from vertex by {c_disp:.3e} > {tol:.3e}.",
                    )
                    raise BRepHealingFailure(
                        defect.message, defects=(defect,), entity=src_label
                    )
                max_edge_disp = max(max_edge_disp, c_disp)
            continue
        cands = healed_edges_by_pair.get((min(hv0, hv1), max(hv0, hv1)), ())
        if not cands:
            continue
        orig_is_curved = not isinstance(orig_curve, (LineCurve, ExactLineCurve))
        best_disp = float("inf")
        best_target: int | None = None
        last_err: BRepHealingFailure | None = None
        for he in cands:
            kept_curve = healed.curves[healed.edge_curves[he]]
            kt0, kt1 = healed.edge_ranges[he]
            if not orig_is_curved and isinstance(kept_curve, (LineCurve, ExactLineCurve)):
                best_disp = 0.0
                best_target = he
                break
            khv0, khv1 = healed.edge_vertices[he]
            reversed_kept = khv0 == hv1 and khv1 == hv0
            try:
                disp = _audit_stitched_curved_edge_deviation(
                    orig_curve,
                    ot0,
                    ot1,
                    kept_curve,
                    kt0,
                    kt1,
                    reversed_kept,
                    tol,
                    src_label,
                )
                if disp < best_disp:
                    best_disp = disp
                    best_target = he
            except BRepHealingFailure as err:
                last_err = err
        if best_target is None and last_err is not None:
            raise last_err
        if best_target is not None:
            orig_e_to_healed[orig_ei] = best_target
            max_edge_disp = max(max_edge_disp, best_disp)

    # Build lookup from (orig_face_idx, orig_edge_idx) -> list of original pcurves.
    orig_pcurves: dict[tuple[int, int], list[tuple[int, AbstractCurve, str]]] = (
        defaultdict(list)
    )
    for ofi, oface in enumerate(orig_stage.faces):
        for oloop in oface.loops:
            for oco in oloop:
                if oco.pcurve is not None:
                    orig_pcurves[(ofi, oco.edge)].append(
                        (oco.sense, oco.pcurve, oco.label)
                    )

    nf = int(topo.face_orientations.shape[0])
    used_orig_faces: set[int] = set()
    orig_f_to_healed: dict[int, int] = {}

    for fi in range(nf):
        l_start = int(topo.face_loop_offsets[fi])
        l_end = int(topo.face_loop_offsets[fi + 1])
        face_orig_edges = {
            edge_orig_idx[int(topo.coedge_edges[ci])]
            for li in range(l_start, l_end)
            for ci in range(
                int(topo.loop_coedge_offsets[li]), int(topo.loop_coedge_offsets[li + 1])
            )
            if edge_orig_idx[int(topo.coedge_edges[ci])] >= 0
        }
        orig_fi = _resolve_orig_face_index(
            orig_stage,
            int(topo.face_surface_nodes[fi]),
            used_orig_faces,
            face_orig_edges,
            face_node_to_orig,
        )
        used_orig_faces.add(orig_fi)
        orig_f_to_healed[orig_fi] = fi
        orig_face = orig_stage.faces[orig_fi]
        patch = orig_face.patch
        staged_loops: list[list[StagedCoedge]] = []
        face_own_disp = 0.0

        for li in range(l_start, l_end):
            c_start = int(topo.loop_coedge_offsets[li])
            c_end = int(topo.loop_coedge_offsets[li + 1])
            staged_loop: list[StagedCoedge] = []
            for ci in range(c_start, c_end):
                ei = int(topo.coedge_edges[ci])
                sense = 1 if int(topo.coedge_senses[ci]) > 0 else -1
                orig_ei = edge_orig_idx[ei]
                label = healed_e_labels.get(ei, f"edge:{ei}")
                uv_s = int(topo.coedge_uv_offsets[ci])
                uv_e = int(topo.coedge_uv_offsets[ci + 1])
                target_uv_mid = (
                    np.mean(topo.coedge_uv_points[uv_s:uv_e], axis=0)
                    if uv_e > uv_s
                    else None
                )
                pcurve: AbstractCurve | None = None
                origin: Literal["file", "recovered", "absent"] = "recovered"

                if healed.edge_curves[ei] < 0:
                    cands = orig_pcurves.get((orig_fi, orig_ei), [])
                    if cands:
                        pcurve = _select_matching_pcurve(
                            cands, sense, target_uv_mid, healed.edge_ranges[ei]
                        )
                        origin = "absent"
                elif isinstance(patch, PlanePatch):
                    curve = healed.curves[healed.edge_curves[ei]]
                    t0, t1 = healed.edge_ranges[ei]
                    pcurve, f_gap = _project_curve_to_plane(
                        patch,
                        curve,
                        t0,
                        t1,
                        max_tolerance=tol,
                        source_entity=label,
                    )
                    face_own_disp = max(face_own_disp, f_gap)
                    max_face_disp = max(max_face_disp, f_gap)
                    origin = "file" if not edge_refitted[ei] else "recovered"
                else:
                    if not edge_refitted[ei]:
                        cands = orig_pcurves.get((orig_fi, orig_ei), [])
                        if cands:
                            pcurve = _select_matching_pcurve(
                                cands, sense, target_uv_mid, healed.edge_ranges[ei]
                            )
                            origin = "file"
                    if pcurve is None:
                        curve = healed.curves[healed.edge_curves[ei]]
                        t0, t1 = healed.edge_ranges[ei]
                        try:
                            pcurve = recover_pcurve(patch, curve, None)
                            origin = "recovered"
                        except ValueError:
                            rec = recover_certified_pcurve_native(
                                curve,
                                t0,
                                t1,
                                patch,
                                max_healing_tolerance=max(tol, 1.0e-9),
                                source_entity=label,
                            )
                            pcurve = rec.pcurve
                            face_own_disp = max(face_own_disp, rec.certified_max_gap)
                            max_face_disp = max(max_face_disp, rec.certified_max_gap)
                            has_curved_native = True
                            origin = "recovered"
                    if pcurve is not None and target_uv_mid is not None:
                        t0, t1 = healed.edge_ranges[ei]
                        cur_mid = _eval_curve_np(
                            pcurve, np.asarray((0.5 * (t0 + t1),), dtype=np.float64)
                        ).reshape((2,))
                        shift = np.zeros(2, dtype=np.float64)
                        for axis, period in enumerate(patch.periods):
                            if period is not None:
                                k = round(
                                    (float(target_uv_mid[axis]) - float(cur_mid[axis]))
                                    / period
                                )
                                if k != 0:
                                    shift[axis] = k * period
                        if np.any(shift != 0.0):
                            pcurve = healed._shift_pcurve(pcurve, patch, shift)

                staged_loop.append(StagedCoedge(ei, sense, pcurve, label, origin=origin))
            _align_loop_periodic_pcurves(healed, orig_face, staged_loop)
            staged_loops.append(staged_loop)

        # Ensure outer loop is first and CCW in UV chart; refuse degenerate zero-area outer loop.
        areas = [_signed_uv_area(healed, loop) for loop in staged_loops]
        if len(staged_loops) > 1:
            outer_idx = int(np.argmax([abs(a) for a in areas]))
            if outer_idx != 0:
                staged_loops.insert(0, staged_loops.pop(outer_idx))
                areas.insert(0, areas.pop(outer_idx))

        if areas and abs(areas[0]) <= 1.0e-15:
            # Verify whether the loop is genuinely zero-area in UV (allow collapsed sliver
            # faces only if sliver pruning is enabled and will evaluate them next).
            if not (policy.remove_sliver_faces or policy.collapse_micro_edges):
                defect = BRepHealingDefect(
                    orig_face.label,
                    "irrecoverable-topology",
                    float("inf"),
                    tol,
                    f"Healed face {orig_face.label} has a degenerate zero-area UV outer loop.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=orig_face.label
                )
        if areas and areas[0] < 0.0:
            staged_loops = [_reverse_staged_loop(loop) for loop in staged_loops]
            new_face_orient = -1
        else:
            new_face_orient = 1

        # Fix hole loop winding if any inner loop has positive UV area.
        for li_pos in range(1, len(staged_loops)):
            if _signed_uv_area(healed, staged_loops[li_pos]) > 0.0:
                staged_loops[li_pos] = _reverse_staged_loop(staged_loops[li_pos])

        healed.face(
            patch,
            staged_loops,
            new_face_orient,
            orig_face.tag,
            orig_face.label,
            outer_known=True,
        )
        records.append(
            BRepHealingEntityRecord(
                orig_face.label,
                f"face:{fi}",
                "face",
                "preserved",
                face_own_disp,
                f"Mapped from original face:{orig_fi}.",
            )
        )

    # Restore shells & solids from NativeBrepTopology.
    n_shells = len(topo.shell_face_offsets) - 1
    for sh_idx in range(n_shells):
        sb = int(topo.shell_face_offsets[sh_idx])
        se = int(topo.shell_face_offsets[sh_idx + 1])
        sfaces = [int(topo.shell_faces[pos]) for pos in range(sb, se)]
        sorients = [
            1 if int(topo.shell_face_orientations[pos]) >= 0 else -1
            for pos in range(sb, se)
        ]
        healed.shells.append((sfaces, bool(topo.shell_is_closed[sh_idx])))
        healed.shell_orientations[sh_idx] = sorients

    n_solids = len(topo.solid_shell_offsets) - 1
    for so_idx in range(n_solids):
        sb = int(topo.solid_shell_offsets[so_idx])
        se = int(topo.solid_shell_offsets[so_idx + 1])
        healed.solids.append([int(topo.solid_shells[pos]) for pos in range(sb, se)])

    if not healed.solids and healed.shells and all(closed for _, closed in healed.shells):
        healed.solids = [[idx] for idx in range(len(healed.shells))]
    if healed.assembly_graph is not None and healed.assembly_graph.solid_count != len(
        healed.solids
    ):
        healed.assembly_graph = None

    entity_maps: dict[str, dict[int, int]] = {
        "vertex": orig_v_to_healed,
        "edge": orig_e_to_healed,
        "face": orig_f_to_healed,
        "solid": (
            {i: i for i in range(len(healed.solids))}
            if len(healed.solids) == len(orig_stage.solids)
            else {}
        ),
    }
    return healed, max_edge_disp, max_face_disp, has_curved_native, entity_maps


def _prune_collapsed_edges_and_slivers(
    stage: CadStage,
    policy: StepHealingPolicy,
    e_labels: dict[int, str],
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, int, float, dict[int, int], dict[int, int]]:
    """Strip zero-length edges from vertex merges and remove certified collapsed sliver faces."""
    if not (
        policy.collapse_micro_edges
        or policy.remove_sliver_faces
        or policy.stitch_gapped_topology
    ):
        return (
            0,
            0,
            0.0,
            {i: i for i in range(len(stage.faces))},
            {i: i for i in range(len(stage.edge_curves))},
        )

    tol = _effective_healing_tol(stage, policy)
    collapsed_edges: set[int] = set()
    for ei, cidx in enumerate(stage.edge_curves):
        if cidx < 0:
            continue
        v0, v1 = stage.edge_vertices[ei]
        if v0 != v1:
            continue
        curve = stage.curves[cidx]
        t0, t1 = stage.edge_ranges[ei]
        if abs(t1 - t0) < 1.0e-12:
            collapsed_edges.add(ei)
        elif not isinstance(curve, (CircleCurve, EllipseCurve)):
            const_pt = LineCurve(stage.vertices[v0].copy(), np.zeros(3, dtype=np.float64))
            try:
                disp = certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, const_pt, 0.0, 1.0, target_tolerance=tol
                )
            except ValueError:
                disp = float("inf")
            if disp <= tol:
                collapsed_edges.add(ei)

    collapsed_count = 0
    if collapsed_edges:
        used_collapsed: set[int] = set()
        for face in stage.faces:
            updated_loops: list[list[StagedCoedge]] = []
            for loop in face.loops:
                kept_loop: list[StagedCoedge] = []
                for co in loop:
                    if co.edge in collapsed_edges:
                        used_collapsed.add(co.edge)
                        continue
                    kept_loop.append(co)
                if kept_loop:
                    updated_loops.append(kept_loop)
            face.loops = updated_loops
        collapsed_count = len(used_collapsed)
        for ei in sorted(used_collapsed):
            records.append(
                BRepHealingEntityRecord(
                    e_labels.get(ei, f"edge:{ei}"),
                    None,
                    "edge",
                    "micro-edge-collapsed",
                    0.0,
                    "Stripped zero-length edge collapsed during topology healing.",
                )
            )

    # Remove degenerate 0/1/2-edge collapsed sliver faces ONLY after certifying separation <= tol.
    dropped_faces: set[int] = set()
    max_refit_gap = 0.0
    changed = True
    while changed:
        changed = False
        for fi, face in enumerate(stage.faces):
            if fi in dropped_faces:
                continue
            if not face.loops:
                dropped_faces.add(fi)
                changed = True
                continue
            if len(face.loops) != 1:
                continue
            loop = face.loops[0]
            is_sliver = False
            sliver_disp = 0.0
            merge_pair: tuple[int, int, int] | None = None
            if len(loop) == 1:
                e0 = loop[0].edge
                c0 = stage.edge_curves[e0]
                if c0 < 0:
                    is_sliver = True
                elif not isinstance(stage.curves[c0], (CircleCurve, EllipseCurve)):
                    t0, t1 = stage.edge_ranges[e0]
                    v0 = stage.edge_vertices[e0][0]
                    const_pt = LineCurve(
                        stage.vertices[v0].copy(), np.zeros(3, dtype=np.float64)
                    )
                    try:
                        sep = certify_curve_pair_hausdorff_interval(
                            stage.curves[c0],
                            t0,
                            t1,
                            const_pt,
                            0.0,
                            1.0,
                            target_tolerance=tol,
                        )
                    except ValueError:
                        sep = float("inf")
                    if sep <= tol:
                        is_sliver = True
                        sliver_disp = sep
            elif len(loop) == 2:
                e_keep, e_drop = loop[0].edge, loop[1].edge
                ck, cd = stage.edge_curves[e_keep], stage.edge_curves[e_drop]
                vk = stage.edge_vertices[e_keep]
                vd = stage.edge_vertices[e_drop]
                if ck >= 0 and cd >= 0 and set(vk) == set(vd):
                    if e_keep == e_drop:
                        # Seam-like 2-coedge loop referencing one edge twice: only a sliver
                        # if that edge itself collapses within tol.
                        is_sliver = False
                    else:
                        rel = 1 if vk == vd else -1
                        k0, k1 = stage.edge_ranges[e_keep]
                        d0, d1 = stage.edge_ranges[e_drop]
                        try:
                            sep = certify_curve_pair_hausdorff_interval(
                                stage.curves[ck],
                                k0,
                                k1,
                                stage.curves[cd],
                                d0,
                                d1,
                                reversed_b=(rel < 0),
                                target_tolerance=tol,
                            )
                        except ValueError:
                            sep = float("inf")
                        if sep <= tol:
                            is_sliver = True
                            sliver_disp = sep
                            merge_pair = (e_drop, e_keep, rel)
            if not is_sliver:
                continue
            dropped_faces.add(fi)
            changed = True
            max_refit_gap = max(max_refit_gap, sliver_disp)
            records.append(
                BRepHealingEntityRecord(
                    face.label,
                    None,
                    "face",
                    "sliver-face-removed",
                    sliver_disp,
                    "Removed collapsed sliver face and stitched opposing neighbor edges.",
                )
            )
            if merge_pair is not None:
                e_drop, e_keep, rel = merge_pair
                keep_curve = stage.curves[stage.edge_curves[e_keep]]
                k0, k1 = stage.edge_ranges[e_keep]
                for fj, other in enumerate(stage.faces):
                    if fj in dropped_faces:
                        continue
                    for oloop in other.loops:
                        for cj, oco in enumerate(oloop):
                            if oco.edge != e_drop:
                                continue
                            new_sense = oco.sense * rel
                            if isinstance(other.patch, PlanePatch):
                                new_pc, gap = _project_curve_to_plane(
                                    other.patch,
                                    keep_curve,
                                    k0,
                                    k1,
                                    max_tolerance=max(tol, 1.0e-9),
                                    source_entity=oco.label,
                                )
                                max_refit_gap = max(max_refit_gap, gap)
                            else:
                                new_pc = None
                            oloop[cj] = replace(
                                oco,
                                edge=e_keep,
                                sense=new_sense,
                                pcurve=new_pc,
                                origin="recovered",
                            )

    old_to_new: dict[int, int] = {i: i for i in range(len(stage.faces))}
    if dropped_faces:
        old_to_new = {}
        kept_faces: list[StagedFace] = []
        for fi, face in enumerate(stage.faces):
            if fi not in dropped_faces:
                old_to_new[fi] = len(kept_faces)
                kept_faces.append(face)
        stage.faces = kept_faces

        new_shells: list[tuple[list[int], bool]] = []
        new_sh_orients: dict[int, list[int]] = {}
        old_shell_to_new: dict[int, int] = {}
        for sh_idx, (sfaces, is_closed) in enumerate(stage.shells):
            sorients = stage.shell_orientations.get(sh_idx, [1] * len(sfaces))
            nf_list: list[int] = []
            no_list: list[int] = []
            for fi, so in zip(sfaces, sorients, strict=True):
                if fi in old_to_new:
                    nf_list.append(old_to_new[fi])
                    no_list.append(so)
            if nf_list:
                new_sh = len(new_shells)
                old_shell_to_new[sh_idx] = new_sh
                new_shells.append((nf_list, is_closed))
                new_sh_orients[new_sh] = no_list
        stage.shells = new_shells
        stage.shell_orientations = new_sh_orients
        stage.solids = [
            [old_shell_to_new[sh] for sh in solid if sh in old_shell_to_new]
            for solid in stage.solids
        ]
        stage.solids = [solid for solid in stage.solids if solid]
        if stage.assembly_graph is not None and stage.assembly_graph.solid_count != len(
            stage.solids
        ):
            stage.assembly_graph = None

    # Compact out collapsed/unreferenced edges so no zero-span or dead edges survive.
    referenced_edges = {
        co.edge for face in stage.faces for loop in face.loops for co in loop
    }
    if len(referenced_edges) < len(stage.edge_curves):
        old_edge_to_new: dict[int, int] = {}
        new_edge_curves: list[int] = []
        new_edge_ranges: list[tuple[float, float]] = []
        new_edge_vertices: list[tuple[int, int]] = []
        for old_ei in range(len(stage.edge_curves)):
            if old_ei not in referenced_edges:
                continue
            new_ei = len(new_edge_curves)
            old_edge_to_new[old_ei] = new_ei
            new_edge_curves.append(stage.edge_curves[old_ei])
            new_edge_ranges.append(stage.edge_ranges[old_ei])
            new_edge_vertices.append(stage.edge_vertices[old_ei])
        stage.edge_curves = new_edge_curves
        stage.edge_ranges = new_edge_ranges
        stage.edge_vertices = new_edge_vertices
        for face in stage.faces:
            face.loops = [
                [replace(co, edge=old_edge_to_new[co.edge]) for co in loop]
                for loop in face.loops
            ]
        stage.native_phases = {
            old_edge_to_new[ei]: val
            for ei, val in stage.native_phases.items()
            if ei in old_edge_to_new
        }
        updated_prov: list[tuple[str, str]] = []
        for key, val in stage.provenance:
            if key.startswith("edge:"):
                old_idx = int(key.split(":", 1)[1])
                if old_idx in old_edge_to_new:
                    updated_prov.append((f"edge:{old_edge_to_new[old_idx]}", val))
            else:
                updated_prov.append((key, val))
        stage.provenance = updated_prov
    else:
        old_edge_to_new = {i: i for i in range(len(stage.edge_curves))}

    # Recompute shell closedness and restore solid records when sliver/micro-edge pruning
    # closes a shell into a watertight 2-manifold boundary.
    if dropped_faces or collapsed_edges:
        refreshed_shells: list[tuple[list[int], bool]] = []
        for sfaces, was_closed in stage.shells:
            e_inc: dict[int, int] = defaultdict(int)
            for fi in sfaces:
                for loop in stage.faces[fi].loops:
                    for co in loop:
                        if stage.edge_curves[co.edge] >= 0:
                            e_inc[co.edge] += 1
            now_closed = bool(e_inc) and all(cnt == 2 for cnt in e_inc.values())
            refreshed_shells.append((sfaces, now_closed or was_closed and not e_inc))
        stage.shells = refreshed_shells
        if (
            not stage.solids
            and stage.shells
            and all(closed for _, closed in stage.shells)
        ):
            stage.solids = [[idx] for idx in range(len(stage.shells))]

    return collapsed_count, len(dropped_faces), max_refit_gap, old_to_new, old_edge_to_new


# ---------------------------- Kernel 6: Audited Missing-Face Capping


def _find_open_boundary_cycles(
    stage: CadStage, /
) -> list[tuple[int | None, list[tuple[int, int]], frozenset[int]]]:
    """Trace simple closed oriented cycles of single-use open edges.

    Each returned item is ``(owning_shell_or_None, [(edge_idx, cap_sense), ...],
    touching_face_indices)`` where ``cap_sense`` cancels the open edge's
    existing shell orientation.
    """
    face_to_shell: dict[int, tuple[int, int]] = {}
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        sh_orients = stage.shell_orientations.get(sh_idx, [1] * len(sh_faces))
        for fi, so in zip(sh_faces, sh_orients, strict=True):
            face_to_shell[fi] = (sh_idx, int(so))

    edge_uses: dict[int, list[tuple[int | None, int, int]]] = defaultdict(list)
    for fi, face in enumerate(stage.faces):
        sh_idx, sh_orient = face_to_shell.get(fi, (None, 1))
        for loop in face.loops:
            for coedge in loop:
                cidx = stage.edge_curves[coedge.edge]
                if cidx < 0:
                    continue
                v0, v1 = stage.edge_vertices[coedge.edge]
                if v0 == v1 and not isinstance(
                    stage.curves[cidx], (CircleCurve, EllipseCurve)
                ):
                    continue
                eff_sense = sh_orient * face.orientation * coedge.sense
                edge_uses[coedge.edge].append((sh_idx, 1 if eff_sense > 0 else -1, fi))

    # Open edges used exactly once; cap must traverse them with opposite sense.
    open_by_shell: dict[int | None, list[tuple[int, int, int]]] = defaultdict(list)
    for edge_idx, uses in sorted(edge_uses.items()):
        if len(uses) == 1:
            sh_idx, existing_sense, fi = uses[0]
            open_by_shell[sh_idx].append((edge_idx, -existing_sense, fi))

    active_v_labels, _, _ = _provenance_maps(stage)
    cycles: list[tuple[int | None, list[tuple[int, int]], frozenset[int]]] = []
    for sh_idx, open_list in open_by_shell.items():
        outgoing: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
        for edge_idx, cap_sense, fi in open_list:
            v0, v1 = stage.edge_vertices[edge_idx]
            start, end = (v0, v1) if cap_sense > 0 else (v1, v0)
            outgoing[start].append((edge_idx, cap_sense, end, fi))

        visited: set[int] = set()
        for edge_idx, cap_sense, fi in open_list:
            if edge_idx in visited:
                continue
            v0, v1 = stage.edge_vertices[edge_idx]
            start_v, cur_v = (v0, v1) if cap_sense > 0 else (v1, v0)
            cycle: list[tuple[int, int]] = [(edge_idx, cap_sense)]
            touching: set[int] = {fi}
            visited.add(edge_idx)
            while cur_v != start_v:
                nxt = [item for item in outgoing.get(cur_v, ()) if item[0] not in visited]
                if len(nxt) != 1:
                    v_label = active_v_labels.get(cur_v, f"vertex:{cur_v}")
                    raise BRepHealingFailure(
                        f"Open boundary at {v_label} is not a simple closed loop "
                        f"(branch count={len(nxt)}).",
                        defects=(
                            BRepHealingDefect(
                                v_label,
                                "cap-unresolved",
                                float("inf"),
                                0.0,
                                "Cannot synthesize a simple cap face across a non-manifold or incomplete open chain.",
                            ),
                        ),
                        entity=v_label,
                        stage=stage,
                    )
                n_edge, n_sense, n_end, n_fi = nxt[0]
                visited.add(n_edge)
                cycle.append((n_edge, n_sense))
                touching.add(n_fi)
                cur_v = n_end
            cycles.append((sh_idx, cycle, frozenset(touching)))
    return cycles


def _bspline_basis_matrix(
    params: np.ndarray, knots: np.ndarray, degree: int, /
) -> np.ndarray:
    """Evaluate 1D clamped B-spline basis matrix ``N_{j, degree}(params[i])``."""
    n_ctrl = int(knots.shape[0]) - degree - 1
    n_eval = int(params.shape[0])
    basis = np.zeros((n_eval, n_ctrl), dtype=np.float64)
    u_max = float(knots[-1])
    for j in range(n_ctrl):
        k0, k1 = float(knots[j]), float(knots[j + 1])
        mask = (params >= k0) & (params < k1)
        if k1 == u_max and j == n_ctrl - 1:
            mask = mask | (params == u_max)
        basis[:, j] = mask.astype(np.float64)
    for d in range(1, degree + 1):
        nxt = np.zeros((n_eval, n_ctrl), dtype=np.float64)
        for j in range(n_ctrl):
            d1 = float(knots[j + d] - knots[j])
            if d1 > 0.0:
                nxt[:, j] += ((params - float(knots[j])) / d1) * basis[:, j]
            if j + 1 < n_ctrl:
                d2 = float(knots[j + d + 1] - knots[j + 1])
                if d2 > 0.0:
                    nxt[:, j] += ((float(knots[j + d + 1]) - params) / d2) * basis[
                        :, j + 1
                    ]
        basis = nxt
    return basis


def _build_coons_bspline_cap(
    stage: CadStage,
    cycle: list[tuple[int, int]],
    *,
    max_tolerance: float,
) -> tuple[BSplineSurfacePatch, list[StagedCoedge], float] | None:
    """Build a bilinearly blended Coons B-spline cap for a 4-edge curved boundary."""
    if len(cycle) != 4:
        return None
    # Sample 4 boundary curves uniformly on [0, 1] and fit cubic B-spline edges.
    n_pts = 5
    grid_edges: list[np.ndarray] = []
    for edge_idx, cap_sense in cycle:
        curve = stage.curves[stage.edge_curves[edge_idx]]
        t0, t1 = stage.edge_ranges[edge_idx]
        ts = np.linspace(t0, t1, n_pts, dtype=np.float64)
        if cap_sense < 0:
            ts = ts[::-1]
        pts = _eval_curve_np(curve, ts).reshape((n_pts, 3))
        grid_edges.append(pts)
    # Edges in cycle order: bottom (u: 0->1, v=0), right (u=1, v: 0->1),
    # top (u: 1->0, v=1) -> reversed to u: 0->1, left (u=0, v: 1->0) -> reversed to v: 0->1.
    c_bot = grid_edges[0]
    c_right = grid_edges[1]
    c_top = grid_edges[2][::-1]
    c_left = grid_edges[3][::-1]
    p00, p10, p11, p01 = c_bot[0], c_bot[-1], c_top[-1], c_top[0]
    s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    # Construct bilinear Coons surface points on n_pts x n_pts grid.
    surface_pts = np.zeros((n_pts, n_pts, 3), dtype=np.float64)
    for i, u in enumerate(s):
        for j, v in enumerate(s):
            ruled_u = (1.0 - v) * c_bot[i] + v * c_top[i]
            ruled_v = (1.0 - u) * c_left[j] + u * c_right[j]
            bilin = (
                (1.0 - u) * (1.0 - v) * p00
                + u * (1.0 - v) * p10
                + u * v * p11
                + (1.0 - u) * v * p01
            )
            surface_pts[i, j] = ruled_u + ruled_v - bilin
    # Solve cubic B-spline interpolation on clamped uniform knots.
    deg = 3
    knots = np.asarray((0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0), dtype=np.float64)
    basis = _bspline_basis_matrix(s, knots, deg)
    ctrl = np.zeros((n_pts, n_pts, 3), dtype=np.float64)
    for axis in range(3):
        temp = np.linalg.solve(basis, surface_pts[:, :, axis])
        ctrl[:, :, axis] = np.linalg.solve(basis, temp.T).T
    patch = BSplineSurfacePatch(
        ctrl,
        np.ones((n_pts, n_pts), dtype=np.float64),
        knots,
        knots,
        deg,
        deg,
    )
    # Build boundary p-curves aligned with each edge's parameter range.
    uv_segments = (
        ((0.0, 0.0), (1.0, 0.0)),
        ((1.0, 0.0), (1.0, 1.0)),
        ((1.0, 1.0), (0.0, 1.0)),
        ((0.0, 1.0), (0.0, 0.0)),
    )
    coedges: list[StagedCoedge] = []
    max_gap = 0.0
    _, active_e_labels, _ = _provenance_maps(stage)
    for (edge_idx, cap_sense), (uv_a, uv_b) in zip(cycle, uv_segments, strict=True):
        t0, t1 = stage.edge_ranges[edge_idx]
        curve = stage.curves[stage.edge_curves[edge_idx]]
        src_edge_label = active_e_labels.get(edge_idx, f"cap-edge:{edge_idx}")
        start_uv, end_uv = (uv_a, uv_b) if cap_sense > 0 else (uv_b, uv_a)
        dir_uv = (
            (end_uv[0] - start_uv[0]) / (t1 - t0),
            (end_uv[1] - start_uv[1]) / (t1 - t0),
        )
        orig_uv = (start_uv[0] - t0 * dir_uv[0], start_uv[1] - t0 * dir_uv[1])
        pcurve: AbstractCurve = LineCurve(orig_uv, dir_uv)
        gap = certify_curve_surface_gap_interval(
            curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
        )
        if gap > max_tolerance:
            rec = recover_certified_pcurve_native(
                curve,
                t0,
                t1,
                patch,
                ((0.0, 0.0), (1.0, 1.0)),
                max_healing_tolerance=max_tolerance,
                source_entity=src_edge_label,
            )
            pcurve = rec.pcurve
            gap = certify_curve_surface_gap_interval(
                curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
            )
            if gap > max_tolerance:
                defect = BRepHealingDefect(
                    src_edge_label,
                    "tolerance-exceeded",
                    gap,
                    max_tolerance,
                    f"Coons cap recovered p-curve gap {gap:.3e} exceeds tolerance {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=src_edge_label
                )
        max_gap = max(max_gap, gap)
        coedges.append(
            StagedCoedge(edge_idx, cap_sense, pcurve, src_edge_label, origin="recovered")
        )
    return patch, coedges, max_gap


def _cap_open_boundary_loops(
    stage: CadStage,
    policy: StepHealingPolicy,
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, float]:
    """Synthesize certified planar or Coons B-spline caps for open boundary loops."""
    if not policy.cap_missing_faces:
        return 0, 0.0
    cycles = _find_open_boundary_cycles(stage)
    if not cycles:
        return 0, 0.0

    tol = _effective_healing_tol(stage, policy)
    _, active_e_labels, _ = _provenance_maps(stage)

    # Refuse capping disconnected single planar faces (shattered geometry / unstitched
    # gaps exceeding tolerance) or degenerate 1-edge non-conic loops.
    invalid_defects: list[BRepHealingDefect] = []
    all_open_edges = [edge_idx for _, cycle, _ in cycles for edge_idx, _ in cycle]
    open_mids = {
        e: 0.5
        * (
            stage.vertices[stage.edge_vertices[e][0]]
            + stage.vertices[stage.edge_vertices[e][1]]
        )
        for e in all_open_edges
    }
    for _, cycle, touching_faces in cycles:
        is_single_planar = len(touching_faces) == 1 and isinstance(
            stage.faces[next(iter(touching_faces))].patch, PlanePatch
        )
        is_degen_single = len(cycle) == 1 and not isinstance(
            stage.curves[stage.edge_curves[cycle[0][0]]], (CircleCurve, EllipseCurve)
        )
        if not (is_single_planar or is_degen_single):
            continue
        for edge_idx, _ in cycle:
            src_label = active_e_labels.get(edge_idx, f"edge:{edge_idx}")
            nearest = float("inf")
            for other_e in all_open_edges:
                if other_e == edge_idx:
                    continue
                d = float(np.linalg.norm(open_mids[edge_idx] - open_mids[other_e]))
                if d < nearest:
                    nearest = d
            invalid_defects.append(
                BRepHealingDefect(
                    src_label,
                    "open-edge",
                    nearest,
                    policy.max_healing_tolerance,
                    f"Open edge {src_label} belongs to a disconnected planar face "
                    f"(nearest open-edge gap={nearest:.3e} > max_healing_tolerance="
                    f"{policy.max_healing_tolerance:.3e}); refusing zero-volume pancake cap.",
                )
            )
    if invalid_defects:
        raise BRepHealingFailure(
            f"Refused capping {len(invalid_defects)} disconnected open boundary edge(s) "
            f"exceeding max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
            defects=tuple(invalid_defects),
            entity=invalid_defects[0].source_entity,
            stage=stage,
        )

    capped_count = 0
    max_cap_gap = 0.0

    for cyc_idx, (sh_idx, cycle, touching_faces) in enumerate(cycles):
        loop_src_label = active_e_labels.get(cycle[0][0], f"edge:{cycle[0][0]}")
        sample_pts: list[np.ndarray] = []
        for edge_idx, cap_sense in cycle:
            curve = stage.curves[stage.edge_curves[edge_idx]]
            t0, t1 = stage.edge_ranges[edge_idx]
            ts = np.linspace(t0, t1, 9, dtype=np.float64)
            if cap_sense < 0:
                ts = ts[::-1]
            pts = np.asarray(
                curve.evaluate(jnp.asarray(ts[:-1], dtype=np.float64)), dtype=np.float64
            )
            sample_pts.append(pts)
        cloud = np.concatenate(sample_pts, axis=0)
        centroid = np.mean(cloud, axis=0)
        centered = cloud - centroid[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_axis = vt[0]
        v_axis = vt[1]
        normal = np.cross(u_axis, v_axis)
        n_norm = float(np.linalg.norm(normal))
        if n_norm <= 1.0e-15:
            defect = BRepHealingDefect(
                loop_src_label,
                "cap-unresolved",
                float("inf"),
                tol,
                "Open boundary loop is collinear and has zero area.",
            )
            raise BRepHealingFailure(
                defect.message,
                defects=(defect,),
                entity=defect.source_entity,
                stage=stage,
            )
        normal = normal / n_norm
        v_axis = np.cross(normal, u_axis)

        # Orient candidate plane frame so loop has positive UV signed area.
        uv_cloud = np.stack((centered @ u_axis, centered @ v_axis), axis=1)
        area = 0.5 * float(
            np.sum(
                uv_cloud[:, 0] * np.roll(uv_cloud[:, 1], -1)
                - np.roll(uv_cloud[:, 0], -1) * uv_cloud[:, 1]
            )
        )
        if area < 0.0:
            u_axis, v_axis = v_axis, u_axis
        cand_plane = PlanePatch(centroid, u_axis, v_axis)
        # Continuous interval flatness certification across EVERY boundary edge.
        max_dev = 0.0
        for edge_idx, _ in cycle:
            curve = stage.curves[stage.edge_curves[edge_idx]]
            t0, t1 = stage.edge_ranges[edge_idx]
            dev = certify_curve_plane_gap_interval(
                curve, cand_plane, t0, t1, target_tolerance=tol
            )
            max_dev = max(max_dev, dev)

        cap_label = f"healed-cap-face:{cyc_idx}"
        if max_dev <= tol:
            patch: AbstractSurfacePatch = cand_plane
            cap_coedges: list[StagedCoedge] = []
            for edge_idx, cap_sense in cycle:
                curve = stage.curves[stage.edge_curves[edge_idx]]
                t0, t1 = stage.edge_ranges[edge_idx]
                src_e_label = active_e_labels.get(edge_idx, cap_label)
                pc, edge_gap = _project_curve_to_plane(
                    patch,
                    curve,
                    t0,
                    t1,
                    max_tolerance=tol,
                    source_entity=src_e_label,
                )
                max_cap_gap = max(max_cap_gap, edge_gap)
                cap_coedges.append(
                    StagedCoedge(edge_idx, cap_sense, pc, src_e_label, origin="recovered")
                )
            cap_gap = max(max_dev, max_cap_gap)
        else:
            coons = _build_coons_bspline_cap(stage, cycle, max_tolerance=tol)
            if coons is None:
                defect = BRepHealingDefect(
                    loop_src_label,
                    "cap-unresolved",
                    max_dev,
                    tol,
                    f"Non-planar {len(cycle)}-edge open loop deviates from best plane by "
                    f"{max_dev:.3e} > {tol:.3e}; cannot synthesize certified cap.",
                )
                raise BRepHealingFailure(
                    defect.message,
                    defects=(defect,),
                    entity=defect.source_entity,
                    stage=stage,
                )
            patch, cap_coedges, cap_gap = coons
            max_cap_gap = max(max_cap_gap, cap_gap)

        new_face_idx = stage.face(
            patch,
            [cap_coedges],
            1,
            "cap_face",
            cap_label,
            outer_known=True,
        )
        if sh_idx is not None and 0 <= sh_idx < len(stage.shells):
            faces_list, _ = stage.shells[sh_idx]
            faces_list.append(new_face_idx)
            stage.shell_orientations.setdefault(
                sh_idx, [1] * (len(faces_list) - 1)
            ).append(1)
        else:
            # Append a new shell containing ONLY the connected unshelled faces + new cap
            # so existing shells are never wiped or lumped together.
            shelled = {f for sfaces, _ in stage.shells for f in sfaces}
            edge_to_unshelled: dict[int, list[int]] = defaultdict(list)
            for fi, f_obj in enumerate(stage.faces):
                if fi in shelled:
                    continue
                for lp in f_obj.loops:
                    for co in lp:
                        edge_to_unshelled[co.edge].append(fi)
            comp: set[int] = {fi for fi in touching_faces if fi not in shelled}
            comp.add(new_face_idx)
            q: deque[int] = deque(comp)
            while q:
                cur_f = q.popleft()
                for lp in stage.faces[cur_f].loops:
                    for co in lp:
                        for nb in edge_to_unshelled.get(co.edge, ()):
                            if nb not in comp:
                                comp.add(nb)
                                q.append(nb)
            new_sh_faces = sorted(comp)
            new_sh_idx = len(stage.shells)
            stage.shells.append((new_sh_faces, True))
            stage.shell_orientations[new_sh_idx] = [1] * len(new_sh_faces)
        capped_count += 1
        records.append(
            BRepHealingEntityRecord(
                cap_label,
                f"face:{new_face_idx}",
                "face",
                "face-capped",
                cap_gap,
                f"Synthesized certified {type(patch).__name__} cap over {len(cycle)} open edges.",
            )
        )

    # Re-evaluate closedness of all shells and promote closed shells to solids.
    remaining = _find_open_boundary_cycles(stage)
    open_shells = {sh for sh, _, _ in remaining}
    for sh_idx, (sh_faces, _) in enumerate(stage.shells):
        stage.shells[sh_idx] = (sh_faces, sh_idx not in open_shells)
    if not stage.solids and stage.shells and all(closed for _, closed in stage.shells):
        stage.solids = [[idx] for idx in range(len(stage.shells))]
        stage.assembly_graph = None
    return capped_count, max_cap_gap


# ------------------ Kernel 5: General Curved Multi-Shell & Cavity Orientation


def _sample_face_triangles(
    patch: AbstractSurfacePatch,
    geometry: BRepGeometry,
    face_idx: int,
    face_orient: int,
    /,
    *,
    grid_n: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate one B-Rep face in 3D for orientation/ray-parity or mesh handoff."""
    loops = geometry.face_loops[face_idx]
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    if isinstance(patch, PlanePatch) and len(loops) == 1:
        ring_pts: list[np.ndarray] = []
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            cidx = geometry.edge_curves[edge]
            if cidx < 0:
                continue
            curve = geometry.curves[cidx]
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            n_seg = 1 if isinstance(curve, (LineCurve, ExactLineCurve)) else 12
            ts = np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
            if geometry.coedge_senses[coedge] < 0:
                ts = np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
            pts = np.asarray(
                curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
            )
            ring_pts.append(pts)
        if ring_pts:
            poly3 = np.concatenate(ring_pts, axis=0)
            uv, _ = _plane_frame_uv(patch, poly3)
            tris = _ear_clip_polygon_2d(uv)
            if face_orient < 0 and tris.shape[0] > 0:
                tris = tris[:, ::-1].copy()
            return poly3, tris

    # General curved or multi-loop face: evaluate regular UV grid + point-in-loop mask.
    outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
    hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
    if outer_uv.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    u_min, v_min = float(np.min(outer_uv[:, 0])), float(np.min(outer_uv[:, 1]))
    u_max, v_max = float(np.max(outer_uv[:, 0])), float(np.max(outer_uv[:, 1]))
    us = np.linspace(u_min, u_max, grid_n + 1, dtype=np.float64)
    vs = np.linspace(v_min, v_max, grid_n + 1, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_grid = np.stack((uu.ravel(), vv.ravel()), axis=1)
    pts3 = np.asarray(
        patch.evaluate(jnp.asarray(uv_grid, dtype=np.float64)), dtype=np.float64
    ).reshape((-1, 3))
    tris_list: list[tuple[int, int, int]] = []
    stride = grid_n + 1
    for i in range(grid_n):
        for j in range(grid_n):
            u_mid = 0.5 * (us[i] + us[i + 1])
            v_mid = 0.5 * (vs[j] + vs[j + 1])
            if not _point_in_polygon_2d(u_mid, v_mid, outer_uv):
                continue
            if any(_point_in_polygon_2d(u_mid, v_mid, hole) for hole in hole_uvs):
                continue
            i00 = i * stride + j
            i10 = (i + 1) * stride + j
            i11 = (i + 1) * stride + (j + 1)
            i01 = i * stride + (j + 1)
            if face_orient >= 0:
                tris_list.append((i00, i10, i11))
                tris_list.append((i00, i11, i01))
            else:
                tris_list.append((i00, i11, i10))
                tris_list.append((i00, i01, i11))
    if not tris_list:
        # Fallback: ear-clip outer UV polygon directly on the surface.
        pts_poly = np.asarray(
            patch.evaluate(jnp.asarray(outer_uv, dtype=np.float64)), dtype=np.float64
        ).reshape((-1, 3))
        tris = _ear_clip_polygon_2d(outer_uv)
        if face_orient < 0 and tris.shape[0] > 0:
            tris = tris[:, ::-1].copy()
        return pts_poly, tris
    return pts3, np.asarray(tris_list, dtype=np.int32)


def _loop_uv_polyline(
    geometry: BRepGeometry, loop: Sequence[int], ranges: np.ndarray, /
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for coedge in loop:
        edge = geometry.coedge_edges[coedge]
        t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
        pcurve = geometry.pcurves[coedge]
        n_seg = 1 if isinstance(pcurve, (LineCurve, ExactLineCurve)) else 12
        ts = (
            np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
            if geometry.coedge_senses[coedge] > 0
            else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
        )
        uv = np.asarray(
            pcurve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
        ).reshape((-1, 2))
        chunks.append(uv)
    return (
        np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.float64)
    )


def _point_in_polygon_2d(x: float, y: float, poly: np.ndarray, /) -> bool:
    n = poly.shape[0]
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _ear_clip_polygon_2d(poly: np.ndarray, /) -> np.ndarray:
    """Ear-clipping triangulation of a simple 2D polygon."""
    n = poly.shape[0]
    if n < 3:
        return np.zeros((0, 3), dtype=np.int32)
    area = 0.5 * float(
        np.sum(
            poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]
        )
    )
    order = list(range(n)) if area >= 0.0 else list(reversed(range(n)))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    max_iters = n * n + 8
    while len(order) > 3 and guard < max_iters:
        guard += 1
        clipped = False
        m = len(order)
        for k in range(m):
            i_prev = order[(k - 1) % m]
            i_curr = order[k]
            i_next = order[(k + 1) % m]
            a, b, c = poly[i_prev], poly[i_curr], poly[i_next]
            cross = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1.0e-15:
                continue
            has_inside = False
            for other in order:
                if other in (i_prev, i_curr, i_next):
                    continue
                p = poly[other]
                c1 = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                c2 = float((c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]))
                c3 = float((a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]))
                if c1 >= -1.0e-12 and c2 >= -1.0e-12 and c3 >= -1.0e-12:
                    has_inside = True
                    break
            if not has_inside:
                tris.append((i_prev, i_curr, i_next))
                order.pop(k)
                clipped = True
                break
        if not clipped:
            break
    if len(order) >= 3:
        for k in range(1, len(order) - 1):
            tris.append((order[0], order[k], order[k + 1]))
    arr = np.asarray(tris, dtype=np.int32)
    if area < 0.0 and arr.shape[0] > 0:
        arr = arr[:, ::-1].copy()
    return arr


def _ray_triangle_hits(
    origin: np.ndarray,
    direction: np.ndarray,
    vertices: np.ndarray,
    triangles: np.ndarray,
    /,
) -> int:
    """Count Möller–Trumbore forward ray intersections for nesting parity."""
    if triangles.shape[0] == 0:
        return 0
    v0 = vertices[triangles[:, 0]]
    v1 = vertices[triangles[:, 1]]
    v2 = vertices[triangles[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1.0e-15
    if not np.any(valid):
        return 0
    inv_a = np.zeros_like(a)
    inv_a[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = inv_a * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv_a * np.einsum("ij,j->i", q, direction)
    t = inv_a * np.einsum("ij,ij->i", e2, q)
    hits = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1.0e-12)
    return int(np.sum(hits))


def _shell_signed_volume_quadrature(
    model: BRepModel,
    shell_idx: int,
    shell_orientations: Sequence[int],
    /,
) -> float:
    """Divergence-theorem signed volume of a general curved/planar shell."""
    geometry = model.geometry
    faces = geometry.shell_faces[shell_idx]
    bounds = np.asarray(model.parameter_bounds, dtype=np.float64)
    model_orients = np.asarray(model.orientation, dtype=np.float64)
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    ref = np.mean(np.asarray(geometry.vertex_points, dtype=np.float64), axis=0)
    total_vol = 0.0

    for face_idx, sh_sign in zip(faces, shell_orientations, strict=True):
        eff = 1 if (int(model_orients[face_idx]) * int(sh_sign)) >= 0 else -1
        patch = model.patches[face_idx]
        if isinstance(patch, PlanePatch):
            pts, tris = _sample_face_triangles(patch, geometry, face_idx, eff)
            if tris.shape[0] > 0:
                a = pts[tris[:, 0]] - ref[None, :]
                b = pts[tris[:, 1]] - ref[None, :]
                c = pts[tris[:, 2]] - ref[None, :]
                total_vol += float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c)))) / 6.0
            continue
        # Curved surface: 6x6 composite 4-point Gauss-Legendre flux over trimmed domain
        # using analytical/AD surface tangents when available.
        loops = geometry.face_loops[face_idx]
        outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
        hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
        u0, v0 = float(bounds[face_idx, 0, 0]), float(bounds[face_idx, 0, 1])
        u1, v1 = float(bounds[face_idx, 1, 0]), float(bounds[face_idx, 1, 1])
        n_sub = 6
        hu = (u1 - u0) / n_sub
        hv = (v1 - v0) / n_sub
        u_pts = (
            u0 + (np.arange(n_sub, dtype=np.float64)[:, None] + _GL4_NODES[None, :]) * hu
        ).ravel()
        v_pts = (
            v0 + (np.arange(n_sub, dtype=np.float64)[:, None] + _GL4_NODES[None, :]) * hv
        ).ravel()
        u_w = np.tile(_GL4_WEIGHTS * hu, n_sub)
        v_w = np.tile(_GL4_WEIGHTS * hv, n_sub)
        uu, vv = np.meshgrid(u_pts, v_pts, indexing="ij")
        ww = (u_w[:, None] * v_w[None, :]).ravel()
        uv_all = np.stack((uu.ravel(), vv.ravel()), axis=1)
        if len(loops) > 1 or not _is_axis_aligned_rect(outer_uv, u0, u1, v0, v1):
            mask = np.asarray(
                [
                    _point_in_polygon_2d(float(uv[0]), float(uv[1]), outer_uv)
                    and not any(
                        _point_in_polygon_2d(float(uv[0]), float(uv[1]), h)
                        for h in hole_uvs
                    )
                    for uv in uv_all
                ],
                dtype=np.bool_,
            )
            uv_all = uv_all[mask]
            ww = ww[mask]
        if uv_all.shape[0] == 0:
            continue
        uv_jnp = jnp.asarray(uv_all, dtype=np.float64)
        pts = np.asarray(patch.evaluate(uv_jnp), dtype=np.float64).reshape((-1, 3))
        try:
            diff_arr = np.asarray(
                surface_differential(patch, uv_jnp), dtype=np.float64
            ).reshape((-1, 3, 2))
            d_du = diff_arr[:, :, 0]
            d_dv = diff_arr[:, :, 1]
        except (NotImplementedError, TypeError, ValueError):
            eps_u = max(1.0e-7, 1.0e-6 * abs(u1 - u0))
            eps_v = max(1.0e-7, 1.0e-6 * abs(v1 - v0))
            u_plus = np.column_stack((np.minimum(uv_all[:, 0] + eps_u, u1), uv_all[:, 1]))
            u_minus = np.column_stack(
                (np.maximum(uv_all[:, 0] - eps_u, u0), uv_all[:, 1])
            )
            v_plus = np.column_stack((uv_all[:, 0], np.minimum(uv_all[:, 1] + eps_v, v1)))
            v_minus = np.column_stack(
                (uv_all[:, 0], np.maximum(uv_all[:, 1] - eps_v, v0))
            )
            du_step = np.maximum(u_plus[:, 0] - u_minus[:, 0], 1.0e-15)[:, None]
            dv_step = np.maximum(v_plus[:, 1] - v_minus[:, 1], 1.0e-15)[:, None]
            d_du = (
                np.asarray(
                    patch.evaluate(jnp.asarray(u_plus, dtype=np.float64)),
                    dtype=np.float64,
                )
                - np.asarray(
                    patch.evaluate(jnp.asarray(u_minus, dtype=np.float64)),
                    dtype=np.float64,
                )
            ) / du_step
            d_dv = (
                np.asarray(
                    patch.evaluate(jnp.asarray(v_plus, dtype=np.float64)),
                    dtype=np.float64,
                )
                - np.asarray(
                    patch.evaluate(jnp.asarray(v_minus, dtype=np.float64)),
                    dtype=np.float64,
                )
            ) / dv_step
        cross_n = np.cross(d_du, d_dv)
        face_flux = float(np.sum(ww * np.einsum("ij,ij->i", pts - ref[None, :], cross_n)))
        total_vol += (float(eff) / 3.0) * face_flux
    return total_vol


def _is_axis_aligned_rect(
    poly: np.ndarray, u0: float, u1: float, v0: float, v1: float, /
) -> bool:
    if poly.shape[0] != 4:
        return False
    tol = 1.0e-7 * max(1.0, abs(u1 - u0), abs(v1 - v0))
    return bool(
        np.all((np.abs(poly[:, 0] - u0) <= tol) | (np.abs(poly[:, 0] - u1) <= tol))
        and np.all((np.abs(poly[:, 1] - v0) <= tol) | (np.abs(poly[:, 1] - v1) <= tol))
    )


def _shell_volume_sign_general(
    model: BRepModel,
    shell_idx: int,
    shell_orientations: Sequence[int],
    /,
) -> int:
    """Compute signed volume sign using exact ``brep_shell_volume_sign`` with curved fallback."""
    faces = model.geometry.shell_faces[shell_idx]
    has_bspline = any(
        isinstance(_unwrap_surface_base(model.patches[fi]), BSplineSurfacePatch)
        for fi in faces
    )
    if (
        not has_bspline
        and tuple(shell_orientations) == model.geometry.shell_orientations[shell_idx]
    ):
        try:
            sign = brep_shell_volume_sign(model, shell_idx)
            if sign in (-1, 1):
                return sign
        except (BRepMeasureRefusal, NotImplementedError, ValueError):
            pass
    vol = _shell_signed_volume_quadrature(model, shell_idx, shell_orientations)
    if abs(vol) > 1.0e-12:
        return 1 if vol > 0.0 else -1
    if tuple(shell_orientations) == model.geometry.shell_orientations[shell_idx]:
        try:
            sign = brep_shell_volume_sign(model, shell_idx)
            if sign in (-1, 1):
                return sign
        except (BRepMeasureRefusal, NotImplementedError, ValueError):
            pass
    if abs(vol) <= 1.0e-15:
        return 0
    return 1 if vol > 0.0 else -1


def _point_to_segments_min_distance(pt: np.ndarray, segs: np.ndarray, /) -> float:
    """Minimum Euclidean distance from ``pt`` to 3D line segments ``(M, 2, 3)``."""
    if segs.shape[0] == 0:
        return float("inf")
    a = segs[:, 0, :]
    ab = segs[:, 1, :] - a
    ab_sq = np.einsum("ij,ij->i", ab, ab)
    ap = pt[None, :] - a
    denom = np.where(ab_sq > 0.0, ab_sq, 1.0)
    proj = np.clip(np.einsum("ij,ij->i", ap, ab) / denom, 0.0, 1.0)
    proj = np.where(ab_sq > 0.0, proj, 0.0)
    closest = a + proj[:, None] * ab
    dists = np.linalg.norm(pt[None, :] - closest, axis=1)
    return float(np.min(dists))


def _sample_face_interior_triangles_and_boundary(
    patch: AbstractSurfacePatch,
    geometry: BRepGeometry,
    face_idx: int,
    face_orient: int,
    /,
    *,
    grid_n: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Sample interior triangles and 3D boundary segments without protruding past trim loops.

    Returns ``(verts, tris, boundary_segs, is_exact_planar, chord_margin)``.
    """
    loops = geometry.face_loops[face_idx]
    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    if isinstance(patch, PlanePatch) and len(loops) == 1:
        ring_pts: list[np.ndarray] = []
        all_lines = True
        for coedge in loops[0]:
            edge = geometry.coedge_edges[coedge]
            cidx = geometry.edge_curves[edge]
            if cidx < 0:
                continue
            curve = geometry.curves[cidx]
            is_line = isinstance(curve, (LineCurve, ExactLineCurve))
            all_lines = all_lines and is_line
            t0, t1 = float(ranges[edge, 0]), float(ranges[edge, 1])
            n_seg = 1 if is_line else 12
            ts = (
                np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
                if geometry.coedge_senses[coedge] > 0
                else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
            )
            pts = np.asarray(
                curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
            )
            ring_pts.append(pts)
        if ring_pts:
            poly3 = np.concatenate(ring_pts, axis=0)
            uv, _ = _plane_frame_uv(patch, poly3)
            tris = _ear_clip_polygon_2d(uv)
            if face_orient < 0 and tris.shape[0] > 0:
                tris = tris[:, ::-1].copy()
            bnd = np.stack((poly3, np.roll(poly3, -1, axis=0)), axis=1)
            seg_max = (
                float(np.max(np.linalg.norm(bnd[:, 1] - bnd[:, 0], axis=1)))
                if bnd.shape[0] > 0
                else 0.0
            )
            return poly3, tris, bnd, all_lines, 0.0 if all_lines else 0.05 * seg_max

    outer_uv = _loop_uv_polyline(geometry, loops[0], ranges)
    hole_uvs = [_loop_uv_polyline(geometry, loop, ranges) for loop in loops[1:]]
    if outer_uv.shape[0] < 3:
        empty_p = np.zeros((0, 3), dtype=np.float64)
        empty_t = np.zeros((0, 3), dtype=np.int32)
        empty_b = np.zeros((0, 2, 3), dtype=np.float64)
        return empty_p, empty_t, empty_b, False, 0.0
    bnd_chunks: list[np.ndarray] = []
    for uv_loop in (outer_uv, *hole_uvs):
        if uv_loop.shape[0] >= 2:
            p3 = np.asarray(
                patch.evaluate(jnp.asarray(uv_loop, dtype=np.float64)), dtype=np.float64
            ).reshape((-1, 3))
            bnd_chunks.append(np.stack((p3, np.roll(p3, -1, axis=0)), axis=1))
    bnd_segs = (
        np.concatenate(bnd_chunks, axis=0)
        if bnd_chunks
        else np.zeros((0, 2, 3), dtype=np.float64)
    )
    u_min, v_min = float(np.min(outer_uv[:, 0])), float(np.min(outer_uv[:, 1]))
    u_max, v_max = float(np.max(outer_uv[:, 0])), float(np.max(outer_uv[:, 1]))
    us = np.linspace(u_min, u_max, grid_n + 1, dtype=np.float64)
    vs = np.linspace(v_min, v_max, grid_n + 1, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv_grid = np.stack((uu.ravel(), vv.ravel()), axis=1)
    inside_corner = np.asarray(
        [
            _point_in_polygon_2d(float(uv[0]), float(uv[1]), outer_uv)
            and not any(
                _point_in_polygon_2d(float(uv[0]), float(uv[1]), hole)
                for hole in hole_uvs
            )
            for uv in uv_grid
        ],
        dtype=np.bool_,
    ).reshape((grid_n + 1, grid_n + 1))
    pts3 = np.asarray(
        patch.evaluate(jnp.asarray(uv_grid, dtype=np.float64)), dtype=np.float64
    ).reshape((-1, 3))
    tris_list: list[tuple[int, int, int]] = []
    stride = grid_n + 1
    max_diag = 0.0
    for i in range(grid_n):
        for j in range(grid_n):
            if not (
                inside_corner[i, j]
                and inside_corner[i + 1, j]
                and inside_corner[i + 1, j + 1]
                and inside_corner[i, j + 1]
            ):
                continue
            u_mid = 0.5 * (us[i] + us[i + 1])
            v_mid = 0.5 * (vs[j] + vs[j + 1])
            if not _point_in_polygon_2d(u_mid, v_mid, outer_uv) or any(
                _point_in_polygon_2d(u_mid, v_mid, hole) for hole in hole_uvs
            ):
                continue
            i00 = i * stride + j
            i10 = (i + 1) * stride + j
            i11 = (i + 1) * stride + (j + 1)
            i01 = i * stride + (j + 1)
            diag = float(np.linalg.norm(pts3[i11] - pts3[i00]))
            if diag > max_diag:
                max_diag = diag
            if face_orient >= 0:
                tris_list.append((i00, i10, i11))
                tris_list.append((i00, i11, i01))
            else:
                tris_list.append((i00, i11, i10))
                tris_list.append((i00, i01, i11))
    if not tris_list:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int32),
            bnd_segs,
            isinstance(patch, PlanePatch),
            0.0,
        )
    chord_margin = 0.0 if isinstance(patch, PlanePatch) else 0.1 * max_diag
    return (
        pts3,
        np.asarray(tris_list, dtype=np.int32),
        bnd_segs,
        isinstance(patch, PlanePatch),
        chord_margin,
    )


def _triangles_strictly_cross(
    verts_a: np.ndarray,
    tris_a: np.ndarray,
    bnd_a: np.ndarray,
    verts_b: np.ndarray,
    tris_b: np.ndarray,
    bnd_b: np.ndarray,
    coord_tol: float,
    interior_margin: float,
    require_away_from_a_boundary: bool,
    /,
) -> bool:
    """Detect whether any segment of ``tris_a`` pierces the strict interior of face ``b``."""
    if tris_a.shape[0] == 0 or tris_b.shape[0] == 0:
        return False
    eps = 1.0e-7
    v0 = verts_b[tris_b[:, 0]]
    v1 = verts_b[tris_b[:, 1]]
    v2 = verts_b[tris_b[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    tri_b_min = np.minimum(np.minimum(v0, v1), v2) - coord_tol
    tri_b_max = np.maximum(np.maximum(v0, v1), v2) + coord_tol

    for tri in tris_a:
        p_tri = verts_a[tri]
        t_min = np.min(p_tri, axis=0)
        t_max = np.max(p_tri, axis=0)
        cand_mask = np.all(tri_b_max >= t_min[None, :], axis=1) & np.all(
            tri_b_min <= t_max[None, :], axis=1
        )
        if not np.any(cand_mask):
            continue
        c_v0 = v0[cand_mask]
        c_e1 = e1[cand_mask]
        c_e2 = e2[cand_mask]
        for ia, ib in ((0, 1), (1, 2), (2, 0)):
            orig = p_tri[ia]
            seg = p_tri[ib] - orig
            seg_len = float(np.linalg.norm(seg))
            if seg_len <= coord_tol:
                continue
            h = np.cross(seg[None, :], c_e2)
            det = np.einsum("ij,ij->i", c_e1, h)
            valid = np.abs(det) > 1.0e-12 * seg_len
            if not np.any(valid):
                continue
            inv_det = np.zeros_like(det)
            inv_det[valid] = 1.0 / det[valid]
            s = orig[None, :] - c_v0
            u = inv_det * np.einsum("ij,ij->i", s, h)
            q = np.cross(s, c_e1)
            v = inv_det * np.einsum("ij,j->i", q, seg)
            t = inv_det * np.einsum("ij,ij->i", c_e2, q)
            # Allow crossings on internal triangulation diagonals of face b; exclude true
            # boundary coincidences below via distance to actual face boundary loops.
            hits = (
                valid
                & (u >= -eps)
                & (v >= -eps)
                & (u + v <= 1.0 + eps)
                & (t > eps)
                & (t < 1.0 - eps)
            )
            if np.any(hits):
                hit_pts = orig[None, :] + t[hits, None] * seg[None, :]
                for hp in hit_pts:
                    if (
                        float(np.linalg.norm(hp - p_tri[ia])) <= coord_tol
                        or float(np.linalg.norm(hp - p_tri[ib])) <= coord_tol
                    ):
                        continue
                    if _point_to_segments_min_distance(hp, bnd_b) <= interior_margin:
                        continue
                    if (
                        require_away_from_a_boundary
                        and _point_to_segments_min_distance(hp, bnd_a) <= interior_margin
                    ):
                        continue
                    return True
    return False


def _audit_model_shells_and_self_intersection(
    model: BRepModel,
    policy: StepHealingPolicy,
    shell_labels: Sequence[str],
    face_labels: Sequence[str],
    originally_closed_shells: bool,
    /,
) -> None:
    """Refuse non-manifold edges, unexpected open shells, and strict self-intersections."""
    geometry = model.geometry
    n_faces = len(model.patches)
    if n_faces == 0:
        return
    solid_shell_set = {sh for solid in geometry.solid_shells for sh in solid}
    require_closed_all = (
        policy.stitch_gapped_topology
        or policy.cap_missing_faces
        or originally_closed_shells
    )

    # 1. Manifoldness & closedness audit on every shell (and across all faces if unshelled).
    shell_groups: list[tuple[int, tuple[int, ...]]] = (
        [(sh_idx, faces) for sh_idx, faces in enumerate(geometry.shell_faces)]
        if geometry.shell_faces
        else [(-1, tuple(range(n_faces)))]
    )
    for sh_idx, faces in shell_groups:
        edge_inc: dict[int, int] = defaultdict(int)
        for fi in faces:
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] < 0:
                        continue
                    edge_inc[edge] += 1
        sh_label = (
            shell_labels[sh_idx]
            if 0 <= sh_idx < len(shell_labels)
            else (
                face_labels[faces[0]]
                if faces and faces[0] < len(face_labels)
                else f"shell:{sh_idx}"
            )
        )
        non_manifold = [e for e, cnt in sorted(edge_inc.items()) if cnt >= 3]
        if non_manifold:
            defect = BRepHealingDefect(
                sh_label,
                "irrecoverable-topology",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} contains {len(non_manifold)} non-manifold edge(s) with >=3 incident coedges.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)
        open_edges = [e for e, cnt in sorted(edge_inc.items()) if cnt == 1]
        if open_edges and (sh_idx in solid_shell_set or require_closed_all):
            defect = BRepHealingDefect(
                sh_label,
                "open-edge",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} is not watertight ({len(open_edges)} open boundary edge(s)).",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)

    # 2. Strict interior face-face self-intersection audit across faces.
    model_orients = np.asarray(model.orientation, dtype=np.float64)
    coord_tol = max(1.0e-7 * max(1.0, float(model.report.curve_surface_scale)), 1.0e-9)
    face_edges: list[set[int]] = []
    face_meshes: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float]
    ] = []
    for fi in range(n_faces):
        f_edges: set[int] = set()
        for loop in geometry.face_loops[fi]:
            for coedge in loop:
                f_edges.add(geometry.coedge_edges[coedge])
        face_edges.append(f_edges)
        eff = 1 if int(model_orients[fi]) >= 0 else -1
        pts, tris, bnd, is_exact_planar, chord_margin = (
            _sample_face_interior_triangles_and_boundary(
                model.patches[fi], geometry, fi, eff, grid_n=6
            )
        )
        if pts.shape[0] > 0 and tris.shape[0] > 0:
            face_meshes.append(
                (
                    pts,
                    tris,
                    bnd,
                    np.min(pts, axis=0),
                    np.max(pts, axis=0),
                    is_exact_planar,
                    chord_margin,
                )
            )
        else:
            empty_p = np.zeros((0, 3), dtype=np.float64)
            empty_t = np.zeros((0, 3), dtype=np.int32)
            face_meshes.append(
                (
                    empty_p,
                    empty_t,
                    bnd,
                    np.zeros(3),
                    np.zeros(3),
                    is_exact_planar,
                    chord_margin,
                )
            )

    for fa in range(n_faces):
        pts_a, tris_a, bnd_a, min_a, max_a, exact_a, margin_a = face_meshes[fa]
        if tris_a.shape[0] == 0:
            continue
        for fb in range(fa + 1, n_faces):
            pts_b, tris_b, bnd_b, min_b, max_b, exact_b, margin_b = face_meshes[fb]
            if tris_b.shape[0] == 0:
                continue
            if np.any(max_a < min_b - coord_tol) or np.any(max_b < min_a - coord_tol):
                continue
            both_exact_planar = exact_a and exact_b
            if not both_exact_planar and not face_edges[fa].isdisjoint(face_edges[fb]):
                continue
            pair_margin = max(coord_tol, margin_a, margin_b)
            if _triangles_strictly_cross(
                pts_a,
                tris_a,
                bnd_a,
                pts_b,
                tris_b,
                bnd_b,
                coord_tol,
                pair_margin,
                not both_exact_planar,
            ) or _triangles_strictly_cross(
                pts_b,
                tris_b,
                bnd_b,
                pts_a,
                tris_a,
                bnd_a,
                coord_tol,
                pair_margin,
                not both_exact_planar,
            ):
                fa_label = face_labels[fa] if fa < len(face_labels) else f"face:{fa}"
                fb_label = face_labels[fb] if fb < len(face_labels) else f"face:{fb}"
                defect = BRepHealingDefect(
                    fa_label,
                    "irrecoverable-topology",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Self-intersecting shell detected between {fa_label} and {fb_label}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=fa_label
                )


def _orient_general_shells_on_model(
    model: BRepModel,
    policy: StepHealingPolicy,
    shell_labels: Sequence[str],
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[BRepModel, int]:
    """Coorient faces by manifold edge-BFS and orient curved multi-shells & cavities."""
    if not (policy.orient_general_shells or policy.reverse_inverted_shells):
        return model, 0
    geometry = model.geometry
    n_shells = len(geometry.shell_faces)
    if n_shells == 0:
        return model, 0

    model_orients = np.asarray(model.orientation, dtype=np.float64)
    new_shell_orients: list[list[int]] = [
        list(orients) for orients in geometry.shell_orientations
    ]
    changed = False
    shells_flipped = 0

    # Step 1: Intra-shell manifold edge-BFS coorientation with Möbius parity conflict check.
    shell_closed: list[bool] = []
    for sh_idx in range(n_shells):
        faces = geometry.shell_faces[sh_idx]
        orients = new_shell_orients[sh_idx]
        edge_inc: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for pos, fi in enumerate(faces):
            f_sign = 1 if int(model_orients[fi]) >= 0 else -1
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] < 0:
                        continue
                    edge_inc[edge].append(
                        (pos, orients[pos] * f_sign * geometry.coedge_senses[coedge])
                    )
        sh_label = (
            shell_labels[sh_idx] if sh_idx < len(shell_labels) else f"shell:{sh_idx}"
        )
        if any(len(v) >= 3 for v in edge_inc.values()):
            defect = BRepHealingDefect(
                sh_label,
                "shell-orientation-unresolved",
                float("inf"),
                policy.max_healing_tolerance,
                f"Shell {sh_label} contains non-manifold edges and cannot be oriented.",
            )
            raise BRepHealingFailure(defect.message, defects=(defect,), entity=sh_label)
        is_closed = bool(edge_inc) and all(len(v) == 2 for v in edge_inc.values())
        shell_closed.append(is_closed)
        if not policy.orient_general_shells or not faces:
            continue
        adj: list[list[tuple[int, int]]] = [[] for _ in range(len(faces))]
        for uses in edge_inc.values():
            if len(uses) == 2 and uses[0][0] != uses[1][0]:
                p0, s0 = uses[0]
                p1, s1 = uses[1]
                rel = 1 if s0 != s1 else -1
                adj[p0].append((p1, rel))
                adj[p1].append((p0, rel))
            elif len(uses) == 2 and uses[0][0] == uses[1][0] and uses[0][1] == uses[1][1]:
                defect = BRepHealingDefect(
                    sh_label,
                    "shell-orientation-unresolved",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Shell {sh_label} has a non-orientable same-sense self-seam.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=sh_label
                )
        marks = [0] * len(faces)
        for seed in range(len(faces)):
            if marks[seed] != 0:
                continue
            marks[seed] = 1
            queue: deque[int] = deque([seed])
            comp_nodes: list[int] = []
            while queue:
                cur = queue.popleft()
                comp_nodes.append(cur)
                for nb, rel in adj[cur]:
                    expected = marks[cur] * rel
                    if marks[nb] == 0:
                        marks[nb] = expected
                        queue.append(nb)
                    elif marks[nb] != expected:
                        defect = BRepHealingDefect(
                            sh_label,
                            "shell-orientation-unresolved",
                            float("inf"),
                            policy.max_healing_tolerance,
                            f"Shell {sh_label} is non-orientable (Möbius orientation parity conflict).",
                        )
                        raise BRepHealingFailure(
                            defect.message, defects=(defect,), entity=sh_label
                        )
            pos_count = sum(1 for node in comp_nodes if marks[node] > 0)
            neg_count = len(comp_nodes) - pos_count
            majority = 1 if pos_count >= neg_count else -1
            for node in comp_nodes:
                if marks[node] != majority:
                    orients[node] = -orients[node]
                    changed = True

    # Step 2: Signed volumes & multi-sample nesting parity across all closed shells.
    vol_signs: list[int] = [0] * n_shells
    for sh_idx in range(n_shells):
        if shell_closed[sh_idx]:
            vol_signs[sh_idx] = _shell_volume_sign_general(
                model, sh_idx, new_shell_orients[sh_idx]
            )
            if vol_signs[sh_idx] == 0:
                sh_label = (
                    shell_labels[sh_idx]
                    if sh_idx < len(shell_labels)
                    else f"shell:{sh_idx}"
                )
                defect = BRepHealingDefect(
                    sh_label,
                    "shell-orientation-unresolved",
                    float("inf"),
                    policy.max_healing_tolerance,
                    f"Closed shell {sh_label} has zero or indeterminate signed volume.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=sh_label
                )

    depths = [0] * n_shells
    containers: dict[int, list[int]] = defaultdict(list)
    if n_shells >= 2:
        shell_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        shell_sample_sets: list[list[np.ndarray]] = []
        for sh_idx in range(n_shells):
            verts_list: list[np.ndarray] = []
            tris_list: list[np.ndarray] = []
            offset = 0
            for fi, sh_s in zip(
                geometry.shell_faces[sh_idx], new_shell_orients[sh_idx], strict=True
            ):
                eff = 1 if (int(model_orients[fi]) * sh_s) >= 0 else -1
                f_pts, f_tris = _sample_face_triangles(
                    model.patches[fi], geometry, fi, eff, grid_n=8
                )
                if f_pts.shape[0] > 0 and f_tris.shape[0] > 0:
                    verts_list.append(f_pts)
                    tris_list.append(f_tris + offset)
                    offset += f_pts.shape[0]
            if verts_list and tris_list:
                s_pts = np.concatenate(verts_list, axis=0)
                s_tris = np.concatenate(tris_list, axis=0)
                bmin = np.min(s_pts, axis=0)
                bmax = np.max(s_pts, axis=0)
                m = s_tris.shape[0]
                picks = sorted({0, m // 4, m // 2, (3 * m) // 4, m - 1})
                samples = [
                    (s_pts[s_tris[k, 0]] + s_pts[s_tris[k, 1]] + s_pts[s_tris[k, 2]])
                    / 3.0
                    for k in picks
                ]
                shell_meshes.append((s_pts, s_tris, bmin, bmax))
                shell_sample_sets.append(samples)
            else:
                empty_p = np.zeros((0, 3), dtype=np.float64)
                empty_t = np.zeros((0, 3), dtype=np.int32)
                shell_meshes.append((empty_p, empty_t, np.zeros(3), np.zeros(3)))
                shell_sample_sets.append([])

        for i in range(n_shells):
            if not shell_closed[i] or not shell_sample_sets[i]:
                continue
            _, _, bmin_i, bmax_i = shell_meshes[i]
            for j in range(n_shells):
                if i == j or not shell_closed[j]:
                    continue
                pts_j, tris_j, bmin_j, bmax_j = shell_meshes[j]
                if tris_j.shape[0] == 0:
                    continue
                margin = 1.0e-7 * max(1.0, float(np.linalg.norm(bmax_j - bmin_j)))
                if np.any(bmin_i < bmin_j - margin) or np.any(bmax_i > bmax_j + margin):
                    continue
                inside_samples = 0
                outside_samples = 0
                for p_i in shell_sample_sets[i]:
                    votes = 0
                    for raw_dir in _PROBE_RAY_DIRECTIONS:
                        d = np.asarray(raw_dir, dtype=np.float64)
                        d = d / float(np.linalg.norm(d))
                        if _ray_triangle_hits(p_i, d, pts_j, tris_j) % 2 == 1:
                            votes += 1
                    if votes >= 2:
                        inside_samples += 1
                    else:
                        outside_samples += 1
                if inside_samples > 0 and outside_samples > 0:
                    sh_label = shell_labels[i] if i < len(shell_labels) else f"shell:{i}"
                    defect = BRepHealingDefect(
                        sh_label,
                        "irrecoverable-topology",
                        float("inf"),
                        policy.max_healing_tolerance,
                        f"Shell {sh_label} partially intersects shell:{j}; nesting parity is inconsistent.",
                    )
                    raise BRepHealingFailure(
                        defect.message, defects=(defect,), entity=sh_label
                    )
                if inside_samples == len(shell_sample_sets[i]):
                    depths[i] += 1
                    containers[i].append(j)

    # Flip shells whose volume sign disagrees with nesting parity (even=outer +1, odd=cavity -1).
    for sh_idx in range(n_shells):
        if not shell_closed[sh_idx]:
            continue
        expected_sign = 1 if depths[sh_idx] % 2 == 0 else -1
        if vol_signs[sh_idx] != expected_sign:
            new_shell_orients[sh_idx] = [-s for s in new_shell_orients[sh_idx]]
            shells_flipped += 1
            changed = True
            label = (
                shell_labels[sh_idx] if sh_idx < len(shell_labels) else f"shell:{sh_idx}"
            )
            records.append(
                BRepHealingEntityRecord(
                    label,
                    f"shell:{sh_idx}",
                    "shell",
                    "shell-oriented",
                    0.0,
                    f"Flipped shell orientation (nesting depth={depths[sh_idx]}, "
                    f"expected_sign={expected_sign}).",
                )
            )

    new_solid_shells = geometry.solid_shells
    if policy.orient_general_shells and n_shells >= 2 and all(shell_closed):
        outer_shells = [s for s in range(n_shells) if depths[s] % 2 == 0]
        grouped: dict[int, list[int]] = {outer: [outer] for outer in outer_shells}
        for sh_idx in range(n_shells):
            if depths[sh_idx] % 2 == 1:
                parents = [
                    p for p in containers[sh_idx] if depths[p] == depths[sh_idx] - 1
                ]
                if len(parents) == 1 and parents[0] in grouped:
                    grouped[parents[0]].append(sh_idx)
        proposed_solids = tuple(tuple(grouped[o]) for o in outer_shells)
        if (
            proposed_solids != geometry.solid_shells
            and sum(len(g) for g in proposed_solids) == n_shells
        ):
            new_solid_shells = proposed_solids
            changed = True

    if not changed:
        return model, 0

    new_geometry = BRepGeometry(
        vertex_points=geometry.vertex_points,
        vertex_exact_points=geometry.vertex_exact_points,
        vertex_roots=geometry.vertex_roots,
        edge_endpoint_roots=geometry.edge_endpoint_roots,
        coedge_endpoint_roots=geometry.coedge_endpoint_roots,
        edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
        edge_face_gap_bounds=geometry.edge_face_gap_bounds,
        curves=geometry.curves,
        edge_curves=geometry.edge_curves,
        edge_ranges=geometry.edge_ranges,
        edge_vertices=geometry.edge_vertices,
        pcurves=geometry.pcurves,
        coedge_edges=geometry.coedge_edges,
        coedge_senses=geometry.coedge_senses,
        face_loops=geometry.face_loops,
        shell_faces=geometry.shell_faces,
        shell_orientations=tuple(tuple(row) for row in new_shell_orients),
        solid_shells=new_solid_shells,
        assembly_graph=(
            geometry.assembly_graph
            if len(new_solid_shells) == len(geometry.solid_shells)
            else None
        ),
    )
    tessellation = (
        None
        if model.tessellation is None
        else BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    )
    rebuilt, _ = _assemble_healed_model(
        new_geometry,
        model.patches,
        np.asarray(model.parameter_bounds, dtype=np.float64),
        np.asarray(model.orientation, dtype=np.float64),
        model.physical_tags,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=model.report.import_policy_id,
        curve_surface_tolerance=model.report.curve_surface_tolerance,
        curve_surface_scale=model.report.curve_surface_scale,
        tessellation=tessellation,
        max_healing_tolerance=(
            policy.max_healing_tolerance
            if policy.max_healing_tolerance > 0.0
            else model.report.curve_surface_tolerance
        ),
    )
    return rebuilt, shells_flipped


# ----------------------------- Certified Healed B-Rep Assembly


def _assemble_healed_model(
    geometry: BRepGeometry,
    patches: tuple[AbstractSurfacePatch, ...],
    parameter_bounds: np.ndarray,
    orientation: np.ndarray,
    physical_tags: tuple[str, ...],
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    curve_surface_tolerance: float,
    curve_surface_scale: float,
    tessellation: BRepTessellationPolicy | None,
    max_healing_tolerance: float,
) -> tuple[BRepModel, float]:
    """Publish a healed B-Rep model, verifying every coedge's ACTUAL stored p-curve."""
    # Always attempt standard exact/rational assembly first (full _validate_model_source_bindings).
    try:
        model = assemble_brep_model(
            geometry,
            patches,
            parameter_bounds,
            orientation,
            physical_tags,
            coordinate_contract=coordinate_contract,
            source_id=source_id,
            source_format=source_format,
            source_digest=source_digest,
            import_policy_id=import_policy_id,
            converted_surface_count=0,
            curve_surface_tolerance=curve_surface_tolerance,
            curve_surface_scale=curve_surface_scale,
            tessellation=tessellation,
        )
        max_gap = (
            max(model.geometry.edge_face_gap_bounds, default=0.0)
            if model.geometry.edge_face_gap_bounds is not None
            else 0.0
        )
        return model, float(max_gap)
    except ValueError as err:
        msg = str(err)
        if (
            "No exact source face-gap proof supports coedge" not in msg
            and "Source coedge face gaps lack a replayable exact proof" not in msg
        ):
            raise

    # Curved BSplineCurve p-curve on a curved surface: run EVERY structural source-binding
    # validator and independently certify EVERY coedge's actual stored geometry.pcurves[c_i]
    # via outward-rounded continuous MVT interval arithmetic.
    from ..geometry.brep._patches import _validate_surface_source_shadows

    geometry.revalidate()
    for patch in patches:
        _validate_surface_source_shadows(patch)
    bounds = np.asarray(parameter_bounds, dtype=np.float64)
    signs = np.asarray(orientation, dtype=np.float64)
    if geometry.solid_shells:
        _check_solid_edge_balance(geometry, signs)
    for patch, box in zip(patches, bounds, strict=True):
        patch.validate_parameter_box(box)
    _validate_exact_line_face_bindings(geometry, patches)
    _validate_conic_endpoint_lifts(geometry, patches, bounds)
    _validate_conic_phase_endpoint_lifts(geometry, patches, bounds)
    _validate_native_period_patch_bindings(geometry, patches)
    _validate_degenerate_coedge_poles(geometry, patches)

    verified_gaps = certify_brep_coedge_face_gap_bounds(
        geometry,
        patches,
        bounds,
        declared_bounds=geometry.edge_face_gap_bounds,
        max_tolerance=max_healing_tolerance,
    )
    geometry_certified = BRepGeometry(
        vertex_points=geometry.vertex_points,
        vertex_exact_points=geometry.vertex_exact_points,
        vertex_roots=geometry.vertex_roots,
        edge_endpoint_roots=geometry.edge_endpoint_roots,
        coedge_endpoint_roots=geometry.coedge_endpoint_roots,
        edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
        edge_face_gap_bounds=verified_gaps,
        curves=geometry.curves,
        edge_curves=geometry.edge_curves,
        edge_ranges=geometry.edge_ranges,
        edge_vertices=geometry.edge_vertices,
        pcurves=geometry.pcurves,
        coedge_edges=geometry.coedge_edges,
        coedge_senses=geometry.coedge_senses,
        face_loops=geometry.face_loops,
        shell_faces=geometry.shell_faces,
        shell_orientations=geometry.shell_orientations,
        solid_shells=geometry.solid_shells,
        assembly_graph=geometry.assembly_graph,
    )
    trims: tuple[TrimDomain | None, ...] = tuple(
        _face_trim_domain(geometry_certified, face, bounds[face])
        for face in range(len(patches))
    )
    _validate_curve_trim_domains(geometry_certified, trims)
    report = BRepImportReport(
        source_id=source_id,
        source_digest=source_digest,
        source_format=source_format,
        coordinate_contract=coordinate_contract,
        import_policy_id=import_policy_id,
        num_solids=geometry_certified.topology.num_solids,
        num_faces=geometry_certified.topology.num_faces,
        num_edges=geometry_certified.topology.num_edges,
        num_vertices=geometry_certified.topology.num_vertices,
        converted_surface_count=0,
        curve_surface_tolerance=curve_surface_tolerance,
        curve_surface_scale=curve_surface_scale,
    )
    revision = _brep_model_source_revision(
        geometry_certified,
        patches,
        bounds,
        signs,
        trims,
        physical_tags,
        coordinate_contract,
        report,
    )
    model = BRepModel(
        geometry=geometry_certified,
        patches=patches,
        parameter_bounds=bounds,
        orientation=signs,
        trim_domains=trims,
        physical_tags=physical_tags,
        coordinate_contract=coordinate_contract,
        report=report,
        binding_proof=BRepSourceBindingProof(revision),
    )
    max_gap = float(max(verified_gaps, default=0.0))
    if tessellation is None or not patches:
        return model, max_gap
    from ..geometry.brep._tessellation import tessellate_brep_model

    realization, certificate = tessellate_brep_model(model, tessellation)
    return (
        BRepModel(
            geometry=geometry_certified,
            patches=patches,
            parameter_bounds=bounds,
            orientation=signs,
            trim_domains=trims,
            physical_tags=physical_tags,
            coordinate_contract=coordinate_contract,
            report=report,
            tessellation=realization,
            tessellation_certificate=certificate,
            binding_proof=model.binding_proof,
        ),
        max_gap,
    )


def _publish_healed_stage(
    stage: CadStage,
    policy: StepHealingPolicy,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    tessellation: BRepTessellationPolicy | None,
    has_curved_native: bool,
) -> tuple[BRepModel, float]:
    """Resolve and publish a healed ``CadStage`` into a verified ``BRepModel``."""
    boxes = [
        stage.curves[index].bounding_box(*stage.edge_ranges[edge])
        for edge, index in enumerate(stage.edge_curves)
        if index >= 0
    ]
    if stage.vertices:
        pts = np.asarray(stage.vertices, dtype=np.float64)
        boxes.append(np.stack((np.min(pts, axis=0), np.max(pts, axis=0))))
    if boxes:
        box_arr = np.asarray(boxes, dtype=np.float64)
        stage.scale = float(
            np.max(np.max(box_arr[:, 1], axis=0) - np.min(box_arr[:, 0], axis=0))
        )
    else:
        stage.scale = 0.0

    admitted_tol = _effective_healing_tol(stage, policy)

    if not has_curved_native:
        # Delegate directly to CadStage.publish when no native curved B-spline
        # p-curves are staged; preserves periodic band cuts, exact incidence roots,
        # and literal chart closure repairs verbatim.
        if policy.max_healing_tolerance > 0.0:
            scale_est = stage.scale if stage.scale > 0.0 else 1.0
            stage.relative_geometric_tolerance = admitted_tol / scale_est
        try:
            published = stage.publish(
                coordinate_contract=coordinate_contract,
                source_id=source_id,
                source_format=source_format,
                source_digest=source_digest,
                import_policy_id=import_policy_id,
                tessellation=tessellation,
            )
            pub_gap = (
                float(max(published.geometry.edge_face_gap_bounds, default=0.0))
                if published.geometry.edge_face_gap_bounds is not None
                else 0.0
            )
            return published, pub_gap
        except ValueError as err:
            msg = str(err)
            if (
                "No exact source face-gap proof supports coedge" not in msg
                and "Source coedge face gaps lack a replayable exact proof" not in msg
            ):
                raise
        except CadInterchangeError:
            if not policy.recover_general_pcurves:
                raise

    stage._snap_sphere_meridian_ranges()
    stage._split_periodic_bands()

    pcurves: list[AbstractCurve] = []
    coedge_edges: list[int] = []
    coedge_senses: list[int] = []
    face_loops: list[tuple[tuple[int, ...], ...]] = []
    origins: list[Literal["file", "recovered", "absent"]] = []
    param_boxes: list[np.ndarray] = []

    for face in stage.faces:
        resolved_loops: list[list[tuple[StagedCoedge, AbstractCurve]]] = []
        for loop in face.loops:
            resolved_loop: list[tuple[StagedCoedge, AbstractCurve]] = []
            for coedge in loop:
                if coedge.pcurve is None:
                    try:
                        resolved_co, pc = stage._coedge_pcurve(face, coedge)
                    except (CadInterchangeError, ValueError):
                        if not policy.recover_general_pcurves:
                            raise
                        edge = coedge.edge
                        t0, t1 = stage.edge_ranges[edge]
                        curve = stage.curves[stage.edge_curves[edge]]
                        if isinstance(face.patch, PlanePatch):
                            pc, _ = _project_curve_to_plane(
                                face.patch,
                                curve,
                                t0,
                                t1,
                                max_tolerance=admitted_tol,
                                source_entity=coedge.label,
                            )
                        else:
                            rec = recover_certified_pcurve_native(
                                curve,
                                t0,
                                t1,
                                face.patch,
                                max_healing_tolerance=admitted_tol,
                                source_entity=coedge.label,
                            )
                            pc = rec.pcurve
                        resolved_co = replace(coedge, pcurve=pc, origin="recovered")
                else:
                    resolved_co, pc = coedge, coedge.pcurve
                pc = stage._canonical_native_sheet(
                    pc, face.patch, stage.edge_ranges[resolved_co.edge]
                )
                resolved_loop.append((resolved_co, pc))
            # Align consecutive periodic p-curves in the loop on one continuous sheet.
            if face.patch.periods[0] is not None or face.patch.periods[1] is not None:
                staged_tmp = [replace(co, pcurve=pc) for co, pc in resolved_loop]
                _align_loop_periodic_pcurves(stage, face, staged_tmp)
                resolved_loop = [
                    (co, co.pcurve if co.pcurve is not None else pc)
                    for co, (_, pc) in zip(staged_tmp, resolved_loop, strict=True)
                ]
            resolved_loops.append(resolved_loop)

        box = stage._box(face.patch, resolved_loops)
        param_boxes.append(box)
        indexed_loops: list[tuple[int, ...]] = []
        for rloop in resolved_loops:
            ids: list[int] = []
            for coedge, pc in rloop:
                pcurves.append(pc)
                coedge_edges.append(coedge.edge)
                coedge_senses.append(coedge.sense)
                origins.append(coedge.origin)
                ids.append(len(pcurves) - 1)
            indexed_loops.append(tuple(ids))
        face_loops.append(tuple(indexed_loops))

    stage.pcurve_origins = tuple(origins)
    resolved_pairs = [
        (
            [
                [
                    (
                        StagedCoedge(
                            coedge_edges[c],
                            coedge_senses[c],
                            pcurves[c],
                            "",
                            origin=origins[c],
                        ),
                        pcurves[c],
                    )
                    for c in lp
                ]
                for lp in loops
            ],
            box,
        )
        for loops, box in zip(face_loops, param_boxes, strict=True)
    ]
    stage._bind_native_phase_surfaces(resolved_pairs)
    edge_roots, coedge_roots = stage._native_phase_roots(
        pcurves, coedge_edges, coedge_senses, face_loops
    )
    vertex_points = np.asarray(stage.vertices, dtype=np.float64).reshape((-1, 3))
    pole_vertices = {
        v
        for e, c in enumerate(stage.edge_curves)
        if c < 0
        for v in stage.edge_vertices[e]
    }
    sphere_poles = stage._sphere_pole_points(pcurves, coedge_edges, face_loops)
    vertex_exact_points: list[tuple[Fraction, Fraction, Fraction] | None] = []
    for vertex, (x, y, z) in enumerate(vertex_points):
        pole = sphere_poles.get(vertex)
        if pole is not None:
            vertex_points[vertex] = tuple(float(value) for value in pole)
            vertex_exact_points.append(pole)
        elif vertex in pole_vertices:
            vertex_exact_points.append(
                (
                    Fraction.from_float(float(x)),
                    Fraction.from_float(float(y)),
                    Fraction.from_float(float(z)),
                )
            )
        else:
            vertex_exact_points.append(None)

    assembly_graph = stage.assembly_graph
    if assembly_graph is not None and assembly_graph.solid_count != len(stage.solids):
        assembly_graph = None

    patches = tuple(face.patch for face in stage.faces)
    bounds_arr = np.asarray(param_boxes, dtype=np.float64).reshape((-1, 2, 2))
    geometry = BRepGeometry(
        vertex_points=vertex_points,
        vertex_exact_points=tuple(vertex_exact_points),
        curves=tuple(stage.curves),
        edge_curves=tuple(stage.edge_curves),
        edge_ranges=np.asarray(stage.edge_ranges, dtype=np.float64).reshape((-1, 2)),
        edge_vertices=tuple(stage.edge_vertices),
        pcurves=tuple(pcurves),
        coedge_edges=tuple(coedge_edges),
        coedge_senses=tuple(coedge_senses),
        face_loops=tuple(face_loops),
        shell_faces=tuple(tuple(faces) for faces, _ in stage.shells),
        shell_orientations=tuple(
            tuple(stage.shell_orientations.get(index, [1] * len(faces)))
            for index, (faces, _) in enumerate(stage.shells)
        ),
        solid_shells=tuple(tuple(shells) for shells in stage.solids),
        assembly_graph=assembly_graph,
        edge_endpoint_roots=edge_roots,
        coedge_endpoint_roots=coedge_roots,
    )

    # Certify EVERY coedge's ACTUAL stored geometry.pcurves[c_i] (never discarding a recovered
    # p-curve or substituting another curve's gap bound).
    try:
        geometry = _bind_stage_face_gap_bounds(
            geometry, patches, bounds_arr, admitted_tol
        )
    except ValueError as err:
        msg = str(err)
        if (
            "No exact source face-gap proof supports coedge" not in msg
            and "Source coedge face gaps lack a replayable exact proof" not in msg
        ):
            raise
        # Verify each coedge individually against its ACTUAL stored p-curve; if a coedge's
        # stored p-curve exceeds admitted_tol and recover_general_pcurves is enabled, replace
        # it with rec.pcurve (never discarding rec.pcurve!) and recompute its face box.
        certified_gaps = certify_brep_coedge_face_gap_bounds(
            geometry,
            patches,
            bounds_arr,
            max_tolerance=admitted_tol,
        )
        geometry = BRepGeometry(
            vertex_points=geometry.vertex_points,
            vertex_exact_points=geometry.vertex_exact_points,
            vertex_roots=geometry.vertex_roots,
            edge_endpoint_roots=geometry.edge_endpoint_roots,
            coedge_endpoint_roots=geometry.coedge_endpoint_roots,
            edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
            edge_face_gap_bounds=certified_gaps,
            curves=geometry.curves,
            edge_curves=geometry.edge_curves,
            edge_ranges=geometry.edge_ranges,
            edge_vertices=geometry.edge_vertices,
            pcurves=geometry.pcurves,
            coedge_edges=geometry.coedge_edges,
            coedge_senses=geometry.coedge_senses,
            face_loops=geometry.face_loops,
            shell_faces=geometry.shell_faces,
            shell_orientations=geometry.shell_orientations,
            solid_shells=geometry.solid_shells,
            assembly_graph=geometry.assembly_graph,
        )

    return _assemble_healed_model(
        geometry,
        patches,
        bounds_arr,
        np.asarray([face.orientation for face in stage.faces], dtype=np.float64),
        tuple(face.tag for face in stage.faces),
        coordinate_contract=coordinate_contract,
        source_id=source_id,
        source_format=source_format,
        source_digest=source_digest,
        import_policy_id=import_policy_id,
        curve_surface_tolerance=admitted_tol,
        curve_surface_scale=stage.scale,
        tessellation=tessellation,
        max_healing_tolerance=admitted_tol,
    )


# --------------------------- Top-Level Stage & Model Healing Orchestrators


def _sync_stage_state(target: CadStage, source: CadStage, /) -> None:
    """Copy finalized healed stage state back onto caller's ``CadStage``."""
    if target is source:
        return
    target.scale = source.scale
    target.relative_geometric_tolerance = source.relative_geometric_tolerance
    target.vertices = source.vertices
    target.curves = source.curves
    target.edge_curves = source.edge_curves
    target.edge_ranges = source.edge_ranges
    target.edge_vertices = source.edge_vertices
    target.faces = source.faces
    target.shells = source.shells
    target.shell_orientations = source.shell_orientations
    target.solids = source.solids
    target.assembly_graph = source.assembly_graph
    target.provenance = source.provenance
    target.pcurve_origins = source.pcurve_origins
    target.degenerate_edges = source.degenerate_edges
    target.natural_boundaries = source.natural_boundaries
    target.native_phases = source.native_phases
    target.split_endpoint_phases = source.split_endpoint_phases
    target.split_period_surfaces = source.split_period_surfaces
    target.chart_closure_repairs = source.chart_closure_repairs
    target.healed_entity_maps = source.healed_entity_maps


def _default_provenance_entity(
    stage: CadStage,
    e_labels: dict[int, str],
    v_labels: dict[int, str],
    /,
) -> str:
    """Return a surviving STEP/IGES entity provenance label instead of synthetic 'DATA'."""
    if stage.faces:
        return stage.faces[0].label
    if e_labels:
        return e_labels[min(e_labels)]
    if v_labels:
        return v_labels[min(v_labels)]
    return "DATA"


def heal_cad_stage(
    stage: CadStage,
    policy: StepHealingPolicy,
    /,
    *,
    coordinate_contract: SpatialCoordinateContract,
    source_id: str,
    source_format: str,
    source_digest: str,
    import_policy_id: str,
    tessellation: BRepTessellationPolicy | None,
    shell_labels: Sequence[str] = (),
) -> tuple[BRepModel, BRepHealingEvidence, tuple[AdapterLoss, ...]]:
    """Run all enabled opt-in audited healing passes on a ``CadStage``."""
    source_rev = _stage_revision_fingerprint(stage, source_digest)
    v_labels, e_labels, _ = _provenance_maps(stage)
    records: list[BRepHealingEntityRecord] = []
    originally_closed_shells = bool(stage.shells) and all(
        is_closed for _, is_closed in stage.shells
    )

    # Snapshot pre-healing baseline vertex coordinates & endpoint-to-vertex gaps so
    # cumulative multi-pass drift across staging + T-junctions + vertex merges is bounded.
    initial_vertices = [v.copy() for v in stage.vertices]
    orig_v_baseline: dict[int, float] = {}
    for ei, cidx in enumerate(stage.edge_curves):
        if cidx < 0:
            continue
        t0, t1 = stage.edge_ranges[ei]
        v0, v1 = stage.edge_vertices[ei]
        ends = _eval_curve_np(stage.curves[cidx], np.asarray((t0, t1), dtype=np.float64))
        g0 = float(np.linalg.norm(ends[0] - initial_vertices[v0]))
        g1 = float(np.linalg.norm(ends[1] - initial_vertices[v1]))
        if g0 > orig_v_baseline.get(v0, 0.0):
            orig_v_baseline[v0] = g0
        if g1 > orig_v_baseline.get(v1, 0.0):
            orig_v_baseline[v1] = g1

    max_v_disp = 0.0
    max_e_disp = 0.0
    max_f_disp = 0.0
    recovered_pcurves = 0
    stitched_edges = 0
    merged_vertices = 0
    collapsed_micro = 0
    removed_slivers = 0
    normalized_seams = 0
    flipped_shells = 0
    capped_faces = 0

    # Pass 1: Pre-healing missing periodic seams & missing p-curve recovery.
    normalized_seams += _insert_periodic_band_seams(stage, policy, e_labels, records)
    rec_cnt, rec_gap, has_curved_native = _recover_missing_stage_pcurves(
        stage, policy, records
    )
    recovered_pcurves += rec_cnt
    max_f_disp = max(max_f_disp, rec_gap)

    # Pass 2: T-junction splits & native C++20 topology healing.
    need_native_heal = any(
        (
            policy.stitch_gapped_topology,
            policy.collapse_micro_edges,
            policy.remove_sliver_faces,
            policy.normalize_periodic_seams,
            policy.orient_general_shells,
        )
    )
    active_stage = stage
    healed_entity_maps: dict[str, dict[int, int]] = {
        "vertex": {i: i for i in range(len(stage.vertices))},
        "edge": {i: i for i in range(len(stage.edge_curves))},
        "face": {i: i for i in range(len(stage.faces))},
        "solid": {i: i for i in range(len(stage.solids))},
    }
    if need_native_heal and stage.faces:
        split_v_disp: dict[int, float] = {}
        if policy.stitch_gapped_topology:
            tj_disp, split_v_disp = _split_t_junction_open_edges(
                stage, policy.max_healing_tolerance, e_labels, records
            )
            max_e_disp = max(max_e_disp, tj_disp)
        session, _, edge_node_to_orig, face_node_to_orig = (
            _marshal_stage_to_native_session(stage)
        )
        try:
            heal_res = session.heal(
                max_healing_tolerance=policy.max_healing_tolerance,
                min_edge_length=policy.min_edge_length,
                stitch_gaps=policy.stitch_gapped_topology,
                collapse_micro_edges=policy.collapse_micro_edges,
                remove_sliver_faces=policy.remove_sliver_faces,
                normalize_periodic_seams=policy.normalize_periodic_seams,
                orient_shells=policy.orient_general_shells,
            )
        finally:
            session.close()

        healed_session = heal_res.session
        try:
            merged_vertices += int(heal_res.vertices_merged)
            stitched_edges += int(heal_res.edges_stitched)
            collapsed_micro += int(heal_res.micro_edges_collapsed)
            removed_slivers += int(heal_res.sliver_faces_removed)
            normalized_seams += int(heal_res.seams_normalized)
            flipped_shells += int(heal_res.shells_flipped)

            if healed_session is None:
                src_ent = _default_provenance_entity(stage, e_labels, v_labels)
                defect = BRepHealingDefect(
                    src_ent,
                    "irrecoverable-topology",
                    float("inf"),
                    policy.max_healing_tolerance,
                    heal_res.reason or "Native B-Rep healing returned no session.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=src_ent, stage=stage
                )

            topo = healed_session.export_topology()
            if not heal_res.succeeded and not (
                policy.cap_missing_faces and len(heal_res.unhealed_open_edges) > 0
            ):
                defects = _open_edge_defects(
                    stage,
                    topo,
                    heal_res.unhealed_open_edges,
                    e_labels,
                    policy,
                    edge_node_to_orig,
                )
                fallback_ent = _default_provenance_entity(stage, e_labels, v_labels)
                raise BRepHealingFailure(
                    heal_res.reason
                    or "Unhealed open edges exceed max_healing_tolerance.",
                    defects=defects,
                    entity=defects[0].source_entity if defects else fallback_ent,
                    stage=stage,
                )

            topo_modified = any(
                (
                    heal_res.vertices_merged,
                    heal_res.edges_stitched,
                    heal_res.micro_edges_collapsed,
                    heal_res.sliver_faces_removed,
                    heal_res.shells_flipped,
                )
            )
            only_exact_periodic_rings = (
                not topo_modified
                and heal_res.succeeded
                and heal_res.seams_normalized > 0
                and bool(stage.native_phases)
                and not has_curved_native
            )
            if only_exact_periodic_rings:
                normalized_seams -= int(heal_res.seams_normalized)
            native_modified = topo_modified or (
                heal_res.seams_normalized > 0 and not only_exact_periodic_rings
            )
            if native_modified or not heal_res.succeeded:
                max_v_disp = max(max_v_disp, float(heal_res.max_vertex_displacement))
                max_e_disp = max(max_e_disp, float(heal_res.max_edge_displacement))
                (
                    active_stage,
                    refit_e_disp,
                    refit_f_disp,
                    unmarshal_curved,
                    healed_entity_maps,
                ) = _unmarshal_healed_topology(
                    stage,
                    topo,
                    policy,
                    e_labels,
                    v_labels,
                    records,
                    edge_node_to_orig,
                    face_node_to_orig,
                )
                has_curved_native = has_curved_native or unmarshal_curved
                max_e_disp = max(max_e_disp, refit_e_disp)
                max_f_disp = max(max_f_disp, refit_f_disp)

                # Account for cumulative vertex displacement from original pre-healing vertices
                # (including baseline staging endpoint gaps + T-junction split gaps).
                v_map = healed_entity_maps["vertex"]
                for ov, hv in v_map.items():
                    if ov < len(initial_vertices) and hv < len(active_stage.vertices):
                        cum_v = (
                            float(
                                np.linalg.norm(
                                    active_stage.vertices[hv] - initial_vertices[ov]
                                )
                            )
                            + orig_v_baseline.get(ov, 0.0)
                            + split_v_disp.get(ov, 0.0)
                        )
                        max_v_disp = max(max_v_disp, cum_v)

                for vid, disp in zip(
                    heal_res.vertex_displacement_ids.tolist(),
                    heal_res.vertex_displacement_values.tolist(),
                    strict=True,
                ):
                    if disp > 0.0:
                        orig_vid = int(vid)
                        target_hv = v_map.get(orig_vid)
                        total_v_disp = (
                            float(disp)
                            + orig_v_baseline.get(orig_vid, 0.0)
                            + split_v_disp.get(orig_vid, 0.0)
                        )
                        records.append(
                            BRepHealingEntityRecord(
                                v_labels.get(orig_vid, f"vertex:{orig_vid}"),
                                (
                                    f"vertex:{target_hv}"
                                    if target_hv is not None
                                    else None
                                ),
                                "vertex",
                                "vertex-merged",
                                total_v_disp,
                                "Cumulative vertex displacement certified across B-Rep healing.",
                            )
                        )

                _, active_e_labels, _ = _provenance_maps(active_stage)
                extra_mc, extra_sl, prune_gap, prune_face_map, prune_edge_map = (
                    _prune_collapsed_edges_and_slivers(
                        active_stage, policy, active_e_labels, records
                    )
                )
                collapsed_micro += extra_mc
                removed_slivers += extra_sl
                max_f_disp = max(max_f_disp, prune_gap)
                healed_entity_maps["face"] = {
                    orig_fi: prune_face_map[mid_fi]
                    for orig_fi, mid_fi in healed_entity_maps["face"].items()
                    if mid_fi in prune_face_map
                }
                healed_entity_maps["edge"] = {
                    orig_ei: prune_edge_map[mid_ei]
                    for orig_ei, mid_ei in healed_entity_maps["edge"].items()
                    if mid_ei in prune_edge_map
                }
            else:
                for vid, disp in zip(
                    heal_res.vertex_displacement_ids.tolist(),
                    heal_res.vertex_displacement_values.tolist(),
                    strict=True,
                ):
                    if disp > 0.0:
                        orig_vid = int(vid)
                        records.append(
                            BRepHealingEntityRecord(
                                v_labels.get(orig_vid, f"vertex:{orig_vid}"),
                                f"vertex:{orig_vid}",
                                "vertex",
                                "vertex-merged",
                                float(disp),
                                "Displacement certified by native B-Rep healing.",
                            )
                        )
        finally:
            if healed_session is not None:
                healed_session.close()

    # Pass 3: Audited missing-face capping.
    cap_cnt, cap_gap = _cap_open_boundary_loops(active_stage, policy, records)
    capped_faces += cap_cnt
    max_f_disp = max(max_f_disp, cap_gap)

    # Check if capping was enabled alongside stitch_gaps and open edges still remain.
    if policy.stitch_gapped_topology:
        leftover_cycles = _find_open_boundary_cycles(active_stage)
        if leftover_cycles:
            _, active_e_labels, _ = _provenance_maps(active_stage)
            leftover_defects = tuple(
                BRepHealingDefect(
                    active_e_labels.get(edge_idx, f"edge:{edge_idx}"),
                    "open-edge",
                    float("inf"),
                    policy.max_healing_tolerance,
                    "Open boundary edge remained unclosed after healing and capping.",
                )
                for _, cycle, _ in leftover_cycles
                for edge_idx, _ in cycle
            )
            raise BRepHealingFailure(
                "Unhealed open boundary edges remain after healing.",
                defects=leftover_defects,
                entity=leftover_defects[0].source_entity,
                stage=active_stage,
            )

    # Enforce strict displacement budget before publishing.
    overall_disp = max(max_v_disp, max_e_disp, max_f_disp)
    if policy.max_healing_tolerance > 0.0 and overall_disp > policy.max_healing_tolerance:
        active_v_labels, active_e_labels, _ = _provenance_maps(active_stage)
        src_ent = _default_provenance_entity(
            active_stage, active_e_labels, active_v_labels
        )
        defect = BRepHealingDefect(
            src_ent,
            "tolerance-exceeded",
            overall_disp,
            policy.max_healing_tolerance,
            f"Certified healing displacement {overall_disp:.3e} exceeds "
            f"max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
        )
        raise BRepHealingFailure(
            defect.message, defects=(defect,), entity=src_ent, stage=active_stage
        )

    # Pass 4: Assemble healed BRepModel and fold certified publication gaps into budget.
    try:
        model, pub_max_gap = _publish_healed_stage(
            active_stage,
            policy,
            coordinate_contract=coordinate_contract,
            source_id=source_id,
            source_format=source_format,
            source_digest=source_digest,
            import_policy_id=import_policy_id,
            tessellation=tessellation,
            has_curved_native=has_curved_native,
        )
    except CadInterchangeError:
        raise
    except ValueError as err:
        active_v_labels, active_e_labels, _ = _provenance_maps(active_stage)
        src_ent = _default_provenance_entity(
            active_stage, active_e_labels, active_v_labels
        )
        defect = BRepHealingDefect(
            src_ent,
            "irrecoverable-topology",
            overall_disp,
            policy.max_healing_tolerance,
            str(err),
        )
        raise BRepHealingFailure(
            str(err), defects=(defect,), entity=src_ent, stage=active_stage
        ) from err

    had_geometric_edits = any(
        (
            recovered_pcurves,
            stitched_edges,
            merged_vertices,
            collapsed_micro,
            removed_slivers,
            normalized_seams,
            capped_faces,
            max_v_disp > 0.0,
            max_e_disp > 0.0,
            max_f_disp > 0.0,
        )
    )
    if had_geometric_edits:
        max_f_disp = max(max_f_disp, pub_max_gap)
    overall_disp = max(max_v_disp, max_e_disp, max_f_disp)
    effective_pub_check = max(overall_disp, pub_max_gap)
    if (
        policy.max_healing_tolerance > 0.0
        and effective_pub_check > policy.max_healing_tolerance
    ):
        active_v_labels, active_e_labels, _ = _provenance_maps(active_stage)
        src_ent = _default_provenance_entity(
            active_stage, active_e_labels, active_v_labels
        )
        defect = BRepHealingDefect(
            src_ent,
            "tolerance-exceeded",
            effective_pub_check,
            policy.max_healing_tolerance,
            f"Certified post-publication healing gap {effective_pub_check:.3e} exceeds "
            f"max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
        )
        raise BRepHealingFailure(
            defect.message, defects=(defect,), entity=src_ent, stage=active_stage
        )

    # Pass 5: General curved multi-shell & cavity orientation audit/correction + topology audit.
    face_labels_final = tuple(face.label for face in active_stage.faces)
    _audit_model_shells_and_self_intersection(
        model, policy, shell_labels, face_labels_final, originally_closed_shells
    )
    model, extra_flips = _orient_general_shells_on_model(
        model, policy, shell_labels, records
    )
    flipped_shells += extra_flips

    # Update solid map if orientation/capping changed solid count, and sync stage back to caller.
    if len(model.geometry.solid_shells) != len(stage.solids):
        healed_entity_maps["solid"] = {}
    active_stage.healed_entity_maps = healed_entity_maps
    _sync_stage_state(stage, active_stage)

    any_modified = any(
        (
            recovered_pcurves,
            stitched_edges,
            merged_vertices,
            collapsed_micro,
            removed_slivers,
            normalized_seams,
            flipped_shells,
            capped_faces,
            overall_disp > 0.0,
        )
    )
    evidence = BRepHealingEvidence(
        source_revision=source_rev,
        healed_revision=model.source_revision,
        policy_id=policy.policy_id,
        entity_map=records,
        max_vertex_displacement=max_v_disp,
        max_edge_displacement=max_e_disp,
        max_face_displacement=max_f_disp,
        recovered_pcurves=recovered_pcurves,
        stitched_edges=stitched_edges,
        merged_vertices=merged_vertices,
        collapsed_micro_edges=collapsed_micro,
        removed_sliver_faces=removed_slivers,
        normalized_seams=normalized_seams,
        flipped_shells=flipped_shells,
        capped_faces=capped_faces,
        defects=(),
        changes_interpretation=bool(any_modified and policy.changes_geometry),
    )
    losses: tuple[AdapterLoss, ...] = ()
    if any_modified:
        losses = (
            AdapterLoss(
                f"geometry.brep-healing:{evidence.evidence_id[:16]}",
                "import",
                "transformed",
                f"Audited B-Rep healing applied under policy {policy.policy_id[:16]} "
                f"(max_displacement={evidence.max_displacement:.17g} <= "
                f"max_healing_tolerance={policy.max_healing_tolerance:.17g}, "
                f"recovered_pcurves={recovered_pcurves}, stitched_edges={stitched_edges}, "
                f"merged_vertices={merged_vertices}, collapsed_micro_edges={collapsed_micro}, "
                f"removed_sliver_faces={removed_slivers}, normalized_seams={normalized_seams}, "
                f"flipped_shells={flipped_shells}, capped_faces={capped_faces}).",
                changes_interpretation=evidence.changes_interpretation,
            ),
        )
    return model, evidence, losses


def _open_edge_defects(
    stage: CadStage,
    topo: object,
    open_edge_ids: np.ndarray,
    e_labels: dict[int, str],
    policy: StepHealingPolicy,
    edge_node_to_orig: dict[int, list[int]] | None = None,
    /,
) -> tuple[BRepHealingDefect, ...]:
    """Build structured defects naming offending STEP/IGES edge #ids and gaps."""
    from .._meshcore import NativeBrepTopology

    if not isinstance(topo, NativeBrepTopology):
        return ()
    vp = np.asarray(topo.vertex_points, dtype=np.float64)
    ev = np.asarray(topo.edge_vertices, dtype=np.int32)
    ecn = np.asarray(topo.edge_curve_nodes, dtype=np.int32)
    er = np.asarray(topo.edge_ranges, dtype=np.float64)
    open_list = [int(eid) for eid in open_edge_ids.tolist()]
    mids = [0.5 * (vp[ev[e, 0]] + vp[ev[e, 1]]) for e in open_list]
    defects: list[BRepHealingDefect] = []
    for idx, e in enumerate(open_list):
        orig_ei = _resolve_orig_edge_index(
            stage,
            int(ecn[e]),
            float(er[e, 0]),
            float(er[e, 1]),
            vp[ev[e, 0]],
            vp[ev[e, 1]],
            edge_node_to_orig,
        )
        src_label = e_labels.get(orig_ei, f"edge:{orig_ei if orig_ei >= 0 else e}")
        nearest = float("inf")
        for other_idx, other_e in enumerate(open_list):
            if other_idx == idx:
                continue
            d = float(np.linalg.norm(mids[idx] - mids[other_idx]))
            if d < nearest:
                nearest = d
        defects.append(
            BRepHealingDefect(
                src_label,
                "open-edge",
                nearest,
                policy.max_healing_tolerance,
                f"Open edge {src_label} could not be stitched within "
                f"max_healing_tolerance={policy.max_healing_tolerance:.3e} "
                f"(nearest_open_edge_distance={nearest:.3e}).",
            )
        )
    return tuple(defects)


def _model_occurrence_scale(model: BRepModel, /) -> float:
    """Upper bound on physical displacement amplification across assembly occurrences."""
    from ..geometry.brep._exact import square_root_interval

    max_scale = 1.0
    for occ in model.geometry.assembly_graph.iter_occurrences():
        matrix = occ.placement.matrix
        # Exact Frobenius norm upper bound on 3x3 linear block dominates operator 2-norm.
        # For rigid rotations/reflections, row-sum/spectral norm is 1.0; check orthogonality first.
        cols = [tuple(matrix[row][col] for row in range(3)) for col in range(3)]
        dots = [
            [
                sum((cols[i][k] * cols[j][k] for k in range(3)), Fraction(0))
                for j in range(3)
            ]
            for i in range(3)
        ]
        if all(
            dots[i][j] == (Fraction(1) if i == j else Fraction(0))
            for i in range(3)
            for j in range(3)
        ):
            continue
        frob_sq = sum((dots[i][i] for i in range(3)), Fraction(0))
        occ_bound = float(square_root_interval(frob_sq)[1])
        if occ_bound > max_scale:
            max_scale = occ_bound
    return max_scale


def _model_to_cad_stage(model: BRepModel, policy: StepHealingPolicy, /) -> CadStage:
    """Convert an existing ``BRepModel`` into a mutable ``CadStage`` for healing."""
    geometry = model.geometry
    if geometry is None:
        raise ValueError("heal_brep_model requires a BRepModel with explicit geometry.")
    raw_scale = float(model.report.curve_surface_scale)
    stage_scale = raw_scale if isfinite(raw_scale) and raw_scale > 0.0 else 1.0
    stage = CadStage(
        stage_scale,
        None,
        relative_geometric_tolerance=max(
            1.0e-8,
            float(model.report.curve_surface_tolerance) / stage_scale,
        ),
        healing_tolerance=policy.max_healing_tolerance,
    )
    vp = np.asarray(geometry.vertex_points, dtype=np.float64)
    for vi in range(vp.shape[0]):
        stage.vertex(vp[vi], f"vertex:{vi}")

    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    stage.curves = [c for c in geometry.curves if isinstance(c, AbstractCurve)]
    if len(stage.curves) != len(geometry.curves):
        raise ValueError("heal_brep_model requires explicit AbstractCurve carriers.")
    stage.edge_curves = list(geometry.edge_curves)
    stage.edge_ranges = [(float(r[0]), float(r[1])) for r in ranges]
    stage.edge_vertices = list(geometry.edge_vertices)
    for ei in range(len(geometry.edge_curves)):
        stage.provenance.append((f"edge:{ei}", f"edge:{ei}"))

    orientations = np.asarray(model.orientation, dtype=np.float64)
    for fi, loops in enumerate(geometry.face_loops):
        staged_loops: list[list[StagedCoedge]] = []
        for loop in loops:
            staged_loop: list[StagedCoedge] = []
            for coedge in loop:
                pc = geometry.pcurves[coedge]
                if not isinstance(pc, AbstractCurve):
                    raise ValueError(
                        "heal_brep_model requires explicit AbstractCurve p-curves."
                    )
                staged_loop.append(
                    StagedCoedge(
                        geometry.coedge_edges[coedge],
                        geometry.coedge_senses[coedge],
                        pc,
                        f"coedge:{coedge}",
                        origin="file",
                    )
                )
            staged_loops.append(staged_loop)
        stage.face(
            model.patches[fi],
            staged_loops,
            1 if orientations[fi] >= 0.0 else -1,
            model.physical_tags[fi],
            f"face:{fi}",
            outer_known=True,
        )
    shells_out: list[tuple[list[int], bool]] = []
    for faces in geometry.shell_faces:
        edge_counts: dict[int, int] = defaultdict(int)
        for fi in faces:
            for loop in geometry.face_loops[fi]:
                for coedge in loop:
                    edge = geometry.coedge_edges[coedge]
                    if geometry.edge_curves[edge] >= 0:
                        edge_counts[edge] += 1
        is_closed = bool(edge_counts) and all(cnt == 2 for cnt in edge_counts.values())
        shells_out.append((list(faces), is_closed))
    stage.shells = shells_out
    stage.shell_orientations = {
        idx: list(orients) for idx, orients in enumerate(geometry.shell_orientations)
    }
    stage.solids = [list(shells) for shells in geometry.solid_shells]
    stage.assembly_graph = geometry.assembly_graph
    return stage


def heal_brep_model_impl(
    model: BRepModel, policy: StepHealingPolicy, /
) -> tuple[BRepModel, BRepHealingEvidence]:
    """Heal an existing ``BRepModel`` under an explicit ``StepHealingPolicy``."""
    if not isinstance(model, BRepModel):
        raise TypeError(f"model must be a BRepModel; got {type(model).__name__}")
    if not isinstance(policy, StepHealingPolicy):
        raise TypeError(
            f"policy must be a StepHealingPolicy; got {type(policy).__name__}"
        )
    if getattr(model, "geometry", None) is None:
        raise ValueError("heal_brep_model requires a BRepModel with explicit geometry.")
    model.require_current()
    source_rev = model.source_revision

    # Default / no-op policy MUST return the model untouched (preserving exact roots & points).
    if not policy.any_healing_enabled:
        return (
            model,
            BRepHealingEvidence(
                source_revision=source_rev,
                healed_revision=source_rev,
                policy_id=policy.policy_id,
                entity_map=(),
                max_vertex_displacement=0.0,
                max_edge_displacement=0.0,
                max_face_displacement=0.0,
                recovered_pcurves=0,
                stitched_edges=0,
                merged_vertices=0,
                collapsed_micro_edges=0,
                removed_sliver_faces=0,
                normalized_seams=0,
                flipped_shells=0,
                capped_faces=0,
                defects=(),
                changes_interpretation=False,
            ),
        )

    occ_scale = _model_occurrence_scale(model)
    if occ_scale > 1.0 and policy.max_healing_tolerance > 0.0:
        local_tol = policy.max_healing_tolerance / occ_scale
        local_min_edge = min(policy.min_edge_length / occ_scale, local_tol)
        local_policy = StepHealingPolicy(
            add_missing_seams=policy.add_missing_seams,
            reverse_inverted_shells=policy.reverse_inverted_shells,
            orient_face_senses=policy.orient_face_senses,
            recover_general_pcurves=policy.recover_general_pcurves,
            stitch_gapped_topology=policy.stitch_gapped_topology,
            collapse_micro_edges=policy.collapse_micro_edges,
            min_edge_length=local_min_edge,
            remove_sliver_faces=policy.remove_sliver_faces,
            normalize_periodic_seams=policy.normalize_periodic_seams,
            orient_general_shells=policy.orient_general_shells,
            cap_missing_faces=policy.cap_missing_faces,
            max_healing_tolerance=local_tol,
        )
    else:
        local_policy = policy

    stage = _model_to_cad_stage(model, local_policy)
    tessellation = (
        None
        if model.tessellation is None
        else BRepTessellationPolicy(
            linear_deflection=model.tessellation.linear_deflection,
            angular_deflection=model.tessellation.angular_deflection,
        )
    )
    healed_model, evidence, _ = heal_cad_stage(
        stage,
        local_policy,
        coordinate_contract=model.coordinate_contract,
        source_id=model.report.source_id,
        source_format=model.report.source_format,
        source_digest=model.report.source_digest,
        import_policy_id=canonical_fingerprint(
            {
                "kind": "brep-model-healing",
                "base_policy": model.report.import_policy_id,
                "healing_policy": policy.policy_id,
            }
        ),
        tessellation=tessellation,
        shell_labels=tuple(f"shell:{i}" for i in range(len(model.geometry.shell_faces))),
    )
    scaled_records = (
        tuple(
            BRepHealingEntityRecord(
                rec.source_entity,
                rec.target_entity,
                rec.entity_kind,
                rec.action,
                fraction_up(
                    Fraction.from_float(rec.displacement_bound)
                    * Fraction.from_float(occ_scale)
                ),
                rec.detail,
            )
            for rec in evidence.entity_map
        )
        if occ_scale > 1.0
        else evidence.entity_map
    )
    scaled_v = (
        fraction_up(
            Fraction.from_float(evidence.max_vertex_displacement)
            * Fraction.from_float(occ_scale)
        )
        if occ_scale > 1.0
        else evidence.max_vertex_displacement
    )
    scaled_e = (
        fraction_up(
            Fraction.from_float(evidence.max_edge_displacement)
            * Fraction.from_float(occ_scale)
        )
        if occ_scale > 1.0
        else evidence.max_edge_displacement
    )
    scaled_f = (
        fraction_up(
            Fraction.from_float(evidence.max_face_displacement)
            * Fraction.from_float(occ_scale)
        )
        if occ_scale > 1.0
        else evidence.max_face_displacement
    )
    if (
        policy.max_healing_tolerance > 0.0
        and max(scaled_v, scaled_e, scaled_f) > policy.max_healing_tolerance
    ):
        defect = BRepHealingDefect(
            "shell:0",
            "tolerance-exceeded",
            max(scaled_v, scaled_e, scaled_f),
            policy.max_healing_tolerance,
            f"Occurrence-scaled healing displacement {max(scaled_v, scaled_e, scaled_f):.3e} "
            f"exceeds max_healing_tolerance={policy.max_healing_tolerance:.3e}.",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity="shell:0")

    final_evidence = BRepHealingEvidence(
        source_revision=source_rev,
        healed_revision=healed_model.source_revision,
        policy_id=policy.policy_id,
        entity_map=scaled_records,
        max_vertex_displacement=scaled_v,
        max_edge_displacement=scaled_e,
        max_face_displacement=scaled_f,
        recovered_pcurves=evidence.recovered_pcurves,
        stitched_edges=evidence.stitched_edges,
        merged_vertices=evidence.merged_vertices,
        collapsed_micro_edges=evidence.collapsed_micro_edges,
        removed_sliver_faces=evidence.removed_sliver_faces,
        normalized_seams=evidence.normalized_seams,
        flipped_shells=evidence.flipped_shells,
        capped_faces=evidence.capped_faces,
        defects=evidence.defects,
        changes_interpretation=evidence.changes_interpretation,
    )
    return healed_model, final_evidence


# ------------------------ Mesh Fallback Handoff (Surface Repair / Envelope)


def _triangulate_stage_face(
    stage: CadStage, face: StagedFace, /
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a clean triangle soup from a possibly gapped ``StagedFace``."""
    patch = face.patch
    if not face.loops:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    outer = face.loops[0]
    ring_pts: list[np.ndarray] = []
    for coedge in outer:
        edge = coedge.edge
        cidx = stage.edge_curves[edge]
        if cidx < 0:
            continue
        curve = stage.curves[cidx]
        t0, t1 = stage.edge_ranges[edge]
        n_seg = 1 if isinstance(curve, (LineCurve, ExactLineCurve)) else 12
        ts = (
            np.linspace(t0, t1, n_seg + 1, dtype=np.float64)[:-1]
            if coedge.sense > 0
            else np.linspace(t1, t0, n_seg + 1, dtype=np.float64)[:-1]
        )
        pts = np.asarray(
            curve.evaluate(jnp.asarray(ts, dtype=np.float64)), dtype=np.float64
        ).reshape((-1, 3))
        ring_pts.append(pts)
    if not ring_pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    poly3 = np.concatenate(ring_pts, axis=0)
    if poly3.shape[0] < 3:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    if isinstance(patch, PlanePatch):
        uv, _ = _plane_frame_uv(patch, poly3)
        tris = _ear_clip_polygon_2d(uv)
    else:
        centered = poly3 - np.mean(poly3, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        uv = centered @ vt[:2].T
        tris = _ear_clip_polygon_2d(uv)
    if face.orientation < 0 and tris.shape[0] > 0:
        tris = tris[:, ::-1].copy()
    return poly3, tris


def handoff_unhealed_brep_to_surface_mesh(
    stage_or_model: CadStage | BRepModel,
    *,
    tolerance: float,
) -> UnhealedBRepMeshHandoff:
    """Extract a triangle soup and surface-repair policy from an unhealed B-Rep."""
    tol = _require_nonnegative_finite(
        tolerance, "handoff_unhealed_brep_to_surface_mesh.tolerance"
    )
    if tol <= 0.0:
        raise ValueError(
            "handoff_unhealed_brep_to_surface_mesh.tolerance must be positive."
        )
    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    face_indices: list[np.ndarray] = []
    face_labels: list[str] = []
    offset = 0

    if isinstance(stage_or_model, CadStage):
        for fi, face in enumerate(stage_or_model.faces):
            face_labels.append(face.label)
            pts, tris = _triangulate_stage_face(stage_or_model, face)
            if pts.shape[0] == 0 or tris.shape[0] == 0:
                continue
            all_verts.append(pts)
            all_tris.append(tris + offset)
            face_indices.append(np.full((tris.shape[0],), fi, dtype=np.int32))
            offset += pts.shape[0]
    elif isinstance(stage_or_model, BRepModel):
        geometry = stage_or_model.geometry
        orients = np.asarray(stage_or_model.orientation, dtype=np.float64)
        for fi, patch in enumerate(stage_or_model.patches):
            face_labels.append(f"face:{fi}:{stage_or_model.physical_tags[fi]}")
            pts, tris = _sample_face_triangles(
                patch, geometry, fi, 1 if orients[fi] >= 0.0 else -1
            )
            if pts.shape[0] == 0 or tris.shape[0] == 0:
                continue
            all_verts.append(pts)
            all_tris.append(tris + offset)
            face_indices.append(np.full((tris.shape[0],), fi, dtype=np.int32))
            offset += pts.shape[0]
    else:
        raise TypeError(
            "handoff_unhealed_brep_to_surface_mesh expects a CadStage or BRepModel; "
            f"got {type(stage_or_model).__name__}."
        )

    if not all_verts or not all_tris:
        raise ValueError("Cannot extract surface mesh handoff from an empty B-Rep.")
    vertices = np.concatenate(all_verts, axis=0)
    triangles = np.concatenate(all_tris, axis=0)
    tri_faces = np.concatenate(face_indices, axis=0)
    diag = float(np.linalg.norm(np.max(vertices, axis=0) - np.min(vertices, axis=0)))
    hole_diam = max(10.0 * tol, 2.0 * diag)
    rec_policy = SurfaceRepairPolicy(
        weld_tolerance=tol,
        t_junction_tolerance=tol,
        drop_degenerate_triangles=True,
        fill_holes=True,
        max_hole_edges=128,
        max_hole_diameter=hole_diam,
        orient_shells=True,
        extract_solid=True,
        require_watertight=False,
    )
    return UnhealedBRepMeshHandoff(
        vertices=vertices,
        triangles=triangles,
        tolerance=tol,
        source_face_labels=face_labels,
        triangle_face_indices=tri_faces,
        recommended_repair_policy=rec_policy,
    )


__all__ = [
    "BRepHealingAction",
    "BRepHealingDefect",
    "BRepHealingDefectKind",
    "BRepHealingEntityKind",
    "BRepHealingEntityRecord",
    "BRepHealingEvidence",
    "BRepHealingFailure",
    "CertifiedPCurveRecovery",
    "StepHealingPolicy",
    "StepRepairPolicy",
    "UnhealedBRepMeshHandoff",
    "add_cylinder_seam",
    "audit_shells",
    "handoff_unhealed_brep_to_surface_mesh",
    "heal_brep_model_impl",
    "heal_cad_stage",
    "recover_certified_pcurve_native",
    "repair_record",
    "repair_shells",
    "supporting_plane_sense",
]
