#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic OCCT BRep text (``.brep``/``.brp``) writer."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, fields, is_dataclass
from fractions import Fraction
from math import cos, isfinite
from operator import attrgetter
from pathlib import Path
from typing import assert_never

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._meshcore import _codecs as _native_codecs
from .._publication import PublicationMode, publish_bytes
from .._strict import StrictModule
from ..discretization._exact_algebraic_geometry import (
    RadicalElement,
    rational_coefficient,
)
from ..geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from ..geometry.brep._model import BRepGeometry, BRepModel
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExtrusionSurface,
    HyperbolaCurve,
    LineCurve,
    OffsetCurve,
    OffsetSurface,
    ParabolaCurve,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ..typing import checked, parse
from ._brep_text_reader import decode_brep_text_bytes
from ._brep_text_scanner import (
    _DRAWABLE,
    _FORMAT,
    _NATIVE_TSHAPE_KINDS,
    _unit_speed,
    BRepTextVersion,
)
from ._cad_carriers import orthonormal_frame
from ._cad_certification import _certified_cad_export_tolerances, _written_upper_bound
from ._cad_curves import eval_curve_host, explicit_carrier, transform_pcurve
from ._cad_policy import (
    assembly_use_label,
    build_cad_export_report,
    CadExportPolicy,
    CadExportResult,
    CadExportTolerances,
    CadImportPolicy,
    CadInterchangeError,
    refuse,
)
from ._cad_stage import (
    _cad_export_gap_surfaces,
    cad_export_physical_tag_losses,
    cad_export_pole_identity_losses,
    prepare_cad_export_geometry,
    prepare_cad_export_surfaces,
    validate_cad_export_exact_splines,
)
from ._report import AdapterLoss


def _number(value: float, /) -> str:
    value_ = float(value)
    if not isfinite(value_):
        raise refuse(
            "inexact-export", "number", f"export.number must be finite; got {value_!r}"
        )
    return repr(value_)


def _numbers(values: object, /) -> str:
    return " ".join(_number(v) for v in np.asarray(values, dtype=np.float64).reshape(-1))


def _knot_table(knots: np.ndarray, /) -> tuple[np.ndarray, list[int]]:
    values, counts = np.unique(knots, return_counts=True)
    return values, [int(c) for c in counts]


def _curve_record(curve: AbstractCurve, label: str, /) -> str:
    curve = explicit_carrier(curve)
    dimension = curve.ambient_dimension
    match curve:
        case LineCurve():
            direction = np.asarray(curve.direction)
            if _unit_speed(direction) != 1.0:
                raise RuntimeError(
                    f"{label}.direction must have unit speed after normalization; got {_unit_speed(direction)!r}"
                )
            return f"1 {_numbers(curve.origin)} {_numbers(direction)}"
        case CircleCurve() | EllipseCurve() | ParabolaCurve() | HyperbolaCurve():
            first, second, normal = orthonormal_frame(
                curve.first_axis, curve.second_axis, label
            )
            if dimension == 3:
                frame = f"{_numbers(normal)} {_numbers(first)} {_numbers(second)}"
            else:
                frame = f"{_numbers(first)} {_numbers(second)}"
            match curve:
                case CircleCurve():
                    return f"2 {_numbers(curve.center)} {frame} {_number(float(curve.radius))}"
                case ParabolaCurve():
                    return f"4 {_numbers(curve.vertex)} {frame} {_number(float(curve.focal_length))}"
                case HyperbolaCurve():
                    return f"5 {_numbers(curve.center)} {frame} {_number(float(curve.first_radius))} {_number(float(curve.second_radius))}"
                case EllipseCurve():
                    if float(curve.first_radius) < float(curve.second_radius):
                        raise refuse(
                            "inexact-export",
                            label,
                            f"{label}.first_radius must be at least second_radius for an OCCT ellipse; got first={float(curve.first_radius)!r}, second={float(curve.second_radius)!r}",
                        )
                    return (
                        f"3 {_numbers(curve.center)} {frame} {_number(float(curve.first_radius))} "
                        f"{_number(float(curve.second_radius))}"
                    )
                case _:
                    assert_never(curve)
        case OffsetCurve():
            direction = "" if curve.direction is None else f" {_numbers(curve.direction)}"
            return f"9 {_number(float(curve.distance))}{direction}\n{_curve_record(curve.base, label)}"
        case BSplineCurve():
            weights = np.asarray(curve.weights)
            rational = bool(np.any(weights != 1.0))
            values, multiplicities = _knot_table(np.asarray(curve.knots))
            points = np.asarray(curve.control_points)
            poles = " ".join(
                _numbers(point) + (f" {_number(weight)}" if rational else "")
                for point, weight in zip(points, weights, strict=True)
            )
            knots = " ".join(
                f"{_number(value)} {count}"
                for value, count in zip(values, multiplicities, strict=True)
            )
            return (
                f"7 {int(rational)} 0 {curve.degree} {points.shape[0]} {values.shape[0]} "
                f"{poles} {knots}"
            )
        case _:
            raise refuse(
                "inexact-export",
                label,
                f"{label}.carrier must have an OCCT representation; got {type(curve).__name__}",
            )


def _surface_record(patch: AbstractSurfacePatch, label: str, /) -> tuple[str, np.ndarray]:
    match patch:
        case OffsetSurface():
            basis, parameter_map = _surface_record(patch.base, label)
            return f"11 {_number(float(patch.distance))}\n{basis}", parameter_map
        case PlanePatch():
            axes = np.stack((np.asarray(patch.first_axis), np.asarray(patch.second_axis)))
            if np.array_equal(axes @ axes.T, np.eye(2, dtype=np.float64)):
                first, second = axes
                normal = np.cross(first, second)
                parameter_map = np.eye(2, dtype=np.float64)
            else:
                first = axes[0] / np.linalg.norm(axes[0])
                normal = np.cross(axes[0], axes[1])
                normal /= np.linalg.norm(normal)
                second = np.cross(normal, first)
                parameter_map = np.stack((first, second)) @ axes.T
            return (
                f"1 {_numbers(patch.origin)} {_numbers(normal)} {_numbers(first)} {_numbers(second)}",
                parameter_map,
            )
        case CylinderPatch() | ConePatch() | SpherePatch() | TorusPatch():
            first, second, normal = orthonormal_frame(
                patch.first_axis, patch.second_axis, label
            )
            axis = np.asarray(patch.axis)
            if min(np.max(np.abs(normal - axis)), np.max(np.abs(normal + axis))) > 1.0e-9:
                raise refuse(
                    "inexact-export",
                    label,
                    f"{label}.axis must match its chart normal or its negative within 1e-9; got residual={min(np.max(np.abs(normal - axis)), np.max(np.abs(normal + axis))):.17g}",
                )
            normal = axis
            match patch:
                case SpherePatch() | TorusPatch():
                    origin = patch.center
                case CylinderPatch() | ConePatch():
                    origin = patch.origin
                case _:
                    assert_never(patch)
            frame = f"{_numbers(origin)} {_numbers(normal)} {_numbers(first)} {_numbers(second)}"
            match patch:
                case CylinderPatch():
                    return f"2 {frame} {_number(float(patch.radius))}", np.eye(
                        2, dtype=np.float64
                    )
                case ConePatch():
                    angle = float(patch.semi_angle)
                    return (
                        f"3 {frame} {_number(float(patch.reference_radius))} {_number(angle)}",
                        np.diag((1.0, 1.0 / cos(angle))),
                    )
                case SpherePatch():
                    return f"4 {frame} {_number(float(patch.radius))}", np.eye(
                        2, dtype=np.float64
                    )
                case TorusPatch():
                    return (
                        f"5 {frame} {_number(float(patch.major_radius))} {_number(float(patch.minor_radius))}",
                        np.eye(2, dtype=np.float64),
                    )
                case _:
                    assert_never(patch)
        case ExtrusionSurface():
            curve = explicit_carrier(patch.curve)
            direction = np.asarray(patch.direction)
            speed = float(np.linalg.norm(direction))
            match curve:
                case LineCurve() if _unit_speed(np.asarray(curve.direction)) != 1.0:
                    raise refuse(
                        "inexact-export",
                        label,
                        f"{label}.extrusion_basis.direction must have unit speed for a line carrier; got speed={_unit_speed(np.asarray(curve.direction))!r}",
                    )
                case _:
                    pass
            basis = _curve_record(curve, label)
            return f"6 {_numbers(direction / speed)}\n{basis}", np.diag((1.0, speed))
        case RevolutionSurface():
            curve, speed = _normalized_line(patch.curve, label)
            basis = _curve_record(curve, label)
            return (
                f"7 {_numbers(patch.axis_origin)} {_numbers(patch.axis_direction)}\n{basis}",
                np.diag((1.0, speed)),
            )
        case BSplineSurfacePatch():
            weights = np.asarray(patch.weights)
            rational = bool(np.any(weights != 1.0))
            points = np.asarray(patch.control_points)
            u_values, u_mult = _knot_table(np.asarray(patch.u_knots))
            v_values, v_mult = _knot_table(np.asarray(patch.v_knots))
            poles = " ".join(
                _numbers(points[i, j])
                + (f" {_number(weights[i, j])}" if rational else "")
                for i in range(points.shape[0])
                for j in range(points.shape[1])
            )
            knots = " ".join(
                f"{_number(v)} {m}"
                for v, m in (
                    *zip(u_values, u_mult, strict=True),
                    *zip(v_values, v_mult, strict=True),
                )
            )
            return (
                f"9 {int(rational)} {int(rational)} 0 0 {patch.u_degree} {patch.v_degree} "
                f"{points.shape[0]} {points.shape[1]} {u_values.shape[0]} {v_values.shape[0]} "
                f"{poles} {knots}",
                np.eye(2, dtype=np.float64),
            )
        case _:
            raise refuse(
                "inexact-export",
                label,
                f"{label}.surface must have an OCCT representation; got {type(patch).__name__}",
            )


def _normalized_line(curve: AbstractCurve, label: str, /) -> tuple[AbstractCurve, float]:
    curve = explicit_carrier(curve)
    match curve:
        case OffsetCurve():
            basis, factor = _normalized_line(curve.base, label)
            if basis is curve.base:
                return curve, factor
            distance = (
                float(curve.distance)
                if curve.distance_exact == 0
                else curve.distance_exact
            )
            return OffsetCurve(basis, distance, curve.direction), factor
        case LineCurve():
            speed = _unit_speed(np.asarray(curve.direction))
            if speed != 1.0:
                return LineCurve(curve.origin, np.asarray(curve.direction) / speed), speed
            return curve, 1.0
        case _:
            return curve, 1.0


def _export_pcurve(
    curve: AbstractCurve,
    parameter_map: np.ndarray,
    parameter_factor: float,
    label: str,
    /,
) -> AbstractCurve:
    curve = explicit_carrier(curve)
    if parameter_map[0, 1] == 0.0 and parameter_map[1, 0] == 0.0:
        try:
            return transform_pcurve(
                curve,
                (float(parameter_map[0, 0]), float(parameter_map[1, 1])),
                parameter_factor,
            )
        except ValueError as error:
            raise refuse(
                "inexact-export", label, str(error), ("surface-parameter-map",)
            ) from error
    match curve:
        case LineCurve():
            return LineCurve(
                parameter_map @ np.asarray(curve.origin),
                parameter_map @ np.asarray(curve.direction) / parameter_factor,
            )
        case BSplineCurve():
            return BSplineCurve(
                np.asarray(curve.control_points) @ parameter_map.T,
                curve.weights,
                np.asarray(curve.knots) * parameter_factor,
                curve.degree,
            )
        case _:
            raise refuse(
                "inexact-export",
                label,
                f"{label}.pcurve must support the oblique plane chart map; got {type(curve).__name__}",
                ("surface-parameter-map",),
            )


def _pcurve_record(curve: AbstractCurve, first: float, last: float, label: str, /) -> str:
    match curve:
        case LineCurve() if _unit_speed(np.asarray(curve.direction)) != 1.0:
            origin, direction = np.asarray(curve.origin), np.asarray(curve.direction)
            start, end = origin + first * direction, origin + last * direction
            return f"7 0 0 1 2 2 {_numbers(start)} {_numbers(end)} {_number(first)} 2 {_number(last)} 2"
        case _:
            return _curve_record(curve, label)


class _AssemblyRoot(StrictModule):
    reference: tuple[str, int, int] = eqx.field(static=True)


class _PreparedCarriers(StrictModule):
    geometry: BRepGeometry
    normalized: tuple[tuple[AbstractCurve, float], ...]
    surface_factors: tuple[np.ndarray, ...]
    tolerances: CadExportTolerances


class _EncodedLowerEntities(StrictModule):
    vertices: tuple[int, ...] = eqx.field(static=True)
    edges: tuple[int, ...] = eqx.field(static=True)


class _EncodedTopology(StrictModule):
    solids: tuple[int, ...] = eqx.field(static=True)
    loose: tuple[tuple[str, int, int], ...] = eqx.field(static=True)


@dataclass(slots=True)
class _Writer:
    model: BRepModel
    version: BRepTextVersion
    policy: CadExportPolicy
    curves2d: list[str] = field(default_factory=list)
    curves: list[str] = field(default_factory=list)
    surfaces: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    records: list[tuple[str, str, list[tuple[str, int, int]]]] = field(
        default_factory=list
    )
    record_flags: dict[int, str] = field(default_factory=dict)
    path_normalizations: list[tuple[str, tuple[str, ...], int | tuple[str, ...]]] = field(
        default_factory=list
    )
    entity_records: list[tuple[str, int]] = field(default_factory=list)
    reference_records: list[tuple[str, str, int, int]] = field(default_factory=list)
    surface_losses: tuple[AdapterLoss, ...] = ()
    surface_carriers: tuple[AbstractSurfacePatch, ...] = ()
    approximation_losses: tuple[AdapterLoss, ...] = ()
    tolerances: CadExportTolerances | None = None
    _root_tuple: tuple[str, int, int] | None = None

    def resolved_path_normalizations(
        self,
    ) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
        count = len(self.records)
        resolved: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
        for kind, source, target in self.path_normalizations:
            if isinstance(target, int):
                resolved.append((kind, source, (f"TShapes#{count - target}",)))
            else:
                resolved.append((kind, source, target))
        return tuple(resolved)

    def provenance(self) -> tuple[tuple[str, str], ...]:
        count = len(self.records)
        definitions = tuple(
            (label, f"TShapes#{count - record} {self.records[record][0]}")
            for label, record in self.entity_records
        )
        uses = tuple(
            (label, f"{orientation}{count - record} {location}")
            for label, orientation, record, location in self.reference_records
        )
        return (*definitions, *uses)

    def _assembly_location(self, placement: BRepAffinePlacement, label: str, /) -> int:
        identity = BRepAffinePlacement.identity()
        if placement == identity:
            return 0
        matrix = placement.matrix
        rotation = tuple(
            tuple(matrix[row][column] for column in range(3)) for row in range(3)
        )
        for first in range(3):
            for second in range(3):
                product = sum(
                    (rotation[row][first] * rotation[row][second] for row in range(3)),
                    Fraction(0),
                )
                if product != Fraction(first == second):
                    raise refuse(
                        "inexact-export",
                        label,
                        "OCCT BRep text requires exact proper-rigid assembly placements.",
                    )
        a, b, c = rotation[0]
        d, e, f = rotation[1]
        g, h, i = rotation[2]
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if determinant != 1:
            raise refuse(
                "inexact-export",
                label,
                "OCCT BRep text requires exact proper-rigid assembly placements.",
            )
        rows: list[tuple[float, ...]] = []
        for row in matrix[:3]:
            values = tuple(float(value) for value in row)
            if any(
                Fraction(value) != exact for value, exact in zip(values, row, strict=True)
            ):
                raise refuse(
                    "inexact-export",
                    label,
                    "An exact assembly placement coefficient is not representable in the BRep text numeric carrier.",
                )
            rows.append(values)
        self.locations.append("1\n" + "\n".join(_numbers(row) for row in rows))
        return len(self.locations)

    def _assembly_root(
        self,
        geometry: BRepGeometry,
        topology: _EncodedTopology,
    ) -> _AssemblyRoot:
        graph = geometry.assembly_graph
        if graph is None:
            graph = BRepAssemblyGraph.single_solids(len(topology.solids))
        if graph.solid_count != len(topology.solids):
            raise refuse(
                "inconsistent-geometry",
                "assembly",
                "Assembly graph solid count must match the encoded B-Rep topology.",
            )
        definitions = {
            definition.definition_id: definition for definition in graph.definitions
        }
        reachable: set[str] = set()
        pending = [
            use.definition_id
            for use in reversed(graph.roots)
            if use.definition_id is not None
        ]
        while pending:
            definition_id = pending.pop()
            if definition_id in reachable:
                continue
            reachable.add(definition_id)
            definition = definitions[definition_id]
            pending.extend(
                use.definition_id
                for use in reversed(definition.uses)
                if use.definition_id is not None
            )
        if reachable != set(definitions):
            raise refuse(
                "inexact-export",
                "assembly",
                "OCCT BRep text cannot preserve unreferenced assembly definitions.",
            )
        records: dict[str, int] = {}
        state: dict[str, int] = {}
        use_targets: dict[tuple[str | None, str], int] = {}
        for root_id in sorted(definitions):
            if state.get(root_id, 0) == 2:
                continue
            stack: list[tuple[str, bool]] = [(root_id, False)]
            while stack:
                definition_id, exiting = stack.pop()
                if exiting:
                    definition = definitions[definition_id]
                    children = []
                    for use in definition.uses:
                        if use.solid_index is not None:
                            target = topology.solids[use.solid_index]
                        else:
                            if use.definition_id is None:
                                raise RuntimeError(
                                    "Validated assembly use lost its definition target."
                                )
                            target = records[use.definition_id]
                        label = assembly_use_label(definition_id, use.use_id)
                        location = self._assembly_location(use.placement, label)
                        children.append(("+", target, location))
                        self.reference_records.append((label, "+", target, location))
                        use_targets[(definition_id, use.use_id)] = target
                    record = self.record("Co", "", children)
                    records[definition_id] = record
                    self.entity_records.append(
                        (f"assembly-definition:{definition_id}", record)
                    )
                    self.path_normalizations.append(
                        ("container", (definition_id,), record)
                    )
                    state[definition_id] = 2
                    continue
                status = state.get(definition_id, 0)
                if status == 2:
                    continue
                if status == 1:
                    raise refuse(
                        "cyclic-reference",
                        definition_id,
                        "Assembly definitions must be acyclic.",
                    )
                state[definition_id] = 1
                stack.append((definition_id, True))
                for use in reversed(definitions[definition_id].uses):
                    child = use.definition_id
                    if child is None:
                        continue
                    child_state = state.get(child, 0)
                    if child_state == 1:
                        raise refuse(
                            "cyclic-reference",
                            child,
                            "Assembly definitions must be acyclic.",
                            (definition_id, child),
                        )
                    if child_state == 0:
                        stack.append((child, False))
        root_references: list[tuple[str, int, int]] = []
        for use in graph.roots:
            if use.solid_index is not None:
                target = topology.solids[use.solid_index]
            else:
                if use.definition_id is None:
                    raise RuntimeError("Validated assembly root lost its target.")
                target = records[use.definition_id]
            label = assembly_use_label(None, use.use_id)
            location = self._assembly_location(use.placement, label)
            root_references.append(("+", target, location))
            self.reference_records.append((label, "+", target, location))
            use_targets[(None, use.use_id)] = target
        pending_paths: list[tuple[str | None, BRepAssemblyUse, tuple[str, ...]]] = [
            (None, use, ()) for use in reversed(graph.roots)
        ]
        while pending_paths:
            owner, use, parent_path = pending_paths.pop()
            path = (*parent_path, use.use_id)
            target = use_targets[(owner, use.use_id)]
            self.path_normalizations.append(("occurrence", path, target))
            if use.definition_id is not None:
                pending_paths.extend(
                    (use.definition_id, child, path)
                    for child in reversed(definitions[use.definition_id].uses)
                )
        if len(root_references) > 1:
            self.path_normalizations.append(
                (
                    "assembly-root",
                    tuple(use.use_id for use in graph.roots),
                    ("single-root-compound",),
                )
            )
        children = [*root_references, *topology.loose]
        if len(children) == 1:
            root = children[0]
        else:
            root = ("+", self.record("Co", "", children), 0)
        return _AssemblyRoot(root)

    def record(
        self, kind: str, geometry: str, children: list[tuple[str, int, int]]
    ) -> int:
        self.records.append((kind, geometry, children))
        return len(self.records) - 1

    def _prepare_carriers(self) -> _PreparedCarriers:
        geometry = self.model.geometry
        if geometry is None:
            raise refuse(
                "inexact-export",
                self.model.source_id,
                "model.geometry must retain native carriers; got None",
            )
        geometry, _, self.approximation_losses = prepare_cad_export_geometry(
            self.model, geometry, self.policy, format_name=_FORMAT
        )
        normalized: list[tuple[AbstractCurve, float]] = []
        for index, curve in enumerate(geometry.curves):
            match curve:
                case AbstractCurve():
                    normalized.append(_normalized_line(curve, f"curve:{index}"))
                case _:
                    raise refuse(
                        "inexact-export",
                        f"curve:{index}",
                        f"curve:{index}.carrier must be concrete after export preparation; got {type(curve).__name__}",
                    )
        for curve, _ in normalized:
            self.curves.append(_curve_record(curve, "curve"))
        self.surface_carriers, self.surface_losses = prepare_cad_export_surfaces(
            self.model.patches, "OCCT BRep text"
        )
        validate_cad_export_exact_splines(
            self.model, self.surface_carriers, "OCCT BRep text"
        )
        surface_factors = []
        for face, patch in enumerate(self.surface_carriers):
            text, factor = _surface_record(patch, f"face:{face}")
            self.surfaces.append(text)
            surface_factors.append(factor)
        if self.tolerances is None:
            self.tolerances = _certified_cad_export_tolerances(
                self.model, _cad_export_gap_surfaces(self.surface_carriers)
            )
        return _PreparedCarriers(
            geometry, tuple(normalized), tuple(surface_factors), self.tolerances
        )

    def _encode_lower_entities(
        self, prepared: _PreparedCarriers
    ) -> _EncodedLowerEntities:
        geometry = prepared.geometry
        vertices = [
            self.record(
                "Ve",
                f"{prepared.tolerances.vertex_bounds[vertex]:.17g}\n{_numbers(point)}\n0 0",
                [],
            )
            for vertex, point in enumerate(np.asarray(geometry.vertex_points))
        ]
        normalized, surface_factors = prepared.normalized, prepared.surface_factors
        ranges = np.asarray(geometry.edge_ranges)
        uses: dict[int, list[tuple[int, int]]] = {}
        for face, loops in enumerate(geometry.face_loops):
            for loop in loops:
                for coedge in loop:
                    uses.setdefault(geometry.coedge_edges[coedge], []).append(
                        (face, coedge)
                    )
        edges = []
        for edge, (curve_index, (start, end)) in enumerate(
            zip(geometry.edge_curves, geometry.edge_vertices, strict=True)
        ):
            factor = 1.0 if curve_index == -1 else normalized[curve_index][1]
            first, last = float(ranges[edge, 0]) * factor, float(ranges[edge, 1]) * factor
            lines = []
            if curve_index != -1:
                lines.append(f"1 {curve_index + 1} 0 {_number(first)} {_number(last)}")
            by_face: dict[int, list[int]] = {}
            for face, coedge in uses.get(edge, []):
                by_face.setdefault(face, []).append(coedge)
            lines.extend(
                self._encode_edge_pcurves(
                    geometry, edge, by_face, surface_factors, factor, first, last
                )
            )
            lines.append("0")
            flag = int(curve_index == -1)
            edges.append(
                self.record(
                    "Ed",
                    f" {prepared.tolerances.edge_bounds[edge]:.17g} 1 1 {flag}\n"
                    + "\n".join(lines),
                    [("+", vertices[start], 0), ("-", vertices[end], 0)],
                )
            )
        return _EncodedLowerEntities(tuple(vertices), tuple(edges))

    def _encode_edge_pcurves(
        self,
        geometry: BRepGeometry,
        edge: int,
        by_face: dict[int, list[int]],
        surface_factors: tuple[np.ndarray, ...],
        factor: float,
        first: float,
        last: float,
    ) -> list[str]:
        lines: list[str] = []
        is_v2 = self.version == "V2"
        for face, coedges in sorted(by_face.items()):
            indices: dict[int, int] = {}
            last_pcurve: AbstractCurve | None = None
            for coedge in coedges:
                raw_pcurve = geometry.pcurves[coedge]
                match raw_pcurve:
                    case AbstractCurve():
                        pcurve = _export_pcurve(
                            raw_pcurve, surface_factors[face], factor, f"coedge:{coedge}"
                        )
                    case _:
                        raise refuse(
                            "inexact-export",
                            f"coedge:{coedge}",
                            f"coedge:{coedge}.pcurve must be concrete after export preparation; got {type(raw_pcurve).__name__}",
                        )
                self.curves2d.append(
                    _pcurve_record(pcurve, first, last, f"coedge:{coedge}")
                )
                indices[geometry.coedge_senses[coedge]] = len(self.curves2d)
                last_pcurve = pcurve
            if len(coedges) == 1:
                head = f"2 {len(self.curves2d)}"
            elif len(coedges) == 2 and set(indices) == {-1, 1}:
                head = f"3 {indices[1]} {indices[-1]} CN"
            else:
                raise refuse(
                    "non-manifold",
                    f"edge:{edge}",
                    f"edge:{edge}.face_uses must contain one coedge or two opposite coedges; got face={face}, coedges={len(coedges)}, senses={tuple(indices)!r}",
                )
            lines.append(f"{head} {face + 1} 0 {_number(first)} {_number(last)}")
            if is_v2:
                points = (
                    eval_curve_host(
                        last_pcurve, np.asarray((first, last), dtype=np.float64)
                    )
                    if last_pcurve is not None
                    else np.empty((0, 2), dtype=np.float64)
                )
                lines.append(_numbers(points))
        return lines

    def _encode_topology(
        self,
        geometry: BRepGeometry,
        lower: _EncodedLowerEntities,
        tolerances: CadExportTolerances,
    ) -> _EncodedTopology:
        vertices, edges = lower.vertices, lower.edges
        orientation = np.asarray(self.model.orientation)
        faces = []
        for face, loops in enumerate(geometry.face_loops):
            wires = [
                self.record(
                    "Wi",
                    "",
                    [
                        (
                            "+" if geometry.coedge_senses[c] > 0 else "-",
                            edges[geometry.coedge_edges[c]],
                            0,
                        )
                        for c in loop
                    ],
                )
                for loop in loops
            ]
            faces.append(
                self.record(
                    "Fa",
                    f"0 {tolerances.face_bounds[face]:.17g} {face + 1} 0",
                    [("+", wire, 0) for wire in wires],
                )
            )
        shells = []
        in_shell = set()
        for members, signs in zip(
            geometry.shell_faces, geometry.shell_orientations, strict=True
        ):
            in_shell.update(members)
            edge_uses: dict[int, list[int]] = {}
            for face, sign in zip(members, signs, strict=True):
                face_sign = int(sign) * int(orientation[face])
                for loop in geometry.face_loops[face]:
                    for coedge in loop:
                        edge = geometry.coedge_edges[coedge]
                        if geometry.edge_curves[edge] < 0:
                            continue
                        edge_uses.setdefault(edge, []).append(
                            face_sign * int(geometry.coedge_senses[coedge])
                        )
            is_closed = bool(edge_uses) and all(
                sorted(senses) == [-1, 1] for senses in edge_uses.values()
            )
            shell_record = self.record(
                "Sh",
                "",
                [
                    ("+" if sign * orientation[face] > 0 else "-", faces[face], 0)
                    for face, sign in zip(members, signs, strict=True)
                ],
            )
            self.record_flags[shell_record] = "0101100" if is_closed else "0101000"
            shells.append(shell_record)
        solids = [
            self.record("So", "", [("+", shells[shell], 0) for shell in group])
            for group in geometry.solid_shells
        ]
        for kind, records_ in (
            ("vertex", vertices),
            ("edge", edges),
            ("face", faces),
            ("shell", shells),
            ("solid", solids),
        ):
            self.entity_records.extend(
                (f"{kind}:{index}", record) for index, record in enumerate(records_)
            )
        in_solid = {shell for group in geometry.solid_shells for shell in group}
        roots: list[tuple[str, int, int]] = []
        roots.extend(
            ("+", shell, 0) for index, shell in enumerate(shells) if index not in in_solid
        )
        roots.extend(
            ("+" if orientation[face] > 0 else "-", faces[face], 0)
            for face in range(len(faces))
            if face not in in_shell
        )
        bound_edges = set(geometry.coedge_edges)
        roots.extend(
            ("+", edge, 0) for index, edge in enumerate(edges) if index not in bound_edges
        )
        bound_vertices = {vertex for pair in geometry.edge_vertices for vertex in pair}
        roots.extend(
            ("+", vertex, 0)
            for index, vertex in enumerate(vertices)
            if index not in bound_vertices
        )
        return _EncodedTopology(tuple(solids), tuple(roots))

    def encode(self) -> bytes:
        prepared = self._prepare_carriers()
        geometry = prepared.geometry
        lower = self._encode_lower_entities(prepared)
        topology = self._encode_topology(geometry, lower, prepared.tolerances)
        orientation, root, location = self._assembly_root(geometry, topology).reference
        self._root_tuple = (orientation, root, location)
        self.reference_records.append(("root", orientation, root, location))
        return self._text(root, orientation, location)

    def render_with_tolerances(
        self, tolerances: CadExportTolerances, drafted: bytes, /
    ) -> bytes:
        """Patch entity tolerances in-place and re-render text without re-encoding carriers."""
        if (
            self.tolerances is not None
            and tolerances.vertex_bounds == self.tolerances.vertex_bounds
            and tolerances.edge_bounds == self.tolerances.edge_bounds
            and tolerances.face_bounds == self.tolerances.face_bounds
        ):
            self.tolerances = tolerances
            return drafted
        self.tolerances = tolerances
        for label, rec_idx in self.entity_records:
            kind, _, idx_str = label.partition(":")
            if kind == "vertex":
                rec_kind, geom, children = self.records[rec_idx]
                _, rest = geom.split("\n", 1)
                tol = tolerances.vertex_bounds[int(idx_str)]
                self.records[rec_idx] = (rec_kind, f"{tol:.17g}\n{rest}", children)
            elif kind == "edge":
                rec_kind, geom, children = self.records[rec_idx]
                _, rest = geom.lstrip(" ").split(" ", 1)
                tol = tolerances.edge_bounds[int(idx_str)]
                self.records[rec_idx] = (rec_kind, f" {tol:.17g} {rest}", children)
            elif kind == "face":
                rec_kind, geom, children = self.records[rec_idx]
                parts = geom.split(" ")
                tol = tolerances.face_bounds[int(idx_str)]
                self.records[rec_idx] = (
                    rec_kind,
                    f"{parts[0]} {tol:.17g} {parts[2]} {parts[3]}",
                    children,
                )
        if self._root_tuple is None:
            raise RuntimeError("BRep text writer must encode before updating tolerances.")
        orientation, root, location = self._root_tuple
        return self._text(root, orientation, location)

    def _text(self, root: int, orientation: str, location: int) -> bytes:
        count = len(self.records)
        flags = {
            "Ve": "0101101",
            "Ed": "0101000",
            "Wi": "0101100",
            "Fa": "0101000",
            "Sh": "0101100",
            "So": "0100000",
            "Co": "1100000",
        }
        if count > 0 and _native_codecs.mesh_io_available("phx_mc_brep_text_serialize"):
            kind_codes = {
                "Ve": 0,
                "Ed": 1,
                "Wi": 2,
                "Fa": 3,
                "Sh": 4,
                "So": 5,
                "CS": 6,
                "Co": 7,
            }
            ori_codes = {"+": 0, "-": 1, "i": 2, "e": 3}
            match self.version:
                case "V1":
                    ver_code = 1
                case "V2":
                    ver_code = 2
                case "V3":
                    ver_code = 3
                case _ as unreachable_ver:
                    assert_never(unreachable_ver)
            rec_kinds = np.asarray(
                [kind_codes[kind] for kind, _, _ in self.records], dtype=np.int32
            )
            rec_geoms = [geom.encode("ascii") for _, geom, _ in self.records]
            rec_flags = "".join(
                self.record_flags.get(rec_i, flags[kind])
                for rec_i, (kind, _, _) in enumerate(self.records)
            ).encode("ascii")
            child_offs = [0]
            child_oris: list[int] = []
            child_recs: list[int] = []
            child_locs: list[int] = []
            for _, _, children in self.records:
                for orient, rec_idx, loc in children:
                    child_oris.append(ori_codes[orient])
                    child_recs.append(rec_idx)
                    child_locs.append(loc)
                child_offs.append(len(child_oris))
            serialized = _native_codecs.brep_text_serialize(
                version=ver_code,
                root_orientation=ori_codes[orientation],
                root_record_index=root,
                root_location=location,
                locations=[item.encode("ascii") for item in self.locations],
                curves2d=[item.encode("ascii") for item in self.curves2d],
                curves3d=[item.encode("ascii") for item in self.curves],
                surfaces=[item.encode("ascii") for item in self.surfaces],
                record_kinds=rec_kinds,
                record_geoms=rec_geoms,
                record_flags_7=rec_flags,
                record_child_offsets=np.asarray(child_offs, dtype=np.int64),
                child_orientations=np.asarray(child_oris, dtype=np.int32),
                child_record_indices=np.asarray(child_recs, dtype=np.int64),
                child_locations=np.asarray(child_locs, dtype=np.int64),
            )
            if serialized is not None:
                return serialized

        header = {
            "V1": "CASCADE Topology V1, (c) Matra-Datavision",
            "V2": "CASCADE Topology V2, (c) Matra-Datavision",
            "V3": "CASCADE Topology V3, (c) Open Cascade",
        }[self.version]
        parts = [_DRAWABLE, "", header]
        parts.append(f"Locations {len(self.locations)}")
        parts.extend(self.locations)
        parts.append(f"Curve2ds {len(self.curves2d)}")
        parts.extend(self.curves2d)
        parts.append(f"Curves {len(self.curves)}")
        parts.extend(self.curves)
        parts.extend(("Polygon3D 0", "PolygonOnTriangulations 0"))
        parts.append(f"Surfaces {len(self.surfaces)}")
        parts.extend(self.surfaces)
        parts.extend(("Triangulations 0", "", f"TShapes {count}"))
        for record_index, (kind, geometry, children) in enumerate(self.records):
            references = " ".join(
                f"{orient}{count - index} {loc}" for orient, index, loc in children
            )
            parts.extend(
                (
                    kind,
                    geometry,
                    "",
                    self.record_flags.get(record_index, flags[kind]),
                    f"{references} *".lstrip(),
                )
            )
        parts.extend(("", f"{orientation}{count - root} {location}", ""))
        return "\n".join(parts).encode("ascii")


def _reread_tolerances(
    model: BRepModel, writer: _Writer, data: bytes, /
) -> CadExportTolerances:
    contract = model.coordinate_contract
    reread = decode_brep_text_bytes(
        data,
        CadImportPolicy(contract, pcurve_fit=None),
        source_length_unit=contract.length_unit,
    )
    evidence = reread.tolerance_evidence
    if evidence is None:
        raise RuntimeError("BRep text import must carry tolerance evidence; got None")
    certified = {
        (entity.kind, entity.index): bound
        for entity, bound in zip(
            evidence.entities, evidence.certified_bounds, strict=True
        )
    }
    by_tshape: dict[str, float | None] = {}
    for label, external in reread.provenance:
        kind, _, index = label.partition(":")
        if kind not in _NATIVE_TSHAPE_KINDS:
            continue
        tshape = external.split(" ", 1)[0]
        bound = certified.get((kind, int(index)))
        previous = by_tshape.get(tshape, 0.0)
        by_tshape[tshape] = (
            None if bound is None or previous is None else max(previous, bound)
        )
    source = writer.tolerances
    if source is None:
        raise RuntimeError("BRep text writer must hold its source tolerances.")
    written = dict(writer.provenance())
    rows: list[tuple[float, ...]] = []
    for kind, bounds in (
        ("vertex", source.vertex_bounds),
        ("edge", source.edge_bounds),
        ("face", source.face_bounds),
    ):
        row: list[float] = []
        for index, bound in enumerate(bounds):
            tshape = written[f"{kind}:{index}"].split(" ", 1)[0]
            reread_bound = by_tshape.get(tshape)
            if reread_bound is None:
                raise refuse(
                    "inexact-export",
                    f"{kind}:{index}",
                    f"CadExportTolerances.{kind}_bounds must have certified gap evidence on the reread text; got none for {tshape}",
                )
            row.append(_written_upper_bound(max(bound, reread_bound)))
        rows.append(tuple(row))
    return CadExportTolerances(
        vertex_bounds=rows[0],
        edge_bounds=rows[1],
        face_bounds=rows[2],
        uncertainty=max((value for row in rows for value in row), default=0.0),
    )


def _has_rational_radical_carrier_value(value: object, /) -> bool:
    pending = [value]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, RadicalElement):
            try:
                rational = rational_coefficient(
                    current, role="BRep-text exact coefficient"
                )
            except ValueError:
                continue
            if Fraction.from_float(float(rational)) == rational:
                return True
            continue
        if isinstance(current, (tuple, list, dict)) or (
            is_dataclass(current) and not isinstance(current, type)
        ):
            identity = id(current)
            if identity in seen:
                continue
            seen.add(identity)
        if isinstance(current, (tuple, list)):
            pending.extend(current)
        elif isinstance(current, dict):
            pending.extend(current.values())
        elif is_dataclass(current) and not isinstance(current, type):
            for item in fields(current):
                pending.append(attrgetter(item.name)(current))
    return False


def _brep_text_scalar_identity_losses(model: BRepModel, /) -> tuple[AdapterLoss, ...]:
    geometry = model.geometry
    if geometry is None or not any(
        _has_rational_radical_carrier_value(carrier)
        for carrier in (*geometry.curves, *geometry.pcurves, *model.patches)
    ):
        return ()
    return (
        AdapterLoss(
            "geometry.exact-scalar-representation",
            "export",
            "transformed",
            "BRep text records numeric carrier coefficients, not rational-valued RadicalElement wrappers; importing regenerates equivalent numeric carriers without retaining that source carrier-tree identity.",
            changes_interpretation=True,
        ),
    )


@checked
def write_brep_text(
    model: BRepModel,
    path: str | os.PathLike[str],
    /,
    *,
    policy: CadExportPolicy | None = None,
    version: BRepTextVersion = "V3",
    mode: PublicationMode = "exclusive",
) -> CadExportResult:
    """Atomically publish native carriers as an OCCT BRep text file."""
    policy_ = CadExportPolicy() if policy is None else policy
    version_ = parse(version, BRepTextVersion, "version")
    try:
        writer = _Writer(model, version_, policy_)
        drafted = writer.encode()
        reread_tols = _reread_tolerances(model, writer, drafted)
        data = writer.render_with_tolerances(reread_tols, drafted)
    except CadInterchangeError as error:
        if error.refusal.chain:
            raise
        raise refuse(
            error.refusal.reason,
            error.refusal.entity,
            error.refusal.message,
            (f"model:{model.model_id}", error.refusal.entity),
        ) from error
    digest = hashlib.sha256(data).hexdigest()
    publish_bytes(path, data, maximum_bytes=len(data), mode=mode)
    counts = {kind: 0 for kind in ("Ve", "Ed", "Wi", "Fa", "Sh", "So", "Co")}
    for kind, _, _ in writer.records:
        counts[kind] += 1
    losses = tuple(
        AdapterLoss(
            f"{kind}-path:{json.dumps(source, ensure_ascii=True, separators=(',', ':'))}",
            "export",
            "transformed",
            f"BRep text stores topology, not source identifiers: {source!r} -> {target!r}.",
            changes_interpretation=True,
        )
        for kind, source, target in writer.resolved_path_normalizations()
    )
    report = build_cad_export_report(
        model,
        digest,
        policy_,
        format_name=_FORMAT,
        qualifiers={
            "profile": f"cascade-topology-{version_}",
            "entity-tolerance-evidence": "certified-brep-gaps of source and reread carriers; outward decimal rounding",
        },
        target_id=digest,
        stage="adapter",
        extra_losses=(
            *losses,
            *writer.approximation_losses,
            *writer.surface_losses,
            *cad_export_physical_tag_losses(
                model, writer.surface_carriers, "OCCT BRep text"
            ),
            *_brep_text_scalar_identity_losses(model),
            *cad_export_pole_identity_losses(
                writer.surface_carriers, "OCCT BRep text", "record-ordinal"
            ),
        ),
        waiver_format_name="OCCT BRep text",
        coordinate_mapping=(
            f"length unit {model.coordinate_contract.length_unit.symbol} (not recorded by the format)",
        ),
        preserved_fields=(
            "exact-carriers",
            "p-curves",
            "oriented-topology",
            "assembly-definitions",
            "assembly-uses",
        ),
        assumptions=(
            "planes, lines, cones and extrusions are written in OCCT's parameterization",
            canonical_fingerprint(
                {"kind": "brep-text-export", "policy": policy_.policy_id}
            ),
        ),
    )
    return CadExportResult(
        Path(path).expanduser().resolve(),
        _FORMAT,
        f"cascade-topology-{version_}",
        report,
        tuple(sorted(counts.items())),
        writer.provenance(),
    )
