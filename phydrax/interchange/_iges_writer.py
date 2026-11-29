#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic IGES 5.3 B-Rep writer."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from fractions import Fraction
from math import cos, degrees, isfinite, sin
from pathlib import Path
from typing import assert_never, final

import numpy as np

from .._publication import PublicationMode, publish_bytes
from .._strict import StrictModule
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
    LineCurve,
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ..typing import checked, ConvertibleToArray
from ._cad_carriers import orthonormal_frame
from ._cad_curves import (
    eval_curve_host,
    eval_surface_with_tangents_host,
    explicit_carrier,
    natural_box,
)
from ._cad_policy import (
    assembly_use_label,
    build_cad_export_report,
    CadExportPolicy,
    CadExportResult,
    refuse,
)
from ._cad_stage import (
    cad_export_assembly_identifier_losses,
    cad_export_pole_identity_losses,
    prepare_cad_export_geometry,
    prepare_cad_export_surfaces,
    validate_cad_export_exact_splines,
)
from ._iges_codec import _FORMAT, _SCHEMA, _UNITS
from ._report import AdapterLoss


def _real_text(value: float, /) -> str:
    number = float(value)
    if not isfinite(number):
        raise refuse(
            "inexact-export",
            "number",
            f"iges.export.number must be finite; got {number!r}",
        )
    text = repr(number).upper()
    mantissa, _, exponent = text.partition("E")
    if "." not in mantissa:
        mantissa += "."
    return mantissa + ("E" + exponent if exponent else "")


def _fraction_text(value: Fraction, label: str, /) -> str:
    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        raise refuse(
            "inexact-export",
            label,
            "IGES real fields must exactly represent rational placement coefficients; got a nonterminating decimal.",
        )
    places = max(twos, fives)
    numerator = value.numerator * (2 ** (places - twos)) * (5 ** (places - fives))
    sign = "-" if numerator < 0 else ""
    digits = str(abs(numerator))
    if places == 0:
        return f"{sign}{digits}."
    if len(digits) <= places:
        digits = "0" * (places + 1 - len(digits)) + digits
    text = f"{digits[:-places]}.{digits[-places:]}".rstrip("0").rstrip(".")
    return f"{sign}{text}"


def _hollerith(text: str, /) -> str:
    if any(ord(character) < 32 or ord(character) > 126 for character in text):
        raise refuse(
            "inexact-export",
            "text",
            "iges.export.text must contain printable ASCII; got a nonprintable or non-ASCII character",
        )
    return f"{len(text)}H{text}"


_DIRECTORY_RECORDS = 2
_PARAMETER_COLUMNS = 64
_GLOBAL_COLUMNS = 72
_MAXIMUM_RECORD_SEQUENCE = 10**7 - 1
_MAXIMUM_DIRECTORY_ENTITIES = (10**7 - 1) // _DIRECTORY_RECORDS


def _iges_directory_label(value: str, /) -> str | None:
    if (
        not value
        or len(value) > 8
        or value != value.strip()
        or any(ord(character) < 32 or ord(character) > 126 for character in value)
    ):
        return None
    return value


@dataclass(slots=True)
class _Out:
    number: int
    entity_type: int
    parameters: list[str]
    form: int = 0
    transform: _Out | None = None
    root: bool = False
    entity_label: str = ""

    def __str__(self) -> str:
        return str(self.number)


@final
class _EdgeEntities(StrictModule):
    vertex_list: _Out
    edge_list: _Out
    edge_index: dict[int, int]


@final
class _FaceEntities(StrictModule):
    faces: tuple[_Out, ...]
    frame_signs: tuple[int, ...]


@final
class _RootEntities(StrictModule):
    shells: tuple[_Out, ...]
    solids: tuple[_Out, ...]


@final
class _ParameterFrame(StrictModule):
    matrix: np.ndarray
    shift: np.ndarray


@dataclass(slots=True)
class _IgesWriter:
    model: BRepModel
    policy: CadExportPolicy
    entities: list[_Out] = field(default_factory=list)
    assembly_provenance: list[tuple[str, str]] = field(default_factory=list)
    surface_carriers: tuple[AbstractSurfacePatch, ...] = field(init=False)
    surface_losses: tuple[AdapterLoss, ...] = field(init=False)
    approximation_losses: tuple[AdapterLoss, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        self.surface_carriers, self.surface_losses = prepare_cad_export_surfaces(
            self.model.patches, "IGES"
        )
        validate_cad_export_exact_splines(self.model, self.surface_carriers, "IGES")

    def add(
        self,
        entity_type: int,
        parameters: list[str],
        form: int = 0,
        transform: _Out | None = None,
        *,
        entity_label: str = "",
    ) -> _Out:
        if len(self.entities) >= _MAXIMUM_DIRECTORY_ENTITIES:
            raise refuse(
                "inexact-export",
                "export",
                "IGES seven-digit directory pointers cannot represent another entity.",
            )
        entity = _Out(
            _DIRECTORY_RECORDS * len(self.entities) + 1,
            entity_type,
            parameters,
            form,
            transform,
            entity_label=entity_label,
        )
        self.entities.append(entity)
        return entity

    def provenance(self, /) -> tuple[tuple[str, str], ...]:
        return tuple(self.assembly_provenance)

    def reals(self, values: ConvertibleToArray) -> list[str]:
        return [_real_text(v) for v in np.asarray(values, dtype=np.float64).reshape(-1)]

    def transform(
        self,
        origin: ConvertibleToArray,
        first: ConvertibleToArray,
        second: ConvertibleToArray,
        label: str,
    ) -> _Out:
        first_values = np.asarray(first, dtype=np.float64)
        second_values = np.asarray(second, dtype=np.float64)
        first_, second_, normal = orthonormal_frame(first_values, second_values, label)
        rotation = np.stack((first_, second_, normal), axis=1)
        matrix = np.concatenate((rotation, np.asarray(origin)[:, None]), axis=1)
        return self.add(124, self.reals(matrix))

    def point(self, value: ConvertibleToArray) -> _Out:
        return self.add(116, self.reals(value))

    def direction(self, value: ConvertibleToArray) -> _Out:
        return self.add(123, self.reals(value))

    def curve(self, curve: AbstractCurve, first: float, last: float, label: str) -> _Out:
        curve = explicit_carrier(curve)
        match curve:
            case LineCurve():
                ends = eval_curve_host(curve, np.asarray((first, last), dtype=np.float64))
                return self.add(110, self.reals(ends))
            case CircleCurve():
                transform = self.transform(
                    np.asarray(curve.center), curve.first_axis, curve.second_axis, label
                )
                radius = float(curve.radius)
                start = radius * np.asarray((cos(first), sin(first)), dtype=np.float64)
                end = radius * np.asarray((cos(last), sin(last)), dtype=np.float64)
                if last - first == 2.0 * np.pi:
                    end = start
                return self.add(
                    100, self.reals((0.0, 0.0, 0.0, *start, *end)), transform=transform
                )
            case EllipseCurve():
                transform = self.transform(
                    np.asarray(curve.center), curve.first_axis, curve.second_axis, label
                )
                a, b = float(curve.first_radius), float(curve.second_radius)
                start = np.asarray((a * cos(first), b * sin(first)), dtype=np.float64)
                end = np.asarray((a * cos(last), b * sin(last)), dtype=np.float64)
                if last - first == 2.0 * np.pi:
                    end = start
                return self.add(
                    104,
                    self.reals(
                        (b * b, 0.0, a * a, 0.0, 0.0, -a * a * b * b, 0.0, *start, *end)
                    ),
                    form=1,
                    transform=transform,
                )
            case BSplineCurve():
                points = np.asarray(curve.control_points)
                weights = np.asarray(curve.weights)
                polynomial = int(bool(np.all(weights == 1.0)))
                header = [
                    str(points.shape[0] - 1),
                    str(curve.degree),
                    "0",
                    "0",
                    str(polynomial),
                    "0",
                ]
                return self.add(
                    126,
                    header
                    + self.reals(curve.knots)
                    + self.reals(weights)
                    + self.reals(points)
                    + self.reals((first, last, 0.0, 0.0, 0.0)),
                )
            case _:
                raise refuse(
                    "inexact-export",
                    label,
                    f"iges.export.curve must have a supported IGES entity; got {type(curve).__name__}",
                )

    def surface(self, patch: AbstractSurfacePatch, box: np.ndarray, label: str) -> _Out:
        match patch:
            case PlanePatch():
                first_raw = np.asarray(patch.first_axis)
                second_raw = np.asarray(patch.second_axis)
                first, _, normal = orthonormal_frame(
                    first_raw / np.linalg.norm(first_raw),
                    second_raw / np.linalg.norm(second_raw),
                    label,
                )
                return self.add(
                    190,
                    [
                        str(self.point(patch.origin)),
                        str(self.direction(normal)),
                        str(self.direction(first)),
                    ],
                    form=1,
                )
            case CylinderPatch() | ConePatch() | SpherePatch() | TorusPatch():
                first, _, _ = orthonormal_frame(
                    patch.first_axis, patch.second_axis, label
                )
                axis = np.asarray(patch.axis)
                reference = str(self.direction(first))
                match patch:
                    case CylinderPatch():
                        return self.add(
                            192,
                            [
                                str(self.point(patch.origin)),
                                str(self.direction(axis)),
                                _real_text(float(patch.radius)),
                                reference,
                            ],
                            form=1,
                        )
                    case ConePatch():
                        return self.add(
                            194,
                            [
                                str(self.point(patch.origin)),
                                str(self.direction(axis)),
                                _real_text(float(patch.reference_radius)),
                                _real_text(degrees(float(patch.semi_angle))),
                                reference,
                            ],
                            form=1,
                        )
                    case SpherePatch():
                        return self.add(
                            196,
                            [
                                str(self.point(patch.center)),
                                _real_text(float(patch.radius)),
                                str(self.direction(axis)),
                                reference,
                            ],
                            form=1,
                        )
                    case TorusPatch():
                        return self.add(
                            198,
                            [
                                str(self.point(patch.center)),
                                str(self.direction(axis)),
                                _real_text(float(patch.major_radius)),
                                _real_text(float(patch.minor_radius)),
                                reference,
                            ],
                            form=1,
                        )
                    case _:
                        assert_never(patch)
            case BSplineSurfacePatch():
                points = np.asarray(patch.control_points)
                weights = np.asarray(patch.weights)
                polynomial = int(bool(np.all(weights == 1.0)))
                u_knots, v_knots = np.asarray(patch.u_knots), np.asarray(patch.v_knots)
                header = [
                    str(points.shape[0] - 1),
                    str(points.shape[1] - 1),
                    str(patch.u_degree),
                    str(patch.v_degree),
                    "0",
                    "0",
                    str(polynomial),
                    "0",
                    "0",
                ]
                domain = (
                    u_knots[patch.u_degree],
                    u_knots[-patch.u_degree - 1],
                    v_knots[patch.v_degree],
                    v_knots[-patch.v_degree - 1],
                )
                return self.add(
                    128,
                    header
                    + self.reals(u_knots)
                    + self.reals(v_knots)
                    + self.reals(weights.T)
                    + self.reals(points.transpose(1, 0, 2))
                    + self.reals(domain),
                )
            case RevolutionSurface():
                origin = np.asarray(patch.axis_origin)
                axis = self.add(
                    110,
                    self.reals((*origin, *(origin - np.asarray(patch.axis_direction)))),
                )
                generatrix = self.curve(
                    patch.curve, float(box[0, 1]), float(box[1, 1]), label
                )
                turn = 2.0 * np.pi
                return self.add(
                    120,
                    [
                        str(axis),
                        str(generatrix),
                        *self.reals((turn - box[1, 0], turn - box[0, 0])),
                    ],
                )
            case ExtrusionSurface():
                first, last = float(box[0, 0]), float(box[1, 0])
                curve = explicit_carrier(patch.curve)
                directrix = self.curve(curve, first, last, label)
                end = eval_curve_host(curve, first) + np.asarray(
                    patch.direction, dtype=np.float64
                )
                return self.add(122, [str(directrix), *self.reals(end)])
            case OffsetSurface():
                if float(patch.distance) == 0.0:
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.offset_distance must be nonzero; got zero",
                    )
                basis = self.surface(patch.base, box, label)
                domain = natural_box(patch.base)
                midpoint = (
                    np.mean(domain, axis=0)
                    if np.all(np.isfinite(domain))
                    else np.zeros(2, dtype=np.float64)
                )
                _, du, dv = eval_surface_with_tangents_host(patch.base, midpoint[None, :])
                normal = np.cross(du[0], dv[0])
                magnitude = float(np.linalg.norm(normal))
                if not isfinite(magnitude) or magnitude == 0.0:
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.offset_normal must be regular; got a zero or nonfinite normal",
                    )
                return self.add(
                    140,
                    [
                        *self.reals(normal / magnitude),
                        _real_text(float(patch.distance)),
                        str(basis),
                    ],
                )
            case _:
                raise refuse(
                    "inexact-export",
                    label,
                    f"iges.export.surface must have a supported IGES entity; got {type(patch).__name__}",
                )

    def _parameter_frame(
        self, patch: AbstractSurfacePatch, box: np.ndarray, label: str
    ) -> _ParameterFrame:
        while isinstance(patch, OffsetSurface):
            patch = patch.base
        matrix, shift = np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
        match patch:
            case PlanePatch():
                first_raw = np.asarray(patch.first_axis)
                second_raw = np.asarray(patch.second_axis)
                axis, second, _ = orthonormal_frame(
                    first_raw / np.linalg.norm(first_raw),
                    second_raw / np.linalg.norm(second_raw),
                    label,
                )
                matrix = np.stack((axis, second)) @ np.stack(
                    (first_raw, second_raw), axis=1
                )
            case CylinderPatch() | ConePatch() | SpherePatch() | TorusPatch():
                first_axis, second_axis, _ = orthonormal_frame(
                    patch.first_axis, patch.second_axis, label
                )
                external_second = np.cross(np.asarray(patch.axis), first_axis)
                handedness = float(external_second @ second_axis)
                if abs(abs(handedness) - 1.0) > 1.0e-9:
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.surface_frame must align with its axis; got a misaligned frame",
                    )
                matrix[0, 0] = (1.0 if handedness > 0.0 else -1.0) * degrees(1.0)
                match patch:
                    case SpherePatch():
                        matrix[1, 1] = degrees(1.0)
                    case TorusPatch():
                        matrix[1, 1] = degrees(1.0)
                        matrix = matrix[::-1]
                    case _:
                        pass
            case ExtrusionSurface(curve=LineCurve() as directrix):
                matrix[0, 0] = float(np.linalg.norm(np.asarray(directrix.direction)))
                shift[0] = -float(box[0, 0]) * matrix[0, 0]
            case RevolutionSurface():
                if isinstance(explicit_carrier(patch.curve), LineCurve):
                    scale = 1.0 / float(box[1, 1] - box[0, 1])
                    matrix = np.asarray(((0.0, scale), (-1.0, 0.0)), dtype=np.float64)
                    shift = np.asarray(
                        (-float(box[0, 1]) * scale, 2.0 * np.pi), dtype=np.float64
                    )
                else:
                    matrix = np.asarray(((0.0, 1.0), (-1.0, 0.0)), dtype=np.float64)
                    shift = np.asarray((0.0, 2.0 * np.pi), dtype=np.float64)
            case _:
                pass
        return _ParameterFrame(matrix, shift)

    def parameter_curve(
        self,
        curve: AbstractCurve,
        patch: AbstractSurfacePatch,
        box: np.ndarray,
        edge_curve: AbstractCurve | None,
        first: float,
        last: float,
        label: str,
    ) -> _Out:
        frame = self._parameter_frame(patch, box, label)
        matrix, shift = frame.matrix, frame.shift
        parameter_first, parameter_last = first, last
        if isinstance(edge_curve, LineCurve):
            parameter_first = 0.0
            parameter_last = (last - first) * float(
                np.linalg.norm(np.asarray(edge_curve.direction))
            )
        match curve:
            case LineCurve():
                uv = (
                    eval_curve_host(curve, np.asarray((first, last), dtype=np.float64))
                    @ matrix.T
                    + shift
                )
                points = np.pad(uv, ((0, 0), (0, 1)))
                output: AbstractCurve = BSplineCurve(
                    points,
                    np.ones(2, dtype=np.float64),
                    [parameter_first, parameter_first, parameter_last, parameter_last],
                    1,
                )
            case BSplineCurve():
                points = np.asarray(curve.control_points) @ matrix.T + shift
                knots = parameter_first + (np.asarray(curve.knots) - first) * (
                    (parameter_last - parameter_first) / (last - first)
                )
                output = BSplineCurve(
                    np.pad(points, ((0, 0), (0, 1))), curve.weights, knots, curve.degree
                )
            case CircleCurve() | EllipseCurve():
                if (parameter_first, parameter_last) != (first, last):
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.conic_parameters must retain their angular interval; got affine reparameterization",
                        (label,),
                    )
                center = matrix @ np.asarray(curve.center) + shift
                axis1, axis2 = (
                    matrix @ np.asarray(curve.first_axis),
                    matrix @ np.asarray(curve.second_axis),
                )
                norm1, norm2 = float(np.linalg.norm(axis1)), float(np.linalg.norm(axis2))
                if abs(float(axis1 @ axis2)) > 1.0e-12 * norm1 * norm2:
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.conic_axes must be orthogonal; got a skew UV image",
                        (label,),
                    )
                radius1 = (
                    float(curve.radius)
                    if isinstance(curve, CircleCurve)
                    else float(curve.first_radius)
                )
                radius2 = (
                    float(curve.radius)
                    if isinstance(curve, CircleCurve)
                    else float(curve.second_radius)
                )
                output = EllipseCurve(
                    np.pad(center, (0, 1)),
                    np.pad(axis1 / norm1, (0, 1)),
                    np.pad(axis2 / norm2, (0, 1)),
                    norm1 * radius1,
                    norm2 * radius2,
                )
            case _:
                raise refuse(
                    "inexact-export",
                    label,
                    f"iges.export.pcurve must have a supported IGES entity; got {type(curve).__name__}",
                    (label,),
                )
        return self.curve(output, parameter_first, parameter_last, label)

    def _edge_entities(self, geometry: BRepGeometry) -> _EdgeEntities:
        points = np.asarray(geometry.vertex_points)
        vertex_list = self.add(502, [str(points.shape[0]), *self.reals(points)], form=1)
        ranges = np.asarray(geometry.edge_ranges)
        edge_rows: list[str] = []
        edge_index: dict[int, int] = {}
        for edge, (curve_index, (start, end)) in enumerate(
            zip(geometry.edge_curves, geometry.edge_vertices, strict=True)
        ):
            if curve_index == -1:
                continue
            carrier = geometry.curves[curve_index]
            match carrier:
                case AbstractCurve():
                    curve = self.curve(
                        explicit_carrier(carrier),
                        float(ranges[edge, 0]),
                        float(ranges[edge, 1]),
                        f"edge:{edge}",
                    )
                case _:
                    raise refuse(
                        "inexact-export",
                        f"edge:{edge}",
                        "iges.export.edge must have an explicit curve carrier; got an implicit carrier",
                        (f"edge:{edge}",),
                    )
            edge_rows.extend(
                (
                    str(curve),
                    str(vertex_list),
                    str(start + 1),
                    str(vertex_list),
                    str(end + 1),
                )
            )
            edge_index[edge] = len(edge_index) + 1
        edge_list = self.add(504, [str(len(edge_index)), *edge_rows], form=1)
        return _EdgeEntities(vertex_list, edge_list, edge_index)

    def _coedge_row(
        self,
        geometry: BRepGeometry,
        edges: _EdgeEntities,
        face: int,
        coedge: int,
        frame_sign: int,
        box: np.ndarray,
        interval: np.ndarray,
    ) -> list[str]:
        edge = geometry.coedge_edges[coedge]
        agrees = "1" if frame_sign * geometry.coedge_senses[coedge] > 0 else "0"
        first, last = (float(value) for value in interval)
        pcurve = geometry.pcurves[coedge]
        match pcurve:
            case AbstractCurve():
                pass
            case _:
                raise refuse(
                    "inexact-export",
                    f"coedge:{coedge}",
                    "iges.export.pcurve must have an explicit curve carrier; got an implicit carrier",
                    (f"face:{face}", f"coedge:{coedge}"),
                )
        if edge in edges.edge_index:
            edge_curve = geometry.curves[geometry.edge_curves[edge]]
            match edge_curve:
                case AbstractCurve():
                    pass
                case _:
                    raise refuse(
                        "inexact-export",
                        f"edge:{edge}",
                        "iges.export.edge must have an explicit curve carrier; got an implicit carrier",
                        (f"face:{face}", f"edge:{edge}"),
                    )
        else:
            edge_curve = None
            if agrees == "0":
                pcurve = explicit_carrier(pcurve)
                match pcurve:
                    case LineCurve():
                        pcurve = LineCurve(
                            np.asarray(pcurve.origin)
                            + (first + last) * np.asarray(pcurve.direction),
                            -np.asarray(pcurve.direction),
                        )
                    case BSplineCurve():
                        pcurve = BSplineCurve(
                            np.asarray(pcurve.control_points)[::-1],
                            np.asarray(pcurve.weights)[::-1],
                            first + last - np.asarray(pcurve.knots)[::-1],
                            pcurve.degree,
                        )
                    case _:
                        raise refuse(
                            "inexact-export",
                            f"coedge:{coedge}",
                            "iges.export.vertex_pcurve must support reversed parameterization; got an unsupported carrier",
                            (f"face:{face}", f"coedge:{coedge}"),
                        )
            agrees = "1"
        pointer = self.parameter_curve(
            explicit_carrier(pcurve),
            self.surface_carriers[face],
            box,
            None if edge_curve is None else explicit_carrier(edge_curve),
            first,
            last,
            f"coedge:{coedge}",
        )
        if edge in edges.edge_index:
            return [
                "0",
                str(edges.edge_list),
                str(edges.edge_index[edge]),
                agrees,
                "1",
                "0",
                str(pointer),
            ]
        return [
            "1",
            str(edges.vertex_list),
            str(geometry.edge_vertices[edge][0] + 1),
            agrees,
            "1",
            "0",
            str(pointer),
        ]

    def _face_entities(
        self, geometry: BRepGeometry, edges: _EdgeEntities
    ) -> _FaceEntities:
        faces: list[_Out] = []
        frame_signs: list[int] = []
        bounds = np.asarray(self.model.parameter_bounds)
        ranges = np.asarray(geometry.edge_ranges)
        for face, loops in enumerate(geometry.face_loops):
            surface = self.surface(
                self.surface_carriers[face], bounds[face], f"face:{face}"
            )
            patch = self.surface_carriers[face]
            while isinstance(patch, OffsetSurface):
                patch = patch.base
            frame_sign = 1
            match patch:
                case CylinderPatch() | ConePatch() | SpherePatch() | TorusPatch():
                    handedness = float(
                        np.cross(np.asarray(patch.axis), np.asarray(patch.first_axis))
                        @ np.asarray(patch.second_axis)
                    )
                    frame_sign = 1 if handedness > 0.0 else -1
                case _:
                    pass
            frame_signs.append(frame_sign)
            loop_pointers: list[str] = []
            for loop in loops:
                rows: list[str] = []
                for coedge in loop if frame_sign > 0 else reversed(loop):
                    rows.extend(
                        self._coedge_row(
                            geometry,
                            edges,
                            face,
                            coedge,
                            frame_sign,
                            bounds[face],
                            ranges[geometry.coedge_edges[coedge]],
                        )
                    )
                loop_pointers.append(str(self.add(508, [str(len(loop)), *rows], form=1)))
            faces.append(
                self.add(
                    510,
                    [str(surface), str(len(loops)), "1", *loop_pointers],
                    form=1,
                    entity_label=_iges_directory_label(self.model.physical_tags[face])
                    or "",
                )
            )
        return _FaceEntities(tuple(faces), tuple(frame_signs))

    def _root_entities(
        self, geometry: BRepGeometry, faces: _FaceEntities
    ) -> _RootEntities:
        orientation = np.asarray(self.model.orientation)
        solid_faces = {
            f
            for group in geometry.solid_shells
            for s in group
            for f in geometry.shell_faces[s]
        }
        shells: list[_Out] = []
        for members, signs in zip(
            geometry.shell_faces, geometry.shell_orientations, strict=True
        ):
            rows: list[str] = []
            for face, sign in zip(members, signs, strict=True):
                sense = sign * orientation[face] * faces.frame_signs[face]
                rows.extend((str(faces.faces[face]), "1" if sense > 0 else "0"))
            closed = members[0] in solid_faces
            shells.append(
                self.add(514, [str(len(members)), *rows], form=1 if closed else 2)
            )
        solids: list[_Out] = []
        for group in geometry.solid_shells:
            voids: list[str] = []
            for shell in group[1:]:
                voids.extend((str(shells[shell]), "1"))
            solids.append(
                self.add(186, [str(shells[group[0]]), "1", str(len(group) - 1), *voids])
            )
        return _RootEntities(tuple(shells), tuple(solids))

    def _mark_free_roots(
        self, geometry: BRepGeometry, faces: _FaceEntities, roots: _RootEntities
    ) -> None:
        bound_edges = set(geometry.coedge_edges)
        loose_edges = [
            index
            for index in range(len(geometry.edge_curves))
            if index not in bound_edges
        ]
        if loose_edges:
            raise refuse(
                "inexact-export",
                f"edge:{loose_edges[0]}",
                "IGES B-Rep export cannot preserve loose edges outside face boundaries.",
            )
        bound_vertices = {
            vertex for edge in bound_edges for vertex in geometry.edge_vertices[edge]
        }
        loose_vertices = [
            index
            for index in range(len(geometry.vertex_points))
            if index not in bound_vertices
        ]
        if loose_vertices:
            raise refuse(
                "inexact-export",
                f"vertex:{loose_vertices[0]}",
                "IGES B-Rep export cannot preserve loose vertices outside face boundaries.",
            )
        in_solid = {shell for group in geometry.solid_shells for shell in group}
        for index, shell in enumerate(roots.shells):
            if index not in in_solid:
                shell.root = True
        in_shell = {face for members in geometry.shell_faces for face in members}
        free = [face for face in range(len(faces.faces)) if face not in in_shell]
        if free:
            orientation = np.asarray(self.model.orientation)
            rows: list[str] = []
            for face in free:
                sense = orientation[face] * faces.frame_signs[face]
                rows.extend((str(faces.faces[face]), "1" if sense > 0 else "0"))
            self.add(514, [str(len(free)), *rows], form=2).root = True

    def encode(self) -> bytes:
        model = self.model
        geometry = model.geometry
        if geometry is None:
            raise refuse(
                "inexact-export",
                model.source_id,
                "iges.export.model_geometry must be present; got no B-Rep geometry",
            )
        geometry, _, self.approximation_losses = prepare_cad_export_geometry(
            model, geometry, self.policy, format_name=_FORMAT
        )
        graph = geometry.assembly_graph
        if (
            not model.patches
            and not geometry.edge_curves
            and not len(geometry.vertex_points)
        ):
            if graph is not None and (graph.roots or graph.definitions):
                self.assembly((), geometry)
            else:
                self.add(308, ["0", _hollerith(""), "0"]).root = True
            return self._text(0.0)
        edges = self._edge_entities(geometry)
        faces = self._face_entities(geometry, edges)
        roots = self._root_entities(geometry, faces)
        self.assembly(roots.solids, geometry)
        self._mark_free_roots(geometry, faces, roots)
        extent = (
            float(np.max(np.abs(np.asarray(geometry.vertex_points))))
            if len(geometry.vertex_points)
            else 0.0
        )
        return self._text(extent)

    def _assembly_transform(
        self, placement: BRepAffinePlacement, label: str, /
    ) -> _Out | None:
        matrix = placement.matrix
        identity = BRepAffinePlacement.identity().matrix
        if matrix == identity:
            return None
        a, b, c = matrix[0][:3]
        d, e, f = matrix[1][:3]
        g, h, i = matrix[2][:3]
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if determinant <= 0:
            raise refuse(
                "inexact-export",
                label,
                "iges.export.assembly_placement must be proper; got a reflection.",
            )
        for first in range(3):
            for second in range(3):
                dot = sum(
                    (matrix[row][first] * matrix[row][second] for row in range(3)),
                    Fraction(0),
                )
                expected = Fraction(1) if first == second else Fraction(0)
                if dot != expected:
                    raise refuse(
                        "inexact-export",
                        label,
                        "iges.export.assembly_placement must be exactly orthogonal; got scale or shear.",
                    )
        values = [
            _fraction_text(matrix[row][column], label)
            for row in range(3)
            for column in range(4)
        ]
        return self.add(124, values)

    def assembly(self, solids: tuple[_Out, ...], geometry: BRepGeometry) -> None:
        graph = geometry.assembly_graph
        if graph is None:
            graph = BRepAssemblyGraph.single_solids(len(solids))
        if graph.solid_count != len(solids):
            raise refuse(
                "inconsistent-geometry",
                "assembly",
                "iges.export.assembly_graph must reference the emitted solid bank.",
            )
        definitions = {
            definition.definition_id: definition for definition in graph.definitions
        }
        reachable: set[str] = set()
        pending_defs = [
            use.definition_id
            for use in reversed(graph.roots)
            if use.definition_id is not None
        ]
        while pending_defs:
            definition_id = pending_defs.pop()
            if definition_id in reachable:
                continue
            reachable.add(definition_id)
            definition = definitions[definition_id]
            pending_defs.extend(
                use.definition_id
                for use in reversed(definition.uses)
                if use.definition_id is not None
            )
        if reachable != set(definitions):
            raise refuse(
                "inexact-export",
                "assembly",
                "IGES cannot preserve unreferenced assembly definitions.",
            )
        depths: dict[str, int] = {}
        state: dict[str, int] = {}
        for root in definitions:
            if state.get(root, 0) == 2:
                continue
            stack: list[tuple[str, bool]] = [(root, False)]
            while stack:
                definition_id, exiting = stack.pop()
                definition = definitions[definition_id]
                if exiting:
                    child_depths = tuple(
                        depths[use.definition_id]
                        for use in definition.uses
                        if use.definition_id is not None
                    )
                    depths[definition_id] = (
                        0 if not definition.uses else 1 + max(child_depths, default=0)
                    )
                    state[definition_id] = 2
                    continue
                current_state = state.get(definition_id, 0)
                if current_state == 2:
                    continue
                if current_state == 1:
                    raise refuse(
                        "cyclic-reference",
                        definition_id,
                        "iges.export.assembly_graph must be acyclic.",
                    )
                state[definition_id] = 1
                stack.append((definition_id, True))
                for use in reversed(definition.uses):
                    child = use.definition_id
                    if child is None:
                        continue
                    child_state = state.get(child, 0)
                    if child_state == 1:
                        raise refuse(
                            "cyclic-reference",
                            child,
                            "iges.export.assembly_graph must be acyclic.",
                            (definition_id,),
                        )
                    if child_state == 0:
                        stack.append((child, False))

        definition_records = {
            definition_id: self.add(308, ["0", _hollerith(""), "0"])
            for definition_id in definitions
        }
        for definition_id, record in definition_records.items():
            self.assembly_provenance.append(
                (f"assembly-definition:{definition_id}", f"D{record.number}")
            )
        solid_definitions = {
            index: self.add(308, ["0", _hollerith(""), "1", str(solid)])
            for index, solid in enumerate(solids)
        }
        for index, record in solid_definitions.items():
            self.assembly_provenance.append(
                (f"assembly-solid-definition:{index}", f"D{record.number}")
            )
        for index, solid in enumerate(solids):
            self.assembly_provenance.append((f"solid:{index}", f"D{solid.number}"))

        def use_instance(use: BRepAssemblyUse, owner: str | None, /) -> _Out:
            if use.solid_index is not None:
                target = solid_definitions[use.solid_index]
            else:
                definition_id = use.definition_id
                if definition_id is None:
                    raise RuntimeError("A validated IGES assembly use lost its target.")
                target = definition_records[definition_id]
            label = assembly_use_label(owner, use.use_id)
            transform = self._assembly_transform(use.placement, label)
            instance = self.add(
                408,
                [str(target), "0.", "0.", "0.", "1."],
                transform=transform,
            )
            self.assembly_provenance.append((label, f"D{instance.number}"))
            return instance

        for definition_id, definition in definitions.items():
            children = tuple(use_instance(use, definition_id) for use in definition.uses)
            definition_records[definition_id].parameters = [
                str(depths[definition_id]),
                _hollerith(""),
                str(len(children)),
                *(str(child) for child in children),
            ]

        used_solid_indices = {
            use.solid_index for use in graph.roots if use.solid_index is not None
        }
        used_solid_indices.update(
            use.solid_index
            for definition in graph.definitions
            for use in definition.uses
            if use.solid_index is not None
        )
        for index, record in solid_definitions.items():
            if index not in used_solid_indices:
                record.root = True
        for use in graph.roots:
            use_instance(use, None).root = True

    def _text(self, extent: float) -> bytes:
        unit = self.model.coordinate_contract.length_unit
        meters = Fraction(unit.scale_to_reference)
        flags = [flag for flag, (_, value) in _UNITS.items() if value == meters]
        if not flags:
            raise refuse(
                "units",
                unit.symbol,
                f"iges.export.length_unit must have an IGES unit flag; got {unit.symbol!r}",
            )
        flag = flags[0]
        timestamp = "19700101.000000"
        global_values = [
            _hollerith(","),
            _hollerith(";"),
            _hollerith("Phydrax"),
            _hollerith("phydrax-model.iges"),
            _hollerith("Phydrax native CAD"),
            _hollerith("Phydrax IGES 5.3 writer"),
            "32",
            "308",
            "15",
            "308",
            "15",
            _hollerith("Phydrax"),
            "1.0",
            str(flag),
            _hollerith(_UNITS[flag][0]),
            "1",
            "1.0",
            _hollerith(timestamp),
            "1.0E-07",
            _real_text(max(extent, 1.0)),
            _hollerith(""),
            _hollerith(""),
            "11",
            "0",
            _hollerith(timestamp),
        ]
        global_length = sum(len(value) + 1 for value in global_values)
        global_records = (global_length + _GLOBAL_COLUMNS - 1) // _GLOBAL_COLUMNS
        start_text = ["Phydrax native exact B-Rep export"]
        start = [
            text.ljust(72) + f"S{index + 1:7d}" for index, text in enumerate(start_text)
        ]
        if (
            len(start) > _MAXIMUM_RECORD_SEQUENCE
            or global_records > _MAXIMUM_RECORD_SEQUENCE
        ):
            raise refuse(
                "inexact-export",
                "export",
                "IGES seven-digit S/G record sequences cannot represent this payload.",
            )
        glob = _wrap(global_values, ",", ";", 72)
        global_lines = [text.ljust(72) + f"G{i + 1:7d}" for i, text in enumerate(glob)]
        directory: list[str] = []
        parameter_lines: list[str] = []
        for entity in self.entities:
            number = entity.number
            chunks = _wrap(
                [str(entity.entity_type), *entity.parameters],
                ",",
                ";",
                _PARAMETER_COLUMNS,
            )
            pointer = len(parameter_lines) + 1
            for chunk in chunks:
                record_sequence = len(parameter_lines) + 1
                if record_sequence > _MAXIMUM_RECORD_SEQUENCE:
                    raise refuse(
                        "inexact-export",
                        "export",
                        "IGES seven-digit P record sequence cannot represent this payload.",
                    )
                parameter_lines.append(
                    f"{chunk.ljust(64)} {number:7d}P{record_sequence:7d}"
                )
            status = "00000000" if entity.root else "00010000"
            transform = 0 if entity.transform is None else entity.transform.number
            first = [entity.entity_type, pointer, 0, 0, 0, 0, transform, 0]
            second = [entity.entity_type, 0, 0, len(chunks), entity.form]
            directory.append(
                "".join(f"{value:8d}" for value in first) + status + f"D{number:7d}"
            )
            directory.append(
                "".join(f"{value:8d}" for value in second)
                + " " * 16
                + entity.entity_label.ljust(8)
                + f"{0:8d}"
                + f"D{number + 1:7d}"
            )
        terminate = (
            f"S{len(start):7d}G{len(global_lines):7d}D{len(directory):7d}P{len(parameter_lines):7d}"
        ).ljust(72) + "T0000001"
        text = (
            "\n".join((*start, *global_lines, *directory, *parameter_lines, terminate))
            + "\n"
        )
        return text.encode("ascii")


def _wrap(tokens: list[str], delimiter: str, terminator: str, width: int) -> list[str]:
    text = delimiter.join(tokens) + terminator
    return [text[start : start + width] for start in range(0, len(text), width)]


def _iges_line_pcurve_losses(geometry: BRepGeometry, /) -> tuple[AdapterLoss, ...]:
    return tuple(
        AdapterLoss(
            f"coedge:{coedge}.pcurve-carrier",
            "export",
            "transformed",
            "IGES encodes a line-valued p-curve as a degree-one B-spline; its locus and edge-parameter map are retained, but its primitive carrier identity is not.",
            changes_interpretation=True,
        )
        for coedge, pcurve in enumerate(geometry.pcurves)
        if isinstance(explicit_carrier(pcurve), LineCurve)
    )


def _iges_physical_tag_losses(model: BRepModel, /) -> tuple[AdapterLoss, ...]:
    return tuple(
        AdapterLoss(
            f"face:{face}.physical-tag",
            "export",
            "dropped",
            "IGES D-record labels preserve at most eight printable ASCII characters; this physical tag cannot be encoded and re-import derives the carrier-family tag.",
            changes_interpretation=True,
        )
        for face, tag in enumerate(model.physical_tags)
        if _iges_directory_label(tag) is None
    )


@checked
def write_iges(
    model: BRepModel,
    path: str | os.PathLike[str],
    /,
    *,
    policy: CadExportPolicy | None = None,
    mode: PublicationMode = "exclusive",
) -> CadExportResult:
    """Publish exact IGES carriers; unsupported source structures are refused."""
    policy_ = CadExportPolicy() if policy is None else policy
    writer = _IgesWriter(model, policy_)
    data = writer.encode()
    digest = hashlib.sha256(data).hexdigest()
    publish_bytes(path, data, maximum_bytes=len(data), mode=mode)
    counts: dict[str, int] = {}
    for entity in writer.entities:
        counts[str(entity.entity_type)] = counts.get(str(entity.entity_type), 0) + 1
    report = build_cad_export_report(
        model,
        digest,
        policy_,
        format_name=_FORMAT,
        qualifiers={
            "profile": _SCHEMA,
            "artifact-sha256": digest,
        },
        target_id=digest,
        stage="adapter",
        coordinate_mapping=(
            f"IGES unit of {model.coordinate_contract.length_unit.symbol}",
        ),
        extra_losses=(
            *writer.surface_losses,
            *cad_export_pole_identity_losses(
                writer.surface_carriers, "IGES", "undeclared"
            ),
            *writer.approximation_losses,
            *(() if model.geometry is None else _iges_line_pcurve_losses(model.geometry)),
            *_iges_physical_tag_losses(model),
            *cad_export_assembly_identifier_losses(
                None if model.geometry is None else model.geometry.assembly_graph,
                _FORMAT,
            ),
        ),
        preserved_fields=(
            "exact-carriers",
            "oriented-topology",
            "voids",
            "physical-tags",
            "p-curves",
            "assembly-definitions",
            "assembly-uses",
        ),
    )
    return CadExportResult(
        Path(path).expanduser().resolve(),
        _FORMAT,
        _SCHEMA,
        report,
        tuple(sorted(counts.items())),
        writer.provenance(),
    )
