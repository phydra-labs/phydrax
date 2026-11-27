#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Deterministic ISO 10303-21 (STEP Part 21) B-Rep writer."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import equinox as eqx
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
    OffsetCurve,
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ..typing import checked, parse
from ._cad_certification import _certified_cad_export_tolerances
from ._cad_curves import explicit_carrier
from ._cad_io import compress_step_payload
from ._cad_policy import (
    assembly_use_label,
    build_cad_export_report,
    CadExportPolicy,
    CadExportResult,
    refuse,
    si_prefix_for,
)
from ._cad_stage import (
    _cad_export_gap_surfaces,
    _exact_affine_plane_surface,
    cad_export_assembly_identifier_losses,
    cad_export_pole_identity_losses,
    prepare_cad_export_geometry,
    prepare_cad_export_surfaces,
    validate_cad_export_exact_splines,
)
from ._report import AdapterFormatProfile, AdapterLoss
from ._step_codec import _unit, StepSchema
from ._step_metadata import (
    StepEntityMetadata,
    StepMaterialAssignment,
    StepPropertyAssignment,
)


_SCHEMA_IDENTIFIERS: dict[StepSchema, tuple[str, str, str, int]] = {
    "AP203": (
        "CONFIG_CONTROL_DESIGN",
        "config_control_design",
        "config_control_design",
        1994,
    ),
    "AP214": (
        "AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }",
        "core data for automotive mechanical design processes",
        "automotive_design",
        2000,
    ),
    "AP242": (
        "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }",
        "managed model based 3d engineering",
        "ap242_managed_model_based_3d_engineering",
        2014,
    ),
}

_ENTITY_NAME_RE = re.compile(r"(?:^|\(|\s)([A-Z_][A-Z0-9_]*)\(")


def _real(value: float, /, *, certified_precision: bool = False) -> str:
    number = float(value)
    if not np.isfinite(number):
        raise refuse("inexact-export", "real", "Nonfinite values have no STEP literal.")
    text = format(number, ".17g") if certified_precision else repr(number)
    if "e" in text:
        mantissa, exponent = text.split("e")
        if "." not in mantissa:
            mantissa += "."
        return f"{mantissa}E{exponent}"
    return text if "." in text else text + "."


def _string(value: str, /) -> str:
    out = []
    for character in value:
        if character == "'":
            out.append("''")
        elif character == "\\":
            out.append("\\\\")
        elif 32 <= ord(character) < 127:
            out.append(character)
        elif ord(character) <= 0xFFFF:
            out.append(f"\\X2\\{ord(character):04X}\\X0\\")
        else:
            out.append(f"\\X4\\{ord(character):08X}\\X0\\")
    return "'" + "".join(out) + "'"


def _refs(values: Sequence[int], /) -> str:
    return "(" + ",".join(f"#{value}" for value in values) + ")"


def _reals(values: Sequence[float] | np.ndarray, /) -> str:
    return "(" + ",".join(_real(value) for value in values) + ")"


def _bool(value: bool, /) -> str:
    return ".T." if value else ".F."


def _knot_vector(knots: np.ndarray, /) -> tuple[list[int], list[float]]:
    values, counts = np.unique(np.asarray(knots, dtype=np.float64), return_counts=True)
    return [int(count) for count in counts], [float(value) for value in values]


def _mapped_pcurve(curve: AbstractCurve, matrix: np.ndarray, /) -> AbstractCurve | None:
    """Image of a native p-curve under the linear native-to-STEP parameter map."""
    if np.array_equal(matrix, np.eye(2)):
        return curve
    match curve:
        case LineCurve():
            return LineCurve(
                matrix @ np.asarray(curve.origin), matrix @ np.asarray(curve.direction)
            )
        case BSplineCurve():
            return BSplineCurve(
                np.asarray(curve.control_points) @ matrix.T,
                curve.weights,
                curve.knots,
                curve.degree,
            )
        case CircleCurve() if _is_orthogonal(matrix):
            return CircleCurve(
                matrix @ np.asarray(curve.center),
                matrix @ np.asarray(curve.first_axis),
                matrix @ np.asarray(curve.second_axis),
                curve.radius,
            )
        case EllipseCurve() if _is_orthogonal(matrix):
            return EllipseCurve(
                matrix @ np.asarray(curve.center),
                matrix @ np.asarray(curve.first_axis),
                matrix @ np.asarray(curve.second_axis),
                curve.first_radius,
                curve.second_radius,
            )
        case _:
            return None


def _step_conic(curve: AbstractCurve, /) -> bool:
    """Whether a 2D curve has a STEP parameterization (conics must turn counterclockwise)."""
    if not isinstance(curve, (CircleCurve, EllipseCurve)):
        return True
    first, second = np.asarray(curve.first_axis), np.asarray(curve.second_axis)
    return bool(np.max(np.abs(second - np.asarray((-first[1], first[0])))) <= 1.0e-12)


def _is_orthogonal(matrix: np.ndarray, /) -> bool:
    return bool(np.allclose(matrix.T @ matrix, np.eye(2), rtol=0.0, atol=1.0e-15))


def _reversed_conic(curve: CircleCurve | EllipseCurve, /) -> CircleCurve | EllipseCurve:
    """The same conic traversed backward: ``reversed(-t) == curve(t)`` exactly."""
    second_exact = tuple(-value for value in curve.second_axis_exact)
    if isinstance(curve, CircleCurve):
        return CircleCurve(
            curve.center,
            curve.first_axis,
            -curve.second_axis,
            curve.radius,
            center_exact=curve.center_exact,
            first_axis_exact=curve.first_axis_exact,
            second_axis_exact=second_exact,
            radius_exact=curve.radius_exact,
        )
    return EllipseCurve(
        curve.center,
        curve.first_axis,
        -curve.second_axis,
        curve.first_radius,
        curve.second_radius,
        center_exact=curve.center_exact,
        first_axis_exact=curve.first_axis_exact,
        second_axis_exact=second_exact,
        first_radius_exact=curve.first_radius_exact,
        second_radius_exact=curve.second_radius_exact,
    )


def _edge_sense_plane_conic(
    pcurve: AbstractCurve, patch: PlanePatch, carrier: AbstractCurve, /
) -> AbstractCurve:
    """A plane's conic p-curve parameterized along its edge carrier."""
    carrier = explicit_carrier(carrier)
    if not isinstance(pcurve, (CircleCurve, EllipseCurve)) or not isinstance(
        carrier, (CircleCurve, EllipseCurve)
    ):
        return pcurve
    jacobian = np.column_stack(
        (np.asarray(patch.first_axis), np.asarray(patch.second_axis))
    )
    first = (jacobian @ np.asarray(pcurve.first_axis)) @ np.asarray(carrier.first_axis)
    second = (jacobian @ np.asarray(pcurve.second_axis)) @ np.asarray(carrier.second_axis)
    if first > 0.0 and second < 0.0:
        return _reversed_conic(pcurve)
    return pcurve


class _WrittenShells(StrictModule):
    shells: list[int] = eqx.field(static=True)
    closed: dict[int, bool] = eqx.field(static=True)


class _WrittenShapes(StrictModule):
    solids: list[int] = eqx.field(static=True)
    free: list[int] = eqx.field(static=True)


class _Writer:
    """Deterministic instance emission of one native B-Rep."""

    def __init__(
        self,
        model: BRepModel,
        geometry: BRepGeometry,
        schema: StepSchema,
        policy: CadExportPolicy,
        uncertainty: float,
        metadata: StepEntityMetadata | None,
        surface_carriers: tuple[AbstractSurfacePatch, ...],
        surface_losses: tuple[AdapterLoss, ...],
    ) -> None:
        self.model = model
        self.geometry = geometry
        self.schema = schema
        self.policy = policy
        self.uncertainty = uncertainty
        self.metadata = metadata
        self.surface_carriers = surface_carriers
        self.surface_losses = surface_losses
        self.entity_names = {
            (row.entity.kind, row.entity.index): row.names[0]
            for row in (() if metadata is None else metadata.rows)
            if row.names
        }
        self.lines: list[str] = []
        self.counts: dict[str, int] = {}
        self.context2 = 0
        self.entity_instances: dict[tuple[str, int], int] = {}
        self.assembly_losses: list[AdapterLoss] = []
        self.assembly_provenance: list[tuple[str, str]] = []

    def add(self, body: str, /) -> int:
        self.lines.append(body)
        for name in _ENTITY_NAME_RE.findall(body):
            self.counts[name] = self.counts.get(name, 0) + 1
        return len(self.lines)

    def provenance(self, /) -> tuple[tuple[str, str], ...]:
        geometry_rows = tuple(
            (f"{kind}:{index}", f"#{instance}")
            for (kind, index), instance in sorted(self.entity_instances.items())
        )
        return tuple(sorted((*geometry_rows, *self.assembly_provenance)))

    def point(self, value: np.ndarray, /) -> int:
        return self.add(f"CARTESIAN_POINT('',{_reals(np.asarray(value))})")

    def direction(self, value: np.ndarray, /) -> int:
        return self.add(f"DIRECTION('',{_reals(np.asarray(value))})")

    def vector(self, value: np.ndarray, /) -> int:
        vector = np.asarray(value, dtype=np.float64)
        magnitude = float(np.linalg.norm(vector))
        return self.add(
            f"VECTOR('',#{self.direction(_unit(vector, 'vector'))},{_real(magnitude)})"
        )

    def frame(self, origin: np.ndarray, axis: np.ndarray, ref: np.ndarray, /) -> int:
        return self.add(
            f"AXIS2_PLACEMENT_3D('',#{self.point(origin)},#{self.direction(axis)},#{self.direction(ref)})"
        )

    def frame2(self, origin: np.ndarray, ref: np.ndarray, /) -> int:
        return self.add(
            f"AXIS2_PLACEMENT_2D('',#{self.point(origin)},#{self.direction(ref)})"
        )

    def spline_curve(self, curve: BSplineCurve, /) -> int:
        points = [self.point(row) for row in np.asarray(curve.control_points)]
        multiplicities, knots = _knot_vector(np.asarray(curve.knots))
        weights = np.asarray(curve.weights)
        head = f"{curve.degree},{_refs(points)},.UNSPECIFIED.,.F.,.F."
        tail = (
            f"({','.join(str(m) for m in multiplicities)}),{_reals(knots)},.UNSPECIFIED."
        )
        if np.all(weights == 1.0):
            return self.add(f"B_SPLINE_CURVE_WITH_KNOTS('',{head},{tail})")
        return self.add(
            f"( BOUNDED_CURVE() B_SPLINE_CURVE({head}) B_SPLINE_CURVE_WITH_KNOTS({tail}) CURVE() "
            f"GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE({_reals(weights)}) REPRESENTATION_ITEM('') )"
        )

    def curve(self, curve: AbstractCurve, label: str, /) -> int:
        curve = explicit_carrier(curve)
        match curve:
            case LineCurve():
                return self.add(
                    f"LINE('',#{self.point(np.asarray(curve.origin))},#{self.vector(np.asarray(curve.direction))})"
                )
            case OffsetCurve():
                basis = self.curve(curve.base, label)
                distance = -float(curve.distance_exact)
                if curve.direction is None:
                    return self.add(f"OFFSET_CURVE_2D('',#{basis},{_real(distance)},.U.)")
                direction = self.direction(np.asarray(curve.direction))
                return self.add(
                    f"OFFSET_CURVE_3D('',#{basis},{_real(distance)},.U.,#{direction})"
                )
            case CircleCurve() | EllipseCurve():
                first, second = (
                    np.asarray(curve.first_axis),
                    np.asarray(curve.second_axis),
                )
                if curve.ambient_dimension == 3:
                    placement = self.frame(
                        np.asarray(curve.center),
                        _unit(np.cross(first, second), label),
                        first,
                    )
                else:
                    if (
                        np.max(np.abs(second - np.asarray((-first[1], first[0]))))
                        > 1.0e-12
                    ):
                        raise refuse(
                            "inexact-export",
                            label,
                            "Clockwise 2D conics have no STEP parameterization.",
                        )
                    placement = self.frame2(np.asarray(curve.center), first)
                if isinstance(curve, CircleCurve):
                    return self.add(
                        f"CIRCLE('',#{placement},{_real(float(curve.radius))})"
                    )
                return self.add(
                    f"ELLIPSE('',#{placement},{_real(float(curve.first_radius))},{_real(float(curve.second_radius))})"
                )
            case BSplineCurve():
                return self.spline_curve(curve)
            case _:
                raise refuse(
                    "inexact-export",
                    label,
                    f"STEP.curve must have a supported entity; got {type(curve).__name__}.",
                )

    def surface(
        self, patch: AbstractSurfacePatch, label: str, /
    ) -> tuple[int, np.ndarray]:
        identity = np.eye(2, dtype=np.float64)
        match patch:
            case PlanePatch():
                first, second = (
                    np.asarray(patch.first_axis),
                    np.asarray(patch.second_axis),
                )
                x = _unit(first, label)
                z = _unit(np.cross(first, second), label)
                y = np.cross(z, x)
                matrix = np.asarray(
                    ((first @ x, second @ x), (first @ y, second @ y)), dtype=np.float64
                )
                if np.max(np.abs(matrix - identity)) <= 1.0e-15:
                    matrix = identity
                return self.add(
                    f"PLANE('',#{self.frame(np.asarray(patch.origin), z, x)})"
                ), matrix
            case CylinderPatch() | ConePatch() | SpherePatch() | TorusPatch():
                origin = np.asarray(
                    patch.center
                    if isinstance(patch, (SpherePatch, TorusPatch))
                    else patch.origin
                )
                first, second, axis = (
                    np.asarray(patch.first_axis),
                    np.asarray(patch.second_axis),
                    np.asarray(patch.axis),
                )
                handed = 1.0 if float(np.cross(first, second) @ axis) > 0.0 else -1.0
                flip = 1.0
                if isinstance(patch, ConePatch) and float(patch.semi_angle) < 0.0:
                    flip = -1.0
                placement = self.frame(origin, flip * axis, first)
                matrix = np.diag((handed * flip, flip))
                match patch:
                    case CylinderPatch():
                        body = f"CYLINDRICAL_SURFACE('',#{placement},{_real(float(patch.radius))})"
                    case ConePatch():
                        matrix[1, 1] /= float(np.cos(patch.semi_angle))
                        body = (
                            f"CONICAL_SURFACE('',#{placement},{_real(float(patch.reference_radius))},"
                            f"{_real(abs(float(patch.semi_angle)))})"
                        )
                    case SpherePatch():
                        body = f"SPHERICAL_SURFACE('',#{placement},{_real(float(patch.radius))})"
                    case _:
                        body = (
                            f"TOROIDAL_SURFACE('',#{placement},{_real(float(patch.major_radius))},"
                            f"{_real(float(patch.minor_radius))})"
                        )
                return self.add(body), matrix
            case BSplineSurfacePatch():
                grid = np.asarray(patch.control_points)
                rows = [
                    "(" + ",".join(f"#{self.point(point)}" for point in row) + ")"
                    for row in grid
                ]
                u_mult, u_knots = _knot_vector(np.asarray(patch.u_knots))
                v_mult, v_knots = _knot_vector(np.asarray(patch.v_knots))
                weights = np.asarray(patch.weights)
                head = f"{patch.u_degree},{patch.v_degree},({','.join(rows)}),.UNSPECIFIED.,.F.,.F.,.F."
                tail = (
                    f"({','.join(map(str, u_mult))}),({','.join(map(str, v_mult))}),"
                    f"{_reals(u_knots)},{_reals(v_knots)},.UNSPECIFIED."
                )
                if np.all(weights == 1.0):
                    return self.add(
                        f"B_SPLINE_SURFACE_WITH_KNOTS('',{head},{tail})"
                    ), identity
                weight_rows = "(" + ",".join(_reals(row) for row in weights) + ")"
                return (
                    self.add(
                        f"( BOUNDED_SURFACE() B_SPLINE_SURFACE({head}) B_SPLINE_SURFACE_WITH_KNOTS({tail}) "
                        f"GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE({weight_rows}) "
                        "REPRESENTATION_ITEM('') SURFACE() )"
                    ),
                    identity,
                )
            case ExtrusionSurface():
                swept = self.curve(patch.curve, label)
                return self.add(
                    f"SURFACE_OF_LINEAR_EXTRUSION('',#{swept},#{self.vector(np.asarray(patch.direction))})"
                ), identity
            case RevolutionSurface():
                swept = self.curve(patch.curve, label)
                axis = self.add(
                    f"AXIS1_PLACEMENT('',#{self.point(np.asarray(patch.axis_origin))},"
                    f"#{self.direction(np.asarray(patch.axis_direction))})"
                )
                return self.add(f"SURFACE_OF_REVOLUTION('',#{swept},#{axis})"), identity
            case OffsetSurface():
                chain: list[OffsetSurface] = []
                current: AbstractSurfacePatch = patch
                while isinstance(current, OffsetSurface):
                    chain.append(current)
                    current = current.base
                basis, matrix = self.surface(current, label)
                sense = -1.0 if float(np.linalg.det(matrix)) < 0.0 else 1.0
                for offset in reversed(chain):
                    basis = self.add(
                        f"OFFSET_SURFACE('',#{basis},{_real(sense * float(offset.distance))},.U.)"
                    )
                return basis, matrix
            case _:
                raise refuse(
                    "inexact-export",
                    label,
                    f"STEP.surface must have a supported entity; got {type(patch).__name__}.",
                )

    def pcurve(
        self,
        surface: int,
        curve: AbstractCurve,
        matrix: np.ndarray,
        planar: bool,
        label: str,
        /,
    ) -> int:
        mapped = _mapped_pcurve(curve, matrix)
        if (
            planar
            and isinstance(mapped, (CircleCurve, EllipseCurve))
            and not _step_conic(mapped)
        ):
            mapped = _reversed_conic(mapped)
        if mapped is None or not _step_conic(mapped):
            if planar:
                return surface
            raise refuse(
                "inexact-export",
                label,
                "STEP.pcurve must have a supported parameterization; got unrepresentable curve.",
            )
        item = self.curve(mapped, label)
        definition = self.add(
            f"DEFINITIONAL_REPRESENTATION('',(#{item}),#{self.context2})"
        )
        return self.add(f"PCURVE('',#{surface},#{definition})")

    def units(self) -> int:
        contract = self.model.coordinate_contract
        scale = contract.length_unit.scale_to_reference
        prefix = si_prefix_for(scale)
        if prefix is not None:
            prefix_text = "$" if prefix == "" else f".{prefix}."
            length = self.add(
                f"( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT({prefix_text},.METRE.) )"
            )
        else:
            meter = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )")
            measure = self.add(
                f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({_real(float(scale))}),#{meter})"
            )
            exponents = self.add("DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)")
            length = self.add(
                f"( CONVERSION_BASED_UNIT({_string(contract.length_unit.symbol)},#{measure}) "
                f"LENGTH_UNIT() NAMED_UNIT(#{exponents}) )"
            )
        angle = self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
        solid_angle = self.add(
            "( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )"
        )
        description = "confusion accuracy"
        name = "distance_accuracy_value"
        uncertainty = self.add(
            f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE({_real(self.uncertainty, certified_precision=True)}),#{length},{_string(name)},{_string(description)})"
        )
        return self.add(
            f"( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncertainty})) "
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) REPRESENTATION_CONTEXT('','') )"
        )

    def shapes(self) -> _WrittenShapes:
        geometry = self.geometry
        model = self.model
        self.context2 = self.add(
            "( GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() "
            "REPRESENTATION_CONTEXT('2D SPACE','') )"
        )
        vertices = [
            self.add(f"VERTEX_POINT('',#{self.point(point)})")
            for point in np.asarray(geometry.vertex_points)
        ]
        self.entity_instances.update(
            {("vertex", i): instance for i, instance in enumerate(vertices)}
        )
        surfaces = [
            self.surface(patch, f"face:{index}")
            for index, patch in enumerate(self.surface_carriers)
        ]
        void_shells = {shell for shells in geometry.solid_shells for shell in shells[1:]}
        void_faces = {
            face
            for shells in geometry.solid_shells
            for shell in shells[1:]
            for face in geometry.shell_faces[shell]
        }
        normal_sign = [
            (-1 if face in void_faces else 1) * int(np.asarray(model.orientation)[face])
            for face in range(len(model.patches))
        ]
        edges = self._shape_edges(vertices, surfaces, normal_sign)
        faces = self._shape_faces(edges, surfaces, normal_sign)
        shell_records = self._shape_shells(faces, void_faces, void_shells)
        shells, closed = shell_records.shells, shell_records.closed
        solids: list[int] = []
        in_solids = {shell for group in geometry.solid_shells for shell in group}
        for group in geometry.solid_shells:
            if any(not closed[shell] for shell in group):
                raise refuse(
                    "non-manifold", f"solid:{len(solids)}", "Solid shells must be closed."
                )
            if len(group) == 1:
                solids.append(self.add(f"MANIFOLD_SOLID_BREP('',#{shells[group[0]]})"))
                continue
            voids = [
                self.add(f"ORIENTED_CLOSED_SHELL('',*,#{shells[shell]},.F.)")
                for shell in group[1:]
            ]
            solids.append(
                self.add(f"BREP_WITH_VOIDS('',#{shells[group[0]]},{_refs(voids)})")
            )
        self.entity_instances.update(
            {("solid", i): instance for i, instance in enumerate(solids)}
        )
        self.entity_instances.update(
            {("face", i): instance for i, instance in enumerate(faces)}
        )
        self.entity_instances.update(
            {("edge", i): instance for i, instance in edges.items()}
        )
        self._write_metadata()
        free = [shells[index] for index in range(len(shells)) if index not in in_solids]
        return _WrittenShapes(solids=solids, free=free)

    def _shape_shells(
        self,
        faces: list[int],
        void_faces: set[int],
        void_shells: set[int],
        /,
    ) -> _WrittenShells:
        geometry = self.geometry
        closed: dict[int, bool] = {}
        shells: list[int] = []
        for shell, members in enumerate(geometry.shell_faces):
            edge_counts: dict[int, int] = {}
            for face in members:
                for loop in geometry.face_loops[face]:
                    for c in loop:
                        edge = geometry.coedge_edges[c]
                        if geometry.edge_curves[edge] != -1:
                            edge_counts[edge] = edge_counts.get(edge, 0) + 1
            closed[shell] = all(cnt == 2 for cnt in edge_counts.values())
            kind = "CLOSED_SHELL" if closed[shell] else "OPEN_SHELL"
            oriented_faces = []
            for face, incidence in zip(
                members, geometry.shell_orientations[shell], strict=True
            ):
                sign = incidence * (
                    -1 if (face in void_faces) != (shell in void_shells) else 1
                )
                oriented_faces.append(
                    faces[face]
                    if sign > 0
                    else self.add(f"ORIENTED_FACE('',*,#{faces[face]},.F.)")
                )
            shells.append(self.add(f"{kind}('',{_refs(oriented_faces)})"))
        shelled_faces = {face for members in geometry.shell_faces for face in members}
        for face in range(len(faces)):
            if face in shelled_faces:
                continue
            shell = len(shells)
            shells.append(self.add(f"OPEN_SHELL('',{_refs([faces[face]])})"))
            closed[shell] = False
        return _WrittenShells(shells=shells, closed=closed)

    def _shape_edges(
        self,
        vertices: list[int],
        surfaces: list[tuple[int, np.ndarray]],
        normal_sign: list[int],
        /,
    ) -> dict[int, int]:
        geometry = self.geometry
        model = self.model
        ranges = np.asarray(geometry.edge_ranges)
        owners = [-1] * len(geometry.coedge_edges)
        for face, loops in enumerate(geometry.face_loops):
            for loop in loops:
                for coedge in loop:
                    if not 0 <= coedge < len(owners) or owners[coedge] != -1:
                        raise refuse(
                            "inconsistent-geometry",
                            f"face:{face}",
                            "STEP face-loop incidence must assign each coedge to exactly one face.",
                        )
                    owners[coedge] = face
        if any(owner < 0 for owner in owners):
            coedge = owners.index(-1)
            raise refuse(
                "inconsistent-geometry",
                f"coedge:{coedge}",
                "STEP face-loop incidence must assign each coedge to exactly one face.",
            )
        uses: dict[int, list[int]] = {}
        for coedge, edge in enumerate(geometry.coedge_edges):
            uses.setdefault(edge, []).append(coedge)
        edges: dict[int, int] = {}
        conic_carriers: dict[int, int] = {}
        for edge, curve_index in enumerate(geometry.edge_curves):
            if curve_index == -1:
                continue
            label = f"edge:{edge}"
            coedges = uses.get(edge, [])
            if len(coedges) > 2:
                raise refuse(
                    "non-manifold",
                    label,
                    "STEP surface curves carry at most two p-curves.",
                )
            carrier_curve = geometry.curves[curve_index]
            if not isinstance(carrier_curve, AbstractCurve):
                raise refuse(
                    "unsupported-entity",
                    label,
                    "STEP requires an explicit curve after intersection substitution.",
                )
            if isinstance(carrier_curve, (CircleCurve, EllipseCurve)):
                if curve_index not in conic_carriers:
                    conic_carriers[curve_index] = self.curve(carrier_curve, label)
                curve = conic_carriers[curve_index]
            else:
                curve = self.curve(explicit_carrier(carrier_curve), label)
            first, last = ranges[edge]
            curve = self.add(
                f"TRIMMED_CURVE('',#{curve},(PARAMETER_VALUE({_real(first)})),"
                f"(PARAMETER_VALUE({_real(last)})),.T.,.PARAMETER.)"
            )
            written = sorted(
                coedges,
                key=lambda c: -geometry.coedge_senses[c] * normal_sign[owners[c]],
            )
            pcurves = []
            for c in written:
                parameter_curve = geometry.pcurves[c]
                if not isinstance(parameter_curve, AbstractCurve):
                    raise refuse(
                        "unsupported-entity",
                        f"coedge:{c}",
                        "STEP requires an explicit p-curve after intersection substitution.",
                    )
                pcurves.append(
                    self.pcurve(
                        surfaces[owners[c]][0],
                        explicit_carrier(parameter_curve),
                        surfaces[owners[c]][1],
                        isinstance(model.patches[owners[c]], PlanePatch),
                        f"coedge:{c}",
                    )
                )
            seam = len(coedges) == 2 and owners[coedges[0]] == owners[coedges[1]]
            kind = "SEAM_CURVE" if seam else "SURFACE_CURVE"
            carrier = self.add(f"{kind}('',#{curve},{_refs(pcurves)},.CURVE_3D.)")
            start, end = geometry.edge_vertices[edge]
            edges[edge] = self.add(
                f"EDGE_CURVE('',#{vertices[start]},#{vertices[end]},#{carrier},.T.)"
            )
        return edges

    def _shape_faces(
        self,
        edges: dict[int, int],
        surfaces: list[tuple[int, np.ndarray]],
        normal_sign: list[int],
        /,
    ) -> list[int]:
        geometry = self.geometry
        faces: list[int] = []
        for face, loops in enumerate(geometry.face_loops):
            sign = normal_sign[face]
            bounds = []
            for position, loop in enumerate(loops):
                ordered = loop if sign > 0 else tuple(reversed(loop))
                oriented = [
                    self.add(
                        f"ORIENTED_EDGE('',*,*,#{edges[geometry.coedge_edges[c]]},"
                        f"{_bool(geometry.coedge_senses[c] * sign > 0)})"
                    )
                    for c in ordered
                    if geometry.edge_curves[geometry.coedge_edges[c]] != -1
                ]
                if not oriented:
                    continue
                loop_id = self.add(f"EDGE_LOOP('',{_refs(oriented)})")
                kind = "FACE_OUTER_BOUND" if position == 0 else "FACE_BOUND"
                bounds.append(self.add(f"{kind}('',#{loop_id},.T.)"))
            surface, matrix = surfaces[face]
            same_sense = sign * float(np.linalg.det(matrix)) > 0.0
            faces.append(
                self.add(
                    f"ADVANCED_FACE({_string(self.model.physical_tags[face])},{_refs(bounds)},#{surface},{_bool(same_sense)})"
                )
            )
        return faces

    def _write_metadata(self) -> None:
        if self.metadata is None:
            return
        for row in self.metadata.rows:
            key = (row.entity.kind, row.entity.index)
            if key not in self.entity_instances:
                raise refuse(
                    "inexact-export",
                    str(key),
                    "Metadata refers to a nonrepresentable STEP entity.",
                )
            instance = self.entity_instances[key]
            if row.names:
                if row.entity.kind == "face":
                    for name in row.names:
                        self.add(f"NAME_ATTRIBUTE({_string(name)},#{instance})")
                else:
                    body = self.lines[instance - 1]
                    prefix, suffix = body.split("('',", 1)
                    self.lines[instance - 1] = (
                        prefix + "(" + _string(row.names[0]) + "," + suffix
                    )
                    for name in row.names[1:]:
                        self.add(f"NAME_ATTRIBUTE({_string(name)},#{instance})")
            for color in row.colors:
                rgb = self.add(
                    f"COLOUR_RGB('',{','.join(_real(value) for value in color)})"
                )
                fill_color = self.add(f"FILL_AREA_STYLE_COLOUR('',#{rgb})")
                fill = self.add(f"FILL_AREA_STYLE('',(#{fill_color}))")
                surface_fill = self.add(f"SURFACE_STYLE_FILL_AREA(#{fill})")
                side = self.add(f"SURFACE_SIDE_STYLE('',(#{surface_fill}))")
                usage = self.add(f"SURFACE_STYLE_USAGE(.BOTH.,#{side})")
                assignment = self.add(f"PRESENTATION_STYLE_ASSIGNMENT((#{usage}))")
                self.add(f"STYLED_ITEM('',(#{assignment}),#{instance})")
            for layer in row.layers:
                self.add(
                    f"PRESENTATION_LAYER_ASSIGNMENT({_string(layer)},'',(#{instance}))"
                )

    def _density_unit(self) -> int:
        kg = self.add("( MASS_UNIT() NAMED_UNIT(*) SI_UNIT(.KILO.,.GRAM.) )")
        metre = self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($,.METRE.) )")
        mass_elem = self.add(f"DERIVED_UNIT_ELEMENT(#{kg},1.)")
        len_elem = self.add(f"DERIVED_UNIT_ELEMENT(#{metre},-3.)")
        return self.add(f"DERIVED_UNIT((#{mass_elem},#{len_elem}))")

    def _property_unit(self, unit_symbol: str | None, /) -> int:
        exponents = self.add("DIMENSIONAL_EXPONENTS(0.,0.,0.,0.,0.,0.,0.)")
        label = "" if unit_symbol is None else unit_symbol
        return self.add(f"CONTEXT_DEPENDENT_UNIT(#{exponents},{_string(label)})")

    def _write_material_assignment(
        self, assignment: StepMaterialAssignment, context: int, /
    ) -> None:
        key = (assignment.entity.kind, assignment.entity.index)
        if key not in self.entity_instances:
            raise refuse(
                "inexact-export",
                str(key),
                "Material metadata refers to a nonrepresentable STEP entity.",
            )
        instance = self.entity_instances[key]
        prop_def = self.add(f"PROPERTY_DEFINITION('material property','',#{instance})")
        self.add(
            f"MATERIAL_DESIGNATION({_string(assignment.material_name)},(#{prop_def}))"
        )
        items: list[int] = []
        if assignment.density_si is not None:
            density_unit = self._density_unit()
            items.append(
                self.add(
                    f"MEASURE_REPRESENTATION_ITEM('density',"
                    f"MASS_DENSITY_MEASURE({_real(assignment.density_si)}),#{density_unit})"
                )
            )
        for prop_name, prop_value, prop_unit in assignment.properties:
            if isinstance(prop_value, str):
                items.append(
                    self.add(
                        f"DESCRIPTIVE_REPRESENTATION_ITEM({_string(prop_name)},{_string(prop_value)})"
                    )
                )
            else:
                unit_ref = self._property_unit(prop_unit)
                items.append(
                    self.add(
                        f"MEASURE_REPRESENTATION_ITEM({_string(prop_name)},"
                        f"REAL({_real(prop_value)}),#{unit_ref})"
                    )
                )
        if items:
            rep = self.add(
                f"REPRESENTATION('material properties',{_refs(items)},#{context})"
            )
            self.add(f"PROPERTY_DEFINITION_REPRESENTATION(#{prop_def},#{rep})")

    def _write_property_assignment(
        self, assignment: StepPropertyAssignment, context: int, /
    ) -> None:
        key = (assignment.entity.kind, assignment.entity.index)
        if key not in self.entity_instances:
            raise refuse(
                "inexact-export",
                str(key),
                "Property metadata refers to a nonrepresentable STEP entity.",
            )
        instance = self.entity_instances[key]
        gen_prop = self.add(f"GENERAL_PROPERTY('',{_string(assignment.name)},'')")
        prop_def = self.add(
            f"PROPERTY_DEFINITION({_string(assignment.name)},'',#{instance})"
        )
        self.add(f"GENERAL_PROPERTY_ASSOCIATION('','',#{gen_prop},#{prop_def})")
        if isinstance(assignment.value, str):
            item = self.add(
                f"DESCRIPTIVE_REPRESENTATION_ITEM({_string(assignment.name)},{_string(assignment.value)})"
            )
        else:
            unit_ref = self._property_unit(assignment.unit_symbol)
            item = self.add(
                f"MEASURE_REPRESENTATION_ITEM({_string(assignment.name)},"
                f"REAL({_real(assignment.value)}),#{unit_ref})"
            )
        rep = self.add(f"REPRESENTATION({_string(assignment.name)},(#{item}),#{context})")
        self.add(f"PROPERTY_DEFINITION_REPRESENTATION(#{prop_def},#{rep})")

    def _write_material_and_property_metadata(self, context: int, /) -> None:
        if self.metadata is None:
            return
        for assignment in self.metadata.materials:
            self._write_material_assignment(assignment, context)
        for assignment in self.metadata.properties:
            self._write_property_assignment(assignment, context)

    def product(
        self,
        name: str,
        product_context: int,
        definition_context: int,
        /,
    ) -> tuple[int, int]:
        product = self.add(f"PRODUCT('',{_string(name)},'',(#{product_context}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        definition = self.add(
            f"PRODUCT_DEFINITION('design','',#{formation},#{definition_context})"
        )
        shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        return definition, shape

    def encode(self) -> str:
        geometry = self.geometry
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
                "STEP B-Rep export cannot preserve loose edges outside face boundaries.",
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
                "STEP B-Rep export cannot preserve loose vertices outside face boundaries.",
            )
        schema_id, application, protocol, year = _SCHEMA_IDENTIFIERS[self.schema]
        shapes = self.shapes()
        solids, free = shapes.solids, shapes.free
        context = self.units()
        self._write_material_and_property_metadata(context)
        application_context = self.add(f"APPLICATION_CONTEXT({_string(application)})")
        self.add(
            f"APPLICATION_PROTOCOL_DEFINITION('international standard',{_string(protocol)},{year},#{application_context})"
        )
        product_context = self.add(
            f"PRODUCT_CONTEXT('',#{application_context},'mechanical')"
        )
        definition_context = self.add(
            f"PRODUCT_DEFINITION_CONTEXT('part definition',#{application_context},'design')"
        )
        origin = np.zeros(3, dtype=np.float64)
        z = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        x = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        graph = geometry.assembly_graph
        if graph is None:
            graph = BRepAssemblyGraph.single_solids(len(geometry.solid_shells))
        if graph.solid_count != len(solids):
            raise refuse(
                "inconsistent-geometry",
                "assembly",
                "Assembly graph solid count must match native B-Rep topology.",
            )
        identity = BRepAffinePlacement.identity()
        default = (
            not graph.definitions
            and len(graph.roots) == len(solids)
            and all(
                use.use_id == f"solid-{index}"
                and use.solid_index == index
                and use.placement == identity
                for index, use in enumerate(graph.roots)
            )
        )
        if default:
            if solids:
                axis = self.frame(origin, z, x)
                self.add(
                    f"ADVANCED_BREP_SHAPE_REPRESENTATION('',{_refs([axis, *solids])},#{context})"
                )
            elif not free:
                axis = self.frame(origin, z, x)
                self.add(f"SHAPE_REPRESENTATION('',(#{axis}),#{context})")
        else:
            self._assembly(solids, context, product_context, definition_context)
        if free:
            model = self.add(f"SHELL_BASED_SURFACE_MODEL('',{_refs(free)})")
            axis = self.frame(origin, z, x)
            self.add(
                f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',{_refs([axis, model])},#{context})"
            )
        header = (
            "ISO-10303-21;\nHEADER;\n"
            "FILE_DESCRIPTION(('phydrax native B-Rep'),'2;1');\n"
            "FILE_NAME('phydrax-brep','1970-01-01T00:00:00',(''),(''),'phydrax','phydrax','');\n"
            f"FILE_SCHEMA(({_string(schema_id)}));\nENDSEC;\nDATA;\n"
        )
        body = "".join(
            f"#{index}={line};\n" for index, line in enumerate(self.lines, start=1)
        )
        return header + body + "ENDSEC;\nEND-ISO-10303-21;\n"

    def _assembly(
        self,
        solids: list[int],
        context: int,
        product_context: int,
        definition_context: int,
    ) -> None:
        graph = self.geometry.assembly_graph
        if graph is None:
            graph = BRepAssemblyGraph.single_solids(len(solids))
        if graph.solid_count != len(solids):
            raise refuse(
                "inconsistent-geometry",
                "assembly",
                "Assembly graph solid count must match native B-Rep topology.",
            )
        origin = np.zeros(3, dtype=np.float64)
        z = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
        x = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        parts: dict[int, tuple[int, int, int]] = {}
        for index, solid in enumerate(solids):
            definition, shape = self.product(
                f"solid{index}"
                if self.metadata is None
                else self.entity_names.get(("solid", index), ""),
                product_context,
                definition_context,
            )
            axis = self.frame(origin, z, x)
            representation = self.add(
                f"ADVANCED_BREP_SHAPE_REPRESENTATION('',{_refs([axis, solid])},#{context})"
            )
            self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{representation})")
            parts[index] = (definition, representation, axis)
        definitions_by_id = {
            definition.definition_id: definition for definition in graph.definitions
        }
        reachable_defs: set[str] = set()
        pending_defs = [
            use.definition_id
            for use in reversed(graph.roots)
            if use.definition_id is not None
        ]
        while pending_defs:
            definition_id = pending_defs.pop()
            if definition_id in reachable_defs:
                continue
            reachable_defs.add(definition_id)
            definition = definitions_by_id[definition_id]
            pending_defs.extend(
                use.definition_id
                for use in reversed(definition.uses)
                if use.definition_id is not None
            )
        if reachable_defs != set(definitions_by_id):
            raise refuse(
                "inexact-export",
                "assembly",
                "STEP cannot preserve unreferenced assembly definitions.",
            )
        nodes: dict[str, tuple[int, int, int, list[int]]] = {}
        for assembly_definition in graph.definitions:
            identifier = assembly_definition.definition_id
            definition, shape = self.product(
                f"assembly{len(nodes)}", product_context, definition_context
            )
            axis = self.frame(origin, z, x)
            nodes[identifier] = (definition, shape, axis, [axis])
            self.assembly_provenance.append(
                (f"assembly-definition:{identifier}", f"#{definition}")
            )
        root_definition, root_shape = self.product(
            "model", product_context, definition_context
        )
        self.assembly_provenance.append(
            ("assembly-container:root", f"#{root_definition}")
        )
        root_axis = self.frame(origin, z, x)
        root_items: list[int] = [root_axis]
        pending: list[tuple[int | str, int, int, str | None]] = []

        def placement_frame(placement: BRepAffinePlacement, label: str, /) -> int:
            matrix = placement.matrix
            rotation = tuple(
                tuple(matrix[row][column] for column in range(3)) for row in range(3)
            )
            for first in range(3):
                for second in range(3):
                    value = sum(
                        (
                            rotation[row][first] * rotation[row][second]
                            for row in range(3)
                        ),
                        Fraction(0),
                    )
                    if value != Fraction(first == second):
                        raise refuse(
                            "inexact-export",
                            label,
                            "STEP assembly uses require exact proper-rigid placement coefficients.",
                        )
            a, b, c = rotation[0]
            d, e, f = rotation[1]
            g, h, i = rotation[2]
            determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
            if determinant != 1:
                raise refuse(
                    "inexact-export",
                    label,
                    "STEP assembly uses require exact proper-rigid placement coefficients.",
                )
            represented = tuple(
                tuple(float(value) for value in row[:4]) for row in matrix[:3]
            )
            if any(
                Fraction(value) != exact
                for row, exact_row in zip(represented, matrix[:3], strict=True)
                for value, exact in zip(row, exact_row, strict=True)
            ):
                raise refuse(
                    "inexact-export",
                    label,
                    "An exact STEP assembly placement coefficient is not representable in the exchange real format.",
                )
            translation = np.asarray([row[3] for row in represented], dtype=np.float64)
            x_axis = np.asarray([row[0] for row in represented], dtype=np.float64)
            z_axis = np.asarray([row[2] for row in represented], dtype=np.float64)
            return self.frame(translation, z_axis, x_axis)

        def emit_use(
            use: BRepAssemblyUse,
            parent_definition: int,
            parent_key: str | None,
            parent_items: list[int],
        ) -> None:
            if use.solid_index is not None:
                child_definition, child_representation, source_axis = parts[
                    use.solid_index
                ]
            else:
                if use.definition_id is None:
                    raise RuntimeError("Validated assembly use lost its target.")
                child_definition, _, source_axis, _ = nodes[use.definition_id]
                child_representation = use.definition_id
            label = assembly_use_label(parent_key, use.use_id)
            target_axis = placement_frame(use.placement, label)
            parent_items.append(target_axis)
            usage = self.add(
                "NEXT_ASSEMBLY_USAGE_OCCURRENCE('','','',"
                f"#{parent_definition},#{child_definition},$)"
            )
            self.assembly_provenance.append((label, f"#{usage}"))
            usage_shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{usage})")
            transform = self.add(
                f"ITEM_DEFINED_TRANSFORMATION('','',#{source_axis},#{target_axis})"
            )
            pending.append((child_representation, transform, usage_shape, parent_key))

        for assembly_definition in graph.definitions:
            identifier = assembly_definition.definition_id
            parent_definition, _, _, items = nodes[identifier]
            for use in assembly_definition.uses:
                emit_use(use, parent_definition, identifier, items)
        for use in graph.roots:
            emit_use(use, root_definition, None, root_items)
        self.assembly_losses.append(
            AdapterLoss(
                "geometry.assembly-root",
                "export",
                "transformed",
                "STEP serializes the native root-use table beneath one product-definition root.",
                changes_interpretation=True,
            )
        )
        self.assembly_losses.append(
            AdapterLoss(
                "geometry.assembly-representation-wrappers",
                "export",
                "transformed",
                "STEP product definitions and shape representations introduce standard assembly wrapper nodes; definition/use sharing and placements are retained.",
                changes_interpretation=True,
            )
        )
        representations: dict[str | None, int] = {}
        for identifier, (_, shape, _, items) in nodes.items():
            representation = self.add(
                f"SHAPE_REPRESENTATION('',{_refs(items)},#{context})"
            )
            self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{representation})")
            representations[identifier] = representation
        root_representation = self.add(
            f"SHAPE_REPRESENTATION('',{_refs(root_items)},#{context})"
        )
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{root_shape},#{root_representation})")
        representations[None] = root_representation
        for child_representation, transform, shape, parent in pending:
            if isinstance(child_representation, str):
                child_representation = representations[child_representation]
            relation = self.add(
                f"( REPRESENTATION_RELATIONSHIP('','',#{child_representation},#{representations[parent]}) "
                f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{transform}) SHAPE_REPRESENTATION_RELATIONSHIP() )"
            )
            self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{shape})")


def _step_export_gap_surfaces(
    surface_carriers: tuple[AbstractSurfacePatch, ...], /
) -> tuple[AbstractSurfacePatch, ...]:
    resolved: list[AbstractSurfacePatch] = []
    for patch in surface_carriers:
        if isinstance(patch, OffsetSurface) and patch.frame_sign == 0:
            layers: list[OffsetSurface] = []
            current: AbstractSurfacePatch = patch
            while isinstance(current, OffsetSurface):
                layers.append(current)
                current = current.base
            exact_base = _exact_affine_plane_surface(current)
            if exact_base is not None:
                rebuilt: AbstractSurfacePatch = exact_base
                for layer in reversed(layers):
                    rebuilt = OffsetSurface(
                        rebuilt,
                        layer.distance_exact,
                        frame_sign=None if layer.frame_sign == 0 else layer.frame_sign,
                    )
                resolved.append(rebuilt)
                continue
        resolved.extend(_cad_export_gap_surfaces((patch,)))
    return tuple(resolved)


@checked
def write_step(
    model: BRepModel,
    path: str | os.PathLike[str],
    /,
    *,
    schema: StepSchema = "AP214",
    policy: CadExportPolicy | None = None,
    metadata: StepEntityMetadata | None = None,
    mode: PublicationMode = "exclusive",
    compressed: bool | None = None,
) -> CadExportResult:
    """Publish exact native carriers or explicitly certified intersection fits."""
    schema_ = parse(schema, StepSchema, "schema")
    if compressed is not None and not isinstance(compressed, bool):
        raise TypeError(
            f"write_step.compressed must be bool or None; got {type(compressed).__name__}"
        )
    is_compressed = (
        Path(path).suffix.lower() == ".stpz" if compressed is None else compressed
    )
    policy_ = CadExportPolicy() if policy is None else policy
    if metadata is not None and metadata.model_id != model.model_id:
        raise ValueError(
            f"StepEntityMetadata.model_id must equal the exported model ID; got {metadata.model_id!r}, expected={model.model_id!r}"
        )
    if model.geometry is None:
        raise refuse(
            "inexact-export",
            model.source_id,
            "STEP.model.geometry must contain B-Rep topology; got only a derived tessellation.",
        )
    geometry, _, approximation_losses = prepare_cad_export_geometry(
        model, model.geometry, policy_, format_name="step"
    )
    surface_carriers, surface_losses = prepare_cad_export_surfaces(model.patches, "STEP")
    validate_cad_export_exact_splines(model, surface_carriers, "STEP")
    uncertainty = _certified_cad_export_tolerances(
        model, _step_export_gap_surfaces(surface_carriers)
    ).uncertainty
    writer = _Writer(
        model,
        geometry,
        schema_,
        policy_,
        uncertainty,
        metadata,
        surface_carriers,
        surface_losses,
    )
    text = writer.encode()
    raw_data = text.encode("ascii")
    data = compress_step_payload(raw_data) if is_compressed else raw_data
    digest = hashlib.sha256(data).hexdigest()
    publish_bytes(path, data, maximum_bytes=len(data), mode=mode)
    qualifiers = {
        "schema": schema_,
        "length-unit": model.coordinate_contract.length_unit.symbol,
        "plane-angle-unit": "rad",
        **({"compressed": "gzip"} if is_compressed else {}),
    }
    report = build_cad_export_report(
        model,
        digest,
        policy_,
        format_name="step",
        qualifiers=qualifiers,
        preserved_fields=(
            "exact surface definitions",
            "oriented topology",
            "physical tags",
            "coedge parameter correspondence",
            "assembly definitions",
            "assembly uses",
            "units",
        )
        + (
            ("authored names", "RGB colors", "presentation layers")
            if metadata is not None
            else ()
        )
        + (
            ("material assignments",)
            if metadata is not None and metadata.materials
            else ()
        )
        + (
            ("property assignments",)
            if metadata is not None and metadata.properties
            else ()
        ),
        source_profile=AdapterFormatProfile(
            "phydrax-brep",
            qualifiers={"coordinate-contract": model.coordinate_contract.spatial_id},
        ),
        target_id=digest,
        extra_losses=(
            *approximation_losses,
            *writer.assembly_losses,
            *writer.surface_losses,
            *cad_export_pole_identity_losses(surface_carriers, "STEP", "undeclared"),
            *cad_export_assembly_identifier_losses(geometry.assembly_graph, "STEP"),
        ),
    )
    return CadExportResult(
        Path(path).expanduser().resolve(),
        "step",
        schema_,
        report,
        tuple(sorted(writer.counts.items())),
        writer.provenance(),
    )
