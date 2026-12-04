#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""ISO 10303-21 (STEP Part 21) AST data structures, string decoding, and native parse."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal, TYPE_CHECKING, TypeAlias

import numpy as np

from ..geometry.brep._patches import AbstractCurve
from ._cad_carriers import RigidPlacement
from ._cad_policy import refuse
from ._cad_stage import StagedCoedge


if TYPE_CHECKING:
    from .._meshcore import NativeStepDocument


StepSchema: TypeAlias = Literal["AP203", "AP214", "AP242"]

_SCHEMA_PREFIXES: tuple[tuple[str, StepSchema], ...] = (
    ("CONFIG_CONTROL_DESIGN", "AP203"),
    ("AP203_CONFIGURATION_CONTROLLED_3D_DESIGN", "AP203"),
    ("AUTOMOTIVE_DESIGN", "AP214"),
    ("AP214", "AP214"),
    ("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING", "AP242"),
)

STEP_ENTITY_COVERAGE: tuple[str, ...] = tuple(
    sorted(
        (
            "ADVANCED_BREP_SHAPE_REPRESENTATION",
            "ADVANCED_FACE",
            "AXIS1_PLACEMENT",
            "AXIS2_PLACEMENT_2D",
            "AXIS2_PLACEMENT_3D",
            "BREP_WITH_VOIDS",
            "B_SPLINE_CURVE_WITH_KNOTS",
            "B_SPLINE_SURFACE_WITH_KNOTS",
            "CARTESIAN_POINT",
            "CARTESIAN_POINT_LIST_3D",
            "CARTESIAN_TRANSFORMATION_OPERATOR_3D",
            "CIRCLE",
            "CLOSED_SHELL",
            "COLOUR_RGB",
            "CONICAL_SURFACE",
            "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION",
            "CONVERSION_BASED_UNIT",
            "COORDINATES_LIST",
            "CYLINDRICAL_SURFACE",
            "DEFINITIONAL_REPRESENTATION",
            "DESCRIPTIVE_REPRESENTATION_ITEM",
            "DIRECTION",
            "EDGE_CURVE",
            "EDGE_LOOP",
            "ELLIPSE",
            "FACE_BOUND",
            "FACE_OUTER_BOUND",
            "FACE_SURFACE",
            "FILL_AREA_STYLE",
            "FILL_AREA_STYLE_COLOUR",
            "GENERAL_PROPERTY",
            "GENERAL_PROPERTY_ASSOCIATION",
            "ITEM_DEFINED_TRANSFORMATION",
            "LINE",
            "MANIFOLD_SOLID_BREP",
            "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
            "MAPPED_ITEM",
            "MATERIAL_DESIGNATION",
            "MEASURE_REPRESENTATION_ITEM",
            "NAME_ATTRIBUTE",
            "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
            "OFFSET_SURFACE",
            "OPEN_SHELL",
            "ORIENTED_CLOSED_SHELL",
            "ORIENTED_EDGE",
            "ORIENTED_FACE",
            "PCURVE",
            "PLANE",
            "PRESENTATION_LAYER_ASSIGNMENT",
            "PRESENTATION_STYLE_ASSIGNMENT",
            "PRODUCT",
            "PRODUCT_DEFINITION",
            "PRODUCT_DEFINITION_SHAPE",
            "PROPERTY_DEFINITION",
            "PROPERTY_DEFINITION_REPRESENTATION",
            "RATIONAL_B_SPLINE_CURVE",
            "RATIONAL_B_SPLINE_SURFACE",
            "REPRESENTATION",
            "REPRESENTATION_MAP",
            "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION",
            "SEAM_CURVE",
            "SHAPE_DEFINITION_REPRESENTATION",
            "SHAPE_REPRESENTATION",
            "SHAPE_REPRESENTATION_RELATIONSHIP",
            "SHELL_BASED_SURFACE_MODEL",
            "SI_UNIT",
            "SPHERICAL_SURFACE",
            "STYLED_ITEM",
            "SURFACE_CURVE",
            "SURFACE_OF_LINEAR_EXTRUSION",
            "SURFACE_OF_REVOLUTION",
            "SURFACE_SIDE_STYLE",
            "SURFACE_STYLE_FILL_AREA",
            "SURFACE_STYLE_USAGE",
            "TESSELLATED_SHAPE_REPRESENTATION",
            "TESSELLATED_SHELL",
            "TESSELLATED_SOLID",
            "TOROIDAL_SURFACE",
            "TRIANGULATED_FACE",
            "TRIMMED_CURVE",
            "UNCERTAINTY_MEASURE_WITH_UNIT",
            "VECTOR",
            "VERTEX_LOOP",
            "VERTEX_POINT",
        )
    )
)

_BSPLINE_CURVE_PARTS = frozenset(
    {
        "BOUNDED_CURVE",
        "B_SPLINE_CURVE",
        "B_SPLINE_CURVE_WITH_KNOTS",
        "CURVE",
        "GEOMETRIC_REPRESENTATION_ITEM",
        "RATIONAL_B_SPLINE_CURVE",
        "REPRESENTATION_ITEM",
    }
)
_BSPLINE_SURFACE_PARTS = frozenset(
    {
        "BOUNDED_SURFACE",
        "B_SPLINE_SURFACE",
        "B_SPLINE_SURFACE_WITH_KNOTS",
        "GEOMETRIC_REPRESENTATION_ITEM",
        "RATIONAL_B_SPLINE_SURFACE",
        "REPRESENTATION_ITEM",
        "SURFACE",
    }
)
_REPRESENTATIONS = frozenset(
    {
        "ADVANCED_BREP_SHAPE_REPRESENTATION",
        "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
        "SHAPE_REPRESENTATION",
    }
)
_METADATA_ENTITIES = frozenset(
    {
        "APPLICATION_CONTEXT",
        "APPLICATION_PROTOCOL_DEFINITION",
        "PRODUCT",
        "PRODUCT_CONTEXT",
        "PRODUCT_DEFINITION_CONTEXT",
        "PRODUCT_DEFINITION_FORMATION",
        "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE",
        "PRODUCT_RELATED_PRODUCT_CATEGORY",
        "PERSON",
        "ORGANIZATION",
        "PERSON_AND_ORGANIZATION",
        "DATE_AND_TIME",
        "CALENDAR_DATE",
        "LOCAL_TIME",
        "COORDINATED_UNIVERSAL_TIME_OFFSET",
        "APPROVAL",
        "APPROVAL_STATUS",
        "DESCRIPTIVE_REPRESENTATION_ITEM",
        "NAME_ATTRIBUTE",
        "PRESENTATION_LAYER_ASSIGNMENT",
        "PRESENTATION_STYLE_BY_CONTEXT",
        "SURFACE_STYLE_RENDERING",
        "SURFACE_STYLE_TRANSPARENT",
        "SURFACE_STYLE_REFLECTANCE_AMBIENT",
        "PRESENTATION_STYLE_ASSIGNMENT",
        "STYLED_ITEM",
        "COLOUR_RGB",
        "CURVE_STYLE",
        "SURFACE_STYLE_USAGE",
        "SURFACE_SIDE_STYLE",
        "SURFACE_STYLE_FILL_AREA",
        "FILL_AREA_STYLE",
        "FILL_AREA_STYLE_COLOUR",
        "DRAUGHTING_PRE_DEFINED_COLOUR",
        "DRAUGHTING_PRE_DEFINED_CURVE_FONT",
        "CURVE_STYLE_FONT",
        "CURVE_STYLE_FONT_PATTERN",
        "POINT_STYLE",
        "TEXT_STYLE",
        "TEXT_STYLE_FOR_DEFINED_FONT",
        "SURFACE_STYLE_BOUNDARY",
        "SURFACE_STYLE_PARAMETER_LINE",
        "SURFACE_STYLE_SILHOUETTE",
        "SURFACE_STYLE_CONTROL_GRID",
        "SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE",
        "SURFACE_STYLE_REFLECTANCE_AMBIENT_DIFFUSE_SPECULAR",
        "NAMED_UNIT",
        "LENGTH_UNIT",
        "PLANE_ANGLE_UNIT",
        "SOLID_ANGLE_UNIT",
        "MASS_UNIT",
        "TIME_UNIT",
        "THERMODYNAMIC_TEMPERATURE_UNIT",
        "SI_UNIT",
        "CONVERSION_BASED_UNIT",
        "DIMENSIONAL_EXPONENTS",
        "GEOMETRIC_REPRESENTATION_CONTEXT",
        "PARAMETRIC_REPRESENTATION_CONTEXT",
        "REPRESENTATION_CONTEXT",
        "GLOBAL_UNIT_ASSIGNED_CONTEXT",
        "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT",
        "MATERIAL_DESIGNATION",
        "MATERIAL_PROPERTY",
        "MATERIAL_PROPERTY_REPRESENTATION",
        "PROPERTY_DEFINITION",
        "PROPERTY_DEFINITION_REPRESENTATION",
        "REPRESENTATION",
        "MEASURE_REPRESENTATION_ITEM",
        "VALUE_REPRESENTATION_ITEM",
        "MEASURE_WITH_UNIT",
        "GENERAL_PROPERTY",
        "GENERAL_PROPERTY_ASSOCIATION",
        "DERIVED_UNIT",
        "DERIVED_UNIT_ELEMENT",
        "CONTEXT_DEPENDENT_UNIT",
    }
)
_ASSEMBLY_ENTITIES = frozenset(
    {
        "PRODUCT_DEFINITION",
        "PRODUCT_DEFINITION_SHAPE",
        "NEXT_ASSEMBLY_USAGE_OCCURRENCE",
        "SHAPE_DEFINITION_REPRESENTATION",
        "SHAPE_REPRESENTATION_RELATIONSHIP",
        "REPRESENTATION_RELATIONSHIP",
        "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION",
        "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION",
        "ITEM_DEFINED_TRANSFORMATION",
    }
)


@dataclass(frozen=True, slots=True)
class _Ref:
    id: int


@dataclass(frozen=True, slots=True)
class _Enum:
    value: str


@dataclass(frozen=True, slots=True)
class _Typed:
    name: str
    value: Any


@dataclass(frozen=True, slots=True)
class _Binary:
    value: str


class _Derived:
    """The derived-value marker ``*``."""


_DERIVED = _Derived()

_PAGE_ESCAPE = re.compile(r"\\P[A-I]\\")
_ISO_8859_PAGES: dict[str, str] = {
    "A": "iso-8859-1",
    "B": "iso-8859-2",
    "C": "iso-8859-3",
    "D": "iso-8859-4",
    "E": "iso-8859-5",
    "F": "iso-8859-6",
    "G": "iso-8859-7",
    "H": "iso-8859-8",
    "I": "iso-8859-9",
}


def _decode_string(raw: str, position: int, /) -> str:
    """Decode a Part 21 string literal body in linear time."""
    text = raw[1:-1].replace("''", "'")
    if "\\" not in text:
        return text
    result: list[str] = []
    page = "iso-8859-1"
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character != "\\":
            result.append(character)
            index += 1
            continue
        if text.startswith("\\\\", index):
            result.append("\\")
            index += 2
        elif text.startswith("\\X2\\", index) or text.startswith("\\X4\\", index):
            width = 4 if text[index + 2] == "2" else 8
            end = text.find("\\X0\\", index)
            digits = text[index + 4 : end]
            if end < 0 or len(digits) % width:
                raise refuse(
                    "malformed",
                    f"offset {position}",
                    "Invalid \\X2\\/\\X4\\ string escape.",
                )
            result.extend(
                chr(int(digits[offset : offset + width], 16))
                for offset in range(0, len(digits), width)
            )
            index = end + 4
        elif text.startswith("\\X\\", index) and length - index >= 5:
            result.append(chr(int(text[index + 3 : index + 5], 16)))
            index += 5
        elif text.startswith("\\S\\", index) and length - index >= 4:
            code = ord(text[index + 3])
            if code >= 128:
                raise refuse(
                    "malformed",
                    f"offset {position}",
                    "Invalid \\S\\ string escape character.",
                )
            try:
                result.append(bytes((code + 128,)).decode(page))
            except UnicodeDecodeError as error:
                raise refuse(
                    "malformed",
                    f"offset {position}",
                    f"Byte 0x{code + 128:02X} is undefined in {page}.",
                ) from error
            index += 4
        elif _PAGE_ESCAPE.match(text, index):
            page = _ISO_8859_PAGES[text[index + 2]]
            index += 4
        else:
            raise refuse("malformed", f"offset {position}", "Invalid string escape.")
    return "".join(result)


def _references(value: Any, /) -> Iterator[int]:
    pending = [value]
    while pending:
        current = pending.pop()
        match current:
            case _Ref():
                yield current.id
            case tuple():
                pending.extend(reversed(current))
            case _Typed():
                pending.append(current.value)


@dataclass(frozen=True, slots=True)
class _Record:
    name: str
    params: tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class _Instance:
    id: int
    records: tuple[_Record, ...]
    complex: bool

    @property
    def names(self) -> frozenset[str]:
        return frozenset(record.name for record in self.records)

    @property
    def label(self) -> str:
        return f"#{self.id} " + "+".join(record.name for record in self.records)

    def record(self, name: str, /) -> _Record:
        for record in self.records:
            if record.name == name:
                return record
        raise refuse(
            "malformed", self.label, f"Instance lacks the {name} partial entity."
        )


def _check_graph(
    instances: dict[int, _Instance], /
) -> tuple[int, dict[int, tuple[int, ...]]]:
    """Reject dangling and cyclic references using an explicit DFS stack."""
    children = {
        identifier: tuple(
            dict.fromkeys(
                child
                for record in instance.records
                for child in _references(record.params)
            )
        )
        for identifier, instance in instances.items()
    }
    depth: dict[int, int] = {}
    active: set[int] = set()
    deepest = 0
    for root in sorted(instances):
        if root in depth:
            continue
        stack: list[tuple[int, int]] = [(root, 0)]
        active.add(root)
        while stack:
            node, position = stack[-1]
            successors = children[node]
            if position < len(successors):
                stack[-1] = (node, position + 1)
                child = successors[position]
                chain = tuple(instances[item].label for item, _ in stack)
                if child not in instances:
                    raise refuse(
                        "dangling-reference",
                        f"#{child}",
                        "Reference to an absent instance.",
                        chain,
                    )
                if child in active:
                    raise refuse(
                        "cyclic-reference",
                        instances[child].label,
                        "Cyclic instance reference.",
                        chain,
                    )
                if child not in depth:
                    active.add(child)
                    stack.append((child, 0))
                continue
            depth[node] = 1 + max((depth[child] for child in successors), default=0)
            deepest = max(deepest, depth[node])
            active.discard(node)
            stack.pop()
    return deepest, children


def _schema(header: list[_Record], /) -> StepSchema:
    for record in header:
        if record.name == "FILE_SCHEMA":
            names = record.params[0] if record.params else ()
            if isinstance(names, tuple) and names and isinstance(names[0], str):
                identifier = names[0].strip().upper()
                for prefix, schema in _SCHEMA_PREFIXES:
                    if identifier.startswith(prefix):
                        return schema
                raise refuse(
                    "unsupported-entity",
                    "FILE_SCHEMA",
                    f"Unsupported schema {names[0]!r}.",
                )
    raise refuse("malformed", "HEADER", "The header lacks FILE_SCHEMA.")


@dataclass(slots=True)
class _Edge:
    index: int
    flip: int
    pcurves: list[tuple[int, AbstractCurve]]
    parameter_factor: float


@dataclass(frozen=True, slots=True)
class _Units:
    length_meters: Fraction
    angle_radians: float
    scale: float
    exact_scale: Fraction


@dataclass(frozen=True, slots=True)
class _ParsedStep:
    header: list[_Record]
    instances: dict[int, _Instance]
    children: dict[int, tuple[int, ...]]
    by_type: dict[str, list[_Instance]]
    entity_order: dict[int, int]
    bulk_cartesian_points: dict[int, np.ndarray] | None = None
    bulk_coordinate_lists: dict[int, np.ndarray] | None = None
    bulk_triangulated_pnindex: dict[int, np.ndarray] | None = None
    bulk_triangulated_triangles: dict[int, np.ndarray] | None = None


def _unit(vector: np.ndarray, label: str, /) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not norm > 0.0 or not np.isfinite(norm):
        raise refuse("malformed", label, "A direction must be finite and nonzero.")
    return vector if norm == 1.0 else vector / norm


def _reverse(loop: list[StagedCoedge], /) -> list[StagedCoedge]:
    return [replace(c, sense=-c.sense) for c in reversed(loop)]


def _composes_without_rounding(
    outer: RigidPlacement, inner: RigidPlacement, composed: RigidPlacement, /
) -> bool:
    """Whether ``composed`` represents ``outer`` after ``inner`` in rationals."""
    first, second, result = outer.matrix(), inner.matrix(), composed.matrix()
    for row in range(3):
        for column in range(4):
            value = sum(
                (
                    Fraction(float(first[row, axis]))
                    * Fraction(float(second[axis, column]))
                    for axis in range(3)
                ),
                Fraction(0) if column < 3 else Fraction(float(first[row, 3])),
            )
            if value != Fraction(float(result[row, column])):
                return False
    return True


def _numbers(value: Any, /) -> Iterator[float]:
    if isinstance(value, tuple):
        for item in value:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                yield float(item)


def _instances_named(
    instances: dict[int, _Instance],
    name: str,
    /,
    *,
    by_type: dict[str, list[_Instance]] | None = None,
) -> list[_Instance]:
    if by_type is not None:
        return by_type.get(name, [])
    return [instance for instance in instances.values() if name in instance.names]


def _raise_step_parse_error(ast: Any, data: bytes | bytearray | memoryview, /) -> None:
    from .._meshcore import step_parse_native

    # StepErrorKind: 10=kDanglingReference, 11=kCyclicReference, 12=kUnsupportedMultipleDataSections
    if ast.error_kind in (10, 11):
        label_map: dict[int, str] = {}
        label_ast = (
            ast
            if len(ast.entities) > 0
            else step_parse_native(
                memoryview(data), validate_graph=False, include_packed_counts=False
            )
        )
        if label_ast.ok or len(label_ast.entities) > 0:
            label_types = label_ast.type_names
            label_parts = label_ast.parts
            part_tids = label_parts["type_name_id"].tolist()
            for eid, p_off, p_cnt in zip(
                label_ast.entities["id"].tolist(),
                label_ast.entities["part_offset"].tolist(),
                label_ast.entities["part_count"].tolist(),
                strict=True,
            ):
                names = "+".join(
                    label_types[part_tids[p]] for p in range(p_off, p_off + p_cnt)
                )
                label_map[eid] = f"#{eid} {names}"
        if ast.error_kind == 10:
            chain = tuple(
                label_map.get(int(eid), f"#{int(eid)}")
                for eid in ast.error_chain
                if not label_map or int(eid) in label_map
            )
            raise refuse(
                "dangling-reference", f"#{ast.error_entity_id}", ast.error_message, chain
            )
        chain = tuple(label_map.get(int(eid), f"#{int(eid)}") for eid in ast.error_chain)
        entity = label_map.get(ast.error_entity_id, f"#{ast.error_entity_id}")
        raise refuse("cyclic-reference", entity, ast.error_message, chain)
    chain = tuple(f"#{eid}" for eid in ast.error_chain)
    entity = (
        f"#{ast.error_entity_id}"
        if ast.error_entity_id > 0
        else f"offset {ast.error_byte_offset}"
    )
    if ast.error_kind == 12:
        raise refuse("unsupported-entity", "DATA", ast.error_message, chain)
    raise refuse("malformed", entity, ast.error_message, chain)


def _extract_step_bulk_banks(
    doc: NativeStepDocument, /, *, bulk_tessellated: bool
) -> tuple[
    dict[int, np.ndarray] | None,
    dict[int, np.ndarray] | None,
    dict[int, np.ndarray] | None,
    dict[int, np.ndarray] | None,
]:
    from .._meshcore._cad_brep import NativeEntityInputError

    bulk_points: dict[int, np.ndarray] | None = None
    try:
        cp = doc.extract_cartesian_points("CARTESIAN_POINT")
    except NativeEntityInputError:
        cp = None
    if cp is not None and cp.entity_ids.size > 0:
        bulk_points = {}
        eids = cp.entity_ids.tolist()
        dims = cp.dims.tolist()
        coords = cp.coords
        for row_idx, (eid, dim) in enumerate(zip(eids, dims, strict=True)):
            if dim in (2, 3):
                bulk_points[eid] = coords[row_idx, :dim]

    if not bulk_tessellated:
        return bulk_points, None, None, None

    bulk_coord_lists: dict[int, np.ndarray] = {}
    for entity_kind in ("COORDINATES_LIST", "CARTESIAN_POINT_LIST_3D"):
        try:
            extracted = doc.extract_cartesian_points(entity_kind)
        except NativeEntityInputError:
            continue
        ids_arr = extracted.entity_ids
        if ids_arr.size == 0:
            continue
        coords_arr = extracted.coords
        splits = np.flatnonzero(ids_arr[1:] != ids_arr[:-1]) + 1
        starts = np.concatenate(([0], splits))
        stops = np.concatenate((splits, [ids_arr.size]))
        for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
            bulk_coord_lists[int(ids_arr[start])] = coords_arr[start:stop]

    bulk_pnindex: dict[int, np.ndarray] | None = None
    try:
        pn = doc.extract_entity_int_lists("TRIANGULATED_FACE", 5, value_mode=0)
    except NativeEntityInputError:
        pn = None
    if pn is not None and pn.entity_ids.size > 0:
        bulk_pnindex = {}
        e_ids = pn.entity_ids.tolist()
        e_offs = pn.entity_offsets.tolist()
        l_offs = pn.list_offsets.tolist()
        vals = pn.values
        for idx, eid in enumerate(e_ids):
            lo, hi = e_offs[idx], e_offs[idx + 1]
            if hi - lo == 1:
                bulk_pnindex[eid] = vals[l_offs[lo] : l_offs[lo + 1]]
            elif hi == lo:
                bulk_pnindex[eid] = np.empty((0,), dtype=np.int64)

    bulk_triangles: dict[int, np.ndarray] | None = None
    try:
        tr = doc.extract_entity_int_lists("TRIANGULATED_FACE", 6, value_mode=0)
    except NativeEntityInputError:
        tr = None
    if tr is not None and tr.entity_ids.size > 0:
        bulk_triangles = {}
        e_ids = tr.entity_ids.tolist()
        e_offs = tr.entity_offsets.tolist()
        l_offs = tr.list_offsets
        vals = tr.values
        for idx, eid in enumerate(e_ids):
            lo, hi = e_offs[idx], e_offs[idx + 1]
            if hi == lo:
                bulk_triangles[eid] = np.empty((0, 3), dtype=np.int64)
            elif bool(np.all(np.diff(l_offs[lo : hi + 1]) == 3)):
                v_start = int(l_offs[lo])
                v_stop = int(l_offs[hi])
                bulk_triangles[eid] = vals[v_start:v_stop].reshape((hi - lo, 3))

    return (
        bulk_points,
        bulk_coord_lists if bulk_coord_lists else None,
        bulk_pnindex,
        bulk_triangles,
    )


def _parse_step_native(
    data: bytes | bytearray | memoryview, /, *, bulk_tessellated: bool = False
) -> _ParsedStep:
    """Parse and graph-validate Part-21 bytes via the native C++20 streaming codec."""
    from .._meshcore import NativeStepDocument

    with NativeStepDocument(data, validate_graph=True) as doc:
        ast = doc.export_ast()
        if not ast.ok:
            _raise_step_parse_error(ast, data)
        (
            bulk_points,
            bulk_coord_lists,
            bulk_pnindex,
            bulk_triangles,
        ) = _extract_step_bulk_banks(doc, bulk_tessellated=bulk_tessellated)

    raw_bytes = data if isinstance(data, bytes) else bytes(data)
    type_names = ast.type_names
    values_arr = ast.values
    n_values = len(values_arr)
    hydrated: list[Any] = [None] * n_values
    val_refs: list[tuple[int, ...] | None] = [None] * n_values

    # StepValueKind: 0=Null, 1=Derived, 2=Int, 3=Real, 4=String, 5=Enum, 6=Ref, 7=List, 8=Typed, 9=Binary
    kinds = values_arr["kind"].tolist()
    int_vals = values_arr["int_val"].tolist()
    real_vals = values_arr["real_val"].tolist()
    raw_offs = values_arr["raw_offset"].tolist()
    raw_lens = values_arr["raw_length"].tolist()
    child_offs = values_arr["child_offset"].tolist()
    child_cnts = values_arr["child_count"].tolist()
    type_ids = values_arr["type_name_id"].tolist()

    composites: list[int] = []
    done = [True] * n_values
    for idx in range(n_values):
        k = kinds[idx]
        if k == 0:
            continue
        if k == 1:
            hydrated[idx] = _DERIVED
        elif k == 2:
            hydrated[idx] = int_vals[idx]
        elif k == 3:
            hydrated[idx] = real_vals[idx]
        elif k == 4:
            off = raw_offs[idx]
            ln = raw_lens[idx]
            hydrated[idx] = _decode_string(raw_bytes[off : off + ln].decode("ascii"), off)
        elif k == 5:
            hydrated[idx] = _Enum(type_names[type_ids[idx]])
        elif k == 6:
            ref_id = int_vals[idx]
            hydrated[idx] = _Ref(ref_id)
            val_refs[idx] = (ref_id,)
        elif k == 7 or k == 8:
            done[idx] = False
            composites.append(idx)
        elif k == 9:
            off = raw_offs[idx]
            ln = raw_lens[idx]
            hydrated[idx] = _Binary(raw_bytes[off + 1 : off + ln - 1].decode("ascii"))

    for root in composites:
        if done[root]:
            continue
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            idx, expanded = stack.pop()
            if done[idx]:
                continue
            k = kinds[idx]
            c_off = child_offs[idx]
            c_cnt = child_cnts[idx]
            if not expanded:
                stack.append((idx, True))
                if k == 7:
                    for j in range(c_off, c_off + c_cnt):
                        if not done[j]:
                            stack.append((j, False))
                elif not done[c_off]:
                    stack.append((c_off, False))
                continue
            if k == 7:
                hydrated[idx] = tuple(hydrated[c_off : c_off + c_cnt])
                collected: list[int] = []
                for j in range(c_off, c_off + c_cnt):
                    sub = val_refs[j]
                    if sub is not None:
                        collected.extend(sub)
                if collected:
                    val_refs[idx] = tuple(collected)
            else:
                hydrated[idx] = _Typed(type_names[type_ids[idx]], hydrated[c_off])
                val_refs[idx] = val_refs[c_off]
            done[idx] = True

    header: list[_Record] = [
        _Record(type_names[tid], tuple(hydrated[off : off + cnt]))
        for tid, off, cnt in zip(
            ast.header_records["type_name_id"].tolist(),
            ast.header_records["arg_offset"].tolist(),
            ast.header_records["arg_count"].tolist(),
            strict=True,
        )
    ]

    part_tids = ast.parts["type_name_id"].tolist()
    part_aoffs = ast.parts["arg_offset"].tolist()
    part_acnts = ast.parts["arg_count"].tolist()

    instances: dict[int, _Instance] = {}
    children: dict[int, tuple[int, ...]] = {}
    by_type: dict[str, list[_Instance]] = {}
    entity_order: dict[int, int] = {}

    for order_idx, (eid, p_off, p_cnt, is_c) in enumerate(
        zip(
            ast.entities["id"].tolist(),
            ast.entities["part_offset"].tolist(),
            ast.entities["part_count"].tolist(),
            ast.entities["is_complex"].tolist(),
            strict=True,
        )
    ):
        recs_list: list[_Record] = []
        ref_list: list[int] = []
        for p in range(p_off, p_off + p_cnt):
            a_off = part_aoffs[p]
            a_cnt = part_acnts[p]
            tname = type_names[part_tids[p]]
            recs_list.append(_Record(tname, tuple(hydrated[a_off : a_off + a_cnt])))
            for a in range(a_off, a_off + a_cnt):
                sub = val_refs[a]
                if sub is not None:
                    ref_list.extend(sub)
        recs = tuple(recs_list)
        inst = _Instance(eid, recs, bool(is_c))
        instances[eid] = inst
        entity_order[eid] = order_idx
        children[eid] = tuple(dict.fromkeys(ref_list)) if ref_list else ()
        if p_cnt == 1:
            by_type.setdefault(recs[0].name, []).append(inst)
        else:
            seen_names: set[str] = set()
            for rec in recs:
                if rec.name not in seen_names:
                    seen_names.add(rec.name)
                    by_type.setdefault(rec.name, []).append(inst)

    return _ParsedStep(
        header,
        instances,
        children,
        by_type,
        entity_order,
        bulk_cartesian_points=bulk_points,
        bulk_coordinate_lists=bulk_coord_lists,
        bulk_triangulated_pnindex=bulk_pnindex,
        bulk_triangulated_triangles=bulk_triangles,
    )
