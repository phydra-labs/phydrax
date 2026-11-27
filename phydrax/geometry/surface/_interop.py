#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import base64
import hashlib
import io
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import numpy as np
from numpy.typing import ArrayLike

from ..._external_resource import (
    content_source_identity,
    read_bounded_resource,
    ResourceLimits,
)
from ..._physical import LengthCoordinateKind, SpatialCoordinateContract
from ..._publication import publish_bytes
from ...typing import parse
from ...units import (
    CENTIMETER,
    conversion_factor,
    FOOT,
    INCH,
    KILOMETER,
    LENGTH,
    METER,
    MICROMETER,
    MILLIMETER,
    UnitDefinition,
)
from ._contracts import (
    SurfaceAuditPolicy,
    SurfaceAuditReport,
    SurfaceMetadata,
    SurfaceValidityCertificate,
)
from ._model import _surface_connectivity, SurfaceModel
from ._repair import (
    repair_surface_mesh,
    SurfaceRepairEvidence,
    SurfaceRepairPolicy,
)


class SurfaceFileFormat(str, Enum):
    """Surface interchange formats with concrete providers."""

    GMSH = "gmsh"
    VTK = "vtk"
    VTU = "vtu"
    STL = "stl"
    OBJ = "obj"
    STEP = "step"
    IGES = "iges"
    THREE_MF = "3mf"


class SurfaceFieldAssociation(str, Enum):
    """Portable association of numeric data with authoritative entities."""

    POINT = "point"
    CELL = "cell"


class SurfaceOrientationPolicy(str, Enum):
    """Import handling for inconsistent triangle orientation."""

    REJECT = "reject"
    REPAIR_WITH_EVIDENCE = "repair_with_evidence"


class SurfaceInteropError(ValueError):
    """Base class for fail-closed surface interchange failures."""


class SurfaceProviderUnavailableError(ImportError):
    """Raised before file IO when a requested real provider is unavailable."""


class SurfaceResourceLimitError(SurfaceInteropError):
    """Raised when host-side preflight exceeds an explicit capacity."""


class SurfaceDataCorruptionError(SurfaceInteropError):
    """Raised when portable surface data is malformed or contradictory."""


class SurfaceLossyOperationError(SurfaceInteropError):
    """Raised when explicit permission for a lossy operation is absent."""


class SurfaceUnsupportedFormatError(SurfaceInteropError):
    """Raised when no existing real provider implements an operation."""


class SurfaceSolidCertificateError(SurfaceInteropError):
    """Raised when a solid export lacks a closed, oriented 2-manifold certificate.

    ``report`` is the computed audit (closed and outward orientation required)
    whose issues name every failed condition.
    """

    def __init__(self, report: SurfaceAuditReport, /) -> None:
        self.report = report
        super().__init__(
            "Solid export requires a closed, oriented 2-manifold surface: "
            + "; ".join(report.issues)
        )


_LENGTH_UNITS = {
    unit.symbol: unit
    for unit in (
        METER,
        MILLIMETER,
        CENTIMETER,
        MICROMETER,
        KILOMETER,
        INCH,
        FOOT,
    )
}
_EXTENSION_FORMAT = {
    ".msh": SurfaceFileFormat.GMSH,
    ".vtk": SurfaceFileFormat.VTK,
    ".vtu": SurfaceFileFormat.VTU,
    ".stl": SurfaceFileFormat.STL,
    ".obj": SurfaceFileFormat.OBJ,
    ".step": SurfaceFileFormat.STEP,
    ".stp": SurfaceFileFormat.STEP,
    ".iges": SurfaceFileFormat.IGES,
    ".igs": SurfaceFileFormat.IGES,
    ".3mf": SurfaceFileFormat.THREE_MF,
}
_VERTEX_ID = "phydrax_vertex_global_id"
_CELL_ID = "phydrax_cell_global_id"
_TAG_PREFIX = "phydrax_cell_tag__"
_META_SOURCE = "phydrax_meta_source__"
_META_REVISION = "phydrax_meta_revision__"
_META_COORDINATES = "phydrax_meta_coordinates__"
_META_REFERENCE_FRAME = "phydrax_meta_reference_frame__"
_META_COORDINATE_KIND = "phydrax_meta_coordinate_kind__"
_META_PROVENANCE = "phydrax_meta_provenance_"
_UNIT_PREFIX = "phydrax_length_unit__"
_RESERVED_EXACT = frozenset((_VERTEX_ID, _CELL_ID))
_RESERVED_PREFIXES = (
    _TAG_PREFIX,
    _META_SOURCE,
    _META_REVISION,
    _META_COORDINATES,
    _META_REFERENCE_FRAME,
    _META_COORDINATE_KIND,
    _META_PROVENANCE,
    _UNIT_PREFIX,
)


def _length_unit(value: UnitDefinition, /) -> UnitDefinition:
    if not isinstance(value, UnitDefinition):
        raise TypeError("Length units must be UnitDefinition values.")
    if value.dimension != LENGTH:
        raise ValueError("Surface units must have length dimension.")
    return value


def _unit_from_symbol(value: str, /) -> UnitDefinition:
    symbol = str(value).strip()
    if symbol not in _LENGTH_UNITS:
        supported = ", ".join(_LENGTH_UNITS)
        raise SurfaceDataCorruptionError(
            f"Unsupported embedded length unit {value!r}; expected one of {supported}."
        )
    return _LENGTH_UNITS[symbol]


def _positive_capacity(name: str, value: int, /) -> int:
    capacity = int(value)
    if capacity <= 0:
        raise ValueError(f"{name} must be positive.")
    return capacity


@dataclass(frozen=True, slots=True)
class SurfaceImportPolicy:
    """Immutable, explicitly unitful and resource-bounded import policy."""

    source_length_unit: UnitDefinition
    orientation: SurfaceOrientationPolicy = SurfaceOrientationPolicy.REJECT
    allow_lossy: bool = False
    maximum_file_bytes: int = 256 * 1024 * 1024
    maximum_data_bytes: int = 512 * 1024 * 1024
    maximum_vertices: int = 10_000_000
    maximum_cells: int = 20_000_000
    maximum_fields: int = 256
    cad_linear_deflection_in_source_units: float = 1.0e-3
    cad_angular_deflection: float = 0.1
    cad_trim_samples_per_edge: int = 33
    repair_policy: SurfaceRepairPolicy | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_length_unit", _length_unit(self.source_length_unit)
        )
        if not isinstance(self.orientation, SurfaceOrientationPolicy):
            raise TypeError("orientation must be SurfaceOrientationPolicy.")
        if self.repair_policy is not None and not isinstance(
            self.repair_policy, SurfaceRepairPolicy
        ):
            raise TypeError("repair_policy must be SurfaceRepairPolicy or None.")
        object.__setattr__(
            self,
            "maximum_file_bytes",
            _positive_capacity("maximum_file_bytes", self.maximum_file_bytes),
        )
        object.__setattr__(
            self,
            "maximum_data_bytes",
            _positive_capacity("maximum_data_bytes", self.maximum_data_bytes),
        )
        object.__setattr__(
            self,
            "maximum_vertices",
            _positive_capacity("maximum_vertices", self.maximum_vertices),
        )
        object.__setattr__(
            self,
            "maximum_cells",
            _positive_capacity("maximum_cells", self.maximum_cells),
        )
        object.__setattr__(
            self,
            "maximum_fields",
            _positive_capacity("maximum_fields", self.maximum_fields),
        )
        object.__setattr__(
            self,
            "cad_trim_samples_per_edge",
            _positive_capacity(
                "cad_trim_samples_per_edge", self.cad_trim_samples_per_edge
            ),
        )
        linear = float(self.cad_linear_deflection_in_source_units)
        angular = float(self.cad_angular_deflection)
        if not np.isfinite(linear) or linear <= 0.0:
            raise ValueError("cad_linear_deflection_in_source_units must be positive.")
        if not np.isfinite(angular) or angular <= 0.0:
            raise ValueError("cad_angular_deflection must be positive.")
        object.__setattr__(self, "cad_linear_deflection_in_source_units", linear)
        object.__setattr__(self, "cad_angular_deflection", angular)


@dataclass(frozen=True, slots=True)
class SurfaceExportPolicy:
    """Immutable export units, loss permission, and host capacities."""

    target_length_unit: UnitDefinition
    allow_lossy: bool = False
    binary: bool = False
    maximum_file_bytes: int = 256 * 1024 * 1024
    maximum_data_bytes: int = 512 * 1024 * 1024
    maximum_vertices: int = 10_000_000
    maximum_cells: int = 20_000_000
    maximum_fields: int = 256

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target_length_unit", _length_unit(self.target_length_unit)
        )
        object.__setattr__(
            self,
            "maximum_file_bytes",
            _positive_capacity("maximum_file_bytes", self.maximum_file_bytes),
        )
        object.__setattr__(
            self,
            "maximum_data_bytes",
            _positive_capacity("maximum_data_bytes", self.maximum_data_bytes),
        )
        object.__setattr__(
            self,
            "maximum_vertices",
            _positive_capacity("maximum_vertices", self.maximum_vertices),
        )
        object.__setattr__(
            self,
            "maximum_cells",
            _positive_capacity("maximum_cells", self.maximum_cells),
        )
        object.__setattr__(
            self,
            "maximum_fields",
            _positive_capacity("maximum_fields", self.maximum_fields),
        )


@dataclass(frozen=True, slots=True)
class PortableSurfaceField:
    """Immutable numeric field with an explicit portable entity association."""

    name: str
    association: SurfaceFieldAssociation
    values: np.ndarray

    def __init__(
        self,
        name: str,
        association: SurfaceFieldAssociation,
        values: ArrayLike,
    ) -> None:
        name_ = str(name)
        if not name_:
            raise ValueError("Portable surface field names must be non-empty.")
        if name_ in _RESERVED_EXACT or name_.startswith(_RESERVED_PREFIXES):
            raise ValueError(f"Portable surface field name {name_!r} is reserved.")
        if not isinstance(association, SurfaceFieldAssociation):
            raise TypeError("association must be SurfaceFieldAssociation.")
        array = np.array(values, copy=True)
        if array.ndim == 0 or array.shape[0] == 0:
            raise ValueError("Portable field values require one non-empty entity axis.")
        if array.dtype.kind not in "biuf":
            raise TypeError(
                "Portable fields must contain real numeric or boolean values."
            )
        if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
            raise ValueError("Portable floating-point fields must be finite.")
        array.setflags(write=False)
        object.__setattr__(self, "name", name_)
        object.__setattr__(self, "association", association)
        object.__setattr__(self, "values", array)


@dataclass(frozen=True, slots=True)
class SurfaceFieldRecord:
    """Portable field association and shape evidence retained in a report."""

    name: str
    association: SurfaceFieldAssociation
    component_shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class SurfaceInteropReport:
    """Immutable units, fidelity, identity, and capacity evidence for one operation."""

    operation: str
    file_format: SurfaceFileFormat
    provider: str
    source_length_unit: UnitDefinition
    target_length_unit: UnitDefinition
    coordinate_scale: float
    source_id: str
    source_revision: str
    artifact_digest: str
    vertex_count: int
    cell_count: int
    source_ids_preserved: bool
    tags_preserved: bool
    source_metadata_preserved: bool
    orientation_changed: bool
    lossy: bool
    losses: tuple[str, ...]
    fields: tuple[SurfaceFieldRecord, ...]
    source_path: str | None = None


@dataclass(frozen=True, slots=True)
class SurfaceImportResult:
    """Authoritative SI SurfaceModel plus retained portable interchange evidence."""

    model: SurfaceModel
    fields: tuple[PortableSurfaceField, ...]
    report: SurfaceInteropReport
    cad_model: Any | None = None
    repair_evidence: SurfaceRepairEvidence | None = None


@dataclass(frozen=True, slots=True)
class SurfaceExportResult:
    """Completed surface artifact and immutable fidelity report."""

    path: Path
    report: SurfaceInteropReport
    certificate: SurfaceValidityCertificate | None = None


def _encode_text(value: str, /) -> str:
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii").rstrip("=")


def _decode_text(value: str, /) -> str:
    padding = "=" * (-len(value) % 4)
    try:
        return base64.urlsafe_b64decode(value + padding).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as error:
        raise SurfaceDataCorruptionError(
            "Invalid encoded PHYDRAX metadata field."
        ) from error


def _resolve_format(
    path: Path, requested: SurfaceFileFormat | None, /
) -> SurfaceFileFormat:
    if requested is not None:
        if not isinstance(requested, SurfaceFileFormat):
            raise TypeError("file_format must be SurfaceFileFormat or None.")
        return requested
    suffix = path.suffix.lower()
    if suffix not in _EXTENSION_FORMAT:
        raise SurfaceUnsupportedFormatError(
            f"Cannot infer a supported surface format from extension {suffix!r}."
        )
    return _EXTENSION_FORMAT[suffix]


def _require_module(module: str, purpose: str, /) -> ModuleType:
    if find_spec(module) is None:
        raise SurfaceProviderUnavailableError(
            f"{purpose} requires installed provider module {module!r}."
        )
    return import_module(module)


def _preflight_file(path: Path, maximum_file_bytes: int, /) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size > maximum_file_bytes:
        raise SurfaceResourceLimitError(
            f"Surface file has {size} bytes, exceeding limit {maximum_file_bytes}."
        )
    return size


def _artifact_digest(path: Path, /) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _meshio_file_format(file_format: SurfaceFileFormat, path: Path, /) -> str:
    if file_format is SurfaceFileFormat.GMSH:
        return "gmsh"
    if file_format in (SurfaceFileFormat.VTK, SurfaceFileFormat.VTU):
        return file_format.value
    return file_format.value


def _array_payload_bytes(mesh: Any, /) -> int:
    total = np.asarray(mesh.points).nbytes
    total += sum(np.asarray(block.data).nbytes for block in mesh.cells)
    total += sum(np.asarray(value).nbytes for value in mesh.point_data.values())
    total += sum(
        np.asarray(value).nbytes for values in mesh.cell_data.values() for value in values
    )
    return int(total)


def _triangle_blocks(mesh: Any, /) -> tuple[tuple[int, ...], np.ndarray]:
    unsupported = tuple(
        block.type
        for block in mesh.cells
        if int(block.dim) == 2 and block.type != "triangle"
    )
    if unsupported:
        names = ", ".join(unsupported)
        raise SurfaceDataCorruptionError(
            f"Surface import refuses implicit linearization or triangulation of two-dimensional cell types: {names}."
        )
    indices = tuple(
        index for index, block in enumerate(mesh.cells) if block.type == "triangle"
    )
    if not indices:
        raise SurfaceDataCorruptionError(
            "Surface artifact contains no linear triangle cells."
        )
    faces = np.concatenate(tuple(np.asarray(mesh.cells[index].data) for index in indices))
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise SurfaceDataCorruptionError(
            "Triangle connectivity must have shape (cells, 3)."
        )
    return indices, faces


def _integer_ids(value: ArrayLike, count: int, name: str, /) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != (count,) or raw.dtype.kind not in "iuf":
        raise SurfaceDataCorruptionError(f"{name} must be one numeric scalar per entity.")
    if raw.dtype.kind == "f" and (
        not np.all(np.isfinite(raw)) or not np.array_equal(raw, np.floor(raw))
    ):
        raise SurfaceDataCorruptionError(f"{name} contains non-integral values.")
    ids = raw.astype(np.int64)
    if np.any(ids < 0) or np.unique(ids).size != ids.size:
        raise SurfaceDataCorruptionError(f"{name} must contain unique non-negative IDs.")
    return ids


def _cell_data(
    mesh: Any, name: str, block_indices: Sequence[int], /
) -> np.ndarray | None:
    if name not in mesh.cell_data:
        return None
    values = mesh.cell_data[name]
    if len(values) != len(mesh.cells):
        raise SurfaceDataCorruptionError(f"Cell field {name!r} is not block-aligned.")
    return np.concatenate(tuple(np.asarray(values[index]) for index in block_indices))


def _marker_values_valid(value: ArrayLike, count: int, /) -> bool:
    array = np.asarray(value)
    return array.shape == (count,) and bool(np.all(array == 0))


def _decode_single_marker(
    point_data: dict[str, Any], prefix: str, point_count: int, /
) -> str | None:
    matches = tuple(name for name in point_data if name.startswith(prefix))
    if not matches:
        return None
    if len(matches) != 1 or not _marker_values_valid(point_data[matches[0]], point_count):
        raise SurfaceDataCorruptionError(
            f"Contradictory metadata markers for {prefix!r}."
        )
    return _decode_text(matches[0][len(prefix) :])


def _decode_provenance(
    point_data: dict[str, Any], point_count: int, /
) -> tuple[str, ...]:
    matches = sorted(name for name in point_data if name.startswith(_META_PROVENANCE))
    result = []
    for name in matches:
        if not _marker_values_valid(point_data[name], point_count):
            raise SurfaceDataCorruptionError("Malformed provenance marker values.")
        suffix = name[len(_META_PROVENANCE) :]
        separator = suffix.find("__")
        if separator <= 0 or not suffix[:separator].isdigit():
            raise SurfaceDataCorruptionError("Malformed provenance marker name.")
        result.append(_decode_text(suffix[separator + 2 :]))
    return tuple(result)


def _decode_tags(
    mesh: Any, block_indices: Sequence[int], cell_count: int, /
) -> tuple[tuple[str, ...], bool]:
    markers = tuple(name for name in mesh.cell_data if name.startswith(_TAG_PREFIX))
    if markers:
        active = np.zeros((len(markers), cell_count), dtype=np.bool_)
        decoded = []
        for row, name in enumerate(markers):
            values = _cell_data(mesh, name, block_indices)
            if values is None or values.shape != (cell_count,):
                raise SurfaceDataCorruptionError("Cell tag marker is not cell-aligned.")
            if not np.all((values == 0) | (values == 1)):
                raise SurfaceDataCorruptionError("Cell tag markers must be zero or one.")
            active[row] = values.astype("bool")
            decoded.append(_decode_text(name[len(_TAG_PREFIX) :]))
        if not np.all(np.sum(active, axis=0) == 1):
            raise SurfaceDataCorruptionError(
                "Each cell requires exactly one encoded tag."
            )
        tags = tuple(decoded[int(index)] for index in np.argmax(active, axis=0))
        return tags, True
    physical = _cell_data(mesh, "gmsh:physical", block_indices)
    if physical is not None:
        reverse = {}
        for name, value in mesh.field_data.items():
            entry = np.asarray(value).reshape((-1,))
            if entry.size >= 2 and int(entry[1]) == 2:
                reverse[int(entry[0])] = str(name)
        tags = tuple(
            reverse.get(int(value), f"physical-{int(value)}") for value in physical
        )
        return tags, True
    return tuple("surface" for _ in range(cell_count)), False


def _field_records(
    fields: Sequence[PortableSurfaceField], /
) -> tuple[SurfaceFieldRecord, ...]:
    return tuple(
        SurfaceFieldRecord(
            field.name,
            field.association,
            tuple(field.values.shape[1:]),
            field.values.dtype.str,
        )
        for field in fields
    )


def _portable_fields(
    mesh: Any,
    block_indices: Sequence[int],
    point_count: int,
    cell_count: int,
    maximum_fields: int,
    /,
) -> tuple[PortableSurfaceField, ...]:
    fields = []
    for name, value in mesh.point_data.items():
        if name in _RESERVED_EXACT or name.startswith(_RESERVED_PREFIXES):
            continue
        array = np.asarray(value)
        if array.shape[0] != point_count:
            raise SurfaceDataCorruptionError(
                f"Point field {name!r} is not point-aligned."
            )
        fields.append(PortableSurfaceField(name, SurfaceFieldAssociation.POINT, array))
    for name in mesh.cell_data:
        if name in _RESERVED_EXACT or name.startswith(_RESERVED_PREFIXES):
            continue
        array = _cell_data(mesh, name, block_indices)
        if array is None or array.shape[0] != cell_count:
            raise SurfaceDataCorruptionError(f"Cell field {name!r} is not cell-aligned.")
        fields.append(PortableSurfaceField(name, SurfaceFieldAssociation.CELL, array))
    if len(fields) > maximum_fields:
        raise SurfaceResourceLimitError(
            f"Surface artifact contains {len(fields)} fields, exceeding limit {maximum_fields}."
        )
    if len({(field.association, field.name) for field in fields}) != len(fields):
        raise SurfaceDataCorruptionError(
            "Portable field association/name pairs must be unique."
        )
    return tuple(fields)


def _loss_permission(losses: Sequence[str], allowed: bool, /) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(str(loss) for loss in losses))
    if normalized and not allowed:
        details = ", ".join(normalized)
        raise SurfaceLossyOperationError(
            f"Surface operation would be lossy ({details}); set allow_lossy=True explicitly."
        )
    return normalized


def _has_inconsistent_adjacent_orientation(faces: np.ndarray, /) -> bool:
    if faces.shape[0] == 0:
        return False
    directed = np.concatenate(
        (faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]), axis=0
    )
    _, counts = np.unique(directed, axis=0, return_counts=True)
    return bool(np.any(counts > 1))


def _repair_changed_orientation(
    input_points: np.ndarray,
    input_faces: np.ndarray,
    repair_evidence: SurfaceRepairEvidence,
    repair_policy: SurfaceRepairPolicy,
    /,
) -> bool:
    if repair_evidence.flipped_face_count > 0:
        return True
    if not repair_policy.extract_solid:
        return False
    if _has_inconsistent_adjacent_orientation(input_faces):
        return True
    if input_faces.shape[0] == 0:
        return False
    tris = input_points[input_faces]
    shifted = tris - tris[0, 0]
    input_volume = float(
        np.sum(np.sum(shifted[:, 0] * np.cross(shifted[:, 1], shifted[:, 2]), axis=1))
        / 6.0
    )
    return input_volume * repair_evidence.closure.signed_volume < 0.0


def _import_meshio_surface(
    source: Path,
    file_format: SurfaceFileFormat,
    policy: SurfaceImportPolicy,
    artifact_digest: str,
    source_identity: str,
    source_path: str,
    /,
) -> SurfaceImportResult:
    meshio = _require_module("meshio", f"{file_format.value} surface import")
    try:
        mesh = meshio.read(source, file_format=_meshio_file_format(file_format, source))
    except meshio.ReadError as error:
        raise SurfaceDataCorruptionError(
            f"Provider could not parse {file_format.value} surface artifact {source}."
        ) from error
    points = np.asarray(mesh.points)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise SurfaceDataCorruptionError("Surface points must have shape (vertices, 3).")
    block_indices, faces = _triangle_blocks(mesh)
    point_count = points.shape[0]
    cell_count = faces.shape[0]
    if point_count > policy.maximum_vertices or cell_count > policy.maximum_cells:
        raise SurfaceResourceLimitError(
            "Surface entity counts exceed the import policy capacities."
        )
    payload_bytes = _array_payload_bytes(mesh)
    if payload_bytes > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError(
            f"Decoded surface payload has {payload_bytes} bytes, exceeding limit {policy.maximum_data_bytes}."
        )

    embedded_unit = _decode_single_marker(mesh.point_data, _UNIT_PREFIX, point_count)
    if (
        embedded_unit is not None
        and _unit_from_symbol(embedded_unit).unit_id != policy.source_length_unit.unit_id
    ):
        raise SurfaceDataCorruptionError(
            "Explicit source_length_unit contradicts the artifact unit marker."
        )
    source_marker = _decode_single_marker(mesh.point_data, _META_SOURCE, point_count)
    revision_marker = _decode_single_marker(mesh.point_data, _META_REVISION, point_count)
    coordinates_marker = _decode_single_marker(
        mesh.point_data, _META_COORDINATES, point_count
    )
    reference_frame_marker = _decode_single_marker(
        mesh.point_data, _META_REFERENCE_FRAME, point_count
    )
    coordinate_kind_marker = _decode_single_marker(
        mesh.point_data, _META_COORDINATE_KIND, point_count
    )
    provenance_marker = _decode_provenance(mesh.point_data, point_count)
    metadata_preserved = (
        source_marker is not None
        and revision_marker is not None
        and coordinates_marker is not None
        and reference_frame_marker is not None
        and coordinate_kind_marker is not None
        and bool(provenance_marker)
    )
    if coordinate_kind_marker is None:
        coordinate_kind: LengthCoordinateKind = "physical"
    else:
        try:
            coordinate_kind = parse(
                coordinate_kind_marker, LengthCoordinateKind, "length_coordinate_kind"
            )
        except ValueError as error:
            raise SurfaceDataCorruptionError(
                f"Invalid encoded coordinate kind marker {coordinate_kind_marker!r}."
            ) from error
    reference_frame = (
        "world" if reference_frame_marker is None else reference_frame_marker
    )

    losses = []
    vertex_data = mesh.point_data.get(_VERTEX_ID)
    if vertex_data is None:
        vertex_ids = np.arange(point_count, dtype=np.int64)
        losses.append("generated_vertex_global_ids")
    else:
        vertex_ids = _integer_ids(vertex_data, point_count, _VERTEX_ID)
    cell_data = _cell_data(mesh, _CELL_ID, block_indices)
    if cell_data is None:
        cell_ids = np.arange(cell_count, dtype=np.int64)
        losses.append("generated_cell_global_ids")
    else:
        cell_ids = _integer_ids(cell_data, cell_count, _CELL_ID)
    tags, tags_preserved = _decode_tags(mesh, block_indices, cell_count)
    if not tags_preserved:
        losses.append("generated_cell_tags")
    if not metadata_preserved:
        losses.append("generated_source_metadata")
    if file_format in (SurfaceFileFormat.STL, SurfaceFileFormat.OBJ):
        losses.append(f"{file_format.value}_cannot_retain_ids_tags_or_fields")
    fields = _portable_fields(
        mesh,
        block_indices,
        point_count,
        cell_count,
        policy.maximum_fields,
    )
    if policy.repair_policy is not None:
        losses.append("surface_repair_replaces_source_topology")
        if vertex_data is not None or cell_data is not None:
            losses.append("repair_discards_source_global_ids")
        if tags_preserved:
            losses.append("repair_discards_cell_tags")
        if fields:
            losses.append("repair_discards_portable_fields")
    losses_ = _loss_permission(losses, policy.allow_lossy)

    source_id = source_identity if source_marker is None else source_marker
    source_revision = artifact_digest if revision_marker is None else revision_marker
    coordinate_system = "cartesian" if coordinates_marker is None else coordinates_marker
    scale = float(conversion_factor(policy.source_length_unit, METER))
    provenance = (
        provenance_marker
        if provenance_marker
        else (f"source-artifact-sha256:{artifact_digest}",)
    )
    metadata = SurfaceMetadata(
        source_id=source_id,
        source_revision=source_revision,
        coordinate_contract=SpatialCoordinateContract(
            METER,
            length_coordinate_kind=coordinate_kind,
            coordinate_system=coordinate_system,
            reference_frame=reference_frame,
        ),
        provenance=(
            *provenance,
            f"surface-import:{file_format.value}",
            f"coordinate-scale-to-si:{scale:.17g}",
        ),
        cell_tags=tags,
    )
    repair_evidence: SurfaceRepairEvidence | None = None
    if policy.repair_policy is not None:
        scaled_points = np.asarray(points, dtype=np.float64) * scale
        repaired = repair_surface_mesh(
            (scaled_points, faces),
            policy=policy.repair_policy,
            metadata=metadata,
        )
        model = repaired.surface
        repair_evidence = repaired.evidence
        orientation_changed = _repair_changed_orientation(
            scaled_points,
            np.asarray(faces, dtype=np.int64),
            repair_evidence,
            policy.repair_policy,
        )
        point_count = repair_evidence.output_vertex_count
        cell_count = repair_evidence.output_triangle_count
        fields = ()
    else:
        model = SurfaceModel.from_triangles(
            np.asarray(points, dtype=np.float64) * scale,
            faces,
            metadata,
            vertex_global_ids=vertex_ids,
            cell_global_ids=cell_ids,
            numeric_version=f"import-{artifact_digest[:16]}",
            repair_orientation=(
                policy.orientation is SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE
            ),
        )
        orientation_changed = model.orientation_repair is not None and bool(
            np.any(np.asarray(model.orientation_repair.orientation_signs) < 0)
        )
    report = SurfaceInteropReport(
        operation="import",
        file_format=file_format,
        provider="meshio",
        source_length_unit=policy.source_length_unit,
        target_length_unit=METER,
        coordinate_scale=scale,
        source_id=source_id,
        source_revision=source_revision,
        artifact_digest=artifact_digest,
        vertex_count=point_count,
        cell_count=cell_count,
        source_ids_preserved=(
            repair_evidence is None and vertex_data is not None and cell_data is not None
        ),
        tags_preserved=repair_evidence is None and tags_preserved,
        source_metadata_preserved=metadata_preserved,
        orientation_changed=orientation_changed,
        lossy=bool(losses_) or repair_evidence is not None,
        losses=losses_,
        fields=_field_records(fields),
        source_path=source_path,
    )
    return SurfaceImportResult(model, fields, report, None, repair_evidence)


def _import_cad_surface(
    source: Path,
    file_format: SurfaceFileFormat,
    policy: SurfaceImportPolicy,
    /,
) -> SurfaceImportResult:
    from ...interchange._cad import CadImportPolicy
    from ...interchange._iges import read_iges
    from ...interchange._step import read_step
    from ..brep._constructors import BRepTessellationPolicy

    cad_policy = CadImportPolicy(
        SpatialCoordinateContract(policy.source_length_unit),
        tessellation=BRepTessellationPolicy(
            linear_deflection=policy.cad_linear_deflection_in_source_units,
            angular_deflection=policy.cad_angular_deflection,
            trim_samples_per_edge=policy.cad_trim_samples_per_edge,
        ),
    )
    if file_format is SurfaceFileFormat.STEP:
        cad_result = read_step(source, cad_policy, trusted_root=source.parent)
    elif file_format is SurfaceFileFormat.IGES:
        cad_result = read_iges(source, cad_policy, trusted_root=source.parent)
    else:
        raise SurfaceUnsupportedFormatError(
            f"{file_format.value} has no native B-Rep codec."
        )
    cad_model = cad_result.model
    tessellation = cad_model.tessellation
    if tessellation is None:
        raise RuntimeError(
            "An explicit CAD surface import requires its requested native tessellation."
        )
    points = np.asarray(tessellation.vertices)
    faces = np.asarray(tessellation.triangles)
    if points.shape[0] > policy.maximum_vertices or faces.shape[0] > policy.maximum_cells:
        raise SurfaceResourceLimitError(
            "CAD tessellation exceeds surface entity capacities."
        )
    payload_bytes = points.nbytes + faces.nbytes
    if payload_bytes > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError("CAD tessellation exceeds decoded data capacity.")
    # The codec's own import losses (dropped records, synthesized boundaries,
    # chart-closure repairs, source tolerances) stay visible on this boundary.
    loss_candidates = [
        "cad_exact_geometry_tessellated_for_authoritative_cell_mesh",
        "generated_tessellation_global_ids",
        "source_entity_names_and_presentation_metadata_not_carried_by_cell_mesh",
        *(f"cad_import:{loss.category}:{loss.path}" for loss in cad_result.report.losses),
    ]
    if policy.repair_policy is not None:
        loss_candidates.append("surface_repair_replaces_source_topology")
        loss_candidates.append("repair_discards_cell_tags")
    losses = _loss_permission(loss_candidates, policy.allow_lossy)
    face_ids = np.asarray(tessellation.face_ids, dtype=np.int32)
    tags = tuple(cad_model.physical_tags[int(index)] for index in face_ids)
    scale = float(conversion_factor(policy.source_length_unit, METER))
    source_id = cad_model.report.source_id
    source_revision = cad_model.source_revision
    artifact_digest = cad_result.source_digest
    metadata = SurfaceMetadata(
        source_id=source_id,
        source_revision=source_revision,
        coordinate_contract=SpatialCoordinateContract(METER),
        provenance=(
            f"native-cad-import:{file_format.value}",
            f"source-artifact-sha256:{artifact_digest}",
            f"coordinate-scale-to-si:{scale:.17g}",
            "authoritative-cellmesh-from-native-brep-tessellation",
        ),
        cell_tags=tags,
    )
    repair_evidence: SurfaceRepairEvidence | None = None
    if policy.repair_policy is not None:
        scaled_points = points * scale
        repaired = repair_surface_mesh(
            (scaled_points, faces),
            policy=policy.repair_policy,
            metadata=metadata,
        )
        model = repaired.surface
        repair_evidence = repaired.evidence
        orientation_changed = _repair_changed_orientation(
            scaled_points,
            np.asarray(faces, dtype=np.int64),
            repair_evidence,
            policy.repair_policy,
        )
        out_vertices = repair_evidence.output_vertex_count
        out_cells = repair_evidence.output_triangle_count
    else:
        model = SurfaceModel.from_triangles(
            points * scale,
            faces,
            metadata,
            numeric_version=f"cad-{artifact_digest[:16]}",
            repair_orientation=(
                policy.orientation is SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE
            ),
        )
        orientation_changed = model.orientation_repair is not None and bool(
            np.any(np.asarray(model.orientation_repair.orientation_signs) < 0)
        )
        out_vertices = points.shape[0]
        out_cells = faces.shape[0]
    report = SurfaceInteropReport(
        operation="import",
        file_format=file_format,
        provider="phydrax native CAD",
        source_length_unit=policy.source_length_unit,
        target_length_unit=METER,
        coordinate_scale=scale,
        source_id=source_id,
        source_revision=source_revision,
        artifact_digest=artifact_digest,
        vertex_count=out_vertices,
        cell_count=out_cells,
        source_ids_preserved=False,
        tags_preserved=False,
        source_metadata_preserved=False,
        orientation_changed=orientation_changed,
        lossy=True,
        losses=losses,
        fields=(),
        source_path=str(source),
    )
    return SurfaceImportResult(model, (), report, cad_model, repair_evidence)


def import_surface(
    path: str | Path,
    policy: SurfaceImportPolicy,
    /,
    *,
    file_format: SurfaceFileFormat | None = None,
) -> SurfaceImportResult:
    """Import a surface in SI, retaining the input path only in the report."""

    if not isinstance(policy, SurfaceImportPolicy):
        raise TypeError("policy must be SurfaceImportPolicy.")
    source = Path(path).expanduser().absolute()
    format_ = _resolve_format(source, file_format)
    if format_ in (SurfaceFileFormat.STEP, SurfaceFileFormat.IGES):
        return _import_cad_surface(source, format_, policy)
    if format_ is SurfaceFileFormat.THREE_MF:
        raise SurfaceUnsupportedFormatError(
            "3MF is a write-only solid export; no 3MF surface importer exists."
        )
    _require_module("meshio", f"{format_.value} surface import")
    resource = read_bounded_resource(
        source.name,
        trusted_root=source.parent,
        limits=ResourceLimits(
            policy.maximum_file_bytes,
            64,
            policy.maximum_vertices + policy.maximum_cells,
            policy.maximum_fields,
            1024,
        ),
    )
    with TemporaryDirectory(prefix="phydrax-surface-read-") as temporary:
        staged = Path(temporary) / source.name
        staged.write_bytes(resource.data)
        return _import_meshio_surface(
            staged,
            format_,
            policy,
            resource.manifest.content_sha256,
            content_source_identity(format_.value, resource.manifest.content_sha256),
            str(source),
        )


def _validate_export_fields(
    fields: Sequence[PortableSurfaceField],
    point_count: int,
    cell_count: int,
    maximum_fields: int,
    /,
) -> tuple[PortableSurfaceField, ...]:
    values = tuple(fields)
    if len(values) > maximum_fields:
        raise SurfaceResourceLimitError("Portable field count exceeds export capacity.")
    if not all(isinstance(field, PortableSurfaceField) for field in values):
        raise TypeError("fields must contain PortableSurfaceField values.")
    if len({(field.association, field.name) for field in values}) != len(values):
        raise ValueError("Portable field association/name pairs must be unique.")
    for field in values:
        expected = (
            point_count
            if field.association is SurfaceFieldAssociation.POINT
            else cell_count
        )
        if field.values.shape[0] != expected:
            raise ValueError(
                f"Field {field.name!r} has {field.values.shape[0]} entities; expected {expected}."
            )
    return values


def _metadata_point_data(
    model: SurfaceModel,
    point_count: int,
    unit: UnitDefinition,
    /,
) -> dict[str, np.ndarray]:
    marker = np.zeros((point_count,), dtype=np.uint8)
    contract = model.metadata.coordinate_contract
    data = {
        _META_SOURCE + _encode_text(model.metadata.source_id): marker,
        _META_REVISION + _encode_text(model.metadata.source_revision): marker,
        _META_COORDINATES + _encode_text(contract.coordinate_system): marker,
        _META_REFERENCE_FRAME + _encode_text(contract.reference_frame): marker,
        _META_COORDINATE_KIND + _encode_text(contract.length_coordinate_kind): marker,
        _UNIT_PREFIX + _encode_text(unit.symbol): marker,
    }
    for index, entry in enumerate(model.metadata.provenance):
        data[f"{_META_PROVENANCE}{index:08d}__{_encode_text(entry)}"] = marker
    return data


def _meshio_export_mesh(
    meshio: Any,
    model: SurfaceModel,
    fields: Sequence[PortableSurfaceField],
    target_unit: UnitDefinition,
    include_metadata: bool,
    /,
) -> Any:
    source_unit = model.metadata.coordinate_contract.length_unit
    scale = float(conversion_factor(source_unit, target_unit))
    points = np.asarray(model.mesh.coordinates, dtype=np.float64) * scale
    faces = np.asarray(_surface_connectivity(model.mesh).cell_vertices, dtype=np.int32)[
        :, :3
    ]
    point_data = {}
    cell_data = {}
    field_data = {}
    if include_metadata:
        point_data.update(_metadata_point_data(model, points.shape[0], target_unit))
        point_data[_VERTEX_ID] = np.asarray(model.mesh.vertex_global_ids, dtype=np.int64)
        cell_data[_CELL_ID] = [
            np.asarray(model.mesh.entity_set(2).entity_ids, dtype=np.int64)
        ]
        unique_tags = tuple(dict.fromkeys(model.metadata.cell_tags))
        for tag in unique_tags:
            cell_data[_TAG_PREFIX + _encode_text(tag)] = [
                np.asarray(
                    [value == tag for value in model.metadata.cell_tags], dtype=np.uint8
                )
            ]
        if unique_tags:
            codes = {tag: index + 1 for index, tag in enumerate(unique_tags)}
            physical = np.asarray(
                [codes[tag] for tag in model.metadata.cell_tags], dtype=np.int32
            )
            cell_data["gmsh:physical"] = [physical]
            cell_data["gmsh:geometrical"] = [physical]
            field_data = {
                tag: np.asarray((code, 2), dtype=np.int32) for tag, code in codes.items()
            }
        for field in fields:
            if field.association is SurfaceFieldAssociation.POINT:
                point_data[field.name] = np.asarray(field.values)
            else:
                cell_data[field.name] = [np.asarray(field.values)]
    return meshio.Mesh(
        points,
        [("triangle", faces)],
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
    )


_THREE_MF_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_THREE_MF_MODEL_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_THREE_MF_METADATA = "urn:phydrax:3mf:surface"
_THREE_MF_MODEL_PART = "3D/3dmodel.model"
# 3MF core units (ST_Unit); kilometers have no 3MF unit.
_THREE_MF_UNITS = {
    "um": "micron",
    "mm": "millimeter",
    "cm": "centimeter",
    "in": "inch",
    "ft": "foot",
    "m": "meter",
}
_THREE_MF_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" '
    'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    "</Types>\n"
)
_THREE_MF_RELATIONSHIPS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    f'<Relationship Target="/{_THREE_MF_MODEL_PART}" Id="rel0" '
    f'Type="{_THREE_MF_MODEL_TYPE}"/>'
    "</Relationships>\n"
)
# Fixed member order, timestamp, host system and permissions: equal inputs give
# byte-identical packages on every platform.
_THREE_MF_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def _three_mf_unit(unit: UnitDefinition, /) -> str:
    name = _THREE_MF_UNITS.get(unit.symbol)
    if name is None or _LENGTH_UNITS.get(unit.symbol) != unit:
        raise SurfaceUnsupportedFormatError(
            f"3MF has no model unit for {unit.symbol!r}; choose micron, millimeter, "
            "centimeter, inch, foot or meter."
        )
    return name


def _three_mf_metadata(
    model: SurfaceModel, unit: UnitDefinition, /
) -> list[tuple[str, str]]:
    metadata = model.metadata
    contract = metadata.coordinate_contract
    entries = [
        ("source_id", metadata.source_id),
        ("source_revision", metadata.source_revision),
        ("coordinate_system", contract.coordinate_system),
        ("reference_frame", contract.reference_frame),
        ("length_coordinate_kind", contract.length_coordinate_kind),
        ("length_unit", unit.symbol),
        ("model_id", model.model_id),
    ]
    entries.extend(
        (f"provenance_{index:08d}", entry)
        for index, entry in enumerate(metadata.provenance)
    )
    return entries


def _encode_three_mf(
    points: np.ndarray,
    faces: np.ndarray,
    unit_name: str,
    metadata: Sequence[tuple[str, str]],
    /,
) -> bytes:
    """Canonical 3MF core package: one closed mesh object and one build item.

    Coordinates are written as shortest round-trip decimal strings, so every
    binary64 coordinate decodes bit-identically.
    """
    rows = [
        '<?xml version="1.0" encoding="UTF-8"?>\n',
        f'<model unit="{unit_name}" xml:lang="en-US" xmlns="{_THREE_MF_CORE}" '
        f'xmlns:phydrax="{_THREE_MF_METADATA}">\n',
        '<metadata name="Application">phydrax</metadata>\n',
    ]
    rows.extend(
        f'<metadata name="phydrax:{name}" preserve="1">{escape(value)}</metadata>\n'
        for name, value in metadata
    )
    rows.append('<resources>\n<object id="1" type="model">\n<mesh>\n<vertices>\n')
    rows.extend(
        f'<vertex x="{x!r}" y="{y!r}" z="{z!r}"/>\n' for x, y, z in points.tolist()
    )
    rows.append("</vertices>\n<triangles>\n")
    rows.extend(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in faces.tolist())
    rows.append(
        '</triangles>\n</mesh>\n</object>\n</resources>\n<build>\n<item objectid="1"/>\n'
        "</build>\n</model>\n"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for name, text in (
            ("[Content_Types].xml", _THREE_MF_CONTENT_TYPES),
            ("_rels/.rels", _THREE_MF_RELATIONSHIPS),
            (_THREE_MF_MODEL_PART, "".join(rows)),
        ):
            member = zipfile.ZipInfo(name, date_time=_THREE_MF_TIMESTAMP)
            member.create_system = 0
            member.external_attr = 0o644 << 16
            package.writestr(
                member,
                text.encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    return buffer.getvalue()


def _decode_three_mf(
    payload: bytes, /
) -> tuple[np.ndarray, np.ndarray, str, dict[str, str]]:
    """Decode the single-object package written by `_encode_three_mf`."""
    core = f"{{{_THREE_MF_CORE}}}"
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as package:
            relationships = ElementTree.fromstring(package.read("_rels/.rels"))
            targets = [
                item.get("Target", "")
                for item in relationships
                if item.get("Type") == _THREE_MF_MODEL_TYPE
            ]
            if len(targets) != 1:
                raise SurfaceDataCorruptionError("3MF package needs one model part.")
            root = ElementTree.fromstring(package.read(targets[0].lstrip("/")))
    except (KeyError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise SurfaceDataCorruptionError("3MF package is malformed.") from error
    objects = root.findall(f"{core}resources/{core}object")
    items = root.findall(f"{core}build/{core}item")
    if (
        len(objects) != 1
        or objects[0].get("type", "model") != "model"
        or [item.get("objectid") for item in items] != [objects[0].get("id")]
    ):
        raise SurfaceDataCorruptionError("3MF package must build one model object.")
    mesh = objects[0].find(f"{core}mesh")
    if mesh is None:
        raise SurfaceDataCorruptionError("3MF model object has no mesh.")
    points = np.asarray(
        [
            [float(vertex.get(axis, "nan")) for axis in "xyz"]
            for vertex in mesh.iterfind(f"{core}vertices/{core}vertex")
        ],
        dtype=np.float64,
    ).reshape((-1, 3))
    faces = np.asarray(
        [
            [int(triangle.get(key, "-1")) for key in ("v1", "v2", "v3")]
            for triangle in mesh.iterfind(f"{core}triangles/{core}triangle")
        ],
        dtype=np.int64,
    ).reshape((-1, 3))
    metadata = {
        str(item.get("name")): item.text or "" for item in root.findall(f"{core}metadata")
    }
    return points, faces, str(root.get("unit", "")), metadata


def _export_three_mf(
    destination: Path,
    model: SurfaceModel,
    policy: SurfaceExportPolicy,
    fields: Sequence[PortableSurfaceField],
    /,
) -> SurfaceExportResult:
    """Write a 3MF solid, which requires a closed, oriented 2-manifold certificate."""
    audit = model.audit(
        SurfaceAuditPolicy(require_closed=True, require_outward_orientation=True)
    )
    if not bool(np.asarray(audit.valid)):
        raise SurfaceSolidCertificateError(audit)
    certificate = SurfaceValidityCertificate(audit)
    unit = policy.target_length_unit
    unit_name = _three_mf_unit(unit)
    source_unit = model.metadata.coordinate_contract.length_unit
    scale = float(conversion_factor(source_unit, unit))
    points = np.asarray(model.mesh.coordinates, dtype=np.float64) * scale
    faces = np.asarray(_surface_connectivity(model.mesh).cell_vertices, dtype=np.int64)[
        :, :3
    ]
    # The package's vertex and triangle order are the only identities 3MF keeps.
    vertex_ids = np.asarray(model.mesh.vertex_global_ids, dtype=np.int64)
    cell_ids = np.asarray(model.mesh.entity_set(2).entity_ids, dtype=np.int64)
    ids_kept = bool(
        np.array_equal(vertex_ids, np.arange(vertex_ids.size))
        and np.array_equal(cell_ids, np.arange(cell_ids.size))
    )
    loss_candidates = []
    if not ids_kept:
        loss_candidates.append("3mf_cannot_retain_global_ids")
    if model.metadata.cell_tags:
        loss_candidates.append("3mf_cannot_retain_cell_tags")
    if fields:
        loss_candidates.append("3mf_cannot_retain_portable_fields")
    losses = _loss_permission(loss_candidates, policy.allow_lossy)
    if points.nbytes + faces.nbytes > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError("3MF export payload exceeds its data byte limit.")
    metadata = _three_mf_metadata(model, unit)
    metadata.append(("certificate_id", certificate.certificate_id))
    encoded = _encode_three_mf(points, faces, unit_name, metadata)
    if len(encoded) > policy.maximum_file_bytes:
        raise SurfaceResourceLimitError("Surface export exceeds its file byte limit.")
    decoded_points, decoded_faces, decoded_unit, decoded_metadata = _decode_three_mf(
        encoded
    )
    if (
        decoded_points.tobytes() != points.tobytes()
        or not np.array_equal(decoded_faces, faces)
        or decoded_unit != unit_name
        or decoded_metadata.get("phydrax:certificate_id") != certificate.certificate_id
        or decoded_metadata.get("phydrax:reference_frame")
        != model.metadata.coordinate_contract.reference_frame
        or decoded_metadata.get("phydrax:length_coordinate_kind")
        != model.metadata.coordinate_contract.length_coordinate_kind
    ):
        raise SurfaceDataCorruptionError(
            "3MF codec changed coordinates, triangles, unit or metadata."
        )
    publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = SurfaceInteropReport(
        operation="export",
        file_format=SurfaceFileFormat.THREE_MF,
        provider="phydrax-3mf",
        source_length_unit=source_unit,
        target_length_unit=unit,
        coordinate_scale=scale,
        source_id=model.metadata.source_id,
        source_revision=model.metadata.source_revision,
        artifact_digest=hashlib.sha256(encoded).hexdigest(),
        vertex_count=int(points.shape[0]),
        cell_count=int(faces.shape[0]),
        source_ids_preserved=ids_kept,
        tags_preserved=not model.metadata.cell_tags,
        source_metadata_preserved=True,
        orientation_changed=False,
        lossy=bool(losses),
        losses=losses,
        fields=(),
    )
    return SurfaceExportResult(destination, report, certificate)


def export_surface(
    path: str | Path,
    model: SurfaceModel,
    policy: SurfaceExportPolicy,
    /,
    *,
    file_format: SurfaceFileFormat | None = None,
    fields: Sequence[PortableSurfaceField] = (),
) -> SurfaceExportResult:
    """Export an authoritative SurfaceModel without implicit geometry changes."""

    if not isinstance(model, SurfaceModel):
        raise TypeError("model must be SurfaceModel.")
    if not isinstance(policy, SurfaceExportPolicy):
        raise TypeError("policy must be SurfaceExportPolicy.")
    destination = Path(path).expanduser().resolve()
    format_ = _resolve_format(destination, file_format)
    if format_ in (SurfaceFileFormat.STEP, SurfaceFileFormat.IGES):
        raise SurfaceUnsupportedFormatError(
            "Triangle SurfaceModel has no exact STEP/IGES CAD writer; "
            "surface mesh export is not promoted to source CAD."
        )
    if (
        model.metadata.coordinate_contract.length_unit.reference_system_id
        != policy.target_length_unit.reference_system_id
    ):
        raise SurfaceInteropError(
            "Surface export requires source and target units in one reference system."
        )
    point_count = model.mesh.coordinates.shape[0]
    cell_count = int(model.mesh.connectivity.cell_count)
    if point_count > policy.maximum_vertices or cell_count > policy.maximum_cells:
        raise SurfaceResourceLimitError("Surface entity counts exceed export capacities.")
    fields_ = _validate_export_fields(
        fields,
        point_count,
        cell_count,
        policy.maximum_fields,
    )
    if format_ is SurfaceFileFormat.THREE_MF:
        return _export_three_mf(destination, model, policy, fields_)
    meshio = _require_module("meshio", f"{format_.value} surface export")
    loss_candidates = []
    include_metadata = format_ in (
        SurfaceFileFormat.GMSH,
        SurfaceFileFormat.VTK,
        SurfaceFileFormat.VTU,
    )
    if not include_metadata:
        loss_candidates.extend(
            (
                f"{format_.value}_cannot_retain_global_ids",
                f"{format_.value}_cannot_retain_cell_tags",
                f"{format_.value}_cannot_retain_units_or_provenance",
            )
        )
        if fields_:
            loss_candidates.append(f"{format_.value}_cannot_retain_portable_fields")
    losses = _loss_permission(loss_candidates, policy.allow_lossy)
    mesh = _meshio_export_mesh(
        meshio,
        model,
        fields_,
        policy.target_length_unit,
        include_metadata,
    )
    payload_bytes = _array_payload_bytes(mesh)
    if payload_bytes > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError(
            f"Export payload has {payload_bytes} bytes, exceeding limit {policy.maximum_data_bytes}."
        )
    write_format = _meshio_file_format(format_, destination)
    with TemporaryDirectory(prefix="phydrax-surface-write-") as temporary:
        staged = Path(temporary) / destination.name
        try:
            if format_ is SurfaceFileFormat.GMSH:
                meshio.write(staged, mesh, file_format="gmsh22", binary=policy.binary)
            elif format_ in (
                SurfaceFileFormat.VTK,
                SurfaceFileFormat.VTU,
                SurfaceFileFormat.STL,
            ):
                meshio.write(staged, mesh, file_format=write_format, binary=policy.binary)
            else:
                meshio.write(staged, mesh, file_format=write_format)
        except meshio.WriteError as error:
            raise SurfaceInteropError(
                f"Provider could not write {format_.value} surface artifact {destination}."
            ) from error
        if staged.stat().st_size > policy.maximum_file_bytes:
            raise SurfaceResourceLimitError("Surface export exceeds its file byte limit.")
        decoded = meshio.read(staged, file_format=write_format)
        _, decoded_faces = _triangle_blocks(decoded)
        _, expected_faces = _triangle_blocks(mesh)
        if not np.array_equal(
            np.asarray(decoded.points), np.asarray(mesh.points)
        ) or not np.array_equal(decoded_faces, expected_faces):
            raise SurfaceDataCorruptionError(
                "Surface codec changed coordinates or triangle connectivity."
            )
        digest = _artifact_digest(staged)
        encoded = staged.read_bytes()
    publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = SurfaceInteropReport(
        operation="export",
        file_format=format_,
        provider="meshio",
        source_length_unit=model.metadata.coordinate_contract.length_unit,
        target_length_unit=policy.target_length_unit,
        coordinate_scale=float(
            conversion_factor(
                model.metadata.coordinate_contract.length_unit,
                policy.target_length_unit,
            )
        ),
        source_id=model.metadata.source_id,
        source_revision=model.metadata.source_revision,
        artifact_digest=digest,
        vertex_count=point_count,
        cell_count=cell_count,
        source_ids_preserved=include_metadata,
        tags_preserved=include_metadata,
        source_metadata_preserved=include_metadata,
        orientation_changed=False,
        lossy=bool(losses),
        losses=losses,
        fields=_field_records(fields_) if include_metadata else (),
    )
    return SurfaceExportResult(destination, report)


__all__ = [
    "PortableSurfaceField",
    "SurfaceDataCorruptionError",
    "SurfaceExportPolicy",
    "SurfaceExportResult",
    "SurfaceFieldAssociation",
    "SurfaceFieldRecord",
    "SurfaceFileFormat",
    "SurfaceImportPolicy",
    "SurfaceImportResult",
    "SurfaceInteropError",
    "SurfaceInteropReport",
    "SurfaceLossyOperationError",
    "SurfaceOrientationPolicy",
    "SurfaceProviderUnavailableError",
    "SurfaceResourceLimitError",
    "SurfaceSolidCertificateError",
    "SurfaceUnsupportedFormatError",
    "export_surface",
    "import_surface",
]
