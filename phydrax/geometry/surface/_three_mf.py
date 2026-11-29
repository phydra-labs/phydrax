#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native 3MF Core single-object and multi-object assembly reader and writer."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import final
from xml.etree import ElementTree
from xml.sax.saxutils import escape

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._external_resource import (
    content_source_identity,
    read_bounded_resource,
    ResourceLimits,
    ResourceReadError,
)
from ..._physical import LengthCoordinateKind, SpatialCoordinateContract
from ..._publication import publish_bytes
from ..._strict import StrictModule
from ...typing import checked, parse
from ...units import (
    CENTIMETER,
    conversion_factor,
    FOOT,
    INCH,
    METER,
    MICROMETER,
    MILLIMETER,
    UnitDefinition,
)
from ._contracts import (
    SurfaceAuditPolicy,
    SurfaceMetadata,
    SurfaceValidityCertificate,
)
from ._interop import (
    _LENGTH_UNITS,
    _loss_permission,
    _repair_changed_orientation,
    PortableSurfaceField,
    SurfaceDataCorruptionError,
    SurfaceExportPolicy,
    SurfaceExportResult,
    SurfaceFileFormat,
    SurfaceImportPolicy,
    SurfaceImportResult,
    SurfaceInteropReport,
    SurfaceOrientationPolicy,
    SurfaceResourceLimitError,
    SurfaceSolidCertificateError,
    SurfaceUnsupportedFormatError,
)
from ._model import _surface_connectivity, SurfaceModel
from ._repair import repair_surface_mesh, SurfaceRepairEvidence


_THREE_MF_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_THREE_MF_MODEL_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
_THREE_MF_METADATA = "urn:phydrax:3mf:surface"
_THREE_MF_MODEL_PART = "3D/3dmodel.model"
# 3MF core units (ST_Unit); kilometers have no 3MF unit.
_THREE_MF_UNITS: dict[str, str] = {
    "um": "micron",
    "mm": "millimeter",
    "cm": "centimeter",
    "in": "inch",
    "ft": "foot",
    "m": "meter",
}
_THREE_MF_UNIT_TO_DEFINITION: dict[str, UnitDefinition] = {
    "micron": MICROMETER,
    "millimeter": MILLIMETER,
    "centimeter": CENTIMETER,
    "inch": INCH,
    "foot": FOOT,
    "meter": METER,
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
_ZIP_READ_CHUNK_BYTES = 65536


def _three_mf_unit(unit: UnitDefinition, /) -> str:
    name = _THREE_MF_UNITS.get(unit.symbol)
    if name is None or _LENGTH_UNITS.get(unit.symbol) != unit:
        raise SurfaceUnsupportedFormatError(
            f"3MF has no model unit for {unit.symbol!r}; choose micron, millimeter, "
            "centimeter, inch, foot or meter."
        )
    return name


def _three_mf_unit_definition(unit_name: str, /) -> UnitDefinition:
    cleaned = unit_name.strip().lower()
    unit = _THREE_MF_UNIT_TO_DEFINITION.get(cleaned)
    if unit is None:
        supported = ", ".join(_THREE_MF_UNIT_TO_DEFINITION)
        raise SurfaceDataCorruptionError(
            f"Unsupported 3MF model unit {unit_name!r}; expected one of {supported}."
        )
    return unit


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


def _pack_three_mf_zip(model_xml: str, /) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for name, text in (
            ("[Content_Types].xml", _THREE_MF_CONTENT_TYPES),
            ("_rels/.rels", _THREE_MF_RELATIONSHIPS),
            (_THREE_MF_MODEL_PART, model_xml),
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
    return _pack_three_mf_zip("".join(rows))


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
        vertex_count=points.shape[0],
        cell_count=faces.shape[0],
        source_ids_preserved=ids_kept,
        tags_preserved=not model.metadata.cell_tags,
        source_metadata_preserved=True,
        orientation_changed=False,
        lossy=bool(losses),
        losses=losses,
        fields=(),
    )
    return SurfaceExportResult(destination, report, certificate)


# ------------------------------------------------ multi-object 3MF data types


def _validate_affine_transform(transform: ArrayLike | None, /) -> Array | None:
    if transform is None:
        return None
    arr = np.asarray(transform, dtype=np.float64)
    if arr.shape == (3, 4):
        promoted = np.eye(4, dtype=np.float64)
        promoted[:3, :] = arr
        arr = promoted
    elif arr.shape != (4, 4):
        raise ValueError(
            f"ThreeMfObject.transform must have shape (4, 4) or (3, 4); got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("ThreeMfObject.transform must contain only finite entries.")
    if not np.allclose(arr[3, :], np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)):
        raise ValueError("ThreeMfObject.transform bottom row must be [0, 0, 0, 1].")
    return jnp.asarray(arr, dtype=jnp.float64)


def _validate_color_rgb(
    color_rgb: tuple[float, float, float] | None, /
) -> tuple[float, float, float] | None:
    if color_rgb is None:
        return None
    if (
        not isinstance(color_rgb, tuple)
        or len(color_rgb) != 3
        or any(
            isinstance(c, (bool, np.bool_))
            or not isinstance(c, (int, float))
            or not np.isfinite(c)
            or not 0.0 <= float(c) <= 1.0
            for c in color_rgb
        )
    ):
        raise ValueError(
            f"ThreeMfObject.color_rgb must be finite RGB triple in [0, 1] or None; got {color_rgb!r}"
        )
    return (float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]))


@final
class ThreeMfObject(StrictModule):
    """One named 3MF solid object with optional affine transform and material."""

    name: str = eqx.field(static=True)
    surface: SurfaceModel
    transform: Array | None
    material_name: str | None = eqx.field(static=True)
    color_rgb: tuple[float, float, float] | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        name: str,
        surface: SurfaceModel,
        transform: ArrayLike | None = None,
        material_name: str | None = None,
        color_rgb: tuple[float, float, float] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"ThreeMfObject.name must be a nonempty string; got {name!r}"
            )
        if material_name is not None and (
            not isinstance(material_name, str) or not material_name.strip()
        ):
            raise ValueError(
                f"ThreeMfObject.material_name must be a nonempty string or None; got {material_name!r}"
            )
        self.name = name.strip()
        self.surface = surface
        self.transform = _validate_affine_transform(transform)
        self.material_name = None if material_name is None else material_name.strip()
        self.color_rgb = _validate_color_rgb(color_rgb)


@final
class ThreeMfAssemblyExportResult(StrictModule):
    """Completed multi-object 3MF assembly export with per-object certificates."""

    path: Path = eqx.field(static=True)
    object_count: int = eqx.field(static=True)
    certificates: tuple[SurfaceValidityCertificate, ...]
    report: SurfaceInteropReport = eqx.field(static=True)

    @checked
    def __init__(
        self,
        path: Path,
        object_count: int,
        certificates: tuple[SurfaceValidityCertificate, ...],
        report: SurfaceInteropReport,
    ) -> None:
        if (
            isinstance(object_count, (bool, np.bool_))
            or not isinstance(object_count, int)
            or object_count <= 0
        ):
            raise ValueError(
                "ThreeMfAssemblyExportResult.object_count must be positive int."
            )
        self.path = path
        self.object_count = object_count
        self.certificates = certificates
        self.report = report


@final
class ThreeMfAssemblyImportResult(StrictModule):
    """Imported multi-object 3MF assembly with per-object surfaces, transforms, and materials."""

    objects: tuple[ThreeMfObject, ...]
    report: SurfaceInteropReport = eqx.field(static=True)

    @checked
    def __init__(
        self,
        objects: tuple[ThreeMfObject, ...],
        report: SurfaceInteropReport,
    ) -> None:
        if (
            not isinstance(objects, tuple)
            or not objects
            or any(not isinstance(obj, ThreeMfObject) for obj in objects)
        ):
            raise TypeError(
                "ThreeMfAssemblyImportResult.objects must be a nonempty tuple of ThreeMfObject."
            )
        self.objects = objects
        self.report = report


# -------------------------------------------- bounded 3MF archive & XML reader


def _read_zip_member_bounded(
    package: zipfile.ZipFile, name: str, remaining_bytes: int, /
) -> bytes:
    try:
        info = package.getinfo(name)
    except KeyError as error:
        raise SurfaceDataCorruptionError(
            f"3MF archive is missing required member {name!r}."
        ) from error
    if info.file_size > remaining_bytes:
        raise SurfaceResourceLimitError(
            f"3MF member {name!r} uncompressed size exceeds remaining data byte limit ({remaining_bytes})."
        )
    out = bytearray()
    total = 0
    with package.open(info, "r") as stream:
        while True:
            chunk = stream.read(min(_ZIP_READ_CHUNK_BYTES, remaining_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > remaining_bytes:
                raise SurfaceResourceLimitError(
                    f"3MF member {name!r} decompressed stream exceeds data byte limit."
                )
            out.extend(chunk)
    return bytes(out)


def _parse_safe_xml(raw: bytes, label: str, /) -> ElementTree.Element:
    upper = raw.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise SurfaceDataCorruptionError(
            f"3MF XML part {label!r} must not contain DTD or ENTITY declarations."
        )
    try:
        return ElementTree.fromstring(raw)
    except ElementTree.ParseError as error:
        raise SurfaceDataCorruptionError(
            f"3MF XML part {label!r} is malformed."
        ) from error


def _parse_3mf_transform(raw: str | None, /) -> np.ndarray:
    if raw is None or not raw.strip():
        return np.eye(4, dtype=np.float64)
    tokens = raw.strip().split()
    if len(tokens) != 12:
        raise SurfaceDataCorruptionError(
            f"3MF transform must contain 12 numbers; got {len(tokens)}."
        )
    try:
        vals = [float(token) for token in tokens]
    except ValueError as error:
        raise SurfaceDataCorruptionError(
            "3MF transform contains non-numeric values."
        ) from error
    if any(not np.isfinite(v) for v in vals):
        raise SurfaceDataCorruptionError("3MF transform contains non-finite values.")
    m00, m01, m02, m10, m11, m12, m20, m21, m22, m30, m31, m32 = vals
    return np.asarray(
        (
            (m00, m10, m20, m30),
            (m01, m11, m21, m31),
            (m02, m12, m22, m32),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


def _format_3mf_transform(matrix: np.ndarray, /) -> str:
    vals = (
        float(matrix[0, 0]),
        float(matrix[1, 0]),
        float(matrix[2, 0]),
        float(matrix[0, 1]),
        float(matrix[1, 1]),
        float(matrix[2, 1]),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
        float(matrix[2, 2]),
        float(matrix[0, 3]),
        float(matrix[1, 3]),
        float(matrix[2, 3]),
    )
    return " ".join(repr(v) for v in vals)


def _parse_hex_color(value: str | None, /) -> tuple[float, float, float] | None:
    if value is None or not value.strip():
        return None
    text = value.strip()
    if not text.startswith("#") or len(text) not in (7, 9):
        raise SurfaceDataCorruptionError(f"Invalid 3MF displaycolor {value!r}.")
    try:
        r = int(text[1:3], 16) / 255.0
        g = int(text[3:5], 16) / 255.0
        b = int(text[5:7], 16) / 255.0
    except ValueError as error:
        raise SurfaceDataCorruptionError(
            f"Invalid 3MF displaycolor {value!r}."
        ) from error
    return (r, g, b)


def _format_hex_color(rgb: tuple[float, float, float], /) -> str:
    channels = [max(0, min(255, round(c * 255.0))) for c in rgb]
    return f"#{channels[0]:02X}{channels[1]:02X}{channels[2]:02X}"


@dataclass(frozen=True, slots=True)
class _ParsedThreeMfLeaf:
    object_id: str
    object_name: str
    points: np.ndarray
    faces: np.ndarray
    transform: np.ndarray
    material_name: str | None
    color_rgb: tuple[float, float, float] | None


@dataclass(frozen=True, slots=True)
class _ParsedThreeMfMeshObj:
    object_id: str
    name: str
    points: np.ndarray
    faces: np.ndarray
    pid: str | None
    pindex: int | None


@dataclass(frozen=True, slots=True)
class _ParsedThreeMfCompObj:
    object_id: str
    name: str
    components: tuple[tuple[str, np.ndarray], ...]
    pid: str | None
    pindex: int | None


@dataclass(frozen=True, slots=True)
class _ParsedThreeMfPackage:
    unit: UnitDefinition
    metadata: dict[str, str]
    leaves: tuple[_ParsedThreeMfLeaf, ...]
    multi_object: bool


def _parse_basematerials(
    root: ElementTree.Element, core: str, /
) -> dict[tuple[str, int], tuple[str, tuple[float, float, float] | None]]:
    materials: dict[tuple[str, int], tuple[str, tuple[float, float, float] | None]] = {}
    for group in root.findall(f"{core}resources/{core}basematerials"):
        group_id = group.get("id")
        if not group_id:
            raise SurfaceDataCorruptionError("3MF basematerials group lacks id.")
        for idx, base in enumerate(group.findall(f"{core}base")):
            name = (base.get("name") or f"material_{group_id}_{idx}").strip()
            color = _parse_hex_color(base.get("displaycolor"))
            materials[(group_id, idx)] = (name, color)
    return materials


def _parse_3mf_mesh_element(
    mesh: ElementTree.Element,
    core: str,
    policy: SurfaceImportPolicy,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    vert_elems = list(mesh.iterfind(f"{core}vertices/{core}vertex"))
    tri_elems = list(mesh.iterfind(f"{core}triangles/{core}triangle"))
    if len(vert_elems) > policy.maximum_vertices or len(tri_elems) > policy.maximum_cells:
        raise SurfaceResourceLimitError(
            "3MF mesh entity counts exceed the import policy capacities."
        )
    if not vert_elems or not tri_elems:
        raise SurfaceDataCorruptionError("3MF mesh requires vertices and triangles.")
    try:
        points = np.asarray(
            [[float(v.attrib[axis]) for axis in "xyz"] for v in vert_elems],
            dtype=np.float64,
        )
        faces = np.asarray(
            [[int(t.attrib[key]) for key in ("v1", "v2", "v3")] for t in tri_elems],
            dtype=np.int64,
        )
    except (KeyError, ValueError) as error:
        raise SurfaceDataCorruptionError(
            "3MF mesh contains missing or invalid vertex/triangle attributes."
        ) from error
    if not np.all(np.isfinite(points)):
        raise SurfaceDataCorruptionError(
            "3MF mesh contains non-finite vertex coordinates."
        )
    if np.any(faces < 0) or np.any(faces >= points.shape[0]):
        raise SurfaceDataCorruptionError("3MF triangle vertex index is out of bounds.")
    return points, faces


def _parse_3mf_objects(
    root: ElementTree.Element, core: str, policy: SurfaceImportPolicy, /
) -> dict[str, _ParsedThreeMfMeshObj | _ParsedThreeMfCompObj]:
    objects: dict[str, _ParsedThreeMfMeshObj | _ParsedThreeMfCompObj] = {}
    for obj in root.findall(f"{core}resources/{core}object"):
        obj_id = obj.get("id")
        if not obj_id or obj_id in objects:
            raise SurfaceDataCorruptionError(
                f"Invalid or duplicate 3MF object id {obj_id!r}."
            )
        obj_name = (obj.get("name") or "").strip()
        pid = obj.get("pid")
        raw_pindex = obj.get("pindex")
        pindex: int | None = None
        if raw_pindex is not None:
            try:
                pindex = int(raw_pindex)
            except ValueError as error:
                raise SurfaceDataCorruptionError(
                    f"Invalid 3MF pindex {raw_pindex!r}."
                ) from error
        mesh = obj.find(f"{core}mesh")
        comps = obj.find(f"{core}components")
        if mesh is not None:
            points, faces = _parse_3mf_mesh_element(mesh, core, policy)
            objects[obj_id] = _ParsedThreeMfMeshObj(
                obj_id, obj_name, points, faces, pid, pindex
            )
        elif comps is not None:
            children: list[tuple[str, np.ndarray]] = []
            for comp in comps.findall(f"{core}component"):
                target_id = comp.get("objectid")
                if not target_id:
                    raise SurfaceDataCorruptionError("3MF component lacks objectid.")
                children.append((target_id, _parse_3mf_transform(comp.get("transform"))))
            objects[obj_id] = _ParsedThreeMfCompObj(
                obj_id, obj_name, tuple(children), pid, pindex
            )
        else:
            raise SurfaceDataCorruptionError(
                f"3MF object {obj_id!r} contains neither mesh nor components."
            )
    return objects


def _expand_3mf_build_items(
    root: ElementTree.Element,
    core: str,
    objects: dict[str, _ParsedThreeMfMeshObj | _ParsedThreeMfCompObj],
    materials: dict[tuple[str, int], tuple[str, tuple[float, float, float] | None]],
    policy: SurfaceImportPolicy,
    /,
) -> list[_ParsedThreeMfLeaf]:
    build_items = root.findall(f"{core}build/{core}item")
    if not build_items:
        raise SurfaceDataCorruptionError("3MF package contains no build items.")
    leaves: list[_ParsedThreeMfLeaf] = []
    total_verts = 0
    total_cells = 0
    for item in build_items:
        root_obj_id = item.get("objectid")
        if not root_obj_id or root_obj_id not in objects:
            raise SurfaceDataCorruptionError(
                f"3MF build item references unknown objectid {root_obj_id!r}."
            )
        root_xform = _parse_3mf_transform(item.get("transform"))
        stack: list[tuple[str, np.ndarray, tuple[str, ...], str | None, int | None]] = [
            (root_obj_id, root_xform, (root_obj_id,), None, None)
        ]
        while stack:
            cur_id, cur_xform, path, inherited_pid, inherited_pindex = stack.pop()
            obj = objects.get(cur_id)
            if obj is None:
                raise SurfaceDataCorruptionError(
                    f"3MF component references unknown objectid {cur_id!r}."
                )
            eff_pid = obj.pid if obj.pid is not None else inherited_pid
            eff_pindex = obj.pindex if obj.pindex is not None else inherited_pindex
            if isinstance(obj, _ParsedThreeMfMeshObj):
                total_verts += obj.points.shape[0]
                total_cells += obj.faces.shape[0]
                if (
                    total_verts > policy.maximum_vertices
                    or total_cells > policy.maximum_cells
                ):
                    raise SurfaceResourceLimitError(
                        "3MF assembly entity counts exceed import policy capacities."
                    )
                mat_name: str | None = None
                color_rgb: tuple[float, float, float] | None = None
                if eff_pid is not None and eff_pindex is not None:
                    mat_entry = materials.get((eff_pid, eff_pindex))
                    if mat_entry is not None:
                        mat_name, color_rgb = mat_entry
                leaves.append(
                    _ParsedThreeMfLeaf(
                        object_id=obj.object_id,
                        object_name=obj.name,
                        points=obj.points,
                        faces=obj.faces,
                        transform=cur_xform,
                        material_name=mat_name,
                        color_rgb=color_rgb,
                    )
                )
            else:
                for child_id, child_xform in reversed(obj.components):
                    if child_id in path:
                        raise SurfaceDataCorruptionError(
                            f"3MF component hierarchy contains a cycle at objectid {child_id!r}."
                        )
                    stack.append(
                        (
                            child_id,
                            cur_xform @ child_xform,
                            (*path, child_id),
                            eff_pid,
                            eff_pindex,
                        )
                    )
    return leaves


def _decode_three_mf_package(
    payload: bytes, policy: SurfaceImportPolicy, /
) -> _ParsedThreeMfPackage:
    core = f"{{{_THREE_MF_CORE}}}"
    remaining = policy.maximum_data_bytes
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as package:
            rels_raw = _read_zip_member_bounded(package, "_rels/.rels", remaining)
            remaining -= len(rels_raw)
            relationships = _parse_safe_xml(rels_raw, "_rels/.rels")
            targets = [
                item.get("Target", "")
                for item in relationships
                if item.get("Type") == _THREE_MF_MODEL_TYPE
            ]
            if len(targets) != 1 or not targets[0]:
                raise SurfaceDataCorruptionError("3MF package needs one model part.")
            model_part = targets[0].lstrip("/")
            model_raw = _read_zip_member_bounded(package, model_part, remaining)
            root = _parse_safe_xml(model_raw, model_part)
    except zipfile.BadZipFile as error:
        raise SurfaceDataCorruptionError(
            "3MF package is not a valid ZIP archive."
        ) from error
    raw_unit = root.get("unit")
    unit = _three_mf_unit_definition("millimeter" if raw_unit is None else raw_unit)
    metadata = {
        str(item.get("name")): item.text or "" for item in root.findall(f"{core}metadata")
    }
    materials = _parse_basematerials(root, core)
    objects = _parse_3mf_objects(root, core, policy)
    leaves = _expand_3mf_build_items(root, core, objects, materials, policy)
    total_bytes = sum(leaf.points.nbytes + leaf.faces.nbytes for leaf in leaves)
    if total_bytes > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError(
            f"Decoded 3MF payload has {total_bytes} bytes, exceeding limit {policy.maximum_data_bytes}."
        )
    return _ParsedThreeMfPackage(
        unit=unit,
        metadata=metadata,
        leaves=tuple(leaves),
        multi_object=len(leaves) > 1,
    )


def _extract_phydrax_3mf_metadata(
    raw_meta: dict[str, str],
    artifact_digest: str,
    source_identity: str,
    /,
) -> tuple[str, str, str, str, LengthCoordinateKind, tuple[str, ...], bool]:
    source_marker = raw_meta.get("phydrax:source_id")
    revision_marker = raw_meta.get("phydrax:source_revision")
    coords_marker = raw_meta.get("phydrax:coordinate_system")
    frame_marker = raw_meta.get("phydrax:reference_frame")
    kind_marker = raw_meta.get("phydrax:length_coordinate_kind")
    prov_entries = [
        (key, value)
        for key, value in sorted(raw_meta.items())
        if key.startswith("phydrax:provenance_")
    ]
    provenance_marker = tuple(value for _, value in prov_entries)
    preserved = (
        source_marker is not None
        and revision_marker is not None
        and coords_marker is not None
        and frame_marker is not None
        and kind_marker is not None
        and bool(provenance_marker)
    )
    if kind_marker is None:
        coordinate_kind: LengthCoordinateKind = "physical"
    else:
        try:
            coordinate_kind = parse(
                kind_marker, LengthCoordinateKind, "length_coordinate_kind"
            )
        except ValueError as error:
            raise SurfaceDataCorruptionError(
                f"Invalid encoded 3MF coordinate kind {kind_marker!r}."
            ) from error
    return (
        source_identity if source_marker is None else source_marker,
        artifact_digest if revision_marker is None else revision_marker,
        "cartesian" if coords_marker is None else coords_marker,
        "world" if frame_marker is None else frame_marker,
        coordinate_kind,
        provenance_marker
        if provenance_marker
        else (f"source-artifact-sha256:{artifact_digest}",),
        preserved,
    )


def _leaf_cell_tag(leaf: _ParsedThreeMfLeaf, multi_object: bool, /) -> str | None:
    if not multi_object and not leaf.object_name and leaf.material_name is None:
        return None
    parts = [f"object_id={leaf.object_id}"]
    if leaf.object_name:
        parts.append(f"object_name={leaf.object_name}")
    if leaf.material_name is not None:
        parts.append(f"material_id={leaf.material_name}")
    return ";".join(parts)


def _import_three_mf(
    source: Path,
    policy: SurfaceImportPolicy,
    /,
) -> SurfaceImportResult:
    try:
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
    except ResourceReadError as error:
        if error.reason == "limit":
            raise SurfaceResourceLimitError(str(error)) from error
        raise SurfaceDataCorruptionError(str(error)) from error
    parsed = _decode_three_mf_package(resource.data, policy)
    artifact_digest = resource.manifest.content_sha256
    source_identity = content_source_identity(
        SurfaceFileFormat.THREE_MF.value, artifact_digest
    )
    (
        source_id,
        source_revision,
        coordinate_system,
        reference_frame,
        coordinate_kind,
        provenance,
        metadata_preserved,
    ) = _extract_phydrax_3mf_metadata(parsed.metadata, artifact_digest, source_identity)
    scale = float(conversion_factor(parsed.unit, METER))
    merged_points: list[np.ndarray] = []
    merged_faces: list[np.ndarray] = []
    merged_tags: list[str] = []
    has_tags = False
    vert_offset = 0
    for leaf in parsed.leaves:
        linear = leaf.transform[:3, :3]
        translation = leaf.transform[:3, 3]
        transformed = (leaf.points @ linear.T + translation) * scale
        faces = leaf.faces.copy()
        if float(np.linalg.det(linear)) < 0.0:
            faces = faces[:, (0, 2, 1)]
        merged_points.append(transformed)
        merged_faces.append(faces + vert_offset)
        vert_offset += transformed.shape[0]
        tag = _leaf_cell_tag(leaf, parsed.multi_object)
        if tag is not None:
            has_tags = True
            merged_tags.extend([tag] * faces.shape[0])
    points = np.concatenate(merged_points, axis=0)
    faces = np.concatenate(merged_faces, axis=0)
    losses_list: list[str] = []
    if not metadata_preserved:
        losses_list.append("generated_source_metadata")
    if policy.repair_policy is not None:
        losses_list.append("surface_repair_replaces_source_topology")
        if has_tags:
            losses_list.append("repair_discards_cell_tags")
    losses = _loss_permission(losses_list, policy.allow_lossy)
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
            "surface-import:3mf",
            f"coordinate-scale-to-si:{scale:.17g}",
        ),
        cell_tags=tuple(merged_tags) if has_tags else (),
    )
    repair_evidence: SurfaceRepairEvidence | None = None
    if policy.repair_policy is not None:
        repaired = repair_surface_mesh(
            (points, faces), policy=policy.repair_policy, metadata=metadata
        )
        model = repaired.surface
        repair_evidence = repaired.evidence
        orientation_changed = _repair_changed_orientation(
            points, faces, repair_evidence, policy.repair_policy
        )
        point_count = repair_evidence.output_vertex_count
        cell_count = repair_evidence.output_triangle_count
    else:
        model = SurfaceModel.from_triangles(
            points,
            faces,
            metadata,
            numeric_version=f"import-{artifact_digest[:16]}",
            repair_orientation=(
                policy.orientation is SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE
            ),
        )
        orientation_changed = model.orientation_repair is not None and bool(
            np.any(np.asarray(model.orientation_repair.orientation_signs) < 0)
        )
        point_count = points.shape[0]
        cell_count = faces.shape[0]
    report = SurfaceInteropReport(
        operation="import",
        file_format=SurfaceFileFormat.THREE_MF,
        provider="phydrax-3mf",
        source_length_unit=parsed.unit,
        target_length_unit=METER,
        coordinate_scale=scale,
        source_id=source_id,
        source_revision=source_revision,
        artifact_digest=artifact_digest,
        vertex_count=point_count,
        cell_count=cell_count,
        source_ids_preserved=repair_evidence is None and metadata_preserved,
        tags_preserved=repair_evidence is None and has_tags,
        source_metadata_preserved=metadata_preserved,
        orientation_changed=orientation_changed,
        lossy=bool(losses) or repair_evidence is not None,
        losses=losses,
        fields=(),
        source_path=str(source),
    )
    return SurfaceImportResult(model, (), report, None, repair_evidence)


def _encode_three_mf_assembly(
    unit_name: str,
    metadata: Sequence[tuple[str, str]],
    materials: Sequence[tuple[str, tuple[float, float, float]]],
    encoded_objects: Sequence[
        tuple[int, str, np.ndarray, np.ndarray, int | None, np.ndarray | None]
    ],
    /,
) -> bytes:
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
    rows.append("<resources>\n")
    if materials:
        rows.append('<basematerials id="1">\n')
        for mat_name, rgb in materials:
            rows.append(
                f'<base name="{escape(mat_name)}" displaycolor="{_format_hex_color(rgb)}"/>\n'
            )
        rows.append("</basematerials>\n")
    for obj_id, name, points, faces, mat_idx, _ in encoded_objects:
        mat_attr = f' pid="1" pindex="{mat_idx}"' if mat_idx is not None else ""
        rows.append(
            f'<object id="{obj_id}" type="model" name="{escape(name)}"{mat_attr}>\n'
            "<mesh>\n<vertices>\n"
        )
        rows.extend(
            f'<vertex x="{x!r}" y="{y!r}" z="{z!r}"/>\n' for x, y, z in points.tolist()
        )
        rows.append("</vertices>\n<triangles>\n")
        rows.extend(
            f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in faces.tolist()
        )
        rows.append("</triangles>\n</mesh>\n</object>\n")
    rows.append("</resources>\n<build>\n")
    for obj_id, _, _, _, _, transform in encoded_objects:
        if transform is not None and not np.array_equal(
            transform, np.eye(4, dtype=np.float64)
        ):
            rows.append(
                f'<item objectid="{obj_id}" transform="{_format_3mf_transform(transform)}"/>\n'
            )
        else:
            rows.append(f'<item objectid="{obj_id}"/>\n')
    rows.append("</build>\n</model>\n")
    return _pack_three_mf_zip("".join(rows))


def export_three_mf_assembly(
    path: str | Path,
    objects: Sequence[ThreeMfObject],
    policy: SurfaceExportPolicy,
    /,
) -> ThreeMfAssemblyExportResult:
    """Export multiple closed oriented 2-manifold SurfaceModels to one 3MF assembly."""
    if not isinstance(policy, SurfaceExportPolicy):
        raise TypeError("policy must be SurfaceExportPolicy.")
    items = tuple(objects)
    if not items or any(not isinstance(item, ThreeMfObject) for item in items):
        raise ValueError("objects must be a nonempty sequence of ThreeMfObject values.")
    destination = Path(path).expanduser().resolve()
    unit = policy.target_length_unit
    unit_name = _three_mf_unit(unit)
    certificates: list[SurfaceValidityCertificate] = []
    materials_table: list[tuple[str, tuple[float, float, float]]] = []
    material_index_map: dict[tuple[str, tuple[float, float, float]], int] = {}
    encoded_objects: list[
        tuple[int, str, np.ndarray, np.ndarray, int | None, np.ndarray | None]
    ] = []
    has_materials = any(
        item.material_name is not None or item.color_rgb is not None for item in items
    )
    next_id = 2 if has_materials else 1
    total_verts = 0
    total_cells = 0
    total_bytes = 0
    for item in items:
        audit = item.surface.audit(
            SurfaceAuditPolicy(require_closed=True, require_outward_orientation=True)
        )
        if not bool(np.asarray(audit.valid)):
            raise SurfaceSolidCertificateError(audit)
        certificates.append(SurfaceValidityCertificate(audit))
        source_unit = item.surface.metadata.coordinate_contract.length_unit
        scale = float(conversion_factor(source_unit, unit))
        points = np.asarray(item.surface.mesh.coordinates, dtype=np.float64) * scale
        faces = np.asarray(
            _surface_connectivity(item.surface.mesh).cell_vertices, dtype=np.int64
        )[:, :3]
        total_verts += points.shape[0]
        total_cells += faces.shape[0]
        total_bytes += points.nbytes + faces.nbytes
        if total_verts > policy.maximum_vertices or total_cells > policy.maximum_cells:
            raise SurfaceResourceLimitError(
                "3MF assembly entity counts exceed export capacities."
            )
        if total_bytes > policy.maximum_data_bytes:
            raise SurfaceResourceLimitError(
                "3MF assembly payload exceeds its data byte limit."
            )
        mat_idx: int | None = None
        if item.material_name is not None or item.color_rgb is not None:
            m_name = item.material_name if item.material_name is not None else item.name
            m_rgb = (0.8, 0.8, 0.8) if item.color_rgb is None else item.color_rgb
            key = (m_name, m_rgb)
            if key not in material_index_map:
                material_index_map[key] = len(materials_table)
                materials_table.append(key)
            mat_idx = material_index_map[key]
        scaled_xform: np.ndarray | None = None
        if item.transform is not None:
            scaled_xform = np.array(item.transform, dtype=np.float64, copy=True)
            scaled_xform[:3, 3] *= scale
        encoded_objects.append((next_id, item.name, points, faces, mat_idx, scaled_xform))
        next_id += 1
    first_meta = items[0].surface.metadata
    first_contract = first_meta.coordinate_contract
    meta_entries = [
        ("source_id", first_meta.source_id),
        ("source_revision", first_meta.source_revision),
        ("coordinate_system", first_contract.coordinate_system),
        ("reference_frame", first_contract.reference_frame),
        ("length_coordinate_kind", first_contract.length_coordinate_kind),
        ("length_unit", unit.symbol),
        ("provenance_00000000", "3mf-assembly-export"),
        *(
            (f"object_{obj_id}_certificate_id", cert.certificate_id)
            for (obj_id, *_), cert in zip(encoded_objects, certificates, strict=True)
        ),
    ]
    encoded = _encode_three_mf_assembly(
        unit_name, meta_entries, materials_table, encoded_objects
    )
    if len(encoded) > policy.maximum_file_bytes:
        raise SurfaceResourceLimitError(
            "3MF assembly export exceeds its file byte limit."
        )
    publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    first_source_unit = first_contract.length_unit
    report = SurfaceInteropReport(
        operation="export",
        file_format=SurfaceFileFormat.THREE_MF,
        provider="phydrax-3mf",
        source_length_unit=first_source_unit,
        target_length_unit=unit,
        coordinate_scale=float(conversion_factor(first_source_unit, unit)),
        source_id=first_meta.source_id,
        source_revision=first_meta.source_revision,
        artifact_digest=hashlib.sha256(encoded).hexdigest(),
        vertex_count=total_verts,
        cell_count=total_cells,
        source_ids_preserved=True,
        tags_preserved=True,
        source_metadata_preserved=True,
        orientation_changed=False,
        lossy=False,
        losses=(),
        fields=(),
    )
    return ThreeMfAssemblyExportResult(
        destination, len(items), tuple(certificates), report
    )


def import_three_mf_assembly(
    path: str | Path,
    policy: SurfaceImportPolicy,
    /,
) -> ThreeMfAssemblyImportResult:
    """Import a single- or multi-object 3MF archive preserving per-object transforms and materials."""
    if not isinstance(policy, SurfaceImportPolicy):
        raise TypeError("policy must be SurfaceImportPolicy.")
    source = Path(path).expanduser().absolute()
    try:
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
    except ResourceReadError as error:
        if error.reason == "limit":
            raise SurfaceResourceLimitError(str(error)) from error
        raise SurfaceDataCorruptionError(str(error)) from error
    parsed = _decode_three_mf_package(resource.data, policy)
    artifact_digest = resource.manifest.content_sha256
    source_identity = content_source_identity(
        SurfaceFileFormat.THREE_MF.value, artifact_digest
    )
    (
        source_id,
        source_revision,
        coordinate_system,
        reference_frame,
        coordinate_kind,
        provenance,
        metadata_preserved,
    ) = _extract_phydrax_3mf_metadata(parsed.metadata, artifact_digest, source_identity)
    losses_list: list[str] = []
    if not metadata_preserved:
        losses_list.append("generated_source_metadata")
    losses = _loss_permission(losses_list, policy.allow_lossy)
    scale = float(conversion_factor(parsed.unit, METER))
    identity = np.eye(4, dtype=np.float64)
    imported_objects: list[ThreeMfObject] = []
    total_verts = 0
    total_cells = 0
    any_orientation_changed = False
    for idx, leaf in enumerate(parsed.leaves):
        obj_name = leaf.object_name or f"object_{leaf.object_id}"
        local_points = leaf.points * scale
        obj_meta = SurfaceMetadata(
            source_id=f"{source_id}:{obj_name}",
            source_revision=source_revision,
            coordinate_contract=SpatialCoordinateContract(
                METER,
                length_coordinate_kind=coordinate_kind,
                coordinate_system=coordinate_system,
                reference_frame=reference_frame,
            ),
            provenance=(
                *provenance,
                f"3mf-object-id:{leaf.object_id}",
                f"3mf-build-index:{idx}",
                f"coordinate-scale-to-si:{scale:.17g}",
            ),
        )
        surface = SurfaceModel.from_triangles(
            local_points,
            leaf.faces,
            obj_meta,
            numeric_version=f"import-{artifact_digest[:16]}-{idx}",
            repair_orientation=(
                policy.orientation is SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE
            ),
        )
        if surface.orientation_repair is not None and bool(
            np.any(np.asarray(surface.orientation_repair.orientation_signs) < 0)
        ):
            any_orientation_changed = True
        scaled_xform = np.array(leaf.transform, dtype=np.float64, copy=True)
        scaled_xform[:3, 3] *= scale
        xform_out = None if np.array_equal(scaled_xform, identity) else scaled_xform
        imported_objects.append(
            ThreeMfObject(
                name=obj_name,
                surface=surface,
                transform=xform_out,
                material_name=leaf.material_name,
                color_rgb=leaf.color_rgb,
            )
        )
        total_verts += local_points.shape[0]
        total_cells += leaf.faces.shape[0]
    report = SurfaceInteropReport(
        operation="import",
        file_format=SurfaceFileFormat.THREE_MF,
        provider="phydrax-3mf",
        source_length_unit=parsed.unit,
        target_length_unit=METER,
        coordinate_scale=scale,
        source_id=source_id,
        source_revision=source_revision,
        artifact_digest=artifact_digest,
        vertex_count=total_verts,
        cell_count=total_cells,
        source_ids_preserved=metadata_preserved,
        tags_preserved=True,
        source_metadata_preserved=metadata_preserved,
        orientation_changed=any_orientation_changed,
        lossy=bool(losses),
        losses=losses,
        fields=(),
        source_path=str(source),
    )
    return ThreeMfAssemblyImportResult(tuple(imported_objects), report)


__all__ = [
    "ThreeMfAssemblyExportResult",
    "ThreeMfAssemblyImportResult",
    "ThreeMfObject",
    "export_three_mf_assembly",
    "import_three_mf_assembly",
]
