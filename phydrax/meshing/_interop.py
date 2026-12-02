#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import io
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import h5py
import numpy as np
from numpy.typing import ArrayLike

from .._external_resource import (
    content_source_identity,
    open_bounded_resource,
    read_bounded_resource,
    ResourceLimits,
)
from .._fingerprint import canonical_fingerprint
from .._hdf5_resource import HDF5Limits, HDF5Manifest, inspect_hdf5_resource
from .._mesh_file_profiles import MeshFileProfile, resolve_mesh_file_profile
from .._physical import SpatialCoordinateContract
from .._publication import publish_bytes, publish_resource_set
from .._resource_set import read_bounded_resource_set, ResourceSetLimits
from ..discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    equispaced_lagrange_element,
    FiniteElementSpec,
    lagrange_element,
    serendipity_element,
    tetrahedral_connectivity,
)
from ..discretization._cell_ordering import (
    is_serendipity_cell_type,
    lagrange_node_permutation,
    MESHIO_CELL_TYPES,
    meshio_reference_nodes,
    reference_node_permutation,
    vtk_lagrange_reference_nodes,
)
from ..interchange import (
    AdapterCapability,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
    MeshArrayArtifact,
    MeshArrayAssociation,
    MeshArrayBlock,
    MeshArrayField,
)
from ..interchange._mesh_arrays import MeshArraySelection
from ..interchange._mesh_table import (
    decode_native_mesh_bytes,
    encode_native_mesh_bytes,
    NativeCellBlock,
    NativeMeshData,
)
from ._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
    RegionRole,
    validate_mesh_labels,
    validate_mesh_zones,
)
from ._scope import MeshingEntityKind, MeshingScope


if TYPE_CHECKING:
    from ..interchange._report import _AdapterDirection, _AdapterLossCategory


_POINT_IDS = "phydrax_point_global_ids"
_CELL_IDS = "phydrax_cell_global_ids"
_QUALIFIED_CELL_KINDS = {
    "simplex:1": "interval",
    "simplex:2": "triangle",
    "simplex:3": "tetrahedron",
    "tensor:1": "interval",
    "tensor:2": "quadrilateral",
    "tensor:3": "hexahedron",
}
_CORNER_COUNTS: dict[str, int] = {
    "interval": 2,
    "triangle": 3,
    "quadrilateral": 4,
    "tetrahedron": 4,
    "hexahedron": 8,
    "prism": 6,
    "pyramid": 5,
}
_VTK_LAGRANGE_CELL_KINDS: dict[str, str] = {
    "VTK_LAGRANGE_CURVE": "interval",
    "VTK_LAGRANGE_TRIANGLE": "triangle",
    "VTK_LAGRANGE_QUADRILATERAL": "quadrilateral",
    "VTK_LAGRANGE_TETRAHEDRON": "tetrahedron",
    "VTK_LAGRANGE_HEXAHEDRON": "hexahedron",
    "VTK_LAGRANGE_WEDGE": "prism",
    "VTK_LAGRANGE_PYRAMID": "pyramid",
}
_KIND_TO_VTK_LAGRANGE: dict[str, str] = {
    value: key for key, value in _VTK_LAGRANGE_CELL_KINDS.items()
}
_SERENDIPITY_REVERSE_TYPES: dict[tuple[str, int], str] = {
    (kind, order): name
    for name, (kind, order, _) in MESHIO_CELL_TYPES.items()
    if is_serendipity_cell_type(name)
}
_LAGRANGE_REVERSE_TYPES: dict[tuple[str, int], str] = {
    (kind, order): name
    for name, (kind, order, _) in MESHIO_CELL_TYPES.items()
    if not is_serendipity_cell_type(name)
}

_XDMF_TO_CELL_TYPE: dict[str, str] = {
    "Polyline": "line",
    "PolyLine": "line",
    "Line": "line",
    "Edge_3": "line3",
    "Edge_4": "line4",
    "Line_4": "line4",
    "Edge_5": "line5",
    "Line_5": "line5",
    "Triangle": "triangle",
    "Triangle_6": "triangle6",
    "Tri_6": "triangle6",
    "Triangle_10": "triangle10",
    "Triangle_15": "triangle15",
    "Quadrilateral": "quad",
    "Quad": "quad",
    "Quadrilateral_8": "quad8",
    "Quad_8": "quad8",
    "Quadrilateral_9": "quad9",
    "Quad_9": "quad9",
    "Quadrilateral_16": "quad16",
    "Quadrilateral_25": "quad25",
    "Tetrahedron": "tetra",
    "Tet": "tetra",
    "Tetrahedron_10": "tetra10",
    "Tet_10": "tetra10",
    "Tetrahedron_20": "tetra20",
    "Tetrahedron_35": "tetra35",
    "Hexahedron": "hexahedron",
    "Hex": "hexahedron",
    "Hexahedron_20": "hexahedron20",
    "Hex_20": "hexahedron20",
    "Hexahedron_27": "hexahedron27",
    "Hex_27": "hexahedron27",
    "Hexahedron_64": "hexahedron64",
    "Hex_64": "hexahedron64",
    "Hexahedron_125": "hexahedron125",
    "Hex_125": "hexahedron125",
    "Wedge": "wedge",
    "Wedge_15": "wedge15",
    "Wedge_18": "wedge18",
    "Wedge_40": "wedge40",
    "Pyramid": "pyramid",
    "Pyramid_13": "pyramid13",
    "Pyramid_14": "pyramid14",
    "Pyramid_30": "pyramid30",
}
_CELL_TYPE_TO_XDMF: dict[str, str] = {
    "line": "Polyline",
    "line3": "Edge_3",
    "line4": "Edge_4",
    "line5": "Edge_5",
    "triangle": "Triangle",
    "triangle6": "Triangle_6",
    "triangle10": "Triangle_10",
    "triangle15": "Triangle_15",
    "quad": "Quadrilateral",
    "quad8": "Quadrilateral_8",
    "quad9": "Quadrilateral_9",
    "quad16": "Quadrilateral_16",
    "quad25": "Quadrilateral_25",
    "tetra": "Tetrahedron",
    "tetra10": "Tetrahedron_10",
    "tetra20": "Tetrahedron_20",
    "tetra35": "Tetrahedron_35",
    "hexahedron": "Hexahedron",
    "hexahedron20": "Hexahedron_20",
    "hexahedron27": "Hexahedron_27",
    "hexahedron64": "Hexahedron_64",
    "hexahedron125": "Hexahedron_125",
    "wedge": "Wedge",
    "wedge15": "Wedge_15",
    "wedge18": "Wedge_18",
    "wedge40": "Wedge_40",
    "pyramid": "Pyramid",
    "pyramid13": "Pyramid_13",
    "pyramid14": "Pyramid_14",
    "pyramid30": "Pyramid_30",
}
_XDMF_MIXED_CODES: dict[int, tuple[str, int]] = {
    2: ("line", 2),
    4: ("triangle", 3),
    5: ("quad", 4),
    6: ("tetra", 4),
    7: ("pyramid", 5),
    8: ("wedge", 6),
    9: ("hexahedron", 8),
    34: ("line3", 3),
    35: ("quad9", 9),
    36: ("triangle6", 6),
    37: ("quad8", 8),
    38: ("tetra10", 10),
    39: ("pyramid13", 13),
    40: ("wedge15", 15),
    41: ("hexahedron20", 20),
    48: ("hexahedron27", 27),
    49: ("wedge18", 18),
}


def _reference_cell_kind(cell_kind: str, /) -> str:
    """Resolve dimension-qualified scientific kinds to reference cell kinds."""
    return _QUALIFIED_CELL_KINDS.get(cell_kind, cell_kind)


def _lagrange_node_count(cell_kind: str, order: int, /) -> int:
    if cell_kind == "interval":
        return order + 1
    if cell_kind == "triangle":
        return (order + 1) * (order + 2) // 2
    if cell_kind == "quadrilateral":
        return (order + 1) ** 2
    if cell_kind == "tetrahedron":
        return (order + 1) * (order + 2) * (order + 3) // 6
    if cell_kind == "hexahedron":
        return (order + 1) ** 3
    if cell_kind == "prism":
        return (order + 1) ** 2 * (order + 2) // 2
    if cell_kind == "pyramid":
        return (order + 1) * (order + 2) * (2 * order + 3) // 6
    raise ValueError(f"Unsupported Lagrange cell kind {cell_kind!r}.")


def _infer_lagrange_order(cell_kind: str, node_count: int, /) -> int | None:
    if node_count < _CORNER_COUNTS[cell_kind]:
        return None
    order = 1
    while True:
        count = _lagrange_node_count(cell_kind, order)
        if count == node_count:
            return order
        if count > node_count:
            return None
        order += 1


def _resolve_source_cell_type(
    source_cell_type: str, node_count: int | None = None, /
) -> tuple[str, int, int, str] | None:
    if source_cell_type in MESHIO_CELL_TYPES:
        kind, order, corners = MESHIO_CELL_TYPES[source_cell_type]
        return kind, order, corners, source_cell_type
    if source_cell_type in _VTK_LAGRANGE_CELL_KINDS and node_count is not None:
        kind = _VTK_LAGRANGE_CELL_KINDS[source_cell_type]
        order = _infer_lagrange_order(kind, node_count)
        if order is None:
            return None
        canonical = _LAGRANGE_REVERSE_TYPES.get((kind, order), source_cell_type)
        return kind, order, _CORNER_COUNTS[kind], canonical
    return None


def _corner_count_for_source_type(source_cell_type: str, cell_kind: str, /) -> int:
    if source_cell_type in MESHIO_CELL_TYPES:
        return MESHIO_CELL_TYPES[source_cell_type][2]
    kind = _reference_cell_kind(cell_kind)
    if kind in _CORNER_COUNTS:
        return _CORNER_COUNTS[kind]
    raise ValueError(f"Unsupported source cell type {source_cell_type!r}.")


def _coordinate_element_for_block(
    source_cell_type: str, cell_kind: str, order: int, /
) -> FiniteElementSpec:
    if is_serendipity_cell_type(source_cell_type):
        return serendipity_element(_reference_cell_kind(cell_kind), order)
    if order >= 3:
        return equispaced_lagrange_element(cell_kind, order)
    return lagrange_element(cell_kind, order)


def _node_permutation_for_source(
    source_cell_type: str,
    cell_kind: str,
    order: int,
    target_nodes: ArrayLike,
    /,
) -> np.ndarray:
    if source_cell_type in MESHIO_CELL_TYPES:
        return reference_node_permutation(source_cell_type, target_nodes)
    if source_cell_type in _VTK_LAGRANGE_CELL_KINDS:
        source_nodes = vtk_lagrange_reference_nodes(
            _reference_cell_kind(cell_kind), order
        )
        return lagrange_node_permutation(source_nodes, target_nodes)
    raise ValueError(f"Unsupported native source cell type {source_cell_type!r}.")


def _export_cell_type_and_permutation(
    cell_kind: str, element: FiniteElementSpec, /
) -> tuple[str, np.ndarray]:
    kind = _reference_cell_kind(cell_kind)
    order = element.degree
    if element.family == "Serendipity":
        key = (kind, order)
        if key not in _SERENDIPITY_REVERSE_TYPES:
            raise ValueError(f"No serendipity cell ordering for geometry tuple {key!r}.")
        source_type = _SERENDIPITY_REVERSE_TYPES[key]
        return source_type, reference_node_permutation(
            source_type, element.reference_nodes
        )
    key = (kind, order)
    if key in _LAGRANGE_REVERSE_TYPES:
        source_type = _LAGRANGE_REVERSE_TYPES[key]
        return source_type, reference_node_permutation(
            source_type, element.reference_nodes
        )
    if kind in _KIND_TO_VTK_LAGRANGE and order >= 1:
        source_type = _KIND_TO_VTK_LAGRANGE[kind]
        source_nodes = vtk_lagrange_reference_nodes(kind, order)
        return source_type, lagrange_node_permutation(
            source_nodes, element.reference_nodes
        )
    raise ValueError(f"No reference cell ordering for geometry tuple {key!r}.")


@dataclass(frozen=True, slots=True)
class MeshInteropPolicy:
    coordinate_contract: SpatialCoordinateContract
    allow_lossy: bool = False
    maximum_file_bytes: int = 1_000_000_000
    maximum_data_bytes: int = 4_000_000_000
    maximum_vertices: int = 20_000_000
    maximum_cells: int = 50_000_000

    file_profile: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate_contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(self.allow_lossy, bool):
            raise TypeError("allow_lossy must be a boolean.")
        for value in (
            self.maximum_file_bytes,
            self.maximum_data_bytes,
            self.maximum_vertices,
            self.maximum_cells,
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value <= 0
            ):
                raise ValueError("Mesh interchange limits must be positive integers.")
        if self.file_profile is not None and not str(self.file_profile).strip():
            raise ValueError("file_profile must be non-empty when supplied.")


@dataclass(frozen=True, slots=True)
class CellMeshImportResult:
    mesh: CellMesh
    geometry: CellGeometrySpec
    attributes: tuple[MeshAttribute, ...]
    artifact: MeshArrayArtifact
    report: AdapterReport
    zones: tuple[MeshZone, ...] = ()
    labels: tuple[MeshLabel, ...] = ()
    patches: tuple[MeshPatch, ...] = ()


@dataclass(frozen=True, slots=True)
class CellMeshExportResult:
    path: Path
    report: AdapterReport


def _decoded_bytes(source: NativeMeshData) -> int:
    def size(value: object) -> int:
        if isinstance(value, Mapping):
            return sum(size(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return sum(size(item) for item in value)
        if isinstance(value, (str, bytes)):
            return len(value)
        return 0 if value is None else np.asarray(value).nbytes

    cell_arrays = [
        array
        for block in source.cells
        for array in (block.data, block.offsets, block.faces, block.face_offsets)
        if array is not None
    ]
    return sum(
        size(value)
        for value in (
            source.points,
            cell_arrays,
            source.point_data,
            source.cell_data,
            source.field_data,
            source.point_sets,
            source.cell_sets,
            source.periodic,
            source.info,
        )
    )


def _loss(
    path: str,
    direction: _AdapterDirection,
    reason: str,
    *,
    category: _AdapterLossCategory = "dropped",
    changes_interpretation: bool = True,
) -> AdapterLoss:
    return AdapterLoss(
        path, direction, category, reason, changes_interpretation=changes_interpretation
    )


def _require_permission(
    losses: Sequence[AdapterLoss], policy: MeshInteropPolicy
) -> tuple[AdapterWaiver, ...]:
    changing = tuple(loss for loss in losses if loss.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise ValueError(
            "Mesh interchange requires explicit loss permission for "
            + ", ".join(loss.path for loss in changing)
            + "."
        )
    return tuple(
        AdapterWaiver(loss, "Explicit MeshInteropPolicy.allow_lossy") for loss in changing
    )


def _report(
    source_format: str,
    target_format: str,
    source_id: str,
    target_id: str,
    losses: Sequence[AdapterLoss],
    policy: MeshInteropPolicy,
    *,
    preserved: Iterable[str] = (),
    native: bool = False,
    assumptions: Sequence[str] = (),
) -> AdapterReport:
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        source_format,
        target_format,
        source_id=source_id,
        target_id=target_id,
        coordinate_mapping=("identity",),
        preserved_fields=tuple(dict.fromkeys(preserved)),
        losses=tuple(losses),
        waivers=_require_permission(losses, policy),
        capabilities=tuple(
            AdapterCapability(name)
            for name in (
                (
                    "cell_connectivity",
                    "high_order_geometry",
                    "numeric_fields",
                    "spatial_coordinate_contract",
                    "organization",
                )
                if native
                else ("cell_connectivity", "high_order_geometry", "numeric_fields")
            )
        ),
        assumptions=assumptions,
    )


def _check_array_limits(artifact: MeshArrayArtifact, policy: MeshInteropPolicy) -> None:
    if artifact.points.shape[0] > policy.maximum_vertices:
        raise ValueError("Mesh artifact exceeds maximum_vertices.")
    if (
        sum(block.connectivity.shape[0] for block in artifact.blocks)
        > policy.maximum_cells
    ):
        raise ValueError("Mesh artifact exceeds maximum_cells.")
    arrays = [artifact.points, artifact.point_global_ids]
    for block in artifact.blocks:
        arrays.extend((block.connectivity, block.global_ids))
    for field in artifact.fields:
        arrays.append(field.values)
        if field.entity_ids is not None:
            arrays.append(field.entity_ids)
    arrays.extend(values for _, values in artifact.entity_global_ids)
    arrays.extend(
        selection.entity_ids
        for selection in (*artifact.zones, *artifact.labels, *artifact.patches)
    )
    if artifact.vertex_point_indices is not None:
        arrays.append(artifact.vertex_point_indices)
    if artifact.vertex_coordinates is not None:
        arrays.append(artifact.vertex_coordinates)
    if sum(array.nbytes for array in arrays) > policy.maximum_data_bytes:
        raise ValueError("Mesh artifact exceeds maximum_data_bytes.")


def _file_limits(policy: MeshInteropPolicy, /) -> ResourceLimits:
    return ResourceLimits(
        policy.maximum_file_bytes,
        64,
        policy.maximum_cells + policy.maximum_vertices,
        policy.maximum_cells,
        1024,
    )


def _resource_set_limits(policy: MeshInteropPolicy, /) -> ResourceSetLimits:
    return ResourceSetLimits(
        max_total_bytes=policy.maximum_file_bytes,
        max_member_bytes=policy.maximum_file_bytes,
        max_members=1024,
        max_depth=16,
    )


def _hdf5_limits(policy: MeshInteropPolicy, /) -> HDF5Limits:
    axis_limit = max(policy.maximum_vertices, policy.maximum_cells, 1_000_000)
    element_limit = max(policy.maximum_data_bytes, 1_000_000)
    return HDF5Limits(
        max_objects=100_000,
        max_datasets=10_000,
        max_attributes=100_000,
        max_attribute_bytes=64 * 1024 * 1024,
        max_rank=8,
        max_axis_length=axis_limit,
        max_dataset_elements=element_limit,
        max_dataset_bytes=policy.maximum_data_bytes,
        max_total_dataset_bytes=policy.maximum_data_bytes,
        max_dtype_itemsize=32,
    )


def _confine_relative_member(value: str, /) -> str:
    cleaned = value.strip()
    if not cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError("Companion resource path is invalid.")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError("Companion resource path escapes the trusted root.")
    return pure.as_posix()


def _parse_safe_xml(data: bytes, policy: MeshInteropPolicy, /) -> ET.Element:
    lowered = data.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise ValueError("XML DTD and entity declarations are prohibited.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise ValueError("Malformed XDMF XML document.") from error
    max_nodes = min(policy.maximum_cells + policy.maximum_vertices + 4096, 1_000_000)
    count = 0
    stack: list[tuple[ET.Element, int]] = [(root, 1)]
    while stack:
        element, depth = stack.pop()
        if depth > 64:
            raise ValueError("XDMF XML nesting depth exceeds limit.")
        count += 1
        if count > max_nodes:
            raise ValueError("XDMF XML element count exceeds limit.")
        for child in element:
            stack.append((child, depth + 1))
    return root


def _xdmf_dtype(element: ET.Element, /) -> np.dtype[np.generic]:
    number_type = element.attrib.get(
        "NumberType", element.attrib.get("DataType", "Float")
    )
    precision = int(element.attrib.get("Precision", "8"))
    key = (number_type.strip().lower(), precision)
    table: dict[tuple[str, int], np.dtype[np.generic]] = {
        ("float", 4): np.dtype(np.float32),
        ("float", 8): np.dtype(np.float64),
        ("int", 1): np.dtype(np.int8),
        ("int", 2): np.dtype(np.int16),
        ("int", 4): np.dtype(np.int32),
        ("int", 8): np.dtype(np.int64),
        ("uint", 1): np.dtype(np.uint8),
        ("uint", 2): np.dtype(np.uint16),
        ("uint", 4): np.dtype(np.uint32),
        ("uint", 8): np.dtype(np.uint64),
        ("uchar", 1): np.dtype(np.uint8),
        ("char", 1): np.dtype(np.int8),
    }
    dtype = table.get(key)
    if dtype is None:
        raise ValueError(f"Unsupported XDMF DataItem type {key!r}.")
    return dtype


def _xdmf_dimensions(element: ET.Element, /) -> tuple[int, ...] | None:
    text = element.attrib.get("Dimensions")
    if text is None or not text.strip():
        return None
    dims = tuple(int(token) for token in text.split())
    if any(value <= 0 for value in dims):
        raise ValueError("XDMF DataItem Dimensions must be positive integers.")
    return dims


def _resolve_xdmf_xpath(
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
    current: ET.Element,
    expression: str,
    /,
) -> ET.Element:
    expr = expression.strip()
    if expr.startswith("/"):
        parts = [part for part in expr.split("/") if part]
        if not parts or parts[0] != root.tag:
            raise ValueError(f"Invalid XDMF XML reference {expression!r}.")
        node = root
        steps = parts[1:]
    else:
        node = current
        steps = [part for part in expr.split("/") if part]
    for step in steps:
        if step == "..":
            parent = parents.get(node)
            if parent is None:
                raise ValueError(f"XDMF XML reference {expression!r} escapes root.")
            node = parent
            continue
        tag, _, rest = step.partition("[")
        index = 1
        if rest:
            if not rest.endswith("]"):
                raise ValueError(f"Unsupported XDMF XPath step {step!r}.")
            selector = rest[:-1].strip()
            if selector.startswith("@Name="):
                target_name = selector.split("=", 1)[1].strip().strip("'\"")
                matches = [
                    child
                    for child in node
                    if child.tag == tag and child.attrib.get("Name") == target_name
                ]
                if len(matches) != 1:
                    raise ValueError(f"XDMF reference {expression!r} is ambiguous.")
                node = matches[0]
                continue
            index = int(selector)
        matches = [child for child in node if child.tag == tag]
        if index < 1 or index > len(matches):
            raise ValueError(f"XDMF reference {expression!r} index out of range.")
        node = matches[index - 1]
    return node


def _build_parent_map(root: ET.Element, /) -> dict[ET.Element, ET.Element]:
    parents: dict[ET.Element, ET.Element] = {}
    for parent in root.iter():
        for child in parent:
            parents[child] = parent
    return parents


def _read_xdmf_data_item(
    element: ET.Element,
    *,
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
    base_dir: Path,
    policy: MeshInteropPolicy,
    hdf5_cache: dict[str, tuple[HDF5Manifest, str]],
) -> np.ndarray:
    if element.attrib.get("Reference") == "XML":
        ref_text = (element.text or "").strip()
        resolved = _resolve_xdmf_xpath(root, parents, element, ref_text)
        return _read_xdmf_data_item(
            resolved,
            root=root,
            parents=parents,
            base_dir=base_dir,
            policy=policy,
            hdf5_cache=hdf5_cache,
        )
    fmt = element.attrib.get("Format", "XML").strip().upper()
    dims = _xdmf_dimensions(element)
    if fmt == "HDF":
        raw_text = (element.text or "").strip()
        rel_file, sep, dataset_path = raw_text.partition(":")
        if not sep or not rel_file.strip() or not dataset_path.strip():
            raise ValueError("XDMF HDF DataItem must have '<file>:<dataset>' syntax.")
        confined = _confine_relative_member(rel_file)
        normalized_dataset = "/" + dataset_path.strip().lstrip("/")
        limits = _file_limits(policy)
        with open_bounded_resource(
            confined, trusted_root=base_dir, limits=limits
        ) as resource:
            cached = hdf5_cache.get(confined)
            if cached is None:
                manifest = inspect_hdf5_resource(resource, limits=_hdf5_limits(policy))
                hdf5_cache[confined] = (manifest, resource.manifest.content_sha256)
            else:
                manifest, _ = cached
            available = {ds.path: ds for ds in manifest.datasets}
            if normalized_dataset not in available:
                raise ValueError(
                    f"XDMF HDF5 companion {confined!r} lacks dataset {normalized_dataset!r}."
                )
            resource.stream.seek(0)
            with h5py.File(resource.stream, "r") as handle:
                array = np.asarray(handle[normalized_dataset])
        if dims is not None and array.shape != dims:
            if int(np.prod(dims)) != array.size:
                raise ValueError("XDMF HDF5 dataset shape disagrees with Dimensions.")
            array = array.reshape(dims)
        return array
    if fmt == "XML":
        dtype = _xdmf_dtype(element)
        text = (element.text or "").strip()
        if not text:
            raise ValueError("XDMF XML DataItem is empty.")
        array = np.fromstring(text, sep=" ", dtype=dtype)
        if dims is not None:
            if array.size != int(np.prod(dims)):
                raise ValueError(
                    "XDMF XML DataItem element count disagrees with Dimensions."
                )
            array = array.reshape(dims)
        if array.nbytes > policy.maximum_data_bytes:
            raise ValueError("XDMF XML DataItem exceeds maximum_data_bytes.")
        return array
    raise ValueError(f"Unsupported XDMF DataItem format {fmt!r}.")


def _extract_xdmf_geometry(
    grid: ET.Element,
    *,
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
    base_dir: Path,
    policy: MeshInteropPolicy,
    hdf5_cache: dict[str, tuple[HDF5Manifest, str]],
) -> np.ndarray:
    geom = grid.find("Geometry")
    if geom is None:
        raise ValueError("XDMF Grid is missing a Geometry element.")
    if geom.attrib.get("Reference") == "XML":
        geom = _resolve_xdmf_xpath(root, parents, geom, (geom.text or "").strip())
    geom_type = geom.attrib.get("GeometryType", geom.attrib.get("Type", "XYZ")).strip()
    items = geom.findall("DataItem")
    if geom_type in ("XYZ", "XY"):
        if len(items) != 1:
            raise ValueError(f"XDMF Geometry {geom_type!r} requires one DataItem.")
        points = np.asarray(
            _read_xdmf_data_item(
                items[0],
                root=root,
                parents=parents,
                base_dir=base_dir,
                policy=policy,
                hdf5_cache=hdf5_cache,
            ),
            dtype=np.float64,
        )
        expected_cols = 2 if geom_type == "XY" else 3
        if points.ndim == 1 and points.size % expected_cols == 0:
            points = points.reshape((-1, expected_cols))
        if points.ndim != 2 or points.shape[1] != expected_cols:
            raise ValueError("XDMF Geometry coordinates have incompatible shape.")
        return points
    if geom_type in ("X_Y_Z", "X_Y"):
        expected = 2 if geom_type == "X_Y" else 3
        if len(items) != expected:
            raise ValueError(
                f"XDMF Geometry {geom_type!r} requires {expected} DataItems."
            )
        columns = [
            np.asarray(
                _read_xdmf_data_item(
                    item,
                    root=root,
                    parents=parents,
                    base_dir=base_dir,
                    policy=policy,
                    hdf5_cache=hdf5_cache,
                ),
                dtype=np.float64,
            ).reshape((-1,))
            for item in items
        ]
        return np.column_stack(columns)
    raise ValueError(f"Unsupported XDMF GeometryType {geom_type!r}.")


def _decode_xdmf_mixed_topology(
    raw: np.ndarray, expected_elements: int | None, /
) -> list[tuple[str, np.ndarray]]:
    flat = np.asarray(raw, dtype=np.int64).reshape((-1,))
    grouped: dict[str, list[np.ndarray]] = {}
    order_keys: list[str] = []
    cursor = 0
    count = 0
    while cursor < flat.size:
        code = int(flat[cursor])
        cursor += 1
        entry = _XDMF_MIXED_CODES.get(code)
        if entry is None:
            raise ValueError(f"Unsupported XDMF Mixed topology code {code}.")
        cell_type, width = entry
        if code == 2:
            if cursor >= flat.size:
                raise ValueError("Truncated XDMF Mixed Polyline cell.")
            width = int(flat[cursor])
            cursor += 1
            if width != 2:
                raise ValueError("XDMF Mixed Polyline cells must have 2 vertices.")
        if cursor + width > flat.size:
            raise ValueError("Truncated XDMF Mixed connectivity buffer.")
        row = flat[cursor : cursor + width]
        cursor += width
        count += 1
        if cell_type not in grouped:
            grouped[cell_type] = []
            order_keys.append(cell_type)
        grouped[cell_type].append(row)
    if expected_elements is not None and count != expected_elements:
        raise ValueError("XDMF Mixed cell count disagrees with NumberOfElements.")
    return [(key, np.vstack(grouped[key])) for key in order_keys]


def _extract_xdmf_topology(
    grid: ET.Element,
    *,
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
    base_dir: Path,
    policy: MeshInteropPolicy,
    hdf5_cache: dict[str, tuple[HDF5Manifest, str]],
) -> list[tuple[str, np.ndarray]]:
    topo = grid.find("Topology")
    if topo is None:
        raise ValueError("XDMF Grid is missing a Topology element.")
    if topo.attrib.get("Reference") == "XML":
        topo = _resolve_xdmf_xpath(root, parents, topo, (topo.text or "").strip())
    topo_type = topo.attrib.get("TopologyType", topo.attrib.get("Type", "")).strip()
    item = topo.find("DataItem")
    if item is None:
        raise ValueError("XDMF Topology is missing a DataItem.")
    raw = np.asarray(
        _read_xdmf_data_item(
            item,
            root=root,
            parents=parents,
            base_dir=base_dir,
            policy=policy,
            hdf5_cache=hdf5_cache,
        ),
        dtype=np.int64,
    )
    count_attr = topo.attrib.get("NumberOfElements")
    expected_elements = None if count_attr is None else int(count_attr)
    if topo_type == "Mixed":
        return _decode_xdmf_mixed_topology(raw, expected_elements)
    cell_type = _XDMF_TO_CELL_TYPE.get(topo_type)
    if cell_type is None:
        raise ValueError(f"Unsupported XDMF TopologyType {topo_type!r}.")
    expected_width = meshio_reference_nodes(cell_type).shape[0]
    if raw.ndim == 1:
        if expected_elements is None:
            if raw.size % expected_width != 0:
                raise ValueError("XDMF flat connectivity does not divide cell width.")
            raw = raw.reshape((-1, expected_width))
        elif raw.size == expected_elements * expected_width:
            raw = raw.reshape((expected_elements, expected_width))
        else:
            raise ValueError(
                "XDMF flat connectivity size disagrees with NumberOfElements."
            )
    if raw.ndim != 2 or raw.shape[1] != expected_width:
        raise ValueError("XDMF topology connectivity width disagrees with TopologyType.")
    if expected_elements is not None and raw.shape[0] != expected_elements:
        raise ValueError("XDMF topology row count disagrees with NumberOfElements.")
    return [(cell_type, raw)]


@dataclass(frozen=True, slots=True)
class _XDMFUniformGridData:
    name: str
    points: np.ndarray
    cell_blocks: tuple[tuple[str, np.ndarray], ...]
    point_data: dict[str, np.ndarray]
    cell_data: dict[str, np.ndarray]
    losses: tuple[AdapterLoss, ...]


def _extract_xdmf_uniform_grid(
    grid: ET.Element,
    *,
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
    base_dir: Path,
    policy: MeshInteropPolicy,
    hdf5_cache: dict[str, tuple[HDF5Manifest, str]],
) -> _XDMFUniformGridData:
    name = grid.attrib.get("Name", "grid").strip() or "grid"
    points = _extract_xdmf_geometry(
        grid,
        root=root,
        parents=parents,
        base_dir=base_dir,
        policy=policy,
        hdf5_cache=hdf5_cache,
    )
    cell_blocks = tuple(
        _extract_xdmf_topology(
            grid,
            root=root,
            parents=parents,
            base_dir=base_dir,
            policy=policy,
            hdf5_cache=hdf5_cache,
        )
    )
    point_data: dict[str, np.ndarray] = {}
    cell_data: dict[str, np.ndarray] = {}
    losses: list[AdapterLoss] = []
    for attr in grid.findall("Attribute"):
        attr_name = attr.attrib.get("Name", "").strip()
        center = attr.attrib.get("Center", "Node").strip()
        item = attr.find("DataItem")
        if not attr_name or item is None:
            raise ValueError("XDMF Attribute requires a Name and DataItem.")
        values = _read_xdmf_data_item(
            item,
            root=root,
            parents=parents,
            base_dir=base_dir,
            policy=policy,
            hdf5_cache=hdf5_cache,
        )
        if center == "Node":
            point_data[attr_name] = values
        elif center == "Cell":
            cell_data[attr_name] = values
        else:
            losses.append(
                _loss(
                    f"attribute.{attr_name}",
                    "import",
                    f"XDMF attribute center {center!r} is unsupported.",
                )
            )
    return _XDMFUniformGridData(
        name=name,
        points=points,
        cell_blocks=cell_blocks,
        point_data=point_data,
        cell_data=cell_data,
        losses=tuple(losses),
    )


def _select_xdmf_grids(
    domain: ET.Element, losses: list[AdapterLoss], /
) -> list[ET.Element]:
    top_grids = domain.findall("Grid")
    if not top_grids:
        raise ValueError("XDMF Domain contains no Grid elements.")
    if len(top_grids) > 1:
        losses.append(
            _loss(
                "additional_grids",
                "import",
                f"XDMF Domain contains {len(top_grids)} top-level grids; imported first grid.",
            )
        )
    primary = top_grids[0]
    grid_type = primary.attrib.get("GridType", "Uniform").strip()
    collection_type = primary.attrib.get("CollectionType", "Spatial").strip()
    if grid_type == "Collection" and collection_type == "Temporal":
        steps = primary.findall("Grid")
        if not steps:
            raise ValueError("XDMF Temporal collection contains no time-step grids.")
        if len(steps) > 1:
            losses.append(
                _loss(
                    "temporal_collection",
                    "import",
                    f"XDMF temporal collection has {len(steps)} time steps; imported first time step and dropped {len(steps) - 1} subsequent time steps.",
                )
            )
        else:
            losses.append(
                _loss(
                    "time",
                    "import",
                    "XDMF Time metadata is not represented by MeshArrayArtifact.",
                )
            )
        primary = steps[0]
        grid_type = primary.attrib.get("GridType", "Uniform").strip()
        collection_type = primary.attrib.get("CollectionType", "Spatial").strip()
    elif primary.find("Time") is not None:
        losses.append(
            _loss(
                "time",
                "import",
                "XDMF Time metadata is not represented by MeshArrayArtifact.",
            )
        )
    if grid_type == "Collection" and collection_type == "Spatial":
        children = primary.findall("Grid")
        if not children:
            raise ValueError("XDMF Spatial collection contains no child grids.")
        return children
    if grid_type != "Uniform":
        raise ValueError(f"Unsupported XDMF GridType {grid_type!r}.")
    return [primary]


def _merge_xdmf_grid_points(
    grids: Sequence[_XDMFUniformGridData],
    policy: MeshInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> tuple[np.ndarray, np.ndarray, list[int], bool]:
    first_points = grids[0].points
    shared_points = all(
        grid.points.shape == first_points.shape
        and np.array_equal(grid.points, first_points)
        for grid in grids[1:]
    )
    if shared_points:
        points = first_points
        point_offsets = [0 for _ in grids]
    else:
        if len({grid.points.shape[1] for grid in grids}) != 1:
            raise ValueError("XDMF spatial collection grids have mismatched dimensions.")
        points = np.concatenate([grid.points for grid in grids], axis=0)
        point_offsets = list(
            np.cumsum([0, *(grid.points.shape[0] for grid in grids[:-1])])
        )
    if points.ndim != 2 or 0 in points.shape or not np.all(np.isfinite(points)):
        raise ValueError("XDMF points must be one non-empty finite matrix.")
    if points.shape[0] > policy.maximum_vertices:
        raise ValueError("Mesh artifact exceeds maximum_vertices.")
    raw_point_ids = grids[0].point_data.get(_POINT_IDS) if shared_points else None
    if not shared_points and all(_POINT_IDS in grid.point_data for grid in grids):
        raw_point_ids = np.concatenate([grid.point_data[_POINT_IDS] for grid in grids])
    if raw_point_ids is None:
        point_ids = np.arange(points.shape[0], dtype=np.int64)
        losses.append(
            _loss(
                "point_global_ids",
                "import",
                "Source supplied no Phydrax point identities.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
    else:
        point_ids = np.asarray(raw_point_ids, dtype=np.int64)
    return points, point_ids, point_offsets, shared_points


def _append_xdmf_grid_cell_fields(
    grid: _XDMFUniformGridData,
    grid_block_names: Sequence[str],
    grid_cell_counts: Sequence[int],
    fields: list[MeshArrayField],
    /,
) -> None:
    for attr_name, values in grid.cell_data.items():
        if attr_name == _CELL_IDS:
            continue
        if len(grid_block_names) == 1:
            fields.append(
                MeshArrayField(
                    attr_name,
                    MeshArrayAssociation.CELL,
                    values,
                    block_name=grid_block_names[0],
                )
            )
        elif sum(grid_cell_counts) == values.shape[0]:
            splits = np.cumsum(grid_cell_counts)[:-1]
            for block_name, chunk in zip(
                grid_block_names, np.split(values, splits), strict=True
            ):
                fields.append(
                    MeshArrayField(
                        attr_name,
                        MeshArrayAssociation.CELL,
                        chunk,
                        block_name=block_name,
                    )
                )


def _append_xdmf_point_fields(
    grids: Sequence[_XDMFUniformGridData],
    shared_points: bool,
    fields: list[MeshArrayField],
    /,
) -> None:
    if shared_points:
        for attr_name, values in grids[0].point_data.items():
            if attr_name != _POINT_IDS:
                fields.append(
                    MeshArrayField(attr_name, MeshArrayAssociation.POINT, values)
                )
        return
    common_point_names = set(grids[0].point_data)
    for grid in grids[1:]:
        common_point_names &= set(grid.point_data)
    for attr_name in sorted(common_point_names - {_POINT_IDS}):
        merged = np.concatenate([grid.point_data[attr_name] for grid in grids], axis=0)
        fields.append(MeshArrayField(attr_name, MeshArrayAssociation.POINT, merged))


def _assemble_xdmf_artifact(
    grids: Sequence[_XDMFUniformGridData],
    *,
    source_id: str,
    source_path: Path,
    policy: MeshInteropPolicy,
    losses: list[AdapterLoss],
) -> tuple[MeshArrayArtifact, AdapterReport]:
    points, point_ids, point_offsets, shared_points = _merge_xdmf_grid_points(
        grids, policy, losses
    )
    blocks: list[MeshArrayBlock] = []
    fields: list[MeshArrayField] = []
    cell_offset = 0
    block_index = 0
    for grid, pt_offset in zip(grids, point_offsets, strict=True):
        losses.extend(grid.losses)
        raw_cell_ids = grid.cell_data.get(_CELL_IDS)
        grid_block_names: list[str] = []
        grid_cell_counts: list[int] = []
        for source_cell_type, connectivity in grid.cell_blocks:
            resolved = _resolve_source_cell_type(source_cell_type, connectivity.shape[1])
            count = connectivity.shape[0]
            if resolved is None:
                losses.append(
                    _loss(
                        f"cells[{block_index}]",
                        "import",
                        f"Cell type {source_cell_type!r} is unsupported by CellMesh interchange.",
                    )
                )
                cell_offset += count
                block_index += 1
                continue
            kind, order, _, canonical_type = resolved
            if raw_cell_ids is None or len(grid.cell_blocks) != 1:
                ids = np.arange(cell_offset, cell_offset + count, dtype=np.int64)
                losses.append(
                    _loss(
                        f"cells[{block_index}].global_ids",
                        "import",
                        "Source supplied no Phydrax cell identities.",
                        category="synthesized",
                        changes_interpretation=False,
                    )
                )
            else:
                ids = np.asarray(raw_cell_ids, dtype=np.int64)
            block_name = f"{kind}-{block_index}"
            blocks.append(
                MeshArrayBlock(
                    block_name,
                    kind,
                    canonical_type,
                    order,
                    connectivity + pt_offset,
                    ids,
                )
            )
            grid_block_names.append(block_name)
            grid_cell_counts.append(count)
            cell_offset += count
            block_index += 1
        _append_xdmf_grid_cell_fields(grid, grid_block_names, grid_cell_counts, fields)
    _append_xdmf_point_fields(grids, shared_points, fields)

    if not blocks:
        raise ValueError("Mesh artifact contains no supported CellMesh blocks.")
    artifact = MeshArrayArtifact(
        points,
        point_ids,
        tuple(blocks),
        policy.coordinate_contract,
        source_id=source_id,
        source_path=str(source_path),
        source_format="xdmf",
        fields=tuple(fields),
    )
    _check_array_limits(artifact, policy)
    report = _report(
        "xdmf",
        "phydrax-mesh-arrays",
        source_id,
        artifact.artifact_id,
        losses,
        policy,
        preserved=(field.name for field in fields),
        assumptions=(
            f"coordinate-contract-supplied-by-caller:{policy.coordinate_contract.spatial_id}",
        ),
    )
    return artifact, report


def _read_xdmf_resource_set(
    source_path: Path, policy: MeshInteropPolicy, /
) -> tuple[MeshArrayArtifact, AdapterReport]:
    limits = _file_limits(policy)
    if source_path.is_dir():
        resource_set = read_bounded_resource_set(
            source_path.name,
            trusted_root=source_path.parent,
            limits=_resource_set_limits(policy),
        )
        xdmf_members = [
            member.relative_path
            for member in resource_set.manifest.members
            if PurePosixPath(member.relative_path).suffix.lower() in (".xdmf", ".xmf")
        ]
        if len(xdmf_members) != 1:
            raise ValueError(
                "XDMF resource-set directory must contain exactly one .xdmf/.xmf entry."
            )
        base_dir = source_path
        xdmf_member = xdmf_members[0]
        set_digest: str | None = resource_set.manifest.aggregate_sha256
    else:
        base_dir = source_path.parent
        xdmf_member = source_path.name
        set_digest = None

    with open_bounded_resource(
        xdmf_member, trusted_root=base_dir, limits=limits
    ) as xml_resource:
        xml_bytes = xml_resource.stream.read()
        xml_sha256 = xml_resource.manifest.content_sha256

    root = _parse_safe_xml(xml_bytes, policy)
    if root.tag != "Xdmf":
        raise ValueError("Expected <Xdmf> root element.")
    domain = root.find("Domain")
    if domain is None:
        raise ValueError("XDMF document is missing <Domain>.")
    parents = _build_parent_map(root)
    losses: list[AdapterLoss] = []
    selected_elements = _select_xdmf_grids(domain, losses)
    hdf5_cache: dict[str, tuple[HDF5Manifest, str]] = {}
    uniform_grids = [
        _extract_xdmf_uniform_grid(
            element,
            root=root,
            parents=parents,
            base_dir=base_dir,
            policy=policy,
            hdf5_cache=hdf5_cache,
        )
        for element in selected_elements
    ]
    if set_digest is not None:
        source_id = content_source_identity("xdmf", set_digest)
    elif hdf5_cache:
        hasher = hashlib.sha256()
        hasher.update(xml_sha256.encode("ascii"))
        for member_name in sorted(hdf5_cache):
            hasher.update(member_name.encode("utf-8"))
            hasher.update(hdf5_cache[member_name][1].encode("ascii"))
        source_id = content_source_identity("xdmf", hasher.hexdigest())
    else:
        source_id = content_source_identity("xdmf", xml_sha256)
    return _assemble_xdmf_artifact(
        uniform_grids,
        source_id=source_id,
        source_path=source_path,
        policy=policy,
        losses=losses,
    )


def _xdmf_number_attributes(array: np.ndarray, /) -> tuple[str, str]:
    dtype = array.dtype
    if dtype.kind == "f":
        return "Float", str(dtype.itemsize)
    if dtype.kind == "i":
        return "Int", str(dtype.itemsize)
    if dtype.kind == "u":
        return "UInt", str(dtype.itemsize)
    raise ValueError(f"Unsupported XDMF array dtype {dtype!r}.")


def _xdmf_attribute_type(values: np.ndarray, /) -> str:
    if values.ndim == 1 or values.shape[1] == 1:
        return "Scalar"
    if values.shape[1] == 3:
        return "Vector"
    if values.shape[1] == 6:
        return "Tensor6"
    if values.shape[1] == 9:
        return "Tensor"
    return "Matrix"


def _add_xdmf_hdf_data_item(
    parent: ET.Element,
    array: np.ndarray,
    h5_name: str,
    dataset_path: str,
    /,
) -> None:
    number_type, precision = _xdmf_number_attributes(array)
    dims = " ".join(str(extent) for extent in array.shape)
    item = ET.SubElement(
        parent,
        "DataItem",
        {
            "Dimensions": dims,
            "NumberType": number_type,
            "Precision": precision,
            "Format": "HDF",
        },
    )
    item.text = f"{h5_name}:{dataset_path}"


def _build_xdmf_payload(
    artifact: MeshArrayArtifact,
    point_data: dict[str, ArrayLike],
    cell_data: dict[str, list[ArrayLike]],
    h5_name: str,
    losses: list[AdapterLoss],
    /,
) -> tuple[bytes, bytes]:
    if artifact.points.shape[1] > 3:
        raise ValueError("XDMF export supports at most three coordinate dimensions.")
    if artifact.points.shape[1] == 1:
        points = np.zeros((artifact.points.shape[0], 2), dtype=artifact.points.dtype)
        points[:, :1] = artifact.points
        geom_type = "XY"
        losses.append(
            _loss(
                "ambient_dimension",
                "export",
                "XDMF pads 1D coordinates to 2D XY with trailing zeros.",
                category="transformed",
                changes_interpretation=False,
            )
        )
    else:
        points = np.array(artifact.points, copy=True)
        geom_type = "XY" if points.shape[1] == 2 else "XYZ"

    h5_buffer = io.BytesIO()
    point_arrays = {
        name: np.array(values, copy=True) for name, values in point_data.items()
    }
    cell_arrays = {
        name: [np.array(values, copy=True) for values in per_block]
        for name, per_block in cell_data.items()
    }
    with h5py.File(h5_buffer, "w") as handle:
        handle.create_dataset("/mesh/points", data=points)
        for idx, block in enumerate(artifact.blocks):
            handle.create_dataset(
                f"/mesh/blocks/block_{idx}/connectivity", data=block.connectivity
            )
        for name, array in point_arrays.items():
            handle.create_dataset(f"/point_data/{name}", data=array)
        for name, per_block in cell_arrays.items():
            for idx, array in enumerate(per_block):
                handle.create_dataset(f"/cell_data/{name}/block_{idx}", data=array)

    xdmf_root = ET.Element("Xdmf", {"Version": "3.0"})
    domain = ET.SubElement(xdmf_root, "Domain")
    container: ET.Element = domain
    if len(artifact.blocks) > 1:
        container = ET.SubElement(
            domain,
            "Grid",
            {"Name": "mesh", "GridType": "Collection", "CollectionType": "Spatial"},
        )
    for idx, block in enumerate(artifact.blocks):
        topo_name = _CELL_TYPE_TO_XDMF.get(block.source_cell_type)
        if topo_name is None:
            raise ValueError(
                f"XDMF export does not support cell type {block.source_cell_type!r}."
            )
        grid = ET.SubElement(
            container, "Grid", {"Name": block.name, "GridType": "Uniform"}
        )
        topo_attrs = {
            "TopologyType": topo_name,
            "NumberOfElements": str(block.connectivity.shape[0]),
        }
        if topo_name == "Polyline":
            topo_attrs["NodesPerElement"] = str(block.connectivity.shape[1])
        topology = ET.SubElement(grid, "Topology", topo_attrs)
        _add_xdmf_hdf_data_item(
            topology,
            block.connectivity,
            h5_name,
            f"/mesh/blocks/block_{idx}/connectivity",
        )
        geometry = ET.SubElement(grid, "Geometry", {"GeometryType": geom_type})
        _add_xdmf_hdf_data_item(geometry, points, h5_name, "/mesh/points")
        for name, array in point_arrays.items():
            attr = ET.SubElement(
                grid,
                "Attribute",
                {
                    "Name": name,
                    "AttributeType": _xdmf_attribute_type(array),
                    "Center": "Node",
                },
            )
            _add_xdmf_hdf_data_item(attr, array, h5_name, f"/point_data/{name}")
        for name, per_block in cell_arrays.items():
            array = per_block[idx]
            attr = ET.SubElement(
                grid,
                "Attribute",
                {
                    "Name": name,
                    "AttributeType": _xdmf_attribute_type(array),
                    "Center": "Cell",
                },
            )
            _add_xdmf_hdf_data_item(
                attr, array, h5_name, f"/cell_data/{name}/block_{idx}"
            )
    ET.indent(xdmf_root, space="  ")
    xml_bytes = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + ET.tostring(xdmf_root, encoding="unicode")
        + "\n"
    ).encode("utf-8")
    return xml_bytes, h5_buffer.getvalue()


def _write_xdmf_resource_set(
    destination: Path,
    mesh: CellMesh,
    artifact: MeshArrayArtifact,
    point_data: dict[str, ArrayLike],
    cell_data: dict[str, list[ArrayLike]],
    preserved: list[str],
    losses: list[AdapterLoss],
    policy: MeshInteropPolicy,
    /,
) -> CellMeshExportResult:
    is_file_target = destination.suffix.lower() in (".xdmf", ".xmf")
    h5_name = (
        destination.with_suffix(".h5").name
        if is_file_target
        else f"{destination.name}.h5"
    )
    xdmf_name = destination.name if is_file_target else f"{destination.name}.xdmf"
    xml_bytes, h5_bytes = _build_xdmf_payload(
        artifact, point_data, cell_data, h5_name, losses
    )
    if len(xml_bytes) + len(h5_bytes) > policy.maximum_file_bytes:
        raise ValueError("XDMF resource set exceeds maximum_file_bytes.")
    if is_file_target:
        h5_receipt = publish_bytes(
            destination.with_suffix(".h5"),
            h5_bytes,
            maximum_bytes=policy.maximum_file_bytes,
            mode="atomic_replace",
        )
        xml_receipt = publish_bytes(
            destination,
            xml_bytes,
            maximum_bytes=policy.maximum_file_bytes,
            mode="atomic_replace",
        )
        target_id = canonical_fingerprint(
            {
                "kind": "xdmf-resource-set-export",
                "xml": xml_receipt.receipt_id,
                "hdf5": h5_receipt.receipt_id,
            }
        )
    else:
        receipt = publish_resource_set(
            destination,
            {xdmf_name: xml_bytes, h5_name: h5_bytes},
            limits=_resource_set_limits(policy),
            mode="atomic_replace",
        )
        target_id = receipt.receipt_id
    report = _report(
        "phydrax-cell-mesh",
        "xdmf",
        mesh.mesh_id,
        target_id,
        losses,
        policy,
        preserved=preserved,
    )
    return CellMeshExportResult(destination, report)


def _tetgen_nonempty_lines(raw: bytes, /) -> list[str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("TetGen file must be valid UTF-8 text.") from error
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = line.split("#", 1)[0].strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _parse_tetgen_node(
    raw: bytes, policy: MeshInteropPolicy, /
) -> tuple[np.ndarray, dict[int, int], list[MeshArrayField]]:
    lines = _tetgen_nonempty_lines(raw)
    if not lines:
        raise ValueError("TetGen .node file is empty.")
    header = [int(token) for token in lines[0].split()]
    if len(header) != 4:
        raise ValueError("TetGen .node header must contain 4 integers.")
    num_points, dimension, num_attrs, num_bmarkers = header
    if dimension != 3 or num_points <= 0 or num_attrs < 0 or num_bmarkers < 0:
        raise ValueError("TetGen .node header requires 3D points and valid counts.")
    if num_points > policy.maximum_vertices:
        raise ValueError("Mesh artifact exceeds maximum_vertices.")
    if len(lines) - 1 < num_points:
        raise ValueError("TetGen .node file has fewer rows than declared.")
    expected_cols = 4 + num_attrs + num_bmarkers
    points = np.empty((num_points, 3), dtype=np.float64)
    attr_arrays = [np.empty((num_points,), dtype=np.float64) for _ in range(num_attrs)]
    marker_arrays = [np.empty((num_points,), dtype=np.int64) for _ in range(num_bmarkers)]
    id_to_index: dict[int, int] = {}
    for row_index in range(num_points):
        tokens = lines[1 + row_index].split()
        if len(tokens) != expected_cols:
            raise ValueError("TetGen .node row width disagrees with header.")
        node_id = int(tokens[0])
        if node_id in id_to_index:
            raise ValueError("TetGen .node file contains duplicate vertex indices.")
        id_to_index[node_id] = row_index
        points[row_index, 0] = float(tokens[1])
        points[row_index, 1] = float(tokens[2])
        points[row_index, 2] = float(tokens[3])
        for k in range(num_attrs):
            attr_arrays[k][row_index] = float(tokens[4 + k])
        for k in range(num_bmarkers):
            marker_arrays[k][row_index] = int(tokens[4 + num_attrs + k])
    if not np.all(np.isfinite(points)):
        raise ValueError("TetGen .node coordinates must be finite.")
    fields: list[MeshArrayField] = []
    for k, values in enumerate(attr_arrays):
        fields.append(
            MeshArrayField(f"tetgen:attr{k + 1}", MeshArrayAssociation.POINT, values)
        )
    for k, values in enumerate(marker_arrays):
        suffix = "" if k == 0 else str(k + 1)
        fields.append(
            MeshArrayField(
                f"tetgen:boundary_marker{suffix}", MeshArrayAssociation.POINT, values
            )
        )
    return points, id_to_index, fields


def _parse_tetgen_ele(
    raw: bytes, id_to_index: dict[int, int], policy: MeshInteropPolicy, /
) -> tuple[str, int, np.ndarray, list[tuple[str, np.ndarray]]]:
    lines = _tetgen_nonempty_lines(raw)
    if not lines:
        raise ValueError("TetGen .ele file is empty.")
    header = [int(token) for token in lines[0].split()]
    if len(header) != 3:
        raise ValueError("TetGen .ele header must contain 3 integers.")
    num_tets, nodes_per_tet, num_attrs = header
    if nodes_per_tet not in (4, 10) or num_tets <= 0 or num_attrs < 0:
        raise ValueError("TetGen .ele supports positive 4-node or 10-node tetrahedra.")
    if num_tets > policy.maximum_cells:
        raise ValueError("Mesh artifact exceeds maximum_cells.")
    if len(lines) - 1 < num_tets:
        raise ValueError("TetGen .ele file has fewer rows than declared.")
    expected_cols = 1 + nodes_per_tet + num_attrs
    cells = np.empty((num_tets, nodes_per_tet), dtype=np.int64)
    attr_arrays = [np.empty((num_tets,), dtype=np.float64) for _ in range(num_attrs)]
    for row_index in range(num_tets):
        tokens = lines[1 + row_index].split()
        if len(tokens) != expected_cols:
            raise ValueError("TetGen .ele row width disagrees with header.")
        for col in range(nodes_per_tet):
            raw_id = int(tokens[1 + col])
            mapped = id_to_index.get(raw_id)
            if mapped is None:
                raise ValueError("TetGen .ele references an undeclared vertex index.")
            cells[row_index, col] = mapped
        for k in range(num_attrs):
            attr_arrays[k][row_index] = float(tokens[1 + nodes_per_tet + k])
    source_cell_type = "tetra" if nodes_per_tet == 4 else "tetra10"
    order = 1 if nodes_per_tet == 4 else 2
    cell_fields = [
        (f"tetgen:region_attr{'' if k == 0 else k + 1}", values)
        for k, values in enumerate(attr_arrays)
    ]
    return source_cell_type, order, cells, cell_fields


def _match_tetgen_face_rows(
    lines: Sequence[str],
    num_faces: int,
    has_bmarkers: int,
    id_to_index: dict[int, int],
    source_to_corner: np.ndarray,
    face_lookup: dict[tuple[int, int, int], int],
    /,
) -> tuple[np.ndarray, np.ndarray | None]:
    matched_ids = np.empty((num_faces,), dtype=np.int64)
    markers = np.empty((num_faces,), dtype=np.int64) if has_bmarkers else None
    seen: set[int] = set()
    expected_min = 4 + has_bmarkers
    for row_index in range(num_faces):
        tokens = lines[1 + row_index].split()
        if len(tokens) not in (expected_min, expected_min + 3):
            raise ValueError("TetGen .face row width is invalid.")
        corners: list[int] = []
        for col in range(3):
            mapped = id_to_index.get(int(tokens[1 + col]))
            if mapped is None or source_to_corner[mapped] < 0:
                raise ValueError("TetGen .face references a non-tetrahedral vertex.")
            corners.append(int(source_to_corner[mapped]))
        key = tuple(sorted(corners))
        face_id = face_lookup.get((key[0], key[1], key[2]))
        if face_id is None:
            raise ValueError("TetGen .face references a face absent from the .ele mesh.")
        if face_id in seen:
            raise ValueError("TetGen .face contains duplicate triangular faces.")
        seen.add(face_id)
        matched_ids[row_index] = face_id
        if markers is not None:
            markers[row_index] = int(tokens[-1])
    return matched_ids, markers


def _parse_tetgen_face(
    raw: bytes,
    id_to_index: dict[int, int],
    cells: np.ndarray,
    /,
) -> tuple[
    tuple[tuple[int, np.ndarray], ...],
    list[MeshArrayField],
    list[MeshArraySelection],
]:
    lines = _tetgen_nonempty_lines(raw)
    if not lines:
        raise ValueError("TetGen .face file is empty.")
    header = [int(token) for token in lines[0].split()]
    if len(header) != 2:
        raise ValueError("TetGen .face header must contain 2 integers.")
    num_faces, has_bmarkers = header
    if num_faces < 0 or has_bmarkers not in (0, 1):
        raise ValueError("TetGen .face header is invalid.")
    if num_faces == 0:
        return (), [], []
    if len(lines) - 1 < num_faces:
        raise ValueError("TetGen .face file has fewer rows than declared.")
    corner_nodes = np.unique(cells[:, :4].reshape((-1,)))
    source_to_corner = np.full(max(id_to_index.values()) + 1, -1, dtype=np.int64)
    source_to_corner[corner_nodes] = np.arange(corner_nodes.size, dtype=np.int64)
    compact_tets = source_to_corner[cells[:, :4]]
    connectivity = tetrahedral_connectivity(compact_tets, int(corner_nodes.size))
    mesh_faces = np.asarray(connectivity.faces, dtype=np.int64)
    if mesh_faces.ndim != 2 or mesh_faces.shape[1] != 3:
        raise ValueError("Tetrahedral connectivity faces must have shape (count, 3).")
    face_lookup = {
        (
            int(mesh_faces[idx, 0]),
            int(mesh_faces[idx, 1]),
            int(mesh_faces[idx, 2]),
        ): idx
        for idx in range(mesh_faces.shape[0])
    }
    matched_ids, markers = _match_tetgen_face_rows(
        lines, num_faces, has_bmarkers, id_to_index, source_to_corner, face_lookup
    )
    entity_ids = ((2, np.arange(mesh_faces.shape[0], dtype=np.int64)),)
    fields: list[MeshArrayField] = []
    labels: list[MeshArraySelection] = []
    if markers is not None:
        fields.append(
            MeshArrayField(
                "tetgen:face_boundary_marker",
                MeshArrayAssociation.ENTITY,
                markers,
                entity_dimension=2,
                entity_ids=matched_ids,
            )
        )
        for marker_value in sorted({int(v) for v in markers}):
            selected = matched_ids[markers == marker_value]
            labels.append(
                MeshArraySelection(f"tetgen:boundary_{marker_value}", 2, selected)
            )
    else:
        labels.append(MeshArraySelection("tetgen:faces", 2, matched_ids))
    return entity_ids, fields, labels


def _resolve_tetgen_members(
    source_path: Path, policy: MeshInteropPolicy, /
) -> tuple[Path, str, str, str | None, str | None]:
    if source_path.is_dir():
        rset = read_bounded_resource_set(
            source_path.name,
            trusted_root=source_path.parent,
            limits=_resource_set_limits(policy),
        )
        nodes = [
            m.relative_path
            for m in rset.manifest.members
            if PurePosixPath(m.relative_path).suffix.lower() == ".node"
        ]
        eles = [
            m.relative_path
            for m in rset.manifest.members
            if PurePosixPath(m.relative_path).suffix.lower() == ".ele"
        ]
        faces = [
            m.relative_path
            for m in rset.manifest.members
            if PurePosixPath(m.relative_path).suffix.lower() == ".face"
        ]
        if len(nodes) != 1 or len(eles) != 1:
            raise ValueError(
                "TetGen resource-set directory requires exactly one .node and one .ele file."
            )
        if len(faces) > 1:
            raise ValueError(
                "TetGen resource-set directory may contain at most one .face file."
            )
        return (
            source_path,
            nodes[0],
            eles[0],
            faces[0] if faces else None,
            rset.manifest.aggregate_sha256,
        )
    suffix = source_path.suffix.lower()
    if suffix not in (".node", ".ele"):
        raise ValueError("TetGen import requires a .node, .ele, or directory path.")
    stem = source_path.stem
    base_dir = source_path.parent
    face_candidate = f"{stem}.face"
    has_face = (base_dir / face_candidate).exists()
    return (
        base_dir,
        f"{stem}.node",
        f"{stem}.ele",
        face_candidate if has_face else None,
        None,
    )


def _read_tetgen_resource_set(
    source_path: Path, policy: MeshInteropPolicy, /
) -> tuple[MeshArrayArtifact, AdapterReport]:
    base_dir, node_member, ele_member, face_member, set_digest = _resolve_tetgen_members(
        source_path, policy
    )
    limits = _file_limits(policy)
    with open_bounded_resource(
        node_member, trusted_root=base_dir, limits=limits
    ) as node_res:
        node_bytes = node_res.stream.read()
        node_sha = node_res.manifest.content_sha256
    with open_bounded_resource(
        ele_member, trusted_root=base_dir, limits=limits
    ) as ele_res:
        ele_bytes = ele_res.stream.read()
        ele_sha = ele_res.manifest.content_sha256
    face_bytes: bytes | None = None
    face_sha: str | None = None
    if face_member is not None:
        with open_bounded_resource(
            face_member, trusted_root=base_dir, limits=limits
        ) as face_res:
            face_bytes = face_res.stream.read()
            face_sha = face_res.manifest.content_sha256

    if set_digest is not None:
        source_id = content_source_identity("tetgen", set_digest)
    else:
        hasher = hashlib.sha256()
        hasher.update(node_sha.encode("ascii"))
        hasher.update(ele_sha.encode("ascii"))
        if face_sha is not None:
            hasher.update(face_sha.encode("ascii"))
        source_id = content_source_identity("tetgen", hasher.hexdigest())

    points, id_to_index, point_fields = _parse_tetgen_node(node_bytes, policy)
    source_cell_type, order, cells, raw_cell_fields = _parse_tetgen_ele(
        ele_bytes, id_to_index, policy
    )
    entity_ids: tuple[tuple[int, np.ndarray], ...] = ()
    face_fields: list[MeshArrayField] = []
    face_labels: list[MeshArraySelection] = []
    if face_bytes is not None:
        entity_ids, face_fields, face_labels = _parse_tetgen_face(
            face_bytes, id_to_index, cells
        )

    block_name = "tetrahedron-0"
    block = MeshArrayBlock(
        block_name,
        "tetrahedron",
        source_cell_type,
        order,
        cells,
        np.arange(cells.shape[0], dtype=np.int64),
    )
    fields: list[MeshArrayField] = [
        *point_fields,
        *(
            MeshArrayField(name, MeshArrayAssociation.CELL, values, block_name=block_name)
            for name, values in raw_cell_fields
        ),
        *face_fields,
    ]
    losses = [
        _loss(
            "point_global_ids",
            "import",
            "Source supplied no Phydrax point identities.",
            category="synthesized",
            changes_interpretation=False,
        ),
        _loss(
            "cells[0].global_ids",
            "import",
            "Source supplied no Phydrax cell identities.",
            category="synthesized",
            changes_interpretation=False,
        ),
    ]
    artifact = MeshArrayArtifact(
        points,
        np.arange(points.shape[0], dtype=np.int64),
        (block,),
        policy.coordinate_contract,
        source_id=source_id,
        source_path=str(source_path),
        source_format="tetgen",
        fields=tuple(fields),
        entity_global_ids=entity_ids,
        labels=tuple(face_labels),
    )
    _check_array_limits(artifact, policy)
    report = _report(
        "tetgen",
        "phydrax-mesh-arrays",
        source_id,
        artifact.artifact_id,
        losses,
        policy,
        preserved=(field.name for field in fields),
        assumptions=(
            f"coordinate-contract-supplied-by-caller:{policy.coordinate_contract.spatial_id}",
        ),
    )
    return artifact, report


def _decode_native_blocks_and_fields(
    source: NativeMeshData, losses: list[AdapterLoss], /
) -> tuple[tuple[MeshArrayBlock, ...], tuple[MeshArrayField, ...]]:
    for name, values in source.cell_data.items():
        if len(values) != len(source.cells):
            raise ValueError(
                f"Cell data {name!r} must contain one array per source block."
            )
    blocks: list[MeshArrayBlock] = []
    supported: list[int] = []
    offset = 0
    for index, block in enumerate(source.cells):
        data = np.asarray(block.data)
        count = block.cell_count
        width = (
            data.shape[1]
            if block.offsets is None and block.face_offsets is None and data.ndim == 2
            else None
        )
        resolved = _resolve_source_cell_type(block.cell_type, width)
        if resolved is None:
            losses.append(
                _loss(
                    f"cells[{index}]",
                    "import",
                    f"Cell type {block.cell_type!r} is unsupported by CellMesh interchange.",
                )
            )
            offset += count
            continue
        kind, order, _, canonical_type = resolved
        raw_ids = source.cell_data.get(_CELL_IDS)
        ids = (
            np.arange(offset, offset + count, dtype=np.int64)
            if raw_ids is None
            else raw_ids[index]
        )
        if raw_ids is None:
            losses.append(
                _loss(
                    f"cells[{index}].global_ids",
                    "import",
                    "Source supplied no Phydrax cell identities.",
                    category="synthesized",
                    changes_interpretation=False,
                )
            )
        blocks.append(
            MeshArrayBlock(f"{kind}-{index}", kind, canonical_type, order, data, ids)
        )
        supported.append(index)
        offset += count
    if not blocks:
        raise ValueError("Mesh artifact contains no supported CellMesh blocks.")
    fields: list[MeshArrayField] = []
    for name, values in source.point_data.items():
        if name != _POINT_IDS:
            fields.append(MeshArrayField(name, MeshArrayAssociation.POINT, values))
    for name, values in source.cell_data.items():
        if name == _CELL_IDS:
            continue
        for block, index in zip(blocks, supported, strict=True):
            fields.append(
                MeshArrayField(
                    name, MeshArrayAssociation.CELL, values[index], block_name=block.name
                )
            )
    return tuple(blocks), tuple(fields)


def _read_single_file_native(
    source_path: Path, profile: MeshFileProfile, policy: MeshInteropPolicy, /
) -> tuple[MeshArrayArtifact, AdapterReport]:
    resource = read_bounded_resource(
        source_path.name,
        trusted_root=source_path.parent,
        limits=_file_limits(policy),
    )
    source = decode_native_mesh_bytes(resource.data, profile.profile_id)
    source_id = content_source_identity(
        profile.profile_id, resource.manifest.content_sha256
    )
    if _decoded_bytes(source) > policy.maximum_data_bytes:
        raise ValueError("Decoded mesh artifact exceeds maximum_data_bytes.")
    points = np.asarray(source.points)
    if points.ndim != 2 or 0 in points.shape or not np.all(np.isfinite(points)):
        raise ValueError("Mesh artifact points must be one non-empty finite matrix.")
    if points.shape[0] > policy.maximum_vertices:
        raise ValueError("Mesh artifact exceeds maximum_vertices.")
    if sum(block.cell_count for block in source.cells) > policy.maximum_cells:
        raise ValueError("Mesh artifact exceeds maximum_cells.")
    point_ids = source.point_data.get(_POINT_IDS)
    losses: list[AdapterLoss] = []
    if point_ids is None:
        point_ids = np.arange(points.shape[0], dtype=np.int64)
        losses.append(
            _loss(
                "point_global_ids",
                "import",
                "Source supplied no Phydrax point identities.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
    for name, metadata in (
        ("field_data", source.field_data),
        ("point_sets", source.point_sets),
        ("cell_sets", source.cell_sets),
        ("gmsh_periodic", source.periodic),
        ("info", source.info),
    ):
        if len(metadata):
            losses.append(
                _loss(
                    name,
                    "import",
                    f"External {name} semantics are not represented by external numeric fields.",
                )
            )
    blocks, fields = _decode_native_blocks_and_fields(source, losses)
    artifact = MeshArrayArtifact(
        points,
        point_ids,
        blocks,
        policy.coordinate_contract,
        source_id=source_id,
        source_path=str(source_path),
        source_format=profile.profile_id,
        fields=fields,
    )
    _check_array_limits(artifact, policy)
    report = _report(
        artifact.source_format,
        "phydrax-mesh-arrays",
        source_id,
        artifact.artifact_id,
        losses,
        policy,
        preserved=(field.name for field in fields),
        assumptions=(
            f"coordinate-contract-supplied-by-caller:{policy.coordinate_contract.spatial_id}",
        ),
    )
    return artifact, report


def _read_openfoam_resource_set(
    source_path: Path, policy: MeshInteropPolicy, /
) -> tuple[MeshArrayArtifact, AdapterReport]:
    from ..interchange._mesh_openfoam import (
        OpenFoamInteropPolicy,
        read_openfoam_polymesh,
    )

    foam_policy = OpenFoamInteropPolicy(
        policy.coordinate_contract,
        allow_lossy=policy.allow_lossy,
        maximum_total_bytes=policy.maximum_file_bytes,
        maximum_member_bytes=policy.maximum_file_bytes,
        maximum_vertices=policy.maximum_vertices,
        maximum_cells=policy.maximum_cells,
    )
    imported = read_openfoam_polymesh(source_path, foam_policy)
    if any(not isinstance(block, CellBlock) for block in imported.mesh.blocks):
        raise ValueError(
            "OpenFOAM polyMesh contains polyhedral cells that MeshArrayArtifact "
            "cannot represent; call phydrax.interchange.read_openfoam_polymesh directly."
        )
    artifact, _ = export_mesh_array_artifact(
        imported.mesh,
        imported.geometry,
        policy,
        attributes=imported.attributes,
        zones=imported.zones,
        labels=imported.labels,
        patches=imported.patches,
    )
    _check_array_limits(artifact, policy)
    return artifact, imported.report


def read_mesh_array_artifact(
    path: str | Path, policy: MeshInteropPolicy, /
) -> tuple[MeshArrayArtifact, AdapterReport]:
    """Decode numeric mesh arrays; unsupported external semantics are explicit losses."""
    if not isinstance(policy, MeshInteropPolicy):
        raise TypeError("policy must be MeshInteropPolicy.")
    source_path = Path(path).expanduser().absolute()
    profile = resolve_mesh_file_profile(
        source_path,
        policy.file_profile,
        direction="read",
    )
    if profile.carrier == "resource-set":
        if profile.profile_id == "xdmf":
            return _read_xdmf_resource_set(source_path, policy)
        if profile.profile_id == "tetgen":
            return _read_tetgen_resource_set(source_path, policy)
        if profile.profile_id == "openfoam-polymesh":
            return _read_openfoam_resource_set(source_path, policy)
        raise ValueError(
            f"Mesh profile {profile.profile_id!r} requires a resource-set reader."
        )
    return _read_single_file_native(source_path, profile, policy)


def _scope(
    mesh: CellMesh, dimension: int, identifiers: np.ndarray, kind: str = "mesh"
) -> MeshingScope:
    entity_set = mesh.entity_set(dimension)
    if not np.all(np.isin(identifiers, np.asarray(entity_set.entity_ids))):
        raise ValueError("Mesh interchange scope indexes undeclared entity IDs.")
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind(kind),
        dimension,
        entity_set.entity_set_id,
        identifiers,
    )


def _validate_scope(scope: MeshingScope, mesh: CellMesh) -> None:
    if scope.source_id != mesh.mesh_id or scope.source_revision != mesh.numeric_version:
        raise ValueError("Mesh interchange scope has a stale or foreign source binding.")
    entity_set = mesh.entity_set(scope.entity_dimension)
    if scope.entity_set_id != entity_set.entity_set_id or not np.all(
        np.isin(np.asarray(scope.entity_ids), np.asarray(entity_set.entity_ids))
    ):
        raise ValueError("Mesh interchange scope has a foreign entity set binding.")


def _import_mesh_array_geometry(
    artifact: MeshArrayArtifact,
    /,
) -> tuple[CellMesh, CellGeometrySpec, int, np.ndarray]:
    """Resolve exact source node ordering, canonical corner rows and the coordinate element bank."""
    dimensions = set()
    corner_sets = []
    elements: dict[str, FiniteElementSpec] = {}
    routes: dict[str, np.ndarray] = {}
    for block in artifact.blocks:
        resolved = _resolve_source_cell_type(
            block.source_cell_type, block.connectivity.shape[1]
        )
        if resolved is None:
            raise ValueError(
                f"Unsupported native source cell type {block.source_cell_type!r}."
            )
        kind, order, count, _ = resolved
        if (kind, order) != (_reference_cell_kind(block.cell_kind), block.geometry_order):
            raise ValueError("Native cell kind/order contradicts its source cell type.")
        element = _coordinate_element_for_block(
            block.source_cell_type, block.cell_kind, order
        )
        permutation = _node_permutation_for_source(
            block.source_cell_type,
            block.cell_kind,
            order,
            element.reference_nodes,
        )
        if block.connectivity.shape[1] != permutation.size:
            raise ValueError(
                "Geometry connectivity width does not match its reference cell ordering."
            )
        dimensions.add(
            1 if kind == "interval" else 2 if kind in ("triangle", "quadrilateral") else 3
        )
        corner_sets.append(block.connectivity[:, :count])
        elements[block.name] = element
        routes[block.name] = block.connectivity[:, permutation]
    if len(dimensions) != 1:
        raise ValueError("CellMesh import requires one topological dimension.")
    dimension = dimensions.pop()
    corner_nodes = artifact.vertex_point_indices
    if corner_nodes is None:
        corner_nodes = np.unique(
            np.concatenate([values.reshape(-1) for values in corner_sets])
        )
    if not np.all(
        np.isin(
            np.concatenate([values.reshape(-1) for values in corner_sets]), corner_nodes
        )
    ):
        raise ValueError("Native vertex point mapping omits cell corners.")
    source_to_corner = np.full(artifact.points.shape[0], -1, dtype=np.int64)
    source_to_corner[corner_nodes] = np.arange(corner_nodes.size)
    blocks = [
        CellBlock(
            block.name,
            block.cell_kind,
            source_to_corner[corners],
            global_ids=block.global_ids,
        )
        for block, corners in zip(artifact.blocks, corner_sets, strict=True)
    ]
    if dimension == 2:
        blocks.sort(key=lambda block: block.arity)
    mesh = CellMesh(
        artifact.points[corner_nodes]
        if artifact.vertex_coordinates is None
        else artifact.vertex_coordinates,
        tuple(blocks),
        vertex_global_ids=artifact.point_global_ids[corner_nodes],
        entity_global_ids=dict(artifact.entity_global_ids),
        numeric_version=artifact.numeric_version,
    )
    geometry = CellGeometrySpec(elements, routes, artifact.points)
    return mesh, geometry, dimension, corner_nodes


def import_cell_mesh(
    path: str | Path | MeshArrayArtifact, policy: MeshInteropPolicy, /
) -> CellMeshImportResult:
    """Construct a CellMesh from either a native artifact or external numeric arrays."""
    if not isinstance(policy, MeshInteropPolicy):
        raise TypeError("policy must be MeshInteropPolicy.")
    if isinstance(path, MeshArrayArtifact):
        artifact = path
        if (
            artifact.coordinate_contract.spatial_id
            != policy.coordinate_contract.spatial_id
        ):
            raise ValueError(
                "Native artifact coordinate contract conflicts with import policy."
            )
        losses = []
        source_format, source_id = "phydrax-mesh-arrays", artifact.artifact_id
        assumptions = ()
    else:
        artifact, source_report = read_mesh_array_artifact(path, policy)
        losses = list(source_report.losses)
        source_format, source_id = source_report.source_format, source_report.source_id
        assumptions = source_report.assumptions
    _check_array_limits(artifact, policy)
    mesh, geometry, dimension, corner_nodes = _import_mesh_array_geometry(artifact)
    attributes = []
    projected_fields = set()
    block_by_name = {block.name: block for block in mesh.blocks}
    for field in artifact.fields:
        if field.association is MeshArrayAssociation.POINT:
            identifiers = artifact.point_global_ids[corner_nodes]
            values = field.values[corner_nodes]
            entity_dimension = 0
            if corner_nodes.size != artifact.points.shape[0]:
                projected_fields.add(field.name)
                losses.append(
                    _loss(
                        f"field.{field.name}.nonvertex_values",
                        "import",
                        "Non-vertex field values remain in the artifact, not in vertex MeshAttributes.",
                    )
                )
        elif field.association is MeshArrayAssociation.CELL:
            block_name = field.block_name
            if block_name is None:
                raise ValueError("Cell fields require a block_name.")
            identifiers = np.asarray(block_by_name[block_name].global_ids)
            values = field.values
            entity_dimension = dimension
        else:
            identifiers, values, entity_dimension = (
                field.entity_ids,
                field.values,
                field.entity_dimension,
            )
            if identifiers is None or entity_dimension is None:
                raise ValueError("Entity fields require a dimension and scoped IDs.")
        order = np.argsort(identifiers, kind="stable")
        attributes.append(
            MeshAttribute(
                field.name,
                MeshAttributeRole(field.role),
                _scope(mesh, entity_dimension, identifiers, field.entity_kind),
                values[order],
                unit=field.unit,
            )
        )
    zones = validate_mesh_zones(
        tuple(
            MeshZone(
                selection.name,
                MeshZoneRole(selection.role),
                _scope(
                    mesh,
                    selection.entity_dimension,
                    selection.entity_ids,
                    selection.entity_kind,
                ),
                material_id=selection.material_id,
                region_role=None
                if selection.region_role is None
                else RegionRole(selection.region_role),
            )
            for selection in artifact.zones
        )
    )
    labels = validate_mesh_labels(
        tuple(
            MeshLabel(
                selection.name,
                _scope(
                    mesh,
                    selection.entity_dimension,
                    selection.entity_ids,
                    selection.entity_kind,
                ),
            )
            for selection in artifact.labels
        )
    )
    patches = tuple(
        MeshPatch(
            selection.name,
            _scope(
                mesh,
                selection.entity_dimension,
                selection.entity_ids,
                selection.entity_kind,
            ),
            connected=bool(selection.connected),
            adjacent_zone_ids=selection.adjacent_zone_ids,
        )
        for selection in artifact.patches
    )
    zone_ids = {zone.zone_id for zone in zones}
    if any(
        not set(patch.adjacent_zone_ids) <= zone_ids
        for patch in patches
        if patch.adjacent_zone_ids
    ):
        raise ValueError("Mesh array patch references an undeclared adjacent zone.")
    report = _report(
        source_format,
        "phydrax-cell-mesh",
        source_id,
        mesh.mesh_id,
        losses,
        policy,
        preserved=(
            field.name for field in artifact.fields if field.name not in projected_fields
        ),
        native=isinstance(path, MeshArrayArtifact),
        assumptions=assumptions,
    )
    return CellMeshImportResult(
        mesh,
        geometry,
        tuple(attributes),
        artifact,
        report,
        zones,
        labels,
        patches,
    )


def _export_mesh_array_geometry(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    /,
) -> tuple[np.ndarray, list[MeshArrayBlock], np.ndarray]:
    """Map native FE geometry nodes back to each external cell order and prove corner bijection."""
    elements, routes, points = geometry.resolve(mesh)
    points = np.asarray(points)
    blocks, vertices, nodes = [], [], []
    for block, element, route in zip(mesh.blocks, elements, routes, strict=True):
        if not isinstance(element, FiniteElementSpec):
            raise TypeError(
                "Mesh export requires FiniteElementSpec coordinate elements with a supported reference cell ordering."
            )
        source_type, permutation = _export_cell_type_and_permutation(
            block.cell_kind, element
        )
        connectivity = np.asarray(route)[:, np.argsort(permutation)]
        blocks.append(
            MeshArrayBlock(
                block.name,
                block.cell_kind,
                source_type,
                element.degree,
                connectivity,
                np.asarray(block.global_ids),
            )
        )
        vertices.append(np.asarray(block.vertices).reshape(-1))
        nodes.append(connectivity[:, : block.arity].reshape(-1))
    vertex_array = np.concatenate(vertices, dtype=np.int64)
    node_array = np.concatenate(nodes, dtype=np.int64)
    pairs = np.unique(np.column_stack((vertex_array, node_array)), axis=0)
    if (
        np.unique(pairs[:, 0]).size != pairs.shape[0]
        or np.unique(pairs[:, 1]).size != pairs.shape[0]
    ):
        raise ValueError("Geometry corners must map mesh vertices one-to-one.")
    vertex_nodes = np.full(mesh.coordinates.shape[0], -1, dtype=np.int64)
    vertex_nodes[pairs[:, 0]] = pairs[:, 1]
    missing = np.flatnonzero(vertex_nodes < 0)
    if missing.size:
        if (
            points.shape != mesh.coordinates.shape
            or not np.array_equal(points, np.asarray(mesh.coordinates))
            or np.any(np.isin(missing, pairs[:, 1]))
        ):
            raise ValueError("Geometry does not identify isolated mesh vertices.")
        vertex_nodes[missing] = missing
    return points, blocks, vertex_nodes


def export_mesh_array_artifact(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    policy: MeshInteropPolicy,
    /,
    *,
    attributes: tuple[MeshAttribute, ...] = (),
    zones: tuple[MeshZone, ...] = (),
    labels: tuple[MeshLabel, ...] = (),
    patches: tuple[MeshPatch, ...] = (),
    point_global_ids: ArrayLike | None = None,
) -> tuple[MeshArrayArtifact, AdapterReport]:
    """Preserve native mesh semantics without imposing external-file limitations.

    Supply point_global_ids from an imported artifact to retain identities of
    non-vertex geometry nodes, which CellGeometrySpec itself does not own.
    """
    if not isinstance(mesh, CellMesh) or not isinstance(geometry, CellGeometrySpec):
        raise TypeError("mesh and geometry must be CellMesh and CellGeometrySpec.")
    if not isinstance(policy, MeshInteropPolicy):
        raise TypeError("policy must be MeshInteropPolicy.")
    points, blocks, vertex_nodes = _export_mesh_array_geometry(mesh, geometry)
    losses = []
    if mesh.periodic_topology is not None:
        losses.append(
            _loss(
                "periodic_topology",
                "export",
                "MeshArrayArtifact stores lifted mesh rows and does not encode periodic quotients, representatives, or shifts.",
            )
        )
    if geometry.exact_coordinate_bank is not None or geometry.source_map is not None:
        losses.append(
            _loss(
                "geometry.exact_coordinate_bank",
                "export",
                "MeshArrayArtifact stores binary64 execution coordinates and does not preserve exact rational coordinate banks or source maps.",
            )
        )
    if geometry.restriction_source is not None:
        losses.append(
            _loss(
                "geometry.restriction_source",
                "export",
                "MeshArrayArtifact does not encode cell geometry restriction ancestry.",
            )
        )
    if point_global_ids is None:
        point_ids = np.full(points.shape[0], -1, dtype=np.int64)
        point_ids[vertex_nodes] = np.asarray(mesh.vertex_global_ids)
        other_nodes = np.flatnonzero(point_ids < 0)
        if other_nodes.size:
            # Smallest unused IDs avoid overflow even when a vertex uses INT64_MAX.
            candidates = np.arange(points.shape[0], dtype=np.int64)
            available = candidates[
                ~np.isin(candidates, np.asarray(mesh.vertex_global_ids))
            ]
            point_ids[other_nodes] = available[: other_nodes.size]
            losses.append(
                _loss(
                    "high_order_point_global_ids",
                    "export",
                    "CellGeometrySpec has no non-vertex point identities; supplied new unused IDs.",
                    category="synthesized",
                    changes_interpretation=False,
                )
            )
    else:
        point_ids = np.asarray(point_global_ids)
        if point_ids.shape != (points.shape[0],) or not np.array_equal(
            point_ids[vertex_nodes], np.asarray(mesh.vertex_global_ids)
        ):
            raise ValueError(
                "Geometry point IDs must preserve the mesh vertex identities."
            )
    fields = []
    for attribute in attributes:
        if not isinstance(attribute, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        _validate_scope(attribute.scope, mesh)
        fields.append(
            MeshArrayField(
                attribute.name,
                MeshArrayAssociation.ENTITY,
                np.asarray(attribute.values),
                role=attribute.role.value,
                unit=attribute.unit,
                entity_dimension=attribute.scope.entity_dimension,
                entity_ids=np.asarray(attribute.scope.entity_ids),
                entity_kind=attribute.scope.entity_kind.value,
            )
        )
    zones = validate_mesh_zones(tuple(zones))
    labels = validate_mesh_labels(tuple(labels))
    patches = tuple(patches)
    if not all(isinstance(patch, MeshPatch) for patch in patches):
        raise TypeError("patches must contain MeshPatch values.")
    for value in (*zones, *labels, *patches):
        _validate_scope(value.scope, mesh)
    for patch in patches:
        if (
            patch.source_adjacent_region_ids is not None
            or patch.source_adjacent_region_occurrence_paths is not None
        ):
            losses.append(
                _loss(
                    f"patches.{patch.name}.source_adjacent_regions",
                    "export",
                    "MeshArraySelection does not encode ordered source-region sides or occurrence paths.",
                )
            )

    def zone_selection(value: MeshZone) -> MeshArraySelection:
        return MeshArraySelection(
            value.name,
            value.scope.entity_dimension,
            np.asarray(value.scope.entity_ids),
            role=value.role.value,
            entity_kind=value.scope.entity_kind.value,
            material_id=value.material_id,
            region_role=None if value.region_role is None else value.region_role.value,
        )

    def label_selection(value: MeshLabel) -> MeshArraySelection:
        return MeshArraySelection(
            value.name,
            value.scope.entity_dimension,
            np.asarray(value.scope.entity_ids),
            entity_kind=value.scope.entity_kind.value,
        )

    def patch_selection(value: MeshPatch) -> MeshArraySelection:
        return MeshArraySelection(
            value.name,
            value.scope.entity_dimension,
            np.asarray(value.scope.entity_ids),
            entity_kind=value.scope.entity_kind.value,
            connected=value.connected,
            adjacent_zone_ids=value.adjacent_zone_ids,
        )

    artifact = MeshArrayArtifact(
        points,
        point_ids,
        tuple(blocks),
        policy.coordinate_contract,
        source_id=mesh.mesh_id,
        source_format="phydrax-cell-mesh",
        fields=tuple(fields),
        numeric_version=mesh.numeric_version,
        vertex_point_indices=vertex_nodes,
        vertex_coordinates=np.asarray(mesh.coordinates),
        entity_global_ids=tuple(
            (dimension, np.asarray(mesh.entity_set(dimension).entity_ids))
            for dimension in range(mesh.topological_dimension + 1)
        ),
        zones=tuple(zone_selection(value) for value in zones),
        labels=tuple(label_selection(value) for value in labels),
        patches=tuple(patch_selection(value) for value in patches),
    )
    report = _report(
        "phydrax-cell-mesh",
        "phydrax-mesh-arrays",
        mesh.mesh_id,
        artifact.artifact_id,
        losses,
        policy,
        preserved=(field.name for field in fields),
        native=True,
    )
    return artifact, report


def _external_fields(
    artifact: MeshArrayArtifact, dimension: int, losses: list[AdapterLoss]
) -> tuple[dict[str, ArrayLike], dict[str, list[ArrayLike]], list[str]]:
    point_data: dict[str, ArrayLike] = {_POINT_IDS: artifact.point_global_ids}
    cell_data: dict[str, list[ArrayLike]] = {
        _CELL_IDS: [block.global_ids for block in artifact.blocks]
    }
    groups: dict[tuple[str, int | None], list[MeshArrayField]] = {}
    for field in artifact.fields:
        if field.name in (_POINT_IDS, _CELL_IDS):
            raise ValueError("Mesh attribute name collides with reserved identity data.")
        if field.role != MeshAttributeRole.USER.value:
            losses.append(
                _loss(
                    f"attribute.{field.name}.role",
                    "export",
                    "External numeric fields do not encode attribute roles.",
                )
            )
        if field.unit is not None:
            losses.append(
                _loss(
                    f"attribute.{field.name}.unit",
                    "export",
                    "External numeric fields do not encode attribute units.",
                )
            )
        if field.entity_kind != MeshingEntityKind.MESH.value:
            losses.append(
                _loss(
                    f"attribute.{field.name}.entity_kind",
                    "export",
                    "External numeric fields do not encode semantic scope kinds.",
                )
            )
        groups.setdefault((field.name, field.entity_dimension), []).append(field)
    preserved = []
    for (name, field_dimension), fields in groups.items():
        if field_dimension not in (0, dimension):
            losses.append(
                _loss(
                    f"attribute.{name}",
                    "export",
                    "External cell artifacts cannot port this entity association.",
                )
            )
            continue
        scoped_ids = []
        for field in fields:
            if field.entity_ids is None:
                raise ValueError("External attributes require scoped entity IDs.")
            scoped_ids.append(field.entity_ids)
        identifiers = np.concatenate(scoped_ids)
        shapes = {(field.values.shape[1:], field.values.dtype.str) for field in fields}
        if len(shapes) != 1 or np.unique(identifiers).size != identifiers.size:
            raise ValueError(
                "Same-name external attributes require disjoint scopes and identical value layouts."
            )
        values = np.concatenate([field.values for field in fields])
        if values.ndim > 2 or 0 in values.shape:
            losses.append(
                _loss(
                    f"attribute.{name}",
                    "export",
                    "External numeric fields cannot preserve this component tensor shape.",
                )
            )
            continue
        if values.dtype.kind == "b":
            values = values.astype(np.uint8)
            losses.append(
                _loss(
                    f"attribute.{name}.dtype",
                    "export",
                    "External numeric fields encode booleans as unsigned bytes.",
                    category="transformed",
                )
            )
        expected = (
            artifact.point_global_ids
            if field_dimension == 0
            else np.concatenate([block.global_ids for block in artifact.blocks])
        )
        if identifiers.size != expected.size or not np.all(
            np.isin(expected, identifiers)
        ):
            losses.append(
                _loss(
                    f"attribute.{name}",
                    "export",
                    "Partial entity scopes cannot be represented as dense external numeric fields without inventing values.",
                )
            )
            continue
        order = np.argsort(identifiers)
        ordered = values[order[np.searchsorted(identifiers[order], expected)]]
        if field_dimension == 0:
            point_data[name] = ordered
        else:
            offsets = np.cumsum(
                [block.connectivity.shape[0] for block in artifact.blocks]
            )[:-1]
            cell_data[name] = list(np.split(ordered, offsets))
        preserved.append(name)
    return point_data, cell_data, preserved


def _written_array_losses(
    target: NativeMeshData, decoded: NativeMeshData
) -> list[AdapterLoss]:
    """Check the actual codec rather than assuming all external writers preserve data."""
    losses = []
    expected_points = target.points
    actual_points = np.asarray(decoded.points)
    if (
        actual_points.shape[0] == expected_points.shape[0]
        and actual_points.shape[1] > expected_points.shape[1]
        and np.all(actual_points[:, expected_points.shape[1] :] == 0)
    ):
        actual_points = actual_points[:, : expected_points.shape[1]]
    if not np.array_equal(actual_points, expected_points):
        losses.append(
            _loss(
                "points",
                "export",
                "The external codec changes point coordinates or ordering.",
            )
        )
    elif decoded.points.shape != target.points.shape:
        losses.append(
            _loss(
                "ambient_dimension",
                "export",
                "The external codec pads coordinate dimensions with zeros.",
                category="transformed",
                changes_interpretation=False,
            )
        )
    if len(target.cells) != len(decoded.cells) or any(
        a.cell_type != b.cell_type or not np.array_equal(a.data, b.data)
        for a, b in zip(target.cells, decoded.cells, strict=True)
    ):
        losses.append(
            _loss(
                "cell_connectivity",
                "export",
                "The external codec changes cell types, block grouping, or connectivity ordering.",
            )
        )
    for name, raw_values in target.point_data.items():
        values = np.asarray(raw_values)
        if (
            name not in decoded.point_data
            or values.dtype.kind != np.asarray(decoded.point_data[name]).dtype.kind
            or values.dtype.itemsize
            != np.asarray(decoded.point_data[name]).dtype.itemsize
            or not np.array_equal(values, decoded.point_data[name])
        ):
            losses.append(
                _loss(
                    f"point_data.{name}",
                    "export",
                    "The external codec drops or changes this point field.",
                )
            )
    for name, values in target.cell_data.items():
        actual = decoded.cell_data.get(name)
        if (
            actual is None
            or len(values) != len(actual)
            or any(
                np.asarray(a).dtype.kind != np.asarray(b).dtype.kind
                or np.asarray(a).dtype.itemsize != np.asarray(b).dtype.itemsize
                or not np.array_equal(a, b)
                for a, b in zip(values, actual, strict=True)
            )
        ):
            losses.append(
                _loss(
                    f"cell_data.{name}",
                    "export",
                    "The external codec drops or changes this cell field.",
                )
            )
    return losses


def _collect_export_semantic_losses(
    mesh: CellMesh, artifact: MeshArrayArtifact, losses: list[AdapterLoss], /
) -> None:
    losses.extend(
        (
            _loss(
                "coordinate_contract",
                "export",
                "External mesh formats omit physical coordinate contracts; readers must supply them out of band.",
            ),
            _loss(
                "block_names",
                "export",
                "External cell blocks do not serialize native block names.",
            ),
            _loss(
                "source_revision",
                "export",
                "External mesh arrays do not serialize native mesh identity or numeric revision.",
            ),
        )
    )
    for block in artifact.blocks:
        if _reference_cell_kind(block.cell_kind) != block.cell_kind:
            losses.append(
                _loss(
                    f"blocks.{block.name}.cell_kind",
                    "export",
                    f"External mesh format writes {block.source_cell_type!r} and does not encode dimension-qualified cell kind {block.cell_kind!r}.",
                )
            )
    for dimension, _ in artifact.entity_global_ids:
        if dimension not in (0, mesh.topological_dimension):
            losses.append(
                _loss(
                    f"entity_global_ids[{dimension}]",
                    "export",
                    "External top-dimensional cells do not serialize lower-dimensional entity IDs.",
                )
            )
    for name, selections in (
        ("zones", artifact.zones),
        ("labels", artifact.labels),
        ("patches", artifact.patches),
    ):
        if selections:
            losses.append(
                _loss(
                    name,
                    "export",
                    "External numeric cell artifacts do not encode native organization semantics.",
                )
            )
    for zone in artifact.zones:
        if zone.material_id is not None:
            losses.extend(
                (
                    _loss(
                        f"zones.{zone.name}.material_id",
                        "export",
                        "External mesh formats do not encode native region material identity.",
                    ),
                    _loss(
                        f"zones.{zone.name}.region_role",
                        "export",
                        "External mesh formats do not encode native region roles.",
                    ),
                )
            )
    for patch in artifact.patches:
        if patch.adjacent_zone_ids:
            losses.append(
                _loss(
                    f"patches.{patch.name}.adjacent_zone_ids",
                    "export",
                    "External mesh formats do not encode structured patch-zone adjacency.",
                )
            )
    vertex_coordinates, vertex_point_indices = (
        artifact.vertex_coordinates,
        artifact.vertex_point_indices,
    )
    if vertex_coordinates is None or vertex_point_indices is None:
        raise ValueError(
            "Native mesh export requires vertex coordinates and their geometry point mapping."
        )
    if not np.array_equal(vertex_coordinates, artifact.points[vertex_point_indices]):
        losses.append(
            _loss(
                "vertex_coordinates",
                "export",
                "The external file represents geometry coordinates, not separate topology vertex coordinates.",
            )
        )
    if not np.array_equal(
        vertex_point_indices,
        np.unique(
            np.concatenate(
                [
                    block.connectivity[
                        :,
                        : _corner_count_for_source_type(
                            block.source_cell_type, block.cell_kind
                        ),
                    ].reshape(-1)
                    for block in artifact.blocks
                ]
            )
        ),
    ):
        losses.append(
            _loss(
                "vertex_order",
                "export",
                "The external file does not encode the native vertex ordering or isolated vertex membership.",
            )
        )


def _write_openfoam_resource_set(
    destination: Path,
    mesh: CellMesh,
    policy: MeshInteropPolicy,
    *,
    attributes: tuple[MeshAttribute, ...],
    zones: tuple[MeshZone, ...],
    labels: tuple[MeshLabel, ...],
    patches: tuple[MeshPatch, ...],
) -> CellMeshExportResult:
    from ..interchange._mesh_openfoam import (
        OpenFoamInteropPolicy,
        write_openfoam_polymesh,
    )

    foam_policy = OpenFoamInteropPolicy(
        policy.coordinate_contract,
        allow_lossy=policy.allow_lossy,
        maximum_total_bytes=policy.maximum_file_bytes,
        maximum_member_bytes=policy.maximum_file_bytes,
        maximum_vertices=policy.maximum_vertices,
        maximum_cells=policy.maximum_cells,
    )
    exported = write_openfoam_polymesh(
        destination,
        mesh,
        foam_policy,
        patches=patches,
        zones=zones,
        labels=labels,
        attributes=attributes,
    )
    return CellMeshExportResult(exported.path, exported.report)


def _write_single_file_native(
    destination: Path,
    profile: MeshFileProfile,
    mesh: CellMesh,
    artifact: MeshArrayArtifact,
    point_data: dict[str, ArrayLike],
    cell_data: dict[str, list[ArrayLike]],
    preserved: list[str],
    losses: list[AdapterLoss],
    policy: MeshInteropPolicy,
    /,
) -> CellMeshExportResult:
    if artifact.points.shape[1] > 3:
        raise ValueError(
            "External mesh export supports at most three coordinate dimensions."
        )
    external_points = np.zeros((artifact.points.shape[0], 3), dtype=artifact.points.dtype)
    external_points[:, : artifact.points.shape[1]] = artifact.points
    target_point_data = {
        name: np.array(value, copy=True) for name, value in point_data.items()
    }
    target_cell_data = {
        name: tuple(np.array(value, copy=True) for value in values)
        for name, values in cell_data.items()
    }
    target = NativeMeshData(
        external_points,
        tuple(
            NativeCellBlock(
                block.source_cell_type, np.array(block.connectivity, copy=True)
            )
            for block in artifact.blocks
        ),
        point_data=target_point_data,
        cell_data=target_cell_data,
    )
    if _decoded_bytes(target) > policy.maximum_data_bytes:
        raise ValueError("Mesh export exceeds maximum_data_bytes.")
    encoded = encode_native_mesh_bytes(target, profile.profile_id)
    if len(encoded) > policy.maximum_file_bytes:
        raise ValueError("Mesh export exceeds maximum_file_bytes.")
    decoded = decode_native_mesh_bytes(encoded, profile.profile_id)
    if _decoded_bytes(decoded) > policy.maximum_data_bytes:
        raise ValueError("Decoded mesh export exceeds maximum_data_bytes.")
    receipt = publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    written_losses = _written_array_losses(
        NativeMeshData(
            artifact.points,
            tuple(
                NativeCellBlock(block.source_cell_type, block.connectivity)
                for block in artifact.blocks
            ),
            point_data=target_point_data,
            cell_data=target_cell_data,
        ),
        decoded,
    )
    losses.extend(written_losses)
    changed_names = {
        loss.path.split(".", 1)[1]
        for loss in written_losses
        if loss.path.startswith(("point_data.", "cell_data."))
    }
    report = _report(
        "phydrax-cell-mesh",
        profile.profile_id,
        mesh.mesh_id,
        receipt.receipt_id,
        losses,
        policy,
        preserved=(name for name in preserved if name not in changed_names),
    )
    return CellMeshExportResult(destination, report)


def export_cell_mesh(
    path: str | Path,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    policy: MeshInteropPolicy,
    /,
    *,
    attributes: tuple[MeshAttribute, ...] = (),
    zones: tuple[MeshZone, ...] = (),
    labels: tuple[MeshLabel, ...] = (),
    patches: tuple[MeshPatch, ...] = (),
    point_global_ids: ArrayLike | None = None,
) -> CellMeshExportResult:
    """Write external mesh arrays with explicit accounting for native semantic losses."""
    if not isinstance(mesh, CellMesh) or not isinstance(geometry, CellGeometrySpec):
        raise TypeError("mesh and geometry must be CellMesh and CellGeometrySpec.")
    if not isinstance(policy, MeshInteropPolicy):
        raise TypeError("policy must be MeshInteropPolicy.")
    destination = Path(path).expanduser().absolute()
    profile = resolve_mesh_file_profile(
        destination,
        policy.file_profile,
        direction="write",
    )
    if profile.profile_id == "openfoam-polymesh":
        return _write_openfoam_resource_set(
            destination,
            mesh,
            policy,
            attributes=attributes,
            zones=zones,
            labels=labels,
            patches=patches,
        )
    artifact, native_report = export_mesh_array_artifact(
        mesh,
        geometry,
        policy,
        attributes=attributes,
        zones=zones,
        labels=labels,
        patches=patches,
        point_global_ids=point_global_ids,
    )
    losses = list(native_report.losses)
    _collect_export_semantic_losses(mesh, artifact, losses)
    point_data, cell_data, preserved = _external_fields(
        artifact, mesh.topological_dimension, losses
    )
    _require_permission(losses, policy)
    if profile.carrier == "resource-set":
        if profile.profile_id == "xdmf":
            return _write_xdmf_resource_set(
                destination,
                mesh,
                artifact,
                point_data,
                cell_data,
                preserved,
                losses,
                policy,
            )
        raise ValueError(
            f"Mesh profile {profile.profile_id!r} requires a resource-set writer."
        )
    return _write_single_file_native(
        destination,
        profile,
        mesh,
        artifact,
        point_data,
        cell_data,
        preserved,
        losses,
        policy,
    )


__all__ = [
    "CellMeshExportResult",
    "CellMeshImportResult",
    "MeshInteropPolicy",
    "export_cell_mesh",
    "export_mesh_array_artifact",
    "import_cell_mesh",
    "read_mesh_array_artifact",
]
