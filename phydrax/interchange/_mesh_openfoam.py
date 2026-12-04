#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native OpenFOAM ``polyMesh`` directory resource-set codec (ASCII and Binary).

Reads and writes OpenFOAM ``polyMesh`` resource sets without meshio, using:
- ``open_bounded_resource_set`` for descriptor-held, no-follow admission on read;
- ``publish_resource_set`` for crash-consistent atomic directory publication on write;
- Full OpenFOAM ``FoamFile`` ASCII and Binary support for ``points``, ``faces``,
  ``owner``, ``neighbour``, ``boundary``, ``cellZones``, ``faceZones``, ``pointZones``,
  and ``volScalarField`` / ``volVectorField`` attributes;
- Exact ``owner < neighbour`` upper-triangular internal-face ordering, outward
  owner-to-neighbour orientation, contiguous boundary patches, and bidirectional
  conversion with arbitrary Phydrax 3D ``CellMesh`` (polyhedral, Voronoi, or standard).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import final, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._external_resource import content_source_identity
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._meshcore import _codecs as _native_codecs
from .._physical import SpatialCoordinateContract
from .._publication import publish_resource_set
from .._resource_set import (
    open_bounded_resource_set,
    OpenedResourceSet,
    ResourceSetLimits,
    ResourceSetReadError,
)
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import (
    CellGeometrySpec,
    CellMesh,
)
from ..discretization._cell_complex import (
    _POLYHEDRAL_FACE_ROUTES,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from ..discretization._cell_mesh import SimplicialConnectivity
from ..discretization.finite_volume import UnstructuredFiniteVolumePlan
from ..meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
    validate_mesh_labels,
    validate_mesh_zones,
)
from ..meshing._scope import MeshingEntityKind, MeshingScope
from ..typing import checked, parse
from ._report import (
    _AdapterDirection,
    _AdapterLossCategory,
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


OpenFoamFormat: TypeAlias = Literal["ascii", "binary"]

_QUALIFIED_3D_FAMILY = MappingProxyType(
    {
        "simplex:3": "tetrahedron",
        "tensor:3": "hexahedron",
    }
)
_CORE_MESH_FILES = frozenset(
    (
        "points",
        "faces",
        "owner",
        "neighbour",
        "boundary",
        "cellZones",
        "faceZones",
        "pointZones",
    )
)


# ---------------------------------------------------------------------------
# Public StrictModule Records
# ---------------------------------------------------------------------------


@final
class OpenFoamInteropPolicy(StrictModule, NonTrainableState):
    """Finite resource-set bounds and policy for native OpenFOAM ``polyMesh`` I/O."""

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    allow_lossy: bool = eqx.field(static=True)
    maximum_total_bytes: int = eqx.field(static=True)
    maximum_member_bytes: int = eqx.field(static=True)
    maximum_members: int = eqx.field(static=True)
    maximum_depth: int = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_faces: int = eqx.field(static=True)
    maximum_cells: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        coordinate_contract: SpatialCoordinateContract | None = None,
        /,
        *,
        allow_lossy: bool = False,
        maximum_total_bytes: int = 2_000_000_000,
        maximum_member_bytes: int = 1_000_000_000,
        maximum_members: int = 1024,
        maximum_depth: int = 16,
        maximum_vertices: int = 20_000_000,
        maximum_faces: int = 100_000_000,
        maximum_cells: int = 50_000_000,
    ) -> None:
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(allow_lossy, bool):
            raise TypeError("allow_lossy must be a boolean.")
        bounds = (
            maximum_total_bytes,
            maximum_member_bytes,
            maximum_members,
            maximum_depth,
            maximum_vertices,
            maximum_faces,
            maximum_cells,
        )
        if any(type(v) is not int or v <= 0 for v in bounds):
            raise ValueError("OpenFOAM interchange limits must be positive integers.")
        if maximum_member_bytes > maximum_total_bytes:
            raise ValueError("maximum_member_bytes cannot exceed maximum_total_bytes.")
        self.coordinate_contract = contract
        self.allow_lossy = allow_lossy
        self.maximum_total_bytes = maximum_total_bytes
        self.maximum_member_bytes = maximum_member_bytes
        self.maximum_members = maximum_members
        self.maximum_depth = maximum_depth
        self.maximum_vertices = maximum_vertices
        self.maximum_faces = maximum_faces
        self.maximum_cells = maximum_cells
        self.policy_id = canonical_fingerprint(
            {
                "kind": "openfoam-interop-policy",
                "coordinate_contract": contract.spatial_id,
                "allow_lossy": allow_lossy,
                "maximum_total_bytes": maximum_total_bytes,
                "maximum_member_bytes": maximum_member_bytes,
                "maximum_members": maximum_members,
                "maximum_depth": maximum_depth,
                "maximum_vertices": maximum_vertices,
                "maximum_faces": maximum_faces,
                "maximum_cells": maximum_cells,
            }
        )

    def resource_set_limits(self) -> ResourceSetLimits:
        return ResourceSetLimits(
            self.maximum_total_bytes,
            self.maximum_member_bytes,
            self.maximum_members,
            self.maximum_depth,
        )


@final
class OpenFoamBoundaryPatch(StrictModule, NonTrainableState):
    """One OpenFOAM ``polyBoundaryMesh`` patch descriptor."""

    name: str = eqx.field(static=True)
    patch_type: str = eqx.field(static=True)
    n_faces: int = eqx.field(static=True)
    start_face: int = eqx.field(static=True)
    neighbour_patch: str | None = eqx.field(static=True)
    extra_entries: tuple[tuple[str, str], ...] = eqx.field(static=True)
    patch_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        patch_type: str,
        n_faces: int,
        start_face: int,
        /,
        *,
        neighbour_patch: str | None = None,
        extra_entries: Mapping[str, str] | Sequence[tuple[str, str]] = (),
    ) -> None:
        clean_name = str(name).strip()
        clean_type = str(patch_type).strip()
        if not clean_name or not clean_type:
            raise ValueError(
                "OpenFoamBoundaryPatch name and patch_type must be non-empty."
            )
        if type(n_faces) is not int or n_faces < 0:
            raise ValueError("n_faces must be a nonnegative integer.")
        if type(start_face) is not int or start_face < 0:
            raise ValueError("start_face must be a nonnegative integer.")
        nb = None if neighbour_patch is None else str(neighbour_patch).strip()
        if nb == "":
            raise ValueError("neighbour_patch must be non-empty when supplied.")
        raw_extra = (
            tuple(extra_entries.items())
            if isinstance(extra_entries, Mapping)
            else tuple(extra_entries)
        )
        extras = tuple(sorted((str(k).strip(), str(v).strip()) for k, v in raw_extra))
        self.name = clean_name
        self.patch_type = clean_type
        self.n_faces = n_faces
        self.start_face = start_face
        self.neighbour_patch = nb
        self.extra_entries = extras
        self.patch_id = canonical_fingerprint(
            {
                "kind": "openfoam-boundary-patch",
                "name": clean_name,
                "patch_type": clean_type,
                "n_faces": n_faces,
                "start_face": start_face,
                "neighbour_patch": nb,
                "extra_entries": [list(item) for item in extras],
            }
        )


@final
class OpenFoamImportResult(StrictModule, NonTrainableState):
    """Complete native OpenFOAM ``polyMesh`` import payload and conversion report."""

    mesh: CellMesh
    geometry: CellGeometrySpec
    boundary_patches: tuple[OpenFoamBoundaryPatch, ...] = eqx.field(static=True)
    patches: tuple[MeshPatch, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    attributes: tuple[MeshAttribute, ...]
    owner: Array
    neighbour: Array
    internal_face_count: int = eqx.field(static=True)
    file_format: OpenFoamFormat = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        boundary_patches: Sequence[OpenFoamBoundaryPatch],
        patches: Sequence[MeshPatch],
        zones: Sequence[MeshZone],
        labels: Sequence[MeshLabel],
        attributes: Sequence[MeshAttribute],
        owner: np.ndarray,
        neighbour: np.ndarray,
        file_format: OpenFoamFormat,
        report: AdapterReport,
        /,
    ) -> None:
        fmt = parse(file_format, OpenFoamFormat, "file_format")
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        own_arr = np.asarray(owner, dtype=np.int32)
        nbr_arr = np.asarray(neighbour, dtype=np.int32)
        self.mesh = mesh
        self.geometry = geometry
        self.boundary_patches = tuple(boundary_patches)
        self.patches = tuple(patches)
        self.zones = tuple(zones)
        self.labels = tuple(labels)
        self.attributes = tuple(attributes)
        self.owner = jnp.asarray(own_arr, dtype=jnp.int32)
        self.neighbour = jnp.asarray(nbr_arr, dtype=jnp.int32)
        self.internal_face_count = int(nbr_arr.size)
        self.file_format = fmt
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "openfoam-import-result",
                "mesh": mesh.mesh_id,
                "geometry": geometry.geometry_layout_id,
                "boundary_patches": [bp.patch_id for bp in self.boundary_patches],
                "patches": [p.patch_id for p in self.patches],
                "zones": [z.zone_id for z in self.zones],
                "labels": [lb.label_id for lb in self.labels],
                "attributes": [a.attribute_id for a in self.attributes],
                "owner": array_tree_fingerprint(own_arr),
                "neighbour": array_tree_fingerprint(nbr_arr),
                "file_format": fmt,
                "report": report.report_id,
            }
        )


@final
class OpenFoamExportResult(StrictModule, NonTrainableState):
    """Published OpenFOAM ``polyMesh`` directory path and conversion evidence."""

    path: Path = eqx.field(static=True)
    file_format: OpenFoamFormat = eqx.field(static=True)
    boundary_patches: tuple[OpenFoamBoundaryPatch, ...] = eqx.field(static=True)
    internal_face_count: int = eqx.field(static=True)
    total_face_count: int = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        file_format: OpenFoamFormat,
        boundary_patches: Sequence[OpenFoamBoundaryPatch],
        internal_face_count: int,
        total_face_count: int,
        report: AdapterReport,
        /,
    ) -> None:
        fmt = parse(file_format, OpenFoamFormat, "file_format")
        if not isinstance(path, Path):
            raise TypeError("path must be Path.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        self.path = path
        self.file_format = fmt
        self.boundary_patches = tuple(boundary_patches)
        self.internal_face_count = int(internal_face_count)
        self.total_face_count = int(total_face_count)
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "openfoam-export-result",
                "path": str(path),
                "file_format": fmt,
                "boundary_patches": [bp.patch_id for bp in self.boundary_patches],
                "internal_face_count": self.internal_face_count,
                "total_face_count": self.total_face_count,
                "report": report.report_id,
            }
        )


# ---------------------------------------------------------------------------
# OpenFOAM FoamFile Lexer & Parser (ASCII + Binary)
# ---------------------------------------------------------------------------


def _skip_ws_and_comments(data: bytes, pos: int) -> int:
    n = len(data)
    while pos < n:
        ch = data[pos]
        if ch in (9, 10, 13, 32):
            pos += 1
        elif ch == 47 and pos + 1 < n and data[pos + 1] == 47:  # //
            nl = data.find(b"\n", pos + 2)
            pos = n if nl < 0 else nl + 1
        elif ch == 47 and pos + 1 < n and data[pos + 1] == 42:  # /*
            end = data.find(b"*/", pos + 2)
            if end < 0:
                raise ResourceSetReadError(
                    "malformed", "Unterminated OpenFOAM /* comment."
                )
            pos = end + 2
        else:
            break
    return pos


def _strip_ascii_comments(text: str) -> str:
    # Remove /* ... */ and // ... comments from ASCII OpenFOAM sections.
    no_block = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", " ", no_block)


def _parse_foam_header(data: bytes) -> tuple[dict[str, str], int]:
    """Parse ``FoamFile { ... }`` header and return (header_dict, body_start_offset)."""
    pos = _skip_ws_and_comments(data, 0)
    if not data[pos : pos + 8] == b"FoamFile":
        raise ResourceSetReadError(
            "malformed", "OpenFOAM file is missing FoamFile header."
        )
    pos = _skip_ws_and_comments(data, pos + 8)
    if pos >= len(data) or data[pos] != 123:  # '{'
        raise ResourceSetReadError("malformed", "FoamFile header must open with '{'.")
    depth = 1
    start = pos + 1
    cursor = start
    while cursor < len(data) and depth > 0:
        cursor = _skip_ws_and_comments(data, cursor)
        if cursor >= len(data):
            break
        if data[cursor] == 123:
            depth += 1
        elif data[cursor] == 125:
            depth -= 1
            if depth == 0:
                break
        cursor += 1
    if depth != 0:
        raise ResourceSetReadError("malformed", "Unterminated FoamFile header block.")
    header_text = _strip_ascii_comments(
        data[start:cursor].decode("utf-8", errors="strict")
    )
    meta: dict[str, str] = {}
    for stmt in header_text.split(";"):
        cleaned = stmt.strip()
        if not cleaned:
            continue
        parts = cleaned.split(None, 1)
        if len(parts) == 2:
            val = parts[1].strip()
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                val = val[1:-1]
            meta[parts[0]] = val
    return meta, cursor + 1


def _read_ascii_count_and_open_paren(data: bytes, pos: int) -> tuple[int, int]:
    pos = _skip_ws_and_comments(data, pos)
    end = pos
    while end < len(data) and 48 <= data[end] <= 57:
        end += 1
    if end == pos:
        raise ResourceSetReadError(
            "malformed", "Expected integer count in OpenFOAM list."
        )
    count = int(data[pos:end].decode("ascii"))
    pos = _skip_ws_and_comments(data, end)
    if pos >= len(data) or data[pos] != 40:  # '('
        raise ResourceSetReadError("malformed", "Expected '(' opening OpenFOAM list.")
    return count, pos + 1


def _read_binary_typed_list(
    data: bytes, pos: int, dtype_str: str, components: int = 1
) -> tuple[np.ndarray, int]:
    count, body_pos = _read_ascii_count_and_open_paren(data, pos)
    dt = np.dtype(dtype_str)
    nbytes = count * components * dt.itemsize
    if body_pos + nbytes >= len(data):
        raise ResourceSetReadError("malformed", "Truncated OpenFOAM binary list.")
    arr = np.frombuffer(data, dtype=dt, count=count * components, offset=body_pos).copy()
    close_pos = body_pos + nbytes
    if data[close_pos] != 41:  # ')'
        raise ResourceSetReadError(
            "malformed", "OpenFOAM binary list missing closing ')'."
        )
    if components > 1:
        arr = arr.reshape((count, components))
    return arr, close_pos + 1


def _raise_of_native_error(
    error_kind: _native_codecs.MeshIoErrorKind, message: str
) -> None:
    if error_kind is _native_codecs.MeshIoErrorKind.NONE:
        return
    if error_kind is _native_codecs.MeshIoErrorKind.INVALID_FORMAT:
        raise ValueError(message or "Unsupported OpenFOAM format.")
    if error_kind is _native_codecs.MeshIoErrorKind.LIMIT:
        raise ResourceSetReadError("limit", message or "OpenFOAM count out of bounds.")
    raise ResourceSetReadError("malformed", message or "Malformed OpenFOAM file.")


def _of_format_from_code(format_kind: int) -> OpenFoamFormat:
    return "binary" if format_kind == 1 else "ascii"


def _parse_points(
    data: bytes, policy: OpenFoamInteropPolicy
) -> tuple[np.ndarray, OpenFoamFormat]:
    native = _native_codecs.openfoam_parse_points(data, policy.maximum_vertices)
    if native is not None:
        _raise_of_native_error(native.error_kind, native.error_message)
        return native.points, _of_format_from_code(native.format_kind)

    header, pos = _parse_foam_header(data)
    fmt = parse(header.get("format", "ascii"), OpenFoamFormat, "format")
    if fmt == "binary":
        arr, _ = _read_binary_typed_list(data, pos, "<f8", components=3)
        if arr.shape[0] == 0 or arr.shape[0] > policy.maximum_vertices:
            raise ResourceSetReadError("limit", "OpenFOAM points count out of bounds.")
        if not np.all(np.isfinite(arr)):
            raise ResourceSetReadError("malformed", "OpenFOAM points must be finite.")
        return arr, fmt
    text = _strip_ascii_comments(data[pos:].decode("ascii"))
    m = re.search(r"(\d+)\s*\((.*)\)", text, flags=re.DOTALL)
    if m is None:
        raise ResourceSetReadError("malformed", "Invalid ASCII OpenFOAM points list.")
    count = int(m.group(1))
    if count <= 0 or count > policy.maximum_vertices:
        raise ResourceSetReadError("limit", "OpenFOAM points count out of bounds.")
    triples = re.findall(r"\(\s*([^()]+?)\s*\)", m.group(2))
    if len(triples) != count:
        raise ResourceSetReadError("malformed", "OpenFOAM points count mismatch.")
    pts = np.empty((count, 3), dtype=np.float64)
    for i, item in enumerate(triples):
        parts = item.split()
        if len(parts) != 3:
            raise ResourceSetReadError(
                "malformed", "OpenFOAM point must have 3 coordinates."
            )
        pts[i, 0], pts[i, 1], pts[i, 2] = (
            float(parts[0]),
            float(parts[1]),
            float(parts[2]),
        )
    if not np.all(np.isfinite(pts)):
        raise ResourceSetReadError("malformed", "OpenFOAM points must be finite.")
    return pts, fmt


def _parse_label_list(
    data: bytes, max_count: int, *, allow_empty: bool = False
) -> tuple[np.ndarray, OpenFoamFormat]:
    native = _native_codecs.openfoam_parse_label_list(
        data, max_count, allow_empty=allow_empty
    )
    if native is not None:
        _raise_of_native_error(native.error_kind, native.error_message)
        return native.labels, _of_format_from_code(native.format_kind)

    header, pos = _parse_foam_header(data)
    fmt = parse(header.get("format", "ascii"), OpenFoamFormat, "format")
    if fmt == "binary":
        arr, _ = _read_binary_typed_list(data, pos, "<i4", components=1)
        if (not allow_empty and arr.size == 0) or arr.size > max_count:
            raise ResourceSetReadError("limit", "OpenFOAM labelList count out of bounds.")
        return arr.astype(np.int32, copy=False), fmt
    text = _strip_ascii_comments(data[pos:].decode("ascii"))
    # Handle OpenFOAM uniform short form e.g. `0()` or `N ( ... )`
    m = re.search(r"(\d+)\s*\((.*)\)", text, flags=re.DOTALL)
    if m is None:
        raise ResourceSetReadError("malformed", "Invalid ASCII OpenFOAM labelList.")
    count = int(m.group(1))
    if (not allow_empty and count == 0) or count > max_count:
        raise ResourceSetReadError("limit", "OpenFOAM labelList count out of bounds.")
    tokens = m.group(2).split()
    if len(tokens) != count:
        raise ResourceSetReadError(
            "malformed", "OpenFOAM labelList entry count mismatch."
        )
    return np.asarray([int(v) for v in tokens], dtype=np.int32), fmt


def _parse_faces(
    data: bytes, policy: OpenFoamInteropPolicy
) -> tuple[list[np.ndarray], OpenFoamFormat]:
    native = _native_codecs.openfoam_parse_faces(data, policy.maximum_faces)
    if native is not None:
        _raise_of_native_error(native.error_kind, native.error_message)
        offsets = native.face_offsets.tolist()
        verts = native.face_vertices
        faces_native = [
            verts[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)
        ]
        return faces_native, _of_format_from_code(native.format_kind)

    header, pos = _parse_foam_header(data)
    fmt = parse(header.get("format", "ascii"), OpenFoamFormat, "format")
    if fmt == "binary":
        offsets, next_pos = _read_binary_typed_list(data, pos, "<i4", components=1)
        verts, _ = _read_binary_typed_list(data, next_pos, "<i4", components=1)
        if offsets.size < 2 or int(offsets[0]) != 0 or int(offsets[-1]) != verts.size:
            raise ResourceSetReadError(
                "malformed", "Invalid binary OpenFOAM faces CSR offsets."
            )
        n_faces = offsets.size - 1
        if n_faces > policy.maximum_faces:
            raise ResourceSetReadError(
                "limit", "OpenFOAM face count exceeds maximum_faces."
            )
        sizes = np.diff(offsets)
        if np.any(sizes < 3):
            raise ResourceSetReadError(
                "malformed", "OpenFOAM faces must have at least 3 vertices."
            )
        faces = [
            verts[int(offsets[i]) : int(offsets[i + 1])].astype(np.int32)
            for i in range(n_faces)
        ]
        return faces, fmt

    text = _strip_ascii_comments(data[pos:].decode("ascii"))
    m = re.search(r"(\d+)\s*\((.*)\)", text, flags=re.DOTALL)
    if m is None:
        raise ResourceSetReadError("malformed", "Invalid ASCII OpenFOAM faces list.")
    count = int(m.group(1))
    if count <= 0 or count > policy.maximum_faces:
        raise ResourceSetReadError("limit", "OpenFOAM face count out of bounds.")
    entries = re.findall(r"(\d+)\s*\(\s*([^()]+?)\s*\)", m.group(2))
    if len(entries) != count:
        raise ResourceSetReadError("malformed", "OpenFOAM faces count mismatch.")
    faces_out: list[np.ndarray] = []
    for k_str, body in entries:
        k = int(k_str)
        verts_row = [int(v) for v in body.split()]
        if k < 3 or len(verts_row) != k:
            raise ResourceSetReadError(
                "malformed", "OpenFOAM face vertex count mismatch."
            )
        faces_out.append(np.asarray(verts_row, dtype=np.int32))
    return faces_out, fmt


def _parse_braced_dict_entry(inner: str, pos: int) -> tuple[str, dict[str, str], int]:
    n = len(inner)
    name_start = pos
    while pos < n and not inner[pos].isspace() and inner[pos] != "{":
        pos += 1
    name = inner[name_start:pos].strip()
    while pos < n and inner[pos].isspace():
        pos += 1
    if pos >= n or inner[pos] != "{":
        raise ResourceSetReadError("malformed", f"Expected '{{' after entry {name!r}.")
    depth = 1
    body_start = pos + 1
    pos += 1
    while pos < n and depth > 0:
        if inner[pos] == "{":
            depth += 1
        elif inner[pos] == "}":
            depth -= 1
            if depth == 0:
                break
        pos += 1
    if depth != 0:
        raise ResourceSetReadError("malformed", f"Unterminated dictionary for {name!r}.")
    body = inner[body_start:pos]
    kv: dict[str, str] = {}
    for stmt in body.split(";"):
        cleaned = stmt.strip()
        if cleaned:
            parts = cleaned.split(None, 1)
            if len(parts) == 2:
                kv[parts[0]] = parts[1].strip()
    return name, kv, pos + 1


def _parse_named_dict_list(text: str) -> list[tuple[str, dict[str, str]]]:
    """Parse OpenFOAM ``N ( name1 { k v; ... } name2 { ... } )`` structure."""
    m = re.search(r"(\d+)\s*\((.*)\)", text, flags=re.DOTALL)
    if m is None:
        raise ResourceSetReadError("malformed", "Invalid OpenFOAM named dictionary list.")
    expected = int(m.group(1))
    inner = m.group(2)
    items: list[tuple[str, dict[str, str]]] = []
    pos = 0
    n = len(inner)
    while pos < n:
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos >= n:
            break
        name, kv, pos = _parse_braced_dict_entry(inner, pos)
        items.append((name, kv))
    if len(items) != expected:
        raise ResourceSetReadError(
            "malformed", f"OpenFOAM list declared {expected} entries, found {len(items)}."
        )
    return items


def _parse_boundary(data: bytes) -> list[OpenFoamBoundaryPatch]:
    native = _native_codecs.openfoam_parse_boundary(data)
    if native is not None:
        _raise_of_native_error(native.error_kind, native.error_message)
        return [
            OpenFoamBoundaryPatch(
                patch.name,
                patch.patch_type,
                patch.n_faces,
                patch.start_face,
                neighbour_patch=patch.neighbour_patch,
                extra_entries=patch.extra_entries,
            )
            for patch in native.patches
        ]

    _, pos = _parse_foam_header(data)
    text = _strip_ascii_comments(data[pos:].decode("utf-8", errors="strict"))
    entries = _parse_named_dict_list(text)
    patches: list[OpenFoamBoundaryPatch] = []
    for name, kv in entries:
        if "type" not in kv or "nFaces" not in kv or "startFace" not in kv:
            raise ResourceSetReadError(
                "malformed", f"OpenFOAM boundary patch {name!r} missing required fields."
            )
        nb = kv.get("neighbourPatch")
        extras = {
            k: v
            for k, v in kv.items()
            if k not in ("type", "nFaces", "startFace", "neighbourPatch")
        }
        patches.append(
            OpenFoamBoundaryPatch(
                name,
                kv["type"],
                int(kv["nFaces"]),
                int(kv["startFace"]),
                neighbour_patch=nb,
                extra_entries=extras,
            )
        )
    return patches


def _parse_zone_file(data: bytes, label_key: str) -> list[tuple[str, np.ndarray]]:
    """Parse OpenFOAM ``cellZones``, ``faceZones``, or ``pointZones`` (ASCII or binary)."""
    header, pos = _parse_foam_header(data)
    fmt = parse(header.get("format", "ascii"), OpenFoamFormat, "format")
    if fmt == "ascii":
        text = _strip_ascii_comments(data[pos:].decode("utf-8", errors="strict"))
        entries = _parse_named_dict_list(text)
        result: list[tuple[str, np.ndarray]] = []
        for name, kv in entries:
            raw_val = kv.get(label_key, "")
            m = re.search(r"(\d+)\s*\((.*)\)", raw_val, flags=re.DOTALL)
            if m is None:
                raise ResourceSetReadError(
                    "malformed", f"OpenFOAM zone {name!r} missing {label_key} list."
                )
            cnt = int(m.group(1))
            toks = m.group(2).split()
            if len(toks) != cnt:
                raise ResourceSetReadError(
                    "malformed", f"OpenFOAM zone {name!r} count mismatch."
                )
            result.append((name, np.asarray([int(v) for v in toks], dtype=np.int64)))
        return result

    # Binary zone file: N ( name { type ...; <label_key> List<label> K(<bytes>); ... } )
    count, cursor = _read_ascii_count_and_open_paren(data, pos)
    zones_out: list[tuple[str, np.ndarray]] = []
    label_bytes = label_key.encode("ascii")
    for _ in range(count):
        cursor = _skip_ws_and_comments(data, cursor)
        name_start = cursor
        while cursor < len(data) and data[cursor] not in (9, 10, 13, 32, 123):
            cursor += 1
        name = data[name_start:cursor].decode("utf-8", errors="strict")
        cursor = _skip_ws_and_comments(data, cursor)
        if cursor >= len(data) or data[cursor] != 123:
            raise ResourceSetReadError(
                "malformed", f"Expected '{{' in binary zone {name!r}."
            )
        cursor += 1
        key_pos = data.find(label_bytes, cursor)
        if key_pos < 0:
            raise ResourceSetReadError(
                "malformed", f"Binary zone {name!r} missing {label_key}."
            )
        # Advance past label_key and optional List<label> token to integer count
        p = _skip_ws_and_comments(data, key_pos + len(label_bytes))
        if data[p : p + 11] == b"List<label>":
            p = _skip_ws_and_comments(data, p + 11)
        arr, p = _read_binary_typed_list(data, p, "<i4", components=1)
        zones_out.append((name, arr.astype(np.int64)))
        # Advance past closing '}' of this zone dict (skipping optional binary flipMap if present)
        flip_pos = data.find(b"flipMap", p)
        close_brace = data.find(b"}", p)
        if flip_pos >= 0 and (close_brace < 0 or flip_pos < close_brace):
            fp = _skip_ws_and_comments(data, flip_pos + 7)
            if data[fp : fp + 10] == b"List<bool>":
                fp = _skip_ws_and_comments(data, fp + 10)
            _, fp = _read_binary_typed_list(data, fp, "|u1", components=1)
            close_brace = data.find(b"}", fp)
        if close_brace < 0:
            raise ResourceSetReadError("malformed", f"Unterminated binary zone {name!r}.")
        cursor = close_brace + 1
    return zones_out


def _parse_uniform_vol_field(
    data: bytes, cursor: int, name: str, n_cells: int, *, is_vec: bool
) -> np.ndarray:
    semi = data.find(b";", cursor)
    if semi < 0:
        raise ResourceSetReadError("malformed", f"Unterminated uniform field {name!r}.")
    val_txt = data[cursor + 7 : semi].decode("ascii").strip()
    if is_vec:
        inner = val_txt.strip("() ").split()
        if len(inner) != 3:
            raise ResourceSetReadError(
                "malformed", f"Invalid uniform vector in {name!r}."
            )
        vec = np.asarray([float(v) for v in inner], dtype=np.float64)
        return np.broadcast_to(vec, (n_cells, 3)).copy()
    return np.full((n_cells,), float(val_txt), dtype=np.float64)


def _parse_nonuniform_vol_field(
    data: bytes,
    cursor: int,
    name: str,
    n_cells: int,
    fmt: OpenFoamFormat,
    *,
    is_vec: bool,
) -> np.ndarray:
    cursor = _skip_ws_and_comments(data, cursor + 10)
    expected_tag = b"List<vector>" if is_vec else b"List<scalar>"
    if data[cursor : cursor + len(expected_tag)] == expected_tag:
        cursor += len(expected_tag)
    if fmt == "binary":
        arr, _ = _read_binary_typed_list(
            data, cursor, "<f8", components=3 if is_vec else 1
        )
        if arr.shape[0] != n_cells:
            raise ResourceSetReadError(
                "malformed", f"OpenFOAM field {name!r} length mismatch."
            )
        return arr
    semi = data.find(b";", cursor)
    if semi < 0:
        raise ResourceSetReadError(
            "malformed", f"Unterminated nonuniform field {name!r}."
        )
    text = _strip_ascii_comments(data[cursor:semi].decode("ascii"))
    m = re.search(r"(\d+)\s*\((.*)\)", text, flags=re.DOTALL)
    if m is None or int(m.group(1)) != n_cells:
        raise ResourceSetReadError(
            "malformed", f"OpenFOAM field {name!r} count mismatch."
        )
    if is_vec:
        triples = re.findall(r"\(\s*([^()]+?)\s*\)", m.group(2))
        if len(triples) != n_cells:
            raise ResourceSetReadError(
                "malformed", f"OpenFOAM vector field {name!r} count mismatch."
            )
        return np.asarray(
            [[float(v) for v in item.split()] for item in triples], dtype=np.float64
        )
    arr = np.asarray([float(v) for v in m.group(2).split()], dtype=np.float64)
    if arr.shape != (n_cells,):
        raise ResourceSetReadError(
            "malformed", f"OpenFOAM scalar field {name!r} count mismatch."
        )
    return arr


def _parse_vol_field(data: bytes, n_cells: int) -> tuple[str, np.ndarray] | None:
    """Parse an OpenFOAM ``volScalarField`` or ``volVectorField`` file (ASCII or binary)."""
    header, pos = _parse_foam_header(data)
    cls_name = header.get("class", "")
    if cls_name not in ("volScalarField", "volVectorField"):
        return None
    name = header.get("object", "").strip()
    if not name:
        raise ResourceSetReadError("malformed", "OpenFOAM field missing object name.")
    fmt = parse(header.get("format", "ascii"), OpenFoamFormat, "format")
    is_vec = cls_name == "volVectorField"
    key_pos = data.find(b"internalField", pos)
    if key_pos < 0:
        raise ResourceSetReadError(
            "malformed", f"OpenFOAM field {name!r} missing internalField."
        )
    cursor = _skip_ws_and_comments(data, key_pos + len(b"internalField"))
    if data[cursor : cursor + 7] == b"uniform":
        return name, _parse_uniform_vol_field(data, cursor, name, n_cells, is_vec=is_vec)
    if data[cursor : cursor + 10] == b"nonuniform":
        return name, _parse_nonuniform_vol_field(
            data, cursor, name, n_cells, fmt, is_vec=is_vec
        )
    raise ResourceSetReadError(
        "malformed", f"Unsupported internalField kind in {name!r}."
    )


# ---------------------------------------------------------------------------
# Topology & Report Helpers
# ---------------------------------------------------------------------------


def _canonical_face_cycle_key(loop: np.ndarray) -> tuple[int, ...]:
    vals = [int(v) for v in loop.tolist()]
    n = len(vals)
    min_i = min(range(n), key=lambda i: vals[i])
    fwd = tuple(vals[(min_i + k) % n] for k in range(n))
    rev = tuple(vals[(min_i - k) % n] for k in range(n))
    return fwd if fwd < rev else rev


def _of_loss(
    path: str,
    direction: _AdapterDirection,
    rationale: str,
    *,
    category: _AdapterLossCategory = "dropped",
    changes_interpretation: bool = True,
) -> AdapterLoss:
    return AdapterLoss(
        path,
        direction,
        category,
        rationale,
        changes_interpretation=changes_interpretation,
    )


def _of_report(
    source_format: str,
    target_format: str,
    source_id: str,
    target_id: str,
    losses: Sequence[AdapterLoss],
    policy: OpenFoamInteropPolicy,
    *,
    preserved: Sequence[str] = (),
    file_format: OpenFoamFormat,
) -> AdapterReport:
    changing = tuple(item for item in losses if item.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise AdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "OpenFOAM interchange requires allow_lossy=True for: "
            + ", ".join(item.path for item in changing)
            + ".",
        )
    waivers = tuple(
        AdapterWaiver(item, "Explicit OpenFoamInteropPolicy.allow_lossy")
        for item in changing
    )
    qualifiers = {"format": file_format}
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        source_format,
        target_format,
        source_id=source_id,
        target_id=target_id,
        coordinate_mapping=("identity",),
        preserved_fields=tuple(dict.fromkeys(preserved)),
        losses=tuple(losses),
        waivers=waivers,
        source_profile=AdapterFormatProfile(
            source_format,
            qualifiers=qualifiers if source_format == "openfoam-polymesh" else (),
        ),
        target_profile=AdapterFormatProfile(
            target_format,
            qualifiers=qualifiers if target_format == "openfoam-polymesh" else (),
        ),
        capabilities=(
            AdapterCapability("polyhedral_connectivity"),
            AdapterCapability("boundary_patches"),
            AdapterCapability("mesh_zones"),
            AdapterCapability("cell_fields"),
        ),
    )


def _of_scope(mesh: CellMesh, dimension: int, ids: np.ndarray) -> MeshingScope:
    entity_set = mesh.entity_set(dimension)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        entity_set.entity_set_id,
        np.unique(np.asarray(ids, dtype=np.int64)),
    )


# ---------------------------------------------------------------------------
# High-Level Reader
# ---------------------------------------------------------------------------


def _resolve_polymesh_prefix(opened: OpenedResourceSet) -> str:
    member_set = {m.relative_path for m in opened.manifest.members}
    if "points" in member_set:
        return ""
    if "constant/polyMesh/points" in member_set:
        return "constant/polyMesh/"
    raise ResourceSetReadError(
        "malformed", "OpenFOAM polyMesh resource set is missing 'points'."
    )


def _validate_openfoam_topology(
    n_points: int,
    faces: Sequence[np.ndarray],
    owner: np.ndarray,
    neighbour: np.ndarray,
    boundary: Sequence[OpenFoamBoundaryPatch],
    policy: OpenFoamInteropPolicy,
) -> int:
    n_faces = len(faces)
    n_internal = int(neighbour.size)
    if owner.size != n_faces:
        raise ResourceSetReadError("malformed", "OpenFOAM owner length != face count.")
    if n_internal > n_faces:
        raise ResourceSetReadError(
            "malformed", "OpenFOAM neighbour length exceeds total face count."
        )
    if np.any(owner < 0):
        raise ResourceSetReadError(
            "malformed", "OpenFOAM owner contains negative cell index."
        )
    if n_internal and np.any(neighbour < 0):
        raise ResourceSetReadError(
            "malformed", "OpenFOAM neighbour contains negative cell index."
        )
    n_cells = int(
        max(
            int(np.max(owner, initial=-1)),
            int(np.max(neighbour, initial=-1)),
        )
        + 1
    )
    if n_cells <= 0 or n_cells > policy.maximum_cells:
        raise ResourceSetReadError("limit", "OpenFOAM cell count out of bounds.")
    if n_internal and np.any(owner[:n_internal] >= neighbour):
        raise ResourceSetReadError(
            "malformed",
            "OpenFOAM internal faces violate invariant owner < neighbour.",
        )
    for fi, loop in enumerate(faces):
        if np.any(loop < 0) or np.any(loop >= n_points):
            raise ResourceSetReadError(
                "malformed", f"OpenFOAM face {fi} references out-of-range point."
            )
    # Validate boundary patches contiguously cover [n_internal, n_faces)
    expected_start = n_internal
    for bp in sorted(boundary, key=lambda p: p.start_face):
        if bp.start_face != expected_start:
            raise ResourceSetReadError(
                "malformed",
                f"OpenFOAM boundary patch {bp.name!r} startFace {bp.start_face} != expected {expected_start}.",
            )
        expected_start += bp.n_faces
    if expected_start != n_faces:
        raise ResourceSetReadError(
            "malformed",
            f"OpenFOAM boundary patches cover up to face {expected_start}, expected {n_faces}.",
        )
    return n_cells


def _read_openfoam_member_payloads(
    opened: OpenedResourceSet, policy: OpenFoamInteropPolicy
) -> tuple[
    np.ndarray,
    OpenFoamFormat,
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    list[OpenFoamBoundaryPatch],
    int,
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    str,
]:
    prefix = _resolve_polymesh_prefix(opened)
    members = {m.relative_path for m in opened.manifest.members}
    for req in ("points", "faces", "owner", "neighbour", "boundary"):
        if prefix + req not in members:
            raise ResourceSetReadError(
                "malformed", f"OpenFOAM polyMesh missing required member {req!r}."
            )
    points, fmt_points = _parse_points(opened.read_member(prefix + "points"), policy)
    faces, _ = _parse_faces(opened.read_member(prefix + "faces"), policy)
    owner, _ = _parse_label_list(
        opened.read_member(prefix + "owner"), policy.maximum_faces
    )
    neighbour, _ = _parse_label_list(
        opened.read_member(prefix + "neighbour"), policy.maximum_faces, allow_empty=True
    )
    boundary = _parse_boundary(opened.read_member(prefix + "boundary"))
    n_cells = _validate_openfoam_topology(
        points.shape[0], faces, owner, neighbour, boundary, policy
    )
    raw_cell_zones = (
        _parse_zone_file(opened.read_member(prefix + "cellZones"), "cellLabels")
        if prefix + "cellZones" in members
        else []
    )
    raw_face_zones = (
        _parse_zone_file(opened.read_member(prefix + "faceZones"), "faceLabels")
        if prefix + "faceZones" in members
        else []
    )
    raw_point_zones = (
        _parse_zone_file(opened.read_member(prefix + "pointZones"), "pointLabels")
        if prefix + "pointZones" in members
        else []
    )
    raw_fields: list[tuple[str, np.ndarray]] = []
    for rel in sorted(members):
        if rel.startswith(prefix) and rel[len(prefix) :] in _CORE_MESH_FILES:
            continue
        parsed_field = _parse_vol_field(opened.read_member(rel), n_cells)
        if parsed_field is not None:
            raw_fields.append(parsed_field)
    source_id = content_source_identity(
        "openfoam-polymesh", opened.manifest.aggregate_sha256
    )
    return (
        points,
        fmt_points,
        faces,
        owner,
        neighbour,
        boundary,
        n_cells,
        raw_cell_zones,
        raw_face_zones,
        raw_point_zones,
        raw_fields,
        source_id,
    )


def _build_openfoam_organization(
    mesh: CellMesh,
    faces: Sequence[np.ndarray],
    boundary: Sequence[OpenFoamBoundaryPatch],
    raw_cell_zones: Sequence[tuple[str, np.ndarray]],
    raw_face_zones: Sequence[tuple[str, np.ndarray]],
    raw_point_zones: Sequence[tuple[str, np.ndarray]],
    n_points: int,
    n_cells: int,
) -> tuple[list[MeshPatch], tuple[MeshZone, ...], tuple[MeshLabel, ...]]:
    conn = mesh.connectivity
    if not isinstance(conn, PolyhedralConnectivity):
        raise TypeError("OpenFOAM polyMesh import expects PolyhedralConnectivity.")
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    f_gids = np.asarray(conn.face_global_ids, dtype=np.int64)
    q_off = np.empty((len(faces) + 1,), dtype=np.int64)
    q_off[0] = 0
    q_pos = 0
    for idx, loop in enumerate(faces):
        q_pos += loop.size
        q_off[idx + 1] = q_pos
    q_verts = (
        np.concatenate(faces).astype(np.int32, copy=False)
        if q_pos > 0
        else np.empty((0,), dtype=np.int32)
    )
    native_match = _native_codecs.facet_lookup_match(
        1, f_off, f_val, f_gids, q_off, q_verts, not_found_id=-1
    )
    if native_match is not None:
        of_face_to_fgid = native_match[0]
        if np.any(of_face_to_fgid < 0):
            raise ResourceSetReadError(
                "malformed", "OpenFOAM face could not be matched to mesh topology."
            )
    else:
        key_to_fgid = {
            _canonical_face_cycle_key(f_val[int(f_off[r]) : int(f_off[r + 1])]): int(
                f_gids[r]
            )
            for r in range(conn.face_count)
        }
        of_face_to_fgid = np.asarray(
            [key_to_fgid[_canonical_face_cycle_key(loop)] for loop in faces],
            dtype=np.int64,
        )
    patches_list = [
        MeshPatch(
            bp.name,
            _of_scope(
                mesh, 2, of_face_to_fgid[bp.start_face : bp.start_face + bp.n_faces]
            ),
        )
        for bp in boundary
        if bp.n_faces > 0
    ]
    zones_list: list[MeshZone] = []
    labels_list: list[MeshLabel] = []
    occupied_cells: set[int] = set()
    for zname, cidx in raw_cell_zones:
        if cidx.size == 0:
            continue
        if np.any(cidx < 0) or np.any(cidx >= n_cells):
            raise ResourceSetReadError(
                "malformed", f"cellZone {zname!r} has out-of-range cell."
            )
        cset = set(cidx.tolist())
        scope = _of_scope(mesh, 3, cidx)
        if occupied_cells.isdisjoint(cset):
            occupied_cells.update(cset)
            zones_list.append(MeshZone(zname, MeshZoneRole.REGION, scope))
        else:
            labels_list.append(MeshLabel(zname, scope))
    for zname, fidx in raw_face_zones:
        if fidx.size == 0:
            continue
        if np.any(fidx < 0) or np.any(fidx >= len(faces)):
            raise ResourceSetReadError(
                "malformed", f"faceZone {zname!r} has out-of-range face."
            )
        labels_list.append(MeshLabel(zname, _of_scope(mesh, 2, of_face_to_fgid[fidx])))
    for zname, pidx in raw_point_zones:
        if pidx.size == 0:
            continue
        if np.any(pidx < 0) or np.any(pidx >= n_points):
            raise ResourceSetReadError(
                "malformed", f"pointZone {zname!r} has out-of-range point."
            )
        labels_list.append(MeshLabel(zname, _of_scope(mesh, 0, pidx)))
    return (
        patches_list,
        validate_mesh_zones(tuple(zones_list)),
        validate_mesh_labels(tuple(labels_list)),
    )


def read_openfoam_polymesh(
    path: str | os.PathLike[str],
    policy: OpenFoamInteropPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
) -> OpenFoamImportResult:
    """Read an OpenFOAM ``polyMesh`` directory natively into a Phydrax ``CellMesh``."""
    if not isinstance(policy, OpenFoamInteropPolicy):
        raise TypeError("policy must be OpenFoamInteropPolicy.")
    source = Path(os.fspath(path)).expanduser().absolute()
    open_target: str | os.PathLike[str] = source.name if trusted_root is None else path
    open_root: str | os.PathLike[str] = (
        source.parent if trusted_root is None else trusted_root
    )
    with open_bounded_resource_set(
        open_target, trusted_root=open_root, limits=policy.resource_set_limits()
    ) as opened:
        (
            points,
            fmt_points,
            faces,
            owner,
            neighbour,
            boundary,
            n_cells,
            raw_cell_zones,
            raw_face_zones,
            raw_point_zones,
            raw_fields,
            source_id,
        ) = _read_openfoam_member_payloads(opened, policy)

    cell_loops: list[list[np.ndarray]] = [[] for _ in range(n_cells)]
    n_internal = int(neighbour.size)
    for fi, loop in enumerate(faces):
        cell_loops[int(owner[fi])].append(loop)
        if fi < n_internal:
            cell_loops[int(neighbour[fi])].append(loop[::-1])

    mesh = CellMesh.from_polyhedra(
        points,
        cell_loops,
        block_name="polyhedra",
        vertex_global_ids=np.arange(points.shape[0], dtype=np.int64),
        cell_global_ids=np.arange(n_cells, dtype=np.int64),
    )
    geometry = CellGeometrySpec.affine(mesh)
    patches_list, zones, labels = _build_openfoam_organization(
        mesh,
        faces,
        boundary,
        raw_cell_zones,
        raw_face_zones,
        raw_point_zones,
        points.shape[0],
        n_cells,
    )
    cell_all_ids = np.arange(n_cells, dtype=np.int64)
    attributes = tuple(
        MeshAttribute(
            fname, MeshAttributeRole.USER, _of_scope(mesh, 3, cell_all_ids), fvals
        )
        for fname, fvals in raw_fields
    )
    report = _of_report(
        "openfoam-polymesh",
        "phydrax-cell-mesh",
        source_id,
        mesh.mesh_id,
        (),
        policy,
        preserved=(
            "points",
            "faces",
            "owner",
            "neighbour",
            "boundary",
            *(a.name for a in attributes),
        ),
        file_format=fmt_points,
    )
    return OpenFoamImportResult(
        mesh,
        geometry,
        boundary,
        patches_list,
        zones,
        labels,
        attributes,
        owner,
        neighbour,
        fmt_points,
        report,
    )


# ---------------------------------------------------------------------------
# High-Level Writer (ASCII + Binary, Arbitrary 3D CellMesh)
# ---------------------------------------------------------------------------


def _foam_header(
    fmt: OpenFoamFormat,
    cls_name: str,
    obj_name: str,
    *,
    location: str = "constant/polyMesh",
    note: str = "",
) -> bytes:
    lines = [
        "FoamFile",
        "{",
        "    version     2.0;",
        f"    format      {fmt};",
        f"    class       {cls_name};",
        f'    location    "{location}";',
        f"    object      {obj_name};",
    ]
    if note:
        lines.append(f'    note        "{note}";')
    lines.append("}")
    return ("\n".join(lines) + "\n\n").encode("ascii")


def _encode_of_points(points: np.ndarray, fmt: OpenFoamFormat) -> bytes:
    hdr = _foam_header(fmt, "vectorField", "points")
    n = points.shape[0]
    if fmt == "binary":
        return (
            hdr
            + f"{n}\n(".encode("ascii")
            + np.ascontiguousarray(points, dtype="<f8").tobytes()
            + b")\n"
        )
    native_body = _native_codecs.openfoam_encode_ascii_points(points)
    if native_body is not None:
        return hdr + native_body
    lines = [f"{n}", "("]
    for row in points:
        lines.append(f"({row[0]:.17g} {row[1]:.17g} {row[2]:.17g})")
    lines.append(")\n")
    return hdr + "\n".join(lines).encode("ascii")


def _encode_of_label_list(
    values: np.ndarray, obj_name: str, fmt: OpenFoamFormat, *, note: str = ""
) -> bytes:
    hdr = _foam_header(fmt, "labelList", obj_name, note=note)
    arr = np.ascontiguousarray(values, dtype="<i4")
    if fmt == "binary":
        return hdr + f"{arr.size}\n(".encode("ascii") + arr.tobytes() + b")\n"
    native_body = _native_codecs.openfoam_encode_ascii_labels(arr)
    if native_body is not None:
        return hdr + native_body
    lines = [f"{arr.size}", "("]
    lines.extend(str(int(v)) for v in arr.tolist())
    lines.append(")\n")
    return hdr + "\n".join(lines).encode("ascii")


def _encode_of_faces(faces: Sequence[np.ndarray], fmt: OpenFoamFormat) -> bytes:
    cls_name = "faceCompactList" if fmt == "binary" else "faceList"
    hdr = _foam_header(fmt, cls_name, "faces")
    if fmt == "binary":
        counts = np.asarray([f.size for f in faces], dtype=np.int32)
        offsets = np.zeros((counts.size + 1,), dtype="<i4")
        np.cumsum(counts, out=offsets[1:])
        verts = (
            np.concatenate(faces).astype("<i4") if faces else np.empty((0,), dtype="<i4")
        )
        return (
            hdr
            + f"{offsets.size}\n(".encode("ascii")
            + offsets.tobytes()
            + f")\n\n{verts.size}\n(".encode("ascii")
            + verts.tobytes()
            + b")\n"
        )
    if _native_codecs.mesh_io_available("phx_mc_of_encode_ascii_faces"):
        counts_i64 = np.asarray([f.size for f in faces], dtype=np.int64)
        off_i64 = np.zeros((counts_i64.size + 1,), dtype=np.int64)
        np.cumsum(counts_i64, out=off_i64[1:])
        verts_i32 = (
            np.concatenate(faces).astype(np.int32, copy=False)
            if faces
            else np.empty((0,), dtype=np.int32)
        )
        native_body = _native_codecs.openfoam_encode_ascii_faces(off_i64, verts_i32)
        if native_body is not None:
            return hdr + native_body
    lines = [f"{len(faces)}", "("]
    for loop in faces:
        verts_s = " ".join(str(int(v)) for v in loop.tolist())
        lines.append(f"{loop.size}({verts_s})")
    lines.append(")\n")
    return hdr + "\n".join(lines).encode("ascii")


def _encode_of_boundary(patches: Sequence[OpenFoamBoundaryPatch]) -> bytes:
    hdr = _foam_header("ascii", "polyBoundaryMesh", "boundary")
    lines = [f"{len(patches)}", "("]
    for bp in patches:
        lines.append(f"    {bp.name}")
        lines.append("    {")
        lines.append(f"        type            {bp.patch_type};")
        lines.append(f"        nFaces          {bp.n_faces};")
        lines.append(f"        startFace       {bp.start_face};")
        if bp.neighbour_patch is not None:
            lines.append(f"        neighbourPatch  {bp.neighbour_patch};")
        for k, v in bp.extra_entries:
            lines.append(f"        {k}    {v};")
        lines.append("    }")
    lines.append(")\n")
    return hdr + "\n".join(lines).encode("ascii")


def _encode_of_zones(
    entries: Sequence[tuple[str, np.ndarray]],
    zone_class: str,
    zone_type: str,
    label_key: str,
    obj_name: str,
    fmt: OpenFoamFormat,
    *,
    include_flip: bool = False,
) -> bytes:
    hdr = _foam_header(fmt, "regIOobject", obj_name)
    out = bytearray(hdr)
    out.extend(f"{len(entries)}\n(\n".encode("ascii"))
    for name, indices in entries:
        arr = np.ascontiguousarray(indices, dtype="<i4")
        out.extend(f"    {name}\n    {{\n        type {zone_type};\n".encode("ascii"))
        if fmt == "binary":
            out.extend(f"        {label_key} List<label> {arr.size}(".encode("ascii"))
            out.extend(arr.tobytes())
            out.extend(b");\n")
            if include_flip:
                flips = np.zeros((arr.size,), dtype="|u1")
                out.extend(f"        flipMap List<bool> {arr.size}(".encode("ascii"))
                out.extend(flips.tobytes())
                out.extend(b");\n")
        else:
            vals_s = " ".join(str(int(v)) for v in arr.tolist())
            out.extend(
                f"        {label_key} List<label> {arr.size} ( {vals_s} );\n".encode(
                    "ascii"
                )
            )
            if include_flip:
                flips_s = " ".join("0" for _ in range(arr.size))
                out.extend(
                    f"        flipMap List<bool> {arr.size} ( {flips_s} );\n".encode(
                        "ascii"
                    )
                )
        out.extend(b"    }\n")
    out.extend(b")\n")
    return bytes(out)


def _encode_of_vol_field(
    name: str,
    values: np.ndarray,
    boundary_patches: Sequence[OpenFoamBoundaryPatch],
    fmt: OpenFoamFormat,
) -> bytes:
    is_vec = values.ndim == 2 and values.shape[1] == 3
    cls_name = "volVectorField" if is_vec else "volScalarField"
    list_tag = "List<vector>" if is_vec else "List<scalar>"
    hdr = _foam_header(fmt, cls_name, name, location="0")
    out = bytearray(hdr)
    out.extend(b"dimensions      [0 0 0 0 0 0 0];\n\n")
    n = values.shape[0]
    if fmt == "binary":
        out.extend(f"internalField   nonuniform {list_tag} {n}(".encode("ascii"))
        out.extend(np.ascontiguousarray(values, dtype="<f8").tobytes())
        out.extend(b");\n\n")
    else:
        out.extend(f"internalField   nonuniform {list_tag}\n{n}\n(\n".encode("ascii"))
        if is_vec:
            for row in values:
                out.extend(
                    f"({row[0]:.17g} {row[1]:.17g} {row[2]:.17g})\n".encode("ascii")
                )
        else:
            for val in values.tolist():
                out.extend(f"{val:.17g}\n".encode("ascii"))
        out.extend(b");\n\n")
    out.extend(b"boundaryField\n{\n")
    for bp in boundary_patches:
        btype = (
            bp.patch_type
            if bp.patch_type in ("empty", "symmetry", "symmetryPlane", "cyclic")
            else "zeroGradient"
        )
        out.extend(
            f"    {bp.name}\n    {{\n        type            {btype};\n    }}\n".encode(
                "ascii"
            )
        )
    out.extend(b"}\n")
    return bytes(out)


def _cell_signed_volume6(loops: Sequence[np.ndarray], points: np.ndarray) -> float:
    all_v = np.asarray(np.unique(np.concatenate(loops)), dtype=np.int64)
    origin = np.mean(points[all_v], axis=0)
    vol6 = 0.0
    for loop in loops:
        pts = points[loop] - origin
        p0 = pts[0]
        for j in range(1, pts.shape[0] - 1):
            vol6 += float(np.dot(p0, np.cross(pts[j], pts[j + 1])))
    return vol6


def _orient_cell_entries_outward(
    cell_entries: list[tuple[int, list[np.ndarray]]], points: np.ndarray
) -> list[tuple[int, list[np.ndarray]]]:
    n_cells = len(cell_entries)
    if n_cells == 0:
        return cell_entries
    if (
        points.ndim == 2
        and points.shape[1] == 3
        and _native_codecs.mesh_io_available("phx_mc_polyhedra_signed_volumes6")
    ):
        cfo = np.empty((n_cells + 1,), dtype=np.int64)
        cfo[0] = 0
        flat_loops: list[np.ndarray] = []
        for ci, (_, loops) in enumerate(cell_entries):
            flat_loops.extend(loops)
            cfo[ci + 1] = len(flat_loops)
        fvo = np.empty((len(flat_loops) + 1,), dtype=np.int64)
        fvo[0] = 0
        pos = 0
        for fi, lp in enumerate(flat_loops):
            pos += lp.size
            fvo[fi + 1] = pos
        fv = (
            np.concatenate(flat_loops).astype(np.int32, copy=False)
            if pos > 0
            else np.empty((0,), dtype=np.int32)
        )
        vols6 = _native_codecs.polyhedra_signed_volumes6(points, cfo, fvo, fv)
        if vols6 is not None:
            return [
                (gid, [lp[::-1] for lp in loops] if vols6[ci] < 0.0 else loops)
                for ci, (gid, loops) in enumerate(cell_entries)
            ]
    return [
        (
            gid,
            [lp[::-1] for lp in loops]
            if _cell_signed_volume6(loops, points) < 0.0
            else loops,
        )
        for gid, loops in cell_entries
    ]


def _collect_outward_cell_loops(
    mesh: CellMesh, points: np.ndarray
) -> list[tuple[int, list[np.ndarray]]]:
    cell_entries: list[tuple[int, list[np.ndarray]]] = []
    conn = mesh.connectivity
    if isinstance(conn, PolyhedralConnectivity):
        f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
        f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
        cf_off = np.asarray(conn.cell_face_offsets, dtype=np.int64)
        cf_val = np.asarray(conn.cell_face_values, dtype=np.int32)
        cf_sgn = np.asarray(conn.cell_face_sign_values, dtype=np.float64)
        c_gids = np.asarray(conn.cell_global_ids, dtype=np.int64)
        for crow in range(conn.cell_count):
            loops: list[np.ndarray] = []
            for pos in range(int(cf_off[crow]), int(cf_off[crow + 1])):
                fi = int(cf_val[pos])
                loop = f_val[int(f_off[fi]) : int(f_off[fi + 1])]
                loops.append(loop if cf_sgn[pos] > 0.0 else loop[::-1])
            cell_entries.append((int(c_gids[crow]), loops))
        return _orient_cell_entries_outward(cell_entries, points)

    for block in mesh.blocks:
        family = _QUALIFIED_3D_FAMILY.get(block.cell_kind, block.cell_kind)
        if family not in _POLYHEDRAL_FACE_ROUTES:
            raise ValueError(
                f"Unsupported 3D cell kind {block.cell_kind!r} for OpenFOAM."
            )
        routes = _POLYHEDRAL_FACE_ROUTES[family]
        verts = np.asarray(block.vertices, dtype=np.int32)
        bgids = np.asarray(block.global_ids, dtype=np.int64)
        for row in range(block.cell_count):
            loops = [
                np.asarray([verts[row, loc] for loc in route], dtype=np.int32)
                for route in routes
            ]
            cell_entries.append((int(bgids[row]), loops))
    return _orient_cell_entries_outward(cell_entries, points)


def _extract_outward_3d_faces(
    mesh: CellMesh,
) -> tuple[
    np.ndarray,
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    dict[int, int],
    dict[int, int],
    dict[int, int],
    dict[int, tuple[int, np.ndarray]],
]:
    """Extract OpenFOAM internal + boundary faces with exact owner < neighbour orientation."""
    if mesh.topological_dimension != 3 or mesh.ambient_dimension != 3:
        raise ValueError("OpenFOAM polyMesh export requires a 3D CellMesh in R^3.")
    points = np.asarray(mesh.coordinates, dtype=np.float64)
    v_gids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    vertex_gid_to_idx = {int(g): i for i, g in enumerate(v_gids.tolist())}

    cell_entries = _collect_outward_cell_loops(mesh, points)
    cell_entries.sort(key=lambda item: item[0])
    cell_gid_to_idx = {gid: ci for ci, (gid, _) in enumerate(cell_entries)}

    from ._mesh_exodus import _facet_lookup

    sorted_verts_to_fgid = _facet_lookup(mesh)
    face_uses: dict[tuple[int, ...], list[tuple[int, np.ndarray]]] = {}
    for ci, (_, loops) in enumerate(cell_entries):
        for loop in loops:
            face_uses.setdefault(_canonical_face_cycle_key(loop), []).append((ci, loop))

    internal: list[tuple[int, int, np.ndarray, int]] = []
    boundary_by_fgid: dict[int, tuple[int, np.ndarray]] = {}
    for key, uses in face_uses.items():
        fgid = sorted_verts_to_fgid[tuple(sorted(key))]
        if len(uses) == 2:
            (c0, l0), (c1, l1) = uses
            internal.append((c0, c1, l0, fgid) if c0 < c1 else (c1, c0, l1, fgid))
        elif len(uses) == 1:
            boundary_by_fgid[fgid] = uses[0]
        else:
            raise ValueError("Non-manifold face encountered during OpenFOAM export.")

    internal.sort(key=lambda item: (item[0], item[1]))
    fgid_to_of_face: dict[int, int] = {}
    faces_out: list[np.ndarray] = []
    owner_list: list[int] = []
    nbr_list: list[int] = []
    for own, nbr, loop, fgid in internal:
        fgid_to_of_face[fgid] = len(faces_out)
        faces_out.append(loop)
        owner_list.append(own)
        nbr_list.append(nbr)
    return (
        points,
        faces_out,
        np.asarray(owner_list, dtype=np.int32),
        np.asarray(nbr_list, dtype=np.int32),
        cell_gid_to_idx,
        vertex_gid_to_idx,
        fgid_to_of_face,
        boundary_by_fgid,
    )


def _assign_openfoam_boundary_patches(
    patches: Sequence[MeshPatch],
    boundary_map: Mapping[int, tuple[int, np.ndarray]],
    ptypes: Mapping[str, str],
    nb_map: Mapping[str, str],
    faces: list[np.ndarray],
    owner_list: list[int],
    fgid_to_of_face: dict[int, int],
    losses: list[AdapterLoss],
) -> list[OpenFoamBoundaryPatch]:
    assigned_bnd: set[int] = set()
    boundary_patches: list[OpenFoamBoundaryPatch] = []
    for patch in patches:
        if not isinstance(patch, MeshPatch):
            raise TypeError("patches must contain MeshPatch values.")
        if patch.scope.entity_dimension != 2:
            losses.append(
                _of_loss(
                    f"patch.{patch.name}",
                    "export",
                    "OpenFOAM boundary patches represent dimension-2 boundary faces only.",
                )
            )
            continue
        start_face = len(faces)
        fids = sorted(
            int(f) for f in np.asarray(patch.scope.entity_ids, dtype=np.int64).tolist()
        )
        for fgid in fids:
            if fgid not in boundary_map:
                raise ValueError(
                    f"OpenFOAM patch {patch.name!r} references non-boundary face {fgid}."
                )
            if fgid in assigned_bnd:
                raise ValueError(
                    f"OpenFOAM boundary face {fgid} belongs to multiple boundary patches."
                )
            assigned_bnd.add(fgid)
            own, loop = boundary_map[fgid]
            fgid_to_of_face[fgid] = len(faces)
            faces.append(loop)
            owner_list.append(own)
        boundary_patches.append(
            OpenFoamBoundaryPatch(
                patch.name,
                ptypes.get(patch.name, "patch"),
                len(fids),
                start_face,
                neighbour_patch=nb_map.get(patch.name),
            )
        )
    remaining_bnd = sorted(set(boundary_map) - assigned_bnd)
    if remaining_bnd:
        start_face = len(faces)
        for fgid in remaining_bnd:
            own, loop = boundary_map[fgid]
            fgid_to_of_face[fgid] = len(faces)
            faces.append(loop)
            owner_list.append(own)
        boundary_patches.append(
            OpenFoamBoundaryPatch(
                "defaultFaces",
                ptypes.get("defaultFaces", "patch"),
                len(remaining_bnd),
                start_face,
                neighbour_patch=nb_map.get("defaultFaces"),
            )
        )
    return boundary_patches


def _add_openfoam_zone_members(
    members: dict[str, bytes],
    zones: Sequence[MeshZone],
    labels: Sequence[MeshLabel],
    cell_gid_to_idx: Mapping[int, int],
    fgid_to_of_face: Mapping[int, int],
    vertex_gid_to_idx: Mapping[int, int],
    fmt: OpenFoamFormat,
    losses: list[AdapterLoss],
) -> None:
    cell_zone_entries: list[tuple[str, np.ndarray]] = []
    face_zone_entries: list[tuple[str, np.ndarray]] = []
    point_zone_entries: list[tuple[str, np.ndarray]] = []
    for z in zones:
        if not isinstance(z, MeshZone):
            raise TypeError("zones must contain MeshZone values.")
        if z.scope.entity_dimension == 3:
            cidx = np.asarray(
                [
                    cell_gid_to_idx[int(g)]
                    for g in np.asarray(z.scope.entity_ids, dtype=np.int64).tolist()
                ],
                dtype=np.int32,
            )
            cell_zone_entries.append((z.name, cidx))
        else:
            losses.append(
                _of_loss(
                    f"zone.{z.name}",
                    "export",
                    "OpenFOAM cellZones represent dimension-3 cell zones only.",
                )
            )
    for lb in labels:
        if not isinstance(lb, MeshLabel):
            raise TypeError("labels must contain MeshLabel values.")
        edim = lb.scope.entity_dimension
        eids = np.asarray(lb.scope.entity_ids, dtype=np.int64).tolist()
        if edim == 3:
            cell_zone_entries.append(
                (
                    lb.name,
                    np.asarray([cell_gid_to_idx[int(g)] for g in eids], dtype=np.int32),
                )
            )
        elif edim == 2:
            face_zone_entries.append(
                (
                    lb.name,
                    np.asarray([fgid_to_of_face[int(g)] for g in eids], dtype=np.int32),
                )
            )
        elif edim == 0:
            point_zone_entries.append(
                (
                    lb.name,
                    np.asarray([vertex_gid_to_idx[int(g)] for g in eids], dtype=np.int32),
                )
            )
        else:
            losses.append(
                _of_loss(
                    f"label.{lb.name}",
                    "export",
                    "OpenFOAM polyMesh zones support cells, faces, and points only.",
                )
            )
    if cell_zone_entries:
        members["cellZones"] = _encode_of_zones(
            cell_zone_entries, "cellZoneMesh", "cellZone", "cellLabels", "cellZones", fmt
        )
    if face_zone_entries:
        members["faceZones"] = _encode_of_zones(
            face_zone_entries,
            "faceZoneMesh",
            "faceZone",
            "faceLabels",
            "faceZones",
            fmt,
            include_flip=True,
        )
    if point_zone_entries:
        members["pointZones"] = _encode_of_zones(
            point_zone_entries,
            "pointZoneMesh",
            "pointZone",
            "pointLabels",
            "pointZones",
            fmt,
        )


def _add_openfoam_field_members(
    members: dict[str, bytes],
    attributes: Sequence[MeshAttribute],
    n_cells: int,
    cell_gid_to_idx: Mapping[int, int],
    boundary_patches: Sequence[OpenFoamBoundaryPatch],
    fmt: OpenFoamFormat,
    losses: list[AdapterLoss],
) -> list[str]:
    preserved_attrs: list[str] = []
    for attr in attributes:
        if not isinstance(attr, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        vals = np.asarray(attr.values, dtype=np.float64)
        eids = np.asarray(attr.scope.entity_ids, dtype=np.int64)
        if attr.scope.entity_dimension != 3 or eids.size != n_cells:
            losses.append(
                _of_loss(
                    f"attribute.{attr.name}",
                    "export",
                    "OpenFOAM volume fields require full cell-scoped attributes.",
                )
            )
            continue
        if vals.ndim == 1:
            ordered = np.empty((n_cells,), dtype=np.float64)
        elif vals.ndim == 2 and vals.shape[1] == 3:
            ordered = np.empty((n_cells, 3), dtype=np.float64)
        else:
            losses.append(
                _of_loss(
                    f"attribute.{attr.name}",
                    "export",
                    "OpenFOAM fields support scalar or 3-vector cell attributes only.",
                )
            )
            continue
        for pos_i, gid in enumerate(eids.tolist()):
            ordered[cell_gid_to_idx[int(gid)]] = vals[pos_i]
        members[f"fields/{attr.name}"] = _encode_of_vol_field(
            attr.name, ordered, boundary_patches, fmt
        )
        preserved_attrs.append(attr.name)
    return preserved_attrs


def write_openfoam_polymesh(
    path: str | os.PathLike[str],
    mesh: CellMesh,
    policy: OpenFoamInteropPolicy,
    /,
    *,
    patches: Sequence[MeshPatch] = (),
    zones: Sequence[MeshZone] = (),
    labels: Sequence[MeshLabel] = (),
    attributes: Sequence[MeshAttribute] = (),
    patch_types: Mapping[str, str] | None = None,
    file_format: OpenFoamFormat = "ascii",
    neighbour_patches: Mapping[str, str] | None = None,
) -> OpenFoamExportResult:
    """Publish a 3D Phydrax ``CellMesh`` atomically as an OpenFOAM ``polyMesh`` resource set."""
    if not isinstance(mesh, CellMesh):
        raise TypeError("mesh must be CellMesh.")
    if not isinstance(policy, OpenFoamInteropPolicy):
        raise TypeError("policy must be OpenFoamInteropPolicy.")
    fmt = parse(file_format, OpenFoamFormat, "file_format")
    ptypes = {} if patch_types is None else dict(patch_types)
    nb_map = {} if neighbour_patches is None else dict(neighbour_patches)

    losses: list[AdapterLoss] = []
    (
        points,
        faces,
        internal_owner,
        neighbour,
        cell_gid_to_idx,
        vertex_gid_to_idx,
        fgid_to_of_face,
        boundary_map,
    ) = _extract_outward_3d_faces(mesh)
    owner_list = internal_owner.tolist()
    n_internal = int(neighbour.size)
    boundary_patches = _assign_openfoam_boundary_patches(
        patches, boundary_map, ptypes, nb_map, faces, owner_list, fgid_to_of_face, losses
    )
    owner_arr = np.asarray(owner_list, dtype=np.int32)
    n_cells = len(cell_gid_to_idx)
    note = (
        f"nPoints:{points.shape[0]} nCells:{n_cells} "
        f"nFaces:{len(faces)} nInternalFaces:{n_internal}"
    )
    members: dict[str, bytes] = {
        "points": _encode_of_points(points, fmt),
        "faces": _encode_of_faces(faces, fmt),
        "owner": _encode_of_label_list(owner_arr, "owner", fmt, note=note),
        "neighbour": _encode_of_label_list(neighbour, "neighbour", fmt, note=note),
        "boundary": _encode_of_boundary(boundary_patches),
    }
    _add_openfoam_zone_members(
        members,
        zones,
        labels,
        cell_gid_to_idx,
        fgid_to_of_face,
        vertex_gid_to_idx,
        fmt,
        losses,
    )
    preserved_attrs = _add_openfoam_field_members(
        members, attributes, n_cells, cell_gid_to_idx, boundary_patches, fmt, losses
    )
    _of_report(
        "phydrax-cell-mesh",
        "openfoam-polymesh",
        mesh.mesh_id,
        "staged",
        losses,
        policy,
        file_format=fmt,
    )
    destination = Path(os.fspath(path)).expanduser().absolute()
    receipt = publish_resource_set(
        destination,
        members,
        limits=policy.resource_set_limits(),
        mode="atomic_replace",
    )
    report = _of_report(
        "phydrax-cell-mesh",
        "openfoam-polymesh",
        mesh.mesh_id,
        receipt.receipt_id,
        losses,
        policy,
        preserved=("points", "faces", "owner", "neighbour", "boundary", *preserved_attrs),
        file_format=fmt,
    )
    return OpenFoamExportResult(
        destination, fmt, boundary_patches, n_internal, len(faces), report
    )


# ---------------------------------------------------------------------------
# OpenFOAM polyMesh -> UnstructuredFiniteVolumePlan Bridge
# ---------------------------------------------------------------------------


def _validate_cell_permutations(
    openfoam_cell_to_mesh_cell: ArrayLike,
    mesh_cell_to_openfoam_cell: ArrayLike,
    cell_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    of_raw = np.asarray(openfoam_cell_to_mesh_cell)
    mesh_raw = np.asarray(mesh_cell_to_openfoam_cell)
    if of_raw.dtype.kind not in "iu" or mesh_raw.dtype.kind not in "iu":
        raise TypeError("Cell permutation maps must have integer dtype.")
    if of_raw.shape != (cell_count,) or mesh_raw.shape != (cell_count,):
        raise ValueError(
            f"Cell permutation maps must have shape {(cell_count,)}, "
            f"got {of_raw.shape} and {mesh_raw.shape}."
        )
    if (
        np.any(of_raw < 0)
        or np.any(of_raw >= cell_count)
        or np.any(mesh_raw < 0)
        or np.any(mesh_raw >= cell_count)
    ):
        raise ValueError("Cell permutation indices must lie in 0..n_cells-1.")
    of_to_mesh = of_raw.astype(np.int32, copy=False)
    mesh_to_of = mesh_raw.astype(np.int32, copy=False)
    identity = np.arange(cell_count, dtype=np.int32)
    if not (
        np.array_equal(of_to_mesh[mesh_to_of], identity)
        and np.array_equal(mesh_to_of[of_to_mesh], identity)
    ):
        raise ValueError(
            "openfoam_cell_to_mesh_cell and mesh_cell_to_openfoam_cell must be "
            "mutually inverse permutations of 0..n_cells-1."
        )
    return of_to_mesh, mesh_to_of


@final
class OpenFoamFiniteVolumeBridge(StrictModule, NonTrainableState):
    """Lossless bridge from an OpenFOAM ``polyMesh`` import to ``UnstructuredFiniteVolumePlan``.

    Preserves exact ``OpenFoamBoundaryPatch`` metadata aligned with
    ``plan.patch_names`` (including zero-face patches as empty patch face
    groups) and exact bidirectional cell-index permutations between OpenFOAM
    cell order and the canonical ``CellMesh`` / ``plan`` row order.
    """

    plan: UnstructuredFiniteVolumePlan
    patch_metadata: tuple[OpenFoamBoundaryPatch, ...] = eqx.field(static=True)
    openfoam_cell_to_mesh_cell: Array
    mesh_cell_to_openfoam_cell: Array
    bridge_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: UnstructuredFiniteVolumePlan,
        patch_metadata: Sequence[OpenFoamBoundaryPatch],
        openfoam_cell_to_mesh_cell: ArrayLike,
        mesh_cell_to_openfoam_cell: ArrayLike,
        /,
    ) -> None:
        metadata = tuple(patch_metadata)
        for bp in metadata:
            if not isinstance(bp, OpenFoamBoundaryPatch):
                raise TypeError(
                    "patch_metadata must contain OpenFoamBoundaryPatch values."
                )
        if tuple(bp.name for bp in metadata) != plan.patch_names:
            raise ValueError(
                "patch_metadata names must align exactly with plan.patch_names."
            )
        if tuple(bp.n_faces for bp in metadata) != tuple(
            faces.size for faces in plan.patch_faces
        ):
            raise ValueError(
                "patch_metadata face counts must match plan.patch_faces lengths."
            )
        n_cells = plan.cell_global_ids.size
        of_to_mesh, mesh_to_of = _validate_cell_permutations(
            openfoam_cell_to_mesh_cell,
            mesh_cell_to_openfoam_cell,
            n_cells,
        )
        self.plan = plan
        self.patch_metadata = metadata
        self.openfoam_cell_to_mesh_cell = jnp.asarray(of_to_mesh, dtype=jnp.int32)
        self.mesh_cell_to_openfoam_cell = jnp.asarray(mesh_to_of, dtype=jnp.int32)
        self.bridge_id = canonical_fingerprint(
            {
                "kind": "openfoam-finite-volume-bridge",
                "plan": plan.plan_id,
                "patch_metadata": [bp.patch_id for bp in metadata],
                "openfoam_cell_to_mesh_cell": array_tree_fingerprint(of_to_mesh),
                "mesh_cell_to_openfoam_cell": array_tree_fingerprint(mesh_to_of),
            }
        )

    def map_openfoam_cell_field(self, values: ArrayLike) -> Array:
        """Map an OpenFOAM internal cell field onto ``plan`` cell row ordering."""
        arr = jnp.asarray(values)
        n_cells = self.mesh_cell_to_openfoam_cell.shape[0]
        if arr.ndim < 1 or arr.shape[0] != n_cells:
            raise ValueError(
                f"OpenFOAM cell field must have leading axis {n_cells}, "
                f"got shape {arr.shape}."
            )
        return arr[self.mesh_cell_to_openfoam_cell]

    def map_mesh_cell_field_to_openfoam(self, values: ArrayLike) -> Array:
        """Map a ``plan`` cell-row field back to OpenFOAM cell ordering."""
        arr = jnp.asarray(values)
        n_cells = self.openfoam_cell_to_mesh_cell.shape[0]
        if arr.ndim < 1 or arr.shape[0] != n_cells:
            raise ValueError(
                f"Mesh cell field must have leading axis {n_cells}, "
                f"got shape {arr.shape}."
            )
        return arr[self.openfoam_cell_to_mesh_cell]


def _validated_int64_entity_ids(
    name: str, raw_ids: Array | None, count: int
) -> np.ndarray:
    if raw_ids is None:
        return np.arange(count, dtype=np.int64)
    arr = np.asarray(raw_ids)
    if arr.shape != (count,) or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain one integer ID per entity.")
    if arr.dtype.kind == "u" and np.any(arr > np.iinfo(np.int64).max):
        raise ValueError(f"{name} must be representable as signed int64.")
    return arr.astype(np.int64, copy=False)


def _openfoam_bridge_entity_ids(
    mesh: CellMesh,
) -> tuple[int, np.ndarray, np.ndarray]:
    conn = mesh.connectivity
    if isinstance(conn, PolyhedralConnectivity):
        face_count = conn.face_count
        cell_count = conn.cell_count
        raw_face_gids: Array | None = conn.face_global_ids
        raw_cell_gids: Array | None = conn.cell_global_ids
    elif mesh.topological_dimension == mesh.ambient_dimension == 3 and isinstance(
        conn, (TetrahedralConnectivity, SimplicialConnectivity)
    ):
        face_count = (
            conn.faces.shape[0]
            if isinstance(conn, TetrahedralConnectivity)
            else conn.entities[2].shape[0]
        )
        cell_count = conn.cell_count
        raw_face_gids = mesh.entity_set(2).entity_ids
        raw_cell_gids = mesh.entity_set(3).entity_ids
    else:
        raise ValueError(
            "OpenFOAM FV bridge requires a 3D polyhedral or tetrahedral CellMesh."
        )
    if cell_count <= 0:
        raise ValueError("OpenFOAM FV bridge requires at least one cell.")
    face_gids = _validated_int64_entity_ids("face_global_ids", raw_face_gids, face_count)
    if np.any(face_gids < 0) or np.unique(face_gids).size != face_count:
        raise ValueError("Mesh face_global_ids must contain unique nonnegative IDs.")
    cell_gids = _validated_int64_entity_ids("cell_global_ids", raw_cell_gids, cell_count)
    return cell_count, face_gids, cell_gids


def _openfoam_cell_permutations(
    cell_gids: np.ndarray, cell_count: int
) -> tuple[np.ndarray, np.ndarray]:
    if np.any(cell_gids < 0) or np.any(cell_gids >= cell_count):
        raise ValueError(
            "OpenFOAM mesh cell_global_ids must be a permutation of 0..n_cells-1."
        )
    mesh_to_of = cell_gids.astype(np.int32)
    of_to_mesh = np.full((cell_count,), -1, dtype=np.int32)
    of_to_mesh[mesh_to_of] = np.arange(cell_count, dtype=np.int32)
    if np.any(of_to_mesh < 0):
        raise ValueError(
            "OpenFOAM mesh cell_global_ids must be a permutation of 0..n_cells-1."
        )
    return of_to_mesh, mesh_to_of


def _translate_openfoam_patch_faces(
    patch: MeshPatch,
    mesh: CellMesh,
    face_entity_set_id: str,
    fgid_to_row: Mapping[int, int],
    expected_count: int,
) -> np.ndarray:
    scope = patch.scope
    if (
        scope.source_id != mesh.mesh_id
        or scope.entity_kind is not MeshingEntityKind.MESH
        or scope.entity_dimension != 2
        or scope.entity_set_id != face_entity_set_id
    ):
        raise ValueError(
            f"MeshPatch {patch.name!r} scope does not match the OpenFOAM mesh face set."
        )
    raw_ids = np.asarray(scope.entity_ids, dtype=np.int64)
    if raw_ids.ndim != 1:
        raise ValueError(f"MeshPatch {patch.name!r} entity_ids must be one-dimensional.")
    local_rows: list[int] = []
    for gid in raw_ids.tolist():
        row = fgid_to_row.get(gid)
        if row is None:
            raise ValueError(
                f"MeshPatch {patch.name!r} references unknown face global ID {gid}."
            )
        local_rows.append(row)
    translated = np.sort(np.asarray(local_rows, dtype=np.int32))
    if translated.size != expected_count:
        raise ValueError(
            f"MeshPatch {patch.name!r} has {translated.size} faces, "
            f"expected {expected_count} from OpenFoamBoundaryPatch metadata."
        )
    return translated


def _openfoam_boundary_face_groups(
    result: OpenFoamImportResult, face_gids: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, OpenFoamBoundaryPatch]]:
    fgid_to_row = {gid: row for row, gid in enumerate(face_gids.tolist())}
    bp_by_name: dict[str, OpenFoamBoundaryPatch] = {}
    for bp in result.boundary_patches:
        if not isinstance(bp, OpenFoamBoundaryPatch):
            raise TypeError(
                "result.boundary_patches must contain OpenFoamBoundaryPatch values."
            )
        if bp.name in bp_by_name:
            raise ValueError(
                f"Duplicate OpenFOAM boundary patch metadata name {bp.name!r}."
            )
        bp_by_name[bp.name] = bp

    mesh = result.mesh
    face_entity_set_id = mesh.entity_set(2).entity_set_id
    groups: dict[str, np.ndarray] = {}
    for patch in result.patches:
        if not isinstance(patch, MeshPatch):
            raise TypeError("result.patches must contain MeshPatch values.")
        if patch.name in groups:
            raise ValueError(f"Duplicate OpenFOAM MeshPatch name {patch.name!r}.")
        bp = bp_by_name.get(patch.name)
        if bp is None:
            raise ValueError(
                f"MeshPatch {patch.name!r} has no matching OpenFoamBoundaryPatch metadata."
            )
        groups[patch.name] = _translate_openfoam_patch_faces(
            patch, mesh, face_entity_set_id, fgid_to_row, bp.n_faces
        )

    for name, bp in bp_by_name.items():
        if name in groups:
            continue
        if bp.n_faces == 0:
            groups[name] = np.empty((0,), dtype=np.int32)
        else:
            raise ValueError(
                f"OpenFoamBoundaryPatch {name!r} declares {bp.n_faces} faces "
                f"but is missing from result.patches."
            )
    return groups, bp_by_name


@checked
def unstructured_fv_plan_from_openfoam(
    result: OpenFoamImportResult,
    /,
    *,
    field_name: str = "state",
    component_names: Sequence[str] = ("value",),
) -> OpenFoamFiniteVolumeBridge:
    """Lower an ``OpenFoamImportResult`` losslessly into an ``OpenFoamFiniteVolumeBridge``.

    Translates every boundary ``MeshPatch`` from mesh ``face_global_ids`` to
    local facet row indices for ``UnstructuredFiniteVolumePlan.from_cell_mesh``,
    retains zero-face OpenFOAM boundary patches as empty facet groups so no
    ``OpenFoamBoundaryPatch`` metadata is lost, and records exact bidirectional
    cell-index permutations between OpenFOAM cell numbering and ``plan`` rows.
    """
    cell_count, face_gids, cell_gids = _openfoam_bridge_entity_ids(result.mesh)
    of_to_mesh, mesh_to_of = _openfoam_cell_permutations(cell_gids, cell_count)
    boundary_face_groups, bp_by_name = _openfoam_boundary_face_groups(result, face_gids)
    plan = UnstructuredFiniteVolumePlan.from_cell_mesh(
        result.mesh,
        field_name=field_name,
        component_names=component_names,
        boundary_face_groups=boundary_face_groups,
    )
    aligned_metadata = tuple(bp_by_name[name] for name in plan.patch_names)
    return OpenFoamFiniteVolumeBridge(plan, aligned_metadata, of_to_mesh, mesh_to_of)


__all__ = [
    "OpenFoamBoundaryPatch",
    "OpenFoamExportResult",
    "OpenFoamFiniteVolumeBridge",
    "OpenFoamFormat",
    "OpenFoamImportResult",
    "OpenFoamInteropPolicy",
    "read_openfoam_polymesh",
    "unstructured_fv_plan_from_openfoam",
    "write_openfoam_polymesh",
]
