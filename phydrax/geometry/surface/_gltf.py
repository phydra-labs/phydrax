#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency native glTF 2.0 (.gltf) and binary GLB (.glb) reader and writer."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, final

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
from ...units import conversion_factor, METER
from ._contracts import SurfaceMetadata
from ._interop import (
    _field_records,
    _loss_permission,
    _repair_changed_orientation,
    _resolve_format,
    PortableSurfaceField,
    SurfaceDataCorruptionError,
    SurfaceExportPolicy,
    SurfaceExportResult,
    SurfaceFieldAssociation,
    SurfaceFileFormat,
    SurfaceImportPolicy,
    SurfaceImportResult,
    SurfaceInteropReport,
    SurfaceOrientationPolicy,
    SurfaceResourceLimitError,
    SurfaceUnsupportedFormatError,
)
from ._model import _surface_connectivity, SurfaceModel
from ._repair import repair_surface_mesh, SurfaceRepairEvidence


_GLB_MAGIC = b"glTF"
_GLB_VERSION = 2
_GLB_CHUNK_JSON = 0x4E4F534A
_GLB_CHUNK_BIN = 0x004E4942
_TARGET_ARRAY_BUFFER = 34962
_TARGET_ELEMENT_ARRAY_BUFFER = 34963
_MODE_TRIANGLES = 4

_COMPONENT_DTYPES: dict[int, np.dtype[Any]] = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_ACCESSOR_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
_ATTR_SANITIZE_RE = re.compile(r"[^A-Z0-9_]")


def _validate_unit_interval(value: float, label: str, /) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a real number; got {type(value).__name__}")
    numeric = float(value)
    if not np.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{label} must lie in [0, 1]; got {value!r}")
    return numeric


def _validate_node_transform(transform: ArrayLike | None, /) -> Array | None:
    if transform is None:
        return None
    arr = np.asarray(transform, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError("GltfSceneNode.transform must be a finite (4, 4) matrix.")
    if not np.allclose(arr[3, :], np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)):
        raise ValueError("GltfSceneNode.transform bottom row must be [0, 0, 0, 1].")
    return jnp.asarray(arr, dtype=jnp.float64)


@final
class GltfMaterial(StrictModule):
    """PBR metallic-roughness material specification for glTF 2.0 export."""

    name: str = eqx.field(static=True)
    base_color_factor: tuple[float, float, float, float] = eqx.field(static=True)
    metallic_factor: float = eqx.field(static=True)
    roughness_factor: float = eqx.field(static=True)
    double_sided: bool = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        base_color_factor: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
        metallic_factor: float = 0.0,
        roughness_factor: float = 0.5,
        double_sided: bool = False,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"GltfMaterial.name must be nonempty; got {name!r}")
        if not isinstance(base_color_factor, tuple) or len(base_color_factor) != 4:
            raise ValueError(
                "GltfMaterial.base_color_factor must be a 4-tuple of RGBA values in [0, 1]."
            )
        rgba = (
            _validate_unit_interval(base_color_factor[0], "base_color_factor[0]"),
            _validate_unit_interval(base_color_factor[1], "base_color_factor[1]"),
            _validate_unit_interval(base_color_factor[2], "base_color_factor[2]"),
            _validate_unit_interval(base_color_factor[3], "base_color_factor[3]"),
        )
        self.name = name.strip()
        self.base_color_factor = rgba
        self.metallic_factor = _validate_unit_interval(metallic_factor, "metallic_factor")
        self.roughness_factor = _validate_unit_interval(
            roughness_factor, "roughness_factor"
        )
        self.double_sided = bool(double_sided)


@final
class GltfSceneNode(StrictModule):
    """One named node in a multi-node glTF 2.0 / GLB scene export."""

    name: str = eqx.field(static=True)
    surface: SurfaceModel
    transform: Array | None
    material: GltfMaterial | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        name: str,
        surface: SurfaceModel,
        transform: ArrayLike | None = None,
        material: GltfMaterial | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"GltfSceneNode.name must be nonempty; got {name!r}")
        if material is not None and not isinstance(material, GltfMaterial):
            raise TypeError(
                f"GltfSceneNode.material must be GltfMaterial or None; got {type(material).__name__}"
            )
        self.name = name.strip()
        self.surface = surface
        self.transform = _validate_node_transform(transform)
        self.material = material


# ------------------------------------------------------------ geometry helpers


def _compute_vertex_normals(points: np.ndarray, faces: np.ndarray, /) -> np.ndarray:
    """Compute area-weighted outward vertex normals normalized to unit length in float32."""
    normals = np.zeros_like(points, dtype=np.float64)
    if faces.shape[0] > 0:
        v0 = points[faces[:, 0]]
        v1 = points[faces[:, 1]]
        v2 = points[faces[:, 2]]
        face_normals = np.cross(v1 - v0, v2 - v0)
        np.add.at(normals, faces[:, 0], face_normals)
        np.add.at(normals, faces[:, 1], face_normals)
        np.add.at(normals, faces[:, 2], face_normals)
    norms = np.linalg.norm(normals, axis=1)
    nonzero = norms > 0.0
    normals[nonzero] /= norms[nonzero, None]
    normals[~nonzero] = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    normals_f32 = normals.astype(np.float32)
    norms_f32 = np.linalg.norm(normals_f32, axis=1)
    good = norms_f32 > 0.0
    normals_f32[good] /= norms_f32[good, None]
    normals_f32[~good] = np.asarray((0.0, 0.0, 1.0), dtype=np.float32)
    return normals_f32


class _GltfBufferBuilder:
    """Deterministic little-endian 4-byte-aligned glTF 2.0 binary buffer builder."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def append_accessor(
        self,
        array: np.ndarray,
        component_type: int,
        accessor_type: str,
        /,
        *,
        target: int | None = None,
        include_bounds: bool = False,
    ) -> int:
        padding = (-len(self.data)) % 4
        if padding:
            self.data.extend(b"\x00" * padding)
        byte_offset = len(self.data)
        expected_dtype = _COMPONENT_DTYPES[component_type]
        raw = np.ascontiguousarray(array, dtype=expected_dtype)
        raw_bytes = raw.tobytes()
        self.data.extend(raw_bytes)
        view: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw_bytes),
        }
        if target is not None:
            view["target"] = target
        view_index = len(self.buffer_views)
        self.buffer_views.append(view)
        accessor: dict[str, Any] = {
            "bufferView": view_index,
            "componentType": component_type,
            "count": int(raw.shape[0]),
            "type": accessor_type,
        }
        if include_bounds and raw.shape[0] > 0:
            if raw.ndim == 1:
                accessor["min"] = [float(np.min(raw))]
                accessor["max"] = [float(np.max(raw))]
            else:
                accessor["min"] = [float(v) for v in np.min(raw, axis=0).tolist()]
                accessor["max"] = [float(v) for v in np.max(raw, axis=0).tolist()]
        accessor_index = len(self.accessors)
        self.accessors.append(accessor)
        return accessor_index


def _encode_point_field_attribute(
    builder: _GltfBufferBuilder,
    field: PortableSurfaceField,
    used_names: set[str],
    losses: list[str],
    /,
) -> tuple[str, int, dict[str, Any]] | None:
    arr = np.asarray(field.values)
    comp_shape = tuple(arr.shape[1:])
    if comp_shape == ():
        acc_type = "SCALAR"
    elif comp_shape == (2,):
        acc_type = "VEC2"
    elif comp_shape == (3,):
        acc_type = "VEC3"
    elif comp_shape == (4,):
        acc_type = "VEC4"
    else:
        losses.append("gltf_cannot_retain_high_rank_point_field")
        return None
    if arr.dtype == np.uint8 or arr.dtype == np.bool_:
        encoded = arr.astype(np.uint8)
        comp_type = 5121
    elif arr.dtype == np.uint16:
        encoded = arr
        comp_type = 5123
    elif arr.dtype == np.uint32:
        encoded = arr
        comp_type = 5125
    elif arr.dtype == np.float32:
        encoded = arr
        comp_type = 5126
    elif arr.dtype.kind == "f":
        encoded = arr.astype(np.float32)
        comp_type = 5126
        if not np.array_equal(encoded.astype(np.float64), arr.astype(np.float64)):
            losses.append("float64_to_float32_field_quantization")
    else:
        encoded = arr.astype(np.float32)
        comp_type = 5126
        if not np.array_equal(encoded.astype(np.int64), arr.astype(np.int64)):
            losses.append("int_to_float32_field_quantization")
    sanitized = _ATTR_SANITIZE_RE.sub("_", field.name.upper()) or "FIELD"
    base_name = f"_PHYDRAX_{sanitized}"
    attr_name = base_name
    suffix = 1
    while attr_name in used_names:
        attr_name = f"{base_name}_{suffix}"
        suffix += 1
    used_names.add(attr_name)
    acc_idx = builder.append_accessor(
        encoded, comp_type, acc_type, target=_TARGET_ARRAY_BUFFER
    )
    meta = {
        "name": field.name,
        "dtype": field.values.dtype.str,
        "shape": list(comp_shape),
    }
    return attr_name, acc_idx, meta


def _pack_glb(gltf_doc: dict[str, Any], bin_data: bytes, /) -> bytes:
    bin_padding = (-len(bin_data)) % 4
    padded_bin = bin_data + (b"\x00" * bin_padding)
    doc = dict(gltf_doc)
    doc["buffers"] = [{"byteLength": len(bin_data)}]
    json_bytes = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    json_padding = (-len(json_bytes)) % 4
    padded_json = json_bytes + (b" " * json_padding)
    total_length = 12 + 8 + len(padded_json) + 8 + len(padded_bin)
    header = struct.pack("<4sII", _GLB_MAGIC, _GLB_VERSION, total_length)
    json_chunk = struct.pack("<II", len(padded_json), _GLB_CHUNK_JSON) + padded_json
    bin_chunk = struct.pack("<II", len(padded_bin), _GLB_CHUNK_BIN) + padded_bin
    return header + json_chunk + bin_chunk


def _pack_gltf_embedded(gltf_doc: dict[str, Any], bin_data: bytes, /) -> bytes:
    doc = dict(gltf_doc)
    encoded_b64 = base64.b64encode(bin_data).decode("ascii")
    doc["buffers"] = [
        {
            "byteLength": len(bin_data),
            "uri": f"data:application/octet-stream;base64,{encoded_b64}",
        }
    ]
    return (
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")


def _material_dict(material: GltfMaterial, /) -> dict[str, Any]:
    return {
        "name": material.name,
        "pbrMetallicRoughness": {
            "baseColorFactor": list(material.base_color_factor),
            "metallicFactor": material.metallic_factor,
            "roughnessFactor": material.roughness_factor,
        },
        "doubleSided": material.double_sided,
    }


def _export_gltf(
    destination: Path,
    model: SurfaceModel,
    file_format: SurfaceFileFormat,
    policy: SurfaceExportPolicy,
    fields: Sequence[PortableSurfaceField],
    /,
) -> SurfaceExportResult:
    if policy.target_length_unit.unit_id != METER.unit_id:
        raise SurfaceUnsupportedFormatError(
            "glTF 2.0 specification requires coordinates in meters (METER)."
        )
    source_unit = model.metadata.coordinate_contract.length_unit
    scale = float(conversion_factor(source_unit, METER))
    points_f64 = np.asarray(model.mesh.coordinates, dtype=np.float64) * scale
    points_f32 = points_f64.astype(np.float32)
    faces = np.asarray(_surface_connectivity(model.mesh).cell_vertices, dtype=np.uint32)[
        :, :3
    ]
    vertex_ids = np.asarray(model.mesh.vertex_global_ids, dtype=np.int64)
    cell_ids = np.asarray(model.mesh.entity_set(2).entity_ids, dtype=np.int64)
    ids_kept = bool(
        np.array_equal(vertex_ids, np.arange(vertex_ids.size))
        and np.array_equal(cell_ids, np.arange(cell_ids.size))
    )
    loss_candidates: list[str] = []
    if not np.array_equal(points_f32.astype(np.float64), points_f64):
        loss_candidates.append("float64_to_float32_coordinate_quantization")
    if not ids_kept:
        loss_candidates.append("gltf_cannot_retain_global_ids")
    point_fields = [f for f in fields if f.association is SurfaceFieldAssociation.POINT]
    cell_fields = [f for f in fields if f.association is SurfaceFieldAssociation.CELL]
    if cell_fields:
        loss_candidates.append("gltf_cannot_retain_cell_fields")
    builder = _GltfBufferBuilder()
    pos_accessor = builder.append_accessor(
        points_f32, 5126, "VEC3", target=_TARGET_ARRAY_BUFFER, include_bounds=True
    )
    normals_f32 = _compute_vertex_normals(points_f64, faces.astype(np.int64))
    norm_accessor = builder.append_accessor(
        normals_f32, 5126, "VEC3", target=_TARGET_ARRAY_BUFFER
    )
    attributes: dict[str, int] = {"POSITION": pos_accessor, "NORMAL": norm_accessor}
    used_attr_names: set[str] = set(attributes)
    attr_metadata: dict[str, dict[str, Any]] = {}
    retained_fields: list[PortableSurfaceField] = []
    for field in point_fields:
        encoded_attr = _encode_point_field_attribute(
            builder, field, used_attr_names, loss_candidates
        )
        if encoded_attr is not None:
            attr_name, acc_idx, meta = encoded_attr
            attributes[attr_name] = acc_idx
            attr_metadata[attr_name] = meta
            retained_fields.append(field)
    losses = _loss_permission(loss_candidates, policy.allow_lossy)
    materials: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    cell_tags = model.metadata.cell_tags
    if cell_tags:
        unique_tags = tuple(dict.fromkeys(cell_tags))
        tag_indices: dict[str, list[int]] = {tag: [] for tag in unique_tags}
        for tri_idx, tag in enumerate(cell_tags):
            tag_indices[tag].append(tri_idx)
        for mat_idx, tag in enumerate(unique_tags):
            materials.append(_material_dict(GltfMaterial(tag)))
            sub_faces = faces[np.asarray(tag_indices[tag], dtype=np.int64)].reshape(-1)
            idx_acc = builder.append_accessor(
                sub_faces, 5125, "SCALAR", target=_TARGET_ELEMENT_ARRAY_BUFFER
            )
            primitives.append(
                {
                    "attributes": dict(attributes),
                    "indices": idx_acc,
                    "mode": _MODE_TRIANGLES,
                    "material": mat_idx,
                    "extras": {"phydrax_cell_tag": tag},
                }
            )
    else:
        idx_acc = builder.append_accessor(
            faces.reshape(-1), 5125, "SCALAR", target=_TARGET_ELEMENT_ARRAY_BUFFER
        )
        primitives.append(
            {
                "attributes": dict(attributes),
                "indices": idx_acc,
                "mode": _MODE_TRIANGLES,
            }
        )
    contract = model.metadata.coordinate_contract
    asset_extras: dict[str, Any] = {
        "phydrax_source_id": model.metadata.source_id,
        "phydrax_source_revision": model.metadata.source_revision,
        "phydrax_model_id": model.model_id,
        "phydrax_coordinate_contract": {
            "coordinate_system": contract.coordinate_system,
            "reference_frame": contract.reference_frame,
            "length_coordinate_kind": contract.length_coordinate_kind,
            "length_unit": "m",
        },
        "phydrax_provenance": list(model.metadata.provenance),
    }
    if attr_metadata:
        asset_extras["phydrax_point_attributes"] = attr_metadata
    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "phydrax", "extras": asset_extras},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": model.metadata.source_id, "mesh": 0}],
        "meshes": [{"name": model.metadata.source_id, "primitives": primitives}],
        "bufferViews": builder.buffer_views,
        "accessors": builder.accessors,
    }
    if materials:
        gltf_doc["materials"] = materials
    bin_bytes = bytes(builder.data)
    if len(bin_bytes) > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError(
            f"glTF binary payload has {len(bin_bytes)} bytes, exceeding limit {policy.maximum_data_bytes}."
        )
    encoded = (
        _pack_glb(gltf_doc, bin_bytes)
        if file_format is SurfaceFileFormat.GLB
        else _pack_gltf_embedded(gltf_doc, bin_bytes)
    )
    if len(encoded) > policy.maximum_file_bytes:
        raise SurfaceResourceLimitError("glTF export exceeds its file byte limit.")
    publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = SurfaceInteropReport(
        operation="export",
        file_format=file_format,
        provider="phydrax-gltf",
        source_length_unit=source_unit,
        target_length_unit=METER,
        coordinate_scale=scale,
        source_id=model.metadata.source_id,
        source_revision=model.metadata.source_revision,
        artifact_digest=hashlib.sha256(encoded).hexdigest(),
        vertex_count=int(points_f32.shape[0]),
        cell_count=int(faces.shape[0]),
        source_ids_preserved=ids_kept,
        tags_preserved=True,
        source_metadata_preserved=True,
        orientation_changed=False,
        lossy=bool(losses),
        losses=losses,
        fields=_field_records(retained_fields),
    )
    return SurfaceExportResult(destination, report)


def export_gltf_scene(
    path: str | Path,
    nodes: Sequence[GltfSceneNode],
    policy: SurfaceExportPolicy,
    /,
    *,
    file_format: SurfaceFileFormat | None = None,
) -> SurfaceExportResult:
    """Export multiple named SurfaceModel nodes with transforms and PBR materials to glTF/GLB."""
    if not isinstance(policy, SurfaceExportPolicy):
        raise TypeError("policy must be SurfaceExportPolicy.")
    if policy.target_length_unit.unit_id != METER.unit_id:
        raise SurfaceUnsupportedFormatError(
            "glTF 2.0 specification requires coordinates in meters (METER)."
        )
    node_items = tuple(nodes)
    if not node_items or any(not isinstance(n, GltfSceneNode) for n in node_items):
        raise ValueError("nodes must be a nonempty sequence of GltfSceneNode values.")
    destination = Path(path).expanduser().resolve()
    format_ = _resolve_format(destination, file_format)
    if format_ not in (SurfaceFileFormat.GLTF, SurfaceFileFormat.GLB):
        raise SurfaceUnsupportedFormatError(
            f"export_gltf_scene requires GLTF or GLB format; got {format_.value!r}."
        )
    builder = _GltfBufferBuilder()
    materials: list[dict[str, Any]] = []
    material_indices: dict[GltfMaterial, int] = {}
    gltf_nodes: list[dict[str, Any]] = []
    gltf_meshes: list[dict[str, Any]] = []
    loss_candidates: list[str] = []
    total_verts = 0
    total_cells = 0
    identity = np.eye(4, dtype=np.float64)
    for node_idx, node in enumerate(node_items):
        source_unit = node.surface.metadata.coordinate_contract.length_unit
        scale = float(conversion_factor(source_unit, METER))
        points_f64 = np.asarray(node.surface.mesh.coordinates, dtype=np.float64) * scale
        points_f32 = points_f64.astype(np.float32)
        faces = np.asarray(
            _surface_connectivity(node.surface.mesh).cell_vertices, dtype=np.uint32
        )[:, :3]
        total_verts += int(points_f32.shape[0])
        total_cells += int(faces.shape[0])
        if total_verts > policy.maximum_vertices or total_cells > policy.maximum_cells:
            raise SurfaceResourceLimitError(
                "glTF scene entity counts exceed export capacities."
            )
        if not np.array_equal(points_f32.astype(np.float64), points_f64):
            loss_candidates.append("float64_to_float32_coordinate_quantization")
        pos_acc = builder.append_accessor(
            points_f32, 5126, "VEC3", target=_TARGET_ARRAY_BUFFER, include_bounds=True
        )
        norm_acc = builder.append_accessor(
            _compute_vertex_normals(points_f64, faces.astype(np.int64)),
            5126,
            "VEC3",
            target=_TARGET_ARRAY_BUFFER,
        )
        idx_acc = builder.append_accessor(
            faces.reshape(-1), 5125, "SCALAR", target=_TARGET_ELEMENT_ARRAY_BUFFER
        )
        prim: dict[str, Any] = {
            "attributes": {"POSITION": pos_acc, "NORMAL": norm_acc},
            "indices": idx_acc,
            "mode": _MODE_TRIANGLES,
            "extras": {"phydrax_cell_tag": node.name},
        }
        if node.material is not None:
            if node.material not in material_indices:
                material_indices[node.material] = len(materials)
                materials.append(_material_dict(node.material))
            prim["material"] = material_indices[node.material]
        gltf_meshes.append({"name": node.name, "primitives": [prim]})
        node_entry: dict[str, Any] = {"name": node.name, "mesh": node_idx}
        if node.transform is not None:
            mat = np.asarray(node.transform, dtype=np.float64)
            if not np.array_equal(mat, identity):
                node_entry["matrix"] = [
                    float(v) for v in mat.reshape(-1, order="F").tolist()
                ]
        gltf_nodes.append(node_entry)
    losses = _loss_permission(loss_candidates, policy.allow_lossy)
    first_meta = node_items[0].surface.metadata
    first_contract = first_meta.coordinate_contract
    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "phydrax",
            "extras": {
                "phydrax_source_id": first_meta.source_id,
                "phydrax_source_revision": first_meta.source_revision,
                "phydrax_coordinate_contract": {
                    "coordinate_system": first_contract.coordinate_system,
                    "reference_frame": first_contract.reference_frame,
                    "length_coordinate_kind": first_contract.length_coordinate_kind,
                    "length_unit": "m",
                },
                "phydrax_provenance": ["gltf-scene-export"],
            },
        },
        "scene": 0,
        "scenes": [{"nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "bufferViews": builder.buffer_views,
        "accessors": builder.accessors,
    }
    if materials:
        gltf_doc["materials"] = materials
    bin_bytes = bytes(builder.data)
    if len(bin_bytes) > policy.maximum_data_bytes:
        raise SurfaceResourceLimitError(
            "glTF scene binary payload exceeds its data byte limit."
        )
    encoded = (
        _pack_glb(gltf_doc, bin_bytes)
        if format_ is SurfaceFileFormat.GLB
        else _pack_gltf_embedded(gltf_doc, bin_bytes)
    )
    if len(encoded) > policy.maximum_file_bytes:
        raise SurfaceResourceLimitError("glTF scene export exceeds its file byte limit.")
    publish_bytes(
        destination,
        encoded,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = SurfaceInteropReport(
        operation="export",
        file_format=format_,
        provider="phydrax-gltf",
        source_length_unit=first_contract.length_unit,
        target_length_unit=METER,
        coordinate_scale=float(conversion_factor(first_contract.length_unit, METER)),
        source_id=first_meta.source_id,
        source_revision=first_meta.source_revision,
        artifact_digest=hashlib.sha256(encoded).hexdigest(),
        vertex_count=total_verts,
        cell_count=total_cells,
        source_ids_preserved=True,
        tags_preserved=True,
        source_metadata_preserved=True,
        orientation_changed=False,
        lossy=bool(losses),
        losses=losses,
        fields=(),
    )
    return SurfaceExportResult(destination, report)


# ------------------------------------------------------------------ glTF reader


def _unpack_glb(data: bytes, /) -> tuple[dict[str, Any], bytes | None]:
    if len(data) < 20:
        raise SurfaceDataCorruptionError("GLB payload is truncated.")
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise SurfaceDataCorruptionError(
            f"Invalid GLB header (magic={magic!r}, version={version})."
        )
    if total_length != len(data):
        raise SurfaceDataCorruptionError(
            f"GLB declared length {total_length} does not match file size {len(data)}."
        )
    offset = 12
    json_len, json_type = struct.unpack_from("<II", data, offset)
    offset += 8
    if json_type != _GLB_CHUNK_JSON or offset + json_len > len(data):
        raise SurfaceDataCorruptionError("GLB first chunk must be a valid JSON chunk.")
    try:
        gltf_doc = json.loads(data[offset : offset + json_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SurfaceDataCorruptionError("GLB JSON chunk is malformed.") from error
    if not isinstance(gltf_doc, dict):
        raise SurfaceDataCorruptionError("GLB JSON root must be an object.")
    offset += json_len
    bin_chunk: bytes | None = None
    if offset < len(data):
        if offset + 8 > len(data):
            raise SurfaceDataCorruptionError("GLB binary chunk header is truncated.")
        bin_len, bin_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if bin_type != _GLB_CHUNK_BIN or offset + bin_len > len(data):
            raise SurfaceDataCorruptionError("GLB binary chunk is malformed.")
        bin_chunk = data[offset : offset + bin_len]
    return gltf_doc, bin_chunk


def _decode_gltf_buffer_uri(
    uri: Any,
    idx: int,
    declared_len: int,
    bin_chunk: bytes | None,
    trusted_root: Path,
    policy: SurfaceImportPolicy,
    remaining_bytes: int,
    /,
) -> bytes:
    if uri is None:
        if idx != 0 or bin_chunk is None or len(bin_chunk) < declared_len:
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} has no URI and no matching GLB BIN chunk."
            )
        return bin_chunk[:declared_len]
    if not isinstance(uri, str):
        raise SurfaceDataCorruptionError(f"glTF buffer {idx} has invalid URI.")
    if uri.startswith("data:"):
        marker = ";base64,"
        pos = uri.find(marker)
        if pos < 0:
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} data URI must be base64-encoded."
            )
        payload_b64 = uri[pos + len(marker) :]
        if (len(payload_b64) * 3) // 4 > remaining_bytes + 4:
            raise SurfaceResourceLimitError(
                "glTF data-URI buffer exceeds maximum_data_bytes."
            )
        try:
            return base64.b64decode(payload_b64, validate=True)
        except ValueError as error:
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} contains invalid base64."
            ) from error
    if (
        "://" in uri
        or uri.startswith(("/", "\\"))
        or "\\" in uri
        or "\x00" in uri
        or ".." in Path(uri).parts
    ):
        raise SurfaceDataCorruptionError(
            f"glTF external buffer URI {uri!r} is forbidden outside trusted root."
        )
    try:
        resource = read_bounded_resource(
            uri,
            trusted_root=trusted_root,
            limits=ResourceLimits(
                max(1, remaining_bytes),
                32,
                policy.maximum_vertices + policy.maximum_cells,
                policy.maximum_fields,
                1024,
            ),
        )
    except ResourceReadError as error:
        if error.reason == "limit":
            raise SurfaceResourceLimitError(str(error)) from error
        raise SurfaceDataCorruptionError(
            f"glTF external buffer URI {uri!r} could not be read beneath trusted root."
        ) from error
    return resource.data


def _resolve_gltf_buffers(
    gltf_doc: Mapping[str, Any],
    bin_chunk: bytes | None,
    trusted_root: Path,
    policy: SurfaceImportPolicy,
    /,
) -> list[bytes]:
    raw_buffers = gltf_doc.get("buffers", [])
    if not isinstance(raw_buffers, list):
        raise SurfaceDataCorruptionError("glTF buffers must be a list.")
    buffers: list[bytes] = []
    total_bytes = 0
    for idx, entry in enumerate(raw_buffers):
        if not isinstance(entry, dict) or not isinstance(entry.get("byteLength"), int):
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} lacks integer byteLength."
            )
        declared_len = int(entry["byteLength"])
        if declared_len < 0:
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} has negative byteLength."
            )
        buf = _decode_gltf_buffer_uri(
            entry.get("uri"),
            idx,
            declared_len,
            bin_chunk,
            trusted_root,
            policy,
            policy.maximum_data_bytes - total_bytes,
        )
        if len(buf) < declared_len:
            raise SurfaceDataCorruptionError(
                f"glTF buffer {idx} is shorter than declared byteLength {declared_len}."
            )
        total_bytes += declared_len
        if total_bytes > policy.maximum_data_bytes:
            raise SurfaceResourceLimitError(
                "glTF total buffer payload exceeds maximum_data_bytes."
            )
        buffers.append(buf[:declared_len])
    return buffers


def _read_accessor(
    gltf_doc: Mapping[str, Any],
    buffers: Sequence[bytes],
    accessor_index: int,
    /,
) -> np.ndarray:
    accessors = gltf_doc.get("accessors", [])
    buffer_views = gltf_doc.get("bufferViews", [])
    if not isinstance(accessors, list) or not 0 <= accessor_index < len(accessors):
        raise SurfaceDataCorruptionError(
            f"glTF accessor index {accessor_index} out of range."
        )
    acc = accessors[accessor_index]
    if not isinstance(acc, dict) or "bufferView" not in acc:
        raise SurfaceDataCorruptionError(
            f"glTF accessor {accessor_index} lacks bufferView."
        )
    if "sparse" in acc:
        raise SurfaceUnsupportedFormatError("Sparse glTF accessors are not supported.")
    bv_index = acc["bufferView"]
    if not isinstance(bv_index, int) or not 0 <= bv_index < len(buffer_views):
        raise SurfaceDataCorruptionError(
            f"glTF bufferView index {bv_index!r} out of range."
        )
    bv = buffer_views[bv_index]
    buf_index = bv.get("buffer")
    if not isinstance(buf_index, int) or not 0 <= buf_index < len(buffers):
        raise SurfaceDataCorruptionError(f"glTF buffer index {buf_index!r} out of range.")
    comp_type = acc.get("componentType")
    acc_type = acc.get("type")
    count = acc.get("count")
    if (
        comp_type not in _COMPONENT_DTYPES
        or acc_type not in _ACCESSOR_COMPONENTS
        or not isinstance(count, int)
        or count < 0
    ):
        raise SurfaceDataCorruptionError(
            f"glTF accessor {accessor_index} has invalid metadata."
        )
    dtype = _COMPONENT_DTYPES[comp_type]
    n_comp = _ACCESSOR_COMPONENTS[acc_type]
    elem_bytes = dtype.itemsize * n_comp
    bv_offset = int(bv.get("byteOffset", 0))
    bv_length = int(bv.get("byteLength", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", elem_bytes))
    buf = buffers[buf_index]
    if bv_offset < 0 or bv_length < 0 or bv_offset + bv_length > len(buf):
        raise SurfaceDataCorruptionError("glTF bufferView exceeds buffer bounds.")
    if acc_offset < 0 or stride < elem_bytes:
        raise SurfaceDataCorruptionError("glTF accessor offset or stride is invalid.")
    if count == 0:
        shape = (0,) if n_comp == 1 else (0, n_comp)
        return np.empty(shape, dtype=dtype)
    needed = acc_offset + (count - 1) * stride + elem_bytes
    if needed > bv_length:
        raise SurfaceDataCorruptionError("glTF accessor exceeds bufferView bounds.")
    start = bv_offset + acc_offset
    if stride == elem_bytes:
        flat = np.frombuffer(buf, dtype=dtype, count=count * n_comp, offset=start)
        arr = flat.copy() if n_comp == 1 else flat.reshape((count, n_comp)).copy()
    else:
        rows = [
            np.frombuffer(buf, dtype=dtype, count=n_comp, offset=start + i * stride)
            for i in range(count)
        ]
        stacked = np.stack(rows, axis=0)
        arr = stacked.reshape((count,)) if n_comp == 1 else stacked
    return arr


def _node_local_matrix(node: Mapping[str, Any], /) -> np.ndarray:
    if "matrix" in node:
        raw = node["matrix"]
        if not isinstance(raw, list) or len(raw) != 16:
            raise SurfaceDataCorruptionError("glTF node matrix must contain 16 numbers.")
        mat = np.asarray(raw, dtype=np.float64).reshape((4, 4), order="F")
        if not np.all(np.isfinite(mat)):
            raise SurfaceDataCorruptionError(
                "glTF node matrix contains non-finite values."
            )
        return mat
    translation = node.get("translation", [0.0, 0.0, 0.0])
    rotation = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = node.get("scale", [1.0, 1.0, 1.0])
    if (
        not isinstance(translation, list)
        or len(translation) != 3
        or not isinstance(rotation, list)
        or len(rotation) != 4
        or not isinstance(scale, list)
        or len(scale) != 3
    ):
        raise SurfaceDataCorruptionError("glTF node TRS properties are malformed.")
    tx, ty, tz = (float(v) for v in translation)
    qx, qy, qz, qw = (float(v) for v in rotation)
    sx, sy, sz = (float(v) for v in scale)
    qnorm = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if not np.isfinite(qnorm) or qnorm == 0.0:
        raise SurfaceDataCorruptionError(
            "glTF node quaternion must be finite and nonzero."
        )
    qx, qy, qz, qw = qx / qnorm, qy / qnorm, qz / qnorm, qw / qnorm
    rot = np.asarray(
        (
            (
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ),
            (
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ),
            (
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ),
        ),
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot * np.asarray((sx, sy, sz), dtype=np.float64)[None, :]
    mat[:3, 3] = np.asarray((tx, ty, tz), dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise SurfaceDataCorruptionError(
            "glTF node TRS transform contains non-finite values."
        )
    return mat


def _walk_gltf_nodes(
    gltf_doc: Mapping[str, Any], /
) -> list[tuple[str, int, np.ndarray, tuple[int, ...]]]:
    nodes = gltf_doc.get("nodes", [])
    meshes = gltf_doc.get("meshes", [])
    if not isinstance(nodes, list) or not isinstance(meshes, list):
        raise SurfaceDataCorruptionError("glTF nodes and meshes must be lists.")
    if not nodes:
        return [
            (
                str(m.get("name") or f"mesh_{idx}"),
                idx,
                np.eye(4, dtype=np.float64),
                (idx,),
            )
            for idx, m in enumerate(meshes)
            if isinstance(m, dict)
        ]
    scenes = gltf_doc.get("scenes", [])
    scene_idx = gltf_doc.get("scene", 0)
    if (
        isinstance(scenes, list)
        and scenes
        and isinstance(scene_idx, int)
        and 0 <= scene_idx < len(scenes)
    ):
        root_indices = list(scenes[scene_idx].get("nodes", []))
    else:
        child_set = {
            c for n in nodes if isinstance(n, dict) for c in n.get("children", [])
        }
        root_indices = [i for i in range(len(nodes)) if i not in child_set]
    instances: list[tuple[str, int, np.ndarray, tuple[int, ...]]] = []
    stack: list[tuple[int, np.ndarray, tuple[int, ...]]] = [
        (r, np.eye(4, dtype=np.float64), (r,)) for r in reversed(root_indices)
    ]
    while stack:
        node_idx, parent_mat, path = stack.pop()
        if not isinstance(node_idx, int) or not 0 <= node_idx < len(nodes):
            raise SurfaceDataCorruptionError(
                f"glTF node index {node_idx!r} out of range."
            )
        node = nodes[node_idx]
        if not isinstance(node, dict):
            raise SurfaceDataCorruptionError(f"glTF node {node_idx} must be an object.")
        world = parent_mat @ _node_local_matrix(node)
        if "mesh" in node:
            mesh_idx = node["mesh"]
            if not isinstance(mesh_idx, int) or not 0 <= mesh_idx < len(meshes):
                raise SurfaceDataCorruptionError(
                    f"glTF mesh index {mesh_idx!r} out of range."
                )
            name = str(
                node.get("name") or meshes[mesh_idx].get("name") or f"node_{node_idx}"
            )
            instances.append((name, mesh_idx, world, path))
        for child_idx in reversed(node.get("children", [])):
            if child_idx in path:
                raise SurfaceDataCorruptionError("glTF node hierarchy contains a cycle.")
            stack.append((child_idx, world, (*path, child_idx)))
    return instances


@dataclass(frozen=True, slots=True)
class _ExtractedGltfGeometry:
    points: np.ndarray
    faces: np.ndarray
    cell_tags: tuple[str, ...]
    has_explicit_tags: bool
    fields: tuple[PortableSurfaceField, ...]


def _primitive_tag(
    prim: Mapping[str, Any],
    materials: Any,
    node_name: str,
    multi_node: bool,
    /,
) -> tuple[str, bool]:
    prim_extras = prim.get("extras", {})
    if isinstance(prim_extras, dict) and isinstance(
        prim_extras.get("phydrax_cell_tag"), str
    ):
        return prim_extras["phydrax_cell_tag"], True
    if "material" in prim and isinstance(materials, list):
        m_idx = prim["material"]
        if isinstance(m_idx, int) and 0 <= m_idx < len(materials):
            m_name = materials[m_idx].get("name")
            if isinstance(m_name, str) and m_name:
                return m_name, True
    if multi_node:
        return node_name, True
    return "surface", False


def _read_primitive_triangles(
    gltf_doc: Mapping[str, Any],
    buffers: Sequence[bytes],
    prim: Mapping[str, Any],
    n_verts: int,
    flip: bool,
    /,
) -> np.ndarray:
    if "indices" in prim:
        raw_idx = _read_accessor(gltf_doc, buffers, int(prim["indices"])).astype(np.int64)
    else:
        raw_idx = np.arange(n_verts, dtype=np.int64)
    if raw_idx.ndim != 1 or raw_idx.size == 0 or raw_idx.size % 3 != 0:
        raise SurfaceDataCorruptionError(
            "glTF triangle indices length must be a positive multiple of 3."
        )
    if np.any(raw_idx < 0) or np.any(raw_idx >= n_verts):
        raise SurfaceDataCorruptionError("glTF triangle index out of bounds.")
    prim_faces = raw_idx.reshape((-1, 3))
    return prim_faces[:, (0, 2, 1)] if flip else prim_faces


def _assemble_gltf_fields(
    point_attr_chunks: Mapping[str, list[np.ndarray]],
    attr_meta_map: Mapping[str, Any],
    point_count: int,
    maximum_fields: int,
    /,
) -> tuple[PortableSurfaceField, ...]:
    fields: list[PortableSurfaceField] = []
    for attr_name, chunks in sorted(point_attr_chunks.items()):
        stacked = np.concatenate(chunks, axis=0)
        if stacked.shape[0] != point_count:
            continue
        meta_entry = attr_meta_map.get(attr_name, {})
        orig_name = (
            str(meta_entry["name"])
            if isinstance(meta_entry, dict) and isinstance(meta_entry.get("name"), str)
            else attr_name.removeprefix("_PHYDRAX_").lower()
        )
        fields.append(
            PortableSurfaceField(orig_name, SurfaceFieldAssociation.POINT, stacked)
        )
    if len(fields) > maximum_fields:
        raise SurfaceResourceLimitError(
            f"glTF document contains {len(fields)} fields, exceeding limit {maximum_fields}."
        )
    return tuple(fields)


@dataclass(slots=True)
class _GltfGeometryAccumulator:
    merged_points: list[np.ndarray]
    merged_faces: list[np.ndarray]
    merged_tags: list[str]
    has_explicit_tags: bool
    vert_offset: int
    total_cells: int
    shared_vertices: dict[tuple[tuple[int, ...], int], tuple[int, int]]
    point_attr_chunks: dict[str, list[np.ndarray]]
    point_attr_seen_keys: dict[str, set[tuple[tuple[int, ...], int]]]


def _append_primitive_vertices(
    acc: _GltfGeometryAccumulator,
    gltf_doc: Mapping[str, Any],
    buffers: Sequence[bytes],
    attrs: Mapping[str, Any],
    node_path: tuple[int, ...],
    linear: np.ndarray,
    translation: np.ndarray,
    policy: SurfaceImportPolicy,
    /,
) -> tuple[int, int]:
    pos_idx = int(attrs["POSITION"])
    cache_key = (node_path, pos_idx)
    if cache_key in acc.shared_vertices:
        return acc.shared_vertices[cache_key]
    pos_arr = _read_accessor(gltf_doc, buffers, pos_idx).astype(np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[1] != 3 or not np.all(np.isfinite(pos_arr)):
        raise SurfaceDataCorruptionError(
            "glTF POSITION accessor must contain finite VEC3 coordinates."
        )
    n_verts = int(pos_arr.shape[0])
    if acc.vert_offset + n_verts > policy.maximum_vertices:
        raise SurfaceResourceLimitError(
            "glTF vertex count exceeds import policy maximum_vertices."
        )
    base_v = acc.vert_offset
    acc.shared_vertices[cache_key] = (base_v, n_verts)
    acc.merged_points.append(pos_arr @ linear.T + translation)
    acc.vert_offset += n_verts
    for attr_name, attr_acc_idx in sorted(attrs.items()):
        if not attr_name.startswith("_PHYDRAX_"):
            continue
        seen = acc.point_attr_seen_keys.setdefault(attr_name, set())
        if cache_key in seen:
            continue
        seen.add(cache_key)
        vals = _read_accessor(gltf_doc, buffers, int(attr_acc_idx))
        if vals.shape[0] != n_verts:
            raise SurfaceDataCorruptionError(
                f"glTF custom attribute {attr_name!r} count does not match POSITION."
            )
        acc.point_attr_chunks.setdefault(attr_name, []).append(vals)
    return base_v, n_verts


def _extract_gltf_geometry(
    gltf_doc: Mapping[str, Any],
    buffers: Sequence[bytes],
    policy: SurfaceImportPolicy,
    /,
) -> _ExtractedGltfGeometry:
    meshes = gltf_doc.get("meshes", [])
    materials = gltf_doc.get("materials", [])
    asset_extras = gltf_doc.get("asset", {}).get("extras", {})
    attr_meta_map = (
        asset_extras.get("phydrax_point_attributes", {})
        if isinstance(asset_extras, dict)
        else {}
    )
    node_instances = _walk_gltf_nodes(gltf_doc)
    if not node_instances:
        raise SurfaceDataCorruptionError("glTF document contains no mesh geometry.")
    acc = _GltfGeometryAccumulator([], [], [], False, 0, 0, {}, {}, {})
    multi_node = len(node_instances) > 1
    for node_name, mesh_idx, world, node_path in node_instances:
        primitives = meshes[mesh_idx].get("primitives", [])
        if not isinstance(primitives, list) or not primitives:
            raise SurfaceDataCorruptionError(f"glTF mesh {mesh_idx} has no primitives.")
        linear = world[:3, :3]
        translation = world[:3, 3]
        flip = float(np.linalg.det(linear)) < 0.0
        for prim in primitives:
            mode = prim.get("mode", _MODE_TRIANGLES)
            if mode != _MODE_TRIANGLES:
                raise SurfaceDataCorruptionError(
                    f"glTF surface import supports only TRIANGLES (mode 4); got mode {mode!r}."
                )
            attrs = prim.get("attributes", {})
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                raise SurfaceDataCorruptionError(
                    "glTF primitive lacks POSITION attribute."
                )
            base_v, n_verts = _append_primitive_vertices(
                acc, gltf_doc, buffers, attrs, node_path, linear, translation, policy
            )
            prim_faces = _read_primitive_triangles(gltf_doc, buffers, prim, n_verts, flip)
            acc.total_cells += int(prim_faces.shape[0])
            if acc.total_cells > policy.maximum_cells:
                raise SurfaceResourceLimitError(
                    "glTF triangle count exceeds import policy maximum_cells."
                )
            acc.merged_faces.append(prim_faces + base_v)
            tag, is_explicit = _primitive_tag(prim, materials, node_name, multi_node)
            acc.has_explicit_tags = acc.has_explicit_tags or is_explicit
            acc.merged_tags.extend([tag] * int(prim_faces.shape[0]))
    points = np.concatenate(acc.merged_points, axis=0)
    faces = np.concatenate(acc.merged_faces, axis=0)
    fields = _assemble_gltf_fields(
        acc.point_attr_chunks,
        attr_meta_map if isinstance(attr_meta_map, dict) else {},
        int(points.shape[0]),
        policy.maximum_fields,
    )
    return _ExtractedGltfGeometry(
        points=points,
        faces=faces,
        cell_tags=tuple(acc.merged_tags) if acc.has_explicit_tags else (),
        has_explicit_tags=acc.has_explicit_tags,
        fields=fields,
    )


def _import_gltf(
    source: Path,
    file_format: SurfaceFileFormat,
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
    if file_format is SurfaceFileFormat.GLB:
        gltf_doc, bin_chunk = _unpack_glb(resource.data)
    else:
        try:
            gltf_doc = json.loads(resource.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SurfaceDataCorruptionError(
                "glTF JSON document is malformed."
            ) from error
        if not isinstance(gltf_doc, dict):
            raise SurfaceDataCorruptionError("glTF JSON root must be an object.")
        bin_chunk = None
    asset = gltf_doc.get("asset")
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2."):
        raise SurfaceDataCorruptionError("glTF asset.version must be 2.x.")
    buffers = _resolve_gltf_buffers(gltf_doc, bin_chunk, source.parent, policy)
    extracted = _extract_gltf_geometry(gltf_doc, buffers, policy)
    artifact_digest = resource.manifest.content_sha256
    source_identity = content_source_identity(file_format.value, artifact_digest)
    extras = asset.get("extras", {}) if isinstance(asset.get("extras"), dict) else {}
    src_id = extras.get("phydrax_source_id")
    src_rev = extras.get("phydrax_source_revision")
    cc = extras.get("phydrax_coordinate_contract")
    prov = extras.get("phydrax_provenance")
    metadata_preserved = (
        isinstance(src_id, str)
        and isinstance(src_rev, str)
        and isinstance(cc, dict)
        and isinstance(prov, list)
    )
    if metadata_preserved:
        source_id = src_id
        source_revision = src_rev
        coord_sys = str(cc.get("coordinate_system", "cartesian"))
        ref_frame = str(cc.get("reference_frame", "world"))
        coord_kind = parse(
            str(cc.get("length_coordinate_kind", "physical")),
            LengthCoordinateKind,
            "length_coordinate_kind",
        )
        provenance = tuple(str(item) for item in prov)
    else:
        source_id = source_identity
        source_revision = artifact_digest
        coord_sys = "cartesian"
        ref_frame = "world"
        coord_kind = "physical"
        provenance = (f"source-artifact-sha256:{artifact_digest}",)
    losses_list: list[str] = []
    if not metadata_preserved:
        losses_list.append("generated_source_metadata")
    if policy.repair_policy is not None:
        losses_list.append("surface_repair_replaces_source_topology")
        if extracted.has_explicit_tags:
            losses_list.append("repair_discards_cell_tags")
        if extracted.fields:
            losses_list.append("repair_discards_portable_fields")
    losses = _loss_permission(losses_list, policy.allow_lossy)
    metadata = SurfaceMetadata(
        source_id=source_id,
        source_revision=source_revision,
        coordinate_contract=SpatialCoordinateContract(
            METER,
            length_coordinate_kind=coord_kind,
            coordinate_system=coord_sys,
            reference_frame=ref_frame,
        ),
        provenance=(*provenance, f"surface-import:{file_format.value}"),
        cell_tags=extracted.cell_tags,
    )
    fields = extracted.fields
    repair_evidence: SurfaceRepairEvidence | None = None
    if policy.repair_policy is not None:
        repaired = repair_surface_mesh(
            (extracted.points, extracted.faces),
            policy=policy.repair_policy,
            metadata=metadata,
        )
        model = repaired.surface
        repair_evidence = repaired.evidence
        orientation_changed = _repair_changed_orientation(
            extracted.points, extracted.faces, repair_evidence, policy.repair_policy
        )
        point_count = repair_evidence.output_vertex_count
        cell_count = repair_evidence.output_triangle_count
        fields = ()
    else:
        model = SurfaceModel.from_triangles(
            extracted.points,
            extracted.faces,
            metadata,
            numeric_version=f"import-{artifact_digest[:16]}",
            repair_orientation=(
                policy.orientation is SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE
            ),
        )
        orientation_changed = model.orientation_repair is not None and bool(
            np.any(np.asarray(model.orientation_repair.orientation_signs) < 0)
        )
        point_count = int(extracted.points.shape[0])
        cell_count = int(extracted.faces.shape[0])
    report = SurfaceInteropReport(
        operation="import",
        file_format=file_format,
        provider="phydrax-gltf",
        source_length_unit=METER,
        target_length_unit=METER,
        coordinate_scale=1.0,
        source_id=source_id,
        source_revision=source_revision,
        artifact_digest=artifact_digest,
        vertex_count=point_count,
        cell_count=cell_count,
        source_ids_preserved=repair_evidence is None and metadata_preserved,
        tags_preserved=repair_evidence is None and extracted.has_explicit_tags,
        source_metadata_preserved=metadata_preserved,
        orientation_changed=orientation_changed,
        lossy=bool(losses) or repair_evidence is not None,
        losses=losses,
        fields=_field_records(fields),
        source_path=str(source),
    )
    return SurfaceImportResult(model, fields, report, None, repair_evidence)


__all__ = [
    "GltfMaterial",
    "GltfSceneNode",
    "export_gltf_scene",
]
