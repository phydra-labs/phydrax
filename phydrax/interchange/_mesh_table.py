#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Lightweight host-only native mesh carrier and format codec dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import Any, final

import numpy as np
from numpy.typing import ArrayLike

from .._external_resource import read_bounded_resource, ResourceLimits
from .._mesh_file_profiles import resolve_mesh_file_profile
from .._publication import publish_bytes


type PeriodicEntry = tuple[int, tuple[int, int], np.ndarray | None, np.ndarray]

_DEFAULT_RESOURCE_LIMITS = ResourceLimits(
    1_000_000_000,
    64,
    100_000_000,
    1_000_000,
    1024,
)

_LAZY_CODECS: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "gmsh": ("._mesh_gmsh4", "decode_gmsh_bytes", "encode_gmsh_bytes"),
        "vtkhdf": ("._mesh_vtkhdf", "decode_vtkhdf_bytes", "encode_vtkhdf_bytes"),
        "cgns": ("._mesh_cgns", "decode_cgns_bytes", "encode_cgns_bytes"),
        "exodus": ("._mesh_exodus", "decode_exodus_bytes", "encode_exodus_bytes"),
    }
)


def _frozen_array(values: ArrayLike, /) -> np.ndarray:
    raw = np.asarray(values)
    result = np.array(raw, copy=True) if raw.flags.writeable else raw
    result.setflags(write=False)
    return result


def _frozen_int_array(values: ArrayLike, owner: str, /) -> np.ndarray:
    array = _frozen_array(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{owner} must contain integers.")
    return array


def _freeze_array_mapping(
    values: Mapping[str, ArrayLike], owner: str, /
) -> Mapping[str, np.ndarray]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{owner} must be a mapping.")
    normalized: dict[str, np.ndarray] = {}
    for key, item in values.items():
        name = str(key)
        if not name:
            raise ValueError(f"{owner} keys must be non-empty.")
        normalized[name] = _frozen_array(item)
    return MappingProxyType(normalized)


def _freeze_block_array_mapping(
    values: Mapping[str, Sequence[ArrayLike]], owner: str, /
) -> Mapping[str, tuple[np.ndarray, ...]]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{owner} must be a mapping.")
    normalized: dict[str, tuple[np.ndarray, ...]] = {}
    for key, items in values.items():
        name = str(key)
        if not name:
            raise ValueError(f"{owner} keys must be non-empty.")
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise TypeError(f"{owner}[{name!r}] must be a sequence of arrays.")
        normalized[name] = tuple(_frozen_array(item) for item in items)
    return MappingProxyType(normalized)


def _normalize_periodic(entries: Sequence[PeriodicEntry], /) -> tuple[PeriodicEntry, ...]:
    normalized: list[PeriodicEntry] = []
    for entry in entries:
        dimension, tags, affine, node_pairs = entry
        if len(tags) != 2:
            raise ValueError("Periodic entry tags must be a (slave, master) pair.")
        normalized.append(
            (
                int(dimension),
                (int(tags[0]), int(tags[1])),
                None if affine is None else _frozen_array(affine),
                _frozen_int_array(node_pairs, "Periodic node pairs"),
            )
        )
    return tuple(normalized)


@final
@dataclass(frozen=True, slots=True)
class NativeCellBlock:
    """Host-only immutable cell connectivity block."""

    cell_type: str
    data: np.ndarray
    offsets: np.ndarray | None = None
    faces: np.ndarray | None = None
    face_offsets: np.ndarray | None = None

    def __post_init__(self) -> None:
        cell_type = str(self.cell_type).strip()
        if not cell_type:
            raise ValueError("NativeCellBlock cell_type must be non-empty.")
        data = _frozen_int_array(self.data, "NativeCellBlock data")
        offsets = (
            None
            if self.offsets is None
            else _frozen_int_array(self.offsets, "NativeCellBlock offsets")
        )
        faces = (
            None
            if self.faces is None
            else _frozen_int_array(self.faces, "NativeCellBlock faces")
        )
        face_offsets = (
            None
            if self.face_offsets is None
            else _frozen_int_array(self.face_offsets, "NativeCellBlock face_offsets")
        )
        if (faces is None) != (face_offsets is None):
            raise ValueError(
                "NativeCellBlock faces and face_offsets must be provided together."
            )
        if offsets is not None:
            if offsets.ndim != 1 or data.ndim != 1:
                raise ValueError(
                    "Ragged NativeCellBlock requires 1D data and 1D offsets."
                )
        elif face_offsets is not None:
            if data.ndim not in (1, 2):
                raise ValueError("Polyhedron NativeCellBlock data must be 1D or 2D.")
        elif data.ndim != 2:
            raise ValueError("NativeCellBlock data must be a 2D integer matrix.")
        if faces is not None and faces.ndim != 1:
            raise ValueError("NativeCellBlock faces must be a 1D integer array.")
        if face_offsets is not None and face_offsets.ndim != 1:
            raise ValueError("NativeCellBlock face_offsets must be a 1D integer array.")
        object.__setattr__(self, "cell_type", cell_type)
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "face_offsets", face_offsets)

    @property
    def cell_count(self) -> int:
        if self.offsets is not None:
            return self.offsets.shape[0]
        if self.face_offsets is not None:
            return self.face_offsets.shape[0]
        return self.data.shape[0]


def _empty_mapping() -> Mapping[str, Any]:
    return MappingProxyType({})


@final
@dataclass(frozen=True, slots=True)
class NativeMeshData:
    """Host-only immutable mesh interchange carrier."""

    points: np.ndarray
    cells: tuple[NativeCellBlock, ...]
    point_data: Mapping[str, np.ndarray] = field(default_factory=_empty_mapping)
    cell_data: Mapping[str, tuple[np.ndarray, ...]] = field(
        default_factory=_empty_mapping
    )
    field_data: Mapping[str, np.ndarray] = field(default_factory=_empty_mapping)
    point_sets: Mapping[str, np.ndarray] = field(default_factory=_empty_mapping)
    cell_sets: Mapping[str, tuple[np.ndarray, ...]] = field(
        default_factory=_empty_mapping
    )
    periodic: tuple[PeriodicEntry, ...] = ()
    info: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        points = _frozen_array(self.points)
        if points.ndim != 2 or points.dtype.kind not in "iuf":
            raise ValueError("NativeMeshData points must be a 2D real numeric array.")
        cells = tuple(self.cells)
        if not all(isinstance(block, NativeCellBlock) for block in cells):
            raise TypeError("NativeMeshData cells must contain NativeCellBlock values.")
        point_data = _freeze_array_mapping(self.point_data, "point_data")
        cell_data = _freeze_block_array_mapping(self.cell_data, "cell_data")
        field_data = _freeze_array_mapping(self.field_data, "field_data")
        point_sets = _freeze_array_mapping(self.point_sets, "point_sets")
        cell_sets = _freeze_block_array_mapping(self.cell_sets, "cell_sets")
        periodic = _normalize_periodic(self.periodic)
        if not isinstance(self.info, Mapping):
            raise TypeError("NativeMeshData info must be a mapping.")
        info = MappingProxyType(dict(self.info))
        for name, values in point_data.items():
            if values.ndim == 0 or values.shape[0] != points.shape[0]:
                raise ValueError(
                    f"point_data[{name!r}] leading extent must match point count."
                )
        for name, block_values in cell_data.items():
            if len(block_values) != len(cells):
                raise ValueError(
                    f"cell_data[{name!r}] must have one array per cell block."
                )
            for block, array in zip(cells, block_values, strict=True):
                if array.ndim == 0 or array.shape[0] != block.cell_count:
                    raise ValueError(
                        f"cell_data[{name!r}] block extent must match cell block count."
                    )
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "point_data", point_data)
        object.__setattr__(self, "cell_data", cell_data)
        object.__setattr__(self, "field_data", field_data)
        object.__setattr__(self, "point_sets", point_sets)
        object.__setattr__(self, "cell_sets", cell_sets)
        object.__setattr__(self, "periodic", periodic)
        object.__setattr__(self, "info", info)


def _resolve_lazy_codec(profile_id: str, direction: str, /) -> Callable[..., Any]:
    spec = _LAZY_CODECS.get(profile_id)
    if spec is None:
        raise ValueError(f"Unsupported native mesh codec profile {profile_id!r}.")
    relative_module, decode_name, encode_name = spec
    full_name = f"{__package__}{relative_module}"
    if find_spec(full_name) is None:
        raise ValueError(
            f"Native mesh codec for profile {profile_id!r} is not available."
        )
    module = import_module(relative_module, package=__package__)
    attr_name = decode_name if direction == "decode" else encode_name
    codec = getattr(module, attr_name, None)
    if not callable(codec):
        raise ValueError(
            f"Native mesh codec module for {profile_id!r} does not provide {attr_name!r}."
        )
    return codec


def decode_native_mesh_bytes(data: bytes, profile_id: str, /) -> NativeMeshData:
    """Decode raw mesh bytes using the native codec for `profile_id`."""

    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Mesh payload must be bytes.")
    raw = bytes(data)
    normalized = str(profile_id).strip().lower()
    match normalized:
        case "vtu":
            from ._mesh_vtk import decode_vtu_bytes

            return decode_vtu_bytes(raw)
        case "vtk":
            from ._mesh_vtk import decode_vtk_bytes

            return decode_vtk_bytes(raw)
        case "stl":
            from ._mesh_surface_formats import decode_stl_bytes

            return decode_stl_bytes(raw)
        case "obj":
            from ._mesh_surface_formats import decode_obj_bytes

            return decode_obj_bytes(raw)
        case "off":
            from ._mesh_surface_formats import decode_off_bytes

            return decode_off_bytes(raw)
        case "ply":
            from ._mesh_surface_formats import decode_ply_bytes

            return decode_ply_bytes(raw)
        case _:
            codec = _resolve_lazy_codec(normalized, "decode")
            result = codec(raw)
            if not isinstance(result, NativeMeshData):
                raise TypeError(
                    f"Native decoder for {normalized!r} must return NativeMeshData."
                )
            return result


def _checked_encoded_bytes(payload: object, profile_id: str, /) -> bytes:
    if not isinstance(payload, bytes):
        raise TypeError(f"Native encoder for {profile_id!r} must return bytes.")
    return payload


def encode_native_mesh_bytes(
    mesh: NativeMeshData,
    profile_id: str,
    /,
    *,
    binary: bool | None = None,
) -> bytes:
    """Encode a `NativeMeshData` carrier using the native codec for `profile_id`."""

    if not isinstance(mesh, NativeMeshData):
        raise TypeError("mesh must be NativeMeshData.")
    if binary is not None and not isinstance(binary, bool):
        raise TypeError("binary must be a boolean or None.")
    normalized = str(profile_id).strip().lower()
    match normalized:
        case "vtu":
            from ._mesh_vtk import encode_vtu_bytes

            return encode_vtu_bytes(mesh, binary=True if binary is None else binary)
        case "vtk":
            from ._mesh_vtk import encode_vtk_bytes

            return encode_vtk_bytes(mesh, binary=True if binary is None else binary)
        case "stl":
            from ._mesh_surface_formats import encode_stl_bytes

            return encode_stl_bytes(mesh, binary=False if binary is None else binary)
        case "obj":
            if binary is True:
                raise ValueError("Wavefront OBJ does not support binary encoding.")
            from ._mesh_surface_formats import encode_obj_bytes

            return encode_obj_bytes(mesh)
        case "off":
            if binary is True:
                raise ValueError("Geomview OFF does not support binary encoding.")
            from ._mesh_surface_formats import encode_off_bytes

            return encode_off_bytes(mesh)
        case "ply":
            from ._mesh_surface_formats import encode_ply_bytes

            return encode_ply_bytes(mesh, binary=True if binary is None else binary)
        case "gmsh":
            codec = _resolve_lazy_codec("gmsh", "encode")
            return _checked_encoded_bytes(
                codec(mesh, binary=False if binary is None else binary), "gmsh"
            )
        case "vtkhdf" | "cgns" | "exodus":
            if binary is False:
                raise ValueError(
                    f"Native mesh profile {normalized!r} only supports binary encoding."
                )
            codec = _resolve_lazy_codec(normalized, "encode")
            return _checked_encoded_bytes(codec(mesh, binary=True), normalized)
        case _:
            codec = _resolve_lazy_codec(normalized, "encode")
            payload = codec(mesh) if binary is None else codec(mesh, binary=binary)
            return _checked_encoded_bytes(payload, normalized)


def read_native_mesh_file(
    path: str | Path,
    /,
    *,
    file_profile: str | None = None,
    trusted_root: str | Path | None = None,
    limits: ResourceLimits | None = None,
) -> NativeMeshData:
    """Read and decode one bounded mesh file using native codecs."""

    source_path = Path(path).expanduser().absolute()
    profile = resolve_mesh_file_profile(source_path, file_profile, direction="read")
    if profile.carrier != "single-file":
        raise ValueError("Native mesh file read requires a single-file profile.")
    root = source_path.parent if trusted_root is None else Path(trusted_root)
    resource = read_bounded_resource(
        source_path,
        trusted_root=root,
        limits=_DEFAULT_RESOURCE_LIMITS if limits is None else limits,
    )
    return decode_native_mesh_bytes(resource.data, profile.profile_id)


def write_native_mesh_file(
    path: str | Path,
    mesh: NativeMeshData,
    /,
    *,
    file_profile: str | None = None,
    binary: bool | None = None,
) -> Path:
    """Encode and atomically publish one mesh file using native codecs."""

    destination = Path(path).expanduser().absolute()
    profile = resolve_mesh_file_profile(destination, file_profile, direction="write")
    if profile.carrier != "single-file":
        raise ValueError("Native mesh file write requires a single-file profile.")
    payload = encode_native_mesh_bytes(mesh, profile.profile_id, binary=binary)
    publish_bytes(
        destination,
        payload,
        maximum_bytes=max(len(payload), 1),
        mode="atomic_replace",
    )
    return destination


__all__ = [
    "NativeCellBlock",
    "NativeMeshData",
    "PeriodicEntry",
    "decode_native_mesh_bytes",
    "encode_native_mesh_bytes",
    "read_native_mesh_file",
    "write_native_mesh_file",
]
