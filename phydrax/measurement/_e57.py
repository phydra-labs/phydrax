#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded native ASTM E2807 v1.0 E57 multi-scan point-product admission."""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import BinaryIO, Literal, NoReturn

import numpy as np

from .._document_resource import decode_xml_resource
from .._external_resource import bounded_resource_from_bytes, ResourceLimits
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._meshcore import (
    crc32c as _native_crc32c,
    e57_verify_pages as _native_e57_verify_pages,
    meshcore_available,
)
from .._physical import SpatialCoordinateContract
from ..geometry.analytic import RigidFrame
from ..interchange import AdapterLoss, AdapterReport, AdapterStatus
from ..qualification import open_reference_artifact, ReferenceArtifactManifest
from ..units import conversion_factor, METER, ONE
from ._asset import DataOrigin, DataStage, DerivationRecord, MeasurementAsset
from ._collection import (
    MeasurementCollection,
    MeasurementRole,
    MeasurementRoleAssignment,
)
from ._field import QuantityField, SamplingSemantics, SpatialSamplingKind
from ._quantity import QuantitySpec, ValueKind, ValueLayout
from ._support import PointSampleSupport
from .lidar import LidarPointProduct


_E57_SIGNATURE = b"ASTM-E57"
_E57_HEADER_BYTES = 48
_E57_SECTION_HEADER_BYTES = 32
_E57_MAX_PAGE_SIZE = 1_048_576
_E57_MAX_XML_BYTES = 64 * 1024 * 1024
_E57_PAGE_CACHE_LIMIT = 64
_E57_INT64_MIN = -(1 << 63)
_E57_INT64_MAX = (1 << 63) - 1
_E57_REQUIRED_COORDS = ("cartesianX", "cartesianY", "cartesianZ")
_E57_CONSUMED_FIELDS = frozenset(
    {
        "cartesianX",
        "cartesianY",
        "cartesianZ",
        "cartesianInvalidState",
        "intensity",
        "isIntensityInvalid",
        "colorRed",
        "colorGreen",
        "colorBlue",
        "isColorInvalid",
        "rowIndex",
        "columnIndex",
    }
)


def _build_crc32c_table() -> tuple[int, ...]:
    # Reflected Castagnoli polynomial (bit-reversal of 0x1EDC6F41).
    poly = 0x82F63B78
    table: list[int] = []
    for index in range(256):
        crc = index
        for _ in range(8):
            crc = (crc >> 1) ^ (poly if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def _crc32c_python(data: bytes | memoryview, /) -> int:
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _crc32c(data: bytes | memoryview, /) -> int:
    if meshcore_available():
        return _native_crc32c(data)
    return _crc32c_python(data)


def _read_exact(stream: BinaryIO, size: int, /) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Unexpected end of E57 stream.")
    return data


@dataclass(frozen=True, slots=True)
class _E57FileHeader:
    file_physical_length: int
    xml_physical_offset: int
    xml_logical_length: int
    page_size: int


@dataclass(frozen=True, slots=True)
class _E57FieldSpec:
    name: str
    kind: Literal["Float", "ScaledInteger", "Integer"]
    precision: Literal["single", "double"] = "double"
    minimum: int = _E57_INT64_MIN
    maximum: int = _E57_INT64_MAX
    scale: float = 1.0
    offset: float = 0.0
    bit_width: int = 64


@dataclass(frozen=True, slots=True)
class _E57ScanMeta:
    guid: str
    rotation: np.ndarray
    translation: np.ndarray
    points_file_offset: int
    record_count: int
    stream_fields: tuple[_E57FieldSpec, ...]


class _E57PagedReader:
    """Verified page-framed logical reader over an ASTM E2807 v1.0 stream."""

    def __init__(
        self, stream: BinaryIO, file_size: int, header: _E57FileHeader, /
    ) -> None:
        self._stream = stream
        self.file_size = file_size
        self.page_size = header.page_size
        self.logical_page_size = header.page_size - 4
        self.page_count = file_size // header.page_size
        self.total_logical_bytes = self.page_count * self.logical_page_size
        self._cache: dict[int, bytes] = {}
        # Verify page 0 checksum immediately so header bytes are authenticated.
        self._read_page(0)

    def _store_page(self, page_index: int, payload: bytes, /) -> None:
        if len(self._cache) >= _E57_PAGE_CACHE_LIMIT:
            self._cache.pop(next(iter(self._cache)))
        self._cache[page_index] = payload

    def _raise_page_crc_mismatch(self, page_index: int, page: memoryview, /) -> NoReturn:
        payload = page[: self.logical_page_size]
        expected_crc = struct.unpack_from(">I", page, self.logical_page_size)[0]
        actual_crc = _crc32c(payload)
        raise ValueError(
            f"E57 page {page_index} CRC-32C mismatch "
            f"(expected {expected_crc:#010x}, computed {actual_crc:#010x})."
        )

    def _read_page(self, page_index: int, /) -> bytes:
        cached = self._cache.get(page_index)
        if cached is not None:
            return cached
        if page_index < 0 or page_index >= self.page_count:
            raise ValueError(f"E57 page index {page_index} is out of bounds.")
        self._stream.seek(page_index * self.page_size)
        page = _read_exact(self._stream, self.page_size)
        if meshcore_available():
            if _native_e57_verify_pages(page, self.page_size) != -1:
                self._raise_page_crc_mismatch(page_index, memoryview(page))
            payload = page[: self.logical_page_size]
        else:
            payload = page[: self.logical_page_size]
            expected_crc = struct.unpack_from(">I", page, self.logical_page_size)[0]
            actual_crc = _crc32c_python(payload)
            if actual_crc != expected_crc:
                raise ValueError(
                    f"E57 page {page_index} CRC-32C mismatch "
                    f"(expected {expected_crc:#010x}, computed {actual_crc:#010x})."
                )
        self._store_page(page_index, payload)
        return payload

    def _read_page_run_native(self, start_page: int, page_count: int, /) -> memoryview:
        self._stream.seek(start_page * self.page_size)
        raw = _read_exact(self._stream, page_count * self.page_size)
        bad_local = _native_e57_verify_pages(raw, self.page_size)
        view = memoryview(raw)
        if bad_local != -1:
            bad_offset = bad_local * self.page_size
            self._raise_page_crc_mismatch(
                start_page + bad_local, view[bad_offset : bad_offset + self.page_size]
            )
        return view

    def physical_to_logical(self, physical_offset: int, /) -> int:
        if physical_offset < 0 or physical_offset >= self.file_size:
            raise ValueError(f"E57 physical offset {physical_offset} is out of bounds.")
        page_index, in_page = divmod(physical_offset, self.page_size)
        if in_page >= self.logical_page_size:
            raise ValueError(
                f"E57 physical offset {physical_offset} lands inside a page CRC trailer."
            )
        return page_index * self.logical_page_size + in_page

    def read_logical_span(self, logical_start: int, length: int, /) -> bytes:
        if (
            logical_start < 0
            or length < 0
            or logical_start + length > self.total_logical_bytes
        ):
            raise ValueError(
                f"E57 logical span [{logical_start}, {logical_start + length}) exceeds file bounds."
            )
        if length == 0:
            return b""
        first_page, first_offset = divmod(logical_start, self.logical_page_size)
        if first_offset + length <= self.logical_page_size:
            return self._read_page(first_page)[first_offset : first_offset + length]
        if meshcore_available():
            last_page = (logical_start + length - 1) // self.logical_page_size
            out = bytearray()
            page_index = first_page
            cursor = logical_start
            remaining = length
            while page_index <= last_page:
                cached = self._cache.get(page_index)
                if cached is not None:
                    in_page = cursor - page_index * self.logical_page_size
                    take = min(remaining, self.logical_page_size - in_page)
                    out.extend(cached[in_page : in_page + take])
                    cursor += take
                    remaining -= take
                    page_index += 1
                    continue
                run_end = page_index + 1
                while run_end <= last_page and run_end not in self._cache:
                    run_end += 1
                run_count = run_end - page_index
                run_view = self._read_page_run_native(page_index, run_count)
                for local_idx in range(run_count):
                    current_page = page_index + local_idx
                    page_offset = local_idx * self.page_size
                    payload = run_view[page_offset : page_offset + self.logical_page_size]
                    in_page = cursor - current_page * self.logical_page_size
                    take = min(remaining, self.logical_page_size - in_page)
                    out.extend(payload[in_page : in_page + take])
                    if run_count <= _E57_PAGE_CACHE_LIMIT:
                        self._store_page(current_page, bytes(payload))
                    cursor += take
                    remaining -= take
                page_index = run_end
            return bytes(out)
        out = bytearray()
        cursor = logical_start
        remaining = length
        while remaining > 0:
            page_index, in_page = divmod(cursor, self.logical_page_size)
            page = self._read_page(page_index)
            take = min(remaining, self.logical_page_size - in_page)
            out.extend(page[in_page : in_page + take])
            cursor += take
            remaining -= take
        return bytes(out)


def _read_e57_header(stream: BinaryIO, file_size: int, /) -> _E57FileHeader:
    if file_size < _E57_HEADER_BYTES:
        raise ValueError("E57 source is smaller than the 48-byte file header.")
    stream.seek(0)
    raw = _read_exact(stream, _E57_HEADER_BYTES)
    (
        signature,
        major,
        minor,
        physical_length,
        xml_physical_offset,
        xml_logical_length,
        page_size,
    ) = struct.unpack("<8sIIQQQQ", raw)
    if signature != _E57_SIGNATURE:
        raise ValueError(f"Invalid E57 signature {signature!r}; expected b'ASTM-E57'.")
    if major != 1 or minor != 0:
        raise ValueError(f"Unsupported E57 version {major}.{minor}; expected 1.0.")
    if physical_length != file_size:
        raise ValueError(
            f"E57 header filePhysicalLength ({physical_length}) disagrees with source size ({file_size})."
        )
    if page_size < 64 or page_size > _E57_MAX_PAGE_SIZE or page_size % 4 != 0:
        raise ValueError(f"Invalid E57 pageSize={page_size}.")
    if file_size % page_size != 0:
        raise ValueError(
            f"E57 physical file length ({file_size}) is not a multiple of pageSize ({page_size})."
        )
    if xml_logical_length < 1 or xml_logical_length > _E57_MAX_XML_BYTES:
        raise ValueError(
            f"E57 xmlLogicalLength={xml_logical_length} is outside bounded metadata limits."
        )
    return _E57FileHeader(
        file_physical_length=physical_length,
        xml_physical_offset=xml_physical_offset,
        xml_logical_length=xml_logical_length,
        page_size=page_size,
    )


def _local_name(tag: str, /) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_child(parent: ET.Element, name: str, /) -> ET.Element | None:
    for child in parent:
        if _local_name(child.tag) == name:
            return child
    return None


def _find_children(parent: ET.Element, name: str, /) -> list[ET.Element]:
    return [child for child in parent if _local_name(child.tag) == name]


def _parse_xml_float(element: ET.Element | None, default: float, /) -> float:
    if element is None or element.text is None or not element.text.strip():
        return default
    value = float(element.text.strip())
    if not math.isfinite(value):
        raise ValueError("E57 XML numeric field must be finite.")
    return value


def _parse_pose(scan_elem: ET.Element, /) -> tuple[np.ndarray, np.ndarray]:
    pose = _find_child(scan_elem, "pose")
    if pose is None:
        return np.eye(3, dtype=np.float64), np.zeros((3,), dtype=np.float64)
    rot_elem = _find_child(pose, "rotation")
    if rot_elem is None or len(rot_elem) == 0:
        rotation = np.eye(3, dtype=np.float64)
    else:
        w = _parse_xml_float(_find_child(rot_elem, "w"), 0.0)
        x = _parse_xml_float(_find_child(rot_elem, "x"), 0.0)
        y = _parse_xml_float(_find_child(rot_elem, "y"), 0.0)
        z = _parse_xml_float(_find_child(rot_elem, "z"), 0.0)
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if not math.isfinite(norm) or abs(norm - 1.0) > 1.0e-4:
            raise ValueError(f"E57 pose quaternion must have unit norm; got {norm:.6g}.")
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        rotation = np.array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )
    trans_elem = _find_child(pose, "translation")
    if trans_elem is None:
        translation = np.zeros((3,), dtype=np.float64)
    else:
        translation = np.array(
            [
                _parse_xml_float(_find_child(trans_elem, "x"), 0.0),
                _parse_xml_float(_find_child(trans_elem, "y"), 0.0),
                _parse_xml_float(_find_child(trans_elem, "z"), 0.0),
            ],
            dtype=np.float64,
        )
    return rotation, translation


def _parse_prototype_field(child: ET.Element, /) -> _E57FieldSpec:
    name = _local_name(child.tag)
    field_type = child.attrib.get("type")
    if field_type == "Float":
        precision = child.attrib.get("precision", "double")
        if precision == "single":
            return _E57FieldSpec(
                name=name, kind="Float", precision="single", bit_width=32
            )
        if precision == "double":
            return _E57FieldSpec(
                name=name, kind="Float", precision="double", bit_width=64
            )
        raise ValueError(
            f"Unsupported E57 Float precision {precision!r} for field {name!r}."
        )
    if field_type in {"Integer", "ScaledInteger"}:
        minimum = int(child.attrib.get("minimum", str(_E57_INT64_MIN)))
        maximum = int(child.attrib.get("maximum", str(_E57_INT64_MAX)))
        if not _E57_INT64_MIN <= minimum <= maximum <= _E57_INT64_MAX:
            raise ValueError(f"E57 field {name!r} has invalid signed int64 bounds.")
        bit_width = (maximum - minimum).bit_length()
        if field_type == "Integer":
            return _E57FieldSpec(
                name=name,
                kind="Integer",
                minimum=minimum,
                maximum=maximum,
                bit_width=bit_width,
            )
        scale = float(child.attrib.get("scale", "1.0"))
        offset = float(child.attrib.get("offset", "0.0"))
        if not math.isfinite(scale) or scale == 0.0 or not math.isfinite(offset):
            raise ValueError(
                f"E57 ScaledInteger field {name!r} has invalid scale or offset."
            )
        return _E57FieldSpec(
            name=name,
            kind="ScaledInteger",
            minimum=minimum,
            maximum=maximum,
            scale=scale,
            offset=offset,
            bit_width=bit_width,
        )
    raise ValueError(
        f"Unsupported E57 prototype field type {field_type!r} for field {name!r}."
    )


def _resolve_codecs(
    points_elem: ET.Element,
    prototype_fields: list[_E57FieldSpec],
    /,
) -> tuple[_E57FieldSpec, ...]:
    codecs_elem = _find_child(points_elem, "codecs")
    if codecs_elem is None:
        return tuple(prototype_fields)
    codec_children = _find_children(codecs_elem, "vectorChild")
    if not codec_children:
        return tuple(prototype_fields)
    by_name = {spec.name: spec for spec in prototype_fields}
    ordered: list[_E57FieldSpec] = []
    assigned: set[str] = set()
    for codec in codec_children:
        child_tags = {_local_name(sub.tag) for sub in codec}
        if (
            not child_tags <= {"inputs", "bitPackCodec"}
            or "bitPackCodec" not in child_tags
        ):
            unknown = sorted(child_tags - {"inputs", "bitPackCodec"})
            raise ValueError(
                f"Unsupported E57 codec configuration: {unknown or 'missing bitPackCodec'}."
            )
        inputs_elem = _find_child(codec, "inputs")
        if inputs_elem is None:
            raise ValueError("E57 codec entry is missing required <inputs>.")
        input_nodes = _find_children(inputs_elem, "vectorChild")
        if len(input_nodes) != 1 or input_nodes[0].text is None:
            raise ValueError(
                "E57 bitPackCodec entry must bind exactly one prototype field."
            )
        field_name = input_nodes[0].text.strip().lstrip("/")
        spec = by_name.get(field_name)
        if spec is None:
            raise ValueError(
                f"E57 codec references unknown prototype field {field_name!r}."
            )
        if field_name in assigned:
            raise ValueError(
                f"E57 codec assigns duplicate prototype field {field_name!r}."
            )
        ordered.append(spec)
        assigned.add(field_name)
    for spec in prototype_fields:
        if spec.name not in assigned:
            ordered.append(spec)
    return tuple(ordered)


def _parse_e57_scans(
    xml_bytes: bytes,
    maximum_points_per_scan: int,
    maximum_total_points: int,
    /,
) -> list[_E57ScanMeta]:
    resource = bounded_resource_from_bytes(
        xml_bytes,
        limits=ResourceLimits(_E57_MAX_XML_BYTES, 128, 2_000_000, 2_000_000, 0),
    )
    root = decode_xml_resource(resource).root
    if _local_name(root.tag) != "e57Root":
        raise ValueError(f"Expected <e57Root> element, got <{_local_name(root.tag)}>.")
    data3d = _find_child(root, "data3D")
    if data3d is None:
        raise ValueError("E57 XML metadata contains no <data3D> section.")
    scan_nodes = _find_children(data3d, "vectorChild")
    if not scan_nodes:
        raise ValueError("E57 <data3D> section contains no scans.")
    scans: list[_E57ScanMeta] = []
    scan_guids: set[str] = set()
    total_points = 0
    for scan_node in scan_nodes:
        guid_elem = _find_child(scan_node, "guid")
        if guid_elem is None or guid_elem.text is None or not guid_elem.text.strip():
            raise ValueError("E57 scan metadata is missing a non-empty <guid>.")
        guid = guid_elem.text.strip()
        if guid in scan_guids:
            raise ValueError("E57 scan GUIDs must be unique.")
        scan_guids.add(guid)
        rotation, translation = _parse_pose(scan_node)
        points_elem = _find_child(scan_node, "points")
        if points_elem is None or points_elem.attrib.get("type") != "CompressedVector":
            raise ValueError("E57 scan is missing a CompressedVector <points> element.")
        file_offset_raw = points_elem.attrib.get("fileOffset")
        record_count_raw = points_elem.attrib.get("recordCount")
        if file_offset_raw is None or record_count_raw is None:
            raise ValueError("E57 <points> lacks required fileOffset or recordCount.")
        points_file_offset = int(file_offset_raw)
        record_count = int(record_count_raw)
        if record_count < 1:
            raise ValueError("E57 scans must declare at least one point.")
        if record_count > maximum_points_per_scan:
            raise MemoryError("E57 scan exceeds maximum_points_per_scan.")
        total_points += record_count
        if total_points > maximum_total_points:
            raise MemoryError("E57 collection exceeds maximum_total_points.")
        proto_elem = _find_child(points_elem, "prototype")
        if proto_elem is None:
            raise ValueError("E57 <points> element lacks a <prototype>.")
        prototype_fields = [_parse_prototype_field(child) for child in proto_elem]
        field_names = {spec.name for spec in prototype_fields}
        if len(field_names) != len(prototype_fields):
            raise ValueError("E57 prototype contains duplicate field names.")
        for spec in prototype_fields:
            if (
                spec.name
                in {
                    "cartesianInvalidState",
                    "isIntensityInvalid",
                    "isColorInvalid",
                    "rowIndex",
                    "columnIndex",
                }
                and spec.kind != "Integer"
            ):
                raise ValueError(
                    f"E57 field {spec.name!r} requires an Integer prototype."
                )
        if any(name not in field_names for name in _E57_REQUIRED_COORDS):
            raise ValueError("E57 scan lacks Cartesian coordinates.")
        stream_fields = _resolve_codecs(points_elem, prototype_fields)
        scans.append(
            _E57ScanMeta(
                guid=guid,
                rotation=rotation,
                translation=translation,
                points_file_offset=points_file_offset,
                record_count=record_count,
                stream_fields=stream_fields,
            )
        )
    return scans


def _e57_stream_size(spec: _E57FieldSpec, count: int, /) -> int:
    if spec.bit_width == 0:
        return 0
    # The bitPack codec flushes the final register, not just the final byte.
    register_bits = max(8, 1 << (spec.bit_width - 1).bit_length())
    return ((count * spec.bit_width + register_bits - 1) // register_bits) * (
        register_bits // 8
    )


def _unpack_e57_data_packet(
    packet: bytes,
    stream_fields: tuple[_E57FieldSpec, ...],
    remaining: list[int],
    buffers: dict[str, bytearray],
    /,
) -> None:
    if len(packet) < 6:
        raise ValueError("E57 DataPacket is too small for bytestreamCount.")
    bytestream_count = struct.unpack_from("<H", packet, 4)[0]
    if bytestream_count == 0 and len(packet) == 8 and not any(packet[6:]):
        return  # legal header-only packet, including for all-constant records
    if bytestream_count != len(stream_fields):
        raise ValueError(
            f"E57 DataPacket bytestreamCount={bytestream_count} disagrees with prototype count {len(stream_fields)}."
        )
    table_end = 6 + 2 * bytestream_count
    if table_end > len(packet):
        raise ValueError("E57 DataPacket bytestream length table exceeds packet size.")
    lengths = struct.unpack_from(f"<{bytestream_count}H", packet, 6)
    payload_end = table_end + sum(lengths)
    if not 0 <= len(packet) - payload_end < 4 or any(packet[payload_end:]):
        raise ValueError("E57 DataPacket size or alignment padding is invalid.")
    pos = table_end
    view = memoryview(packet)
    for index, (spec, size) in enumerate(zip(stream_fields, lengths, strict=True)):
        remaining[index] -= size
        if remaining[index] < 0:
            raise ValueError(
                f"E57 bytestream for {spec.name!r} exceeds its declared size."
            )
        if size and spec.name in buffers:
            buffers[spec.name].extend(view[pos : pos + size])
        pos += size


def _gather_compressed_bytestreams(
    reader: _E57PagedReader,
    file_offset: int,
    scan: _E57ScanMeta,
    /,
) -> dict[str, bytearray]:
    section_start = reader.physical_to_logical(file_offset)
    header_bytes = reader.read_logical_span(section_start, _E57_SECTION_HEADER_BYTES)
    section_id, section_logical_length, data_physical_offset, _index_offset = (
        struct.unpack("<B7xQQQ", header_bytes)
    )
    if section_id != 1:
        raise ValueError(f"Expected E57 CompressedVector sectionId=1, got {section_id}.")
    if section_logical_length < _E57_SECTION_HEADER_BYTES:
        raise ValueError("E57 CompressedVector sectionLogicalLength is too small.")
    section_end = section_start + section_logical_length
    if section_end > reader.total_logical_bytes:
        raise ValueError("E57 CompressedVector section exceeds file logical length.")
    cursor = reader.physical_to_logical(data_physical_offset)
    if cursor < section_start + _E57_SECTION_HEADER_BYTES or cursor > section_end:
        raise ValueError("E57 dataPhysicalOffset lies outside its section.")
    remaining = [_e57_stream_size(spec, scan.record_count) for spec in scan.stream_fields]
    buffers = {
        spec.name: bytearray()
        for spec in scan.stream_fields
        if spec.name in _E57_CONSUMED_FIELDS
    }
    while cursor < section_end:
        if cursor + 4 > section_end:
            raise ValueError("E57 packet header is truncated at section boundary.")
        prefix = reader.read_logical_span(cursor, 4)
        packet_type, flags, length_minus_1 = struct.unpack("<BBH", prefix)
        packet_len = length_minus_1 + 1
        if packet_len < 4 or packet_len % 4 != 0 or cursor + packet_len > section_end:
            raise ValueError(
                f"Invalid E57 packet logical length {packet_len} at logical offset {cursor}."
            )
        if packet_type in (0, 2):
            cursor += packet_len
            continue
        if packet_type != 1:
            raise ValueError(f"Unsupported E57 packetType={packet_type}.")
        if flags != 0:
            raise ValueError(f"Unsupported E57 DataPacket flags={flags}.")
        packet = reader.read_logical_span(cursor, packet_len)
        _unpack_e57_data_packet(packet, scan.stream_fields, remaining, buffers)
        cursor += packet_len
    for spec, missing in zip(scan.stream_fields, remaining, strict=True):
        if missing:
            raise ValueError(f"E57 bytestream for {spec.name!r} is truncated.")
    return buffers


def _decode_bitpack_uint64(
    payload: bytearray, count: int, bit_width: int, /
) -> np.ndarray:
    needed_bytes = (count * bit_width + 7) // 8
    if bit_width == 8:
        return np.frombuffer(payload, dtype=np.uint8, count=count).astype(np.uint64)
    if bit_width == 16:
        return np.frombuffer(payload, dtype=np.dtype("<u2"), count=count).astype(
            np.uint64
        )
    if bit_width == 32:
        return np.frombuffer(payload, dtype=np.dtype("<u4"), count=count).astype(
            np.uint64
        )
    if bit_width == 64:
        return np.frombuffer(payload, dtype=np.dtype("<u8"), count=count).astype(
            np.uint64
        )
    padded = np.zeros((needed_bytes + 9,), dtype=np.uint8)
    padded[:needed_bytes] = np.frombuffer(payload, dtype=np.uint8, count=needed_bytes)
    bit_offsets = np.arange(count, dtype=np.uint64) * np.uint64(bit_width)
    byte_idx = (bit_offsets >> np.uint64(3)).astype(np.intp)
    bit_shift = bit_offsets & np.uint64(7)
    n_bytes = min(8, (bit_width + 14) // 8)
    word = padded[byte_idx].astype(np.uint64)
    for byte_offset in range(1, n_bytes):
        word |= padded[byte_idx + byte_offset].astype(np.uint64) << np.uint64(
            8 * byte_offset
        )
    shifted = word >> bit_shift
    if bit_width >= 58:
        high_byte = padded[byte_idx + 8].astype(np.uint64)
        nonzero_shift = bit_shift > np.uint64(0)
        high_shift = np.where(nonzero_shift, np.uint64(64) - bit_shift, np.uint64(0))
        shifted |= np.where(nonzero_shift, high_byte << high_shift, np.uint64(0))
    mask = (np.uint64(1) << np.uint64(bit_width)) - np.uint64(1)
    return shifted & mask


def _decode_e57_field(
    spec: _E57FieldSpec, payload: bytearray, count: int, /
) -> np.ndarray:
    if spec.kind == "Float":
        dtype = np.dtype("<f4") if spec.precision == "single" else np.dtype("<f8")
        return np.frombuffer(payload, dtype=dtype, count=count).astype(
            np.float64, copy=False
        )
    if spec.bit_width == 0:
        if spec.kind == "ScaledInteger":
            return np.full(
                count, spec.minimum * spec.scale + spec.offset, dtype=np.float64
            )
        return np.full(count, spec.minimum, dtype=np.int64)
    raw = _decode_bitpack_uint64(payload, count, spec.bit_width)
    span = spec.maximum - spec.minimum
    if np.any(raw > np.uint64(span)):
        raise ValueError(
            f"E57 field {spec.name!r} contains value exceeding declared maximum."
        )
    raw += np.uint64(spec.minimum & 0xFFFFFFFFFFFFFFFF)
    signed = raw.view(np.int64)
    if spec.kind == "ScaledInteger":
        return signed.astype(np.float64) * spec.scale + spec.offset
    return signed


@dataclass(frozen=True, slots=True)
class E57ScanRecord:
    scan_guid: str
    points: LidarPointProduct
    sensor_to_collection: RigidFrame
    row_indices: np.ndarray | None = None
    column_indices: np.ndarray | None = None
    image_asset_ids: tuple[str, ...] = ()
    scan_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.points, LidarPointProduct):
            raise TypeError("points must be LidarPointProduct.")
        if (
            not isinstance(self.sensor_to_collection, RigidFrame)
            or self.sensor_to_collection.dimension != 3
        ):
            raise TypeError(
                "sensor_to_collection must be a three-dimensional RigidFrame."
            )
        row = (
            None
            if self.row_indices is None
            else np.array(self.row_indices, dtype=np.int64, copy=True)
        )
        column = (
            None
            if self.column_indices is None
            else np.array(self.column_indices, dtype=np.int64, copy=True)
        )
        for value, name in ((row, "row_indices"), (column, "column_indices")):
            if value is not None and value.shape != self.points.support.sample_shape:
                raise ValueError(f"{name} must match the point sample shape.")
            if value is not None:
                value.setflags(write=False)
        images = tuple(str(value) for value in self.image_asset_ids)
        if any(not value for value in images) or len(images) != len(set(images)):
            raise ValueError("image_asset_ids must be nonempty and unique.")
        object.__setattr__(self, "row_indices", row)
        object.__setattr__(self, "column_indices", column)
        object.__setattr__(self, "image_asset_ids", images)
        object.__setattr__(
            self,
            "scan_id",
            canonical_fingerprint(
                {
                    "kind": "e57-scan-record",
                    "guid": self.scan_guid,
                    "points": self.points.point_product_id,
                    "rotation": np.asarray(self.sensor_to_collection.rotation).tolist(),
                    "translation": np.asarray(
                        self.sensor_to_collection.translation
                    ).tolist(),
                    "row": None if row is None else array_tree_fingerprint(row),
                    "column": None if column is None else array_tree_fingerprint(column),
                    "images": list(images),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class E57ScanCollection:
    measurement_collection: MeasurementCollection
    scans: tuple[E57ScanRecord, ...]
    adapter_report: AdapterReport
    collection_id: str = field(init=False)

    def __post_init__(self) -> None:
        scans = tuple(self.scans)
        if not scans or any(not isinstance(value, E57ScanRecord) for value in scans):
            raise TypeError("scans must contain at least one E57ScanRecord.")
        if len({value.scan_guid for value in scans}) != len(scans):
            raise ValueError("E57 scan GUIDs must be unique.")
        asset_ids = {value.asset_id for value in self.measurement_collection.assets}
        if any(
            any(image not in asset_ids for image in scan.image_asset_ids)
            for scan in scans
        ):
            raise ValueError(
                "Every embedded E57 image must belong to the measurement collection."
            )
        object.__setattr__(self, "scans", scans)
        object.__setattr__(
            self,
            "collection_id",
            canonical_fingerprint(
                {
                    "kind": "e57-scan-collection",
                    "measurement_collection": self.measurement_collection.content_id,
                    "scans": [value.scan_id for value in scans],
                    "report": self.adapter_report.report_id,
                }
            ),
        )


def _attribute(
    name: str, values: np.ndarray, support: PointSampleSupport, valid: np.ndarray
) -> QuantityField:
    return QuantityField(
        name,
        QuantitySpec(
            "e57",
            name,
            name,
            ONE,
            f"e57.{name}",
            support_association="point",
            reference_configuration="scanner-product",
        ),
        ValueLayout(ValueKind.REAL_SCALAR),
        support,
        SamplingSemantics(SpatialSamplingKind.POINT),
        values,
        valid,
    )


def _e57_valid_mask(raw: dict[str, np.ndarray], name: str, /) -> np.ndarray | None:
    if name not in raw:
        return None
    states = raw[name]
    if np.any((states < 0) | (states > 1)):
        raise ValueError(f"E57 {name} values must be 0 (valid) or 1 (invalid).")
    return states == 0


def _build_scan_record(
    scan_index: int,
    scan: _E57ScanMeta,
    raw: dict[str, np.ndarray],
    reference: ReferenceArtifactManifest,
    coordinate_contract: SpatialCoordinateContract,
    campaign_id: str,
    image_assets: tuple[MeasurementAsset, ...],
    /,
) -> E57ScanRecord:
    count = scan.record_count
    points = np.column_stack(
        tuple(np.asarray(raw[name], dtype=np.float64) for name in _E57_REQUIRED_COORDS)
    )
    factor = float(conversion_factor(METER, coordinate_contract.length_unit))
    if factor != 1.0:
        points *= factor
    active = _e57_valid_mask(raw, "cartesianInvalidState")
    identifiers = tuple(
        f"{campaign_id}.scan-{scan_index}.point-{index}" for index in range(count)
    )
    support = PointSampleSupport(
        points, identifiers, coordinate_contract, active_mask=active
    )
    attributes: list[QuantityField] = []
    point_valid = np.asarray(support.active_mask)
    if "intensity" in raw:
        intensity_valid = _e57_valid_mask(raw, "isIntensityInvalid")
        attributes.append(
            _attribute(
                f"{campaign_id}.scan-{scan_index}.intensity",
                np.asarray(raw["intensity"], dtype=np.float64),
                support,
                point_valid if intensity_valid is None else point_valid & intensity_valid,
            )
        )
    if all(name in raw for name in ("colorRed", "colorGreen", "colorBlue")):
        color_valid = _e57_valid_mask(raw, "isColorInvalid")
        color = np.stack(
            tuple(
                np.asarray(raw[name], dtype=np.float64)
                for name in ("colorRed", "colorGreen", "colorBlue")
            ),
            axis=-1,
        )
        attributes.append(
            QuantityField(
                f"{campaign_id}.scan-{scan_index}.color",
                QuantitySpec(
                    "e57",
                    "color",
                    "detector-color",
                    ONE,
                    "sensor.color",
                    support_association="point",
                ),
                ValueLayout(
                    ValueKind.VECTOR,
                    (3,),
                    ("red", "green", "blue"),
                    "detector-color-basis",
                ),
                support,
                SamplingSemantics(SpatialSamplingKind.POINT),
                color,
                point_valid if color_valid is None else point_valid & color_valid,
            )
        )
    row = None if "rowIndex" not in raw else np.asarray(raw["rowIndex"], dtype=np.int64)
    column = (
        None
        if "columnIndex" not in raw
        else np.asarray(raw["columnIndex"], dtype=np.int64)
    )
    report_id = canonical_fingerprint(
        {
            "kind": "e57-scan-import",
            "source": reference.manifest_id,
            "scan": scan_index,
        }
    )
    product = LidarPointProduct(
        support,
        tuple(attributes),
        DerivationRecord(
            DataOrigin.EXTERNAL,
            DataStage.DERIVED,
            transformation_id=report_id,
            adapter_report_ids=(report_id,),
        ),
        f"e57:{reference.manifest_id}:{scan_index}",
        (reference,),
    )
    return E57ScanRecord(
        scan.guid,
        product,
        RigidFrame(
            scan.rotation,
            scan.translation if factor == 1.0 else scan.translation * factor,
        ),
        row,
        column,
        tuple(value.asset_id for value in image_assets),
    )


class E57Provider:
    """Native ASTM E2807 v1.0 multi-scan point-product admission provider."""

    def read(
        self,
        path: str | Path,
        reference: ReferenceArtifactManifest,
        coordinate_contract: SpatialCoordinateContract,
        /,
        *,
        campaign_id: str,
        maximum_source_bytes: int = 4_000_000_000,
        maximum_points_per_scan: int = 20_000_000,
        maximum_total_points: int = 20_000_000,
        image_assets: tuple[MeasurementAsset, ...] = (),
    ) -> E57ScanCollection:
        for name, value in (
            ("maximum_source_bytes", maximum_source_bytes),
            ("maximum_points_per_scan", maximum_points_per_scan),
            ("maximum_total_points", maximum_total_points),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if reference.size_bytes > int(maximum_source_bytes):
            raise MemoryError("E57 source exceeds maximum_source_bytes.")
        reference.require_rights()
        source = Path(path).expanduser().absolute()
        with open_reference_artifact(source, reference) as resource:
            file_size = resource.manifest.size_bytes
            header = _read_e57_header(resource.stream, file_size)
            reader = _E57PagedReader(resource.stream, file_size, header)
            xml_start = reader.physical_to_logical(header.xml_physical_offset)
            xml_bytes = reader.read_logical_span(xml_start, header.xml_logical_length)
            scans = _parse_e57_scans(
                xml_bytes, int(maximum_points_per_scan), int(maximum_total_points)
            )
            records: list[E57ScanRecord] = []
            for scan_index, scan in enumerate(scans):
                streams = _gather_compressed_bytestreams(
                    reader, scan.points_file_offset, scan
                )
                decoded = {
                    spec.name: _decode_e57_field(
                        spec, streams[spec.name], scan.record_count
                    )
                    for spec in scan.stream_fields
                    if spec.name in streams
                }
                records.append(
                    _build_scan_record(
                        scan_index,
                        scan,
                        decoded,
                        reference,
                        coordinate_contract,
                        campaign_id,
                        image_assets,
                    )
                )
        losses: list[AdapterLoss] = []
        if not image_assets:
            losses.append(
                AdapterLoss(
                    "images2D",
                    "import",
                    "unsupported",
                    "Embedded E57 2D images are not decoded by this reader; none were claimed.",
                    changes_interpretation=False,
                    affected_capability_ids=("e57.embedded-images",),
                )
            )
        status = AdapterStatus.LOSSLESS if not losses else AdapterStatus.DECLARED_LOSS
        report = AdapterReport(
            status,
            "E57",
            "phydrax-e57-scan-collection",
            source_id=reference.manifest_id,
            target_id=campaign_id,
            coordinate_mapping=(
                "E57 scan-local Cartesian coordinates and pose translations in metres "
                "-> declared length unit; scan poses retained separately",
            ),
            preserved_fields=(
                "scan-guid",
                "pose",
                "invalid-state",
                "row-column",
                "intensity",
                "color",
            ),
            losses=tuple(losses),
            stage="e57-admission",
        )
        point_assets = tuple(
            _point_anchor(campaign_id, index, record, reference)
            for index, record in enumerate(records)
        )
        assets = point_assets + tuple(image_assets)
        roles = tuple(
            MeasurementRoleAssignment(value.asset_id, MeasurementRole.DERIVED_PRODUCT)
            for value in point_assets
        ) + tuple(
            MeasurementRoleAssignment(value.asset_id, MeasurementRole.REFERENCE)
            for value in image_assets
        )
        collection = MeasurementCollection(
            campaign_id,
            campaign_id,
            assets,
            roles,
        )
        return E57ScanCollection(collection, tuple(records), report)


def _point_anchor(
    campaign_id: str,
    scan_index: int,
    record: E57ScanRecord,
    reference: ReferenceArtifactManifest,
) -> MeasurementAsset:
    first = record.points
    support = first.support
    field = QuantityField(
        f"{campaign_id}.point-count",
        QuantitySpec("e57", "active-point", "active-point", ONE, "e57.active-point"),
        ValueLayout(ValueKind.COUNT),
        support,
        SamplingSemantics(SpatialSamplingKind.POINT),
        np.asarray(support.active_mask, dtype=np.int64),
        np.asarray(support.active_mask),
    )

    asset = MeasurementAsset.from_single_reference(
        f"{campaign_id}.scan-{scan_index}.anchor",
        field,
        reference,
        DerivationRecord(
            DataOrigin.EXTERNAL,
            DataStage.DERIVED,
            transformation_id=first.derivation.derivation_id,
        ),
    )
    return asset


__all__ = ["E57Provider", "E57ScanCollection", "E57ScanRecord"]
