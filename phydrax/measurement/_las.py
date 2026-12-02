#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded native uncompressed LAS 1.0–1.4 point-product admission."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .._physical import SpatialCoordinateContract
from ..interchange._report import (
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
)
from ..qualification import open_reference_artifact, ReferenceArtifactManifest
from ..typing import checked
from ..units import ONE, SECOND, UnitDefinition
from ._asset import DataOrigin, DataStage, DerivationRecord
from ._field import QuantityField, SamplingSemantics, SpatialSamplingKind
from ._quantity import QuantitySpec, ValueKind, ValueLayout
from ._support import PointSampleSupport
from .lidar import LidarPointProduct


_LAS_SIGNATURE = b"LASF"
_LAS_BASE_HEADER_BYTES = 227
_LAS14_HEADER_BYTES = 375
_LAS_MIN_HEADER_SIZES: dict[int, int] = {
    0: 227,
    1: 227,
    2: 227,
    3: 235,
    4: 375,
}
_LAS_MIN_RECORD_LENGTHS: dict[int, int] = {
    0: 20,
    1: 28,
    2: 26,
    3: 34,
    4: 57,
    5: 63,
    6: 30,
    7: 36,
    8: 38,
    9: 59,
    10: 67,
}
_LAS_GPS_TIME_FORMATS = frozenset({1, 3, 4, 5, 6, 7, 8, 9, 10})


@dataclass(frozen=True, slots=True)
class _ParsedLasHeader:
    version_minor: int
    offset_to_point_data: int
    point_format: int
    record_length: int
    point_count: int
    scales: tuple[float, float, float]
    offsets: tuple[float, float, float]


def _read_exact(stream: BinaryIO, size: int, /) -> bytes:
    chunks = bytearray()
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise ValueError("Unexpected end of LAS stream.")
        chunks.extend(chunk)
        remaining -= len(chunk)
    return bytes(chunks)


def _resolve_las_point_count(
    stream: BinaryIO,
    base_header: bytes,
    version_minor: int,
    point_format: int,
    legacy_count: int,
    /,
) -> int:
    if version_minor != 4:
        return legacy_count
    extended_header = base_header + _read_exact(
        stream, _LAS14_HEADER_BYTES - _LAS_BASE_HEADER_BYTES
    )
    extended_count = struct.unpack_from("<Q", extended_header, 247)[0]
    if legacy_count != 0 and extended_count != 0 and legacy_count != extended_count:
        raise ValueError(
            f"LAS 1.4 legacy point count ({legacy_count}) disagrees with extended point count ({extended_count})."
        )
    if point_format >= 6 and legacy_count != 0:
        raise ValueError(
            "LAS 1.4 point formats 6–10 require legacy point count to be zero."
        )
    return extended_count if extended_count != 0 else legacy_count


def _parse_las_header(stream: BinaryIO, file_size: int, /) -> _ParsedLasHeader:
    if file_size < _LAS_BASE_HEADER_BYTES:
        raise ValueError("LAS source is smaller than the 227-byte public header block.")
    stream.seek(0)
    header = _read_exact(stream, _LAS_BASE_HEADER_BYTES)
    if header[:4] != _LAS_SIGNATURE:
        raise ValueError(f"Invalid LAS file signature {header[:4]!r}; expected b'LASF'.")
    version_major = header[24]
    version_minor = header[25]
    if version_major != 1 or version_minor not in _LAS_MIN_HEADER_SIZES:
        raise ValueError(
            f"Unsupported LAS version {version_major}.{version_minor}; expected 1.0–1.4."
        )
    min_header_size = _LAS_MIN_HEADER_SIZES[version_minor]
    header_size, offset_to_point_data = struct.unpack_from("<HI", header, 94)
    if header_size < min_header_size or file_size < min_header_size:
        raise ValueError(
            f"LAS 1.{version_minor} header size {header_size} is smaller than minimum {min_header_size}."
        )
    if offset_to_point_data < header_size or offset_to_point_data > file_size:
        raise ValueError(
            f"Invalid LAS OffsetToPointData={offset_to_point_data} for header_size={header_size} and file_size={file_size}."
        )
    raw_format = header[104]
    if raw_format & 0xC0:
        raise ValueError(
            "Compressed LAZ files are not supported; supply an uncompressed LAS file."
        )
    point_format = raw_format & 0x3F
    min_record_length = _LAS_MIN_RECORD_LENGTHS.get(point_format)
    if min_record_length is None:
        raise ValueError(f"Unsupported LAS point data record format {point_format}.")
    if point_format >= 6 and version_minor < 4:
        raise ValueError(
            f"LAS point format {point_format} requires LAS 1.4, got LAS 1.{version_minor}."
        )
    record_length = struct.unpack_from("<H", header, 105)[0]
    if record_length < min_record_length:
        raise ValueError(
            f"LAS PointDataRecordLength={record_length} is smaller than format {point_format} minimum {min_record_length}."
        )
    legacy_count = struct.unpack_from("<I", header, 107)[0]
    sx, sy, sz, ox, oy, oz = struct.unpack_from("<6d", header, 131)
    if not all(math.isfinite(value) for value in (sx, sy, sz, ox, oy, oz)):
        raise ValueError("LAS scale factors and offsets must be finite.")
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError("LAS scale factors must be strictly positive.")
    point_count = _resolve_las_point_count(
        stream, header, version_minor, point_format, legacy_count
    )
    return _ParsedLasHeader(
        version_minor=version_minor,
        offset_to_point_data=offset_to_point_data,
        point_format=point_format,
        record_length=record_length,
        point_count=point_count,
        scales=(sx, sy, sz),
        offsets=(ox, oy, oz),
    )


def _las_record_dtype(point_format: int, record_length: int, /) -> np.dtype[Any]:
    if point_format <= 5:
        names = ["x", "y", "z", "intensity", "flags", "classification"]
        formats: list[np.dtype[Any]] = [
            np.dtype("<i4"),
            np.dtype("<i4"),
            np.dtype("<i4"),
            np.dtype("<u2"),
            np.dtype("u1"),
            np.dtype("u1"),
        ]
        offsets = [0, 4, 8, 12, 14, 15]
        if point_format in _LAS_GPS_TIME_FORMATS:
            names.append("gps_time")
            formats.append(np.dtype("<f8"))
            offsets.append(20)
    else:
        names = ["x", "y", "z", "intensity", "return_flags", "classification", "gps_time"]
        formats = [
            np.dtype("<i4"),
            np.dtype("<i4"),
            np.dtype("<i4"),
            np.dtype("<u2"),
            np.dtype("u1"),
            np.dtype("u1"),
            np.dtype("<f8"),
        ]
        offsets = [0, 4, 8, 12, 14, 16, 22]
    return np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": offsets,
            "itemsize": record_length,
        }
    )


def _read_las_records(
    stream: BinaryIO,
    header: _ParsedLasHeader,
    file_size: int,
    maximum_points: int,
    /,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    count = header.point_count
    if count < 1 or count > maximum_points:
        raise MemoryError(
            f"LAS point count {count} exceeds bounded maximum_points={maximum_points}."
        )
    payload_bytes = count * header.record_length
    if header.offset_to_point_data + payload_bytes > file_size:
        raise ValueError("LAS point data is truncated relative to header point count.")
    stream.seek(header.offset_to_point_data)
    raw = _read_exact(stream, payload_bytes)
    dtype = _las_record_dtype(header.point_format, header.record_length)
    records = np.frombuffer(raw, dtype=dtype, count=count)
    sx, sy, sz = header.scales
    ox, oy, oz = header.offsets
    points = np.column_stack(
        (
            records["x"].astype(np.float64) * sx + ox,
            records["y"].astype(np.float64) * sy + oy,
            records["z"].astype(np.float64) * sz + oz,
        )
    )
    intensity = np.array(records["intensity"], dtype=np.uint16, copy=True)
    if header.point_format <= 5:
        flags = records["flags"]
        return_number = np.array(flags & np.uint8(0x07), dtype=np.uint8, copy=True)
        number_of_returns = np.array(
            (flags >> np.uint8(3)) & np.uint8(0x07), dtype=np.uint8, copy=True
        )
        classification = np.array(
            records["classification"] & np.uint8(0x1F), dtype=np.uint8, copy=True
        )
    else:
        return_flags = records["return_flags"]
        return_number = np.array(return_flags & np.uint8(0x0F), dtype=np.uint8, copy=True)
        number_of_returns = np.array(
            (return_flags >> np.uint8(4)) & np.uint8(0x0F), dtype=np.uint8, copy=True
        )
        classification = np.array(records["classification"], dtype=np.uint8, copy=True)
    extracted: dict[str, np.ndarray] = {
        "intensity": intensity,
        "return_number": return_number,
        "number_of_returns": number_of_returns,
        "classification": classification,
    }
    if header.point_format in _LAS_GPS_TIME_FORMATS:
        extracted["gps_time"] = np.array(records["gps_time"], dtype=np.float64, copy=True)
    return points, extracted


def _quantity(name: str, kind: str, unit: UnitDefinition = ONE) -> QuantitySpec:
    return QuantitySpec(
        "lidar",
        name,
        kind,
        unit,
        f"lidar.{kind}",
        support_association="point",
        reference_configuration="sensor-product",
    )


def _field(
    field_id: str,
    values: np.ndarray,
    support: PointSampleSupport,
    quantity: QuantitySpec,
    kind: ValueKind,
) -> QuantityField:
    return QuantityField(
        field_id,
        quantity,
        ValueLayout(kind),
        support,
        SamplingSemantics(SpatialSamplingKind.POINT),
        values,
        np.asarray(support.active_mask),
    )


class LasPointProvider:
    """Read bounded uncompressed Cartesian LAS 1.0–1.4 point products natively."""

    @checked
    def read(
        self,
        path: str | Path,
        reference: ReferenceArtifactManifest,
        coordinate_contract: SpatialCoordinateContract,
        /,
        *,
        product_id: str,
        intended_use: str = "research",
        maximum_points: int = 10_000_000,
        maximum_source_bytes: int = 2_000_000_000,
    ) -> tuple[LidarPointProduct, AdapterReport]:
        if (
            isinstance(maximum_points, bool)
            or not isinstance(maximum_points, Integral)
            or maximum_points < 1
        ):
            raise ValueError("maximum_points must be a positive integer.")
        if (
            isinstance(maximum_source_bytes, bool)
            or not isinstance(maximum_source_bytes, Integral)
            or maximum_source_bytes < 1
        ):
            raise ValueError("maximum_source_bytes must be a positive integer.")
        if reference.size_bytes > int(maximum_source_bytes):
            raise MemoryError(
                "LAS source exceeds maximum_source_bytes before provider admission."
            )
        requested = {
            "research": {},
            "commercial": {"commercial_use": True},
            "training": {"training_use": True},
            "redistribution": {"redistribution": True},
            "export": {"export": True},
        }
        if intended_use not in requested:
            raise ValueError("Unsupported intended_use.")
        reference.require_rights(**requested[intended_use])
        source = Path(path).expanduser().absolute()
        with open_reference_artifact(source, reference) as resource:
            header = _parse_las_header(resource.stream, resource.manifest.size_bytes)
            points, extracted = _read_las_records(
                resource.stream,
                header,
                resource.manifest.size_bytes,
                int(maximum_points),
            )
        count = points.shape[0]
        identifiers = tuple(f"{product_id}.point.{index}" for index in range(count))
        support = PointSampleSupport(points, identifiers, coordinate_contract)
        attributes: list[QuantityField] = [
            _field(
                f"{product_id}.intensity",
                extracted["intensity"],
                support,
                _quantity("return-intensity", "detector-count"),
                ValueKind.COUNT,
            ),
            _field(
                f"{product_id}.return-number",
                extracted["return_number"],
                support,
                _quantity("return-number", "return-number"),
                ValueKind.COUNT,
            ),
            _field(
                f"{product_id}.return-count",
                extracted["number_of_returns"],
                support,
                _quantity("return-count", "return-count"),
                ValueKind.COUNT,
            ),
            _field(
                f"{product_id}.classification",
                extracted["classification"],
                support,
                _quantity("classification", "classification"),
                ValueKind.CATEGORICAL,
            ),
        ]
        if "gps_time" in extracted:
            attributes.append(
                _field(
                    f"{product_id}.gps-time",
                    extracted["gps_time"],
                    support,
                    _quantity("gps-time", "sample-time", SECOND),
                    ValueKind.REAL_SCALAR,
                )
            )
        loss = AdapterLoss(
            "acquisition.beam_geometry",
            "import",
            "unsupported",
            "LAS stores Cartesian point products and cannot recover authoritative emission rays or time-of-flight.",
            changes_interpretation=False,
            affected_capability_ids=("lidar.raw-ray-acquisition",),
        )
        report = AdapterReport(
            AdapterStatus.DECLARED_LOSS,
            "LAS",
            "phydrax-lidar-point-product",
            source_id=reference.manifest_id,
            target_id=support.support_id,
            coordinate_mapping=("scaled LAS XYZ -> declared point coordinate contract",),
            preserved_fields=tuple(field.quantity.name for field in attributes),
            assumptions=(
                "Declared coordinate contract matches the LAS scaled coordinate frame.",
            ),
            losses=(loss,),
            stage="lidar-point-admission",
        )
        derivation = DerivationRecord(
            DataOrigin.EXTERNAL,
            DataStage.DERIVED,
            transformation_id=report.report_id,
            adapter_report_ids=(report.report_id,),
        )
        product = LidarPointProduct(
            support,
            tuple(attributes),
            derivation,
            f"las:{reference.manifest_id}",
            (reference,),
        )
        return product, report


__all__ = ["LasPointProvider"]
