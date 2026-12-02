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
_LAS_MAX_POINT_FORMATS = (1, 1, 3, 5, 10)
_LAS_READ_CHUNK_BYTES = 1024 * 1024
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
    point_data_end: int
    gps_time_basis: str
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
    extended_count: int,
    version_minor: int,
    point_format: int,
    legacy_count: int,
    /,
) -> int:
    if version_minor != 4:
        return legacy_count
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
    if point_format > _LAS_MAX_POINT_FORMATS[version_minor]:
        raise ValueError(
            f"LAS point format {point_format} is not defined in LAS 1.{version_minor}."
        )
    record_length = struct.unpack_from("<H", header, 105)[0]
    if record_length < min_record_length:
        raise ValueError(
            f"LAS PointDataRecordLength={record_length} is smaller than format {point_format} minimum {min_record_length}."
        )
    legacy_count = struct.unpack_from("<I", header, 107)[0]
    extension = _read_exact(stream, min_header_size - _LAS_BASE_HEADER_BYTES)
    if version_minor == 0:
        if offset_to_point_data < header_size + 2:
            raise ValueError("LAS 1.0 point data offset omits its start signature.")
        stream.seek(offset_to_point_data - 2)
        if _read_exact(stream, 2) != b"\xcc\xdd":
            raise ValueError("Invalid LAS 1.0 point data start signature.")
    point_data_end = file_size
    trailing_offsets: list[int] = []
    if version_minor >= 3:
        trailing_offsets.append(struct.unpack_from("<Q", extension)[0])
    if version_minor >= 4:
        trailing_offsets.append(struct.unpack_from("<Q", extension, 8)[0])
    for offset in trailing_offsets:
        if offset:
            if not offset_to_point_data <= offset <= file_size:
                raise ValueError(
                    "LAS trailing data offset lies outside the file payload."
                )
            point_data_end = min(point_data_end, offset)
    extended_count = (
        struct.unpack_from("<Q", extension, 20)[0] if version_minor == 4 else 0
    )
    global_encoding = struct.unpack_from("<H", header, 6)[0]
    if version_minor < 2:
        gps_time_basis = "legacy GPS time tag (time encoding unspecified)"
    elif global_encoding & 1:
        gps_time_basis = "adjusted standard GPS time (GPS seconds minus 1000000000)"
    else:
        gps_time_basis = "GPS week time (seconds within the GPS week)"
    sx, sy, sz, ox, oy, oz = struct.unpack_from("<6d", header, 131)
    if not all(math.isfinite(value) for value in (sx, sy, sz, ox, oy, oz)):
        raise ValueError("LAS scale factors and offsets must be finite.")
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError("LAS scale factors must be strictly positive.")
    point_count = _resolve_las_point_count(
        extended_count, version_minor, point_format, legacy_count
    )
    return _ParsedLasHeader(
        version_minor=version_minor,
        offset_to_point_data=offset_to_point_data,
        point_format=point_format,
        record_length=record_length,
        point_count=point_count,
        point_data_end=point_data_end,
        gps_time_basis=gps_time_basis,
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
    maximum_points: int,
    /,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    count = header.point_count
    if count < 1:
        raise ValueError("LAS source declares no points.")
    if count > maximum_points:
        raise MemoryError(
            f"LAS point count {count} exceeds bounded maximum_points={maximum_points}."
        )
    payload_bytes = count * header.record_length
    if header.offset_to_point_data + payload_bytes > header.point_data_end:
        raise ValueError("LAS point data is truncated relative to header point count.")
    stream.seek(header.offset_to_point_data)
    dtype = _las_record_dtype(header.point_format, header.record_length)
    sx, sy, sz = header.scales
    ox, oy, oz = header.offsets
    points = np.empty((count, 3), dtype=np.float64)
    extracted = {
        "intensity": np.empty(count, dtype=np.uint16),
        "return_number": np.empty(count, dtype=np.uint8),
        "number_of_returns": np.empty(count, dtype=np.uint8),
        "classification": np.empty(count, dtype=np.uint8),
    }
    if header.point_format in _LAS_GPS_TIME_FORMATS:
        extracted["gps_time"] = np.empty(count, dtype=np.float64)
    records_per_chunk = _LAS_READ_CHUNK_BYTES // header.record_length
    legacy = header.point_format <= 5
    return_bits = 3 if legacy else 4
    return_mask = (1 << return_bits) - 1
    classification_mask = 0x1F if legacy and header.version_minor != 0 else 0xFF
    for start in range(0, count, records_per_chunk):
        stop = min(count, start + records_per_chunk)
        raw = _read_exact(stream, (stop - start) * header.record_length)
        records = np.frombuffer(raw, dtype=dtype)
        for axis, (name, scale, offset) in enumerate(
            zip(("x", "y", "z"), (sx, sy, sz), (ox, oy, oz), strict=True)
        ):
            coords = points[start:stop, axis]
            np.multiply(records[name], scale, out=coords)
            coords += offset
        extracted["intensity"][start:stop] = records["intensity"]
        flags = records["flags" if legacy else "return_flags"]
        np.bitwise_and(flags, return_mask, out=extracted["return_number"][start:stop])
        n_returns = extracted["number_of_returns"][start:stop]
        np.right_shift(flags, return_bits, out=n_returns)
        np.bitwise_and(n_returns, return_mask, out=n_returns)
        np.bitwise_and(
            records["classification"],
            classification_mask,
            out=extracted["classification"][start:stop],
        )
        if "gps_time" in extracted:
            extracted["gps_time"][start:stop] = records["gps_time"]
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
            )
            + (
                (f"GPS time values are stored as {header.gps_time_basis}.",)
                if "gps_time" in extracted
                else ()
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
