#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Native NIfTI-1/NIfTI-2 and FreeSurfer MGH/MGZ interchange with exact spatial contracts."""

from __future__ import annotations

import gzip
import math
import struct
import zlib
from dataclasses import dataclass
from hashlib import new as new_digest
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .._external_resource import read_bounded_resource, ResourceLimits
from .._physical import SpatialCoordinateContract
from .._publication import publish_bytes
from ..measurement import AcquisitionIdentity, DerivationRecord, SampleTimeAxis
from ..qualification import ReferenceArtifactManifest
from ..typing import checked
from ..units import METER, MICROMETER, MILLIMETER, MILLISECOND, SECOND
from ._asset import ImageFieldSpec
from ._core import (
    DeidentificationEvidence,
    ImageAxisConvention,
    ImageIndexAffine,
    MedicalImageAsset,
    VoxelReference,
)


_GZIP_MAGIC = b"\x1f\x8b"
_GZIP_CHUNK_BYTES = 65536
_NIFTI1_HEADER_BYTES = 348
_NIFTI2_HEADER_BYTES = 540
_NIFTI1_MAGIC = b"n+1\x00"
_NIFTI1_SPLIT_MAGIC = b"ni1\x00"
_NIFTI2_MAGIC = b"n+2\x00\r\n\x1a\n"
_NIFTI2_SPLIT_MAGIC = b"ni2\x00\r\n\x1a\n"
_MGH_HEADER_BYTES = 284

_LENGTH_UNITS = {"mm": MILLIMETER, "micron": MICROMETER, "meter": METER}
_TIME_UNITS = {"sec": SECOND, "msec": MILLISECOND}

_SPATIAL_UNIT_DECODE: dict[int, str] = {
    0: "unknown",
    1: "meter",
    2: "mm",
    3: "micron",
}
_TEMPORAL_UNIT_DECODE: dict[int, str] = {
    0: "unknown",
    8: "sec",
    16: "msec",
    24: "usec",
    32: "hz",
    40: "ppm",
    48: "rads",
}
_SPATIAL_UNIT_ENCODE: dict[str, int] = {
    METER.unit_id: 1,
    MILLIMETER.unit_id: 2,
    MICROMETER.unit_id: 3,
}
_TEMPORAL_UNIT_ENCODE: dict[str, int] = {
    SECOND.unit_id: 8,
    MILLISECOND.unit_id: 16,
}

# Standard NIfTI-1 / NIfTI-2 numeric and complex datatype codes:
# code -> (endian-relative numpy format suffix, expected bitpix, native dtype)
_NIFTI_DATATYPES: dict[int, tuple[str, int, np.dtype[Any]]] = {
    2: ("u1", 8, np.dtype(np.uint8)),
    4: ("i2", 16, np.dtype(np.int16)),
    8: ("i4", 32, np.dtype(np.int32)),
    16: ("f4", 32, np.dtype(np.float32)),
    32: ("c8", 64, np.dtype(np.complex64)),
    64: ("f8", 64, np.dtype(np.float64)),
    256: ("i1", 8, np.dtype(np.int8)),
    512: ("u2", 16, np.dtype(np.uint16)),
    768: ("u4", 32, np.dtype(np.uint32)),
    1024: ("i8", 64, np.dtype(np.int64)),
    1280: ("u8", 64, np.dtype(np.uint64)),
    1792: ("c16", 128, np.dtype(np.complex128)),
}
_DTYPE_TO_NIFTI: dict[np.dtype[Any], tuple[int, int, np.dtype[Any]]] = {
    native: (code, bitpix, np.dtype("<" + suffix))
    for code, (suffix, bitpix, native) in _NIFTI_DATATYPES.items()
}

# FreeSurfer MGH/MGZ big-endian data types.
_MGH_DATATYPES: dict[int, tuple[np.dtype[Any], np.dtype[Any]]] = {
    0: (np.dtype("u1"), np.dtype(np.uint8)),
    1: (np.dtype(">i4"), np.dtype(np.int32)),
    3: (np.dtype(">f4"), np.dtype(np.float32)),
    4: (np.dtype(">i2"), np.dtype(np.int16)),
}


class _BoundedGzipReader:
    """Two-stage bounded gzip reader supporting concatenated RFC 1952 members."""

    def __init__(self, payload: bytes, /) -> None:
        self._view = memoryview(payload)
        self._pos = 0
        self._pending = b""
        self._decompressor: Any = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._output = bytearray()
        self._done = False

    def _next_compressed_chunk(self) -> bytes:
        if self._pending:
            chunk = self._pending
            self._pending = b""
            return chunk
        if self._pos >= len(self._view):
            return b""
        end = min(self._pos + _GZIP_CHUNK_BYTES, len(self._view))
        chunk = bytes(self._view[self._pos : end])
        self._pos = end
        return chunk

    def _advance_member_if_eof(self) -> None:
        if not self._decompressor.eof:
            return
        tail = self._decompressor.unused_data
        while len(tail) < 2 and self._pos < len(self._view):
            tail += bytes(self._view[self._pos : self._pos + 1])
            self._pos += 1
        if not tail and self._pos >= len(self._view):
            self._done = True
            return
        if not tail.startswith(_GZIP_MAGIC):
            raise ValueError("Trailing non-gzip data after gzip image stream.")
        self._pending = tail
        self._decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)

    def read_prefix(self, target_bytes: int, limit_bytes: int, /) -> bytes:
        cap = min(target_bytes, limit_bytes + 1)
        while not self._done and len(self._output) < cap:
            chunk = self._next_compressed_chunk()
            if not chunk:
                if not self._decompressor.eof:
                    raise ValueError("Truncated gzip-compressed image stream.")
                self._done = True
                break
            remaining = cap - len(self._output)
            try:
                piece = self._decompressor.decompress(chunk, remaining)
            except zlib.error as error:
                raise ValueError("Corrupt gzip-compressed image stream.") from error
            self._output.extend(piece)
            if len(self._output) > limit_bytes:
                raise MemoryError("Decompressed image exceeds maximum_decoded_bytes.")
            if self._decompressor.unconsumed_tail:
                self._pending = self._decompressor.unconsumed_tail + self._pending
            self._advance_member_if_eof()
        return bytes(self._output)

    def read_all(self, limit_bytes: int, /) -> bytes:
        if len(self._output) > limit_bytes:
            raise MemoryError("Decompressed image exceeds maximum_decoded_bytes.")
        while not self._done:
            chunk = self._next_compressed_chunk()
            if not chunk:
                try:
                    flushed = self._decompressor.flush()
                except zlib.error as error:
                    raise ValueError("Corrupt gzip-compressed image stream.") from error
                self._output.extend(flushed)
                if len(self._output) > limit_bytes:
                    raise MemoryError("Decompressed image exceeds maximum_decoded_bytes.")
                if not self._decompressor.eof:
                    raise ValueError("Truncated gzip-compressed image stream.")
                self._done = True
                break
            allowance = limit_bytes - len(self._output) + 1
            try:
                piece = self._decompressor.decompress(chunk, allowance)
            except zlib.error as error:
                raise ValueError("Corrupt gzip-compressed image stream.") from error
            self._output.extend(piece)
            if len(self._output) > limit_bytes:
                raise MemoryError("Decompressed image exceeds maximum_decoded_bytes.")
            if self._decompressor.unconsumed_tail:
                self._pending = self._decompressor.unconsumed_tail + self._pending
            self._advance_member_if_eof()
        return bytes(self._output)


@dataclass(frozen=True, slots=True)
class _ParsedNiftiHeader:
    endian: Literal["<", ">"]
    header_size: int
    shape: tuple[int, ...]
    file_dtype: np.dtype[Any]
    native_dtype: np.dtype[Any]
    pixdim: tuple[float, ...]
    vox_offset: int
    scl_slope: float
    scl_inter: float
    spatial_unit: str
    temporal_unit: str
    qform_code: int
    sform_code: int
    quatern_bcd: tuple[float, float, float]
    qoffset: tuple[float, float, float]
    srows: tuple[
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
    ]
    voxel_count: int
    expected_bytes: int


@dataclass(frozen=True, slots=True)
class _ParsedMghHeader:
    width: int
    height: int
    depth: int
    nframes: int
    file_dtype: np.dtype[Any]
    native_dtype: np.dtype[Any]
    spacing: tuple[float, float, float]
    affine: np.ndarray
    voxel_count: int
    voxel_nbytes: int
    expected_bytes: int


@dataclass(frozen=True, slots=True)
class _DecodedImageVolume:
    values: np.ndarray
    qform: np.ndarray | None
    sform: np.ndarray | None
    spatial_unit: str
    temporal_unit: str
    zooms: tuple[float, ...]
    provider: str


def _parse_nifti_dtype(
    datatype: int,
    bitpix: int,
    endian: Literal["<", ">"],
    /,
) -> tuple[np.dtype[Any], np.dtype[Any]]:
    entry = _NIFTI_DATATYPES.get(datatype)
    if entry is None:
        raise ValueError(f"Unsupported NIfTI datatype code {datatype}.")
    suffix, expected_bitpix, native_dtype = entry
    if bitpix != expected_bitpix:
        raise ValueError(
            f"NIfTI bitpix={bitpix} disagrees with datatype={datatype} (expected {expected_bitpix})."
        )
    return np.dtype(endian + suffix), native_dtype


def _validate_nifti_dims(dims: tuple[int, ...], /) -> tuple[int, ...]:
    ndim = dims[0]
    if ndim < 1 or ndim > 7:
        raise ValueError(f"Invalid NIfTI dimension count dim[0]={ndim}.")
    shape = dims[1 : ndim + 1]
    if any(size < 1 for size in shape):
        raise ValueError(f"NIfTI dimensions must be positive; got {shape}.")
    return shape


def _decode_xyzt_units(xyzt_units: int, /) -> tuple[str, str]:
    spatial = _SPATIAL_UNIT_DECODE.get(xyzt_units & 0x07, "unknown")
    temporal = _TEMPORAL_UNIT_DECODE.get(xyzt_units & 0x38, "unknown")
    return spatial, temporal


def _parse_nifti1_header(
    header: bytes, endian: Literal["<", ">"], /
) -> _ParsedNiftiHeader:
    magic = header[344:348]
    if magic == _NIFTI1_SPLIT_MAGIC:
        raise ValueError(
            "Split NIfTI-1 .hdr/.img files ('ni1') are not supported; use single-file .nii."
        )
    if magic != _NIFTI1_MAGIC:
        raise ValueError(f"Invalid NIfTI-1 magic {magic!r}.")
    dims = struct.unpack_from(endian + "8h", header, 40)
    shape = _validate_nifti_dims(dims)
    datatype, bitpix = struct.unpack_from(endian + "2h", header, 70)
    file_dtype, native_dtype = _parse_nifti_dtype(datatype, bitpix, endian)
    pixdim = struct.unpack_from(endian + "8f", header, 76)
    vox_offset_raw, scl_slope, scl_inter = struct.unpack_from(endian + "3f", header, 108)
    if (
        not math.isfinite(vox_offset_raw)
        or vox_offset_raw < _NIFTI1_HEADER_BYTES
        or vox_offset_raw != math.floor(vox_offset_raw)
    ):
        raise ValueError(f"Invalid NIfTI-1 vox_offset={vox_offset_raw!r}.")
    vox_offset = int(vox_offset_raw)
    spatial_unit, temporal_unit = _decode_xyzt_units(header[123])
    qform_code, sform_code = struct.unpack_from(endian + "2h", header, 252)
    qb, qc, qd, qx, qy, qz = struct.unpack_from(endian + "6f", header, 256)
    sraw = struct.unpack_from(endian + "12f", header, 280)
    srows = (sraw[0:4], sraw[4:8], sraw[8:12])
    voxel_count = math.prod(shape)
    expected_bytes = vox_offset + voxel_count * file_dtype.itemsize
    return _ParsedNiftiHeader(
        endian=endian,
        header_size=_NIFTI1_HEADER_BYTES,
        shape=shape,
        file_dtype=file_dtype,
        native_dtype=native_dtype,
        pixdim=pixdim,
        vox_offset=vox_offset,
        scl_slope=scl_slope,
        scl_inter=scl_inter,
        spatial_unit=spatial_unit,
        temporal_unit=temporal_unit,
        qform_code=qform_code,
        sform_code=sform_code,
        quatern_bcd=(qb, qc, qd),
        qoffset=(qx, qy, qz),
        srows=srows,
        voxel_count=voxel_count,
        expected_bytes=expected_bytes,
    )


def _parse_nifti2_header(
    header: bytes, endian: Literal["<", ">"], /
) -> _ParsedNiftiHeader:
    if len(header) < _NIFTI2_HEADER_BYTES:
        raise ValueError("NIfTI-2 header is truncated.")
    magic = header[4:12]
    if magic == _NIFTI2_SPLIT_MAGIC:
        raise ValueError(
            "Split NIfTI-2 .hdr/.img files ('ni2') are not supported; use single-file .nii."
        )
    if magic != _NIFTI2_MAGIC:
        raise ValueError(f"Invalid NIfTI-2 magic {magic!r}.")
    datatype, bitpix = struct.unpack_from(endian + "2h", header, 12)
    file_dtype, native_dtype = _parse_nifti_dtype(datatype, bitpix, endian)
    dims = struct.unpack_from(endian + "8q", header, 16)
    shape = _validate_nifti_dims(dims)
    pixdim = struct.unpack_from(endian + "8d", header, 104)
    vox_offset = struct.unpack_from(endian + "q", header, 168)[0]
    if vox_offset < _NIFTI2_HEADER_BYTES:
        raise ValueError(f"Invalid NIfTI-2 vox_offset={vox_offset}.")
    scl_slope, scl_inter = struct.unpack_from(endian + "2d", header, 176)
    qform_code, sform_code = struct.unpack_from(endian + "2i", header, 344)
    qb, qc, qd, qx, qy, qz = struct.unpack_from(endian + "6d", header, 352)
    sraw = struct.unpack_from(endian + "12d", header, 400)
    srows = (sraw[0:4], sraw[4:8], sraw[8:12])
    xyzt_units = struct.unpack_from(endian + "i", header, 500)[0]
    spatial_unit, temporal_unit = _decode_xyzt_units(xyzt_units)
    voxel_count = math.prod(shape)
    expected_bytes = vox_offset + voxel_count * file_dtype.itemsize
    return _ParsedNiftiHeader(
        endian=endian,
        header_size=_NIFTI2_HEADER_BYTES,
        shape=shape,
        file_dtype=file_dtype,
        native_dtype=native_dtype,
        pixdim=pixdim,
        vox_offset=vox_offset,
        scl_slope=scl_slope,
        scl_inter=scl_inter,
        spatial_unit=spatial_unit,
        temporal_unit=temporal_unit,
        qform_code=qform_code,
        sform_code=sform_code,
        quatern_bcd=(qb, qc, qd),
        qoffset=(qx, qy, qz),
        srows=srows,
        voxel_count=voxel_count,
        expected_bytes=expected_bytes,
    )


def _parse_nifti_header(prefix: bytes, /) -> _ParsedNiftiHeader:
    if len(prefix) < _NIFTI1_HEADER_BYTES:
        raise ValueError("NIfTI source is smaller than the 348-byte NIfTI-1 header.")
    le_size = struct.unpack_from("<i", prefix, 0)[0]
    be_size = struct.unpack_from(">i", prefix, 0)[0]
    if le_size == _NIFTI1_HEADER_BYTES:
        return _parse_nifti1_header(prefix, "<")
    if be_size == _NIFTI1_HEADER_BYTES:
        return _parse_nifti1_header(prefix, ">")
    if le_size == _NIFTI2_HEADER_BYTES:
        return _parse_nifti2_header(prefix, "<")
    if be_size == _NIFTI2_HEADER_BYTES:
        return _parse_nifti2_header(prefix, ">")
    raise ValueError(
        f"Unrecognized NIfTI sizeof_hdr ({le_size} little-endian / {be_size} big-endian)."
    )


def _qform_from_header(header: _ParsedNiftiHeader, /) -> np.ndarray | None:
    if header.qform_code == 0:
        return None
    if header.qform_code < 0:
        raise ValueError(f"Invalid negative NIfTI qform_code={header.qform_code}.")
    b, c, d = header.quatern_bcd
    if not (math.isfinite(b) and math.isfinite(c) and math.isfinite(d)):
        raise ValueError("NIfTI qform quaternion contains non-finite values.")
    a_sq = 1.0 - (b * b + c * c + d * d)
    if a_sq < -1.0e-5:
        raise ValueError("NIfTI qform quaternion has squared norm exceeding 1.")
    a = math.sqrt(max(0.0, a_sq))
    rotation = np.array(
        [
            [
                a * a + b * b - c * c - d * d,
                2.0 * (b * c - a * d),
                2.0 * (b * d + a * c),
            ],
            [
                2.0 * (b * c + a * d),
                a * a + c * c - b * b - d * d,
                2.0 * (c * d - a * b),
            ],
            [
                2.0 * (b * d - a * c),
                2.0 * (c * d + a * b),
                a * a + d * d - b * b - c * c,
            ],
        ],
        dtype=np.float64,
    )
    qfac = -1.0 if header.pixdim[0] < 0.0 else 1.0
    scales = np.array(
        [header.pixdim[1], header.pixdim[2], header.pixdim[3] * qfac],
        dtype=np.float64,
    )
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation * scales[None, :]
    matrix[:3, 3] = np.array(header.qoffset, dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("qform is not a finite homogeneous affine.")
    return matrix


def _sform_from_header(header: _ParsedNiftiHeader, /) -> np.ndarray | None:
    if header.sform_code == 0:
        return None
    if header.sform_code < 0:
        raise ValueError(f"Invalid negative NIfTI sform_code={header.sform_code}.")
    matrix = np.eye(4, dtype=np.float64)
    matrix[0] = np.array(header.srows[0], dtype=np.float64)
    matrix[1] = np.array(header.srows[1], dtype=np.float64)
    matrix[2] = np.array(header.srows[2], dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("sform is not a finite homogeneous affine.")
    return matrix


def _apply_nifti_scaling(values: np.ndarray, slope: float, inter: float, /) -> np.ndarray:
    if not math.isfinite(slope) or slope == 0.0:
        return values
    if not math.isfinite(inter):
        raise ValueError("NIfTI scl_inter must be finite when scl_slope is active.")
    if slope == 1.0 and inter == 0.0:
        return values
    if np.issubdtype(values.dtype, np.complexfloating):
        return values.astype(np.complex128) * slope + inter
    return values.astype(np.float64) * slope + inter


def _decode_nifti_payload(
    payload: bytes,
    /,
    *,
    maximum_decoded_bytes: int,
    require_gzip: bool,
) -> _DecodedImageVolume:
    is_gzip = payload[:2] == _GZIP_MAGIC
    if require_gzip and not is_gzip:
        raise ValueError("Compressed NIfTI file lacks gzip header.")
    if is_gzip:
        reader = _BoundedGzipReader(payload)
        prefix = reader.read_prefix(_NIFTI2_HEADER_BYTES, maximum_decoded_bytes)
        header = _parse_nifti_header(prefix)
        if header.expected_bytes > maximum_decoded_bytes:
            raise MemoryError("Decompressed NIfTI image exceeds maximum_decoded_bytes.")
        raw = reader.read_all(maximum_decoded_bytes)
    else:
        header = _parse_nifti_header(payload[:_NIFTI2_HEADER_BYTES])
        if header.expected_bytes > maximum_decoded_bytes:
            raise MemoryError("NIfTI image exceeds maximum_decoded_bytes.")
        raw = payload
    if len(raw) < header.expected_bytes:
        raise ValueError(
            "NIfTI voxel payload is truncated relative to header dimensions."
        )
    values = (
        np.frombuffer(
            raw,
            dtype=header.file_dtype,
            count=header.voxel_count,
            offset=header.vox_offset,
        )
        .reshape(header.shape, order="F")
        .astype(header.native_dtype, copy=True)
    )
    values = _apply_nifti_scaling(values, header.scl_slope, header.scl_inter)
    qform = _qform_from_header(header)
    sform = _sform_from_header(header)
    if qform is None and sform is None:
        fallback = np.diag(
            np.array(
                [header.pixdim[1], header.pixdim[2], header.pixdim[3], 1.0],
                dtype=np.float64,
            )
        )
        if not np.all(np.isfinite(fallback)):
            raise ValueError("Image has no valid qform, sform, or fallback affine.")
        qform = fallback
    zooms = tuple(float(value) for value in header.pixdim[1 : len(header.shape) + 1])
    return _DecodedImageVolume(
        values=values,
        qform=qform,
        sform=sform,
        spatial_unit=header.spatial_unit,
        temporal_unit=header.temporal_unit,
        zooms=zooms,
        provider="native-nifti",
    )


def _parse_mgh_header(header: bytes, /) -> _ParsedMghHeader:
    if len(header) < _MGH_HEADER_BYTES:
        raise ValueError("MGH source is smaller than the 284-byte MGH header.")
    version, width, height, depth, nframes, mgh_type, _dof = struct.unpack_from(
        ">7i", header, 0
    )
    if version != 1:
        raise ValueError(f"Unsupported MGH version {version}; expected 1.")
    if width < 1 or height < 1 or depth < 1 or nframes < 1:
        raise ValueError(
            f"MGH dimensions must be positive; got {(width, height, depth, nframes)}."
        )
    dtype_entry = _MGH_DATATYPES.get(mgh_type)
    if dtype_entry is None:
        raise ValueError(f"Unsupported MGH data type code {mgh_type}.")
    file_dtype, native_dtype = dtype_entry
    good_ras_flag = struct.unpack_from(">h", header, 28)[0]
    if good_ras_flag != 0:
        spacing_raw = struct.unpack_from(">3f", header, 30)
        mdc_raw = struct.unpack_from(">9f", header, 42)
        pxyz_raw = struct.unpack_from(">3f", header, 78)
        spacing_arr = np.array(spacing_raw, dtype=np.float64)
        mdc = np.array(mdc_raw, dtype=np.float64).reshape((3, 3), order="F")
        pxyz_c = np.array(pxyz_raw, dtype=np.float64)
        if (
            not np.all(np.isfinite(spacing_arr))
            or np.any(spacing_arr <= 0.0)
            or not np.all(np.isfinite(mdc))
            or not np.all(np.isfinite(pxyz_c))
        ):
            raise ValueError("MGH RAS geometry header contains invalid values.")
    else:
        spacing_arr = np.ones((3,), dtype=np.float64)
        mdc = np.array(
            [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        pxyz_c = np.zeros((3,), dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = mdc @ np.diag(spacing_arr)
    center = np.array([width / 2.0, height / 2.0, depth / 2.0], dtype=np.float64)
    affine[:3, 3] = pxyz_c - affine[:3, :3] @ center
    voxel_count = width * height * depth * nframes
    voxel_nbytes = voxel_count * file_dtype.itemsize
    expected_bytes = _MGH_HEADER_BYTES + voxel_nbytes
    return _ParsedMghHeader(
        width=width,
        height=height,
        depth=depth,
        nframes=nframes,
        file_dtype=file_dtype,
        native_dtype=native_dtype,
        spacing=(float(spacing_arr[0]), float(spacing_arr[1]), float(spacing_arr[2])),
        affine=affine,
        voxel_count=voxel_count,
        voxel_nbytes=voxel_nbytes,
        expected_bytes=expected_bytes,
    )


def _decode_mgh_payload(
    payload: bytes,
    /,
    *,
    maximum_decoded_bytes: int,
    require_gzip: bool,
    has_time_axis: bool,
) -> _DecodedImageVolume:
    is_gzip = payload[:2] == _GZIP_MAGIC
    if require_gzip and not is_gzip:
        raise ValueError("Compressed MGZ file lacks gzip header.")
    if is_gzip:
        reader = _BoundedGzipReader(payload)
        prefix = reader.read_prefix(_MGH_HEADER_BYTES, maximum_decoded_bytes)
        header = _parse_mgh_header(prefix)
        if header.expected_bytes > maximum_decoded_bytes:
            raise MemoryError("Decompressed MGZ image exceeds maximum_decoded_bytes.")
        raw = reader.read_all(maximum_decoded_bytes)
    else:
        header = _parse_mgh_header(payload[:_MGH_HEADER_BYTES])
        if header.expected_bytes > maximum_decoded_bytes:
            raise MemoryError("MGH image exceeds maximum_decoded_bytes.")
        raw = payload
    if len(raw) < header.expected_bytes:
        raise ValueError("MGH voxel payload is truncated relative to header dimensions.")
    shape: tuple[int, ...] = (
        (header.width, header.height, header.depth)
        if header.nframes == 1 and not has_time_axis
        else (header.width, header.height, header.depth, header.nframes)
    )
    values = (
        np.frombuffer(
            raw,
            dtype=header.file_dtype,
            count=header.voxel_count,
            offset=_MGH_HEADER_BYTES,
        )
        .reshape(shape, order="F")
        .astype(header.native_dtype, copy=True)
    )
    temporal_unit = "unknown"
    zooms: tuple[float, ...] = header.spacing
    footer_offset = header.expected_bytes
    if len(raw) >= footer_offset + 4:
        tr_ms = float(struct.unpack_from(">f", raw, footer_offset)[0])
        if math.isfinite(tr_ms) and tr_ms > 0.0:
            temporal_unit = "msec"
            zooms = header.spacing + (tr_ms,)
    return _DecodedImageVolume(
        values=values,
        qform=header.affine,
        sform=None,
        spatial_unit="mm",
        temporal_unit=temporal_unit,
        zooms=zooms,
        provider="native-mgz",
    )


def _rotation_to_quaternion_shepperd(
    rotation: np.ndarray, /
) -> tuple[float, float, float]:
    """Extract canonical NIfTI (b, c, d) unit quaternion with a >= 0 via Shepperd's method."""
    r00 = float(rotation[0, 0])
    r11 = float(rotation[1, 1])
    r22 = float(rotation[2, 2])
    trace = r00 + r11 + r22
    if trace >= r00 and trace >= r11 and trace >= r22:
        a = 0.5 * math.sqrt(max(0.0, 1.0 + trace))
        s = 4.0 * a
        b = (float(rotation[2, 1]) - float(rotation[1, 2])) / s
        c = (float(rotation[0, 2]) - float(rotation[2, 0])) / s
        d = (float(rotation[1, 0]) - float(rotation[0, 1])) / s
    elif r00 >= r11 and r00 >= r22:
        b = 0.5 * math.sqrt(max(0.0, 1.0 + r00 - r11 - r22))
        s = 4.0 * b
        a = (float(rotation[2, 1]) - float(rotation[1, 2])) / s
        c = (float(rotation[0, 1]) + float(rotation[1, 0])) / s
        d = (float(rotation[0, 2]) + float(rotation[2, 0])) / s
    elif r11 >= r22:
        c = 0.5 * math.sqrt(max(0.0, 1.0 + r11 - r00 - r22))
        s = 4.0 * c
        a = (float(rotation[0, 2]) - float(rotation[2, 0])) / s
        b = (float(rotation[0, 1]) + float(rotation[1, 0])) / s
        d = (float(rotation[1, 2]) + float(rotation[2, 1])) / s
    else:
        d = 0.5 * math.sqrt(max(0.0, 1.0 + r22 - r00 - r11))
        s = 4.0 * d
        a = (float(rotation[1, 0]) - float(rotation[0, 1])) / s
        b = (float(rotation[0, 2]) + float(rotation[2, 0])) / s
        c = (float(rotation[1, 2]) + float(rotation[2, 1])) / s
    norm = math.sqrt(a * a + b * b + c * c + d * d)
    a, b, c, d = a / norm, b / norm, c / norm, d / norm
    if a < 0.0:
        b, c, d = -b, -c, -d
    return b, c, d


def _decompose_nifti_qform(
    matrix: np.ndarray, /
) -> tuple[int, float, tuple[float, float, float], tuple[float, float, float]]:
    """Compute NIfTI qform parameters via polar SVD + Shepperd with shear guard."""
    linear = np.asarray(matrix[:3, :3], dtype=np.float64)
    qfac = -1.0 if float(np.linalg.det(linear)) < 0.0 else 1.0
    oriented = linear.copy()
    if qfac < 0.0:
        oriented[:, 2] *= -1.0
    scales = np.linalg.norm(oriented, axis=0)
    normalized = oriented / scales[None, :]
    left, _, right_t = np.linalg.svd(normalized)
    rotation = left @ right_t
    if float(np.linalg.det(rotation)) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_t
    signed_scales = np.array(
        [float(scales[0]), float(scales[1]), float(scales[2]) * qfac],
        dtype=np.float64,
    )
    reconstructed = rotation @ np.diag(signed_scales)
    shear_error = float(np.max(np.abs(reconstructed - linear)))
    scales_tuple = (float(scales[0]), float(scales[1]), float(scales[2]))
    if shear_error > 1.0e-4:
        return 0, 1.0, scales_tuple, (0.0, 0.0, 0.0)
    quatern_bcd = _rotation_to_quaternion_shepperd(rotation)
    return 1, qfac, scales_tuple, quatern_bcd


def _encode_nifti1_bytes(
    values: np.ndarray,
    affine_matrix: np.ndarray,
    *,
    spatial_code: int,
    temporal_code: int,
    temporal_interval: float | None,
) -> bytes:
    if values.ndim < 1 or values.ndim > 7:
        raise ValueError(f"NIfTI-1 supports 1D to 7D arrays; got {values.ndim}D.")
    native_dtype = np.dtype(values.dtype).newbyteorder("=")
    nifti_type = _DTYPE_TO_NIFTI.get(native_dtype)
    if nifti_type is None:
        raise ValueError(f"Unsupported NIfTI-1 voxel dtype {values.dtype}.")
    datatype_code, bitpix, file_dtype = nifti_type
    qform_code, qfac, spatial_zooms, quatern_bcd = _decompose_nifti_qform(affine_matrix)
    dims = [values.ndim, *values.shape] + [1] * (7 - values.ndim)
    pixdim = [
        qfac,
        spatial_zooms[0],
        spatial_zooms[1],
        spatial_zooms[2],
        1.0 if temporal_interval is None else float(temporal_interval),
        1.0,
        1.0,
        1.0,
    ]
    header = bytearray(_NIFTI1_HEADER_BYTES + 4)
    struct.pack_into("<i", header, 0, _NIFTI1_HEADER_BYTES)
    struct.pack_into("<8h", header, 40, *dims)
    struct.pack_into("<2h", header, 70, datatype_code, bitpix)
    struct.pack_into("<8f", header, 76, *pixdim)
    struct.pack_into("<3f", header, 108, float(_NIFTI1_HEADER_BYTES + 4), 1.0, 0.0)
    header[123] = spatial_code | temporal_code
    struct.pack_into("<2h", header, 252, qform_code, 1)
    qoffset = (
        (
            float(affine_matrix[0, 3]),
            float(affine_matrix[1, 3]),
            float(affine_matrix[2, 3]),
        )
        if qform_code != 0
        else (0.0, 0.0, 0.0)
    )
    struct.pack_into("<6f", header, 256, *quatern_bcd, *qoffset)
    struct.pack_into(
        "<12f",
        header,
        280,
        *(float(v) for v in affine_matrix[0]),
        *(float(v) for v in affine_matrix[1]),
        *(float(v) for v in affine_matrix[2]),
    )
    header[344:348] = _NIFTI1_MAGIC
    voxels = np.asfortranarray(values).astype(file_dtype, copy=False).tobytes(order="F")
    return bytes(header) + voxels


def _require_use(reference: ReferenceArtifactManifest, intended_use: str, /) -> None:
    requested = {
        "research": {},
        "commercial": {"commercial_use": True},
        "training": {"training_use": True},
        "redistribution": {"redistribution": True},
        "export": {"export": True},
    }
    if intended_use not in requested:
        raise ValueError(
            "intended_use must be research, commercial, training, redistribution, or export."
        )
    reference.require_rights(**requested[intended_use])


def _verify_reference(
    payload: bytes,
    reference: ReferenceArtifactManifest,
    /,
) -> None:
    if len(payload) != reference.size_bytes:
        raise ValueError("Image source size does not match its reference manifest.")
    digest = new_digest(reference.checksum_algorithm, payload).hexdigest()
    if digest != reference.checksum:
        raise ValueError("Image source checksum does not match its reference manifest.")


def _collect_nifti_export_losses(asset: MedicalImageAsset, /) -> tuple[str, ...]:
    losses = ["references", "derivation", "deidentification"]
    if not np.all(asset.valid_mask):
        losses.append("valid_mask")
    if asset.uncertainty is not None:
        losses.append("uncertainty")
    if asset.quality_flags:
        losses.append("quality_flags")
    if asset.acquisition is not None:
        losses.append("acquisition")
    if asset.metadata:
        losses.append("metadata")
    return tuple(losses)


def _resolve_nifti_export_timing(
    asset: MedicalImageAsset, values: np.ndarray, /
) -> tuple[int, float | None]:
    if asset.time_axis is None:
        return 0, None
    if not asset.time_axis.is_uniform:
        raise ValueError("NIfTI export requires a uniform image time axis.")
    resolved_time = _TEMPORAL_UNIT_ENCODE.get(asset.time_axis.time_unit.unit_id)
    if resolved_time is None:
        raise ValueError("NIfTI export supports second or millisecond time axes.")
    if asset.time_axis.sample_count <= 1:
        return resolved_time, None
    interval = asset.time_axis.interval_in(asset.time_axis.time_unit)
    if interval is None:
        raise RuntimeError("Uniform time axis has no interval.")
    if values.ndim < 4:
        raise ValueError("Timed NIfTI values require a fourth sample axis.")
    return resolved_time, float(interval)


@dataclass(frozen=True, slots=True)
class NiftiExportResult:
    """Published NIfTI path and every governed semantic not represented by NIfTI."""

    path: Path
    lost_semantics: tuple[str, ...]


class NiftiImageProvider:
    """Native NIfTI-1/NIfTI-2 and FreeSurfer MGH/MGZ interchange provider."""

    def read(
        self,
        path: str | Path,
        spec: ImageFieldSpec,
        deidentification: DeidentificationEvidence,
        reference: ReferenceArtifactManifest,
        derivation: DerivationRecord,
        /,
        *,
        asset_id: str,
        modality: str,
        reference_frame: str,
        intended_use: str = "research",
        valid_mask: np.ndarray | None = None,
        time_axis: SampleTimeAxis | None = None,
        acquisition: AcquisitionIdentity | None = None,
        conflict_tolerance: float = 1.0e-5,
        trusted_root: str | Path | None = None,
        maximum_decoded_bytes: int = 4 * 1024 * 1024 * 1024,
    ) -> MedicalImageAsset:
        if isinstance(maximum_decoded_bytes, bool) or not isinstance(
            maximum_decoded_bytes, Integral
        ):
            raise TypeError("maximum_decoded_bytes must be an integer.")
        if maximum_decoded_bytes < 1:
            raise ValueError("maximum_decoded_bytes must be positive.")
        _require_use(reference, intended_use)
        source = Path(path).expanduser().absolute()
        root = source.parent if trusted_root is None else Path(trusted_root)
        resource = read_bounded_resource(
            source,
            trusted_root=root,
            limits=ResourceLimits(reference.size_bytes, 64, 1, 0, 0),
        )
        _verify_reference(resource.data, reference)
        lower_name = source.name.lower()
        decoded_limit = int(maximum_decoded_bytes)
        if lower_name.endswith(".nii.gz") or lower_name.endswith(".nii"):
            decoded = _decode_nifti_payload(
                resource.data,
                maximum_decoded_bytes=decoded_limit,
                require_gzip=lower_name.endswith(".nii.gz"),
            )
        elif lower_name.endswith(".mgz") or lower_name.endswith(".mgh"):
            decoded = _decode_mgh_payload(
                resource.data,
                maximum_decoded_bytes=decoded_limit,
                require_gzip=lower_name.endswith(".mgz"),
                has_time_axis=time_axis is not None,
            )
        else:
            raise ValueError(
                f"Unsupported medical image suffix for {source.name!r}; "
                "expected .nii, .nii.gz, .mgh, or .mgz."
            )
        if decoded.spatial_unit not in _LENGTH_UNITS:
            raise ValueError(f"Unsupported image spatial unit {decoded.spatial_unit!r}.")
        contract = SpatialCoordinateContract(
            _LENGTH_UNITS[decoded.spatial_unit],
            coordinate_system="cartesian-ras",
            reference_frame=reference_frame,
        )
        affine = ImageIndexAffine.from_qform_sform(
            qform=decoded.qform,
            sform=decoded.sform,
            source_frame_id=f"{asset_id}:voxel-index",
            coordinate_contract=contract,
            axis_convention=ImageAxisConvention.RAS,
            voxel_reference=VoxelReference.CENTER,
            conflict_tolerance=conflict_tolerance,
        )
        if time_axis is not None and time_axis.sample_count > 1:
            if decoded.temporal_unit not in _TIME_UNITS:
                raise ValueError(
                    f"Unsupported image temporal unit {decoded.temporal_unit!r}."
                )
            header_time_unit = _TIME_UNITS[decoded.temporal_unit]
            interval = time_axis.interval_in(header_time_unit)
            if (
                interval is None
                or len(decoded.zooms) < 4
                or not np.isclose(decoded.zooms[3], interval, rtol=1.0e-8, atol=0.0)
            ):
                raise ValueError(
                    "Image header timing and supplied SampleTimeAxis disagree."
                )
        return MedicalImageAsset(
            asset_id,
            modality,
            decoded.values,
            affine,
            spec,
            deidentification,
            (reference,),
            derivation,
            time_axis=time_axis,
            valid_mask=valid_mask,
            acquisition=acquisition,
            metadata={"provider": decoded.provider},
            intended_use=intended_use,
        )

    @checked
    def write(
        self,
        asset: MedicalImageAsset,
        path: str | Path,
        /,
        *,
        maximum_file_bytes: int = 4 * 1024 * 1024 * 1024,
        allow_semantic_loss: bool = False,
    ) -> NiftiExportResult:
        for reference in asset.references:
            reference.require_rights(export=True)
        lost_semantics = _collect_nifti_export_losses(asset)
        if not isinstance(allow_semantic_loss, bool):
            raise TypeError("allow_semantic_loss must be boolean.")
        if lost_semantics and not allow_semantic_loss:
            raise ValueError(
                "NIfTI cannot represent governed image semantics; "
                "set allow_semantic_loss=True and retain the returned loss report."
            )
        target = Path(path).resolve()
        if target.suffix not in (".nii", ".gz") or (
            target.suffix == ".gz" and not target.name.endswith(".nii.gz")
        ):
            raise ValueError("NIfTI export path must end in .nii or .nii.gz.")
        affine = asset.spatial_affine.to_convention(ImageAxisConvention.RAS)
        spatial_code = _SPATIAL_UNIT_ENCODE.get(
            affine.coordinate_contract.length_unit.unit_id
        )
        if spatial_code is None:
            raise ValueError(
                "NIfTI export supports meter, millimeter, or micrometer length units."
            )
        values = np.asarray(asset.values)
        temporal_code, temporal_interval = _resolve_nifti_export_timing(asset, values)
        affine_matrix = np.asarray(affine.matrix, dtype=np.float64)
        raw_bytes = _encode_nifti1_bytes(
            values,
            affine_matrix,
            spatial_code=spatial_code,
            temporal_code=temporal_code,
            temporal_interval=temporal_interval,
        )
        compressed = target.name.endswith(".nii.gz")
        payload = gzip.compress(raw_bytes, mtime=0) if compressed else raw_bytes
        restored = _decode_nifti_payload(
            payload,
            maximum_decoded_bytes=max(len(raw_bytes), int(maximum_file_bytes)),
            require_gzip=compressed,
        )
        if not np.array_equal(restored.values, values):
            raise RuntimeError("NIfTI export did not preserve image values.")
        restored_affine = ImageIndexAffine.from_qform_sform(
            qform=restored.qform,
            sform=restored.sform,
            source_frame_id=affine.source_frame_id,
            coordinate_contract=affine.coordinate_contract,
            axis_convention=ImageAxisConvention.RAS,
            voxel_reference=VoxelReference.CENTER,
        )
        if not np.allclose(restored_affine.matrix, affine_matrix):
            raise RuntimeError("NIfTI export did not preserve the spatial affine.")
        publish_bytes(
            target,
            payload,
            maximum_bytes=maximum_file_bytes,
            mode="atomic_replace",
        )
        return NiftiExportResult(target, lost_semantics)


__all__ = ["NiftiExportResult", "NiftiImageProvider"]
