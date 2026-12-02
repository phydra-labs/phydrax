#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Calibrated sonar waveforms, beamforming, and bounded side-scan products."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, BinaryIO

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._interpolation import linear_interpolate

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._physical import SpatialCoordinateContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..qualification import open_reference_artifact, ReferenceArtifactManifest
from ..typing import checked
from ..units import (
    conversion_factor,
    derived_unit,
    LENGTH,
    PASCAL,
    TIME,
    UnitDefinition,
)
from ._asset import DataOrigin, DataStage, DerivationRecord, MeasurementAsset
from ._field import QuantityField, SamplingSemantics, SpatialSamplingKind
from ._quantity import QuantitySpec, ValueLayout
from ._support import IndexSampleSupport
from ._time import SampleTimeAxis


@dataclass(frozen=True, slots=True)
class SonarAcquisition:
    source_position: np.ndarray
    receiver_positions: np.ndarray
    sound_speed: float
    sound_speed_unit: UnitDefinition
    sample_axis: SampleTimeAxis
    coordinate_contract: SpatialCoordinateContract
    acquisition_id: str
    acquisition_contract_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate_contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if (
            not isinstance(self.sound_speed_unit, UnitDefinition)
            or self.sound_speed_unit.dimension != LENGTH / TIME
        ):
            raise ValueError("sound_speed_unit must have velocity dimension.")
        if not isinstance(self.sample_axis, SampleTimeAxis):
            raise TypeError("sample_axis must be SampleTimeAxis.")
        target_speed_unit = derived_unit(
            "sonar-length-per-time",
            (
                (self.coordinate_contract.length_unit, 1),
                (self.sample_axis.time_unit, -1),
            ),
        )
        speed = float(self.sound_speed) * float(
            conversion_factor(self.sound_speed_unit, target_speed_unit)
        )
        if (
            not isinstance(self.acquisition_id, str)
            or not self.acquisition_id
            or self.acquisition_id != self.acquisition_id.strip()
        ):
            raise ValueError("acquisition_id must be canonical nonempty text.")
        source = np.array(self.source_position, dtype=np.float64, copy=True)
        receivers = np.array(self.receiver_positions, dtype=np.float64, copy=True)
        if (
            source.shape != (3,)
            or receivers.ndim != 2
            or receivers.shape[1] != 3
            or receivers.shape[0] < 1
            or not np.all(np.isfinite(source))
            or not np.all(np.isfinite(receivers))
            or not np.isfinite(speed)
            or speed <= 0.0
        ):
            raise ValueError("Sonar geometry and sound speed are invalid.")
        if self.sample_axis.time_unit.dimension != TIME:
            raise ValueError("Sonar sample_axis must use a time unit.")
        source.setflags(write=False)
        receivers.setflags(write=False)
        object.__setattr__(self, "source_position", source)
        object.__setattr__(self, "sound_speed_unit", target_speed_unit)
        object.__setattr__(self, "sound_speed", speed)
        object.__setattr__(self, "receiver_positions", receivers)
        object.__setattr__(
            self,
            "acquisition_contract_id",
            canonical_fingerprint(
                {
                    "kind": "sonar-acquisition",
                    "source": array_tree_fingerprint(source),
                    "receivers": array_tree_fingerprint(receivers),
                    "sound_speed": speed,
                    "sound_speed_unit": target_speed_unit.unit_id,
                    "time": self.sample_axis.time_axis_id,
                    "coordinates": self.coordinate_contract.spatial_id,
                    "acquisition": self.acquisition_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class SonarWaveformAsset:
    measurement: MeasurementAsset
    acquisition: SonarAcquisition

    def __post_init__(self) -> None:
        expected = (
            self.acquisition.receiver_positions.shape[0],
            self.acquisition.sample_axis.sample_count,
        )
        if self.measurement.field.values.shape != expected:
            raise ValueError(f"Sonar waveform values must have shape {expected}.")
        if self.measurement.field.quantity.unit.dimension != PASCAL.dimension:
            raise ValueError("Sonar waveforms require pressure units.")


class BeamformingResult(StrictModule, NonTrainableState):
    image: Array
    delays: Array
    finite: Array
    successful: Array


class DelayAndSumBeamformingPlan(StrictModule, NonTrainableState):
    acquisition: SonarAcquisition = eqx.field(static=True)
    image_points: Array
    delays: Array

    @checked
    def __init__(self, acquisition: SonarAcquisition, image_points: ArrayLike, /) -> None:
        points = np.asarray(image_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("image_points must be finite with shape (point_count, 3).")
        source_distance = np.sqrt(
            np.sum((points - acquisition.source_position) ** 2, axis=-1)
        )
        receiver_distance = np.sqrt(
            np.sum(
                (points[:, None, :] - acquisition.receiver_positions[None, :, :]) ** 2,
                axis=-1,
            )
        )
        self.acquisition = acquisition
        self.image_points = jnp.asarray(points)
        self.delays = jnp.asarray(
            (source_distance[:, None] + receiver_distance) / acquisition.sound_speed
        )

    def evaluate(self, waveforms: ArrayLike, /) -> BeamformingResult:
        values = jnp.asarray(waveforms)
        expected = (
            self.acquisition.receiver_positions.shape[0],
            self.acquisition.sample_axis.sample_count,
        )
        if values.shape != expected:
            raise ValueError(f"waveforms must have shape {expected}.")
        times = jnp.asarray(self.acquisition.sample_axis.sample_times)
        samples = jax.vmap(
            lambda delays: jax.vmap(
                lambda waveform, delay: (
                    linear_interpolate(
                        times,
                        waveform,
                        delay,
                        bounds="fill",
                        fill_value=0.0,
                    ).values
                )
            )(values, delays)
        )(self.delays)
        image = jnp.sum(samples, axis=-1)
        finite = jnp.all(jnp.isfinite(image))
        return BeamformingResult(image, self.delays, finite, finite)


_XTF_FILE_FORMAT = 123
_XTF_FILE_HEADER_BYTES = 1024
_XTF_CHANINFO_OFFSET = 256
_XTF_CHANINFO_BYTES = 128
_XTF_INLINE_CHANNELS = 6
_XTF_OVERFLOW_CHANNELS_PER_BLOCK = 8
_XTF_PACKET_MAGIC = 0xFACE
_XTF_PACKET_PREFIX_BYTES = 14
_XTF_PING_HEADER_BYTES = 256
_XTF_PING_CHAN_HEADER_BYTES = 64
_XTF_SONAR_PING = 0
_XTF_FORMAT_SAMPLE_BYTES = {2: 4, 3: 2, 5: 4, 8: 1}


def _read_exact(stream: BinaryIO, size: int, /) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Unexpected end of XTF stream.")
    return data


def _xtf_channel_dtype(
    sample_format: int,
    bytes_per_sample: int,
    unipolar: int,
    /,
) -> np.dtype[Any]:
    if sample_format == 1:
        raise ValueError("XTF SampleFormat=1 (IBM 32-bit float) is not supported.")
    if sample_format == 0:
        if bytes_per_sample not in (1, 2, 4):
            raise ValueError(f"Unsupported legacy XTF BytesPerSample={bytes_per_sample}.")
    else:
        size = _XTF_FORMAT_SAMPLE_BYTES.get(sample_format)
        if size is None:
            raise ValueError(f"Unsupported XTF SampleFormat={sample_format}.")
        if bytes_per_sample != size:
            raise ValueError(
                f"XTF SampleFormat={sample_format} requires BytesPerSample={size}, got {bytes_per_sample}."
            )
    if sample_format == 5:
        return np.dtype("<f4")
    kind = "u" if unipolar else "i"
    return np.dtype(f"<{kind}{bytes_per_sample}")


@dataclass(frozen=True, slots=True)
class _XtfChannelInfo:
    channel_type: int
    unipolar: int
    bytes_per_sample: int
    sample_format: int
    legacy_samples: int


def _parse_chaninfo_entries(
    block: bytes,
    start_offset: int,
    entry_count: int,
    /,
) -> list[_XtfChannelInfo]:
    entries: list[_XtfChannelInfo] = []
    for index in range(entry_count):
        base = start_offset + index * _XTF_CHANINFO_BYTES
        unipolar, bytes_per_sample, legacy_samples = struct.unpack_from(
            "<HHI", block, base + 4
        )
        entries.append(
            _XtfChannelInfo(
                block[base], unipolar, bytes_per_sample, block[base + 74], legacy_samples
            )
        )
    return entries


def _read_xtf_file_header(
    stream: BinaryIO,
    file_size: int,
    /,
) -> tuple[list[_XtfChannelInfo], int]:
    if file_size < _XTF_FILE_HEADER_BYTES:
        raise ValueError("XTF source is smaller than the 1024-byte file header.")
    stream.seek(0)
    header = _read_exact(stream, _XTF_FILE_HEADER_BYTES)
    if header[0] != _XTF_FILE_FORMAT:
        raise ValueError(
            f"Invalid XTF FileFormat byte {header[0]}; expected {_XTF_FILE_FORMAT}."
        )
    (
        sonar_chans,
        bathy_chans,
        snippet_chans,
        fwd_chans,
        echo_chans,
        interf_chans,
    ) = struct.unpack_from("<HHBBHB", header, 166)
    total_chans = (
        sonar_chans + bathy_chans + snippet_chans + fwd_chans + echo_chans + interf_chans
    )
    if total_chans < 1:
        raise ValueError("XTF file header declares no channels.")
    chan_infos = _parse_chaninfo_entries(
        header, _XTF_CHANINFO_OFFSET, _XTF_INLINE_CHANNELS
    )
    header_end = _XTF_FILE_HEADER_BYTES
    if total_chans > _XTF_INLINE_CHANNELS:
        extra_blocks = (
            total_chans - _XTF_INLINE_CHANNELS + _XTF_OVERFLOW_CHANNELS_PER_BLOCK - 1
        ) // _XTF_OVERFLOW_CHANNELS_PER_BLOCK
        extra_bytes = extra_blocks * _XTF_FILE_HEADER_BYTES
        if header_end + extra_bytes > file_size:
            raise ValueError("XTF channel-info overflow blocks are truncated.")
        overflow = _read_exact(stream, extra_bytes)
        chan_infos.extend(
            _parse_chaninfo_entries(
                overflow, 0, extra_blocks * _XTF_OVERFLOW_CHANNELS_PER_BLOCK
            )
        )
        header_end += extra_bytes
    return chan_infos[:total_chans], header_end


def _read_xtf_ping_packet(
    stream: BinaryIO,
    packet_offset: int,
    num_bytes: int,
    num_chans: int,
    chan_infos: list[_XtfChannelInfo],
    channels: list[np.ndarray],
    max_width: int,
    maximum_channels: int,
    maximum_samples: int,
    /,
) -> int:
    if num_bytes < _XTF_PING_HEADER_BYTES:
        raise ValueError("XTF ping packet is smaller than the 256-byte ping header.")
    if not 1 <= num_chans <= len(chan_infos):
        raise ValueError("XTF sonar ping has an invalid channel count.")
    next_count = len(channels) + num_chans
    if next_count > maximum_channels:
        raise MemoryError("XTF source exceeds maximum_channels.")
    inner = _XTF_PING_HEADER_BYTES
    if inner + num_chans * _XTF_PING_CHAN_HEADER_BYTES > num_bytes:
        raise ValueError("XTF ping channel headers exceed the packet boundary.")
    seen: set[int] = set()
    stream.seek(packet_offset + inner)
    for _ in range(num_chans):
        if inner + _XTF_PING_CHAN_HEADER_BYTES > num_bytes:
            raise ValueError("XTF ping channel header exceeds packet boundary.")
        chan_header = _read_exact(stream, _XTF_PING_CHAN_HEADER_BYTES)
        channel_number = struct.unpack_from("<H", chan_header, 0)[0]
        num_samples = struct.unpack_from("<I", chan_header, 42)[0]
        if channel_number >= len(chan_infos):
            raise ValueError(
                f"XTF ping references channel {channel_number}, outside declared {len(chan_infos)}."
            )
        if channel_number in seen:
            raise ValueError("XTF sonar ping lists a channel more than once.")
        seen.add(channel_number)
        info = chan_infos[channel_number]
        if info.channel_type not in (0, 1, 2):
            raise ValueError("XTF sonar ping references a non-sonar channel.")
        dtype = _xtf_channel_dtype(
            info.sample_format, info.bytes_per_sample, info.unipolar
        )
        if num_samples == 0:
            num_samples = info.legacy_samples
        if num_samples < 1:
            raise ValueError("XTF sonar channels must be nonempty rank-one arrays.")
        next_width = max(max_width, num_samples)
        if next_count * next_width > maximum_samples:
            raise MemoryError("XTF padded output exceeds maximum_samples.")
        data_bytes = num_samples * dtype.itemsize
        if inner + _XTF_PING_CHAN_HEADER_BYTES + data_bytes > num_bytes:
            raise ValueError("XTF channel sample payload exceeds packet boundary.")
        raw_samples = _read_exact(stream, data_bytes)
        channels.append(np.frombuffer(raw_samples, dtype=dtype, count=num_samples))
        max_width = next_width
        inner += _XTF_PING_CHAN_HEADER_BYTES + data_bytes
    padding = num_bytes - inner
    if padding and (padding > 63 or num_bytes % 64 or any(_read_exact(stream, padding))):
        raise ValueError("XTF sonar ping has invalid record padding.")
    return max_width


def _read_xtf_channels(
    stream: BinaryIO,
    file_size: int,
    maximum_channels: int,
    maximum_samples: int,
    /,
) -> tuple[list[np.ndarray], int]:
    chan_infos, offset = _read_xtf_file_header(stream, file_size)
    channels: list[np.ndarray] = []
    max_width = 0
    while offset < file_size:
        if offset + _XTF_PACKET_PREFIX_BYTES > file_size:
            raise ValueError("XTF trailing packet header is truncated.")
        stream.seek(offset)
        prefix = _read_exact(stream, _XTF_PACKET_PREFIX_BYTES)
        (
            magic,
            header_type,
            _sub_channel,
            num_chans,
            _reserved0,
            _reserved1,
            num_bytes,
        ) = struct.unpack("<HBBHHHI", prefix)
        if magic != _XTF_PACKET_MAGIC:
            raise ValueError(f"Invalid XTF packet magic {magic:#06x} at offset {offset}.")
        if num_bytes < _XTF_PACKET_PREFIX_BYTES or offset + num_bytes > file_size:
            raise ValueError(
                f"Invalid XTF NumBytesThisRecord={num_bytes} at offset {offset}."
            )
        if header_type == _XTF_SONAR_PING:
            max_width = _read_xtf_ping_packet(
                stream,
                offset,
                num_bytes,
                num_chans,
                chan_infos,
                channels,
                max_width,
                maximum_channels,
                maximum_samples,
            )
        offset += num_bytes
    return channels, max_width


class XtfSideScanProvider:
    def read(
        self,
        path: str | Path,
        reference: ReferenceArtifactManifest,
        acquisition: SonarAcquisition,
        /,
        *,
        asset_id: str,
        pressure_scale_pascals_per_count: float,
        maximum_samples: int = 100_000_000,
        maximum_source_bytes: int = 4_000_000_000,
        maximum_channels: int = 4096,
    ) -> SonarWaveformAsset:
        for name, value in (
            ("maximum_samples", maximum_samples),
            ("maximum_source_bytes", maximum_source_bytes),
            ("maximum_channels", maximum_channels),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        scale = float(pressure_scale_pascals_per_count)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "pressure_scale_pascals_per_count must be finite and positive."
            )
        reference.require_rights()
        if reference.size_bytes > maximum_source_bytes:
            raise MemoryError("XTF source exceeds maximum_source_bytes.")
        source = Path(path).expanduser().absolute()
        with open_reference_artifact(source, reference) as resource:
            channels, width = _read_xtf_channels(
                resource.stream,
                resource.manifest.size_bytes,
                int(maximum_channels),
                int(maximum_samples),
            )
        if not channels:
            raise ValueError("XTF source contains no supported sonar channels.")
        expected = (
            acquisition.receiver_positions.shape[0],
            acquisition.sample_axis.sample_count,
        )
        if (len(channels), width) != expected:
            raise ValueError(f"XTF sonar waveform values must have shape {expected}.")
        values = np.zeros((len(channels), width), dtype=np.float64)
        valid = np.zeros_like(values, dtype=np.bool_)
        for index, channel in enumerate(channels):
            np.multiply(
                channel, scale, dtype=np.float64, out=values[index, : channel.size]
            )
            valid[index, : channel.size] = True
        support = IndexSampleSupport(
            values.shape,
            ("channel", "sample"),
            acquisition.sample_axis,
            1,
            acquisition.coordinate_contract.reference_frame,
        )
        field = QuantityField(
            f"{asset_id}.pressure",
            QuantitySpec("sonar", "pressure", "pressure", PASCAL, "physical.pressure"),
            ValueLayout.scalar(),
            support,
            SamplingSemantics(SpatialSamplingKind.POINT),
            values,
            valid,
        )
        asset = MeasurementAsset.from_single_reference(
            asset_id,
            field,
            reference,
            DerivationRecord(
                DataOrigin.EXTERNAL,
                DataStage.CALIBRATED,
                transformation_id=canonical_fingerprint(
                    {
                        "kind": "xtf-pressure-calibration",
                        "asset": asset_id,
                        "pascals_per_count": scale,
                    }
                ),
            ),
        )
        return SonarWaveformAsset(asset, acquisition)


__all__ = [
    "BeamformingResult",
    "DelayAndSumBeamformingPlan",
    "SonarAcquisition",
    "SonarWaveformAsset",
    "XtfSideScanProvider",
]
