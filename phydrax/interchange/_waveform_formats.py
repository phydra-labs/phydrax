#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import struct
import xml.parsers.expat as expat
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
from typing import Any, cast, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .._external_resource import BoundedResource, read_bounded_resource, ResourceLimits
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..series import SampledSeries, SeriesSupport
from ..units import DEGREE, METER, UnitDefinition
from ._geospatial import GeospatialContract
from ._report import (
    AdapterCapability,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
)
from ._time_reference import TimeReferenceContract


_SAC_HEADER_BYTES = 632
_SAC_V7_FOOTER_BYTES = 22 * 8
_SAC_NVHDR_OFFSET = 304
_SAC_UNDEF_INT = -12345
_SAC_UNDEF_FLOAT = -12345.0
_SAC_UNDEF_TEXT = "-12345"

_STATIONXML_NAMESPACE = "http://www.fdsn.org/xml/station/1"
_STATIONXML_REQUIRED_FIELDS = (
    "Latitude",
    "Longitude",
    "Elevation",
    "Depth",
    "Azimuth",
    "Dip",
    "SampleRate",
)


class SeismicFormatDependencyError(RuntimeError):
    """An optional standards-compliant waveform runtime is unavailable."""


class QualifiedWaveformTrace(StrictModule, NonTrainableState):
    series: SampledSeries
    network: str = eqx.field(static=True)
    station: str = eqx.field(static=True)
    location: str = eqx.field(static=True)
    channel: str = eqx.field(static=True)
    start_tai_seconds: float = eqx.field(static=True)
    sample_unit: UnitDefinition = eqx.field(static=True)
    source_resource_id: str = eqx.field(static=True)
    trace_id: str = eqx.field(static=True)


class QualifiedWaveformCollection(StrictModule, NonTrainableState):
    format: Literal["miniseed3", "sac"] = eqx.field(static=True)
    traces: tuple[QualifiedWaveformTrace, ...]
    resource: BoundedResource = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    collection_id: str = eqx.field(static=True)


class StationChannelMetadata(StrictModule, NonTrainableState):
    network: str = eqx.field(static=True)
    station: str = eqx.field(static=True)
    location: str = eqx.field(static=True)
    channel: str = eqx.field(static=True)
    position: tuple[float, float, float] = eqx.field(static=True)
    orientation: tuple[float, float, float] = eqx.field(static=True)
    sample_rate_hz: float = eqx.field(static=True)
    depth_m: float = eqx.field(static=True)
    start_date: str | None = eqx.field(static=True)
    end_date: str | None = eqx.field(static=True)
    sensitivity: float | None = eqx.field(static=True)
    input_units: str | None = eqx.field(static=True)
    output_units: str | None = eqx.field(static=True)
    channel_id: str = eqx.field(static=True)


class StationXMLMetadata(StrictModule, NonTrainableState):
    channels: tuple[StationChannelMetadata, ...]
    coordinates: GeospatialContract
    resource: BoundedResource = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    metadata_id: str = eqx.field(static=True)


def _pymseed() -> Any:
    try:
        return cast(Any, import_module("pymseed"))
    except ImportError as error:
        raise SeismicFormatDependencyError(
            "miniSEED3 requires the optional pymseed runtime; install phydrax[geo]."
        ) from error


def _utc_start_tai(timestamp: float, contract: TimeReferenceContract) -> float:
    if contract.scale != "utc" or contract.epoch_nominal_seconds is None:
        raise ValueError("Absolute waveform timestamps require a UTC time contract.")
    recorded = timestamp - contract.epoch_nominal_seconds
    return float(contract.to_tai(recorded))


def _qualified_trace(
    samples: np.ndarray,
    valid: np.ndarray,
    codes: tuple[str, str, str, str],
    start_timestamp: float,
    delta: float,
    contract: TimeReferenceContract,
    sample_unit: UnitDefinition,
    resource_id: str,
    row: int,
) -> QualifiedWaveformTrace:
    if samples.ndim != 1 or samples.size == 0 or np.any(valid & ~np.isfinite(samples)):
        raise ValueError(
            "Waveform trace samples must be one-dimensional and finite where valid."
        )
    if valid.shape != samples.shape:
        raise ValueError("Waveform sample validity must match the trace shape.")
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Waveform sample interval must be positive and finite.")
    start = _utc_start_tai(start_timestamp, contract)
    identity = canonical_fingerprint(
        {
            "kind": "qualified-waveform-trace",
            "resource": resource_id,
            "row": row,
            "codes": codes,
            "time_contract": contract.time_id,
            "start_tai_seconds": start,
            "delta_seconds": delta,
            "count": samples.size,
            "sample_unit": sample_unit.unit_id,
        }
    )
    support = SeriesSupport(
        delta * np.arange(samples.size, dtype=np.float64),
        node_valid=valid,
        coordinate_name="seconds_since_trace_start",
        coordinate_id=identity,
    )
    return QualifiedWaveformTrace(
        SampledSeries(
            support,
            jnp.asarray(samples),
            value_valid=jnp.asarray(valid),
            series_id=identity,
        ),
        *codes,
        start,
        sample_unit,
        resource_id,
        identity,
    )


def _waveform_collection(
    profile: Literal["miniseed3", "sac"],
    traces: tuple[QualifiedWaveformTrace, ...],
    resource: BoundedResource,
) -> QualifiedWaveformCollection:
    identity = canonical_fingerprint(
        {
            "kind": "qualified-waveform-collection",
            "profile": profile,
            "resource": resource.manifest.content_sha256,
            "traces": [trace.trace_id for trace in traces],
        }
    )
    source_format = "miniSEED3" if profile == "miniseed3" else "SAC"
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        source_format,
        "QualifiedWaveformCollection",
        source_id=resource.manifest.content_sha256,
        target_id=identity,
        source_profile=AdapterFormatProfile(
            source_format, qualifiers={"profile": profile}
        ),
        preserved_fields=(
            "trace samples and explicit invalid mask",
            "network station location channel codes",
            "sample interval and UTC start",
            "exact source bytes",
        ),
        assumptions=(
            "Sample physical unit is caller supplied, not inferred from waveform bytes.",
            "Instrument response removal is a separate StationXML-qualified operation.",
        ),
        losses=(
            AdapterLoss(
                "format-specific-headers",
                "import",
                "dropped",
                "Unmodeled headers remain available only through the exact source resource.",
                changes_interpretation=False,
            ),
        ),
        capabilities=(
            AdapterCapability("seismic-waveform"),
            AdapterCapability("absolute-time"),
            AdapterCapability("sample-validity"),
        ),
    )
    return QualifiedWaveformCollection(profile, traces, resource, report, identity)


def read_miniseed3(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    utc_time: TimeReferenceContract,
    sample_unit: UnitDefinition,
) -> QualifiedWaveformCollection:
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    pymseed = _pymseed()
    record_count = 0
    declared_samples = 0
    for record in pymseed.MS3Record.from_buffer(resource.data, validate_crc=True):
        if record.formatversion != 3:
            raise ValueError("read_miniseed3 accepts only miniSEED version 3 records.")
        samples = int(record.samplecnt)
        if samples <= 0:
            raise ValueError("miniSEED3 profile accepts only nonempty data records.")
        declared_samples += samples
        if declared_samples > limits.max_nodes:
            raise ValueError("miniSEED3 data exceed the decoded-sample limit.")
        record_count += 1
    if record_count == 0:
        raise ValueError("miniSEED3 resource contains no data records.")
    qualified: list[QualifiedWaveformTrace] = []
    with pymseed.MS3TraceList.from_buffer(
        resource.data, unpack_data=True, validate_crc=True, split_version=True
    ) as trace_list:
        for trace_identifier in trace_list:
            codes = tuple(pymseed.sourceid2nslc(trace_identifier.sourceid))
            for segment in trace_identifier:
                sample_rate = float(segment.samprate)
                if not np.isfinite(sample_rate) or sample_rate == 0:
                    raise ValueError("miniSEED3 sample rate must be finite and nonzero.")
                delta = 1.0 / sample_rate if sample_rate > 0 else -sample_rate
                samples = np.array(segment.np_datasamples, dtype=np.float64, copy=True)
                valid = np.ones(samples.shape, dtype=np.bool_)
                qualified.append(
                    _qualified_trace(
                        samples,
                        valid,
                        codes,
                        float(segment.starttime_seconds),
                        delta,
                        utc_time,
                        sample_unit,
                        resource.manifest.content_sha256,
                        len(qualified),
                    )
                )
    if not qualified:
        raise ValueError("miniSEED3 resource contains no decodable traces.")
    return _waveform_collection("miniseed3", tuple(qualified), resource)


def _decode_sac_text(raw: bytes, /) -> str:
    try:
        text = raw.split(b"\x00", 1)[0].decode("ascii", errors="strict").strip()
    except UnicodeDecodeError as error:
        raise ValueError("SAC header strings must be ASCII.") from error
    return "" if text == _SAC_UNDEF_TEXT else text


def _sac_start_timestamp(
    nzyear: int,
    nzjday: int,
    nzhour: int,
    nzmin: int,
    nzsec: int,
    nzmsec: int,
    b_raw: float,
    /,
) -> float:
    if any(
        field == _SAC_UNDEF_INT
        for field in (nzyear, nzjday, nzhour, nzmin, nzsec, nzmsec)
    ):
        raise ValueError("SAC reference timestamp fields must be defined.")
    if not (1 <= nzyear <= 9999):
        raise ValueError("SAC NZYEAR is out of valid calendar range.")
    is_leap = (nzyear % 4 == 0 and nzyear % 100 != 0) or (nzyear % 400 == 0)
    max_jday = 366 if is_leap else 365
    if not (
        1 <= nzjday <= max_jday
        and 0 <= nzhour <= 23
        and 0 <= nzmin <= 59
        and 0 <= nzsec <= 59
        and 0 <= nzmsec <= 999
    ):
        raise ValueError("SAC reference calendar time fields are invalid.")
    if not np.isfinite(b_raw) or b_raw == _SAC_UNDEF_FLOAT:
        raise ValueError("SAC B offset must be defined and finite.")
    ref_dt = datetime(nzyear, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=nzjday - 1,
        hours=nzhour,
        minutes=nzmin,
        seconds=nzsec,
        milliseconds=nzmsec,
    )
    return ref_dt.timestamp() + b_raw


def read_sac(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    utc_time: TimeReferenceContract,
    sample_unit: UnitDefinition,
) -> QualifiedWaveformCollection:
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    data = resource.data
    if len(data) < _SAC_HEADER_BYTES:
        raise ValueError("SAC file is truncated before its 632-byte header.")
    nvhdr_le = struct.unpack_from("<i", data, _SAC_NVHDR_OFFSET)[0]
    nvhdr_be = struct.unpack_from(">i", data, _SAC_NVHDR_OFFSET)[0]
    if nvhdr_le in (6, 7):
        endian, version = "<", nvhdr_le
    elif nvhdr_be in (6, 7):
        endian, version = ">", nvhdr_be
    else:
        raise ValueError("SAC header version NVHDR must be 6 or 7.")
    floats = struct.unpack_from(f"{endian}70f", data, 0)
    ints = struct.unpack_from(f"{endian}40i", data, 280)
    if ints[15] != 1:
        raise ValueError("SAC file must be an evenly spaced time series (IFTYPE=1).")
    if ints[35] != 1:
        raise ValueError("SAC file must be evenly spaced (LEVEN=1).")
    npts = ints[9]
    if npts == _SAC_UNDEF_INT or npts <= 0 or npts > limits.max_nodes:
        raise ValueError("Waveform trace count exceeds its decoded-sample limit.")
    footer_start = _SAC_HEADER_BYTES + 4 * npts
    expected_bytes = footer_start + (_SAC_V7_FOOTER_BYTES if version == 7 else 0)
    if len(data) != expected_bytes:
        raise ValueError("SAC payload byte length disagrees with header NPTS or version.")
    delta, b_offset = (
        struct.unpack_from(f"{endian}2d", data, footer_start)
        if version == 7
        else (floats[0], floats[5])
    )
    if not np.isfinite(delta) or delta == _SAC_UNDEF_FLOAT or delta <= 0.0:
        raise ValueError("Waveform sample interval must be positive and finite.")
    start_timestamp = _sac_start_timestamp(
        ints[0], ints[1], ints[2], ints[3], ints[4], ints[5], b_offset
    )
    codes = (
        _decode_sac_text(data[608:616]),
        _decode_sac_text(data[440:448]),
        _decode_sac_text(data[464:472]),
        _decode_sac_text(data[600:608]),
    )
    samples = np.frombuffer(
        data,
        dtype=np.dtype(f"{endian}f4"),
        count=npts,
        offset=_SAC_HEADER_BYTES,
    ).astype(np.float32, copy=False)
    valid = np.ones(samples.shape, dtype=np.bool_)
    trace = _qualified_trace(
        samples,
        valid,
        codes,
        start_timestamp,
        delta,
        utc_time,
        sample_unit,
        resource.manifest.content_sha256,
        0,
    )
    return _waveform_collection("sac", (trace,), resource)


def _parse_xml_float(text: str | None, field_name: str, /) -> float:
    if text is None or not text.strip():
        raise ValueError(f"StationXML element {field_name!r} requires a numeric value.")
    try:
        return float(text.strip())
    except ValueError as error:
        raise ValueError(
            f"StationXML element {field_name!r} is not a valid float."
        ) from error


def _finalize_stationxml_channel(
    network_code: str,
    station_code: str,
    location_code: str,
    channel_code: str,
    fields: dict[str, float],
    has_sensitivity: bool,
    start_date: str | None,
    end_date: str | None,
    sensitivity: float | None,
    input_units: str | None,
    output_units: str | None,
    *,
    resource_sha256: str,
    coordinate_id: str,
    channel_index: int,
) -> StationChannelMetadata:
    missing = [name for name in _STATIONXML_REQUIRED_FIELDS if name not in fields]
    if missing:
        raise ValueError(
            f"StationXML channel is missing required fields: {', '.join(missing)}."
        )
    if has_sensitivity and sensitivity is None:
        raise ValueError("StationXML InstrumentSensitivity lacks Value.")
    if not 0 <= fields["Azimuth"] < 360 or not -90 <= fields["Dip"] <= 90:
        raise ValueError("StationXML channel azimuth or dip is outside its valid range.")
    azimuth = np.deg2rad(fields["Azimuth"])
    dip = np.deg2rad(fields["Dip"])
    orientation = (
        float(np.cos(dip) * np.sin(azimuth)),
        float(np.cos(dip) * np.cos(azimuth)),
        float(-np.sin(dip)),
    )
    values = (network_code, station_code, location_code, channel_code)
    position = (
        fields["Longitude"],
        fields["Latitude"],
        fields["Elevation"],
    )
    sample_rate = fields["SampleRate"]
    if (
        any(not np.isfinite(value) for value in (*position, fields["Depth"]))
        or not -180.0 <= position[0] <= 180.0
        or not -90.0 <= position[1] <= 90.0
        or not np.isfinite(sample_rate)
        or sample_rate <= 0.0
        or (
            sensitivity is not None
            and (not np.isfinite(sensitivity) or sensitivity == 0.0)
        )
    ):
        raise ValueError(
            "StationXML channel geometry, orientation, sample rate, or sensitivity is invalid."
        )
    channel_id = canonical_fingerprint(
        {
            "kind": "stationxml-channel",
            "codes": values,
            "channel_index": channel_index,
            "start_date": start_date,
            "end_date": end_date,
            "coordinate_id": coordinate_id,
            "depth_m": fields["Depth"],
            "position": position,
            "orientation": orientation,
            "sample_rate_hz": sample_rate,
            "sensitivity": sensitivity,
            "input_units": input_units,
            "output_units": output_units,
            "resource": resource_sha256,
        }
    )
    return StationChannelMetadata(
        *values,
        position,
        orientation,
        sample_rate,
        fields["Depth"],
        start_date,
        end_date,
        sensitivity,
        input_units,
        output_units,
        channel_id,
    )


def _require_xml_attr(attrs: dict[str, str], attr_name: str, element_name: str, /) -> str:
    value = attrs.get(attr_name)
    if value is None:
        raise ValueError(f"StationXML {element_name} lacks {attr_name} attribute.")
    return value


_STATIONXML_CHANNEL_PATH = ("FDSNStationXML", "Network", "Station", "Channel")
_STATIONXML_SENS_PATH = (
    *_STATIONXML_CHANNEL_PATH,
    "Response",
    "InstrumentSensitivity",
)
_STATIONXML_SENS_FIELDS = (
    (*_STATIONXML_SENS_PATH, "Value"),
    (*_STATIONXML_SENS_PATH, "InputUnits", "Name"),
    (*_STATIONXML_SENS_PATH, "OutputUnits", "Name"),
)


def _stationxml_scalar(path: tuple[str, ...], /) -> bool:
    return path in _STATIONXML_SENS_FIELDS or (
        len(path) == 5
        and path[:4] == _STATIONXML_CHANNEL_PATH
        and path[4] in _STATIONXML_REQUIRED_FIELDS
    )


class _StationXMLState:
    __slots__ = (
        "channel_code",
        "channel_fields",
        "channels",
        "coordinate_id",
        "end_date",
        "has_sensitivity",
        "input_units",
        "location_code",
        "network_code",
        "output_units",
        "resource_sha256",
        "sensitivity",
        "station_code",
        "start_date",
    )

    def __init__(self, resource_sha256: str, coordinate_id: str, /) -> None:
        self.resource_sha256 = resource_sha256
        self.coordinate_id = coordinate_id
        self.channels: list[StationChannelMetadata] = []
        self.network_code: str | None = None
        self.station_code: str | None = None
        self.location_code = ""
        self.channel_code: str | None = None
        self.channel_fields: dict[str, float] = {}
        self.has_sensitivity = False
        self.sensitivity: float | None = None
        self.input_units: str | None = None
        self.output_units: str | None = None
        self.start_date: str | None = None
        self.end_date: str | None = None

    def handle_start(self, path_tuple: tuple[str, ...], attrs: dict[str, str]) -> None:
        if len(path_tuple) == 1 and path_tuple[0] != "FDSNStationXML":
            raise ValueError(
                "StationXML root must be FDSNStationXML in the FDSN namespace."
            )
        if path_tuple == ("FDSNStationXML", "Network"):
            self.network_code = _require_xml_attr(attrs, "code", "Network")
        elif path_tuple == ("FDSNStationXML", "Network", "Station"):
            self.station_code = _require_xml_attr(attrs, "code", "Station")
        elif path_tuple == _STATIONXML_CHANNEL_PATH:
            self.channel_code = _require_xml_attr(attrs, "code", "Channel")
            self.location_code = _require_xml_attr(
                attrs, "locationCode", "Channel"
            ).strip()
            self.start_date = attrs.get("startDate")
            self.end_date = attrs.get("endDate")
            self.channel_fields = {}
            self.has_sensitivity = False
            self.sensitivity = None
            self.input_units = None
            self.output_units = None
        elif path_tuple == _STATIONXML_SENS_PATH:
            if self.has_sensitivity:
                raise ValueError("Duplicate StationXML InstrumentSensitivity.")
            self.has_sensitivity = True

    def handle_end(self, path_tuple: tuple[str, ...], text: str | None) -> None:
        local = path_tuple[-1]
        if (
            len(path_tuple) == 5
            and path_tuple[:4] == _STATIONXML_CHANNEL_PATH
            and local in _STATIONXML_REQUIRED_FIELDS
        ):
            if local in self.channel_fields:
                raise ValueError(f"Duplicate StationXML channel element {local!r}.")
            self.channel_fields[local] = _parse_xml_float(text, local)
        elif path_tuple == _STATIONXML_SENS_FIELDS[0]:
            if self.sensitivity is not None:
                raise ValueError("Duplicate StationXML InstrumentSensitivity Value.")
            self.sensitivity = _parse_xml_float(text, "Value")
        elif path_tuple == _STATIONXML_SENS_FIELDS[1]:
            self.input_units = None if text is None else text.strip()
        elif path_tuple == _STATIONXML_SENS_FIELDS[2]:
            self.output_units = None if text is None else text.strip()
        elif path_tuple == _STATIONXML_CHANNEL_PATH:
            if (
                self.network_code is None
                or self.station_code is None
                or self.channel_code is None
            ):
                raise ValueError("StationXML channel hierarchy is incomplete.")
            self.channels.append(
                _finalize_stationxml_channel(
                    self.network_code,
                    self.station_code,
                    self.location_code,
                    self.channel_code,
                    self.channel_fields,
                    self.has_sensitivity,
                    self.start_date,
                    self.end_date,
                    self.sensitivity,
                    self.input_units,
                    self.output_units,
                    resource_sha256=self.resource_sha256,
                    coordinate_id=self.coordinate_id,
                    channel_index=len(self.channels),
                )
            )
            self.channel_code = None


def _stream_stationxml_channels(
    data: bytes, resource_sha256: str, coordinate_id: str, limits: ResourceLimits, /
) -> list[StationChannelMetadata]:
    state = _StationXMLState(resource_sha256, coordinate_id)
    stack: list[str] = []
    nodes = attributes = 0
    text: list[str] | None = None
    parser = expat.ParserCreate(encoding="UTF-8", namespace_separator="}")
    parser.buffer_text = True
    prefix = f"{_STATIONXML_NAMESPACE}}}"

    def start(name: str, attrs: dict[str, str]) -> None:
        nonlocal nodes, attributes, text
        if text is not None:
            raise ValueError("StationXML scalar elements cannot contain child elements.")
        stack.append(name.removeprefix(prefix) if name.startswith(prefix) else "")
        nodes += 1
        attributes += len(attrs)
        if (
            len(stack) > limits.max_depth
            or nodes > limits.max_nodes
            or attributes > limits.max_attributes
        ):
            raise ValueError("StationXML exceeds resource limits.")
        path = tuple(stack)
        state.handle_start(path, attrs)
        if _stationxml_scalar(path):
            text = []

    def characters(value: str) -> None:
        if text is not None:
            text.append(value)

    def end(_name: str) -> None:
        nonlocal text
        state.handle_end(tuple(stack), None if text is None else "".join(text))
        text = None
        stack.pop()

    def reject_declaration(*_args: object) -> None:
        raise ValueError("StationXML DOCTYPE and ENTITY declarations are forbidden.")

    parser.StartElementHandler = start
    parser.CharacterDataHandler = characters
    parser.EndElementHandler = end
    parser.StartDoctypeDeclHandler = reject_declaration
    parser.EntityDeclHandler = reject_declaration
    try:
        parser.Parse(data, True)
    except expat.ExpatError as error:
        raise ValueError(
            "StationXML document is malformed or not valid UTF-8."
        ) from error
    return state.channels


def read_stationxml(
    path: str | Path,
    /,
    *,
    trusted_root: str | Path,
    limits: ResourceLimits,
    coordinates: GeospatialContract,
) -> StationXMLMetadata:
    if (
        not isinstance(coordinates, GeospatialContract)
        or coordinates.horizontal_kind != "geographic"
        or coordinates.horizontal_axes != ("longitude", "latitude")
        or coordinates.horizontal_units != (DEGREE, DEGREE)
        or coordinates.vertical_unit != METER
        or coordinates.vertical_positive != "up"
        or coordinates.vertical_kind == "depth"
    ):
        raise ValueError(
            "StationXML positions require an explicit geographic contract in ordered "
            "longitude/latitude degrees and positive-up elevation meters."
        )
    resource = read_bounded_resource(path, trusted_root=trusted_root, limits=limits)
    channels = _stream_stationxml_channels(
        resource.data, resource.manifest.content_sha256, coordinates.coordinate_id, limits
    )
    if not channels:
        raise ValueError("StationXML contains no channels.")
    identity = canonical_fingerprint(
        {
            "kind": "stationxml-metadata",
            "resource": resource.manifest.content_sha256,
            "coordinate_id": coordinates.coordinate_id,
            "channels": [item.channel_id for item in channels],
        }
    )
    report = AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        "StationXML",
        "StationXMLMetadata",
        source_id=resource.manifest.content_sha256,
        target_id=identity,
        source_profile=AdapterFormatProfile("StationXML"),
        preserved_fields=(
            "channel codes, epochs, sensor positions and depths",
            "component orientations",
            "sample rates",
            "instrument sensitivity summary",
            "exact response XML bytes",
        ),
        losses=(
            AdapterLoss(
                "network-station-response-detail",
                "import",
                "dropped",
                "The normalized view summarizes channels and sensitivity; exact response XML remains retained.",
                changes_interpretation=False,
            ),
        ),
        capabilities=(
            AdapterCapability("station-geometry"),
            AdapterCapability("component-orientation"),
            AdapterCapability("instrument-response-provenance"),
        ),
    )
    return StationXMLMetadata(tuple(channels), coordinates, resource, report, identity)


__all__ = [
    "QualifiedWaveformCollection",
    "QualifiedWaveformTrace",
    "SeismicFormatDependencyError",
    "StationChannelMetadata",
    "StationXMLMetadata",
    "read_miniseed3",
    "read_sac",
    "read_stationxml",
]
