#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Zero-dependency bounded CPHD 1.1.0 and SigMF RF/SAR recording interchange.

Implements two fail-closed host interchange adapters:

* **CPHD 1.1.0** (NGA.STND.0068-1_1.1.0): uncompressed ``FX`` and ``TOA``
  compensated phase-history files with header KV metadata, bounded XML metadata
  (preflight-checked via ``decode_xml_resource``), big-endian per-vector
  parameter (PVP) binary tables, and ``CF8`` / ``CI4`` / ``CI2`` complex signal
  blocks.
* **SigMF** (core ``.sigmf-meta`` JSON + ``.sigmf-data`` binary samples):
  bounded JSON decoding, optional verification against the declared digest, and
  exclusive publication of the data file followed by its metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never, final, Literal

import equinox as eqx
import numpy as np
from jax.typing import ArrayLike

from .._document_resource import decode_json_resource, decode_xml_resource
from .._external_resource import (
    account_bounded_resource,
    bounded_resource_from_bytes,
    BoundedResource,
    read_bounded_resource,
    ResourceLimits,
    ResourceManifest,
    ResourceReadError,
)
from .._fingerprint import array_bytes_digest, canonical_fingerprint, canonical_json
from .._publication import PublicationMode, PublicationReceipt, publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import parse
from ._report import (
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterRequirement,
    AdapterStatus,
)


type CPHDDomainType = Literal["FX", "TOA"]
type CPHDSignalFormat = Literal["CF8", "CI4", "CI2"]
type SigMFDatatype = Literal[
    "cf32_le",
    "cf32_be",
    "cf64_le",
    "cf64_be",
    "ci16_le",
    "ci16_be",
    "ci8",
    "rf32_le",
    "rf32_be",
    "rf64_le",
    "rf64_be",
    "ri16_le",
    "ri16_be",
    "ri8",
]

_CPHD_VERSION: str = "1.1.0"
_CPHD_XMLNS: str = "http://api.nsgreg.nga.mil/schema/cphd/1.1.0"
_SECTION_TERM: bytes = b"\f\n"

_CAP_CPHD_PHASE_HISTORY = AdapterCapability("cphd.phase-history-1.1.0")
_CAP_SIGMF_IQ = AdapterCapability("sigmf.core-iq")

DEFAULT_RF_RECORDING_LIMITS: ResourceLimits = ResourceLimits(
    max_bytes=256 * 1024 * 1024,
    max_depth=32,
    max_nodes=100_000,
    max_attributes=100_000,
    max_losses=1_024,
)


class RFRecordingAdapterError(AdapterError):
    """Fail-closed CPHD / SigMF interchange error retaining its adapter report."""

    report: AdapterReport | None

    def __init__(
        self,
        status: AdapterStatus,
        message: str,
        /,
        *,
        report: AdapterReport | None = None,
    ) -> None:
        self.report = report
        super().__init__(status, message)


# ---------------------------------------------------------------------------
# Shared host resource & array helpers.
# ---------------------------------------------------------------------------


def _resolve_limits(limits: ResourceLimits | None, /) -> ResourceLimits:
    if limits is None:
        return DEFAULT_RF_RECORDING_LIMITS
    if not isinstance(limits, ResourceLimits):
        raise TypeError("limits must be a ResourceLimits or None.")
    return limits


def _read_bounded_file(
    path: str | os.PathLike[str],
    trusted_root: str | os.PathLike[str] | None,
    limits: ResourceLimits,
    /,
) -> BoundedResource:
    file_path = Path(os.fspath(path))
    if trusted_root is None:
        read_root = file_path.parent
        target = Path(file_path.name) if ".." not in file_path.parts else file_path
    else:
        read_root = Path(os.fspath(trusted_root))
        if (
            not read_root.is_absolute()
            and not file_path.is_absolute()
            and ".." not in file_path.parts
            and file_path.is_relative_to(read_root)
        ):
            target = file_path.relative_to(read_root)
        else:
            target = file_path
    try:
        return read_bounded_resource(target, trusted_root=read_root, limits=limits)
    except ResourceReadError as error:
        status = (
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
            if error.reason == "policy"
            else AdapterStatus.INCONSISTENT_SOURCE
            if error.reason == "inconsistent"
            else AdapterStatus.MALFORMED_SOURCE
        )
        raise RFRecordingAdapterError(status, str(error)) from error


def _readonly_float64(
    values: ArrayLike, expected_shape: tuple[int, ...], name: str, /
) -> np.ndarray:
    arr = np.array(values, dtype=np.float64, copy=True)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values.")
    arr.setflags(write=False)
    return arr


def _readonly_complex_signal(values: ArrayLike, name: str, /) -> np.ndarray:
    arr = np.array(values, dtype=np.complex64, copy=True)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(
            f"{name} must be a non-empty 2D complex array (num_vectors, num_samples)."
        )
    if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
        raise ValueError(f"{name} must contain finite samples.")
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------------------
# CPHD 1.1.0 Data Model, Encoder, and Bounded Decoder.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PVPFieldLayout:
    name: str
    offset_words: int
    size_words: int
    fmt: str


@dataclass(frozen=True, slots=True)
class _CPHDChannelLayout:
    channel_id: str
    num_vectors: int
    num_samples: int
    signal_byte_offset: int
    pvp_byte_offset: int


_STANDARD_PVP_SPEC: tuple[tuple[str, int, str], ...] = (
    ("TxTime", 1, "F8"),
    ("TxPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("TxVel", 3, "X=F8;Y=F8;Z=F8;"),
    ("RcvTime", 1, "F8"),
    ("RcvPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("RcvVel", 3, "X=F8;Y=F8;Z=F8;"),
    ("SRPPos", 3, "X=F8;Y=F8;Z=F8;"),
    ("aFDOP", 1, "F8"),
    ("aFRR1", 1, "F8"),
    ("aFRR2", 1, "F8"),
    ("FX1", 1, "F8"),
    ("FX2", 1, "F8"),
    ("SC0", 1, "F8"),
    ("SCSS", 1, "F8"),
)


@final
class CPHDChannelData(StrictModule, NonTrainableState):
    """One CPHD 1.1.0 channel's uncompressed phase history and per-vector parameters."""

    signal: np.ndarray
    tx_time_s: np.ndarray
    tx_pos_m: np.ndarray
    tx_vel_m_s: np.ndarray
    rcv_time_s: np.ndarray
    rcv_pos_m: np.ndarray
    rcv_vel_m_s: np.ndarray
    srp_pos_m: np.ndarray
    a_fdop: np.ndarray
    a_frr1: np.ndarray
    a_frr2: np.ndarray
    fx1_hz: np.ndarray
    fx2_hz: np.ndarray
    sc0_hz: np.ndarray
    scss_hz: np.ndarray
    extra_pvps: tuple[tuple[str, np.ndarray], ...]
    channel_id: str = eqx.field(static=True)
    num_vectors: int = eqx.field(static=True)
    num_samples: int = eqx.field(static=True)
    channel_fingerprint: str = eqx.field(static=True)

    def __init__(
        self,
        channel_id: str,
        signal: ArrayLike,
        *,
        tx_time_s: ArrayLike,
        tx_pos_m: ArrayLike,
        tx_vel_m_s: ArrayLike,
        rcv_time_s: ArrayLike,
        rcv_pos_m: ArrayLike,
        rcv_vel_m_s: ArrayLike,
        srp_pos_m: ArrayLike,
        fx1_hz: ArrayLike,
        fx2_hz: ArrayLike,
        sc0_hz: ArrayLike,
        scss_hz: ArrayLike,
        a_fdop: ArrayLike | None = None,
        a_frr1: ArrayLike | None = None,
        a_frr2: ArrayLike | None = None,
        extra_pvps: Mapping[str, ArrayLike] | Sequence[tuple[str, ArrayLike]] = (),
    ) -> None:
        cid = str(channel_id).strip()
        if not cid:
            raise ValueError("CPHD channel_id must be a non-empty string.")
        sig = _readonly_complex_signal(signal, "signal")
        nv, ns = sig.shape
        tx_t = _readonly_float64(tx_time_s, (nv,), "tx_time_s")
        tx_p = _readonly_float64(tx_pos_m, (nv, 3), "tx_pos_m")
        tx_v = _readonly_float64(tx_vel_m_s, (nv, 3), "tx_vel_m_s")
        rx_t = _readonly_float64(rcv_time_s, (nv,), "rcv_time_s")
        rx_p = _readonly_float64(rcv_pos_m, (nv, 3), "rcv_pos_m")
        rx_v = _readonly_float64(rcv_vel_m_s, (nv, 3), "rcv_vel_m_s")
        srp = _readonly_float64(srp_pos_m, (nv, 3), "srp_pos_m")
        af = _readonly_float64(
            np.zeros(nv, dtype=np.float64) if a_fdop is None else a_fdop, (nv,), "a_fdop"
        )
        af1 = _readonly_float64(
            np.zeros(nv, dtype=np.float64) if a_frr1 is None else a_frr1, (nv,), "a_frr1"
        )
        af2 = _readonly_float64(
            np.zeros(nv, dtype=np.float64) if a_frr2 is None else a_frr2, (nv,), "a_frr2"
        )
        fx1 = _readonly_float64(fx1_hz, (nv,), "fx1_hz")
        fx2 = _readonly_float64(fx2_hz, (nv,), "fx2_hz")
        sc0 = _readonly_float64(sc0_hz, (nv,), "sc0_hz")
        scss = _readonly_float64(scss_hz, (nv,), "scss_hz")
        raw_extras = (
            list(extra_pvps.items())
            if isinstance(extra_pvps, Mapping)
            else list(extra_pvps)
        )
        extras_list: list[tuple[str, np.ndarray]] = []
        seen_extra: set[str] = set()
        for ename, evalues in raw_extras:
            ename_ = str(ename).strip()
            if (
                not ename_
                or ename_ in seen_extra
                or any(ename_ == name for name, _, _ in _STANDARD_PVP_SPEC)
            ):
                raise ValueError(
                    f"Invalid, reserved, or duplicate extra PVP name {ename!r}."
                )
            seen_extra.add(ename_)
            earr = np.array(evalues, dtype=np.float64, copy=True)
            if (
                earr.ndim not in (1, 2)
                or earr.shape[0] != nv
                or (earr.ndim == 2 and earr.shape[1] <= 1)
            ):
                raise ValueError(
                    f"Extra PVP {ename_!r} must have leading dimension {nv}."
                )
            if not np.all(np.isfinite(earr)):
                raise ValueError(f"Extra PVP {ename_!r} must be finite.")
            earr.setflags(write=False)
            extras_list.append((ename_, earr))
        extras_tuple = tuple(sorted(extras_list, key=lambda item: item[0]))
        self.signal = sig
        self.tx_time_s = tx_t
        self.tx_pos_m = tx_p
        self.tx_vel_m_s = tx_v
        self.rcv_time_s = rx_t
        self.rcv_pos_m = rx_p
        self.rcv_vel_m_s = rx_v
        self.srp_pos_m = srp
        self.a_fdop = af
        self.a_frr1 = af1
        self.a_frr2 = af2
        self.fx1_hz = fx1
        self.fx2_hz = fx2
        self.sc0_hz = sc0
        self.scss_hz = scss
        self.extra_pvps = extras_tuple
        self.channel_id = cid
        self.num_vectors = nv
        self.num_samples = ns
        self.channel_fingerprint = canonical_fingerprint(
            {
                "kind": "cphd-channel-data",
                "channel_id": cid,
                "shape": [nv, ns],
                "signal": array_bytes_digest(sig),
                "tx_time_s": array_bytes_digest(tx_t),
                "tx_pos_m": array_bytes_digest(tx_p),
                "tx_vel_m_s": array_bytes_digest(tx_v),
                "rcv_time_s": array_bytes_digest(rx_t),
                "rcv_pos_m": array_bytes_digest(rx_p),
                "rcv_vel_m_s": array_bytes_digest(rx_v),
                "srp_pos_m": array_bytes_digest(srp),
                "a_fdop": array_bytes_digest(af),
                "a_frr1": array_bytes_digest(af1),
                "a_frr2": array_bytes_digest(af2),
                "fx1_hz": array_bytes_digest(fx1),
                "fx2_hz": array_bytes_digest(fx2),
                "sc0_hz": array_bytes_digest(sc0),
                "scss_hz": array_bytes_digest(scss),
                "extra_pvps": [
                    [k, list(v.shape), array_bytes_digest(v)] for k, v in extras_tuple
                ],
            }
        )


@final
class CPHDRecord(StrictModule, NonTrainableState):
    """Canonical host representation of one CPHD 1.1.0 compensated phase-history file."""

    channels: tuple[CPHDChannelData, ...]
    version: str = eqx.field(static=True)
    domain_type: CPHDDomainType = eqx.field(static=True)
    signal_format: CPHDSignalFormat = eqx.field(static=True)
    phase_sgn: int = eqx.field(static=True)
    collector_name: str = eqx.field(static=True)
    core_name: str = eqx.field(static=True)
    classification: str = eqx.field(static=True)
    release_info: str = eqx.field(static=True)
    header_kv: tuple[tuple[str, str], ...] = eqx.field(static=True)
    xml_metadata: str = eqx.field(static=True)
    resource_manifest: ResourceManifest | None = eqx.field(static=True)
    record_id: str = eqx.field(static=True)

    def __init__(
        self,
        channels: Sequence[CPHDChannelData],
        /,
        *,
        domain_type: CPHDDomainType = "FX",
        signal_format: CPHDSignalFormat = "CF8",
        phase_sgn: int = -1,
        collector_name: str = "PHYDRAX",
        core_name: str = "SYNTHETIC",
        classification: str = "UNCLASSIFIED",
        release_info: str = "UNCLASSIFIED",
        header_kv: Mapping[str, str] | Sequence[tuple[str, str]] = (),
        xml_metadata: str = "",
        resource_manifest: ResourceManifest | None = None,
    ) -> None:
        ch_tuple = tuple(channels)
        if not ch_tuple or not all(isinstance(ch, CPHDChannelData) for ch in ch_tuple):
            raise TypeError(
                "channels must be a non-empty sequence of CPHDChannelData values."
            )
        if len({ch.channel_id for ch in ch_tuple}) != len(ch_tuple):
            raise ValueError("CPHD channel IDs must be unique.")
        dom = parse(domain_type, CPHDDomainType, "domain_type")
        sig_fmt = parse(signal_format, CPHDSignalFormat, "signal_format")
        if phase_sgn not in (-1, 1) or isinstance(phase_sgn, bool):
            raise ValueError("phase_sgn must be +1 or -1.")
        if resource_manifest is not None and not isinstance(
            resource_manifest, ResourceManifest
        ):
            raise TypeError("resource_manifest must be a ResourceManifest or None.")
        raw_kv = (
            list(header_kv.items()) if isinstance(header_kv, Mapping) else list(header_kv)
        )
        kv_tuple = tuple(sorted((str(k).strip(), str(v).strip()) for k, v in raw_kv))
        self.channels = ch_tuple
        self.version = _CPHD_VERSION
        self.domain_type = dom
        self.signal_format = sig_fmt
        self.phase_sgn = phase_sgn
        self.collector_name = str(collector_name).strip() or "PHYDRAX"
        self.core_name = str(core_name).strip() or "SYNTHETIC"
        self.classification = str(classification).strip() or "UNCLASSIFIED"
        self.release_info = str(release_info).strip() or "UNCLASSIFIED"
        self.header_kv = kv_tuple
        self.xml_metadata = str(xml_metadata)
        self.resource_manifest = resource_manifest
        self.record_id = canonical_fingerprint(
            {
                "kind": "cphd-record",
                "version": _CPHD_VERSION,
                "domain_type": dom,
                "signal_format": sig_fmt,
                "phase_sgn": phase_sgn,
                "collector_name": self.collector_name,
                "core_name": self.core_name,
                "channels": [ch.channel_fingerprint for ch in ch_tuple],
            }
        )

    def channel(self, channel_id: str, /) -> CPHDChannelData:
        for ch in self.channels:
            if ch.channel_id == channel_id:
                return ch
        raise KeyError(channel_id)


def _xml_local_name(tag: str, /) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _xml_child(parent: ET.Element, name: str, /) -> ET.Element | None:
    for child in parent:
        if _xml_local_name(child.tag) == name:
            return child
    return None


def _xml_children(parent: ET.Element, name: str, /) -> list[ET.Element]:
    return [child for child in parent if _xml_local_name(child.tag) == name]


def _xml_text(parent: ET.Element, name: str, default: str = "", /) -> str:
    node = _xml_child(parent, name)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def _parse_cphd_header(data: bytes, /) -> tuple[int, dict[str, str]]:
    term_pos = data.find(_SECTION_TERM)
    if term_pos < 0:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD header is missing the required '\\f\\n' section terminator.",
        )
    try:
        header_text = data[:term_pos].decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD header must be valid UTF-8."
        ) from error
    lines = [line for line in header_text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith("CPHD/"):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD file must start with a 'CPHD/<version>' header line.",
        )
    version = lines[0].split("/", 1)[1].strip()
    if version != _CPHD_VERSION:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            f"Unsupported CPHD version {version!r}; only {_CPHD_VERSION!r} is admitted.",
        )
    kv: dict[str, str] = {}
    for line in lines[1:]:
        if ":=" not in line:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Malformed CPHD header KV line: {line!r}.",
            )
        key, val = line.split(":=", 1)
        key_clean = key.strip()
        if not key_clean or key_clean in kv:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Invalid or duplicate CPHD header key {key_clean!r}.",
            )
        kv[key_clean] = val.strip()
    return term_pos + len(_SECTION_TERM), kv


def _header_int(kv: Mapping[str, str], key: str, /) -> int:
    raw = kv.get(key)
    if raw is None:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD header is missing required key {key!r}.",
        )
    try:
        value = int(raw)
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD header key {key!r} must be an integer; got {raw!r}.",
        ) from error
    if value < 0:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD header key {key!r} must be nonnegative.",
        )
    return value


def _slice_cphd_block(data: bytes, offset: int, size: int, name: str, /) -> bytes:
    end = offset + size
    if offset < 0 or size < 0 or end > len(data):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD {name} block [{offset}, {end}) lies outside the {len(data)}-byte file.",
        )
    return data[offset:end]


def _parse_pvp_layout(
    root: ET.Element, num_bytes_pvp: int, /
) -> dict[str, _PVPFieldLayout]:
    pvp_node = _xml_child(root, "PVP")
    if pvp_node is None:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD XML is missing required <PVP> element."
        )
    layouts: dict[str, _PVPFieldLayout] = {}
    for child in pvp_node:
        tag = _xml_local_name(child.tag)
        field_name = _xml_text(child, "Name") if tag == "AddedPVP" else tag
        if not field_name:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE, "CPHD AddedPVP element missing <Name>."
            )
        if field_name in layouts:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Duplicate CPHD PVP field {field_name!r}.",
            )
        try:
            offset_words = int(_xml_text(child, "Offset"))
            size_words = int(_xml_text(child, "Size"))
        except ValueError as error:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Invalid Offset/Size for CPHD PVP field {field_name!r}.",
            ) from error
        fmt = _xml_text(child, "Format")
        if (
            offset_words < 0
            or size_words <= 0
            or (offset_words + size_words) * 8 > num_bytes_pvp
        ):
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"CPHD PVP field {field_name!r} exceeds NumBytesPVP={num_bytes_pvp}.",
            )
        layouts[field_name] = _PVPFieldLayout(field_name, offset_words, size_words, fmt)
        if not (
            (size_words == 1 and fmt == "F8")
            or (
                size_words > 1
                and re.fullmatch(r"(?:[A-Za-z0-9_]+=F8;)+", fmt) is not None
                and fmt.count(";") == size_words
            )
        ):
            raise RFRecordingAdapterError(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"CPHD PVP {field_name!r} uses unsupported non-float64 format {fmt!r}.",
            )
    _check_disjoint_ranges(
        [
            (layout.offset_words, layout.offset_words + layout.size_words)
            for layout in layouts.values()
        ],
        num_bytes_pvp // 8,
        "PVP field",
    )
    return layouts


def _check_disjoint_ranges(
    ranges: list[tuple[int, int]], block_size: int, name: str, /
) -> None:
    previous_end = 0
    for begin, end in sorted(ranges):
        if begin < previous_end or end > block_size:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"CPHD {name} ranges overlap or extend beyond the containing block.",
            )
        previous_end = end


def _parse_cphd_data_section(
    root: ET.Element, /
) -> tuple[CPHDSignalFormat, int, list[_CPHDChannelLayout]]:
    data_node = _xml_child(root, "Data")
    if data_node is None:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD XML is missing required <Data> element."
        )
    if _xml_child(data_node, "SignalCompressionID") is not None:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Compressed CPHD signal blocks are not supported; expected uncompressed signal data.",
        )
    raw_fmt = _xml_text(data_node, "SignalArrayFormat")
    try:
        signal_format = parse(raw_fmt, CPHDSignalFormat, "SignalArrayFormat")
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC, str(error)
        ) from error
    try:
        num_bytes_pvp = int(_xml_text(data_node, "NumBytesPVP"))
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "Invalid CPHD <NumBytesPVP> value."
        ) from error
    if num_bytes_pvp <= 0 or num_bytes_pvp % 8 != 0:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD <NumBytesPVP> must be a positive multiple of 8 bytes.",
        )
    channels: list[_CPHDChannelLayout] = []
    for ch_node in _xml_children(data_node, "Channel"):
        cid = _xml_text(ch_node, "Identifier")
        try:
            nv = int(_xml_text(ch_node, "NumVectors"))
            ns = int(_xml_text(ch_node, "NumSamples"))
            sig_off = int(_xml_text(ch_node, "SignalArrayByteOffset"))
            pvp_off = int(_xml_text(ch_node, "PVPArrayByteOffset"))
        except ValueError as error:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Malformed CPHD channel layout for {cid!r}.",
            ) from error
        if not cid or nv <= 0 or ns <= 0 or sig_off < 0 or pvp_off < 0:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"Invalid CPHD channel dimensions or offsets for {cid!r}.",
            )
        channels.append(_CPHDChannelLayout(cid, nv, ns, sig_off, pvp_off))
    if not channels:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD <Data> declares no channels."
        )
    if len({channel.channel_id for channel in channels}) != len(channels):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD channel identifiers must be unique."
        )
    try:
        channel_count = int(_xml_text(data_node, "NumCPHDChannels"))
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "Invalid CPHD <NumCPHDChannels> value."
        ) from error
    if channel_count != len(channels):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD NumCPHDChannels disagrees with the declared channel layouts.",
        )
    return signal_format, num_bytes_pvp, channels


def _cphd_sample_bytes(signal_format: CPHDSignalFormat, /) -> int:
    match signal_format:
        case "CF8":
            return 8
        case "CI4":
            return 4
        case "CI2":
            return 2
        case _ as unreachable:
            assert_never(unreachable)


def _decode_cphd_signal_bytes(
    raw: bytes, num_vectors: int, num_samples: int, signal_format: CPHDSignalFormat, /
) -> np.ndarray:
    count = num_vectors * num_samples
    match signal_format:
        case "CF8":
            dtype = np.dtype(">f4")
        case "CI4":
            dtype = np.dtype(">i2")
        case "CI2":
            dtype = np.dtype("i1")
        case _ as unreachable:
            assert_never(unreachable)
    iq = np.frombuffer(raw, dtype=dtype, count=2 * count).reshape(
        (num_vectors, num_samples, 2)
    )
    out = np.empty((num_vectors, num_samples), dtype=np.complex64)
    out.real = iq[..., 0]
    out.imag = iq[..., 1]
    return out


def _encode_cphd_signal_bytes(
    signal: np.ndarray, signal_format: CPHDSignalFormat, /
) -> bytes:
    match signal_format:
        case "CF8":
            interleaved = np.empty(signal.shape + (2,), dtype=">f4")
            interleaved[..., 0] = signal.real
            interleaved[..., 1] = signal.imag
            return interleaved.tobytes()
        case "CI4" | "CI2":
            dtype = np.dtype(">i2" if signal_format == "CI4" else "i1")
            info = np.iinfo(dtype)
            if any(
                np.any(component < info.min)
                or np.any(component > info.max)
                or np.any(component != np.rint(component))
                for component in (signal.real, signal.imag)
            ):
                raise ValueError(
                    f"{signal_format} CPHD signal samples must be exact "
                    f"integers within [{info.min}, {info.max}]."
                )
            interleaved = np.empty(signal.shape + (2,), dtype=dtype)
            interleaved[..., 0] = signal.real
            interleaved[..., 1] = signal.imag
            return interleaved.tobytes()
        case _ as unreachable:
            assert_never(unreachable)


def _extract_pvp_field(
    pvp_words: np.ndarray,
    layouts: Mapping[str, _PVPFieldLayout],
    name: str,
    expected_words: int,
    /,
    *,
    required: bool = True,
) -> np.ndarray | None:
    layout = layouts.get(name)
    if layout is None:
        if required:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                f"CPHD PVP layout is missing required field {name!r}.",
            )
        return None
    if layout.size_words != expected_words:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD PVP field {name!r} has size {layout.size_words} words; "
            f"expected {expected_words}.",
        )
    sub = pvp_words[:, layout.offset_words : layout.offset_words + expected_words]
    if expected_words == 1:
        return np.array(sub[:, 0], dtype=np.float64, copy=True)
    return np.array(sub, dtype=np.float64, copy=True)


def _decode_cphd_channel(
    ch: _CPHDChannelLayout,
    pvp_block: bytes,
    signal_block: bytes,
    num_bytes_pvp: int,
    signal_format: CPHDSignalFormat,
    layouts: Mapping[str, _PVPFieldLayout],
    /,
) -> CPHDChannelData:
    pvp_size = ch.num_vectors * num_bytes_pvp
    pvp_end = ch.pvp_byte_offset + pvp_size
    if pvp_end > len(pvp_block):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD PVP slice for channel {ch.channel_id!r} exceeds PVP_BLOCK_SIZE.",
        )
    words_per_vec = num_bytes_pvp // 8
    pvp_words = np.frombuffer(
        pvp_block,
        dtype=">f8",
        count=ch.num_vectors * words_per_vec,
        offset=ch.pvp_byte_offset,
    ).reshape((ch.num_vectors, words_per_vec))
    sample_bytes = _cphd_sample_bytes(signal_format)
    sig_size = ch.num_vectors * ch.num_samples * sample_bytes
    sig_end = ch.signal_byte_offset + sig_size
    if sig_end > len(signal_block):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"CPHD signal slice for channel {ch.channel_id!r} exceeds SIGNAL_BLOCK_SIZE.",
        )
    sig_arr = _decode_cphd_signal_bytes(
        signal_block[ch.signal_byte_offset : sig_end],
        ch.num_vectors,
        ch.num_samples,
        signal_format,
    )
    tx_t = _extract_pvp_field(pvp_words, layouts, "TxTime", 1)
    tx_p = _extract_pvp_field(pvp_words, layouts, "TxPos", 3)
    tx_v = _extract_pvp_field(pvp_words, layouts, "TxVel", 3)
    rx_t = _extract_pvp_field(pvp_words, layouts, "RcvTime", 1)
    rx_p = _extract_pvp_field(pvp_words, layouts, "RcvPos", 3)
    rx_v = _extract_pvp_field(pvp_words, layouts, "RcvVel", 3)
    srp = _extract_pvp_field(pvp_words, layouts, "SRPPos", 3)
    af = _extract_pvp_field(pvp_words, layouts, "aFDOP", 1, required=False)
    af1 = _extract_pvp_field(pvp_words, layouts, "aFRR1", 1, required=False)
    af2 = _extract_pvp_field(pvp_words, layouts, "aFRR2", 1, required=False)
    fx1 = _extract_pvp_field(pvp_words, layouts, "FX1", 1)
    fx2 = _extract_pvp_field(pvp_words, layouts, "FX2", 1)
    sc0 = _extract_pvp_field(pvp_words, layouts, "SC0", 1)
    scss = _extract_pvp_field(pvp_words, layouts, "SCSS", 1)
    core_names = {
        "TxTime",
        "TxPos",
        "TxVel",
        "RcvTime",
        "RcvPos",
        "RcvVel",
        "SRPPos",
        "aFDOP",
        "aFRR1",
        "aFRR2",
        "FX1",
        "FX2",
        "SC0",
        "SCSS",
    }
    extras: dict[str, np.ndarray] = {}
    for fname, flayout in sorted(layouts.items()):
        if fname in core_names:
            continue
        sub = pvp_words[
            :, flayout.offset_words : flayout.offset_words + flayout.size_words
        ]
        extras[fname] = (
            np.array(sub[:, 0], dtype=np.float64, copy=True)
            if flayout.size_words == 1
            else np.array(sub, dtype=np.float64, copy=True)
        )
    if (
        tx_t is None
        or tx_p is None
        or tx_v is None
        or rx_t is None
        or rx_p is None
        or rx_v is None
        or srp is None
        or fx1 is None
        or fx2 is None
        or sc0 is None
        or scss is None
    ):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD PVP missing one or more mandatory kinematic/frequency arrays.",
        )
    return CPHDChannelData(
        ch.channel_id,
        sig_arr,
        tx_time_s=tx_t,
        tx_pos_m=tx_p,
        tx_vel_m_s=tx_v,
        rcv_time_s=rx_t,
        rcv_pos_m=rx_p,
        rcv_vel_m_s=rx_v,
        srp_pos_m=srp,
        a_fdop=af,
        a_frr1=af1,
        a_frr2=af2,
        fx1_hz=fx1,
        fx2_hz=fx2,
        sc0_hz=sc0,
        scss_hz=scss,
        extra_pvps=extras,
    )


def decode_cphd_bytes(
    data: bytes,
    /,
    *,
    limits: ResourceLimits | None = None,
    resource_manifest: ResourceManifest | None = None,
) -> tuple[CPHDRecord, AdapterReport]:
    """Decode bounded CPHD 1.1.0 bytes into a canonical ``CPHDRecord``."""
    resolved_limits = _resolve_limits(limits)
    try:
        bounded = bounded_resource_from_bytes(data, limits=resolved_limits)
    except ResourceReadError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, str(error)
        ) from error
    header_end, kv = _parse_cphd_header(bounded.data)
    xml_offset = _header_int(kv, "XML_BLOCK_BYTE_OFFSET")
    xml_size = _header_int(kv, "XML_BLOCK_SIZE")
    xml_end = xml_offset + xml_size
    pvp_offset = _header_int(kv, "PVP_BLOCK_BYTE_OFFSET")
    pvp_size = _header_int(kv, "PVP_BLOCK_SIZE")
    signal_offset = _header_int(kv, "SIGNAL_BLOCK_BYTE_OFFSET")
    signal_size = _header_int(kv, "SIGNAL_BLOCK_SIZE")
    if (
        xml_offset < header_end
        or bounded.data[xml_end : xml_end + len(_SECTION_TERM)] != _SECTION_TERM
        or pvp_offset < xml_end + len(_SECTION_TERM)
        or signal_offset < pvp_offset + pvp_size
    ):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "CPHD header and data blocks overlap, are unordered, or lack the XML terminator.",
        )
    xml_bytes = _slice_cphd_block(bounded.data, xml_offset, xml_size, "XML")
    pvp_bytes = _slice_cphd_block(bounded.data, pvp_offset, pvp_size, "PVP")
    sig_bytes = _slice_cphd_block(bounded.data, signal_offset, signal_size, "SIGNAL")
    try:
        xml_res = bounded_resource_from_bytes(xml_bytes, limits=resolved_limits)
        decoded_xml = decode_xml_resource(xml_res)
    except ResourceReadError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, str(error)
        ) from error
    root = decoded_xml.root
    if _xml_local_name(root.tag) != "CPHD":
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD XML root element must be <CPHD>."
        )
    global_node = _xml_child(root, "Global")
    if global_node is None:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "CPHD XML missing <Global> section."
        )
    try:
        domain_type = parse(
            _xml_text(global_node, "DomainType"), CPHDDomainType, "DomainType"
        )
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC, str(error)
        ) from error
    sgn_text = _xml_text(global_node, "SGN")
    try:
        phase_sgn = int(sgn_text)
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, f"Invalid CPHD Global/SGN {sgn_text!r}."
        ) from error
    coll_node = _xml_child(root, "CollectionID")
    collector = (
        _xml_text(coll_node, "CollectorName", "PHYDRAX")
        if coll_node is not None
        else "PHYDRAX"
    )
    core_name = (
        _xml_text(coll_node, "CoreName", "SYNTHETIC")
        if coll_node is not None
        else "SYNTHETIC"
    )
    signal_format, num_bytes_pvp, ch_layouts = _parse_cphd_data_section(root)
    pvp_layouts = _parse_pvp_layout(root, num_bytes_pvp)
    _check_disjoint_ranges(
        [
            (ch.pvp_byte_offset, ch.pvp_byte_offset + ch.num_vectors * num_bytes_pvp)
            for ch in ch_layouts
        ],
        pvp_size,
        "channel PVP",
    )
    sample_bytes = _cphd_sample_bytes(signal_format)
    _check_disjoint_ranges(
        [
            (
                ch.signal_byte_offset,
                ch.signal_byte_offset + ch.num_vectors * ch.num_samples * sample_bytes,
            )
            for ch in ch_layouts
        ],
        signal_size,
        "channel signal",
    )
    if resource_manifest is not None and (
        resource_manifest.content_sha256 != bounded.manifest.content_sha256
        or resource_manifest.size_bytes != bounded.manifest.size_bytes
    ):
        raise RFRecordingAdapterError(
            AdapterStatus.INCONSISTENT_SOURCE,
            "CPHD resource manifest does not identify these bytes.",
        )
    channels = tuple(
        _decode_cphd_channel(
            ch, pvp_bytes, sig_bytes, num_bytes_pvp, signal_format, pvp_layouts
        )
        for ch in ch_layouts
    )
    manifest = resource_manifest if resource_manifest is not None else bounded.manifest
    record = CPHDRecord(
        channels,
        domain_type=domain_type,
        signal_format=signal_format,
        phase_sgn=phase_sgn,
        collector_name=collector,
        core_name=core_name,
        classification=kv.get("CLASSIFICATION", "UNCLASSIFIED"),
        release_info=kv.get("RELEASE_INFO", "UNCLASSIFIED"),
        header_kv=kv,
        xml_metadata=xml_bytes.decode("utf-8", errors="strict"),
        resource_manifest=manifest,
    )
    source_id = canonical_fingerprint(
        {
            "kind": "cphd-source",
            "content_sha256": manifest.content_sha256,
            "size_bytes": manifest.size_bytes,
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "cphd",
        "phydrax-cphd-record",
        source_id=source_id,
        target_id=record.record_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            "cphd", qualifiers={"profile": "cphd-1.1.0-uncompressed"}
        ),
        target_profile=AdapterFormatProfile("phydrax-cphd-record"),
        preserved_fields=(
            "header_kv",
            "xml_metadata",
            "pvp_kinematics_and_frequencies",
            "signal_iq",
        ),
        assumptions=(
            "Uncompressed CPHD subset with float64 per-vector parameters",
            "Host-only bounded decoding with XML entity preflight",
        ),
        requirements=(AdapterRequirement(_CAP_CPHD_PHASE_HISTORY.semantic_id),),
        capabilities=(_CAP_CPHD_PHASE_HISTORY,),
    )
    return record, report


def _build_pvp_schema_for_record(
    record: CPHDRecord, /
) -> tuple[list[_PVPFieldLayout], int]:
    extra_shapes: dict[str, int] = {}
    for ch in record.channels:
        for ename, earr in ch.extra_pvps:
            words = 1 if earr.ndim == 1 else earr.shape[1]
            if ename in extra_shapes and extra_shapes[ename] != words:
                raise ValueError(
                    f"Extra PVP {ename!r} has inconsistent width across CPHD channels."
                )
            extra_shapes[ename] = words
    layouts: list[_PVPFieldLayout] = []
    offset = 0
    for name, size_words, fmt in _STANDARD_PVP_SPEC:
        layouts.append(_PVPFieldLayout(name, offset, size_words, fmt))
        offset += size_words
    for ename in sorted(extra_shapes):
        if any(ename not in dict(ch.extra_pvps) for ch in record.channels):
            raise ValueError(
                f"Extra PVP {ename!r} must be defined for every CPHD channel."
            )
        words = extra_shapes[ename]
        fmt = "F8" if words == 1 else ";".join(f"V{i}=F8" for i in range(words)) + ";"
        layouts.append(_PVPFieldLayout(ename, offset, words, fmt))
        offset += words
    return layouts, offset * 8


def _encode_channel_pvp(
    ch: CPHDChannelData, layouts: Sequence[_PVPFieldLayout], num_bytes_pvp: int, /
) -> bytes:
    words_per_vec = num_bytes_pvp // 8
    table = np.zeros((ch.num_vectors, words_per_vec), dtype=">f8")
    core_map: dict[str, np.ndarray] = {
        "TxTime": ch.tx_time_s,
        "TxPos": ch.tx_pos_m,
        "TxVel": ch.tx_vel_m_s,
        "RcvTime": ch.rcv_time_s,
        "RcvPos": ch.rcv_pos_m,
        "RcvVel": ch.rcv_vel_m_s,
        "SRPPos": ch.srp_pos_m,
        "aFDOP": ch.a_fdop,
        "aFRR1": ch.a_frr1,
        "aFRR2": ch.a_frr2,
        "FX1": ch.fx1_hz,
        "FX2": ch.fx2_hz,
        "SC0": ch.sc0_hz,
        "SCSS": ch.scss_hz,
    }
    extra_map = dict(ch.extra_pvps)
    for layout in layouts:
        arr = core_map.get(layout.name, extra_map.get(layout.name))
        if arr is None:
            continue
        if layout.size_words == 1:
            table[:, layout.offset_words] = arr.reshape((ch.num_vectors,))
        else:
            table[:, layout.offset_words : layout.offset_words + layout.size_words] = arr
    return table.tobytes()


def _build_cphd_xml(
    record: CPHDRecord,
    pvp_layouts: Sequence[_PVPFieldLayout],
    num_bytes_pvp: int,
    ch_offsets: Sequence[tuple[int, int]],
    /,
) -> bytes:
    standard_names = {name for name, _, _ in _STANDARD_PVP_SPEC}
    root = ET.Element("CPHD", {"xmlns": _CPHD_XMLNS})
    coll = ET.SubElement(root, "CollectionID")
    ET.SubElement(coll, "CollectorName").text = record.collector_name
    ET.SubElement(coll, "CoreName").text = record.core_name
    ET.SubElement(coll, "CollectType").text = "MONOSTATIC"
    glob = ET.SubElement(root, "Global")
    ET.SubElement(glob, "DomainType").text = record.domain_type
    ET.SubElement(glob, "SGN").text = "+1" if record.phase_sgn > 0 else "-1"
    ch_meta = ET.SubElement(root, "Channel")
    ET.SubElement(ch_meta, "RefChId").text = record.channels[0].channel_id
    data_el = ET.SubElement(root, "Data")
    ET.SubElement(data_el, "SignalArrayFormat").text = record.signal_format
    ET.SubElement(data_el, "NumBytesPVP").text = str(num_bytes_pvp)
    ET.SubElement(data_el, "NumCPHDChannels").text = str(len(record.channels))
    for ch, (pvp_off, sig_off) in zip(record.channels, ch_offsets, strict=True):
        cel = ET.SubElement(data_el, "Channel")
        ET.SubElement(cel, "Identifier").text = ch.channel_id
        ET.SubElement(cel, "NumVectors").text = str(ch.num_vectors)
        ET.SubElement(cel, "NumSamples").text = str(ch.num_samples)
        ET.SubElement(cel, "SignalArrayByteOffset").text = str(sig_off)
        ET.SubElement(cel, "PVPArrayByteOffset").text = str(pvp_off)
    pvp_el = ET.SubElement(root, "PVP")
    for layout in pvp_layouts:
        if layout.name in standard_names:
            fel = ET.SubElement(pvp_el, layout.name)
        else:
            fel = ET.SubElement(pvp_el, "AddedPVP")
            ET.SubElement(fel, "Name").text = layout.name
        ET.SubElement(fel, "Offset").text = str(layout.offset_words)
        ET.SubElement(fel, "Size").text = str(layout.size_words)
        ET.SubElement(fel, "Format").text = layout.fmt
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def encode_cphd_bytes(record: CPHDRecord, /) -> bytes:
    """Serialize one ``CPHDRecord`` into canonical CPHD 1.1.0 bytes."""
    if not isinstance(record, CPHDRecord):
        raise TypeError("record must be a CPHDRecord.")
    pvp_layouts, num_bytes_pvp = _build_pvp_schema_for_record(record)
    pvp_chunks: list[bytes] = []
    sig_chunks: list[bytes] = []
    ch_offsets: list[tuple[int, int]] = []
    pvp_cursor = 0
    sig_cursor = 0
    for ch in record.channels:
        pvp_chunk = _encode_channel_pvp(ch, pvp_layouts, num_bytes_pvp)
        sig_chunk = _encode_cphd_signal_bytes(ch.signal, record.signal_format)
        ch_offsets.append((pvp_cursor, sig_cursor))
        pvp_chunks.append(pvp_chunk)
        sig_chunks.append(sig_chunk)
        pvp_cursor += len(pvp_chunk)
        sig_cursor += len(sig_chunk)
    pvp_block = b"".join(pvp_chunks)
    sig_block = b"".join(sig_chunks)
    xml_block = _build_cphd_xml(record, pvp_layouts, num_bytes_pvp, ch_offsets)
    if record.xml_metadata and record.xml_metadata.encode("utf-8") != xml_block:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Canonical CPHD export would discard or change source XML metadata.",
        )

    def _build_header(xml_off: int, pvp_off: int, sig_off: int) -> bytes:
        lines = [
            f"CPHD/{_CPHD_VERSION}",
            f"XML_BLOCK_SIZE := {len(xml_block)}",
            f"XML_BLOCK_BYTE_OFFSET := {xml_off}",
            f"PVP_BLOCK_SIZE := {len(pvp_block)}",
            f"PVP_BLOCK_BYTE_OFFSET := {pvp_off}",
            f"SIGNAL_BLOCK_SIZE := {len(sig_block)}",
            f"SIGNAL_BLOCK_BYTE_OFFSET := {sig_off}",
            f"CLASSIFICATION := {record.classification}",
            f"RELEASE_INFO := {record.release_info}",
        ]
        return ("\n".join(lines) + "\n").encode("utf-8") + _SECTION_TERM

    # Fixed-point header length resolution so byte offsets stay exact.
    xml_off = 0
    header_bytes = b""
    for _ in range(4):
        pvp_off = xml_off + len(xml_block) + len(_SECTION_TERM)
        sig_off = pvp_off + len(pvp_block)
        header_bytes = _build_header(xml_off, pvp_off, sig_off)
        if len(header_bytes) == xml_off:
            break
        xml_off = len(header_bytes)
    pvp_off = xml_off + len(xml_block) + len(_SECTION_TERM)
    sig_off = pvp_off + len(pvp_block)
    header_bytes = _build_header(xml_off, pvp_off, sig_off)
    if len(header_bytes) != xml_off:
        raise RuntimeError("CPHD header offset fixed-point failed to stabilize.")
    if record.header_kv and dict(record.header_kv) != _parse_cphd_header(header_bytes)[1]:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Canonical CPHD export would discard or change source header metadata.",
        )
    return header_bytes + xml_block + _SECTION_TERM + pvp_block + sig_block


def read_cphd(
    path: str | os.PathLike[str],
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
) -> tuple[CPHDRecord, AdapterReport]:
    """Read one bounded CPHD 1.1.0 file from disk beneath ``trusted_root``."""
    resolved_limits = _resolve_limits(limits)
    resource = _read_bounded_file(path, trusted_root, resolved_limits)
    return decode_cphd_bytes(
        resource.data, limits=resolved_limits, resource_manifest=resource.manifest
    )


def write_cphd(
    record: CPHDRecord,
    path: str | os.PathLike[str],
    /,
    *,
    mode: PublicationMode = "exclusive",
    limits: ResourceLimits | None = None,
) -> tuple[PublicationReceipt, AdapterReport]:
    """Serialize one ``CPHDRecord`` to canonical CPHD 1.1.0 and publish atomically."""
    resolved_limits = _resolve_limits(limits)
    pub_mode = parse(mode, PublicationMode, "mode")
    payload = encode_cphd_bytes(record)
    if len(payload) > resolved_limits.max_bytes:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"Serialized CPHD payload ({len(payload)} bytes) exceeds "
            f"max_bytes={resolved_limits.max_bytes}.",
        )
    receipt = publish_bytes(
        path, payload, maximum_bytes=resolved_limits.max_bytes, mode=pub_mode
    )
    target_id = canonical_fingerprint(
        {
            "kind": "cphd-output",
            "content_sha256": receipt.content_sha256,
            "size_bytes": receipt.size_bytes,
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-cphd-record",
        "cphd",
        source_id=record.record_id,
        target_id=target_id,
        stage="export",
        source_profile=AdapterFormatProfile("phydrax-cphd-record"),
        target_profile=AdapterFormatProfile(
            "cphd", qualifiers={"profile": "cphd-1.1.0-uncompressed"}
        ),
        preserved_fields=(
            "header_kv",
            "xml_metadata",
            "pvp_kinematics_and_frequencies",
            "signal_iq",
        ),
        assumptions=("Atomic publication through publish_bytes",),
        requirements=(AdapterRequirement(_CAP_CPHD_PHASE_HISTORY.semantic_id),),
        capabilities=(_CAP_CPHD_PHASE_HISTORY,),
    )
    return receipt, report


# ---------------------------------------------------------------------------
# SigMF Data Model, Encoder, and Bounded Decoder.
# ---------------------------------------------------------------------------


def _sigmf_dtype_info(datatype: SigMFDatatype, /) -> tuple[np.dtype[Any], bool, int]:
    """Return ``(scalar_numpy_dtype, is_complex, bytes_per_sample)``."""
    match datatype:
        case "cf32_le":
            return np.dtype("<f4"), True, 8
        case "cf32_be":
            return np.dtype(">f4"), True, 8
        case "cf64_le":
            return np.dtype("<f8"), True, 16
        case "cf64_be":
            return np.dtype(">f8"), True, 16
        case "ci16_le":
            return np.dtype("<i2"), True, 4
        case "ci16_be":
            return np.dtype(">i2"), True, 4
        case "ci8":
            return np.dtype("i1"), True, 2
        case "rf32_le":
            return np.dtype("<f4"), False, 4
        case "rf32_be":
            return np.dtype(">f4"), False, 4
        case "rf64_le":
            return np.dtype("<f8"), False, 8
        case "rf64_be":
            return np.dtype(">f8"), False, 8
        case "ri16_le":
            return np.dtype("<i2"), False, 2
        case "ri16_be":
            return np.dtype(">i2"), False, 2
        case "ri8":
            return np.dtype("i1"), False, 1
        case _ as unreachable:
            assert_never(unreachable)


def _decode_sigmf_samples(
    raw: bytes, datatype: SigMFDatatype, num_channels: int, /
) -> np.ndarray:
    scalar_dtype, is_complex, item_bytes = _sigmf_dtype_info(datatype)
    frame_bytes = item_bytes * num_channels
    if len(raw) % frame_bytes != 0:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"SigMF data byte length ({len(raw)}) is not a multiple of "
            f"frame size ({frame_bytes} bytes for {datatype} x {num_channels} ch).",
        )
    num_frames = len(raw) // frame_bytes
    if is_complex:
        scalars = np.frombuffer(raw, dtype=scalar_dtype).reshape(
            (num_frames, num_channels, 2)
        )
        arr = np.empty(
            (num_frames, num_channels),
            dtype=(np.complex128 if scalar_dtype.itemsize == 8 else np.complex64),
        )
        arr.real = scalars[..., 0]
        arr.imag = scalars[..., 1]
    else:
        arr = np.array(
            np.frombuffer(raw, dtype=scalar_dtype).reshape((num_frames, num_channels)),
            copy=True,
        )
    if num_channels == 1:
        arr = arr[:, 0]
    arr.setflags(write=False)
    return arr


def _encode_sigmf_samples(
    samples: np.ndarray, datatype: SigMFDatatype, num_channels: int, /
) -> bytes:
    scalar_dtype, is_complex, _ = _sigmf_dtype_info(datatype)
    view = samples[:, None] if num_channels == 1 else samples
    if is_complex:
        interleaved = np.empty(view.shape + (2,), dtype=scalar_dtype)
        if scalar_dtype.kind == "i":
            info = np.iinfo(scalar_dtype)
            re = np.rint(view.real)
            im = np.rint(view.imag)
            if (
                np.any(re < info.min)
                or np.any(re > info.max)
                or np.any(im < info.min)
                or np.any(im > info.max)
                or np.any(re != view.real)
                or np.any(im != view.imag)
            ):
                raise ValueError(
                    f"SigMF {datatype} samples must be exact integers within [{info.min}, {info.max}]."
                )
            interleaved[..., 0] = re.astype(scalar_dtype)
            interleaved[..., 1] = im.astype(scalar_dtype)
        else:
            interleaved[..., 0] = view.real.astype(scalar_dtype)
            interleaved[..., 1] = view.imag.astype(scalar_dtype)
        return interleaved.tobytes()
    if np.iscomplexobj(view):
        raise TypeError(
            f"Real SigMF datatype {datatype!r} cannot encode complex samples."
        )
    return np.asarray(view, dtype=scalar_dtype).tobytes()


@final
class SigMFCapture(StrictModule, NonTrainableState):
    """One SigMF ``captures`` segment metadata entry."""

    sample_start: int = eqx.field(static=True)
    frequency_hz: float | None = eqx.field(static=True)
    datetime_utc: str | None = eqx.field(static=True)
    global_index: int | None = eqx.field(static=True)
    header_bytes: int = eqx.field(static=True)
    extra_json: str = eqx.field(static=True)

    def __init__(
        self,
        sample_start: int = 0,
        *,
        frequency_hz: float | None = None,
        datetime_utc: str | None = None,
        global_index: int | None = None,
        header_bytes: int = 0,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        if (
            isinstance(sample_start, bool)
            or not isinstance(sample_start, int)
            or sample_start < 0
        ):
            raise ValueError("SigMF capture sample_start must be a nonnegative integer.")
        if (
            isinstance(header_bytes, bool)
            or not isinstance(header_bytes, int)
            or header_bytes < 0
        ):
            raise ValueError("SigMF capture header_bytes must be a nonnegative integer.")
        freq = None if frequency_hz is None else float(frequency_hz)
        if freq is not None and not math.isfinite(freq):
            raise ValueError("SigMF capture frequency_hz must be finite.")
        gidx = None if global_index is None else int(global_index)
        self.sample_start = sample_start
        self.frequency_hz = freq
        self.datetime_utc = None if datetime_utc is None else str(datetime_utc)
        self.global_index = gidx
        self.header_bytes = header_bytes
        self.extra_json = _sigmf_extra_json(extra, _SIGMF_CAPTURE_FIELDS)

    def to_sigmf_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(json.loads(self.extra_json))
        out["core:sample_start"] = self.sample_start
        if self.frequency_hz is not None:
            out["core:frequency"] = self.frequency_hz
        if self.datetime_utc is not None:
            out["core:datetime"] = self.datetime_utc
        if self.global_index is not None:
            out["core:global_index"] = self.global_index
        if self.header_bytes > 0:
            out["core:header_bytes"] = self.header_bytes
        return out


@final
class SigMFAnnotation(StrictModule, NonTrainableState):
    """One SigMF ``annotations`` time/frequency region entry."""

    sample_start: int = eqx.field(static=True)
    sample_count: int | None = eqx.field(static=True)
    freq_lower_edge_hz: float | None = eqx.field(static=True)
    freq_upper_edge_hz: float | None = eqx.field(static=True)
    label: str | None = eqx.field(static=True)
    comment: str | None = eqx.field(static=True)
    extra_json: str = eqx.field(static=True)

    def __init__(
        self,
        sample_start: int,
        *,
        sample_count: int | None = None,
        freq_lower_edge_hz: float | None = None,
        freq_upper_edge_hz: float | None = None,
        label: str | None = None,
        comment: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        if (
            isinstance(sample_start, bool)
            or not isinstance(sample_start, int)
            or sample_start < 0
        ):
            raise ValueError(
                "SigMF annotation sample_start must be a nonnegative integer."
            )
        sc: int | None = None
        if sample_count is not None:
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count < 0
            ):
                raise ValueError(
                    "SigMF annotation sample_count must be a nonnegative integer."
                )
            sc = sample_count
        f_lo = None if freq_lower_edge_hz is None else float(freq_lower_edge_hz)
        f_hi = None if freq_upper_edge_hz is None else float(freq_upper_edge_hz)
        if f_lo is not None and not math.isfinite(f_lo):
            raise ValueError("SigMF annotation freq_lower_edge_hz must be finite.")
        if f_hi is not None and not math.isfinite(f_hi):
            raise ValueError("SigMF annotation freq_upper_edge_hz must be finite.")
        if f_lo is not None and f_hi is not None and f_lo > f_hi:
            raise ValueError(
                "SigMF annotation freq_lower_edge_hz must not exceed freq_upper_edge_hz."
            )
        self.sample_start = sample_start
        self.sample_count = sc
        self.freq_lower_edge_hz = f_lo
        self.freq_upper_edge_hz = f_hi
        self.label = None if label is None else str(label)
        self.comment = None if comment is None else str(comment)
        self.extra_json = _sigmf_extra_json(extra, _SIGMF_ANNOTATION_FIELDS)

    def to_sigmf_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(json.loads(self.extra_json))
        out["core:sample_start"] = self.sample_start
        if self.sample_count is not None:
            out["core:sample_count"] = self.sample_count
        if self.freq_lower_edge_hz is not None:
            out["core:freq_lower_edge"] = self.freq_lower_edge_hz
        if self.freq_upper_edge_hz is not None:
            out["core:freq_upper_edge"] = self.freq_upper_edge_hz
        if self.label is not None:
            out["core:label"] = self.label
        if self.comment is not None:
            out["core:comment"] = self.comment
        return out


@final
class SigMFRecord(StrictModule, NonTrainableState):
    """Canonical host representation of one SigMF recording (meta + binary samples)."""

    samples: np.ndarray
    datatype: SigMFDatatype = eqx.field(static=True)
    version: str = eqx.field(static=True)
    sample_rate_hz: float | None = eqx.field(static=True)
    num_channels: int = eqx.field(static=True)
    data_sha512: str = eqx.field(static=True)
    description: str = eqx.field(static=True)
    author: str = eqx.field(static=True)
    hardware: str = eqx.field(static=True)
    captures: tuple[SigMFCapture, ...] = eqx.field(static=True)
    annotations: tuple[SigMFAnnotation, ...] = eqx.field(static=True)
    global_extra_json: str = eqx.field(static=True)
    meta_manifest: ResourceManifest | None = eqx.field(static=True)
    data_manifest: ResourceManifest | None = eqx.field(static=True)
    record_id: str = eqx.field(static=True)

    def __init__(
        self,
        samples: ArrayLike,
        datatype: SigMFDatatype = "cf32_le",
        /,
        *,
        version: str = "1.2.0",
        sample_rate_hz: float | None = None,
        description: str = "",
        author: str = "",
        hardware: str = "",
        captures: Sequence[SigMFCapture] = (),
        annotations: Sequence[SigMFAnnotation] = (),
        global_extra: Mapping[str, Any] | None = None,
        data_sha512: str | None = None,
        meta_manifest: ResourceManifest | None = None,
        data_manifest: ResourceManifest | None = None,
    ) -> None:
        dt = parse(datatype, SigMFDatatype, "datatype")
        scalar_dtype, is_complex, _ = _sigmf_dtype_info(dt)
        raw = np.asarray(samples)
        if raw.ndim not in (1, 2) or raw.shape[0] <= 0:
            raise ValueError("SigMF samples must be a non-empty 1D or 2D array.")
        if raw.dtype.kind not in ("i", "u", "f", "c"):
            raise TypeError("SigMF samples must be numeric.")
        if raw.ndim == 2 and raw.shape[1] == 1:
            raw = raw[:, 0]
        num_ch = 1 if raw.ndim == 1 else raw.shape[1]
        if num_ch <= 0:
            raise ValueError("SigMF num_channels must be positive.")
        if is_complex:
            target_dt = np.complex128 if scalar_dtype.itemsize == 8 else np.complex64
            if scalar_dtype.kind == "i":
                info = np.iinfo(scalar_dtype)
                if any(
                    np.any(component < info.min)
                    or np.any(component > info.max)
                    or np.any(component != np.rint(component))
                    for component in (raw.real, raw.imag)
                ):
                    raise ValueError(
                        f"SigMF {dt} requires exact in-range integer samples."
                    )
            arr = raw.astype(target_dt, copy=True)
            if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
                raise ValueError("SigMF complex samples must be finite.")
        else:
            if np.iscomplexobj(raw):
                raise TypeError(
                    f"Real SigMF datatype {dt!r} cannot store complex samples."
                )
            if scalar_dtype.kind == "i":
                info = np.iinfo(scalar_dtype)
                if (
                    np.any(raw < info.min)
                    or np.any(raw > info.max)
                    or np.any(raw != np.rint(raw))
                ):
                    raise ValueError(
                        f"SigMF {dt} requires exact in-range integer samples."
                    )
            arr = raw.astype(scalar_dtype, copy=True)
            if scalar_dtype.kind == "f" and not np.all(np.isfinite(arr)):
                raise ValueError(
                    "SigMF floating samples must be finite in the stored dtype."
                )
        arr.setflags(write=False)
        fs: float | None = None
        if sample_rate_hz is not None:
            fs = float(sample_rate_hz)
            if not math.isfinite(fs) or fs <= 0.0:
                raise ValueError("SigMF sample_rate_hz must be finite and positive.")
        caps = tuple(captures) if captures else (SigMFCapture(0),)
        annots = tuple(annotations)
        if not all(isinstance(c, SigMFCapture) for c in caps):
            raise TypeError("captures must contain SigMFCapture values.")
        if not all(isinstance(a, SigMFAnnotation) for a in annots):
            raise TypeError("annotations must contain SigMFAnnotation values.")
        if any(c.header_bytes for c in caps):
            raise ValueError(
                "SigMF capture headers are outside the contiguous IQ profile."
            )
        if any(c.sample_start >= raw.shape[0] for c in caps) or any(
            end.sample_start <= start.sample_start for start, end in zip(caps, caps[1:])
        ):
            raise ValueError(
                "SigMF capture starts must be ordered, unique and inside the recording."
            )
        if any(
            a.sample_start >= raw.shape[0]
            or (
                a.sample_count is not None
                and a.sample_start + a.sample_count > raw.shape[0]
            )
            for a in annots
        ):
            raise ValueError("SigMF annotations must lie inside the recording.")
        if meta_manifest is not None and not isinstance(meta_manifest, ResourceManifest):
            raise TypeError("meta_manifest must be a ResourceManifest or None.")
        if data_manifest is not None and not isinstance(data_manifest, ResourceManifest):
            raise TypeError("data_manifest must be a ResourceManifest or None.")
        encoded_bytes = _encode_sigmf_samples(arr, dt, num_ch)
        computed_sha512 = hashlib.sha512(encoded_bytes).hexdigest()
        if data_sha512 is not None and data_sha512.lower() != computed_sha512:
            raise ValueError("Provided data_sha512 does not match encoded SigMF samples.")
        if (
            not isinstance(version, str)
            or re.fullmatch(r"1\.[0-9]+\.[0-9]+", version) is None
        ):
            raise ValueError("SigMF core:version must name a supported 1.x release.")
        extra_json = _sigmf_extra_json(global_extra, _SIGMF_GLOBAL_FIELDS)
        self.samples = arr
        self.datatype = dt
        self.version = version
        self.sample_rate_hz = fs
        self.num_channels = num_ch
        self.data_sha512 = computed_sha512
        self.description = str(description)
        self.author = str(author)
        self.hardware = str(hardware)
        self.captures = caps
        self.annotations = annots
        self.global_extra_json = extra_json
        self.meta_manifest = meta_manifest
        self.data_manifest = data_manifest
        self.record_id = canonical_fingerprint(
            {
                "kind": "sigmf-record",
                "datatype": dt,
                "version": version,
                "sample_rate_hz": fs,
                "num_channels": num_ch,
                "data_sha512": computed_sha512,
                "description": self.description,
                "author": self.author,
                "hardware": self.hardware,
                "global_extra": extra_json,
                "captures": [c.to_sigmf_dict() for c in caps],
                "annotations": [a.to_sigmf_dict() for a in annots],
            }
        )


_SIGMF_GLOBAL_FIELDS = frozenset(
    {
        "core:datatype",
        "core:version",
        "core:sample_rate",
        "core:sha512",
        "core:num_channels",
        "core:trailing_bytes",
        "core:description",
        "core:author",
        "core:hw",
        "core:metadata_only",
        "core:dataset",
        "core:offset",
    }
)
_SIGMF_CAPTURE_FIELDS = frozenset(
    {
        "core:sample_start",
        "core:frequency",
        "core:datetime",
        "core:global_index",
        "core:header_bytes",
    }
)
_SIGMF_ANNOTATION_FIELDS = frozenset(
    {
        "core:sample_start",
        "core:sample_count",
        "core:freq_lower_edge",
        "core:freq_upper_edge",
        "core:label",
        "core:comment",
    }
)


def _sigmf_extra_json(
    extra: Mapping[str, Any] | None, owned_fields: frozenset[str], /
) -> str:
    values = {} if extra is None else dict(extra)
    if collisions := owned_fields.intersection(values):
        raise ValueError(f"SigMF extra metadata cannot override {sorted(collisions)!r}.")
    return canonical_json(values)


def _sigmf_pair_paths(path: str | os.PathLike[str], /) -> tuple[Path, Path]:
    raw = Path(os.fspath(path))
    name = raw.name
    if name.endswith(".sigmf-meta"):
        stem = name[: -len(".sigmf-meta")]
        return raw, raw.with_name(f"{stem}.sigmf-data")
    if name.endswith(".sigmf-data"):
        stem = name[: -len(".sigmf-data")]
        return raw.with_name(f"{stem}.sigmf-meta"), raw
    return raw.with_name(f"{name}.sigmf-meta"), raw.with_name(f"{name}.sigmf-data")


def _parse_sigmf_captures(raw_captures: Any, /) -> tuple[SigMFCapture, ...]:
    if not isinstance(raw_captures, list):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "SigMF 'captures' must be a JSON array."
        )
    parsed: list[SigMFCapture] = []
    for entry in raw_captures:
        if not isinstance(entry, dict) or "core:sample_start" not in entry:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                "Every SigMF capture must be an object containing 'core:sample_start'.",
            )
        extra = {k: v for k, v in entry.items() if k not in _SIGMF_CAPTURE_FIELDS}
        parsed.append(
            SigMFCapture(
                sample_start=entry["core:sample_start"],
                frequency_hz=entry.get("core:frequency"),
                datetime_utc=entry.get("core:datetime"),
                global_index=entry.get("core:global_index"),
                header_bytes=entry.get("core:header_bytes", 0),
                extra=extra,
            )
        )
    return tuple(parsed)


def _parse_sigmf_annotations(raw_annotations: Any, /) -> tuple[SigMFAnnotation, ...]:
    if not isinstance(raw_annotations, list):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, "SigMF 'annotations' must be a JSON array."
        )
    parsed: list[SigMFAnnotation] = []
    for entry in raw_annotations:
        if not isinstance(entry, dict) or "core:sample_start" not in entry:
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                "Every SigMF annotation must be an object containing 'core:sample_start'.",
            )
        extra = {k: v for k, v in entry.items() if k not in _SIGMF_ANNOTATION_FIELDS}
        parsed.append(
            SigMFAnnotation(
                sample_start=entry["core:sample_start"],
                sample_count=entry.get("core:sample_count"),
                freq_lower_edge_hz=entry.get("core:freq_lower_edge"),
                freq_upper_edge_hz=entry.get("core:freq_upper_edge"),
                label=entry.get("core:label"),
                comment=entry.get("core:comment"),
                extra=extra,
            )
        )
    return tuple(parsed)


def _build_sigmf_meta_bytes(record: SigMFRecord, /) -> bytes:
    glob: dict[str, Any] = dict(json.loads(record.global_extra_json))
    glob["core:datatype"] = record.datatype
    glob["core:version"] = record.version
    glob["core:sha512"] = record.data_sha512
    if record.sample_rate_hz is not None:
        glob["core:sample_rate"] = record.sample_rate_hz
    if record.num_channels != 1:
        glob["core:num_channels"] = record.num_channels
    if record.description:
        glob["core:description"] = record.description
    if record.author:
        glob["core:author"] = record.author
    if record.hardware:
        glob["core:hw"] = record.hardware
    payload = {
        "global": glob,
        "captures": [cap.to_sigmf_dict() for cap in record.captures],
        "annotations": [ann.to_sigmf_dict() for ann in record.annotations],
    }
    return (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def read_sigmf(
    path: str | os.PathLike[str],
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
    limits: ResourceLimits | None = None,
    verify_sha512: bool = True,
) -> tuple[SigMFRecord, AdapterReport]:
    """Read one bounded SigMF ``.sigmf-meta`` + ``.sigmf-data`` recording pair."""
    if not isinstance(verify_sha512, bool):
        raise TypeError("verify_sha512 must be a bool.")
    resolved_limits = _resolve_limits(limits)
    meta_path, data_path = _sigmf_pair_paths(path)
    meta_res = _read_bounded_file(meta_path, trusted_root, resolved_limits)
    try:
        decoded_json = decode_json_resource(meta_res)
    except ResourceReadError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE, str(error)
        ) from error
    doc = decoded_json.value
    if not isinstance(doc, dict) or not isinstance(doc.get("global"), dict):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "SigMF metadata must be a JSON object with a 'global' object.",
        )
    glob = doc["global"]
    if glob.get("core:metadata_only", False):
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Metadata-only SigMF recordings without .sigmf-data are not supported.",
        )
    raw_dt = glob.get("core:datatype")
    try:
        datatype = parse(raw_dt, SigMFDatatype, "core:datatype")
    except ValueError as error:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC, str(error)
        ) from error
    version = glob.get("core:version")
    if (
        not isinstance(version, str)
        or re.fullmatch(r"1\.[0-9]+\.[0-9]+", version) is None
    ):
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "SigMF core:version must name a supported 1.x release.",
        )
    num_channels = glob.get("core:num_channels", 1)
    trailing_bytes = glob.get("core:trailing_bytes", 0)
    if (
        type(num_channels) is not int
        or type(trailing_bytes) is not int
        or (num_channels <= 0 or trailing_bytes < 0)
    ):
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "SigMF core:num_channels and core:trailing_bytes must be valid integers.",
        )
    if trailing_bytes or "core:dataset" in glob or glob.get("core:offset", 0) != 0:
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "SigMF delegated datasets, trailing bytes, and nonzero offsets are outside the contiguous IQ profile.",
        )
    remaining_bytes = resolved_limits.max_bytes - len(meta_res.data)
    if remaining_bytes <= 0:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            "Combined SigMF meta and data files exceed max_bytes.",
        )
    data_limits = ResourceLimits(
        max_bytes=remaining_bytes,
        max_depth=resolved_limits.max_depth,
        max_nodes=resolved_limits.max_nodes,
        max_attributes=resolved_limits.max_attributes,
        max_losses=resolved_limits.max_losses,
    )
    data_res = _read_bounded_file(data_path, trusted_root, data_limits)
    observed_sha512 = hashlib.sha512(data_res.data).hexdigest()
    declared_sha512 = glob.get("core:sha512")
    losses: list[AdapterLoss] = []
    if declared_sha512 is not None:
        if (
            not isinstance(declared_sha512, str)
            or re.fullmatch(r"[0-9a-fA-F]{128}", declared_sha512) is None
        ):
            raise RFRecordingAdapterError(
                AdapterStatus.MALFORMED_SOURCE,
                "SigMF 'core:sha512' must be a 128-character hexadecimal digest.",
            )
        if verify_sha512 and declared_sha512.lower() != observed_sha512:
            raise RFRecordingAdapterError(
                AdapterStatus.INCONSISTENT_SOURCE,
                "SigMF .sigmf-data SHA-512 digest does not match 'core:sha512'.",
            )
    else:
        losses.append(
            AdapterLoss(
                "global.core:sha512",
                "import",
                "synthesized",
                "Source SigMF metadata omitted core:sha512; digest computed from data bytes.",
                changes_interpretation=False,
            )
        )
    captures = _parse_sigmf_captures(doc.get("captures", []))
    if any(c.header_bytes for c in captures):
        raise RFRecordingAdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "SigMF capture headers are outside the contiguous IQ profile.",
        )
    samples = _decode_sigmf_samples(data_res.data, datatype, num_channels)
    annotations = _parse_sigmf_annotations(doc.get("annotations", []))
    global_extra = {k: v for k, v in glob.items() if k not in _SIGMF_GLOBAL_FIELDS}
    accounted_meta = account_bounded_resource(
        decoded_json.resource,
        depth=decoded_json.resource.manifest.observed_depth,
        nodes=decoded_json.resource.manifest.observed_nodes,
        attributes=decoded_json.resource.manifest.observed_attributes,
        losses=len(losses),
    )
    record = SigMFRecord(
        samples,
        datatype,
        version=version,
        sample_rate_hz=glob.get("core:sample_rate"),
        description=str(glob.get("core:description", "")),
        author=str(glob.get("core:author", "")),
        hardware=str(glob.get("core:hw", "")),
        captures=captures,
        annotations=annotations,
        global_extra=global_extra,
        meta_manifest=accounted_meta.manifest,
        data_manifest=data_res.manifest,
    )
    source_id = canonical_fingerprint(
        {
            "kind": "sigmf-source",
            "meta_sha256": accounted_meta.manifest.content_sha256,
            "data_sha256": data_res.manifest.content_sha256,
        }
    )
    status = AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS
    report = AdapterReport(
        status,
        "sigmf",
        "phydrax-sigmf-record",
        source_id=source_id,
        target_id=record.record_id,
        stage="import",
        source_profile=AdapterFormatProfile(
            "sigmf", qualifiers={"profile": "sigmf-1.x-core"}
        ),
        target_profile=AdapterFormatProfile("phydrax-sigmf-record"),
        preserved_fields=("global_metadata", "captures", "annotations", "iq_samples"),
        assumptions=(
            "Host-only bounded read of .sigmf-meta and .sigmf-data beneath trusted_root",
            (
                "SHA-512 integrity verified against the declared digest"
                if verify_sha512 and declared_sha512 is not None
                else "SHA-512 was not verified against a declared digest"
            ),
        ),
        losses=losses,
        requirements=(AdapterRequirement(_CAP_SIGMF_IQ.semantic_id),),
        capabilities=(_CAP_SIGMF_IQ,),
    )
    return record, report


def write_sigmf(
    record: SigMFRecord,
    path: str | os.PathLike[str],
    /,
    *,
    mode: PublicationMode = "exclusive",
    limits: ResourceLimits | None = None,
) -> tuple[tuple[PublicationReceipt, PublicationReceipt], AdapterReport]:
    """Publish a new SigMF pair; two sibling files cannot be replaced atomically."""
    if not isinstance(record, SigMFRecord):
        raise TypeError("record must be a SigMFRecord.")
    resolved_limits = _resolve_limits(limits)
    pub_mode = parse(mode, PublicationMode, "mode")
    if pub_mode == "atomic_replace":
        raise ValueError("SigMF sibling-file publication supports exclusive mode only.")
    meta_path, data_path = _sigmf_pair_paths(path)
    if os.path.lexists(meta_path):
        raise FileExistsError(meta_path)
    data_bytes = _encode_sigmf_samples(
        record.samples, record.datatype, record.num_channels
    )
    meta_bytes = _build_sigmf_meta_bytes(record)
    total_bytes = len(data_bytes) + len(meta_bytes)
    if total_bytes > resolved_limits.max_bytes:
        raise RFRecordingAdapterError(
            AdapterStatus.MALFORMED_SOURCE,
            f"Combined SigMF output ({total_bytes} bytes) exceeds "
            f"max_bytes={resolved_limits.max_bytes}.",
        )
    data_receipt = publish_bytes(
        data_path, data_bytes, maximum_bytes=resolved_limits.max_bytes, mode=pub_mode
    )
    meta_receipt = publish_bytes(
        meta_path, meta_bytes, maximum_bytes=resolved_limits.max_bytes, mode=pub_mode
    )
    target_id = canonical_fingerprint(
        {
            "kind": "sigmf-output",
            "meta_sha256": meta_receipt.content_sha256,
            "data_sha256": data_receipt.content_sha256,
            "data_sha512": record.data_sha512,
        }
    )
    report = AdapterReport(
        AdapterStatus.LOSSLESS,
        "phydrax-sigmf-record",
        "sigmf",
        source_id=record.record_id,
        target_id=target_id,
        stage="export",
        source_profile=AdapterFormatProfile("phydrax-sigmf-record"),
        target_profile=AdapterFormatProfile(
            "sigmf", qualifiers={"profile": "sigmf-1.x-core"}
        ),
        preserved_fields=(
            "global_metadata",
            "core:sha512",
            "captures",
            "annotations",
            "iq_samples",
        ),
        assumptions=("Each file is published exclusively; metadata is published last",),
        requirements=(AdapterRequirement(_CAP_SIGMF_IQ.semantic_id),),
        capabilities=(_CAP_SIGMF_IQ,),
    )
    return (meta_receipt, data_receipt), report


__all__ = [
    "CPHDChannelData",
    "CPHDDomainType",
    "CPHDRecord",
    "CPHDSignalFormat",
    "DEFAULT_RF_RECORDING_LIMITS",
    "RFRecordingAdapterError",
    "SigMFAnnotation",
    "SigMFCapture",
    "SigMFDatatype",
    "SigMFRecord",
    "decode_cphd_bytes",
    "encode_cphd_bytes",
    "read_cphd",
    "read_sigmf",
    "write_cphd",
    "write_sigmf",
]
