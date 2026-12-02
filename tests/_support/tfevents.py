#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path


_CRC32C_POLYNOMIAL = 0x82F63B78
_MASK_DELTA = 0xA282EAD8


def _build_crc32c_table() -> tuple[int, ...]:
    table: list[int] = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ (_CRC32C_POLYNOMIAL if crc & 1 else 0)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def _crc32c(payload: bytes, /) -> int:
    crc = 0xFFFFFFFF
    for byte in payload:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def _masked_crc32c(payload: bytes, /) -> int:
    crc = _crc32c(payload)
    return (((crc >> 15) | (crc << 17)) + _MASK_DELTA) & 0xFFFFFFFF


def _iter_records(data: bytes, /) -> Iterator[bytes]:
    offset = 0
    total = len(data)
    while offset < total:
        if offset + 12 > total:
            raise ValueError("Truncated TFRecord header.")
        length_bytes = data[offset : offset + 8]
        length = struct.unpack("<Q", length_bytes)[0]
        expected_length_crc = struct.unpack("<I", data[offset + 8 : offset + 12])[0]
        if expected_length_crc != _masked_crc32c(length_bytes):
            raise ValueError("TFRecord length CRC32C mismatch.")
        payload_start = offset + 12
        payload_end = payload_start + length
        if payload_end + 4 > total:
            raise ValueError("Truncated TFRecord payload.")
        payload = data[payload_start:payload_end]
        expected_payload_crc = struct.unpack("<I", data[payload_end : payload_end + 4])[0]
        if expected_payload_crc != _masked_crc32c(payload):
            raise ValueError("TFRecord payload CRC32C mismatch.")
        yield payload
        offset = payload_end + 4


def _read_varint(buf: bytes, offset: int, /) -> tuple[int, int]:
    result = 0
    shift = 0
    total = len(buf)
    while True:
        if offset >= total or shift >= 70:
            raise ValueError("Truncated or malformed protobuf varint.")
        byte = buf[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7


def _iter_fields(buf: bytes, /) -> Iterator[tuple[int, int, int | bytes]]:
    offset = 0
    total = len(buf)
    while offset < total:
        key, offset = _read_varint(buf, offset)
        field_number = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:
            value, offset = _read_varint(buf, offset)
            yield field_number, wire_type, value
        elif wire_type == 1:
            if offset + 8 > total:
                raise ValueError("Truncated 64-bit protobuf field.")
            yield field_number, wire_type, buf[offset : offset + 8]
            offset += 8
        elif wire_type == 2:
            length, offset = _read_varint(buf, offset)
            if offset + length > total:
                raise ValueError("Truncated length-delimited protobuf field.")
            yield field_number, wire_type, buf[offset : offset + length]
            offset += length
        elif wire_type == 5:
            if offset + 4 > total:
                raise ValueError("Truncated 32-bit protobuf field.")
            yield field_number, wire_type, buf[offset : offset + 4]
            offset += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}.")


def _parse_summary_value(buf: bytes, /) -> tuple[str, float] | None:
    tag: str | None = None
    simple_value: float | None = None
    for field_number, wire_type, raw in _iter_fields(buf):
        if field_number == 1 and wire_type == 2 and isinstance(raw, bytes):
            tag = raw.decode("utf-8")
        elif field_number == 2 and wire_type == 5 and isinstance(raw, bytes):
            simple_value = float(struct.unpack("<f", raw)[0])
    if tag is None or simple_value is None:
        return None
    return tag, simple_value


def _parse_event(buf: bytes, /) -> tuple[tuple[int, str, float], ...]:
    step = 0
    scalars: list[tuple[str, float]] = []
    for field_number, wire_type, raw in _iter_fields(buf):
        if field_number == 1 and wire_type == 1 and isinstance(raw, bytes):
            struct.unpack("<d", raw)
        elif field_number == 2 and wire_type == 0 and isinstance(raw, int):
            step = raw
        elif field_number == 3 and wire_type == 2 and isinstance(raw, bytes):
            raw.decode("utf-8")
        elif field_number == 5 and wire_type == 2 and isinstance(raw, bytes):
            for sub_field, sub_wire, sub_raw in _iter_fields(raw):
                if sub_field == 1 and sub_wire == 2 and isinstance(sub_raw, bytes):
                    parsed = _parse_summary_value(sub_raw)
                    if parsed is not None:
                        scalars.append(parsed)
    return tuple((step, tag, value) for tag, value in scalars)


def read_scalar_events(log_dir: str | Path, /) -> tuple[tuple[int, str, float], ...]:
    """Read and CRC-verify all scalar (step, tag, value) events in a tfevents directory."""
    target = Path(log_dir)
    if target.is_file():
        files: tuple[Path, ...] = (target,)
    elif target.is_dir():
        files = tuple(sorted(target.glob("events.out.tfevents.*")))
    else:
        raise FileNotFoundError(f"TensorBoard event path does not exist: {target}")

    events: list[tuple[int, str, float]] = []
    for event_file in files:
        for record in _iter_records(event_file.read_bytes()):
            events.extend(_parse_event(record))
    return tuple(events)


def read_scalar_tags(log_dir: str | Path, /) -> set[str]:
    """Return the set of scalar tags across all CRC-verified tfevents files."""
    return {tag for _, tag, _ in read_scalar_events(log_dir)}


__all__ = ["read_scalar_events", "read_scalar_tags"]
