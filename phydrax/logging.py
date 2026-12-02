#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Structured, privacy-bounded event logging for PhydraX.

Emission is enabled through `phydrax.config.configure(LoggingConfig(...))`; this
module owns sinks, correlation context, and canonical event formatting.
"""

from __future__ import annotations

import atexit
import bz2
import gzip
import heapq
import io
import json
import logging
import logging.handlers
import lzma
import os
import queue
import re
import shutil
import sys
import threading
import zipfile
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, time as dt_time, UTC
from types import MappingProxyType
from typing import assert_never, IO, Literal, Protocol, runtime_checkable

from ._config_state import logging_enabled
from ._privacy import JSONValue, REDACTED, SecretRedactor


type LogValue = JSONValue
type LogSink = str | os.PathLike[str] | IO[str] | Callable[[str], None]
type LogLevel = str | int
type _CompressionFormat = Literal["gz", "bz2", "xz", "zip"]

_EVENT_NAME = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_SIZE_ROTATION = re.compile(
    r"^(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB|KIB|MIB|GIB|TIB)$", re.IGNORECASE
)
_CLOCK_ROTATION = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_DURATION_ROTATION = re.compile(
    r"^(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks)$",
    re.IGNORECASE,
)

_MAX_DEPTH = 6
_MAX_ITEMS = 512
_MAX_TEXT_LENGTH = 4096
_MAX_EVENT_BYTES = 131_072

_TRACE_LEVEL = 5
_SUCCESS_LEVEL = 25
_NAMED_LEVELS: Mapping[str, int] = MappingProxyType(
    {
        "TRACE": _TRACE_LEVEL,
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "SUCCESS": _SUCCESS_LEVEL,
        "WARNING": logging.WARNING,
        "WARN": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
)
_LEVEL_NAMES: Mapping[int, str] = MappingProxyType(
    {
        _TRACE_LEVEL: "TRACE",
        logging.DEBUG: "DEBUG",
        logging.INFO: "INFO",
        _SUCCESS_LEVEL: "SUCCESS",
        logging.WARNING: "WARNING",
        logging.ERROR: "ERROR",
        logging.CRITICAL: "CRITICAL",
    }
)
_SIZE_UNITS: Mapping[str, int] = MappingProxyType(
    {
        "B": 1,
        "KB": 1_000,
        "MB": 1_000_000,
        "GB": 1_000_000_000,
        "TB": 1_000_000_000_000,
        "KIB": 1024,
        "MIB": 1024**2,
        "GIB": 1024**3,
        "TIB": 1024**4,
    }
)
_DURATION_UNITS: Mapping[str, tuple[str, int]] = MappingProxyType(
    {
        "s": ("S", 1),
        "sec": ("S", 1),
        "secs": ("S", 1),
        "second": ("S", 1),
        "seconds": ("S", 1),
        "m": ("M", 1),
        "min": ("M", 1),
        "mins": ("M", 1),
        "minute": ("M", 1),
        "minutes": ("M", 1),
        "h": ("H", 1),
        "hr": ("H", 1),
        "hrs": ("H", 1),
        "hour": ("H", 1),
        "hours": ("H", 1),
        "d": ("D", 1),
        "day": ("D", 1),
        "days": ("D", 1),
        "w": ("D", 7),
        "wk": ("D", 7),
        "wks": ("D", 7),
        "week": ("D", 7),
        "weeks": ("D", 7),
    }
)

_CONTEXT: ContextVar[Mapping[str, object]] = ContextVar(
    "phydrax_logging_context", default=MappingProxyType({})
)
_REDACTOR = SecretRedactor()


@runtime_checkable
class _WritableTextStream(Protocol):
    def write(self, text: str, /) -> object: ...


@runtime_checkable
class _FlushableStream(Protocol):
    def flush(self) -> object: ...


@dataclass(frozen=True, slots=True)
class _PhydraxEvent:
    component: str
    context: dict[str, JSONValue]
    event: str
    fields: dict[str, JSONValue]
    message: str
    nonfinite_fields: tuple[str, ...]
    omitted_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _SizeRotation:
    max_bytes: int


@dataclass(frozen=True, slots=True)
class _TimeRotation:
    when: str
    interval: int
    at_time: dt_time | None


@dataclass(frozen=True, slots=True)
class _RegisteredSink:
    logger_handler: logging.Handler
    target_handler: logging.Handler
    listener: logging.handlers.QueueListener | None


class _PhydraxEventFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return isinstance(record.__dict__.get("_phydrax_event"), _PhydraxEvent)


class _PhydraxFormatter(logging.Formatter):
    def __init__(self, render: Callable[[logging.LogRecord], str], /) -> None:
        super().__init__()
        self._render = render

    def format(self, record: logging.LogRecord) -> str:
        return self._render(record)


class _PhydraxQueueHandler(logging.handlers.QueueHandler):
    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        return record

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _StreamSinkHandler(logging.Handler):
    def __init__(self, stream: _WritableTextStream, /) -> None:
        super().__init__()
        self._stream = stream

    def emit(self, record: logging.LogRecord) -> None:
        try:
            rendered = self.format(record)
            self._stream.write(f"{rendered}\n")
            self.flush()
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        if isinstance(self._stream, _FlushableStream):
            try:
                self._stream.flush()
            except Exception:
                return

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _CallableSinkHandler(logging.Handler):
    def __init__(self, sink: Callable[[str], None], /) -> None:
        super().__init__()
        self._sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        try:
            rendered = self.format(record)
            self._sink(f"{rendered}\n")
        except Exception:
            self.handleError(record)

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _OwnerOnlyFileHandler(logging.FileHandler):
    def __init__(self, filename: str, /) -> None:
        super().__init__(filename, mode="a", encoding="utf-8", delay=True)

    def _open(self) -> io.TextIOWrapper:
        return open(
            self.baseFilename,
            "a",
            encoding=self.encoding,
            errors=self.errors,
            opener=_owner_only_opener,
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)
        except Exception:
            self.handleError(record)

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _OwnerOnlyRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def __init__(
        self,
        filename: str,
        /,
        *,
        max_bytes: int,
        retention: int | None,
    ) -> None:
        self._retain_all = retention is None
        backup_count = 0 if retention is None else retention
        super().__init__(
            filename,
            mode="a",
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
        )

    def _open(self) -> io.TextIOWrapper:
        return open(
            self.baseFilename,
            "a",
            encoding=self.encoding,
            errors=self.errors,
            opener=_owner_only_opener,
        )

    def doRollover(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self._retain_all:
            highest = 0
            while os.path.exists(
                self.rotation_filename(f"{self.baseFilename}.{highest + 1}")
            ):
                highest += 1
            for index in range(highest, 0, -1):
                source = self.rotation_filename(f"{self.baseFilename}.{index}")
                destination = self.rotation_filename(f"{self.baseFilename}.{index + 1}")
                if os.path.exists(destination):
                    os.remove(destination)
                os.rename(source, destination)
            first = self.rotation_filename(f"{self.baseFilename}.1")
            if os.path.exists(first):
                os.remove(first)
            self.rotate(self.baseFilename, first)
        elif self.backupCount > 0:
            super().doRollover()
            return
        elif os.path.exists(self.baseFilename):
            os.remove(self.baseFilename)
        if not self.delay:
            self.stream = self._open()

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _OwnerOnlyTimedRotatingFileHandler(logging.handlers.TimedRotatingFileHandler):
    def __init__(
        self,
        filename: str,
        /,
        *,
        rotation: _TimeRotation,
        retention: int | None,
    ) -> None:
        self._drop_rotated = retention == 0
        backup_count = 0 if retention is None else retention
        super().__init__(
            filename,
            when=rotation.when,
            interval=rotation.interval,
            backupCount=backup_count,
            encoding="utf-8",
            delay=True,
            utc=True,
            atTime=rotation.at_time,
        )

    def _open(self) -> io.TextIOWrapper:
        return open(
            self.baseFilename,
            "a",
            encoding=self.encoding,
            errors=self.errors,
            opener=_owner_only_opener,
        )

    def doRollover(self) -> None:
        super().doRollover()
        if self._drop_rotated:
            for path in self.getFilesToDelete():
                if os.path.exists(path):
                    os.remove(path)

    def handleError(self, record: logging.LogRecord) -> None:
        return None


_EVENT_FILTER = _PhydraxEventFilter()
_LOCK = threading.RLock()
_SINKS: dict[int, _RegisteredSink] = {}
_NEXT_HANDLER_ID = 1

_LOGGER = logging.getLogger("phydrax")
_LOGGER.propagate = False
_LOGGER.setLevel(1)
if not _LOGGER.handlers:
    _LOGGER.addHandler(logging.NullHandler())


def _synchronize_emission() -> None:
    """Make the dedicated PhydraX logger follow the configured emission flag."""

    _LOGGER.disabled = not logging_enabled()


@contextmanager
def context(**values: object) -> Generator[None, None, None]:
    """Bind structured correlation values for the dynamic execution scope."""

    for name in values:
        if not _FIELD_NAME.fullmatch(name):
            raise ValueError(f"Invalid logging context field name: {name!r}.")
    merged = dict(_CONTEXT.get())
    merged.update(values)
    token = _CONTEXT.set(MappingProxyType(merged))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def emit(level: LogLevel, event: str, message: str, /, **fields: object) -> None:
    """Emit one canonical PhydraX event when logging is enabled."""

    if not logging_enabled():
        return
    level_no = _resolve_level(level, allow_zero=False)
    if not _EVENT_NAME.fullmatch(event):
        raise ValueError(f"Invalid logging event name: {event!r}.")
    for name in fields:
        if not _FIELD_NAME.fullmatch(name):
            raise ValueError(f"Invalid logging field name: {name!r}.")
    if not isinstance(message, str) or not message:
        raise ValueError("Logging event messages must be nonempty strings.")
    component = _caller_component(2)
    payload = _build_event(event, message, fields, component=component)
    _LOGGER.log(
        level_no,
        payload.message,
        extra={"_phydrax_event": payload},
        stacklevel=2,
    )


def add_text_sink(
    sink: LogSink,
    /,
    *,
    level: LogLevel = "INFO",
    enqueue: bool = False,
    rotation: str | int | None = None,
    retention: str | int | None = None,
    compression: str | None = None,
) -> int:
    """Add a PhydraX-only human-readable sink and return its handler ID."""

    return _add_sink(
        sink,
        level=level,
        enqueue=enqueue,
        formatter=_PhydraxFormatter(_format_text),
        rotation=rotation,
        retention=retention,
        compression=compression,
    )


def add_json_sink(
    sink: LogSink,
    /,
    *,
    level: LogLevel = "DEBUG",
    enqueue: bool = False,
    rotation: str | int | None = None,
    retention: str | int | None = None,
    compression: str | None = None,
) -> int:
    """Add a PhydraX-only canonical JSON-lines sink and return its handler ID."""

    return _add_sink(
        sink,
        level=level,
        enqueue=enqueue,
        formatter=_PhydraxFormatter(_format_json),
        rotation=rotation,
        retention=retention,
        compression=compression,
    )


def remove_sink(handler_id: int, /) -> None:
    """Remove exactly one previously returned sink handler."""

    if isinstance(handler_id, bool) or not isinstance(handler_id, int):
        raise TypeError("Logging handler_id must be an integer.")
    with _LOCK:
        entry = _SINKS.pop(handler_id, None)
        if entry is None:
            raise ValueError(f"There is no existing logging sink with id {handler_id}.")
        _LOGGER.removeHandler(entry.logger_handler)
    if entry.listener is not None:
        entry.listener.stop()
        entry.logger_handler.close()
    entry.target_handler.flush()
    entry.target_handler.close()


def _resolve_level(level: LogLevel, /, *, allow_zero: bool) -> int:
    if isinstance(level, bool):
        raise TypeError("Logging level must be a level name or integer.")
    if isinstance(level, int):
        minimum = 0 if allow_zero else 1
        if level < minimum:
            raise ValueError(f"Logging level must be at least {minimum}: {level!r}.")
        return level
    if isinstance(level, str):
        resolved = _NAMED_LEVELS.get(level.upper())
        if resolved is None:
            raise ValueError(f"Unknown logging level: {level!r}.")
        return resolved
    raise TypeError("Logging level must be a level name or integer.")


def _level_name(level_no: int, /) -> str:
    name = _LEVEL_NAMES.get(level_no)
    if name is not None:
        return name
    return f"LEVEL_{level_no}"


def _parse_rotation(rotation: str | int, /) -> _SizeRotation | _TimeRotation:
    if isinstance(rotation, bool):
        raise ValueError(f"Unsupported rotation specification: {rotation!r}.")
    if isinstance(rotation, int):
        if rotation <= 0:
            raise ValueError("Byte rotation threshold must be positive.")
        return _SizeRotation(max_bytes=rotation)
    if not isinstance(rotation, str):
        raise ValueError(f"Unsupported rotation specification: {rotation!r}.")
    spec = rotation.strip()
    size_match = _SIZE_ROTATION.fullmatch(spec)
    if size_match is not None:
        amount = float(size_match.group(1))
        unit = size_match.group(2).upper()
        max_bytes = int(amount * _SIZE_UNITS[unit])
        if max_bytes <= 0:
            raise ValueError("Byte rotation threshold must be positive.")
        return _SizeRotation(max_bytes=max_bytes)
    clock_match = _CLOCK_ROTATION.fullmatch(spec)
    if clock_match is not None:
        hour = int(clock_match.group(1))
        minute = int(clock_match.group(2))
        second = 0 if clock_match.group(3) is None else int(clock_match.group(3))
        at_time = dt_time(hour, minute, second)
        return _TimeRotation(when="midnight", interval=1, at_time=at_time)
    duration_match = _DURATION_ROTATION.fullmatch(spec)
    if duration_match is not None:
        count = int(duration_match.group(1))
        if count <= 0:
            raise ValueError("Time rotation interval must be positive.")
        when, multiplier = _DURATION_UNITS[duration_match.group(2).lower()]
        return _TimeRotation(when=when, interval=count * multiplier, at_time=None)
    raise ValueError(f"Unsupported rotation specification: {rotation!r}.")


def _parse_retention(retention: str | int | None, /) -> int | None:
    if retention is None:
        return None
    if isinstance(retention, bool) or not isinstance(retention, int):
        raise ValueError(
            f"Unsupported retention specification: {retention!r}. "
            "Retention must be a nonnegative integer."
        )
    if retention < 0:
        raise ValueError("Retention count must be nonnegative.")
    return retention


def _parse_compression(compression: str | None, /) -> _CompressionFormat | None:
    if compression is None:
        return None
    if not isinstance(compression, str):
        raise ValueError(f"Unsupported compression format: {compression!r}.")
    normalized = compression.lower()
    if normalized == "gz":
        return "gz"
    if normalized == "bz2":
        return "bz2"
    if normalized == "xz":
        return "xz"
    if normalized == "zip":
        return "zip"
    raise ValueError(f"Unsupported compression format: {compression!r}.")


def _compress_file(source: str, dest: str, fmt: _CompressionFormat, /) -> None:
    if not os.path.exists(source):
        return
    match fmt:
        case "gz":
            with (
                open(source, "rb") as src,
                open(dest, "wb", opener=_owner_only_opener) as raw_dst,
                gzip.GzipFile(filename="", mode="wb", fileobj=raw_dst) as dst,
            ):
                shutil.copyfileobj(src, dst)
        case "bz2":
            with (
                open(source, "rb") as src,
                open(dest, "wb", opener=_owner_only_opener) as raw_dst,
                bz2.BZ2File(raw_dst, mode="wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        case "xz":
            with (
                open(source, "rb") as src,
                open(dest, "wb", opener=_owner_only_opener) as raw_dst,
                lzma.LZMAFile(raw_dst, mode="wb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        case "zip":
            with (
                open(dest, "wb", opener=_owner_only_opener) as raw_dst,
                zipfile.ZipFile(
                    raw_dst, mode="w", compression=zipfile.ZIP_DEFLATED
                ) as archive,
            ):
                archive.write(source, arcname=os.path.basename(source))
        case _:
            assert_never(fmt)
    os.remove(source)


def _configure_compression(
    handler: logging.handlers.BaseRotatingHandler,
    fmt: _CompressionFormat,
    /,
) -> None:
    def namer(default_name: str) -> str:
        return f"{default_name}.{fmt}"

    def rotator(source: str, dest: str) -> None:
        _compress_file(source, dest, fmt)

    handler.namer = namer
    handler.rotator = rotator


def _build_file_handler(
    path: str,
    /,
    *,
    rotation: str | int | None,
    retention: str | int | None,
    compression: str | None,
) -> logging.Handler:
    parsed_retention = _parse_retention(retention)
    parsed_compression = _parse_compression(compression)
    if rotation is None:
        return _OwnerOnlyFileHandler(path)
    parsed_rotation = _parse_rotation(rotation)
    handler: logging.handlers.BaseRotatingHandler
    if isinstance(parsed_rotation, _SizeRotation):
        handler = _OwnerOnlyRotatingFileHandler(
            path,
            max_bytes=parsed_rotation.max_bytes,
            retention=parsed_retention,
        )
    else:
        handler = _OwnerOnlyTimedRotatingFileHandler(
            path,
            rotation=parsed_rotation,
            retention=parsed_retention,
        )
    if parsed_compression is not None:
        _configure_compression(handler, parsed_compression)
    return handler


def _build_sink_handler(
    sink: LogSink,
    /,
    *,
    rotation: str | int | None,
    retention: str | int | None,
    compression: str | None,
) -> logging.Handler:
    if isinstance(sink, (str, os.PathLike)):
        path = os.fspath(sink)
        if not isinstance(path, str):
            raise TypeError("Filesystem logging sinks require string paths.")
        return _build_file_handler(
            path,
            rotation=rotation,
            retention=retention,
            compression=compression,
        )
    if any(value is not None for value in (rotation, retention, compression)):
        raise ValueError(
            "Rotation, retention, and compression require a filesystem sink."
        )
    if isinstance(sink, _WritableTextStream):
        return _StreamSinkHandler(sink)
    if callable(sink):
        return _CallableSinkHandler(sink)
    raise TypeError(
        "Logging sink must be a filesystem path, writable text stream, or callable."
    )


def _add_sink(
    sink: LogSink,
    /,
    *,
    level: LogLevel,
    enqueue: bool,
    formatter: logging.Formatter,
    rotation: str | int | None,
    retention: str | int | None,
    compression: str | None,
) -> int:
    global _NEXT_HANDLER_ID
    if not isinstance(enqueue, bool):
        raise TypeError("enqueue must be a boolean.")
    level_no = _resolve_level(level, allow_zero=True)
    target_handler = _build_sink_handler(
        sink,
        rotation=rotation,
        retention=retention,
        compression=compression,
    )
    target_handler.setLevel(level_no)
    target_handler.setFormatter(formatter)
    target_handler.addFilter(_EVENT_FILTER)
    listener: logging.handlers.QueueListener | None = None
    if enqueue:
        event_queue: queue.SimpleQueue[logging.LogRecord | None] = queue.SimpleQueue()
        logger_handler: logging.Handler = _PhydraxQueueHandler(event_queue)
        logger_handler.setLevel(level_no)
        logger_handler.addFilter(_EVENT_FILTER)
        listener = logging.handlers.QueueListener(
            event_queue, target_handler, respect_handler_level=True
        )
        listener.start()
    else:
        logger_handler = target_handler
    with _LOCK:
        handler_id = _NEXT_HANDLER_ID
        _NEXT_HANDLER_ID += 1
        _LOGGER.addHandler(logger_handler)
        _SINKS[handler_id] = _RegisteredSink(logger_handler, target_handler, listener)
        return handler_id


def _owner_only_opener(path: str, flags: int) -> int:
    if sys.platform != "win32":
        flags |= os.O_NOFOLLOW
    return os.open(path, flags, 0o600)


def _caller_component(depth: int = 2, /) -> str:
    try:
        frame = sys._getframe(depth)
    except ValueError:
        return "phydrax"
    module_name = frame.f_globals.get("__name__")
    if isinstance(module_name, str) and module_name:
        return module_name
    return "phydrax"


def _build_event(
    event: str,
    message: str,
    raw_fields: Mapping[str, object],
    /,
    *,
    component: str,
) -> _PhydraxEvent:
    omitted: list[str] = []
    nonfinite: list[str] = []
    budget = [_MAX_ITEMS]
    normalized_context = _normalize_mapping(
        _CONTEXT.get(),
        path="context",
        depth=0,
        budget=budget,
        omitted=omitted,
        nonfinite=nonfinite,
    )
    normalized_fields = _normalize_mapping(
        raw_fields,
        path="fields",
        depth=0,
        budget=budget,
        omitted=omitted,
        nonfinite=nonfinite,
    )
    sanitized_message = _sanitize_text(message, path="message", omitted=omitted)
    sized_payload: dict[str, JSONValue] = {
        "component": component,
        "context": normalized_context,
        "event": event,
        "fields": normalized_fields,
        "nonfinite_fields": [*nonfinite],
        "omitted_fields": [*omitted],
    }
    if len(_canonical_json(sized_payload).encode("utf-8")) > _MAX_EVENT_BYTES:
        normalized_fields = {"event_too_large": True}
        omitted = [*omitted, "fields"]
    return _PhydraxEvent(
        component=component,
        context=normalized_context,
        event=event,
        fields=normalized_fields,
        message=sanitized_message,
        nonfinite_fields=tuple(nonfinite),
        omitted_fields=tuple(omitted),
    )


def _normalize_mapping(
    value: Mapping[str, object],
    /,
    *,
    path: str,
    depth: int,
    budget: list[int],
    omitted: list[str],
    nonfinite: list[str],
) -> dict[str, JSONValue]:
    result: dict[str, JSONValue] = {}
    keys = heapq.nsmallest(
        max(budget[0], 0),
        (key for key in value if isinstance(key, str) and _FIELD_NAME.fullmatch(key)),
    )
    if len(keys) < len(value):
        omitted.append(f"{path}.*")
    for key in keys:
        if budget[0] <= 0:
            omitted.append(f"{path}.*")
            break
        child_path = f"{path}.{key}"
        result[key] = _normalize_value(
            value[key],
            field_name=key,
            path=child_path,
            depth=depth + 1,
            budget=budget,
            omitted=omitted,
            nonfinite=nonfinite,
        )
    return result


def _normalize_value(
    value: object,
    /,
    *,
    field_name: str,
    path: str,
    depth: int,
    budget: list[int],
    omitted: list[str],
    nonfinite: list[str],
) -> JSONValue:
    if budget[0] <= 0 or depth > _MAX_DEPTH:
        omitted.append(path)
        return None
    budget[0] -= 1
    if value is None or isinstance(value, (bool, int)):
        normalized: JSONValue = value
    elif isinstance(value, float):
        if float("-inf") < value < float("inf"):
            normalized = value
        else:
            nonfinite.append(path)
            normalized = None
    elif isinstance(value, str):
        normalized = _sanitize_text(value, path=path, omitted=omitted)
    elif isinstance(value, Mapping):
        normalized = _normalize_mapping(
            value,
            path=path,
            depth=depth,
            budget=budget,
            omitted=omitted,
            nonfinite=nonfinite,
        )
    elif isinstance(value, (tuple, list)):
        items: list[JSONValue] = []
        for index, item in enumerate(value):
            if budget[0] <= 0:
                omitted.append(f"{path}.*")
                break
            items.append(
                _normalize_value(
                    item,
                    field_name=field_name,
                    path=f"{path}.{index}",
                    depth=depth + 1,
                    budget=budget,
                    omitted=omitted,
                    nonfinite=nonfinite,
                )
            )
        normalized = items
    else:
        omitted.append(path)
        normalized = None
    return _REDACTOR.redact(normalized, field_name=field_name)


def _sanitize_text(value: str, /, *, path: str, omitted: list[str]) -> str:
    redacted = _REDACTOR.redact(value)
    if not isinstance(redacted, str) or redacted == REDACTED:
        return REDACTED
    text = redacted.replace("\r", " ").replace("\n", " ")
    if len(text) <= _MAX_TEXT_LENGTH:
        return text
    omitted.append(path)
    return f"{text[:_MAX_TEXT_LENGTH]}<truncated>"


def _extract_event(record: logging.LogRecord, /) -> _PhydraxEvent:
    event = record.__dict__.get("_phydrax_event")
    if not isinstance(event, _PhydraxEvent):
        raise RuntimeError("PhydraX formatter received a non-PhydraX log record.")
    return event


def _format_timestamp(record: logging.LogRecord, /) -> str:
    return (
        datetime.fromtimestamp(record.created, tz=UTC).isoformat().replace("+00:00", "Z")
    )


def _format_json(record: logging.LogRecord, /) -> str:
    event = _extract_event(record)
    payload: dict[str, object] = {
        "component": event.component,
        "context": event.context,
        "event": event.event,
        "fields": event.fields,
        "level": _level_name(record.levelno),
        "message": event.message,
        "nonfinite_fields": list(event.nonfinite_fields),
        "omitted_fields": list(event.omitted_fields),
        "process": {
            "id": record.process,
            "name": record.processName,
        },
        "source": {
            "function": record.funcName,
            "line": record.lineno,
            "module": record.module,
        },
        "thread": {
            "id": record.thread,
            "name": record.threadName,
        },
        "time": _format_timestamp(record),
    }
    return _canonical_json(payload)


def _format_text(record: logging.LogRecord, /) -> str:
    event = _extract_event(record)
    context_text = _canonical_json(event.context)
    fields_text = _canonical_json(event.fields)
    level_name = _level_name(record.levelno)
    return (
        f"{_format_timestamp(record)} | {level_name:<8} | {event.event} | "
        f"{event.message} | context={context_text} | fields={fields_text}"
    )


def _canonical_json(value: object, /) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _stop_registered_listeners() -> None:
    with _LOCK:
        entries = list(_SINKS.values())
        _SINKS.clear()
        for entry in entries:
            _LOGGER.removeHandler(entry.logger_handler)
    for entry in entries:
        if entry.listener is not None:
            entry.listener.stop()
            entry.logger_handler.close()
        entry.target_handler.flush()
        entry.target_handler.close()


atexit.register(_stop_registered_listeners)
_synchronize_emission()


__all__ = [
    "LogValue",
    "add_json_sink",
    "add_text_sink",
    "context",
    "emit",
    "remove_sink",
]
