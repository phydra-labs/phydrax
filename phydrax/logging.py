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
import json
import logging
import logging.handlers
import lzma
import os
import queue
import re
import shutil
import stat
import sys
import threading
import zipfile
from collections import deque
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, UTC
from time import monotonic_ns, time, time_ns
from types import MappingProxyType
from typing import assert_never, BinaryIO, IO, Literal, Protocol, runtime_checkable
from uuid import uuid4

from . import _host_io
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
_SECONDS_PER_DAY = 86_400
_DURATION_UNITS: Mapping[str, int] = MappingProxyType(
    {
        "s": 1,
        "sec": 1,
        "secs": 1,
        "second": 1,
        "seconds": 1,
        "m": 60,
        "min": 60,
        "mins": 60,
        "minute": 60,
        "minutes": 60,
        "h": 3600,
        "hr": 3600,
        "hrs": 3600,
        "hour": 3600,
        "hours": 3600,
        "d": _SECONDS_PER_DAY,
        "day": _SECONDS_PER_DAY,
        "days": _SECONDS_PER_DAY,
        "w": 7 * _SECONDS_PER_DAY,
        "wk": 7 * _SECONDS_PER_DAY,
        "wks": 7 * _SECONDS_PER_DAY,
        "week": 7 * _SECONDS_PER_DAY,
        "weeks": 7 * _SECONDS_PER_DAY,
    }
)

_CONTEXT: ContextVar[Mapping[str, object]] = ContextVar(
    "phydrax_logging_context", default=MappingProxyType({})
)
_REDACTOR = SecretRedactor()
_WRITING_SINK = threading.local()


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
    interval: int
    at_second: int | None = None

    def next_after(self, timestamp: float, /) -> float:
        if self.at_second is None:
            return timestamp + self.interval
        deadline = (timestamp // self.interval) * self.interval + self.at_second
        return deadline if deadline > timestamp else deadline + self.interval


@dataclass(frozen=True, slots=True)
class _AgeRetention:
    max_age_ns: int


@dataclass(slots=True)
class _RegisteredSink:
    logger_handler: logging.Handler
    target_handler: logging.Handler
    listener: logging.handlers.QueueListener | None
    path_key: str | None
    accepting: bool = True
    lock: threading.RLock = field(default_factory=threading.RLock)

    def handle(self, record: logging.LogRecord, /) -> None:
        with self.lock:
            if self.accepting and record.levelno >= self.logger_handler.level:
                self.logger_handler.handle(record)

    def close(self) -> None:
        # Serialize with submissions, not with the listener's user callbacks.
        with self.lock:
            self.accepting = False
        if self.listener is not None:
            self.listener.stop()
            self.logger_handler.close()
        self.target_handler.close()


class _SinkDispatcher(logging.Handler):
    def handle(self, record: logging.LogRecord) -> bool:
        if not isinstance(record.__dict__.get("_phydrax_event"), _PhydraxEvent):
            return False
        # The immutable snapshot keeps one sink's removal from skipping another.
        for sink in _CURRENT_SINKS:
            sink.handle(record)
        return True


class _PhydraxFormatter(logging.Formatter):
    def __init__(self, render: Callable[[logging.LogRecord], str], /) -> None:
        super().__init__()
        self._render = render

    def format(self, record: logging.LogRecord) -> str:
        return self._render(record)


class _PhydraxQueueHandler(logging.handlers.QueueHandler):
    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        # Application logging handlers can mutate the original record.
        return copy(record)

    def handleError(self, record: logging.LogRecord) -> None:
        return None


class _OutputSinkHandler(logging.Handler):
    def __init__(
        self,
        write: Callable[[str], object],
        /,
        *,
        flush: Callable[[], object] | None = None,
    ) -> None:
        super().__init__()
        self._write = write
        self._flush = flush

    def emit(self, record: logging.LogRecord) -> None:
        previous = getattr(_WRITING_SINK, "active", False)
        _WRITING_SINK.active = True
        try:
            self._write(f"{self.format(record)}\n")
            if self._flush is not None:
                self._flush()
        except Exception:
            # User-supplied writers are optional observation endpoints.
            return
        finally:
            _WRITING_SINK.active = previous


class _FileSinkHandler(logging.Handler):
    def __init__(
        self,
        path: str,
        /,
        *,
        rotation: _SizeRotation | _TimeRotation | None,
        retention: int | _AgeRetention | None,
        compression: _CompressionFormat | None,
    ) -> None:
        super().__init__()
        self._path = path
        self._rotation = rotation
        self._retention = retention
        self._compression = compression
        self._parent: int | None = None
        self._name = ""
        self._new_active = False
        self._stream: BinaryIO | None = None
        self._deadline = 0.0
        self._archives: deque[tuple[str, os.stat_result, int]] = deque()

    def _open(self) -> BinaryIO:
        parent = self._parent
        if parent is None:
            parent, self._name = _host_io.open_parent_descriptor(self._path, create=True)
            self._parent = parent
        descriptor = _host_io.open_file_at(
            parent, self._name, write=True, create=True, exclusive=self._new_active
        )
        try:
            status = os.fstat(descriptor)
            if status.st_nlink != 1:
                raise OSError("Active log file must not have additional hard links.")
            if isinstance(self._rotation, _TimeRotation):
                start = status.st_mtime if status.st_size else time()
                self._deadline = self._rotation.next_after(start)
            stream = os.fdopen(descriptor, "a+b")
        except BaseException:
            os.close(descriptor)
            raise
        self._stream = stream
        return stream

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = f"{self.format(record)}\n".encode("utf-8", errors="backslashreplace")
            stream = self._stream if self._stream is not None else self._open()
            rotation = self._rotation
            if (
                rotation is not None
                and (size := stream.tell())
                and (
                    (
                        isinstance(rotation, _SizeRotation)
                        and size + len(line) > rotation.max_bytes
                    )
                    or (isinstance(rotation, _TimeRotation) and time() >= self._deadline)
                )
            ):
                try:
                    self._rollover(stream)
                except OSError:
                    # A failed rollover must leave the current log available.
                    stream.seek(0, os.SEEK_END)
                else:
                    self._stream = None
                    self._new_active = True
                    stream.close()
                    stream = self._open()
            stream.write(line)
            stream.flush()
        except Exception:
            # Never send sink errors or their potentially sensitive data to stderr.
            return

    def _rollover(self, stream: BinaryIO, /) -> None:
        parent = self._parent
        assert parent is not None
        status = os.fstat(stream.fileno())
        if not _same_log_file(parent, self._name, status):
            raise OSError("Active log file no longer names the opened file.")
        retention = self._retention
        if retention == 0:
            _host_io.unlink_at(parent, self._name)
            return

        now_ns = 0
        if retention is not None:
            if isinstance(retention, _AgeRetention):
                now_ns = monotonic_ns()
            if not self._prune_archives(parent, retention, now_ns):
                # Do not create more archives when a retention pass is blocked.
                raise OSError("Could not prune expired log archives.")

        # Exclusive publication plus unique names avoids adopting any siblings.
        name = f"{self._name}.{time_ns()}.{uuid4().hex}"
        if self._compression is None:
            _host_io.rename_at(parent, self._name, name, replace=False)
        else:
            name = f"{name}.{self._compression}"
            status = self._compress(parent, name, stream, status, self._compression)

        if retention is not None:
            self._archives.append((name, status, now_ns))
            if isinstance(retention, int):
                self._prune_archives(parent, retention, now_ns)

    def _prune_archives(
        self, parent: int, retention: int | _AgeRetention, now_ns: int, /
    ) -> bool:
        while self._archives:
            oldest, expected, created_at = self._archives[0]
            if isinstance(retention, _AgeRetention):
                if now_ns - created_at < retention.max_age_ns:
                    break
            elif len(self._archives) <= retention:
                break
            try:
                _discard_log_file(parent, oldest, expected)
            except OSError:
                return False
            self._archives.popleft()
        return True

    def _compress(
        self,
        parent: int,
        name: str,
        source: BinaryIO,
        source_status: os.stat_result,
        fmt: _CompressionFormat,
        /,
    ) -> os.stat_result:
        temporary = f"{name}.partial"
        descriptor = _host_io.open_file_at(
            parent, temporary, write=True, create=True, exclusive=True
        )
        created = os.fstat(descriptor)
        try:
            with os.fdopen(descriptor, "wb") as destination:
                source.seek(0)
                _compress_stream(source, destination, fmt, member=self._name)
            status = _host_io.stat_at(parent, temporary)
            if not os.path.samestat(status, created):
                raise OSError("Temporary log archive was replaced.")
            _host_io.rename_at(parent, temporary, name, replace=False)
            temporary = name
            if not _same_log_file(parent, self._name, source_status):
                raise OSError("Active log file changed during compression.")
            _host_io.unlink_at(parent, self._name)
        except Exception as error:
            _discard_log_file(parent, temporary, created, check_contents=False)
            raise OSError("Log archive compression or publication failed.") from error
        return status

    def close(self) -> None:
        self.acquire()
        try:
            self._close_file()
        finally:
            self.release()

    def _close_file(self) -> None:
        try:
            if self._stream is not None:
                stream, self._stream = self._stream, None
                with stream:
                    if (
                        self._rotation is None
                        and self._compression is not None
                        and stream.tell()
                    ):
                        self._rollover(stream)
        except OSError:
            pass
        finally:
            try:
                if self._parent is not None:
                    parent, self._parent = self._parent, None
                    os.close(parent)
            finally:
                super().close()


def _same_log_file(
    parent: int,
    name: str,
    expected: os.stat_result,
    /,
    *,
    check_contents: bool = True,
) -> bool:
    try:
        current = _host_io.stat_at(parent, name)
    except FileNotFoundError:
        return False
    return (
        stat.S_ISREG(current.st_mode)
        and current.st_nlink == 1
        and os.path.samestat(current, expected)
        and (
            not check_contents
            or (current.st_size, current.st_mtime_ns)
            == (expected.st_size, expected.st_mtime_ns)
        )
    )


def _discard_log_file(
    parent: int,
    name: str,
    expected: os.stat_result,
    /,
    *,
    check_contents: bool = True,
) -> None:
    if _same_log_file(parent, name, expected, check_contents=check_contents):
        _host_io.unlink_at(parent, name)


_LOCK = threading.RLock()
_SINKS: dict[int, _RegisteredSink] = {}
_CURRENT_SINKS: tuple[_RegisteredSink, ...] = ()
_FILE_PATHS: set[str] = set()
_NEXT_HANDLER_ID = 1

_LOGGER = logging.getLogger("phydrax")
_LOGGER.propagate = False
_LOGGER.setLevel(1)
_DISPATCHER = _SinkDispatcher()
_LOGGER.addHandler(_DISPATCHER)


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

    if not logging_enabled() or getattr(_WRITING_SINK, "active", False):
        return
    level_no = _resolve_level(level, allow_zero=False)
    if not _EVENT_NAME.fullmatch(event):
        raise ValueError(f"Invalid logging event name: {event!r}.")
    for name in fields:
        if not _FIELD_NAME.fullmatch(name):
            raise ValueError(f"Invalid logging field name: {name!r}.")
    if not isinstance(message, str) or not message:
        raise ValueError("Logging event messages must be nonempty strings.")
    if not _LOGGER.isEnabledFor(level_no):
        return
    component = _caller_component(2)
    try:
        payload = _build_event(event, message, fields, component=component)
        _LOGGER.log(
            level_no,
            payload.message,
            extra={"_phydrax_event": payload},
            stacklevel=2,
        )
    except Exception:
        # Custom Mapping values, record factories and application handlers are
        # outside the scientific operation's failure boundary.
        return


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

    global _CURRENT_SINKS
    if isinstance(handler_id, bool) or not isinstance(handler_id, int):
        raise TypeError("Logging handler_id must be an integer.")
    if getattr(_WRITING_SINK, "active", False):
        raise RuntimeError("Logging sinks cannot remove sinks from a sink callback.")
    with _LOCK:
        entry = _SINKS.pop(handler_id, None)
        if entry is None:
            raise ValueError(f"There is no existing logging sink with id {handler_id}.")
        _CURRENT_SINKS = tuple(_SINKS.values())
    _close_sink(entry)


def _close_sink(entry: _RegisteredSink, /) -> None:
    try:
        entry.close()
    finally:
        if entry.path_key is not None:
            with _LOCK:
                _FILE_PATHS.discard(entry.path_key)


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
        at_second = at_time.hour * 3600 + at_time.minute * 60 + at_time.second
        return _TimeRotation(interval=_SECONDS_PER_DAY, at_second=at_second)
    interval = _duration_seconds(spec)
    if interval is not None:
        return _TimeRotation(interval=interval)
    raise ValueError(f"Unsupported rotation specification: {rotation!r}.")


def _duration_seconds(spec: str, /) -> int | None:
    match = _DURATION_ROTATION.fullmatch(spec)
    if match is None:
        return None
    count = int(match.group(1))
    if count <= 0:
        raise ValueError("Time intervals must be positive.")
    return count * _DURATION_UNITS[match.group(2).lower()]


def _parse_retention(retention: str | int | None, /) -> int | _AgeRetention | None:
    if retention is None:
        return None
    if isinstance(retention, int) and not isinstance(retention, bool):
        if retention < 0:
            raise ValueError("Retention count must be nonnegative.")
        return retention
    if isinstance(retention, str):
        seconds = _duration_seconds(retention.strip())
        if seconds is not None:
            return _AgeRetention(max_age_ns=seconds * 10**9)
    raise ValueError(
        f"Unsupported retention specification: {retention!r}. "
        "Retention must be a nonnegative count or a positive duration."
    )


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


def _compress_stream(
    source: BinaryIO,
    destination: BinaryIO,
    fmt: _CompressionFormat,
    /,
    *,
    member: str,
) -> None:
    match fmt:
        case "gz":
            with gzip.GzipFile(filename="", mode="wb", fileobj=destination) as output:
                shutil.copyfileobj(source, output)
        case "bz2":
            with bz2.BZ2File(destination, mode="wb") as output:
                shutil.copyfileobj(source, output)
        case "xz":
            with lzma.LZMAFile(destination, mode="wb") as output:
                shutil.copyfileobj(source, output)
        case "zip":
            with (
                zipfile.ZipFile(
                    destination, mode="w", compression=zipfile.ZIP_DEFLATED
                ) as archive,
                archive.open(member, mode="w", force_zip64=True) as output,
            ):
                shutil.copyfileobj(source, output)
        case _:
            assert_never(fmt)


def _build_sink_handler(
    sink: LogSink,
    /,
    *,
    rotation: str | int | None,
    retention: str | int | None,
    compression: str | None,
) -> tuple[logging.Handler, str | None]:
    if isinstance(sink, (str, os.PathLike)):
        path = os.fspath(sink)
        if not isinstance(path, str):
            raise TypeError("Filesystem logging sinks require string paths.")
        if not path or _host_io.remote_location(path):
            raise ValueError("Filesystem logging sinks require a local file path.")
        path = os.path.abspath(path)
        if rotation is None and retention is not None:
            raise ValueError("Retention rules require file rotation.")
        return _FileSinkHandler(
            path,
            rotation=_parse_rotation(rotation) if rotation is not None else None,
            retention=_parse_retention(retention),
            compression=_parse_compression(compression),
        ), os.path.normcase(path)
    if any(value is not None for value in (rotation, retention, compression)):
        raise ValueError(
            "Rotation, retention, and compression require a filesystem sink."
        )
    if isinstance(sink, _WritableTextStream):
        flush = sink.flush if isinstance(sink, _FlushableStream) else None
        return _OutputSinkHandler(sink.write, flush=flush), None
    if callable(sink):
        return _OutputSinkHandler(sink), None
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
    global _CURRENT_SINKS, _NEXT_HANDLER_ID
    if not isinstance(enqueue, bool):
        raise TypeError("enqueue must be a boolean.")
    level_no = _resolve_level(level, allow_zero=True)
    target_handler, path_key = _build_sink_handler(
        sink,
        rotation=rotation,
        retention=retention,
        compression=compression,
    )
    target_handler.setLevel(level_no)
    target_handler.setFormatter(formatter)
    with _LOCK:
        if path_key is not None and path_key in _FILE_PATHS:
            raise ValueError("This path already has a registered logging sink.")
        listener: logging.handlers.QueueListener | None = None
        if enqueue:
            event_queue: queue.SimpleQueue[logging.LogRecord | None] = queue.SimpleQueue()
            logger_handler: logging.Handler = _PhydraxQueueHandler(event_queue)
            logger_handler.setLevel(level_no)
            listener = logging.handlers.QueueListener(event_queue, target_handler)
            listener.start()
        else:
            logger_handler = target_handler
        _LOGGER.addHandler(_DISPATCHER)
        handler_id = _NEXT_HANDLER_ID
        _NEXT_HANDLER_ID += 1
        _SINKS[handler_id] = _RegisteredSink(
            logger_handler, target_handler, listener, path_key
        )
        _CURRENT_SINKS = tuple(_SINKS.values())
        if path_key is not None:
            _FILE_PATHS.add(path_key)
        return handler_id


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


def _stop_registered_sinks() -> None:
    global _CURRENT_SINKS
    with _LOCK:
        entries = _CURRENT_SINKS
        _CURRENT_SINKS = ()
        _SINKS.clear()
    for entry in entries:
        _close_sink(entry)


atexit.register(_stop_registered_sinks)


__all__ = [
    "LogValue",
    "add_json_sink",
    "add_text_sink",
    "context",
    "emit",
    "remove_sink",
]
