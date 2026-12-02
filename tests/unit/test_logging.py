#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import asyncio
import bz2
import gzip
import io
import json
import logging
import lzma
import os
import stat
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import BinaryIO

import jax.numpy as jnp
import pytest

from phydrax import config as pxconfig, logging as pxlogging
from phydrax._training import (
    TrainingController,
    TrainingIterationKind,
    TrainingProgress,
)
from phydrax.execution import CallableIterationSink, IterationSession


class _ExplosiveRepresentation:
    def __repr__(self) -> str:
        raise AssertionError("Logging attempted to represent an unsupported object.")


@pytest.fixture(autouse=True)
def _reset_phydrax_logging() -> Iterator[None]:
    pxconfig.configure(pxconfig.LoggingConfig(enabled=False))
    yield
    pxconfig.configure(pxconfig.LoggingConfig(enabled=False))


def _read_events(buffer: io.StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in buffer.getvalue().splitlines()]


def test_logging_is_disabled_by_default() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    try:
        pxlogging.emit("INFO", "runtime.operation.completed", "Completed")
    finally:
        pxlogging.remove_sink(handler_id)
    assert buffer.getvalue() == ""


def test_json_sink_emits_canonical_privacy_bounded_event() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        with pxlogging.context(run_id="run-1", authorization="Bearer secret"):
            pxlogging.emit(
                "INFO",
                "solver.training.completed",
                "Training\ncompleted",
                loss=float("nan"),
                payload=_ExplosiveRepresentation(),
                token="secret-value",
            )
    finally:
        pxlogging.remove_sink(handler_id)

    events = _read_events(buffer)
    assert len(events) == 1
    event = events[0]
    assert event["event"] == "solver.training.completed"
    assert event["message"] == "Training completed"
    assert event["context"] == {"authorization": "<redacted>", "run_id": "run-1"}
    assert event["fields"] == {
        "loss": None,
        "payload": None,
        "token": "<redacted>",
    }
    assert event["nonfinite_fields"] == ["fields.loss"]
    assert event["omitted_fields"] == ["fields.payload"]
    # ty: ignore[invalid-argument-type]
    assert set(event["source"]) == {"function", "line", "module"}
    # ty: ignore[unsupported-operator]
    assert "path" not in event["source"]
    assert buffer.getvalue().count("\n") == 1


def test_context_nesting_restores_previous_values() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        with pxlogging.context(run_id="outer"):
            pxlogging.emit("INFO", "runtime.scope.entered", "Outer")
            with pxlogging.context(run_id="inner", backend="cpu"):
                pxlogging.emit("INFO", "runtime.scope.entered", "Inner")
            pxlogging.emit("INFO", "runtime.scope.completed", "Outer again")
    finally:
        pxlogging.remove_sink(handler_id)

    contexts = [event["context"] for event in _read_events(buffer)]
    assert contexts == [
        {"run_id": "outer"},
        {"backend": "cpu", "run_id": "inner"},
        {"run_id": "outer"},
    ]


def test_async_tasks_keep_independent_context() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))

    async def emit_for(run_id: str) -> None:
        with pxlogging.context(run_id=run_id):
            await asyncio.sleep(0)
            pxlogging.emit("INFO", "runtime.task.completed", "Task completed")

    async def scenario() -> None:
        await asyncio.gather(emit_for("run-a"), emit_for("run-b"))

    try:
        asyncio.run(scenario())
    finally:
        pxlogging.remove_sink(handler_id)

    # ty: ignore[not-subscriptable]
    contexts = {event["context"]["run_id"] for event in _read_events(buffer)}
    assert contexts == {"run-a", "run-b"}


def test_sink_removal_does_not_remove_application_handler() -> None:
    phydrax_buffer = io.StringIO()
    application_buffer = io.StringIO()
    app_logger = logging.getLogger("phydrax")
    application_handler = logging.StreamHandler(application_buffer)
    application_handler.setFormatter(logging.Formatter("%(message)s"))
    app_logger.addHandler(application_handler)
    phydrax_handler = pxlogging.add_json_sink(phydrax_buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.remove_sink(phydrax_handler)
        pxlogging.emit("INFO", "runtime.application.event", "Application remains")
        pxconfig.configure(pxconfig.LoggingConfig(enabled=False))
        app_logger.info("Ordinary application message")
        pxlogging.emit("INFO", "runtime.application.disabled", "Not emitted")
    finally:
        app_logger.removeHandler(application_handler)
        application_handler.close()
    assert application_buffer.getvalue().splitlines() == [
        "Application remains",
        "Ordinary application message",
    ]
    assert phydrax_buffer.getvalue() == ""


def test_text_sink_is_single_line_and_structured() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_text_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        with pxlogging.context(run_id="run-1"):
            pxlogging.emit("INFO", "runtime.operation.completed", "One\nline", value=2)
    finally:
        pxlogging.remove_sink(handler_id)

    output = buffer.getvalue()
    assert output.count("\n") == 1
    assert "runtime.operation.completed" in output
    assert 'context={"run_id":"run-1"}' in output
    assert 'fields={"value":2}' in output


def test_json_file_sink_is_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    handler_id = pxlogging.add_json_sink(path)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.operation.completed", "Completed")
    finally:
        pxlogging.remove_sink(handler_id)

    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _read_events(io.StringIO(path.read_text()))[0]["event"] == (
        "runtime.operation.completed"
    )


def test_event_collections_are_bounded() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit(
            "INFO",
            "runtime.operation.completed",
            "Completed",
            values=list(range(1_000)),
        )
    finally:
        pxlogging.remove_sink(handler_id)

    event = _read_events(buffer)[0]
    # ty: ignore[not-subscriptable]
    assert len(event["fields"]["values"]) < 1_000
    # ty: ignore[unsupported-operator]
    assert "fields.values.*" in event["omitted_fields"]


def test_training_iteration_kind_emits_canonical_logging_event() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        controller = TrainingController(
            total_steps=1,
            algorithm_id="logging-test-training",
        )
        controller.emit(
            TrainingIterationKind.RUN_START,
            metrics={"loss": jnp.asarray(1.25)},
        )
    finally:
        pxlogging.remove_sink(handler_id)

    event = _read_events(buffer)[0]
    assert event["event"] == "training.started"
    # ty: ignore[not-subscriptable]
    assert event["fields"]["iteration_kind"] == "run_start"
    # ty: ignore[not-subscriptable]
    assert event["fields"]["metrics"] == [{"name": "loss", "value": 1.25}]


def test_training_controller_can_deliver_without_duplicate_log_event() -> None:
    buffer = io.StringIO()
    delivered = []
    session = IterationSession(
        "delivery-only",
        sinks=(CallableIterationSink(delivered.append, "capture-training-events"),),
    )
    handler_id = pxlogging.add_json_sink(buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        controller = TrainingController(
            total_steps=1,
            algorithm_id="delivery-test-training",
            session=session,
        )
        controller.complete_update(1)
        controller.deliver(
            TrainingIterationKind.UPDATE,
            metrics={"loss": jnp.asarray(1.25)},
        )
    finally:
        pxlogging.remove_sink(handler_id)

    assert buffer.getvalue() == ""
    assert len(delivered) == 1
    assert delivered[0].record.metrics.metric("loss") == 1.25
    assert controller.progress.iteration_session_cursor == 1


def test_training_selection_rejects_nonfinite_metrics_without_mutation() -> None:
    with pytest.raises(ValueError, match="best_value must be finite"):
        TrainingProgress(best_value=float("nan"))

    controller = TrainingController(
        total_steps=1,
        algorithm_id="finite-selection-test",
    )
    original = controller.progress
    with pytest.raises(ValueError, match="selection value must be finite"):
        controller.select(float("inf"), object(), step=0)
    assert controller.progress == original


def test_trace_and_success_levels_and_caller_resolution() -> None:
    json_buffer = io.StringIO()
    text_buffer = io.StringIO()
    info_buffer = io.StringIO()
    trace_handler = pxlogging.add_json_sink(json_buffer, level="TRACE")
    text_handler = pxlogging.add_text_sink(text_buffer, level="trace")
    info_handler = pxlogging.add_json_sink(info_buffer, level="INFO")
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("trace", "runtime.trace.event", "Trace detail", step=1)
        pxlogging.emit("SUCCESS", "runtime.success.event", "Succeeded", step=2)
    finally:
        pxlogging.remove_sink(trace_handler)
        pxlogging.remove_sink(text_handler)
        pxlogging.remove_sink(info_handler)

    events = _read_events(json_buffer)
    assert [event["level"] for event in events] == ["TRACE", "SUCCESS"]
    assert events[0]["component"] == __name__
    # ty: ignore[not-subscriptable]
    assert events[0]["source"]["function"] == (
        "test_trace_and_success_levels_and_caller_resolution"
    )
    # ty: ignore[not-subscriptable]
    assert events[0]["source"]["module"] == "test_logging"
    # ty: ignore[unsupported-operator]
    assert "path" not in events[0]["source"]
    assert "| TRACE    | runtime.trace.event |" in text_buffer.getvalue()
    assert "| SUCCESS  | runtime.success.event |" in text_buffer.getvalue()
    assert [event["level"] for event in _read_events(info_buffer)] == ["SUCCESS"]


def test_enqueued_sink_drains_cleanly_on_remove() -> None:
    buffer = io.StringIO()
    handler_id = pxlogging.add_json_sink(buffer, level="TRACE", enqueue=True)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        with pxlogging.context(run_id="queued-run"):
            for index in range(12):
                pxlogging.emit(
                    "INFO",
                    "runtime.queue.item",
                    "Queued event",
                    index=index,
                )
    finally:
        pxlogging.remove_sink(handler_id)

    events = _read_events(buffer)
    assert len(events) == 12
    # ty: ignore[not-subscriptable]
    assert [event["fields"]["index"] for event in events] == list(range(12))
    assert all(event["context"] == {"run_id": "queued-run"} for event in events)


def test_removing_a_concurrent_sink_does_not_skip_remaining_sinks() -> None:
    entered = Event()
    release = Event()
    removed_lines: list[str] = []
    healthy_lines: list[str] = []

    def blocked_writer(_: str) -> None:
        entered.set()
        release.wait(5)

    removed = pxlogging.add_json_sink(removed_lines.append, enqueue=True)
    blocked = pxlogging.add_json_sink(blocked_writer)
    healthy = pxlogging.add_json_sink(healthy_lines.append)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        with ThreadPoolExecutor(max_workers=1) as workers:
            pending = workers.submit(
                pxlogging.emit, "INFO", "runtime.concurrent.first", "First"
            )
            try:
                assert entered.wait(5)
            finally:
                try:
                    pxlogging.remove_sink(removed)
                finally:
                    release.set()
            pending.result(timeout=5)
        pxlogging.emit("INFO", "runtime.concurrent.second", "Second")
    finally:
        pxlogging.remove_sink(blocked)
        pxlogging.remove_sink(healthy)

    assert [json.loads(line)["event"] for line in removed_lines] == [
        "runtime.concurrent.first"
    ]
    assert [json.loads(line)["event"] for line in healthy_lines] == [
        "runtime.concurrent.first",
        "runtime.concurrent.second",
    ]


def test_enqueued_sink_drains_many_producers() -> None:
    buffer = io.StringIO()
    handler = pxlogging.add_json_sink(buffer, enqueue=True)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))

    def publish(batch: int) -> None:
        with pxlogging.context(batch=batch):
            for item in range(12):
                pxlogging.emit("INFO", "runtime.queue.item", "Queued event", item=item)

    try:
        with ThreadPoolExecutor(max_workers=4) as workers:
            list(workers.map(publish, range(4)))
    finally:
        pxlogging.remove_sink(handler)

    seen: dict[int, list[int]] = {}
    for line in buffer.getvalue().splitlines():
        event = json.loads(line)
        seen.setdefault(event["context"]["batch"], []).append(event["fields"]["item"])
    assert seen == {batch: list(range(12)) for batch in range(4)}


def test_file_sink_rotation_gzip_compression_and_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    unrelated = tmp_path / "events.jsonl.1.gz"
    unrelated.write_bytes(b"not owned by this sink")
    handler_id = pxlogging.add_json_sink(
        path,
        rotation=350,
        retention=2,
        compression="gz",
    )
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        for index in range(8):
            pxlogging.emit(
                "INFO",
                "runtime.rotation.entry",
                "Rotating payload",
                index=index,
                payload="x" * 160,
            )
    finally:
        pxlogging.remove_sink(handler_id)

    archives = set(tmp_path.glob("events.jsonl.*.gz")) - {unrelated}
    assert unrelated.read_bytes() == b"not owned by this sink"
    assert len(archives) == 2
    assert json.loads(path.read_text(encoding="utf-8"))["fields"]["index"] == 7
    assert sorted(
        json.loads(gzip.decompress(archive.read_bytes()))["fields"]["index"]
        for archive in archives
    ) == [5, 6]
    if os.name == "posix":
        assert all(stat.S_IMODE(log.stat().st_mode) == 0o600 for log in [path, *archives])

    for rotation_spec in ("10 KB", "10 MB", "1 GB", "1 day", "1 hour", "00:00"):
        spec_handler = pxlogging.add_json_sink(
            tmp_path / f"spec-{rotation_spec.replace(' ', '_').replace(':', '_')}.jsonl",
            rotation=rotation_spec,
            retention=1,
        )
        pxlogging.remove_sink(spec_handler)

    with pytest.raises(ValueError, match="Unsupported rotation"):
        pxlogging.add_json_sink(tmp_path / "bad.jsonl", rotation="invalid-spec")
    with pytest.raises(ValueError, match="Unsupported compression"):
        pxlogging.add_json_sink(tmp_path / "bad.jsonl", rotation=1024, compression="rar")
    with pytest.raises(ValueError, match="Retention"):
        pxlogging.add_json_sink(tmp_path / "bad.jsonl", rotation=1024, retention=-1)
    with pytest.raises(ValueError, match="require file rotation"):
        pxlogging.add_json_sink(tmp_path / "bad.jsonl", retention=2)


def test_size_rotation_counts_bytes_without_splitting_records(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "events.log"
    handler = pxlogging.add_text_sink(path, rotation=600)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    messages = [f"{index} " + "🌊" * 100 for index in range(3)]
    try:
        for message in messages:
            pxlogging.emit("INFO", "runtime.rotation.entry", message)
    finally:
        pxlogging.remove_sink(handler)

    archives = list(path.parent.glob("events.log.*"))
    assert len(archives) == 2
    outputs = []
    for log in [*archives, path]:
        assert len(log.read_bytes()) <= 600
        lines = log.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        outputs.append(lines[0])
    assert all(any(message in line for line in outputs[:2]) for message in messages[:2])
    assert messages[2] in outputs[2]


@pytest.mark.parametrize("compression", ["bz2", "xz", "zip"])
def test_time_rotation_archives_the_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: str
) -> None:
    path = tmp_path / "events.log"
    path.write_bytes(b"existing record\n")
    os.utime(path, (0, 0))
    monkeypatch.setattr(pxlogging, "time", lambda: 6.0)
    handler = pxlogging.add_text_sink(path, rotation="00:00:05", compression=compression)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.rotation.entry", "New record")
        pxlogging.emit("INFO", "runtime.rotation.entry", "Same day")
    finally:
        pxlogging.remove_sink(handler)

    (archive,) = tmp_path.glob(f"events.log.*.{compression}")
    if compression == "zip":
        with zipfile.ZipFile(archive) as compressed:
            assert compressed.namelist() == [path.name]
            decoded = compressed.read(path.name)
    else:
        decompress = bz2.decompress if compression == "bz2" else lzma.decompress
        decoded = decompress(archive.read_bytes())
    assert decoded == b"existing record\n"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "New record" in lines[0] and "Same day" in lines[1]


def test_zero_retention_does_not_delete_other_files(tmp_path: Path) -> None:
    path = tmp_path / "events.log"
    path.write_text("old record\n", encoding="utf-8")
    os.utime(path, (0, 0))
    neighbor = tmp_path / "events.log.1999-12-31_23-59-59.gz"
    neighbor.write_bytes(b"unrelated data")
    handler = pxlogging.add_text_sink(
        path, rotation="1 second", retention=0, compression="gz"
    )
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.rotation.entry", "Fresh record")
    finally:
        pxlogging.remove_sink(handler)

    assert set(tmp_path.iterdir()) == {path, neighbor}
    assert neighbor.read_bytes() == b"unrelated data"
    line = path.read_text(encoding="utf-8")
    assert "Fresh record" in line and "old record" not in line


def test_age_retention_prunes_only_after_next_rotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.log"
    now = 0
    monkeypatch.setattr(pxlogging, "monotonic_ns", lambda: now)
    handler = pxlogging.add_text_sink(path, rotation=10, retention="1 second")
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.rotation.entry", "First")
        pxlogging.emit("INFO", "runtime.rotation.entry", "Second")
        now = 2 * 10**9
        pxlogging.emit("INFO", "runtime.rotation.entry", "Third")
    finally:
        pxlogging.remove_sink(handler)

    (archive,) = tmp_path.glob("events.log.*")
    assert "Second" in archive.read_text(encoding="utf-8")
    assert "Third" in path.read_text(encoding="utf-8")


def test_file_sink_can_compress_on_remove_without_rotation(tmp_path: Path) -> None:
    path = tmp_path / "events.log"
    handler = pxlogging.add_text_sink(path, compression="gz", enqueue=True)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.compression.start", "First record")
        pxlogging.emit("INFO", "runtime.compression.finish", "Last record")
    finally:
        pxlogging.remove_sink(handler)

    assert not path.exists()
    (archive,) = tmp_path.glob("events.log.*.gz")
    lines = gzip.decompress(archive.read_bytes()).decode().splitlines()
    assert "First record" in lines[0] and "Last record" in lines[1]


def test_retention_does_not_remove_a_replaced_archive(tmp_path: Path) -> None:
    path = tmp_path / "events.log"
    handler = pxlogging.add_text_sink(path, rotation=10, retention=1)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.rotation.entry", "First")
        pxlogging.emit("INFO", "runtime.rotation.entry", "Second")
        (first_archive,) = tmp_path.glob("events.log.*")
        first_archive.rename(tmp_path / "held.log")
        first_archive.write_text("Someone else's file\n", encoding="utf-8")
        pxlogging.emit("INFO", "runtime.rotation.entry", "Third")
    finally:
        pxlogging.remove_sink(handler)

    assert first_archive.read_text(encoding="utf-8") == "Someone else's file\n"
    (second_archive,) = set(tmp_path.glob("events.log.*")) - {first_archive}
    assert "Second" in second_archive.read_text(encoding="utf-8")


def test_compression_failure_preserves_the_active_log_and_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.jsonl"
    healthy = io.StringIO()

    def failed_compression(
        _source: BinaryIO, destination: BinaryIO, _format: str, /, *, member: str
    ) -> None:
        destination.write(b"partial archive")
        raise OSError("archive device unavailable")

    monkeypatch.setattr(pxlogging, "_compress_stream", failed_compression)
    file_handler = pxlogging.add_json_sink(
        path, rotation=10, compression="gz", enqueue=True
    )
    other_handler = pxlogging.add_json_sink(healthy)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        for index in range(3):
            pxlogging.emit("INFO", "runtime.rotation.entry", "Still logged", index=index)
    finally:
        pxlogging.remove_sink(file_handler)
        pxlogging.remove_sink(other_handler)

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text(encoding="utf-8") == healthy.getvalue()
    assert len(_read_events(healthy)) == 3


def test_rotation_does_not_accumulate_archives_when_retention_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "events.log"

    def failed_prune(*args: object, **kwargs: object) -> None:
        raise PermissionError("archive deletion refused")

    monkeypatch.setattr(pxlogging, "_discard_log_file", failed_prune)
    handler = pxlogging.add_text_sink(path, rotation=10, retention=1)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        for index in range(6):
            pxlogging.emit("INFO", "runtime.rotation.entry", f"Record {index}")
    finally:
        pxlogging.remove_sink(handler)

    archives = list(tmp_path.glob("events.log.*"))
    assert len(archives) == 2
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert all(f"Record {index}" in line for index, line in enumerate(lines, start=2))


def test_non_filesystem_sink_rejects_rotation_retention_and_compression() -> None:
    buffer = io.StringIO()
    with pytest.raises(
        ValueError,
        match="Rotation, retention, and compression require a filesystem sink.",
    ):
        pxlogging.add_json_sink(buffer, rotation=1024)
    with pytest.raises(
        ValueError,
        match="Rotation, retention, and compression require a filesystem sink.",
    ):
        pxlogging.add_text_sink(buffer, retention=2)
    with pytest.raises(
        ValueError,
        match="Rotation, retention, and compression require a filesystem sink.",
    ):
        pxlogging.add_json_sink(buffer, compression="gz")


def test_two_sinks_cannot_write_the_same_file(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    current = pxlogging.add_json_sink(path, enqueue=True)
    try:
        with pytest.raises(ValueError, match="already has a registered"):
            pxlogging.add_text_sink(str(path))
    finally:
        pxlogging.remove_sink(current)


def test_sink_write_exception_is_isolated() -> None:
    def failing_sink(_: str) -> None:
        raise RuntimeError("sink failure")

    closed_buffer = io.StringIO()
    closed_buffer.close()
    healthy_lines: list[str] = []

    bad_callable = pxlogging.add_json_sink(failing_sink)
    bad_stream = pxlogging.add_json_sink(closed_buffer)
    healthy = pxlogging.add_json_sink(healthy_lines.append)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.isolation.checked", "Still delivered", ok=True)
    finally:
        pxlogging.remove_sink(bad_callable)
        pxlogging.remove_sink(bad_stream)
        pxlogging.remove_sink(healthy)

    assert len(healthy_lines) == 1
    event = json.loads(healthy_lines[0])
    assert event["event"] == "runtime.isolation.checked"
    assert event["fields"] == {"ok": True}


def test_application_handler_failure_does_not_escape_emit() -> None:
    class FailingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            raise RuntimeError("application sink failure")

    app_logger = logging.getLogger("phydrax")
    failing = FailingHandler()
    app_logger.addHandler(failing)
    healthy = io.StringIO()
    handler_id = pxlogging.add_json_sink(healthy)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.emit("INFO", "runtime.isolation.checked", "Still delivered")
    finally:
        pxlogging.remove_sink(handler_id)
        app_logger.removeHandler(failing)
        failing.close()

    assert _read_events(healthy)[0]["event"] == "runtime.isolation.checked"
