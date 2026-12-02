#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import asyncio
import gzip
import io
import json
import logging
import os
import stat
from collections.abc import Iterator
from pathlib import Path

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
    app_logger = logging.getLogger("phydrax.test.application_isolation")
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    application_handler = logging.StreamHandler(application_buffer)
    application_handler.setFormatter(logging.Formatter("%(message)s"))
    app_logger.addHandler(application_handler)
    phydrax_handler = pxlogging.add_json_sink(phydrax_buffer)
    pxconfig.configure(pxconfig.LoggingConfig(enabled=True))
    try:
        pxlogging.remove_sink(phydrax_handler)
        app_logger.info("application remains")
    finally:
        app_logger.removeHandler(application_handler)
    assert application_buffer.getvalue() == "application remains\n"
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


def test_file_sink_rotation_gzip_compression_and_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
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

    rotated_first = tmp_path / "events.jsonl.1.gz"
    rotated_second = tmp_path / "events.jsonl.2.gz"
    rotated_third = tmp_path / "events.jsonl.3.gz"
    assert path.exists()
    assert rotated_first.exists()
    assert rotated_second.exists()
    assert not rotated_third.exists()
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(rotated_first.stat().st_mode) == 0o600
        assert stat.S_IMODE(rotated_second.stat().st_mode) == 0o600
    decompressed = gzip.decompress(rotated_first.read_bytes()).decode("utf-8")
    rotated_events = _read_events(io.StringIO(decompressed))
    assert rotated_events
    assert all(event["event"] == "runtime.rotation.entry" for event in rotated_events)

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
