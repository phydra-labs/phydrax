#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import gc
import math
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from benchmarks import _runtime as benchmark_runtime
from benchmarks._runtime import (
    DurationDistribution,
    measure_paired_alternating,
    PairedBenchmarkResult,
)


@pytest.mark.parametrize(
    ("names", "expected_schedule"),
    (
        (
            ("A", "B"),
            (
                ("A", "B"),
                ("B", "A"),
                ("A", "B"),
                ("B", "A"),
                ("A", "B"),
            ),
        ),
        (
            ("A", "B", "C"),
            (
                ("A", "B", "C"),
                ("B", "C", "A"),
                ("C", "A", "B"),
                ("A", "B", "C"),
                ("B", "C", "A"),
            ),
        ),
    ),
    ids=("two-entries", "three-entries"),
)
def test_paired_alternating_rotates_schedule_across_repeats(
    names: tuple[str, ...],
    expected_schedule: tuple[tuple[str, ...], ...],
) -> None:
    events: list[tuple[str, str, int]] = []
    counts: dict[str, int] = {name: 0 for name in names}

    def make_operation(entry_name: str) -> Callable[[], tuple[str, int]]:
        def operation() -> tuple[str, int]:
            counts[entry_name] += 1
            count = counts[entry_name]
            events.append(("run", entry_name, count))
            return (entry_name, count)

        return operation

    def synchronizer(value: tuple[str, int]) -> tuple[str, int]:
        entry_name, count = value
        events.append(("sync", entry_name, count))
        return value

    entries = tuple((name, make_operation(name)) for name in names)
    last_outputs, result = measure_paired_alternating(
        entries,
        warmup=1,
        repeats=5,
        synchronizer=synchronizer,
    )

    assert isinstance(result, PairedBenchmarkResult)
    assert result.order_schedule == expected_schedule
    assert tuple(result.distributions.keys()) == names
    assert tuple(last_outputs.keys()) == names
    for name in names:
        assert result.distributions[name].count == 5
        assert last_outputs[name] == (name, 6)
    assert result.settle_seconds == 0.0
    assert result.validated_samples == 0

    expected_events: list[tuple[str, str, int]] = []
    for name in names:
        expected_events.append(("run", name, 1))
        expected_events.append(("sync", name, 1))
    seen_counts = {name: 1 for name in names}
    for trial_order in expected_schedule:
        for name in trial_order:
            seen_counts[name] += 1
            expected_events.append(("run", name, seen_counts[name]))
            expected_events.append(("sync", name, seen_counts[name]))
    assert events == expected_events


@pytest.mark.parametrize("warmup", (0, 2), ids=("no-warmup", "two-warmups"))
def test_paired_alternating_excludes_warmups_and_releases_prior_outputs(
    warmup: int,
) -> None:
    calls = {"first": 0, "second": 0}
    references: list[weakref.ReferenceType[np.ndarray]] = []

    def make_operation(name: str) -> Callable[[], np.ndarray]:
        def operation() -> np.ndarray:
            calls[name] += 1
            array = np.full((8,), float(calls[name]), dtype=np.float64)
            references.append(weakref.ref(array))
            return array

        return operation

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        last_outputs, result = measure_paired_alternating(
            (("first", make_operation("first")), ("second", make_operation("second"))),
            warmup=warmup,
            repeats=4,
        )
        assert calls == {"first": warmup + 4, "second": warmup + 4}
        assert result.distributions["first"].count == 4
        assert result.distributions["second"].count == 4
        alive = [reference() for reference in references if reference() is not None]
        assert len(alive) == 2
        assert {id(item) for item in alive} == {
            id(last_outputs["first"]),
            id(last_outputs["second"]),
        }
    finally:
        if was_enabled:
            gc.enable()


def test_paired_alternating_runs_validator_and_settle_outside_timed_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = 0.0
    sleeps: list[float] = []
    validated: list[tuple[str, int]] = []
    counts = {"fast": 0, "slow": 0}

    def fake_perf_counter() -> float:
        return clock

    def fake_sleep(seconds: float) -> None:
        nonlocal clock
        sleeps.append(seconds)
        clock += 100.0

    monkeypatch.setattr(benchmark_runtime.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(benchmark_runtime.time, "sleep", fake_sleep)

    def make_operation(name: str, duration: float) -> Callable[[], int]:
        def operation() -> int:
            nonlocal clock
            counts[name] += 1
            clock += duration
            return counts[name]

        return operation

    def synchronizer(value: int) -> int:
        nonlocal clock
        clock += 0.001
        return value

    def validator(name: str, value: int) -> None:
        nonlocal clock
        validated.append((name, value))
        clock += 10.0

    last_outputs, result = measure_paired_alternating(
        (
            ("fast", make_operation("fast", 0.002)),
            ("slow", make_operation("slow", 0.005)),
        ),
        warmup=1,
        repeats=3,
        settle_seconds=0.025,
        synchronizer=synchronizer,
        validator=validator,
    )

    assert last_outputs == {"fast": 4, "slow": 4}
    assert result.settle_seconds == pytest.approx(0.025)
    assert result.validated_samples == 6
    assert sleeps == [0.025] * 6
    assert validated == [
        ("fast", 1),
        ("slow", 1),
        ("fast", 2),
        ("slow", 2),
        ("slow", 3),
        ("fast", 3),
        ("fast", 4),
        ("slow", 4),
    ]
    assert result.distributions["fast"].samples_seconds == pytest.approx(
        (0.003, 0.003, 0.003)
    )
    assert result.distributions["slow"].samples_seconds == pytest.approx(
        (0.006, 0.006, 0.006)
    )


def test_paired_alternating_skips_sleep_when_settle_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_sleep(seconds: float) -> None:
        raise AssertionError(f"Unexpected sleep({seconds}) when settle_seconds=0.0.")

    monkeypatch.setattr(benchmark_runtime.time, "sleep", fail_sleep)
    _, result = measure_paired_alternating(
        (("left", lambda: 1), ("right", lambda: 2)),
        warmup=1,
        repeats=2,
        settle_seconds=0.0,
    )
    assert result.settle_seconds == 0.0


def test_paired_alternating_validator_fails_fast_in_warmup() -> None:
    executed: list[str] = []

    def make_operation(name: str) -> Callable[[], str]:
        def operation() -> str:
            executed.append(name)
            return name

        return operation

    def validator(name: str, output: str) -> None:
        if name == "first":
            raise RuntimeError(f"invalid warmup output: {output}")

    with pytest.raises(RuntimeError, match="invalid warmup output: first"):
        measure_paired_alternating(
            (("first", make_operation("first")), ("second", make_operation("second"))),
            warmup=2,
            repeats=3,
            validator=validator,
        )

    assert executed == ["first"]


def test_paired_alternating_validator_fails_fast_in_measured_trial() -> None:
    executed: list[tuple[str, int]] = []
    counts = {"alpha": 0, "beta": 0}

    def make_operation(name: str) -> Callable[[], int]:
        def operation() -> int:
            counts[name] += 1
            executed.append((name, counts[name]))
            return counts[name]

        return operation

    def validator(name: str, output: int) -> None:
        # Warmup is call 1; trial 0 is call 2; trial 1 rotates beta first (call 3).
        if name == "beta" and output == 3:
            raise ValueError("corrupted measured sample")

    with pytest.raises(ValueError, match="corrupted measured sample"):
        measure_paired_alternating(
            (("alpha", make_operation("alpha")), ("beta", make_operation("beta"))),
            warmup=1,
            repeats=4,
            validator=validator,
        )

    assert executed == [
        ("alpha", 1),
        ("beta", 1),
        ("alpha", 2),
        ("beta", 2),
        ("beta", 3),
    ]


@pytest.mark.parametrize(
    ("kwargs", "error_type", "match"),
    (
        ({"entries": ()}, ValueError, "at least two"),
        ({"entries": (("only", lambda: 1),)}, ValueError, "at least two"),
        (
            {"entries": (("dup", lambda: 1), ("dup", lambda: 2))},
            ValueError,
            "Duplicate entry name",
        ),
        (
            {"entries": (("", lambda: 1), ("valid", lambda: 2))},
            ValueError,
            "non-empty stripped string",
        ),
        (
            {"entries": (("   ", lambda: 1), ("valid", lambda: 2))},
            ValueError,
            "non-empty stripped string",
        ),
        (
            {"entries": ((" padded", lambda: 1), ("valid", lambda: 2))},
            ValueError,
            "non-empty stripped string",
        ),
        (
            {"entries": (("padded ", lambda: 1), ("valid", lambda: 2))},
            ValueError,
            "non-empty stripped string",
        ),
        (
            {"entries": ((123, lambda: 1), ("valid", lambda: 2))},
            TypeError,
            "must be a string",
        ),
        (
            {"entries": (("a", "not-callable"), ("b", lambda: 2))},
            TypeError,
            "must be callable",
        ),
        ({"warmup": True}, TypeError, "warmup must be an integer"),
        ({"warmup": False}, TypeError, "warmup must be an integer"),
        ({"warmup": 1.0}, TypeError, "warmup must be an integer"),
        ({"warmup": -1}, ValueError, "warmup must be nonnegative"),
        ({"repeats": True}, TypeError, "repeats must be an integer"),
        ({"repeats": False}, TypeError, "repeats must be an integer"),
        ({"repeats": 2.0}, TypeError, "repeats must be an integer"),
        ({"repeats": 0}, ValueError, "repeats must be positive"),
        ({"repeats": -2}, ValueError, "repeats must be positive"),
        ({"settle_seconds": True}, TypeError, "settle_seconds"),
        ({"settle_seconds": False}, TypeError, "settle_seconds"),
        ({"settle_seconds": -0.01}, ValueError, "finite and nonnegative"),
        ({"settle_seconds": math.nan}, ValueError, "finite and nonnegative"),
        ({"settle_seconds": math.inf}, ValueError, "finite and nonnegative"),
        ({"settle_seconds": -math.inf}, ValueError, "finite and nonnegative"),
        ({"synchronizer": "bad"}, TypeError, "synchronizer must be callable"),
        ({"validator": "bad"}, TypeError, "validator must be callable"),
    ),
    ids=(
        "zero-entries",
        "single-entry",
        "duplicate-names",
        "empty-name",
        "whitespace-name",
        "leading-space-name",
        "trailing-space-name",
        "non-string-name",
        "non-callable-op",
        "warmup-true",
        "warmup-false",
        "warmup-float",
        "warmup-negative",
        "repeats-true",
        "repeats-false",
        "repeats-float",
        "repeats-zero",
        "repeats-negative",
        "settle-true",
        "settle-false",
        "settle-negative",
        "settle-nan",
        "settle-pos-inf",
        "settle-neg-inf",
        "bad-synchronizer",
        "bad-validator",
    ),
)
def test_paired_alternating_rejects_invalid_arguments(
    kwargs: dict[str, Any],
    error_type: type[Exception],
    match: str,
) -> None:
    call_kwargs: dict[str, Any] = {
        "entries": (("a", lambda: 1), ("b", lambda: 2)),
        "warmup": 0,
        "repeats": 2,
        "settle_seconds": 0.0,
    }
    call_kwargs.update(kwargs)
    with pytest.raises(error_type, match=match):
        measure_paired_alternating(**call_kwargs)


def test_paired_benchmark_result_to_dict_units_and_immutability() -> None:
    result = PairedBenchmarkResult(
        order_schedule=(("first", "second"), ("second", "first")),
        distributions={
            "first": DurationDistribution((0.001, 0.003)),
            "second": DurationDistribution((0.002, 0.004)),
        },
        settle_seconds=0.05,
        validated_samples=4,
    )

    seconds_payload = result.to_dict()
    assert seconds_payload == {
        "order_schedule": [["first", "second"], ["second", "first"]],
        "distributions": {
            "first": {
                "count": 2,
                "samples_seconds": [0.001, 0.003],
                "min_seconds": 0.001,
                "median_seconds": 0.002,
                "mean_seconds": 0.002,
                "std_seconds": pytest.approx(0.001),
                "max_seconds": 0.003,
            },
            "second": {
                "count": 2,
                "samples_seconds": [0.002, 0.004],
                "min_seconds": 0.002,
                "median_seconds": 0.003,
                "mean_seconds": 0.003,
                "std_seconds": pytest.approx(0.001),
                "max_seconds": 0.004,
            },
        },
        "settle_seconds": 0.05,
        "validated_samples": 4,
    }

    milliseconds_payload = result.to_dict(unit="milliseconds")
    assert milliseconds_payload == {
        "order_schedule": [["first", "second"], ["second", "first"]],
        "distributions": {
            "first": {
                "count": 2,
                "samples_ms": [1.0, 3.0],
                "min_ms": 1.0,
                "median_ms": 2.0,
                "mean_ms": 2.0,
                "std_ms": pytest.approx(1.0),
                "max_ms": 3.0,
            },
            "second": {
                "count": 2,
                "samples_ms": [2.0, 4.0],
                "min_ms": 2.0,
                "median_ms": 3.0,
                "mean_ms": 3.0,
                "std_ms": pytest.approx(1.0),
                "max_ms": 4.0,
            },
        },
        "settle_seconds": 0.05,
        "validated_samples": 4,
    }

    with pytest.raises(ValueError, match="Duration unit"):
        result.to_dict(unit="minutes")  # ty: ignore[invalid-argument-type]

    with pytest.raises(TypeError):
        result.distributions["first"] = DurationDistribution((0.0,))  # ty: ignore[invalid-assignment]
