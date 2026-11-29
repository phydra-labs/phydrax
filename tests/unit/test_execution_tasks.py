#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host task admission, backpressure, and reservation retirement."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event, Semaphore
from typing import NoReturn

import pytest

from phydrax.execution import BoundedThreadTaskExecutor, SpawnedProcessTaskExecutor


_TIMEOUT = 10.0


class _ObservedCondition(Condition):
    """Expose entry to a real condition wait without controlling wake order."""

    def __init__(self) -> None:
        super().__init__()
        self._entered = Semaphore(0)

    def wait(self, timeout: float | None = None) -> bool:
        self._entered.release()
        return super().wait(timeout)

    def expect_waiter(self) -> None:
        assert self._entered.acquire(timeout=_TIMEOUT), "submission never waited"


def _observe_waits(
    executor: BoundedThreadTaskExecutor, monkeypatch: pytest.MonkeyPatch
) -> _ObservedCondition:
    condition = _ObservedCondition()
    monkeypatch.setattr(executor, "_condition", condition)
    return condition


def _hold_until(release: Event) -> None:
    assert release.wait(_TIMEOUT), "task was not released"


@pytest.mark.parametrize("byte_limit", [2, 4], ids=["one-fits", "both-fit"])
def test_overlapping_duplicate_waiters_admit_only_one(
    byte_limit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker_release = Event()
    winner_release = Event()
    with (
        ThreadPoolExecutor(max_workers=2) as callers,
        BoundedThreadTaskExecutor(
            maximum_pending=2, maximum_pending_bytes=byte_limit
        ) as executor,
    ):
        condition = _observe_waits(executor, monkeypatch)
        try:
            blocker = executor.submit(
                "blocker", _hold_until, blocker_release, byte_count=byte_limit
            )
            first = callers.submit(
                executor.submit, "shared", _hold_until, winner_release, byte_count=2
            )
            condition.expect_waiter()
            second = callers.submit(
                executor.submit, "shared", _hold_until, winner_release, byte_count=2
            )
            condition.expect_waiter()
            blocker_release.set()
            blocker.result(timeout=_TIMEOUT)

            admitted = [
                call
                for call in (first, second)
                if call.exception(timeout=_TIMEOUT) is None
            ]
            assert len(admitted) == 1
            winner = admitted[0].result(timeout=_TIMEOUT)
            assert not winner.done()
            refused = second if admitted[0] is first else first
            with pytest.raises(ValueError, match="duplicate task_id 'shared'"):
                refused.result(timeout=_TIMEOUT)

            spare = callers.submit(
                executor.submit, "independent", abs, -3, byte_count=byte_limit - 2
            ).result(timeout=_TIMEOUT)
            winner_release.set()
            winner.result(timeout=_TIMEOUT)
            assert spare.result(timeout=_TIMEOUT) == 3
        finally:
            blocker_release.set()
            winner_release.set()


def test_live_duplicate_is_refused_without_waiting() -> None:
    release = Event()
    with (
        ThreadPoolExecutor(max_workers=1) as callers,
        BoundedThreadTaskExecutor(maximum_pending=1, maximum_pending_bytes=1) as executor,
    ):
        try:
            live = executor.submit("shared", _hold_until, release, byte_count=1)
            duplicate = callers.submit(executor.submit, "shared", abs, -1, byte_count=1)
            with pytest.raises(ValueError, match="duplicate task_id 'shared'"):
                duplicate.result(timeout=_TIMEOUT)
            assert not live.done()
        finally:
            release.set()


def test_smaller_submission_wakes_waiter_for_same_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = Event()
    with (
        ThreadPoolExecutor(max_workers=2) as callers,
        BoundedThreadTaskExecutor(maximum_pending=2, maximum_pending_bytes=2) as executor,
    ):
        condition = _observe_waits(executor, monkeypatch)
        try:
            executor.submit("blocker", _hold_until, release, byte_count=1)
            large = callers.submit(executor.submit, "shared", abs, -1, byte_count=2)
            condition.expect_waiter()
            small = callers.submit(
                executor.submit, "shared", _hold_until, release, byte_count=1
            )
            live = small.result(timeout=_TIMEOUT)
            with pytest.raises(ValueError, match="duplicate task_id 'shared'"):
                large.result(timeout=_TIMEOUT)
            assert not live.done()
        finally:
            release.set()


@pytest.mark.parametrize(
    ("slot_limit", "blocker_bytes"), [(1, 1), (2, 2)], ids=["slots", "bytes"]
)
def test_completion_releases_exhausted_capacity(
    slot_limit: int, blocker_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = Event()
    with (
        ThreadPoolExecutor(max_workers=1) as callers,
        BoundedThreadTaskExecutor(
            maximum_pending=slot_limit, maximum_pending_bytes=2
        ) as executor,
    ):
        condition = _observe_waits(executor, monkeypatch)
        try:
            first = executor.submit(
                "first", _hold_until, release, byte_count=blocker_bytes
            )
            waiting = callers.submit(
                executor.submit, "next", abs, -7, byte_count=blocker_bytes
            )
            condition.expect_waiter()
        finally:
            release.set()
        first.result(timeout=_TIMEOUT)
        assert waiting.result(timeout=_TIMEOUT).result(timeout=_TIMEOUT) == 7


def test_close_refuses_waiting_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    release = Event()
    with (
        ThreadPoolExecutor(max_workers=2) as callers,
        BoundedThreadTaskExecutor(maximum_pending=1) as executor,
    ):
        condition = _observe_waits(executor, monkeypatch)
        try:
            live = executor.submit("live", _hold_until, release)
            waiting = callers.submit(executor.submit, "next", abs, -1)
            condition.expect_waiter()
            closing = callers.submit(executor.close)
            with pytest.raises(RuntimeError, match="closed while waiting for capacity"):
                waiting.result(timeout=_TIMEOUT)
            assert not live.done()
        finally:
            release.set()
        closing.result(timeout=_TIMEOUT)


@pytest.mark.parametrize(
    "executor_type",
    [BoundedThreadTaskExecutor, SpawnedProcessTaskExecutor],
    ids=["thread", "spawn"],
)
def test_synchronous_submit_failure_releases_id_slot_and_bytes(
    executor_type: type[BoundedThreadTaskExecutor] | type[SpawnedProcessTaskExecutor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_submit(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("pool refused submission")

    with (
        ThreadPoolExecutor(max_workers=1) as callers,
        executor_type(maximum_pending=1, maximum_pending_bytes=8) as executor,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(executor._executor, "submit", fail_submit)
            with pytest.raises(RuntimeError, match="pool refused submission"):
                executor.submit("retry", abs, -7, byte_count=8)

        retried = callers.submit(executor.submit, "retry", abs, -7, byte_count=8)
        assert retried.result(timeout=_TIMEOUT).result(timeout=_TIMEOUT) == 7


def test_completed_task_id_can_be_reused() -> None:
    with (
        ThreadPoolExecutor(max_workers=1) as callers,
        BoundedThreadTaskExecutor(maximum_pending=1, maximum_pending_bytes=1) as executor,
    ):
        first = executor.submit("reusable", abs, -7, byte_count=1)
        assert first.result(timeout=_TIMEOUT) == 7
        # Admitting a different ID proves the first reservation has been released.
        intervening = callers.submit(executor.submit, "other", abs, -3, byte_count=1)
        assert intervening.result(timeout=_TIMEOUT).result(timeout=_TIMEOUT) == 3
        reused = callers.submit(executor.submit, "reusable", abs, -9, byte_count=1)
        assert reused.result(timeout=_TIMEOUT).result(timeout=_TIMEOUT) == 9
