#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from operator import index
from queue import Queue, ShutDown
from threading import current_thread, Lock, Semaphore, Thread
from types import TracebackType
from typing import cast, Generic, TypeVar


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass(frozen=True, slots=True)
class _ProducerFailure:
    error: Exception


class BoundedPrefetchIterator(Iterator[OutputT], Generic[InputT, OutputT]):
    """Prepare ordered items synchronously or on one bounded producer thread.

    Closing prevents another item from starting, but it cannot interrupt a preparation
    callback already in progress. The callback must therefore complete finitely.
    """

    def __init__(
        self,
        items: Iterable[InputT],
        prepare: Callable[[InputT], OutputT],
        /,
        *,
        capacity: int,
        thread_name: str,
    ) -> None:
        resolved_capacity = index(capacity)
        if resolved_capacity < 0:
            raise ValueError("capacity must be nonnegative.")
        resolved_name = str(thread_name).strip()
        if not resolved_name:
            raise ValueError("thread_name must be non-empty.")
        self._items = iter(items)
        self._prepare = prepare
        self._capacity = resolved_capacity
        self._thread_name = resolved_name
        self._closed = False
        self._lifecycle = Lock()
        self._slots = Semaphore(resolved_capacity)
        self._queue: Queue[object] | None = (
            None if resolved_capacity == 0 else Queue(maxsize=resolved_capacity)
        )
        self._thread: Thread | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def closed(self) -> bool:
        return self._closed

    def __iter__(self) -> BoundedPrefetchIterator[InputT, OutputT]:
        return self

    def __next__(self) -> OutputT:
        if self._closed:
            raise StopIteration
        if self._queue is None:
            try:
                item = next(self._items)
                return self._prepare(item)
            except StopIteration:
                self.close()
                raise
            except Exception:
                self.close()
                raise

        self._start()
        try:
            queued = self._queue.get()
        except ShutDown:
            self.close()
            raise StopIteration
        self._slots.release()
        if isinstance(queued, _ProducerFailure):
            error = queued.error
            self.close()
            raise error.with_traceback(error.__traceback__)
        return cast(OutputT, queued)

    def close(self) -> None:
        with self._lifecycle:
            if self._closed:
                return
            self._closed = True
            if self._queue is not None:
                self._queue.shutdown(immediate=True)
                self._slots.release()
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join()

    def __enter__(self) -> BoundedPrefetchIterator[InputT, OutputT]:
        self._start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def _start(self) -> None:
        with self._lifecycle:
            queue = self._queue
            if queue is None or self._thread is not None or self._closed:
                return
            self._thread = Thread(
                target=self._produce, args=(queue,), name=self._thread_name, daemon=True
            )
            self._thread.start()

    def _produce(self, queue: Queue[object], /) -> None:
        try:
            while True:
                # Reserve capacity before advancing the input or running the
                # callback. Dequeuing one result immediately releases one slot.
                self._slots.acquire()
                if self._closed:
                    return
                try:
                    value = self._prepare(next(self._items))
                except StopIteration:
                    return
                except Exception as error:
                    queue.put_nowait(_ProducerFailure(error))
                    return
                queue.put_nowait(value)
        except ShutDown:
            return  # Concurrent close already woke any blocked consumer.
        finally:
            queue.shutdown()


__all__ = ["BoundedPrefetchIterator"]
