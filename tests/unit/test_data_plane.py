#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import pytest

from phydrax._data_plane import (
    BoundedPrefetchIterator,
    IndexEpochPlan,
    StatelessIndexPermutation,
)


def _wait_until(predicate: Callable[[], bool], *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition was not satisfied before timeout")
        time.sleep(0.005)


@pytest.mark.parametrize(
    "population,batch_size,drop_last",
    [
        (1, 1, False),
        (2, 4, False),
        (7, 3, False),
        (8, 4, False),
        (9, 4, False),
        (17, 5, True),
        (257, 16, False),
    ],
    ids=[
        "singleton",
        "small-partial",
        "trailing-singleton",
        "exact-batches",
        "trailing-partial",
        "drop-last",
        "many-batches",
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2**31 - 1], ids=["zero", "one", "int32-max"])
def test_shuffled_epoch_batches_replay_cover_and_resume(
    population: int, batch_size: int, drop_last: bool, seed: int
) -> None:
    plan = IndexEpochPlan(
        population,
        batch_size,
        True,
        seed,
        4,
        drop_last,
    )
    batches = tuple(plan)
    repeated = tuple(
        IndexEpochPlan(
            population,
            batch_size,
            True,
            seed,
            4,
            drop_last,
        )
    )
    flattened = tuple(index for batch in batches for index in batch)
    expected_count = population // batch_size * batch_size if drop_last else population
    assert batches == repeated
    assert len(flattened) == expected_count
    assert len(set(flattened)) == expected_count
    assert all(0 <= index < population for index in flattened)
    assert all(len(batch) == batch_size for batch in batches[:-1])
    if batches:
        expected_last = batch_size if drop_last else population % batch_size or batch_size
        assert len(batches[-1]) == expected_last
    suffix_start = min(2, plan.batch_count)
    assert tuple(plan.iter_batches(start_batch=suffix_start)) == tuple(
        enumerate(batches[suffix_start:], suffix_start)
    )
    if not drop_last:
        assert sorted(flattened) == list(range(population))


def test_unshuffled_epoch_exact_order_and_cursor_limits() -> None:
    plan = IndexEpochPlan(5, 2, False, 0, 3, False)

    assert tuple(plan) == ((0, 1), (2, 3), (4,))
    assert tuple(plan.iter_batches(start_batch=3)) == ()
    with pytest.raises(IndexError, match="batch index"):
        plan.batch(-1)
    with pytest.raises(IndexError, match="batch index"):
        plan.batch(3)
    with pytest.raises(ValueError, match="start_batch"):
        tuple(plan.iter_batches(start_batch=-1))
    with pytest.raises(ValueError, match="start_batch"):
        tuple(plan.iter_batches(start_batch=4))


def test_drop_last_has_no_partial_batch() -> None:
    dropped = IndexEpochPlan(2, 4, False, 0, 0, True)
    assert dropped.batch_count == 0
    assert tuple(dropped) == ()


@pytest.mark.parametrize(
    "source_size,batch_size,seed,epoch,field",
    [
        (0, 1, 0, 0, "source_size"),
        (1, 0, 0, 0, "batch_size"),
        (1, 1, -1, 0, "seed"),
        (1, 1, 0, -1, "epoch"),
    ],
    ids=["empty-source", "zero-batch", "negative-seed", "negative-epoch"],
)
def test_invalid_epoch_metadata_refuses(
    source_size: int, batch_size: int, seed: int, epoch: int, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        IndexEpochPlan(source_size, batch_size, False, seed, epoch, False)


def test_compiled_permutation_matches_host_epoch() -> None:
    permutation = StatelessIndexPermutation(127, 23, 6)
    positions = jnp.arange(127, dtype=jnp.int32)
    compiled = jax.jit(jax.vmap(permutation.jax))(positions)
    host = jnp.asarray([permutation(int(position)) for position in range(127)])
    other_epoch = jnp.asarray(
        [StatelessIndexPermutation(127, 23, 7)(position) for position in range(127)]
    )

    assert jnp.array_equal(compiled, host)
    assert not jnp.array_equal(host, other_epoch)
    assert jnp.array_equal(jnp.sort(compiled), positions)


def test_permutation_known_address_order() -> None:
    assert tuple(StatelessIndexPermutation(17, 23, 6)(index) for index in range(17)) == (
        15,
        12,
        8,
        1,
        7,
        13,
        0,
        3,
        11,
        2,
        4,
        6,
        10,
        9,
        5,
        14,
        16,
    )


@pytest.mark.parametrize(
    "population,seed,epoch,field",
    [
        (0, 0, 0, "population"),
        (2**31 + 1, 0, 0, "must not exceed"),
        (1, -1, 0, "seed"),
        (1, 0, -1, "epoch"),
    ],
    ids=["empty-population", "wide-population", "negative-seed", "negative-epoch"],
)
def test_invalid_permutation_metadata_refuses(
    population: int, seed: int, epoch: int, field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        StatelessIndexPermutation(population, seed, epoch)


def test_permutation_index_outside_population_refuses() -> None:
    permutation = StatelessIndexPermutation(3, 0, 0)
    with pytest.raises(IndexError, match="out of range"):
        permutation(-1)
    with pytest.raises(IndexError, match="out of range"):
        permutation(3)


def test_large_epoch_random_access_has_bounded_host_workspace() -> None:
    population = 2**16 + 1
    script = """import sys, json, tracemalloc
from phydrax._data_plane import IndexEpochPlan
tracemalloc.start()
plan=IndexEpochPlan(int(sys.argv[1]),4,True,1,0,False)
batch=plan.batch(511)
print(json.dumps([batch,tracemalloc.get_traced_memory()[1]]))"""
    batch, peak = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", script, str(population)], text=True
        )
    )
    # Even one 32-bit permutation entry per source point exceeds this bound.
    assert peak < population
    assert len(set(batch)) == 4 and all(0 <= i < population for i in batch)
    assert len(IndexEpochPlan(2**30 + 1, 4, True, 1, 0, False).batch(1)) == 4


def test_empty_prefetch_reaches_end_and_retires_thread() -> None:
    empty_thread = "phydrax-data-plane-empty"
    empty = BoundedPrefetchIterator(
        (),
        lambda value: value,
        capacity=1,
        thread_name=empty_thread,
    )
    with empty as prepared:
        with pytest.raises(StopIteration):
            next(prepared)
    assert empty.closed
    assert not any(thread.name == empty_thread for thread in threading.enumerate())


def test_closing_full_prefetch_does_not_start_another_item() -> None:
    full_thread = "phydrax-data-plane-full"
    calls = []
    full = BoundedPrefetchIterator(
        range(10),
        lambda value: calls.append(value) or value,
        capacity=1,
        thread_name=full_thread,
    )
    full.__enter__()
    _wait_until(lambda: calls == [0])
    full.close()
    full.close()
    assert full.closed
    assert calls == [0]
    assert not any(thread.name == full_thread for thread in threading.enumerate())


def test_synchronous_preparation_error_closes_iterator() -> None:
    synchronous = BoundedPrefetchIterator(
        (1,),
        lambda value: (_ for _ in ()).throw(ValueError(f"bad value {value}")),
        capacity=0,
        thread_name="unused-synchronous-error",
    )
    with pytest.raises(ValueError, match="bad value 1"):
        next(synchronous)
    assert synchronous.closed


def test_invalid_prefetch_capacity_refuses() -> None:
    with pytest.raises(ValueError, match="capacity"):
        BoundedPrefetchIterator((), lambda value: value, capacity=-1, thread_name="x")


def test_empty_prefetch_thread_name_refuses() -> None:
    with pytest.raises(ValueError, match="thread_name"):
        BoundedPrefetchIterator((), lambda value: value, capacity=0, thread_name=" ")


def test_bounded_prefetch_is_lazy_and_capacity_zero_runs_synchronously() -> None:
    calls = []
    main_thread = threading.current_thread().name

    def prepare(value: int) -> int:
        calls.append((value, threading.current_thread().name))
        return value * 2

    iterator = BoundedPrefetchIterator(
        range(3),
        prepare,
        capacity=0,
        thread_name="unused-data-plane-thread",
    )

    assert calls == []
    with iterator as prepared:
        assert next(prepared) == 0
        assert calls == [(0, main_thread)]
    assert iterator.closed
    iterator.close()


def test_bounded_prefetch_preserves_order_and_bounded_read_ahead() -> None:
    calls = []
    thread_name = "phydrax-data-plane-bounded-test"

    def prepare(value: int) -> int:
        calls.append((value, threading.current_thread().name))
        return value * 10

    iterator = BoundedPrefetchIterator(
        range(6),
        prepare,
        capacity=2,
        thread_name=thread_name,
    )

    assert calls == []
    with iterator as prepared:
        _wait_until(lambda: len(calls) == 2)
        assert [value for value, _ in calls] == [0, 1]
        assert next(prepared) == 0
        _wait_until(lambda: len(calls) == 3)
        assert [value for value, _ in calls] == [0, 1, 2]
        assert tuple(prepared) == (10, 20, 30, 40, 50)

    assert iterator.closed
    assert all(name == thread_name for _, name in calls)
    assert not any(thread.name == thread_name for thread in threading.enumerate())


def test_bounded_prefetch_propagates_preparation_and_input_errors() -> None:
    prepare_thread = "phydrax-data-plane-prepare-error"

    def fail_prepare(value: int) -> int:
        if value == 1:
            raise ValueError("preparation failed")
        return value

    failing_prepare = BoundedPrefetchIterator(
        range(3),
        fail_prepare,
        capacity=2,
        thread_name=prepare_thread,
    )
    with pytest.raises(ValueError, match="preparation failed"):
        with failing_prepare as prepared:
            tuple(prepared)
    assert failing_prepare.closed
    assert not any(thread.name == prepare_thread for thread in threading.enumerate())

    input_thread = "phydrax-data-plane-input-error"

    def failing_items() -> Iterator[int]:
        yield 4
        raise RuntimeError("input iteration failed")

    failing_input = BoundedPrefetchIterator(
        failing_items(),
        lambda value: value,
        capacity=1,
        thread_name=input_thread,
    )
    with failing_input as prepared:
        assert next(prepared) == 4
        with pytest.raises(RuntimeError, match="input iteration failed"):
            next(prepared)
    assert failing_input.closed
    assert not any(thread.name == input_thread for thread in threading.enumerate())


def test_close_wakes_consumer_before_joining_inflight_preparation() -> None:
    entered, consumer_done = threading.Event(), threading.Event()
    output: list[int | None] = []

    def prepare(value: int) -> int:
        entered.set()
        if not consumer_done.wait(2.0):
            raise RuntimeError("blocked consumer did not observe close")
        return value

    iterator = BoundedPrefetchIterator(
        [7], prepare, capacity=1, thread_name="closing-prefetch"
    )

    def consume() -> None:
        try:
            output.append(next(iterator, None))
        finally:
            consumer_done.set()

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    assert entered.wait(2.0)
    iterator.close()
    consumer.join(2.0)
    assert output == [None] and not consumer.is_alive()
    assert not any(worker.name == "closing-prefetch" for worker in threading.enumerate())
