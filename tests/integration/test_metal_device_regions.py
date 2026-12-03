"""Bounded ordered maps/recurrences and their general-path admission boundary.

The existing streamed-relation forward workload's 64-event coordinate/weight
maps use the same dynamic-slice/update lowering as ``gather_routes`` below.
Profiler evidence must additionally show ``phydrax_bounded_ordered_region_*``;
semantic equality alone does not establish admission or a performance claim.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from jax.experimental import io_callback

from phydrax import solver, sparse
from phydrax._jax_config import default_device
from tests._support.metal_qualification import metal_device, record_metal_execution


pytestmark = pytest.mark.metal_native

type RecordProperty = Callable[[str, object], None]


@pytest.fixture
def device() -> Iterator[jax.Device]:
    selected = metal_device()
    with default_device(selected):
        yield selected


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.uint64])
def test_existing_sparse_ordered_gather_replays_dynamic_values(
    device: jax.Device, record_property: RecordProperty, dtype: type[np.generic]
) -> None:
    # Duplicate indices, invalid routes and signed zero belong to the actual
    # sparse API, not a synthetic empty loop. Same executable, different inputs.
    indices = np.asarray([3, 1, 3, 0, 2, 1, 0, 3] * 8, np.int32)
    valid = np.ones(64, np.bool_)
    valid[::7] = False
    relation = sparse.EdgeRelation(
        jax.device_put(indices, device),
        jnp.arange(64, dtype=jnp.int32),
        source_size=4,
        target_size=64,
        valid=jax.device_put(valid, device),
    )
    program = jax.jit(
        lambda x: sparse.gather_routes(relation, x, accumulation="deterministic")
    )
    if dtype == np.float32:
        host = np.asarray([[0.0, -0.0, np.nan], [1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype)
    elif dtype == np.int64:
        host = np.asarray(
            [[2**60 + 10 * row + k for k in range(3)] for row in range(4)], dtype
        )
    else:
        host = np.asarray(
            [[2**63 + 10 * row + k for k in range(3)] for row in range(4)], dtype
        )
    results = []
    for current in (host, host[::-1].copy()):
        result = program(jax.device_put(current, device))
        expected = np.where(valid[:, None], current[indices], np.zeros((), dtype))
        actual = np.asarray(result)
        assert actual.dtype == dtype and actual.shape == (64, 3)
        if dtype == np.float32:
            np.testing.assert_array_equal(
                actual.view(np.uint32), expected.view(np.uint32)
            )
        else:
            np.testing.assert_array_equal(actual, expected)
        results.append(result)
    record_metal_execution(record_property, *results)


@pytest.mark.parametrize("steps", [0, 1, 17])
def test_ordered_recurrence_preserves_event_rounding_and_selected_branch(
    device: jax.Device, record_property: RecordProperty, steps: int
) -> None:
    increments = np.asarray([1e8, 1, -1e8, 3, -0.0] * 4, np.float32)
    enabled = np.asarray([True, False, True, True, False] * 4)

    @jax.jit
    def program(values: jax.Array, mask: jax.Array, start: jax.Array) -> jax.Array:
        def step(index: jax.Array, total: jax.Array) -> jax.Array:
            return lax.cond(mask[index], lambda x: x + values[index], lambda x: x, total)

        return lax.fori_loop(0, steps, step, start)

    initial = np.asarray(-0.0, np.float32)
    expected = initial
    for index in range(steps):
        if enabled[index]:
            expected = np.asarray(expected + increments[index], np.float32)
    result = program(
        jax.device_put(increments, device),
        jax.device_put(enabled, device),
        jax.device_put(initial, device),
    )
    np.testing.assert_array_equal(
        np.asarray(result).view(np.uint32), expected.view(np.uint32)
    )
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("index_dtype", [np.int64, np.uint64])
def test_indexed_device_map_clamps_full_width_starts(
    device: jax.Device, record_property: RecordProperty, index_dtype: type[np.generic]
) -> None:
    starts = np.asarray(
        [-(2**63), -1, 0, 2, 2**63 - 1]
        if index_dtype == np.int64
        else [0, 1, 2, 2**63, 2**64 - 1],
        index_dtype,
    )
    host = np.asarray([-(2**60) + 3, 2**59 + 1, 7, 11], np.int64)

    @jax.jit
    def program(source: jax.Array, indices: jax.Array) -> jax.Array:
        return lax.map(
            lambda index: lax.dynamic_slice(
                source, (index,), (2,), allow_negative_indices=False
            ),
            indices,
        )

    result = program(jax.device_put(host, device), jax.device_put(starts, device))
    expected = np.stack(
        [host[max(0, min(int(i), 2)) : max(0, min(int(i), 2)) + 2] for i in starts]
    )
    np.testing.assert_array_equal(np.asarray(result), expected)
    record_metal_execution(record_property, result)


@pytest.mark.parametrize("ordered", [False, True])
def test_callbacks_in_selected_branches_keep_general_loop_contract(
    device: jax.Device, record_property: RecordProperty, ordered: bool
) -> None:
    calls: list[int] = []
    signature = jax.ShapeDtypeStruct((), np.int64)

    def callback(value: np.ndarray) -> np.ndarray:
        calls.append(int(value))
        return np.asarray(value + np.int64(7), np.int64)

    @jax.jit
    def program(start: jax.Array, selected: jax.Array) -> jax.Array:
        def step(index: jax.Array, total: jax.Array) -> jax.Array:
            def branch(value: jax.Array) -> jax.Array:
                if ordered:
                    return io_callback(callback, signature, value, ordered=True)
                return jax.pure_callback(callback, signature, value)

            return lax.cond(selected, branch, lambda value: value + np.int64(1), total)

        return lax.fori_loop(0, 4, step, start)

    results = []
    for selected in (False, True):
        calls.clear()
        result = jax.block_until_ready(
            program(
                jax.device_put(np.int64(2), device),
                jax.device_put(np.bool_(selected), device),
            )
        )
        assert int(np.asarray(result)) == (30 if selected else 6)
        assert calls == ([2, 9, 16, 23] if selected else [])
        results.append(result)
    record_metal_execution(record_property, *results)


def test_dynamic_bounds_remain_correct_general_gpu_loop(
    device: jax.Device, record_property: RecordProperty
) -> None:
    @jax.jit
    def program(limit: jax.Array, initial: jax.Array) -> jax.Array:
        return lax.fori_loop(0, limit, lambda i, carry: carry + np.int64(3), initial)

    results = []
    for limit in (0, 3, 9):
        result = program(
            jax.device_put(np.int64(limit), device),
            jax.device_put(np.int64(2**55 + 1), device),
        )
        assert int(np.asarray(result)) == 2**55 + 1 + 3 * limit
        results.append(result)
    record_metal_execution(record_property, *results)


def test_device_region_reads_strided_inputs_and_parallel_carried_assignments(
    device: jax.Device, record_property: RecordProperty
) -> None:
    host = np.arange(48, dtype=np.float32).reshape(3, 16)
    indices = np.asarray([15, 1, 8, 1, 0, 4, 2, 7], np.int32)

    @jax.jit
    def mapped(source: jax.Array, indices: jax.Array) -> jax.Array:
        transposed = source.T
        return lax.map(lambda index: transposed[index], indices)

    @jax.jit
    def swapped(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
        return lax.fori_loop(0, 7, lambda i, carry: (carry[1], carry[0]), (a, b))

    result = mapped(jax.device_put(host, device), jax.device_put(indices, device))
    np.testing.assert_array_equal(np.asarray(result), host.T[indices])
    a, b = swapped(
        jax.device_put(np.int64(2**60 + 1), device),
        jax.device_put(np.int64(-(2**60) + 3), device),
    )
    assert int(np.asarray(a)) == -(2**60) + 3
    assert int(np.asarray(b)) == 2**60 + 1
    record_metal_execution(record_property, result, a, b)


def test_data_parallel_map_large_trip_count_matches_host(
    device: jax.Device, record_property: RecordProperty
) -> None:
    rng = np.random.default_rng(20261203)
    host_x = rng.standard_normal((512, 4)).astype(np.float32)
    host_ids = np.int64(2**55) + np.arange(512, dtype=np.int64) * np.int64(17)

    @jax.jit
    def program(x: jax.Array, ids: jax.Array) -> tuple[jax.Array, jax.Array]:
        def step(pair: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            row, tag = pair
            return (
                row * row + np.float32(0.5) * row - np.float32(1.25),
                tag ^ np.int64(0x5A5A),
            )

        return lax.map(step, (x, ids))

    # Exercise hlo_tanh inside DataParallelMap on large magnitudes (|x| > 44.36 overflows
    # raw Apple Metal MSL tanh to NaN), signed zeros, infinities, and NaN.
    @jax.jit
    def tanh_map(values: jax.Array) -> jax.Array:
        return lax.map(lambda v: jnp.tanh(v), values)

    extreme = np.asarray(
        [
            -100.0,
            -50.0,
            -15.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            15.0,
            50.0,
            100.0,
            -np.inf,
            np.inf,
            np.nan,
        ],
        dtype=np.float32,
    )
    tanh_out = tanh_map(jax.device_put(extreme, device))
    tanh_actual = np.asarray(tanh_out)
    tanh_expected = np.tanh(extreme)
    np.testing.assert_allclose(tanh_actual[:-1], tanh_expected[:-1], rtol=1e-6, atol=1e-6)
    assert np.isnan(tanh_actual[-1])
    assert int(tanh_actual[4].view(np.uint32)) == 0x80000000
    assert int(tanh_actual[5].view(np.uint32)) == 0x00000000

    results: list[jax.Array] = [tanh_out]
    for scale in (np.float32(1.0), np.float32(-2.0)):
        cur_x = (host_x * scale).astype(np.float32)
        out_x, out_ids = program(
            jax.device_put(cur_x, device), jax.device_put(host_ids, device)
        )
        expected_x = (
            cur_x.astype(np.float64) ** 2 + 0.5 * cur_x.astype(np.float64) - 1.25
        ).astype(np.float32)
        expected_ids = host_ids ^ np.int64(0x5A5A)
        np.testing.assert_allclose(np.asarray(out_x), expected_x, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(out_ids), expected_ids)
        results.extend((out_x, out_ids))
    record_metal_execution(record_property, *results)


def test_leading_lane_parallel_searchsorted_uint64_and_batched_int32(
    device: jax.Device, record_property: RecordProperty
) -> None:
    rng = np.random.default_rng(20261204)
    # Full-width uint64 Morton-style codes above 2**53 and 2**63.
    raw_u64 = np.sort(
        np.uint64(2**63) + rng.integers(0, 2**60, size=512, dtype=np.uint64)
    )
    queries_u64 = np.concatenate(
        [
            np.asarray([0, raw_u64[0], raw_u64[127], raw_u64[-1], 2**64 - 1], np.uint64),
            raw_u64[rng.integers(0, 512, size=123)],
        ]
    )
    batched_hay = np.sort(
        rng.integers(-5000, 5000, size=(32, 64), dtype=np.int32), axis=1
    )
    batched_q = rng.integers(-5100, 5100, size=(32, 16), dtype=np.int32)

    @jax.jit
    def program(
        hay64: jax.Array, q64: jax.Array, hay32: jax.Array, q32: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return (
            jnp.searchsorted(hay64, q64, side="left"),
            jnp.searchsorted(hay64, q64, side="right"),
            jax.vmap(lambda h, q: jnp.searchsorted(h, q, side="left"))(hay32, q32),
            jax.vmap(lambda h, q: jnp.searchsorted(h, q, side="right"))(hay32, q32),
        )

    left64, right64, b_left, b_right = program(
        jax.device_put(raw_u64, device),
        jax.device_put(queries_u64, device),
        jax.device_put(batched_hay, device),
        jax.device_put(batched_q, device),
    )
    np.testing.assert_array_equal(
        np.asarray(left64), np.searchsorted(raw_u64, queries_u64, side="left")
    )
    np.testing.assert_array_equal(
        np.asarray(right64), np.searchsorted(raw_u64, queries_u64, side="right")
    )
    expected_bl = np.stack(
        [np.searchsorted(batched_hay[i], batched_q[i], side="left") for i in range(32)]
    )
    expected_br = np.stack(
        [np.searchsorted(batched_hay[i], batched_q[i], side="right") for i in range(32)]
    )
    np.testing.assert_array_equal(np.asarray(b_left), expected_bl)
    np.testing.assert_array_equal(np.asarray(b_right), expected_br)
    record_metal_execution(record_property, left64, right64, b_left, b_right)


@pytest.mark.parametrize("policy", ["deterministic", "compensated"])
def test_trailing_channel_parallel_streamed_segments_primal_and_derivatives(
    device: jax.Device,
    record_property: RecordProperty,
    policy: sparse.RelationAccumulation,
) -> None:
    rng = np.random.default_rng(20261205)
    targets = rng.integers(0, 8, size=64, dtype=np.int32)
    valid = np.ones(64, dtype=np.bool_)
    valid[::9] = False
    relation = sparse.EdgeRelation(
        jnp.arange(64, dtype=jnp.int32),
        jax.device_put(targets, device),
        source_size=64,
        target_size=8,
        valid=jax.device_put(valid, device),
    )
    host_x = rng.standard_normal((64, 8)).astype(np.float32)
    host_v = rng.standard_normal((64, 8)).astype(np.float32)
    host_w = rng.standard_normal((8, 8)).astype(np.float32)
    if policy == "compensated":
        host_x[0, :] = np.float32(1e7)
        host_x[1, :] = np.float32(1.0)
        host_x[2, :] = np.float32(-1e7)
        targets[:3] = 0
        valid[:3] = True
        relation = sparse.EdgeRelation(
            jnp.arange(64, dtype=jnp.int32),
            jax.device_put(targets, device),
            source_size=64,
            target_size=8,
            valid=jax.device_put(valid, device),
        )

    def reduced(x: jax.Array) -> jax.Array:
        return sparse.route_reduce(relation, x, reduction="sum", accumulation=policy)

    def objective(x: jax.Array, w: jax.Array) -> jax.Array:
        y = reduced(x)
        return jnp.sum(y * y * w)

    @jax.jit
    def program(
        x: jax.Array, v: jax.Array, w: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        primal, tangent = jax.jvp(reduced, (x,), (v,))
        grad_x = jax.grad(objective, argnums=0)(x, w)
        _, hvp = jax.jvp(lambda z: jax.grad(objective, argnums=0)(z, w), (x,), (v,))
        return primal, tangent, grad_x, hvp

    primal, tangent, grad_x, hvp = program(
        jax.device_put(host_x, device),
        jax.device_put(host_v, device),
        jax.device_put(host_w, device),
    )
    ref_y = np.zeros((8, 8), dtype=np.float64)
    ref_t = np.zeros((8, 8), dtype=np.float64)
    for row in range(64):
        if valid[row]:
            ref_y[targets[row]] += host_x[row].astype(np.float64)
            ref_t[targets[row]] += host_v[row].astype(np.float64)
    ref_g = np.zeros((64, 8), dtype=np.float64)
    ref_h = np.zeros((64, 8), dtype=np.float64)
    w64 = host_w.astype(np.float64)
    for row in range(64):
        if valid[row]:
            ref_g[row] = 2.0 * ref_y[targets[row]] * w64[targets[row]]
            ref_h[row] = 2.0 * ref_t[targets[row]] * w64[targets[row]]

    tol = 1e-4 if policy == "compensated" else 1e-3
    np.testing.assert_allclose(np.asarray(primal), ref_y, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(tangent), ref_t, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grad_x), ref_g, rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(hvp), ref_h, rtol=1e-4, atol=1e-4)
    record_metal_execution(record_property, primal, tangent, grad_x, hvp)


def test_reverse_gather_duplicate_indices_fused_add_dus_is_exact(
    device: jax.Device, record_property: RecordProperty
) -> None:
    rng = np.random.default_rng(20261206)
    table = rng.standard_normal((16, 8)).astype(np.float32)
    indices = np.asarray([3, 3, 1, 15, 3, 0, 1, 7] * 8, dtype=np.int32)
    weights = rng.standard_normal((64, 8)).astype(np.float32)

    @jax.jit
    def program(t: jax.Array, idx: jax.Array, w: jax.Array) -> jax.Array:
        def loss(tbl: jax.Array) -> jax.Array:
            gathered = lax.map(lambda i: tbl[i], idx)
            return jnp.sum(gathered * w)

        return jax.grad(loss)(t)

    grad_t = program(
        jax.device_put(table, device),
        jax.device_put(indices, device),
        jax.device_put(weights, device),
    )
    expected = np.zeros((16, 8), dtype=np.float64)
    for row in range(64):
        expected[indices[row]] += weights[row].astype(np.float64)
    np.testing.assert_allclose(
        np.asarray(grad_t), expected.astype(np.float32), rtol=1e-5, atol=1e-5
    )
    record_metal_execution(record_property, grad_t)


def test_cooperative_slab_wide_state_and_device_scratch_matches_host(
    device: jax.Device, record_property: RecordProperty
) -> None:
    # 38 carried arrays (> Metal's 31-buffer limit) plus a 64 KiB intermediate
    # (> 32 KiB private-memory limit) exercises dtype-slab packing and scratch slabs.
    base_vec = np.linspace(-1.0, 1.0, 4096, dtype=np.float32)
    scalars_f32 = tuple(np.float32(0.1 * (i + 1)) for i in range(18))
    scalars_i32 = tuple(np.int32(i + 1) for i in range(10))
    scalars_i64 = tuple(np.int64(2**50 + i) for i in range(8))
    flag = np.bool_(True)

    @jax.jit
    def program(
        vec: jax.Array,
        f32s: tuple[jax.Array, ...],
        i32s: tuple[jax.Array, ...],
        i64s: tuple[jax.Array, ...],
        active: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        init_state = (vec, *f32s, *i32s, *i64s, active)

        def body(step: jax.Array, state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
            v = state[0]
            fs = state[1:19]
            is32 = state[19:29]
            is64 = state[29:37]
            act = state[37]
            # Multiple 16 KiB temporaries exceeding 32 KiB total scratch.
            t1 = v * np.float32(0.95) + fs[0]
            t2 = t1 * t1 - fs[1]
            t3 = jnp.where(act, t1 + np.float32(0.01) * t2, v)
            next_fs = tuple(fs[(k + 1) % 18] + np.float32(0.05) for k in range(18))
            next_i32 = tuple(x + step.astype(np.int32) for x in is32)
            next_i64 = tuple(x + np.int64(3) for x in is64)
            return (t3, *next_fs, *next_i32, *next_i64, jnp.logical_not(act))

        final = lax.fori_loop(0, 6, body, init_state)
        return final[0], final[1], final[19], final[29], final[37]

    out = program(
        jax.device_put(base_vec, device),
        tuple(jax.device_put(x, device) for x in scalars_f32),
        tuple(jax.device_put(x, device) for x in scalars_i32),
        tuple(jax.device_put(x, device) for x in scalars_i64),
        jax.device_put(flag, device),
    )
    v = base_vec.copy()
    fs = list(scalars_f32)
    is32 = list(scalars_i32)
    is64 = list(scalars_i64)
    act = bool(flag)
    for step in range(6):
        t1 = (v * np.float32(0.95) + fs[0]).astype(np.float32)
        t2 = (t1 * t1 - fs[1]).astype(np.float32)
        v = (t1 + np.float32(0.01) * t2).astype(np.float32) if act else v
        fs = [np.float32(fs[(k + 1) % 18] + np.float32(0.05)) for k in range(18)]
        is32 = [np.int32(x + np.int32(step)) for x in is32]
        is64 = [np.int64(x + np.int64(3)) for x in is64]
        act = not act
    np.testing.assert_allclose(np.asarray(out[0]), v, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out[1]), fs[0], rtol=1e-5, atol=1e-5)
    assert int(np.asarray(out[2])) == int(is32[0])
    assert int(np.asarray(out[3])) == int(is64[0])
    assert bool(np.asarray(out[4])) is act
    record_metal_execution(record_property, *out)


@pytest.mark.parametrize("trips", [0, 1, 255, 256, 257, 520])
def test_chunked_dynamic_while_across_chunk_boundaries(
    device: jax.Device, record_property: RecordProperty, trips: int
) -> None:
    @jax.jit
    def program(
        limit: jax.Array, start_a: jax.Array, start_b: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            step, a, _ = state
            return jnp.logical_and(step < limit, a < np.int64(2**62))

        def body(
            state: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            step, a, b = state
            # Nested bounded while(2) + parallel swap (b, a) inside dynamic loop.
            inner = lax.while_loop(
                lambda s: jnp.logical_and(s[0] < np.int32(2), s[1] < np.int64(2**61)),
                lambda s: (s[0] + np.int32(1), s[1] + np.int64(1)),
                (jnp.asarray(0, dtype=np.int32), b),
            )[1]
            delta = lax.cond(
                (step % np.int32(2)) == np.int32(0),
                lambda x: x + np.int64(3),
                lambda x: x + np.int64(1),
                a,
            )
            return step + np.int32(1), inner, delta

        return lax.while_loop(
            cond, body, (jnp.asarray(0, dtype=np.int32), start_a, start_b)
        )

    a0 = np.int64(2**50 + 5)
    b0 = np.int64(2**50 + 11)
    step, final_a, final_b = program(
        jax.device_put(np.int32(trips), device),
        jax.device_put(a0, device),
        jax.device_put(b0, device),
    )
    a_ref, b_ref = int(a0), int(b0)
    for k in range(trips):
        inner = b_ref + 2
        delta = a_ref + (3 if k % 2 == 0 else 1)
        a_ref, b_ref = inner, delta
    assert int(np.asarray(step)) == trips
    assert int(np.asarray(final_a)) == a_ref
    assert int(np.asarray(final_b)) == b_ref
    record_metal_execution(record_property, step, final_a, final_b)


def test_small_while_inlining_zero_to_four_trips_and_bounded_conditional(
    device: jax.Device, record_property: RecordProperty
) -> None:
    @jax.jit
    def counted_suite(x: jax.Array) -> tuple[jax.Array, ...]:
        outputs = []
        for count in (0, 1, 2, 3, 4):
            outputs.append(
                lax.fori_loop(
                    0,
                    count,
                    lambda i, acc: acc * np.float32(2.0) + i.astype(np.float32),
                    x,
                )
            )
        # 1-trip outer loop wrapping an inner counted loop (Morton chunk shape).
        nested = lax.fori_loop(
            0,
            1,
            lambda _, acc: lax.fori_loop(
                0, 5, lambda j, v: v + j.astype(np.float32), acc
            ),
            x,
        )
        outputs.append(nested)
        return tuple(outputs)

    @jax.jit
    def bounded_cond(x: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]:
        return lax.while_loop(
            lambda s: jnp.logical_and(s[0] < np.int32(2), s[1] < target),
            lambda s: (s[0] + np.int32(1), s[1] + np.float32(1.5)),
            (jnp.asarray(0, dtype=np.int32), x),
        )

    x0 = np.asarray([1.0, -2.5], dtype=np.float32)
    counted = counted_suite(jax.device_put(x0, device))
    for count, result in zip((0, 1, 2, 3, 4), counted[:5], strict=True):
        expected = x0.copy()
        for i in range(count):
            expected = expected * np.float32(2.0) + np.float32(i)
        np.testing.assert_array_equal(np.asarray(result), expected)
    np.testing.assert_array_equal(np.asarray(counted[5]), x0 + np.float32(10.0))

    cond_results: list[jax.Array] = []
    for target, exp_steps, exp_val in (
        (np.float32(0.0), 0, np.float32(1.0)),
        (np.float32(2.0), 1, np.float32(2.5)),
        (np.float32(10.0), 2, np.float32(4.0)),
    ):
        steps, val = bounded_cond(
            jax.device_put(np.float32(1.0), device), jax.device_put(target, device)
        )
        assert int(np.asarray(steps)) == exp_steps
        assert float(np.asarray(val)) == float(exp_val)
        cond_results.extend((steps, val))
    record_metal_execution(record_property, *counted, *cond_results)


def test_pure_case_inlining_and_unselected_branch_isolation(
    device: jax.Device, record_property: RecordProperty
) -> None:
    calls: list[int] = []
    signature = jax.ShapeDtypeStruct((), np.int32)

    def record_cb(v: np.ndarray) -> np.ndarray:
        calls.append(int(v))
        return np.asarray(v + np.int32(100), np.int32)

    @jax.jit
    def pure_switch(idx: jax.Array, x: jax.Array) -> jax.Array:
        return lax.switch(
            idx,
            (
                lambda v: v / np.float32(0.0),  # inf/nan when unselected must not leak
                lambda v: -np.float32(0.0) + v * np.float32(0.0),
                lambda v: v * np.float32(3.0) + np.float32(1.0),
            ),
            x,
        )

    @jax.jit
    def guarded_switch(idx: jax.Array, x: jax.Array, denom: jax.Array) -> jax.Array:
        return lax.switch(
            idx,
            (
                lambda v: v + np.int32(5),
                lambda v: lax.div(v, denom),
                lambda v: io_callback(record_cb, signature, v, ordered=True),
            ),
            x,
        )

    @jax.jit
    def const_switch(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return (
            lax.switch(
                np.int32(0),
                (lambda v: v + np.float32(2.0), lambda v: v - np.float32(9.0)),
                x,
            ),
            lax.switch(
                np.int32(99),
                (lambda v: v + np.float32(2.0), lambda v: v - np.float32(9.0)),
                x,
            ),
        )

    evidence: list[jax.Array] = []
    x_zero = jax.device_put(np.float32(0.0), device)
    x_two = jax.device_put(np.float32(2.0), device)
    # Branch 1 on x=0.0 produces +0.0 without NaN leaking from branch 0 (0.0 / 0.0).
    out_b1 = pure_switch(jax.device_put(np.int32(1), device), x_zero)
    assert np.isfinite(np.asarray(out_b1)) and float(np.asarray(out_b1)) == 0.0
    evidence.append(out_b1)
    # JAX lax.switch lowers the index through i32 conversion and clamp(0, idx, N-1):
    # negative indices select branch 0 (2.0 / 0.0 = +inf), positive out-of-range
    # indices select the last branch (2 * 3 + 1 = 7.0), and int64(2**32) wraps to
    # int32(0) identically to JAX CPU.
    out_neg = pure_switch(jax.device_put(np.int32(-1), device), x_two)
    assert np.isposinf(np.asarray(out_neg))
    evidence.append(out_neg)
    out_wrap = pure_switch(jax.device_put(np.int64(2**32), device), x_two)
    assert np.isposinf(np.asarray(out_wrap))
    evidence.append(out_wrap)
    for raw_idx in (np.int32(2), np.int32(99), np.int32(2**31 - 1), np.int64(99)):
        out = pure_switch(jax.device_put(raw_idx, device), x_two)
        assert float(np.asarray(out)) == 7.0
        evidence.append(out)

    # Guarded switch with int div-by-zero & io_callback in unselected branches keeps CasePrimitive.
    g0 = jax.block_until_ready(
        guarded_switch(
            jax.device_put(np.int32(0), device),
            jax.device_put(np.int32(7), device),
            jax.device_put(np.int32(0), device),
        )
    )
    assert int(np.asarray(g0)) == 12 and calls == []
    g2 = jax.block_until_ready(
        guarded_switch(
            jax.device_put(np.int32(2), device),
            jax.device_put(np.int32(7), device),
            jax.device_put(np.int32(0), device),
        )
    )
    assert int(np.asarray(g2)) == 107 and calls == [7]
    c0, c99 = const_switch(x_two)
    assert float(np.asarray(c0)) == 4.0 and float(np.asarray(c99)) == -7.0
    evidence.extend((g0, g2, c0, c99))
    record_metal_execution(record_property, *evidence)


def test_cooperative_slab_sram_promotion_and_bitwise_replay(
    device: jax.Device, record_property: RecordProperty
) -> None:
    """Verify SRAM-promoted (<=24 KiB) and device-slab (>24 KiB) CooperativeSlab."""
    rng = np.random.default_rng(2026)

    # Case 1: <= 24 KiB working set -> SRAM promotion + barrier elision + scratch reuse.
    sram_a = rng.normal(scale=0.25, size=(64,)).astype(np.float32)
    sram_b = rng.normal(scale=0.25, size=(64,)).astype(np.float32)

    @jax.jit
    def sram_loop(a0: jax.Array, b0: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def body(
            i: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            a, b, acc = carry
            # Chain same-lane pointwise ops (barrier-elidable) with cross-lane reduce
            # and indexed dynamic_update_slice (requiring coherence barriers).
            t1 = a * np.float32(0.95) + b * np.float32(0.05)
            t2 = jnp.tanh(t1) + np.float32(0.1) * a
            mean_t2 = jnp.sum(t2) * np.float32(1.0 / 64.0)
            b_next = b * np.float32(0.98) + (t2 - mean_t2) * np.float32(0.02)
            slot = lax.rem(i, jnp.asarray(64, dtype=i.dtype))
            a_next = lax.dynamic_update_slice(t2, jnp.reshape(mean_t2, (1,)), (slot,))
            return a_next, b_next, acc + mean_t2

        return lax.fori_loop(0, 64, body, (a0, b0, jnp.float32(0.0)))

    # Independent host float64 reference.
    ref_a = sram_a.astype(np.float64).copy()
    ref_b = sram_b.astype(np.float64).copy()
    ref_acc = np.float64(0.0)
    for step in range(64):
        t1 = ref_a * 0.95 + ref_b * 0.05
        t2 = np.tanh(t1) + 0.1 * ref_a
        mean_t2 = np.sum(t2) / 64.0
        ref_b = ref_b * 0.98 + (t2 - mean_t2) * 0.02
        ref_a = t2.copy()
        ref_a[step % 64] = mean_t2
        ref_acc += mean_t2

    da = jax.device_put(sram_a, device)
    db = jax.device_put(sram_b, device)
    first_out = jax.block_until_ready(sram_loop(da, db))
    first_bits = tuple(np.asarray(x).view(np.uint32).copy() for x in first_out)
    for _ in range(9):
        replay = jax.block_until_ready(sram_loop(da, db))
        for ref_bits, actual in zip(first_bits, replay, strict=True):
            np.testing.assert_array_equal(np.asarray(actual).view(np.uint32), ref_bits)

    np.testing.assert_allclose(np.asarray(first_out[0]), ref_a, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(first_out[1]), ref_b, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(first_out[2]), ref_acc, rtol=1e-4, atol=1e-4)

    # Case 2: > 24 KiB state (3 * 3072 * 4 = 36 KiB) -> device-slab fallback (<= 4096 extent).
    big_x = rng.normal(scale=0.2, size=(3072,)).astype(np.float32)
    big_y = rng.normal(scale=0.2, size=(3072,)).astype(np.float32)
    big_z = rng.normal(scale=0.2, size=(3072,)).astype(np.float32)

    @jax.jit
    def device_slab_loop(
        x0: jax.Array, y0: jax.Array, z0: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def body(
            _i: jax.Array, carry: tuple[jax.Array, jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            x, y, z = carry
            nx = x * np.float32(0.99) + y * np.float32(0.01)
            ny = y * np.float32(0.99) + z * np.float32(0.01)
            nz = z * np.float32(0.99) + nx * np.float32(0.01)
            return nx, ny, nz

        return lax.fori_loop(0, 12, body, (x0, y0, z0))

    dx = jax.device_put(big_x, device)
    dy = jax.device_put(big_y, device)
    dz = jax.device_put(big_z, device)
    big_out = jax.block_until_ready(device_slab_loop(dx, dy, dz))
    big_replay = jax.block_until_ready(device_slab_loop(dx, dy, dz))
    for a_arr, b_arr in zip(big_out, big_replay, strict=True):
        np.testing.assert_array_equal(
            np.asarray(a_arr).view(np.uint32), np.asarray(b_arr).view(np.uint32)
        )
    rx = big_x.astype(np.float64).copy()
    ry = big_y.astype(np.float64).copy()
    rz = big_z.astype(np.float64).copy()
    for _ in range(12):
        rx = rx * 0.99 + ry * 0.01
        ry = ry * 0.99 + rz * 0.01
        rz = rz * 0.99 + rx * 0.01
    np.testing.assert_allclose(np.asarray(big_out[0]), rx, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(big_out[2]), rz, rtol=1e-5, atol=1e-5)
    record_metal_execution(record_property, *first_out, *big_out)


@pytest.mark.parametrize("batch_size", [2, 16], ids=["batch-2", "batch-16"])
def test_batched_cooperative_slab_vmap_differential_primal_and_grad(
    device: jax.Device, record_property: RecordProperty, batch_size: int
) -> None:
    """Verify BatchedCooperativeSlab on vmap(solve_differential) primal & grad."""
    n_steps = 16
    dt = np.float32(1.0 / n_steps)
    rng = np.random.default_rng(2027 + batch_size)
    y0_host = rng.uniform(0.5, 2.0, size=(batch_size, 16)).astype(np.float32)
    rates_host = rng.uniform(0.25, 1.5, size=(batch_size, 16)).astype(np.float32)
    precision = solver.TemporalPrecisionPolicy(
        coefficient_dtype="float32",
        state_dtype="float32",
        stage_dtype="float32",
        accumulation_dtype="float32",
        residual_dtype="float32",
        decision_dtype="float32",
        checkpoint_dtype="float32",
        output_dtype="float32",
    )

    def solve_one(y0: jax.Array, rate: jax.Array) -> jax.Array:
        problem = solver.DifferentialProblem(
            lambda _t, y, r: -r * y,
            y0,
            t0=jnp.asarray(0.0, dtype=jnp.float32),
            t1=jnp.asarray(1.0, dtype=jnp.float32),
            args=rate,
        )
        sol = solver.solve_differential(
            problem,
            save_times=jnp.asarray([1.0], dtype=jnp.float32),
            solver=solver.Heun(),
            stepsize_controller=solver.ConstantStepSize(),
            dt0=dt,
            max_steps=32,
            throw=False,
            precision=precision,
        )
        return sol.states[-1]

    batched_solve = jax.jit(jax.vmap(solve_one))

    @jax.jit
    def loss_and_grad(
        y0: jax.Array, rates: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        def objective(y_init: jax.Array, r_arr: jax.Array) -> jax.Array:
            final = jax.vmap(solve_one)(y_init, r_arr)
            return jnp.sum(final * final, dtype=jnp.float32) * np.float32(0.5)

        return jax.value_and_grad(objective, argnums=(0, 1))(y0, rates)

    dy0 = jax.device_put(y0_host, device)
    drates = jax.device_put(rates_host, device)
    final_y = jax.block_until_ready(batched_solve(dy0, drates))
    loss_val, (grad_y0, grad_rates) = jax.block_until_ready(loss_and_grad(dy0, drates))

    # Independent host float64 closed-form Heun amplification & analytic derivatives.
    dt64 = np.float64(dt)
    y0_64 = y0_host.astype(np.float64)
    r64 = rates_host.astype(np.float64)
    g = 1.0 - r64 * dt64 + 0.5 * (r64 * dt64) ** 2
    g_pow = g**n_steps
    expected_y = y0_64 * g_pow
    dg_dr = -dt64 + r64 * (dt64**2)
    expected_dy0 = expected_y * g_pow
    expected_dr = expected_y * y0_64 * n_steps * (g ** (n_steps - 1)) * dg_dr

    np.testing.assert_allclose(np.asarray(final_y), expected_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(loss_val), 0.5 * np.sum(expected_y**2), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(grad_y0), expected_dy0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(grad_rates), expected_dr, rtol=1e-4, atol=1e-4)
    record_metal_execution(record_property, final_y, loss_val, grad_y0, grad_rates)


def test_batched_cooperative_slab_heterogeneous_termination_and_unmasked_guard(
    device: jax.Device, record_property: RecordProperty
) -> None:
    """Verify per-trajectory termination across 256-step chunks and unmasked safety."""
    targets = np.asarray([0, 1, 17, 255, 256, 257, 310, 40], dtype=np.int32)
    x0 = np.arange(8 * 4, dtype=np.float32).reshape((8, 4)) * np.float32(0.125)

    def single_while(x_init: jax.Array, limit: jax.Array) -> tuple[jax.Array, jax.Array]:
        def cond(state: tuple[jax.Array, jax.Array]) -> jax.Array:
            _x, step = state
            return step < limit

        def body(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            x, step = state
            return x + np.float32(0.25), step + np.int32(1)

        return lax.while_loop(cond, body, (x_init, jnp.int32(0)))

    batched_while = jax.jit(jax.vmap(single_while))
    out_x, out_steps = jax.block_until_ready(
        batched_while(jax.device_put(x0, device), jax.device_put(targets, device))
    )
    expected_x = x0 + targets[:, None].astype(np.float32) * np.float32(0.25)
    np.testing.assert_array_equal(np.asarray(out_steps), targets)
    np.testing.assert_allclose(np.asarray(out_x), expected_x, rtol=0.0, atol=1e-6)

    # Adversarial soundness test: `any(y < 10)` WITHOUT per-lane select masking MUST
    # keep updating lane 1 past 10 until lane 0 reaches 10 -> exact [10.0, 18.0].
    @jax.jit
    def unmasked_any_while(y_init: jax.Array) -> jax.Array:
        return lax.while_loop(
            lambda y: jnp.any(y < np.float32(10.0)),
            lambda y: y + np.float32(1.0),
            y_init,
        )

    unmasked_out = jax.block_until_ready(
        unmasked_any_while(
            jax.device_put(np.asarray([0.0, 8.0], dtype=np.float32), device)
        )
    )
    np.testing.assert_array_equal(
        np.asarray(unmasked_out), np.asarray([10.0, 18.0], dtype=np.float32)
    )
    record_metal_execution(record_property, out_x, out_steps, unmasked_out)


@pytest.mark.parametrize("accumulation", ["deterministic", "compensated"])
def test_segment_group_parallel_sorted_unsorted_hub_skew_and_reverse(
    device: jax.Device,
    record_property: RecordProperty,
    accumulation: sparse.RelationAccumulation,
) -> None:
    """Verify SegmentGroupParallel on sorted, unsorted, hub-skewed graphs & rev grad."""
    rng = np.random.default_rng(2028)
    n_receivers = 64
    channels = 8
    n_edges = 512

    # 1. Sorted edges (degree 8) with adversarial 1e8 / small / -1e8 cancellation.
    sorted_rec = np.repeat(np.arange(n_receivers, dtype=np.int32), 8)
    sorted_snd = (np.arange(n_edges, dtype=np.int32) * 13) % n_receivers
    sorted_vals = np.zeros((n_edges, channels), dtype=np.float32)
    small = rng.uniform(0.125, 2.0, size=(n_receivers, 4, channels)).astype(np.float32)
    for g in range(n_receivers):
        base = g * 8
        sorted_vals[base + 0] = np.float32(1.0e8)
        sorted_vals[base + 1] = small[g, 0]
        sorted_vals[base + 2] = np.float32(-1.0e8)
        sorted_vals[base + 3] = np.float32(1.0e8)
        sorted_vals[base + 4] = small[g, 1]
        sorted_vals[base + 5] = np.float32(-1.0e8)
        sorted_vals[base + 6] = small[g, 2]
        sorted_vals[base + 7] = small[g, 3]

    # 2. Unsorted / scrambled edges with masked invalid entries.
    perm = rng.permutation(n_edges)
    unsorted_rec = sorted_rec[perm].copy()
    unsorted_snd = sorted_snd[perm].copy()
    unsorted_valid = np.ones((n_edges,), dtype=np.bool_)
    unsorted_valid[::11] = False
    unsorted_vals = rng.normal(scale=0.5, size=(n_edges, channels)).astype(np.float32)

    # 3. Hub-skewed graph (node 0 gets 256 edges; remaining 63 nodes get ~4 edges each).
    hub_rec = np.concatenate(
        (
            np.zeros((256,), dtype=np.int32),
            np.repeat(np.arange(1, n_receivers, dtype=np.int32), 4),
            np.asarray([1, 2, 3, 4], dtype=np.int32),
        )
    )
    hub_snd = np.arange(hub_rec.size, dtype=np.int32) % n_receivers
    hub_vals = rng.normal(scale=0.5, size=(hub_rec.size, channels)).astype(np.float32)

    weights = rng.normal(scale=0.5, size=(n_receivers, channels)).astype(np.float32)
    d_weights = jax.device_put(weights, device)
    evidence: list[jax.Array] = []

    for label, snd, rec, valid, vals in (
        (
            "sorted",
            sorted_snd,
            sorted_rec,
            np.ones((n_edges,), dtype=np.bool_),
            sorted_vals,
        ),
        ("unsorted", unsorted_snd, unsorted_rec, unsorted_valid, unsorted_vals),
        ("hub", hub_snd, hub_rec, np.ones((hub_rec.size,), dtype=np.bool_), hub_vals),
    ):
        relation = sparse.EdgeRelation(
            jax.device_put(snd, device),
            jax.device_put(rec, device),
            source_size=n_receivers,
            target_size=n_receivers,
            valid=jax.device_put(valid, device),
        )
        reduce_fn = jax.jit(
            lambda v, rel=relation: sparse.route_reduce(
                rel, v, reduction="sum", accumulation=accumulation
            )
        )
        grad_fn = jax.jit(
            jax.grad(
                lambda v, w, rel=relation: jnp.sum(
                    sparse.route_reduce(
                        rel, v, reduction="sum", accumulation=accumulation
                    )
                    * w,
                    dtype=jnp.float32,
                )
            )
        )
        d_vals = jax.device_put(vals, device)
        out = jax.block_until_ready(reduce_fn(d_vals))
        grad_v = jax.block_until_ready(grad_fn(d_vals, d_weights))
        evidence.extend((out, grad_v))

        # Independent host reference (exact sequential FP32 for deterministic,
        # host FP64 for compensated).
        if accumulation == "deterministic":
            ref_out = np.zeros((n_receivers, channels), dtype=np.float32)
            for e in range(rec.size):
                if valid[e]:
                    r = int(rec[e])
                    ref_out[r] = (ref_out[r] + vals[e]).astype(np.float32)
            np.testing.assert_array_equal(
                np.asarray(out).view(np.uint32), ref_out.view(np.uint32)
            )
        else:
            ref_out64 = np.zeros((n_receivers, channels), dtype=np.float64)
            for e in range(rec.size):
                if valid[e]:
                    ref_out64[int(rec[e])] += vals[e].astype(np.float64)
            np.testing.assert_allclose(
                np.asarray(out), ref_out64, rtol=1e-5, atol=1e-5, err_msg=label
            )

        # Independent host reverse-mode reference: d/dv[e] sum_g w[g] * sum_{e->g} v[e] = w[rec[e]] * valid[e].
        ref_grad = np.where(valid[:, None], weights[rec], np.float32(0.0))
        np.testing.assert_allclose(
            np.asarray(grad_v), ref_grad, rtol=1e-5, atol=1e-5, err_msg=f"{label}-grad"
        )

    record_metal_execution(record_property, *evidence)


def test_predicated_skip_branch_case_inside_counted_scan(
    device: jax.Device, record_property: RecordProperty
) -> None:
    """Verify 2-branch skip-branch lax.cond with inner counted while inside lax.scan."""
    rng = np.random.default_rng(2029)
    n_tiles = 64
    tile_edges = 64
    active_mask = np.ones((n_tiles,), dtype=np.bool_)
    active_mask[0] = False
    active_mask[7::13] = False
    active_mask[-1] = False
    tile_values = rng.normal(scale=0.5, size=(n_tiles, tile_edges, 8)).astype(np.float32)

    @jax.jit
    def scanned_conditional(
        mask: jax.Array, values: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def step(
            carry: jax.Array, tile: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            is_active, tile_vals = tile

            def active_branch(acc: jax.Array) -> tuple[jax.Array, jax.Array]:
                tile_sum = lax.fori_loop(
                    0,
                    tile_edges,
                    lambda i, s: s + tile_vals[i],
                    jnp.zeros((8,), dtype=jnp.float32),
                )
                return acc + tile_sum, tile_sum

            def skip_branch(acc: jax.Array) -> tuple[jax.Array, jax.Array]:
                return acc, jnp.zeros((8,), dtype=jnp.float32)

            return lax.cond(is_active, active_branch, skip_branch, carry)

        return lax.scan(step, jnp.zeros((8,), dtype=jnp.float32), (mask, values))

    d_mask = jax.device_put(active_mask, device)
    d_vals = jax.device_put(tile_values, device)
    total, per_tile = jax.block_until_ready(scanned_conditional(d_mask, d_vals))
    # Verify bitwise deterministic replay across consecutive calls.
    for _ in range(2):
        total_r, per_tile_r = jax.block_until_ready(scanned_conditional(d_mask, d_vals))
        np.testing.assert_array_equal(
            np.asarray(total_r).view(np.uint32), np.asarray(total).view(np.uint32)
        )
        np.testing.assert_array_equal(
            np.asarray(per_tile_r).view(np.uint32), np.asarray(per_tile).view(np.uint32)
        )

    # Independent host float64 reference.
    ref_tiles = np.where(
        active_mask[:, None],
        np.sum(tile_values.astype(np.float64), axis=1),
        0.0,
    )
    ref_total = np.sum(ref_tiles, axis=0)
    np.testing.assert_allclose(np.asarray(per_tile), ref_tiles, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(total), ref_total, rtol=1e-5, atol=1e-5)

    # All-inactive mask must return exact zeros.
    zero_mask = jax.device_put(np.zeros((n_tiles,), dtype=np.bool_), device)
    zero_total, zero_tiles = jax.block_until_ready(scanned_conditional(zero_mask, d_vals))
    np.testing.assert_array_equal(
        np.asarray(zero_total), np.zeros((8,), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(zero_tiles), np.zeros((n_tiles, 8), dtype=np.float32)
    )
    record_metal_execution(record_property, total, per_tile, zero_total, zero_tiles)


def test_streamed_relation_tiled_second_order_force_loss(
    device: jax.Device, record_property: RecordProperty
) -> None:
    """Verify tiled StreamedRelation reverse-over-reverse (force-loss) on Metal.

    Exercises SegmentGroupParallel, skip-branch CaseOp predication, and MLX
    compile_simplify / compile_fuse graph invariants when a tiled loop exceeds
    the 4096-element cooperative slab budget (128 * 64 = 8192 elements) and
    aborts fusion inside WhileLoopPrimitive.
    """
    n_nodes = 64
    degree = 8
    channels = 64
    hidden = 16
    rng = np.random.default_rng(2030)
    receivers = np.repeat(np.arange(n_nodes, dtype=np.int32), degree)
    offsets = np.tile(np.arange(1, degree + 1, dtype=np.int32), n_nodes)
    sources = ((receivers + offsets) % n_nodes).astype(np.int32)
    positions_h = (rng.normal(size=(n_nodes, 3)) * (n_nodes ** (1.0 / 3.0))).astype(
        np.float32
    )
    edge_scale_h = rng.uniform(0.5, 1.5, size=(sources.size,)).astype(np.float32)
    labels_h = rng.normal(size=(n_nodes, 3)).astype(np.float32)
    w1_h = (rng.normal(size=(4, hidden)) / np.sqrt(4.0)).astype(np.float32)
    w2_h = (rng.normal(size=(hidden, channels)) / np.sqrt(hidden)).astype(np.float32)
    out_w_h = (rng.normal(size=(channels,)) / np.sqrt(channels)).astype(np.float32)

    relation_host = sparse.EdgeRelation(
        sources, receivers, source_size=n_nodes, target_size=n_nodes
    )
    prepared = sparse.StreamedRelationPlan(
        receiver_tile=16, edge_tile=128, accumulation="deterministic"
    ).prepare(relation_host, owner_id="metal-tiled-force-loss")
    payload = sparse.StreamedPayloadSpec(
        jax.ShapeDtypeStruct((channels,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
    )

    positions = jax.device_put(positions_h, device)
    edge_scale = jax.device_put(edge_scale_h, device)
    labels = jax.device_put(labels_h, device)
    theta = (
        jax.device_put(w1_h, device),
        jax.device_put(w2_h, device),
        jax.device_put(out_w_h, device),
    )
    d_sources = jax.device_put(sources, device)
    d_receivers = jax.device_put(receivers, device)

    def edge_message(
        params: tuple[jax.Array, jax.Array, jax.Array],
        src_pos: jax.Array,
        dst_pos: jax.Array,
        scale: jax.Array,
    ) -> jax.Array:
        w1, w2, _ = params
        diff = src_pos - dst_pos
        dist2 = jnp.sum(diff * diff, axis=-1, keepdims=True)
        feat = jnp.concatenate((diff, dist2), axis=-1)
        return jnp.tanh(feat @ w1) @ w2 * scale[..., None]

    def streamed_energy(
        params: tuple[jax.Array, jax.Array, jax.Array], pos: jax.Array
    ) -> jax.Array:
        res = prepared.evaluate(
            payload,
            edge_message,
            lambda p, _r, agg: jnp.dot(agg, p[2]),
            params,
            pos,
            pos,
            edge_scale,
        )
        return jnp.sum(res.receiver_outputs, dtype=jnp.float32)

    def materialized_energy(
        params: tuple[jax.Array, jax.Array, jax.Array], pos: jax.Array
    ) -> jax.Array:
        rel = sparse.EdgeRelation(
            d_sources, d_receivers, source_size=n_nodes, target_size=n_nodes
        )
        msgs = edge_message(params, pos[d_sources], pos[d_receivers], edge_scale)
        agg = sparse.route_reduce(
            rel, msgs, reduction="sum", accumulation="deterministic"
        )
        return jnp.sum(agg @ params[2], dtype=jnp.float32)

    def make_force_loss_grad(
        energy_fn: Callable[
            [tuple[jax.Array, jax.Array, jax.Array], jax.Array], jax.Array
        ],
    ) -> Callable[
        [tuple[jax.Array, jax.Array, jax.Array], jax.Array],
        tuple[jax.Array, jax.Array, jax.Array],
    ]:
        def force_loss(
            params: tuple[jax.Array, jax.Array, jax.Array], pos: jax.Array
        ) -> jax.Array:
            forces = -jax.grad(energy_fn, argnums=1)(params, pos)
            diff = forces - labels
            return jnp.mean(diff * diff, dtype=jnp.float32)

        return jax.jit(jax.grad(force_loss, argnums=0))

    streamed_grads = jax.block_until_ready(
        make_force_loss_grad(streamed_energy)(theta, positions)
    )
    mat_grads = jax.block_until_ready(
        make_force_loss_grad(materialized_energy)(theta, positions)
    )
    for sg, mg in zip(streamed_grads, mat_grads, strict=True):
        np.testing.assert_allclose(np.asarray(sg), np.asarray(mg), rtol=1e-4, atol=1e-4)
    record_metal_execution(record_property, *streamed_grads, *mat_grads)
