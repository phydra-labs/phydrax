#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import functools
import math
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax._src.interpreters import partial_eval as pe
from jax.extend import core as jax_core

import phydrax.typing as pt
from phydrax._identity import execution_metadata_payload
from phydrax._jax_program import custom_vjp_rule_owner
from phydrax._numerics import (
    CheckpointBudgetStrategy,
    online_checkpointed_buffered_loop,
    online_checkpointed_while_loop,
    resolve_checkpoint_count,
    write_once,
)
from phydrax._strict import StrictModule


_BANNED_PRIMITIVE_NAMES = frozenset(
    {
        "maybe_set",
        "nonbatchable",
        "vprim",
        "select_if_vmap",
        "nondifferentiable_backward",
    }
)


def _collect_primitive_names(jaxpr: jax_core.Jaxpr, /) -> set[str]:
    names: set[str] = set()
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for value in eqn.params.values():
            if isinstance(value, jax_core.ClosedJaxpr):
                names.update(_collect_primitive_names(value.jaxpr))
            elif isinstance(value, jax_core.Jaxpr):
                names.update(_collect_primitive_names(value))
            elif isinstance(value, tuple):
                for item in value:
                    if isinstance(item, jax_core.ClosedJaxpr):
                        names.update(_collect_primitive_names(item.jaxpr))
                    elif isinstance(item, jax_core.Jaxpr):
                        names.update(_collect_primitive_names(item))
    return names


def _scan_reference(x0: Array, a: Array, b: Array, steps: int, /) -> Array:
    def _body(x: Array, _: None) -> tuple[Array, None]:
        return jnp.tanh(a * x + b) + jnp.asarray(0.1, dtype=x.dtype) * x, None

    xf, _ = jax.lax.scan(_body, x0, None, length=steps)
    return jnp.sum(xf * xf)


def _while_loss(
    x0: Array,
    a: Array,
    b: Array,
    steps: int,
    /,
    *,
    max_steps: int | None,
    checkpoints: int | None,
    budget_strategy: CheckpointBudgetStrategy = "sqrt",
) -> Array:
    target = jnp.asarray(steps, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    damp = jnp.asarray(0.1, dtype=x0.dtype)

    def _cond(carry: tuple[Array, Array]) -> Array:
        return carry[0] < target

    def _body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
        idx, x = carry
        return idx + one, jnp.tanh(a * x + b) + damp * x

    _, xf = online_checkpointed_while_loop(
        _cond,
        _body,
        (zero, x0),
        max_steps=max_steps,
        checkpoints=checkpoints,
        budget_strategy=budget_strategy,
    )
    return jnp.sum(xf * xf)


@pytest.mark.parametrize(
    ("max_steps", "checkpoints", "strategy", "expected"),
    [
        (None, None, "sqrt", None),
        (None, None, "log2", None),
        (0, None, "sqrt", 0),
        (0, 5, "sqrt", 0),
        (1, None, "sqrt", 1),
        (2, None, "sqrt", 1),
        (3, None, "sqrt", 2),
        (5, None, "sqrt", 2),
        (6, None, "sqrt", 3),
        (50, None, "sqrt", min(50, math.floor(math.sqrt(100.25) - 1.5) + 1)),
        (1, None, "log2", 1),
        (2, None, "log2", 1),
        (3, None, "log2", 2),
        (50, None, "log2", 6),
        (10, 25, "sqrt", 10),
        (10, 4, "sqrt", 4),
        (None, 4, "sqrt", 4),
    ],
    ids=(
        "unbounded-unset-sqrt",
        "unbounded-unset-log2",
        "zero-steps-auto",
        "zero-steps-explicit",
        "one-step-sqrt",
        "two-steps-sqrt",
        "three-steps-sqrt",
        "five-steps-sqrt",
        "six-steps-sqrt",
        "fifty-steps-sqrt",
        "one-step-log2",
        "two-steps-log2",
        "three-steps-log2",
        "fifty-steps-log2",
        "clamped-explicit",
        "explicit-bounded",
        "explicit-unbounded",
    ),
)
def test_resolve_checkpoint_count_formulas_and_clamping(
    max_steps: int | None,
    checkpoints: int | None,
    strategy: CheckpointBudgetStrategy,
    expected: int | None,
) -> None:
    assert (
        resolve_checkpoint_count(max_steps, checkpoints, budget_strategy=strategy)
        == expected
    )


def test_resolve_checkpoint_count_and_write_once_validation() -> None:
    with pytest.raises(TypeError, match="max_steps"):
        resolve_checkpoint_count(True, 2)
    with pytest.raises(ValueError, match="max_steps"):
        resolve_checkpoint_count(-1, 2)
    with pytest.raises(TypeError, match="checkpoints"):
        resolve_checkpoint_count(10, False)
    with pytest.raises(ValueError, match="checkpoints"):
        resolve_checkpoint_count(10, 0)
    with pytest.raises(ValueError, match="budget_strategy"):
        # ty: ignore[invalid-argument-type]
        resolve_checkpoint_count(10, None, budget_strategy="cubic")
    with pytest.raises(ValueError, match="at least one dimension"):
        write_once(
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(2.0, dtype=jnp.float32),
            jnp.asarray(True, dtype=jnp.bool_),
        )


@pytest.mark.strict_jax
def test_write_once_preserves_unwritten_slices_and_differentiates() -> None:
    buf = jnp.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jnp.float32)
    val = jnp.asarray([10.0, 20.0], dtype=jnp.float32)
    idx = jnp.asarray(1, dtype=jnp.int32)

    written = write_once(buf, idx, val, jnp.asarray(True, dtype=jnp.bool_))
    kept = write_once(buf, idx, val, jnp.asarray(False, dtype=jnp.bool_))
    assert jnp.array_equal(
        written, jnp.asarray([[1.0, 2.0], [10.0, 20.0], [5.0, 6.0]], dtype=jnp.float32)
    )
    assert jnp.array_equal(kept, buf)

    g_buf, g_val = jax.grad(
        lambda b, v: jnp.sum(write_once(b, idx, v, jnp.asarray(True, dtype=jnp.bool_))),
        argnums=(0, 1),
    )(buf, val)
    assert jnp.array_equal(
        g_buf, jnp.asarray([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32)
    )
    assert jnp.array_equal(g_val, jnp.asarray([1.0, 1.0], dtype=jnp.float32))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("steps", "max_steps", "checkpoints", "strategy"),
    [
        (0, 0, None, "sqrt"),
        (0, 5, 2, "sqrt"),
        (0, None, 2, "sqrt"),
        (1, 1, None, "sqrt"),
        (1, 1, 1, "log2"),
        (1, None, 1, "sqrt"),
        (2, 2, None, "sqrt"),
        (2, 2, 2, "sqrt"),
        (2, None, 1, "sqrt"),
        (5, 5, None, "sqrt"),
        (5, 5, None, "log2"),
        (5, 5, 5, "sqrt"),
        (5, None, 2, "sqrt"),
        (17, 17, None, "sqrt"),
        (17, 17, None, "log2"),
        (17, 17, 3, "sqrt"),
        (17, 17, 10, "sqrt"),
        (17, None, 3, "sqrt"),
        (40, 40, 1, "sqrt"),
        (40, 40, 3, "sqrt"),
        (40, None, 1, "sqrt"),
        (40, None, 3, "sqrt"),
        (50, 50, None, "sqrt"),
        (50, 50, None, "log2"),
        (50, 50, 5, "sqrt"),
        (50, 50, 10, "sqrt"),
        (50, None, 5, "sqrt"),
    ],
    ids=(
        "n0-max0",
        "n0-max5-c2",
        "n0-unbounded-c2",
        "n1-max1-sqrt",
        "n1-max1-c1-log2",
        "n1-unbounded-c1",
        "n2-max2-sqrt",
        "n2-max2-fastpath",
        "n2-unbounded-c1",
        "n5-max5-sqrt",
        "n5-max5-log2",
        "n5-max5-fastpath",
        "n5-unbounded-c2",
        "n17-max17-sqrt",
        "n17-max17-log2",
        "n17-max17-sw-wm-c3",
        "n17-max17-sw-only-c10",
        "n17-unbounded-c3",
        "n40-max40-c1",
        "n40-max40-sw-wm-c3",
        "n40-unbounded-c1",
        "n40-unbounded-sw-wm-c3",
        "n50-max50-sqrt",
        "n50-max50-log2",
        "n50-max50-c5",
        "n50-max50-c10",
        "n50-unbounded-c5",
    ),
)
def test_online_checkpointed_while_loop_matches_scan_primal_and_grad(
    steps: int,
    max_steps: int | None,
    checkpoints: int | None,
    strategy: CheckpointBudgetStrategy,
) -> None:
    x0 = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float32)
    a = jnp.asarray(0.8, dtype=jnp.float32)
    b = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)

    ref_val, ref_grads = jax.value_and_grad(_scan_reference, argnums=(0, 1, 2))(
        x0, a, b, steps
    )
    got_val, got_grads = jax.value_and_grad(
        lambda x, aa, bb: _while_loss(
            x,
            aa,
            bb,
            steps,
            max_steps=max_steps,
            checkpoints=checkpoints,
            budget_strategy=strategy,
        ),
        argnums=(0, 1, 2),
    )(x0, a, b)

    assert jnp.allclose(got_val, ref_val, atol=1e-5, rtol=1e-5)
    for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
        assert jnp.allclose(got_g, ref_g, atol=1e-5, rtol=1e-5)


def test_online_checkpointed_while_loop_matches_finite_differences_across_sw_wm() -> None:
    x0 = jnp.asarray([0.25, -0.4], dtype=jnp.float32)
    a = jnp.asarray(0.75, dtype=jnp.float32)
    b = jnp.asarray([0.15, -0.1], dtype=jnp.float32)

    def _loss(x: Array) -> Array:
        return _while_loss(x, a, b, 24, max_steps=None, checkpoints=3)

    grad_ad = jax.grad(_loss)(x0)
    eps = jnp.asarray(1e-3, dtype=jnp.float32)
    fd_entries = []
    for axis in range(x0.shape[0]):
        unit = jnp.zeros_like(x0).at[axis].set(eps)
        fd_entries.append((_loss(x0 + unit) - _loss(x0 - unit)) / (2.0 * eps))
    grad_fd = jnp.stack(fd_entries)
    assert jnp.allclose(grad_ad, grad_fd, atol=5e-3, rtol=5e-3)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("max_steps", "checkpoints"),
    [(None, 3), (40, 3), (40, 40)],
    ids=("unbounded-c3", "bounded-sw-wm-c3", "bounded-fastpath"),
)
def test_heterogeneous_vmap_primal_and_grad(
    max_steps: int | None, checkpoints: int
) -> None:
    lane_steps = (0, 3, 12, 35)
    steps_arr = jnp.asarray(lane_steps, dtype=jnp.int32)
    bx0 = jnp.asarray(
        [[0.2, -0.1], [0.5, 0.3], [-0.4, 0.6], [0.1, -0.8]], dtype=jnp.float32
    )
    ba = jnp.asarray([0.7, 0.9, 0.6, 0.85], dtype=jnp.float32)
    bb = jnp.asarray(
        [[0.1, 0.2], [-0.1, 0.3], [0.2, -0.2], [0.05, 0.15]], dtype=jnp.float32
    )
    one = jnp.asarray(1, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    damp = jnp.asarray(0.1, dtype=jnp.float32)

    def _batched_loss(bx: Array, baa: Array, bbb: Array) -> Array:
        def _lane(x: Array, aa: Array, bb_i: Array, n_i: Array) -> Array:
            _, xf = online_checkpointed_while_loop(
                lambda carry: carry[0] < n_i,
                lambda carry: (
                    carry[0] + one,
                    jnp.tanh(aa * carry[1] + bb_i) + damp * carry[1],
                ),
                (zero, x),
                max_steps=max_steps,
                checkpoints=checkpoints,
            )
            return jnp.sum(xf * xf)

        return jnp.sum(jax.vmap(_lane)(bx, baa, bbb, steps_arr))

    got_val, got_grads = jax.value_and_grad(_batched_loss, argnums=(0, 1, 2))(bx0, ba, bb)
    expected_total = jnp.asarray(0.0, dtype=jnp.float32)
    for lane, n_lane in enumerate(lane_steps):
        ref_val, ref_grads = jax.value_and_grad(_scan_reference, argnums=(0, 1, 2))(
            bx0[lane], ba[lane], bb[lane], n_lane
        )
        expected_total = expected_total + ref_val
        for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
            assert jnp.allclose(got_g[lane], ref_g, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_val, expected_total, atol=1e-5, rtol=1e-5)


def test_inactive_batched_lane_preserves_cotangents_at_singular_step() -> None:
    def loss(x: Array, buffers: Array, scale: Array) -> Array:
        def lane(x0: Array, buf0: Array, steps: Array) -> Array:
            def step(
                state: tuple[Array, Array], buf: Array, active: Array
            ) -> tuple[tuple[Array, Array], Array]:
                i, y = state
                next_y = jnp.sqrt(y * scale * buf[0])
                return (i + jnp.int32(1), next_y), write_once(
                    buf, jnp.int32(1), next_y, active
                )

            (_, y), buf = online_checkpointed_buffered_loop(
                lambda state: state[0] < steps,
                step,
                (jnp.int32(0), x0),
                buf0,
                max_steps=1,
            )
            return y + buf[1]

        return jnp.sum(jax.vmap(lane)(x, buffers, jnp.asarray([0, 1], dtype=jnp.int32)))

    val, (grad_x, grad_buffers, grad_scale) = jax.value_and_grad(loss, argnums=(0, 1, 2))(
        jnp.asarray([0.0, 4.0], dtype=jnp.float32),
        jnp.asarray([[1.0, 3.0], [1.0, 6.0]], dtype=jnp.float32),
        jnp.float32(1.0),
    )
    np.testing.assert_allclose(val, 7.0)
    np.testing.assert_allclose(grad_x, [1.0, 0.5])
    np.testing.assert_allclose(grad_buffers, [[0.0, 1.0], [2.0, 0.0]])
    np.testing.assert_allclose(grad_scale, 2.0)


def test_heterogeneous_vmap_all_zero_steps_returns_exact_identity_grad() -> None:
    bx0 = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    def _fn(bx: Array) -> Array:
        def _lane(x: Array) -> Array:
            _, xf = online_checkpointed_while_loop(
                lambda carry: carry[0] < zero,
                lambda carry: (
                    carry[0] + one,
                    carry[1] * jnp.asarray(2.0, dtype=jnp.float32),
                ),
                (zero, x),
                max_steps=None,
                checkpoints=3,
            )
            return jnp.sum(xf * xf)

        return jnp.sum(jax.vmap(_lane)(bx))

    val, grd = jax.value_and_grad(_fn)(bx0)
    assert jnp.allclose(val, jnp.sum(bx0 * bx0), atol=1e-6)
    assert jnp.allclose(grd, jnp.asarray(2.0, dtype=jnp.float32) * bx0, atol=1e-6)


def _buffered_causal_reference(
    x0: Array, init_buf: Array, p: Array, steps: int, *, causal_read: bool
) -> Array:
    buf = init_buf
    x = x0
    weights = jnp.arange(1, init_buf.shape[0] + 1, dtype=x0.dtype)
    for step in range(steps):
        if causal_read and step > 0:
            prev = buf[step - 1]
        else:
            prev = jnp.asarray(0.0, dtype=x0.dtype)
        val = jnp.sin(p * x) + jnp.asarray(0.3, dtype=x0.dtype) * prev
        buf = buf.at[step].set(val)
        x = jnp.asarray(0.8, dtype=x0.dtype) * x + jnp.asarray(0.2, dtype=x0.dtype) * val
    return x * x + jnp.sum(buf * weights)


@pytest.mark.strict_jax
@pytest.mark.parametrize("causal_read", [False, True], ids=("write-only", "causal-read"))
@pytest.mark.parametrize(
    ("max_steps", "checkpoints"),
    [(None, 3), (16, 3), (16, 16)],
    ids=("unbounded-c3", "bounded-c3", "bounded-fastpath"),
)
def test_buffered_loop_write_once_primal_grad_and_init_buffer_grad(
    causal_read: bool, max_steps: int | None, checkpoints: int
) -> None:
    cap = 16
    steps = 14
    x0 = jnp.asarray(0.7, dtype=jnp.float32)
    p0 = jnp.asarray(1.3, dtype=jnp.float32)
    init_buf = jnp.linspace(0.05, 0.2, cap, dtype=jnp.float32)
    weights = jnp.arange(1, cap + 1, dtype=jnp.float32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(steps, dtype=jnp.int32)

    def _loop(x: Array, buf0: Array, p: Array) -> Array:
        def _cond(state: tuple[Array, Array]) -> Array:
            return state[0] < target

        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, cur_x = state
            if causal_read:
                prev_idx = jnp.maximum(idx - one, zero)
                prev_raw = jax.lax.dynamic_index_in_dim(
                    buf, prev_idx, axis=0, keepdims=False
                )
                prev = jnp.where(
                    idx > zero, prev_raw, jnp.asarray(0.0, dtype=cur_x.dtype)
                )
            else:
                prev = jnp.asarray(0.0, dtype=cur_x.dtype)
            val = jnp.sin(p * cur_x) + jnp.asarray(0.3, dtype=cur_x.dtype) * prev
            next_buf = write_once(buf, idx, val, active)
            next_x = (
                jnp.asarray(0.8, dtype=cur_x.dtype) * cur_x
                + jnp.asarray(0.2, dtype=cur_x.dtype) * val
            )
            return (idx + one, next_x), next_buf

        (_, xf), bf = online_checkpointed_buffered_loop(
            _cond,
            _step,
            (zero, x),
            buf0,
            max_steps=max_steps,
            checkpoints=checkpoints,
        )
        return xf * xf + jnp.sum(bf * weights)

    ref_val, ref_grads = jax.value_and_grad(
        lambda x, b0, p: _buffered_causal_reference(
            x, b0, p, steps, causal_read=causal_read
        ),
        argnums=(0, 1, 2),
    )(x0, init_buf, p0)
    got_val, got_grads = jax.value_and_grad(_loop, argnums=(0, 1, 2))(x0, init_buf, p0)

    assert jnp.allclose(got_val, ref_val, atol=1e-5, rtol=1e-5)
    for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
        assert jnp.allclose(got_g, ref_g, atol=1e-5, rtol=1e-5)
    # Overwritten slots 0..steps-1 have zero gradient w.r.t. init_buf; unwritten slots keep weights.
    assert jnp.allclose(
        got_grads[1][:steps], jnp.zeros((steps,), dtype=jnp.float32), atol=1e-6
    )
    assert jnp.allclose(got_grads[1][steps:], weights[steps:], atol=1e-6)


@pytest.mark.strict_jax
def test_buffered_loop_heterogeneous_vmap_causal_reads() -> None:
    cap = 18
    lane_steps = (0, 3, 9, 16)
    steps_arr = jnp.asarray(lane_steps, dtype=jnp.int32)
    bx0 = jnp.asarray([0.4, -0.3, 0.7, -0.5], dtype=jnp.float32)
    bp = jnp.asarray([1.1, 0.9, 1.4, 0.7], dtype=jnp.float32)
    b_buf0 = jnp.zeros((len(lane_steps), cap), dtype=jnp.float32)
    weights = jnp.arange(1, cap + 1, dtype=jnp.float32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    def _batched(bx: Array, b_buf: Array, b_p: Array) -> Array:
        def _lane(x: Array, buf0: Array, p: Array, n_i: Array) -> Array:
            def _step(
                state: tuple[Array, Array], buf: Array, active: Array
            ) -> tuple[tuple[Array, Array], Array]:
                idx, cur_x = state
                prev_idx = jnp.maximum(idx - one, zero)
                prev_raw = jax.lax.dynamic_index_in_dim(
                    buf, prev_idx, axis=0, keepdims=False
                )
                prev = jnp.where(
                    idx > zero, prev_raw, jnp.asarray(0.0, dtype=cur_x.dtype)
                )
                val = jnp.sin(p * cur_x) + jnp.asarray(0.3, dtype=cur_x.dtype) * prev
                next_buf = write_once(buf, idx, val, active)
                next_x = (
                    jnp.asarray(0.8, dtype=cur_x.dtype) * cur_x
                    + jnp.asarray(0.2, dtype=cur_x.dtype) * val
                )
                return (idx + one, next_x), next_buf

            (_, xf), bf = online_checkpointed_buffered_loop(
                lambda state: state[0] < n_i,
                _step,
                (zero, x),
                buf0,
                max_steps=None,
                checkpoints=3,
            )
            return xf * xf + jnp.sum(bf * weights)

        return jnp.sum(jax.vmap(_lane)(bx, b_buf, b_p, steps_arr))

    got_val, got_grads = jax.value_and_grad(_batched, argnums=(0, 1, 2))(bx0, b_buf0, bp)
    expected_total = jnp.asarray(0.0, dtype=jnp.float32)
    for lane, n_lane in enumerate(lane_steps):
        ref_val, ref_grads = jax.value_and_grad(
            lambda x, b0, p: _buffered_causal_reference(
                x, b0, p, n_lane, causal_read=True
            ),
            argnums=(0, 1, 2),
        )(bx0[lane], b_buf0[lane], bp[lane])
        expected_total = expected_total + ref_val
        for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
            assert jnp.allclose(got_g[lane], ref_g, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_val, expected_total, atol=1e-5, rtol=1e-5)


@pytest.mark.strict_jax
def test_while_loop_buffers_selector_api_and_validation() -> None:
    cap = 10
    steps = 8
    x0 = jnp.asarray(0.6, dtype=jnp.float32)
    p0 = jnp.asarray(1.2, dtype=jnp.float32)
    init_buf = jnp.zeros((cap,), dtype=jnp.float32)
    weights = jnp.arange(1, cap + 1, dtype=jnp.float32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(steps, dtype=jnp.int32)

    def _loss(x: Array, p: Array) -> Array:
        def _body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            idx, cur_x, buf = carry
            val = jnp.sin(p * cur_x)
            next_buf = write_once(buf, idx, val, jnp.asarray(True, dtype=jnp.bool_))
            next_x = (
                jnp.asarray(0.8, dtype=cur_x.dtype) * cur_x
                + jnp.asarray(0.2, dtype=cur_x.dtype) * val
            )
            return idx + one, next_x, next_buf

        _, xf, bf = online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            _body,
            (zero, x, init_buf),
            max_steps=None,
            checkpoints=3,
            buffers=lambda carry: carry[2],
        )
        return xf * xf + jnp.sum(bf * weights)

    ref_val, ref_grads = jax.value_and_grad(
        lambda x, p: _buffered_causal_reference(x, init_buf, p, steps, causal_read=False),
        argnums=(0, 1),
    )(x0, p0)
    got_val, got_grads = jax.value_and_grad(_loss, argnums=(0, 1))(x0, p0)
    assert jnp.allclose(got_val, ref_val, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_grads[0], ref_grads[0], atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_grads[1], ref_grads[1], atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="buffers selector"):
        online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            lambda carry: carry,
            (zero, x0),
            max_steps=4,
            buffers=lambda _carry: jnp.zeros((2,), dtype=jnp.float32),
        )


@pytest.mark.parametrize(
    ("max_steps", "checkpoints"),
    [(25, None), (25, 4), (None, 4)],
    ids=("bounded-auto", "bounded-c4", "unbounded-c4"),
)
def test_forward_over_reverse_hvp_matches_scan(
    max_steps: int | None, checkpoints: int | None
) -> None:
    x0 = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float32)
    v = jnp.asarray([0.4, -0.5, 0.6], dtype=jnp.float32)
    a = jnp.asarray(0.8, dtype=jnp.float32)
    b = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)

    g_ref = jax.grad(lambda x: _scan_reference(x, a, b, 25))
    g_ckpt = jax.grad(
        lambda x: _while_loss(x, a, b, 25, max_steps=max_steps, checkpoints=checkpoints)
    )
    ref_g, ref_hvp = jax.jvp(g_ref, (x0,), (v,))
    got_g, got_hvp = jax.jvp(g_ckpt, (x0,), (v,))

    assert jnp.allclose(got_g, ref_g, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_hvp, ref_hvp, atol=1e-4, rtol=1e-4)


def test_symbolic_zeros_avoid_nan_on_singular_inactive_inputs_and_outputs() -> None:
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    one_i = jnp.asarray(1, dtype=jnp.int32)
    limit = jnp.asarray(12, dtype=jnp.int32)
    decay = jnp.asarray(0.9, dtype=jnp.float32)

    # 1. Singular inactive closure parameter (sqrt(0.0) has infinite derivative).
    def _inactive_param(x_active: Array, p_inactive: Array) -> Array:
        _, xf = online_checkpointed_while_loop(
            lambda carry: carry[0] < limit,
            lambda carry: (carry[0] + one_i, carry[1] * decay + jnp.sqrt(p_inactive)),
            (zero_i, x_active),
            max_steps=None,
            checkpoints=3,
        )
        return xf * xf

    g_param = jax.grad(_inactive_param, argnums=0)(
        jnp.asarray(2.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)
    )
    assert bool(jnp.isfinite(g_param))
    assert jnp.allclose(
        g_param, jnp.asarray(4.0 * (0.9**24), dtype=jnp.float32), atol=1e-5, rtol=1e-5
    )

    # 2. Singular inactive carry leaf & unused output branch (SymbolicZero cotangent).
    def _inactive_state_and_output(
        x_active: Array, x_zero_unused: Array, z_inactive: Array
    ) -> Array:
        def _body(
            carry: tuple[Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array]:
            idx, xa, xu, zi = carry
            return (
                idx + one_i,
                xa * decay + jnp.sqrt(zi),
                xu + jnp.sqrt(xu),
                zi,
            )

        _, xf, _unused_out, _ = online_checkpointed_while_loop(
            lambda carry: carry[0] < limit,
            _body,
            (zero_i, x_active, x_zero_unused, z_inactive),
            max_steps=None,
            checkpoints=3,
        )
        return xf * xf

    g_xa, g_xu = jax.grad(_inactive_state_and_output, argnums=(0, 1))(
        jnp.asarray(2.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    assert bool(jnp.isfinite(g_xa)) and bool(jnp.isfinite(g_xu))
    assert jnp.allclose(
        g_xa, jnp.asarray(4.0 * (0.9**24), dtype=jnp.float32), atol=1e-5, rtol=1e-5
    )
    assert float(g_xu) == 0.0


def test_unbounded_unset_supports_primal_and_jvp_and_refuses_reverse_grad() -> None:
    x0 = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float32)
    tx0 = jnp.asarray([0.2, 0.1, -0.3], dtype=jnp.float32)
    a = jnp.asarray(0.8, dtype=jnp.float32)
    b = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)

    def _unbounded(x: Array) -> Array:
        return _while_loss(x, a, b, 15, max_steps=None, checkpoints=None)

    ref_p, ref_t = jax.jvp(lambda x: _scan_reference(x, a, b, 15), (x0,), (tx0,))
    got_p, got_t = jax.jvp(_unbounded, (x0,), (tx0,))
    assert jnp.allclose(got_p, ref_p, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_t, ref_t, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="Reverse-mode differentiation"):
        jax.grad(_unbounded)(x0)


def test_reverse_mode_preserves_static_leaves_in_carry() -> None:
    def loop(x0: Array) -> Array:
        def cond(state: tuple[Array, Array, str]) -> Array:
            i, _, tag = state
            return i < jnp.int32(2 if tag == "double" else 1)

        def body(state: tuple[Array, Array, str]) -> tuple[Array, Array, str]:
            i, x, tag = state
            return i + jnp.int32(1), x * jnp.float32(2.0), tag

        _, y, _ = online_checkpointed_while_loop(
            cond, body, (jnp.int32(0), x0, "double"), max_steps=2
        )
        return y

    val, grad = jax.value_and_grad(loop)(jnp.float32(3.0))
    np.testing.assert_allclose(val, 12.0)
    np.testing.assert_allclose(grad, 4.0)


class _StateDim(pt.Dim):
    pass


@final
class _TaggedCarrier(StrictModule):
    __strict_contract__ = True

    step: pt.Int32[pt.Scalar]
    state: pt.Float32[_StateDim]
    scheme: str = eqx.field(static=True)
    order: int = eqx.field(static=True)


def test_strict_module_carry_preserves_static_metadata_under_grad_and_vmap() -> None:
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    target = jnp.asarray(14, dtype=jnp.int32)
    gain = jnp.asarray(0.6, dtype=jnp.float32)

    def _run_module(x0: Array) -> _TaggedCarrier:
        init = _TaggedCarrier(zero, x0, "rk4", 4)

        def _body(carrier: _TaggedCarrier) -> _TaggedCarrier:
            return _TaggedCarrier(
                carrier.step + one,
                jnp.tanh(gain * carrier.state)
                + jnp.asarray(0.25, dtype=jnp.float32) * carrier.state,
                carrier.scheme,
                carrier.order,
            )

        return online_checkpointed_while_loop(
            lambda carrier: carrier.step < target,
            _body,
            init,
            max_steps=None,
            checkpoints=3,
        )

    x0 = jnp.asarray([0.2, -0.5, 0.8], dtype=jnp.float32)
    final_carrier = _run_module(x0)
    assert isinstance(final_carrier, _TaggedCarrier)
    assert final_carrier.scheme == "rk4"
    assert final_carrier.order == 4

    def _ref(x: Array) -> Array:
        xf, _ = jax.lax.scan(
            lambda cur, _: (
                jnp.tanh(gain * cur) + jnp.asarray(0.25, dtype=jnp.float32) * cur,
                None,
            ),
            x,
            None,
            length=14,
        )
        return jnp.sum(xf * xf)

    got_grad = jax.grad(lambda x: jnp.sum(_run_module(x).state ** 2))(x0)
    ref_grad = jax.grad(_ref)(x0)
    assert jnp.allclose(got_grad, ref_grad, atol=1e-5, rtol=1e-5)

    batch = jnp.stack((x0, -x0 + jnp.asarray(0.1, dtype=jnp.float32)))
    got_vm_grad = jax.grad(
        lambda bx: jnp.sum(jax.vmap(lambda row: _run_module(row).state)(bx) ** 2)
    )(batch)
    ref_vm_grad = jax.grad(lambda bx: jnp.sum(jax.vmap(_ref)(bx)))(batch)
    assert jnp.allclose(got_vm_grad, ref_vm_grad, atol=1e-5, rtol=1e-5)


def test_nested_online_checkpointed_while_loops_primal_and_grad() -> None:
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    outer_n = jnp.asarray(4, dtype=jnp.int32)
    inner_n = jnp.asarray(5, dtype=jnp.int32)
    x0 = jnp.asarray([0.3, -0.2], dtype=jnp.float32)
    scale = jnp.asarray(0.7, dtype=jnp.float32)

    def _nested(x: Array, s: Array) -> Array:
        def _outer_body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            oi, ox = carry
            _, inner_x = online_checkpointed_while_loop(
                lambda c: c[0] < inner_n,
                lambda c: (
                    c[0] + one,
                    jnp.tanh(s * c[1]) + jnp.asarray(0.2, dtype=jnp.float32) * c[1],
                ),
                (zero, ox),
                max_steps=None,
                checkpoints=2,
            )
            return oi + one, inner_x

        _, xf = online_checkpointed_while_loop(
            lambda c: c[0] < outer_n,
            _outer_body,
            (zero, x),
            max_steps=None,
            checkpoints=2,
        )
        return jnp.sum(xf * xf)

    def _ref(x: Array, s: Array) -> Array:
        xf, _ = jax.lax.scan(
            lambda cur, _: (
                jnp.tanh(s * cur) + jnp.asarray(0.2, dtype=jnp.float32) * cur,
                None,
            ),
            x,
            None,
            length=20,
        )
        return jnp.sum(xf * xf)

    ref_v, ref_g = jax.value_and_grad(_ref, argnums=(0, 1))(x0, scale)
    got_v, got_g = jax.value_and_grad(_nested, argnums=(0, 1))(x0, scale)
    assert jnp.allclose(got_v, ref_v, atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_g[0], ref_g[0], atol=1e-5, rtol=1e-5)
    assert jnp.allclose(got_g[1], ref_g[1], atol=1e-5, rtol=1e-5)


def test_compiler_admission_primal_and_grad_unbatched_and_vmapped() -> None:
    x0 = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float32)
    a = jnp.asarray(0.8, dtype=jnp.float32)
    b = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)
    bx0 = jnp.stack((x0, -x0))
    ns = jnp.asarray([2, 14], dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    def _unbatched(x: Array) -> Array:
        return _while_loss(x, a, b, 15, max_steps=None, checkpoints=3)

    def _unbatched_alt(x: Array) -> Array:
        return _while_loss(x, a, b, 15, max_steps=None, checkpoints=4)

    def _vmapped(bx: Array) -> Array:
        def _lane(x: Array, n_i: Array) -> Array:
            _, xf = online_checkpointed_while_loop(
                lambda carry: carry[0] < n_i,
                lambda carry: (carry[0] + one, jnp.tanh(a * carry[1] + b)),
                (zero, x),
                max_steps=None,
                checkpoints=3,
            )
            return jnp.sum(xf * xf)

        return jnp.sum(jax.vmap(_lane)(bx, ns))

    def _buffered(x: Array) -> Array:
        buf0 = jnp.zeros((8,), dtype=jnp.float32)

        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, cur = state
            val = jnp.sum(cur)
            return (idx + one, jnp.tanh(cur)), write_once(buf, idx, val, active)

        (_, xf), bf = online_checkpointed_buffered_loop(
            lambda state: state[0] < jnp.asarray(6, dtype=jnp.int32),
            _step,
            (zero, x),
            buf0,
            max_steps=None,
            checkpoints=2,
        )
        return jnp.sum(xf * xf) + jnp.sum(bf)

    cases: tuple[tuple[Any, Array], ...] = (
        (_unbatched, x0),
        (jax.grad(_unbatched), x0),
        (_vmapped, bx0),
        (jax.grad(_vmapped), bx0),
        (_buffered, x0),
        (jax.grad(_buffered), x0),
    )
    for fn, sample in cases:
        closed = jax.make_jaxpr(fn)(sample)
        primitives = _collect_primitive_names(closed.jaxpr)
        assert not (primitives & _BANNED_PRIMITIVE_NAMES)
        payload = execution_metadata_payload(closed)
        assert payload["kind"] == "compiler-program"
        assert payload == execution_metadata_payload(jax.make_jaxpr(fn)(sample))

    # Different checkpoint budgets produce distinct compiler identities.
    assert execution_metadata_payload(
        jax.make_jaxpr(_unbatched)(x0)
    ) != execution_metadata_payload(jax.make_jaxpr(_unbatched_alt)(x0))


def test_custom_vjp_compiler_admission_tracks_rules_axes_lifted_and_dce() -> None:
    @functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _scaled(scale: float, x: Array) -> Array:
        return jnp.asarray(scale, dtype=x.dtype) * x * x

    def _scaled_fwd(scale: float, x: Array) -> tuple[Array, tuple[Array]]:
        return jnp.asarray(scale, dtype=x.dtype) * x * x, (x,)

    def _scaled_bwd(scale: float, res: tuple[Array], ct: Array) -> tuple[Array]:
        (x,) = res
        return (jnp.asarray(2.0 * scale, dtype=x.dtype) * x * ct,)

    _scaled.defvjp(_scaled_fwd, _scaled_bwd)

    @functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _scaled_alt(scale: float, x: Array) -> Array:
        return jnp.asarray(scale, dtype=x.dtype) * x * x

    def _scaled_alt_bwd(scale: float, res: tuple[Array], ct: Array) -> tuple[Array]:
        (x,) = res
        return (jnp.asarray(3.0 * scale, dtype=x.dtype) * x * ct,)

    _scaled_alt.defvjp(_scaled_fwd, _scaled_alt_bwd)

    @eqx.filter_custom_vjp
    def _filtered(x: Array, *, factor: float) -> Array:
        return jnp.asarray(factor, dtype=x.dtype) * x * x

    @_filtered.def_fwd
    def _filtered_fwd(_perturbed: Any, x: Array, *, factor: float) -> tuple[Array, Array]:
        return jnp.asarray(factor, dtype=x.dtype) * x * x, x

    @_filtered.def_bwd
    def _filtered_bwd(
        res: Array, ct: Array, _perturbed: Any, _x: Array, *, factor: float
    ) -> Array:
        return jnp.asarray(2.0 * factor, dtype=res.dtype) * res * ct

    x = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    bx = jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)

    id_two = execution_metadata_payload(jax.make_jaxpr(lambda z: _scaled(2.0, z))(x))
    assert id_two == execution_metadata_payload(
        jax.make_jaxpr(lambda w: _scaled(2.0, w))(x)
    )
    assert id_two != execution_metadata_payload(
        jax.make_jaxpr(lambda z: _scaled(3.0, z))(x)
    )
    assert id_two != execution_metadata_payload(
        jax.make_jaxpr(lambda z: _scaled_alt(2.0, z))(x)
    )

    rows = jax.vmap(lambda z: _scaled(2.0, z), in_axes=0)
    cols = jax.vmap(lambda z: _scaled(2.0, z), in_axes=1, out_axes=1)
    assert execution_metadata_payload(
        jax.make_jaxpr(rows)(bx)
    ) != execution_metadata_payload(jax.make_jaxpr(cols)(bx))

    vj_rows = jax.vmap(jax.jit(lambda z: _scaled(2.0, z)), in_axes=0)
    vj_cols = jax.vmap(jax.jit(lambda z: _scaled(2.0, z)), in_axes=1, out_axes=1)
    assert execution_metadata_payload(
        jax.make_jaxpr(vj_rows)(bx)
    ) != execution_metadata_payload(jax.make_jaxpr(vj_cols)(bx))

    lifted_jaxpr = jax.make_jaxpr(vj_rows)(bx).jaxpr.eqns[0].params["jaxpr"].jaxpr
    assert (
        custom_vjp_rule_owner(lifted_jaxpr.eqns[0].params["fwd_jaxpr_thunk"]) is not None
    )
    assert custom_vjp_rule_owner(object()) is None

    # eqx.filter_custom_vjp unbatched & vmapped admission.
    filt_two = execution_metadata_payload(
        jax.make_jaxpr(lambda z: _filtered(z, factor=2.0))(x)
    )
    assert filt_two != execution_metadata_payload(
        jax.make_jaxpr(lambda z: _filtered(z, factor=3.0))(x)
    )
    assert execution_metadata_payload(
        jax.make_jaxpr(jax.vmap(lambda z: _filtered(z, factor=2.0)))(bx)
    ) != execution_metadata_payload(
        jax.make_jaxpr(jax.vmap(lambda z: _filtered(z, factor=3.0)))(bx)
    )

    # Dead-code elimination on multi-output custom_vjp preserves output selection identity.
    @jax.custom_vjp
    def _pair(a_in: Array, b_in: Array) -> tuple[Array, Array]:
        return a_in * a_in, b_in * b_in

    _pair.defvjp(
        lambda a_in, b_in: ((a_in * a_in, b_in * b_in), (a_in, b_in)),
        lambda res, ct: (
            jnp.asarray(2.0, dtype=res[0].dtype) * res[0] * ct[0],
            jnp.asarray(2.0, dtype=res[1].dtype) * res[1] * ct[1],
        ),
    )

    closed_pair = jax.make_jaxpr(_pair)(x, x)
    dce_first, _ = pe.dce_jaxpr(closed_pair.jaxpr, [True, False])
    dce_second, _ = pe.dce_jaxpr(closed_pair.jaxpr, [False, True])
    assert custom_vjp_rule_owner(dce_first.eqns[0].params["fwd_jaxpr_thunk"]) is not None
    assert execution_metadata_payload(
        dce_first.with_consts(closed_pair.consts)
    ) != execution_metadata_payload(dce_second.with_consts(closed_pair.consts))
    assert np.allclose(jax.grad(lambda z: jnp.sum(_scaled(2.0, z)))(x), [4.0, 8.0])


def test_checkpoint_cast_and_restore_precision_hooks() -> None:
    x0 = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float64)
    a0 = jnp.asarray(0.8, dtype=jnp.float64)
    b0 = jnp.asarray(-0.2, dtype=jnp.float64)
    steps = 16
    target = jnp.asarray(steps, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    damp = jnp.asarray(0.1, dtype=jnp.float64)

    def _cast_f32(state: Any) -> Any:
        return jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float32)
                if jnp.issubdtype(leaf.dtype, jnp.inexact)
                else leaf
            ),
            state,
        )

    def _restore_f64(state: Any) -> Any:
        return jax.tree.map(
            lambda leaf: (
                leaf.astype(jnp.float64)
                if jnp.issubdtype(leaf.dtype, jnp.inexact)
                else leaf
            ),
            state,
        )

    def _loss_while(
        x: Array,
        a: Array,
        b: Array,
        *,
        use_restore: bool,
    ) -> Array:
        _, xf = online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            lambda carry: (
                carry[0] + one,
                jnp.tanh(a * carry[1] + b) + damp * carry[1],
            ),
            (zero, x),
            max_steps=None,
            checkpoints=3,
            checkpoint_cast=_cast_f32,
            checkpoint_restore=_restore_f64 if use_restore else None,
        )
        return jnp.sum(xf * xf)

    ref_val, ref_grads = jax.value_and_grad(_scan_reference, argnums=(0, 1, 2))(
        x0, a0, b0, steps
    )
    for use_restore in (True, False):
        got_val, got_grads = jax.value_and_grad(
            lambda x, a, b: _loss_while(x, a, b, use_restore=use_restore),
            argnums=(0, 1, 2),
        )(x0, a0, b0)
        assert got_val.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), atol=1e-12)
        for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
            assert got_g.dtype == jnp.float64
            np.testing.assert_allclose(
                np.asarray(got_g), np.asarray(ref_g), atol=1e-5, rtol=1e-5
            )

    # Confirm the traced VJP actually stores checkpoints in float32.
    def _has_f32_ckpt_slot(jaxpr: jax_core.Jaxpr, /) -> bool:
        for eqn in jaxpr.eqns:
            for var in (*eqn.invars, *eqn.outvars):
                aval = getattr(var, "aval", None)
                if (
                    aval is not None
                    and getattr(aval, "dtype", None) == jnp.dtype(jnp.float32)
                    and getattr(aval, "shape", None) == (3, 3)
                ):
                    return True
            for value in eqn.params.values():
                if isinstance(value, jax_core.ClosedJaxpr) and _has_f32_ckpt_slot(
                    value.jaxpr
                ):
                    return True
                if isinstance(value, jax_core.Jaxpr) and _has_f32_ckpt_slot(value):
                    return True
                if isinstance(value, tuple):
                    for item in value:
                        if isinstance(item, jax_core.ClosedJaxpr) and _has_f32_ckpt_slot(
                            item.jaxpr
                        ):
                            return True
        return False

    grad_closed = jax.make_jaxpr(
        jax.grad(lambda x, a, b: _loss_while(x, a, b, use_restore=True))
    )(x0, a0, b0)
    assert _has_f32_ckpt_slot(grad_closed.jaxpr)

    # Also verify online_checkpointed_buffered_loop with checkpoint_cast/restore.
    buf0 = jnp.zeros((steps,), dtype=jnp.float64)
    weights = jnp.arange(1, steps + 1, dtype=jnp.float64)

    def _loss_buffered(x: Array, a: Array, b: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, cur_x = state
            next_x = jnp.tanh(a * cur_x + b) + damp * cur_x
            next_buf = write_once(buf, idx, jnp.sum(next_x), active)
            return (idx + one, next_x), next_buf

        (_, xf), bf = online_checkpointed_buffered_loop(
            lambda state: state[0] < target,
            _step,
            (zero, x),
            buf0,
            max_steps=None,
            checkpoints=3,
            checkpoint_cast=_cast_f32,
            checkpoint_restore=_restore_f64,
        )
        return jnp.sum(xf * xf) + jnp.sum(bf * weights)

    def _ref_buffered(x: Array, a: Array, b: Array) -> Array:
        def _scan_body(cur_x: Array, _: None) -> tuple[Array, Array]:
            next_x = jnp.tanh(a * cur_x + b) + damp * cur_x
            return next_x, jnp.sum(next_x)

        xf, hist = jax.lax.scan(_scan_body, x, None, length=steps)
        return jnp.sum(xf * xf) + jnp.sum(hist * weights)

    ref_b_val, ref_b_grads = jax.value_and_grad(_ref_buffered, argnums=(0, 1, 2))(
        x0, a0, b0
    )
    got_b_val, got_b_grads = jax.value_and_grad(_loss_buffered, argnums=(0, 1, 2))(
        x0, a0, b0
    )
    np.testing.assert_allclose(np.asarray(got_b_val), np.asarray(ref_b_val), atol=1e-12)
    for got_g, ref_g in zip(got_b_grads, ref_b_grads, strict=True):
        np.testing.assert_allclose(
            np.asarray(got_g), np.asarray(ref_g), atol=1e-4, rtol=1e-4
        )

    # Compiler admission distinguishes checkpoint precision hooks.
    payload_cast = execution_metadata_payload(
        jax.make_jaxpr(lambda x: _loss_while(x, a0, b0, use_restore=True))(x0)
    )
    payload_plain = execution_metadata_payload(
        jax.make_jaxpr(
            lambda x: _while_loss(x, a0, b0, steps, max_steps=None, checkpoints=3)
        )(x0)
    )
    assert payload_cast != payload_plain

    # Non-callable checkpoint hooks fail closed with TypeError.
    with pytest.raises(TypeError, match="checkpoint_cast"):
        online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            lambda carry: carry,
            (zero, x0),
            max_steps=4,
            checkpoint_cast="float32",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="checkpoint_restore"):
        online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            lambda carry: carry,
            (zero, x0),
            max_steps=4,
            checkpoint_restore="float64",  # ty: ignore[invalid-argument-type]
        )


def test_nested_lax_scan_inside_checkpointed_loops_value_and_grad() -> None:
    x0 = jnp.asarray([0.4, -0.3], dtype=jnp.float64)
    a0 = jnp.asarray(0.7, dtype=jnp.float64)
    unused0 = jnp.asarray(1.5, dtype=jnp.float64)
    xs_weights = jnp.asarray([0.2, -0.15, 0.3], dtype=jnp.float64)
    steps = 6
    target = jnp.asarray(steps, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    def _inner_scan(cur_x: Array, a: Array) -> tuple[Array, Array]:
        def _scan_body(c: Array, w: Array) -> tuple[Array, Array]:
            nxt = jnp.tanh(a * c + w) + jnp.asarray(0.1, dtype=c.dtype) * c
            return nxt, jnp.sum(nxt)

        return jax.lax.scan(_scan_body, cur_x, xs_weights)

    def _ref_while(x: Array, a: Array, unused: Array) -> Array:
        del unused

        def _outer(c: Array, _: None) -> tuple[Array, None]:
            nxt, _ys = _inner_scan(c, a)
            return nxt, None

        xf, _ = jax.lax.scan(_outer, x, None, length=steps)
        return jnp.sum(xf * xf)

    def _loss_while(x: Array, a: Array, unused: Array) -> Array:
        _, xf, _ = online_checkpointed_while_loop(
            lambda carry: carry[0] < target,
            lambda carry: (carry[0] + one, _inner_scan(carry[1], a)[0], carry[2]),
            (zero, x, unused),
            max_steps=None,
            checkpoints=3,
        )
        return jnp.sum(xf * xf)

    ref_val, ref_grads = jax.value_and_grad(_ref_while, argnums=(0, 1, 2))(
        x0, a0, unused0
    )
    got_val, got_grads = jax.value_and_grad(_loss_while, argnums=(0, 1, 2))(
        x0, a0, unused0
    )
    np.testing.assert_allclose(np.asarray(got_val), np.asarray(ref_val), atol=1e-12)
    for got_g, ref_g in zip(got_grads, ref_grads, strict=True):
        np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), atol=1e-11)

    buf0 = jnp.zeros((steps,), dtype=jnp.float64)
    buf_weights = jnp.arange(1, steps + 1, dtype=jnp.float64)

    def _ref_buffered(x: Array, a: Array) -> Array:
        def _outer(c: Array, _: None) -> tuple[Array, Array]:
            nxt, ys = _inner_scan(c, a)
            return nxt, jnp.sum(ys)

        xf, hist = jax.lax.scan(_outer, x, None, length=steps)
        return jnp.sum(xf * xf) + jnp.sum(hist * buf_weights)

    def _loss_buffered(x: Array, a: Array) -> Array:
        def _step(
            state: tuple[Array, Array], buf: Array, active: Array
        ) -> tuple[tuple[Array, Array], Array]:
            idx, cur_x = state
            nxt, ys = _inner_scan(cur_x, a)
            next_buf = write_once(buf, idx, jnp.sum(ys), active)
            return (idx + one, nxt), next_buf

        (_, xf), bf = online_checkpointed_buffered_loop(
            lambda state: state[0] < target,
            _step,
            (zero, x),
            buf0,
            max_steps=None,
            checkpoints=3,
        )
        return jnp.sum(xf * xf) + jnp.sum(bf * buf_weights)

    ref_bv, ref_bg = jax.value_and_grad(_ref_buffered, argnums=(0, 1))(x0, a0)
    got_bv, got_bg = jax.value_and_grad(_loss_buffered, argnums=(0, 1))(x0, a0)
    np.testing.assert_allclose(np.asarray(got_bv), np.asarray(ref_bv), atol=1e-12)
    for got_g, ref_g in zip(got_bg, ref_bg, strict=True):
        np.testing.assert_allclose(np.asarray(got_g), np.asarray(ref_g), atol=1e-11)
