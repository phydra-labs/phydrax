#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array
from jax.typing import DTypeLike

from ._model import (
    BinaryCardinalityFactorGroup,
    EvenParityFactorGroup,
    IsingFactorGroup,
    LogicalFactorGroup,
)


def _reduce(values: Array, mode: Literal["sum", "max"], /, *, axis: int = -1) -> Array:
    # An all-impossible count has log weight -inf and zero derivative.
    # Never differentiate logsumexp(-inf,...,-inf) in padded recurrence lanes.
    empty = jnp.all(jnp.isneginf(values), axis=axis, keepdims=True)
    safe = jnp.where(empty, 0.0, values)
    reduced = (
        jsp.special.logsumexp(safe, axis=axis)
        if mode == "sum"
        else jnp.max(safe, axis=axis)
    )
    return jnp.where(jnp.squeeze(empty, axis=axis), -jnp.inf, reduced)


def _normalize(values: Array) -> Array:
    maximum = jnp.max(values, axis=-1, keepdims=True)
    return jnp.where(jnp.isfinite(maximum), values - maximum, -jnp.inf)


def _parity_combine(
    left: Array,
    right: Array,
    mode: Literal["sum", "max"],
) -> Array:
    next_negative = _reduce(
        jnp.stack([left[:, 0] + right[:, 1], left[:, 1] + right[:, 0]], axis=-1),
        mode,
    )
    next_positive = _reduce(
        jnp.stack([left[:, 1] + right[:, 1], left[:, 0] + right[:, 0]], axis=-1),
        mode,
    )
    return jnp.stack([next_negative, next_positive], axis=-1)


def _parity_distribution(
    messages: list[Array],
    count: int,
    mode: Literal["sum", "max"],
    dtype: DTypeLike,
) -> Array:
    state = jnp.stack(
        [
            jnp.full((count,), -jnp.inf, dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
        ],
        axis=-1,
    )
    for values in messages:
        state = _parity_combine(state, values, mode)
    return state


def even_parity_factor_messages(
    group: EvenParityFactorGroup,
    incoming: tuple[Array, ...],
    /,
    *,
    mode: Literal["sum", "max"],
) -> tuple[Array, ...]:
    """Compute exact GF(2) even-parity messages in O(arity) via prefix-suffix DP."""
    del group
    arity = len(incoming)
    count = incoming[0].shape[0]
    dtype = incoming[0].dtype
    identity = jnp.stack(
        [
            jnp.full((count,), -jnp.inf, dtype=dtype),
            jnp.zeros((count,), dtype=dtype),
        ],
        axis=-1,
    )
    # Swap [state=0, state=1] -> [odd=state=1, even=state=0] to match _parity_distribution.
    swapped = [values[:, ::-1] for values in incoming]
    prefixes: list[Array] = [identity]
    for values in swapped[:-1]:
        prefixes.append(_parity_combine(prefixes[-1], values, mode))
    suffixes: list[Array] = [identity] * arity
    for index in range(arity - 2, -1, -1):
        suffixes[index] = _parity_combine(suffixes[index + 1], swapped[index + 1], mode)
    outputs: list[Array] = []
    for prefix, suffix in zip(prefixes, suffixes, strict=True):
        other_parity = _parity_combine(prefix, suffix, mode)
        outputs.append(_normalize(other_parity[:, ::-1]))
    return tuple(outputs)


def even_parity_single_message(
    incoming: Sequence[Array],
    target_position: int,
    /,
    *,
    mode: Literal["sum", "max"],
) -> Array:
    """Compute one exact GF(2) even-parity factor-to-variable message in O(arity)."""
    others = [
        values[None, ::-1]
        for index, values in enumerate(incoming)
        if index != target_position
    ]
    parity = _parity_distribution(others, 1, mode, incoming[0].dtype)
    return parity[0, ::-1]


def even_parity_log_partition(
    incoming: Sequence[Array],
    /,
    *,
    mode: Literal["sum", "max"],
) -> Array:
    """Compute the even-parity log-partition or max score in O(arity)."""
    count = incoming[0].shape[0]
    swapped = [values[:, ::-1] for values in incoming]
    return _parity_distribution(swapped, count, mode, incoming[0].dtype)[:, 1]


def even_parity_factor_marginals_and_entropy(
    group: EvenParityFactorGroup,
    incoming: tuple[Array, ...],
    /,
) -> tuple[Array, Array]:
    """Return O(arity) per-slot factor marginals and exact Bethe factor entropy."""
    dtype = incoming[0].dtype
    count = incoming[0].shape[0]
    log_z = even_parity_log_partition(incoming, mode="sum")
    feasible = jnp.isfinite(log_z)
    outgoing = even_parity_factor_messages(group, incoming, mode="sum")
    slot_marginals: list[Array] = []
    expected_incoming = jnp.zeros((count,), dtype=dtype)
    for values, message in zip(incoming, outgoing, strict=True):
        log_unnorm = values + message
        slot_norm = _reduce(log_unnorm, "sum", axis=-1)
        slot_valid = feasible & jnp.isfinite(slot_norm)
        safe_norm = jnp.where(slot_valid, slot_norm, 0.0)[:, None]
        probs = jnp.where(
            slot_valid[:, None],
            jnp.exp(jnp.where(slot_valid[:, None], log_unnorm - safe_norm, -jnp.inf)),
            jnp.asarray(0.0, dtype=dtype),
        )
        safe_values = jnp.where(
            jnp.isfinite(values), values, jnp.asarray(0.0, dtype=dtype)
        )
        expected_incoming = expected_incoming + jnp.sum(
            jnp.where(probs > 0.0, probs * safe_values, jnp.asarray(0.0, dtype=dtype)),
            axis=-1,
        )
        slot_marginals.append(probs)
    entropy = jnp.where(
        feasible, log_z - expected_incoming, jnp.asarray(0.0, dtype=dtype)
    )
    return jnp.stack(slot_marginals, axis=1), entropy


def even_parity_forest_decode(
    incoming: Sequence[Array],
    parent_position: int,
    parent_state: Array,
    /,
) -> Array:
    """Return exact O(arity) MAP configuration given fixed parent state."""
    arity = len(incoming)
    parent_bit = parent_state.astype(jnp.int32)
    if arity == 1:
        return jnp.asarray([parent_bit], dtype=jnp.int32)
    scores = jnp.stack(incoming, axis=0)
    best_bits = jnp.where(scores[:, 1] > scores[:, 0], 1, 0).astype(jnp.int32)
    bits = best_bits.at[parent_position].set(parent_bit)
    best_val = jnp.maximum(scores[:, 0], scores[:, 1])
    other_val = jnp.minimum(scores[:, 0], scores[:, 1])
    flip_penalty = jnp.where(
        jnp.isfinite(best_val),
        jnp.where(jnp.isfinite(other_val), best_val - other_val, jnp.inf),
        jnp.inf,
    )
    flip_penalty = flip_penalty.at[parent_position].set(jnp.inf)
    flip_index = jnp.argmin(flip_penalty)
    need_flip = (jnp.sum(bits) % 2) != 0
    flipped = bits.at[flip_index].set(1 - bits[flip_index])
    return jnp.where(need_flip, flipped, bits)


def ising_factor_messages(
    group: IsingFactorGroup,
    incoming: tuple[Array, ...],
    /,
    *,
    mode: Literal["sum", "max"],
) -> tuple[Array, ...]:
    """Compute p-spin messages through a two-state parity dynamic program."""
    outputs = []
    spins = jnp.asarray([-1.0, 1.0], dtype=incoming[0].dtype)
    weights = jnp.asarray(group.weights, dtype=incoming[0].dtype)
    for target in range(len(incoming)):
        parity = _parity_distribution(
            [value for index, value in enumerate(incoming) if index != target],
            incoming[target].shape[0],
            mode,
            incoming[target].dtype,
        )
        scores = []
        for target_state in range(2):
            potential = weights[:, None] * spins[target_state] * spins[None, :]
            scores.append(_reduce(parity + potential, mode))
        outputs.append(_normalize(jnp.stack(scores, axis=-1)))
    return tuple(outputs)


def _logsubexp(total: Array, excluded: Array) -> Array:
    ratio = jnp.exp(jnp.minimum(excluded - total, 0.0))
    return jnp.where(total > excluded, total + jnp.log1p(-ratio), -jnp.inf)


def logical_factor_messages(
    group: LogicalFactorGroup,
    incoming: tuple[Array, ...],
    /,
    *,
    mode: Literal["sum", "max"],
) -> tuple[Array, ...]:
    """Compute OR/AND messages without enumerating parent configurations."""
    parents = incoming[:-1]
    child = incoming[-1]
    outputs = []
    trigger_state = 1 if group.kind == "or" else 0
    neutral_state = 1 - trigger_state
    child_trigger = 1 if group.kind == "or" else 0
    child_neutral = 1 - child_trigger

    for target in range(len(parents)):
        others = [value for index, value in enumerate(parents) if index != target]
        neutral = sum(
            (value[:, neutral_state] for value in others),
            start=jnp.zeros_like(child[:, 0]),
        )
        if mode == "sum":
            total = sum(
                (jsp.special.logsumexp(value, axis=-1) for value in others),
                start=jnp.zeros_like(child[:, 0]),
            )
            triggered = _logsubexp(total, neutral)
        else:
            total = sum(
                (jnp.max(value, axis=-1) for value in others),
                start=jnp.zeros_like(child[:, 0]),
            )
            # Max with at least one trigger: force each candidate trigger once and maximize.
            candidates = [
                value[:, trigger_state]
                + sum(
                    (
                        jnp.max(other, axis=-1)
                        for other_index, other in enumerate(others)
                        if other_index != index
                    ),
                    start=jnp.zeros_like(child[:, 0]),
                )
                for index, value in enumerate(others)
            ]
            triggered = (
                jnp.max(jnp.stack(candidates), axis=0)
                if candidates
                else jnp.full_like(total, -jnp.inf)
            )
        neutral_score = _reduce(
            jnp.stack(
                [neutral + child[:, child_neutral], triggered + child[:, child_trigger]],
                axis=-1,
            ),
            mode,
        )
        trigger_score = total + child[:, child_trigger]
        values = jnp.stack([neutral_score, trigger_score], axis=-1)
        if trigger_state == 0:
            values = values[:, ::-1]
        outputs.append(_normalize(values))

    all_neutral = sum(
        (value[:, neutral_state] for value in parents),
        start=jnp.zeros_like(child[:, 0]),
    )
    if mode == "sum":
        all_total = sum(
            (jsp.special.logsumexp(value, axis=-1) for value in parents),
            start=jnp.zeros_like(child[:, 0]),
        )
        any_trigger = _logsubexp(all_total, all_neutral)
    else:
        all_total = sum(
            (jnp.max(value, axis=-1) for value in parents),
            start=jnp.zeros_like(child[:, 0]),
        )
        candidates = []
        for index, value in enumerate(parents):
            candidates.append(
                value[:, trigger_state]
                + sum(
                    (
                        jnp.max(other, axis=-1)
                        for other_index, other in enumerate(parents)
                        if other_index != index
                    ),
                    start=jnp.zeros_like(child[:, 0]),
                )
            )
        any_trigger = jnp.max(jnp.stack(candidates), axis=0)
    child_values = jnp.stack([all_neutral, any_trigger], axis=-1)
    if child_trigger == 0:
        child_values = child_values[:, ::-1]
    outputs.append(_normalize(child_values))
    return tuple(outputs)


def cardinality_factor_messages(
    group: BinaryCardinalityFactorGroup,
    incoming: tuple[Array, ...],
    /,
    *,
    mode: Literal["sum", "max"],
) -> tuple[Array, ...]:
    """Compute binary cardinality messages by count dynamic programming."""
    size = len(incoming)
    values = jnp.stack(incoming)
    potential = jnp.asarray(group.log_count_potentials, dtype=values.dtype)
    initial = (
        jnp.full((values.shape[1], size), -jnp.inf, dtype=values.dtype).at[:, 0].set(0.0)
    )

    def outgoing(target: Array) -> Array:
        def convolve(
            distribution: Array, entry: tuple[Array, Array]
        ) -> tuple[Array, None]:
            index, signal = entry

            def update() -> Array:
                stay = distribution + signal[:, 0, None]
                move = jnp.concatenate(
                    (
                        jnp.full_like(distribution[:, :1], -jnp.inf),
                        distribution[:, :-1] + signal[:, 1, None],
                    ),
                    axis=1,
                )
                return _reduce(jnp.stack((move, stay), axis=-1), mode)

            return jax.lax.cond(index == target, lambda: distribution, update), None

        counts, _ = jax.lax.scan(
            convolve, initial, (jnp.arange(size, dtype=jnp.int32), values)
        )
        return _normalize(
            jnp.stack(
                (
                    _reduce(counts + potential[:, :size], mode),
                    _reduce(counts + potential[:, 1:], mode),
                ),
                axis=-1,
            )
        )

    messages = jax.lax.map(outgoing, jnp.arange(size, dtype=jnp.int32))
    return tuple(messages)


__all__ = [
    "cardinality_factor_messages",
    "even_parity_factor_marginals_and_entropy",
    "even_parity_factor_messages",
    "even_parity_forest_decode",
    "even_parity_log_partition",
    "even_parity_single_message",
    "ising_factor_messages",
    "logical_factor_messages",
]
