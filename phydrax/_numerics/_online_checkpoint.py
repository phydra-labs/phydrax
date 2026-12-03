#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native unbounded online binomial checkpointing for differentiable while loops.

Implements two-phase online checkpointing in pure core JAX primitives:

* Phase 1 (Stumm & Walther 2010, Algorithm 1): optimal ``r <= 2`` online
  checkpointing up to ``u_2(c) - 1 = (c + 1)(c + 2) // 2 - 1``, permanently
  retaining step ``0`` in slot ``0``.
* Phase 2 (Wang, Moin & Iaccarino 2009): dynamic level-based eviction for
  unbounded step counts ``step >= u_2(c) - 1`` while keeping slot ``0`` fixed.
* Reverse pass: treeverse U-turn loop with overflow-safe binomial split
  placement, ``jax.vjp`` isolated strictly inside the U-turn branch, and
  trace-time perturbation/cotangent fixed points for exact symbolic zeros.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import operator
from collections.abc import Callable, Sequence
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_public_core
from jax.extend import core as jax_core

from .._strict import StrictModule
from ..typing import parse


CheckpointBudgetStrategy: TypeAlias = Literal["sqrt", "log2"]

_INT32_MAX: int = np.iinfo(np.int32).max


@final
class _StaticCarry(StrictModule):
    """Zero-leaf static PyTree carrier for trace-time metadata in VJP residuals."""

    value: Any = eqx.field(static=True)


@final
@dataclasses.dataclass(frozen=True, slots=True)
class _LeafIndex:
    """Sentinel locating one dynamic array leaf during buffer-mask selection."""

    index: int


def _validate_int_bound(value: int, name: str, /, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    bound = operator.index(value)
    if bound < minimum:
        qualifier = "nonnegative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}, got {bound}.")
    if bound > _INT32_MAX:
        raise ValueError(f"{name} must not exceed {_INT32_MAX}, got {bound}.")
    return bound


def resolve_checkpoint_count(
    max_steps: int | None,
    checkpoints: int | None,
    *,
    budget_strategy: CheckpointBudgetStrategy = "sqrt",
) -> int | None:
    """Resolve the checkpoint slot budget from ``max_steps`` and ``checkpoints``.

    Returns ``None`` only when both ``max_steps`` and ``checkpoints`` are
    ``None`` (unbounded primal/JVP-only execution). Returns ``0`` when
    ``max_steps == 0``. Explicit ``checkpoints`` are clamped to
    ``min(checkpoints, max_steps)`` when ``max_steps`` is bounded.
    """
    strategy = parse(budget_strategy, CheckpointBudgetStrategy, "budget_strategy")
    steps = (
        None
        if max_steps is None
        else _validate_int_bound(max_steps, "max_steps", minimum=0)
    )
    slots = (
        None
        if checkpoints is None
        else _validate_int_bound(checkpoints, "checkpoints", minimum=1)
    )
    if steps == 0:
        return 0
    if slots is not None:
        return slots if steps is None else min(slots, steps)
    if steps is None:
        return None
    match strategy:
        case "sqrt":
            if steps == 1:
                return 1
            return min(steps, math.floor(math.sqrt(2 * steps + 0.25) - 1.5) + 1)
        case "log2":
            return max(1, math.ceil(math.log2(steps)))
        case unreachable:
            assert_never(unreachable)


def write_once(buffer: Array, index: Array, value: Array, predicate: Array, /) -> Array:
    """Conditionally overwrite one slice along axis 0 without copying ``buffer``."""
    if buffer.ndim < 1:
        raise ValueError("write_once buffer must have at least one dimension.")
    current = jax.lax.dynamic_index_in_dim(buffer, index, axis=0, keepdims=False)
    updated = jnp.where(predicate, value, current)
    return jax.lax.dynamic_update_index_in_dim(buffer, updated, index, axis=0)


def unvmap_any(predicate: Array, /) -> Array:
    """Reduce a scalar boolean predicate across enclosing ``vmap`` axes."""
    return eqxi.unvmap_any(predicate)


def unvmap_all(predicate: Array, /) -> Array:
    """Conjunction of a scalar boolean predicate across enclosing ``vmap`` axes."""
    return eqxi.unvmap_all(predicate)


def _normalize_array_leaf(leaf: Any, /) -> Array:
    if isinstance(leaf, np.ndarray):
        return jnp.asarray(leaf)
    return leaf


def _validate_pred(pred: Any, /) -> Array:
    array = jnp.asarray(pred)
    if array.ndim != 0 or array.dtype != jnp.bool_:
        raise ValueError(
            "Loop cond_fun must return a scalar boolean array, "
            f"got shape {array.shape} and dtype {array.dtype}."
        )
    return array


def _require_matching_dynamic(expected: Any, actual: Any, label: str, /) -> None:
    expected_leaves, expected_def = jax.tree_util.tree_flatten(expected)
    actual_leaves, actual_def = jax.tree_util.tree_flatten(actual)
    if expected_def != actual_def or any(
        left.shape != right.shape or left.dtype != right.dtype
        for left, right in zip(expected_leaves, actual_leaves, strict=True)
    ):
        raise TypeError(
            f"Loop body must preserve the PyTree structure, shapes, and dtypes of {label}."
        )


def _require_matching_static(expected: Any, actual: Any, label: str, /) -> None:
    if expected != actual:
        raise TypeError(f"Loop body must preserve the static metadata of {label}.")


def _tree_where(predicate: Array, true_tree: Any, false_tree: Any, /) -> Any:
    return jax.tree.map(
        lambda t_leaf, f_leaf: jnp.where(predicate, t_leaf, f_leaf),
        true_tree,
        false_tree,
    )


def _unbatch_int_scalar(value: Array, /) -> Array:
    return eqxi.unvmap_max(value)


def _unbatch_int_vector(values: Array, /) -> Array:
    return jax.lax.scan(lambda _, elem: (None, eqxi.unvmap_max(elem)), None, values)[1]


def _allocate_checkpoints(state_dyn: Any, checkpoints: int, /) -> Any:
    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(
            jnp.expand_dims(leaf, axis=0), (checkpoints, *leaf.shape)
        ),
        state_dyn,
    )


def _write_checkpoint(
    checkpoints_buf: Any,
    residual_steps: Array,
    index: Array,
    state_dyn: Any,
    step: Array,
    save: Array,
    /,
) -> tuple[Any, Array]:
    next_buf = jax.tree.map(
        lambda buf, leaf: write_once(buf, index, leaf, save),
        checkpoints_buf,
        state_dyn,
    )
    next_steps = write_once(residual_steps, index, step, save)
    return next_buf, next_steps


def _read_checkpoint(checkpoints_buf: Any, index: Array, /) -> Any:
    return jax.tree.map(
        lambda buf: jax.lax.dynamic_index_in_dim(buf, index, axis=0, keepdims=False),
        checkpoints_buf,
    )


def _stumm_walther_step(
    block_start: Array, sw_slot: Array, checkpoints: int, /
) -> tuple[Array, Array, Array, Array]:
    """One Phase-1 (Stumm-Walther 2010 Alg. 1) slot decision."""
    c_arr = jnp.asarray(checkpoints, dtype=jnp.int32)
    last_slot = jnp.asarray(checkpoints - 1, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    save = sw_slot < c_arr
    write_slot = jnp.minimum(sw_slot, last_slot)
    next_block_start = jnp.where(save, block_start, block_start + one)
    next_sw_slot = jnp.where(save, sw_slot + one, next_block_start)
    return save, write_slot, next_block_start, next_sw_slot


def _wang_moin_step(
    residual_steps: Array,
    levels: Array,
    dispensable: Array,
    checkpoints: int,
    /,
) -> tuple[Array, Array, Array, Array]:
    """One Phase-2 (Wang-Moin-Iaccarino 2009) dynamic eviction for ``c >= 2``."""
    int_max = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    neg_one = jnp.asarray(-1, dtype=jnp.int32)

    any_disp = jnp.any(dispensable)
    disp_steps = jnp.where(dispensable, residual_steps, int_max)
    disp_idx = jnp.argmin(disp_steps).astype(jnp.int32)

    # levels[0] is permanently _INT32_MAX, so slot 0 is never minimum-level.
    min_level = jnp.min(levels)
    cand_steps = jnp.where(levels == min_level, residual_steps, neg_one)
    promote_idx = jnp.argmax(cand_steps).astype(jnp.int32)
    promote_level = min_level + one

    write_slot = jnp.where(any_disp, disp_idx, promote_idx)
    new_level = jnp.where(any_disp, zero, promote_level)
    next_levels = jax.lax.dynamic_update_index_in_dim(
        levels, new_level, write_slot, axis=0
    )

    disp_after_evict = jax.lax.dynamic_update_index_in_dim(
        dispensable, jnp.asarray(False, dtype=jnp.bool_), disp_idx, axis=0
    )
    slot_ids = jnp.arange(checkpoints, dtype=jnp.int32)
    promote_disp = (
        (slot_ids > zero) & (slot_ids != promote_idx) & (next_levels < promote_level)
    )
    next_disp = jnp.where(any_disp, disp_after_evict, promote_disp)
    return jnp.asarray(True, dtype=jnp.bool_), write_slot, next_levels, next_disp


def _safe_mul_div_le(
    b_cur: Array, num: Array, den: Array, limit: Array, /
) -> tuple[Array, Array]:
    """Overflow-safe ``int32`` evaluation of ``(b_cur * num // den >= limit, clamped)``."""
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    q = b_cur // den
    r = b_cur % den
    qn = num // den
    rn = num % den
    max_q = (limit - one) // num
    exceeds_q = q > max_q
    safe_q = jnp.where(exceeds_q, zero, q)
    term1 = safe_q * num
    max_r = (limit - one - term1) // jnp.maximum(qn, one)
    exceeds_r = (qn > zero) & (r > max_r)
    safe_r = jnp.where(exceeds_r, zero, r)
    rem_term = safe_r * qn + (safe_r * rn) // den
    exceeds = exceeds_q | exceeds_r | (term1 > limit - one - rem_term)
    value = jnp.where(exceeds, limit, term1 + rem_term)
    return exceeds, value


def _binomial_split_c2(seg_len: Array, /) -> Array:
    """Closed-form optimal treeverse split when ``free_slots == 1`` (``c_avail == 2``)."""
    one = jnp.asarray(1, dtype=jnp.int32)
    two = jnp.asarray(2, dtype=jnp.int32)
    t_est = jnp.floor(
        jnp.sqrt(
            jnp.asarray(2.0, dtype=jnp.float32) * seg_len.astype(jnp.float32)
            + jnp.asarray(0.25, dtype=jnp.float32)
        )
        - jnp.asarray(1.5, dtype=jnp.float32)
    ).astype(jnp.int32)
    t0 = jnp.maximum(t_est, one)

    def _tri_lt(t_val: Array, target: Array, /) -> Array:
        even_t1 = ((t_val + one) & one) == jnp.asarray(0, dtype=jnp.int32)
        half = jnp.where(even_t1, (t_val + one) // two, (t_val + two) // two)
        other = jnp.where(even_t1, t_val + two, t_val + one)
        return half < ((target - one) // other + one)

    t = jax.lax.while_loop(lambda v: _tri_lt(v, seg_len), lambda v: v + one, t0)
    t = jax.lax.while_loop(
        lambda v: (v > one) & (~_tri_lt(v - one, seg_len)), lambda v: v - one, t
    )
    even_t = (t & one) == jnp.asarray(0, dtype=jnp.int32)
    b_prev = jnp.where(even_t, (t // two) * (t + one), t * ((t + one) // two))
    offset = jnp.where(seg_len - b_prev >= t, b_prev, seg_len - t)
    return jnp.clip(offset, one, seg_len - one)


def _binomial_split(seg_len: Array, free_slots: Array, /) -> Array:
    """Optimal Griewank-Walther binomial checkpoint offset in ``[1, seg_len - 1]``."""
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    c_avail = free_slots + one

    def _compute_general(_unused: None) -> Array:
        def _cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
            _, _, _, b_cur, done = carry
            return (~done) & (b_cur < seg_len)

        def _body(
            carry: tuple[Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array]:
            t, _, b_prev, b_cur, _ = carry
            t_next = t + one
            exceeds, b_next = _safe_mul_div_le(b_cur, c_avail + t_next, t_next, seg_len)
            return t_next, b_prev, b_cur, b_next, exceeds

        _, b_pp, b_prev, _, _ = jax.lax.while_loop(
            _cond,
            _body,
            (zero, zero, zero, one, jnp.asarray(False, dtype=jnp.bool_)),
        )
        b_right_prev = b_prev - b_pp
        offset = jnp.where(
            seg_len - b_prev >= b_right_prev, b_prev, seg_len - b_right_prev
        )
        return jnp.clip(offset, one, seg_len - one)

    def _compute(_unused: None) -> Array:
        return jax.lax.cond(
            free_slots == one,
            lambda _ignored: _binomial_split_c2(seg_len),
            _compute_general,
            None,
        )

    return jax.lax.cond(
        (seg_len <= c_avail) | (free_slots <= zero),
        lambda _ignored: one,
        _compute,
        None,
    )


def _next_save_target(
    base_step: Array, step_grad: Array, top_idx: Array, checkpoints: int, /
) -> Array:
    """Next step index to push into a free checkpoint slot during recomputation."""
    int_max = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    two = jnp.asarray(2, dtype=jnp.int32)
    free_slots = jnp.asarray(checkpoints - 1, dtype=jnp.int32) - top_idx
    has_work = (base_step < step_grad) & (free_slots > zero)
    seg_len = jnp.where(has_work, step_grad - base_step, zero)
    need_split = has_work & (seg_len > two)
    return jax.lax.cond(
        need_split,
        lambda _: base_step + _binomial_split(seg_len, free_slots),
        lambda _: int_max,
        None,
    )


def _split_flat(
    tree: Any, mask: tuple[bool, ...], /
) -> tuple[tuple[Array, ...], tuple[Array, ...], jax.tree_util.PyTreeDef]:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    active = tuple(leaf for leaf, flag in zip(leaves, mask, strict=True) if flag)
    fixed = tuple(leaf for leaf, flag in zip(leaves, mask, strict=True) if not flag)
    return active, fixed, treedef


def _merge_flat(
    active: tuple[Array, ...],
    fixed: tuple[Array, ...],
    treedef: jax.tree_util.PyTreeDef,
    mask: tuple[bool, ...],
    /,
) -> Any:
    active_it = iter(active)
    fixed_it = iter(fixed)
    leaves = [next(active_it) if flag else next(fixed_it) for flag in mask]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def _restore_cotangent(
    grad_active: tuple[Array, ...],
    active_mask: tuple[bool, ...],
    keep_mask: tuple[bool, ...],
    treedef: jax.tree_util.PyTreeDef,
    /,
) -> Any:
    if treedef.num_leaves == 0:
        return None
    active_it = iter(grad_active)
    out_leaves: list[Any] = []
    for is_active, is_kept in zip(active_mask, keep_mask, strict=True):
        if is_active:
            grad_leaf = next(active_it)
            out_leaves.append(grad_leaf if is_kept else None)
        else:
            out_leaves.append(None)
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def _leaf_struct(leaf: Any, /) -> jax.ShapeDtypeStruct:
    if isinstance(leaf, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
    array = jnp.asarray(leaf)
    return jax.ShapeDtypeStruct(array.shape, array.dtype)


def _step_transition(
    cond_static: Any,
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    guard_buffers: bool,
    state_dyn: Any,
    buffers_dyn: Any,
    cond_dyn: Any,
    step_dyn: Any,
    /,
) -> tuple[Any, Any, Array]:
    state = eqx.combine(state_dyn, state_static)
    buffers = eqx.combine(buffers_dyn, buffers_static)
    cond_fn = eqx.combine(cond_dyn, cond_static)
    step_fn = eqx.combine(step_dyn, step_static)
    active = _validate_pred(
        cond_fn(
            eqx.combine(jax.lax.stop_gradient(state_dyn), state_static),
            eqx.combine(jax.lax.stop_gradient(buffers_dyn), buffers_static),
        )
    )
    cand_state, cand_buffers = step_fn(state, buffers, active)
    cand_state_dyn, _ = eqx.partition(cand_state, eqx.is_array)
    cand_buffers_dyn, _ = eqx.partition(cand_buffers, eqx.is_array)
    next_state_dyn = _tree_where(active, cand_state_dyn, state_dyn)
    next_buffers_dyn = (
        _tree_where(active, cand_buffers_dyn, buffers_dyn)
        if guard_buffers
        else cand_buffers_dyn
    )
    return next_state_dyn, next_buffers_dyn, active


_SUBJAXPR_PRIMITIVES = frozenset(
    {"pjit", "jit", "xla_call", "closed_call", "remat2", "shard_map"}
)


def _is_inexact_atom(atom: Any, /) -> bool:
    if isinstance(atom, jax_core.Literal):
        return False
    aval = getattr(atom, "aval", None)
    if not isinstance(aval, jax_public_core.ShapedArray):
        return False
    return bool(jax.dtypes.issubdtype(aval.dtype, jnp.inexact))


def _unwrap_jaxpr(candidate: Any, /) -> jax_core.Jaxpr | None:
    if isinstance(candidate, jax_core.ClosedJaxpr):
        return candidate.jaxpr
    if isinstance(candidate, jax_core.Jaxpr):
        return candidate
    return None


def _combine_masks(masks: Sequence[int], /) -> int:
    acc = 0
    for mask in masks:
        acc |= mask
    return acc


def _scan_counts(eqn: jax_core.JaxprEqn, /) -> tuple[int, int] | None:
    num_consts = eqn.params.get("num_consts")
    num_carry = eqn.params.get("num_carry")
    if isinstance(num_consts, int) and isinstance(num_carry, int):
        return num_consts, num_carry
    ft_in = eqn.params.get("ft_in")
    if (
        isinstance(ft_in, tuple)
        and len(ft_in) == 3
        and isinstance(ft_in[0], tuple)
        and isinstance(ft_in[1], tuple)
    ):
        return len(ft_in[0]), len(ft_in[1])
    return None


def _scan_out_masks(eqn: jax_core.JaxprEqn, in_masks: list[int], /) -> list[int]:
    sub_j = _unwrap_jaxpr(eqn.params.get("jaxpr"))
    counts = _scan_counts(eqn)
    if (
        sub_j is None
        or counts is None
        or len(sub_j.invars) != len(in_masks)
        or len(sub_j.outvars) != len(eqn.outvars)
    ):
        combined = _combine_masks(in_masks)
        return [combined] * len(eqn.outvars)
    n_consts, n_carry = counts
    if (
        n_consts < 0
        or n_carry < 0
        or n_consts + n_carry > len(in_masks)
        or n_carry > len(eqn.outvars)
    ):
        combined = _combine_masks(in_masks)
        return [combined] * len(eqn.outvars)
    c_masks = in_masks[:n_consts]
    carry_masks = list(in_masks[n_consts : n_consts + n_carry])
    xs_masks = in_masks[n_consts + n_carry :]
    zeros_const = [0] * len(sub_j.constvars)
    while True:
        body_out = _jaxpr_input_reachability(
            sub_j, c_masks + carry_masks + xs_masks, zeros_const
        )
        next_carry = [
            prev | cur for prev, cur in zip(carry_masks, body_out[:n_carry], strict=True)
        ]
        if next_carry == carry_masks:
            return carry_masks + body_out[n_carry:]
        carry_masks = next_carry


def _while_out_masks(eqn: jax_core.JaxprEqn, in_masks: list[int], /) -> list[int]:
    sub_j = _unwrap_jaxpr(eqn.params.get("body_jaxpr"))
    cond_nconsts = eqn.params.get("cond_nconsts")
    body_nconsts = eqn.params.get("body_nconsts")
    if (
        sub_j is None
        or not isinstance(cond_nconsts, int)
        or not isinstance(body_nconsts, int)
        or cond_nconsts < 0
        or body_nconsts < 0
        or cond_nconsts + body_nconsts > len(in_masks)
    ):
        combined = _combine_masks(in_masks)
        return [combined] * len(eqn.outvars)
    b_consts = in_masks[cond_nconsts : cond_nconsts + body_nconsts]
    carry_masks = list(in_masks[cond_nconsts + body_nconsts :])
    if (
        len(sub_j.invars) != len(b_consts) + len(carry_masks)
        or len(sub_j.outvars) != len(carry_masks)
        or len(eqn.outvars) != len(carry_masks)
    ):
        combined = _combine_masks(in_masks)
        return [combined] * len(eqn.outvars)
    zeros_const = [0] * len(sub_j.constvars)
    while True:
        body_out = _jaxpr_input_reachability(sub_j, b_consts + carry_masks, zeros_const)
        next_carry = [prev | cur for prev, cur in zip(carry_masks, body_out, strict=True)]
        if next_carry == carry_masks:
            return carry_masks
        carry_masks = next_carry


def _eqn_out_masks(eqn: jax_core.JaxprEqn, in_masks: list[int], /) -> list[int]:
    prim_name = eqn.primitive.name
    if prim_name == "stop_gradient":
        return [0] * len(eqn.outvars)
    if prim_name == "cond":
        branches = eqn.params.get("branches", ())
        branch_in = in_masks[1:]
        out_masks = [0] * len(eqn.outvars)
        for branch in branches:
            sub_j = _unwrap_jaxpr(branch)
            if (
                sub_j is None
                or len(sub_j.invars) != len(branch_in)
                or len(sub_j.outvars) != len(eqn.outvars)
            ):
                combined = _combine_masks(branch_in)
                return [combined] * len(eqn.outvars)
            br_out = _jaxpr_input_reachability(
                sub_j, branch_in, [0] * len(sub_j.constvars)
            )
            out_masks = [a | b for a, b in zip(out_masks, br_out, strict=True)]
        return out_masks
    if prim_name == "scan":
        return _scan_out_masks(eqn, in_masks)
    if prim_name == "while":
        return _while_out_masks(eqn, in_masks)
    if prim_name in _SUBJAXPR_PRIMITIVES:
        sub_j = _unwrap_jaxpr(eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr"))
        if (
            sub_j is not None
            and len(sub_j.invars) == len(in_masks)
            and len(sub_j.outvars) == len(eqn.outvars)
        ):
            return _jaxpr_input_reachability(sub_j, in_masks, [0] * len(sub_j.constvars))
    # Elementary ops and custom derivative primitives (custom_vjp_call,
    # custom_jvp_call, linear_solve) conservatively couple all inexact inputs to
    # all inexact outputs so custom rules (e.g., custom_root) never drop gradients.
    combined = _combine_masks(in_masks)
    return [combined] * len(eqn.outvars)


def _jaxpr_input_reachability(
    jaxpr: jax_core.Jaxpr,
    in_masks: Sequence[int],
    const_masks: Sequence[int],
    /,
) -> list[int]:
    env: dict[Any, int] = {}
    for var, mask in zip(jaxpr.invars, in_masks, strict=True):
        env[var] = mask if _is_inexact_atom(var) else 0
    for var, mask in zip(jaxpr.constvars, const_masks, strict=True):
        env[var] = mask if _is_inexact_atom(var) else 0
    for eqn in jaxpr.eqns:
        eqn_in = [
            0 if isinstance(atom, jax_core.Literal) else env.get(atom, 0)
            for atom in eqn.invars
        ]
        out_masks = _eqn_out_masks(eqn, eqn_in)
        for out_var, out_mask in zip(eqn.outvars, out_masks, strict=True):
            env[out_var] = out_mask if _is_inexact_atom(out_var) else 0
    return [
        0 if isinstance(atom, jax_core.Literal) else env.get(atom, 0)
        for atom in jaxpr.outvars
    ]


def _extract_step_dependency_masks(
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    state_structs: Any,
    buffers_structs: Any,
    step_structs: Any,
    guard_buffers: bool,
    /,
) -> tuple[int, ...]:
    """Compute exact static input->output bitmask dependencies for one loop step."""
    s_leaves = jax.tree_util.tree_leaves(state_structs)
    b_leaves = jax.tree_util.tree_leaves(buffers_structs)
    p_leaves = jax.tree_util.tree_leaves(step_structs)
    n_s, n_b, n_p = len(s_leaves), len(b_leaves), len(p_leaves)
    s_inexact = tuple(bool(jax.dtypes.issubdtype(a.dtype, jnp.inexact)) for a in s_leaves)
    b_inexact = tuple(bool(jax.dtypes.issubdtype(a.dtype, jnp.inexact)) for a in b_leaves)
    p_inexact = tuple(bool(jax.dtypes.issubdtype(a.dtype, jnp.inexact)) for a in p_leaves)

    in_masks = (
        [(1 << i) if s_inexact[i] else 0 for i in range(n_s)]
        + [(1 << (n_s + j)) if b_inexact[j] else 0 for j in range(n_b)]
        + [0]
    )
    const_masks = [(1 << (n_s + n_b + k)) if p_inexact[k] else 0 for k in range(n_p)]

    raw_closed = getattr(step_static, "jaxpr", None)
    step_jaxpr = _unwrap_jaxpr(raw_closed)
    if (
        step_jaxpr is not None
        and len(step_jaxpr.constvars) == n_p
        and len(step_jaxpr.invars) == n_s + n_b + 1
        and len(step_jaxpr.outvars) == n_s + n_b
    ):
        raw_out = _jaxpr_input_reachability(step_jaxpr, in_masks, const_masks)
    else:
        # _TrivialClosureConvert (zero closed-over arrays): trace step body once.
        def _flat_step(s_d: Any, b_d: Any, p_d: Any, active: Array) -> tuple[Any, Any]:
            step_fn = eqx.combine(p_d, step_static)
            cand_s, cand_b = step_fn(
                eqx.combine(s_d, state_static),
                eqx.combine(b_d, buffers_static),
                active,
            )
            cand_s_dyn, _ = eqx.partition(cand_s, eqx.is_array)
            cand_b_dyn, _ = eqx.partition(cand_b, eqx.is_array)
            return cand_s_dyn, cand_b_dyn

        closed = jax.make_jaxpr(_flat_step)(
            state_structs,
            buffers_structs,
            step_structs,
            jax.ShapeDtypeStruct((), jnp.bool_),
        )
        flat_in_masks = (
            [(1 << i) if s_inexact[i] else 0 for i in range(n_s)]
            + [(1 << (n_s + j)) if b_inexact[j] else 0 for j in range(n_b)]
            + const_masks
            + [0]
        )
        raw_out = _jaxpr_input_reachability(
            closed.jaxpr, flat_in_masks, [0] * len(closed.jaxpr.constvars)
        )

    deps: list[int] = []
    for i in range(n_s):
        deps.append((raw_out[i] | (1 << i)) if s_inexact[i] else 0)
    for j in range(n_b):
        out_idx = n_s + j
        stay_bit = (1 << out_idx) if guard_buffers else 0
        deps.append((raw_out[out_idx] | stay_bit) if b_inexact[j] else 0)
    return tuple(deps)


def _pack_masks(*groups: tuple[bool, ...]) -> int:
    bits = 0
    offset = 0
    for group in groups:
        for flag in group:
            if flag:
                bits |= 1 << offset
            offset += 1
    return bits


def _unpack_mask(bits: int, offset: int, count: int, /) -> tuple[bool, ...]:
    return tuple(bool((bits >> (offset + i)) & 1) for i in range(count))


def _perturbation_fixed_point_from_deps(
    deps: tuple[int, ...],
    init_state_pert: tuple[bool, ...],
    init_buffers_pert: tuple[bool, ...],
    step_pert: tuple[bool, ...],
    /,
) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    n_s = len(init_state_pert)
    n_b = len(init_buffers_pert)
    active = _pack_masks(init_state_pert, init_buffers_pert, step_pert)
    if active == 0:
        return init_state_pert, init_buffers_pert
    while True:
        next_active = active
        for out_idx, dep_mask in enumerate(deps):
            if dep_mask & active:
                next_active |= 1 << out_idx
        if next_active == active:
            break
        active = next_active
    return _unpack_mask(active, 0, n_s), _unpack_mask(active, n_s, n_b)


def _cotangent_fixed_point_from_deps(
    deps: tuple[int, ...],
    diff_masks: tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]],
    init_ct_active: tuple[tuple[bool, ...], tuple[bool, ...]],
    /,
) -> tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
    s_diff, b_diff, p_diff = diff_masks
    n_s, n_b, n_p = len(s_diff), len(b_diff), len(p_diff)
    cur_out = _pack_masks(init_ct_active[0], init_ct_active[1])
    if cur_out == 0:
        return init_ct_active[0], init_ct_active[1], tuple(False for _ in p_diff)
    diff_bits = _pack_masks(s_diff, b_diff, p_diff)
    out_range_mask = (1 << (n_s + n_b)) - 1
    all_ct = cur_out
    while True:
        in_bits = 0
        for out_idx, dep_mask in enumerate(deps):
            if (cur_out >> out_idx) & 1:
                in_bits |= dep_mask & diff_bits
        all_ct |= in_bits
        next_out = cur_out | (in_bits & out_range_mask)
        if next_out == cur_out:
            break
        cur_out = next_out
    return (
        _unpack_mask(all_ct, 0, n_s),
        _unpack_mask(all_ct, n_s, n_b),
        _unpack_mask(all_ct, n_s + n_b, n_p),
    )


def _cast_checkpoint_state(
    state_dyn: Any,
    state_static: Any,
    checkpoint_cast: Callable[[Any], Any] | None,
    /,
) -> tuple[Any, Any]:
    if checkpoint_cast is None:
        return state_dyn, state_static
    casted = checkpoint_cast(eqx.combine(state_dyn, state_static))
    casted_dyn, casted_static = eqx.partition(casted, eqx.is_array)
    return jax.tree.map(_normalize_array_leaf, casted_dyn), casted_static


def _restore_checkpoint_state(
    ckpt_dyn: Any,
    ckpt_static: Any,
    state_structs: Any,
    state_static: Any,
    checkpoint_restore: Callable[[Any], Any] | None,
    /,
) -> Any:
    if checkpoint_restore is not None:
        restored = checkpoint_restore(eqx.combine(ckpt_dyn, ckpt_static))
        restored_dyn, restored_static = eqx.partition(restored, eqx.is_array)
        restored_dyn = jax.tree.map(_normalize_array_leaf, restored_dyn)
        _require_matching_static(state_static, restored_static, "checkpoint_restore")
        _require_matching_dynamic(state_structs, restored_dyn, "checkpoint_restore")
        return restored_dyn
    ckpt_leaves, ckpt_def = jax.tree_util.tree_flatten(ckpt_dyn)
    ref_leaves, ref_def = jax.tree_util.tree_flatten(state_structs)
    if ckpt_def != ref_def or any(
        left.shape != right.shape
        for left, right in zip(ckpt_leaves, ref_leaves, strict=True)
    ):
        raise TypeError(
            "checkpoint_cast altered state structure or shapes; provide checkpoint_restore."
        )
    if all(
        left.dtype == right.dtype
        for left, right in zip(ckpt_leaves, ref_leaves, strict=True)
    ):
        return ckpt_dyn
    return jax.tree_util.tree_unflatten(
        ref_def,
        [
            leaf.astype(ref.dtype)
            for leaf, ref in zip(ckpt_leaves, ref_leaves, strict=True)
        ],
    )


def _run_primal_loop(
    cond_static: Any,
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    max_steps: int | None,
    guard_buffers: bool,
    state_dyn: Any,
    buffers_dyn: Any,
    cond_dyn: Any,
    step_dyn: Any,
    /,
) -> tuple[Any, Any]:
    cond_fn = eqx.combine(cond_dyn, cond_static)
    step_fn = eqx.combine(step_dyn, step_static)

    def _active(cur_state_dyn: Any, cur_buffers_dyn: Any, /) -> Array:
        state = eqx.combine(cur_state_dyn, state_static)
        buffers = eqx.combine(cur_buffers_dyn, buffers_static)
        return _validate_pred(cond_fn(state, buffers))

    def _advance(cur_state_dyn: Any, cur_buffers_dyn: Any, /) -> tuple[Any, Any]:
        active = _active(cur_state_dyn, cur_buffers_dyn)
        state = eqx.combine(cur_state_dyn, state_static)
        buffers = eqx.combine(cur_buffers_dyn, buffers_static)
        cand_state, cand_buffers = step_fn(state, buffers, active)
        cand_state_dyn, _ = eqx.partition(cand_state, eqx.is_array)
        cand_buffers_dyn, _ = eqx.partition(cand_buffers, eqx.is_array)
        next_state_dyn = _tree_where(active, cand_state_dyn, cur_state_dyn)
        next_buffers_dyn = (
            _tree_where(active, cand_buffers_dyn, cur_buffers_dyn)
            if guard_buffers
            else cand_buffers_dyn
        )
        return next_state_dyn, next_buffers_dyn

    if max_steps is None:
        return jax.lax.while_loop(
            lambda carry: eqxi.unvmap_any(_active(carry[0], carry[1])),
            lambda carry: _advance(carry[0], carry[1]),
            (state_dyn, buffers_dyn),
        )

    limit = jnp.asarray(max_steps, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    def _bounded_cond(carry: tuple[Array, Any, Any]) -> Array:
        step, cur_s, cur_b = carry
        return (step < limit) & eqxi.unvmap_any(_active(cur_s, cur_b))

    def _bounded_body(carry: tuple[Array, Any, Any]) -> tuple[Array, Any, Any]:
        step, cur_s, cur_b = carry
        next_s, next_b = _advance(cur_s, cur_b)
        return step + one, next_s, next_b

    _, final_s, final_b = jax.lax.while_loop(
        _bounded_cond,
        _bounded_body,
        (jnp.asarray(0, dtype=jnp.int32), state_dyn, buffers_dyn),
    )
    return final_s, final_b


def _run_online_forward_fast(
    step_once: Callable[[Any, Any], tuple[Any, Any]],
    active_pred: Callable[[Any, Any], Array],
    cast_ckpt: Callable[[Any], Any],
    state_dyn: Any,
    buffers_dyn: Any,
    max_steps: int,
    /,
) -> tuple[Any, Any, Any, Array, Array]:
    limit = jnp.asarray(max_steps, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    checkpoints_buf = _allocate_checkpoints(cast_ckpt(state_dyn), max_steps)
    residual_steps = jnp.full((max_steps,), _INT32_MAX, dtype=jnp.int32)

    def _cond(carry: tuple[Array, Any, Any, Any, Array]) -> Array:
        step, cur_s, cur_b, _, _ = carry
        return (step < limit) & eqxi.unvmap_any(active_pred(cur_s, cur_b))

    def _body(
        carry: tuple[Array, Any, Any, Any, Array],
    ) -> tuple[Array, Any, Any, Any, Array]:
        step, cur_s, cur_b, ckpts, res_steps = carry
        next_ckpts, next_res_steps = _write_checkpoint(
            ckpts,
            res_steps,
            step,
            cast_ckpt(cur_s),
            step,
            jnp.asarray(True, dtype=jnp.bool_),
        )
        next_s, next_b = step_once(cur_s, cur_b)
        return step + one, next_s, next_b, next_ckpts, next_res_steps

    num_steps, final_s, final_b, final_ckpts, final_res = jax.lax.while_loop(
        _cond, _body, (zero, state_dyn, buffers_dyn, checkpoints_buf, residual_steps)
    )
    return final_s, final_b, final_ckpts, final_res, num_steps


def _run_online_forward_single_slot(
    step_once: Callable[[Any, Any], tuple[Any, Any]],
    active_pred: Callable[[Any, Any], Array],
    cast_ckpt: Callable[[Any], Any],
    state_dyn: Any,
    buffers_dyn: Any,
    max_steps: int | None,
    /,
) -> tuple[Any, Any, Any, Array, Array]:
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    checkpoints_buf = _allocate_checkpoints(cast_ckpt(state_dyn), 1)
    residual_steps = jnp.full((1,), _INT32_MAX, dtype=jnp.int32)
    limit = None if max_steps is None else jnp.asarray(max_steps, dtype=jnp.int32)

    def _cond(carry: tuple[Array, Any, Any, Any, Array]) -> Array:
        step, cur_s, cur_b, _, _ = carry
        keep_going = eqxi.unvmap_any(active_pred(cur_s, cur_b))
        return keep_going if limit is None else (step < limit) & keep_going

    def _body(
        carry: tuple[Array, Any, Any, Any, Array],
    ) -> tuple[Array, Any, Any, Any, Array]:
        step, cur_s, cur_b, ckpts, res_steps = carry
        save = step == zero
        next_ckpts, next_res_steps = _write_checkpoint(
            ckpts, res_steps, zero, cast_ckpt(cur_s), step, save
        )
        next_s, next_b = step_once(cur_s, cur_b)
        return step + one, next_s, next_b, next_ckpts, next_res_steps

    num_steps, final_s, final_b, final_ckpts, final_res = jax.lax.while_loop(
        _cond, _body, (zero, state_dyn, buffers_dyn, checkpoints_buf, residual_steps)
    )
    return final_s, final_b, final_ckpts, final_res, num_steps


def _sort_checkpoints(
    checkpoints_buf: Any, residual_steps: Array, /
) -> tuple[Any, Array]:
    unbatched_res = _unbatch_int_vector(residual_steps)
    order = jnp.argsort(unbatched_res)
    sorted_res = unbatched_res[order]
    sorted_ckpts = jax.tree.map(lambda buf: buf[order], checkpoints_buf)
    return sorted_ckpts, sorted_res


def _run_online_forward_sw_only(
    step_once: Callable[[Any, Any], tuple[Any, Any]],
    active_pred: Callable[[Any, Any], Array],
    cast_ckpt: Callable[[Any], Any],
    state_dyn: Any,
    buffers_dyn: Any,
    max_steps: int,
    checkpoints: int,
    /,
) -> tuple[Any, Any, Any, Array, Array]:
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    limit = jnp.asarray(max_steps, dtype=jnp.int32)
    checkpoints_buf = _allocate_checkpoints(cast_ckpt(state_dyn), checkpoints)
    residual_steps = jnp.full((checkpoints,), _INT32_MAX, dtype=jnp.int32)

    def _sw_cond(carry: tuple[Array, Any, Any, Any, Array, Array, Array]) -> Array:
        step, cur_s, cur_b, _, _, _, _ = carry
        return (step < limit) & eqxi.unvmap_any(active_pred(cur_s, cur_b))

    def _sw_body(
        carry: tuple[Array, Any, Any, Any, Array, Array, Array],
    ) -> tuple[Array, Any, Any, Any, Array, Array, Array]:
        step, cur_s, cur_b, ckpts, res_steps, blk_start, sw_slot = carry
        save, write_slot, next_blk, next_slot = _stumm_walther_step(
            blk_start, sw_slot, checkpoints
        )
        next_ckpts, next_res = _write_checkpoint(
            ckpts, res_steps, write_slot, cast_ckpt(cur_s), step, save
        )
        next_s, next_b = step_once(cur_s, cur_b)
        return step + one, next_s, next_b, next_ckpts, next_res, next_blk, next_slot

    num_steps, final_s, final_b, final_ckpts, final_res, _, _ = jax.lax.while_loop(
        _sw_cond,
        _sw_body,
        (zero, state_dyn, buffers_dyn, checkpoints_buf, residual_steps, zero, zero),
    )
    sorted_ckpts, sorted_res = _sort_checkpoints(final_ckpts, final_res)
    return final_s, final_b, sorted_ckpts, sorted_res, num_steps


def _run_online_forward_sw_wm(
    step_once: Callable[[Any, Any], tuple[Any, Any]],
    active_pred: Callable[[Any, Any], Array],
    cast_ckpt: Callable[[Any], Any],
    state_dyn: Any,
    buffers_dyn: Any,
    max_steps: int | None,
    checkpoints: int,
    u2_minus_1: int,
    /,
) -> tuple[Any, Any, Any, Array, Array]:
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)
    u2_arr = jnp.asarray(u2_minus_1, dtype=jnp.int32)
    limit = None if max_steps is None else jnp.asarray(max_steps, dtype=jnp.int32)
    checkpoints_buf = _allocate_checkpoints(cast_ckpt(state_dyn), checkpoints)
    residual_steps = jnp.full((checkpoints,), _INT32_MAX, dtype=jnp.int32)
    init_levels = jnp.concatenate(
        (
            jnp.asarray([_INT32_MAX], dtype=jnp.int32),
            jnp.ones((checkpoints - 1,), dtype=jnp.int32),
        )
    )
    init_disp = jnp.zeros((checkpoints,), dtype=jnp.bool_)

    def _full_cond(
        carry: tuple[Array, Any, Any, Any, Array, Array, Array, Array, Array],
    ) -> Array:
        step, cur_s, cur_b, _, _, _, _, _, _ = carry
        keep_going = eqxi.unvmap_any(active_pred(cur_s, cur_b))
        return keep_going if limit is None else (step < limit) & keep_going

    def _full_body(
        carry: tuple[Array, Any, Any, Any, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Any, Any, Any, Array, Array, Array, Array, Array]:
        step, cur_s, cur_b, ckpts, res_steps, blk_start, sw_slot, levels, disp = carry

        def _phase1(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
            save, slot, next_blk, next_slot = _stumm_walther_step(
                blk_start, sw_slot, checkpoints
            )
            return save, slot, next_blk, next_slot, levels, disp

        def _phase2(_: None) -> tuple[Array, Array, Array, Array, Array, Array]:
            save, slot, next_lvls, next_disp = _wang_moin_step(
                res_steps, levels, disp, checkpoints
            )
            return save, slot, blk_start, sw_slot, next_lvls, next_disp

        save, write_slot, next_blk, next_slot, next_lvls, next_disp = jax.lax.cond(
            step < u2_arr, _phase1, _phase2, None
        )
        next_ckpts, next_res = _write_checkpoint(
            ckpts, res_steps, write_slot, cast_ckpt(cur_s), step, save
        )
        next_s, next_b = step_once(cur_s, cur_b)
        return (
            step + one,
            next_s,
            next_b,
            next_ckpts,
            next_res,
            next_blk,
            next_slot,
            next_lvls,
            next_disp,
        )

    num_steps, final_s, final_b, final_ckpts, final_res, _, _, _, _ = jax.lax.while_loop(
        _full_cond,
        _full_body,
        (
            zero,
            state_dyn,
            buffers_dyn,
            checkpoints_buf,
            residual_steps,
            zero,
            zero,
            init_levels,
            init_disp,
        ),
    )
    sorted_ckpts, sorted_res = _sort_checkpoints(final_ckpts, final_res)
    return final_s, final_b, sorted_ckpts, sorted_res, num_steps


def _run_online_forward_binomial(
    step_once: Callable[[Any, Any], tuple[Any, Any]],
    active_pred: Callable[[Any, Any], Array],
    cast_ckpt: Callable[[Any], Any],
    state_dyn: Any,
    buffers_dyn: Any,
    max_steps: int | None,
    checkpoints: int,
    /,
) -> tuple[Any, Any, Any, Array, Array]:
    u2_minus_1 = min(((checkpoints + 1) * (checkpoints + 2)) // 2 - 1, _INT32_MAX)
    if max_steps is not None and max_steps <= u2_minus_1:
        return _run_online_forward_sw_only(
            step_once,
            active_pred,
            cast_ckpt,
            state_dyn,
            buffers_dyn,
            max_steps,
            checkpoints,
        )
    return _run_online_forward_sw_wm(
        step_once,
        active_pred,
        cast_ckpt,
        state_dyn,
        buffers_dyn,
        max_steps,
        checkpoints,
        u2_minus_1,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8))
def _checkpointed_loop_vjp(
    cond_static: Any,
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    max_steps: int | None,
    checkpoints: int,
    guard_buffers: bool,
    checkpoint_cast: Callable[[Any], Any] | None,
    checkpoint_restore: Callable[[Any], Any] | None,
    state_dyn: Any,
    buffers_dyn: Any,
    cond_dyn: Any,
    step_dyn: Any,
) -> tuple[Any, Any]:
    del checkpoint_cast, checkpoint_restore
    return _run_primal_loop(
        cond_static,
        step_static,
        state_static,
        buffers_static,
        max_steps,
        guard_buffers,
        state_dyn,
        buffers_dyn,
        cond_dyn,
        step_dyn,
    )


def _checkpointed_loop_fwd(
    cond_static: Any,
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    max_steps: int | None,
    checkpoints: int,
    guard_buffers: bool,
    checkpoint_cast: Callable[[Any], Any] | None,
    checkpoint_restore: Callable[[Any], Any] | None,
    state_primal: Any,
    buffers_primal: Any,
    cond_primal: Any,
    step_primal: Any,
) -> tuple[tuple[Any, Any], tuple[Any, ...]]:
    del checkpoint_restore
    state_dyn = jax.tree.map(lambda p: p.value, state_primal)
    buffers_dyn = jax.tree.map(lambda p: p.value, buffers_primal)
    cond_dyn = jax.tree.map(lambda p: p.value, cond_primal)
    step_dyn = jax.tree.map(lambda p: p.value, step_primal)

    init_state_pert = tuple(
        bool(p.perturbed) and bool(jax.dtypes.issubdtype(p.value.dtype, jnp.inexact))
        for p in jax.tree_util.tree_leaves(state_primal)
    )
    init_buffers_pert = tuple(
        bool(p.perturbed) and bool(jax.dtypes.issubdtype(p.value.dtype, jnp.inexact))
        for p in jax.tree_util.tree_leaves(buffers_primal)
    )
    step_pert = tuple(
        bool(p.perturbed) and bool(jax.dtypes.issubdtype(p.value.dtype, jnp.inexact))
        for p in jax.tree_util.tree_leaves(step_primal)
    )

    state_structs = jax.tree.map(_leaf_struct, state_dyn)
    buffers_structs = jax.tree.map(_leaf_struct, buffers_dyn)
    step_structs = jax.tree.map(_leaf_struct, step_dyn)
    step_deps = _extract_step_dependency_masks(
        step_static,
        state_static,
        buffers_static,
        state_structs,
        buffers_structs,
        step_structs,
        guard_buffers,
    )
    state_loop_pert, buffers_loop_pert = _perturbation_fixed_point_from_deps(
        step_deps, init_state_pert, init_buffers_pert, step_pert
    )

    _, ckpt_static = _cast_checkpoint_state(state_dyn, state_static, checkpoint_cast)

    def _cast_ckpt(cur_s: Any) -> Any:
        cast_dyn, _ = _cast_checkpoint_state(cur_s, state_static, checkpoint_cast)
        return cast_dyn

    def _step_fn(s_d: Any, b_d: Any, c_d: Any, p_d: Any) -> tuple[Any, Any, Array]:
        return _step_transition(
            cond_static,
            step_static,
            state_static,
            buffers_static,
            guard_buffers,
            s_d,
            b_d,
            c_d,
            p_d,
        )

    cond_fn = eqx.combine(cond_dyn, cond_static)

    def _active_pred(cur_s: Any, cur_b: Any) -> Array:
        return _validate_pred(
            cond_fn(eqx.combine(cur_s, state_static), eqx.combine(cur_b, buffers_static))
        )

    def _step_once(cur_s: Any, cur_b: Any) -> tuple[Any, Any]:
        next_s, next_b, _ = _step_fn(cur_s, cur_b, cond_dyn, step_dyn)
        return next_s, next_b

    if max_steps is not None and checkpoints == max_steps:
        final_s, final_b, ckpts, res_steps, num_steps = _run_online_forward_fast(
            _step_once, _active_pred, _cast_ckpt, state_dyn, buffers_dyn, max_steps
        )
    elif checkpoints == 1:
        final_s, final_b, ckpts, res_steps, num_steps = _run_online_forward_single_slot(
            _step_once, _active_pred, _cast_ckpt, state_dyn, buffers_dyn, max_steps
        )
    else:
        final_s, final_b, ckpts, res_steps, num_steps = _run_online_forward_binomial(
            _step_once,
            _active_pred,
            _cast_ckpt,
            state_dyn,
            buffers_dyn,
            max_steps,
            checkpoints,
        )

    pert_meta = _StaticCarry(
        (
            state_loop_pert,
            buffers_loop_pert,
            step_pert,
            init_state_pert,
            init_buffers_pert,
            step_deps,
            state_structs,
            ckpt_static,
        )
    )
    residuals = (
        ckpts,
        final_b,
        res_steps,
        num_steps,
        cond_dyn,
        step_dyn,
        pert_meta,
    )
    return (final_s, final_b), residuals


def _materialize_active_cotangents(
    ct_tree: Any, active_mask: tuple[bool, ...], /
) -> tuple[Array, ...]:
    sz = jax.custom_derivatives.SymbolicZero
    leaves = jax.tree_util.tree_leaves(ct_tree)
    result: list[Array] = []
    for leaf, active in zip(leaves, active_mask, strict=True):
        if active:
            if isinstance(leaf, sz):
                result.append(jnp.zeros(leaf.aval.shape, dtype=leaf.aval.dtype))
            else:
                result.append(leaf)
    return tuple(result)


def _treeverse_u_turn(
    carry: tuple[Any, ...],
    step_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any, Array]],
    restore_ckpt: Callable[[Any], Any],
    final_buffers_dyn: Any,
    cond_dyn: Any,
    step_dyn: Any,
    ct_masks: tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]],
    treedefs: tuple[
        jax.tree_util.PyTreeDef, jax.tree_util.PyTreeDef, jax.tree_util.PyTreeDef
    ],
    checkpoints: int,
    /,
) -> tuple[Any, ...]:
    _, val_dyn, step_grad, grad_s, grad_b, grad_p, ckpts, res_steps, top_idx, _ = carry
    state_ct_active, buffers_ct_active, step_ct_active = ct_masks
    state_def, buffers_def, step_def = treedefs

    s_act, s_fix, _ = _split_flat(val_dyn, state_ct_active)
    b_act, b_fix, _ = _split_flat(final_buffers_dyn, buffers_ct_active)
    p_act, p_fix, _ = _split_flat(step_dyn, step_ct_active)

    def _vjp_target(
        diff_args: tuple[tuple[Array, ...], tuple[Array, ...], tuple[Array, ...]],
    ) -> tuple[tuple[tuple[Array, ...], tuple[Array, ...]], Array]:
        d_s, d_b, d_p = diff_args
        s_val = _merge_flat(d_s, s_fix, state_def, state_ct_active)
        b_val = _merge_flat(d_b, b_fix, buffers_def, buffers_ct_active)
        p_val = _merge_flat(d_p, p_fix, step_def, step_ct_active)
        next_s, next_b, active = step_fn(s_val, b_val, cond_dyn, p_val)
        next_s_act, _, _ = _split_flat(next_s, state_ct_active)
        next_b_act, _, _ = _split_flat(next_b, buffers_ct_active)
        return (next_s_act, next_b_act), active

    _, vjp_fun, active = jax.vjp(_vjp_target, (s_act, b_act, p_act), has_aux=True)
    ((new_grad_s, new_grad_b, d_p),) = vjp_fun((grad_s, grad_b))
    # A stopped lane is the identity. Mask after the pullback, since a zero
    # cotangent can still produce NaNs at a singular derivative in the step.
    new_grad_s = _tree_where(active, new_grad_s, grad_s)
    new_grad_b = _tree_where(active, new_grad_b, grad_b)
    new_grad_p = tuple(
        jnp.where(active, acc + delta, acc)
        for acc, delta in zip(grad_p, d_p, strict=True)
    )

    int_max = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    new_step_grad = step_grad - one
    top_step = jax.lax.dynamic_index_in_dim(res_steps, top_idx, axis=0, keepdims=False)
    # Overflow-safe comparison against step_grad - 1 when top_step may be _INT32_MAX.
    evict = top_step == new_step_grad
    new_res_steps = write_once(res_steps, top_idx, int_max, evict)
    new_top_idx = jnp.where(evict, jnp.maximum(top_idx - one, zero), top_idx)
    new_step_val = jax.lax.dynamic_index_in_dim(
        new_res_steps, new_top_idx, axis=0, keepdims=False
    )
    new_val_dyn = restore_ckpt(_read_checkpoint(ckpts, new_top_idx))
    new_next_save = (
        _next_save_target(new_step_val, new_step_grad, new_top_idx, checkpoints)
        if checkpoints > 1
        else int_max
    )
    return (
        new_step_val,
        new_val_dyn,
        new_step_grad,
        new_grad_s,
        new_grad_b,
        new_grad_p,
        ckpts,
        new_res_steps,
        new_top_idx,
        new_next_save,
    )


def _treeverse_recompute_fwd(
    carry: tuple[Any, ...],
    step_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any, Array]],
    cast_ckpt: Callable[[Any], Any],
    final_buffers_dyn: Any,
    cond_dyn: Any,
    step_dyn: Any,
    checkpoints: int,
    /,
) -> tuple[Any, ...]:
    (
        step_val,
        val_dyn,
        step_grad,
        grad_s,
        grad_b,
        grad_p,
        ckpts,
        res_steps,
        top_idx,
        next_save,
    ) = carry
    one = jnp.asarray(1, dtype=jnp.int32)
    next_val_dyn, _, _ = step_fn(val_dyn, final_buffers_dyn, cond_dyn, step_dyn)
    next_step_val = step_val + one
    if checkpoints > 1:
        last_slot = jnp.asarray(checkpoints - 1, dtype=jnp.int32)
        should_save = (next_step_val == next_save) & (top_idx < last_slot)
        push_idx = jnp.minimum(top_idx + one, last_slot)
        new_ckpts, new_res_steps = _write_checkpoint(
            ckpts,
            res_steps,
            push_idx,
            cast_ckpt(next_val_dyn),
            next_step_val,
            should_save,
        )
        new_top_idx = jnp.where(should_save, push_idx, top_idx)
        new_next_save = jax.lax.cond(
            should_save,
            lambda _: _next_save_target(
                next_step_val, step_grad, new_top_idx, checkpoints
            ),
            lambda _: next_save,
            None,
        )
    else:
        new_ckpts, new_res_steps, new_top_idx, new_next_save = (
            ckpts,
            res_steps,
            top_idx,
            next_save,
        )
    return (
        next_step_val,
        next_val_dyn,
        step_grad,
        grad_s,
        grad_b,
        grad_p,
        new_ckpts,
        new_res_steps,
        new_top_idx,
        new_next_save,
    )


def _run_treeverse_backward(
    step_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any, Array]],
    cast_ckpt: Callable[[Any], Any],
    restore_ckpt: Callable[[Any], Any],
    checkpoints_buf: Any,
    final_buffers_dyn: Any,
    residual_steps: Array,
    num_steps: Array,
    cond_dyn: Any,
    step_dyn: Any,
    init_grads: tuple[tuple[Array, ...], tuple[Array, ...], tuple[Array, ...]],
    ct_masks: tuple[tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]],
    treedefs: tuple[
        jax.tree_util.PyTreeDef, jax.tree_util.PyTreeDef, jax.tree_util.PyTreeDef
    ],
    checkpoints: int,
    /,
) -> tuple[tuple[Array, ...], tuple[Array, ...], tuple[Array, ...]]:
    int_max = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    one = jnp.asarray(1, dtype=jnp.int32)

    valid_count = jnp.sum(residual_steps < int_max, dtype=jnp.int32)
    init_top_idx = jnp.maximum(valid_count - one, zero)
    init_step_val = jax.lax.dynamic_index_in_dim(
        residual_steps, init_top_idx, axis=0, keepdims=False
    )
    init_val_dyn = restore_ckpt(_read_checkpoint(checkpoints_buf, init_top_idx))
    init_next_save = (
        _next_save_target(init_step_val, num_steps, init_top_idx, checkpoints)
        if checkpoints > 1
        else int_max
    )
    init_grad_s, init_grad_b, init_grad_p = init_grads

    def _u_turn_branch(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        return _treeverse_u_turn(
            carry,
            step_fn,
            restore_ckpt,
            final_buffers_dyn,
            cond_dyn,
            step_dyn,
            ct_masks,
            treedefs,
            checkpoints,
        )

    def _recompute_branch(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        return _treeverse_recompute_fwd(
            carry, step_fn, cast_ckpt, final_buffers_dyn, cond_dyn, step_dyn, checkpoints
        )

    def _bwd_body(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        perform_u_turn = carry[0] == (carry[2] - one)
        return jax.lax.cond(perform_u_turn, _u_turn_branch, _recompute_branch, carry)

    final_carry = jax.lax.while_loop(
        lambda carry: carry[2] > zero,
        _bwd_body,
        (
            init_step_val,
            init_val_dyn,
            num_steps,
            init_grad_s,
            init_grad_b,
            init_grad_p,
            checkpoints_buf,
            residual_steps,
            init_top_idx,
            init_next_save,
        ),
    )
    return final_carry[3], final_carry[4], final_carry[5]


def _checkpointed_loop_bwd(
    cond_static: Any,
    step_static: Any,
    state_static: Any,
    buffers_static: Any,
    max_steps: int | None,
    checkpoints: int,
    guard_buffers: bool,
    checkpoint_cast: Callable[[Any], Any] | None,
    checkpoint_restore: Callable[[Any], Any] | None,
    residuals: tuple[Any, ...],
    ct_out: tuple[Any, Any],
) -> tuple[Any, Any, None, Any]:
    del max_steps
    (
        checkpoints_buf,
        final_buffers_dyn,
        residual_steps_raw,
        num_steps_raw,
        cond_dyn,
        step_dyn,
        pert_meta,
    ) = residuals
    (
        state_loop_pert,
        buffers_loop_pert,
        step_pert,
        init_state_pert,
        init_buffers_pert,
        step_deps,
        state_structs,
        ckpt_static,
    ) = pert_meta.value
    ct_state_out, ct_buffers_out = ct_out

    sz = jax.custom_derivatives.SymbolicZero
    init_ct_s_active = tuple(
        (not isinstance(leaf, sz)) and pert
        for leaf, pert in zip(
            jax.tree_util.tree_leaves(ct_state_out), state_loop_pert, strict=True
        )
    )
    init_ct_b_active = tuple(
        (not isinstance(leaf, sz)) and pert
        for leaf, pert in zip(
            jax.tree_util.tree_leaves(ct_buffers_out), buffers_loop_pert, strict=True
        )
    )

    state_ct_active, buffers_ct_active, step_ct_active = _cotangent_fixed_point_from_deps(
        step_deps,
        (state_loop_pert, buffers_loop_pert, step_pert),
        (init_ct_s_active, init_ct_b_active),
    )
    if (
        not any(state_ct_active)
        and not any(buffers_ct_active)
        and not any(step_ct_active)
    ):
        return (None, None, None, None)

    def _step_fn(s_d: Any, b_d: Any, c_d: Any, p_d: Any) -> tuple[Any, Any, Array]:
        return _step_transition(
            cond_static,
            step_static,
            state_static,
            buffers_static,
            guard_buffers,
            s_d,
            b_d,
            c_d,
            p_d,
        )

    def _cast_ckpt(cur_s: Any) -> Any:
        cast_dyn, _ = _cast_checkpoint_state(cur_s, state_static, checkpoint_cast)
        return cast_dyn

    def _restore_ckpt(ckpt_d: Any) -> Any:
        return _restore_checkpoint_state(
            ckpt_d, ckpt_static, state_structs, state_static, checkpoint_restore
        )

    num_steps = _unbatch_int_scalar(num_steps_raw)
    residual_steps = _unbatch_int_vector(residual_steps_raw)

    init_grad_s = _materialize_active_cotangents(ct_state_out, state_ct_active)
    init_grad_b = _materialize_active_cotangents(ct_buffers_out, buffers_ct_active)
    step_leaves, step_def = jax.tree_util.tree_flatten(step_dyn)
    init_grad_p = tuple(
        jnp.zeros(_leaf_struct(leaf).shape, dtype=_leaf_struct(leaf).dtype)
        for leaf, active in zip(step_leaves, step_ct_active, strict=True)
        if active
    )
    _, state_def = jax.tree_util.tree_flatten(state_structs)
    _, buffers_def = jax.tree_util.tree_flatten(final_buffers_dyn)

    final_grad_s, final_grad_b, final_grad_p = _run_treeverse_backward(
        _step_fn,
        _cast_ckpt,
        _restore_ckpt,
        checkpoints_buf,
        final_buffers_dyn,
        residual_steps,
        num_steps,
        cond_dyn,
        step_dyn,
        (init_grad_s, init_grad_b, init_grad_p),
        (state_ct_active, buffers_ct_active, step_ct_active),
        (state_def, buffers_def, step_def),
        checkpoints,
    )
    out_ct_state = _restore_cotangent(
        final_grad_s, state_ct_active, init_state_pert, state_def
    )
    out_ct_buffers = _restore_cotangent(
        final_grad_b, buffers_ct_active, init_buffers_pert, buffers_def
    )
    out_ct_step = _restore_cotangent(final_grad_p, step_ct_active, step_pert, step_def)
    return (out_ct_state, out_ct_buffers, None, out_ct_step)


_checkpointed_loop_vjp.defvjp(
    _checkpointed_loop_fwd, _checkpointed_loop_bwd, symbolic_zeros=True
)


def _run_buffered_core(
    cond_fun: Callable[[Any, Any], Any],
    step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
    init_state: Any,
    init_buffers: Any,
    /,
    *,
    max_steps: int | None,
    checkpoints: int | None,
    budget_strategy: CheckpointBudgetStrategy,
    guard_buffers: bool,
    checkpoint_cast: Callable[[Any], Any] | None = None,
    checkpoint_restore: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    if not callable(cond_fun):
        raise TypeError("cond_fun must be callable.")
    if not callable(step_fun):
        raise TypeError("step_fun must be callable.")
    if checkpoint_cast is not None and not callable(checkpoint_cast):
        raise TypeError("checkpoint_cast must be callable or None.")
    if checkpoint_restore is not None and not callable(checkpoint_restore):
        raise TypeError("checkpoint_restore must be callable or None.")
    resolved_checkpoints = resolve_checkpoint_count(
        max_steps, checkpoints, budget_strategy=budget_strategy
    )
    if resolved_checkpoints == 0:
        return init_state, init_buffers

    raw_state_dyn, state_static = eqx.partition(init_state, eqx.is_array)
    raw_buffers_dyn, buffers_static = eqx.partition(init_buffers, eqx.is_array)
    state_dyn = jax.tree.map(_normalize_array_leaf, raw_state_dyn)
    buffers_dyn = jax.tree.map(_normalize_array_leaf, raw_buffers_dyn)
    init_state_norm = eqx.combine(state_dyn, state_static)
    init_buffers_norm = eqx.combine(buffers_dyn, buffers_static)

    def _checked_cond(state: Any, buffers: Any) -> Array:
        return _validate_pred(cond_fun(state, buffers))

    def _checked_step(state: Any, buffers: Any, active: Array) -> tuple[Any, Any]:
        next_state, next_buffers = step_fun(state, buffers, active)
        next_state_dyn, next_state_static = eqx.partition(next_state, eqx.is_array)
        next_buffers_dyn, next_buffers_static = eqx.partition(next_buffers, eqx.is_array)
        next_state_dyn = jax.tree.map(_normalize_array_leaf, next_state_dyn)
        next_buffers_dyn = jax.tree.map(_normalize_array_leaf, next_buffers_dyn)
        _require_matching_static(state_static, next_state_static, "state")
        _require_matching_static(buffers_static, next_buffers_static, "buffers")
        _require_matching_dynamic(state_dyn, next_state_dyn, "state")
        _require_matching_dynamic(buffers_dyn, next_buffers_dyn, "buffers")
        return (
            eqx.combine(next_state_dyn, state_static),
            eqx.combine(next_buffers_dyn, buffers_static),
        )

    active_example = jax.ShapeDtypeStruct((), jnp.bool_)
    cond_cc = eqx.filter_closure_convert(
        _checked_cond, init_state_norm, init_buffers_norm
    )
    step_cc = eqx.filter_closure_convert(
        _checked_step, init_state_norm, init_buffers_norm, active_example
    )
    cond_dyn, cond_static = eqx.partition(cond_cc, eqx.is_array)
    step_dyn, step_static = eqx.partition(step_cc, eqx.is_array)
    validated_max_steps = (
        None
        if max_steps is None
        else _validate_int_bound(max_steps, "max_steps", minimum=0)
    )

    if resolved_checkpoints is None:
        final_state_dyn, final_buffers_dyn = _run_primal_loop(
            cond_static,
            step_static,
            state_static,
            buffers_static,
            None,
            guard_buffers,
            state_dyn,
            buffers_dyn,
            cond_dyn,
            step_dyn,
        )
    else:
        final_state_dyn, final_buffers_dyn = _checkpointed_loop_vjp(
            cond_static,
            step_static,
            state_static,
            buffers_static,
            validated_max_steps,
            resolved_checkpoints,
            guard_buffers,
            checkpoint_cast,
            checkpoint_restore,
            state_dyn,
            buffers_dyn,
            cond_dyn,
            step_dyn,
        )
    return (
        eqx.combine(final_state_dyn, state_static),
        eqx.combine(final_buffers_dyn, buffers_static),
    )


def _build_buffer_tree_mask(
    val_dyn: Any, val_static: Any, buffers: Callable[[Any], Any], /
) -> Any:
    dyn_leaves, dyn_def = jax.tree_util.tree_flatten(val_dyn)
    indexed_dyn = jax.tree_util.tree_unflatten(
        dyn_def, [_LeafIndex(i) for i in range(len(dyn_leaves))]
    )
    indexed_val = eqx.combine(indexed_dyn, val_static)
    selected = buffers(indexed_val)
    selected_leaves = jax.tree_util.tree_leaves(
        selected, is_leaf=lambda leaf: isinstance(leaf, _LeafIndex)
    )
    selected_indices: set[int] = set()
    for item in selected_leaves:
        if not isinstance(item, _LeafIndex):
            raise ValueError(
                "buffers selector must return leaves or subtrees of dynamic arrays "
                "from init_val."
            )
        selected_indices.add(item.index)
    return jax.tree_util.tree_unflatten(
        dyn_def, [index in selected_indices for index in range(len(dyn_leaves))]
    )


def online_checkpointed_buffered_loop(
    cond_fun: Callable[[Any], Any],
    step_fun: Callable[[Any, Any, Array], tuple[Any, Any]],
    init_state: Any,
    init_buffers: Any,
    /,
    *,
    max_steps: int | None = None,
    checkpoints: int | None = None,
    budget_strategy: CheckpointBudgetStrategy = "sqrt",
    checkpoint_cast: Callable[[Any], Any] | None = None,
    checkpoint_restore: Callable[[Any], Any] | None = None,
) -> tuple[Any, Any]:
    """Run a differentiable online-checkpointed while loop with write-once buffers.

    Only ``init_state`` is stored in checkpoint slots; ``init_buffers`` evolves
    in place via ``step_fun(state, buffers, active)`` using ``write_once`` with
    the per-lane ``active`` predicate, avoiding full-buffer copies. A step may
    use values from previously written slots or from slots that are never
    overwritten, because reverse replay reads from the final buffers. Put
    read-before-write or repeatedly updated arrays in ``init_state`` instead.
    """
    if not callable(cond_fun):
        raise TypeError("cond_fun must be callable.")
    if not callable(step_fun):
        raise TypeError("step_fun must be callable.")
    return _run_buffered_core(
        lambda state, _buffers: cond_fun(state),
        step_fun,
        init_state,
        init_buffers,
        max_steps=max_steps,
        checkpoints=checkpoints,
        budget_strategy=budget_strategy,
        guard_buffers=False,
        checkpoint_cast=checkpoint_cast,
        checkpoint_restore=checkpoint_restore,
    )


def online_checkpointed_while_loop(
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    init_val: Any,
    /,
    *,
    max_steps: int | None = None,
    checkpoints: int | None = None,
    budget_strategy: CheckpointBudgetStrategy = "sqrt",
    buffers: Callable[[Any], Any] | None = None,
    checkpoint_cast: Callable[[Any], Any] | None = None,
    checkpoint_restore: Callable[[Any], Any] | None = None,
) -> Any:
    """Run a differentiable online-checkpointed while loop over ``init_val``.

    When ``buffers`` is provided, leaves selected by ``buffers(val)`` are
    excluded from checkpoint slot storage and treated as write-once buffers.
    Both the condition and body may use values from previously written slots
    or from slots that are never overwritten; reverse replay reads from the
    final buffers.
    """
    if not callable(cond_fun):
        raise TypeError("cond_fun must be callable.")
    if not callable(body_fun):
        raise TypeError("body_fun must be callable.")
    if buffers is not None and not callable(buffers):
        raise TypeError("buffers must be callable or None.")

    if buffers is None:
        final_state, _ = _run_buffered_core(
            lambda state, _buffers: cond_fun(state),
            lambda state, empty_buffers, _active: (body_fun(state), empty_buffers),
            init_val,
            (),
            max_steps=max_steps,
            checkpoints=checkpoints,
            budget_strategy=budget_strategy,
            guard_buffers=False,
            checkpoint_cast=checkpoint_cast,
            checkpoint_restore=checkpoint_restore,
        )
        return final_state

    val_dyn, val_static = eqx.partition(init_val, eqx.is_array)
    buffer_mask = _build_buffer_tree_mask(val_dyn, val_static, buffers)
    init_buffers_dyn, init_state_dyn = eqx.partition(val_dyn, buffer_mask)

    def _cond(state_part: Any, buffers_part: Any) -> Any:
        return cond_fun(eqx.combine(state_part, buffers_part, val_static))

    def _step(state_part: Any, buffers_part: Any, _active: Array) -> tuple[Any, Any]:
        next_val = body_fun(eqx.combine(state_part, buffers_part, val_static))
        next_dyn, next_static = eqx.partition(next_val, eqx.is_array)
        _require_matching_static(val_static, next_static, "init_val")
        _require_matching_dynamic(val_dyn, next_dyn, "init_val")
        next_buffers_dyn, next_state_dyn = eqx.partition(next_dyn, buffer_mask)
        return next_state_dyn, next_buffers_dyn

    final_state_dyn, final_buffers_dyn = _run_buffered_core(
        _cond,
        _step,
        init_state_dyn,
        init_buffers_dyn,
        max_steps=max_steps,
        checkpoints=checkpoints,
        budget_strategy=budget_strategy,
        guard_buffers=True,
        checkpoint_cast=checkpoint_cast,
        checkpoint_restore=checkpoint_restore,
    )
    return eqx.combine(final_state_dyn, final_buffers_dyn, val_static)


__all__ = [
    "CheckpointBudgetStrategy",
    "online_checkpointed_buffered_loop",
    "online_checkpointed_while_loop",
    "resolve_checkpoint_count",
    "unvmap_all",
    "unvmap_any",
    "write_once",
]
