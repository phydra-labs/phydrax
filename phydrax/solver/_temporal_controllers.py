#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""U(1)-invariant error norms, initial-step selection, and temporal step controllers."""

from __future__ import annotations

import abc
import math
from collections.abc import Callable
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import ConvertibleToArray, parse, PyTree

from .._dtype_names import inexact_result_type
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import validate_inexact_tree
from .._validation import positive_finite_float, positive_integer, real_number_array
from ._temporal_status import temporal_status_array, TemporalStatus


StepNormKind: TypeAlias = Literal["rms", "max"]


def _resolve_decision_dtype(
    leaves: tuple[Array, ...], decision_dtype: DTypeLike | None, /
) -> np.dtype[Any]:
    if decision_dtype is not None:
        dtype = np.dtype(jnp.dtype(decision_dtype))
        if not np.issubdtype(dtype, np.floating):
            raise TypeError("decision_dtype must be a real floating dtype.")
        return dtype
    real_dtypes = tuple(np.empty((), dtype=leaf.dtype).real.dtype for leaf in leaves)
    return np.dtype(jnp.result_type(*real_dtypes))


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    real_dtype = np.empty((), dtype=leaf.dtype).real.dtype
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _expand_tolerance(
    tol: PyTree[ArrayLike] | float,
    template: PyTree[Array],
    dtype: np.dtype[Any],
    name: str,
    /,
) -> tuple[Array, ...]:
    template_leaves = jax.tree.leaves(template)
    if eqx.is_array_like(tol):
        scalar = jnp.asarray(tol)
        if jnp.iscomplexobj(scalar):
            raise TypeError(f"{name} must be real-valued.")
        scalar_cast = scalar.astype(dtype)
        return tuple(
            jnp.broadcast_to(scalar_cast, leaf.shape) for leaf in template_leaves
        )
    if jax.tree.structure(tol) != jax.tree.structure(template):
        raise ValueError(f"{name} PyTree structure must match the state.")
    tol_leaves = jax.tree.leaves(tol)
    result: list[Array] = []
    for tol_leaf, ref_leaf in zip(tol_leaves, template_leaves, strict=True):
        arr = jnp.asarray(tol_leaf)
        if jnp.iscomplexobj(arr):
            raise TypeError(f"{name} leaves must be real-valued.")
        result.append(jnp.broadcast_to(arr.astype(dtype), ref_leaf.shape))
    return tuple(result)


def _scaled_error_ratios(
    error: PyTree[Any],
    y0: PyTree[Any],
    y1: PyTree[Any],
    rtol: PyTree[ArrayLike] | float,
    atol: PyTree[ArrayLike] | float,
    decision_dtype: DTypeLike | None,
    /,
) -> tuple[tuple[Array, ...], np.dtype[Any]]:
    err_tree = validate_inexact_tree(error, name="error")
    y0_tree = validate_inexact_tree(y0, name="y0")
    y1_tree = validate_inexact_tree(y1, name="y1")
    structure = jax.tree.structure(err_tree)
    if (
        jax.tree.structure(y0_tree) != structure
        or jax.tree.structure(y1_tree) != structure
    ):
        raise ValueError("error, y0, and y1 must have matching PyTree structures.")
    err_leaves = tuple(jax.tree.leaves(err_tree))
    y0_leaves = tuple(jax.tree.leaves(y0_tree))
    y1_leaves = tuple(jax.tree.leaves(y1_tree))
    dtype = _resolve_decision_dtype(err_leaves + y0_leaves + y1_leaves, decision_dtype)
    rtol_leaves = _expand_tolerance(rtol, err_tree, dtype, "rtol")
    atol_leaves = _expand_tolerance(atol, err_tree, dtype, "atol")
    ratios: list[Array] = []
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    for err_l, y0_l, y1_l, rtol_l, atol_l in zip(
        err_leaves, y0_leaves, y1_leaves, rtol_leaves, atol_leaves, strict=True
    ):
        if err_l.shape != y0_l.shape or err_l.shape != y1_l.shape:
            raise ValueError("error, y0, and y1 leaves must have identical shapes.")
        mag_err = jnp.abs(err_l).astype(dtype)
        mag_y = jnp.maximum(jnp.abs(y0_l).astype(dtype), jnp.abs(y1_l).astype(dtype))
        scale = atol_l + rtol_l * mag_y
        zero_scale = scale == zero
        safe_scale = jnp.where(zero_scale, one, scale)
        ratio = jnp.where(
            zero_scale,
            jnp.where(mag_err == zero, zero, inf),
            mag_err / safe_scale,
        )
        ratios.append(ratio)
    return tuple(ratios), dtype


def wrms_norm(
    error: PyTree[Any],
    y0: PyTree[Any],
    y1: PyTree[Any],
    rtol: PyTree[ArrayLike] | float,
    atol: PyTree[ArrayLike] | float,
    *,
    decision_dtype: DTypeLike | None = None,
) -> Array:
    """Return the U(1)-invariant weighted root-mean-square error norm.

    Computed in ``decision_dtype`` with max-scaling so extreme values never
    overflow or underflow, and complex phase rotations ``e^{i phi}`` leave the
    norm invariant.
    """
    ratios, dtype = _scaled_error_ratios(error, y0, y1, rtol, atol, decision_dtype)
    total_elements = sum(leaf.size for leaf in ratios)
    zero = jnp.asarray(0.0, dtype=dtype)
    if total_elements == 0:
        return zero
    max_ratio = jnp.max(ratios[0])
    for leaf in ratios[1:]:
        max_ratio = jnp.maximum(max_ratio, jnp.max(leaf))
    degenerate = (max_ratio == zero) | ~jnp.isfinite(max_ratio)
    safe_max = jnp.where(degenerate, jnp.asarray(1.0, dtype=dtype), max_ratio)
    sum_sq = jnp.asarray(0.0, dtype=dtype)
    for leaf in ratios:
        scaled = leaf / safe_max
        sum_sq = sum_sq + jnp.sum(scaled * scaled)
    mean_sq = sum_sq / jnp.asarray(total_elements, dtype=dtype)
    return jnp.where(degenerate, max_ratio, safe_max * jnp.sqrt(mean_sq))


def max_norm(
    error: PyTree[Any],
    y0: PyTree[Any],
    y1: PyTree[Any],
    rtol: PyTree[ArrayLike] | float,
    atol: PyTree[ArrayLike] | float,
    *,
    decision_dtype: DTypeLike | None = None,
) -> Array:
    """Return the U(1)-invariant weighted infinity (max) error norm."""
    ratios, dtype = _scaled_error_ratios(error, y0, y1, rtol, atol, decision_dtype)
    if sum(leaf.size for leaf in ratios) == 0:
        return jnp.asarray(0.0, dtype=dtype)
    peak = jnp.max(ratios[0])
    for leaf in ratios[1:]:
        peak = jnp.maximum(peak, jnp.max(leaf))
    return peak


def select_initial_step(
    rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t0: ArrayLike,
    y0: PyTree[Any],
    f0: PyTree[Any],
    args: Any,
    order: int,
    rtol: PyTree[ArrayLike] | float,
    atol: PyTree[ArrayLike] | float,
    *,
    direction: ArrayLike = 1.0,
    max_step: ArrayLike = jnp.inf,
    decision_dtype: DTypeLike = jnp.float64,
) -> Array:
    """Select an initial positive step magnitude via Hairer-Norsett-Wanner II.4.

    PyTree-safe, U(1)-invariant for complex states, and free of host
    synchronizations. Error estimates use decision precision; the probe time
    and returned step magnitude use the input clock precision.
    """
    if not callable(rhs):
        raise TypeError("rhs must be callable.")
    order_val = positive_integer(order, "order")
    dtype = np.dtype(jnp.dtype(decision_dtype))
    if not np.issubdtype(dtype, np.floating):
        raise TypeError("decision_dtype must be a real floating dtype.")
    clock_dtype = inexact_result_type(t0)
    t0_arr = jnp.asarray(t0, dtype=clock_dtype)
    y0_tree = validate_inexact_tree(y0, name="y0")
    f0_tree = validate_inexact_tree(f0, name="f0")
    dir_sign = _clock_direction(
        jnp.asarray(0.0, dtype=clock_dtype), jnp.asarray(direction, dtype=clock_dtype)
    )
    max_step_arr = jnp.asarray(max_step, dtype=clock_dtype)

    d0 = wrms_norm(y0_tree, y0_tree, y0_tree, rtol, atol, decision_dtype=dtype)
    d1 = wrms_norm(f0_tree, y0_tree, y0_tree, rtol, atol, decision_dtype=dtype)
    tiny_thresh = jnp.asarray(1e-5, dtype=dtype)
    fallback_h0 = jnp.asarray(1e-6, dtype=dtype)
    small_norm = (
        (d0 < tiny_thresh) | (d1 < tiny_thresh) | ~jnp.isfinite(d0) | ~jnp.isfinite(d1)
    )
    safe_d1 = jnp.where(small_norm, jnp.asarray(1.0, dtype=dtype), d1)
    h0_est = jnp.where(
        small_norm, fallback_h0, jnp.asarray(0.01, dtype=dtype) * d0 / safe_d1
    )
    h0 = jnp.minimum(h0_est.astype(clock_dtype), max_step_arr)

    signed_h0 = dir_sign * h0
    y1_tree = jax.tree.map(
        lambda y_l, f_l: y_l + _scalar_for_leaf(signed_h0, y_l) * f_l,
        y0_tree,
        f0_tree,
    )
    f1_tree = validate_inexact_tree(rhs(t0_arr + signed_h0, y1_tree, args), name="f1")
    df_tree = jax.tree.map(jnp.subtract, f1_tree, f0_tree)
    h0_decision = h0.astype(dtype)
    safe_h0 = jnp.where(
        h0_decision == jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
        h0_decision,
    )
    d2 = wrms_norm(df_tree, y0_tree, y0_tree, rtol, atol, decision_dtype=dtype) / safe_h0

    max_d = jnp.maximum(d1, d2)
    zero_d = (max_d <= jnp.asarray(1e-15, dtype=dtype)) | ~jnp.isfinite(max_d)
    safe_max_d = jnp.where(zero_d, jnp.asarray(1.0, dtype=dtype), max_d)
    exponent = jnp.asarray(1.0 / (order_val + 1), dtype=dtype)
    h1_est = (jnp.asarray(0.01, dtype=dtype) / safe_max_d) ** exponent
    h1 = jnp.where(
        zero_d,
        jnp.maximum(fallback_h0, h0_decision * jnp.asarray(1e-3, dtype=dtype)),
        h1_est,
    )
    proposed = jnp.minimum(
        jnp.asarray(100.0, dtype=clock_dtype) * h0, h1.astype(clock_dtype)
    )
    valid = jnp.isfinite(proposed) & (proposed > jnp.asarray(0.0, dtype=clock_dtype))
    result = jnp.minimum(
        jnp.where(valid, proposed, fallback_h0.astype(clock_dtype)), max_step_arr
    )
    return jax.lax.stop_gradient(result)


def _clock_direction(t0: Array, t1: Array, /) -> Array:
    return jnp.where(
        t1 >= t0, jnp.asarray(1.0, dtype=t0.dtype), jnp.asarray(-1.0, dtype=t0.dtype)
    )


def _explicit_step_magnitude(dt0: ArrayLike, dtype: np.dtype[Any], name: str, /) -> Array:
    dt_mag = jnp.abs(jnp.asarray(dt0, dtype=dtype))
    return eqx.error_if(
        dt_mag,
        ~jnp.isfinite(dt_mag) | (dt_mag <= jnp.asarray(0.0, dtype=dtype)),
        f"{name} dt0 must be finite and nonzero.",
    )


def _normalize_target_times(
    values: ConvertibleToArray | None, name: str, /
) -> tuple[Array | None, list[float] | None]:
    if values is None:
        return None, None
    host = real_number_array(values, name)
    if host.ndim != 1 or host.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(host)):
        raise ValueError(f"{name} must contain only finite values.")
    unique_sorted = np.unique(host)
    return jnp.asarray(unique_sorted, dtype=jnp.float64), unique_sorted.tolist()


def _next_target_after(
    targets: Array,
    t_curr: Array,
    direction: Array,
    /,
) -> tuple[Array, Array]:
    """Return ``(has_target, next_target)`` strictly ahead of ``t_curr`` in ``direction``."""
    dtype = t_curr.dtype
    ts = targets.astype(dtype)
    forward = direction >= jnp.asarray(0.0, dtype=dtype)
    ordered = jnp.where(forward, ts, ts[::-1])
    signed_targets = direction * ordered
    signed_curr = direction * t_curr
    idx = jnp.searchsorted(signed_targets, signed_curr, side="right").astype(jnp.int32)
    count = jnp.int32(ts.shape[0])
    has_target = idx < count
    safe_idx = jnp.minimum(idx, count - jnp.int32(1))
    return has_target, ordered[safe_idx]


def _clamp_to_targets(
    t_curr: Array,
    t_proposed: Array,
    t_final: Array,
    direction: Array,
    step_ts: Array | None,
    jump_ts: Array | None,
    /,
) -> tuple[Array, Array, Array]:
    """Clamp ``t_proposed`` to ``t_final``, ``step_ts``, and ``jump_ts`` with 0-ULP gaps.

    Stops gradients on internal step proposals and fixed target schedules while
    keeping ``t_final`` live when the step lands on ``t_final``.

    Returns ``(t_clamped, hit_jump, was_clipped)``.
    """
    t_prop_stopped = jax.lax.stop_gradient(t_proposed)
    signed_final = direction * t_final
    signed_prop = direction * t_prop_stopped
    clamped_to_final = signed_prop >= signed_final
    t_next = jnp.where(clamped_to_final, t_final, t_prop_stopped)
    landed_on_final = clamped_to_final
    was_clipped = jnp.asarray(False, dtype=jnp.bool_)

    if step_ts is not None:
        has_step, next_step = _next_target_after(step_ts, t_curr, direction)
        next_step_stopped = jax.lax.stop_gradient(next_step)
        take_step = has_step & (direction * next_step_stopped <= direction * t_next)
        strictly_before_final = direction * next_step_stopped < signed_final
        # Only mark clipped when step_ts strictly shortens the unclipped proposal.
        was_clipped = was_clipped | (
            take_step & (direction * next_step_stopped < signed_prop)
        )
        t_next = jnp.where(take_step, next_step_stopped, t_next)
        landed_on_final = landed_on_final & ~(take_step & strictly_before_final)

    hit_jump = jnp.asarray(False, dtype=jnp.bool_)
    if jump_ts is not None:
        has_jump, next_jump = _next_target_after(jump_ts, t_curr, direction)
        next_jump_stopped = jax.lax.stop_gradient(next_jump)
        take_jump = has_jump & (direction * next_jump_stopped <= direction * t_next)
        strictly_before_final = direction * next_jump_stopped < signed_final
        was_clipped = was_clipped | (
            take_jump & (direction * next_jump_stopped < signed_prop)
        )
        t_next = jnp.where(take_jump, next_jump_stopped, t_next)
        landed_on_final = landed_on_final & ~(take_jump & strictly_before_final)
        hit_jump = take_jump

    t_out = jnp.where(landed_on_final, t_final, jax.lax.stop_gradient(t_next))
    return t_out, hit_jump, was_clipped


def _validate_tolerance_leaf(
    leaf: ArrayLike, name: str, /
) -> tuple[Array, np.ndarray | dict[str, object]]:
    if isinstance(leaf, jax.core.Tracer):
        arr = jnp.asarray(leaf)
        if jnp.iscomplexobj(arr):
            raise TypeError(f"{name} must be real-valued.")
        casted = arr.astype(jnp.float64)
        return casted, {"traced_shape": tuple(casted.shape), "dtype": str(casted.dtype)}
    if isinstance(leaf, jax.Array):
        if jnp.iscomplexobj(leaf):
            raise TypeError(f"{name} must be real-valued.")
        host = np.asarray(leaf, dtype=np.float64)
    else:
        raw = np.asarray(leaf)
        if np.iscomplexobj(raw):
            raise TypeError(f"{name} must be real-valued.")
        host = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(host)) or np.any(host < 0.0):
        raise ValueError(f"{name} must be finite and non-negative.")
    return jnp.asarray(host, dtype=jnp.float64), host


def _validate_tolerance_spec(
    value: PyTree[ArrayLike] | float, name: str, /
) -> tuple[PyTree[Array], list[np.ndarray | dict[str, object]]]:
    if eqx.is_array_like(value):
        arr, fp = _validate_tolerance_leaf(value, name)
        return arr, [fp]
    leaves, treedef = jax.tree.flatten(value)
    if not leaves:
        raise ValueError(f"{name} must not be empty.")
    validated: list[Array] = []
    fp_leaves: list[np.ndarray | dict[str, object]] = []
    for leaf in leaves:
        arr, fp = _validate_tolerance_leaf(leaf, f"{name} leaves")
        validated.append(arr)
        fp_leaves.append(fp)
    return jax.tree.unflatten(treedef, validated), fp_leaves


@final
class StepProposal(StrictModule):
    """Initial step proposal returned by ``AbstractDifferentialStepController.init``."""

    t1: Array
    hit_jump: Array
    controller_state: Any


@final
class StepAdaptation(StrictModule):
    """Decision and next-step proposal after one attempted integration step."""

    keep_step: Array
    t0_next: Array
    t1_next: Array
    hit_jump: Array
    made_jump: Array
    controller_state: Any
    status: Array
    error_ratio: Array


class AbstractDifferentialStepController(StrictModule):
    """Base interface for fixed, scheduled, and adaptive temporal step controllers."""

    controller_id: eqx.AbstractVar[str]

    @property
    def is_adaptive(self) -> bool:
        """Whether this controller adapts step sizes from embedded error estimates."""
        return False

    @abc.abstractmethod
    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        """Initialize controller state and propose the first step endpoint."""
        raise NotImplementedError

    @abc.abstractmethod
    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: Any,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        """Decide acceptance of ``[t0, t1]`` and propose the next step interval."""
        raise NotImplementedError


class AbstractAdaptiveDifferentialStepController(AbstractDifferentialStepController):
    """Base interface for error-driven adaptive temporal step controllers."""

    @property
    def is_adaptive(self) -> bool:
        return True


@final
class _ConstantControllerState(StrictModule):
    nominal_dt: Array
    direction: Array
    pending_jump: Array
    decision_dtype: np.dtype[Any] = eqx.field(static=True)


@final
class ConstantStepSize(AbstractDifferentialStepController, NonTrainableState):
    """Fixed nominal step-size controller with optional exact target/jump landing."""

    step_ts: Array | None
    jump_ts: Array | None
    controller_id: str = eqx.field(static=True)

    def __init__(
        self,
        step_ts: ConvertibleToArray | None = None,
        jump_ts: ConvertibleToArray | None = None,
    ) -> None:
        step_arr, step_list = _normalize_target_times(step_ts, "step_ts")
        jump_arr, jump_list = _normalize_target_times(jump_ts, "jump_ts")
        self.step_ts = step_arr
        self.jump_ts = jump_arr
        self.controller_id = canonical_fingerprint(
            {
                "kind": "constant-step-size",
                "step_ts": step_list,
                "jump_ts": jump_list,
            }
        )

    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        del y0, rhs, f0, args, order
        if dt0 is None:
            raise ValueError("ConstantStepSize requires an explicit dt0.")
        clock_dtype = inexact_result_type(t0, t1)
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        direction = _clock_direction(t0_arr, t1_arr)
        dt_mag = _explicit_step_magnitude(dt0, clock_dtype, "ConstantStepSize")
        t_prop = t0_arr + direction * dt_mag
        t_next, hit_jump, _ = _clamp_to_targets(
            t0_arr, t_prop, t1_arr, direction, self.step_ts, self.jump_ts
        )
        state = _ConstantControllerState(
            nominal_dt=jax.lax.stop_gradient(dt_mag),
            direction=direction,
            pending_jump=hit_jump,
            decision_dtype=(
                clock_dtype
                if decision_dtype is None
                else np.dtype(jnp.dtype(decision_dtype))
            ),
        )
        return StepProposal(t1=t_next, hit_jump=hit_jump, controller_state=state)

    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: _ConstantControllerState,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        del y0, y1, error, error_order
        clock_dtype = controller_state.direction.dtype
        dtype = (
            controller_state.decision_dtype
            if decision_dtype is None
            else np.dtype(jnp.dtype(decision_dtype))
        )
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        t_final_arr = jnp.asarray(t_final, dtype=clock_dtype)
        failed = jnp.asarray(nonlinear_failed, dtype=jnp.bool_)
        keep_step = ~failed
        t0_next = jnp.where(keep_step, t1_arr, t0_arr)
        t_prop = t0_next + controller_state.direction * controller_state.nominal_dt
        t1_next, hit_jump, _ = _clamp_to_targets(
            t0_next,
            t_prop,
            t_final_arr,
            controller_state.direction,
            self.step_ts,
            self.jump_ts,
        )
        effective_jump = ((~keep_step) & jnp.asarray(made_jump, dtype=jnp.bool_)) | (
            keep_step & controller_state.pending_jump
        )
        next_state = _ConstantControllerState(
            nominal_dt=controller_state.nominal_dt,
            direction=controller_state.direction,
            pending_jump=hit_jump,
            decision_dtype=controller_state.decision_dtype,
        )
        status = jnp.where(
            failed,
            temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
            temporal_status_array(TemporalStatus.SUCCESS),
        )
        return StepAdaptation(
            keep_step=keep_step,
            t0_next=t0_next,
            t1_next=t1_next,
            hit_jump=hit_jump,
            made_jump=effective_jump,
            controller_state=next_state,
            status=status,
            error_ratio=jnp.asarray(0.0, dtype=dtype),
        )


@final
class _StepToState(StrictModule):
    direction: Array
    pending_jump: Array
    decision_dtype: np.dtype[Any] = eqx.field(static=True)


@final
class StepTo(AbstractDifferentialStepController, NonTrainableState):
    """Exact schedule controller stepping strictly along a user-supplied grid ``ts``."""

    ts: Array
    jump_ts: Array | None
    controller_id: str = eqx.field(static=True)

    def __init__(
        self,
        ts: ConvertibleToArray,
        *,
        jump_ts: ConvertibleToArray | None = None,
    ) -> None:
        host_ts = real_number_array(ts, "ts")
        if host_ts.ndim != 1 or host_ts.shape[0] < 2:
            raise ValueError("StepTo ts must be a 1D array with at least two points.")
        if not np.all(np.isfinite(host_ts)):
            raise ValueError("StepTo ts must contain only finite values.")
        diffs = np.diff(host_ts)
        if not (np.all(diffs > 0.0) or np.all(diffs < 0.0)):
            raise ValueError("StepTo ts must be strictly monotonic.")
        sorted_ts = np.sort(host_ts)
        jump_arr, jump_list = _normalize_target_times(jump_ts, "jump_ts")
        self.ts = jnp.asarray(sorted_ts, dtype=jnp.float64)
        self.jump_ts = jump_arr
        self.controller_id = canonical_fingerprint(
            {
                "kind": "step-to",
                "ts": host_ts.tolist(),
                "jump_ts": jump_list,
            }
        )

    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        del y0, dt0, rhs, f0, args, order
        clock_dtype = inexact_result_type(t0, t1)
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        direction = _clock_direction(t0_arr, t1_arr)
        t_next, hit_jump, _ = _clamp_to_targets(
            t0_arr, t1_arr, t1_arr, direction, self.ts, self.jump_ts
        )
        state = _StepToState(
            direction=direction,
            pending_jump=hit_jump,
            decision_dtype=(
                clock_dtype
                if decision_dtype is None
                else np.dtype(jnp.dtype(decision_dtype))
            ),
        )
        return StepProposal(t1=t_next, hit_jump=hit_jump, controller_state=state)

    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: _StepToState,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        del y0, y1, error, error_order
        clock_dtype = controller_state.direction.dtype
        dtype = (
            controller_state.decision_dtype
            if decision_dtype is None
            else np.dtype(jnp.dtype(decision_dtype))
        )
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        t_final_arr = jnp.asarray(t_final, dtype=clock_dtype)
        failed = jnp.asarray(nonlinear_failed, dtype=jnp.bool_)
        keep_step = ~failed
        t0_next = jnp.where(keep_step, t1_arr, t0_arr)
        t1_next, hit_jump, _ = _clamp_to_targets(
            t0_next,
            t_final_arr,
            t_final_arr,
            controller_state.direction,
            self.ts,
            self.jump_ts,
        )
        effective_jump = ((~keep_step) & jnp.asarray(made_jump, dtype=jnp.bool_)) | (
            keep_step & controller_state.pending_jump
        )
        next_state = _StepToState(
            direction=controller_state.direction,
            pending_jump=hit_jump,
            decision_dtype=controller_state.decision_dtype,
        )
        status = jnp.where(
            failed,
            temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
            temporal_status_array(TemporalStatus.SUCCESS),
        )
        return StepAdaptation(
            keep_step=keep_step,
            t0_next=t0_next,
            t1_next=t1_next,
            hit_jump=hit_jump,
            made_jump=effective_jump,
            controller_state=next_state,
            status=status,
            error_ratio=jnp.asarray(0.0, dtype=dtype),
        )


@final
class _PIDControllerState(StrictModule):
    prev_error: Array
    prev_prev_error: Array
    nominal_dt: Array
    direction: Array
    pending_jump: Array
    was_clipped: Array


@final
class PIDController(AbstractAdaptiveDifferentialStepController, NonTrainableState):
    """Soderlind PID adaptive step-size controller with exact target/jump landing.

    Enforces frozen-schedule differentiation via ``stop_gradient`` on step ratios
    and proposed times, avoids ``0 * inf = NaN`` via log-domain scaling, resets
    error history across jumps, and shrinks by ``nonlinear_shrink`` on stage
    solver failure.
    """

    rtol: PyTree[Array]
    atol: PyTree[Array]
    pcoeff: float = eqx.field(static=True)
    icoeff: float = eqx.field(static=True)
    dcoeff: float = eqx.field(static=True)
    dtmin: float | None = eqx.field(static=True)
    dtmax: float | None = eqx.field(static=True)
    force_dtmin: bool = eqx.field(static=True)
    safety: float = eqx.field(static=True)
    factormin: float = eqx.field(static=True)
    factormax: float = eqx.field(static=True)
    norm: StepNormKind = eqx.field(static=True)
    nonlinear_shrink: float = eqx.field(static=True)
    step_ts: Array | None
    jump_ts: Array | None
    controller_id: str = eqx.field(static=True)

    def __init__(
        self,
        rtol: PyTree[ArrayLike] | float,
        atol: PyTree[ArrayLike] | float,
        *,
        pcoeff: float = 0.0,
        icoeff: float = 1.0,
        dcoeff: float = 0.0,
        dtmin: float | None = None,
        dtmax: float | None = None,
        force_dtmin: bool = True,
        safety: float = 0.9,
        factormin: float = 0.2,
        factormax: float = 10.0,
        norm: StepNormKind = "rms",
        nonlinear_shrink: float = 0.5,
        step_ts: ConvertibleToArray | None = None,
        jump_ts: ConvertibleToArray | None = None,
    ) -> None:
        rtol_val, rtol_fp = _validate_tolerance_spec(rtol, "rtol")
        atol_val, atol_fp = _validate_tolerance_spec(atol, "atol")
        p_val = float(pcoeff)
        i_val = float(icoeff)
        d_val = float(dcoeff)
        if not (math.isfinite(p_val) and math.isfinite(i_val) and math.isfinite(d_val)):
            raise ValueError("PID coefficients must be finite.")
        if p_val < 0.0 or i_val < 0.0 or d_val < 0.0:
            raise ValueError("PID coefficients must be non-negative.")
        if p_val + i_val + d_val <= 0.0:
            raise ValueError("At least one PID coefficient must be positive.")
        dtmin_val = None if dtmin is None else positive_finite_float(dtmin, "dtmin")
        dtmax_val = None if dtmax is None else positive_finite_float(dtmax, "dtmax")
        if dtmin_val is not None and dtmax_val is not None and dtmin_val > dtmax_val:
            raise ValueError("dtmin cannot exceed dtmax.")
        if not isinstance(force_dtmin, bool):
            raise TypeError("force_dtmin must be a bool.")
        safety_val = positive_finite_float(safety, "safety")
        if safety_val > 1.0:
            raise ValueError("safety must lie in (0, 1].")
        fmin_val = positive_finite_float(factormin, "factormin")
        fmax_val = positive_finite_float(factormax, "factormax")
        if fmin_val > 1.0 or fmax_val < 1.0:
            raise ValueError("factormin must be <= 1 and factormax must be >= 1.")
        norm_val = parse(norm, StepNormKind, "norm")
        shrink_val = positive_finite_float(nonlinear_shrink, "nonlinear_shrink")
        if shrink_val >= 1.0:
            raise ValueError("nonlinear_shrink must lie in (0, 1).")
        step_arr, step_list = _normalize_target_times(step_ts, "step_ts")
        jump_arr, jump_list = _normalize_target_times(jump_ts, "jump_ts")

        self.rtol = rtol_val
        self.atol = atol_val
        self.pcoeff = p_val
        self.icoeff = i_val
        self.dcoeff = d_val
        self.dtmin = dtmin_val
        self.dtmax = dtmax_val
        self.force_dtmin = force_dtmin
        self.safety = safety_val
        self.factormin = fmin_val
        self.factormax = fmax_val
        self.norm = norm_val
        self.nonlinear_shrink = shrink_val
        self.step_ts = step_arr
        self.jump_ts = jump_arr
        self.controller_id = canonical_fingerprint(
            {
                "kind": "pid-controller",
                "rtol": rtol_fp,
                "atol": atol_fp,
                "pcoeff": p_val,
                "icoeff": i_val,
                "dcoeff": d_val,
                "dtmin": dtmin_val,
                "dtmax": dtmax_val,
                "force_dtmin": force_dtmin,
                "safety": safety_val,
                "factormin": fmin_val,
                "factormax": fmax_val,
                "norm": norm_val,
                "nonlinear_shrink": shrink_val,
                "step_ts": step_list,
                "jump_ts": jump_list,
            }
        )

    def _compute_norm(
        self,
        error: PyTree[Any],
        y0: PyTree[Any],
        y1: PyTree[Any],
        dtype: np.dtype[Any],
        /,
    ) -> Array:
        match self.norm:
            case "rms":
                return wrms_norm(
                    error, y0, y1, self.rtol, self.atol, decision_dtype=dtype
                )
            case "max":
                return max_norm(error, y0, y1, self.rtol, self.atol, decision_dtype=dtype)
            case _:
                assert_never(self.norm)

    def _clamp_dt_bounds(self, dt_mag: Array, dtype: np.dtype[Any], /) -> Array:
        bounded = dt_mag
        if self.dtmax is not None:
            bounded = jnp.minimum(bounded, jnp.asarray(self.dtmax, dtype=dtype))
        if self.dtmin is not None:
            bounded = jnp.maximum(bounded, jnp.asarray(self.dtmin, dtype=dtype))
        return bounded

    def _pid_factor(
        self,
        e_curr: Array,
        prev_err: Array,
        prev_prev_err: Array,
        error_order: int,
        dtype: np.dtype[Any],
        /,
    ) -> Array:
        k = float(error_order)
        beta1 = (self.icoeff + self.pcoeff + self.dcoeff) / k
        beta2 = -(self.pcoeff + 2.0 * self.dcoeff) / k
        beta3 = self.dcoeff / k

        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        eps_floor = jnp.asarray(1e-30, dtype=dtype)
        is_zero = e_curr == zero
        is_bad = ~jnp.isfinite(e_curr)
        safe_e = jnp.where(is_zero | is_bad, one, jnp.maximum(e_curr, eps_floor))
        log_factor = jnp.asarray(-beta1, dtype=dtype) * jnp.log(safe_e)
        if beta2 != 0.0:
            log_factor = log_factor + jnp.asarray(-beta2, dtype=dtype) * jnp.log(
                jnp.maximum(prev_err, eps_floor)
            )
        if beta3 != 0.0:
            log_factor = log_factor + jnp.asarray(-beta3, dtype=dtype) * jnp.log(
                jnp.maximum(prev_prev_err, eps_floor)
            )
        clipped_log = jnp.clip(
            log_factor,
            jnp.asarray(-50.0, dtype=dtype),
            jnp.asarray(50.0, dtype=dtype),
        )
        raw_factor = jnp.asarray(self.safety, dtype=dtype) * jnp.exp(clipped_log)
        raw_factor = jnp.where(
            is_zero, jnp.asarray(self.factormax, dtype=dtype), raw_factor
        )
        raw_factor = jnp.where(
            is_bad, jnp.asarray(self.factormin, dtype=dtype), raw_factor
        )
        return jnp.clip(
            raw_factor,
            jnp.asarray(self.factormin, dtype=dtype),
            jnp.asarray(self.factormax, dtype=dtype),
        )

    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        clock_dtype = inexact_result_type(t0, t1)
        dtype = (
            clock_dtype if decision_dtype is None else np.dtype(jnp.dtype(decision_dtype))
        )
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        direction = _clock_direction(t0_arr, t1_arr)
        if dt0 is not None:
            dt_mag = _explicit_step_magnitude(dt0, clock_dtype, "PIDController")
        else:
            if rhs is None or f0 is None or order is None:
                raise ValueError(
                    "PIDController.init requires dt0, or (rhs, f0, order) for initial-step selection."
                )
            max_span = jnp.abs(t1_arr - t0_arr)
            if self.dtmax is not None:
                max_span = jnp.minimum(
                    max_span, jnp.asarray(self.dtmax, dtype=clock_dtype)
                )
            dt_mag = select_initial_step(
                rhs,
                t0_arr,
                y0,
                f0,
                args,
                order,
                self.rtol,
                self.atol,
                direction=direction,
                max_step=max_span,
                decision_dtype=dtype,
            )
        dt_mag = jax.lax.stop_gradient(self._clamp_dt_bounds(dt_mag, clock_dtype))
        t_prop = t0_arr + direction * dt_mag
        t_next, hit_jump, was_clipped = _clamp_to_targets(
            t0_arr, t_prop, t1_arr, direction, self.step_ts, self.jump_ts
        )
        one = jnp.asarray(1.0, dtype=dtype)
        state = _PIDControllerState(
            prev_error=one,
            prev_prev_error=one,
            nominal_dt=dt_mag,
            direction=direction,
            pending_jump=hit_jump,
            was_clipped=was_clipped,
        )
        return StepProposal(t1=t_next, hit_jump=hit_jump, controller_state=state)

    def _apply_dt_bounds(
        self,
        raw_next_dt: Array,
        dt_actual: Array,
        keep_step: Array,
        failed: Array,
        finite_err: Array,
        dtype: np.dtype[Any],
    ) -> tuple[Array, Array, Array]:
        bounded_dt = (
            raw_next_dt
            if self.dtmax is None
            else jnp.minimum(raw_next_dt, jnp.asarray(self.dtmax, dtype=dtype))
        )
        dtmin_hit = jnp.asarray(False, dtype=jnp.bool_)
        if self.dtmin is not None:
            dtmin_arr = jnp.asarray(self.dtmin, dtype=dtype)
            at_min = dt_actual <= dtmin_arr * jnp.asarray(1.0 + 1e-12, dtype=dtype)
            if self.force_dtmin:
                keep_step = keep_step | ((~failed) & finite_err & at_min)
            else:
                dtmin_hit = (~keep_step) & at_min
            bounded_dt = jnp.maximum(bounded_dt, dtmin_arr)
        return jax.lax.stop_gradient(bounded_dt), keep_step, dtmin_hit

    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: _PIDControllerState,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        if error is None:
            raise ValueError("PIDController requires a non-None error estimate.")
        order_val = positive_integer(error_order, "error_order")
        clock_dtype = controller_state.direction.dtype
        dtype = (
            np.dtype(jnp.dtype(decision_dtype))
            if decision_dtype is not None
            else controller_state.prev_error.dtype
        )
        t0_arr = jnp.asarray(t0, dtype=clock_dtype)
        t1_arr = jnp.asarray(t1, dtype=clock_dtype)
        t_final_arr = jnp.asarray(t_final, dtype=clock_dtype)
        failed = jnp.asarray(nonlinear_failed, dtype=jnp.bool_)
        one = jnp.asarray(1.0, dtype=dtype)
        eps_floor = jnp.asarray(1e-30, dtype=dtype)
        prev_err = controller_state.prev_error.astype(dtype)
        prev_prev_err = controller_state.prev_prev_error.astype(dtype)

        err_norm = self._compute_norm(error, y0, y1, dtype)
        e_curr = jax.lax.stop_gradient(err_norm)
        finite_err = jnp.isfinite(e_curr)
        dt_actual = jax.lax.stop_gradient(jnp.abs(t1_arr - t0_arr))

        keep_step = (~failed) & finite_err & (e_curr <= one)
        factor = self._pid_factor(
            e_curr,
            prev_err,
            prev_prev_err,
            order_val,
            dtype,
        )
        factor = jnp.where(
            failed,
            jnp.asarray(self.nonlinear_shrink, dtype=dtype),
            jnp.where(
                keep_step,
                factor,
                jnp.minimum(factor, jnp.asarray(self.safety, dtype=dtype)),
            ),
        )
        scale_dtype = np.promote_types(clock_dtype, dtype)
        scaled_dt = (dt_actual.astype(scale_dtype) * factor.astype(scale_dtype)).astype(
            clock_dtype
        )
        raw_next_dt = jnp.where(
            keep_step & controller_state.was_clipped,
            jnp.maximum(scaled_dt, controller_state.nominal_dt),
            scaled_dt,
        )
        next_dt, keep_step, dtmin_hit = self._apply_dt_bounds(
            raw_next_dt, dt_actual, keep_step, failed, finite_err, clock_dtype
        )

        effective_jump = ((~keep_step) & jnp.asarray(made_jump, dtype=jnp.bool_)) | (
            keep_step & controller_state.pending_jump
        )
        t0_next = jnp.where(keep_step, t1_arr, t0_arr)
        t1_next, hit_jump, was_clipped = _clamp_to_targets(
            t0_next,
            t0_next + controller_state.direction * next_dt,
            t_final_arr,
            controller_state.direction,
            self.step_ts,
            self.jump_ts,
        )

        safe_e = jnp.where((e_curr <= eps_floor) | ~finite_err, one, e_curr)
        new_prev = jnp.where(
            effective_jump,
            one,
            jnp.where(keep_step, safe_e, prev_err),
        )
        new_prev_prev = jnp.where(
            effective_jump,
            one,
            jnp.where(keep_step, prev_err, prev_prev_err),
        )
        next_state = _PIDControllerState(
            prev_error=jax.lax.stop_gradient(new_prev),
            prev_prev_error=jax.lax.stop_gradient(new_prev_prev),
            nominal_dt=next_dt,
            direction=controller_state.direction,
            pending_jump=hit_jump,
            was_clipped=was_clipped,
        )
        status = jnp.where(
            dtmin_hit,
            temporal_status_array(TemporalStatus.DT_MIN_REACHED),
            temporal_status_array(TemporalStatus.SUCCESS),
        )
        return StepAdaptation(
            keep_step=keep_step,
            t0_next=t0_next,
            t1_next=t1_next,
            hit_jump=hit_jump,
            made_jump=effective_jump,
            controller_state=next_state,
            status=status,
            error_ratio=err_norm,
        )


def _sync_pid_outer_clamp(
    inner_state: Any,
    outer_clipped: Array,
    kept_inner_end: Array,
    /,
) -> Any:
    if isinstance(inner_state, _PIDControllerState):
        return _PIDControllerState(
            prev_error=inner_state.prev_error,
            prev_prev_error=inner_state.prev_prev_error,
            nominal_dt=inner_state.nominal_dt,
            direction=inner_state.direction,
            pending_jump=inner_state.pending_jump & kept_inner_end,
            was_clipped=inner_state.was_clipped | outer_clipped,
        )
    return inner_state


def _reset_pid_on_jump(inner_state: Any, effective_jump: Array, /) -> Any:
    """Clear PID error history without changing the proposed step or clip state."""
    if isinstance(inner_state, _PIDControllerState):
        one = jnp.asarray(1.0, dtype=inner_state.prev_error.dtype)
        return _PIDControllerState(
            prev_error=jnp.where(effective_jump, one, inner_state.prev_error),
            prev_prev_error=jnp.where(effective_jump, one, inner_state.prev_prev_error),
            nominal_dt=inner_state.nominal_dt,
            direction=inner_state.direction,
            pending_jump=inner_state.pending_jump,
            was_clipped=inner_state.was_clipped,
        )
    if isinstance(inner_state, (_ClipControllerState, _DynamicBreakpointState)):
        return type(inner_state)(
            inner_state=_reset_pid_on_jump(inner_state.inner_state, effective_jump),
            direction=inner_state.direction,
            pending_jump=inner_state.pending_jump,
        )
    return inner_state


@final
class _ClipControllerState(StrictModule):
    inner_state: Any
    direction: Array
    pending_jump: Array


@final
class ClipStepSizeController(AbstractDifferentialStepController, NonTrainableState):
    """Composable wrapper imposing exact ``step_ts`` / ``jump_ts`` landing on any controller."""

    controller: AbstractDifferentialStepController
    step_ts: Array | None
    jump_ts: Array | None
    store_rejected_steps: bool = eqx.field(static=True)
    controller_id: str = eqx.field(static=True)

    def __init__(
        self,
        controller: AbstractDifferentialStepController,
        *,
        step_ts: ConvertibleToArray | None = None,
        jump_ts: ConvertibleToArray | None = None,
        store_rejected_steps: bool = False,
    ) -> None:
        if not isinstance(controller, AbstractDifferentialStepController):
            raise TypeError("controller must be an AbstractDifferentialStepController.")
        if not isinstance(store_rejected_steps, bool):
            raise TypeError("store_rejected_steps must be a bool.")
        step_arr, step_list = _normalize_target_times(step_ts, "step_ts")
        jump_arr, jump_list = _normalize_target_times(jump_ts, "jump_ts")
        self.controller = controller
        self.step_ts = step_arr
        self.jump_ts = jump_arr
        self.store_rejected_steps = store_rejected_steps
        self.controller_id = canonical_fingerprint(
            {
                "kind": "clip-step-size-controller",
                "controller": controller.controller_id,
                "step_ts": step_list,
                "jump_ts": jump_list,
                "store_rejected_steps": store_rejected_steps,
            }
        )

    @property
    def is_adaptive(self) -> bool:
        return self.controller.is_adaptive

    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        inner = self.controller.init(
            t0,
            t1,
            y0,
            dt0,
            rhs=rhs,
            f0=f0,
            args=args,
            order=order,
            decision_dtype=decision_dtype,
        )
        dtype = inner.t1.dtype
        t0_arr = jnp.asarray(t0, dtype=dtype)
        t1_arr = jnp.asarray(t1, dtype=dtype)
        direction = _clock_direction(t0_arr, t1_arr)
        t_next, outer_jump, outer_clipped = _clamp_to_targets(
            t0_arr, inner.t1, t1_arr, direction, self.step_ts, self.jump_ts
        )
        kept_inner = t_next == inner.t1
        hit_jump = outer_jump | (inner.hit_jump & kept_inner)
        inner_state = _sync_pid_outer_clamp(
            inner.controller_state, outer_clipped, kept_inner
        )
        state = _ClipControllerState(
            inner_state=inner_state,
            direction=direction,
            pending_jump=hit_jump,
        )
        return StepProposal(t1=t_next, hit_jump=hit_jump, controller_state=state)

    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: _ClipControllerState,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        incoming_jump = jnp.asarray(made_jump, dtype=jnp.bool_)
        inner_res = self.controller.adapt_step_size(
            t0,
            t1,
            y0,
            y1,
            error,
            controller_state.inner_state,
            error_order=error_order,
            t_final=t_final,
            made_jump=incoming_jump,
            nonlinear_failed=nonlinear_failed,
            decision_dtype=decision_dtype,
        )
        keep_step = inner_res.keep_step
        effective_jump = ((~keep_step) & incoming_jump) | (
            keep_step & controller_state.pending_jump
        )
        inner_state = _reset_pid_on_jump(inner_res.controller_state, effective_jump)
        t_final_arr = jnp.asarray(t_final, dtype=inner_res.t0_next.dtype)
        t1_next, outer_jump, outer_clipped = _clamp_to_targets(
            inner_res.t0_next,
            inner_res.t1_next,
            t_final_arr,
            controller_state.direction,
            self.step_ts,
            self.jump_ts,
        )
        kept_inner = t1_next == inner_res.t1_next
        hit_jump = outer_jump | (inner_res.hit_jump & kept_inner)
        inner_state = _sync_pid_outer_clamp(inner_state, outer_clipped, kept_inner)
        next_state = _ClipControllerState(
            inner_state=inner_state,
            direction=controller_state.direction,
            pending_jump=hit_jump,
        )
        return StepAdaptation(
            keep_step=keep_step,
            t0_next=inner_res.t0_next,
            t1_next=t1_next,
            hit_jump=hit_jump,
            made_jump=effective_jump,
            controller_state=next_state,
            status=inner_res.status,
            error_ratio=inner_res.error_ratio,
        )


@final
class _DynamicBreakpointState(StrictModule):
    inner_state: Any
    direction: Array
    pending_jump: Array


@final
class DynamicBreakpointController(AbstractDifferentialStepController, NonTrainableState):
    """Dynamic breakpoint-clamping wrapper for traced normalized intervals."""

    controller: AbstractDifferentialStepController
    step_ts: Array | None
    jump_ts: Array | None
    controller_id: str = eqx.field(static=True)

    def __init__(
        self,
        controller: AbstractDifferentialStepController,
        *,
        step_ts: Array | None = None,
        jump_ts: Array | None = None,
    ) -> None:
        if not isinstance(controller, AbstractDifferentialStepController):
            raise TypeError("controller must be an AbstractDifferentialStepController.")
        self.controller = controller
        self.step_ts = step_ts
        self.jump_ts = jump_ts
        self.controller_id = canonical_fingerprint(
            {
                "kind": "dynamic-breakpoint-controller",
                "controller": controller.controller_id,
                "step_ts_shape": None if step_ts is None else tuple(step_ts.shape),
                "jump_ts_shape": None if jump_ts is None else tuple(jump_ts.shape),
            }
        )

    @property
    def is_adaptive(self) -> bool:
        return self.controller.is_adaptive

    def init(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        dt0: ArrayLike | None,
        *,
        rhs: Callable[[Array, PyTree[Array], Any], PyTree[Array]] | None = None,
        f0: PyTree[Any] | None = None,
        args: Any = None,
        order: int | None = None,
        decision_dtype: DTypeLike | None = None,
    ) -> StepProposal:
        inner = self.controller.init(
            t0,
            t1,
            y0,
            dt0,
            rhs=rhs,
            f0=f0,
            args=args,
            order=order,
            decision_dtype=decision_dtype,
        )
        dtype = inner.t1.dtype
        t0_arr = jnp.asarray(t0, dtype=dtype)
        t1_arr = jnp.asarray(t1, dtype=dtype)
        direction = _clock_direction(t0_arr, t1_arr)
        t_next, outer_jump, outer_clipped = _clamp_to_targets(
            t0_arr, inner.t1, t1_arr, direction, self.step_ts, self.jump_ts
        )
        kept_inner = t_next == inner.t1
        hit_jump = outer_jump | (inner.hit_jump & kept_inner)
        inner_state = _sync_pid_outer_clamp(
            inner.controller_state, outer_clipped, kept_inner
        )
        state = _DynamicBreakpointState(
            inner_state=inner_state,
            direction=direction,
            pending_jump=hit_jump,
        )
        return StepProposal(t1=t_next, hit_jump=hit_jump, controller_state=state)

    def adapt_step_size(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        error: PyTree[Any] | None,
        controller_state: _DynamicBreakpointState,
        *,
        error_order: int,
        t_final: ArrayLike,
        made_jump: ArrayLike = False,
        nonlinear_failed: ArrayLike = False,
        decision_dtype: DTypeLike | None = None,
    ) -> StepAdaptation:
        incoming_jump = jnp.asarray(made_jump, dtype=jnp.bool_)
        inner_res = self.controller.adapt_step_size(
            t0,
            t1,
            y0,
            y1,
            error,
            controller_state.inner_state,
            error_order=error_order,
            t_final=t_final,
            made_jump=incoming_jump,
            nonlinear_failed=nonlinear_failed,
            decision_dtype=decision_dtype,
        )
        keep_step = inner_res.keep_step
        effective_jump = ((~keep_step) & incoming_jump) | (
            keep_step & controller_state.pending_jump
        )
        inner_state = _reset_pid_on_jump(inner_res.controller_state, effective_jump)
        t_final_arr = jnp.asarray(t_final, dtype=inner_res.t0_next.dtype)
        t1_next, outer_jump, outer_clipped = _clamp_to_targets(
            inner_res.t0_next,
            inner_res.t1_next,
            t_final_arr,
            controller_state.direction,
            self.step_ts,
            self.jump_ts,
        )
        kept_inner = t1_next == inner_res.t1_next
        hit_jump = outer_jump | (inner_res.hit_jump & kept_inner)
        inner_state = _sync_pid_outer_clamp(inner_state, outer_clipped, kept_inner)
        next_state = _DynamicBreakpointState(
            inner_state=inner_state,
            direction=controller_state.direction,
            pending_jump=hit_jump,
        )
        return StepAdaptation(
            keep_step=keep_step,
            t0_next=inner_res.t0_next,
            t1_next=t1_next,
            hit_jump=hit_jump,
            made_jump=effective_jump,
            controller_state=next_state,
            status=inner_res.status,
            error_ratio=inner_res.error_ratio,
        )


__all__ = [
    "AbstractAdaptiveDifferentialStepController",
    "AbstractDifferentialStepController",
    "ClipStepSizeController",
    "ConstantStepSize",
    "DynamicBreakpointController",
    "PIDController",
    "StepAdaptation",
    "StepNormKind",
    "StepProposal",
    "StepTo",
    "max_norm",
    "select_initial_step",
    "wrms_norm",
]
