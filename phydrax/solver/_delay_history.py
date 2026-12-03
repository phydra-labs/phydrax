#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native local-interpolation delay histories and path-consistent SDDE extensions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, Protocol, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax._numerics._online_checkpoint import write_once
from phydrax._strict import StrictModule
from phydrax.typing import parse

from .._validation import positive_integer
from ..metrix import AbstractStateGeometry
from ..stochastic._brownian_tree import VirtualBrownianTree
from ._delay import DelayHistory, DelayHistoryDerivative
from ._delay_capabilities import AcceptedStochasticDelayInterpolation
from ._temporal_interpolation import AbstractLocalInterpolation


StochasticDelayInterpolationMode: TypeAlias = Literal[
    "bridge", "midpoint", "euler", "euler_heun", "srkmk"
]


class _ComputedDelayHistory(Protocol):
    def evaluate(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array: ...

    def derivative(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array: ...

    def _evaluate_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]: ...

    def _derivative_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]: ...


def _is_history_buffer(value: Any, capacity: int, /) -> bool:
    return eqx.is_array(value) and value.ndim > 0 and value.shape[0] == capacity


def _clock_scalar(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array) or array.dtype == jnp.bool_:
        raise TypeError(f"{name} must be real-valued.")
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    if not jnp.issubdtype(array.dtype, jnp.floating):
        array = array.astype(jnp.float64)
    return array


def _validate_left(left: object, /) -> bool:
    if not isinstance(left, bool):
        raise TypeError("left must be a bool.")
    return left


def _validate_interpolation_cls(
    interpolation_cls: type[AbstractLocalInterpolation], /
) -> type[AbstractLocalInterpolation]:
    if (
        not isinstance(interpolation_cls, type)
        or not issubclass(interpolation_cls, AbstractLocalInterpolation)
        or interpolation_cls is AbstractLocalInterpolation
    ):
        raise TypeError(
            "interpolation_cls must be a concrete AbstractLocalInterpolation subclass."
        )
    return interpolation_cls


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    real_dtype = jnp.empty((), dtype=leaf.dtype).real.dtype
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _normalized_coordinate(t: Array, t0: Array, t1: Array, /) -> tuple[Array, Array]:
    dt = t1 - t0
    zero_width = dt == jnp.asarray(0.0, dtype=dt.dtype)
    safe_dt = jnp.where(zero_width, jnp.ones_like(dt), dt)
    theta = jnp.where(zero_width, jnp.zeros_like(dt), (t - t0) / safe_dt)
    inv_dt = jnp.where(zero_width, jnp.zeros_like(dt), jnp.ones_like(dt) / safe_dt)
    return theta, inv_dt


def _contract_diffusion(coefficient: Array, increment: Array, /) -> Array:
    if increment.ndim == 0:
        return coefficient * _scalar_for_leaf(increment, coefficient)
    n = increment.ndim
    if coefficient.ndim < n or coefficient.shape[-n:] != increment.shape:
        raise ValueError(
            "Diffusion coefficient trailing axes must match Brownian increment shape; "
            f"got coefficient {coefficient.shape} and increment {increment.shape}."
        )
    inc = increment.astype(coefficient.dtype)
    return jnp.tensordot(
        coefficient,
        inc,
        axes=(tuple(range(-n, 0)), tuple(range(n))),
    )


def _require_array_value(value: Any, label: str, /) -> Array:
    if not isinstance(value, Array):
        raise TypeError(
            f"{label} must evaluate to a JAX Array; got {type(value).__name__}."
        )
    return value


def _select_history_index(
    starts: Array,
    last_index: Array,
    query: Array,
    left: bool,
    /,
) -> Array:
    """Select the active segment for one-sided lookup across exact knots.

    At an ordinary or repeated jump knot ``t_k``, ``left=True`` selects the
    interval ending at ``t_k`` and ``left=False`` selects the right-continuous
    interval beginning at ``t_k`` without 2-ULP jump-gap workarounds.
    """
    side = "left" if left else "right"
    raw = jnp.searchsorted(starts, query, side=side).astype(jnp.int32) - jnp.int32(1)
    return jnp.clip(raw, jnp.int32(0), last_index)


def _ring_searchsorted(
    starts: Array,
    start: Array,
    count: Array,
    capacity: int,
    query: Array,
    /,
    *,
    left: bool,
) -> Array:
    """O(log C) binary search over ``count`` sorted entries in a wrapped ring."""
    sg_starts = jax.lax.stop_gradient(starts)
    sg_query = jax.lax.stop_gradient(query)
    cap_i = jnp.int32(capacity)
    one = jnp.int32(1)
    num_iters = max(1, capacity.bit_length())

    def _step(_i: Array, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        active = lo < hi
        mid = (lo + hi) >> one
        phys = (start + mid) % cap_i
        val = sg_starts[phys]
        go_right = (val < sg_query) if left else (val <= sg_query)
        next_lo = jnp.where(active & go_right, mid + one, lo)
        next_hi = jnp.where(active & (~go_right), mid, hi)
        return next_lo, next_hi

    lo_final, _ = jax.lax.fori_loop(0, num_iters, _step, (jnp.int32(0), count))
    return lo_final


def _snap_and_validate_query_bounds(
    query: Array,
    lower: Array,
    upper: Array,
    message: str,
    /,
) -> Array:
    """Snap queries within 100 ULP of ``[lower, upper]`` and reject outside."""
    dtype = query.dtype
    lo = jnp.asarray(lower, dtype=dtype)
    hi = jnp.asarray(upper, dtype=dtype)
    scale = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype),
        jnp.maximum(jnp.abs(lo), jnp.abs(hi)),
    )
    tol = jnp.asarray(100.0, dtype=dtype) * jnp.finfo(dtype).eps * scale
    out_of_bounds = jnp.any((query < lo - tol) | (query > hi + tol))
    checked = eqx.error_if(query, out_of_bounds, message)
    return jnp.clip(checked, lo, jnp.maximum(lo, hi))


def _frozen_brownian_increment(
    brownian: VirtualBrownianTree, t_start: Array, t_end: Array, /
) -> Array:
    """Sample a pathwise Brownian increment detached from reverse-mode AD."""
    frozen_tree = jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if eqx.is_array(x) else x, brownian
    )
    return jax.lax.stop_gradient(
        frozen_tree.evaluate_increment(
            jax.lax.stop_gradient(t_start), jax.lax.stop_gradient(t_end)
        )
    )


@final
class StochasticDelayLocalData(StrictModule):
    """Per-step numerical payload stored in history buffers for SDDE interpolation."""

    y0: Array
    y1: Array
    drift: Array
    diffusion_at_t0: Array
    midpoint_state: Array | None = None
    step_aux: Any = None


@final
class StochasticDelayInterpolationContext(StrictModule):
    """Immutable global evaluation context for path-consistent SDDE interpolation.

    Holds the shared :class:`VirtualBrownianTree` directly as a PyTree child
    (never bitcasting ``uint32`` PRNG keys to floats or wrapping in static boxes)
    along with optional Stratonovich diffusion and manifold geometry metadata.
    """

    brownian: VirtualBrownianTree | None
    diffusion_fn: Callable[[Array, Array, Any], ArrayLike] | None
    geometry: AbstractStateGeometry | None
    mode: StochasticDelayInterpolationMode = eqx.field(static=True)

    def __init__(
        self,
        *,
        brownian: VirtualBrownianTree | None = None,
        mode: StochasticDelayInterpolationMode = "euler",
        diffusion_fn: Callable[[Array, Array, Any], ArrayLike] | None = None,
        geometry: AbstractStateGeometry | None = None,
    ) -> None:
        resolved_mode = parse(mode, StochasticDelayInterpolationMode, "mode")
        if brownian is not None and not isinstance(brownian, VirtualBrownianTree):
            raise TypeError("brownian must be a VirtualBrownianTree or None.")
        if diffusion_fn is not None and not callable(diffusion_fn):
            raise TypeError("diffusion_fn must be callable or None.")
        if geometry is not None and not isinstance(geometry, AbstractStateGeometry):
            raise TypeError("geometry must be an AbstractStateGeometry or None.")
        if resolved_mode in ("euler", "euler_heun", "srkmk") and brownian is None:
            raise ValueError(
                f"Stochastic delay interpolation mode {resolved_mode!r} requires a VirtualBrownianTree."
            )
        if resolved_mode == "srkmk":
            if geometry is None:
                raise ValueError(
                    "Stochastic delay interpolation mode 'srkmk' requires state geometry."
                )
            if not geometry.supports_exact_differential:
                raise ValueError(
                    "SRKMK delay interpolation requires exact retraction differentials."
                )
        self.brownian = brownian
        self.diffusion_fn = diffusion_fn
        self.geometry = geometry
        self.mode = resolved_mode


def _validate_stochastic_local_arrays(
    y0: ArrayLike,
    y1: ArrayLike,
    drift: ArrayLike | None,
    diffusion_at_t0: ArrayLike | None,
    midpoint_state: ArrayLike | None,
    mode: StochasticDelayInterpolationMode,
    /,
) -> tuple[Array, Array, Array, Array, Array | None]:
    y0_arr = jnp.asarray(y0)
    y1_arr = jnp.asarray(y1)
    if y1_arr.shape != y0_arr.shape or y1_arr.dtype != y0_arr.dtype:
        raise ValueError(
            "StochasticDelayLocalInterpolation y1 must match y0 shape/dtype."
        )
    if mode in ("euler", "euler_heun", "srkmk") and (
        drift is None or diffusion_at_t0 is None
    ):
        raise ValueError(
            f"Stochastic delay interpolation mode {mode!r} requires drift and diffusion_at_t0."
        )
    drift_arr = jnp.zeros_like(y0_arr) if drift is None else jnp.asarray(drift)
    diff_arr = (
        jnp.zeros_like(y0_arr)
        if diffusion_at_t0 is None
        else jnp.asarray(diffusion_at_t0)
    )
    mid_arr = None if midpoint_state is None else jnp.asarray(midpoint_state)
    if mid_arr is not None and (
        mid_arr.shape != y0_arr.shape or mid_arr.dtype != y0_arr.dtype
    ):
        raise ValueError(
            "StochasticDelayLocalInterpolation midpoint_state must match y0 shape/dtype."
        )
    return y0_arr, y1_arr, drift_arr, diff_arr, mid_arr


@final
class StochasticDelayLocalInterpolation(AbstractLocalInterpolation):
    """Native path-consistent SDDE local interpolation on one step ``[t0, t1]``.

    Supports Brownian-bridge linear interpolation (``"bridge"``), two-half-step
    midpoint interpolation (``"midpoint"``, interoperating directly with
    :class:`AcceptedStochasticDelayInterpolation`), and path-consistent
    sub-interval evaluation for Itô Euler (``"euler"``), Stratonovich Euler-Heun
    (``"euler_heun"``), and intrinsic manifold SRKMK (``"srkmk"``) driven by
    an immutable native :class:`VirtualBrownianTree`.
    """

    t0: Array
    t1: Array
    y0: Array
    y1: Array
    drift: Array
    diffusion_at_t0: Array
    midpoint_state: Array | None
    step_aux: Any
    brownian: VirtualBrownianTree | None
    diffusion_fn: Callable[[Array, Array, Any], ArrayLike] | None
    geometry: AbstractStateGeometry | None
    mode: StochasticDelayInterpolationMode = eqx.field(static=True)

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: ArrayLike,
        y1: ArrayLike,
        drift: ArrayLike | None = None,
        diffusion_at_t0: ArrayLike | None = None,
        /,
        *,
        midpoint_state: ArrayLike | None = None,
        step_aux: Any = None,
        brownian: VirtualBrownianTree | None = None,
        diffusion_fn: Callable[[Array, Array, Any], ArrayLike] | None = None,
        geometry: AbstractStateGeometry | None = None,
        mode: StochasticDelayInterpolationMode = "euler",
    ) -> None:
        context = StochasticDelayInterpolationContext(
            brownian=brownian,
            mode=mode,
            diffusion_fn=diffusion_fn,
            geometry=geometry,
        )
        start = _clock_scalar(t0, "t0")
        end = _clock_scalar(t1, "t1").astype(start.dtype)
        y0_arr, y1_arr, drift_arr, diff_arr, mid_arr = _validate_stochastic_local_arrays(
            y0, y1, drift, diffusion_at_t0, midpoint_state, context.mode
        )
        self.t0 = start
        self.t1 = end
        self.y0 = y0_arr
        self.y1 = y1_arr
        self.drift = drift_arr
        self.diffusion_at_t0 = diff_arr
        self.midpoint_state = mid_arr
        self.step_aux = step_aux
        self.brownian = context.brownian
        self.diffusion_fn = context.diffusion_fn
        self.geometry = context.geometry
        self.mode = context.mode

    @classmethod
    def from_accepted(
        cls, accepted: AcceptedStochasticDelayInterpolation, /
    ) -> StochasticDelayLocalInterpolation:
        """Convert an :class:`AcceptedStochasticDelayInterpolation` into a local interpolant."""
        if not isinstance(accepted, AcceptedStochasticDelayInterpolation):
            raise TypeError(
                "accepted must be an AcceptedStochasticDelayInterpolation instance."
            )
        return cls(
            accepted.start_time,
            accepted.end_time,
            accepted.start_state,
            accepted.end_state,
            midpoint_state=accepted.midpoint_state,
            mode="midpoint",
        )

    @classmethod
    def from_local_data_with_context(
        cls,
        t0: Array,
        t1: Array,
        local_data: Any,
        context: StochasticDelayInterpolationContext,
        /,
    ) -> StochasticDelayLocalInterpolation:
        """Reconstruct one step interpolant from buffered payload plus shared context."""
        if not isinstance(context, StochasticDelayInterpolationContext):
            raise TypeError(
                "context must be a StochasticDelayInterpolationContext instance."
            )
        data = _unpack_stochastic_local_data(local_data)
        return cls(
            t0,
            t1,
            data.y0,
            data.y1,
            data.drift,
            data.diffusion_at_t0,
            midpoint_state=data.midpoint_state,
            step_aux=data.step_aux,
            brownian=context.brownian,
            diffusion_fn=context.diffusion_fn,
            geometry=context.geometry,
            mode=context.mode,
        )

    @classmethod
    def from_local_data(
        cls, t0: Array, t1: Array, local_data: Any, /
    ) -> StochasticDelayLocalInterpolation:
        data = _unpack_stochastic_local_data(local_data)
        mode: StochasticDelayInterpolationMode = (
            "midpoint" if data.midpoint_state is not None else "bridge"
        )
        return cls(
            t0,
            t1,
            data.y0,
            data.y1,
            data.drift,
            data.diffusion_at_t0,
            midpoint_state=data.midpoint_state,
            step_aux=data.step_aux,
            mode=mode,
        )

    def to_local_data(self) -> StochasticDelayLocalData:
        return StochasticDelayLocalData(
            y0=self.y0,
            y1=self.y1,
            drift=self.drift,
            diffusion_at_t0=self.diffusion_at_t0,
            midpoint_state=self.midpoint_state,
            step_aux=self.step_aux,
        )

    def _eval_midpoint(self, query: Array, /) -> Array:
        theta, _ = _normalized_coordinate(query, self.t0, self.t1)
        s = _scalar_for_leaf(theta, self.y0)
        if self.midpoint_state is None:
            return self.y0 + s * (self.y1 - self.y0)
        two = _scalar_for_leaf(jnp.asarray(2.0, dtype=theta.dtype), self.y0)
        one = _scalar_for_leaf(jnp.asarray(1.0, dtype=theta.dtype), self.y0)
        left_branch = self.y0 + two * s * (self.midpoint_state - self.y0)
        right_branch = self.midpoint_state + (two * s - one) * (
            self.y1 - self.midpoint_state
        )
        return jnp.where(
            theta <= jnp.asarray(0.5, dtype=theta.dtype), left_branch, right_branch
        )

    def _eval_bridge(self, query: Array, /) -> Array:
        theta, _ = _normalized_coordinate(query, self.t0, self.t1)
        linear = self.y0 + _scalar_for_leaf(theta, self.y0) * (self.y1 - self.y0)
        if self.brownian is None:
            return linear
        dw_sub = _frozen_brownian_increment(self.brownian, self.t0, query)
        dw_full = _frozen_brownian_increment(self.brownian, self.t0, self.t1)
        bridge_inc = dw_sub - _scalar_for_leaf(theta, dw_full) * dw_full
        interior = linear + _contract_diffusion(self.diffusion_at_t0, bridge_inc)
        return jnp.where(
            query <= self.t0, self.y0, jnp.where(query >= self.t1, self.y1, interior)
        )

    def _eval_euler_family(self, query: Array, *, heun: bool) -> Array:
        if self.brownian is None:
            raise RuntimeError(
                "Path-consistent SDDE interpolation requires a Brownian tree."
            )
        dw = _frozen_brownian_increment(self.brownian, self.t0, query)
        first = _contract_diffusion(self.diffusion_at_t0, dw)
        if heun and self.diffusion_fn is not None:
            predictor = self.y0 + first
            corrected_coeff = jnp.asarray(
                self.diffusion_fn(self.t0, predictor, self.step_aux)
            )
            corrected = _contract_diffusion(corrected_coeff, dw)
            half = _scalar_for_leaf(jnp.asarray(0.5, dtype=query.dtype), first)
            stochastic = half * (first + corrected)
        else:
            stochastic = first
        interior = (
            self.y0 + _scalar_for_leaf(query - self.t0, self.y0) * self.drift + stochastic
        )
        return jnp.where(
            query <= self.t0, self.y0, jnp.where(query >= self.t1, self.y1, interior)
        )

    def _eval_srkmk(self, query: Array, /) -> Array:
        if self.brownian is None or self.geometry is None:
            raise RuntimeError(
                "SRKMK interpolation requires both Brownian tree and geometry."
            )
        dw = _frozen_brownian_increment(self.brownian, self.t0, query)
        drift_tangent = _scalar_for_leaf(query - self.t0, self.drift) * self.drift
        drift_local = jnp.asarray(
            self.geometry.retraction_inverse_jvp(self.y0, self.y0, drift_tangent)
        )
        first_tangent = _contract_diffusion(self.diffusion_at_t0, dw)
        diffusion_local = jnp.asarray(
            self.geometry.retraction_inverse_jvp(self.y0, self.y0, first_tangent)
        )
        if self.diffusion_fn is not None:
            predictor = jnp.asarray(self.geometry.retract(self.y0, diffusion_local))
            corrected_coeff = jnp.asarray(
                self.diffusion_fn(self.t0, predictor, self.step_aux)
            )
            corrected_tangent = _contract_diffusion(corrected_coeff, dw)
            corrected_local = jnp.asarray(
                self.geometry.retraction_inverse_jvp(
                    self.y0, predictor, corrected_tangent
                )
            )
        else:
            corrected_local = diffusion_local
        half = _scalar_for_leaf(jnp.asarray(0.5, dtype=query.dtype), diffusion_local)
        interior = jnp.asarray(
            self.geometry.retract(
                self.y0, drift_local + half * (diffusion_local + corrected_local)
            )
        )
        return jnp.where(
            query <= self.t0, self.y0, jnp.where(query >= self.t1, self.y1, interior)
        )

    def _value(self, query: Array, /) -> Array:
        match self.mode:
            case "midpoint":
                return self._eval_midpoint(query)
            case "bridge":
                return self._eval_bridge(query)
            case "euler":
                return self._eval_euler_family(query, heun=False)
            case "euler_heun":
                return self._eval_euler_family(query, heun=True)
            case "srkmk":
                return self._eval_srkmk(query)
            case unreachable:
                assert_never(unreachable)

    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> Array:
        _validate_left(left)
        q0 = _clock_scalar(t, "t").astype(self.t0.dtype)
        v0 = self._value(q0)
        if t1 is None:
            return v0
        q1 = _clock_scalar(t1, "t1").astype(self.t0.dtype)
        return self._value(q1) - v0

    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> Array:
        _validate_left(left)
        if self.mode == "midpoint":
            query = _clock_scalar(t, "t").astype(self.t0.dtype)
            theta, inv_dt = _normalized_coordinate(query, self.t0, self.t1)
            inv = _scalar_for_leaf(inv_dt, self.y0)
            if self.midpoint_state is None:
                return inv * (self.y1 - self.y0)
            two = _scalar_for_leaf(jnp.asarray(2.0, dtype=theta.dtype), self.y0)
            left_slope = two * inv * (self.midpoint_state - self.y0)
            right_slope = two * inv * (self.y1 - self.midpoint_state)
            half = jnp.asarray(0.5, dtype=theta.dtype)
            use_left = (theta < half) | (
                (theta == half) & jnp.asarray(left, dtype=jnp.bool_)
            )
            return jnp.where(use_left, left_slope, right_slope)
        if self.mode == "bridge" and self.brownian is None:
            query = _clock_scalar(t, "t").astype(self.t0.dtype)
            _, inv_dt = _normalized_coordinate(query, self.t0, self.t1)
            return _scalar_for_leaf(inv_dt, self.y0) * (self.y1 - self.y0)
        raise NotImplementedError(
            "Brownian-driven stochastic delay interpolants are not pathwise differentiable."
        )


def _unpack_stochastic_local_data(local_data: Any, /) -> StochasticDelayLocalData:
    if isinstance(local_data, StochasticDelayLocalData):
        return local_data
    if isinstance(local_data, tuple) and len(local_data) == 4:
        y0, y1, drift, diffusion_at_t0 = local_data
        return StochasticDelayLocalData(
            y0=jnp.asarray(y0),
            y1=jnp.asarray(y1),
            drift=jnp.asarray(drift),
            diffusion_at_t0=jnp.asarray(diffusion_at_t0),
        )
    raise TypeError(
        "StochasticDelayLocalInterpolation local_data must be a "
        "StochasticDelayLocalData or a (y0, y1, drift, diffusion_at_t0) tuple."
    )


def _build_local_interpolation(
    interpolation_cls: type[AbstractLocalInterpolation],
    t0: Array,
    t1: Array,
    local_data: Any,
    context: Any,
    /,
) -> AbstractLocalInterpolation:
    if context is not None:
        if not issubclass(interpolation_cls, StochasticDelayLocalInterpolation):
            raise TypeError(
                "interpolation_context is only supported for StochasticDelayLocalInterpolation."
            )
        return interpolation_cls.from_local_data_with_context(t0, t1, local_data, context)
    return interpolation_cls.from_local_data(t0, t1, local_data)


@final
class EmptyDelayHistory(StrictModule):
    """Shape-correct accepted-history placeholder before the first accepted step."""

    value: Array
    derivative_value: Array | None = None

    def evaluate(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        del time, left, active
        return self.value

    def derivative(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        del time, left, active
        if self.derivative_value is None:
            return jnp.zeros_like(self.value)
        return self.derivative_value

    def _evaluate_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        del time, left, active
        return self.value, jnp.asarray(True, dtype=jnp.bool_)

    def _derivative_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        del time, left, active
        val = (
            jnp.zeros_like(self.value)
            if self.derivative_value is None
            else self.derivative_value
        )
        return val, jnp.asarray(True, dtype=jnp.bool_)


@final
class DenseDelayHistory(StrictModule):
    """Native local interpolants for accepted temporal solver steps."""

    starts: Array
    ends: Array
    infos: Any
    size: Array
    capacity: int = eqx.field(static=True)
    interpolation_cls: type[AbstractLocalInterpolation] = eqx.field(static=True)
    interpolation_context: Any = None

    @classmethod
    def allocate(
        cls,
        *,
        time: ArrayLike,
        dense_info_structure: Any,
        capacity: int,
        interpolation_cls: type[AbstractLocalInterpolation],
        interpolation_context: Any = None,
    ) -> DenseDelayHistory:
        cap = positive_integer(capacity, "capacity")
        interp_cls = _validate_interpolation_cls(interpolation_cls)
        clock_time = _clock_scalar(time, "time")

        def allocate_leaf(value: Any) -> object:
            if eqx.is_array(value) or isinstance(value, jax.ShapeDtypeStruct):
                return jnp.zeros((cap,) + value.shape, dtype=value.dtype)
            return value

        return cls(
            starts=jnp.full((cap,), jnp.inf, dtype=clock_time.dtype),
            ends=jnp.full((cap,), clock_time, dtype=clock_time.dtype),
            infos=jax.tree.map(allocate_leaf, dense_info_structure),
            size=jnp.asarray(0, dtype=jnp.int32),
            capacity=cap,
            interpolation_cls=interp_cls,
            interpolation_context=interpolation_context,
        )

    def _append_at(
        self, index: Array, t0: ArrayLike, t1: ArrayLike, dense_info: Any, /
    ) -> DenseDelayHistory:
        start = _clock_scalar(t0, "t0").astype(self.starts.dtype)
        end = _clock_scalar(t1, "t1").astype(self.ends.dtype)

        def write(buffer: Any, value: Any) -> object:
            if _is_history_buffer(buffer, self.capacity):
                return buffer.at[index].set(value)
            return buffer

        infos = jax.tree.map(write, self.infos, dense_info)
        return eqx.tree_at(
            lambda history: (
                history.starts,
                history.ends,
                history.infos,
                history.size,
            ),
            self,
            (
                self.starts.at[index].set(start),
                self.ends.at[index].set(end),
                infos,
                index + jnp.int32(1),
            ),
        )

    def _append_unchecked(
        self, t0: ArrayLike, t1: ArrayLike, dense_info: Any, /
    ) -> DenseDelayHistory:
        """Append without host-callback capacity checks (for guarded solver loops)."""
        safe_index = jnp.minimum(self.size, jnp.int32(self.capacity - 1))
        return self._append_at(safe_index, t0, t1, dense_info)

    def _append_conditional(
        self, t0: ArrayLike, t1: ArrayLike, dense_info: Any, predicate: Array, /
    ) -> DenseDelayHistory:
        """Conditionally append one segment in place via ``write_once`` (no ``lax.cond`` copy)."""
        safe_index = jnp.minimum(self.size, jnp.int32(self.capacity - 1))
        start = _clock_scalar(t0, "t0").astype(self.starts.dtype)
        end = _clock_scalar(t1, "t1").astype(self.ends.dtype)
        pred = jnp.asarray(predicate, dtype=jnp.bool_)

        def write(buffer: Any, value: Any) -> object:
            if _is_history_buffer(buffer, self.capacity):
                return write_once(buffer, safe_index, value, pred)
            return buffer

        infos = jax.tree.map(write, self.infos, dense_info)
        return eqx.tree_at(
            lambda history: (
                history.starts,
                history.ends,
                history.infos,
                history.size,
            ),
            self,
            (
                write_once(self.starts, safe_index, start, pred),
                write_once(self.ends, safe_index, end, pred),
                infos,
                self.size + pred.astype(jnp.int32),
            ),
        )

    def append(
        self, t0: ArrayLike, t1: ArrayLike, dense_info: Any, /
    ) -> DenseDelayHistory:
        index = eqx.error_if(
            self.size,
            self.size >= self.capacity,
            "Native delay history exhausted its configured capacity.",
        )
        return self._append_at(index, t0, t1, dense_info)

    def append_interpolation(
        self, interpolation: AbstractLocalInterpolation, /
    ) -> DenseDelayHistory:
        """Append one accepted native :class:`AbstractLocalInterpolation` segment."""
        if not isinstance(interpolation, self.interpolation_cls):
            raise TypeError(
                f"Expected {self.interpolation_cls.__name__}; "
                f"got {type(interpolation).__name__}."
            )
        return self.append(
            interpolation.t0, interpolation.t1, interpolation.to_local_data()
        )

    def _interpolation_core(
        self,
        time: Array,
        left: bool,
        /,
        *,
        active: Array | None = None,
        check: bool = True,
    ) -> tuple[AbstractLocalInterpolation, Array, Array]:
        _validate_left(left)
        query_raw = _clock_scalar(time, "time").astype(self.starts.dtype)
        is_active = (
            jnp.asarray(True, dtype=jnp.bool_)
            if active is None
            else jnp.asarray(active, dtype=jnp.bool_)
        )
        is_empty = self.size <= jnp.int32(0)
        empty_err = is_active & is_empty
        if check:
            query_raw = eqx.error_if(
                query_raw,
                empty_err,
                "Cannot evaluate an empty delay history.",
            )
        last_index = jnp.maximum(self.size - jnp.int32(1), jnp.int32(0))
        fallback_t = self.ends[0]
        earliest = jnp.where(is_empty, fallback_t, self.starts[0])
        latest = jnp.where(is_empty, fallback_t, self.ends[last_index])
        scale = jnp.maximum(
            jnp.asarray(1.0, dtype=latest.dtype),
            jnp.maximum(
                jnp.abs(query_raw), jnp.maximum(jnp.abs(earliest), jnp.abs(latest))
            ),
        )
        tolerance = (
            jnp.asarray(100.0, dtype=latest.dtype) * jnp.finfo(latest.dtype).eps * scale
        )
        oob_err = (
            is_active
            & (~is_empty)
            & ((query_raw < earliest - tolerance) | (query_raw > latest + tolerance))
        )
        if check:
            query_raw = eqx.error_if(
                query_raw,
                oob_err,
                "A delayed query lies outside accepted delay history.",
            )
        active_query = jnp.where(is_active & (~is_empty), query_raw, earliest)
        query = jnp.clip(active_query, earliest, latest)
        index = jnp.where(
            is_empty,
            jnp.int32(0),
            _select_history_index(self.starts, last_index, query, left),
        )
        seg_t0 = jnp.where(is_empty, fallback_t, self.starts[index])
        seg_t1 = jnp.where(is_empty, fallback_t, self.ends[index])
        query = jnp.clip(query, seg_t0, seg_t1)

        def gather(buffer: Any) -> object:
            return buffer[index] if _is_history_buffer(buffer, self.capacity) else buffer

        local_data = jax.tree.map(gather, self.infos)
        interpolation = _build_local_interpolation(
            self.interpolation_cls,
            seg_t0,
            seg_t1,
            local_data,
            self.interpolation_context,
        )
        valid = (~empty_err) & (~oob_err)
        return interpolation, query, valid

    def _interpolation(
        self, time: Array, left: bool, /, *, active: Array | None = None
    ) -> tuple[AbstractLocalInterpolation, Array]:
        interpolation, query, _ = self._interpolation_core(
            time, left, active=active, check=True
        )
        return interpolation, query

    def evaluate(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        interpolation, query = self._interpolation(time, left, active=active)
        return _require_array_value(
            interpolation.evaluate(query, left=left), "DenseDelayHistory.evaluate"
        )

    def derivative(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        interpolation, query = self._interpolation(time, left, active=active)
        return _require_array_value(
            interpolation.derivative(query, left=left), "DenseDelayHistory.derivative"
        )

    def _evaluate_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        interpolation, query, valid = self._interpolation_core(
            time, left, active=active, check=False
        )
        value = _require_array_value(
            interpolation.evaluate(query, left=left), "DenseDelayHistory.evaluate"
        )
        return value, valid

    def _derivative_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        interpolation, query, valid = self._interpolation_core(
            time, left, active=active, check=False
        )
        value = _require_array_value(
            interpolation.derivative(query, left=left), "DenseDelayHistory.derivative"
        )
        return value, valid

    def values(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.evaluate(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])

    def derivatives(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.derivative(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])


@final
class RollingDelayHistory(StrictModule):
    """Circular native interpolants for the live accepted-delay window.

    Physical storage may wrap. ``start`` and ``size`` define the logical oldest-to-
    newest order, and entries are evicted only once their end lies strictly before
    ``new_end - maximum_lag``. An append that cannot evict enough entries preserves
    the existing buffer and records ``overflowed`` for the solver driver.
    """

    starts: Array
    ends: Array
    interpolation_ends: Array
    infos: Any
    start: Array
    size: Array
    overflowed: Array
    max_size: Array
    num_evictions: Array
    overflow_time: Array
    visible_end: Array
    maximum_lag: Array
    capacity: int = eqx.field(static=True)
    interpolation_cls: type[AbstractLocalInterpolation] = eqx.field(static=True)
    interpolation_context: Any = None

    @classmethod
    def allocate(
        cls,
        *,
        time: ArrayLike,
        dense_info_structure: Any,
        capacity: int,
        interpolation_cls: type[AbstractLocalInterpolation],
        maximum_lag: ArrayLike,
        interpolation_context: Any = None,
    ) -> RollingDelayHistory:
        cap = positive_integer(capacity, "capacity")
        interp_cls = _validate_interpolation_cls(interpolation_cls)
        clock_time = _clock_scalar(time, "time")
        lag = _clock_scalar(maximum_lag, "maximum_lag").astype(clock_time.dtype)

        def allocate_leaf(value: Any) -> object:
            if eqx.is_array(value) or isinstance(value, jax.ShapeDtypeStruct):
                return jnp.zeros((cap,) + value.shape, dtype=value.dtype)
            return value

        return cls(
            starts=jnp.full((cap,), jnp.inf, dtype=clock_time.dtype),
            ends=jnp.full((cap,), clock_time, dtype=clock_time.dtype),
            interpolation_ends=jnp.full((cap,), clock_time, dtype=clock_time.dtype),
            infos=jax.tree.map(allocate_leaf, dense_info_structure),
            start=jnp.asarray(0, dtype=jnp.int32),
            size=jnp.asarray(0, dtype=jnp.int32),
            max_size=jnp.asarray(0, dtype=jnp.int32),
            num_evictions=jnp.asarray(0, dtype=jnp.int32),
            overflow_time=clock_time,
            visible_end=clock_time,
            overflowed=jnp.asarray(False, dtype=jnp.bool_),
            maximum_lag=lag,
            capacity=cap,
            interpolation_cls=interp_cls,
            interpolation_context=interpolation_context,
        )

    def _physical_indices(self) -> Array:
        offsets = jnp.arange(self.capacity, dtype=jnp.int32)
        return (self.start + offsets) % jnp.int32(self.capacity)

    @property
    def logical_starts(self) -> Array:
        offsets = jnp.arange(self.capacity, dtype=jnp.int32)
        physical = self._physical_indices()
        return jnp.where(
            offsets < self.size,
            self.starts[physical],
            jnp.asarray(jnp.inf, dtype=self.starts.dtype),
        )

    @property
    def logical_ends(self) -> Array:
        offsets = jnp.arange(self.capacity, dtype=jnp.int32)
        physical = self._physical_indices()
        visible = jnp.minimum(self.ends[physical], self.visible_end)
        return jnp.where(
            offsets < self.size,
            visible,
            jnp.asarray(jnp.inf, dtype=self.ends.dtype),
        )

    @property
    def allocated_bytes(self) -> int:
        """Static bytes occupied by circular array storage."""
        leaves = (
            self.starts,
            self.ends,
            self.interpolation_ends,
            *jax.tree.leaves(self.infos),
        )
        return sum(
            leaf.size * leaf.dtype.itemsize for leaf in leaves if eqx.is_array(leaf)
        )

    @property
    def retained_interval(self) -> tuple[Array, Array]:
        """Closed interval available for dense evaluation."""
        oldest = jnp.take_along_axis(
            self.starts,
            self.start[..., None],
            axis=-1,
        )[..., 0]
        lower = jnp.where(self.size > jnp.int32(0), oldest, self.visible_end)
        return lower, self.visible_end

    def append(
        self, t0: ArrayLike, t1: ArrayLike, dense_info: Any, /
    ) -> RollingDelayHistory:
        start_time = _clock_scalar(t0, "t0").astype(self.starts.dtype)
        end_time = _clock_scalar(t1, "t1").astype(self.ends.dtype)
        cutoff = end_time - self.maximum_lag
        sg_interp_ends = jax.lax.stop_gradient(self.interpolation_ends)
        sg_cutoff = jax.lax.stop_gradient(cutoff)
        cap_i = jnp.int32(self.capacity)
        zero_i = jnp.int32(0)
        one_i = jnp.int32(1)
        one_c = jnp.asarray(1.0, dtype=sg_interp_ends.dtype)
        eps_c = (
            jnp.asarray(100.0, dtype=sg_interp_ends.dtype)
            * jnp.finfo(sg_interp_ends.dtype).eps
        )
        abs_cutoff = jnp.abs(sg_cutoff)

        def _prune_cond(carry: tuple[Array, Array, Array]) -> Array:
            cur_start, cur_size, _ = carry
            end_val = sg_interp_ends[cur_start]
            scale = jnp.maximum(one_c, jnp.maximum(abs_cutoff, jnp.abs(end_val)))
            return (cur_size > zero_i) & (end_val < sg_cutoff - eps_c * scale)

        def _prune_body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
            cur_start, cur_size, pruned = carry
            return (cur_start + one_i) % cap_i, cur_size - one_i, pruned + one_i

        retained_start, retained_size, prune_count = jax.lax.while_loop(
            _prune_cond, _prune_body, (self.start, self.size, zero_i)
        )
        can_append = retained_size < cap_i
        write_index = (retained_start + retained_size) % cap_i

        def write(buffer: Any, value: Any) -> object:
            if not _is_history_buffer(buffer, self.capacity):
                return buffer
            return write_once(buffer, write_index, value, can_append)

        infos = jax.tree.map(write, self.infos, dense_info)
        starts = write(self.starts, start_time)
        ends = write(self.ends, end_time)
        interp_ends = write(self.interpolation_ends, end_time)
        next_size = retained_size + can_append.astype(jnp.int32)
        return eqx.tree_at(
            lambda history: (
                history.starts,
                history.ends,
                history.interpolation_ends,
                history.infos,
                history.start,
                history.size,
                history.max_size,
                history.num_evictions,
                history.overflowed,
                history.overflow_time,
                history.visible_end,
            ),
            self,
            (
                starts,
                ends,
                interp_ends,
                infos,
                retained_start,
                next_size,
                jnp.maximum(self.max_size, next_size),
                self.num_evictions + prune_count,
                self.overflowed | ~can_append,
                jnp.where(can_append, self.overflow_time, end_time),
                jnp.where(can_append, end_time, self.visible_end),
            ),
        )

    def append_interpolation(
        self, interpolation: AbstractLocalInterpolation, /
    ) -> RollingDelayHistory:
        """Append one accepted native :class:`AbstractLocalInterpolation` segment."""
        if not isinstance(interpolation, self.interpolation_cls):
            raise TypeError(
                f"Expected {self.interpolation_cls.__name__}; "
                f"got {type(interpolation).__name__}."
            )
        return self.append(
            interpolation.t0, interpolation.t1, interpolation.to_local_data()
        )

    def with_visible_end(self, final_time: ArrayLike, /) -> RollingDelayHistory:
        """Hide an accepted event-crossing tail without rescaling its interpolant."""
        visible = jnp.minimum(
            self.visible_end,
            _clock_scalar(final_time, "final_time").astype(self.visible_end.dtype),
        )
        return eqx.tree_at(
            lambda history: (history.ends, history.visible_end),
            self,
            (jnp.minimum(self.ends, visible), visible),
        )

    def latest_info(self) -> Any:
        index = (
            self.start + jnp.maximum(self.size - jnp.int32(1), jnp.int32(0))
        ) % jnp.int32(self.capacity)

        def gather(buffer: Any) -> object:
            return buffer[index] if _is_history_buffer(buffer, self.capacity) else buffer

        return jax.tree.map(gather, self.infos)

    def _interpolation_core(
        self,
        time: Array,
        left: bool,
        /,
        *,
        active: Array | None = None,
        check: bool = True,
    ) -> tuple[AbstractLocalInterpolation, Array, Array]:
        _validate_left(left)
        query_raw = _clock_scalar(time, "time").astype(self.starts.dtype)
        is_active = (
            jnp.asarray(True, dtype=jnp.bool_)
            if active is None
            else jnp.asarray(active, dtype=jnp.bool_)
        )
        cap_i = jnp.int32(self.capacity)
        active_count = _ring_searchsorted(
            self.starts,
            self.start,
            self.size,
            self.capacity,
            self.visible_end,
            left=False,
        )
        is_empty = active_count <= jnp.int32(0)
        empty_err = is_active & is_empty
        if check:
            query_raw = eqx.error_if(
                query_raw,
                empty_err,
                "Cannot evaluate an empty delay history.",
            )
        last_offset = jnp.maximum(active_count - jnp.int32(1), jnp.int32(0))
        last_phys = (self.start + last_offset) % cap_i
        fallback_t = self.visible_end
        earliest = jnp.where(is_empty, fallback_t, self.starts[self.start])
        latest = jnp.where(
            is_empty, fallback_t, jnp.minimum(self.ends[last_phys], self.visible_end)
        )
        scale = jnp.maximum(
            jnp.asarray(1.0, dtype=latest.dtype),
            jnp.maximum(
                jnp.abs(query_raw), jnp.maximum(jnp.abs(earliest), jnp.abs(latest))
            ),
        )
        tolerance = (
            jnp.asarray(100.0, dtype=latest.dtype) * jnp.finfo(latest.dtype).eps * scale
        )
        oob_err = (
            is_active
            & (~is_empty)
            & ((query_raw < earliest - tolerance) | (query_raw > latest + tolerance))
        )
        if check:
            query_raw = eqx.error_if(
                query_raw,
                oob_err,
                "A delayed query lies outside retained accepted history.",
            )
        active_query = jnp.where(is_active & (~is_empty), query_raw, earliest)
        query = jnp.clip(active_query, earliest, latest)
        raw_logical = _ring_searchsorted(
            self.starts,
            self.start,
            active_count,
            self.capacity,
            query,
            left=left,
        ) - jnp.int32(1)
        logical_index = jnp.where(
            is_empty, jnp.int32(0), jnp.clip(raw_logical, jnp.int32(0), last_offset)
        )
        index = (self.start + logical_index) % cap_i
        seg_t0 = jnp.where(is_empty, fallback_t, self.starts[index])
        visible_seg_end = jnp.where(
            is_empty, fallback_t, jnp.minimum(self.ends[index], self.visible_end)
        )
        seg_interp_end = jnp.where(is_empty, fallback_t, self.interpolation_ends[index])
        query = jnp.clip(query, seg_t0, visible_seg_end)

        def gather(buffer: Any) -> object:
            return buffer[index] if _is_history_buffer(buffer, self.capacity) else buffer

        local_data = jax.tree.map(gather, self.infos)
        interpolation = _build_local_interpolation(
            self.interpolation_cls,
            seg_t0,
            seg_interp_end,
            local_data,
            self.interpolation_context,
        )
        valid = (~empty_err) & (~oob_err)
        return interpolation, query, valid

    def _interpolation(
        self, time: Array, left: bool, /, *, active: Array | None = None
    ) -> tuple[AbstractLocalInterpolation, Array]:
        interpolation, query, _ = self._interpolation_core(
            time, left, active=active, check=True
        )
        return interpolation, query

    def evaluate(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        interpolation, query = self._interpolation(time, left, active=active)
        return _require_array_value(
            interpolation.evaluate(query, left=left), "RollingDelayHistory.evaluate"
        )

    def derivative(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> Array:
        interpolation, query = self._interpolation(time, left, active=active)
        return _require_array_value(
            interpolation.derivative(query, left=left), "RollingDelayHistory.derivative"
        )

    def _evaluate_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        interpolation, query, valid = self._interpolation_core(
            time, left, active=active, check=False
        )
        value = _require_array_value(
            interpolation.evaluate(query, left=left), "RollingDelayHistory.evaluate"
        )
        return value, valid

    def _derivative_with_validity(
        self, time: Array, /, *, left: bool = True, active: Array | None = None
    ) -> tuple[Array, Array]:
        interpolation, query, valid = self._interpolation_core(
            time, left, active=active, check=False
        )
        value = _require_array_value(
            interpolation.derivative(query, left=left), "RollingDelayHistory.derivative"
        )
        return value, valid

    def values(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.evaluate(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])

    def derivatives(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.derivative(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])


@final
class DelayHistoryView(StrictModule):
    """One composite view combining prehistory with accepted local interpolants."""

    initial_history: DelayHistory
    initial_derivative: DelayHistoryDerivative | None
    args: Any
    initial_time: Array
    computed_history: _ComputedDelayHistory
    state_shape: tuple[int, ...] = eqx.field(static=True)
    geometry: AbstractStateGeometry | None
    derivative_shape: tuple[int, ...] | None = eqx.field(
        static=True,
        default=None,
    )
    checked: bool = eqx.field(static=True, default=True)

    def _eval_initial_value(self, query: Array, /) -> Array:
        value = jnp.asarray(self.initial_history(query, self.args))
        if value.shape != self.state_shape:
            raise ValueError("Delay history changed its declared state shape.")
        return value

    def _eval_initial_derivative(self, query: Array, /) -> Array:
        initial_derivative = self.initial_derivative
        if initial_derivative is None:
            raise RuntimeError("Initial derivative callback is missing.")
        value = jnp.asarray(initial_derivative(query, self.args))
        expected = (
            self.state_shape if self.derivative_shape is None else self.derivative_shape
        )
        if value.shape != expected:
            raise ValueError(
                "Delay history derivative changed its declared tangent shape."
            )
        return value

    def _value_with_validity(
        self, time: Array, /, *, left: bool = True
    ) -> tuple[Array, Array]:
        _validate_left(left)
        use_initial = time <= self.initial_time
        true_b = jnp.asarray(True, dtype=jnp.bool_)

        def from_initial(query: Array) -> tuple[Array, Array]:
            return self._eval_initial_value(query), true_b

        def from_computed(query: Array) -> tuple[Array, Array]:
            return self.computed_history._evaluate_with_validity(
                query, left=left, active=~use_initial
            )

        value, valid = jax.lax.cond(use_initial, from_initial, from_computed, time)
        if self.geometry is not None:
            membership = jnp.asarray(self.geometry.contains(value), dtype=jnp.bool_)
            if membership.shape != ():
                raise ValueError(
                    "State geometry contains() must return a scalar boolean."
                )
            valid = valid & membership
        return value, valid

    def _derivative_with_validity(
        self, time: Array, /, *, left: bool = True
    ) -> tuple[Array, Array]:
        _validate_left(left)
        use_initial = (time < self.initial_time) | (
            (time == self.initial_time) & jnp.asarray(left, dtype=jnp.bool_)
        )
        if self.initial_derivative is None:
            value, valid = self.computed_history._derivative_with_validity(
                time, left=left, active=~use_initial
            )
            return value, valid & (~use_initial)
        true_b = jnp.asarray(True, dtype=jnp.bool_)

        def from_initial(query: Array) -> tuple[Array, Array]:
            return self._eval_initial_derivative(query), true_b

        def from_computed(query: Array) -> tuple[Array, Array]:
            return self.computed_history._derivative_with_validity(
                query, left=left, active=~use_initial
            )

        return jax.lax.cond(use_initial, from_initial, from_computed, time)

    def _values_with_validity(
        self, times: ArrayLike, /, *, left: bool = True
    ) -> tuple[Array, Array]:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values, valid = jax.vmap(lambda time: self._value_with_validity(time, left=left))(
            flat
        )
        return values.reshape(query.shape + values.shape[1:]), jnp.all(valid)

    def _derivatives_with_validity(
        self, times: ArrayLike, /, *, left: bool = True
    ) -> tuple[Array, Array]:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values, valid = jax.vmap(
            lambda time: self._derivative_with_validity(time, left=left)
        )(flat)
        return values.reshape(query.shape + values.shape[1:]), jnp.all(valid)

    def value(self, time: Array, /, *, left: bool = True) -> Array:
        _validate_left(left)
        if not self.checked:
            val, valid = self._value_with_validity(time, left=left)
            return jnp.where(valid, val, jnp.asarray(jnp.nan, dtype=val.dtype))
        use_initial = time <= self.initial_time

        def from_initial(query: Array) -> Array:
            return self._eval_initial_value(query)

        def from_computed(query: Array) -> Array:
            return self.computed_history.evaluate(query, left=left, active=~use_initial)

        value = jax.lax.cond(use_initial, from_initial, from_computed, time)
        if self.geometry is not None:
            membership = jnp.asarray(self.geometry.contains(value), dtype=jnp.bool_)
            if membership.shape != ():
                raise ValueError(
                    "State geometry contains() must return a scalar boolean."
                )
            value = eqx.error_if(
                value,
                ~membership,
                "A delayed history value lies outside state_geometry.",
            )
        return value

    def derivative(self, time: Array, /, *, left: bool = True) -> Array:
        _validate_left(left)
        if not self.checked:
            val, valid = self._derivative_with_validity(time, left=left)
            return jnp.where(valid, val, jnp.asarray(jnp.nan, dtype=val.dtype))
        use_initial = (time < self.initial_time) | (
            (time == self.initial_time) & jnp.asarray(left, dtype=jnp.bool_)
        )
        if self.initial_derivative is None:
            value = self.computed_history.derivative(time, left=left, active=~use_initial)
            return eqx.error_if(
                value,
                use_initial,
                "Delay history does not define a derivative callback.",
            )

        def from_initial(query: Array) -> Array:
            return self._eval_initial_derivative(query)

        def from_computed(query: Array) -> Array:
            return self.computed_history.derivative(query, left=left, active=~use_initial)

        return jax.lax.cond(use_initial, from_initial, from_computed, time)

    def values(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.value(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])

    def derivatives(self, times: ArrayLike, /, *, left: bool = True) -> Array:
        query = jnp.asarray(times)
        flat = query.reshape((-1,))
        values = jax.vmap(lambda time: self.derivative(time, left=left))(flat)
        return values.reshape(query.shape + values.shape[1:])


def _validated_dense_delay_query(
    query_times: ArrayLike,
    left: bool,
    lower_time: Array,
    final_time: Array,
    /,
    *,
    message: str = (
        "Dense delay query times must lie within the solved interval "
        "(the available solved interval for rolling history)."
    ),
) -> Array:
    _validate_left(left)
    query = jnp.asarray(query_times)
    if jnp.iscomplexobj(query):
        raise TypeError("Dense delay query times must be real-valued.")
    if query.size == 0:
        raise ValueError("Dense delay query times must be non-empty.")
    query = query.astype(jnp.float64)
    query = eqx.error_if(
        query,
        ~jnp.all(jnp.isfinite(query)),
        "Dense delay query times must be finite.",
    )
    return _snap_and_validate_query_bounds(query, lower_time, final_time, message)


@final
class DelayDenseInterpolation(StrictModule):
    """Dense values from a solved delay interval."""

    history: DelayHistoryView
    final_time: Array
    lower_time: Array | None = None

    @property
    def computed_history(self) -> DenseDelayHistory | RollingDelayHistory:
        """Accepted local interpolants backing this dense solution."""
        computed = self.history.computed_history
        if not isinstance(computed, (DenseDelayHistory, RollingDelayHistory)):
            raise TypeError(
                "DelayDenseInterpolation requires a DenseDelayHistory or RollingDelayHistory."
            )
        return computed

    @eqx.filter_jit
    def evaluate(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> Array:
        lower = (
            self.history.initial_time
            if self.lower_time is None
            else jnp.asarray(self.lower_time)
        )
        query = _validated_dense_delay_query(query_times, left, lower, self.final_time)
        return self.history.values(query, left=left)

    @eqx.filter_jit
    def derivative(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> Array:
        """Evaluate one-sided derivatives of the accepted dense solution."""
        lower = (
            self.history.initial_time
            if self.lower_time is None
            else jnp.asarray(self.lower_time)
        )
        query = _validated_dense_delay_query(query_times, left, lower, self.final_time)
        return self.history.derivatives(query, left=left)


def interpolation_derivative_supported(interpolation_cls: Any, /) -> bool:
    """Whether a native local interpolation class supports pathwise time derivatives."""
    return (
        isinstance(interpolation_cls, type)
        and issubclass(interpolation_cls, AbstractLocalInterpolation)
        and interpolation_cls is not AbstractLocalInterpolation
        and not issubclass(interpolation_cls, StochasticDelayLocalInterpolation)
    )


__all__ = [
    "DelayDenseInterpolation",
    "DelayHistoryView",
    "DenseDelayHistory",
    "EmptyDelayHistory",
    "RollingDelayHistory",
    "StochasticDelayInterpolationContext",
    "StochasticDelayInterpolationMode",
    "StochasticDelayLocalData",
    "StochasticDelayLocalInterpolation",
    "interpolation_derivative_supported",
]
