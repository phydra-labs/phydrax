#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Phydrax-native gradient transformations and passive optional Optax interop."""

from __future__ import annotations

import sys
from collections.abc import Callable
from math import isfinite, log
from types import ModuleType
from typing import Any, cast, Generic, NamedTuple, Protocol, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from phydrax.typing import PyTree

from .._dtype_names import inexact_result_type
from .._tree_math import (
    tree_allfinite,
    tree_inner,
    tree_negative,
    tree_where,
)
from ._group_layout import OptimizerGroupLayout
from ._iterative._globalization import (
    strong_wolfe_line_search,
    StrongWolfeLineSearch,
)
from ._lbfgs_kernel import (
    admit_lbfgs_pair,
    append_lbfgs_pair,
    initial_lbfgs_history,
    lbfgs_direction,
    lbfgs_pair_curvature,
    LBFGSHistory,
)


type OptState = PyTree[Any]
type Updates = PyTree[Array]
type Params = PyTree[Array]
type ScalarOrSchedule = float | Callable[[Array], Array]


class TransformInitFn(Protocol):
    """Callable initializing transformation state from a parameter PyTree."""

    def __call__(self, params: Params) -> OptState: ...


class TransformUpdateFn(Protocol):
    """Callable transforming gradients and advancing optimizer state."""

    def __call__(
        self, updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, OptState]: ...


class TransformUpdateExtraArgsFn(Protocol):
    """Callable transforming gradients with extra keyword arguments."""

    def __call__(
        self,
        updates: Updates,
        state: OptState,
        params: Params | None = None,
        **extra_args: Any,
    ) -> tuple[Updates, OptState]: ...


class GradientTransformationLike(Protocol):
    """Structural protocol satisfied by native and Optax transformations."""

    @property
    def init(self) -> TransformInitFn: ...

    @property
    def update(self) -> TransformUpdateFn: ...


class GradientTransformationExtraArgsLike(GradientTransformationLike, Protocol):
    """Structural protocol satisfied by native and Optax extra-args transforms."""

    @property
    def update(self) -> TransformUpdateExtraArgsFn: ...


class EmptyState(NamedTuple):
    """Stateless placeholder for pure gradient transformations."""


class AdamState(NamedTuple):
    """Step counter and first/second exponential moving moments for Adam/AdamW."""

    count: Array
    mu: PyTree[Array]
    nu: PyTree[Array]


class TraceState(NamedTuple):
    """Momentum trace buffer for SGD with momentum."""

    trace: PyTree[Array]


class RpropState(NamedTuple):
    """Per-coordinate step sizes and previous effective gradients for iRprop-."""

    step_sizes: PyTree[Array]
    prev_gradients: PyTree[Array]


class ScaleByScheduleState(NamedTuple):
    """Step counter for scheduled learning-rate transformations."""

    count: Array


class MaskedState(NamedTuple):
    """Wrapper state for masked gradient transformations."""

    inner_state: OptState


class BacktrackingLineSearchState(NamedTuple):
    """State recorded by a backtracking line-search transformation."""

    learning_rate: Array
    value: Array
    grad: PyTree[Array]
    evaluations: Array


class ZoomLineSearchState(NamedTuple):
    """State recorded by a strong-Wolfe bracket-and-zoom line search."""

    learning_rate: Array
    value: Array
    grad: PyTree[Array]
    evaluations: Array
    accepted: Array


class LBFGSState(NamedTuple):
    """Secant history, previous point/gradient, and optional line-search state."""

    count: Array
    history: LBFGSHistory
    prev_params: PyTree[Array]
    prev_grad: PyTree[Array]
    line_search: ZoomLineSearchState | None


_UpdateFnT = TypeVar("_UpdateFnT", bound=Callable[..., tuple[Updates, OptState]])


class GradientTransformation(NamedTuple, Generic[_UpdateFnT]):
    """Pair of pure ``(init, update)`` functions transforming parameter gradients."""

    init: TransformInitFn
    update: _UpdateFnT


class GradientTransformationExtraArgs(GradientTransformation[TransformUpdateExtraArgsFn]):
    """Gradient transformation whose ``update`` accepts extra keyword arguments."""


# ------------------------------------------------ passive optional optax interop


def _loaded_optax() -> ModuleType | None:
    """Return the already-loaded ``optax`` module without ever importing it."""
    module = sys.modules.get("optax")
    return module if isinstance(module, ModuleType) else None


def _optax_types(*names: str) -> tuple[type, ...]:
    module = _loaded_optax()
    if module is None:
        return ()
    namespace = module.__dict__
    found: list[type] = []
    for name in names:
        candidate = namespace.get(name)
        if isinstance(candidate, type):
            found.append(candidate)
    return tuple(found)


def is_gradient_transformation(obj: object, /) -> bool:
    """Return whether ``obj`` is a native or (if loaded) Optax transformation."""
    return isinstance(
        obj,
        (
            GradientTransformation,
            *_optax_types("GradientTransformation", "GradientTransformationExtraArgs"),
        ),
    )


def is_extra_args_transformation(obj: object, /) -> bool:
    """Return whether ``obj`` is an extra-args native or (if loaded) Optax transform."""
    return isinstance(
        obj,
        (
            GradientTransformationExtraArgs,
            *_optax_types("GradientTransformationExtraArgs"),
        ),
    )


def _objective_gradient_argument(
    transformation: GradientTransformationLike, gradient: Updates, /
) -> Updates:
    # Optax line searches conjugate the raw JAX derivative internally when
    # computing a real directional slope; native searches take a Euclidean gradient.
    if isinstance(transformation, GradientTransformation):
        return gradient
    return jax.tree.map(jnp.conj, gradient)


def require_gradient_transformation(obj: object, /, *, name: str = "optimizer") -> Any:
    """Validate that ``obj`` is a native or loaded Optax gradient transformation."""
    if not is_gradient_transformation(obj):
        raise TypeError(
            f"{name} must be a Phydrax GradientTransformation or Optax transformation."
        )
    return obj


def line_search_state_types() -> tuple[type, ...]:
    """Return native and (if loaded) Optax line-search state container types."""
    return (
        BacktrackingLineSearchState,
        ZoomLineSearchState,
        *_optax_types(
            "ScaleByBacktrackingLinesearchState",
            "ScaleByZoomLinesearchState",
        ),
    )


def has_line_search_state(
    optimizer: GradientTransformationLike, parameters: Params, /
) -> bool:
    """Return whether ``optimizer.init(parameters)`` carries a line-search state."""
    state_types = line_search_state_types()
    state = jax.eval_shape(optimizer.init, parameters)
    leaves = jax.tree_util.tree_leaves(
        state,
        is_leaf=lambda value: isinstance(value, state_types),
    )
    return any(isinstance(value, state_types) for value in leaves)


def line_search_accepted(optimizer_state: OptState, /) -> Array:
    """Return whether every line search accepted its step or stationary no-op."""
    state_types = line_search_state_types()
    accepted = jnp.asarray(True, dtype=jnp.bool_)
    for state in jax.tree_util.tree_leaves(
        optimizer_state,
        is_leaf=lambda value: isinstance(value, state_types),
    ):
        if isinstance(state, ZoomLineSearchState):
            rate = state.learning_rate
            accepted = accepted & jnp.all(
                state.accepted & jnp.isfinite(rate) & (rate >= 0)
            )
        elif isinstance(state, state_types):
            # Optax line-search NamedTuples carry ``learning_rate`` on the validated type.
            rate = jnp.asarray(cast(Any, state).learning_rate)
            zero = jnp.zeros((), dtype=rate.dtype)
            accepted = accepted & jnp.all(jnp.isfinite(rate) & (rate > zero))
    return accepted


# -------------------------------------------------------------- numeric helpers


def _require_finite_real(value: float, name: str, /) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite real number.")
    scalar = float(value)
    if not isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


# Adapted from Optax 0.2.9, optax/_src/numerics.py.
# Copyright 2021 DeepMind Technologies Limited. Apache-2.0; see LICENSES/OPTAX-APACHE-2.0.txt.
def safe_increment(count: ArrayLike) -> Array:
    """Increment a scalar counter by 1 without overflowing its dtype."""
    value = jnp.asarray(count)
    dtype = value.dtype
    if jnp.issubdtype(dtype, jnp.integer):
        maximum = jnp.asarray(jnp.iinfo(dtype).max, dtype=dtype)
    elif jnp.issubdtype(dtype, jnp.floating):
        maximum = jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)
    else:
        raise ValueError(
            f"safe_increment requires an integer or floating dtype, got {dtype}."
        )
    one = jnp.asarray(1, dtype=dtype)
    return jnp.where(value < maximum, value + one, maximum)


def safe_int32_increment(count: ArrayLike) -> Array:
    """Increment an ``int32`` counter by 1 without overflowing."""
    return safe_increment(jnp.asarray(count, dtype=jnp.int32))


def apply_updates(params: Params, updates: Updates) -> Params:
    """Add ``updates`` at promoted precision, then restore each parameter dtype."""

    def _add(parameter: Any, update: Any) -> Any:
        if parameter is None:
            return None
        if update is None:
            return parameter
        parameter_ = jnp.asarray(parameter)
        return jnp.add(parameter_, update).astype(parameter_.dtype)

    return jax.tree.map(_add, params, updates, is_leaf=lambda value: value is None)


def _component_max(leaf: Array, dtype: DTypeLike, /) -> Array:
    real = jnp.real(leaf).astype(dtype)
    zero = jnp.zeros((), dtype=dtype)
    maximum = jnp.max(jnp.abs(real), initial=zero)
    if jnp.iscomplexobj(leaf):
        imag = jnp.imag(leaf).astype(dtype)
        maximum = jnp.maximum(maximum, jnp.max(jnp.abs(imag), initial=zero))
    return maximum


def _normalized_square(leaf: Array, divisor: Array, /) -> Array:
    real = jnp.real(leaf).astype(divisor.dtype) / divisor
    squared = jnp.sum(real * real)
    if jnp.iscomplexobj(leaf):
        imag = jnp.imag(leaf).astype(divisor.dtype) / divisor
        squared = squared + jnp.sum(imag * imag)
    return squared


# --------------------------------------------------------------- combinators


def identity() -> GradientTransformation:
    """Return a stateless no-op gradient transformation."""

    def init_fn(params: Params) -> EmptyState:
        del params
        return EmptyState()

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, EmptyState]:
        del state, params
        return updates, EmptyState()

    return GradientTransformation(init_fn, update_fn)


def scale(step_size: float) -> GradientTransformation:
    """Scale every update leaf by a fixed finite scalar ``step_size``."""
    factor = _require_finite_real(step_size, "step_size")

    def init_fn(params: Params) -> EmptyState:
        del params
        return EmptyState()

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, EmptyState]:
        del state, params

        def _scale(leaf: Any) -> Array:
            array = jnp.asarray(leaf)
            return jnp.asarray(factor, dtype=array.dtype) * array

        return jax.tree.map(_scale, updates), EmptyState()

    return GradientTransformation(init_fn, update_fn)


def _scale_by_learning_rate(learning_rate: ScalarOrSchedule, /) -> GradientTransformation:
    if not callable(learning_rate):
        rate = _require_finite_real(learning_rate, "learning_rate")
        if rate < 0.0:
            raise ValueError("learning_rate must be nonnegative.")
        return scale(-rate)

    def init_fn(params: Params) -> ScaleByScheduleState:
        del params
        return ScaleByScheduleState(count=jnp.zeros((), dtype=jnp.int32))

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, ScaleByScheduleState]:
        del params
        if not isinstance(state, ScaleByScheduleState):
            raise TypeError("Scheduled scaling requires a ScaleByScheduleState.")
        rate = jnp.asarray(learning_rate(state.count))

        def _scale(leaf: Any) -> Array:
            array = jnp.asarray(leaf)
            return -jnp.asarray(rate, dtype=array.dtype) * array

        return jax.tree.map(_scale, updates), ScaleByScheduleState(
            count=safe_increment(state.count)
        )

    return GradientTransformation(init_fn, update_fn)


def chain(*transforms: GradientTransformationLike) -> GradientTransformation:
    """Apply a sequence of gradient transformations in order."""
    validated = tuple(
        require_gradient_transformation(transform, name="transforms")
        for transform in transforms
    )
    extra_flags = tuple(
        is_extra_args_transformation(transform) for transform in validated
    )

    def init_fn(params: Params) -> tuple[OptState, ...]:
        return tuple(transform.init(params) for transform in validated)

    if any(extra_flags):

        def update_extra_fn(
            updates: Updates,
            state: OptState,
            params: Params | None = None,
            **extra_args: Any,
        ) -> tuple[Updates, tuple[OptState, ...]]:
            if not isinstance(state, tuple) or len(state) != len(validated):
                raise ValueError(
                    "Chained optimizer state length must match the number of transforms."
                )
            current = updates
            next_states: list[OptState] = []
            for transform, accepts_extra, inner_state in zip(
                validated, extra_flags, state, strict=True
            ):
                if accepts_extra:
                    transform_args = extra_args
                    if "grad" in extra_args and not isinstance(
                        transform, GradientTransformation
                    ):
                        transform_args = {
                            **extra_args,
                            "grad": _objective_gradient_argument(
                                transform, extra_args["grad"]
                            ),
                        }
                    current, next_inner = transform.update(
                        current, inner_state, params, **transform_args
                    )
                else:
                    current, next_inner = transform.update(current, inner_state, params)
                next_states.append(next_inner)
            return current, tuple(next_states)

        return GradientTransformationExtraArgs(init_fn, update_extra_fn)

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, tuple[OptState, ...]]:
        if not isinstance(state, tuple) or len(state) != len(validated):
            raise ValueError(
                "Chained optimizer state length must match the number of transforms."
            )
        current = updates
        next_states: list[OptState] = []
        for transform, inner_state in zip(validated, state, strict=True):
            current, next_inner = transform.update(current, inner_state, params)
            next_states.append(next_inner)
        return current, tuple(next_states)

    return GradientTransformation(init_fn, update_fn)


def clip_by_global_norm(max_norm: float) -> GradientTransformation:
    """Clip the global Euclidean norm of finite updates, preserving leaf dtypes."""
    limit = _require_finite_real(max_norm, "max_norm")
    if limit < 0.0:
        raise ValueError("max_norm must be finite and nonnegative.")

    def init_fn(params: Params) -> EmptyState:
        del params
        return EmptyState()

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, EmptyState]:
        del state, params
        leaves = jax.tree.leaves(updates)
        if not leaves:
            return updates, EmptyState()
        dtype = jnp.result_type(jnp.float32, *(jnp.real(leaf).dtype for leaf in leaves))
        zero = jnp.zeros((), dtype=dtype)
        one = jnp.ones((), dtype=dtype)
        bound = jnp.asarray(limit, dtype=dtype)
        maximum = zero
        for leaf in leaves:
            maximum = jnp.maximum(maximum, _component_max(leaf, dtype))
        maximum = jax.lax.stop_gradient(maximum)
        usable = jnp.isfinite(maximum) & (maximum > zero)
        divisor = jnp.where(usable, maximum, one)
        squared = sum((_normalized_square(leaf, divisor) for leaf in leaves), zero)
        magnitude = jnp.sqrt(jnp.where(usable, squared, one))
        # Compare before forming the norm or a potentially unrepresentable clip factor.
        clipped_scale = bound / magnitude
        exceeded = usable & (maximum > clipped_scale)

        def _clip(leaf: Array) -> Array:
            def rescale(component: Array) -> Array:
                scaled = (component.astype(dtype) / divisor) * clipped_scale
                return jnp.where(exceeded, scaled.astype(component.dtype), component)

            real = rescale(jnp.real(leaf))
            if jnp.iscomplexobj(leaf):
                return jax.lax.complex(real, rescale(jnp.imag(leaf)))
            return real

        return jax.tree.map(_clip, updates), EmptyState()

    return GradientTransformation(init_fn, update_fn)


# ----------------------------------------------------------------- optimizers


def _trace(decay: float, *, nesterov: bool = False) -> GradientTransformation:
    momentum = _require_finite_real(decay, "momentum")
    if momentum < 0.0:
        raise ValueError("momentum must be finite and nonnegative.")

    def init_fn(params: Params) -> TraceState:
        return TraceState(
            trace=jax.tree.map(lambda leaf: jnp.zeros_like(jnp.asarray(leaf)), params)
        )

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, TraceState]:
        del params
        if not isinstance(state, TraceState):
            raise TypeError("Momentum trace updates require a TraceState.")

        def _update_trace(gradient: Any, trace: Array) -> Array:
            g = jnp.asarray(gradient, dtype=trace.dtype)
            return g + jnp.asarray(momentum, dtype=trace.dtype) * trace

        new_trace = jax.tree.map(_update_trace, updates, state.trace)
        if nesterov:
            new_updates = jax.tree.map(
                lambda gradient, trace: (
                    jnp.asarray(gradient, dtype=trace.dtype)
                    + jnp.asarray(momentum, dtype=trace.dtype) * trace
                ),
                updates,
                new_trace,
            )
        else:
            new_updates = new_trace
        return new_updates, TraceState(trace=new_trace)

    return GradientTransformation(init_fn, update_fn)


def sgd(
    learning_rate: ScalarOrSchedule,
    *,
    momentum: float | None = None,
    nesterov: bool = False,
) -> GradientTransformation:
    """Stochastic gradient descent with optional classical or Nesterov momentum."""
    if not isinstance(nesterov, bool):
        raise TypeError("nesterov must be a bool.")
    if nesterov and momentum is None:
        raise ValueError("nesterov momentum requires a non-None momentum value.")
    scaler = _scale_by_learning_rate(learning_rate)
    if momentum is None:
        return scaler
    return chain(_trace(momentum, nesterov=nesterov), scaler)


def _adam_core(
    learning_rate: ScalarOrSchedule,
    /,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1.0e-8,
    weight_decay: float = 0.0,
) -> GradientTransformation:
    """Adam/AdamW core with at least float32 moments and leaf-dtype outputs."""
    if not callable(learning_rate):
        rate_scalar = _require_finite_real(learning_rate, "learning_rate")
        if rate_scalar < 0.0:
            raise ValueError("Adam learning_rate must be finite and nonnegative.")
    else:
        rate_scalar = None
    b1_ = _require_finite_real(b1, "b1")
    b2_ = _require_finite_real(b2, "b2")
    if not (0.0 <= b1_ < 1.0 and 0.0 <= b2_ < 1.0):
        raise ValueError("Adam moment decays must be finite and lie in [0, 1).")
    eps_ = _require_finite_real(eps, "eps")
    if eps_ <= 0.0:
        raise ValueError("Adam epsilon must be finite and positive.")
    decay_ = _require_finite_real(weight_decay, "weight_decay")
    if decay_ < 0.0:
        raise ValueError("AdamW weight_decay must be finite and nonnegative.")

    def first_zeros(parameter: Any) -> Array:
        array = jnp.asarray(parameter)
        dtype = (
            array.dtype
            if array.dtype in (jnp.float64, jnp.complex64, jnp.complex128)
            else jnp.float32
        )
        return jnp.zeros(array.shape, dtype=dtype)

    def second_zeros(parameter: Any) -> Array:
        array = jnp.asarray(parameter)
        dtype = (
            jnp.float64 if array.dtype in (jnp.float64, jnp.complex128) else jnp.float32
        )
        return jnp.zeros(array.shape, dtype=dtype)

    def initialize(params: Params) -> AdamState:
        return AdamState(
            count=jnp.zeros((), dtype=jnp.int32),
            mu=jax.tree.map(first_zeros, params),
            nu=jax.tree.map(second_zeros, params),
        )

    def promote(gradient: Any, moment: Array) -> Array:
        return jnp.asarray(gradient, dtype=moment.dtype)

    def first_moment(gradient: Array, moment: Array) -> Array:
        decay = jnp.asarray(b1_, dtype=moment.dtype)
        weight = jnp.asarray(1.0 - b1_, dtype=moment.dtype)
        return decay * moment + weight * gradient

    def second_moment(gradient: Array, moment: Array) -> Array:
        real = jnp.real(gradient)
        norm_squared = real * real
        if jnp.issubdtype(gradient.dtype, jnp.complexfloating):
            imaginary = jnp.imag(gradient)
            norm_squared = norm_squared + imaginary * imaginary
        decay = jnp.asarray(b2_, dtype=moment.dtype)
        weight = jnp.asarray(1.0 - b2_, dtype=moment.dtype)
        return decay * moment + weight * norm_squared

    def update(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
    ) -> tuple[Updates, AdamState]:
        if not isinstance(state, AdamState):
            raise TypeError("Adam updates require the owning AdamState.")
        if decay_ > 0.0 and params is None:
            raise ValueError("AdamW with positive weight_decay requires params.")
        gradients = jax.tree.map(promote, updates, state.mu)
        first = jax.tree.map(first_moment, gradients, state.mu)
        second = jax.tree.map(second_moment, gradients, state.nu)
        schedule_step = state.count
        count = safe_increment(state.count)
        step_rate = (
            jnp.asarray(learning_rate(schedule_step))
            if callable(learning_rate)
            else rate_scalar
        )

        def correction(decay: float, dtype: DTypeLike) -> Array:
            if decay == 0.0:
                return jnp.ones((), dtype=dtype)
            numeric_count = jnp.asarray(count, dtype=dtype)
            return -jnp.expm1(jnp.asarray(log(decay), dtype=dtype) * numeric_count)

        def rescale_no_decay(
            moment: Array, squared_moment: Array, gradient: Any
        ) -> Array:
            real_dtype = squared_moment.dtype
            first_scale = correction(b1_, real_dtype)
            second_scale = correction(b2_, real_dtype)
            corrected_first = moment / jnp.asarray(first_scale, dtype=moment.dtype)
            corrected_second = squared_moment / second_scale
            denominator = jnp.sqrt(corrected_second) + jnp.asarray(eps_, dtype=real_dtype)
            neg_rate = -jnp.asarray(step_rate, dtype=moment.dtype)
            result = (
                neg_rate * corrected_first / jnp.asarray(denominator, dtype=moment.dtype)
            )
            return jnp.asarray(result, dtype=jnp.asarray(gradient).dtype)

        def rescale_with_decay(
            moment: Array, squared_moment: Array, gradient: Any, parameter: Any
        ) -> Array:
            real_dtype = squared_moment.dtype
            first_scale = correction(b1_, real_dtype)
            second_scale = correction(b2_, real_dtype)
            corrected_first = moment / jnp.asarray(first_scale, dtype=moment.dtype)
            corrected_second = squared_moment / second_scale
            denominator = jnp.sqrt(corrected_second) + jnp.asarray(eps_, dtype=real_dtype)
            direction = corrected_first / jnp.asarray(denominator, dtype=moment.dtype)
            decayed = direction + jnp.asarray(decay_, dtype=moment.dtype) * jnp.asarray(
                parameter, dtype=moment.dtype
            )
            neg_rate = -jnp.asarray(step_rate, dtype=moment.dtype)
            return jnp.asarray(neg_rate * decayed, dtype=jnp.asarray(gradient).dtype)

        if decay_ > 0.0:
            result = jax.tree.map(rescale_with_decay, first, second, updates, params)
        else:
            result = jax.tree.map(rescale_no_decay, first, second, updates)
        return result, AdamState(count=count, mu=first, nu=second)

    # Retain the canonical (AdamState, EmptyState) two-transform chain layout.
    return chain(GradientTransformation(initialize, update), identity())


def adamw(
    learning_rate: ScalarOrSchedule,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1.0e-8,
    weight_decay: float = 1.0e-4,
) -> GradientTransformation:
    """AdamW with decoupled weight decay and at least float32 moments."""
    return _adam_core(
        learning_rate,
        b1=b1,
        b2=b2,
        eps=eps,
        weight_decay=weight_decay,
    )


def _rprop_real_leaf(
    gradient: Array,
    step_size: Array,
    prev_gradient: Array,
    *,
    eta_minus: float,
    eta_plus: float,
    min_step_size: float,
    max_step_size: float,
) -> tuple[Array, Array, Array]:
    dtype = gradient.dtype
    zero = jnp.zeros((), dtype=dtype)
    sign = jnp.sign(gradient)
    previous_sign = jnp.sign(prev_gradient)
    same = (sign != zero) & (sign == previous_sign)
    reversed_ = (sign != zero) & (sign == -previous_sign)
    increased = jnp.minimum(
        step_size * jnp.asarray(eta_plus, dtype=dtype),
        jnp.asarray(max_step_size, dtype=dtype),
    )
    decreased = jnp.maximum(
        step_size * jnp.asarray(eta_minus, dtype=dtype),
        jnp.asarray(min_step_size, dtype=dtype),
    )
    next_step = jnp.where(same, increased, jnp.where(reversed_, decreased, step_size))
    effective_gradient = jnp.where(reversed_, jnp.zeros_like(gradient), gradient)
    update = -next_step * jnp.sign(effective_gradient)
    return update, next_step, effective_gradient


def rprop(
    learning_rate: float,
    *,
    eta_minus: float = 0.5,
    eta_plus: float = 1.2,
    min_step_size: float = 1.0e-6,
    max_step_size: float = 50.0,
) -> GradientTransformation:
    """Resilient backpropagation (iRprop-) with bounded coordinate steps.

    A positive initial learning rate is clipped to the step-size bounds.
    A zero learning rate disables parameter updates.
    """
    lr = _require_finite_real(learning_rate, "learning_rate")
    minus = _require_finite_real(eta_minus, "eta_minus")
    plus = _require_finite_real(eta_plus, "eta_plus")
    min_step = _require_finite_real(min_step_size, "min_step_size")
    max_step = _require_finite_real(max_step_size, "max_step_size")
    if lr < 0.0:
        raise ValueError("rprop learning_rate must be finite and nonnegative.")
    if not 0.0 < minus < 1.0:
        raise ValueError("rprop eta_minus must lie strictly in (0, 1).")
    if plus <= 1.0:
        raise ValueError("rprop eta_plus must be strictly greater than 1.")
    if min_step <= 0.0 or max_step < min_step:
        raise ValueError(
            "rprop step-size bounds must satisfy 0 < min_step_size <= max_step_size."
        )
    if lr == 0.0:
        min_step = 0.0
    initial_step = min(max(lr, min_step), max_step)

    def _init_step(parameter: Any) -> Array:
        array = jnp.asarray(parameter)
        if jnp.issubdtype(array.dtype, jnp.complexfloating):
            return jnp.full_like(array, complex(initial_step, initial_step))
        return jnp.full_like(array, jnp.asarray(initial_step, dtype=array.dtype))

    def init_fn(params: Params) -> RpropState:
        return RpropState(
            step_sizes=jax.tree.map(_init_step, params),
            prev_gradients=jax.tree.map(
                lambda leaf: jnp.zeros_like(jnp.asarray(leaf)), params
            ),
        )

    def _leaf_update(
        gradient: Any, step_size: Array, prev_gradient: Array
    ) -> tuple[Array, Array, Array]:
        g = jnp.asarray(gradient)
        if jnp.issubdtype(g.dtype, jnp.complexfloating):
            u_r, s_r, p_r = _rprop_real_leaf(
                jnp.real(g),
                jnp.real(step_size),
                jnp.real(prev_gradient),
                eta_minus=minus,
                eta_plus=plus,
                min_step_size=min_step,
                max_step_size=max_step,
            )
            u_i, s_i, p_i = _rprop_real_leaf(
                jnp.imag(g),
                jnp.imag(step_size),
                jnp.imag(prev_gradient),
                eta_minus=minus,
                eta_plus=plus,
                min_step_size=min_step,
                max_step_size=max_step,
            )
            return (
                jax.lax.complex(u_r, u_i),
                jax.lax.complex(s_r, s_i),
                jax.lax.complex(p_r, p_i),
            )
        return _rprop_real_leaf(
            g,
            step_size,
            prev_gradient,
            eta_minus=minus,
            eta_plus=plus,
            min_step_size=min_step,
            max_step_size=max_step,
        )

    def update_fn(
        updates: Updates, state: OptState, params: Params | None = None
    ) -> tuple[Updates, RpropState]:
        del params
        if not isinstance(state, RpropState):
            raise TypeError("rprop updates require an RpropState.")
        leaves, treedef = jax.tree.flatten(updates)
        step_leaves = jax.tree.leaves(state.step_sizes)
        prev_leaves = jax.tree.leaves(state.prev_gradients)
        triples = [
            _leaf_update(g, s, p)
            for g, s, p in zip(leaves, step_leaves, prev_leaves, strict=True)
        ]
        next_updates = jax.tree.unflatten(treedef, [t[0] for t in triples])
        next_steps = jax.tree.unflatten(treedef, [t[1] for t in triples])
        next_prevs = jax.tree.unflatten(treedef, [t[2] for t in triples])
        return next_updates, RpropState(step_sizes=next_steps, prev_gradients=next_prevs)

    return GradientTransformation(init_fn, update_fn)


def lbfgs(
    learning_rate: float | None = None,
    *,
    memory_size: int = 10,
    curvature_tolerance: float = 1.0e-12,
    line_search: StrongWolfeLineSearch | None = None,
    use_line_search: bool = True,
) -> GradientTransformationExtraArgs:
    """Native L-BFGS for Euclidean gradients and a real scalar objective.

    For complex parameters pass the conjugate of JAX's gradient, as for other
    Euclidean descent transformations. A supplied ``grad`` extra argument is
    the objective gradient before any earlier transformations in a chain.
    """
    if isinstance(memory_size, bool) or not isinstance(memory_size, int):
        raise TypeError("memory_size must be an int.")
    if memory_size < 1:
        raise ValueError("memory_size must be positive.")
    tol = _require_finite_real(curvature_tolerance, "curvature_tolerance")
    if tol < 0.0:
        raise ValueError("curvature_tolerance must be nonnegative.")
    if not isinstance(use_line_search, bool):
        raise TypeError("use_line_search must be a bool.")
    if learning_rate is not None:
        initial_rate = _require_finite_real(learning_rate, "learning_rate")
        if initial_rate <= 0.0:
            raise ValueError("lbfgs learning_rate must be positive when supplied.")
    else:
        initial_rate = 1.0
    if line_search is not None and not isinstance(line_search, StrongWolfeLineSearch):
        raise TypeError("line_search must be a StrongWolfeLineSearch or None.")
    policy = (
        StrongWolfeLineSearch(
            initial_rate=initial_rate,
            minimum_rate=min(1.0e-12, initial_rate),
            maximum_rate=max(1.0e6, initial_rate),
        )
        if line_search is None
        else line_search
    )
    layout = OptimizerGroupLayout()

    def init_fn(params: Params) -> LBFGSState:
        leaves = jax.tree.leaves(params)
        scalar_dtype = (
            inexact_result_type(*(jnp.real(jnp.asarray(leaf)).dtype for leaf in leaves))
            if leaves
            else jnp.dtype(jnp.float64)
        )
        history = initial_lbfgs_history(params, memory_size, layout, scalar_dtype)
        zeros_tree = jax.tree.map(lambda leaf: jnp.zeros_like(jnp.asarray(leaf)), params)
        line_dtype = jnp.result_type(jnp.float64, scalar_dtype)
        ls_state = (
            ZoomLineSearchState(
                learning_rate=jnp.asarray(policy.initial_rate, dtype=line_dtype),
                value=jnp.asarray(jnp.inf, dtype=line_dtype),
                grad=zeros_tree,
                evaluations=jnp.asarray(0, dtype=jnp.int32),
                accepted=jnp.asarray(False, dtype=jnp.bool_),
            )
            if use_line_search
            else None
        )
        return LBFGSState(
            count=jnp.zeros((), dtype=jnp.int32),
            history=history,
            prev_params=zeros_tree,
            prev_grad=zeros_tree,
            line_search=ls_state,
        )

    def update_fn(
        updates: Updates,
        state: OptState,
        params: Params | None = None,
        **extra_args: Any,
    ) -> tuple[Updates, LBFGSState]:
        if not isinstance(state, LBFGSState):
            raise TypeError("lbfgs updates require an LBFGSState.")
        if params is None:
            raise ValueError("lbfgs updates require current params.")
        gradient = extra_args.get("grad", updates) if use_line_search else updates
        step = jax.tree.map(jnp.subtract, params, state.prev_params)
        grad_change = jax.tree.map(jnp.subtract, gradient, state.prev_grad)
        curvature, step_sq, change_sq = lbfgs_pair_curvature(step, grad_change, layout)
        has_previous = state.count > jnp.zeros((), dtype=state.count.dtype)
        admitted = has_previous & admit_lbfgs_pair(curvature, step_sq, change_sq, tol)
        history = append_lbfgs_pair(
            state.history, step, grad_change, curvature, change_sq, admitted, layout
        )
        direction = lbfgs_direction(updates, history, layout)
        directional = tree_inner(gradient, direction)
        zero = jnp.zeros((), dtype=directional.dtype)
        not_descent = ~(jnp.isfinite(directional) & (directional < zero))
        direction = tree_where(not_descent, tree_negative(gradient), direction)

        if not use_line_search:
            step_updates = jax.tree.map(
                lambda leaf: jnp.asarray(initial_rate, dtype=leaf.dtype) * leaf,
                direction,
            )
            next_state = LBFGSState(
                count=safe_increment(state.count),
                history=history,
                prev_params=params,
                prev_grad=updates,
                line_search=None,
            )
            return step_updates, next_state

        value = extra_args.get("value")
        value_fn = extra_args.get("value_fn")
        if value is None or not callable(value_fn):
            raise ValueError(
                "lbfgs with line search requires value and callable value_fn extra args."
            )
        if state.line_search is None:
            raise TypeError("lbfgs with line search requires line-search state.")
        value_ = jnp.asarray(value, dtype=state.line_search.value.dtype)
        finite_value = jnp.isfinite(value_)
        stationary = jnp.asarray(True)
        for leaf in jax.tree.leaves(gradient):
            stationary = stationary & jnp.all(leaf == 0)
        value_and_grad = jax.value_and_grad(
            lambda candidate: jnp.asarray(value_fn(candidate), dtype=value_.dtype)
        )

        def evaluate(candidate: Params) -> tuple[Array, Updates]:
            candidate_value, candidate_gradient = value_and_grad(candidate)
            return candidate_value, jax.tree.map(jnp.conj, candidate_gradient)

        ls_result = strong_wolfe_line_search(
            evaluate,
            params,
            jnp.where(finite_value, value_, jnp.zeros_like(value_)),
            gradient,
            direction,
            step=lambda base, tangent, rate: jax.tree.map(
                lambda p, d: p + jnp.asarray(rate, dtype=p.dtype) * d,
                base,
                tangent,
            ),
            contains=tree_allfinite,
            policy=policy,
            maximum_evaluations=jnp.where(
                finite_value & ~stationary, policy.maximum_steps, 0
            ),
        )
        step_updates = jax.tree.map(
            lambda leaf: jnp.where(
                ls_result.accepted,
                jnp.asarray(ls_result.rate, dtype=leaf.dtype) * leaf,
                jnp.zeros_like(leaf),
            ),
            direction,
        )
        ls_state = ZoomLineSearchState(
            learning_rate=ls_result.rate.astype(state.line_search.learning_rate.dtype),
            value=jnp.where(ls_result.accepted, ls_result.value, value_),
            grad=ls_result.gradient,
            evaluations=ls_result.evaluations,
            accepted=ls_result.accepted | (finite_value & stationary),
        )
        next_state = LBFGSState(
            count=safe_increment(state.count),
            history=history,
            prev_params=params,
            prev_grad=gradient,
            line_search=ls_state,
        )
        return step_updates, next_state

    return GradientTransformationExtraArgs(init_fn, update_fn)


__all__ = [
    "AdamState",
    "BacktrackingLineSearchState",
    "EmptyState",
    "GradientTransformation",
    "GradientTransformationExtraArgs",
    "GradientTransformationExtraArgsLike",
    "GradientTransformationLike",
    "LBFGSState",
    "MaskedState",
    "OptState",
    "Params",
    "RpropState",
    "ScalarOrSchedule",
    "ScaleByScheduleState",
    "TraceState",
    "TransformInitFn",
    "TransformUpdateExtraArgsFn",
    "TransformUpdateFn",
    "Updates",
    "ZoomLineSearchState",
    "adamw",
    "apply_updates",
    "chain",
    "clip_by_global_norm",
    "has_line_search_state",
    "identity",
    "is_extra_args_transformation",
    "is_gradient_transformation",
    "lbfgs",
    "line_search_accepted",
    "line_search_state_types",
    "require_gradient_transformation",
    "rprop",
    "safe_increment",
    "safe_int32_increment",
    "scale",
    "sgd",
]
