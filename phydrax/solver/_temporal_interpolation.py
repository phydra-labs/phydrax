#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Local and dense trajectory interpolation for native temporal solvers."""

from __future__ import annotations

import abc
from math import prod
from typing import Any, assert_never, final, Literal, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._strict import StrictModule
from .._temporal_precision import TemporalPrecisionPolicy
from .._tree_math import tree_where, validate_inexact_tree


def _clock_scalar(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.iscomplexobj(array):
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


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    """Cast a real clock scalar to match a leaf without upcasting its precision."""
    real_dtype = np.empty((), dtype=leaf.dtype).real.dtype
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _normalized_coordinate(t: ArrayLike, t0: Array, t1: Array, /) -> tuple[Array, Array]:
    """Return ``(theta, inv_dt)`` in clock precision with AD-safe zero-width guards."""
    query = _clock_scalar(t, "t").astype(t0.dtype)
    dt = t1 - t0
    zero_width = dt == jnp.asarray(0.0, dtype=dt.dtype)
    safe_dt = jnp.where(zero_width, jnp.ones_like(dt), dt)
    theta = jnp.where(zero_width, jnp.zeros_like(dt), (query - t0) / safe_dt)
    inv_dt = jnp.where(zero_width, jnp.zeros_like(dt), jnp.ones_like(dt) / safe_dt)
    return theta, inv_dt


def _validate_matching_tree(
    value: PyTree[Any], template: PyTree[Array], name: str, /
) -> PyTree[Array]:
    validated = validate_inexact_tree(value, name=name)
    if jax.tree.structure(validated) != jax.tree.structure(template):
        raise ValueError(f"{name} PyTree structure must match y0.")
    for leaf, ref in zip(
        jax.tree.leaves(validated), jax.tree.leaves(template), strict=True
    ):
        if leaf.shape != ref.shape:
            raise ValueError(
                f"{name} leaf shape {leaf.shape} must match y0 leaf shape {ref.shape}."
            )
        if leaf.dtype != ref.dtype:
            raise TypeError(
                f"{name} leaf dtype {leaf.dtype} must match y0 leaf dtype {ref.dtype}."
            )
    return validated


def polynomial_rk_coeffs(
    y0: PyTree[Any],
    stages: PyTree[Any],
    b_dense: ArrayLike,
    /,
) -> PyTree[Array]:
    """Build ascending ``theta^0..theta^degree`` coefficients from RK stage increments.

    Each leaf of ``stages`` must have shape ``(num_stages, *leaf_shape)`` matching
    the corresponding leaf of ``y0`` and ``b_dense`` of shape ``(num_stages, degree)``.
    Output leaves have shape ``(degree + 1, *leaf_shape)`` preserving every leaf's
    original dtype without upcasting.
    """
    base = validate_inexact_tree(y0, name="y0")
    stage_tree = validate_inexact_tree(stages, name="stages")
    if jax.tree.structure(stage_tree) != jax.tree.structure(base):
        raise ValueError("stages PyTree structure must match y0.")
    terms = _polynomial_rk_terms(stage_tree, b_dense)

    def combine_leaf(base_leaf: Array, terms_leaf: Array) -> Array:
        if terms_leaf.shape[1:] != base_leaf.shape:
            raise ValueError("stages trailing leaf shape must match y0 leaf shape.")
        if terms_leaf.dtype != base_leaf.dtype:
            raise TypeError("stages leaf dtype must match y0 leaf dtype.")
        return jnp.concatenate((base_leaf[None, ...], terms_leaf), axis=0)

    return jax.tree.map(combine_leaf, base, terms)


def _polynomial_rk_terms(stages: PyTree[Array], b_dense: ArrayLike, /) -> PyTree[Array]:
    weights = jnp.asarray(b_dense)
    if weights.ndim != 2 or weights.shape[1] < 1 or jnp.iscomplexobj(weights):
        raise ValueError(
            "b_dense must be a real 2D matrix of shape (num_stages, degree)."
        )
    num_stages, degree = weights.shape

    def combine_leaf(leaf: Array) -> Array:
        if leaf.ndim < 1 or leaf.shape[0] != num_stages:
            raise ValueError("Each stages leaf must have leading dimension num_stages.")
        w_leaf = _scalar_for_leaf(weights, leaf)
        flattened = leaf.reshape((num_stages, -1))
        return (w_leaf.T @ flattened).reshape((degree,) + leaf.shape[1:])

    return jax.tree.map(combine_leaf, stages)


class AbstractLocalInterpolation(StrictModule):
    """Smooth local trajectory interpolant on one solver step ``[t0, t1]``."""

    t0: eqx.AbstractVar[Array]
    t1: eqx.AbstractVar[Array]

    @abc.abstractmethod
    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        """Evaluate the state at ``t``, or the increment ``y(t1) - y(t)``."""
        raise NotImplementedError

    @abc.abstractmethod
    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        """Evaluate the exact time derivative ``dy/dt`` at ``t``."""
        raise NotImplementedError

    @classmethod
    @abc.abstractmethod
    def from_local_data(cls, t0: Array, t1: Array, local_data: Any, /) -> Self:
        """Reconstruct one segment interpolant from stored dense buffer payload."""
        raise NotImplementedError

    @abc.abstractmethod
    def to_local_data(self) -> Any:
        """Extract the time-independent payload stored in a dense segment buffer."""
        raise NotImplementedError


@final
class LocalLinearInterpolation(AbstractLocalInterpolation):
    """Exact linear interpolant on ``[t0, t1]`` between ``y0`` and ``y1``."""

    t0: Array
    t1: Array
    y0: PyTree[Array]
    y1: PyTree[Array]

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
    ) -> None:
        start = _clock_scalar(t0, "t0")
        end = _clock_scalar(t1, "t1").astype(start.dtype)
        y0_tree = validate_inexact_tree(y0, name="y0")
        y1_tree = _validate_matching_tree(y1, y0_tree, "y1")
        self.t0 = start
        self.t1 = end
        self.y0 = y0_tree
        self.y1 = y1_tree

    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        theta0, _ = _normalized_coordinate(t, self.t0, self.t1)
        if t1 is not None:
            theta1, _ = _normalized_coordinate(t1, self.t0, self.t1)
            delta_theta = theta1 - theta0
            return jax.tree.map(
                lambda a, b: _scalar_for_leaf(delta_theta, a) * (b - a),
                self.y0,
                self.y1,
            )
        return jax.tree.map(
            lambda a, b: a + _scalar_for_leaf(theta0, a) * (b - a),
            self.y0,
            self.y1,
        )

    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        _, inv_dt = _normalized_coordinate(t, self.t0, self.t1)
        return jax.tree.map(
            lambda a, b: _scalar_for_leaf(inv_dt, a) * (b - a),
            self.y0,
            self.y1,
        )

    @classmethod
    def from_local_data(
        cls, t0: Array, t1: Array, local_data: Any, /
    ) -> LocalLinearInterpolation:
        if not isinstance(local_data, tuple) or len(local_data) != 2:
            raise TypeError(
                "LocalLinearInterpolation local_data must be a (y0, y1) tuple."
            )
        y0, y1 = local_data
        return cls(t0, t1, y0, y1)

    def to_local_data(self) -> tuple[PyTree[Array], PyTree[Array]]:
        return (self.y0, self.y1)


@final
class ThirdOrderHermiteInterpolation(AbstractLocalInterpolation):
    """Exact cubic Hermite interpolant using ``(y0, y1, k0=f0*dt, k1=f1*dt)``."""

    t0: Array
    t1: Array
    y0: PyTree[Array]
    y1: PyTree[Array]
    k0: PyTree[Array]
    k1: PyTree[Array]

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        y0: PyTree[Any],
        y1: PyTree[Any],
        k0: PyTree[Any],
        k1: PyTree[Any],
    ) -> None:
        start = _clock_scalar(t0, "t0")
        end = _clock_scalar(t1, "t1").astype(start.dtype)
        y0_tree = validate_inexact_tree(y0, name="y0")
        y1_tree = _validate_matching_tree(y1, y0_tree, "y1")
        k0_tree = _validate_matching_tree(k0, y0_tree, "k0")
        k1_tree = _validate_matching_tree(k1, y0_tree, "k1")
        self.t0 = start
        self.t1 = end
        self.y0 = y0_tree
        self.y1 = y1_tree
        self.k0 = k0_tree
        self.k1 = k1_tree

    def _eval_at_theta(self, theta: Array, /) -> PyTree[Array]:
        def eval_leaf(a: Array, b: Array, ka: Array, kb: Array) -> Array:
            s = _scalar_for_leaf(theta, a)
            two = _scalar_for_leaf(jnp.asarray(2.0, dtype=theta.dtype), a)
            three = _scalar_for_leaf(jnp.asarray(3.0, dtype=theta.dtype), a)
            delta = b - a
            c2 = three * delta - two * ka - kb
            c3 = -two * delta + ka + kb
            return a + s * (ka + s * (c2 + s * c3))

        return jax.tree.map(eval_leaf, self.y0, self.y1, self.k0, self.k1)

    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        theta0, _ = _normalized_coordinate(t, self.t0, self.t1)
        val0 = self._eval_at_theta(theta0)
        if t1 is None:
            return val0
        theta1, _ = _normalized_coordinate(t1, self.t0, self.t1)
        val1 = self._eval_at_theta(theta1)
        return jax.tree.map(jnp.subtract, val1, val0)

    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        theta, inv_dt = _normalized_coordinate(t, self.t0, self.t1)

        def deriv_leaf(a: Array, b: Array, ka: Array, kb: Array) -> Array:
            s = _scalar_for_leaf(theta, a)
            inv = _scalar_for_leaf(inv_dt, a)
            two = _scalar_for_leaf(jnp.asarray(2.0, dtype=theta.dtype), a)
            three = _scalar_for_leaf(jnp.asarray(3.0, dtype=theta.dtype), a)
            delta = b - a
            c2 = three * delta - two * ka - kb
            c3 = -two * delta + ka + kb
            return inv * (ka + s * (two * c2 + s * (three * c3)))

        return jax.tree.map(deriv_leaf, self.y0, self.y1, self.k0, self.k1)

    @classmethod
    def from_local_data(
        cls, t0: Array, t1: Array, local_data: Any, /
    ) -> ThirdOrderHermiteInterpolation:
        if not isinstance(local_data, tuple) or len(local_data) != 4:
            raise TypeError(
                "ThirdOrderHermiteInterpolation local_data must be a (y0, y1, k0, k1) tuple."
            )
        y0, y1, k0, k1 = local_data
        return cls(t0, t1, y0, y1, k0, k1)

    def to_local_data(
        self,
    ) -> tuple[PyTree[Array], PyTree[Array], PyTree[Array], PyTree[Array]]:
        return (self.y0, self.y1, self.k0, self.k1)


@final
class _PolynomialRKStepData(StrictModule):
    y0: PyTree[Array]
    y1: PyTree[Array]
    terms: PyTree[Array]


def _rk_step_polynomial(theta: Array, y0: Array, terms: Array, /) -> Array:
    s = _scalar_for_leaf(theta, terms)
    acc = terms[-1]
    for power in range(terms.shape[0] - 2, -1, -1):
        acc = terms[power] + s * acc
    return (y0.astype(terms.dtype) + s * acc).astype(y0.dtype)


def _rk_step_slope(theta: Array, terms: Array, /) -> Array:
    s = _scalar_for_leaf(theta, terms)
    degree = terms.shape[0]
    acc = _scalar_for_leaf(jnp.asarray(degree, dtype=theta.dtype), terms) * terms[-1]
    for power in range(degree - 1, 0, -1):
        factor = _scalar_for_leaf(jnp.asarray(power, dtype=theta.dtype), terms)
        acc = factor * terms[power - 1] + s * acc
    return acc


@jax.custom_jvp
def _evaluate_rk_step(theta: Array, y0: Array, y1: Array, terms: Array) -> Array:
    interior = _rk_step_polynomial(theta, y0, terms)
    return jnp.where(theta == 0.0, y0, jnp.where(theta == 1.0, y1, interior))


@_evaluate_rk_step.defjvp
def _evaluate_rk_step_jvp(
    primals: tuple[Array, Array, Array, Array],
    tangents: tuple[Array, Array, Array, Array],
) -> tuple[Array, Array]:
    theta, y0, y1, terms = primals
    theta_dot, y0_dot, y1_dot, terms_dot = tangents
    _, interior_dot = jax.jvp(
        _rk_step_polynomial, (theta, y0, terms), (theta_dot, y0_dot, terms_dot)
    )
    clock_dot = (
        _scalar_for_leaf(theta_dot, terms) * _rk_step_slope(theta, terms)
    ).astype(y0.dtype)
    # A saved endpoint owns the state tangent; a moving query still follows
    # the derivative of the local numerical trajectory.
    tangent = jnp.where(
        theta == 0.0,
        y0_dot + clock_dot,
        jnp.where(theta == 1.0, y1_dot + clock_dot, interior_dot),
    )
    return _evaluate_rk_step(theta, y0, y1, terms), tangent


@final
class PolynomialRKInterpolation(AbstractLocalInterpolation):
    """Horner polynomial interpolant in ``theta = (t - t0) / (t1 - t0)``.

    Each leaf of ``coeffs`` has shape ``(degree + 1, *leaf_shape)`` storing
    coefficients in ascending powers ``theta^0, theta^1, ..., theta^degree``.
    Native RK step data retains the exact endpoints independently of its series.
    """

    t0: Array
    t1: Array
    coeffs: PyTree[Array]
    _step_endpoints: tuple[PyTree[Array], PyTree[Array]] | None

    def __init__(
        self,
        t0: ArrayLike,
        t1: ArrayLike,
        coeffs: PyTree[Any],
    ) -> None:
        start = _clock_scalar(t0, "t0")
        end = _clock_scalar(t1, "t1").astype(start.dtype)
        if isinstance(coeffs, _PolynomialRKStepData):
            y0 = validate_inexact_tree(coeffs.y0, name="y0")
            y1 = _validate_matching_tree(coeffs.y1, y0, "y1")
            coeff_tree = validate_inexact_tree(coeffs.terms, name="terms")
            if jax.tree.structure(coeff_tree) != jax.tree.structure(y0):
                raise ValueError("terms PyTree structure must match y0.")
            if any(
                term.shape[1:] != state.shape
                for term, state in zip(
                    jax.tree.leaves(coeff_tree), jax.tree.leaves(y0), strict=True
                )
            ):
                raise ValueError("terms trailing leaf shape must match y0 leaf shape.")
            self._step_endpoints = (y0, y1)
        else:
            coeff_tree = validate_inexact_tree(coeffs, name="coeffs")
            self._step_endpoints = None
        leaves = jax.tree.leaves(coeff_tree)
        if any(leaf.ndim < 1 or leaf.shape[0] < 1 for leaf in leaves):
            raise ValueError(
                "Each PolynomialRKInterpolation coeff leaf must have leading axis degree + 1 >= 1."
            )
        counts = {leaf.shape[0] for leaf in leaves}
        if len(counts) != 1:
            raise ValueError(
                "All PolynomialRKInterpolation leaves must share one degree."
            )
        self.t0 = start
        self.t1 = end
        self.coeffs = coeff_tree

    def _eval_at_theta(self, theta: Array, /) -> PyTree[Array]:
        if self._step_endpoints is not None:
            y0, y1 = self._step_endpoints
            return jax.tree.map(
                lambda start, end, terms: _evaluate_rk_step(theta, start, end, terms),
                y0,
                y1,
                self.coeffs,
            )

        def eval_leaf(leaf: Array) -> Array:
            degree = leaf.shape[0] - 1
            s = _scalar_for_leaf(theta, leaf)
            acc = leaf[degree]
            for power in range(degree - 1, -1, -1):
                acc = leaf[power] + s * acc
            return acc

        return jax.tree.map(eval_leaf, self.coeffs)

    def evaluate(
        self,
        t: ArrayLike,
        t1: ArrayLike | None = None,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        theta0, _ = _normalized_coordinate(t, self.t0, self.t1)
        val0 = self._eval_at_theta(theta0)
        if t1 is None:
            return val0
        theta1, _ = _normalized_coordinate(t1, self.t0, self.t1)
        val1 = self._eval_at_theta(theta1)
        return jax.tree.map(jnp.subtract, val1, val0)

    def derivative(
        self,
        t: ArrayLike,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        _validate_left(left)
        theta, inv_dt = _normalized_coordinate(t, self.t0, self.t1)
        if self._step_endpoints is not None:
            y0, _ = self._step_endpoints
            return jax.tree.map(
                lambda start, terms: (
                    _scalar_for_leaf(inv_dt, terms) * _rk_step_slope(theta, terms)
                ).astype(start.dtype),
                y0,
                self.coeffs,
            )

        def deriv_leaf(leaf: Array) -> Array:
            degree = leaf.shape[0] - 1
            if degree == 0:
                return jnp.zeros_like(leaf[0])
            s = _scalar_for_leaf(theta, leaf)
            inv = _scalar_for_leaf(inv_dt, leaf)
            acc = (
                _scalar_for_leaf(jnp.asarray(degree, dtype=theta.dtype), leaf)
                * leaf[degree]
            )
            for power in range(degree - 1, 0, -1):
                factor = _scalar_for_leaf(jnp.asarray(power, dtype=theta.dtype), leaf)
                acc = factor * leaf[power] + s * acc
            return inv * acc

        return jax.tree.map(deriv_leaf, self.coeffs)

    @classmethod
    def from_local_data(
        cls, t0: Array, t1: Array, local_data: Any, /
    ) -> PolynomialRKInterpolation:
        return cls(t0, t1, local_data)

    def to_local_data(self) -> PyTree[Array]:
        if self._step_endpoints is not None:
            y0, y1 = self._step_endpoints
            return _PolynomialRKStepData(y0=y0, y1=y1, terms=self.coeffs)
        return self.coeffs


def _validate_dense_shapes(
    knot_ts: Array,
    step_t0: Array,
    step_t1: Array,
    local_data: PyTree[Any],
    num_segments: Array,
    sample_shape: tuple[int, ...],
    /,
) -> int:
    if any(size <= 0 for size in sample_shape):
        raise ValueError("sample_shape dimensions must be positive.")
    expected_ndim = len(sample_shape) + 1
    if knot_ts.ndim != expected_ndim or knot_ts.shape[:-1] != sample_shape:
        raise ValueError(
            f"knot_ts must have shape {sample_shape + ('capacity + 1',)}; got {knot_ts.shape}."
        )
    capacity = knot_ts.shape[-1] - 1
    if capacity < 1:
        raise ValueError("NativeDenseInterpolation capacity must be at least one.")
    expected_step_shape = sample_shape + (capacity,)
    if step_t0.shape != expected_step_shape or step_t1.shape != expected_step_shape:
        raise ValueError(
            f"step_t0 and step_t1 must have shape {expected_step_shape}; "
            f"got {step_t0.shape} and {step_t1.shape}."
        )
    if num_segments.shape != sample_shape:
        raise ValueError(
            f"num_segments must have shape {sample_shape}; got {num_segments.shape}."
        )
    leaves = jax.tree.leaves(local_data)
    if not leaves:
        raise ValueError("local_data must contain at least one array leaf.")
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        if arr.ndim < expected_ndim or arr.shape[:expected_ndim] != expected_step_shape:
            raise ValueError(
                f"Every local_data leaf must start with shape {expected_step_shape}; "
                f"got {arr.shape}."
            )
    return capacity


def _select_segment_indices(
    knot_ts: Array,
    num_segments: Array,
    flat_times: Array,
    left: bool,
    side_mode: Literal["left", "right", "mixed"],
    /,
) -> Array:
    """Locate active segment indices for ``flat_times`` with hoisted ``signed_knots``."""
    capacity = knot_ts.shape[0] - 1
    clamped_segs = jnp.clip(num_segments, jnp.int32(0), jnp.int32(capacity))
    t_start = knot_ts[0]
    t_end = knot_ts[clamped_segs]
    forward = t_end >= t_start
    direction = jnp.where(
        forward,
        jnp.asarray(1.0, dtype=knot_ts.dtype),
        jnp.asarray(-1.0, dtype=knot_ts.dtype),
    )
    indices = jnp.arange(capacity + 1, dtype=jnp.int32)
    active = indices <= clamped_segs
    signed_knots = jnp.where(
        active,
        direction * knot_ts,
        jnp.asarray(jnp.inf, dtype=knot_ts.dtype),
    )
    signed_times = direction * flat_times
    match side_mode:
        case "left":
            raw = jnp.searchsorted(signed_knots, signed_times, side="left").astype(
                jnp.int32
            )
        case "right":
            raw = jnp.searchsorted(signed_knots, signed_times, side="right").astype(
                jnp.int32
            )
        case "mixed":
            raw_left = jnp.searchsorted(signed_knots, signed_times, side="left")
            raw_right = jnp.searchsorted(signed_knots, signed_times, side="right")
            use_left_side = forward if left else ~forward
            raw = jnp.where(use_left_side, raw_left, raw_right).astype(jnp.int32)
        case unreachable:
            assert_never(unreachable)
    max_seg = jnp.maximum(clamped_segs - jnp.int32(1), jnp.int32(0))
    return jnp.clip(raw - jnp.int32(1), jnp.int32(0), max_seg)


def _validate_initial_state(
    initial_state: PyTree[Any] | None,
    sample_shape: tuple[int, ...],
    /,
) -> PyTree[Array] | None:
    if initial_state is None:
        return None
    tree = validate_inexact_tree(initial_state, name="initial_state")
    batch_ndim = len(sample_shape)
    for leaf in jax.tree.leaves(tree):
        if leaf.ndim < batch_ndim or leaf.shape[:batch_ndim] != sample_shape:
            raise ValueError(
                f"Every initial_state leaf must start with sample_shape {sample_shape}; "
                f"got {leaf.shape}."
            )
    return tree


@final
class NativeDenseInterpolation(StrictModule):
    """Vectorized piecewise-smooth dense interpolation over recorded solver segments.

    Preserves separate segment search knots ``knot_ts`` (allowing repeated knots at
    state resets and truncated event segments ``knot_ts[i+1] < step_t1[i]``) and
    underlying polynomial domains ``[step_t0[i], step_t1[i]]``. Supports degenerate
    ``num_segments == 0`` (``t0 == t1``) trajectories by returning ``y0`` and zero
    time derivative at ``t == t0``.
    """

    knot_ts: Array
    step_t0: Array
    step_t1: Array
    local_data: PyTree[Array]
    num_segments: Array
    local_cls: type[AbstractLocalInterpolation] = eqx.field(static=True)
    precision: TemporalPrecisionPolicy
    sample_shape: tuple[int, ...] = eqx.field(static=True)
    state_adapter: Any | None
    initial_state: PyTree[Array] | None

    def __init__(
        self,
        knot_ts: ArrayLike,
        step_t0: ArrayLike,
        step_t1: ArrayLike,
        local_data: PyTree[Any],
        num_segments: ArrayLike,
        local_cls: type[AbstractLocalInterpolation],
        *,
        precision: TemporalPrecisionPolicy | None = None,
        sample_shape: tuple[int, ...] = (),
        state_adapter: Any | None = None,
        initial_state: PyTree[Any] | None = None,
    ) -> None:
        if (
            not isinstance(local_cls, type)
            or not issubclass(local_cls, AbstractLocalInterpolation)
            or local_cls is AbstractLocalInterpolation
        ):
            raise TypeError(
                "local_cls must be a concrete AbstractLocalInterpolation subclass."
            )
        precision_ = TemporalPrecisionPolicy() if precision is None else precision
        if not isinstance(precision_, TemporalPrecisionPolicy):
            raise TypeError("precision must be a TemporalPrecisionPolicy or None.")
        samples = tuple(sample_shape)
        knots = jnp.asarray(knot_ts)
        if jnp.iscomplexobj(knots):
            raise TypeError("knot_ts must be real-valued.")
        if not jnp.issubdtype(knots.dtype, jnp.floating):
            knots = knots.astype(jnp.float64)
        t0_arr = jnp.asarray(step_t0, dtype=knots.dtype)
        t1_arr = jnp.asarray(step_t1, dtype=knots.dtype)
        segs = jnp.asarray(num_segments, dtype=jnp.int32)
        if jnp.iscomplexobj(jnp.asarray(num_segments)):
            raise TypeError("num_segments must be integer-valued.")
        _validate_dense_shapes(knots, t0_arr, t1_arr, local_data, segs, samples)
        data_tree = validate_inexact_tree(local_data, name="local_data")
        init_tree = _validate_initial_state(initial_state, samples)
        self.knot_ts = knots
        self.step_t0 = t0_arr
        self.step_t1 = t1_arr
        self.local_data = data_tree
        self.num_segments = segs
        self.local_cls = local_cls
        self.precision = precision_
        self.sample_shape = samples
        self.state_adapter = state_adapter
        self.initial_state = init_tree

    @property
    def capacity(self) -> int:
        """Maximum number of segments addressable in this dense buffer."""
        return self.step_t0.shape[-1]

    @property
    def t0(self) -> Array:
        """Initial time of each trajectory realization."""
        return self.knot_ts[..., 0]

    @property
    def t1(self) -> Array:
        """Final recorded time of each trajectory realization."""
        clamped = jnp.clip(self.num_segments, jnp.int32(0), jnp.int32(self.capacity))
        return jnp.take_along_axis(self.knot_ts, clamped[..., None], axis=-1)[..., 0]

    def _validate_dense_query(
        self, query_times: ArrayLike, left: bool, /
    ) -> tuple[Array, Array, Array]:
        _validate_left(left)
        query = jnp.asarray(query_times)
        if jnp.iscomplexobj(query):
            raise TypeError("Dense interpolation query times must be real-valued.")
        if query.size == 0:
            raise ValueError("Dense interpolation query times must be non-empty.")
        query = query.astype(self.knot_ts.dtype)
        query = eqx.error_if(
            query,
            ~jnp.all(jnp.isfinite(query)),
            "Dense interpolation query times must be finite.",
        )
        valid_counts = (self.num_segments >= jnp.int32(0)) & (
            self.num_segments <= jnp.int32(self.capacity)
        )
        query = eqx.error_if(
            query,
            ~jnp.all(valid_counts),
            "Dense interpolation num_segments must lie in [0, capacity].",
        )
        t_start = self.t0
        t_end = self.t1
        lower = jnp.max(jnp.minimum(t_start, t_end))
        upper = jnp.min(jnp.maximum(t_start, t_end))
        query = eqx.error_if(
            query,
            jnp.any((query < lower) | (query > upper)),
            "Dense interpolation query times must lie within every solution interval.",
        )
        return query, t_start, t_end

    def _query_impl(
        self,
        query_times: ArrayLike,
        *,
        left: bool,
        differentiate: bool,
    ) -> PyTree[Array]:
        query, t_start, t_end = self._validate_dense_query(query_times, left)
        batch_ndim = len(self.sample_shape)
        batch_size = prod(self.sample_shape) if self.sample_shape else 1
        flat_knots = self.knot_ts.reshape((batch_size, self.capacity + 1))
        flat_t0 = self.step_t0.reshape((batch_size, self.capacity))
        flat_t1 = self.step_t1.reshape((batch_size, self.capacity))
        flat_segs = self.num_segments.reshape((batch_size,))
        flat_data = jax.tree.map(
            lambda leaf: leaf.reshape(
                (batch_size, self.capacity) + leaf.shape[batch_ndim + 1 :]
            ),
            self.local_data,
        )
        flat_init = (
            None
            if self.initial_state is None
            else jax.tree.map(
                lambda leaf: leaf.reshape((batch_size,) + leaf.shape[batch_ndim:]),
                self.initial_state,
            )
        )
        flat_times = query.reshape((-1,))

        def eval_one_sample(
            knots: Array,
            seg_t0: Array,
            seg_t1: Array,
            seg_count: Array,
            data: PyTree[Array],
            init_y: PyTree[Array] | None,
            side_mode: Literal["left", "right", "mixed"],
        ) -> PyTree[Array]:
            seg_indices = _select_segment_indices(
                knots, seg_count, flat_times, left, side_mode
            )
            is_empty = seg_count == jnp.int32(0)

            def eval_one_time(time: Array, idx: Array) -> PyTree[Array]:
                payload = jax.tree.map(lambda leaf: leaf[idx], data)
                t0_eff = jnp.where(is_empty, knots[0], seg_t0[idx])
                t1_eff = jnp.where(is_empty, knots[0], seg_t1[idx])
                interp = self.local_cls.from_local_data(t0_eff, t1_eff, payload)
                value = (
                    interp.derivative(time, left=left)
                    if differentiate
                    else interp.evaluate(time, left=left)
                )
                if not differentiate and init_y is not None:
                    value = tree_where(is_empty, init_y, value)
                if self.state_adapter is not None:
                    value = self.state_adapter.unpack_state(value)
                if differentiate:
                    value = tree_where(
                        is_empty, jax.tree.map(jnp.zeros_like, value), value
                    )
                return value

            return jax.vmap(eval_one_time)(flat_times, seg_indices)

        def eval_batch(side_mode: Literal["left", "right", "mixed"]) -> PyTree[Array]:
            if flat_init is None:
                return jax.vmap(
                    lambda k, s0, s1, sc, d: eval_one_sample(
                        k, s0, s1, sc, d, None, side_mode
                    )
                )(flat_knots, flat_t0, flat_t1, flat_segs, flat_data)
            return jax.vmap(
                lambda k, s0, s1, sc, d, iy: eval_one_sample(
                    k, s0, s1, sc, d, iy, side_mode
                )
            )(flat_knots, flat_t0, flat_t1, flat_segs, flat_data, flat_init)

        use_left_batch = (t_end >= t_start) if left else (t_end < t_start)
        all_left = jnp.all(use_left_batch)
        all_right = jnp.all(~use_left_batch)
        raw = jax.lax.cond(
            all_left,
            lambda: eval_batch("left"),
            lambda: jax.lax.cond(
                all_right,
                lambda: eval_batch("right"),
                lambda: eval_batch("mixed"),
            ),
        )
        reshaped = jax.tree.map(
            lambda leaf: leaf.reshape(self.sample_shape + query.shape + leaf.shape[2:]),
            raw,
        )
        return self.precision.output(reshaped)

    def evaluate(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        """Evaluate the interpolated trajectory at arbitrary ``query_times``."""
        return self._query_impl(query_times, left=left, differentiate=False)

    def derivative(
        self,
        query_times: ArrayLike,
        /,
        *,
        left: bool = True,
    ) -> PyTree[Array]:
        """Evaluate the trajectory time derivative ``dy/dt`` at arbitrary ``query_times``."""
        return self._query_impl(query_times, left=left, differentiate=True)


__all__ = [
    "AbstractLocalInterpolation",
    "LocalLinearInterpolation",
    "NativeDenseInterpolation",
    "PolynomialRKInterpolation",
    "ThirdOrderHermiteInterpolation",
    "polynomial_rk_coeffs",
]
