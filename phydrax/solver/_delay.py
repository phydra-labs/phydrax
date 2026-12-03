#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from math import isinf, prod
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from .._dtype_names import inexact_result_type
from .._fingerprint import canonical_fingerprint
from .._frozendict import frozendict
from .._strict import StrictModule
from ..integration import (
    GaussLegendreRule,
    interval_rule_data,
    IntervalRule,
)
from ..metrix import AbstractStateGeometry
from ..nonlinear import AbstractNonlinearMethod, NewtonKrylov, NonlinearTermination
from ..typing import parse
from ._differential import DifferentialInterpretation, NoiseStructure


FunctionalDelayOutputKind: TypeAlias = Literal["ambient", "point", "tangent"]


DelayHistory: TypeAlias = Callable[[Array, Any], ArrayLike]
DelayHistoryDerivative: TypeAlias = Callable[[Array, Any], ArrayLike]
DelayVectorField: TypeAlias = Callable[[Array, Array, "DelayValues", Any], ArrayLike]
StateDependentLag: TypeAlias = Callable[[Array, Array, Any], ArrayLike]
DistributedDelayKernel: TypeAlias = Callable[[Array, Array, Array, Any], ArrayLike]
DistributedDelayReducer: TypeAlias = Callable[
    [Array, Array, Array, Array, Array, Array, Any], ArrayLike
]
HistoryFunctional: TypeAlias = Callable[
    [Array, Array, "DelayHistoryWindow", Any], ArrayLike
]
NeutralFunctional: TypeAlias = Callable[[Array, "DelayValues", Any], ArrayLike]
EndpointNeutralFunctional: TypeAlias = Callable[
    [Array, Array, "DelayValues", Any], ArrayLike
]
NeutralRecoveryGuess: TypeAlias = Callable[[Array, Array, "DelayValues", Any], ArrayLike]


@final
class DelayValues(StrictModule):
    """Named delay observations supplied to a delay vector field."""

    values: tuple[Array, ...]
    names: tuple[str, ...] = eqx.field(static=True)

    def __init__(self, names: Sequence[str], values: Sequence[ArrayLike], /) -> None:
        resolved_names = tuple(names)
        resolved_values = tuple(jnp.asarray(value) for value in values)
        if len(resolved_names) != len(resolved_values):
            raise ValueError("DelayValues needs one value per name.")
        if len(set(resolved_names)) != len(resolved_names):
            raise ValueError("DelayValues names must be unique.")
        self.names = resolved_names
        self.values = resolved_values

    def __getitem__(self, key: str | int, /) -> Array:
        if isinstance(key, str):
            if key not in self.names:
                raise KeyError(key)
            return self.values[self.names.index(key)]
        return self.values[key]

    def __len__(self) -> int:
        return len(self.values)

    @property
    def stacked(self) -> Array:
        """Stack values in declaration order."""
        return jnp.stack(self.values, axis=0)


@final
class DelayHistoryWindow(StrictModule):
    """Declared lag-coordinate view supplied to a history functional.

    ``value(lag)`` evaluates ``y(time - lag)``. Vectorized ``values`` and the
    corresponding derivative methods accept arbitrary finite lag-array shapes.
    The upper bound may be positive infinity for an infinite-memory functional.
    """

    history: Any
    time: Array
    minimum_delay: Array
    maximum_delay: Array

    def __init__(
        self,
        history: Any,
        time: ArrayLike,
        minimum_delay: ArrayLike,
        maximum_delay: ArrayLike,
        /,
    ) -> None:
        self.history = history
        self.time = jnp.asarray(time)
        self.minimum_delay = jnp.asarray(minimum_delay)
        self.maximum_delay = jnp.asarray(maximum_delay)

    def _checked_lags(self, lags: ArrayLike, /) -> Array:
        values = jnp.asarray(lags)
        if jnp.iscomplexobj(values):
            raise TypeError("Functional delay lags must be real.")
        values = values.astype(inexact_result_type(self.time))
        return eqx.error_if(
            values,
            ~jnp.all(jnp.isfinite(values))
            | jnp.any(values < self.minimum_delay)
            | jnp.any(values > self.maximum_delay),
            "A history functional queried outside its declared lag interval.",
        )

    def value(self, lag: ArrayLike, /, *, left: bool = False) -> Array:
        checked = self._checked_lags(lag)
        if checked.shape != ():
            raise ValueError("DelayHistoryWindow.value requires a scalar lag.")
        return self.history.value(self.time - checked, left=left)

    def values(self, lags: ArrayLike, /, *, left: bool = False) -> Array:
        checked = self._checked_lags(lags)
        return self.history.values(self.time - checked, left=left)

    def derivative(self, lag: ArrayLike, /, *, left: bool = False) -> Array:
        checked = self._checked_lags(lag)
        if checked.shape != ():
            raise ValueError("DelayHistoryWindow.derivative requires a scalar lag.")
        return self.history.derivative(self.time - checked, left=left)

    def derivatives(self, lags: ArrayLike, /, *, left: bool = False) -> Array:
        checked = self._checked_lags(lags)
        return self.history.derivatives(self.time - checked, left=left)

    def __call__(self, lag: ArrayLike, /, *, left: bool = False) -> Array:
        return self.value(lag, left=left)

    @property
    def lag_interval(self) -> tuple[Array, Array]:
        return self.minimum_delay, self.maximum_delay


@final
class ConstantDelay(StrictModule):
    """One positive constant point delay."""

    name: str = eqx.field(static=True)
    delay: Array

    def __init__(self, name: str, delay: ArrayLike, /) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("ConstantDelay name must be a non-empty string.")
        value = jnp.asarray(delay, dtype=jnp.float64)
        if value.shape != ():
            raise ValueError("ConstantDelay delay must be scalar.")
        value = eqx.error_if(
            value,
            ~jnp.isfinite(value) | (value <= 0.0),
            "ConstantDelay delay must be finite and positive.",
        )
        self.name = name
        self.delay = value

    @property
    def minimum_delay(self) -> Array:
        return self.delay

    @property
    def maximum_delay(self) -> Array:
        return self.delay


@final
class StateDependentDelay(StrictModule):
    """Point delay with certified lag bounds and delayed-argument topology.

    A nonmonotone delayed argument must declare ``root_isolation_step``: a
    maximum time interval on which each source crossing is sign-isolating
    (there cannot be two crossings with equal endpoint signs).
    """

    name: str = eqx.field(static=True)
    lag: StateDependentLag
    minimum_delay: Array
    maximum_delay: Array | None
    monotone_argument: bool = eqx.field(static=True)
    root_isolation_step: Array | None

    def __init__(
        self,
        name: str,
        lag: StateDependentLag,
        /,
        *,
        minimum_delay: ArrayLike,
        maximum_delay: ArrayLike | None = None,
        monotone_argument: bool = True,
        root_isolation_step: ArrayLike | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("StateDependentDelay name must be a non-empty string.")
        if not callable(lag):
            raise TypeError("StateDependentDelay lag must be callable.")
        if not isinstance(monotone_argument, bool):
            raise TypeError("monotone_argument must be a bool.")
        if not monotone_argument and root_isolation_step is None:
            raise ValueError("Nonmonotone delayed arguments require root_isolation_step.")
        lower = jnp.asarray(minimum_delay, dtype=jnp.float64)
        if lower.shape != ():
            raise ValueError("minimum_delay must be scalar.")
        lower = eqx.error_if(
            lower,
            ~jnp.isfinite(lower) | (lower <= 0.0),
            "minimum_delay must be finite and positive.",
        )
        if maximum_delay is None:
            upper = None
        else:
            upper = jnp.asarray(maximum_delay, dtype=jnp.float64)
            if upper.shape != ():
                raise ValueError("maximum_delay must be scalar or None.")
            upper = eqx.error_if(
                upper,
                ~jnp.isfinite(upper) | (upper < lower),
                "maximum_delay must be finite and at least minimum_delay.",
            )
        if root_isolation_step is None:
            isolation_step = None
        else:
            isolation_step = jnp.asarray(root_isolation_step, dtype=jnp.float64)
            if isolation_step.shape != ():
                raise ValueError("root_isolation_step must be scalar or None.")
            isolation_step = eqx.error_if(
                isolation_step,
                ~jnp.isfinite(isolation_step) | (isolation_step <= 0.0),
                "root_isolation_step must be finite and positive.",
            )
        self.name = name
        self.lag = lag
        self.minimum_delay = lower
        self.maximum_delay = upper
        self.monotone_argument = monotone_argument
        self.root_isolation_step = isolation_step

    def value(self, time: Array, state: Array, args: Any, /) -> Array:
        delay = jnp.asarray(self.lag(time, state, args), dtype=jnp.float64)
        if delay.shape != ():
            raise ValueError("State-dependent lag functions must return a scalar.")
        invalid = ~jnp.isfinite(delay) | (delay < self.minimum_delay)
        if self.maximum_delay is not None:
            invalid = invalid | (delay > self.maximum_delay)
        return eqx.error_if(
            delay,
            invalid,
            f"State-dependent delay {self.name!r} violated its declared bounds.",
        )


@final
class FunctionalDelay(StrictModule):
    """Arbitrary functional of a bounded or infinite lag-coordinate history.

    The callback receives ``(time, state, history, args)``. ``history`` only
    permits queries within the declared positive lag interval. Optional
    ``discontinuity_lags`` declare exact lag translations along which known
    discontinuities should be propagated.
    """

    name: str = eqx.field(static=True)
    functional: HistoryFunctional
    minimum_delay: Array
    maximum_delay: Array
    output_kind: FunctionalDelayOutputKind = eqx.field(static=True)
    discontinuity_lags: Array
    infinite_memory: bool = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        functional: HistoryFunctional,
        lag_interval: tuple[ArrayLike, ArrayLike],
        /,
        *,
        output_kind: FunctionalDelayOutputKind = "ambient",
        discontinuity_lags: ArrayLike | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("FunctionalDelay name must be a non-empty string.")
        if not callable(functional):
            raise TypeError("FunctionalDelay functional must be callable.")
        if not isinstance(lag_interval, tuple) or len(lag_interval) != 2:
            raise TypeError("FunctionalDelay lag_interval must be a pair.")
        output_kind = parse(output_kind, FunctionalDelayOutputKind, "output_kind")
        lower = jnp.asarray(lag_interval[0], dtype=jnp.float64)
        upper = jnp.asarray(lag_interval[1], dtype=jnp.float64)
        if lower.shape != () or upper.shape != ():
            raise ValueError("FunctionalDelay lag interval bounds must be scalar.")
        lower = eqx.error_if(
            lower,
            ~jnp.isfinite(lower) | (lower <= 0.0),
            "FunctionalDelay minimum delay must be finite and positive.",
        )
        raw_upper = lag_interval[1]
        infinite_memory = (
            isinstance(raw_upper, (int, float)) and isinf(float(raw_upper))
        ) or (
            eqx.is_array(raw_upper)
            and not isinstance(raw_upper, jax_core.Tracer)
            and bool(jax.device_get(jnp.isposinf(raw_upper)))
        )
        upper = eqx.error_if(
            upper,
            jnp.isnan(upper) | jnp.isneginf(upper) | (upper < lower),
            "FunctionalDelay maximum delay must be at least its minimum or +inf.",
        )
        if discontinuity_lags is None:
            propagation_lags = jnp.empty((0,), dtype=lower.dtype)
        else:
            propagation_lags = jnp.asarray(discontinuity_lags, dtype=lower.dtype)
            if propagation_lags.ndim != 1:
                raise ValueError("discontinuity_lags must be a rank-1 array or None.")
            propagation_lags = eqx.error_if(
                propagation_lags,
                ~jnp.all(jnp.isfinite(propagation_lags))
                | jnp.any(propagation_lags < lower)
                | jnp.any(propagation_lags > upper),
                "FunctionalDelay discontinuity_lags must lie in its lag interval.",
            )
        self.name = name
        self.functional = functional
        self.minimum_delay = lower
        self.maximum_delay = upper
        self.output_kind = output_kind
        self.discontinuity_lags = propagation_lags
        self.infinite_memory = infinite_memory


@final
class DistributedDelay(StrictModule):
    """Static-quadrature distributed delay over a finite positive lag interval.

    A custom ``reducer`` receives ``(time, state, lags, weights, kernel_values,
    delayed_values, args)``. It is required when the problem state geometry is
    nontrivial, because a Euclidean weighted sum of manifold points is undefined.
    """

    name: str = eqx.field(static=True)
    kernel: DistributedDelayKernel
    reducer: DistributedDelayReducer | None
    lower_lag: Array
    upper_lag: Array
    nodes: Array
    weights: Array
    quadrature: IntervalRule

    def __init__(
        self,
        name: str,
        kernel: DistributedDelayKernel,
        lag_interval: tuple[ArrayLike, ArrayLike],
        /,
        *,
        quadrature: IntervalRule | None = None,
        reducer: DistributedDelayReducer | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("DistributedDelay name must be a non-empty string.")
        if not callable(kernel):
            raise TypeError("DistributedDelay kernel must be callable.")
        if reducer is not None and not callable(reducer):
            raise TypeError("DistributedDelay reducer must be callable or None.")
        if not isinstance(lag_interval, tuple) or len(lag_interval) != 2:
            raise TypeError("DistributedDelay lag_interval must be a pair.")
        raw_lower = jnp.asarray(lag_interval[0])
        raw_upper = jnp.asarray(lag_interval[1])
        if jnp.iscomplexobj(raw_lower) or jnp.iscomplexobj(raw_upper):
            raise TypeError("DistributedDelay lag interval bounds must be real.")
        lower = raw_lower.astype(jnp.float64)
        upper = raw_upper.astype(jnp.float64)
        if lower.shape != () or upper.shape != ():
            raise ValueError("DistributedDelay lag interval bounds must be scalar.")
        lower = eqx.error_if(
            lower,
            ~jnp.isfinite(lower) | (lower < 0.0),
            "DistributedDelay lower lag must be finite and nonnegative.",
        )
        upper = eqx.error_if(
            upper,
            ~jnp.isfinite(upper) | (upper <= lower),
            "DistributedDelay upper lag must be finite and exceed its lower lag.",
        )

        rule = GaussLegendreRule(16) if quadrature is None else quadrature
        data = interval_rule_data(rule)
        reference_nodes = jnp.asarray(data.nodes)
        reference_weights = jnp.asarray(data.weights)
        if jnp.iscomplexobj(reference_nodes) or jnp.iscomplexobj(reference_weights):
            raise TypeError("DistributedDelay quadrature nodes and weights must be real.")
        if (
            reference_nodes.ndim != 1
            or reference_weights.shape != reference_nodes.shape
            or reference_nodes.size == 0
        ):
            raise ValueError(
                "DistributedDelay quadrature needs equally sized, non-empty rank-1 nodes and weights."
            )
        reference_nodes = eqx.error_if(
            reference_nodes,
            ~(
                jnp.all(jnp.isfinite(reference_nodes))
                & jnp.all(jnp.isfinite(reference_weights))
            ),
            "DistributedDelay quadrature nodes and weights must be finite.",
        )
        reference_nodes = eqx.error_if(
            reference_nodes,
            jnp.any((reference_nodes < -1.0) | (reference_nodes > 1.0)),
            "DistributedDelay quadrature nodes must lie in the reference interval.",
        )
        span = upper - lower
        nodes = lower + 0.5 * span * (reference_nodes + 1.0)
        weights = 0.5 * span * reference_weights
        nodes = eqx.error_if(
            nodes,
            jnp.any(~jnp.isfinite(nodes) | (nodes <= 0.0)),
            "DistributedDelay quadrature nodes must query finite positive lags.",
        )
        weights = eqx.error_if(
            weights,
            jnp.any(~jnp.isfinite(weights)),
            "DistributedDelay quadrature weights must be finite.",
        )
        self.name = name
        self.kernel = kernel
        self.reducer = reducer
        self.lower_lag = lower
        self.upper_lag = upper
        self.nodes = nodes
        self.weights = weights
        self.quadrature = rule

    @property
    def minimum_delay(self) -> Array:
        return jnp.min(self.nodes)

    @property
    def maximum_delay(self) -> Array:
        return jnp.max(self.nodes)

    @property
    def quadrature_family(self) -> str:
        return type(self.quadrature).__name__

    @property
    def quadrature_order(self) -> int:
        return int(self.quadrature.order)

    @property
    def node_count(self) -> int:
        return self.nodes.shape[0]

    @property
    def effective_lag_range(self) -> tuple[Array, Array]:
        return self.minimum_delay, self.maximum_delay


def _distributed_delay_value(
    term: DistributedDelay,
    time: Array,
    state: Array,
    delayed_values: Array,
    args: Any,
    state_shape: tuple[int, ...],
    /,
) -> Array:
    expected_values = (term.node_count,) + state_shape
    if delayed_values.shape != expected_values:
        raise ValueError(
            f"Distributed history values must stack to shape {expected_values}; got {delayed_values.shape}."
        )
    kernels = jax.vmap(lambda lag: jnp.asarray(term.kernel(time, lag, state, args)))(
        term.nodes
    )
    scalar_kernel_shape = (term.node_count,)
    scalar_kernel = kernels.shape == scalar_kernel_shape
    state_kernel = kernels.shape == expected_values
    if not scalar_kernel and not state_kernel:
        raise ValueError(
            f"DistributedDelay {term.name!r} kernel must return a scalar or the exact state shape {state_shape}."
        )
    if term.reducer is None:
        if scalar_kernel:
            weighted = (
                kernels.reshape(scalar_kernel_shape + (1,) * len(state_shape))
                * delayed_values
            )
        else:
            weighted = kernels * delayed_values
        value = jnp.tensordot(term.weights, weighted, axes=((0,), (0,)))
    else:
        value = jnp.asarray(
            term.reducer(
                time,
                state,
                term.nodes,
                term.weights,
                kernels,
                delayed_values,
                args,
            )
        )
    if value.shape != state_shape:
        raise ValueError(
            f"DistributedDelay {term.name!r} reducer must return state shape {state_shape}; got {value.shape}."
        )
    return value


PointDelay: TypeAlias = ConstantDelay | StateDependentDelay


@final
class DerivativeDelay(StrictModule):
    """First derivative of one delayed history value.

    ``transport`` maps ``(delayed_state, current_state, delayed_derivative, args)``
    to a physical tangent at ``current_state``. When omitted, non-Euclidean
    problems use their declared state-geometry tangent transport.
    """

    name: str = eqx.field(static=True)
    delay: PointDelay
    transport: Callable[[Array, Array, Array, Any], ArrayLike] | None

    def __init__(
        self,
        name: str,
        delay: PointDelay,
        /,
        *,
        transport: Callable[[Array, Array, Array, Any], ArrayLike] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("DerivativeDelay name must be a non-empty string.")
        if not isinstance(delay, (ConstantDelay, StateDependentDelay)):
            raise TypeError("DerivativeDelay requires a point delay.")
        if transport is not None and not callable(transport):
            raise TypeError("transport must be callable or None.")
        self.name = name
        self.delay = delay
        self.transport = transport

    @property
    def minimum_delay(self) -> Array:
        return self.delay.minimum_delay

    @property
    def maximum_delay(self) -> Array | None:
        return self.delay.maximum_delay


DelayTerm: TypeAlias = (
    ConstantDelay
    | StateDependentDelay
    | FunctionalDelay
    | DistributedDelay
    | DerivativeDelay
)


@final
class DelayWienerTerm(StrictModule):
    """One named Wiener source whose coefficient may use delayed observations."""

    name: str = eqx.field(static=True)
    coefficient: DelayVectorField
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    structure: NoiseStructure = eqx.field(static=True)
    basis_id: str | None = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        coefficient: DelayVectorField,
        noise_shape: Sequence[int],
        /,
        *,
        structure: NoiseStructure = "general",
        basis_id: str | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("DelayWienerTerm name must be a non-empty string.")
        if not callable(coefficient):
            raise TypeError("DelayWienerTerm coefficient must be callable.")
        shape = tuple(noise_shape)
        if any(size <= 0 for size in shape):
            raise ValueError("DelayWienerTerm noise dimensions must be positive.")
        structure = parse(structure, NoiseStructure, "structure")
        if basis_id is not None and (not isinstance(basis_id, str) or not basis_id):
            raise ValueError("DelayWienerTerm basis_id must be non-empty or None.")
        self.name = name
        self.coefficient = coefficient
        self.noise_shape = shape
        self.structure = structure
        self.basis_id = basis_id

    @property
    def noise_size(self) -> int:
        return prod(self.noise_shape) if self.noise_shape else 1


def _delay_noise_identity(terms: tuple[DelayWienerTerm, ...], /) -> str | None:
    if not terms or all(term.basis_id is None for term in terms):
        return None
    if len(terms) == 1:
        return terms[0].basis_id
    digest = hashlib.sha256()
    digest.update(b"phydrax-delay-wiener-terms\0")
    for term in terms:
        digest.update(
            repr((term.name, term.noise_shape, term.structure, term.basis_id)).encode(
                "utf-8"
            )
        )
        digest.update(b"\0")
    return digest.hexdigest()


def _point_lag(term: PointDelay, time: Array, state: Array, args: Any, /) -> Array:
    if isinstance(term, ConstantDelay):
        return term.delay
    return term.value(time, state, args)


def _invalid_geometry_tangent(
    geometry: AbstractStateGeometry,
    point: Array,
    tangent: Array,
    tangent_shape: tuple[int, ...],
    /,
) -> Array:
    tangent_value = jnp.asarray(tangent)
    if tangent_value.shape != tangent_shape:
        raise ValueError(
            f"Geometry tangent must have physical tangent shape {tangent_shape}; got {tangent_value.shape}."
        )
    if not geometry.supports_exact_differential:
        raise ValueError(
            "Geometry tangent validation requires exact retraction differentials."
        )
    local_velocity = jnp.asarray(
        geometry.retraction_inverse_jvp(point, point, tangent_value)
    )
    local_zero = jnp.zeros_like(local_velocity)
    reconstructed = jnp.asarray(
        geometry.retraction_jvp(point, local_zero, local_velocity)
    )
    if reconstructed.shape != tangent_shape:
        raise ValueError(
            "State geometry retraction differential changed the tangent shape."
        )
    comparison_dtype = inexact_result_type(tangent_value, reconstructed)
    tangent_value = tangent_value.astype(comparison_dtype)
    reconstructed = reconstructed.astype(comparison_dtype)
    scale = jnp.maximum(
        1.0,
        jnp.maximum(
            jnp.max(jnp.abs(tangent_value)),
            jnp.max(jnp.abs(reconstructed)),
        ),
    )
    tolerance = 256.0 * jnp.finfo(comparison_dtype).eps * scale
    return (
        ~jnp.all(jnp.isfinite(tangent_value))
        | ~jnp.all(jnp.isfinite(reconstructed))
        | jnp.any(jnp.abs(tangent_value - reconstructed) > tolerance)
    )


def _validated_geometry_point(
    geometry: AbstractStateGeometry,
    point: Array,
    message: str,
    /,
) -> Array:
    membership = jnp.asarray(geometry.contains(point), dtype=jnp.bool_)
    if membership.shape != ():
        raise ValueError("State geometry contains() must return a scalar boolean.")
    return eqx.error_if(point, ~membership, message)


def _validated_geometry_tangent(
    geometry: AbstractStateGeometry,
    point: Array,
    tangent: Array,
    tangent_shape: tuple[int, ...],
    message: str,
    /,
) -> Array:
    return eqx.error_if(
        tangent,
        _invalid_geometry_tangent(geometry, point, tangent, tangent_shape),
        message,
    )


@final
class _InitialDelayHistoryView(StrictModule):
    history: DelayHistory
    history_derivative: DelayHistoryDerivative | None
    args: Any
    state_shape: tuple[int, ...] = eqx.field(static=True)
    geometry: AbstractStateGeometry | None
    tangent_shape: tuple[int, ...] = eqx.field(static=True)

    def value(self, time: Array, /, *, left: bool = False) -> Array:
        del left
        value = jnp.asarray(self.history(time, self.args))
        if value.shape != self.state_shape:
            raise ValueError("Delay history changed its declared state shape.")
        if self.geometry is not None:
            value = _validated_geometry_point(
                self.geometry,
                value,
                "A delayed history value lies outside state_geometry.",
            )
        return value

    def values(self, times: Array, /, *, left: bool = False) -> Array:
        query = jnp.asarray(times)
        values = jax.vmap(lambda item: self.value(item, left=left))(query.reshape((-1,)))
        return values.reshape(query.shape + self.state_shape)

    def derivative(self, time: Array, /, *, left: bool = False) -> Array:
        del left
        if self.history_derivative is None:
            raise ValueError("Delay history does not define a derivative callback.")
        value = jnp.asarray(self.history_derivative(time, self.args))
        if value.shape != self.tangent_shape:
            raise ValueError(
                "Delay history derivative changed its declared tangent shape."
            )
        if self.geometry is not None and not self.geometry.trivial:
            point = self.value(time)
            value = _validated_geometry_tangent(
                self.geometry,
                point,
                value,
                self.tangent_shape,
                "A delayed history derivative is not tangent to state_geometry.",
            )
        return value

    def derivatives(self, times: Array, /, *, left: bool = False) -> Array:
        query = jnp.asarray(times)
        values = jax.vmap(lambda item: self.derivative(item, left=left))(
            query.reshape((-1,))
        )
        return values.reshape(query.shape + self.tangent_shape)


def _initial_functional_term_value(
    term: FunctionalDelay,
    time: Array,
    state: Array,
    history: DelayHistory,
    history_derivative: DelayHistoryDerivative | None,
    args: Any,
    state_shape: tuple[int, ...],
    tangent_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> Array:
    initial_view = _InitialDelayHistoryView(
        history=history,
        history_derivative=history_derivative,
        args=args,
        state_shape=state_shape,
        geometry=state_geometry,
        tangent_shape=tangent_shape,
    )
    window = DelayHistoryWindow(
        initial_view,
        time,
        term.minimum_delay,
        term.maximum_delay,
    )
    value = jnp.asarray(term.functional(time, state, window, args))
    expected_shape = tangent_shape if term.output_kind == "tangent" else state_shape
    if value.shape != expected_shape:
        raise ValueError(
            f"FunctionalDelay {term.name!r} must return {term.output_kind} "
            f"shape {expected_shape}; got {value.shape}."
        )
    if state_geometry is not None and term.output_kind == "point":
        value = _validated_geometry_point(
            state_geometry,
            value,
            f"FunctionalDelay {term.name!r} returned a point outside state_geometry.",
        )
    if (
        state_geometry is not None
        and not state_geometry.trivial
        and term.output_kind == "tangent"
    ):
        value = _validated_geometry_tangent(
            state_geometry,
            state,
            value,
            tangent_shape,
            f"FunctionalDelay {term.name!r} returned a non-tangent value.",
        )
    return value


def _initial_distributed_term_value(
    term: DistributedDelay,
    time: Array,
    state: Array,
    history: DelayHistory,
    args: Any,
    state_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> Array:
    values = jax.vmap(lambda lag: jnp.asarray(history(time - lag, args)))(term.nodes)
    expected_values = (term.node_count,) + state_shape
    if values.shape != expected_values:
        raise ValueError(
            f"Distributed history values must stack to shape {expected_values}; got {values.shape}."
        )
    if state_geometry is not None:
        memberships = jax.vmap(
            lambda value: jnp.asarray(state_geometry.contains(value), dtype=jnp.bool_)
        )(values)
        if memberships.shape != (term.node_count,):
            raise ValueError("State geometry contains() must return a scalar boolean.")
        values = eqx.error_if(
            values,
            ~jnp.all(memberships),
            f"DistributedDelay {term.name!r} queried initial history outside state_geometry.",
        )
    return _distributed_delay_value(term, time, state, values, args, state_shape)


def _initial_derivative_term_value(
    term: DerivativeDelay,
    time: Array,
    state: Array,
    history: DelayHistory,
    history_derivative: DelayHistoryDerivative | None,
    args: Any,
    state_shape: tuple[int, ...],
    tangent_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> Array:
    if history_derivative is None:
        raise ValueError("history_derivative is required by DerivativeDelay terms.")
    lag = _point_lag(term.delay, time, state, args)
    delayed_state = jnp.asarray(history(time - lag, args))
    derivative = jnp.asarray(history_derivative(time - lag, args))
    if delayed_state.shape != state_shape or derivative.shape != tangent_shape:
        raise ValueError(
            f"DerivativeDelay {term.name!r} history must return point shape "
            f"{state_shape} and tangent shape {tangent_shape}."
        )
    if state_geometry is not None:
        delayed_state = _validated_geometry_point(
            state_geometry,
            delayed_state,
            f"DerivativeDelay {term.name!r} queried initial history outside state_geometry.",
        )
        if not state_geometry.trivial:
            derivative = _validated_geometry_tangent(
                state_geometry,
                delayed_state,
                derivative,
                tangent_shape,
                f"DerivativeDelay {term.name!r} queried a history derivative "
                "that is not tangent at the delayed state.",
            )
    if term.transport is not None:
        derivative = jnp.asarray(term.transport(delayed_state, state, derivative, args))
    elif state_geometry is not None and not state_geometry.trivial:
        derivative = jnp.asarray(
            state_geometry.transport_tangent(delayed_state, state, derivative)
        )
    if derivative.shape != tangent_shape:
        raise ValueError(
            f"DerivativeDelay {term.name!r} transport must preserve tangent shape {tangent_shape}."
        )
    if state_geometry is not None and not state_geometry.trivial:
        derivative = _validated_geometry_tangent(
            state_geometry,
            state,
            derivative,
            tangent_shape,
            f"DerivativeDelay {term.name!r} transport must return a tangent at the current state.",
        )
    return derivative


def _initial_term_value(
    term: DelayTerm,
    time: Array,
    state: Array,
    history: DelayHistory,
    history_derivative: DelayHistoryDerivative | None,
    args: Any,
    state_shape: tuple[int, ...],
    tangent_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> Array:
    if isinstance(term, FunctionalDelay):
        return _initial_functional_term_value(
            term,
            time,
            state,
            history,
            history_derivative,
            args,
            state_shape,
            tangent_shape,
            state_geometry,
        )
    if isinstance(term, DistributedDelay):
        return _initial_distributed_term_value(
            term, time, state, history, args, state_shape, state_geometry
        )
    if isinstance(term, DerivativeDelay):
        return _initial_derivative_term_value(
            term,
            time,
            state,
            history,
            history_derivative,
            args,
            state_shape,
            tangent_shape,
            state_geometry,
        )
    lag = _point_lag(term, time, state, args)
    delayed_state = jnp.asarray(history(time - lag, args))
    if delayed_state.shape != state_shape:
        raise ValueError(
            f"Delay term {term.name!r} history must preserve state shape {state_shape}."
        )
    if state_geometry is not None:
        delayed_state = _validated_geometry_point(
            state_geometry,
            delayed_state,
            "A delayed history value lies outside state_geometry.",
        )
    return delayed_state


def _bind_delay_state_geometry(
    state: Array,
    terms: tuple[DelayTerm, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> tuple[Array, tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Bind the initial point, tangent, and retraction chart to the delay terms."""
    state_shape = tuple(state.shape)
    if state_geometry is not None:
        if not isinstance(state_geometry, AbstractStateGeometry):
            raise TypeError("state_geometry must be an AbstractStateGeometry or None.")
        membership = jnp.asarray(state_geometry.contains(state), dtype=jnp.bool_)
        if membership.shape != ():
            raise ValueError("State geometry contains() must return a scalar boolean.")
        state = eqx.error_if(
            state,
            ~membership,
            "DelayDifferentialProblem initial state is outside state_geometry.",
        )
        if not state_geometry.supports_exact_differential:
            raise ValueError(
                "Geometric delay problems require exact retraction differentials."
            )
        if not state_geometry.trivial and any(
            isinstance(term, DerivativeDelay)
            and term.transport is None
            and not state_geometry.supports_transport
            for term in terms
        ):
            raise ValueError(
                "Manifold DerivativeDelay terms require explicit or state-geometry tangent transport."
            )
        if not state_geometry.trivial and any(
            isinstance(term, DistributedDelay) and term.reducer is None for term in terms
        ):
            raise ValueError(
                "Non-Euclidean DistributedDelay terms require an explicit reducer."
            )
    tangent_shape = state_shape
    local_shape = state_shape
    if state_geometry is not None:
        tangent_zero = jnp.asarray(
            state_geometry.project_tangent(state, jnp.zeros_like(state))
        )
        tangent_shape = tuple(tangent_zero.shape)
        local_zero = jnp.asarray(
            state_geometry.retraction_inverse_jvp(state, state, tangent_zero)
        )
        local_shape = tuple(local_zero.shape)
        retracted_zero = jnp.asarray(state_geometry.retract(state, local_zero))
        if retracted_zero.shape != state.shape:
            raise ValueError(
                "Delay state geometry retraction must return point shape "
                f"{state.shape}; got {retracted_zero.shape}."
            )
        reconstructed_zero = jnp.asarray(
            state_geometry.retraction_jvp(
                state,
                local_zero,
                jnp.zeros_like(local_zero),
            )
        )
        if reconstructed_zero.shape != tangent_shape:
            raise ValueError(
                "Delay state geometry differential must return physical tangent "
                f"shape {tangent_shape}; got {reconstructed_zero.shape}."
            )
    return state, state_shape, tangent_shape, local_shape


def _admit_initial_delay_memory(
    terms: tuple[DelayTerm, ...],
    names: tuple[str, ...],
    start: Array,
    state: Array,
    history: DelayHistory,
    history_derivative: DelayHistoryDerivative | None,
    args: Any,
    state_shape: tuple[int, ...],
    tangent_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> DelayValues:
    """Evaluate and validate the initial historical samples in declared term order."""
    initial_values = tuple(
        _initial_term_value(
            term,
            start,
            state,
            history,
            history_derivative,
            args,
            state_shape,
            tangent_shape,
            state_geometry,
        )
        for term in terms
    )
    checked_initial_values = []
    for term, value in zip(terms, initial_values, strict=True):
        expected_shape = (
            tangent_shape
            if isinstance(term, FunctionalDelay)
            and term.output_kind == "tangent"
            or isinstance(term, DerivativeDelay)
            else state_shape
        )
        if value.shape != expected_shape:
            raise ValueError(
                f"Delay term {term.name!r} must return shape {expected_shape}; got {value.shape}."
            )
        if state_geometry is not None and isinstance(term, DistributedDelay):
            membership = jnp.asarray(state_geometry.contains(value), dtype=jnp.bool_)
            if membership.shape != ():
                raise ValueError(
                    "State geometry contains() must return a scalar boolean."
                )
            value = eqx.error_if(
                value,
                ~membership,
                f"DistributedDelay {term.name!r} reducer returned a point outside state_geometry.",
            )
        checked_initial_values.append(value)
    initial_values = tuple(checked_initial_values)
    return DelayValues(names, initial_values)


def _validate_delay_terms(
    delay_terms: Sequence[DelayTerm],
    history_derivative: DelayHistoryDerivative | None,
    /,
) -> tuple[tuple[DelayTerm, ...], tuple[str, ...]]:
    terms = tuple(delay_terms)
    if not terms or any(
        not isinstance(
            term,
            (
                ConstantDelay,
                StateDependentDelay,
                FunctionalDelay,
                DistributedDelay,
                DerivativeDelay,
            ),
        )
        for term in terms
    ):
        raise TypeError("delay_terms must be a non-empty sequence of delay terms.")
    names = tuple(term.name for term in terms)
    if len(set(names)) != len(names):
        raise ValueError("Delay term names must be unique within a problem.")
    if (
        any(isinstance(term, DerivativeDelay) for term in terms)
        and history_derivative is None
    ):
        raise ValueError("history_derivative is required by DerivativeDelay terms.")
    return terms, names


def _validate_initial_derivative(
    history_derivative: DelayHistoryDerivative | None,
    start: Array,
    state: Array,
    drift_value: Array,
    args: Any,
    tangent_shape: tuple[int, ...],
    state_geometry: AbstractStateGeometry | None,
    /,
) -> tuple[Array | None, Array | None, Array]:
    if history_derivative is None:
        return None, None, jnp.asarray(True, dtype=jnp.bool_)
    initial_left = jnp.asarray(history_derivative(start, args))
    if initial_left.shape != tangent_shape:
        raise ValueError(
            "history_derivative must return physical tangent shape "
            f"{tangent_shape}; got {initial_left.shape}."
        )
    if state_geometry is not None:
        initial_left = _validated_geometry_tangent(
            state_geometry,
            state,
            initial_left,
            tangent_shape,
            "DelayDifferentialProblem history_derivative at t0 must be tangent to state_geometry.",
        )
    comparison_dtype = inexact_result_type(initial_left, drift_value)
    residual = drift_value.astype(comparison_dtype) - initial_left.astype(
        comparison_dtype
    )
    scale = jnp.maximum(
        jnp.abs(drift_value.astype(comparison_dtype)),
        jnp.abs(initial_left.astype(comparison_dtype)),
    )
    tolerance = 32.0 * jnp.finfo(comparison_dtype).eps * (1.0 + scale)
    compatible = jnp.all(jnp.abs(residual) <= tolerance)
    return initial_left, residual, compatible


def _validate_delay_wiener_terms(
    wiener_terms: Sequence[DelayWienerTerm],
    terms: tuple[DelayTerm, ...],
    start: Array,
    state: Array,
    memory: DelayValues,
    args: Any,
    tangent_shape: tuple[int, ...],
    /,
) -> tuple[tuple[DelayWienerTerm, ...], frozendict[str, tuple[int, int]], int]:
    stochastic_terms = tuple(wiener_terms)
    if any(not isinstance(term, DelayWienerTerm) for term in stochastic_terms):
        raise TypeError("wiener_terms must contain only DelayWienerTerm objects.")
    if stochastic_terms and any(isinstance(term, DerivativeDelay) for term in terms):
        raise ValueError("Stochastic neutral delay equations are not supported.")
    stochastic_names = tuple(term.name for term in stochastic_terms)
    if len(set(stochastic_names)) != len(stochastic_names):
        raise ValueError("DelayWienerTerm names must be unique within a problem.")
    offset = 0
    slices: dict[str, tuple[int, int]] = {}
    for term in stochastic_terms:
        coefficient = jnp.asarray(term.coefficient(start, state, memory, args))
        expected = tangent_shape + term.noise_shape
        if coefficient.shape != expected:
            raise ValueError(
                f"DelayWienerTerm {term.name!r} coefficient must return tangent-"
                f"plus-noise shape {expected}; got {coefficient.shape}."
            )
        slices[term.name] = (offset, offset + term.noise_size)
        offset += term.noise_size
    return stochastic_terms, frozendict(slices), offset


@final
class DelayDifferentialProblem(StrictModule):
    """Finite-dimensional delay differential problem with declared memory terms."""

    drift: DelayVectorField
    history: DelayHistory
    history_derivative: DelayHistoryDerivative | None
    delay_terms: tuple[DelayTerm, ...]
    initial_state: Array
    t0: Array
    t1: Array
    args: Any
    wiener_terms: tuple[DelayWienerTerm, ...]
    wiener_term_slices: frozendict[str, tuple[int, int]] = eqx.field(static=True)
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    noise_id: str | None = eqx.field(static=True)
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    state_geometry: AbstractStateGeometry | None
    state_geometry_id: str | None = eqx.field(static=True)
    initial_left_derivative: Array | None
    initial_right_derivative: Array
    initial_derivative_jump: Array | None
    initial_derivative_compatible: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    tangent_shape: tuple[int, ...] = eqx.field(static=True)
    local_shape: tuple[int, ...] = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    def __init__(
        self,
        drift: DelayVectorField,
        history: DelayHistory,
        delay_terms: Sequence[DelayTerm],
        /,
        *,
        t0: ArrayLike,
        t1: ArrayLike,
        args: Any = None,
        history_derivative: DelayHistoryDerivative | None = None,
        wiener_terms: Sequence[DelayWienerTerm] = (),
        interpretation: DifferentialInterpretation = "ito",
        state_geometry: AbstractStateGeometry | None = None,
        problem_id: str = "delay-differential-problem",
    ) -> None:
        if not callable(drift) or not callable(history):
            raise TypeError("drift and history must be callable.")
        if history_derivative is not None and not callable(history_derivative):
            raise TypeError("history_derivative must be callable or None.")
        start = jnp.asarray(t0, dtype=jnp.float64)
        end = jnp.asarray(t1, dtype=jnp.float64)
        if start.shape != () or end.shape != ():
            raise ValueError("DelayDifferentialProblem t0 and t1 must be scalar.")
        start = eqx.error_if(
            start,
            ~(jnp.isfinite(start) & jnp.isfinite(end)),
            "DelayDifferentialProblem time bounds must be finite.",
        )
        end = eqx.error_if(
            end,
            ~(end > start),
            "DelayDifferentialProblem requires t1 > t0.",
        )
        terms, names = _validate_delay_terms(delay_terms, history_derivative)
        interpretation = parse(
            interpretation, DifferentialInterpretation, "interpretation"
        )

        state = jnp.asarray(history(start, args))
        state, state_shape, tangent_shape, local_shape = _bind_delay_state_geometry(
            state, terms, state_geometry
        )
        memory = _admit_initial_delay_memory(
            terms,
            names,
            start,
            state,
            history,
            history_derivative,
            args,
            state_shape,
            tangent_shape,
            state_geometry,
        )
        drift_value = jnp.asarray(drift(start, state, memory, args))
        if drift_value.shape != tangent_shape:
            raise ValueError(
                f"drift must return physical tangent shape {tangent_shape}; got {drift_value.shape}."
            )
        if state_geometry is not None:
            drift_value = _validated_geometry_tangent(
                state_geometry,
                state,
                drift_value,
                tangent_shape,
                "DelayDifferentialProblem initial drift must be tangent-compatible with state_geometry.",
            )
        (
            initial_left_derivative,
            initial_derivative_jump,
            initial_derivative_compatible,
        ) = _validate_initial_derivative(
            history_derivative,
            start,
            state,
            drift_value,
            args,
            tangent_shape,
            state_geometry,
        )
        stochastic_terms, slices, offset = _validate_delay_wiener_terms(
            wiener_terms, terms, start, state, memory, args, tangent_shape
        )

        identifier = str(problem_id)
        if not identifier:
            raise ValueError("problem_id must be non-empty.")
        self.drift = drift
        self.history = history
        self.history_derivative = history_derivative
        self.delay_terms = terms
        self.initial_state = state
        self.t0 = start
        self.t1 = end
        self.args = args
        self.wiener_terms = stochastic_terms
        self.wiener_term_slices = slices
        self.noise_shape = (offset,) if stochastic_terms else ()
        self.noise_id = _delay_noise_identity(stochastic_terms)
        self.interpretation = interpretation
        self.state_geometry = state_geometry
        self.state_geometry_id = (
            None if state_geometry is None else state_geometry.geometry_id
        )
        self.state_shape = state_shape
        self.tangent_shape = tangent_shape
        self.local_shape = local_shape
        self.initial_left_derivative = initial_left_derivative
        self.initial_right_derivative = drift_value
        self.initial_derivative_jump = initial_derivative_jump
        self.initial_derivative_compatible = initial_derivative_compatible
        self.problem_id = identifier

    @property
    def stochastic(self) -> bool:
        return bool(self.wiener_terms)

    @property
    def num_delays(self) -> int:
        return len(self.delay_terms)

    @property
    def delay_names(self) -> tuple[str, ...]:
        return tuple(term.name for term in self.delay_terms)

    @property
    def minimum_delay(self) -> Array:
        return jnp.min(
            jnp.stack(tuple(jnp.asarray(term.minimum_delay) for term in self.delay_terms))
        )

    @property
    def maximum_delay(self) -> Array | None:
        if any(
            isinstance(term, FunctionalDelay) and term.infinite_memory
            for term in self.delay_terms
        ):
            return None
        values = tuple(term.maximum_delay for term in self.delay_terms)
        if any(value is None for value in values):
            return None
        return jnp.max(jnp.stack(tuple(jnp.asarray(value) for value in values)))

    @property
    def has_state_dependent_delays(self) -> bool:
        return any(
            isinstance(term, StateDependentDelay)
            or (
                isinstance(term, DerivativeDelay)
                and isinstance(term.delay, StateDependentDelay)
            )
            for term in self.delay_terms
        )

    @property
    def has_functional_delays(self) -> bool:
        return any(isinstance(term, FunctionalDelay) for term in self.delay_terms)

    @property
    def has_distributed_delays(self) -> bool:
        return any(isinstance(term, DistributedDelay) for term in self.delay_terms)

    @property
    def neutral(self) -> bool:
        return any(isinstance(term, DerivativeDelay) for term in self.delay_terms)


def _default_neutral_recovery_solver() -> AbstractNonlinearMethod:
    """Return the default JIT/vmap/IFT-safe native recovery method."""
    return NewtonKrylov()


def _default_neutral_recovery_termination() -> NonlinearTermination:
    """Return the default native termination policy for neutral state recovery."""
    return NonlinearTermination(
        relative_residual=1e-8,
        absolute_residual=1e-10,
        maximum_steps=64,
    )


def _validate_neutral_recovery(
    recovery_solver: AbstractNonlinearMethod | None,
    recovery_termination: NonlinearTermination | None,
    /,
) -> tuple[AbstractNonlinearMethod, NonlinearTermination]:
    solver = (
        _default_neutral_recovery_solver() if recovery_solver is None else recovery_solver
    )
    if not isinstance(solver, AbstractNonlinearMethod):
        raise TypeError(
            "recovery_solver must be a phydrax.nonlinear.AbstractNonlinearMethod or None."
        )
    if not solver.capabilities.jit:
        raise ValueError(
            "NeutralDelayProblem recovery_solver must support JIT execution."
        )
    termination = (
        _default_neutral_recovery_termination()
        if recovery_termination is None
        else recovery_termination
    )
    if not isinstance(termination, NonlinearTermination):
        raise TypeError(
            "recovery_termination must be a phydrax.nonlinear.NonlinearTermination or None."
        )
    return solver, termination


def _validate_neutral_delay_terms(
    delay_terms: Sequence[DelayTerm], /
) -> tuple[DelayTerm, ...]:
    terms = tuple(delay_terms)
    if not terms:
        raise ValueError("NeutralDelayProblem requires at least one delay term.")
    for term in terms:
        if isinstance(term, DerivativeDelay):
            raise ValueError(
                "NeutralDelayProblem uses neutral_functional rather than DerivativeDelay terms."
            )
        if not isinstance(
            term,
            (ConstantDelay, StateDependentDelay, DistributedDelay, FunctionalDelay),
        ):
            raise TypeError(
                "NeutralDelayProblem delay_terms must contain DelayTerm objects."
            )
    return terms


def _neutral_problem_fingerprint(
    identifier: str,
    terms: tuple[DelayTerm, ...],
    endpoint_neutral: EndpointNeutralFunctional | None,
    recovery_solver: AbstractNonlinearMethod,
    recovery_termination: NonlinearTermination,
    /,
) -> str:
    solver_cls = type(recovery_solver)
    digest = canonical_fingerprint(
        {
            "kind": "neutral-delay-problem",
            "label": identifier,
            "delay_terms": [(term.name, type(term).__name__) for term in terms],
            "implicit_recovery": endpoint_neutral is not None,
            "recovery_solver": {
                "type": f"{solver_cls.__module__}.{solver_cls.__qualname__}",
                "method_id": recovery_solver.method_id,
                "representation": repr(recovery_solver),
            },
            "recovery_termination": {
                "absolute_residual": recovery_termination.absolute_residual,
                "relative_residual": recovery_termination.relative_residual,
                "maximum_residual": recovery_termination.maximum_residual,
                "absolute_step": recovery_termination.absolute_step,
                "relative_step": recovery_termination.relative_step,
                "maximum_steps": recovery_termination.maximum_steps,
                "maximum_evaluations": recovery_termination.maximum_evaluations,
                "maximum_linear_iterations": recovery_termination.maximum_linear_iterations,
                "divergence_factor": recovery_termination.divergence_factor,
            },
        }
    )
    return f"{identifier}:{digest}"


def _initial_transformed_neutral_state(
    neutral_functional: NeutralFunctional,
    endpoint_neutral: EndpointNeutralFunctional | None,
    base: DelayDifferentialProblem,
    /,
) -> Array:
    initial_memory = _admit_initial_delay_memory(
        base.delay_terms,
        base.delay_names,
        base.t0,
        base.initial_state,
        base.history,
        base.history_derivative,
        base.args,
        base.state_shape,
        base.tangent_shape,
        base.state_geometry,
    )
    retarded = jnp.asarray(neutral_functional(base.t0, initial_memory, base.args))
    if retarded.shape != base.state_shape:
        raise ValueError("neutral_functional must preserve the state shape.")
    if endpoint_neutral is None:
        endpoint = jnp.zeros_like(base.initial_state)
    else:
        endpoint = jnp.asarray(
            endpoint_neutral(base.t0, base.initial_state, initial_memory, base.args)
        )
        if endpoint.shape != base.state_shape:
            raise ValueError("endpoint_neutral must preserve the state shape.")
    transformed = base.initial_state - retarded - endpoint
    return eqx.error_if(
        transformed,
        ~jnp.all(jnp.isfinite(transformed)),
        "NeutralDelayProblem initial transformed state must be finite.",
    )


@final
class NeutralDelayProblem(StrictModule):
    """Deterministic neutral equation in transformed-state form.

    The solved equation is ``d(y - N_r(t, y_t) - N_e(t, y, y_t))/dt = F``.
    ``neutral_functional`` is retarded. ``endpoint_neutral`` is optional and is
    recovered by a native ``phydrax.nonlinear`` solve at every numerical stage
    and accepted endpoint. Supports constant, state-dependent, distributed, and
    functional delay terms.
    """

    drift: DelayVectorField
    history: DelayHistory
    history_derivative: DelayHistoryDerivative | None
    delay_terms: tuple[DelayTerm, ...]
    initial_state: Array
    t0: Array
    t1: Array
    args: Any
    wiener_terms: tuple[DelayWienerTerm, ...]
    wiener_term_slices: frozendict[str, tuple[int, int]] = eqx.field(static=True)
    noise_shape: tuple[int, ...] = eqx.field(static=True)
    noise_id: str | None = eqx.field(static=True)
    interpretation: DifferentialInterpretation = eqx.field(static=True)
    state_geometry: AbstractStateGeometry | None
    state_geometry_id: str | None = eqx.field(static=True)
    initial_left_derivative: Array | None
    initial_right_derivative: Array
    initial_derivative_jump: Array | None
    initial_derivative_compatible: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    tangent_shape: tuple[int, ...] = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    neutral_functional: NeutralFunctional
    endpoint_neutral: EndpointNeutralFunctional | None
    transformed_initial_state: Array
    recovery_initial_guess: NeutralRecoveryGuess | None
    recovery_solver: AbstractNonlinearMethod
    recovery_termination: NonlinearTermination

    def __init__(
        self,
        neutral_functional: NeutralFunctional,
        differential: DelayVectorField,
        history: DelayHistory,
        delay_terms: Sequence[DelayTerm],
        /,
        *,
        t0: ArrayLike,
        t1: ArrayLike,
        args: Any = None,
        endpoint_neutral: EndpointNeutralFunctional | None = None,
        recovery_initial_guess: NeutralRecoveryGuess | None = None,
        recovery_solver: AbstractNonlinearMethod | None = None,
        recovery_termination: NonlinearTermination | None = None,
        history_derivative: DelayHistoryDerivative | None = None,
        state_geometry: AbstractStateGeometry | None = None,
        problem_id: str = "neutral-delay-problem",
    ) -> None:
        if not callable(neutral_functional):
            raise TypeError("neutral_functional must be callable.")
        if endpoint_neutral is not None and not callable(endpoint_neutral):
            raise TypeError("endpoint_neutral must be callable or None.")
        if recovery_initial_guess is not None and not callable(recovery_initial_guess):
            raise TypeError("recovery_initial_guess must be callable or None.")
        resolved_solver, resolved_termination = _validate_neutral_recovery(
            recovery_solver, recovery_termination
        )
        terms = _validate_neutral_delay_terms(delay_terms)
        if state_geometry is not None and not state_geometry.trivial:
            raise ValueError(
                "NeutralDelayProblem requires Euclidean state geometry until a "
                "geometry-specific subtraction contract is supplied."
            )

        base = DelayDifferentialProblem(
            differential,
            history,
            terms,
            t0=t0,
            t1=t1,
            args=args,
            history_derivative=history_derivative,
            state_geometry=state_geometry,
            problem_id=problem_id,
        )
        transformed = _initial_transformed_neutral_state(
            neutral_functional, endpoint_neutral, base
        )
        self.drift = base.drift
        self.history = base.history
        self.history_derivative = base.history_derivative
        self.delay_terms = base.delay_terms
        self.initial_state = base.initial_state
        self.t0 = base.t0
        self.t1 = base.t1
        self.args = base.args
        self.wiener_terms = base.wiener_terms
        self.wiener_term_slices = base.wiener_term_slices
        self.noise_shape = base.noise_shape
        self.noise_id = base.noise_id
        self.interpretation = base.interpretation
        self.state_geometry = base.state_geometry
        self.state_geometry_id = base.state_geometry_id
        self.initial_left_derivative = base.initial_left_derivative
        self.initial_right_derivative = base.initial_right_derivative
        self.initial_derivative_jump = base.initial_derivative_jump
        self.initial_derivative_compatible = base.initial_derivative_compatible
        self.state_shape = base.state_shape
        self.tangent_shape = base.tangent_shape
        self.problem_id = _neutral_problem_fingerprint(
            base.problem_id,
            terms,
            endpoint_neutral,
            resolved_solver,
            resolved_termination,
        )
        self.neutral_functional = neutral_functional
        self.endpoint_neutral = endpoint_neutral
        self.transformed_initial_state = transformed
        self.recovery_initial_guess = recovery_initial_guess
        self.recovery_solver = resolved_solver
        self.recovery_termination = resolved_termination

    @property
    def differential(self) -> DelayVectorField:
        return self.drift

    @property
    def neutral(self) -> bool:
        return True

    @property
    def implicit_recovery(self) -> bool:
        return self.endpoint_neutral is not None

    @property
    def stochastic(self) -> bool:
        return False

    @property
    def num_delays(self) -> int:
        return len(self.delay_terms)

    @property
    def delay_names(self) -> tuple[str, ...]:
        return tuple(term.name for term in self.delay_terms)

    @property
    def minimum_delay(self) -> Array:
        return jnp.min(
            jnp.stack(tuple(jnp.asarray(term.minimum_delay) for term in self.delay_terms))
        )

    @property
    def maximum_delay(self) -> Array | None:
        if any(
            isinstance(term, FunctionalDelay) and term.infinite_memory
            for term in self.delay_terms
        ):
            return None
        values = tuple(term.maximum_delay for term in self.delay_terms)
        if any(value is None for value in values):
            return None
        return jnp.max(jnp.stack(tuple(jnp.asarray(value) for value in values)))

    @property
    def has_state_dependent_delays(self) -> bool:
        return any(isinstance(term, StateDependentDelay) for term in self.delay_terms)

    @property
    def has_functional_delays(self) -> bool:
        return any(isinstance(term, FunctionalDelay) for term in self.delay_terms)

    @property
    def has_distributed_delays(self) -> bool:
        return any(isinstance(term, DistributedDelay) for term in self.delay_terms)


__all__ = [
    "ConstantDelay",
    "EndpointNeutralFunctional",
    "DelayDifferentialProblem",
    "DelayHistory",
    "DelayHistoryWindow",
    "DelayHistoryDerivative",
    "DelayTerm",
    "DelayValues",
    "DelayVectorField",
    "DelayWienerTerm",
    "DerivativeDelay",
    "DistributedDelay",
    "FunctionalDelay",
    "FunctionalDelayOutputKind",
    "HistoryFunctional",
    "DistributedDelayKernel",
    "NeutralDelayProblem",
    "NeutralFunctional",
    "NeutralRecoveryGuess",
    "PointDelay",
    "StateDependentDelay",
    "StateDependentLag",
]
