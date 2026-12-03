#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from .._dtype_names import inexact_result_type
from .._strict import StrictModule
from .._validation import finite_real_scalar, positive_integer
from ..linalg import inverse as matrix_inverse
from ..typing import checked, parse
from ._chart import CoordinateChart
from ._connection import christoffel_from_metric_jet
from ._jet import metric_jet
from ._metric import RiemannianMetric
from ._utils import _coordinates, _pointwise_array


BundleParallelTransportMethod: TypeAlias = Literal["rk4", "midpoint_magnus"]


def _promote_to_dtype(value: Array, dtype: np.dtype[Any], /) -> Array:
    return value if value.dtype == dtype else value.astype(dtype)


def _common_inexact_dtype(*dtypes: np.dtype[Any]) -> np.dtype[Any]:
    joined = jax.dtypes.canonicalize_dtype(np.result_type(*dtypes))
    return joined if jnp.issubdtype(joined, jnp.inexact) else inexact_result_type()


class VectorBundleConnection(StrictModule):
    """Connection coefficients on a fixed-rank trivialized vector bundle."""

    coefficient_function: Callable[[Array], Array]
    chart: CoordinateChart
    fiber_dimension: int

    @checked
    def __init__(
        self,
        coefficients: Callable[[Array], Array],
        /,
        *,
        chart: CoordinateChart,
        fiber_dimension: int,
    ) -> None:
        if not callable(coefficients):
            raise TypeError("Bundle-connection coefficients must be callable.")
        dimension = int(fiber_dimension)
        if dimension < 1:
            raise ValueError("Bundle fiber_dimension must be positive.")
        self.coefficient_function = coefficients
        self.chart = chart
        self.fiber_dimension = dimension

    def _coefficients_point(self, coordinates: Array, /) -> Array:
        values = jnp.asarray(self.coefficient_function(coordinates))
        expected = (
            self.fiber_dimension,
            self.fiber_dimension,
            self.chart.dimension,
        )
        if values.shape != expected:
            raise ValueError(
                f"Bundle connection coefficients must have shape {expected}; got {values.shape}."
            )
        return values

    def coefficients(self, coordinates: ArrayLike, /) -> Array:
        return _pointwise_array(
            self._coefficients_point,
            coordinates,
            self.chart.dimension,
        )

    def derivative(self, coordinates: ArrayLike, /) -> Array:
        return _pointwise_array(
            jax.jacfwd(self._coefficients_point),
            coordinates,
            self.chart.dimension,
        )


class _GaugeTransformedCoefficients(StrictModule):
    connection: VectorBundleConnection
    gauge: Callable[[Array], Array]

    def __init__(
        self,
        connection: VectorBundleConnection,
        gauge: Callable[[Array], Array],
        /,
    ) -> None:
        self.connection = connection
        self.gauge = gauge

    def _gauge(self, coordinates: Array, /) -> Array:
        value = jnp.asarray(self.gauge(coordinates))
        expected = (
            self.connection.fiber_dimension,
            self.connection.fiber_dimension,
        )
        if value.shape != expected:
            raise ValueError(f"Gauge transformation must have shape {expected}.")
        return value

    def __call__(self, coordinates: Array, /) -> Array:
        gauge = self._gauge(coordinates)
        inverse_result = matrix_inverse(gauge)
        inverse = eqx.error_if(
            inverse_result.value,
            ~inverse_result.successful,
            "Gauge transformation must be nonsingular.",
        )
        derivative = jax.jacfwd(self._gauge)(coordinates)
        coefficients = self.connection._coefficients_point(coordinates)
        conjugated = ein.contract("ac,cdi,db->abi", inverse, coefficients, gauge)
        inhomogeneous = ein.contract("ac,cbi->abi", inverse, derivative)
        return conjugated + inhomogeneous


def bundle_covariant_derivative(
    section: Callable[[Array], Array],
    connection: VectorBundleConnection,
    coordinates: ArrayLike,
    /,
) -> Array:
    """Return ``∇section[..., fiber, base]`` in one trivialization."""
    if not callable(section):
        raise TypeError("section must be callable.")
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")

    def section_point(point: Array) -> Array:
        value = jnp.asarray(section(point))
        expected = (connection.fiber_dimension,)
        if value.shape != expected:
            raise ValueError(f"Bundle section must have shape {expected}.")
        return value

    def evaluate(point: Array) -> Array:
        value = section_point(point)
        derivative = jax.jacfwd(section_point)(point)
        correction = ein.contract(
            "abi,b->ai", connection._coefficients_point(point), value
        )
        return derivative + correction

    return _pointwise_array(evaluate, coordinates, connection.chart.dimension)


def bundle_curvature(
    connection: VectorBundleConnection,
    coordinates: ArrayLike,
    /,
) -> Array:
    """Return curvature ``F[..., fiber, fiber, i, j]``."""
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("bundle_curvature requires a VectorBundleConnection.")

    def evaluate(point: Array) -> Array:
        coefficients = connection._coefficients_point(point)
        derivative = jax.jacfwd(connection._coefficients_point)(point)
        first_derivative = jnp.swapaxes(derivative, -1, -2) - derivative
        first_product = ein.contract("aci,cbj->abij", coefficients, coefficients)
        second_product = ein.contract("acj,cbi->abij", coefficients, coefficients)
        return first_derivative + first_product - second_product

    return _pointwise_array(evaluate, coordinates, connection.chart.dimension)


def gauge_transform_connection(
    connection: VectorBundleConnection,
    gauge: Callable[[Array], Array],
    /,
) -> VectorBundleConnection:
    """Transform ``A`` as ``G⁻¹ A G + G⁻¹ dG``."""
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")
    if not callable(gauge):
        raise TypeError("gauge must be callable.")
    return VectorBundleConnection(
        _GaugeTransformedCoefficients(connection, gauge),
        chart=connection.chart,
        fiber_dimension=connection.fiber_dimension,
    )


def gauge_curvature_residual(
    connection: VectorBundleConnection,
    gauge: Callable[[Array], Array],
    coordinates: ArrayLike,
    /,
) -> Array:
    """Return the residual of ``F' = G⁻¹ F G``."""
    transformed = gauge_transform_connection(connection, gauge)

    def evaluate(point: Array) -> Array:
        matrix = jnp.asarray(gauge(point))
        inverse_result = matrix_inverse(matrix)
        inverse = eqx.error_if(
            inverse_result.value,
            ~inverse_result.successful,
            "Gauge transformation must be nonsingular.",
        )
        curvature = bundle_curvature(connection, point)
        expected = ein.contract("ac,cdij,db->abij", inverse, curvature, matrix)
        actual = bundle_curvature(transformed, point)
        return jnp.max(jnp.abs(actual - expected))

    return _pointwise_array(evaluate, coordinates, connection.chart.dimension)


@final
class BundleParallelTransportResult(StrictModule):
    """Endpoint and optional trajectory of parallel transport along a curve."""

    transported: Array
    trajectory: Array | None
    orthogonality_residual: Array | None
    steps: int = eqx.field(static=True)
    method: BundleParallelTransportMethod = eqx.field(static=True)

    def __init__(
        self,
        transported: ArrayLike,
        trajectory: ArrayLike | None = None,
        orthogonality_residual: ArrayLike | None = None,
        *,
        steps: int,
        method: BundleParallelTransportMethod,
    ) -> None:
        transported_array = jnp.asarray(transported)
        if transported_array.ndim < 1 or transported_array.shape[-1] < 1:
            raise ValueError(
                "transported must have at least one axis and a positive fiber dimension; "
                f"got shape {transported_array.shape}."
            )
        step_count = positive_integer(steps, "steps")
        method_value = parse(method, BundleParallelTransportMethod, "method")
        batch_shape = transported_array.shape[:-1]
        fiber_dim = transported_array.shape[-1]

        trajectory_array: Array | None = None
        if trajectory is not None:
            trajectory_array = jnp.asarray(trajectory)
            expected_trajectory = (*batch_shape, step_count + 1, fiber_dim)
            if trajectory_array.shape != expected_trajectory:
                raise ValueError(
                    f"trajectory must have shape {expected_trajectory}; "
                    f"got {trajectory_array.shape}."
                )

        residual_array: Array | None = None
        if orthogonality_residual is not None:
            residual_array = jnp.asarray(orthogonality_residual)
            if residual_array.shape != batch_shape:
                raise ValueError(
                    f"orthogonality_residual must have shape {batch_shape}; "
                    f"got {residual_array.shape}."
                )

        self.transported = transported_array
        self.trajectory = trajectory_array
        self.orthogonality_residual = residual_array
        self.steps = step_count
        self.method = method_value


def bundle_metric_compatibility_residual(
    connection: VectorBundleConnection,
    fiber_metric: Callable[[Array], Array],
    coordinates: ArrayLike,
    /,
) -> Array:
    """Return pointwise ``max |∇_i h_{ab}|`` for a fiber metric ``h``."""
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")
    if not callable(fiber_metric):
        raise TypeError("fiber_metric must be callable.")

    expected = (connection.fiber_dimension, connection.fiber_dimension)

    def metric_point(point: Array) -> Array:
        value = jnp.asarray(fiber_metric(point))
        if value.shape != expected:
            raise ValueError(
                f"Fiber metric must have shape {expected}; got {value.shape}."
            )
        return value

    def evaluate(point: Array) -> Array:
        h = metric_point(point)
        dh = jax.jacfwd(metric_point)(point)
        coefficients = connection._coefficients_point(point)
        dtype = _common_inexact_dtype(dh.dtype, h.dtype, coefficients.dtype)
        h_typed = _promote_to_dtype(h, dtype)
        dh_typed = _promote_to_dtype(dh, dtype)
        coeff_typed = _promote_to_dtype(coefficients, dtype)
        first = ein.contract("cai,cb->abi", jnp.conj(coeff_typed), h_typed)
        second = ein.contract("ac,cbi->abi", h_typed, coeff_typed)
        residual = dh_typed - first - second
        return jnp.max(jnp.abs(residual))

    return _pointwise_array(evaluate, coordinates, connection.chart.dimension)


def bundle_connection_laplacian(
    section: Callable[[Array], Array],
    connection: VectorBundleConnection,
    metric: RiemannianMetric,
    coordinates: ArrayLike,
    /,
) -> Array:
    """Return the positive-semidefinite connection Laplacian ``Δ_∇ s = ∇*∇ s``.

    Uses the positive-semidefinite geometric sign convention

    ``Δ_∇ s = ∇*∇ s = -g^{ij} (∇_i ∇_j s - Γ^k_{ij} ∇_k s)``,

    which has the opposite sign to ``metrix.laplace_beltrami``
    (negative-semidefinite ``+g^{ij} ∇_i ∇_j``). On a trivial rank-1 bundle
    with zero connection, ``bundle_connection_laplacian`` equals
    ``-laplace_beltrami`` and agrees with ``metrix.hodge_laplacian`` on
    0-forms, matching the bundle heat semigroup ``exp(-t Δ_∇)``.
    """
    if not callable(section):
        raise TypeError("section must be callable.")
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")
    if not isinstance(metric, RiemannianMetric):
        raise TypeError("metric must be a RiemannianMetric.")
    if not connection.chart.compatible_with(metric.chart):
        raise ValueError(
            "Bundle connection and Riemannian metric charts must match: "
            f"{connection.chart.name!r} and {metric.chart.name!r}."
        )

    expected_fiber = (connection.fiber_dimension,)

    def section_point(point: Array) -> Array:
        value = jnp.asarray(section(point))
        if value.shape != expected_fiber:
            raise ValueError(
                f"Bundle section must have shape {expected_fiber}; got {value.shape}."
            )
        return value

    def cov_deriv(point: Array) -> Array:
        value = section_point(point)
        derivative = jax.jacfwd(section_point)(point)
        coefficients = connection._coefficients_point(point)
        cov_dtype = _common_inexact_dtype(
            derivative.dtype,
            coefficients.dtype,
            value.dtype,
        )
        correction = ein.contract(
            "abj,b->aj",
            _promote_to_dtype(coefficients, cov_dtype),
            _promote_to_dtype(value, cov_dtype),
        )
        return _promote_to_dtype(derivative, cov_dtype) + correction

    def evaluate(point: Array) -> Array:
        cov = cov_deriv(point)
        d_cov = jax.jacfwd(cov_deriv)(point)
        coefficients = connection._coefficients_point(point)
        jet = metric_jet(metric, point, order=1)
        christoffel = christoffel_from_metric_jet(jet)
        inv_metric = jet.inverse
        dtype = _common_inexact_dtype(
            d_cov.dtype,
            cov.dtype,
            coefficients.dtype,
            christoffel.dtype,
            inv_metric.dtype,
        )
        cov_typed = _promote_to_dtype(cov, dtype)
        d_cov_typed = _promote_to_dtype(d_cov, dtype)
        coeff_typed = _promote_to_dtype(coefficients, dtype)
        christoffel_typed = _promote_to_dtype(christoffel, dtype)
        inv_metric_typed = _promote_to_dtype(inv_metric, dtype)
        bundle_term = ein.contract("abi,bj->aji", coeff_typed, cov_typed)
        metric_term = ein.contract("kij,ak->aji", christoffel_typed, cov_typed)
        hessian = d_cov_typed + bundle_term - metric_term
        return -ein.contract("ij,aji->a", inv_metric_typed, hessian)

    return _pointwise_array(evaluate, coordinates, connection.chart.dimension)


def bundle_parallel_transport_rhs(
    connection: VectorBundleConnection,
    coordinates: ArrayLike,
    velocity: ArrayLike,
    fiber_vector: ArrayLike,
    /,
) -> Array:
    """Return the parallel-transport vector field ``-A^a_{bi}(x) v^i s^b``."""
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")
    base_dim = connection.chart.dimension
    fiber_dim = connection.fiber_dimension
    coord_array = _coordinates(coordinates, base_dim)
    velocity_array = jnp.asarray(velocity)
    if velocity_array.ndim < 1 or velocity_array.shape[-1] != base_dim:
        raise ValueError(
            f"Curve velocity must have trailing dimension {base_dim}; "
            f"got {velocity_array.shape}."
        )
    fiber_array = jnp.asarray(fiber_vector)
    if fiber_array.ndim < 1 or fiber_array.shape[-1] != fiber_dim:
        raise ValueError(
            f"Fiber vector must have trailing dimension {fiber_dim}; "
            f"got {fiber_array.shape}."
        )
    batch_shape = jnp.broadcast_shapes(
        coord_array.shape[:-1],
        velocity_array.shape[:-1],
        fiber_array.shape[:-1],
    )
    coefficients = connection.coefficients(coord_array)
    dtype = _common_inexact_dtype(
        coefficients.dtype,
        velocity_array.dtype,
        fiber_array.dtype,
    )
    coeff_broadcast = jnp.broadcast_to(
        _promote_to_dtype(coefficients, dtype),
        (*batch_shape, fiber_dim, fiber_dim, base_dim),
    )
    vel_broadcast = jnp.broadcast_to(
        _promote_to_dtype(velocity_array, dtype),
        (*batch_shape, base_dim),
    )
    fiber_broadcast = jnp.broadcast_to(
        _promote_to_dtype(fiber_array, dtype),
        (*batch_shape, fiber_dim),
    )
    return -ein.contract(
        "...abi,...i,...b->...a",
        coeff_broadcast,
        vel_broadcast,
        fiber_broadcast,
    )


def _validate_parallel_transport_inputs(
    connection: VectorBundleConnection,
    curve_points: ArrayLike,
    curve_velocities: ArrayLike,
    initial_fiber: ArrayLike,
    duration: float,
    method: BundleParallelTransportMethod,
    return_trajectory: bool,
    /,
) -> tuple[Array, Array, Array, np.dtype[Any], int, float, BundleParallelTransportMethod]:
    if not isinstance(connection, VectorBundleConnection):
        raise TypeError("connection must be a VectorBundleConnection.")
    method_value = parse(method, BundleParallelTransportMethod, "method")
    duration_value = finite_real_scalar(duration, "duration")
    if duration_value <= 0.0:
        raise ValueError("duration must be positive.")
    if not isinstance(return_trajectory, bool):
        raise TypeError("return_trajectory must be a bool.")

    base_dim = connection.chart.dimension
    fiber_dim = connection.fiber_dimension
    points = jnp.asarray(curve_points)
    if points.ndim < 2 or points.shape[-1] != base_dim:
        raise ValueError(
            f"curve_points must have shape (..., num_samples, {base_dim}); "
            f"got {points.shape}."
        )
    num_samples = points.shape[-2]
    if num_samples < 2:
        raise ValueError(
            f"curve_points must contain at least 2 samples; got {num_samples}."
        )

    velocities = jnp.asarray(curve_velocities)
    if velocities.shape != points.shape:
        raise ValueError(
            f"curve_velocities must match curve_points shape {points.shape}; "
            f"got {velocities.shape}."
        )

    batch_shape = points.shape[:-2]
    initial = jnp.asarray(initial_fiber)
    expected_initial = (*batch_shape, fiber_dim)
    if initial.shape != expected_initial:
        raise ValueError(
            f"initial_fiber must have shape {expected_initial}; got {initial.shape}."
        )

    default_float_dtype = inexact_result_type()
    points_inexact = (
        points
        if jnp.issubdtype(points.dtype, jnp.inexact)
        else points.astype(default_float_dtype)
    )
    velocities_inexact = (
        velocities
        if jnp.issubdtype(velocities.dtype, jnp.inexact)
        else velocities.astype(points_inexact.dtype)
    )
    curve_dtype = _common_inexact_dtype(points_inexact.dtype, velocities_inexact.dtype)
    points_inexact = _promote_to_dtype(points_inexact, curve_dtype)
    velocities_inexact = _promote_to_dtype(velocities_inexact, curve_dtype)

    coeff_struct = jax.eval_shape(
        connection._coefficients_point,
        jax.ShapeDtypeStruct((base_dim,), points_inexact.dtype),
    )
    state_dtype = _common_inexact_dtype(
        initial.dtype,
        coeff_struct.dtype,
        velocities_inexact.dtype,
    )
    initial_state = _promote_to_dtype(initial, state_dtype)
    return (
        points_inexact,
        velocities_inexact,
        initial_state,
        state_dtype,
        num_samples - 1,
        duration_value,
        method_value,
    )


def _parallel_transport_single_curve(
    connection: VectorBundleConnection,
    points: Array,
    velocities: Array,
    initial_state: Array,
    /,
    *,
    state_dtype: np.dtype[Any],
    steps: int,
    duration: float,
    method: BundleParallelTransportMethod,
    return_trajectory: bool,
) -> tuple[Array, Array | None]:
    step_size = duration / steps
    curve_dtype = points.dtype
    half_curve = jnp.asarray(0.5, dtype=curve_dtype)
    eighth_dt_curve = jnp.asarray(step_size / 8.0, dtype=curve_dtype)
    three_halves_inv_dt_curve = jnp.asarray(1.5 / step_size, dtype=curve_dtype)
    quarter_curve = jnp.asarray(0.25, dtype=curve_dtype)

    x_start = points[:-1]
    x_end = points[1:]
    v_start = velocities[:-1]
    v_end = velocities[1:]
    # Cubic Hermite midpoint interpolation preserves O(dt^4) local accuracy for
    # both x(t_mid) and v(t_mid) on smooth curves with v(t) = dx/dt.
    x_mid = half_curve * (x_start + x_end) + eighth_dt_curve * (v_start - v_end)
    v_mid = three_halves_inv_dt_curve * (x_end - x_start) - quarter_curve * (
        v_start + v_end
    )

    dt = jnp.asarray(step_size, dtype=state_dtype)

    match method:
        case "midpoint_magnus":

            def magnus_step(
                state: Array,
                interval: tuple[Array, Array],
            ) -> tuple[Array, Array | None]:
                xm, vm = interval
                coefficients = _promote_to_dtype(
                    connection._coefficients_point(xm), state_dtype
                )
                vm_typed = _promote_to_dtype(vm, state_dtype)
                generator = -dt * ein.contract("abi,i->ab", coefficients, vm_typed)
                # Direct small fiber-block propagator materialization inside lax.scan;
                # phydrax.linalg does not yet expose a small-block dense expm.
                propagator = jsp.linalg.expm(generator)
                next_state = propagator @ state
                return next_state, (next_state if return_trajectory else None)

            final_state, history = jax.lax.scan(
                magnus_step,
                initial_state,
                (x_mid, v_mid),
            )
        case "rk4":
            half_dt = jnp.asarray(0.5 * step_size, dtype=state_dtype)
            sixth_dt = jnp.asarray(step_size / 6.0, dtype=state_dtype)
            two = jnp.asarray(2.0, dtype=state_dtype)

            def rhs_point(point: Array, vel: Array, vec: Array) -> Array:
                coefficients = _promote_to_dtype(
                    connection._coefficients_point(point), state_dtype
                )
                vel_typed = _promote_to_dtype(vel, state_dtype)
                return -ein.contract("abi,i,b->a", coefficients, vel_typed, vec)

            def rk4_step(
                state: Array,
                interval: tuple[Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array | None]:
                x0, xm, x1, v0, vm, v1 = interval
                k1 = rhs_point(x0, v0, state)
                k2 = rhs_point(xm, vm, state + half_dt * k1)
                k3 = rhs_point(xm, vm, state + half_dt * k2)
                k4 = rhs_point(x1, v1, state + dt * k3)
                next_state = state + sixth_dt * (k1 + two * k2 + two * k3 + k4)
                return next_state, (next_state if return_trajectory else None)

            final_state, history = jax.lax.scan(
                rk4_step,
                initial_state,
                (x_start, x_mid, x_end, v_start, v_mid, v_end),
            )
        case _:
            assert_never(method)

    if not return_trajectory:
        return final_state, None
    if history is None:
        raise RuntimeError("Parallel transport scan did not record trajectory states.")
    trajectory = jnp.concatenate((initial_state[None, :], history), axis=0)
    return final_state, trajectory


def integrate_bundle_parallel_transport(
    connection: VectorBundleConnection,
    curve_points: ArrayLike,
    curve_velocities: ArrayLike,
    initial_fiber: ArrayLike,
    /,
    *,
    duration: float = 1.0,
    method: BundleParallelTransportMethod = "midpoint_magnus",
    return_trajectory: bool = False,
) -> BundleParallelTransportResult:
    """Integrate parallel transport ``ds/dt = -A(x(t)) v(t) s(t)`` along a curve."""
    (
        points,
        velocities,
        initial_state,
        state_dtype,
        steps,
        duration_value,
        method_value,
    ) = _validate_parallel_transport_inputs(
        connection,
        curve_points,
        curve_velocities,
        initial_fiber,
        duration,
        method,
        return_trajectory,
    )
    batch_shape = points.shape[:-2]
    num_samples = points.shape[-2]
    base_dim = connection.chart.dimension
    fiber_dim = connection.fiber_dimension

    def solve_one(pts: Array, vels: Array, s0: Array) -> tuple[Array, Array | None]:
        return _parallel_transport_single_curve(
            connection,
            pts,
            vels,
            s0,
            state_dtype=state_dtype,
            steps=steps,
            duration=duration_value,
            method=method_value,
            return_trajectory=return_trajectory,
        )

    if not batch_shape:
        transported, trajectory = solve_one(points, velocities, initial_state)
    else:
        flat_points = points.reshape((-1, num_samples, base_dim))
        flat_velocities = velocities.reshape((-1, num_samples, base_dim))
        flat_initial = initial_state.reshape((-1, fiber_dim))
        flat_final, flat_trajectory = jax.vmap(solve_one)(
            flat_points,
            flat_velocities,
            flat_initial,
        )
        transported = flat_final.reshape((*batch_shape, fiber_dim))
        trajectory = (
            None
            if flat_trajectory is None
            else flat_trajectory.reshape((*batch_shape, steps + 1, fiber_dim))
        )

    orthogonality_residual = jnp.abs(
        jnp.linalg.norm(transported, axis=-1) - jnp.linalg.norm(initial_state, axis=-1)
    )
    return BundleParallelTransportResult(
        transported,
        trajectory=trajectory,
        orthogonality_residual=orthogonality_residual,
        steps=steps,
        method=method_value,
    )


__all__ = [
    "BundleParallelTransportMethod",
    "BundleParallelTransportResult",
    "VectorBundleConnection",
    "bundle_connection_laplacian",
    "bundle_covariant_derivative",
    "bundle_curvature",
    "bundle_metric_compatibility_residual",
    "bundle_parallel_transport_rhs",
    "gauge_curvature_residual",
    "gauge_transform_connection",
    "integrate_bundle_parallel_transport",
]
