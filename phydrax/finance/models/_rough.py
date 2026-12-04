#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Measure-neutral rough, path-dependent, and signature volatility models.

All simulators and evaluators in this module are market-agnostic mathematical
infrastructure. Carry rates and dividend yields are supplied explicitly at
evaluation boundaries rather than embedded into model records, and simulated
path batches carry explicit ``candidate_only = True`` non-claim metadata.
"""

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.special as jsp
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._interpolation import linear_interpolate
from ..._polynomial._orthogonal import legendre_rule_data
from ..._strict import StrictModule
from ...integration._rules import GaussianCubatureRule
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    GeneralizedLSMR,
    HermitianSpectrum,
    LinearSolvePolicy,
    OperatorProperties,
    TolerancePolicy,
)
from ...optim import least_squares, LevenbergMarquardt, OptimizationTermination
from ...stochastic._cubature_path import (
    straight_wiener_cubature_path,
    WienerCubaturePathData,
)
from ...stochastic._signature_recurrent import (
    SignatureRecurrentCell,
    SignatureRecurrentState,
)
from ...typing import checked, ConvertibleToArray, parse, PRNGKey


type RoughBergomiSimulationMethod = Literal["soe", "exact_cholesky"]

_VOLTERRA_QUADRATURE_NODES = 64
_DEFAULT_LIFT_FACTORS = 8
_DEFAULT_LIFT_QUADRATURE_NODES = 96
_DEFAULT_LIFT_MAX_STEPS = 128
_PDV_SQRT_EPS = 1.0e-12


def _scalar(value: ArrayLike, name: str, /, *, positive: bool = False) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.shape != ():
        raise ValueError(f"{name} must be scalar.")
    invalid = ~jnp.isfinite(array) | ((array <= 0.0) if positive else False)
    return eqx.error_if(
        array, invalid, f"{name} must be finite" + (" and positive." if positive else ".")
    )


def _nonnegative_scalar(value: ArrayLike, name: str, /) -> Array:
    array = _scalar(value, name)
    return eqx.error_if(array, array < 0.0, f"{name} must be finite and non-negative.")


def _unit_interval_scalar(value: ArrayLike, name: str, /) -> Array:
    array = _scalar(value, name)
    return eqx.error_if(
        array, (array < 0.0) | (array > 1.0), f"{name} must lie in [0, 1]."
    )


def _rho(value: ArrayLike) -> Array:
    rho = _scalar(value, "correlation")
    return eqx.error_if(
        rho, jnp.abs(rho) >= 1.0, "correlation must lie strictly in (-1, 1)."
    )


def _positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return value


def _vector(
    value: ConvertibleToArray,
    name: str,
    /,
    *,
    expected_size: int | None = None,
    positive: bool = False,
    nonnegative: bool = False,
) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty rank-one vector.")
    if expected_size is not None and array.size != expected_size:
        raise ValueError(f"{name} must have length {expected_size}; got {array.size}.")
    invalid = jnp.any(~jnp.isfinite(array))
    if positive:
        invalid = invalid | jnp.any(array <= 0.0)
    elif nonnegative:
        invalid = invalid | jnp.any(array < 0.0)
    return eqx.error_if(array, invalid, f"{name} contains invalid entries.")


def _curve(times: ArrayLike, values: ArrayLike, /) -> tuple[Array, Array]:
    times_ = jnp.asarray(times, dtype=jnp.float64)
    values_ = jnp.asarray(values, dtype=jnp.float64)
    if times_.ndim != 1 or times_.size < 2 or values_.shape != times_.shape:
        raise ValueError(
            "forward variance times and values must be aligned vectors "
            "with at least two nodes."
        )
    times_ = eqx.error_if(
        times_,
        jnp.any(~jnp.isfinite(times_))
        | jnp.any(times_ < 0.0)
        | jnp.any(jnp.diff(times_) <= 0.0),
        "forward variance times must be finite, non-negative and strictly increasing.",
    )
    values_ = eqx.error_if(
        values_,
        jnp.any(~jnp.isfinite(values_)) | jnp.any(values_ <= 0.0),
        "forward variance values must be finite and strictly positive.",
    )
    return times_, values_


def _hurst_scalar(value: ArrayLike, name: str = "hurst") -> Array:
    hurst_ = _scalar(value, name)
    return eqx.error_if(
        hurst_,
        (hurst_ <= 0.0) | (hurst_ >= 0.5),
        f"{name} must lie strictly in (0, 0.5).",
    )


def _smooth_positive_floor(value: Array, floor: Array, smoothness: Array) -> Array:
    """Smooth ``C^inf`` positive floor preserving linearity well above ``floor``."""
    return floor + smoothness * jax.nn.softplus((value - floor) / smoothness)


def _safe_sqrt_nonnegative(value: Array) -> Array:
    """Exact ``sqrt(max(value, 0))`` with finite zero derivative on ``value <= 0``."""
    positive = value > 0.0
    safe = jnp.where(positive, value, 1.0)
    return jnp.where(positive, jnp.sqrt(safe), 0.0)


def _factor_psd_root(matrix: Array, name: str, /) -> Array:
    """Compute a lower-triangular Cholesky or PSD spectral root via ``phydrax.linalg``."""
    sym = 0.5 * (matrix + matrix.T)
    properties = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "verified",
            "positive_semidefinite": "verified",
            "positive_definite": "verified",
        },
    )
    prepared = factorize(
        DenseLinearOperator(sym, properties=properties),
        FactorizationPolicy("cholesky"),
    )
    state = prepared.prepared_solve.state
    cholesky_factor = state.factor
    invalid = state.invalid
    safe_cholesky = jnp.where(
        invalid,
        jnp.eye(sym.shape[0], dtype=sym.dtype),
        cholesky_factor,
    )

    def _spectral_root(mat: Array) -> Array:
        spectrum = HermitianSpectrum(mat, tolerance=1.0e-12)
        scale = jnp.maximum(jnp.max(jnp.abs(jnp.diag(mat))), 1.0)
        eigenvalues = eqx.error_if(
            spectrum.eigenvalues,
            jnp.min(spectrum.eigenvalues) < -1.0e-9 * scale,
            f"{name} covariance matrix must be positive semidefinite.",
        )
        return spectrum.eigenvectors * jnp.sqrt(jnp.maximum(eigenvalues, 0.0))[None, :]

    return jax.lax.cond(invalid, _spectral_root, lambda _: safe_cholesky, sym)


def _ou_step_covariance_root(mean_reversions: Array, dt: Array) -> Array:
    """Factor the exact ``(K + 1) x (K + 1)`` OU innovation covariance over ``dt``."""
    phi1 = -jnp.expm1(-mean_reversions * dt) / mean_reversions
    x_sum = mean_reversions[:, None] + mean_reversions[None, :]
    cov_xi = -jnp.expm1(-x_sum * dt) / x_sum
    size = mean_reversions.shape[0] + 1
    covariance = jnp.zeros((size, size), dtype=jnp.float64)
    covariance = (
        covariance.at[0, 0]
        .set(dt)
        .at[0, 1:]
        .set(phi1)
        .at[1:, 0]
        .set(phi1)
        .at[1:, 1:]
        .set(cov_xi)
    )
    return _factor_psd_root(covariance, "markovian-ou")


def _validate_simulation_inputs(
    spot: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike,
    horizon: ArrayLike,
    num_steps: int,
    num_paths: int,
) -> tuple[Array, Array, Array, Array, int, int]:
    spot_ = _scalar(spot, "spot", positive=True)
    rate_ = _scalar(rate, "rate")
    dividend_ = _scalar(dividend_yield, "dividend_yield")
    horizon_ = _scalar(horizon, "horizon", positive=True)
    steps_ = _positive_int(num_steps, "num_steps")
    paths_ = _positive_int(num_paths, "num_paths")
    return spot_, rate_, dividend_, horizon_, steps_, paths_


def _validate_lift_for_model(
    lift: MarkovianRoughLift, hurst: Array, horizon: Array
) -> MarkovianRoughLift:
    mismatch = (jnp.abs(lift.hurst - hurst) > 1.0e-6) | (
        horizon > lift.horizon * (1.0 + 1.0e-6)
    )
    checked_weights = eqx.error_if(
        lift.weights,
        mismatch,
        "MarkovianRoughLift hurst and horizon must cover the requested simulation.",
    )
    return eqx.tree_at(lambda item: item.weights, lift, checked_weights)


def fractional_kernel_weights(
    exponent: ArrayLike, step_size: ArrayLike, num_steps: int, /
) -> Array:
    """Cell-average weights for the kernel ``t ** (exponent - 1)``."""

    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer.")
    alpha = _scalar(exponent, "exponent")
    alpha = eqx.error_if(
        alpha, (alpha <= 0.0) | (alpha >= 1.0), "exponent must lie in (0, 1)."
    )
    dt = _scalar(step_size, "step_size", positive=True)
    upper = jnp.arange(1, num_steps + 1, dtype=dt.dtype)
    lower = upper - 1.0
    return dt ** (alpha - 1.0) * (upper**alpha - lower**alpha) / alpha


def _resolve_simulation_times(
    horizon: Array,
    num_steps: int,
    times: ConvertibleToArray | None,
) -> tuple[Array, bool]:
    if times is None:
        return jnp.linspace(0.0, horizon, num_steps + 1, dtype=jnp.float64), True
    grid = jnp.asarray(times, dtype=jnp.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("times must be a 1D vector with at least two nodes.")
    invalid = (
        jnp.any(~jnp.isfinite(grid))
        | (jnp.abs(grid[0]) > 1.0e-12)
        | jnp.any(jnp.diff(grid) <= 0.0)
        | (grid[-1] > horizon * (1.0 + 1.0e-9))
    )
    grid = eqx.error_if(
        grid,
        invalid,
        "times must be finite, strictly increasing from 0, and bounded by horizon.",
    )
    return grid, False


@final
class RoughBergomiModel(StrictModule):
    """Rough Bergomi forward-variance model with explicit initial curve."""

    hurst: Array
    volatility_of_variance: Array
    correlation: Array
    forward_variance_times: Array
    forward_variance_values: Array
    curve_size: int = eqx.field(static=True)

    def __init__(
        self,
        hurst: ArrayLike,
        volatility_of_variance: ArrayLike,
        correlation: ArrayLike,
        forward_variance_times: ArrayLike,
        forward_variance_values: ArrayLike,
        /,
    ) -> None:
        hurst_ = _scalar(hurst, "hurst")
        hurst_ = eqx.error_if(
            hurst_,
            (hurst_ <= 0.0) | (hurst_ >= 0.5),
            "rough Bergomi hurst must lie in (0, 0.5).",
        )
        times, values = _curve(forward_variance_times, forward_variance_values)
        self.hurst = hurst_
        self.volatility_of_variance = _scalar(
            volatility_of_variance, "volatility_of_variance", positive=True
        )
        self.correlation = _rho(correlation)
        self.forward_variance_times = times
        self.forward_variance_values = values
        self.curve_size = times.size

    def forward_variance(self, time: ArrayLike, /) -> Array:
        time_ = jnp.asarray(time, dtype=jnp.float64)
        time_ = eqx.error_if(
            time_,
            jnp.any(~jnp.isfinite(time_)) | jnp.any(time_ < 0.0),
            "time must be finite and non-negative.",
        )
        return linear_interpolate(
            self.forward_variance_times, self.forward_variance_values, time_
        ).values

    def kernel_weights(self, step_size: ArrayLike, num_steps: int, /) -> Array:
        return fractional_kernel_weights(self.hurst + 0.5, step_size, num_steps)


@final
class RoughHestonModel(StrictModule):
    """Fractional-Volterra Heston parameters with alpha in (1/2, 1)."""

    fractional_order: Array
    mean_reversion: Array
    long_run_variance: Array
    volatility_of_variance: Array
    correlation: Array
    initial_variance: Array

    def __init__(
        self,
        fractional_order: ArrayLike,
        mean_reversion: ArrayLike,
        long_run_variance: ArrayLike,
        volatility_of_variance: ArrayLike,
        correlation: ArrayLike,
        initial_variance: ArrayLike,
        /,
    ) -> None:
        order = _scalar(fractional_order, "fractional_order")
        order = eqx.error_if(
            order,
            (order <= 0.5) | (order >= 1.0),
            "fractional_order must lie in (0.5, 1).",
        )
        self.fractional_order = order
        self.mean_reversion = _scalar(mean_reversion, "mean_reversion", positive=True)
        self.long_run_variance = _scalar(
            long_run_variance, "long_run_variance", positive=True
        )
        self.volatility_of_variance = _scalar(
            volatility_of_variance, "volatility_of_variance", positive=True
        )
        self.correlation = _rho(correlation)
        self.initial_variance = _scalar(
            initial_variance, "initial_variance", positive=True
        )

    @property
    def hurst(self) -> Array:
        return self.fractional_order - 0.5

    def kernel_weights(self, step_size: ArrayLike, num_steps: int, /) -> Array:
        return fractional_kernel_weights(self.fractional_order, step_size, num_steps)


@final
class MarkovianRoughLift(StrictModule):
    """Positive SOE Markovian lift of ``t**(H - 1/2) / Gamma(H + 1/2)``."""

    hurst: Array
    horizon: Array
    min_time: Array
    weights: Array
    mean_reversions: Array
    l2_kernel_error: Array
    relative_l2_error: Array
    max_grid_error: Array
    converged: Array
    num_factors: int = eqx.field(static=True)

    def __init__(
        self,
        hurst: ArrayLike,
        horizon: ArrayLike,
        min_time: ArrayLike,
        weights: ArrayLike,
        mean_reversions: ArrayLike,
        /,
        *,
        l2_kernel_error: ArrayLike,
        relative_l2_error: ArrayLike,
        max_grid_error: ArrayLike,
        converged: ArrayLike = True,
    ) -> None:
        hurst_ = _hurst_scalar(hurst)
        horizon_ = _scalar(horizon, "horizon", positive=True)
        min_time_ = _scalar(min_time, "min_time", positive=True)
        min_time_ = eqx.error_if(
            min_time_,
            min_time_ >= horizon_,
            "min_time must be strictly less than horizon.",
        )
        weights_ = _vector(weights, "weights", positive=True)
        nodes_ = _vector(
            mean_reversions,
            "mean_reversions",
            expected_size=weights_.size,
            positive=True,
        )
        self.hurst = hurst_
        self.horizon = horizon_
        self.min_time = min_time_
        self.weights = weights_
        self.mean_reversions = nodes_
        self.l2_kernel_error = _nonnegative_scalar(l2_kernel_error, "l2_kernel_error")
        self.relative_l2_error = _nonnegative_scalar(
            relative_l2_error, "relative_l2_error"
        )
        self.max_grid_error = _nonnegative_scalar(max_grid_error, "max_grid_error")
        self.converged = jnp.asarray(converged, dtype=jnp.bool_)
        self.num_factors = weights_.size

    def evaluate(self, times: ArrayLike, /) -> Array:
        """Evaluate the Markovian SOE kernel ``sum_k c_k exp(-x_k t)``."""
        t = jnp.asarray(times, dtype=jnp.float64)
        t = eqx.error_if(
            t,
            jnp.any(~jnp.isfinite(t)) | jnp.any(t < 0.0),
            "times must be finite and non-negative.",
        )
        exponentials = jnp.exp(-t[..., None] * self.mean_reversions)
        return ein.contract("...k,k->...", exponentials, self.weights)

    def exact_kernel(self, times: ArrayLike, /) -> Array:
        """Evaluate the exact fractional kernel ``t**(H - 1/2) / Gamma(H + 1/2)``."""
        t = jnp.asarray(times, dtype=jnp.float64)
        t = eqx.error_if(
            t,
            jnp.any(~jnp.isfinite(t)) | jnp.any(t <= 0.0),
            "exact fractional kernel requires strictly positive finite times.",
        )
        return (t ** (self.hurst - 0.5)) / jsp.gamma(self.hurst + 0.5)

    def kernel_l2_variance(self, times: ArrayLike, /) -> Array:
        """Exact ``int_0^t K_SOE(s)^2 ds`` for Wick-exponential normalization."""
        t = jnp.asarray(times, dtype=jnp.float64)
        t = eqx.error_if(
            t,
            jnp.any(~jnp.isfinite(t)) | jnp.any(t < 0.0),
            "times must be finite and non-negative.",
        )
        x_sum = self.mean_reversions[:, None] + self.mean_reversions[None, :]
        weight_outer = self.weights[:, None] * self.weights[None, :]
        gram_t = -jnp.expm1(-t[..., None, None] * x_sum) / x_sum
        return ein.contract("...jk,jk->...", gram_t, weight_outer)


def _log_quadrature_grid(
    min_time: Array, horizon: Array, num_quadrature_nodes: int
) -> tuple[Array, Array]:
    rule = legendre_rule_data(num_quadrature_nodes)
    log_lo = jnp.log(min_time)
    log_hi = jnp.log(horizon)
    half_span = 0.5 * (log_hi - log_lo)
    times = jnp.exp(half_span * rule.nodes + 0.5 * (log_lo + log_hi))
    dt_weights = half_span * rule.weights * times
    return times, dt_weights


def _bernstein_initial_parameters(
    hurst: Array,
    min_time: Array,
    horizon: Array,
    num_factors: int,
    lx_lo: Array,
    lx_hi: Array,
) -> Array:
    alpha = hurst + 0.5
    beta = 0.5 - hurst
    node_rule = legendre_rule_data(num_factors)
    lx_min = jnp.log(0.05 / horizon)
    lx_max = jnp.log(5.0 / min_time)
    half_x = 0.5 * (lx_max - lx_min)
    log_x0 = half_x * node_rule.nodes + 0.5 * (lx_min + lx_max)
    x0 = jnp.exp(log_x0)
    c0 = (half_x * node_rule.weights) * (x0**beta) / (jsp.gamma(alpha) * jsp.gamma(beta))
    frac0 = jnp.clip((log_x0 - lx_lo) / (lx_hi - lx_lo), 1.0e-4, 1.0 - 1.0e-4)
    z0 = jnp.log(frac0 / (1.0 - frac0))
    return jnp.concatenate((jnp.log(c0), z0))


def fit_markovian_rough_lift(
    hurst: ArrayLike,
    horizon: ArrayLike,
    num_factors: int = _DEFAULT_LIFT_FACTORS,
    *,
    min_time: ArrayLike | None = None,
    num_quadrature_nodes: int = _DEFAULT_LIFT_QUADRATURE_NODES,
    max_steps: int = _DEFAULT_LIFT_MAX_STEPS,
) -> MarkovianRoughLift:
    """Fit a positive multi-factor SOE Markovian approximation to the rough kernel.

    Minimizes the exact weighted ``L^2([min_time, horizon])`` error of
    ``K_SOE(t) = sum_k c_k exp(-x_k t)`` against ``t**(H - 1/2) / Gamma(H + 1/2)``
    via log-transformed Gauss--Legendre quadrature and ``phydrax.optim``
    Levenberg--Marquardt with smooth positivity constraints.
    """
    hurst_ = _hurst_scalar(hurst)
    horizon_ = _scalar(horizon, "horizon", positive=True)
    factors = _positive_int(num_factors, "num_factors")
    quad_nodes = _positive_int(num_quadrature_nodes, "num_quadrature_nodes", minimum=16)
    steps = _positive_int(max_steps, "max_steps")
    min_time_ = (
        1.0e-3 * horizon_
        if min_time is None
        else _scalar(min_time, "min_time", positive=True)
    )
    min_time_ = eqx.error_if(
        min_time_,
        min_time_ >= horizon_,
        "min_time must be strictly less than horizon.",
    )
    t_grid, dt_weights = _log_quadrature_grid(min_time_, horizon_, quad_nodes)
    gamma_alpha = jsp.gamma(hurst_ + 0.5)
    k_true = (t_grid ** (hurst_ - 0.5)) / gamma_alpha
    k_norm_sq = (horizon_ ** (2.0 * hurst_) - min_time_ ** (2.0 * hurst_)) / (
        2.0 * hurst_ * (gamma_alpha**2)
    )
    k_norm = jnp.sqrt(k_norm_sq)
    sqrt_w = jnp.sqrt(dt_weights) / k_norm

    lx_lo = jnp.log(1.0e-4 / horizon_)
    lx_hi = jnp.log(20.0 / min_time_)
    initial = _bernstein_initial_parameters(
        hurst_, min_time_, horizon_, factors, lx_lo, lx_hi
    )

    def _unpack(params: Array) -> tuple[Array, Array]:
        weights = jnp.exp(jnp.clip(params[:factors], -30.0, 30.0))
        log_nodes = lx_lo + (lx_hi - lx_lo) * jax.nn.sigmoid(params[factors:])
        return weights, jnp.exp(log_nodes)

    def _residual(params: Array, _: None) -> Array:
        weights, nodes = _unpack(params)
        pred = ein.contract(
            "mk,k->m", jnp.exp(-t_grid[:, None] * nodes[None, :]), weights
        )
        return sqrt_w * (pred - k_true)

    result = least_squares(
        _residual,
        initial,
        method=LevenbergMarquardt(
            initial_damping=1.0e-4,
            linear_policy=LinearSolvePolicy(
                GeneralizedLSMR(),
                tolerance=TolerancePolicy(
                    relative=1.0e-11, absolute=1.0e-13, max_steps=128
                ),
            ),
        ),
        termination=OptimizationTermination(
            maximum_steps=steps,
            absolute_optimality=1.0e-5,
            relative_optimality=1.0e-5,
            absolute_step=1.0e-12,
            relative_step=1.0e-12,
        ),
    )
    weights, nodes = _unpack(result.parameters)
    order = jnp.argsort(nodes)
    weights = weights[order]
    nodes = nodes[order]
    pred = ein.contract("mk,k->m", jnp.exp(-t_grid[:, None] * nodes[None, :]), weights)
    diff = pred - k_true
    l2_error = jnp.sqrt(jnp.maximum(jnp.sum(dt_weights * (diff**2)), 0.0))
    relative_error = l2_error / k_norm
    max_error = jnp.max(jnp.abs(diff))
    converged = (
        jnp.asarray(result.successful, dtype=jnp.bool_)
        & jnp.isfinite(l2_error)
        & jnp.all(jnp.isfinite(weights))
        & jnp.all(jnp.isfinite(nodes))
    )
    return MarkovianRoughLift(
        hurst_,
        horizon_,
        min_time_,
        weights,
        nodes,
        l2_kernel_error=l2_error,
        relative_l2_error=relative_error,
        max_grid_error=max_error,
        converged=converged,
    )


def _validate_path_batch_arrays(
    times: ArrayLike,
    spot_paths: ArrayLike,
    variance_paths: ArrayLike,
    integrated_variance: ArrayLike,
    factor_states: ArrayLike | None,
) -> tuple[Array, Array, Array, Array, Array | None]:
    times_ = jnp.asarray(times, dtype=jnp.float64)
    spots_ = jnp.asarray(spot_paths, dtype=jnp.float64)
    variances_ = jnp.asarray(variance_paths, dtype=jnp.float64)
    integrated_ = jnp.asarray(integrated_variance, dtype=jnp.float64)
    if times_.ndim != 1 or times_.size < 2:
        raise ValueError("times must be a vector with at least two nodes.")
    if spots_.ndim != 2 or spots_.shape[1] != times_.size:
        raise ValueError("spot_paths must have shape (num_paths, num_times).")
    if variances_.shape != spots_.shape:
        raise ValueError("variance_paths must match spot_paths shape.")
    if integrated_.shape != (spots_.shape[0],):
        raise ValueError("integrated_variance must have shape (num_paths,).")
    factors_: Array | None = None
    if factor_states is not None:
        factors_ = jnp.asarray(factor_states, dtype=jnp.float64)
        if factors_.ndim != 3 or factors_.shape[:2] != spots_.shape:
            raise ValueError(
                "factor_states must have shape (num_paths, num_times, num_factors)."
            )
    return times_, spots_, variances_, integrated_, factors_


def _compute_path_validity(
    spots: Array,
    variances: Array,
    integrated: Array,
    factors: Array | None,
    supplied_valid: ArrayLike | None,
) -> Array:
    computed = (
        jnp.all(jnp.isfinite(spots) & (spots > 0.0), axis=1)
        & jnp.all(jnp.isfinite(variances) & (variances >= 0.0), axis=1)
        & jnp.isfinite(integrated)
        & (integrated >= 0.0)
    )
    if factors is not None:
        computed = computed & jnp.all(jnp.isfinite(factors), axis=(1, 2))
    if supplied_valid is None:
        return computed
    valid_ = jnp.asarray(supplied_valid, dtype=jnp.bool_) & computed
    if valid_.shape != (spots.shape[0],):
        raise ValueError("valid must have shape (num_paths,).")
    return valid_


@final
class RoughPathBatch(StrictModule):
    """Simulated rough, path-dependent, or signature volatility path ensemble."""

    times: Array
    spot_paths: Array
    variance_paths: Array
    integrated_variance: Array
    factor_states: Array | None
    hurst: Array | None
    lift_error: Array | None
    valid: Array
    candidate_only: bool = eqx.field(static=True)
    model_family: str = eqx.field(static=True)
    method: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        times: ArrayLike,
        spot_paths: ArrayLike,
        variance_paths: ArrayLike,
        integrated_variance: ArrayLike,
        factor_states: ArrayLike | None = None,
        hurst: ArrayLike | None = None,
        lift_error: ArrayLike | None = None,
        valid: ArrayLike | None = None,
        candidate_only: bool = True,
        model_family: str = "rough",
        method: str = "soe",
    ) -> None:
        if not isinstance(candidate_only, bool):
            raise TypeError("candidate_only must be boolean.")
        if not isinstance(model_family, str) or not model_family:
            raise ValueError("model_family must be a non-empty string.")
        if not isinstance(method, str) or not method:
            raise ValueError("method must be a non-empty string.")
        times_, spots_, variances_, integrated_, factors_ = _validate_path_batch_arrays(
            times, spot_paths, variance_paths, integrated_variance, factor_states
        )
        hurst_ = None if hurst is None else _scalar(hurst, "hurst")
        lift_err_ = (
            None if lift_error is None else _nonnegative_scalar(lift_error, "lift_error")
        )
        self.times = times_
        self.spot_paths = spots_
        self.variance_paths = variances_
        self.integrated_variance = integrated_
        self.factor_states = factors_
        self.hurst = hurst_
        self.lift_error = lift_err_
        self.valid = _compute_path_validity(
            spots_, variances_, integrated_, factors_, valid
        )
        self.candidate_only = candidate_only
        self.model_family = model_family
        self.method = method


def _volterra_fbm_covariance(times: Array, hurst: Array) -> Array:
    """Exact covariance of ``tilde_W^H_t = sqrt(2H) int_0^t (t - s)**(H - 1/2) dW_s``."""
    rule = legendre_rule_data(_VOLTERRA_QUADRATURE_NODES)
    u = 0.5 * (rule.nodes + 1.0)
    # Substitute y = u**4 (dy = 4 u**3 du) so integrand is smooth for all H in (0, 0.5).
    wy = 4.0 * (u**3) * (0.5 * rule.weights)
    log_u = jnp.log(u)
    s_min = jnp.minimum(times[:, None], times[None, :])
    t_max = jnp.maximum(times[:, None], times[None, :])
    q = (t_max - s_min) / s_min
    is_diag = q == 0.0
    safe_q = jnp.where(is_diag, 1.0, q)
    # Log-space sigmoid avoids 0/0 = NaN underflow of u**(2/H) for ultra-rough H <= 0.025.
    log_ratio = jax.nn.log_sigmoid(
        (2.0 / hurst) * log_u[None, None, :] - jnp.log(safe_q)[:, :, None]
    )
    integrand = jnp.exp((0.5 - hurst) * log_ratio)
    integral = ein.contract("q,ijq->ij", wy, integrand)
    diag_value = s_min ** (2.0 * hurst)
    return jnp.where(is_diag, diag_value, diag_value * integral)


def _exact_bergomi_joint_covariance(times: Array, hurst: Array, dt: Array) -> Array:
    """Exact ``(2N) x (2N)`` covariance of ``(dW_i, tilde_W^H(t_j))``."""
    n = times.shape[0]
    t_left = times - dt
    t_right = times
    # Causal cross-covariance Cov(dW_i, tilde_W^H(t_j)) for i <= j.
    lag_hi = jnp.maximum(t_right[None, :] - t_left[:, None], 0.0)
    lag_lo = jnp.maximum(t_right[None, :] - t_right[:, None], 0.0)
    alpha = hurst + 0.5
    cross = (jnp.sqrt(2.0 * hurst) / alpha) * (lag_hi**alpha - lag_lo**alpha)
    cov_w = jnp.eye(n, dtype=jnp.float64) * dt
    cov_vh = _volterra_fbm_covariance(times, hurst)
    top = jnp.concatenate((cov_w, cross), axis=1)
    bottom = jnp.concatenate((cross.T, cov_vh), axis=1)
    return jnp.concatenate((top, bottom), axis=0)


def _simulate_rough_bergomi_soe(
    model: RoughBergomiModel,
    lift: MarkovianRoughLift,
    *,
    spot: Array,
    rate: Array,
    dividend: Array,
    horizon: Array,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
    times: ConvertibleToArray | None = None,
) -> RoughPathBatch:
    sim_times, is_uniform = _resolve_simulation_times(horizon, num_steps, times)
    dt_seq = jnp.diff(sim_times)
    actual_steps = sim_times.size - 1
    xi0 = model.forward_variance(sim_times)
    kappa_h = jnp.sqrt(2.0 * model.hurst) * jsp.gamma(model.hurst + 0.5)
    scaled_weights = kappa_h * lift.weights
    # Exact continuous-time variance of tilde_W^H_SOE(t) so E[V_t] == xi0(t) identically.
    volterra_var = (kappa_h**2) * lift.kernel_l2_variance(sim_times)
    if is_uniform:
        dt_const = horizon / actual_steps
        decays = jnp.broadcast_to(
            jnp.exp(-lift.mean_reversions * dt_const)[None, :],
            (actual_steps, lift.num_factors),
        )
        ou_root_single = _ou_step_covariance_root(lift.mean_reversions, dt_const)
        ou_roots = jnp.broadcast_to(
            ou_root_single[None, :, :],
            (actual_steps, lift.num_factors + 1, lift.num_factors + 1),
        )
    else:
        decays = jnp.exp(-dt_seq[:, None] * lift.mean_reversions[None, :])
        ou_roots = jax.vmap(
            lambda dt_k: _ou_step_covariance_root(lift.mean_reversions, dt_k)
        )(dt_seq)
    rho = model.correlation
    rho_comp = jnp.sqrt(1.0 - rho**2)
    eta = model.volatility_of_variance
    drift_rate = rate - dividend
    sqrt_dt_seq = jnp.sqrt(dt_seq)

    k_ou, k_perp = jr.split(key)
    z_ou = jr.normal(
        k_ou, (actual_steps, num_paths, lift.num_factors + 1), dtype=jnp.float64
    )
    z_perp = jr.normal(k_perp, (actual_steps, num_paths), dtype=jnp.float64)

    init_log_s = jnp.full((num_paths,), jnp.log(spot), dtype=jnp.float64)
    init_y = jnp.zeros((num_paths, lift.num_factors), dtype=jnp.float64)
    init_v = jnp.full((num_paths,), xi0[0], dtype=jnp.float64)
    init_iv = jnp.zeros((num_paths,), dtype=jnp.float64)

    def _step(
        carry: tuple[Array, Array, Array, Array],
        step_inputs: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array]]:
        log_s, y_state, v_curr, iv_acc = carry
        dt_k, sqrt_dt_k, decay_k, ou_root_k, z_ou_n, z_perp_n, xi0_next, w_var_next = (
            step_inputs
        )
        ou_innov = ein.contract("pj,ij->pi", z_ou_n, ou_root_k)
        dw = ou_innov[:, 0]
        xi_innov = ou_innov[:, 1:]
        db = rho * dw + rho_comp * sqrt_dt_k * z_perp_n
        log_s_next = log_s + (drift_rate - 0.5 * v_curr) * dt_k + jnp.sqrt(v_curr) * db
        y_next = y_state * decay_k[None, :] + xi_innov
        w_tilde = ein.contract("pk,k->p", y_next, scaled_weights)
        v_next = xi0_next * jnp.exp(eta * w_tilde - 0.5 * (eta**2) * w_var_next)
        iv_next = iv_acc + v_curr * dt_k
        return (log_s_next, y_next, v_next, iv_next), (
            jnp.exp(log_s_next),
            v_next,
            y_next,
        )

    (_, _, _, integrated_var), (spots_seq, vars_seq, y_seq) = jax.lax.scan(
        _step,
        (init_log_s, init_y, init_v, init_iv),
        (dt_seq, sqrt_dt_seq, decays, ou_roots, z_ou, z_perp, xi0[1:], volterra_var[1:]),
    )
    spot_paths = jnp.concatenate(
        (
            jnp.full((num_paths, 1), spot, dtype=jnp.float64),
            jnp.swapaxes(spots_seq, 0, 1),
        ),
        axis=1,
    )
    variance_paths = jnp.concatenate(
        (init_v[:, None], jnp.swapaxes(vars_seq, 0, 1)),
        axis=1,
    )
    factor_states = jnp.concatenate(
        (init_y[:, None, :], jnp.swapaxes(y_seq, 0, 1)),
        axis=1,
    )
    return RoughPathBatch(
        times=sim_times,
        spot_paths=spot_paths,
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        factor_states=factor_states,
        hurst=model.hurst,
        lift_error=lift.relative_l2_error,
        candidate_only=True,
        model_family="rough-bergomi",
        method="soe",
    )


def _simulate_rough_bergomi_exact_cholesky(
    model: RoughBergomiModel,
    *,
    spot: Array,
    rate: Array,
    dividend: Array,
    horizon: Array,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
) -> RoughPathBatch:
    times = jnp.linspace(0.0, horizon, num_steps + 1, dtype=jnp.float64)
    dt = horizon / num_steps
    xi0 = model.forward_variance(times)
    pos_times = times[1:]
    cov = _exact_bergomi_joint_covariance(pos_times, model.hurst, dt)
    chol = _factor_psd_root(cov, "rough-bergomi-volterra")

    k_joint, k_perp = jr.split(key)
    z_joint = jr.normal(k_joint, (num_paths, 2 * num_steps), dtype=jnp.float64)
    z_perp = jr.normal(k_perp, (num_paths, num_steps), dtype=jnp.float64)
    gauss = ein.contract("pj,ij->pi", z_joint, chol)
    dw = gauss[:, :num_steps]
    w_tilde = gauss[:, num_steps:]

    eta = model.volatility_of_variance
    v_pos_times = xi0[None, 1:] * jnp.exp(
        eta * w_tilde - 0.5 * (eta**2) * (pos_times[None, :] ** (2.0 * model.hurst))
    )
    v0 = jnp.full((num_paths, 1), xi0[0], dtype=jnp.float64)
    variance_paths = jnp.concatenate((v0, v_pos_times), axis=1)

    rho = model.correlation
    rho_comp = jnp.sqrt(1.0 - rho**2)
    db = rho * dw + rho_comp * jnp.sqrt(dt) * z_perp
    v_left = variance_paths[:, :-1]
    drift_rate = rate - dividend
    log_increments = (drift_rate - 0.5 * v_left) * dt + jnp.sqrt(v_left) * db
    log_spot_paths = jnp.concatenate(
        (
            jnp.full((num_paths, 1), jnp.log(spot), dtype=jnp.float64),
            jnp.log(spot) + jnp.cumsum(log_increments, axis=1),
        ),
        axis=1,
    )
    integrated_var = jnp.sum(v_left, axis=1) * dt
    return RoughPathBatch(
        times=times,
        spot_paths=jnp.exp(log_spot_paths),
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        factor_states=None,
        hurst=model.hurst,
        lift_error=None,
        candidate_only=True,
        model_family="rough-bergomi",
        method="exact_cholesky",
    )


@checked
def simulate_rough_bergomi_paths(
    model: RoughBergomiModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    horizon: ArrayLike,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
    lift: MarkovianRoughLift | None = None,
    method: RoughBergomiSimulationMethod = "soe",
    dividend_yield: ArrayLike = 0.0,
    times: ConvertibleToArray | None = None,
) -> RoughPathBatch:
    """Simulate Rough Bergomi paths via SOE Markovian lift or exact Volterra Cholesky."""
    resolved_method = parse(method, RoughBergomiSimulationMethod, "method")
    spot_, rate_, dividend_, horizon_, steps_, paths_ = _validate_simulation_inputs(
        spot, rate, dividend_yield, horizon, num_steps, num_paths
    )
    match resolved_method:
        case "soe":
            resolved_lift = (
                fit_markovian_rough_lift(
                    model.hurst, horizon_, num_factors=_DEFAULT_LIFT_FACTORS
                )
                if lift is None
                else _validate_lift_for_model(lift, model.hurst, horizon_)
            )
            return _simulate_rough_bergomi_soe(
                model,
                resolved_lift,
                spot=spot_,
                rate=rate_,
                dividend=dividend_,
                horizon=horizon_,
                num_steps=steps_,
                num_paths=paths_,
                key=key,
                times=times,
            )
        case "exact_cholesky":
            if lift is not None:
                raise ValueError("lift is only accepted when method='soe'.")
            if times is not None:
                raise ValueError("custom times grid is only supported when method='soe'.")
            return _simulate_rough_bergomi_exact_cholesky(
                model,
                spot=spot_,
                rate=rate_,
                dividend=dividend_,
                horizon=horizon_,
                num_steps=steps_,
                num_paths=paths_,
                key=key,
            )
        case _:
            assert_never(resolved_method)


@checked
def simulate_rough_heston_paths(
    model: RoughHestonModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    horizon: ArrayLike,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
    lift: MarkovianRoughLift | None = None,
    dividend_yield: ArrayLike = 0.0,
) -> RoughPathBatch:
    """Simulate SOE-lifted Rough Heston paths via drift-implicit full-truncation Euler."""
    spot_, rate_, dividend_, horizon_, steps_, paths_ = _validate_simulation_inputs(
        spot, rate, dividend_yield, horizon, num_steps, num_paths
    )
    resolved_lift = (
        fit_markovian_rough_lift(model.hurst, horizon_, num_factors=_DEFAULT_LIFT_FACTORS)
        if lift is None
        else _validate_lift_for_model(lift, model.hurst, horizon_)
    )
    times = jnp.linspace(0.0, horizon_, steps_ + 1, dtype=jnp.float64)
    dt = horizon_ / steps_
    sqrt_dt = jnp.sqrt(dt)
    lam = model.mean_reversion
    theta = model.long_run_variance
    nu = model.volatility_of_variance
    rho = model.correlation
    rho_comp = jnp.sqrt(1.0 - rho**2)
    v0 = model.initial_variance
    drift_rate = rate_ - dividend_

    # Abi Jaber (2019) drift-implicit Euler: unconditionally stable for all x_k > 0.
    gamma_k = 1.0 / (1.0 + resolved_lift.mean_reversions * dt)
    weighted_gamma = resolved_lift.weights * gamma_k
    denom = 1.0 + lam * dt * jnp.sum(weighted_gamma)

    k_v, k_perp = jr.split(key)
    z_v = jr.normal(k_v, (steps_, paths_), dtype=jnp.float64)
    z_perp = jr.normal(k_perp, (steps_, paths_), dtype=jnp.float64)

    init_log_s = jnp.full((paths_,), jnp.log(spot_), dtype=jnp.float64)
    init_v_raw = jnp.full((paths_,), v0, dtype=jnp.float64)
    init_u = jnp.zeros((paths_, resolved_lift.num_factors), dtype=jnp.float64)
    init_iv = jnp.zeros((paths_,), dtype=jnp.float64)

    def _step(
        carry: tuple[Array, Array, Array, Array],
        noises: tuple[Array, Array],
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array]]:
        log_s, v_raw, u_state, iv_acc = carry
        zv_n, zp_n = noises
        v_pos = jnp.maximum(v_raw, 0.0)
        sqrt_v = _safe_sqrt_nonnegative(v_raw)
        dw_v = sqrt_dt * zv_n
        dw_s = rho * dw_v + rho_comp * sqrt_dt * zp_n
        log_s_next = log_s + (drift_rate - 0.5 * v_pos) * dt + sqrt_v * dw_s
        drive = lam * theta * dt + nu * sqrt_v * dw_v
        numer = v0 + ein.contract("k,pk->p", weighted_gamma, u_state + drive[:, None])
        v_next = numer / denom
        u_next = gamma_k[None, :] * (
            u_state + (lam * (theta - v_next) * dt + nu * sqrt_v * dw_v)[:, None]
        )
        v_next_pos = jnp.maximum(v_next, 0.0)
        iv_next = iv_acc + v_pos * dt
        return (log_s_next, v_next, u_next, iv_next), (
            jnp.exp(log_s_next),
            v_next_pos,
            u_next,
        )

    (_, _, _, integrated_var), (spots_seq, vars_seq, u_seq) = jax.lax.scan(
        _step,
        (init_log_s, init_v_raw, init_u, init_iv),
        (z_v, z_perp),
    )
    spot_paths = jnp.concatenate(
        (jnp.full((paths_, 1), spot_, dtype=jnp.float64), jnp.swapaxes(spots_seq, 0, 1)),
        axis=1,
    )
    variance_paths = jnp.concatenate(
        (jnp.full((paths_, 1), v0, dtype=jnp.float64), jnp.swapaxes(vars_seq, 0, 1)),
        axis=1,
    )
    factor_states = jnp.concatenate(
        (init_u[:, None, :], jnp.swapaxes(u_seq, 0, 1)),
        axis=1,
    )
    return RoughPathBatch(
        times=times,
        spot_paths=spot_paths,
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        factor_states=factor_states,
        hurst=model.hurst,
        lift_error=resolved_lift.relative_l2_error,
        candidate_only=True,
        model_family="rough-heston",
        method="soe",
    )


def _fractional_adams_tables(
    alpha: Array, dt: Array, num_steps: int
) -> tuple[Array, Array, Array]:
    """Product-trapezoidal Diethelm--Ford--Freed Volterra weights for order ``alpha``."""
    c_alpha = (dt**alpha) / jsp.gamma(alpha + 2.0)
    d = jnp.arange(1, num_steps + 1, dtype=jnp.float64)
    a_interior = c_alpha * (
        (d + 1.0) ** (alpha + 1.0)
        - 2.0 * (d ** (alpha + 1.0))
        + (d - 1.0) ** (alpha + 1.0)
    )
    k = jnp.arange(num_steps, dtype=jnp.float64)
    a_zero = c_alpha * (k ** (alpha + 1.0) - (k - alpha) * ((k + 1.0) ** alpha))
    return a_interior, a_zero, c_alpha


@checked
def rough_heston_characteristic_function(
    model: RoughHestonModel,
    u: ArrayLike,
    maturity: ArrayLike,
    *,
    rate: ArrayLike = 0.0,
    dividend_yield: ArrayLike = 0.0,
    num_steps: int = 64,
) -> Array:
    """Characteristic function ``E[exp(i u log(S_T / S_0))]`` of Rough Heston.

    Solves the El Euch--Rosenbaum fractional Riccati Volterra equation
    ``h(t) = I^alpha F(u, h)(t)`` with
    ``F(u, h) = 0.5 * (-u^2 - i u) + (i rho nu u - lambda) h + 0.5 nu^2 h^2``
    via an unconditionally stable closed-form implicit quadratic fractional Adams
    scheme in pure JAX ``lax.scan``.
    """
    steps = _positive_int(num_steps, "num_steps")
    u_arr = jnp.asarray(u, dtype=jnp.complex128)
    u_arr = eqx.error_if(
        u_arr, jnp.any(~jnp.isfinite(u_arr)), "frequency u must be finite."
    )
    maturity_ = _nonnegative_scalar(maturity, "maturity")
    rate_ = _scalar(rate, "rate")
    dividend_ = _scalar(dividend_yield, "dividend_yield")

    orig_shape = u_arr.shape
    u_flat = u_arr.reshape((-1,))
    dt = maturity_ / steps
    alpha = model.fractional_order
    lam = model.mean_reversion
    theta = model.long_run_variance
    nu = model.volatility_of_variance
    rho = model.correlation
    v0 = model.initial_variance

    c0 = 0.5 * (-(u_flat**2) - 1j * u_flat)
    c1 = 1j * rho * nu * u_flat - lam
    c2 = 0.5 * (nu**2)

    a_interior, a_zero, a_diag = _fractional_adams_tables(alpha, dt, steps)
    quad_a = a_diag * c2
    quad_b = a_diag * c1 - 1.0
    f0 = c0
    f_hist_init = jnp.zeros((steps, u_flat.size), dtype=jnp.complex128).at[0].set(f0)
    j_idx = jnp.arange(steps, dtype=jnp.int32)

    def _scan_step(f_hist: Array, k: Array) -> tuple[Array, tuple[Array, Array]]:
        lag_idx = jnp.clip(k - j_idx, 0, steps - 1)
        mask = j_idx <= k
        a_weights = jnp.where(
            j_idx == 0,
            a_zero[k],
            jnp.where(mask, a_interior[lag_idx], 0.0),
        )
        history_sum = ein.contract("j,jm->m", a_weights, f_hist)
        quad_c = history_sum + a_diag * c0
        disc = jnp.sqrt(quad_b * quad_b - 4.0 * quad_a * quad_c)
        denom = quad_b + jnp.where(jnp.real(quad_b) >= 0.0, disc, -disc)
        h_next = -2.0 * quad_c / denom
        f_next = c0 + c1 * h_next + c2 * (h_next**2)
        next_slot = jnp.minimum(k + 1, steps - 1)
        f_hist_next = jnp.where(
            k + 1 < steps,
            f_hist.at[next_slot].set(f_next),
            f_hist,
        )
        return f_hist_next, (h_next, f_next)

    _, (h_seq, f_seq) = jax.lax.scan(
        _scan_step, f_hist_init, jnp.arange(steps, dtype=jnp.int32)
    )
    # By fractional semigroup identity I^{1-alpha} h(T) = int_0^T F(u, h(s)) ds.
    int_h = dt * (jnp.sum(h_seq[:-1], axis=0) + 0.5 * h_seq[-1])
    int_f = dt * (0.5 * f0 + jnp.sum(f_seq[:-1], axis=0) + 0.5 * f_seq[-1])
    log_phi = (
        1j * u_flat * (rate_ - dividend_) * maturity_ + lam * theta * int_h + v0 * int_f
    )
    phi = jnp.exp(log_phi).reshape(orig_shape)
    return eqx.error_if(
        phi,
        jnp.any(~jnp.isfinite(phi)),
        "Rough Heston characteristic function is non-finite for requested frequency.",
    )


@final
class PathDependentVolatilityModel(StrictModule):
    """Guyon--Lekeufack 4-factor Markovian path-dependent volatility model.

    Instantaneous volatility is
    ``sigma_t = floor(beta_0 + beta_1 R_{1,t} + beta_2 sqrt(R_{2,t}))``
    where ``R_{1,t}`` and ``R_{2,t}`` are two-timescale exponential averages of
    past excess returns and past instantaneous variance respectively.
    """

    beta_0: Array
    beta_1: Array
    beta_2: Array
    return_decays: Array
    return_mix: Array
    squared_decays: Array
    squared_mix: Array
    initial_return_factors: Array
    initial_squared_factors: Array
    volatility_floor: Array
    floor_smoothness: Array

    def __init__(
        self,
        beta_0: ArrayLike,
        beta_1: ArrayLike,
        beta_2: ArrayLike,
        /,
        *,
        return_decays: ConvertibleToArray = (10.0, 1.0),
        return_mix: ArrayLike = 0.5,
        squared_decays: ConvertibleToArray = (10.0, 1.0),
        squared_mix: ArrayLike = 0.5,
        initial_return_factors: ConvertibleToArray = (0.0, 0.0),
        initial_squared_factors: ConvertibleToArray = (0.04, 0.04),
        volatility_floor: ArrayLike = 1.0e-4,
        floor_smoothness: ArrayLike = 1.0e-3,
    ) -> None:
        self.beta_0 = _scalar(beta_0, "beta_0", positive=True)
        self.beta_1 = _scalar(beta_1, "beta_1")
        self.beta_2 = _nonnegative_scalar(beta_2, "beta_2")
        self.return_decays = _vector(
            return_decays, "return_decays", expected_size=2, positive=True
        )
        self.return_mix = _unit_interval_scalar(return_mix, "return_mix")
        self.squared_decays = _vector(
            squared_decays, "squared_decays", expected_size=2, positive=True
        )
        self.squared_mix = _unit_interval_scalar(squared_mix, "squared_mix")
        self.initial_return_factors = _vector(
            initial_return_factors, "initial_return_factors", expected_size=2
        )
        self.initial_squared_factors = _vector(
            initial_squared_factors,
            "initial_squared_factors",
            expected_size=2,
            nonnegative=True,
        )
        self.volatility_floor = _scalar(
            volatility_floor, "volatility_floor", positive=True
        )
        self.floor_smoothness = _scalar(
            floor_smoothness, "floor_smoothness", positive=True
        )

    def initial_state(self) -> Array:
        """Initial 4-factor Markovian state ``(R_{1,0}, R_{1,1}, R_{2,0}, R_{2,1})``."""
        return jnp.concatenate(
            (self.initial_return_factors, self.initial_squared_factors), axis=0
        )

    def features(self, factor_state: ArrayLike, /) -> tuple[Array, Array]:
        """Aggregate return feature ``R_1`` and squared-return feature ``R_2``."""
        state = jnp.asarray(factor_state, dtype=jnp.float64)
        if state.ndim < 1 or state.shape[-1] != 4:
            raise ValueError("factor_state must end in a 4-factor axis.")
        r1 = (1.0 - self.return_mix) * state[..., 0] + self.return_mix * state[..., 1]
        r2 = (1.0 - self.squared_mix) * state[..., 2] + self.squared_mix * state[..., 3]
        return r1, r2

    def instantaneous_volatility(self, factor_state: ArrayLike, /) -> Array:
        """Smooth strictly positive instantaneous volatility ``sigma(R_1, R_2)``."""
        r1, r2 = self.features(factor_state)
        raw = (
            self.beta_0
            + self.beta_1 * r1
            + self.beta_2 * jnp.sqrt(jnp.maximum(r2, 0.0) + _PDV_SQRT_EPS)
        )
        return _smooth_positive_floor(raw, self.volatility_floor, self.floor_smoothness)

    def _step_factors_with_sigma(
        self, state: Array, sigma: Array, dw: Array, dt: Array
    ) -> Array:
        variance = sigma**2
        decay_1 = jnp.exp(-self.return_decays * dt)
        # Stationary OU innovation scaling: converges to lambda_1 as dt -> 0.
        gain_1 = jnp.sqrt(
            self.return_decays * (-jnp.expm1(-2.0 * self.return_decays * dt)) / (2.0 * dt)
        )
        r1_next = state[..., :2] * decay_1 + (sigma * dw)[..., None] * gain_1
        decay_2 = jnp.exp(-self.squared_decays * dt)
        weight_2 = -jnp.expm1(-self.squared_decays * dt)
        r2_next = state[..., 2:] * decay_2 + variance[..., None] * weight_2
        return jnp.concatenate((r1_next, r2_next), axis=-1)

    def step_factors(
        self, factor_state: ArrayLike, brownian_increment: ArrayLike, dt: ArrayLike, /
    ) -> tuple[Array, Array]:
        """Exact exponential-integrator update of the 4 PDV factors over ``dt``."""
        state = jnp.asarray(factor_state, dtype=jnp.float64)
        dw = jnp.asarray(brownian_increment, dtype=jnp.float64)
        dt_ = _scalar(dt, "dt", positive=True)
        sigma = self.instantaneous_volatility(state)
        return self._step_factors_with_sigma(state, sigma, dw, dt_), sigma


@checked
def simulate_pdv_paths(
    model: PathDependentVolatilityModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    horizon: ArrayLike,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
    dividend_yield: ArrayLike = 0.0,
    times: ConvertibleToArray | None = None,
) -> RoughPathBatch:
    """Simulate 4-factor Markovian path-dependent volatility paths via ``lax.scan``."""
    spot_, rate_, dividend_, horizon_, steps_, paths_ = _validate_simulation_inputs(
        spot, rate, dividend_yield, horizon, num_steps, num_paths
    )
    sim_times, _ = _resolve_simulation_times(horizon_, steps_, times)
    dt_seq = jnp.diff(sim_times)
    sqrt_dt_seq = jnp.sqrt(dt_seq)
    actual_steps = sim_times.size - 1
    drift_rate = rate_ - dividend_
    z_steps = jr.normal(key, (actual_steps, paths_), dtype=jnp.float64)

    init_log_s = jnp.full((paths_,), jnp.log(spot_), dtype=jnp.float64)
    init_factors = jnp.broadcast_to(model.initial_state()[None, :], (paths_, 4))
    init_sigma = model.instantaneous_volatility(init_factors)
    init_iv = jnp.zeros((paths_,), dtype=jnp.float64)

    def _step(
        carry: tuple[Array, Array, Array, Array],
        step_inputs: tuple[Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array]]:
        log_s, factors, sigma_curr, iv_acc = carry
        z_n, dt_k, sqrt_dt_k = step_inputs
        dw = sqrt_dt_k * z_n
        var_curr = sigma_curr**2
        next_factors = model._step_factors_with_sigma(factors, sigma_curr, dw, dt_k)
        log_s_next = log_s + (drift_rate - 0.5 * var_curr) * dt_k + sigma_curr * dw
        sigma_next = model.instantaneous_volatility(next_factors)
        iv_next = iv_acc + var_curr * dt_k
        return (log_s_next, next_factors, sigma_next, iv_next), (
            jnp.exp(log_s_next),
            sigma_next**2,
            next_factors,
        )

    (_, _, _, integrated_var), (spots_seq, vars_seq, factors_seq) = jax.lax.scan(
        _step,
        (init_log_s, init_factors, init_sigma, init_iv),
        (z_steps, dt_seq, sqrt_dt_seq),
    )
    spot_paths = jnp.concatenate(
        (jnp.full((paths_, 1), spot_, dtype=jnp.float64), jnp.swapaxes(spots_seq, 0, 1)),
        axis=1,
    )
    variance_paths = jnp.concatenate(
        ((init_sigma**2)[:, None], jnp.swapaxes(vars_seq, 0, 1)),
        axis=1,
    )
    factor_states = jnp.concatenate(
        (init_factors[:, None, :], jnp.swapaxes(factors_seq, 0, 1)),
        axis=1,
    )
    return RoughPathBatch(
        times=sim_times,
        spot_paths=spot_paths,
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        factor_states=factor_states,
        hurst=None,
        lift_error=None,
        candidate_only=True,
        model_family="path-dependent-volatility",
        method="euler-markovian",
    )


@final
class SignatureVolatilityModel(StrictModule):
    """Linear time-augmented Brownian signature volatility model."""

    signature_weights: Array
    correlation: Array
    volatility_floor: Array
    floor_smoothness: Array
    cell: SignatureRecurrentCell
    depth: int = eqx.field(static=True)
    noise_dimension: int = eqx.field(static=True)

    def __init__(
        self,
        signature_weights: ConvertibleToArray,
        /,
        *,
        depth: int,
        noise_dimension: int = 1,
        correlation: ArrayLike = 0.0,
        volatility_floor: ArrayLike = 1.0e-4,
        floor_smoothness: ArrayLike = 1.0e-3,
    ) -> None:
        resolved_depth = _positive_int(depth, "depth")
        resolved_dim = _positive_int(noise_dimension, "noise_dimension")
        cell = SignatureRecurrentCell(
            resolved_dim + 1, resolved_depth, include_scalar=True
        )
        self.signature_weights = _vector(
            signature_weights, "signature_weights", expected_size=cell.output_size
        )
        self.correlation = _rho(correlation)
        self.volatility_floor = _scalar(
            volatility_floor, "volatility_floor", positive=True
        )
        self.floor_smoothness = _scalar(
            floor_smoothness, "floor_smoothness", positive=True
        )
        self.cell = cell
        self.depth = resolved_depth
        self.noise_dimension = resolved_dim

    @property
    def feature_size(self) -> int:
        return self.cell.output_size

    @staticmethod
    def required_weight_count(depth: int, noise_dimension: int = 1) -> int:
        """Number of scalar-included signature coordinates for ``(t, W_t)``."""
        resolved_depth = _positive_int(depth, "depth")
        resolved_dim = _positive_int(noise_dimension, "noise_dimension")
        driver_dim = resolved_dim + 1
        return 1 + sum(driver_dim**degree for degree in range(1, resolved_depth + 1))

    def raw_linear_functional(self, signature_features: ArrayLike, /) -> Array:
        """Evaluate ``<ell, hat{W}_t>`` prior to the smooth positivity floor."""
        features = jnp.asarray(signature_features, dtype=jnp.float64)
        if features.ndim < 1 or features.shape[-1] != self.feature_size:
            raise ValueError(f"signature_features must end in axis {self.feature_size}.")
        return ein.contract("...i,i->...", features, self.signature_weights)

    def volatility_from_signature(self, signature_features: ArrayLike, /) -> Array:
        """Positive volatility mapped from flattened time-augmented signature."""
        raw = self.raw_linear_functional(signature_features)
        return _smooth_positive_floor(raw, self.volatility_floor, self.floor_smoothness)

    def _shifted_brownian_weights(self, channel: int = 0) -> Array:
        """Adjoint right-shift ``R_{1+channel}^* ell`` in the tensor algebra."""
        if (
            isinstance(channel, bool)
            or not isinstance(channel, int)
            or not (0 <= channel < self.noise_dimension)
        ):
            raise ValueError(
                f"channel must be an integer in [0, {self.noise_dimension})."
            )
        driver_dim = self.noise_dimension + 1
        target_axis = 1 + channel
        blocks: list[Array] = []
        offset = 1
        for degree in range(1, self.depth + 1):
            size = driver_dim**degree
            block = self.signature_weights[offset : offset + size].reshape(
                (driver_dim,) * degree
            )
            blocks.append(block[..., target_axis].reshape((-1,)))
            offset += size
        blocks.append(jnp.zeros((driver_dim**self.depth,), dtype=jnp.float64))
        return jnp.concatenate(blocks, axis=0)

    def brownian_sensitivity(
        self, signature_features: ArrayLike, /, *, channel: int = 0
    ) -> Array:
        """Instantaneous Stratonovich diffusion vector field ``V_{1+channel}[sigma]``."""
        features = jnp.asarray(signature_features, dtype=jnp.float64)
        if features.ndim < 1 or features.shape[-1] != self.feature_size:
            raise ValueError(f"signature_features must end in axis {self.feature_size}.")
        raw = ein.contract("...i,i->...", features, self.signature_weights)
        floor_deriv = jax.nn.sigmoid(
            (raw - self.volatility_floor) / self.floor_smoothness
        )
        shifted = self._shifted_brownian_weights(channel)
        return floor_deriv * ein.contract("...i,i->...", features, shifted)


@final
class SignatureCubatureEvaluation(StrictModule):
    """Deterministic Wiener-cubature evaluation of a ``SignatureVolatilityModel``."""

    times: Array
    weights: Array
    spot_paths: Array
    variance_paths: Array
    integrated_variance: Array
    residual_variance: Array
    expected_variance: Array
    expected_discounted_spot: Array
    signature_features: Array
    cubature_path_id: str = eqx.field(static=True)
    signature_degree: int = eqx.field(static=True)
    includes_orthogonal_driver: bool = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        times: ArrayLike,
        weights: ArrayLike,
        spot_paths: ArrayLike,
        variance_paths: ArrayLike,
        integrated_variance: ArrayLike,
        residual_variance: ArrayLike,
        expected_variance: ArrayLike,
        expected_discounted_spot: ArrayLike,
        signature_features: ArrayLike,
        cubature_path_id: str,
        signature_degree: int,
        includes_orthogonal_driver: bool,
        candidate_only: bool = True,
    ) -> None:
        if not isinstance(cubature_path_id, str) or not cubature_path_id:
            raise ValueError("cubature_path_id must be a non-empty string.")
        if not isinstance(includes_orthogonal_driver, bool) or not isinstance(
            candidate_only, bool
        ):
            raise TypeError(
                "includes_orthogonal_driver and candidate_only must be boolean."
            )
        times_ = jnp.asarray(times, dtype=jnp.float64)
        weights_ = jnp.asarray(weights, dtype=jnp.float64)
        spots_ = jnp.asarray(spot_paths, dtype=jnp.float64)
        variances_ = jnp.asarray(variance_paths, dtype=jnp.float64)
        integrated_ = jnp.asarray(integrated_variance, dtype=jnp.float64)
        residual_ = jnp.asarray(residual_variance, dtype=jnp.float64)
        features_ = jnp.asarray(signature_features, dtype=jnp.float64)
        if times_.ndim != 1 or times_.size < 2:
            raise ValueError("times must be a vector with at least two nodes.")
        if weights_.ndim != 1 or weights_.size < 1:
            raise ValueError("weights must be a non-empty 1D vector.")
        expected_grid = (weights_.size, times_.size)
        if spots_.shape != expected_grid:
            raise ValueError(
                f"spot_paths must have shape {expected_grid}; got {spots_.shape}."
            )
        if variances_.shape != expected_grid:
            raise ValueError(
                f"variance_paths must have shape {expected_grid}; got {variances_.shape}."
            )
        if integrated_.shape != (weights_.size,) or residual_.shape != (weights_.size,):
            raise ValueError(
                "integrated_variance and residual_variance must have shape (num_paths,)."
            )
        if (
            features_.ndim != 3
            or features_.shape[:2] != expected_grid
            or features_.shape[2] < 1
        ):
            raise ValueError(
                "signature_features must have shape (num_paths, num_times, num_features)."
            )
        invalid = (
            jnp.any(~jnp.isfinite(times_))
            | (times_[0] < 0.0)
            | jnp.any(jnp.diff(times_) <= 0.0)
            | jnp.any(~jnp.isfinite(weights_))
            | jnp.any(~jnp.isfinite(spots_))
            | jnp.any(spots_ <= 0.0)
            | jnp.any(~jnp.isfinite(variances_))
            | jnp.any(variances_ < 0.0)
            | jnp.any(~jnp.isfinite(integrated_))
            | jnp.any(integrated_ < 0.0)
            | jnp.any(~jnp.isfinite(residual_))
            | jnp.any(residual_ < 0.0)
            | jnp.any(~jnp.isfinite(features_))
        )
        times_ = eqx.error_if(
            times_,
            invalid,
            "SignatureCubatureEvaluation arrays failed finiteness/positivity/ordering checks.",
        )
        self.times = times_
        self.weights = weights_
        self.spot_paths = spots_
        self.variance_paths = variances_
        self.integrated_variance = integrated_
        self.residual_variance = residual_
        self.expected_variance = _nonnegative_scalar(
            expected_variance, "expected_variance"
        )
        self.expected_discounted_spot = _scalar(
            expected_discounted_spot, "expected_discounted_spot", positive=True
        )
        self.signature_features = features_
        self.cubature_path_id = cubature_path_id
        self.signature_degree = _positive_int(signature_degree, "signature_degree")
        self.includes_orthogonal_driver = includes_orthogonal_driver
        self.candidate_only = candidate_only


@checked
def simulate_signature_volatility_paths(
    model: SignatureVolatilityModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    horizon: ArrayLike,
    num_steps: int,
    num_paths: int,
    key: PRNGKey,
    dividend_yield: ArrayLike = 0.0,
    times: ConvertibleToArray | None = None,
) -> RoughPathBatch:
    """Simulate signature-volatility paths via ``SignatureRecurrentCell`` updates."""
    spot_, rate_, dividend_, horizon_, steps_, paths_ = _validate_simulation_inputs(
        spot, rate, dividend_yield, horizon, num_steps, num_paths
    )
    sim_times, _ = _resolve_simulation_times(horizon_, steps_, times)
    dt_seq = jnp.diff(sim_times)
    sqrt_dt_seq = jnp.sqrt(dt_seq)
    actual_steps = sim_times.size - 1
    rho = model.correlation
    rho_comp = jnp.sqrt(1.0 - rho**2)
    drift_rate = rate_ - dividend_

    k_w, k_perp = jr.split(key)
    z_w = jr.normal(k_w, (actual_steps, paths_, model.noise_dimension), dtype=jnp.float64)
    z_perp = jr.normal(k_perp, (actual_steps, paths_), dtype=jnp.float64)

    init_cell_state = model.cell.initial_state((paths_,), dtype=jnp.float64)
    origin = jnp.zeros((paths_, model.noise_dimension + 1), dtype=jnp.float64)
    init_cell_state, init_features = model.cell.step(init_cell_state, origin)
    init_sigma = model.volatility_from_signature(init_features)
    init_log_s = jnp.full((paths_,), jnp.log(spot_), dtype=jnp.float64)
    init_w = jnp.zeros((paths_, model.noise_dimension), dtype=jnp.float64)
    init_iv = jnp.zeros((paths_,), dtype=jnp.float64)

    def _step(
        carry: tuple[Array, Array, SignatureRecurrentState, Array, Array],
        step_inputs: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[
        tuple[Array, Array, SignatureRecurrentState, Array, Array],
        tuple[Array, Array, Array],
    ]:
        log_s, w_pos, sig_state, sigma_curr, iv_acc = carry
        zw_n, zp_n, dt_k, sqrt_dt_k, t_next = step_inputs
        dw = sqrt_dt_k * zw_n
        db = rho * dw[:, 0] + rho_comp * sqrt_dt_k * zp_n
        var_curr = sigma_curr**2
        log_s_next = log_s + (drift_rate - 0.5 * var_curr) * dt_k + sigma_curr * db
        w_next = w_pos + dw
        t_col = jnp.full((paths_, 1), t_next, dtype=jnp.float64)
        point_next = jnp.concatenate((t_col, w_next), axis=-1)
        sig_state_next, features_next = model.cell.step(sig_state, point_next)
        sigma_next = model.volatility_from_signature(features_next)
        iv_next = iv_acc + var_curr * dt_k
        return (log_s_next, w_next, sig_state_next, sigma_next, iv_next), (
            jnp.exp(log_s_next),
            sigma_next**2,
            features_next,
        )

    (_, _, _, _, integrated_var), (spots_seq, vars_seq, feat_seq) = jax.lax.scan(
        _step,
        (init_log_s, init_w, init_cell_state, init_sigma, init_iv),
        (z_w, z_perp, dt_seq, sqrt_dt_seq, sim_times[1:]),
    )
    spot_paths = jnp.concatenate(
        (jnp.full((paths_, 1), spot_, dtype=jnp.float64), jnp.swapaxes(spots_seq, 0, 1)),
        axis=1,
    )
    variance_paths = jnp.concatenate(
        ((init_sigma**2)[:, None], jnp.swapaxes(vars_seq, 0, 1)),
        axis=1,
    )
    factor_states = jnp.concatenate(
        (init_features[:, None, :], jnp.swapaxes(feat_seq, 0, 1)),
        axis=1,
    )
    return RoughPathBatch(
        times=sim_times,
        spot_paths=spot_paths,
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        factor_states=factor_states,
        hurst=None,
        lift_error=None,
        candidate_only=True,
        model_family="signature-volatility",
        method="signature-recurrent",
    )


def _subdivide_cubature_segments(
    cubature: WienerCubaturePathData, horizon: Array, substeps_per_segment: int
) -> tuple[Array, Array, Array]:
    dt_segments = horizon * cubature.segment_widths
    dw_segments = jnp.sqrt(horizon) * cubature.increments
    dt_sub = jnp.repeat(dt_segments / substeps_per_segment, substeps_per_segment)
    dw_sub = jnp.repeat(dw_segments / substeps_per_segment, substeps_per_segment, axis=1)
    times = jnp.concatenate((jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(dt_sub)))
    return times, dt_sub, dw_sub


@checked
def evaluate_signature_volatility_cubature(
    model: SignatureVolatilityModel,
    *,
    spot: ArrayLike,
    rate: ArrayLike,
    horizon: ArrayLike,
    cubature: WienerCubaturePathData | None = None,
    dividend_yield: ArrayLike = 0.0,
    substeps_per_segment: int = 4,
) -> SignatureCubatureEvaluation:
    """Evaluate a ``SignatureVolatilityModel`` deterministically on Wiener cubature paths.

    Accepts ``WienerCubaturePathData`` of dimension ``model.noise_dimension``
    (exact Romano--Touzi conditional forward spot + residual variance) or
    ``model.noise_dimension + 1`` (joint volatility and orthogonal spot drivers).
    """
    spot_ = _scalar(spot, "spot", positive=True)
    rate_ = _scalar(rate, "rate")
    dividend_ = _scalar(dividend_yield, "dividend_yield")
    horizon_ = _scalar(horizon, "horizon", positive=True)
    substeps = _positive_int(substeps_per_segment, "substeps_per_segment")

    resolved_cubature = (
        straight_wiener_cubature_path(
            GaussianCubatureRule(model.noise_dimension, 3).prepared
        )
        if cubature is None
        else cubature
    )
    d = model.noise_dimension
    cub_dim = resolved_cubature.noise_dimension
    if cub_dim not in (d, d + 1):
        raise ValueError(
            f"cubature.noise_dimension must be {d} or {d + 1}; got {cub_dim}."
        )
    has_orthogonal = cub_dim == d + 1

    times, dt_sub, dw_sub = _subdivide_cubature_segments(
        resolved_cubature, horizon_, substeps
    )
    num_paths = resolved_cubature.path_count
    rho = model.correlation
    rho_comp = jnp.sqrt(1.0 - rho**2)
    drift_rate = rate_ - dividend_

    init_cell_state = model.cell.initial_state((num_paths,), dtype=jnp.float64)
    origin = jnp.zeros((num_paths, d + 1), dtype=jnp.float64)
    init_cell_state, init_features = model.cell.step(init_cell_state, origin)
    init_sigma = model.volatility_from_signature(init_features)
    init_v1 = model.brownian_sensitivity(init_features, channel=0)
    init_log_s = jnp.full((num_paths,), jnp.log(spot_), dtype=jnp.float64)
    init_w = jnp.zeros((num_paths, d), dtype=jnp.float64)
    init_iv = jnp.zeros((num_paths,), dtype=jnp.float64)

    dw_scan = jnp.swapaxes(dw_sub, 0, 1)  # (num_substeps, num_paths, cub_dim)

    def _step(
        carry: tuple[Array, Array, SignatureRecurrentState, Array, Array, Array],
        step_inputs: tuple[Array, Array, Array],
    ) -> tuple[
        tuple[Array, Array, SignatureRecurrentState, Array, Array, Array],
        tuple[Array, Array, Array],
    ]:
        log_s, w_pos, sig_state, sigma_curr, v1_curr, iv_acc = carry
        dt_k, dw_k, t_next = step_inputs
        dw_vol = dw_k[:, :d]
        w_next = w_pos + dw_vol
        t_col = jnp.full((num_paths, 1), t_next, dtype=jnp.float64)
        sig_state_next, features_next = model.cell.step(
            sig_state, jnp.concatenate((t_col, w_next), axis=-1)
        )
        sigma_next = model.volatility_from_signature(features_next)
        v1_next = model.brownian_sensitivity(features_next, channel=0)
        var_curr = sigma_curr**2
        var_next = sigma_next**2
        # Trapezoidal RDE step with exact Ito-to-Stratonovich drift -0.5 rho V_1[sigma].
        var_mid = 0.5 * (var_curr + var_next)
        sigma_mid = 0.5 * (sigma_curr + sigma_next)
        strat_corr = 0.5 * rho * 0.5 * (v1_curr + v1_next)
        if has_orthogonal:
            db = rho * dw_vol[:, 0] + rho_comp * dw_k[:, d]
            log_s_next = (
                log_s + (drift_rate - 0.5 * var_mid - strat_corr) * dt_k + sigma_mid * db
            )
        else:
            log_s_next = (
                log_s
                + (drift_rate - 0.5 * (rho**2) * var_mid - strat_corr) * dt_k
                + rho * sigma_mid * dw_vol[:, 0]
            )
        iv_next = iv_acc + var_mid * dt_k
        return (log_s_next, w_next, sig_state_next, sigma_next, v1_next, iv_next), (
            jnp.exp(log_s_next),
            var_next,
            features_next,
        )

    (_, _, _, _, _, integrated_var), (spots_seq, vars_seq, feat_seq) = jax.lax.scan(
        _step,
        (init_log_s, init_w, init_cell_state, init_sigma, init_v1, init_iv),
        (dt_sub, dw_scan, times[1:]),
    )
    spot_paths = jnp.concatenate(
        (
            jnp.full((num_paths, 1), spot_, dtype=jnp.float64),
            jnp.swapaxes(spots_seq, 0, 1),
        ),
        axis=1,
    )
    variance_paths = jnp.concatenate(
        ((init_sigma**2)[:, None], jnp.swapaxes(vars_seq, 0, 1)),
        axis=1,
    )
    signature_features = jnp.concatenate(
        (init_features[:, None, :], jnp.swapaxes(feat_seq, 0, 1)),
        axis=1,
    )
    residual_var = (
        jnp.zeros((num_paths,), dtype=jnp.float64)
        if has_orthogonal
        else (1.0 - rho**2) * integrated_var
    )
    weights = resolved_cubature.weights
    expected_variance = ein.contract("p,p->", weights, integrated_var) / horizon_
    expected_discounted_spot = ein.contract(
        "p,p->", weights, spot_paths[:, -1]
    ) * jnp.exp(-drift_rate * horizon_)
    return SignatureCubatureEvaluation(
        times=times,
        weights=weights,
        spot_paths=spot_paths,
        variance_paths=variance_paths,
        integrated_variance=integrated_var,
        residual_variance=residual_var,
        expected_variance=expected_variance,
        expected_discounted_spot=expected_discounted_spot,
        signature_features=signature_features,
        cubature_path_id=resolved_cubature.path_id,
        signature_degree=resolved_cubature.signature_degree,
        includes_orthogonal_driver=has_orthogonal,
        candidate_only=True,
    )


__all__ = [
    "MarkovianRoughLift",
    "PathDependentVolatilityModel",
    "RoughBergomiModel",
    "RoughBergomiSimulationMethod",
    "RoughHestonModel",
    "RoughPathBatch",
    "SignatureCubatureEvaluation",
    "SignatureVolatilityModel",
    "evaluate_signature_volatility_cubature",
    "fit_markovian_rough_lift",
    "fractional_kernel_weights",
    "rough_heston_characteristic_function",
    "simulate_pdv_paths",
    "simulate_rough_bergomi_paths",
    "simulate_rough_heston_paths",
    "simulate_signature_volatility_paths",
]
