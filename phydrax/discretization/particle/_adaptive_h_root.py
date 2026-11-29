#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._custom_root import custom_root
from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import parse


AdaptiveSmoothingWeightMode: TypeAlias = Literal[
    "mass-density", "number-density-unequal-mass"
]

# (h, value, derivative, lower, upper, iterations, function count, derivative count)
_RootCarry: TypeAlias = tuple[Array, Array, Array, Array, Array, Array, Array, Array]


@final
class AdaptiveHRootPlan(StrictModule, NonTrainableState):
    """Safeguarded Newton-bisection plan for coupled adaptive smoothing lengths."""

    eta: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    minimum_h: float = eqx.field(static=True)
    maximum_h: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    weight_mode: AdaptiveSmoothingWeightMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        eta: float,
        dimension: int,
        minimum_h: float,
        maximum_h: float,
        /,
        *,
        tolerance: float = 1e-10,
        maximum_iterations: int = 30,
        weight_mode: AdaptiveSmoothingWeightMode = "mass-density",
    ) -> None:
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or isinstance(maximum_iterations, bool)
            or not isinstance(maximum_iterations, int)
        ):
            raise ValueError("dimension and maximum_iterations must be integers.")
        eta_ = float(eta)
        min_h = float(minimum_h)
        max_h = float(maximum_h)
        tol = float(tolerance)
        mode = parse(weight_mode, AdaptiveSmoothingWeightMode, "weight_mode")
        if (
            not isfinite(eta_)
            or eta_ <= 0.0
            or dimension <= 0
            or not isfinite(min_h)
            or min_h <= 0.0
            or not isfinite(max_h)
            or max_h < min_h
        ):
            raise ValueError("Adaptive-h root parameters are invalid.")
        if not isfinite(tol) or tol <= 0.0 or maximum_iterations <= 0:
            raise ValueError("Adaptive-h root solve controls are invalid.")
        self.eta = eta_
        self.dimension = dimension
        self.minimum_h = min_h
        self.maximum_h = max_h
        self.tolerance = tol
        self.maximum_iterations = maximum_iterations
        self.weight_mode = mode
        payload: dict[str, object] = {
            "kind": "adaptive-h-root-plan",
            "eta": eta,
            "dimension": dimension,
            "minimum_h": minimum_h,
            "maximum_h": maximum_h,
            "tolerance": tolerance,
            "maximum_iterations": maximum_iterations,
        }
        if mode != "mass-density":
            payload["weight_mode"] = mode
        self.plan_id = canonical_fingerprint(payload)


@final
class AdaptiveHRootResult(StrictModule):
    """Converged adaptive smoothing lengths, variational grad-h factors, and evidence."""

    smoothing_length: Array
    density: Array
    residual: Array
    derivative: Array
    bracket_width: Array
    iterations: Array
    function_evaluations: Array
    derivative_evaluations: Array
    bound_active: Array
    converged: Array
    successful: Array
    number_density: Array
    omega: Array
    omega_tilde: Array
    zeta: Array
    weight_mode: AdaptiveSmoothingWeightMode = eqx.field(static=True)


def _safeguarded_root_solve(
    residual_fn: Callable[[Array], Array],
    initial: Array,
    minimum_h: float,
    maximum_h: float,
    tolerance: float,
    maximum_iterations: int,
    /,
) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
    """Run safeguarded Newton-bisection iterations on a diagonal per-particle residual."""
    dtype = initial.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    tol = jnp.asarray(tolerance, dtype=dtype)
    eps_deriv = jnp.asarray(1e-14, dtype=dtype)
    lower_init = jnp.full(initial.shape, minimum_h, dtype=dtype)
    upper_init = jnp.full(initial.shape, maximum_h, dtype=dtype)
    ones = jnp.ones_like(initial)
    max_iters = jnp.asarray(maximum_iterations, dtype=jnp.int32)
    value_init, deriv_init = jax.jvp(residual_fn, (initial,), (ones,))

    def cond(carry: _RootCarry) -> Array:
        _, value, _, _, _, iterations, _, _ = carry
        return (iterations < max_iters) & jnp.any(jnp.abs(value) > tol)

    def body(carry: _RootCarry) -> _RootCarry:
        h, value, derivative, lo, hi, iterations, function_count, derivative_count = carry
        converged = jnp.abs(value) <= tol
        safe_deriv = jnp.where(jnp.abs(derivative) > eps_deriv, derivative, one)
        newton = h - value / safe_deriv
        bisect = half * (lo + hi)
        use_newton = (newton >= lo) & (newton <= hi) & jnp.isfinite(newton)
        proposal = jnp.where(use_newton, newton, bisect)
        candidate = jnp.where(converged, h, proposal)
        candidate_value, candidate_deriv = jax.jvp(residual_fn, (candidate,), (ones,))
        lo = jnp.where(~converged & (candidate_value < zero), candidate, lo)
        hi = jnp.where(~converged & (candidate_value >= zero), candidate, hi)
        return (
            candidate,
            candidate_value,
            candidate_deriv,
            lo,
            hi,
            iterations + jnp.asarray(1, dtype=jnp.int32),
            function_count + jnp.asarray(1, dtype=jnp.int32),
            derivative_count + jnp.asarray(1, dtype=jnp.int32),
        )

    h, _, _, lower, upper, iterations, function_count, derivative_count = (
        jax.lax.while_loop(
            cond,
            body,
            (
                initial,
                value_init,
                deriv_init,
                lower_init,
                upper_init,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(1, dtype=jnp.int32),
            ),
        )
    )
    return h, (lower, upper, iterations, function_count, derivative_count)


def _diagonal_tangent_solve(
    linear_map: Callable[[Array], Array],
    rhs: Array,
    /,
) -> Array:
    """Invert the diagonal per-particle Jacobian of the adaptive-h residual."""
    ones = jnp.ones_like(rhs)
    diag = linear_map(ones)
    eps_deriv = jnp.asarray(1e-14, dtype=rhs.dtype)
    safe_diag = jnp.where(jnp.abs(diag) > eps_deriv, diag, ones)
    return rhs / safe_diag


def _validate_root_inputs(
    plan: AdaptiveHRootPlan,
    density_function: Callable[[Array], Array],
    number_density_function: Callable[[Array], Array] | None,
    /,
) -> None:
    if not isinstance(plan, AdaptiveHRootPlan):
        raise TypeError("plan must be an AdaptiveHRootPlan.")
    if not callable(density_function):
        raise TypeError("density_function must be callable.")
    if number_density_function is not None and not callable(number_density_function):
        raise TypeError("number_density_function must be callable when provided.")
    if (
        plan.weight_mode == "number-density-unequal-mass"
        and number_density_function is None
    ):
        raise ValueError(
            "number_density_function is required for number-density-unequal-mass mode."
        )


def _evaluate_density_pair_and_derivatives(
    h: Array,
    mass: Array,
    density_function: Callable[[Array], Array],
    number_density_function: Callable[[Array], Array] | None,
    /,
) -> tuple[Array, Array, Array, Array]:
    dtype = h.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    ones = jnp.ones_like(h)
    density, d_rho_dh = jax.jvp(
        lambda current: jnp.asarray(density_function(current), dtype=dtype),
        (h,),
        (ones,),
    )
    if number_density_function is not None:
        number_density, d_n_dh = jax.jvp(
            lambda current: jnp.asarray(number_density_function(current), dtype=dtype),
            (h,),
            (ones,),
        )
    else:
        safe_mass = jnp.where(mass > zero, mass, one)
        number_density = density / safe_mass
        d_n_dh = d_rho_dh / safe_mass
    return density, d_rho_dh, number_density, d_n_dh


def solve_adaptive_h_root(
    plan: AdaptiveHRootPlan,
    mass: ArrayLike,
    density_function: Callable[[Array], Array],
    initial_h: ArrayLike,
    /,
    *,
    number_density_function: Callable[[Array], Array] | None = None,
) -> AdaptiveHRootResult:
    """Solve coupled adaptive smoothing lengths with exact implicit differentiation.

    Supports both classic mass-density ``h_i = eta * (m_i / rho_i)^(1/d)`` and
    unequal-mass two-kernel ``h_i = eta * n_i^(-1/d)`` modes, returning exact
    variational ``(omega, omega_tilde, zeta)`` factors and differentiating
    through the converged root via ``phydrax._custom_root.custom_root``.
    """
    _validate_root_inputs(plan, density_function, number_density_function)
    initial_raw = jnp.asarray(initial_h)
    if not jnp.issubdtype(initial_raw.dtype, jnp.inexact):
        initial_raw = initial_raw.astype(jnp.float64)
    dtype = initial_raw.dtype
    mass_ = jnp.asarray(mass, dtype=dtype)
    initial = jnp.clip(
        initial_raw,
        jnp.asarray(plan.minimum_h, dtype=dtype),
        jnp.asarray(plan.maximum_h, dtype=dtype),
    )
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eta = jnp.asarray(plan.eta, dtype=dtype)
    dim = jnp.asarray(plan.dimension, dtype=dtype)
    inv_dim = one / dim

    def residual_only(h: Array) -> Array:
        match plan.weight_mode:
            case "mass-density":
                rho = jnp.asarray(density_function(h), dtype=dtype)
                safe_rho = jnp.where(rho > zero, rho, one)
                return h - eta * (mass_ / safe_rho) ** inv_dim
            case "number-density-unequal-mass":
                if number_density_function is None:
                    raise ValueError(
                        "number_density_function is required for "
                        "number-density-unequal-mass mode."
                    )
                num = jnp.asarray(number_density_function(h), dtype=dtype)
                safe_num = jnp.where(num > zero, num, one)
                return h - eta * safe_num ** (-inv_dim)
            case unknown:
                assert_never(unknown)

    def primal_solve(
        residual_fn: Callable[[Array], Array],
        guess: Array,
    ) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
        return _safeguarded_root_solve(
            residual_fn,
            guess,
            plan.minimum_h,
            plan.maximum_h,
            plan.tolerance,
            plan.maximum_iterations,
        )

    h_root, aux = custom_root(
        residual_only,
        initial,
        primal_solve,
        _diagonal_tangent_solve,
        has_aux=True,
    )
    lower, upper, iterations, function_count, derivative_count = aux
    ones = jnp.ones_like(h_root)
    value, derivative = jax.jvp(residual_only, (h_root,), (ones,))
    residual_max = jnp.max(jnp.abs(value))
    converged = residual_max <= jnp.asarray(plan.tolerance, dtype=dtype)
    bound_active = (h_root <= jnp.asarray(plan.minimum_h, dtype=dtype)) | (
        h_root >= jnp.asarray(plan.maximum_h, dtype=dtype)
    )

    density_probe, _, number_probe, _ = _evaluate_density_pair_and_derivatives(
        h_root, mass_, density_function, number_density_function
    )
    finite = jnp.all(
        jnp.isfinite(h_root)
        & jnp.isfinite(density_probe)
        & jnp.isfinite(number_probe)
        & jnp.isfinite(derivative)
    )
    successful = converged & finite
    freeze = jax.lax.stop_gradient(bound_active | ~successful)
    h = jnp.where(freeze, jax.lax.stop_gradient(h_root), h_root)

    density, d_rho_dh, number_density, d_n_dh = _evaluate_density_pair_and_derivatives(
        h, mass_, density_function, number_density_function
    )
    safe_rho = jnp.where(density > zero, density, one)
    safe_n = jnp.where(number_density > zero, number_density, one)
    omega = one + (h / (dim * safe_rho)) * d_rho_dh
    omega_tilde = one + (h / (dim * safe_n)) * d_n_dh
    zeta = -(h / (dim * safe_n)) * d_rho_dh

    return AdaptiveHRootResult(
        h,
        density,
        residual_max,
        derivative,
        jnp.max(upper - lower),
        iterations,
        function_count + jnp.asarray(1, dtype=jnp.int32),
        derivative_count + jnp.asarray(1, dtype=jnp.int32),
        bound_active,
        converged,
        successful,
        number_density,
        omega,
        omega_tilde,
        zeta,
        plan.weight_mode,
    )


def adaptive_h_implicit_tangent(
    result: AdaptiveHRootResult,
    parameter_residual_derivative: ArrayLike,
    /,
) -> Array:
    """Implicit h tangent for a converged root with a frozen bound active set."""
    if not isinstance(result, AdaptiveHRootResult):
        raise TypeError("result must be an AdaptiveHRootResult.")
    derivative = jnp.asarray(parameter_residual_derivative, dtype=result.derivative.dtype)
    dtype = derivative.dtype
    eps_deriv = jnp.asarray(1e-14, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    safe_deriv = jnp.where(jnp.abs(result.derivative) > eps_deriv, result.derivative, one)
    tangent = -derivative / safe_deriv
    return jnp.where(result.bound_active | ~result.successful, zero, tangent)


__all__ = [
    "AdaptiveHRootPlan",
    "AdaptiveHRootResult",
    "AdaptiveSmoothingWeightMode",
    "adaptive_h_implicit_tangent",
    "solve_adaptive_h_root",
]
