#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._jax_config import x64_enabled
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    FactorizationPolicy,
    factorize,
    FailurePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ._cone_root import safeguarded_newton_bisection, SafeguardedRootResult
from ._cones import AbstractConvexCone


def _exp_limit(dtype: DTypeLike) -> Array:
    # Exponentials in the root and ray are rescaled to avoid overflow.
    return jnp.log(jnp.asarray(jnp.finfo(dtype).max, dtype=dtype))


def _log_scaled_exponential(scale: Array, exponent: Array, /) -> Array:
    safe_scale = jnp.where(scale > 0.0, scale, 1.0)
    return jnp.log(safe_scale) + exponent


def _scaled_exponential(scale: Array, exponent: Array, /) -> Array:
    logarithm = _log_scaled_exponential(scale, exponent)
    maximum_logarithm = jnp.log(
        jnp.asarray(jnp.finfo(logarithm.dtype).max, dtype=logarithm.dtype)
    )
    finite_value = jnp.exp(jnp.minimum(logarithm, maximum_logarithm))
    represented = jnp.where(logarithm <= maximum_logarithm, finite_value, jnp.inf)
    represented = jnp.where(jnp.isnan(logarithm), jnp.nan, represented)
    return jnp.where(scale > 0.0, represented, 0.0)


def _primal_slack(value: Array, /) -> Array:
    x, y, z = value
    safe_y = jnp.where(y > 0.0, y, 1.0)
    boundary = z - _scaled_exponential(y, x / safe_y)
    return jnp.where(y > 0.0, jnp.minimum(y, boundary), y)


def _dual_slack(value: Array, /) -> Array:
    u, v, w = value
    safe_u = jnp.where(u < 0.0, u, -1.0)
    boundary = jnp.e * w - _scaled_exponential(-u, v / safe_u)
    return jnp.where(u < 0.0, jnp.minimum(-u, boundary), -jnp.abs(u))


def _in_primal(value: Array, /) -> Array:
    x, y, z = value
    safe_y = jnp.where(y > 0.0, y, 1.0)
    safe_z = jnp.where(z > 0.0, z, 1.0)
    smooth = (
        (y > 0.0)
        & (z > 0.0)
        & (_log_scaled_exponential(y, x / safe_y) <= jnp.log(safe_z))
    )
    face = (y == 0.0) & (x <= 0.0) & (z >= 0.0)
    return smooth | face


def _in_dual(value: Array, /) -> Array:
    u, v, w = value
    safe_u = jnp.where(u < 0.0, u, -1.0)
    safe_w = jnp.where(w > 0.0, w, 1.0)
    smooth = (
        (u < 0.0)
        & (w > 0.0)
        & (_log_scaled_exponential(-u, v / safe_u) <= 1.0 + jnp.log(safe_w))
    )
    face = (u == 0.0) & (v >= 0.0) & (w >= 0.0)
    return smooth | face


def _primal_candidate(value: Array, /) -> tuple[Array, Array]:
    x, y, z = value
    face = jnp.asarray([jnp.minimum(x, 0.0), 0.0, jnp.maximum(z, 0.0)])
    face_distance = jnp.linalg.norm(face - value)

    def smooth_candidate(_: None) -> tuple[Array, Array]:
        boundary = _scaled_exponential(y, x / y)
        candidate = jnp.asarray([x, y, jnp.maximum(z, boundary)])
        distance = jnp.linalg.norm(candidate - value)
        use = distance < face_distance
        return jnp.where(use, candidate, face), jnp.where(use, distance, face_distance)

    return jax.lax.cond(
        y > 0.0,
        smooth_candidate,
        lambda _: (face, face_distance),
        operand=None,
    )


def _polar_candidate(value: Array, /) -> tuple[Array, Array]:
    x, y, z = value
    face = jnp.asarray([0.0, jnp.minimum(y, 0.0), jnp.minimum(z, 0.0)])
    face_distance = jnp.linalg.norm(face - value)

    def smooth_candidate(_: None) -> tuple[Array, Array]:
        boundary = -_scaled_exponential(x, y / x - 1.0)
        candidate = jnp.asarray([x, y, jnp.minimum(z, boundary)])
        distance = jnp.linalg.norm(candidate - value)
        use = distance < face_distance
        return jnp.where(use, candidate, face), jnp.where(use, distance, face_distance)

    return jax.lax.cond(
        x > 0.0,
        smooth_candidate,
        lambda _: (face, face_distance),
        operand=None,
    )


def _h_and_derivative(value: Array, rho: Array, /) -> tuple[Array, Array]:
    """Return ``exp(-|rho|) * h(rho)`` and its derivative without overflow."""
    x, y, z = value
    abs_rho = jnp.abs(rho)
    exp_pos = jnp.exp(rho - abs_rho)
    exp_neg = jnp.exp(-rho - abs_rho)
    exp_mid = jnp.exp(-abs_rho)
    function = (
        ((rho - 1.0) * x + y) * exp_pos
        - (x - rho * y) * exp_neg
        - (rho * (rho - 1.0) + 1.0) * z * exp_mid
    )
    deriv_pos = (
        x
        + (2.0 * x - (2.0 * rho - 1.0) * y) * exp_neg
        + (rho * (rho - 3.0) + 2.0) * z * exp_mid
    )
    deriv_neg = (
        ((2.0 * rho - 1.0) * x + 2.0 * y) * exp_pos + y - rho * (rho + 1.0) * z * exp_mid
    )
    derivative = jnp.where(rho >= 0.0, deriv_pos, deriv_neg)
    return function, derivative


def _inv_pomega(rho: Array, /) -> Array:
    """Return ``1 / _pomega(rho)`` without overflow for large positive ``rho``."""
    safe_limit = 0.5 * jnp.log(jnp.asarray(jnp.finfo(rho.dtype).max, dtype=rho.dtype))
    clipped = jnp.maximum(rho, -safe_limit)
    denominator = clipped * (clipped - 1.0) + 1.0
    value = denominator * jnp.exp(-clipped)
    floor = 3.0 * jnp.exp(jnp.asarray(-2.0, dtype=rho.dtype))
    return jnp.where(rho < 2.0, jnp.maximum(value, floor), value)


def _inv_domega(rho: Array, /) -> Array:
    """Return ``1 / _domega(rho)`` without overflow for large negative ``rho``."""
    safe_limit = 0.5 * jnp.log(jnp.asarray(jnp.finfo(rho.dtype).max, dtype=rho.dtype))
    clipped = jnp.minimum(rho, safe_limit)
    denominator = clipped * (clipped - 1.0) + 1.0
    value = -denominator * jnp.exp(clipped)
    ceiling = -3.0 * jnp.exp(jnp.asarray(-1.0, dtype=rho.dtype))
    return jnp.where(rho > -1.0, jnp.minimum(value, ceiling), value)


def _ppsi(value: Array, /) -> Array:
    x, y, _ = value
    radical = jnp.sqrt(jnp.maximum(x * x + y * y - x * y, 0.0))
    safe_x = jnp.where(x != 0.0, x, 1.0)
    denominator = x - y - radical
    safe_denominator = jnp.where(denominator != 0.0, denominator, 1.0)
    psi_first = (x - y + radical) / safe_x
    psi_second = -y / safe_denominator
    psi = jnp.where(x > y, psi_first, psi_second)
    divisor = psi * (psi - 1.0) + 1.0
    return ((psi - 1.0) * x + y) / divisor


def _dpsi(value: Array, /) -> Array:
    x, y, _ = value
    radical = jnp.sqrt(jnp.maximum(x * x + y * y - x * y, 0.0))
    safe_y = jnp.where(y != 0.0, y, 1.0)
    denominator = x + radical
    safe_denominator = jnp.where(denominator != 0.0, denominator, 1.0)
    psi = jnp.where(y > x, (x - radical) / safe_y, (x - y) / safe_denominator)
    divisor = psi * (psi - 1.0) + 1.0
    return (x - psi * y) / divisor


def _root_bracket(
    value: Array,
    primal_distance: Array,
    polar_distance: Array,
    /,
) -> tuple[Array, Array]:
    x, y, z = value
    limit = _exp_limit(value.dtype)
    max_rho = 0.25 * jnp.sqrt(jnp.asarray(jnp.finfo(value.dtype).max, dtype=value.dtype))
    epsilon = jnp.sqrt(jnp.finfo(value.dtype).eps)
    lower = -limit
    upper = limit
    negative_y = jnp.minimum(y, 0.0)
    primal_radius = jnp.sqrt(
        jnp.maximum(primal_distance * primal_distance - negative_y * negative_y, 0.0)
    )
    negative_x = jnp.minimum(x, 0.0)
    polar_radius = jnp.sqrt(
        jnp.maximum(polar_distance * polar_distance - negative_x * negative_x, 0.0)
    )

    def positive_z(bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        ratio = z / jnp.maximum(_ppsi(value), jnp.finfo(value.dtype).tiny)
        return jnp.maximum(
            lo, jnp.log(jnp.maximum(ratio, jnp.finfo(value.dtype).tiny))
        ), hi

    def negative_z(bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        ratio = -z / jnp.maximum(_dpsi(value), jnp.finfo(value.dtype).tiny)
        return lo, jnp.minimum(
            hi, -jnp.log(jnp.maximum(ratio, jnp.finfo(value.dtype).tiny))
        )

    lower, upper = jax.lax.cond(
        z > 0.0,
        positive_z,
        lambda bounds: jax.lax.cond(z < 0.0, negative_z, lambda item: item, bounds),
        (lower, upper),
    )

    def positive_x(bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        base = 1.0 - y / x
        lo = jnp.maximum(lo, base)
        tpu = jnp.maximum(epsilon, jnp.minimum(polar_radius, primal_radius + z))
        candidate = jnp.maximum(lo, base + (tpu / x) * _inv_pomega(lo))
        next_hi = jnp.where(base > hi, candidate, jnp.minimum(hi, candidate))
        return lo, next_hi

    lower, upper = jax.lax.cond(x > 0.0, positive_x, lambda item: item, (lower, upper))

    def positive_y(bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo, hi = bounds
        base = x / y
        hi = jnp.minimum(hi, base)
        tdl = -jnp.maximum(epsilon, jnp.minimum(primal_radius, polar_radius - z))
        candidate = jnp.minimum(hi, base - (tdl / y) * _inv_domega(hi))
        next_lo = jnp.where(base < lo, candidate, jnp.maximum(lo, candidate))
        return next_lo, hi

    lower, upper = jax.lax.cond(y > 0.0, positive_y, lambda item: item, (lower, upper))
    return (
        jnp.clip(lower, -max_rho, max_rho),
        jnp.clip(upper, -max_rho, max_rho),
    )


def _boundary_projection(value: Array, rho: Array, /) -> Array:
    # Project orthogonally onto the boundary ray for this slope. Recovering the
    # ray scale from the x/y stationarity equations subtracts nearly equal
    # terms for large positive rho, corrupting the projected z coordinate.
    shift = jnp.maximum(rho, 0.0)
    reciprocal = jnp.exp(-shift)
    direction = jnp.asarray([rho * reciprocal, reciprocal, jnp.exp(rho - shift)])
    scale = jnp.maximum(jnp.vdot(value, direction), 0.0) / jnp.vdot(direction, direction)
    return scale * direction


def _primal_boundary_distance(candidate: Array, /) -> Array:
    """Normal-normalized distance violation of ``candidate`` to ``K_exp``."""
    x, y, z = candidate
    safe_y = jnp.where(y > 0.0, y, 1.0)
    ratio = jnp.where(y > 0.0, x / safe_y, 0.0)
    shift = jnp.maximum(ratio, 0.0)
    exp_r = jnp.exp(ratio - shift)
    exp_0 = jnp.exp(-shift)
    numerator = jnp.maximum(y * exp_r - z * exp_0, 0.0)
    grad_norm = jnp.sqrt(
        exp_r * exp_r * ((1.0 - ratio) * (1.0 - ratio) + 1.0) + exp_0 * exp_0
    )
    interior = jnp.maximum(numerator / grad_norm, jnp.maximum(-y, 0.0))
    face = jnp.maximum(jnp.maximum(jnp.abs(y), jnp.maximum(x, 0.0)), jnp.maximum(-z, 0.0))
    return jnp.where(y > 0.0, interior, face)


def _dual_boundary_distance(dual: Array, /) -> Array:
    """Normal-normalized distance violation of ``dual`` to ``K_exp*``."""
    u, v, w = dual
    safe_u = jnp.where(u < 0.0, u, -1.0)
    ratio = jnp.where(u < 0.0, v / safe_u, 0.0)
    shift = jnp.maximum(ratio, 1.0)
    exp_r = jnp.exp(ratio - shift)
    exp_1 = jnp.exp(1.0 - shift)
    numerator = jnp.maximum((-u) * exp_r - w * exp_1, 0.0)
    grad_norm = jnp.sqrt(
        exp_r * exp_r * ((ratio - 1.0) * (ratio - 1.0) + 1.0) + exp_1 * exp_1
    )
    interior = jnp.maximum(numerator / grad_norm, jnp.maximum(-w, 0.0))
    face = jnp.maximum(jnp.maximum(u, -v), jnp.maximum(-w, 0.0))
    return jnp.where(u < 0.0, interior, face)


def _moreau_kkt_residual(value: Array, candidate: Array, /) -> Array:
    """Return max geometric primal, dual, and orthogonality Moreau residual."""
    primal_violation = _primal_boundary_distance(candidate)
    dual = candidate - value
    dual_violation = _dual_boundary_distance(dual)
    complementarity = jnp.abs(jnp.vdot(candidate, dual))
    return jnp.maximum(jnp.maximum(primal_violation, dual_violation), complementarity)


def _exp_root_projection(value: Array, /) -> tuple[Array, SafeguardedRootResult]:
    _, primal_distance = _primal_candidate(value)
    _, polar_distance = _polar_candidate(value)
    lower, upper = _root_bracket(value, primal_distance, polar_distance)
    eps = jnp.asarray(jnp.finfo(value.dtype).eps, dtype=value.dtype)
    epsilon = 64.0 * eps
    result = safeguarded_newton_bisection(
        lambda rho: _h_and_derivative(value, rho),
        lower,
        upper,
        absolute_tolerance=epsilon,
        relative_tolerance=epsilon,
        maximum_steps=80,
    )
    candidate = _boundary_projection(value, result.root)
    candidate_valid = jnp.all(jnp.isfinite(candidate))
    kkt_residual = _moreau_kkt_residual(value, candidate)
    kkt_scale = jnp.maximum(
        jnp.maximum(jnp.max(jnp.abs(candidate)), jnp.max(jnp.abs(candidate - value))),
        1.0,
    )
    kkt_tolerance = 1024.0 * eps * kkt_scale
    kkt_valid = (
        candidate_valid & jnp.isfinite(kkt_residual) & (kkt_residual <= kkt_tolerance)
    )
    valid = jnp.isfinite(result.root) & kkt_valid
    certificate = SafeguardedRootResult(
        result.root,
        kkt_residual,
        result.bracket_width,
        result.iterations,
        jnp.isfinite(result.root) & candidate_valid & jnp.isfinite(kkt_residual),
        valid,
    )
    return jnp.where(valid, candidate, jnp.full_like(value, jnp.nan)), certificate


def _projection_value(value: Array, /) -> Array:
    in_primal = _in_primal(value)
    in_polar = _in_dual(-value)
    face = (value[0] < 0.0) & (value[1] < 0.0)

    def general(_operand: None) -> Array:
        projected, _ = _exp_root_projection(value)
        return projected

    return jax.lax.cond(
        in_primal,
        lambda _: value,
        lambda _: jax.lax.cond(
            in_polar,
            lambda __: jnp.zeros_like(value),
            lambda __: jax.lax.cond(
                face,
                lambda ___: jnp.asarray([value[0], 0.0, jnp.maximum(value[2], 0.0)]),
                general,
                operand=None,
            ),
            operand=None,
        ),
        operand=None,
    )


def _boundary_kkt_matrix(value: Array, projected: Array, /) -> tuple[Array, Array]:
    x, y, _ = projected
    safe_y = jnp.where(y > 0.0, y, 1.0)
    ratio = x / safe_y
    positive_shift = jnp.maximum(ratio, 0.0)
    exp_scaled = jnp.exp(ratio - positive_shift)
    neg_shift = jnp.exp(-positive_shift)
    gradient = jnp.asarray(
        [exp_scaled, exp_scaled * (1.0 - ratio), -neg_shift], dtype=value.dtype
    )
    hessian = jnp.zeros((3, 3), dtype=value.dtype)
    hessian = hessian.at[0, 0].set(exp_scaled / safe_y)
    hessian = hessian.at[0, 1].set(-ratio * exp_scaled / safe_y)
    hessian = hessian.at[1, 0].set(hessian[0, 1])
    hessian = hessian.at[1, 1].set(ratio * ratio * exp_scaled / safe_y)
    difference = value - projected
    multiplier = jnp.vdot(difference, gradient) / jnp.maximum(
        jnp.vdot(gradient, gradient), jnp.finfo(value.dtype).tiny
    )
    matrix = jnp.zeros((4, 4), dtype=value.dtype)
    matrix = matrix.at[:3, :3].set(jnp.eye(3, dtype=value.dtype) + multiplier * hessian)
    matrix = matrix.at[:3, 3].set(gradient)
    matrix = matrix.at[3, :3].set(gradient)
    return matrix, gradient


def _kkt_solve(matrix: Array, right: Array, /) -> Array:
    def dense_solve(matvec: Callable[[Array], Array], rhs: Array, /) -> Array:
        del matvec
        return solve(
            LinearSystem(
                DenseLinearOperator(matrix),
                problem_id="exponential-cone-projection-kkt",
            ),
            rhs,
            policy=LinearSolvePolicy(
                DenseLU(),
                failure=FailurePolicy("status"),
            ),
        ).value

    # The bordered KKT matrix is symmetric. Owning the solve keeps the
    # derivative linear in `right`, so reverse mode reuses the same solve
    # instead of transposing the native solve's internals.
    return jax.lax.custom_linear_solve(
        lambda vector: matrix @ vector, right, dense_solve, symmetric=True
    )


def _minimum_singular_value(matrix: Array, /) -> Array:
    decomposition = factorize(
        DenseLinearOperator(matrix),
        FactorizationPolicy("svd"),
    )
    return decomposition.singular_values()[-1]


def _projection_jvp(value: Array, projected: Array, tangent: Array, /) -> Array:
    in_primal = _in_primal(value)
    in_polar = _in_dual(-value)
    face = (value[0] < 0.0) & (value[1] < 0.0)
    is_general = ~in_primal & ~in_polar & ~face
    safe_projected = jnp.where(
        is_general, projected, jnp.asarray([0.0, 1.0, 1.0], dtype=value.dtype)
    )
    matrix, _ = _boundary_kkt_matrix(value, safe_projected)
    safe_matrix = jnp.where(is_general, matrix, jnp.eye(4, dtype=value.dtype))
    right = jnp.concatenate((tangent, jnp.zeros(1, dtype=value.dtype)))
    general_action = _kkt_solve(safe_matrix, right)[:3]
    face_action = jnp.asarray(
        [tangent[0], 0.0, jnp.where(value[2] > 0.0, tangent[2], 0.0)]
    )
    return jnp.where(
        in_primal,
        tangent,
        jnp.where(
            in_polar,
            jnp.zeros_like(tangent),
            jnp.where(face, face_action, general_action),
        ),
    )


def _working_value(value: Array, /) -> Array:
    working_dtype = jnp.float64 if x64_enabled() else jnp.float32
    return value.astype(jnp.result_type(value.dtype, working_dtype))


def _homogeneous_scale(value: Array, /) -> Array:
    scale = jnp.max(jnp.abs(value))
    return jnp.where(jnp.isfinite(scale) & (scale > 0.0), scale, 1.0)


@jax.custom_jvp
def _project_exp_single(value: Array, /) -> Array:
    working = _working_value(value)
    scale = _homogeneous_scale(working)
    projected = jax.lax.cond(
        _in_primal(working),
        lambda _: working,
        lambda _: scale * _projection_value(working / scale),
        operand=None,
    )
    return projected.astype(value.dtype)


@_project_exp_single.defjvp
def _project_exp_single_jvp(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (value,) = primals
    (tangent,) = tangents
    working = _working_value(value)
    working_tangent = tangent.astype(working.dtype)
    in_primal = _in_primal(working)
    scale = _homogeneous_scale(working)
    normalized = working / scale
    projected_norm = jax.lax.cond(
        in_primal,
        lambda _: normalized,
        lambda _: _projection_value(normalized),
        operand=None,
    )
    projected = jnp.where(in_primal, working, scale * projected_norm)
    derivative = jnp.where(
        in_primal,
        working_tangent,
        _projection_jvp(normalized, projected_norm, working_tangent),
    )
    return projected.astype(value.dtype), derivative.astype(tangent.dtype)


def _project_exp_dual_single(value: Array, /) -> Array:
    working = _working_value(value)

    def exterior(_: None) -> Array:
        scale = _homogeneous_scale(working)
        normalized = working / scale
        return scale * (normalized + _project_exp_single(-normalized))

    projected = jax.lax.cond(
        _in_dual(working),
        lambda _: working,
        exterior,
        operand=None,
    )
    return projected.astype(value.dtype)


def _smoothness_margin(value: Array, /) -> Array:
    scale = jnp.maximum(jnp.max(jnp.abs(value)), 1.0)
    normalized = value / scale
    primal_slack = _primal_slack(normalized)
    polar_slack = _dual_slack(-normalized)
    strict_primal = primal_slack > 0.0
    strict_polar = polar_slack > 0.0
    face = (normalized[0] < 0.0) & (normalized[1] < 0.0)
    face_margin = jnp.minimum(
        jnp.minimum(-normalized[0], -normalized[1]), jnp.abs(normalized[2])
    )
    is_general = ~strict_primal & ~strict_polar & ~face
    projected, root = _exp_root_projection(normalized)
    safe_projected = jnp.where(
        is_general & root.converged,
        projected,
        jnp.asarray([0.0, 1.0, 1.0], dtype=value.dtype),
    )
    kkt, _ = _boundary_kkt_matrix(normalized, safe_projected)
    safe_kkt = jnp.where(
        is_general & root.converged & jnp.all(jnp.isfinite(kkt)),
        kkt,
        jnp.eye(4, dtype=value.dtype),
    )
    minimum_singular = _minimum_singular_value(safe_kkt)
    general_margin = jnp.minimum(
        jnp.maximum(projected[1], 0.0),
        jnp.where(root.converged, minimum_singular, 0.0),
    )
    margin = jnp.where(
        strict_primal,
        primal_slack,
        jnp.where(
            strict_polar,
            polar_slack,
            jnp.where(face, face_margin, general_margin),
        ),
    )
    closed_boundary = (_in_primal(normalized) & ~strict_primal) | (
        _in_dual(-normalized) & ~strict_polar
    )
    margin = jnp.where(closed_boundary | ~jnp.isfinite(margin), 0.0, margin)
    return scale * jnp.maximum(margin, 0.0)


@final
class ExponentialCone(AbstractConvexCone):
    """Three-dimensional exponential cone in canonical ``(x, y, z)`` order."""

    def __init__(self) -> None:
        self.dimension = 3
        self.cone_id = canonical_fingerprint({"kind": "exponential-cone"})

    def project(self, value: Any, /) -> Array:
        array = self._validate(value)
        flat = array.reshape((-1, 3))
        projected = jax.vmap(_project_exp_single)(flat)
        return projected.reshape(array.shape)

    def project_dual(self, value: Any, /) -> Array:
        array = self._validate(value)
        flat = array.reshape((-1, 3))
        projected = jax.vmap(_project_exp_dual_single)(flat)
        return projected.reshape(array.shape)

    def interior_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        flat = array.reshape((-1, 3))
        margin = jax.vmap(_primal_slack)(flat)
        return margin.reshape(array.shape[:-1])

    def dual_projection_smoothness_margin(self, value: Any, /) -> Array:
        array = self._validate(value)
        flat = array.reshape((-1, 3))
        margin = jax.vmap(_smoothness_margin)(-flat)
        return margin.reshape(array.shape[:-1])


__all__ = ["ExponentialCone"]
