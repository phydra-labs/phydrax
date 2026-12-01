#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Rotation factor of the 3D polar decomposition with admission evidence."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from functools import partial
from typing import final

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._strict import StrictModule
from ._dense_svd import economy_svd
from ._small_batched import (
    determinant_small_linear,
    SmallLinearSolvePlan,
    solve_small_linear,
)


_DEFAULT_PLAN = SmallLinearSolvePlan(3)


class PolarRotation3Status(IntEnum):
    """Admission of one frame ``F`` for its polar rotation (first failure)."""

    SUCCESS = 0
    NONFINITE = 1
    SINGULAR = 2
    ILL_CONDITIONED = 3
    IMPROPER = 4
    DERIVATIVE_OPERATOR_FAILED = 5


@final
class PolarRotation3Result(StrictModule):
    """Rotation factor ``R`` of ``F = R U`` with nondifferentiable evidence.

    ``value`` is ``R`` for an admitted frame and NaN otherwise.
    ``singular_values`` (descending), ``determinant`` (``det F``),
    ``condition_estimate`` (``s_1 / s_3``), ``derivative_condition_estimate``
    (native small-solve estimate of the derivative operator
    ``tr(U) I - U``), ``successful`` and ``status`` (`PolarRotation3Status`)
    are evidence without derivatives.
    """

    value: Array
    singular_values: Array
    determinant: Array
    condition_estimate: Array
    derivative_condition_estimate: Array
    successful: Array
    status: Array


def _derivative_operator(rotation: Array, frame: Array, /) -> Array:
    """Return ``tr(U) I - U`` with ``U = sym(R^T F)``.

    ``[w]_x U + U [w]_x = X - X^T`` is ``(tr(U) I - U) w = vee(X - X^T)``.
    """
    stretch = rotation.T @ frame
    stretch = 0.5 * (stretch + stretch.T)
    return jnp.trace(stretch) * jnp.eye(3, dtype=stretch.dtype) - stretch


def _poisoned_solve(
    plan: SmallLinearSolvePlan,
    operator: Array,
    matvec: Callable[[Array], Array],
    rhs: Array,
    /,
) -> Array:
    del matvec
    solved = solve_small_linear(plan, operator, rhs)
    return jnp.where(solved.successful, solved.value, jnp.nan)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _factor(plan: SmallLinearSolvePlan, frame: Array) -> tuple[Array, Array]:
    left, singular, right_adjoint = economy_svd(frame)
    return left @ right_adjoint, singular


@_factor.defjvp
def _factor_jvp(
    plan: SmallLinearSolvePlan, primals: tuple[Array], tangents: tuple[Array]
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    (frame,), (frame_tangent,) = primals, tangents
    rotation, singular = _factor(plan, frame)
    operator = _derivative_operator(rotation, frame)
    local = rotation.T @ frame_tangent
    axial = jnp.stack(
        (
            local[2, 1] - local[1, 2],
            local[0, 2] - local[2, 0],
            local[1, 0] - local[0, 1],
        )
    )
    omega = jax.lax.custom_linear_solve(
        lambda vector: operator @ vector,
        axial,
        partial(_poisoned_solve, plan, operator),
        symmetric=True,
    )
    generator = jnp.cross(omega, jnp.eye(3, dtype=omega.dtype)).T
    return (rotation, singular), (rotation @ generator, jnp.zeros_like(singular))


def polar_rotation3(
    frame: ArrayLike, /, *, plan: SmallLinearSolvePlan | None = None
) -> PolarRotation3Result:
    """Return the rotation factor ``R`` of the polar decomposition ``F = R U``.

    ``frame`` is one real ``3 x 3`` matrix (vmap for batches).  ``plan``
    (default ``SmallLinearSolvePlan(3)``) owns every admission threshold; the
    first failed condition is the status: finite entries (a non-finite frame
    never reaches the SVD), ``s_3 > singular_tolerance * s_1``,
    ``s_1 / s_3 <= maximum_condition``, ``det F > 0`` and, last, the native
    small-solve admission (scaled determinant and ``maximum_condition``) of
    the derivative operator ``tr(U) I - U``, the very solve its tangents use.
    An inadmissible frame has a NaN value.
    Orientation is tested on the orthogonal factor, whose determinant is
    scale-free. The unscaled determinant evidence may underflow or overflow.

    The value is ``W V^T`` of the native economy SVD ``F = W S V^T``.  SVD
    factors are not differentiable at repeated singular values (``F = I`` and
    every isotropic frame), but ``R`` is smooth on admitted frames: with
    ``U = R^T F`` and ``X = R^T dF``, ``dR = R [omega]_x`` where
    ``(tr(U) I - U) omega = vee(X - X^T)``.  The operator (eigenvalues
    ``s_i + s_j``, ``i != j``) is applied through a symmetric
    ``custom_linear_solve`` with the native small solve; a failed solve
    poisons the tangent with NaN.  The rule re-enters the factorization, so
    every higher derivative is exact as well.
    """
    plan_ = _DEFAULT_PLAN if plan is None else plan
    if not isinstance(plan_, SmallLinearSolvePlan):
        raise TypeError("plan must be a SmallLinearSolvePlan or None.")
    if plan_.dimension != 3:
        raise ValueError("polar_rotation3 requires a three-dimensional plan.")
    value = jnp.asarray(frame)
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError("frame must be a real floating matrix.")
    if value.shape != (3, 3):
        raise ValueError("frame must have shape (3, 3).")
    finite = jnp.all(jnp.isfinite(jax.lax.stop_gradient(value)))
    # Guarded execution: a non-finite frame is already refused (NONFINITE).
    operand = jnp.where(finite, value, jnp.eye(3, dtype=value.dtype))
    rotation, singular = _factor(plan_, operand)
    singular = jax.lax.stop_gradient(singular)
    fixed = jax.lax.stop_gradient(operand)
    determinant = determinant_small_linear(plan_, fixed)
    fixed_rotation = jax.lax.stop_gradient(rotation)
    orientation = determinant_small_linear(plan_, fixed_rotation)
    derivative = solve_small_linear(
        plan_,
        _derivative_operator(fixed_rotation, fixed),
        jnp.zeros((3,), dtype=value.dtype),
    )
    largest, smallest = singular[0], singular[2]
    condition = largest / jnp.where(smallest > 0.0, smallest, 1.0)
    status = jnp.where(
        ~finite,
        int(PolarRotation3Status.NONFINITE),
        jnp.where(
            smallest <= plan_.singular_tolerance * largest,
            int(PolarRotation3Status.SINGULAR),
            jnp.where(
                condition > plan_.maximum_condition,
                int(PolarRotation3Status.ILL_CONDITIONED),
                jnp.where(
                    orientation <= 0.0,
                    int(PolarRotation3Status.IMPROPER),
                    jnp.where(
                        derivative.successful,
                        int(PolarRotation3Status.SUCCESS),
                        int(PolarRotation3Status.DERIVATIVE_OPERATOR_FAILED),
                    ),
                ),
            ),
        ),
    ).astype(jnp.int32)
    successful = status == int(PolarRotation3Status.SUCCESS)
    nan = jnp.asarray(jnp.nan, dtype=value.dtype)
    return PolarRotation3Result(
        jnp.where(successful, rotation, nan),
        jnp.where(finite, singular, nan),
        jnp.where(finite, determinant, nan),
        jnp.where(finite & (smallest > 0.0), condition, jnp.inf),
        jnp.where(finite, derivative.condition_estimate, jnp.inf),
        successful,
        status,
    )


@final
class SignedPolarRotation2Result(StrictModule):
    """Closest proper 2D rotation ``R in SO(2)`` minimizing ``||F - R||_F^2``."""

    value: Array
    determinant: Array
    proper: Array
    finite: Array
    successful: Array


@final
class SignedPolarRotation3Result(StrictModule):
    """Closest proper 3D rotation ``R in SO(3)`` from signed SVD, valid at ``det(F) <= 0``."""

    value: Array
    determinant: Array
    proper: Array
    finite: Array
    successful: Array


def cofactor3x3(matrix: ArrayLike, /) -> Array:
    """Return the exact polynomial cofactor ``det(F) * F^{-T}`` for a 3x3 frame."""
    value = jnp.asarray(matrix)
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError("matrix must be a real floating 3x3 array.")
    if value.shape != (3, 3):
        raise ValueError("matrix must have shape (3, 3).")
    c0 = jnp.cross(value[:, 1], value[:, 2])
    c1 = jnp.cross(value[:, 2], value[:, 0])
    c2 = jnp.cross(value[:, 0], value[:, 1])
    return jnp.stack((c0, c1, c2), axis=1)


def signed_polar_rotation2(frame: ArrayLike, /) -> SignedPolarRotation2Result:
    """Return the closest proper 2D rotation ``R in SO(2)`` across proper and inverted frames."""
    value = jnp.asarray(frame)
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError("frame must be a real floating matrix.")
    if value.shape != (2, 2):
        raise ValueError("frame must have shape (2, 2).")
    dtype = value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    eye2 = jnp.eye(2, dtype=dtype)
    finite = jnp.all(jnp.isfinite(jax.lax.stop_gradient(value)))
    safe = jnp.where(finite, value, eye2)

    # Scale-normalize F before forming (a, b) and det so extreme magnitudes
    # (near float32/float64 overflow or underflow) never lose precision or sign.
    # Because R(alpha * F) = R(F) for alpha > 0, stop_gradient on the positive
    # scale preserves exact derivatives of all orders while avoiding max kinks.
    scale_f = jax.lax.stop_gradient(jnp.max(jnp.abs(safe)))
    has_scale = scale_f > zero
    safe_scale_f = jnp.where(has_scale, scale_f, one)
    scaled_f = jnp.where(has_scale, safe / safe_scale_f, zero)

    a = scaled_f[0, 0] + scaled_f[1, 1]
    b = scaled_f[1, 0] - scaled_f[0, 1]
    scale_ab = jax.lax.stop_gradient(jnp.maximum(jnp.abs(a), jnp.abs(b)))
    pos = scale_ab > zero
    safe_scale_ab = jnp.where(pos, scale_ab, one)
    au = jnp.where(pos, a / safe_scale_ab, one)
    bu = jnp.where(pos, b / safe_scale_ab, zero)
    r = jnp.sqrt(jnp.where(pos, au * au + bu * bu, one))
    c = jnp.where(pos, au / r, one)
    s = jnp.where(pos, bu / r, zero)
    rotation = jnp.stack((jnp.stack((c, -s)), jnp.stack((s, c))))

    det = safe[0, 0] * safe[1, 1] - safe[0, 1] * safe[1, 0]
    det_scaled = scaled_f[0, 0] * scaled_f[1, 1] - scaled_f[0, 1] * scaled_f[1, 0]
    proper = finite & has_scale & (det_scaled > zero) & pos

    rot_fixed = jax.lax.stop_gradient(rotation)
    rot_finite = jnp.all(jnp.isfinite(rot_fixed))
    ortho_tol = jnp.asarray(64.0, dtype=dtype) * jnp.asarray(
        jnp.finfo(dtype).eps, dtype=dtype
    )
    rot_ortho = jnp.max(jnp.abs(rot_fixed.T @ rot_fixed - eye2)) <= ortho_tol
    successful = finite & rot_finite & rot_ortho
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    return SignedPolarRotation2Result(
        value=jnp.where(successful, rotation, nan),
        determinant=jnp.where(finite, det, nan),
        proper=proper,
        finite=finite,
        successful=successful,
    )


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _signed_factor3(plan: SmallLinearSolvePlan, frame: Array) -> Array:
    left, _, right_adjoint = economy_svd(frame)
    det_u = determinant_small_linear(plan, left)
    det_vt = determinant_small_linear(plan, right_adjoint)
    sign = jnp.where(det_u * det_vt < 0.0, -1.0, 1.0).astype(frame.dtype)
    return left.at[:, 2].multiply(sign) @ right_adjoint


@_signed_factor3.defjvp
def _signed_factor3_jvp(
    plan: SmallLinearSolvePlan, primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (frame,), (frame_tangent,) = primals, tangents
    rotation = _signed_factor3(plan, frame)
    operator = _derivative_operator(rotation, frame)
    local = rotation.T @ frame_tangent
    axial = jnp.stack(
        (
            local[2, 1] - local[1, 2],
            local[0, 2] - local[2, 0],
            local[1, 0] - local[0, 1],
        )
    )
    omega = jax.lax.custom_linear_solve(
        lambda vector: operator @ vector,
        axial,
        partial(_poisoned_solve, plan, operator),
        symmetric=True,
    )
    generator = jnp.cross(omega, jnp.eye(3, dtype=omega.dtype)).T
    return rotation, rotation @ generator


def signed_polar_rotation3(
    frame: ArrayLike, /, *, plan: SmallLinearSolvePlan | None = None
) -> SignedPolarRotation3Result:
    """Return the closest proper 3D rotation ``R in SO(3)`` across proper and inverted frames.

    Uses the native ``economy_svd`` with a sign-flip on the smallest singular
    vector when ``det(U) det(V^T) < 0``, paired with the exact analytic
    Sylvester tangent ``(tr(S) I - S) omega = vee(R^T dF - dF^T R)`` which stays
    nonsingular whenever ``sigma_i + sigma_j != 0`` for all ``i != j``.
    """
    plan_ = _DEFAULT_PLAN if plan is None else plan
    if not isinstance(plan_, SmallLinearSolvePlan):
        raise TypeError("plan must be a SmallLinearSolvePlan or None.")
    if plan_.dimension != 3:
        raise ValueError("signed_polar_rotation3 requires a three-dimensional plan.")
    value = jnp.asarray(frame)
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise TypeError("frame must be a real floating matrix.")
    if value.shape != (3, 3):
        raise ValueError("frame must have shape (3, 3).")
    dtype = value.dtype
    identity = jnp.eye(3, dtype=dtype)
    finite = jnp.all(jnp.isfinite(jax.lax.stop_gradient(value)))
    safe = jnp.where(finite, value, identity)
    polar_probe = polar_rotation3(jax.lax.stop_gradient(safe), plan=plan_)
    proper = finite & polar_probe.successful
    # Keep each branch operand valid so vmap forward/reverse AD stays NaN-free.
    rotation = jax.lax.cond(
        proper,
        lambda m: polar_rotation3(jnp.where(proper, m, identity), plan=plan_).value,
        lambda m: _signed_factor3(plan_, jnp.where(~proper, m, identity)),
        safe,
    )
    det = determinant_small_linear(plan_, safe)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    return SignedPolarRotation3Result(
        value=jnp.where(finite, rotation, nan),
        determinant=jnp.where(finite, det, nan),
        proper=proper,
        finite=finite,
        successful=finite & jnp.all(jnp.isfinite(jax.lax.stop_gradient(rotation))),
    )


__all__ = [
    "PolarRotation3Result",
    "PolarRotation3Status",
    "SignedPolarRotation2Result",
    "SignedPolarRotation3Result",
    "cofactor3x3",
    "polar_rotation3",
    "signed_polar_rotation2",
    "signed_polar_rotation3",
]
