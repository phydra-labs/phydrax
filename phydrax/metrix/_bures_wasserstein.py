#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .. import ein
from .._dtype_names import inexact_result_type
from .._validation import finite_real_scalar, positive_integer
from ..linalg import (
    hermitian_inverse_sqrt,
    hermitian_sqrt,
    HermitianPrecisionPolicy,
    HermitianSpectrum,
    HermitianSylvesterOperator,
    prepare_local_block_factorization,
)
from ._manifold import (
    _array_with_trailing_shape,
    _same_shape,
    AbstractGeodesicManifold,
)


def _transpose(value: Array, /) -> Array:
    return jnp.swapaxes(value, -1, -2)


def _symmetric(value: Array, /) -> Array:
    half = jnp.asarray(0.5, dtype=value.dtype)
    return half * (value + _transpose(value))


def _as_dtype(array: Array, dtype: np.dtype[Any], /) -> Array:
    return array if array.dtype == dtype else array.astype(dtype)


def _common_inexact_dtype(*dtypes: np.dtype[Any]) -> np.dtype[Any]:
    joined = jax.dtypes.canonicalize_dtype(np.result_type(*dtypes))
    return joined if jnp.issubdtype(joined, jnp.inexact) else inexact_result_type()


def _check_nonnegative_tolerance(value: float, name: str, /) -> float:
    tolerance = finite_real_scalar(value, name)
    if tolerance < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return tolerance


def _check_positive_tolerance(value: float, name: str, /) -> float:
    tolerance = finite_real_scalar(value, name)
    if tolerance <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return tolerance


def _resolve_precision(
    precision: HermitianPrecisionPolicy | None, /
) -> HermitianPrecisionPolicy:
    policy = HermitianPrecisionPolicy() if precision is None else precision
    if not isinstance(policy, HermitianPrecisionPolicy):
        raise TypeError("precision must be a HermitianPrecisionPolicy or None.")
    return policy


def _internal_precision_policy(
    policy: HermitianPrecisionPolicy, /
) -> HermitianPrecisionPolicy:
    """Retain factorization precision on intermediate spectral factors."""
    if policy.output_dtype is None or policy.output_dtype == policy.factorization_dtype:
        return policy
    return HermitianPrecisionPolicy(
        compute_dtype=policy.compute_dtype,
        factorization_dtype=policy.factorization_dtype,
        accumulation_dtype=policy.accumulation_dtype,
        decision_dtype=policy.decision_dtype,
        output_dtype=policy.factorization_dtype,
    )


def _cross_precision_policy(
    policy: HermitianPrecisionPolicy, /
) -> HermitianPrecisionPolicy:
    """Preserve factorization precision on already-formed intermediate matrices."""
    if policy.compute_dtype is None and (
        policy.output_dtype is None or policy.output_dtype == policy.factorization_dtype
    ):
        return policy
    return HermitianPrecisionPolicy(
        compute_dtype=None,
        factorization_dtype=policy.factorization_dtype,
        accumulation_dtype=policy.accumulation_dtype,
        decision_dtype=policy.decision_dtype,
        output_dtype=policy.factorization_dtype,
    )


def _factorization_aligned(
    value: Array,
    policy: HermitianPrecisionPolicy,
    /,
) -> Array:
    return policy.factorization(policy.compute(value))


def _require_real_inexact_array(array: Array, name: str, /) -> Array:
    if jnp.issubdtype(array.dtype, jnp.floating):
        return array
    if jnp.issubdtype(array.dtype, jnp.integer):
        return array.astype(inexact_result_type(array.dtype))
    raise TypeError(
        f"{name} must contain real floating or integer values; got dtype {array.dtype}."
    )


def _real_inexact_array(value: ArrayLike, name: str, /) -> Array:
    return _require_real_inexact_array(jnp.asarray(value), name)


def _square_matrix(value: ArrayLike, name: str, /) -> Array:
    array = _real_inexact_array(value, name)
    if array.ndim < 2 or array.shape[-2] != array.shape[-1] or array.shape[-1] < 1:
        raise ValueError(
            f"{name} must have trailing square matrix shape (p, p) with p >= 1; "
            f"got {array.shape}."
        )
    return array


def _broadcast_square_pair(
    left: ArrayLike,
    right: ArrayLike,
    left_name: str,
    right_name: str,
    /,
) -> tuple[Array, Array]:
    left_arr = _square_matrix(left, left_name)
    right_arr = _square_matrix(right, right_name)
    if left_arr.shape[-2:] != right_arr.shape[-2:]:
        raise ValueError(
            f"{left_name} and {right_name} must share square matrix dimension; "
            f"got {left_arr.shape} and {right_arr.shape}."
        )
    common_dtype = _common_inexact_dtype(left_arr.dtype, right_arr.dtype)
    left_arr = _as_dtype(left_arr, common_dtype)
    right_arr = _as_dtype(right_arr, common_dtype)
    batch_shape = jnp.broadcast_shapes(left_arr.shape[:-2], right_arr.shape[:-2])
    target_shape = (*batch_shape, left_arr.shape[-2], left_arr.shape[-1])
    return (
        jnp.broadcast_to(left_arr, target_shape),
        jnp.broadcast_to(right_arr, target_shape),
    )


def sym_to_isometric_vec(matrix: ArrayLike, /) -> Array:
    """Map symmetric ``(..., p, p)`` matrices isometrically to ``(..., p*(p+1)//2)``.

    Uses the Frobenius-orthonormal symmetric basis with weight ``1`` on diagonal
    entries and ``sqrt(2)`` on strict upper-triangular entries so that
    ``<sym_to_isometric_vec(U), sym_to_isometric_vec(V)> == tr(U^T V)`` for
    symmetric ``U`` and ``V``.
    """
    array = _square_matrix(matrix, "matrix")
    dimension = array.shape[-1]
    symmetric = _symmetric(array)
    rows, cols = jnp.triu_indices(dimension)
    upper = symmetric[..., rows, cols]
    one = jnp.asarray(1.0, dtype=symmetric.dtype)
    sqrt_two = jnp.sqrt(jnp.asarray(2.0, dtype=symmetric.dtype))
    weights = jnp.where(rows == cols, one, sqrt_two)
    weight_shape = (1,) * (symmetric.ndim - 2) + (rows.shape[0],)
    return upper * weights.reshape(weight_shape)


def isometric_vec_to_sym(vector: ArrayLike, dimension: int, /) -> Array:
    """Invert :func:`sym_to_isometric_vec` from ``(..., m)`` to ``(..., p, p)``."""
    dim = positive_integer(dimension, "dimension")
    array = _real_inexact_array(vector, "vector")
    expected_size = dim * (dim + 1) // 2
    if array.ndim < 1 or array.shape[-1] != expected_size:
        raise ValueError(
            f"vector must have trailing dimension {expected_size} for matrix "
            f"dimension {dim}; got shape {array.shape}."
        )
    rows, cols = jnp.triu_indices(dim)
    one = jnp.asarray(1.0, dtype=array.dtype)
    inv_sqrt_two = one / jnp.sqrt(jnp.asarray(2.0, dtype=array.dtype))
    scales = jnp.where(rows == cols, one, inv_sqrt_two)
    batch_shape = array.shape[:-1]
    scale_shape = (1,) * len(batch_shape) + (expected_size,)
    scaled = array * scales.reshape(scale_shape)
    upper = jnp.zeros((*batch_shape, dim, dim), dtype=array.dtype)
    upper = upper.at[..., rows, cols].set(scaled)
    return upper + _transpose(jnp.triu(upper, k=1))


def bures_wasserstein_squared_distance(
    left: ArrayLike,
    right: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> tuple[Array, Array]:
    """Compute elementwise squared Bures-Wasserstein distance and PSD validity mask.

    Supports singular positive semidefinite inputs with eigenvalues ``>= -tolerance``.
    Returns ``(distance_sq, valid)`` with shape matching the broadcast batch axes.
    """
    left_arr, right_arr = _broadcast_square_pair(left, right, "left", "right")
    tol = _check_nonnegative_tolerance(tolerance, "tolerance")
    policy = _resolve_precision(precision)
    internal_policy = _internal_precision_policy(policy)
    cross_policy = _cross_precision_policy(policy)

    left_sqrt = hermitian_sqrt(left_arr, tolerance=tol, precision=internal_policy)
    right_spectrum = HermitianSpectrum(
        jax.lax.stop_gradient(right_arr),
        tolerance=tol,
        precision=internal_policy,
    )
    right_tol = jnp.asarray(tol, dtype=right_spectrum.minimum_eigenvalue.dtype)
    right_valid = right_spectrum.valid & (right_spectrum.minimum_eigenvalue >= -right_tol)

    left_fact = _symmetric(_factorization_aligned(left_arr, policy))
    right_fact = _symmetric(_factorization_aligned(right_arr, policy))
    inner_matrix = _symmetric(left_sqrt.value @ right_fact @ left_sqrt.value)
    cross_sqrt = hermitian_sqrt(inner_matrix, tolerance=tol, precision=cross_policy)

    left_accum = policy.accumulation(left_fact)
    right_accum = policy.accumulation(right_fact)
    cross_accum = policy.accumulation(cross_sqrt.value)
    tr_left = jnp.trace(left_accum, axis1=-2, axis2=-1)
    tr_right = jnp.trace(right_accum, axis1=-2, axis2=-1)
    tr_cross = jnp.trace(cross_accum, axis1=-2, axis2=-1)
    two = jnp.asarray(2.0, dtype=left_accum.dtype)
    raw_accum = tr_left + tr_right - two * tr_cross

    dimension = left_arr.shape[-1]
    scale = jnp.maximum(tr_left + tr_right, jnp.asarray(1.0, dtype=raw_accum.dtype))
    fact_eps = jnp.finfo(cross_sqrt.value.dtype).eps
    sqrt_eps = jnp.sqrt(jnp.asarray(fact_eps, dtype=raw_accum.dtype))
    eps_scale = jnp.asarray(dimension, dtype=raw_accum.dtype) * sqrt_eps
    tol_accum = jnp.asarray(tol, dtype=raw_accum.dtype)
    roundoff_guard = jnp.maximum(
        tol_accum * scale,
        jnp.asarray(4.0, dtype=raw_accum.dtype) * eps_scale * scale,
    )

    zero = jnp.asarray(0.0, dtype=raw_accum.dtype)
    clamped_out = policy.output(jnp.maximum(raw_accum, zero))
    nan_out = jnp.asarray(jnp.nan, dtype=clamped_out.dtype)
    valid = jax.lax.stop_gradient(
        left_sqrt.valid
        & right_valid
        & cross_sqrt.valid
        & jnp.isfinite(raw_accum)
        & jnp.isfinite(clamped_out)
        & (raw_accum >= -roundoff_guard)
    )
    distance_sq = jnp.where(valid, clamped_out, nan_out)
    return distance_sq, valid


def _lyapunov_solve_single(
    point: Array,
    tangent: Array,
    tolerance: float,
    precision: HermitianPrecisionPolicy,
    /,
) -> Array:
    # Build the spectral factorization on stop_gradient(point) once and use
    # custom_linear_solve for smooth implicit AD at arbitrary order, including
    # repeated eigenvalues such as point = I_p.
    internal_policy = _internal_precision_policy(precision)
    operator = HermitianSylvesterOperator(
        jax.lax.stop_gradient(point),
        tolerance=tolerance,
        precision=internal_policy,
    )
    tol_eig = jnp.asarray(tolerance, dtype=operator.spectrum.minimum_eigenvalue.dtype)
    spd_valid = jnp.all(operator.spectrum.valid) & jnp.all(
        operator.spectrum.minimum_eigenvalue > tol_eig
    )
    point_sym = _symmetric(_factorization_aligned(point, precision))
    rhs_sym = _symmetric(_factorization_aligned(tangent, precision))

    def matvec(candidate: Array) -> Array:
        cand_sym = _symmetric(candidate)
        return _symmetric(cand_sym @ point_sym + point_sym @ cand_sym)

    def solve_fn(_mv: Callable[[Array], Array], rhs: Array) -> Array:
        return _symmetric(operator.solve(_symmetric(rhs)).value)

    solution = jax.lax.custom_linear_solve(
        matvec,
        rhs_sym,
        solve=solve_fn,
        symmetric=True,
    )
    rhs_stopped = jax.lax.stop_gradient(rhs_sym)
    solve_check = operator.solve(rhs_stopped)
    solve_valid = (
        jnp.all(jnp.isfinite(rhs_stopped))
        & jnp.all(solve_check.valid)
        & jnp.all(jnp.isfinite(jax.lax.stop_gradient(solution)))
    )
    solution = eqx.error_if(
        solution,
        ~spd_valid,
        "Bures-Wasserstein Lyapunov solve requires strictly SPD base matrices.",
    )
    solution = eqx.error_if(
        solution,
        ~solve_valid,
        "Bures-Wasserstein Lyapunov solve failed or encountered non-finite inputs.",
    )
    return precision.output(solution)


def _lyapunov_solve_batch(
    point: Array,
    tangents: Array,
    tolerance: float,
    precision: HermitianPrecisionPolicy,
    /,
) -> Array:
    # Share one HermitianSylvesterOperator factorization across a leading axis of
    # right-hand sides `(k, *batch, p, p)`.
    internal_policy = _internal_precision_policy(precision)
    operator = HermitianSylvesterOperator(
        jax.lax.stop_gradient(point),
        tolerance=tolerance,
        precision=internal_policy,
    )
    tol_eig = jnp.asarray(tolerance, dtype=operator.spectrum.minimum_eigenvalue.dtype)
    spd_valid = jnp.all(operator.spectrum.valid) & jnp.all(
        operator.spectrum.minimum_eigenvalue > tol_eig
    )
    point_sym = _symmetric(_factorization_aligned(point, precision))
    rhs_sym = _symmetric(_factorization_aligned(tangents, precision))
    point_expanded = jnp.broadcast_to(point_sym[None, ...], rhs_sym.shape)

    def matvec(candidates: Array) -> Array:
        cand_sym = _symmetric(candidates)
        return _symmetric(cand_sym @ point_expanded + point_expanded @ cand_sym)

    def solve_fn(_mv: Callable[[Array], Array], rhs_batch: Array) -> Array:
        return jax.vmap(lambda item: _symmetric(operator.solve(_symmetric(item)).value))(
            rhs_batch
        )

    solutions = jax.lax.custom_linear_solve(
        matvec,
        rhs_sym,
        solve=solve_fn,
        symmetric=True,
    )
    rhs_stopped = jax.lax.stop_gradient(rhs_sym)
    solve_checks = jax.vmap(lambda item: operator.solve(item).valid)(rhs_stopped)
    solve_valid = (
        jnp.all(jnp.isfinite(rhs_stopped))
        & jnp.all(solve_checks)
        & jnp.all(jnp.isfinite(jax.lax.stop_gradient(solutions)))
    )
    solutions = eqx.error_if(
        solutions,
        ~spd_valid,
        "Bures-Wasserstein Lyapunov solve requires strictly SPD base matrices.",
    )
    solutions = eqx.error_if(
        solutions,
        ~solve_valid,
        "Bures-Wasserstein Lyapunov solve failed or encountered non-finite inputs.",
    )
    return precision.output(solutions)


def bures_wasserstein_lyapunov(
    point: ArrayLike,
    tangent: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> Array:
    """Solve the continuous Lyapunov equation ``L @ point + point @ L = sym(tangent)``."""
    point_arr, tangent_arr = _broadcast_square_pair(point, tangent, "point", "tangent")
    tol = _check_positive_tolerance(tolerance, "tolerance")
    policy = _resolve_precision(precision)
    return _lyapunov_solve_single(point_arr, tangent_arr, tol, policy)


def bures_wasserstein_transport_map(
    source: ArrayLike,
    target: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> Array:
    """Compute the optimal Monge map ``T`` satisfying ``T @ source @ T = target``."""
    source_arr, target_arr = _broadcast_square_pair(source, target, "source", "target")
    tol = _check_nonnegative_tolerance(tolerance, "tolerance")
    policy = _resolve_precision(precision)
    internal_policy = _internal_precision_policy(policy)
    cross_policy = _cross_precision_policy(policy)

    source_sqrt = hermitian_sqrt(source_arr, tolerance=tol, precision=internal_policy)
    source_inv_sqrt = hermitian_inverse_sqrt(
        source_arr, tolerance=tol, precision=internal_policy
    )
    target_spectrum = HermitianSpectrum(
        jax.lax.stop_gradient(target_arr),
        tolerance=tol,
        precision=internal_policy,
    )
    target_tol = jnp.asarray(tol, dtype=target_spectrum.minimum_eigenvalue.dtype)
    target_valid = target_spectrum.valid & (
        target_spectrum.minimum_eigenvalue >= -target_tol
    )

    target_fact = _symmetric(_factorization_aligned(target_arr, policy))
    inner_matrix = _symmetric(source_sqrt.value @ target_fact @ source_sqrt.value)
    cross_sqrt = hermitian_sqrt(inner_matrix, tolerance=tol, precision=cross_policy)
    transport_map = policy.output(
        _symmetric(source_inv_sqrt.value @ cross_sqrt.value @ source_inv_sqrt.value)
    )
    valid = (
        jnp.all(source_sqrt.valid)
        & jnp.all(source_inv_sqrt.valid)
        & jnp.all(target_valid)
        & jnp.all(cross_sqrt.valid)
        & jnp.all(jnp.isfinite(jax.lax.stop_gradient(transport_map)))
    )
    return eqx.error_if(
        transport_map,
        ~valid,
        "Bures-Wasserstein transport map requires strictly SPD source "
        "and PSD target matrices.",
    )


def bures_wasserstein_geodesic_midpoint(
    left: ArrayLike,
    right: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> Array:
    """Compute the exact Bures-Wasserstein geodesic midpoint between SPD matrices."""
    left_arr, right_arr = _broadcast_square_pair(left, right, "left", "right")
    tol = _check_nonnegative_tolerance(tolerance, "tolerance")
    policy = _resolve_precision(precision)
    internal_policy = _internal_precision_policy(policy)

    transport_map = bures_wasserstein_transport_map(
        left_arr, right_arr, tolerance=tol, precision=internal_policy
    )
    dimension = left_arr.shape[-1]
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=transport_map.dtype), transport_map.shape
    )
    half = jnp.asarray(0.5, dtype=transport_map.dtype)
    midpoint_factor = half * (identity + transport_map)
    left_sym = _symmetric(_factorization_aligned(left_arr, policy))
    midpoint = _symmetric(midpoint_factor @ left_sym @ _transpose(midpoint_factor))
    return policy.output(midpoint)


def bures_wasserstein_fiber_gram(
    point: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> Array:
    """Return the ``(..., m, m)`` SPD Gram matrix of the Otto-Wasserstein metric.

    Expressed in the Frobenius-orthonormal symmetric vectorization basis of
    dimension ``m = p * (p + 1) // 2`` so that
    ``u^T G_point v == 0.5 * tr(L_point[U] V)``.
    """
    point_arr = _square_matrix(point, "point")
    tol = _check_positive_tolerance(tolerance, "tolerance")
    policy = _resolve_precision(precision)
    internal_policy = _internal_precision_policy(policy)

    dimension = point_arr.shape[-1]
    fiber_dim = dimension * (dimension + 1) // 2
    batch_shape = point_arr.shape[:-2]
    point_fact = _factorization_aligned(point_arr, policy)

    basis = isometric_vec_to_sym(jnp.eye(fiber_dim, dtype=point_fact.dtype), dimension)
    rhs_shape = (fiber_dim,) + (1,) * len(batch_shape) + (dimension, dimension)
    basis_batch = jnp.broadcast_to(
        basis.reshape(rhs_shape), (fiber_dim, *batch_shape, dimension, dimension)
    )
    solutions = _lyapunov_solve_batch(point_arr, basis_batch, tol, internal_policy)
    coordinates = sym_to_isometric_vec(solutions)
    half = jnp.asarray(0.5, dtype=coordinates.dtype)
    gram = _symmetric(half * jnp.moveaxis(coordinates, 0, -2))
    return policy.output(gram)


def bures_wasserstein_whitening_factor(
    point: ArrayLike,
    /,
    *,
    tolerance: float = 1e-10,
    precision: HermitianPrecisionPolicy | None = None,
) -> Array:
    """Return the upper-triangular Cholesky whitening factor ``R`` with ``R^T R = G``."""
    policy = _resolve_precision(precision)
    internal_policy = _internal_precision_policy(policy)
    gram = bures_wasserstein_fiber_gram(
        point, tolerance=tolerance, precision=internal_policy
    )
    batch_shape = gram.shape[:-2]
    fiber_dim = gram.shape[-1]
    flat_gram = gram.reshape((-1, fiber_dim, fiber_dim))
    if flat_gram.shape[0] == 0:
        return policy.output(jnp.zeros_like(gram))
    factorization = prepare_local_block_factorization(flat_gram, positive_definite=True)
    lower = factorization.factors.reshape((*batch_shape, fiber_dim, fiber_dim))
    upper = _transpose(lower)
    upper = eqx.error_if(
        upper,
        jnp.any(factorization.failed_blocks),
        "Bures-Wasserstein fiber Gram matrix is not strictly positive definite.",
    )
    return policy.output(upper)


def _rk4_integrate(
    rhs: Callable[[Array, Array], Array],
    initial: Array,
    transport_steps: int,
    /,
) -> Array:
    dtype = initial.dtype
    dt = jnp.asarray(1.0 / transport_steps, dtype=dtype)
    half_dt = jnp.asarray(0.5, dtype=dtype) * dt
    two = jnp.asarray(2.0, dtype=dtype)
    sixth = dt / jnp.asarray(6.0, dtype=dtype)
    steps = jnp.arange(transport_steps, dtype=dtype)

    def rk4_step(current: Array, step_index: Array) -> tuple[Array, None]:
        time = step_index * dt
        k1 = rhs(time, current)
        k2 = rhs(time + half_dt, current + half_dt * k1)
        k3 = rhs(time + half_dt, current + half_dt * k2)
        k4 = rhs(time + dt, current + dt * k3)
        updated = _symmetric(current + sixth * (k1 + two * k2 + two * k3 + k4))
        return updated, None

    transported, _ = jax.lax.scan(rk4_step, initial, steps)
    return transported


def _rk4_parallel_transport_single(
    point_sym: Array,
    transport_map: Array,
    tangent_sym: Array,
    *,
    transport_steps: int,
    tolerance: float,
    precision: HermitianPrecisionPolicy,
) -> Array:
    dimension = point_sym.shape[-1]
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=point_sym.dtype), point_sym.shape
    )
    l0 = transport_map - identity
    l0_p = l0 @ point_sym
    p_l0 = point_sym @ l0

    def rhs(time: Array, current: Array) -> Array:
        factor = identity + time * l0
        sigma = _symmetric(factor @ point_sym @ factor)
        lyapunov = _lyapunov_solve_single(sigma, current, tolerance, precision)
        return _symmetric((l0_p @ factor) @ lyapunov + lyapunov @ (factor @ p_l0))

    return _rk4_integrate(rhs, tangent_sym, transport_steps)


def _rk4_parallel_transport_batch(
    point_sym: Array,
    transport_map: Array,
    tangents_sym: Array,
    *,
    transport_steps: int,
    tolerance: float,
    precision: HermitianPrecisionPolicy,
) -> Array:
    dimension = point_sym.shape[-1]
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=point_sym.dtype), point_sym.shape
    )
    l0 = transport_map - identity
    l0_p = l0 @ point_sym
    p_l0 = point_sym @ l0
    batch_shape = tangents_sym.shape

    def rhs(time: Array, current_batch: Array) -> Array:
        factor = identity + time * l0
        sigma = _symmetric(factor @ point_sym @ factor)
        lyapunov_batch = _lyapunov_solve_batch(sigma, current_batch, tolerance, precision)
        left_op = jnp.broadcast_to((l0_p @ factor)[None, ...], batch_shape)
        right_op = jnp.broadcast_to((factor @ p_l0)[None, ...], batch_shape)
        return _symmetric(left_op @ lyapunov_batch + lyapunov_batch @ right_op)

    return _rk4_integrate(rhs, tangents_sym, transport_steps)


@final
class BuresWassersteinSPDManifold(AbstractGeodesicManifold):
    """SPD(p) with the Bures-Wasserstein (Otto) metric and Levi-Civita transport."""

    dimension: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    transport_steps: int = eqx.field(static=True)
    precision: HermitianPrecisionPolicy
    manifold_id: str = eqx.field(static=True)
    point_shape: tuple[int, int] = eqx.field(static=True)
    retraction_method: str = eqx.field(static=True)
    transport_method: str = eqx.field(static=True)
    transport_is_isometric: bool = eqx.field(static=True)
    transport_is_parallel: bool = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        /,
        *,
        tolerance: float = 1e-10,
        transport_steps: int = 32,
        precision: HermitianPrecisionPolicy | None = None,
    ) -> None:
        dim = positive_integer(dimension, "Bures-Wasserstein dimension")
        tol = _check_positive_tolerance(tolerance, "Bures-Wasserstein tolerance")
        steps = positive_integer(transport_steps, "transport_steps")
        policy = _resolve_precision(precision)
        self.dimension = dim
        self.tolerance = tol
        self.transport_steps = steps
        self.precision = policy
        self.manifold_id = f"manifold:spd:{dim}:bures-wasserstein"
        self.point_shape = (dim, dim)
        self.retraction_method = "bures-wasserstein-exponential"
        self.transport_method = "levi-civita-rk4"
        self.transport_is_isometric = True
        self.transport_is_parallel = True

    def _point(self, point: ArrayLike, name: str, /) -> Array:
        array = _array_with_trailing_shape(point, self.point_shape, name)
        return _require_real_inexact_array(array, name)

    def contains(self, point: ArrayLike, /) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        spectrum = HermitianSpectrum(
            jax.lax.stop_gradient(value),
            tolerance=self.tolerance,
            precision=self.precision,
        )
        tol = jnp.asarray(self.tolerance, dtype=spectrum.minimum_eigenvalue.dtype)
        return jnp.all(spectrum.valid & (spectrum.minimum_eigenvalue > tol))

    def constraint_residual(self, point: ArrayLike, /) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        spectrum = HermitianSpectrum(
            jax.lax.stop_gradient(value),
            tolerance=self.tolerance,
            precision=self.precision,
        )
        dtype = _common_inexact_dtype(
            spectrum.hermiticity_residual.dtype,
            spectrum.minimum_eigenvalue.dtype,
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        infinity = jnp.asarray(jnp.inf, dtype=dtype)
        tol = jnp.asarray(self.tolerance, dtype=dtype)
        symmetry = jnp.max(
            _as_dtype(spectrum.hermiticity_residual, dtype),
            initial=zero,
        )
        minimum = jnp.min(
            _as_dtype(spectrum.minimum_eigenvalue, dtype),
            initial=infinity,
        )
        positivity = jnp.maximum(tol - minimum, zero)
        residual = jnp.maximum(symmetry, positivity)
        all_finite = jnp.all(jnp.isfinite(value)) & jnp.all(
            jnp.isfinite(spectrum.eigenvalues)
        )
        return self.precision.output(jnp.where(all_finite, residual, infinity))

    def project_tangent(
        self,
        point: ArrayLike,
        ambient_vector: ArrayLike,
        /,
    ) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        vector = self._point(ambient_vector, "Bures-Wasserstein SPD tangent")
        _same_shape(vector, value, "Bures-Wasserstein SPD tangent")
        common_dtype = _common_inexact_dtype(value.dtype, vector.dtype)
        return _symmetric(_as_dtype(vector, common_dtype))

    def egrad_to_rgrad(
        self,
        point: ArrayLike,
        ambient_cotangent: ArrayLike,
        /,
    ) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        cotangent = self._point(ambient_cotangent, "Bures-Wasserstein SPD cotangent")
        _same_shape(cotangent, value, "Bures-Wasserstein SPD cotangent")
        common_dtype = _common_inexact_dtype(value.dtype, cotangent.dtype)
        value = _as_dtype(value, common_dtype)
        cotangent = _as_dtype(cotangent, common_dtype)
        point_sym = _symmetric(self.precision.accumulation(self.precision.compute(value)))
        cotangent_sym = _symmetric(
            self.precision.accumulation(self.precision.compute(cotangent))
        )
        two = jnp.asarray(2.0, dtype=point_sym.dtype)
        rgrad = _symmetric(two * (point_sym @ cotangent_sym + cotangent_sym @ point_sym))
        return self.precision.output(rgrad)

    def inner(
        self,
        point: ArrayLike,
        left_tangent: ArrayLike,
        right_tangent: ArrayLike,
        /,
    ) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        left_raw = self._point(left_tangent, "Bures-Wasserstein SPD tangent")
        right_raw = self._point(right_tangent, "Bures-Wasserstein SPD tangent")
        _same_shape(left_raw, value, "Bures-Wasserstein SPD tangent")
        _same_shape(right_raw, value, "Bures-Wasserstein SPD tangent")
        common_dtype = _common_inexact_dtype(value.dtype, left_raw.dtype, right_raw.dtype)
        value = _as_dtype(value, common_dtype)
        left = _symmetric(_as_dtype(left_raw, common_dtype))
        right = _symmetric(_as_dtype(right_raw, common_dtype))

        internal_policy = _internal_precision_policy(self.precision)
        lyapunov = _lyapunov_solve_single(value, left, self.tolerance, internal_policy)
        right_fact = _symmetric(_factorization_aligned(right, self.precision))
        lyapunov_accum = self.precision.accumulation(lyapunov)
        right_accum = self.precision.accumulation(right_fact)
        half = jnp.asarray(0.5, dtype=lyapunov_accum.dtype)
        per_point = half * ein.contract("...ij,...ij->...", lyapunov_accum, right_accum)
        return self.precision.output(jnp.real(jnp.sum(per_point)))

    def exp(self, point: ArrayLike, tangent: ArrayLike, /) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        step_raw = self._point(tangent, "Bures-Wasserstein SPD tangent")
        _same_shape(step_raw, value, "Bures-Wasserstein SPD tangent")
        common_dtype = _common_inexact_dtype(value.dtype, step_raw.dtype)
        value = _as_dtype(value, common_dtype)
        step = _symmetric(_as_dtype(step_raw, common_dtype))

        internal_policy = _internal_precision_policy(self.precision)
        cross_policy = _cross_precision_policy(self.precision)
        lyapunov = _lyapunov_solve_single(value, step, self.tolerance, internal_policy)
        identity = jnp.broadcast_to(
            jnp.eye(self.dimension, dtype=lyapunov.dtype), lyapunov.shape
        )
        factor = identity + lyapunov
        factor_spectrum = HermitianSpectrum(
            jax.lax.stop_gradient(factor),
            tolerance=self.tolerance,
            precision=cross_policy,
        )
        tol = jnp.asarray(self.tolerance, dtype=factor_spectrum.minimum_eigenvalue.dtype)
        invalid = jnp.any(~factor_spectrum.valid) | jnp.any(
            factor_spectrum.minimum_eigenvalue <= tol
        )
        factor = eqx.error_if(
            factor,
            invalid,
            "Bures-Wasserstein exponential map left the SPD cone "
            "(I + L_P[V] is not strictly positive definite).",
        )
        point_sym = _symmetric(_factorization_aligned(value, self.precision))
        return self.precision.output(_symmetric(factor @ point_sym @ factor))

    def retract(
        self,
        point: ArrayLike,
        tangent_step: ArrayLike,
        /,
    ) -> Array:
        return self.exp(point, tangent_step)

    def log(self, point: ArrayLike, destination: ArrayLike, /) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        target = self._point(destination, "Bures-Wasserstein SPD destination")
        _same_shape(target, value, "Bures-Wasserstein SPD destination")
        common_dtype = _common_inexact_dtype(value.dtype, target.dtype)
        value = _as_dtype(value, common_dtype)
        target = _as_dtype(target, common_dtype)
        endpoints_valid = self.contains(jax.lax.stop_gradient(value)) & self.contains(
            jax.lax.stop_gradient(target)
        )
        target = eqx.error_if(
            target,
            ~endpoints_valid,
            "Bures-Wasserstein logarithm requires strictly SPD endpoints.",
        )
        internal_policy = _internal_precision_policy(self.precision)
        transport_map = bures_wasserstein_transport_map(
            value,
            target,
            tolerance=self.tolerance,
            precision=internal_policy,
        )
        identity = jnp.broadcast_to(
            jnp.eye(self.dimension, dtype=transport_map.dtype), transport_map.shape
        )
        displacement = transport_map - identity
        point_sym = _symmetric(_factorization_aligned(value, self.precision))
        tangent = _symmetric(displacement @ point_sym + point_sym @ displacement)
        return self.precision.output(tangent)

    def squared_distance(
        self,
        left: ArrayLike,
        right: ArrayLike,
        /,
    ) -> Array:
        value = self._point(left, "Bures-Wasserstein SPD point")
        target = self._point(right, "Bures-Wasserstein SPD destination")
        _same_shape(target, value, "Bures-Wasserstein SPD destination")
        common_dtype = _common_inexact_dtype(value.dtype, target.dtype)
        value = _as_dtype(value, common_dtype)
        target = _as_dtype(target, common_dtype)
        endpoints_valid = self.contains(jax.lax.stop_gradient(value)) & self.contains(
            jax.lax.stop_gradient(target)
        )
        target = eqx.error_if(
            target,
            ~endpoints_valid,
            "Bures-Wasserstein squared_distance requires strictly SPD endpoints.",
        )
        internal_policy = _internal_precision_policy(self.precision)
        distances_sq, pairs_valid = bures_wasserstein_squared_distance(
            value,
            target,
            tolerance=self.tolerance,
            precision=internal_policy,
        )
        total = self.precision.output(jnp.sum(self.precision.accumulation(distances_sq)))
        return eqx.error_if(
            total,
            ~jnp.all(pairs_valid),
            "Bures-Wasserstein squared_distance requires strictly SPD endpoints.",
        )

    def transport(
        self,
        point: ArrayLike,
        tangent_step: ArrayLike,
        destination: ArrayLike,
        tangent: ArrayLike,
        /,
    ) -> Array:
        value = self._point(point, "Bures-Wasserstein SPD point")
        step = self._point(tangent_step, "Bures-Wasserstein SPD tangent step")
        target = self._point(destination, "Bures-Wasserstein SPD destination")
        vector_raw = self._point(tangent, "Bures-Wasserstein SPD tangent")
        _same_shape(step, value, "Bures-Wasserstein SPD tangent step")
        _same_shape(target, value, "Bures-Wasserstein SPD destination")
        _same_shape(vector_raw, value, "Bures-Wasserstein SPD tangent")
        common_dtype = _common_inexact_dtype(
            value.dtype, step.dtype, target.dtype, vector_raw.dtype
        )
        value = _as_dtype(value, common_dtype)
        target = _as_dtype(target, common_dtype)
        vector = _symmetric(_as_dtype(vector_raw, common_dtype))
        endpoints_valid = self.contains(jax.lax.stop_gradient(value)) & self.contains(
            jax.lax.stop_gradient(target)
        )
        target = eqx.error_if(
            target,
            ~endpoints_valid,
            "Bures-Wasserstein parallel transport requires strictly SPD endpoints.",
        )
        internal_policy = _internal_precision_policy(self.precision)
        cross_policy = _cross_precision_policy(self.precision)
        transport_map = bures_wasserstein_transport_map(
            value,
            target,
            tolerance=self.tolerance,
            precision=internal_policy,
        )
        point_sym = _symmetric(_factorization_aligned(value, self.precision))
        vector_sym = _symmetric(_factorization_aligned(vector, self.precision))
        transported = _rk4_parallel_transport_single(
            point_sym,
            transport_map,
            vector_sym,
            transport_steps=self.transport_steps,
            tolerance=self.tolerance,
            precision=cross_policy,
        )
        return self.precision.output(transported)

    def transport_matrix(
        self,
        point: ArrayLike,
        destination: ArrayLike,
        /,
        *,
        whitened: bool = False,
    ) -> Array:
        """Return the ``(..., m, m)`` Levi-Civita parallel-transport operator.

        In the Frobenius-orthonormal symmetric vectorization basis, ``T_LC @ u``
        equals ``sym_to_isometric_vec(transport(P, step, Q, isometric_vec_to_sym(u)))``.
        When ``whitened=True``, returns ``R_Q @ T_LC @ R_P^{-1}`` in ``O(m)``.
        """
        if not isinstance(whitened, bool):
            raise TypeError("whitened must be a bool.")
        value = self._point(point, "Bures-Wasserstein SPD point")
        target = self._point(destination, "Bures-Wasserstein SPD destination")
        _same_shape(target, value, "Bures-Wasserstein SPD destination")
        common_dtype = _common_inexact_dtype(value.dtype, target.dtype)
        value = _as_dtype(value, common_dtype)
        target = _as_dtype(target, common_dtype)
        endpoints_valid = self.contains(jax.lax.stop_gradient(value)) & self.contains(
            jax.lax.stop_gradient(target)
        )
        target = eqx.error_if(
            target,
            ~endpoints_valid,
            "Bures-Wasserstein transport_matrix requires strictly SPD endpoints.",
        )
        internal_policy = _internal_precision_policy(self.precision)
        cross_policy = _cross_precision_policy(self.precision)
        transport_map = bures_wasserstein_transport_map(
            value,
            target,
            tolerance=self.tolerance,
            precision=internal_policy,
        )
        point_sym = _symmetric(_factorization_aligned(value, self.precision))
        batch_shape = value.shape[:-2]
        fiber_dim = self.dimension * (self.dimension + 1) // 2
        basis = isometric_vec_to_sym(
            jnp.eye(fiber_dim, dtype=point_sym.dtype), self.dimension
        )
        basis_shape = (
            (fiber_dim,) + (1,) * len(batch_shape) + (self.dimension, self.dimension)
        )
        basis_batch = jnp.broadcast_to(
            basis.reshape(basis_shape),
            (fiber_dim, *batch_shape, self.dimension, self.dimension),
        )
        transported_basis = _rk4_parallel_transport_batch(
            point_sym,
            transport_map,
            basis_batch,
            transport_steps=self.transport_steps,
            tolerance=self.tolerance,
            precision=cross_policy,
        )
        coordinates = sym_to_isometric_vec(transported_basis)
        matrix = jnp.moveaxis(coordinates, 0, -1)
        if not whitened:
            matrix = eqx.error_if(
                matrix,
                jnp.any(~jnp.isfinite(jax.lax.stop_gradient(matrix))),
                "Bures-Wasserstein transport matrix is non-finite.",
            )
            return self.precision.output(matrix)

        source_factor = bures_wasserstein_whitening_factor(
            value, tolerance=self.tolerance, precision=internal_policy
        )
        target_factor = bures_wasserstein_whitening_factor(
            target, tolerance=self.tolerance, precision=internal_policy
        )
        scaled = target_factor @ matrix
        # Apply R_Q T_LC R_P^{-1} directly via batched triangular solve on the
        # validated Cholesky whitening factor R_P rather than forming R_P^{-1}.
        solved_transpose = jsp.linalg.solve_triangular(
            _transpose(source_factor),
            _transpose(scaled),
            lower=True,
        )
        whitened_matrix = _transpose(solved_transpose)
        whitened_matrix = eqx.error_if(
            whitened_matrix,
            jnp.any(~jnp.isfinite(jax.lax.stop_gradient(whitened_matrix))),
            "Bures-Wasserstein whitened transport matrix is non-finite.",
        )
        return self.precision.output(whitened_matrix)


__all__ = [
    "BuresWassersteinSPDManifold",
    "bures_wasserstein_fiber_gram",
    "bures_wasserstein_geodesic_midpoint",
    "bures_wasserstein_lyapunov",
    "bures_wasserstein_squared_distance",
    "bures_wasserstein_transport_map",
    "bures_wasserstein_whitening_factor",
    "isometric_vec_to_sym",
    "sym_to_isometric_vec",
]
