#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array, core as jax_core

from ..._strict import StrictModule
from .._dense_pseudoinverse import factor_pseudoinverse
from .._dense_svd import economy_svd
from .._materialization import materialize
from .._operators import DenseLinearOperator
from .._pairings import DiagonalPairing, EuclideanPairing
from .._plans import LinearSolvePlan
from .._policies import DenseCholesky, DenseLU, DenseQR, DenseSVD
from .._precision_scaling import (
    power_of_two_scale_columns,
    power_of_two_unscale_columns,
)
from .._problems import AbstractLinearProblem, LeastSquaresProblem, MinimumNormProblem
from .._properties import LinearCapabilityError
from .._rank import numerical_rank_data
from .._results import LinearSolveStatus
from .._space_extensions import AxisArraySpace, TensorProductSpace
from .._spaces import (
    AbstractVectorSpace,
    ArraySpace,
    BlockSpace,
    DualSpace,
    PyTreeSpace,
)


type _RefinementCarry = tuple[Array, Array, Array, Array, Array]
type _ConditionCarry = tuple[Array, Array, Array, Array, Array]


class DenseBackendOutput(StrictModule):
    value: Array
    status: Array
    iterations: Array
    refinement_steps: Array
    rank: Array
    condition_estimate: Array
    singular_values: Array | None


@final
class DenseLUState(StrictModule):
    matrix: Array | None
    factor: Array
    pivots: Array
    singular: Array
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    matrix_finite: Array


@final
class DenseMixedPrecisionLUState(StrictModule):
    """High-precision operator storage with reusable low-precision LU factors."""

    matrix: Array
    factor: Array
    pivots: Array
    matrix_shift: Array
    singular: Array
    condition_estimate: Array
    condition_limit: float = eqx.field(static=True)
    maximum_refinement_steps: int = eqx.field(static=True)
    batch_shape: tuple[int, ...] = eqx.field(static=True)


class DenseCholeskyState(StrictModule):
    matrix: Array
    factor: Array
    square_root_metric: Array
    inverse_square_root_metric: Array
    invalid: Array
    batch_shape: tuple[int, ...] = eqx.field(static=True)


class DenseQRState(StrictModule):
    original_matrix: Array
    design: Array
    q: Array
    r: Array
    square_root_weights: Array | None
    rank: Array
    condition_estimate: Array
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    target_size: int = eqx.field(static=True)


class DenseSVDState(StrictModule):
    original_matrix: Array
    design: Array
    u: Array
    singular_values: Array
    vh: Array
    reported_singular_values: Array
    square_root_weights: Array | None
    source_inverse_square_root: Array | None
    source_projection: Array | None
    retained: Array
    rank: Array
    condition_estimate: Array
    hermitian: bool = eqx.field(static=True)
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    target_size: int = eqx.field(static=True)


def prepare_dense(problem: AbstractLinearProblem, plan: LinearSolvePlan, /) -> Any:
    """Materialize and factor one dense execution plan."""
    matrix = (
        problem.operator.matrix
        if isinstance(problem.operator, DenseLinearOperator)
        else materialize(problem.operator, plan.policy.materialization)
    )
    supported_dtypes = (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
        jnp.dtype(jnp.complex64),
        jnp.dtype(jnp.complex128),
    )
    if matrix.dtype not in supported_dtypes:
        raise TypeError(
            f"Dense solve backends require float32, float64, complex64, or complex128 coordinates; got {matrix.dtype}."
        )
    method = plan.policy.method
    if method.name == "auto":
        method_name = plan.method
    else:
        method_name = method.name
    if method_name == DenseLU().name:
        precision = plan.policy.precision
        factorization_dtype = (
            matrix.dtype
            if precision is None or precision.factorization_dtype is None
            else jnp.dtype(precision.factorization_dtype)
        )
        if factorization_dtype == matrix.dtype:
            return _prepare_lu(matrix, problem.operator.batch_shape)
        return _prepare_mixed_precision_lu(
            matrix,
            problem.operator.batch_shape,
            plan,
        )
    if method_name == DenseCholesky().name:
        return _prepare_cholesky(
            matrix,
            problem.operator.source,
            problem.operator.batch_shape,
        )
    if method_name in (DenseQR().name, DenseSVD().name):
        design, square_root_weights, source_inverse_square_root, rank_design = (
            _least_squares_design(problem, matrix, plan)
        )
        if method_name == DenseQR().name:
            return _prepare_qr(
                matrix,
                design,
                square_root_weights,
                source_inverse_square_root,
                problem.operator.batch_shape,
                problem.operator.target.size,
                plan,
            )
        hermitian = (
            rank_design is None
            and design.shape[-2] == design.shape[-1]
            and problem.operator.source.compatible(problem.operator.target)
            and problem.operator.properties.certifies("self_adjoint")
        )
        return _prepare_svd(
            matrix,
            design,
            square_root_weights,
            source_inverse_square_root,
            problem.operator.batch_shape,
            problem.operator.target.size,
            rank_design,
            hermitian,
            plan,
        )
    raise ValueError(f"Unsupported dense method {method_name!r}.")


def solve_dense(state: Any, rhs: Array, plan: LinearSolvePlan, /) -> DenseBackendOutput:
    if isinstance(state, DenseMixedPrecisionLUState):
        return _solve_mixed_precision_lu(state, rhs, plan)
    if isinstance(state, DenseLUState):
        return _solve_lu(state, rhs)
    if isinstance(state, DenseCholeskyState):
        return _solve_cholesky(state, rhs)
    if isinstance(state, DenseQRState):
        return _solve_qr(state, rhs, plan)
    if isinstance(state, DenseSVDState):
        return _solve_svd(state, rhs, plan)
    raise TypeError(f"Unsupported dense prepared state {type(state).__name__}.")


def dense_lu_slogdet(state: DenseLUState, /) -> tuple[Array, Array]:
    """Evaluate a determinant from one prepared LU without refactorization."""
    diagonal = jnp.diagonal(state.factor, axis1=-2, axis2=-1)
    magnitude = jnp.abs(diagonal)
    safe_magnitude = jnp.where(magnitude == 0, jnp.ones_like(magnitude), magnitude)
    diagonal_phase = diagonal / safe_magnitude
    pivot_indices = jnp.arange(diagonal.shape[-1], dtype=state.pivots.dtype)
    swap_count = jnp.sum(state.pivots != pivot_indices, axis=-1)
    parity = jnp.where(
        swap_count % 2 == 0,
        jnp.ones_like(swap_count, dtype=diagonal.dtype),
        -jnp.ones_like(swap_count, dtype=diagonal.dtype),
    )
    sign = parity * jnp.prod(diagonal_phase, axis=-1)
    log_abs = jnp.sum(jnp.log(magnitude), axis=-1)
    return sign, log_abs


def solve_dense_transformed(
    state: Any,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
    *,
    adjoint: bool,
) -> DenseBackendOutput:
    """Reuse square direct factors for algebraic-transpose or Hilbert-adjoint solves."""
    if isinstance(state, DenseMixedPrecisionLUState):
        return _solve_mixed_precision_lu(
            state,
            rhs,
            plan,
            trans=2 if adjoint else 1,
        )
    if isinstance(state, DenseLUState):
        factor = _flat_batch(state.factor, state.batch_shape)
        pivots = _flat_batch(state.pivots, state.batch_shape)
        rhs_flat = _flat_batch(rhs, state.batch_shape)
        trans = 2 if adjoint else 1
        value = jax.vmap(
            lambda lu, pivot, b: jsp.linalg.lu_solve((lu, pivot), b, trans=trans)
        )(factor, pivots, rhs_flat).reshape(rhs.shape)
        status = _direct_status_from_finite(
            state.matrix_finite, rhs, value, state.singular
        )
        return DenseBackendOutput(
            value=value,
            status=status,
            iterations=jnp.zeros_like(status, dtype=jnp.int32),
            refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
            rank=jnp.where(
                state.singular,
                jnp.asarray(-1, dtype=jnp.int32),
                jnp.asarray(state.factor.shape[-1], dtype=jnp.int32),
            ),
            condition_estimate=jnp.full(state.batch_shape, jnp.nan),
            singular_values=None,
        )
    if isinstance(state, DenseCholeskyState):
        if adjoint:
            return _solve_cholesky(state, rhs)
        factor = _flat_batch(state.factor, state.batch_shape)
        transformed_rhs = state.inverse_square_root_metric[..., :, None] * rhs
        rhs_flat = _flat_batch(transformed_rhs, state.batch_shape)

        def solve_one(cholesky: Array, b: Array) -> Array:
            intermediate = jsp.linalg.solve_triangular(jnp.conj(cholesky), b, lower=True)
            return jsp.linalg.solve_triangular(cholesky.T, intermediate, lower=False)

        transformed_value = jax.vmap(solve_one)(factor, rhs_flat).reshape(rhs.shape)
        value = state.square_root_metric[..., :, None] * transformed_value
        status = _direct_status(
            jnp.swapaxes(state.matrix, -1, -2), rhs, value, state.invalid
        )
        return DenseBackendOutput(
            value=value,
            status=status,
            iterations=jnp.zeros_like(status, dtype=jnp.int32),
            refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
            rank=jnp.where(
                state.invalid,
                jnp.asarray(-1, dtype=jnp.int32),
                jnp.asarray(state.matrix.shape[-1], dtype=jnp.int32),
            ),
            condition_estimate=jnp.full(state.batch_shape, jnp.nan),
            singular_values=None,
        )
    raise TypeError("Transformed direct solves require prepared LU or Cholesky state.")


def _prepare_lu(matrix: Array, batch_shape: tuple[int, ...], /) -> DenseLUState:
    size = matrix.shape[-1]
    count = prod(batch_shape) if batch_shape else 1
    flattened = matrix.reshape((count, size, size))
    factor, pivots = jax.vmap(jsp.linalg.lu_factor)(flattened)
    real_dtype = matrix.real.dtype
    matrix_finite = jnp.all(jnp.isfinite(flattened), axis=(-2, -1))
    if size == 0:
        singular = ~matrix_finite
    else:
        diagonal = jnp.diagonal(factor, axis1=-2, axis2=-1)
        scale = jnp.maximum(
            jnp.max(jnp.abs(flattened), axis=(-2, -1)),
            jnp.asarray(1.0, dtype=real_dtype),
        )
        threshold = (
            jnp.asarray(jnp.finfo(real_dtype).eps, dtype=real_dtype)
            * jnp.asarray(size, dtype=real_dtype)
            * scale
        )
        singular = jnp.any(jnp.abs(diagonal) <= threshold[:, None], axis=-1) | (
            ~matrix_finite
        )
    return DenseLUState(
        matrix=matrix,
        factor=factor.reshape(batch_shape + (size, size)),
        pivots=pivots.reshape(batch_shape + (size,)),
        singular=singular.reshape(batch_shape),
        batch_shape=batch_shape,
        matrix_finite=matrix_finite.reshape(batch_shape),
    )


def _matrix_one_norm(matrix: Array, /) -> Array:
    """Overflow-safe matrix 1-norm ``max_j sum_i |A_ij|`` in real coordinate dtype."""
    real_dtype = matrix.real.dtype
    zero_real = jnp.asarray(0.0, dtype=real_dtype)
    one_real = jnp.asarray(1.0, dtype=real_dtype)
    abs_a = jnp.abs(matrix)
    max_a = jnp.max(abs_a)
    safe_max = jnp.where((max_a > zero_real) & jnp.isfinite(max_a), max_a, one_real)
    scaled_sum = jnp.max(jnp.sum(abs_a / safe_max, axis=-2))
    return jnp.where(max_a == zero_real, zero_real, safe_max * scaled_sum).astype(
        real_dtype
    )


def _unit_phase(vector: Array, /) -> Array:
    """Unit-magnitude phase/sign vector with ``+1`` on exact zeros."""
    real_dtype = vector.real.dtype
    zero_real = jnp.asarray(0.0, dtype=real_dtype)
    one_real = jnp.asarray(1.0, dtype=real_dtype)
    abs_v = jnp.abs(vector)
    positive = abs_v > zero_real
    safe_abs = jnp.where(positive, abs_v, one_real)
    return jnp.where(
        positive,
        vector / safe_abs.astype(vector.dtype),
        jnp.ones_like(vector),
    )


def _column_scaled_norm(values: Array, /) -> Array:
    """Overflow/underflow-safe per-column Euclidean norm along axis ``-2``."""
    values = jax.lax.optimization_barrier(values)
    real = jnp.real(values)
    real_dtype = real.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    if values.shape[-2] == 0:
        return jnp.zeros(values.shape[:-2] + (values.shape[-1],), dtype=real_dtype)
    scale = jnp.max(jnp.abs(real), axis=-2, keepdims=True)
    if jnp.iscomplexobj(values):
        imag = jnp.imag(values)
        scale = jnp.maximum(scale, jnp.max(jnp.abs(imag), axis=-2, keepdims=True))
    scale = jax.lax.stop_gradient(scale)
    divisor = jnp.where((scale == zero) | ~jnp.isfinite(scale), one, scale)
    if jnp.iscomplexobj(values):
        real_norm = real / divisor
        imag_norm = imag / divisor
        normalized_sq = jnp.sum(
            real_norm * real_norm + imag_norm * imag_norm,
            axis=-2,
        )
    else:
        real_norm = real / divisor
        normalized_sq = jnp.sum(real_norm * real_norm, axis=-2)
    normalized_sq = jnp.maximum(normalized_sq, zero)
    is_zero = normalized_sq == zero
    magnitude = jnp.where(
        is_zero,
        zero,
        jnp.sqrt(jnp.where(is_zero, one, normalized_sq)),
    )
    return jnp.squeeze(divisor, axis=-2) * magnitude


def _estimate_lu_condition_1norm(
    factor: Array,
    pivots: Array,
    low_matrix: Array,
) -> Array:
    """Estimate the 1-norm condition number in O(n^2) via Hager-Higham (xLACN2)."""
    factor = jax.lax.stop_gradient(factor)
    low_matrix = jax.lax.stop_gradient(low_matrix)
    n = low_matrix.shape[-1]
    real_dtype = low_matrix.real.dtype
    if n == 0:
        return jnp.asarray(1.0, dtype=real_dtype)
    zero_real = jnp.asarray(0.0, dtype=real_dtype)
    one_real = jnp.asarray(1.0, dtype=real_dtype)
    inf_real = jnp.asarray(jnp.inf, dtype=real_dtype)
    norm_a = _matrix_one_norm(low_matrix)
    diagonal = jnp.diagonal(factor, axis1=-2, axis2=-1)
    has_zero_diag = jnp.any(jnp.abs(diagonal) == zero_real)
    inputs_finite = jnp.all(jnp.isfinite(low_matrix)) & jnp.all(jnp.isfinite(factor))

    x0 = jnp.full((n,), 1.0, dtype=low_matrix.dtype) / jnp.asarray(
        n, dtype=low_matrix.dtype
    )
    v0 = jsp.linalg.lu_solve((factor, pivots), x0, trans=0)
    gamma0 = jnp.sum(jnp.abs(v0)).astype(real_dtype)
    best_gamma = jnp.where(jnp.isfinite(gamma0), gamma0, inf_real)

    if n > 1:
        basis_indices = jnp.arange(n, dtype=jnp.int32)
        xi0 = _unit_phase(v0)
        z0 = jsp.linalg.lu_solve((factor, pivots), xi0, trans=2)
        j0 = jnp.argmax(jnp.abs(z0)).astype(jnp.int32)
        visited0 = basis_indices == j0
        done0 = ~jnp.isfinite(gamma0)

        def do_step(state: _ConditionCarry) -> _ConditionCarry:
            j_curr, curr_best, visited, xi_prev, _ = state
            x = (basis_indices == j_curr).astype(low_matrix.dtype)
            v = jsp.linalg.lu_solve((factor, pivots), x, trans=0)
            gamma = jnp.sum(jnp.abs(v)).astype(real_dtype)
            gamma_finite = jnp.isfinite(gamma)
            improved = gamma_finite & (gamma > curr_best)
            next_best = jnp.where(
                gamma_finite,
                jnp.maximum(curr_best, gamma),
                inf_real,
            )
            xi = _unit_phase(v)
            same_xi = jnp.all(xi == xi_prev)
            z = jsp.linalg.lu_solve((factor, pivots), xi, trans=2)
            abs_z = jnp.abs(z)
            j_next = jnp.argmax(abs_z).astype(jnp.int32)
            z_max = abs_z[j_next]
            z_curr = abs_z[j_curr]
            converged = (
                (~improved)
                | same_xi
                | (~jnp.isfinite(z_max))
                | (z_max <= z_curr)
                | visited[j_next]
            )
            next_visited = visited | (basis_indices == j_next)
            return j_next, next_best, next_visited, xi, converged

        def step(_: Array, carry: _ConditionCarry) -> _ConditionCarry:
            return jax.lax.cond(carry[4], lambda s: s, do_step, carry)

        _, best_gamma, _, _, _ = jax.lax.fori_loop(
            0, 4, step, (j0, best_gamma, visited0, xi0, done0)
        )

        # Stage-2 alternating-sign probe (Higham 1988 Algorithm 4.1 / xLACN2).
        even_mask = (basis_indices % jnp.asarray(2, dtype=jnp.int32)) == jnp.asarray(
            0, dtype=jnp.int32
        )
        signs = jnp.where(even_mask, one_real, -one_real)
        indices_real = jnp.arange(n, dtype=real_dtype)
        x_alt = (
            signs * (one_real + indices_real / jnp.asarray(n - 1, dtype=real_dtype))
        ).astype(low_matrix.dtype)
        v_alt = jsp.linalg.lu_solve((factor, pivots), x_alt, trans=0)
        alt_scale = jnp.asarray(2.0, dtype=real_dtype) / jnp.asarray(
            3 * n, dtype=real_dtype
        )
        gamma_alt = jnp.sum(jnp.abs(v_alt)).astype(real_dtype) * alt_scale
        best_gamma = jnp.where(
            jnp.isfinite(gamma_alt),
            jnp.maximum(best_gamma, gamma_alt),
            inf_real,
        )

    estimate = norm_a * best_gamma
    invalid = (
        (~inputs_finite)
        | has_zero_diag
        | (norm_a <= zero_real)
        | (~jnp.isfinite(estimate))
    )
    return jnp.where(invalid, inf_real, estimate)


def _prepare_mixed_precision_lu(
    matrix: Array,
    batch_shape: tuple[int, ...],
    plan: LinearSolvePlan,
    /,
) -> DenseMixedPrecisionLUState:
    precision = plan.policy.precision
    if precision is None or precision.factorization_dtype is None:
        raise ValueError("Mixed-precision LU requires a factorization dtype.")
    factorization_dtype = jnp.dtype(precision.factorization_dtype)
    factorization_real_dtype = jnp.dtype(jnp.finfo(factorization_dtype).dtype)
    automatic_limit = 0.1 / float(jnp.finfo(factorization_real_dtype).eps)
    condition_limit = (
        automatic_limit
        if precision.condition_limit is None
        else min(automatic_limit, precision.condition_limit)
    )

    size = matrix.shape[-1]
    count = prod(batch_shape) if batch_shape else 1
    flattened_high = matrix.reshape((count, size, size))
    low_flat_vec, shift_vec = power_of_two_scale_columns(
        flattened_high.reshape((count, size * size, 1)),
        target_dtype=factorization_dtype,
    )
    flattened = low_flat_vec.reshape((count, size, size))
    matrix_shift = shift_vec[..., 0].reshape(batch_shape)
    factor, pivots = jax.vmap(jsp.linalg.lu_factor)(flattened)
    low_real_dtype = flattened.real.dtype
    low_nonfinite = jnp.any(~jnp.isfinite(flattened), axis=(-2, -1))
    if size == 0:
        singular = low_nonfinite
    else:
        diagonal = jnp.diagonal(factor, axis1=-2, axis2=-1)
        scale = jnp.maximum(
            jnp.max(jnp.abs(flattened), axis=(-2, -1)),
            jnp.asarray(1.0, dtype=low_real_dtype),
        )
        threshold = (
            jnp.asarray(jnp.finfo(low_real_dtype).eps, dtype=low_real_dtype)
            * jnp.asarray(size, dtype=low_real_dtype)
            * scale
        )
        singular = jnp.any(jnp.abs(diagonal) <= threshold[:, None], axis=-1) | (
            low_nonfinite
        )

    raw_condition = jax.vmap(_estimate_lu_condition_1norm)(factor, pivots, flattened)
    inf_low = jnp.asarray(jnp.inf, dtype=low_real_dtype)
    condition = jnp.where(singular, inf_low, raw_condition).astype(matrix.real.dtype)
    condition = condition.reshape(batch_shape)
    matrix_nonfinite = jnp.any(~jnp.isfinite(matrix), axis=(-2, -1))
    condition = jnp.where(
        matrix_nonfinite,
        jnp.asarray(jnp.inf, dtype=matrix.real.dtype),
        condition,
    )
    unsafe = jnp.any(
        ~jnp.isfinite(condition)
        | (condition > jnp.asarray(condition_limit, dtype=condition.dtype))
    )
    rejection = (
        "Mixed-precision LU capability rejected before low-precision "
        "factorization use: condition estimate exceeds safe limit "
        f"{condition_limit:.6g}."
    )
    if isinstance(unsafe, jax_core.Tracer):
        matrix = eqx.error_if(matrix, unsafe, rejection)
        factor = eqx.error_if(factor, unsafe, rejection)
    elif bool(unsafe):
        raise LinearCapabilityError(rejection)

    return DenseMixedPrecisionLUState(
        matrix=matrix,
        factor=factor.reshape(batch_shape + (size, size)),
        pivots=pivots.reshape(batch_shape + (size,)),
        matrix_shift=matrix_shift,
        singular=singular.reshape(batch_shape),
        condition_estimate=condition,
        condition_limit=condition_limit,
        maximum_refinement_steps=precision.maximum_refinement_steps,
        batch_shape=batch_shape,
    )


def _prepare_cholesky(
    matrix: Array,
    space: AbstractVectorSpace,
    batch_shape: tuple[int, ...],
    /,
) -> DenseCholeskyState:
    metric = _metric_diagonal(space)
    square_root_metric = jnp.sqrt(metric)
    inverse_square_root_metric = jax.lax.rsqrt(metric)
    transformed = (
        square_root_metric[..., :, None]
        * matrix
        * inverse_square_root_metric[..., None, :]
    )
    factor = jnp.linalg.cholesky(transformed)
    diagonal = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
    invalid = jnp.any(~jnp.isfinite(factor), axis=(-2, -1)) | jnp.any(
        diagonal <= 0.0, axis=-1
    )
    return DenseCholeskyState(
        matrix=matrix,
        factor=factor,
        square_root_metric=square_root_metric,
        inverse_square_root_metric=inverse_square_root_metric,
        invalid=invalid,
        batch_shape=batch_shape,
    )


def _metric_diagonal(space: AbstractVectorSpace, /) -> Array:
    if isinstance(space, (AxisArraySpace, TensorProductSpace)):
        return _metric_diagonal(space.delegate)
    if isinstance(space, (ArraySpace, PyTreeSpace)):
        pairing = space.pairing
        if isinstance(pairing, (EuclideanPairing, DiagonalPairing)):
            dtype = jnp.result_type(
                *[spec.dtype for spec in jax.tree.leaves(space.structure())]
            )
            coordinates = jnp.ones((space.size,), dtype=dtype)
            vector = space.unflatten(coordinates)
            return jnp.real(space.flatten(space.riesz(vector)))
        raise TypeError(
            "Linear solve backends currently require Euclidean or diagonal pairings."
        )
    if isinstance(space, BlockSpace):
        return jnp.concatenate(tuple(_metric_diagonal(block) for block in space.spaces))
    if isinstance(space, DualSpace):
        return 1.0 / _metric_diagonal(space.primal)
    raise TypeError("Linear solve backends do not support this vector-space pairing.")


def _least_squares_design(
    problem: AbstractLinearProblem,
    matrix: Array,
    plan: LinearSolvePlan,
    /,
) -> tuple[Array, Array | None, Array | None, Array | None]:
    method = plan.policy.method
    if (
        isinstance(problem, MinimumNormProblem)
        and isinstance(method, DenseSVD)
        and method.damping > 0.0
    ):
        raise ValueError("DenseSVD damping is defined only for least-squares problems.")
    batch_shape = problem.operator.batch_shape
    target_size = problem.operator.target.size
    target_metric = _metric_diagonal(problem.operator.target)
    target_metric = jnp.broadcast_to(target_metric, batch_shape + (target_size,))
    if isinstance(problem, LeastSquaresProblem) and problem.weights is not None:
        if not isinstance(problem.operator.target, ArraySpace):
            raise TypeError("Explicit weights currently require ArraySpace targets.")
        weights = jnp.asarray(problem.weights, dtype=matrix.real.dtype)
        event_shape = problem.operator.target.shape
        if weights.shape == event_shape:
            weights = jnp.broadcast_to(weights, batch_shape + event_shape)
        expected = batch_shape + event_shape
        if weights.shape != expected:
            raise ValueError(f"weights must have shape {event_shape} or {expected}.")
        target_metric = target_metric * weights.reshape(batch_shape + (target_size,))
    square_root_weights = jnp.sqrt(target_metric)

    source_inverse_square_root = None
    if isinstance(method, DenseSVD):
        source_metric = _metric_diagonal(problem.operator.source)
        source_inverse_square_root = jax.lax.rsqrt(source_metric)
    # Metric factors are real: cast them to the operator dtype and give them the
    # operator rank so strict promotion never mixes ranks or dtype kinds.
    design = square_root_weights.astype(matrix.dtype)[..., :, None] * matrix
    if source_inverse_square_root is not None:
        column = source_inverse_square_root.astype(matrix.dtype)[..., None, :]
        column = column.reshape((1,) * (matrix.ndim - column.ndim) + column.shape)
        design = design * column

    if isinstance(problem, MinimumNormProblem):
        return design, square_root_weights, source_inverse_square_root, None
    if not isinstance(problem, LeastSquaresProblem):
        raise TypeError("Dense rectangular methods require a least-squares problem.")

    rank_design = design
    if problem.regularizer is not None:
        regularizer = materialize(problem.regularizer, plan.policy.materialization)
        regularizer_metric = _metric_diagonal(problem.regularizer.target)
        regularizer = (
            jnp.sqrt(regularizer_metric).astype(regularizer.dtype)[..., :, None]
            * regularizer
        )
        if source_inverse_square_root is not None:
            column = source_inverse_square_root.astype(regularizer.dtype)[..., None, :]
            column = column.reshape(
                (1,) * (regularizer.ndim - column.ndim) + column.shape
            )
            regularizer = regularizer * column
        design = jnp.concatenate((design, regularizer), axis=-2)
    rank_cutoff_requested = (
        plan.policy.rank.relative_cutoff is not None
        or plan.policy.rank.absolute_cutoff is not None
    )
    return (
        design,
        square_root_weights,
        source_inverse_square_root,
        rank_design
        if problem.regularizer is not None and rank_cutoff_requested
        else None,
    )


def _rank_data(
    singular_values: Array,
    rows: int,
    columns: int,
    plan: LinearSolvePlan,
    /,
) -> tuple[Array, Array, Array]:
    data = numerical_rank_data(
        singular_values,
        rows,
        columns,
        plan.policy.rank,
    )
    return data.retained, data.rank, data.condition_estimate


def _prepare_qr(
    original_matrix: Array,
    design: Array,
    square_root_weights: Array | None,
    source_inverse_square_root: Array | None,
    batch_shape: tuple[int, ...],
    target_size: int,
    plan: LinearSolvePlan,
    /,
) -> DenseQRState:
    if source_inverse_square_root is not None:
        raise ValueError("Dense QR does not implement minimum-norm semantics.")
    rows, columns = (size for size in design.shape[-2:])
    if rows < columns:
        raise ValueError("Dense QR requires at least as many rows as columns.")
    q, r = jnp.linalg.qr(design, mode="reduced")
    singular_values = jnp.linalg.svd(r, compute_uv=False)
    retained, rank, condition = _rank_data(singular_values, rows, columns, plan)
    del retained
    return DenseQRState(
        original_matrix=original_matrix,
        design=design,
        q=q,
        r=r,
        square_root_weights=square_root_weights,
        rank=rank,
        condition_estimate=condition,
        batch_shape=batch_shape,
        target_size=target_size,
    )


def _prepare_svd(
    original_matrix: Array,
    design: Array,
    square_root_weights: Array | None,
    source_inverse_square_root: Array | None,
    batch_shape: tuple[int, ...],
    target_size: int,
    rank_design: Array | None,
    hermitian: bool,
    plan: LinearSolvePlan,
    /,
) -> DenseSVDState:
    factor_design = design
    source_projection = None
    if rank_design is None:
        factors = factor_pseudoinverse(
            factor_design,
            plan.policy.rank,
            hermitian=hermitian,
        )
        u = factors.left_vectors
        singular_values = factors.singular_values
        vh = factors.right_adjoint
        retained = factors.retained
        rank = factors.rank
        condition = factors.condition_estimate
        reported_singular_values = singular_values
    else:
        _, reported_singular_values, rank_vh = economy_svd(rank_design)
        rank_rows, rank_columns = (size for size in rank_design.shape[-2:])
        rank_retained, rank, condition = _rank_data(
            reported_singular_values,
            rank_rows,
            rank_columns,
            plan,
        )
        source_projection = (
            jnp.conj(jnp.swapaxes(rank_vh, -1, -2))
            * rank_retained.astype(rank_vh.dtype)[..., None, :]
        )
        factor_design = jnp.matmul(
            design, source_projection, precision=jax.lax.Precision.HIGHEST
        )
        u, singular_values, vh = economy_svd(factor_design)
        factor_rows, factor_columns = (size for size in factor_design.shape[-2:])
        retained, _, _ = _rank_data(
            singular_values,
            factor_rows,
            factor_columns,
            plan,
        )
    return DenseSVDState(
        original_matrix=original_matrix,
        design=design,
        u=u,
        singular_values=singular_values,
        vh=vh,
        reported_singular_values=reported_singular_values,
        square_root_weights=square_root_weights,
        source_inverse_square_root=source_inverse_square_root,
        source_projection=source_projection,
        hermitian=hermitian,
        retained=retained,
        rank=rank,
        condition_estimate=condition,
        batch_shape=batch_shape,
        target_size=target_size,
    )


def _flat_batch(value: Array, batch_shape: tuple[int, ...], /) -> Array:
    count = prod(batch_shape) if batch_shape else 1
    return value.reshape((count,) + value.shape[len(batch_shape) :])


def _solve_lu(state: DenseLUState, rhs: Array, /) -> DenseBackendOutput:
    factor = _flat_batch(state.factor, state.batch_shape)
    pivots = _flat_batch(state.pivots, state.batch_shape)
    rhs_flat = _flat_batch(rhs, state.batch_shape)
    value = jax.vmap(lambda lu, pivot, b: jsp.linalg.lu_solve((lu, pivot), b))(
        factor, pivots, rhs_flat
    )
    value = value.reshape(rhs.shape)
    status = _direct_status_from_finite(state.matrix_finite, rhs, value, state.singular)
    return DenseBackendOutput(
        value=value,
        status=status,
        iterations=jnp.zeros_like(status, dtype=jnp.int32),
        refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
        rank=jnp.where(
            state.singular,
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(state.factor.shape[-1], dtype=jnp.int32),
        ),
        condition_estimate=jnp.full(state.batch_shape, jnp.nan),
        singular_values=None,
    )


def _solve_mixed_precision_lu(
    state: DenseMixedPrecisionLUState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
    *,
    trans: int = 0,
) -> DenseBackendOutput:
    factor = _flat_batch(state.factor, state.batch_shape)
    pivots = _flat_batch(state.pivots, state.batch_shape)

    def solve_low(value: Array) -> Array:
        scaled, shifts = power_of_two_scale_columns(
            value,
            target_dtype=state.factor.dtype,
        )
        flattened = _flat_batch(scaled, state.batch_shape)
        solved = jax.vmap(
            lambda lu, pivot, b: jsp.linalg.lu_solve(
                (lu, pivot),
                b,
                trans=trans,
            )
        )(factor, pivots, flattened)
        return power_of_two_unscale_columns(
            solved.reshape(value.shape),
            shifts - state.matrix_shift[..., None],
            output_dtype=rhs.dtype,
        )

    matrix = (
        jnp.conj(jnp.swapaxes(state.matrix, -1, -2))
        if trans == 2
        else jnp.swapaxes(state.matrix, -1, -2)
        if trans == 1
        else state.matrix
    )
    value = solve_low(rhs)
    residual = rhs - jnp.matmul(matrix, value)
    residual_norm = _column_scaled_norm(residual)
    rhs_norm = _column_scaled_norm(rhs)
    relative = max(
        plan.policy.tolerance.relative,
        10.0 * float(jnp.finfo(rhs.real.dtype).eps) * float(matrix.shape[-1]),
    )
    threshold = (
        jnp.asarray(plan.policy.tolerance.absolute, dtype=rhs_norm.dtype)
        + jnp.asarray(relative, dtype=rhs_norm.dtype) * rhs_norm
    )
    active = (
        (residual_norm > threshold)
        & jnp.isfinite(residual_norm)
        & ~state.singular[..., None]
    )
    refinement_steps = jnp.zeros_like(residual_norm, dtype=jnp.int32)

    def refine(_: Array, carry: _RefinementCarry) -> _RefinementCarry:
        current, current_residual, current_norm, refining, counts = carry
        correction_rhs = jnp.where(
            refining[..., None, :],
            current_residual,
            jnp.zeros_like(current_residual),
        )
        candidate = current + solve_low(correction_rhs)
        candidate_residual = rhs - jnp.matmul(matrix, candidate)
        candidate_norm = _column_scaled_norm(candidate_residual)
        accepted = (
            refining & jnp.isfinite(candidate_norm) & (candidate_norm < current_norm)
        )
        accepted_columns = accepted[..., None, :]
        next_value = jnp.where(accepted_columns, candidate, current)
        next_residual = jnp.where(
            accepted_columns,
            candidate_residual,
            current_residual,
        )
        next_norm = jnp.where(accepted, candidate_norm, current_norm)
        next_counts = counts + refining.astype(jnp.int32)
        next_refining = accepted & (next_norm > threshold)
        return (
            next_value,
            next_residual,
            next_norm,
            next_refining,
            next_counts,
        )

    value, _, _, _, refinement_steps = jax.lax.fori_loop(
        0,
        state.maximum_refinement_steps,
        refine,
        (value, residual, residual_norm, active, refinement_steps),
    )
    status = _direct_status(matrix, rhs, value, state.singular)
    return DenseBackendOutput(
        value=value,
        status=status,
        iterations=jnp.zeros_like(status, dtype=jnp.int32),
        refinement_steps=refinement_steps,
        rank=jnp.where(
            state.singular,
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(state.matrix.shape[-1], dtype=jnp.int32),
        ),
        condition_estimate=state.condition_estimate,
        singular_values=None,
    )


def _solve_cholesky(state: DenseCholeskyState, rhs: Array, /) -> DenseBackendOutput:
    factor = _flat_batch(state.factor, state.batch_shape)
    transformed_rhs = state.square_root_metric[..., :, None] * rhs
    rhs_flat = _flat_batch(transformed_rhs, state.batch_shape)

    def solve_one(cholesky: Array, b: Array) -> Array:
        intermediate = jsp.linalg.solve_triangular(cholesky, b, lower=True)
        return jsp.linalg.solve_triangular(
            jnp.conj(cholesky.T), intermediate, lower=False
        )

    transformed_value = jax.vmap(solve_one)(factor, rhs_flat).reshape(rhs.shape)
    value = state.inverse_square_root_metric[..., :, None] * transformed_value
    status = _direct_status(state.matrix, rhs, value, state.invalid)
    diagonal = jnp.real(jnp.diagonal(state.factor, axis1=-2, axis2=-1))
    condition = (jnp.max(diagonal, axis=-1) / jnp.min(diagonal, axis=-1)) ** 2
    return DenseBackendOutput(
        value=value,
        status=status,
        iterations=jnp.zeros_like(status, dtype=jnp.int32),
        refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
        rank=jnp.where(
            state.invalid,
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(state.matrix.shape[-1], dtype=jnp.int32),
        ),
        condition_estimate=condition,
        singular_values=None,
    )


def _transformed_rhs(
    state: DenseQRState | DenseSVDState,
    rhs: Array,
    /,
) -> Array:
    target = rhs[..., : state.target_size, :]
    if state.square_root_weights is not None:
        target = state.square_root_weights.astype(target.dtype)[..., :, None] * target
    extra_rows = state.design.shape[-2] - state.target_size
    if extra_rows:
        zeros = jnp.zeros(rhs.shape[:-2] + (extra_rows, rhs.shape[-1]), dtype=rhs.dtype)
        target = jnp.concatenate((target, zeros), axis=-2)
    return target


def _solve_qr(
    state: DenseQRState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
) -> DenseBackendOutput:
    transformed = _transformed_rhs(state, rhs)
    projected = jnp.matmul(jnp.conj(jnp.swapaxes(state.q, -1, -2)), transformed)
    r = _flat_batch(state.r, state.batch_shape)
    projected_flat = _flat_batch(projected, state.batch_shape)
    value = jax.vmap(
        lambda factor, b: jsp.linalg.solve_triangular(factor, b, lower=False)
    )(r, projected_flat)
    output_shape = state.batch_shape + (state.r.shape[-1], rhs.shape[-1])
    value = value.reshape(output_shape)
    rank_deficient = state.rank < state.r.shape[-1]
    status = _rectangular_status(
        state.design,
        transformed,
        value,
        rank_deficient,
        True,
    )
    return DenseBackendOutput(
        value=value,
        status=status,
        iterations=jnp.zeros_like(status, dtype=jnp.int32),
        refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
        rank=state.rank,
        condition_estimate=state.condition_estimate,
        singular_values=None,
    )


def _solve_svd(
    state: DenseSVDState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
) -> DenseBackendOutput:
    transformed = _transformed_rhs(state, rhs)
    projected = jnp.matmul(jnp.conj(jnp.swapaxes(state.u, -1, -2)), transformed)
    safe_singular_values = jnp.where(
        state.retained,
        state.singular_values,
        jnp.ones_like(state.singular_values),
    )
    method = plan.policy.method
    damping = method.damping if isinstance(method, DenseSVD) else 0.0
    if damping == 0.0:
        filter_factors = jnp.where(
            state.retained,
            1.0 / safe_singular_values,
            0.0,
        )
    else:
        squared_damping = jnp.asarray(
            damping**2,
            dtype=state.singular_values.dtype,
        )
        filter_factors = jnp.where(
            state.retained,
            state.singular_values / (state.singular_values**2 + squared_damping),
            0.0,
        )
    scaled = filter_factors.astype(projected.dtype)[..., :, None] * projected
    value = jnp.matmul(jnp.conj(jnp.swapaxes(state.vh, -1, -2)), scaled)
    if state.source_projection is not None:
        value = jnp.matmul(state.source_projection, value)
    design_value = value
    if state.source_inverse_square_root is not None:
        value = state.source_inverse_square_root.astype(value.dtype)[..., :, None] * value
    required_rank = min(state.original_matrix.shape[-2], state.original_matrix.shape[-1])
    rank_deficient = state.rank < required_rank
    status = _rectangular_status(
        state.design,
        transformed,
        design_value,
        rank_deficient,
        plan.policy.rank.require_full_rank,
    )
    return DenseBackendOutput(
        value=value,
        status=status,
        iterations=jnp.zeros_like(status, dtype=jnp.int32),
        refinement_steps=jnp.zeros_like(status, dtype=jnp.int32),
        rank=state.rank,
        condition_estimate=state.condition_estimate,
        singular_values=state.reported_singular_values,
    )


def _direct_status_from_finite(
    matrix_finite: Array,
    rhs: Array,
    value: Array,
    singular: Array,
    /,
) -> Array:
    rhs_finite = jnp.all(jnp.isfinite(rhs), axis=-2)
    output_finite = jnp.all(jnp.isfinite(value), axis=-2)
    status = jnp.zeros(rhs_finite.shape, dtype=jnp.int32)
    status = jnp.where(
        ~matrix_finite[..., None] | ~rhs_finite,
        int(LinearSolveStatus.NONFINITE_INPUT),
        status,
    )
    status = jnp.where(
        (status == 0) & singular[..., None],
        int(LinearSolveStatus.SINGULAR),
        status,
    )
    return jnp.where(
        (status == 0) & ~output_finite,
        int(LinearSolveStatus.NONFINITE_OUTPUT),
        status,
    )


def _direct_status(matrix: Array, rhs: Array, value: Array, singular: Array, /) -> Array:
    matrix_finite = jnp.all(jnp.isfinite(matrix), axis=(-2, -1))
    return _direct_status_from_finite(matrix_finite, rhs, value, singular)


def _rectangular_status(
    design: Array,
    rhs: Array,
    value: Array,
    rank_deficient: Array,
    require_full_rank: bool,
    /,
) -> Array:
    rhs_finite = jnp.all(jnp.isfinite(rhs), axis=-2)
    design_finite = jnp.all(jnp.isfinite(design), axis=(-2, -1))
    output_finite = jnp.all(jnp.isfinite(value), axis=-2)
    status = jnp.zeros(rhs_finite.shape, dtype=jnp.int32)
    status = jnp.where(
        ~design_finite[..., None] | ~rhs_finite,
        int(LinearSolveStatus.NONFINITE_INPUT),
        status,
    )
    if require_full_rank:
        status = jnp.where(
            (status == 0) & rank_deficient[..., None],
            int(LinearSolveStatus.RANK_DEFICIENT),
            status,
        )
    return jnp.where(
        (status == 0) & ~output_finite,
        int(LinearSolveStatus.NONFINITE_OUTPUT),
        status,
    )


__all__ = [
    "DenseBackendOutput",
    "DenseMixedPrecisionLUState",
    "prepare_dense",
    "solve_dense",
    "solve_dense_transformed",
]
