#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Matrix-free spectral filter primitives and composable filter operators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, assert_never, final, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._model import register_artifact_value
from .._tree_math import tree_all, tree_scale, tree_subtract
from ..typing import parse
from ._exponential_taylor import (
    prepare_taylor_exponential_action,
    TaylorExponentialPolicy,
)
from ._matrix_function_contracts import (
    MatrixFunctionDiagnostics,
    MatrixFunctionProvenance,
    MatrixFunctionResult,
    MatrixFunctionStatus,
)
from ._matrix_functions import (
    _finalize_matrix_function_result,
    _operator_numerical_fingerprint,
    _unflatten_promoted,
    matrix_exponential_action,
    MatrixFunctionPolicy,
    TransformDiagonalRepresentation,
)
from ._operators import (
    _generic_adjoint,
    _id,
    _materialize_by_basis,
    _validate_action_dtype,
    AbstractLinearOperator,
    adjoint,
    transpose,
)
from ._policies import DifferentiationPolicy
from ._properties import (
    LinearCapabilityError,
    OperatorCapabilities,
    OperatorProperties,
)
from ._rational_functions import (
    PartialFractionRationalFunction,
    PreparedRationalFunctionAction,
    rational_function_action,
    RationalFunctionPolicy,
    RationalFunctionResult,
    refresh_rational_function_action,
)
from ._spaces import _coordinate_dtype
from .krylov import (
    KrylovBreakdownStatus,
    KrylovProjectionMethod,
    KrylovProjectionPolicy,
    prepare_krylov_projection,
)


SpectralFilterKind: TypeAlias = Literal[
    "chebyshev",
    "rational",
    "heat",
    "monomial",
    "modal",
]

_HEAT_FAILURE_MESSAGE = (
    "Heat spectral filter action did not satisfy its numerical contract; "
    "call heat_filter_action directly to inspect status-mode diagnostics."
)
_RATIONAL_FAILURE_MESSAGE = (
    "Rational spectral filter action did not satisfy its solve contract; "
    "call rational_filter_action directly to inspect status-mode diagnostics."
)


class _PreparedFilterState(NamedTuple):
    coefficients: Array | None
    scales: Array | None
    rational_function: PartialFractionRationalFunction | None
    spectral: TransformDiagonalRepresentation | None
    spectral_bounds: tuple[float, float] | None
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None
    rational_policy: RationalFunctionPolicy | None
    real_parameters: bool
    complete_representation: bool
    id_payload: dict[str, Any]


def _validate_endomorphism(operator: object, context: str, /) -> AbstractLinearOperator:
    if not isinstance(operator, AbstractLinearOperator):
        raise TypeError(f"{context} requires an AbstractLinearOperator.")
    if operator.batch_shape or not operator.source.compatible(operator.target):
        raise ValueError(f"{context} requires an unbatched endomorphism.")
    return operator


def _validate_spectral_bounds(
    spectral_bounds: tuple[float, float],
    /,
) -> tuple[float, float]:
    if isinstance(spectral_bounds, (str, bytes)) or not isinstance(
        spectral_bounds, Sequence
    ):
        raise TypeError("spectral_bounds must be a two-element tuple of finite floats.")
    values = tuple(spectral_bounds)
    if len(values) != 2:
        raise ValueError("spectral_bounds must contain exactly two bounds (low, high).")
    low_raw, high_raw = values
    for bound in (low_raw, high_raw):
        if isinstance(bound, bool) or not isinstance(
            bound, (int, float, np.integer, np.floating)
        ):
            raise TypeError("spectral_bounds entries must be real numbers.")
    low = float(low_raw)
    high = float(high_raw)
    if not np.isfinite(low) or not np.isfinite(high) or not high > low:
        raise ValueError(
            "spectral_bounds must contain two finite real floats with high > low."
        )
    return (low, high)


def _validate_1d_numeric(
    value: ArrayLike,
    name: str,
    /,
    *,
    real_only: bool = False,
) -> Array:
    if callable(value) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a numeric 1D array.")
    array = jnp.asarray(value)
    if not jnp.issubdtype(array.dtype, jnp.number) or jnp.issubdtype(
        array.dtype, jnp.bool_
    ):
        raise TypeError(f"{name} must contain real or complex numbers.")
    if real_only and jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{name} must contain real numbers.")
    if array.ndim != 1 or array.size < 1:
        raise ValueError(f"{name} must be a nonempty 1D array.")
    return array


def _is_host_array_like(value: object, /) -> bool:
    return not isinstance(value, jax.Array) and not any(
        isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(value)
    )


def _validate_host_nonnegative_scales(
    scales: ArrayLike,
    real_dtype: np.dtype[Any],
    /,
) -> Array:
    if callable(scales) or isinstance(scales, (str, bytes)):
        raise TypeError("scales must be a numeric 1D array.")
    host_scales = np.asarray(scales)
    if not np.issubdtype(host_scales.dtype, np.number) or np.issubdtype(
        host_scales.dtype, np.bool_
    ):
        raise TypeError("scales must contain real or complex numbers.")
    if np.issubdtype(host_scales.dtype, np.complexfloating):
        raise TypeError("scales must contain real numbers.")
    if host_scales.ndim != 1 or host_scales.size < 1:
        raise ValueError("scales must be a nonempty 1D array.")
    if not bool(np.all(np.isfinite(host_scales) & (host_scales >= 0))):
        raise ValueError("Heat filter scales must be finite and non-negative.")
    scales_ = jnp.asarray(host_scales)
    if not jnp.issubdtype(scales_.dtype, jnp.floating):
        scales_ = scales_.astype(real_dtype)
    return scales_


def _validate_nonnegative_scales(
    scales: ArrayLike,
    real_dtype: np.dtype[Any],
    /,
    *,
    allow_host_check: bool = False,
) -> Array:
    if _is_host_array_like(scales):
        return _validate_host_nonnegative_scales(scales, real_dtype)
    scales_ = _validate_1d_numeric(scales, "scales", real_only=True)
    if not jnp.issubdtype(scales_.dtype, jnp.floating):
        scales_ = scales_.astype(real_dtype)
    invalid = jnp.any(~jnp.isfinite(scales_) | (scales_ < 0))
    if allow_host_check and not isinstance(invalid, jax_core.Tracer):
        if bool(invalid):
            raise ValueError("Heat filter scales must be finite and non-negative.")
        return scales_
    return eqx.error_if(
        scales_,
        invalid,
        "Heat filter scales must be finite and non-negative.",
    )


def _canonicalize_inexact(
    array: Array,
    operator: AbstractLinearOperator,
    /,
) -> Array:
    if jnp.issubdtype(array.dtype, jnp.inexact):
        return array
    real_dtype = np.empty((), dtype=_coordinate_dtype(operator.source)).real.dtype
    return array.astype(real_dtype)


def _stop_inexact_gradients[T](tree: T, /) -> T:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _guard_action_success(
    value: PyTree[Array],
    successful: Array,
    message: str,
    /,
) -> PyTree[Array]:
    failed = ~jnp.all(successful)
    return jax.tree.map(
        lambda leaf: eqx.error_if(leaf, failed, message) if eqx.is_array(leaf) else leaf,
        value,
    )


def _heat_action_successful(results: tuple[MatrixFunctionResult, ...], /) -> Array:
    return jnp.all(jnp.stack(tuple(jnp.all(result.successful) for result in results)))


def _validate_spectral_operator(
    spectral: TransformDiagonalRepresentation,
    operator: AbstractLinearOperator,
    /,
) -> None:
    if spectral.operator is operator:
        return
    if spectral.operator.operator_id != operator.operator_id:
        raise ValueError("Spectral representation operator does not match.")
    leaves = jax.tree.leaves(operator)
    if any(isinstance(leaf, jax_core.Tracer) for leaf in leaves):
        return
    if spectral.operator_fingerprint != _operator_numerical_fingerprint(operator):
        raise ValueError(
            "Spectral representation numerical operator state does not match."
        )


def _promoted_dtype(*dtypes: Any) -> np.dtype[Any]:
    return np.dtype(
        jax.dtypes.canonicalize_dtype(np.result_type(*(np.dtype(d) for d in dtypes)))
    )


def _tree_scale_promoted(vector: PyTree[Array], scalar: Array, /) -> PyTree[Array]:
    def scale_leaf(leaf: Array) -> Array:
        dtype = _promoted_dtype(leaf.dtype, scalar.dtype)
        return scalar.astype(dtype) * leaf.astype(dtype)

    return jax.tree.map(scale_leaf, vector)


def _tree_add_scaled_promoted(
    accum: PyTree[Array],
    term: PyTree[Array],
    scalar: Array,
    /,
) -> PyTree[Array]:
    def add_scaled_leaf(acc_leaf: Array, term_leaf: Array) -> Array:
        dtype = _promoted_dtype(acc_leaf.dtype, term_leaf.dtype, scalar.dtype)
        return acc_leaf.astype(dtype) + scalar.astype(dtype) * term_leaf.astype(dtype)

    return jax.tree.map(add_scaled_leaf, accum, term)


def _combine_complex(real_part: Array, imag_part: Array, target_dtype: Any, /) -> Array:
    if jnp.issubdtype(real_part.dtype, jnp.complexfloating) or jnp.issubdtype(
        imag_part.dtype, jnp.complexfloating
    ):
        dtype = _promoted_dtype(real_part.dtype, imag_part.dtype, target_dtype)
        unit = jnp.asarray(1j, dtype=dtype)
        return real_part.astype(dtype) + unit * imag_part.astype(dtype)
    dtype = _promoted_dtype(real_part.dtype, imag_part.dtype, target_dtype)
    real_dtype = jnp.finfo(dtype).dtype
    return jax.lax.complex(real_part.astype(real_dtype), imag_part.astype(real_dtype))


def _analyze_coordinates(
    spectral: TransformDiagonalRepresentation,
    coordinates: Array,
    /,
) -> Array:
    physical_dtype = spectral.transform.physical_space.dtype
    if jnp.issubdtype(coordinates.dtype, jnp.complexfloating) and not jnp.issubdtype(
        physical_dtype, jnp.complexfloating
    ):
        real_part = spectral.analyze_coordinates(
            jnp.real(coordinates).astype(physical_dtype)
        )
        imag_part = spectral.analyze_coordinates(
            jnp.imag(coordinates).astype(physical_dtype)
        )
        return _combine_complex(real_part, imag_part, coordinates.dtype)
    return spectral.analyze_coordinates(coordinates.astype(physical_dtype))


def _synthesize_coordinates(
    spectral: TransformDiagonalRepresentation,
    coefficients: Array,
    /,
) -> Array:
    modal_dtype = spectral.transform.modal_space.dtype
    if jnp.issubdtype(coefficients.dtype, jnp.complexfloating) and not jnp.issubdtype(
        modal_dtype, jnp.complexfloating
    ):
        real_part = spectral.synthesize_coordinates(
            jnp.real(coefficients).astype(modal_dtype)
        )
        imag_part = spectral.synthesize_coordinates(
            jnp.imag(coefficients).astype(modal_dtype)
        )
        return _combine_complex(real_part, imag_part, coefficients.dtype)
    return spectral.synthesize_coordinates(coefficients.astype(modal_dtype))


def _apply_modal_differentiation_policy(
    operator: AbstractLinearOperator,
    spectral: TransformDiagonalRepresentation,
    vector: PyTree[Array],
    scales: Array,
    weights: Array,
    policy: MatrixFunctionPolicy,
    /,
) -> tuple[
    AbstractLinearOperator,
    TransformDiagonalRepresentation,
    PyTree[Array],
    Array,
    Array,
]:
    active_operator = operator
    active_spectral = spectral
    active_vector = vector
    active_scales = scales
    active_weights = weights
    if policy.differentiation.mode in ("rhs-only", "none"):
        active_operator = _stop_inexact_gradients(active_operator)
        active_spectral = _stop_inexact_gradients(active_spectral)
        active_spectral = eqx.tree_at(
            lambda item: item.operator, active_spectral, active_operator
        )
    if policy.differentiation.mode == "none":
        active_vector = _stop_inexact_gradients(active_vector)
        active_scales = jax.lax.stop_gradient(active_scales)
        active_weights = jax.lax.stop_gradient(active_weights)
    return (
        active_operator,
        active_spectral,
        active_vector,
        active_scales,
        active_weights,
    )


def _modal_heat_multipliers(
    spectral: TransformDiagonalRepresentation,
    scales: Array,
    weights: Array,
    /,
) -> Array:
    modal_values = spectral.modal_values.reshape((-1,))
    exp_dtype = _promoted_dtype(modal_values.dtype, scales.dtype)
    exponentials = jnp.exp(
        -scales[:, None].astype(exp_dtype) * modal_values[None, :].astype(exp_dtype)
    )
    comb_dtype = _promoted_dtype(exp_dtype, weights.dtype)
    return jnp.sum(
        weights[:, None].astype(comb_dtype) * exponentials.astype(comb_dtype),
        axis=0,
    )


def _apply_modal_multipliers(
    spectral: TransformDiagonalRepresentation,
    validated_vector: PyTree[Array],
    multipliers: Array,
    /,
) -> PyTree[Array]:
    coordinates = spectral.operator.source.flatten(validated_vector)
    modal_coords = _analyze_coordinates(spectral, coordinates)
    filtered_dtype = _promoted_dtype(modal_coords.dtype, multipliers.dtype)
    filtered_modal = multipliers.astype(filtered_dtype) * modal_coords.astype(
        filtered_dtype
    )
    synthesized = _synthesize_coordinates(spectral, filtered_modal)
    return _unflatten_promoted(validated_vector, synthesized)


def _modal_heat_filter_action(
    operator: AbstractLinearOperator,
    validated_vector: PyTree[Array],
    scales: Array,
    weights: Array,
    spectral: TransformDiagonalRepresentation,
    policy: MatrixFunctionPolicy,
    /,
) -> tuple[PyTree[Array], tuple[MatrixFunctionResult, ...]]:
    _validate_spectral_operator(spectral, operator)
    (
        active_operator,
        active_spectral,
        active_vector,
        active_scales,
        active_weights,
    ) = _apply_modal_differentiation_policy(
        operator,
        spectral,
        validated_vector,
        scales,
        weights,
        policy,
    )
    multipliers = _modal_heat_multipliers(active_spectral, active_scales, active_weights)
    filtered = _apply_modal_multipliers(active_spectral, active_vector, multipliers)
    complete = active_spectral.rank == active_operator.source.size
    coord_real_dtype = np.empty(
        (), dtype=_coordinate_dtype(active_operator.source)
    ).real.dtype
    error = jnp.asarray(0.0 if complete else jnp.nan, dtype=coord_real_dtype)
    finite = tree_all(jax.tree.map(lambda leaf: jnp.all(jnp.isfinite(leaf)), filtered))
    converged = finite & jnp.asarray(complete)
    status = jnp.where(
        ~finite,
        int(MatrixFunctionStatus.NONFINITE),
        jnp.where(
            jnp.asarray(complete),
            int(MatrixFunctionStatus.SUCCESS),
            int(MatrixFunctionStatus.TOLERANCE_NOT_MET),
        ),
    ).astype(jnp.int32)
    integer_zero = jnp.asarray(0, dtype=jnp.int32)
    diagnostics = MatrixFunctionDiagnostics(
        error_estimate=error,
        residual_estimate=error,
        error_bound=jnp.where(complete, error, jnp.inf),
        error_bound_available=jnp.asarray(complete),
        error_bound_certified=jnp.asarray(complete),
        finite=finite,
        converged=converged,
        derivative_valid=converged & jnp.asarray(policy.differentiation.mode != "none"),
        effective_dimension=jnp.asarray(active_spectral.rank, dtype=jnp.int32),
        selected_degree=jnp.asarray(-1, dtype=jnp.int32),
        scaling_count=integer_zero,
        setup_matvec_count=integer_zero,
        action_matvec_count=integer_zero,
        transpose_matvec_count=integer_zero,
        breakdown_status=jnp.asarray(int(KrylovBreakdownStatus.NONE), dtype=jnp.int32),
        retained_storage_bytes=0,
        workspace_bytes=0,
    )
    provenance = MatrixFunctionProvenance(
        method="spectral",
        kind="exp",
        description=(
            "modal multi-scale heat filter action"
            if complete
            else "truncated modal multi-scale heat filter action"
        ),
        operator_id=active_operator.operator_id,
        plan_id=None,
        prepared_id=active_spectral.representation_id,
        trace_source="not-applicable",
        norm_source="not-applicable",
        numeric_version=integer_zero,
    )
    result = _finalize_matrix_function_result(
        filtered,
        status,
        diagnostics,
        provenance,
        differentiation=policy.differentiation,
        failure=policy.failure,
    )
    return result.value, (result,)


def _modal_heat_transpose_mv(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    scales: Array,
    weights: Array,
    spectral: TransformDiagonalRepresentation,
    policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    /,
) -> PyTree[Array]:
    if isinstance(policy, TaylorExponentialPolicy):
        raise ValueError(
            "TaylorExponentialPolicy cannot be combined with a spectral representation."
        )
    selected = MatrixFunctionPolicy() if policy is None else policy
    _validate_spectral_operator(spectral, operator)
    coord_real_dtype = np.empty((), dtype=_coordinate_dtype(operator.source)).real.dtype
    scales_ = _validate_nonnegative_scales(scales, coord_real_dtype)
    weights_ = _canonicalize_inexact(_validate_1d_numeric(weights, "weights"), operator)
    validated_target = operator.target.validate(vector)
    (
        _,
        active_spectral,
        active_target,
        active_scales,
        active_weights,
    ) = _apply_modal_differentiation_policy(
        operator,
        spectral,
        validated_target,
        scales_,
        weights_,
        selected,
    )
    multipliers = _modal_heat_multipliers(active_spectral, active_scales, active_weights)
    transposed = jax.linear_transpose(
        lambda x: _apply_modal_multipliers(active_spectral, x, multipliers),
        operator.source.structure(),
    )
    result = operator.source.validate(transposed(active_target)[0])
    complete = active_spectral.rank == operator.source.size
    finite = tree_all(jax.tree.map(lambda leaf: jnp.all(jnp.isfinite(leaf)), result))
    result = _guard_action_success(
        result,
        finite & jnp.asarray(complete),
        _HEAT_FAILURE_MESSAGE,
    )
    if selected.differentiation.mode == "none":
        return _stop_inexact_gradients(result)
    return result


def _evaluate_modal_response(
    spectral: TransformDiagonalRepresentation,
    response: Callable[[Array], Array] | ArrayLike,
    /,
) -> Array:
    if callable(response):
        multipliers = jnp.asarray(response(spectral.modal_values))
    elif isinstance(response, (str, bytes)):
        raise TypeError("response must be a callable or a numeric array.")
    else:
        multipliers = jnp.asarray(response)
    if not jnp.issubdtype(multipliers.dtype, jnp.number) or jnp.issubdtype(
        multipliers.dtype, jnp.bool_
    ):
        raise TypeError("Modal filter response must contain real or complex numbers.")
    if multipliers.shape != spectral.modal_values.shape:
        raise ValueError(
            "Modal filter response must have shape "
            f"{spectral.modal_values.shape}; got {multipliers.shape}."
        )
    return multipliers


def chebyshev_filter_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    coefficients: ArrayLike,
    /,
    *,
    spectral_bounds: tuple[float, float] = (0.0, 2.0),
) -> PyTree[Array]:
    """Apply ``sum_{k=0}^K c_k T_k(A_tilde) v`` via exact 3-term recurrence.

    The operator is rescaled onto ``[-1, 1]`` from ``spectral_bounds=(a, b)``
    using ``A_tilde(x) = (2 / (b - a)) A(x) - ((a + b) / (b - a)) x``.
    """
    operator_ = _validate_endomorphism(operator, "Chebyshev spectral filter")
    low, high = _validate_spectral_bounds(spectral_bounds)
    coeffs = _canonicalize_inexact(
        _validate_1d_numeric(coefficients, "coefficients"),
        operator_,
    )
    t0 = operator_.source.validate(vector)
    accum = _tree_scale_promoted(t0, coeffs[0])
    if coeffs.size == 1:
        return accum

    scale_a = 2.0 / (high - low)
    shift_b = (low + high) / (high - low)

    def rescaled_mv(state: PyTree[Array]) -> PyTree[Array]:
        return tree_subtract(
            tree_scale(scale_a, operator_.mv(state)),
            tree_scale(shift_b, state),
        )

    t1 = rescaled_mv(t0)
    accum = _tree_add_scaled_promoted(accum, t1, coeffs[1])
    if coeffs.size == 2:
        return accum

    def step(
        carry: tuple[PyTree[Array], PyTree[Array], PyTree[Array]],
        coeff: Array,
    ) -> tuple[tuple[PyTree[Array], PyTree[Array], PyTree[Array]], None]:
        prev, curr, running = carry
        next_term = tree_subtract(tree_scale(2.0, rescaled_mv(curr)), prev)
        next_running = _tree_add_scaled_promoted(running, next_term, coeff)
        return (curr, next_term, next_running), None

    (_, _, total), _ = jax.lax.scan(step, (t0, t1, accum), coeffs[2:])
    return total


def monomial_filter_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    coefficients: ArrayLike,
    /,
) -> PyTree[Array]:
    """Apply the unbounded monomial baseline ``sum_{k=0}^K c_k A^k v``.

    Prefer Chebyshev or rational filters at higher degrees where monomial
    powers become ill-conditioned.
    """
    operator_ = _validate_endomorphism(operator, "Monomial spectral filter")
    coeffs = _canonicalize_inexact(
        _validate_1d_numeric(coefficients, "coefficients"),
        operator_,
    )
    power = operator_.source.validate(vector)
    accum = _tree_scale_promoted(power, coeffs[0])
    if coeffs.size == 1:
        return accum

    def step(
        carry: tuple[PyTree[Array], PyTree[Array]],
        coeff: Array,
    ) -> tuple[tuple[PyTree[Array], PyTree[Array]], None]:
        current, running = carry
        next_power = operator_.mv(current)
        next_running = _tree_add_scaled_promoted(running, next_power, coeff)
        return (next_power, next_running), None

    (_, total), _ = jax.lax.scan(step, (power, accum), coeffs[1:])
    return total


def _krylov_projection_method(
    policy: MatrixFunctionPolicy,
    /,
) -> KrylovProjectionMethod | None:
    match policy.method:
        case "auto":
            return "auto"
        case "lanczos":
            return "lanczos"
        case "arnoldi":
            return "arnoldi"
        case "spectral" | "chebyshev" | "dense":
            return None
        case _:
            assert_never(policy.method)


def _execute_taylor_heat_scales(
    operator: AbstractLinearOperator,
    validated_vector: PyTree[Array],
    scales: Array,
    policy: TaylorExponentialPolicy,
    /,
) -> tuple[MatrixFunctionResult, ...]:
    prepared = prepare_taylor_exponential_action(operator, policy)
    action_scale_dtype = _promoted_dtype(_coordinate_dtype(operator.source), scales.dtype)
    return tuple(
        matrix_exponential_action(
            prepared,
            validated_vector,
            (-scales[index]).astype(action_scale_dtype),
        )
        for index in range(scales.size)
    )


def _execute_reused_krylov_heat_scales(
    operator: AbstractLinearOperator,
    validated_vector: PyTree[Array],
    scales: Array,
    policy: MatrixFunctionPolicy,
    method: KrylovProjectionMethod,
    /,
) -> tuple[MatrixFunctionResult, ...]:
    stopped_operator = _stop_inexact_gradients(operator)
    stopped_vector = _stop_inexact_gradients(validated_vector)
    stopped_scales = jax.lax.stop_gradient(scales)
    projection = prepare_krylov_projection(
        stopped_operator,
        stopped_vector,
        KrylovProjectionPolicy(
            method,
            max_dimension=policy.max_dimension,
            orthogonalization=policy.orthogonalization,
        ),
    )
    exec_policy = MatrixFunctionPolicy(
        policy.method,
        max_dimension=policy.max_dimension,
        max_workspace_bytes=policy.max_workspace_bytes,
        orthogonalization=policy.orthogonalization,
        error_tolerance=policy.error_tolerance,
        differentiation=DifferentiationPolicy("algorithmic"),
        failure=policy.failure,
    )
    action_scale_dtype = _promoted_dtype(
        _coordinate_dtype(stopped_operator.source), stopped_scales.dtype
    )
    results: list[MatrixFunctionResult] = []
    for index in range(stopped_scales.size):
        scale_value = (-stopped_scales[index]).astype(action_scale_dtype)
        result = matrix_exponential_action(
            projection.operator,
            stopped_vector,
            scale_value,
            policy=exec_policy,
            decomposition=projection,
        )
        stopped_value = _stop_inexact_gradients(result.value)
        diagnostics = eqx.tree_at(
            lambda diag: diag.derivative_valid,
            result.diagnostics,
            jnp.asarray(False),
        )
        results.append(
            eqx.tree_at(
                lambda item: (item.value, item.diagnostics),
                result,
                (stopped_value, diagnostics),
            )
        )
    return tuple(results)


def _execute_krylov_heat_scales(
    operator: AbstractLinearOperator,
    validated_vector: PyTree[Array],
    scales: Array,
    policy: MatrixFunctionPolicy | None,
    /,
) -> tuple[MatrixFunctionResult, ...]:
    selected = MatrixFunctionPolicy() if policy is None else policy
    krylov_method = _krylov_projection_method(selected)
    if (
        scales.size > 1
        and krylov_method is not None
        and selected.differentiation.mode == "none"
    ):
        return _execute_reused_krylov_heat_scales(
            operator,
            validated_vector,
            scales,
            selected,
            krylov_method,
        )
    action_scale_dtype = _promoted_dtype(_coordinate_dtype(operator.source), scales.dtype)
    return tuple(
        matrix_exponential_action(
            operator,
            validated_vector,
            (-scales[index]).astype(action_scale_dtype),
            policy=policy,
        )
        for index in range(scales.size)
    )


def _combine_heat_scale_results(
    results: tuple[MatrixFunctionResult, ...],
    weights: Array,
    /,
) -> PyTree[Array]:
    total = _tree_scale_promoted(results[0].value, weights[0])
    for index in range(1, len(results)):
        total = _tree_add_scaled_promoted(total, results[index].value, weights[index])
    return total


def heat_filter_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    scales: ArrayLike,
    weights: ArrayLike,
    /,
    *,
    policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None = None,
    spectral: TransformDiagonalRepresentation | None = None,
) -> tuple[PyTree[Array], tuple[MatrixFunctionResult, ...]]:
    """Apply the multi-scale heat filter ``sum_j w_j exp(-t_j A) v``.

    When ``spectral`` is supplied, the combined spectral response
    ``g(lam) = sum_j w_j exp(-t_j lam)`` is evaluated in a single transform
    round-trip. For ``TaylorExponentialPolicy``, operator preparation is shared
    across all scales. For multi-scale Krylov policies with
    ``differentiation=DifferentiationPolicy("none")``, one reusable
    ``PreparedKrylovProjection`` is constructed once and reused across scales;
    differentiable Krylov policies delegate per scale to preserve exact
    algorithmic derivatives. Per-scale ``MatrixFunctionResult`` evidence is
    always preserved.
    """
    operator_ = _validate_endomorphism(operator, "Heat spectral filter")
    if policy is not None and not isinstance(
        policy, (MatrixFunctionPolicy, TaylorExponentialPolicy)
    ):
        raise TypeError(
            "policy must be a MatrixFunctionPolicy, TaylorExponentialPolicy, or None."
        )
    if spectral is not None and not isinstance(spectral, TransformDiagonalRepresentation):
        raise TypeError("spectral must be a TransformDiagonalRepresentation or None.")
    coord_real_dtype = np.empty((), dtype=_coordinate_dtype(operator_.source)).real.dtype
    scales_ = _validate_nonnegative_scales(scales, coord_real_dtype)
    weights_ = _canonicalize_inexact(
        _validate_1d_numeric(weights, "weights"),
        operator_,
    )
    if weights_.shape != scales_.shape:
        raise ValueError("scales and weights must have identical 1D shapes.")
    validated_vector = operator_.source.validate(vector)

    if spectral is not None:
        if isinstance(policy, TaylorExponentialPolicy):
            raise ValueError(
                "TaylorExponentialPolicy cannot be combined with a spectral representation."
            )
        selected = MatrixFunctionPolicy() if policy is None else policy
        return _modal_heat_filter_action(
            operator_,
            validated_vector,
            scales_,
            weights_,
            spectral,
            selected,
        )

    if isinstance(policy, TaylorExponentialPolicy):
        results = _execute_taylor_heat_scales(
            operator_, validated_vector, scales_, policy
        )
    else:
        results = _execute_krylov_heat_scales(
            operator_, validated_vector, scales_, policy
        )
    if policy is not None and policy.differentiation.mode == "none":
        weights_ = jax.lax.stop_gradient(weights_)
    return _combine_heat_scale_results(results, weights_), results


def _same_tree_identity(left: PyTree[Array], right: PyTree[Array], /) -> bool:
    if left is right:
        return True
    left_leaves, left_def = jax.tree.flatten(left)
    right_leaves, right_def = jax.tree.flatten(right)
    return left_def == right_def and all(
        a is b for a, b in zip(left_leaves, right_leaves, strict=True)
    )


def _prepared_rational_matches(
    prepared: PreparedRationalFunctionAction,
    operator: AbstractLinearOperator,
    validated_vector: PyTree[Array],
    function: PartialFractionRationalFunction,
    /,
) -> bool:
    return (
        prepared.operator is operator
        and prepared.function is function
        and _same_tree_identity(validated_vector, prepared.vector)
    )


def rational_filter_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    function: PartialFractionRationalFunction,
    /,
    *,
    policy: RationalFunctionPolicy | None = None,
    prepared: PreparedRationalFunctionAction | None = None,
) -> RationalFunctionResult:
    """Apply partial-fraction rational filter ``r(A) v`` with solve evidence."""
    operator_ = _validate_endomorphism(operator, "Rational spectral filter")
    if not isinstance(function, PartialFractionRationalFunction):
        raise TypeError("function must be a PartialFractionRationalFunction.")
    if prepared is None:
        if policy is not None and not isinstance(policy, RationalFunctionPolicy):
            raise TypeError("policy must be a RationalFunctionPolicy or None.")
        return rational_function_action(operator_, vector, function, policy=policy)
    if not isinstance(prepared, PreparedRationalFunctionAction):
        raise TypeError("prepared must be a PreparedRationalFunctionAction or None.")
    if policy is not None:
        raise ValueError("policy must be omitted when prepared is supplied.")
    if prepared.plan.operator_id != operator_.operator_id:
        raise ValueError("prepared rational action belongs to a different operator.")
    if prepared.plan.function_structure_id != function.structure_id:
        raise ValueError(
            "prepared rational action does not match the function structure."
        )
    validated_vector = operator_.source.validate(vector)
    if _prepared_rational_matches(prepared, operator_, validated_vector, function):
        return rational_function_action(prepared)
    refreshed = refresh_rational_function_action(
        prepared,
        operator_,
        function,
        validated_vector,
    )
    return rational_function_action(refreshed)


def modal_filter_action(
    spectral: TransformDiagonalRepresentation,
    vector: PyTree[Any],
    response: Callable[[Array], Array] | ArrayLike,
    /,
) -> PyTree[Array]:
    """Apply exact modal filter ``T^{-1} diag(g(lambda)) T v``."""
    if not isinstance(spectral, TransformDiagonalRepresentation):
        raise TypeError("spectral must be a TransformDiagonalRepresentation.")
    validated_vector = spectral.operator.source.validate(vector)
    multipliers = _canonicalize_inexact(
        _evaluate_modal_response(spectral, response),
        spectral.operator,
    ).reshape((-1,))
    return _apply_modal_multipliers(spectral, validated_vector, multipliers)


def _refuse_unused(kind: SpectralFilterKind, **unused: object) -> None:
    supplied = [name for name, value in unused.items() if value is not None]
    if supplied:
        names = ", ".join(supplied)
        raise ValueError(f"Spectral filter kind {kind!r} does not accept {names}.")


def _canonical_coefficients(
    array: Array,
    operator: AbstractLinearOperator,
    name: str,
    /,
) -> Array:
    canonical = _canonicalize_inexact(array, operator)
    _validate_action_dtype(canonical.dtype, operator.source, operator.target, name)
    return canonical


def _prepare_chebyshev_state(
    operator: AbstractLinearOperator,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    _refuse_unused(
        "chebyshev",
        scales=scales,
        rational_function=rational_function,
        spectral=spectral,
        matrix_policy=matrix_policy,
        rational_policy=rational_policy,
    )
    if coefficients is None:
        raise ValueError("Chebyshev spectral filter requires coefficients.")
    if callable(coefficients):
        raise TypeError("Chebyshev coefficients must be a numeric 1D array.")
    bounds = _validate_spectral_bounds(
        (0.0, 2.0) if spectral_bounds is None else spectral_bounds
    )
    coeffs = _canonical_coefficients(
        _validate_1d_numeric(coefficients, "coefficients"),
        operator,
        "chebyshev coefficients",
    )
    return _PreparedFilterState(
        coefficients=coeffs,
        scales=None,
        rational_function=None,
        spectral=None,
        spectral_bounds=bounds,
        matrix_policy=None,
        rational_policy=None,
        real_parameters=not jnp.issubdtype(coeffs.dtype, jnp.complexfloating),
        complete_representation=True,
        id_payload={
            "spectral_bounds": [bounds[0], bounds[1]],
            "degree": coeffs.size - 1,
        },
    )


def _prepare_monomial_state(
    operator: AbstractLinearOperator,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    _refuse_unused(
        "monomial",
        scales=scales,
        rational_function=rational_function,
        spectral=spectral,
        spectral_bounds=spectral_bounds,
        matrix_policy=matrix_policy,
        rational_policy=rational_policy,
    )
    if coefficients is None:
        raise ValueError("Monomial spectral filter requires coefficients.")
    if callable(coefficients):
        raise TypeError("Monomial coefficients must be a numeric 1D array.")
    coeffs = _canonical_coefficients(
        _validate_1d_numeric(coefficients, "coefficients"),
        operator,
        "monomial coefficients",
    )
    return _PreparedFilterState(
        coefficients=coeffs,
        scales=None,
        rational_function=None,
        spectral=None,
        spectral_bounds=None,
        matrix_policy=None,
        rational_policy=None,
        real_parameters=not jnp.issubdtype(coeffs.dtype, jnp.complexfloating),
        complete_representation=True,
        id_payload={"degree": coeffs.size - 1},
    )


def _prepare_heat_state(
    operator: AbstractLinearOperator,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    _refuse_unused(
        "heat",
        rational_function=rational_function,
        spectral_bounds=spectral_bounds,
        rational_policy=rational_policy,
    )
    if scales is None:
        raise ValueError("Heat spectral filter requires scales.")
    if coefficients is None:
        raise ValueError("Heat spectral filter requires coefficients (weights).")
    if callable(coefficients):
        raise TypeError("Heat coefficients must be a numeric 1D array.")
    if matrix_policy is not None and not isinstance(
        matrix_policy, (MatrixFunctionPolicy, TaylorExponentialPolicy)
    ):
        raise TypeError(
            "matrix_policy must be a MatrixFunctionPolicy, TaylorExponentialPolicy, or None."
        )
    if spectral is not None:
        if not isinstance(spectral, TransformDiagonalRepresentation):
            raise TypeError("spectral must be a TransformDiagonalRepresentation or None.")
        if isinstance(matrix_policy, TaylorExponentialPolicy):
            raise ValueError(
                "TaylorExponentialPolicy cannot be combined with a spectral representation."
            )
        _validate_spectral_operator(spectral, operator)
    real_dtype = np.empty((), dtype=_coordinate_dtype(operator.source)).real.dtype
    scales_ = _validate_nonnegative_scales(scales, real_dtype, allow_host_check=True)
    _validate_action_dtype(scales_.dtype, operator.source, operator.target, "heat scales")
    weights = _canonical_coefficients(
        _validate_1d_numeric(coefficients, "coefficients"),
        operator,
        "heat coefficients",
    )
    if weights.shape != scales_.shape:
        raise ValueError("scales and coefficients must have identical 1D shapes.")
    if spectral is not None:
        modal_out_dtype = _promoted_dtype(
            spectral.transform.physical_space.dtype,
            spectral.transform.modal_space.dtype,
            spectral.modal_values.dtype,
            scales_.dtype,
            weights.dtype,
        )
        _validate_action_dtype(
            modal_out_dtype, operator.source, operator.target, "modal heat filter"
        )
    complete = spectral is None or spectral.rank == operator.source.size
    real_modal = spectral is None or not jnp.issubdtype(
        spectral.modal_values.dtype, jnp.complexfloating
    )
    return _PreparedFilterState(
        coefficients=weights,
        scales=scales_,
        rational_function=None,
        spectral=spectral,
        spectral_bounds=None,
        matrix_policy=matrix_policy,
        rational_policy=None,
        real_parameters=(
            not jnp.issubdtype(weights.dtype, jnp.complexfloating) and real_modal
        ),
        complete_representation=complete,
        id_payload={
            "num_scales": scales_.size,
            "spectral": None if spectral is None else spectral.representation_id,
        },
    )


def _prepare_rational_state(
    operator: AbstractLinearOperator,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    _refuse_unused(
        "rational",
        coefficients=coefficients,
        scales=scales,
        spectral=spectral,
        spectral_bounds=spectral_bounds,
        matrix_policy=matrix_policy,
    )
    if rational_function is None:
        raise ValueError("Rational spectral filter requires rational_function.")
    if not isinstance(rational_function, PartialFractionRationalFunction):
        raise TypeError("rational_function must be a PartialFractionRationalFunction.")
    if rational_policy is not None and not isinstance(
        rational_policy, RationalFunctionPolicy
    ):
        raise TypeError("rational_policy must be a RationalFunctionPolicy or None.")
    _validate_action_dtype(
        rational_function.poles.dtype,
        operator.source,
        operator.target,
        "rational_function",
    )
    return _PreparedFilterState(
        coefficients=None,
        scales=None,
        rational_function=rational_function,
        spectral=None,
        spectral_bounds=None,
        matrix_policy=None,
        rational_policy=rational_policy,
        real_parameters=not jnp.issubdtype(
            rational_function.poles.dtype, jnp.complexfloating
        ),
        complete_representation=True,
        id_payload={"function_structure": rational_function.structure_id},
    )


def _prepare_modal_state(
    operator: AbstractLinearOperator,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    _refuse_unused(
        "modal",
        scales=scales,
        rational_function=rational_function,
        spectral_bounds=spectral_bounds,
        matrix_policy=matrix_policy,
        rational_policy=rational_policy,
    )
    if spectral is None:
        raise ValueError("Modal spectral filter requires spectral.")
    if not isinstance(spectral, TransformDiagonalRepresentation):
        raise TypeError("spectral must be a TransformDiagonalRepresentation.")
    if coefficients is None:
        raise ValueError("Modal spectral filter requires coefficients.")
    _validate_spectral_operator(spectral, operator)
    multipliers = _canonical_coefficients(
        _evaluate_modal_response(spectral, coefficients),
        operator,
        "modal coefficients",
    )
    modal_out_dtype = _promoted_dtype(
        spectral.transform.physical_space.dtype,
        spectral.transform.modal_space.dtype,
        multipliers.dtype,
    )
    _validate_action_dtype(
        modal_out_dtype, operator.source, operator.target, "modal filter"
    )
    return _PreparedFilterState(
        coefficients=multipliers,
        scales=None,
        rational_function=None,
        spectral=spectral,
        spectral_bounds=None,
        matrix_policy=None,
        rational_policy=None,
        real_parameters=not jnp.issubdtype(multipliers.dtype, jnp.complexfloating),
        complete_representation=spectral.rank == operator.source.size,
        id_payload={
            "spectral": spectral.representation_id,
            "modal_shape": list(multipliers.shape),
        },
    )


def _prepare_filter_state(
    operator: AbstractLinearOperator,
    kind: SpectralFilterKind,
    coefficients: ArrayLike | Callable[[Array], Array] | None,
    scales: ArrayLike | None,
    rational_function: PartialFractionRationalFunction | None,
    spectral: TransformDiagonalRepresentation | None,
    spectral_bounds: tuple[float, float] | None,
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    rational_policy: RationalFunctionPolicy | None,
    /,
) -> _PreparedFilterState:
    match kind:
        case "chebyshev":
            return _prepare_chebyshev_state(
                operator,
                coefficients,
                scales,
                rational_function,
                spectral,
                spectral_bounds,
                matrix_policy,
                rational_policy,
            )
        case "monomial":
            return _prepare_monomial_state(
                operator,
                coefficients,
                scales,
                rational_function,
                spectral,
                spectral_bounds,
                matrix_policy,
                rational_policy,
            )
        case "heat":
            return _prepare_heat_state(
                operator,
                coefficients,
                scales,
                rational_function,
                spectral,
                spectral_bounds,
                matrix_policy,
                rational_policy,
            )
        case "rational":
            return _prepare_rational_state(
                operator,
                coefficients,
                scales,
                rational_function,
                spectral,
                spectral_bounds,
                matrix_policy,
                rational_policy,
            )
        case "modal":
            return _prepare_modal_state(
                operator,
                coefficients,
                scales,
                rational_function,
                spectral,
                spectral_bounds,
                matrix_policy,
                rational_policy,
            )
        case _:
            assert_never(kind)


def _require_array(value: Array | None, name: str, /) -> Array:
    if value is None:
        raise ValueError(f"SpectralFilterOperator is missing required {name}.")
    return value


def _require_rational(
    value: PartialFractionRationalFunction | None,
    /,
) -> PartialFractionRationalFunction:
    if value is None:
        raise ValueError("SpectralFilterOperator is missing required rational_function.")
    return value


def _require_spectral(
    value: TransformDiagonalRepresentation | None,
    /,
) -> TransformDiagonalRepresentation:
    if value is None:
        raise ValueError("SpectralFilterOperator is missing required spectral.")
    return value


def _require_spectral_bounds(
    value: tuple[float, float] | None,
    /,
) -> tuple[float, float]:
    if value is None:
        raise ValueError("SpectralFilterOperator is missing required spectral_bounds.")
    return value


def _checked_heat_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    scales: Array,
    weights: Array,
    policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None,
    spectral: TransformDiagonalRepresentation | None,
    /,
) -> PyTree[Array]:
    value, results = heat_filter_action(
        operator,
        vector,
        scales,
        weights,
        policy=policy,
        spectral=spectral,
    )
    return _guard_action_success(
        value,
        _heat_action_successful(results),
        _HEAT_FAILURE_MESSAGE,
    )


def _checked_rational_action(
    operator: AbstractLinearOperator,
    vector: PyTree[Any],
    function: PartialFractionRationalFunction,
    policy: RationalFunctionPolicy | None,
    /,
) -> PyTree[Array]:
    result = rational_filter_action(
        operator,
        vector,
        function,
        policy=policy,
    )
    return _guard_action_success(
        result.value,
        result.successful,
        _RATIONAL_FAILURE_MESSAGE,
    )


def _conjugate_rational(
    function: PartialFractionRationalFunction,
    /,
) -> PartialFractionRationalFunction:
    if not jnp.issubdtype(function.poles.dtype, jnp.complexfloating):
        return function
    if any(isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(function)):
        return eqx.tree_at(
            lambda item: (item.poles, item.residues, item.polynomial_coefficients),
            function,
            (
                jnp.conj(function.poles),
                jnp.conj(function.residues),
                jnp.conj(function.polynomial_coefficients),
            ),
        )
    return PartialFractionRationalFunction(
        jnp.conj(function.poles),
        jnp.conj(function.residues),
        polynomial_coefficients=jnp.conj(function.polynomial_coefficients),
        function_id=f"{function.function_id}:conj",
    )


@final
class SpectralFilterOperator(AbstractLinearOperator):
    """Composable linear operator representing ``g(A)`` for a spectral filter.

    For ``kind="heat"`` and ``kind="rational"``, ``mv``, ``transpose_mv``, and
    ``adjoint_mv`` guard every underlying solve result with ``eqx.error_if`` so
    unconverged, singular, truncated-modal, or non-finite evaluations never
    return unchecked values silently—even when the supplied policy uses
    ``FailurePolicy("status")``. Callers who want structured status-mode
    ``MatrixFunctionResult`` or ``RationalFunctionResult`` diagnostics should
    invoke ``heat_filter_action`` or ``rational_filter_action`` directly.
    """

    operator: AbstractLinearOperator
    kind: SpectralFilterKind = eqx.field(static=True)
    coefficients: Array | None
    scales: Array | None
    rational_function: PartialFractionRationalFunction | None
    spectral: TransformDiagonalRepresentation | None
    spectral_bounds: tuple[float, float] | None = eqx.field(static=True)
    matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None
    rational_policy: RationalFunctionPolicy | None

    def __init__(
        self,
        operator: AbstractLinearOperator,
        kind: SpectralFilterKind,
        /,
        *,
        coefficients: ArrayLike | Callable[[Array], Array] | None = None,
        scales: ArrayLike | None = None,
        rational_function: PartialFractionRationalFunction | None = None,
        spectral: TransformDiagonalRepresentation | None = None,
        spectral_bounds: tuple[float, float] | None = None,
        matrix_policy: MatrixFunctionPolicy | TaylorExponentialPolicy | None = None,
        rational_policy: RationalFunctionPolicy | None = None,
        operator_id: str | None = None,
    ) -> None:
        operator_ = _validate_endomorphism(operator, "SpectralFilterOperator")
        parsed_kind = parse(kind, SpectralFilterKind, "kind")
        state = _prepare_filter_state(
            operator_,
            parsed_kind,
            coefficients,
            scales,
            rational_function,
            spectral,
            spectral_bounds,
            matrix_policy,
            rational_policy,
        )
        self_adjoint = (
            operator_.properties.certifies("self_adjoint")
            and state.real_parameters
            and state.complete_representation
        )
        uses_transform = parsed_kind == "modal" or (
            parsed_kind == "heat" and state.spectral is not None
        )
        supports_transpose = True if uses_transform else operator_.capabilities.transpose
        supports_adjoint = (
            True
            if uses_transform
            else operator_.capabilities.adjoint or (self_adjoint and supports_transpose)
        )
        self.operator = operator_
        self.source = operator_.source
        self.target = operator_.target
        self.properties = OperatorProperties(
            self_adjoint=self_adjoint,
            evidence={"self_adjoint": "transformed"} if self_adjoint else {},
        )
        self.capabilities = OperatorCapabilities(
            transpose=supports_transpose,
            adjoint=supports_adjoint,
            materialize=True,
        )
        self.batch_shape = ()
        self.operator_id = _id(
            operator_id,
            {
                "kind": "spectral-filter",
                "filter_kind": parsed_kind,
                "operator": operator_.operator_id,
                "source": operator_.source.space_id,
                "target": operator_.target.space_id,
                **state.id_payload,
            },
        )
        self.kind = parsed_kind
        self.coefficients = state.coefficients
        self.scales = state.scales
        self.rational_function = state.rational_function
        self.spectral = state.spectral
        self.spectral_bounds = state.spectral_bounds
        self.matrix_policy = state.matrix_policy
        self.rational_policy = state.rational_policy

    def mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        match self.kind:
            case "chebyshev":
                return chebyshev_filter_action(
                    self.operator,
                    vector,
                    _require_array(self.coefficients, "coefficients"),
                    spectral_bounds=_require_spectral_bounds(self.spectral_bounds),
                )
            case "monomial":
                return monomial_filter_action(
                    self.operator,
                    vector,
                    _require_array(self.coefficients, "coefficients"),
                )
            case "heat":
                return _checked_heat_action(
                    self.operator,
                    vector,
                    _require_array(self.scales, "scales"),
                    _require_array(self.coefficients, "coefficients"),
                    self.matrix_policy,
                    self.spectral,
                )
            case "rational":
                return _checked_rational_action(
                    self.operator,
                    vector,
                    _require_rational(self.rational_function),
                    self.rational_policy,
                )
            case "modal":
                return modal_filter_action(
                    _require_spectral(self.spectral),
                    vector,
                    _require_array(self.coefficients, "coefficients"),
                )
            case _:
                assert_never(self.kind)

    def transpose_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if not self.capabilities.transpose:
            raise LinearCapabilityError(
                "The wrapped operator does not support algebraic transpose."
            )
        match self.kind:
            case "chebyshev":
                return chebyshev_filter_action(
                    transpose(self.operator),
                    vector,
                    _require_array(self.coefficients, "coefficients"),
                    spectral_bounds=_require_spectral_bounds(self.spectral_bounds),
                )
            case "monomial":
                return monomial_filter_action(
                    transpose(self.operator),
                    vector,
                    _require_array(self.coefficients, "coefficients"),
                )
            case "heat":
                if self.spectral is not None:
                    return _modal_heat_transpose_mv(
                        self.operator,
                        vector,
                        _require_array(self.scales, "scales"),
                        _require_array(self.coefficients, "coefficients"),
                        self.spectral,
                        self.matrix_policy,
                    )
                return _checked_heat_action(
                    transpose(self.operator),
                    vector,
                    _require_array(self.scales, "scales"),
                    _require_array(self.coefficients, "coefficients"),
                    self.matrix_policy,
                    None,
                )
            case "rational":
                return _checked_rational_action(
                    transpose(self.operator),
                    vector,
                    _require_rational(self.rational_function),
                    self.rational_policy,
                )
            case "modal":
                transposed = jax.linear_transpose(self.mv, self.source.structure())
                return self.source.validate(transposed(self.target.validate(vector))[0])
            case _:
                assert_never(self.kind)

    def adjoint_mv(self, vector: PyTree[Any], /) -> PyTree[Array]:
        if not self.capabilities.adjoint:
            raise LinearCapabilityError(
                "The wrapped operator does not support Hilbert adjoint."
            )
        if self.properties.certifies("self_adjoint"):
            return self.mv(vector)
        match self.kind:
            case "chebyshev":
                return chebyshev_filter_action(
                    adjoint(self.operator),
                    vector,
                    jnp.conj(_require_array(self.coefficients, "coefficients")),
                    spectral_bounds=_require_spectral_bounds(self.spectral_bounds),
                )
            case "monomial":
                return monomial_filter_action(
                    adjoint(self.operator),
                    vector,
                    jnp.conj(_require_array(self.coefficients, "coefficients")),
                )
            case "heat":
                if self.spectral is not None:
                    return _generic_adjoint(self, vector)
                return _checked_heat_action(
                    adjoint(self.operator),
                    vector,
                    _require_array(self.scales, "scales"),
                    jnp.conj(_require_array(self.coefficients, "coefficients")),
                    self.matrix_policy,
                    None,
                )
            case "rational":
                return _checked_rational_action(
                    adjoint(self.operator),
                    vector,
                    _conjugate_rational(_require_rational(self.rational_function)),
                    self.rational_policy,
                )
            case "modal":
                return _generic_adjoint(self, vector)
            case _:
                assert_never(self.kind)

    def _materialize(self, /) -> Array:
        return _materialize_by_basis(self)


register_artifact_value(
    "phydrax.linalg:SpectralFilterOperator",
    SpectralFilterOperator,
)


__all__ = [
    "SpectralFilterKind",
    "SpectralFilterOperator",
    "chebyshev_filter_action",
    "heat_filter_action",
    "modal_filter_action",
    "monomial_filter_action",
    "rational_filter_action",
]
