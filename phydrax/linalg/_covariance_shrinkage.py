#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Closed-form RBLW, OAS, and diagonal-loading Hermitian covariance shrinkage."""

from __future__ import annotations

import math
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import finite_real_scalar, positive_integer
from ..typing import Bool, Dim, Float, Identifier, Inexact, parse, VariadicDim
from ._problems import LinearSystem
from ._property_verification import (
    DensePropertyEvidence,
    DensePropertyVerificationPolicy,
    verify_dense_properties,
)
from ._results import LinearSolveResult
from ._runtime import solve
from ._structured_operators import TriangularLinearOperator


type ShrinkageEstimatorKind = Literal["rblw", "oas", "diagonal-loading"]


class _BatchDims(VariadicDim):
    """Leading batch axes of one covariance shrinkage evaluation."""


class _FeatureDim(Dim):
    """Square matrix dimension of one Hermitian covariance."""


def _validate_covariance_array(sample_covariance: ArrayLike, /) -> Array:
    matrix = jnp.asarray(sample_covariance)
    if not jnp.issubdtype(matrix.dtype, jnp.inexact):
        raise TypeError(
            "Covariance shrinkage requires a real or complex floating-point matrix."
        )
    supported = (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
        jnp.dtype(jnp.complex64),
        jnp.dtype(jnp.complex128),
    )
    if matrix.dtype not in supported:
        raise TypeError(
            f"Covariance shrinkage supports float32, float64, complex64, and complex128; got {matrix.dtype}."
        )
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2] or matrix.shape[-1] == 0:
        raise ValueError(
            "Covariance shrinkage requires nonempty square trailing matrix axes."
        )
    return matrix


def _covariance_mean_diagonal(matrix: Array, /) -> Array:
    diagonal = jnp.real(jnp.diagonal(matrix, axis1=-2, axis2=-1))
    return jnp.mean(diagonal, axis=-1)


def _normalized_trace_invariants(matrix: Array, /) -> tuple[Array, Array, Array]:
    """Return scale-free ``tr(R)^2``, ``tr(R^2)`` and trace-free energy."""
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(matrix), axis=(-2, -1)))
    safe_scale = jnp.where(scale > 0, scale, jnp.ones_like(scale))[..., None, None]
    if jnp.issubdtype(matrix.dtype, jnp.complexfloating):
        normalized = jax.lax.complex(matrix.real / safe_scale, matrix.imag / safe_scale)
    else:
        normalized = matrix / safe_scale
    diagonal = jnp.real(jnp.diagonal(normalized, axis1=-2, axis2=-1))
    trace = jnp.sum(diagonal, axis=-1)
    trace_r2 = jnp.sum(jnp.real(normalized * jnp.conj(normalized)), axis=(-2, -1))
    # Evaluate ||R - (tr(R)/p)I||_F^2 directly to avoid cancellation near sphericity.
    centered = diagonal - jnp.mean(diagonal, axis=-1, keepdims=True)
    indices = jnp.arange(matrix.shape[-1])
    trace_free = normalized.at[..., indices, indices].set(centered.astype(matrix.dtype))
    variance = jnp.sum(jnp.real(trace_free * jnp.conj(trace_free)), axis=(-2, -1))
    return trace * trace, trace_r2, variance


def _compute_intensity(
    method: ShrinkageEstimatorKind,
    matrix: Array,
    target_scale: Array,
    dimension: int,
    sample_count: int,
    loading: float,
    is_complex: bool,
    /,
) -> Array:
    """Compute closed-form shrinkage intensity ``rho`` in ``[0, 1]``."""
    real_dtype = target_scale.dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    p = jnp.asarray(float(dimension), dtype=real_dtype)
    n = jnp.asarray(float(sample_count), dtype=real_dtype)

    match method:
        case "diagonal-loading":
            load = jnp.asarray(loading, dtype=real_dtype)
            if loading == 0.0:
                return jnp.zeros_like(target_scale)
            denom = target_scale + load
            safe_denom = jnp.where(denom > zero, denom, one)
            raw = jnp.where(denom > zero, load / safe_denom, one)
            return jnp.clip(raw, zero, one)
        case "rblw" | "oas":
            if dimension == 1:
                return jnp.zeros_like(target_scale)
            t1_sq, trace_r2, variance_term = _normalized_trace_invariants(matrix)
            positive_var = variance_term > zero
            safe_var = jnp.where(positive_var, variance_term, one)
            # Dyson index beta: 1 for real symmetric, 2 for complex circular Hermitian.
            beta_factor = jnp.asarray(1.0 if is_complex else 2.0, dtype=real_dtype)
            match method:
                case "rblw":
                    c_rblw = ((beta_factor - one) * n - beta_factor) / n
                    numerator = c_rblw * trace_r2 + t1_sq
                    denominator = (n + beta_factor) * safe_var
                case "oas":
                    c_oas = (beta_factor - one) - beta_factor / p
                    numerator = c_oas * trace_r2 + t1_sq
                    denominator = (n + c_oas) * safe_var
                case _:
                    assert_never(method)
            # Select saturated intensities before division: the quotient can overflow
            # close to sphericity, even though its clipped value is exactly one.
            saturated = numerator >= denominator
            interior = (
                positive_var & (denominator > zero) & (numerator > zero) & ~saturated
            )
            safe_denominator = jnp.where(interior, denominator, one)
            bound = jnp.where(positive_var, saturated, target_scale > zero)
            return jnp.where(
                interior, numerator / safe_denominator, bound.astype(real_dtype)
            )
        case _:
            assert_never(method)


def _cholesky_factor(shrunk: Array, /) -> tuple[Array, Array]:
    # Direct Cholesky inside the owning `phydrax.linalg` substrate supports
    # batched complex Hermitian matrices cleanly under strict dtype/rank promotion.
    factor = jnp.linalg.cholesky(shrunk)
    real_zero = jnp.asarray(0.0, dtype=shrunk.real.dtype)
    diagonal = jnp.real(jnp.diagonal(factor, axis1=-2, axis2=-1))
    invalid = (~jnp.all(jnp.isfinite(factor), axis=(-2, -1))) | jnp.any(
        diagonal <= real_zero, axis=-1
    )
    return factor, invalid


@final
class CovarianceShrinkageResult(StrictModule, NonTrainableState):
    """Shrunk Hermitian covariance with native spectral and Cholesky evidence."""

    __strict_contract__ = True

    shrunk_covariance: Inexact[_BatchDims, _FeatureDim, _FeatureDim]
    shrinkage_intensity: Float[_BatchDims]
    target_scale: Float[_BatchDims]
    cholesky_factor: Inexact[_BatchDims, _FeatureDim, _FeatureDim] | None
    condition_number: Float[_BatchDims]
    finite: Bool[_BatchDims]
    successful: Bool[_BatchDims]
    property_evidence: DensePropertyEvidence
    plan_id: Identifier = eqx.field(static=True)

    def whiten(self, rhs: ArrayLike, /) -> LinearSolveResult:
        """Apply ``L^{-1} rhs`` via native triangular solve without forming ``L^{-1}``."""
        if self.cholesky_factor is None:
            raise ValueError(
                "Cholesky whitening requires a result created with compute_cholesky=True."
            )
        operator = TriangularLinearOperator(self.cholesky_factor, lower=True)
        return solve(LinearSystem(operator), rhs)


@final
class CovarianceShrinkagePlan(StrictModule, NonTrainableState):
    """Deterministic plan for RBLW, OAS, or diagonal-loading covariance shrinkage."""

    method: ShrinkageEstimatorKind = eqx.field(static=True)
    loading: float = eqx.field(static=True)
    compute_cholesky: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        method: ShrinkageEstimatorKind = "oas",
        loading: float = 0.0,
        compute_cholesky: bool = False,
    ) -> None:
        resolved_method = parse(method, ShrinkageEstimatorKind, "method")
        resolved_loading = finite_real_scalar(loading, "loading")
        if resolved_loading < 0.0:
            raise ValueError("loading must be finite and nonnegative.")
        if not isinstance(compute_cholesky, bool):
            raise TypeError("compute_cholesky must be a bool.")
        self.method = resolved_method
        self.loading = resolved_loading
        self.compute_cholesky = compute_cholesky
        self.plan_id = canonical_fingerprint(
            {
                "kind": "covariance-shrinkage-plan",
                "method": resolved_method,
                "loading": resolved_loading,
                "compute_cholesky": compute_cholesky,
            }
        )

    def evaluate(
        self,
        sample_covariance: ArrayLike,
        sample_count: int,
        /,
    ) -> CovarianceShrinkageResult:
        """Shrink one sample covariance (or batch) and return certified evidence."""
        matrix = _validate_covariance_array(sample_covariance)
        count = positive_integer(sample_count, "sample_count")
        dimension = matrix.shape[-1]
        is_complex = bool(jnp.issubdtype(matrix.dtype, jnp.complexfloating))
        real_dtype = matrix.real.dtype

        input_evidence = verify_dense_properties(
            jax.lax.stop_gradient(matrix),
            policy=DensePropertyVerificationPolicy(
                require_hermitian=True,
                require_positive_semidefinite=True,
            ),
        )
        target_scale = _covariance_mean_diagonal(matrix)
        rho = _compute_intensity(
            self.method,
            matrix,
            target_scale,
            dimension,
            count,
            self.loading,
            is_complex,
        )

        eye = jnp.eye(dimension, dtype=matrix.dtype)
        batch_ndim = matrix.ndim - 2
        if batch_ndim > 0:
            eye = jnp.broadcast_to(eye, (*matrix.shape[:-2], dimension, dimension))
        load = jnp.asarray(self.loading, dtype=real_dtype).astype(matrix.dtype)

        match self.method:
            case "diagonal-loading":
                shrunk = matrix + load * eye
            case "rblw" | "oas":
                rho_c = rho[..., None, None].astype(matrix.dtype)
                mu_c = target_scale[..., None, None].astype(matrix.dtype)
                one_c = jnp.asarray(1.0, dtype=real_dtype).astype(matrix.dtype)
                shrunk = (one_c - rho_c) * matrix + (rho_c * mu_c + load) * eye
            case _:
                assert_never(self.method)

        shrunk_evidence = verify_dense_properties(
            jax.lax.stop_gradient(shrunk),
            policy=DensePropertyVerificationPolicy(
                require_hermitian=True,
                require_positive_definite=True,
            ),
        )
        finite = (
            input_evidence.finite
            & shrunk_evidence.finite
            & jnp.isfinite(rho)
            & jnp.isfinite(target_scale)
        )
        successful = input_evidence.successful & shrunk_evidence.successful & finite

        cholesky_factor: Array | None = None
        if self.compute_cholesky:
            cholesky_factor, chol_invalid = _cholesky_factor(shrunk)
            successful = successful & (~chol_invalid)

        condition_number = jnp.where(
            shrunk_evidence.positive_definite,
            shrunk_evidence.condition_estimate,
            jnp.asarray(math.inf, dtype=real_dtype),
        ).astype(real_dtype)

        return CovarianceShrinkageResult(
            shrunk_covariance=shrunk,
            shrinkage_intensity=rho.astype(real_dtype),
            target_scale=target_scale.astype(real_dtype),
            cholesky_factor=cholesky_factor,
            condition_number=condition_number,
            finite=finite,
            successful=successful,
            property_evidence=shrunk_evidence,
            plan_id=self.plan_id,
        )


def shrink_covariance(
    sample_covariance: ArrayLike,
    sample_count: int,
    /,
    *,
    method: ShrinkageEstimatorKind = "oas",
    loading: float = 0.0,
    compute_cholesky: bool = False,
) -> CovarianceShrinkageResult:
    """Apply RBLW, OAS, or diagonal-loading shrinkage to a Hermitian covariance."""
    plan = CovarianceShrinkagePlan(
        method=method,
        loading=loading,
        compute_cholesky=compute_cholesky,
    )
    return plan.evaluate(sample_covariance, sample_count)


__all__ = [
    "CovarianceShrinkagePlan",
    "CovarianceShrinkageResult",
    "ShrinkageEstimatorKind",
    "shrink_covariance",
]
