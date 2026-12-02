#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from numbers import Integral
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax import ein
from phydrax.typing import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import parse
from ._dense_pseudoinverse import fixed_rank_pseudoinverse_value
from ._materialization import MaterializationPolicy
from ._operators import AbstractLinearOperator, DenseLinearOperator
from ._policies import (
    DenseCholesky,
    DenseLU,
    DenseQR,
    DenseSVD,
    DifferentiationPolicy,
    FailurePolicy,
    LinearDerivativeSolvePolicy,
    LinearSolvePolicy,
    MixedPrecisionPolicy,
    RankPolicy,
    SolveResourcePolicy,
    TolerancePolicy,
)
from ._prepared import PreparedLinearSolve
from ._problems import LeastSquaresProblem, LinearSystem, MinimumNormProblem
from ._properties import OperatorProperties
from ._rank import numerical_rank_data
from ._results import (
    LinearSolveDiagnostics,
    LinearSolveProvenance,
    LinearSolveResult,
    LinearSolveStatus,
    MatrixInversionResult,
)
from ._spaces import AbstractVectorSpace, ArraySpace, RHSLayout
from ._subspaces import LinearSubspace
from .backends._jax_dense import (
    dense_lu_slogdet,
    DenseCholeskyState,
    DenseLUState,
    DenseQRState,
    DenseSVDState,
    solve_dense_transformed,
)


FactorizationKind: TypeAlias = Literal["auto", "lu", "cholesky", "qr", "svd"]


class FactorizationPolicy(StrictModule):
    """Dense factorization choice with explicit rank and resource policies."""

    kind: FactorizationKind = eqx.field(static=True)
    rank: RankPolicy
    tolerance: TolerancePolicy
    materialization: MaterializationPolicy
    differentiation: DifferentiationPolicy
    derivative_solve: LinearDerivativeSolvePolicy
    failure: FailurePolicy
    resources: SolveResourcePolicy
    precision: MixedPrecisionPolicy | None

    def __init__(
        self,
        kind: FactorizationKind = "auto",
        /,
        *,
        rank: RankPolicy | None = None,
        tolerance: TolerancePolicy | None = None,
        materialization: MaterializationPolicy | None = None,
        differentiation: DifferentiationPolicy | None = None,
        derivative_solve: LinearDerivativeSolvePolicy | None = None,
        failure: FailurePolicy | None = None,
        resources: SolveResourcePolicy | None = None,
        precision: MixedPrecisionPolicy | None = None,
    ) -> None:
        kind = parse(kind, FactorizationKind, "kind")
        self.kind = kind
        self.rank = RankPolicy() if rank is None else rank
        self.tolerance = TolerancePolicy() if tolerance is None else tolerance
        self.materialization = (
            MaterializationPolicy() if materialization is None else materialization
        )
        differentiation_ = (
            DifferentiationPolicy("mathematical")
            if differentiation is None
            else differentiation
        )
        if not isinstance(differentiation_, DifferentiationPolicy):
            raise TypeError("differentiation must be a DifferentiationPolicy or None.")
        self.differentiation = differentiation_
        derivative_solve_ = (
            LinearDerivativeSolvePolicy()
            if derivative_solve is None
            else derivative_solve
        )
        if not isinstance(derivative_solve_, LinearDerivativeSolvePolicy):
            raise TypeError(
                "derivative_solve must be a LinearDerivativeSolvePolicy or None."
            )
        self.derivative_solve = derivative_solve_
        self.failure = FailurePolicy() if failure is None else failure
        self.resources = SolveResourcePolicy() if resources is None else resources
        self.precision = precision


def factorization_policy_from_linear_solve(
    policy: LinearSolvePolicy,
    kind: FactorizationKind,
    /,
) -> FactorizationPolicy:
    """Preserve one solve policy's numerical contracts for dense factorization."""
    if not isinstance(policy, LinearSolvePolicy):
        raise TypeError("policy must be a LinearSolvePolicy.")
    return FactorizationPolicy(
        kind,
        rank=policy.rank,
        tolerance=policy.tolerance,
        materialization=policy.materialization,
        differentiation=policy.differentiation,
        derivative_solve=policy.derivative_solve,
        failure=policy.failure,
        resources=policy.resources,
        precision=policy.precision,
    )


class FactorizationCapabilities(StrictModule):
    solve: bool = eqx.field(static=True)
    transpose_solve: bool = eqx.field(static=True)
    adjoint_solve: bool = eqx.field(static=True)
    rank: bool = eqx.field(static=True)
    singular_values: bool = eqx.field(static=True)
    determinant: bool = eqx.field(static=True)
    pseudodeterminant: bool = eqx.field(static=True)
    nullspaces: bool = eqx.field(static=True)
    inverse_materialization: bool = eqx.field(static=True)
    pseudoinverse_materialization: bool = eqx.field(static=True)


class PreparedFactorization(StrictModule):
    """Reusable dense numerical factorization with truthful capabilities."""

    operator: AbstractLinearOperator
    prepared_solve: PreparedLinearSolve
    policy: FactorizationPolicy
    capabilities: FactorizationCapabilities
    factorization_id: str = eqx.field(static=True)

    def __init__(
        self,
        operator: AbstractLinearOperator,
        prepared_solve: PreparedLinearSolve,
        policy: FactorizationPolicy,
        capabilities: FactorizationCapabilities,
        /,
    ) -> None:
        self.operator = operator
        self.prepared_solve = prepared_solve
        self.policy = policy
        self.capabilities = capabilities
        numeric_version = prepared_solve.numeric_version
        version_id = (
            "traced"
            if isinstance(numeric_version, jax_core.Tracer)
            else int(numeric_version)
        )
        self.factorization_id = canonical_fingerprint(
            {
                "kind": "prepared-factorization",
                "plan": prepared_solve.plan.plan_id,
                "operator": operator.operator_id,
                "numeric_version": version_id,
            }
        )

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.operator.batch_shape

    def solve(
        self, rhs: PyTree[Any], /, *, rhs_layout: RHSLayout | None = None
    ) -> LinearSolveResult:
        from ._runtime import solve

        return solve(self.prepared_solve, rhs, rhs_layout=rhs_layout)

    def solve_transpose(
        self, rhs: PyTree[Any], /, *, rhs_layout: RHSLayout | None = None
    ) -> LinearSolveResult:
        if not self.capabilities.transpose_solve:
            raise ValueError("This factorization does not support transpose solves.")
        from ._runtime import solve_transpose

        return solve_transpose(self.prepared_solve, rhs, rhs_layout=rhs_layout)

    def solve_adjoint(
        self, rhs: PyTree[Any], /, *, rhs_layout: RHSLayout | None = None
    ) -> LinearSolveResult:
        if not self.capabilities.adjoint_solve:
            raise ValueError("This factorization does not support adjoint solves.")
        from ._runtime import solve_adjoint

        return solve_adjoint(self.prepared_solve, rhs, rhs_layout=rhs_layout)

    def inverse_columns(
        self,
        indices: ArrayLike,
        /,
        *,
        max_workspace_bytes: int,
    ) -> LinearSolveResult:
        """Solve selected inverse columns without constructing a dense identity.

        The bound covers the selected identity columns and the native solve
        workspace estimate. It excludes retained factors and opaque backend
        scratch, and does not claim a compiler peak-memory guarantee.
        """
        if not isinstance(max_workspace_bytes, Integral) or isinstance(
            max_workspace_bytes, bool
        ):
            raise TypeError("max_workspace_bytes must be an integer.")
        if max_workspace_bytes < 1:
            raise ValueError("max_workspace_bytes must be positive.")
        if not self.capabilities.inverse_materialization:
            raise ValueError("This factorization cannot solve inverse columns.")
        if (
            self.batch_shape
            or not isinstance(self.operator.source, ArraySpace)
            or not isinstance(self.operator.target, ArraySpace)
        ):
            raise ValueError("Inverse columns require an unbatched array operator.")
        if self.operator.source.size != self.operator.target.size:
            raise ValueError("Inverse columns require a square operator.")
        columns = jnp.asarray(indices)
        if columns.ndim != 1 or columns.size == 0:
            raise ValueError("Inverse column indices must be a nonempty vector.")
        if not jnp.issubdtype(columns.dtype, jnp.integer):
            raise TypeError("Inverse column indices must have integer dtype.")
        size = self.operator.source.size
        # The native runtime uses the last candidate as its selected estimate.
        estimate = self.prepared_solve.plan.candidates[-1]
        itemsize = jnp.dtype(self.operator.target.dtype).itemsize
        required = columns.size * (
            size * itemsize
            + estimate.solve_workspace_bytes_per_rhs
            + estimate.preconditioner_apply_workspace_bytes_per_rhs
        )
        if max_workspace_bytes < required:
            raise ValueError(
                f"Inverse columns require {required} workspace bytes, exceeding "
                f"the limit {max_workspace_bytes}."
            )
        columns = eqx.error_if(
            columns,
            jnp.any(columns < 0) | jnp.any(columns >= size),
            "Inverse column indices are outside the operator domain.",
        )
        # Validated indices lie in [0, size), so they convert losslessly to the
        # row-index dtype whatever integer dtype the caller supplied.
        rows = jnp.arange(size)
        right = (rows[:, None] == columns.astype(rows.dtype)[None, :]).astype(
            self.operator.target.dtype
        )
        right = right.reshape(self.operator.target.shape + (columns.size,))
        return self.solve(right, rhs_layout=RHSLayout((columns.size,)))

    def materialize_inverse(self, /) -> MatrixInversionResult:
        if not self.capabilities.inverse_materialization:
            raise ValueError("This factorization cannot materialize an inverse.")
        if self.operator.source.size != self.operator.target.size:
            raise ValueError("A matrix inverse requires a square operator.")
        return _materialize_with_identity(self, operation="inverse")

    def materialize_pseudoinverse(self, /) -> MatrixInversionResult:
        if not self.capabilities.pseudoinverse_materialization:
            raise ValueError("This factorization cannot materialize a pseudoinverse.")
        return _materialize_with_identity(self, operation="pseudoinverse")

    def rank(self, /) -> Array:
        if not self.capabilities.rank:
            raise ValueError("This factorization does not report numerical rank.")
        state = self.prepared_solve.state
        if isinstance(state, (DenseQRState, DenseSVDState)):
            return state.rank
        if isinstance(state, DenseLUState):
            size = jnp.asarray(state.factor.shape[-1], dtype=jnp.int32)
            return jnp.where(state.singular, jnp.asarray(-1, dtype=jnp.int32), size)
        if isinstance(state, DenseCholeskyState):
            size = jnp.asarray(state.factor.shape[-1], dtype=jnp.int32)
            return jnp.where(state.invalid, jnp.asarray(-1, dtype=jnp.int32), size)
        raise TypeError(f"Unsupported factorization state {type(state).__name__}.")

    def singular_values(self, /) -> Array:
        if not self.capabilities.singular_values:
            raise ValueError("This factorization does not expose singular values.")
        state = self.prepared_solve.state
        if not isinstance(state, DenseSVDState):
            raise TypeError("Singular-value capability requires a dense SVD state.")
        return state.reported_singular_values

    def determinant_sign(self, /) -> Array:
        if not self.capabilities.determinant:
            raise ValueError("This factorization does not define a determinant.")
        state = self.prepared_solve.state
        if isinstance(state, (DenseLUState, DenseCholeskyState)):
            return _prepared_slogdet(self)[0]
        return jnp.linalg.slogdet(_state_matrix(state))[0]

    def log_abs_determinant(self, /) -> Array:
        if not self.capabilities.determinant:
            raise ValueError("This factorization does not define a determinant.")
        state = self.prepared_solve.state
        if isinstance(state, (DenseLUState, DenseCholeskyState)):
            return _prepared_slogdet(self)[1]
        return jnp.linalg.slogdet(_state_matrix(state))[1]

    def log_pseudodeterminant(self, /) -> Array:
        if not self.capabilities.pseudodeterminant:
            raise ValueError("This factorization does not define a pseudodeterminant.")
        state = self.prepared_solve.state
        if not isinstance(state, DenseSVDState):
            raise TypeError("Pseudodeterminant capability requires a dense SVD state.")
        safe = jnp.where(state.retained, state.singular_values, 1)
        return jnp.sum(jnp.where(state.retained, jnp.log(safe), 0), axis=-1)

    def right_nullspace(self, /) -> LinearSubspace:
        if not self.capabilities.nullspaces:
            raise ValueError("This factorization does not expose nullspaces.")
        return _nullspace(self, right=True)

    def left_nullspace(self, /) -> LinearSubspace:
        if not self.capabilities.nullspaces:
            raise ValueError("This factorization does not expose nullspaces.")
        return _nullspace(self, right=False)


def factorize(
    operator: AbstractLinearOperator,
    policy: FactorizationPolicy | None = None,
    /,
) -> PreparedFactorization:
    """Materialize and prepare one reusable dense factorization."""
    if not isinstance(operator, AbstractLinearOperator):
        raise TypeError("operator must be an AbstractLinearOperator.")
    policy_ = FactorizationPolicy() if policy is None else policy
    if not isinstance(policy_, FactorizationPolicy):
        raise TypeError("policy must be a FactorizationPolicy or None.")
    rows, columns = operator.target.size, operator.source.size
    kind = policy_.kind
    if kind == "auto":
        kind = (
            "cholesky"
            if rows == columns and operator.properties.certifies("positive_definite")
            else "lu"
            if rows == columns
            else "svd"
        )
    if kind in ("lu", "cholesky") and rows != columns:
        raise ValueError(f"{kind} factorization requires a square operator.")
    if kind == "qr" and rows < columns:
        raise ValueError("QR factorization requires at least as many rows as columns.")
    methods = {
        "lu": DenseLU(),
        "cholesky": DenseCholesky(),
        "qr": DenseQR(),
        "svd": DenseSVD(),
    }
    method = methods[kind]
    if kind in ("lu", "cholesky"):
        problem = LinearSystem(operator)
    elif kind == "svd" and rows < columns:
        problem = MinimumNormProblem(operator)
    else:
        problem = LeastSquaresProblem(operator)
    solve_policy = LinearSolvePolicy(
        method,
        tolerance=policy_.tolerance,
        rank=policy_.rank,
        materialization=policy_.materialization,
        differentiation=policy_.differentiation,
        derivative_solve=policy_.derivative_solve,
        failure=policy_.failure,
        resources=policy_.resources,
        precision=policy_.precision,
    )
    from ._runtime import prepare

    prepared = prepare(problem, solve_policy)
    direct_solve = isinstance(prepared.state, (DenseLUState, DenseCholeskyState))
    svd = isinstance(prepared.state, DenseSVDState)
    capabilities = FactorizationCapabilities(
        solve=True,
        transpose_solve=direct_solve,
        adjoint_solve=direct_solve,
        rank=isinstance(
            prepared.state,
            (DenseLUState, DenseCholeskyState, DenseQRState, DenseSVDState),
        ),
        singular_values=svd,
        determinant=rows == columns,
        pseudodeterminant=svd,
        nullspaces=svd,
        inverse_materialization=direct_solve and rows == columns,
        pseudoinverse_materialization=svd,
    )
    return PreparedFactorization(operator, prepared, policy_, capabilities)


def inverse(
    matrix_or_operator: ArrayLike | AbstractLinearOperator,
    policy: FactorizationPolicy | None = None,
    /,
    *,
    properties: OperatorProperties | None = None,
) -> MatrixInversionResult:
    """Materialize an explicit inverse through one prepared dense factorization."""
    operator = _as_factorization_operator(matrix_or_operator, properties=properties)
    policy_ = FactorizationPolicy() if policy is None else policy
    if not isinstance(policy_, FactorizationPolicy):
        raise TypeError("policy must be a FactorizationPolicy or None.")
    if policy_.kind not in ("auto", "lu", "cholesky"):
        raise ValueError("inverse requires an auto, LU, or Cholesky factorization.")
    if policy_.differentiation.mode == "rhs-only":
        raise ValueError("rhs-only differentiation is not defined for an inverse matrix.")
    return factorize(operator, policy_).materialize_inverse()


def pseudoinverse(
    matrix_or_operator: ArrayLike | AbstractLinearOperator,
    policy: FactorizationPolicy | None = None,
    /,
    *,
    properties: OperatorProperties | None = None,
) -> MatrixInversionResult:
    """Materialize a Moore-Penrose pseudoinverse through a prepared dense SVD."""
    operator = _as_factorization_operator(matrix_or_operator, properties=properties)
    policy_ = FactorizationPolicy("svd") if policy is None else policy
    if not isinstance(policy_, FactorizationPolicy):
        raise TypeError("policy must be a FactorizationPolicy or None.")
    if policy_.kind not in ("auto", "svd"):
        raise ValueError("pseudoinverse requires an auto or SVD factorization.")
    if policy_.differentiation.mode == "rhs-only":
        raise ValueError(
            "rhs-only differentiation is not defined for a pseudoinverse matrix."
        )
    if policy_.kind == "auto":
        policy_ = FactorizationPolicy(
            "svd",
            rank=policy_.rank,
            tolerance=policy_.tolerance,
            materialization=policy_.materialization,
            differentiation=policy_.differentiation,
            derivative_solve=policy_.derivative_solve,
            failure=policy_.failure,
            resources=policy_.resources,
            precision=policy_.precision,
        )
    return factorize(operator, policy_).materialize_pseudoinverse()


def _as_factorization_operator(
    matrix_or_operator: ArrayLike | AbstractLinearOperator,
    /,
    *,
    properties: OperatorProperties | None,
) -> AbstractLinearOperator:
    if isinstance(matrix_or_operator, AbstractLinearOperator):
        if properties is not None:
            raise ValueError("properties must be declared on an operator input.")
        return matrix_or_operator
    return DenseLinearOperator(matrix_or_operator, properties=properties)


def _materialize_with_identity(
    factorization: PreparedFactorization,
    /,
    *,
    operation: Literal["inverse", "pseudoinverse"],
) -> MatrixInversionResult:
    state = factorization.prepared_solve.state
    if operation == "pseudoinverse" and isinstance(state, DenseSVDState):
        return _materialize_prepared_pseudoinverse(factorization, state)
    operator = factorization.operator
    target_size = operator.target.size
    dtype = _state_matrix(factorization.prepared_solve.state).dtype
    identity = jnp.eye(target_size, dtype=dtype)
    if isinstance(operator.target, ArraySpace):
        rhs = identity.reshape(operator.target.shape + (target_size,))
    else:
        rhs = jax.vmap(operator.target.unflatten, in_axes=1, out_axes=-1)(identity)

    from ._runtime import solve

    linear = solve(
        factorization.prepared_solve,
        rhs,
        rhs_layout=RHSLayout((target_size,)),
    )
    value = _canonical_matrix_value(operator, linear.value, target_size)
    if (
        operation == "inverse"
        and factorization.policy.differentiation.mode == "mathematical"
    ):
        value = _mathematical_inverse_value(
            _state_matrix(factorization.prepared_solve.state),
            value,
        )
    return _matrix_inversion_result(
        linear,
        value,
        factorization,
        operation=operation,
    )


def _materialize_prepared_pseudoinverse(
    factorization: PreparedFactorization,
    state: DenseSVDState,
    /,
) -> MatrixInversionResult:
    if state.source_projection is not None:
        raise ValueError(
            "Pseudoinverse materialization does not accept regularized rank projection."
        )
    if state.design.shape[-2] != state.target_size:
        raise ValueError("Pseudoinverse materialization does not accept regularization.")
    safe = jnp.where(
        state.retained,
        state.singular_values,
        jnp.ones_like(state.singular_values),
    )
    reciprocal = jnp.where(state.retained, 1.0 / safe, 0.0)
    right = jnp.conj(jnp.swapaxes(state.vh, -1, -2))
    reduced_value = jnp.matmul(
        right * reciprocal.astype(right.dtype)[..., None, :],
        jnp.conj(jnp.swapaxes(state.u, -1, -2)),
        precision=jax.lax.Precision.HIGHEST,
    )
    reduced_value = fixed_rank_pseudoinverse_value(
        state.design,
        reduced_value,
        state.hermitian,
    )
    value = reduced_value
    if state.source_inverse_square_root is not None:
        value = state.source_inverse_square_root.astype(value.dtype)[..., :, None] * value
    if state.square_root_weights is not None:
        value = value * state.square_root_weights.astype(value.dtype)[..., None, :]

    matrix = state.original_matrix
    residual = (
        jnp.matmul(
            jnp.matmul(matrix, value, precision=jax.lax.Precision.HIGHEST),
            matrix,
            precision=jax.lax.Precision.HIGHEST,
        )
        - matrix
    )
    residual_norm = jnp.sqrt(jnp.sum(jnp.abs(residual) ** 2, axis=(-2, -1)))
    matrix_norm = jnp.sqrt(jnp.sum(jnp.abs(matrix) ** 2, axis=(-2, -1)))
    tiny = jnp.asarray(jnp.finfo(matrix.real.dtype).tiny, dtype=matrix.real.dtype)
    relative_residual = residual_norm / jnp.maximum(matrix_norm, tiny)
    tolerance = factorization.policy.tolerance
    threshold = (
        jnp.asarray(
            tolerance.absolute,
            dtype=matrix.real.dtype,
        )
        + jnp.asarray(tolerance.relative, dtype=matrix.real.dtype) * matrix_norm
    )
    input_finite = jnp.all(jnp.isfinite(matrix), axis=(-2, -1))
    output_finite = jnp.all(jnp.isfinite(value), axis=(-2, -1))
    required_rank = min(matrix.shape[-2], matrix.shape[-1])
    rank_deficient = state.rank < required_rank
    status = jnp.zeros(matrix.shape[:-2], dtype=jnp.int32)
    status = jnp.where(
        ~input_finite,
        int(LinearSolveStatus.NONFINITE_INPUT),
        status,
    )
    status = jnp.where(
        (status == 0) & ~output_finite,
        int(LinearSolveStatus.NONFINITE_OUTPUT),
        status,
    )
    status = jnp.where(
        (status == 0) & factorization.policy.rank.require_full_rank & rank_deficient,
        int(LinearSolveStatus.RANK_DEFICIENT),
        status,
    )
    status = jnp.where(
        (status == 0) & (residual_norm > threshold),
        int(LinearSolveStatus.RESIDUAL_TOO_LARGE),
        status,
    )
    rank_data = numerical_rank_data(
        state.reported_singular_values,
        matrix.shape[-2],
        matrix.shape[-1],
        factorization.policy.rank,
    )
    diagnostics = LinearSolveDiagnostics(
        residual_norm=residual_norm,
        relative_residual=relative_residual,
        normal_residual_norm=residual_norm,
        rank=state.rank,
        condition_estimate=state.condition_estimate,
        finite=input_finite & output_finite,
        converged=status == int(LinearSolveStatus.SUCCESS),
        singular_values=state.reported_singular_values,
        rank_cutoff=rank_data.cutoff,
    )
    prepared = factorization.prepared_solve
    plan = prepared.plan
    provenance = LinearSolveProvenance(
        backend=plan.backend,
        method=plan.method,
        plan_id=plan.plan_id,
        problem_id=prepared.problem.problem_id,
        reason=plan.reason,
        rejected=plan.rejected,
        prepared=True,
        rhs_mode="pseudo-block",
        operator_numeric_version=prepared.numeric_version,
        requested_precision=factorization.policy.precision,
    )
    if factorization.policy.failure.mode == "error":
        value = eqx.error_if(
            value,
            jnp.any(status != int(LinearSolveStatus.SUCCESS)),
            "Pseudoinverse materialization failed.",
        )
    return MatrixInversionResult(
        value,
        status,
        diagnostics,
        provenance,
        "pseudoinverse",
    )


def _prepared_slogdet(
    factorization: PreparedFactorization,
    /,
) -> tuple[Array, Array]:
    state = factorization.prepared_solve.state
    if isinstance(state, DenseLUState):
        sign, log_abs = dense_lu_slogdet(state)
    elif isinstance(state, DenseCholeskyState):
        diagonal = jnp.abs(jnp.diagonal(state.factor, axis1=-2, axis2=-1))
        log_abs = jnp.where(
            state.invalid, jnp.nan, 2 * jnp.sum(jnp.log(diagonal), axis=-1)
        )
        sign = jnp.where(state.invalid, jnp.nan, jnp.ones_like(log_abs)).astype(
            state.matrix.dtype
        )
    else:
        raise TypeError("Prepared determinant evaluation requires LU or Cholesky.")
    if factorization.policy.differentiation.mode == "mathematical":
        return _mathematical_factor_slogdet(
            state,
            factorization.prepared_solve.plan,
            sign,
            log_abs,
        )
    return sign, log_abs


@eqx.filter_custom_jvp
def _mathematical_factor_slogdet(
    state: DenseLUState | DenseCholeskyState,
    plan: Any,
    sign: Array,
    log_abs: Array,
    /,
) -> tuple[Array, Array]:
    del state, plan
    return sign, log_abs


@_mathematical_factor_slogdet.def_jvp
def _mathematical_factor_slogdet_jvp(
    primals: tuple[DenseLUState | DenseCholeskyState, Any, Array, Array],
    tangents: tuple[DenseLUState | DenseCholeskyState, object, object, object],
) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
    state, plan, sign, log_abs = primals
    state_tangent, _, _, _ = tangents
    if state.matrix is None or state_tangent.matrix is None:
        raise ValueError(
            "Mathematical log-determinant differentiation requires the original dense matrix."
        )
    transpose_rhs = jnp.swapaxes(state_tangent.matrix, -1, -2)
    solved = solve_dense_transformed(
        state,
        transpose_rhs,
        plan,
        adjoint=False,
    ).value
    regular = (
        (sign != 0)
        & jnp.isfinite(sign)
        & jnp.all(jnp.isfinite(state.matrix), axis=(-2, -1))
        & jnp.all(jnp.isfinite(state.factor), axis=(-2, -1))
    )
    solved = jnp.where(
        regular[..., None, None],
        solved,
        jnp.zeros_like(solved),
    )
    logarithmic_tangent = ein.contract("...ii->...", solved)
    log_abs_tangent = jnp.real(logarithmic_tangent)
    if jnp.issubdtype(sign.dtype, jnp.complexfloating):
        sign_tangent = sign * (logarithmic_tangent - jnp.real(logarithmic_tangent))
    else:
        sign_tangent = jnp.zeros_like(sign)
    return (sign, log_abs), (sign_tangent, log_abs_tangent)


@jax.custom_jvp
def _mathematical_inverse_value(matrix: Array, value: Array, /) -> Array:
    del matrix
    return value


@_mathematical_inverse_value.defjvp
def _mathematical_inverse_value_jvp(
    primals: tuple[Array, Array], tangents: tuple[Array, Array]
) -> tuple[Array, Array]:
    _, value = primals
    matrix_tangent, _ = tangents
    return value, -value @ matrix_tangent @ value


def _canonical_matrix_value(
    operator: AbstractLinearOperator,
    value: PyTree[Array],
    rhs_count: int,
    /,
) -> Array:
    if isinstance(operator.source, ArraySpace):
        return jnp.asarray(value).reshape(
            operator.batch_shape + (operator.source.size, rhs_count)
        )
    if operator.batch_shape:
        raise TypeError("Batched matrix inversion requires ArraySpace values.")
    return jax.vmap(operator.source.flatten, in_axes=-1, out_axes=1)(value)


def _matrix_inversion_result(
    linear: LinearSolveResult,
    value: Array,
    factorization: PreparedFactorization,
    /,
    *,
    operation: Literal["inverse", "pseudoinverse"],
) -> MatrixInversionResult:
    status = _collapse_matrix_status(linear.status)
    diagnostics = linear.diagnostics
    condition_estimate = diagnostics.condition_estimate[..., 0]
    if operation == "inverse":
        matrix = _state_matrix(factorization.prepared_solve.state)
        matrix_norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=-1), axis=-1)
        inverse_norm = jnp.max(jnp.sum(jnp.abs(value), axis=-1), axis=-1)
        condition_estimate = matrix_norm * inverse_norm
        precision = factorization.policy.precision
        if precision is not None and precision.condition_limit is not None:
            status = jnp.where(
                (status == 0) & (condition_estimate > precision.condition_limit),
                int(LinearSolveStatus.CONDITION_LIMIT_REACHED),
                status,
            )
    singular_values = diagnostics.singular_values
    rank_cutoff = jnp.asarray(jnp.nan, dtype=jnp.real(value).dtype)
    if singular_values is not None:
        rank_data = numerical_rank_data(
            singular_values,
            factorization.operator.target.size,
            factorization.operator.source.size,
            factorization.policy.rank,
        )
        rank_cutoff = rank_data.cutoff
    matrix_diagnostics = LinearSolveDiagnostics(
        residual_norm=jnp.max(diagnostics.residual_norm, axis=-1),
        relative_residual=jnp.max(diagnostics.relative_residual, axis=-1),
        normal_residual_norm=jnp.max(
            diagnostics.normal_residual_norm,
            axis=-1,
        ),
        iterations=jnp.max(diagnostics.iterations, axis=-1),
        rank=diagnostics.rank[..., 0],
        condition_estimate=condition_estimate,
        finite=jnp.all(diagnostics.finite, axis=-1),
        converged=status == int(LinearSolveStatus.SUCCESS),
        singular_values=singular_values,
        rank_cutoff=rank_cutoff,
        compatibility_residual=jnp.max(
            diagnostics.compatibility_residual,
            axis=-1,
        ),
        gauge_residual=jnp.max(diagnostics.gauge_residual, axis=-1),
        nullity=diagnostics.nullity[..., 0],
        matvec_count=jnp.max(diagnostics.matvec_count, axis=-1),
        adjoint_matvec_count=jnp.max(
            diagnostics.adjoint_matvec_count,
            axis=-1,
        ),
        effective_block_rank=jnp.max(
            diagnostics.effective_block_rank,
            axis=-1,
        ),
        deflated_rhs_count=jnp.max(
            diagnostics.deflated_rhs_count,
            axis=-1,
        ),
        refinement_steps=jnp.max(diagnostics.refinement_steps, axis=-1),
    )
    return MatrixInversionResult(
        value,
        status,
        matrix_diagnostics,
        linear.provenance,
        operation,
    )


def _collapse_matrix_status(status: Array, /) -> Array:
    values = jnp.asarray(status, dtype=jnp.int32)
    collapsed = jnp.zeros(values.shape[:-1], dtype=jnp.int32)
    priority = (
        LinearSolveStatus.MAXIMUM_STEPS_REACHED,
        LinearSolveStatus.STAGNATION,
        LinearSolveStatus.BREAKDOWN,
        LinearSolveStatus.CAPABILITY_REJECTED,
        LinearSolveStatus.INCOMPATIBLE_STRUCTURE,
        LinearSolveStatus.ADJOINT_FAILED,
        LinearSolveStatus.RESIDUAL_TOO_LARGE,
        LinearSolveStatus.CONDITION_LIMIT_REACHED,
        LinearSolveStatus.NONFINITE_OUTPUT,
        LinearSolveStatus.RANK_DEFICIENT,
        LinearSolveStatus.SINGULAR,
        LinearSolveStatus.NONFINITE_INPUT,
    )
    for code in priority:
        collapsed = jnp.where(
            jnp.any(values == int(code), axis=-1),
            int(code),
            collapsed,
        )
    return collapsed


def refresh_factorization(
    factorization: PreparedFactorization,
    operator: AbstractLinearOperator,
    /,
) -> PreparedFactorization:
    """Refresh numerical factors while preserving the symbolic plan and versioning."""
    if not isinstance(factorization, PreparedFactorization):
        raise TypeError("factorization must be a PreparedFactorization.")
    if not isinstance(operator, AbstractLinearOperator):
        raise TypeError("operator must be an AbstractLinearOperator.")
    if operator.batch_shape != factorization.batch_shape:
        raise ValueError("Factorization refresh requires an unchanged batch shape.")
    previous_problem = factorization.prepared_solve.problem
    if isinstance(previous_problem, LinearSystem):
        problem = LinearSystem(operator, problem_id=previous_problem.problem_id)
    elif isinstance(previous_problem, LeastSquaresProblem):
        problem = LeastSquaresProblem(operator, problem_id=previous_problem.problem_id)
    else:
        problem = MinimumNormProblem(operator, problem_id=previous_problem.problem_id)
    from ._runtime import refresh

    prepared = refresh(factorization.prepared_solve, problem)
    return PreparedFactorization(
        operator,
        prepared,
        factorization.policy,
        factorization.capabilities,
    )


def _state_matrix(state: Any, /) -> Array:
    if isinstance(state, (DenseLUState, DenseCholeskyState)):
        if state.matrix is None:
            raise ValueError(
                "Factor-only DenseLUState does not retain the original matrix."
            )
        return state.matrix
    if isinstance(state, (DenseQRState, DenseSVDState)):
        return state.original_matrix
    raise TypeError(f"Unsupported factorization state {type(state).__name__}.")


def _nullspace(
    factorization: PreparedFactorization,
    /,
    *,
    right: bool,
) -> LinearSubspace:
    state = factorization.prepared_solve.state
    if not isinstance(state, DenseSVDState):
        raise TypeError("Nullspace extraction requires a dense SVD state.")
    matrix = state.original_matrix
    if right:
        kernel_operator = matrix
        space = factorization.operator.source
    else:
        target_metric = _riesz_matrix(factorization.operator.target)
        kernel_operator = jnp.conj(jnp.swapaxes(matrix, -1, -2)) @ target_metric
        space = factorization.operator.target
    batch_count = prod(factorization.batch_shape) if factorization.batch_shape else 1
    itemsize = matrix.dtype.itemsize
    basis_bytes = batch_count * space.size * space.size * itemsize
    workspace_bytes = (
        batch_count
        * (
            matrix.shape[-2] ** 2
            + matrix.shape[-1] ** 2
            + min(matrix.shape[-2], matrix.shape[-1])
        )
        * itemsize
    )
    if basis_bytes > factorization.policy.resources.factorization_bytes:
        raise ValueError(
            f"Nullspace basis requires {basis_bytes} bytes, exceeding the factorization budget."
        )
    if workspace_bytes > factorization.policy.resources.workspace_bytes:
        raise ValueError(
            f"Full nullspace SVD requires an estimated {workspace_bytes} "
            "workspace bytes, exceeding the workspace budget."
        )
    _, _, vh = jnp.linalg.svd(kernel_operator, full_matrices=True)
    vectors = jnp.conj(jnp.swapaxes(vh, -1, -2))
    rank = state.rank
    capacity = vectors.shape[-1]
    order = (jnp.arange(capacity, dtype=jnp.int32) + rank[..., None]) % capacity
    basis = jnp.take_along_axis(vectors, order[..., None, :], axis=-1)
    dimension = jnp.asarray(capacity, dtype=jnp.int32) - rank
    basis = _metric_orthonormalize(space, basis, dimension)
    return LinearSubspace(
        space,
        basis,
        dimension=dimension,
        orthonormal=True,
    )


def _riesz_matrix(space: AbstractVectorSpace, /) -> Array:
    coordinates = space.flatten(space.zeros())
    basis = jnp.eye(space.size, dtype=coordinates.dtype)
    return jax.vmap(
        lambda column: space.flatten(space.riesz(space.unflatten(column))),
        in_axes=1,
        out_axes=1,
    )(basis)


def _metric_orthonormalize(
    space: AbstractVectorSpace,
    basis: Array,
    dimension: Array,
    /,
) -> Array:
    batch_shape = basis.shape[:-2]
    capacity = basis.shape[-1]
    active = jnp.arange(capacity, dtype=dimension.dtype) < dimension[..., None]
    masked = jnp.where(active[..., None, :], basis, 0)
    batch_count = prod(batch_shape) if batch_shape else 1
    flattened = masked.reshape((batch_count, space.size, capacity))
    dimensions = dimension.reshape((batch_count,))

    def orthonormalize_one(columns: Array, active_dimension: Array) -> Array:
        active_columns = (
            jnp.arange(capacity, dtype=active_dimension.dtype) < active_dimension
        )

        def inner(left: Array, right: Array) -> Array:
            return space.inner(space.unflatten(left), space.unflatten(right))

        gram = jax.vmap(
            lambda left: jax.vmap(lambda right: inner(left, right), in_axes=1)(columns),
            in_axes=1,
        )(columns)
        gram = 0.5 * (gram + jnp.conj(jnp.swapaxes(gram, -1, -2)))
        gram = gram + jnp.diag((~active_columns).astype(gram.dtype))
        factor = jnp.linalg.cholesky(gram)
        return jsp.linalg.solve_triangular(
            jnp.conj(factor),
            columns.T,
            lower=True,
        ).T

    return jax.vmap(orthonormalize_one)(flattened, dimensions).reshape(basis.shape)


__all__ = [
    "FactorizationCapabilities",
    "FactorizationKind",
    "FactorizationPolicy",
    "PreparedFactorization",
    "factorization_policy_from_linear_solve",
    "factorize",
    "inverse",
    "pseudoinverse",
    "refresh_factorization",
]
