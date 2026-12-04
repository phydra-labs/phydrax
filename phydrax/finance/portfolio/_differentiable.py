#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end differentiable portfolio optimization layers over native Phydrax substrates.

Composes :mod:`phydrax.finance.portfolio._compile`, :mod:`phydrax.optim`, and
:mod:`phydrax.linalg` to expose implicit first-order sensitivities of constrained
portfolio weights with respect to expected returns, dense covariance matrices,
and reference weights:

- ``"qp_implicit"``: pure-JAX forward, JVP, and VJP through
  :func:`phydrax.optim.solve_quadratic_program_primal` and
  :func:`phydrax.optim.prepare_qp_sensitivity`.
- ``"conic_dense"``: projection-KKT sensitivities over dense conic programs
  (including SOCP, ``WassersteinDROObjective``, ``PowerImpactTerm``, and CVaR)
  via :func:`phydrax.optim.prepare_conic_sensitivity`.
- ``"conic_matrix_free"``: matrix-free iterative KKT sensitivities over sparse
  or dense conic programs with Weyl-verified stability certificates.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._bounds import Bounds
from ..._strict import StrictModule
from ..._validation import finite_real_scalar
from ...linalg import (
    AbstractSparseLinearOperator,
    adjoint,
    ArraySpace,
    certify_rectangular_rank,
    DenseLinearOperator,
    DenseSVD,
    FailureMode,
    FailurePolicy,
    FunctionLinearOperator,
    JacobianLinearOperator,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LSMR,
    MaterializationPolicy,
    OperatorProperties,
    solve as solve_linear,
    StabilityLowerBound,
    TolerancePolicy,
)
from ...linalg.eigen import (
    Eigenproblem,
    eigensolve,
    EigenSolvePolicy,
    EigenTolerancePolicy,
    RestartedLanczos,
)
from ...linalg.svd import SVDSolvePolicy
from ...optim import (
    bind_convex_numeric,
    conic_primal_jvp,
    conic_primal_vjp,
    ConicActiveSetEvidence,
    ConicGeneralizedDerivativePolicy,
    ConicProgram,
    ConicProgramData,
    ConicSensitivityStatus,
    ConvexDifferentiationPolicy,
    ConvexProgramExecution,
    ConvexProgramTemplate,
    ConvexSolvePolicy,
    ConvexTermination,
    DensePrimalDualQP,
    LinearProgram,
    MixedIntegerProgram,
    NativeHomogeneousConic,
    NonnegativeCone,
    PowerCone,
    prepare_conic_sensitivity,
    prepare_convex_template,
    prepare_qp_sensitivity,
    PreparedConicSensitivity,
    PreparedConvexProgram,
    PreparedMatrixFreeConicSensitivity,
    ProductCone,
    QuadraticProgram,
    solve_prepared_convex_program,
    solve_quadratic_program_primal,
    ZeroCone,
)
from ...sparse import EdgeRelation, SparseCoordinateOperator, SparseLinearMap
from ...typing import checked, parse
from ._compile import (
    compile_portfolio_problem,
    PortfolioCompiled,
    PortfolioLowering,
    PortfolioPlan,
    PortfolioProgramKind,
)
from ._objectives import (
    CVaRObjective,
    EVaRObjective,
    KLDivergenceRobustObjective,
    MeanVarianceObjective,
    SpectralRiskObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)
from ._problem import PortfolioProblem


type PortfolioDifferentiationMode = Literal[
    "qp_implicit",
    "conic_dense",
    "conic_matrix_free",
]

type _ConicSensitivity = PreparedConicSensitivity | PreparedMatrixFreeConicSensitivity
type _StabilityBuilder = Callable[[JacobianLinearOperator], StabilityLowerBound]


@final
class _PortfolioKKTStability(StrictModule):
    """Weyl-verified smallest singular value for explicit SVD opt-in."""

    policy: SVDSolvePolicy

    def __call__(self, operator: JacobianLinearOperator, /) -> StabilityLowerBound:
        certificate = certify_rectangular_rank(operator, self.policy)
        if certificate.route == "unavailable":
            raise ValueError(
                f"KKT stability certification unavailable ({certificate.reason}); "
                "supply an explicit stability builder or enlarge the SVD budget."
            )
        bound = (
            certificate.smallest_retained_singular_value
            - certificate.singular_value_error_bound
        )
        regular = (
            certificate.fixed_rank
            & (certificate.rank == operator.source.size)
            & jnp.isfinite(bound)
            & (bound > 0.0)
        )
        return StabilityLowerBound(
            operator,
            jnp.where(regular, bound, jnp.asarray(0.0, dtype=bound.dtype)),
            evidence="verified",
        )


@final
class _MatrixFreeLanczosKKTStability(StrictModule):
    """Matrix-free RestartedLanczos lower bound on ``sigma_min(J)`` via ``J^T J``."""

    max_steps: int = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    seed: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_steps: int = 300,
        relative_tolerance: float = 1e-7,
        absolute_tolerance: float = 1e-10,
        seed: int = 0,
    ) -> None:
        self.max_steps = max_steps
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance
        self.seed = seed

    def __call__(self, operator: JacobianLinearOperator, /) -> StabilityLowerBound:
        size = operator.source.size
        dtype = operator.source.flatten(operator.source.zeros()).dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        if size == 1:
            unit = operator.source.unflatten(jnp.ones((1,), dtype=dtype))
            image = operator.target.flatten(operator.mv(unit))
            sigma = jnp.linalg.norm(image)
            valid_sigma = jnp.where(jnp.isfinite(sigma) & (sigma > zero), sigma, zero)
            return StabilityLowerBound(operator, valid_sigma, evidence="verified")
        adj = adjoint(operator)
        normal_op = FunctionLinearOperator(
            lambda vector: adj.mv(operator.mv(vector)),
            source=operator.source,
            target=operator.source,
            transpose_action=lambda vector: adj.mv(operator.mv(vector)),
            properties=OperatorProperties(
                self_adjoint=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_semidefinite": "construction",
                },
            ),
            operator_id=f"normal:{operator.operator_id}",
        )
        subspace = min(size, max(16, min(48, size)))
        restart = max(1, min(subspace // 2, subspace - 1))
        policy = EigenSolvePolicy(
            RestartedLanczos(
                subspace_dimension=subspace,
                restart_dimension=restart,
            ),
            count=1,
            which="smallest-algebraic",
            max_steps=self.max_steps,
            tolerance=EigenTolerancePolicy(
                relative=self.relative_tolerance,
                absolute=self.absolute_tolerance,
            ),
            materialization=MaterializationPolicy(
                max_entries=1, max_bytes=1, max_workspace_bytes=1
            ),
            key=jax.random.key(self.seed),
            failure=FailurePolicy("status"),
        )
        eigen_result = eigensolve(Eigenproblem(normal_op), policy=policy)
        lam_min = eigen_result.eigenvalues[0]
        res_norm = eigen_result.residual_norms[0]
        converged = eigen_result.successful & eigen_result.converged[0]
        lam_lb = lam_min - res_norm
        regular = converged & jnp.isfinite(lam_lb) & (lam_lb > zero)
        sigma_lb = jnp.where(
            regular,
            jnp.sqrt(jnp.where(regular, lam_lb, one)),
            zero,
        )
        return StabilityLowerBound(operator, sigma_lb, evidence="verified")


@final
class DifferentiablePortfolioResult(StrictModule):
    """Audited portfolio weights paired with first-order sensitivity evidence."""

    weights: Array
    compiled: PortfolioCompiled
    active_set: ConicActiveSetEvidence | None
    sensitivity_available: Array
    sensitivity_status: Array | None
    primal_vjp_expected_returns: Array | None
    primal_jvp_weights: Array | None
    kkt_residual: Array
    valid: Array


def _as_real_array(
    value: ArrayLike,
    name: str,
    /,
    *,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> Array:
    array = jnp.asarray(value)
    if not (
        jnp.issubdtype(array.dtype, jnp.floating)
        or jnp.issubdtype(array.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {array.shape}.")
    return array.astype(dtype)


def _max_abs(value: Array, /) -> Array:
    if value.size == 0:
        return jnp.asarray(0.0, dtype=value.dtype)
    return jnp.max(jnp.abs(value))


def _qp_to_conic(program: QuadraticProgram, /) -> ConicProgram:
    user_eq = program.num_user_equalities
    user_ineq = program.num_user_inequalities
    matrix = jnp.concatenate(
        (
            program.equality_matrix[..., :user_eq, :],
            program.inequality_matrix[..., :user_ineq, :],
        ),
        axis=-2,
    )
    rhs = jnp.concatenate(
        (
            program.equality_rhs[..., :user_eq],
            program.inequality_rhs[..., :user_ineq],
        ),
        axis=-1,
    )
    return ConicProgram(
        program.quadratic,
        program.linear,
        matrix,
        rhs,
        ProductCone((ZeroCone(user_eq), NonnegativeCone(user_ineq))),
        bounds=Bounds(program.lower_bounds, program.upper_bounds),
        problem_id=program.problem_id,
        convexity_evidence=program.convexity_evidence,
    )


def _extended_bound_cone(program: ConicProgram, /) -> ProductCone:
    blocks = (
        program.cone.cones if isinstance(program.cone, ProductCone) else (program.cone,)
    )
    if program.fixed_bound_indices:
        blocks = (*blocks, ZeroCone(len(program.fixed_bound_indices)))
    if program.lower_bound_indices:
        blocks = (*blocks, NonnegativeCone(len(program.lower_bound_indices)))
    if program.upper_bound_indices:
        blocks = (*blocks, NonnegativeCone(len(program.upper_bound_indices)))
    return ProductCone(blocks)


def _fold_dense_conic_bounds(program: ConicProgram, /) -> ConicProgram:
    if isinstance(program.constraint_matrix, AbstractSparseLinearOperator):
        raise TypeError("Dense bound folding requires a dense constraint_matrix.")
    dtype = program.linear.dtype
    fixed = jnp.asarray(program.fixed_bound_indices, dtype=jnp.int32)
    lower = jnp.asarray(program.lower_bound_indices, dtype=jnp.int32)
    upper = jnp.asarray(program.upper_bound_indices, dtype=jnp.int32)
    identity = jnp.eye(program.num_variables, dtype=dtype)
    dense_matrix = program.constraint_matrix
    matrix = jnp.concatenate(
        (dense_matrix, identity[fixed], -identity[lower], identity[upper]),
        axis=0,
    )
    rhs = jnp.concatenate(
        (
            program.constraint_rhs,
            program.lower_bounds[fixed],
            -program.lower_bounds[lower],
            program.upper_bounds[upper],
        ),
        axis=0,
    )
    return ConicProgram(
        program.quadratic,
        program.linear,
        matrix,
        rhs,
        _extended_bound_cone(program),
        bounds=Bounds(),
        problem_id=f"{program.problem_id}:folded-bounds",
        convexity_evidence=program.convexity_evidence,
    )


def _fold_sparse_conic_bounds(program: ConicProgram, /) -> ConicProgram:
    matrix = program.constraint_matrix
    if not isinstance(
        matrix, (SparseCoordinateOperator, SparseLinearMap)
    ) or not isinstance(matrix.relation, EdgeRelation):
        raise TypeError(
            "Sparse bound folding requires an EdgeRelation sparse constraint operator."
        )
    relation = matrix.relation
    dtype = program.linear.dtype
    index_dtype = relation.source_indices.dtype
    fixed = jnp.asarray(program.fixed_bound_indices, dtype=jnp.int32)
    lower = jnp.asarray(program.lower_bound_indices, dtype=jnp.int32)
    upper = jnp.asarray(program.upper_bound_indices, dtype=jnp.int32)
    original = program.num_constraints
    n_fixed = len(program.fixed_bound_indices)
    n_lower = len(program.lower_bound_indices)
    n_upper = len(program.upper_bound_indices)
    total_constraints = original + n_fixed + n_lower + n_upper
    bound_cols = jnp.concatenate((fixed, lower, upper)).astype(index_dtype)
    bound_rows = jnp.arange(original, total_constraints, dtype=index_dtype)
    bound_vals = jnp.concatenate(
        (
            jnp.ones((n_fixed,), dtype=dtype),
            -jnp.ones((n_lower,), dtype=dtype),
            jnp.ones((n_upper,), dtype=dtype),
        )
    )
    augmented_relation = EdgeRelation(
        jnp.concatenate((relation.source_indices, bound_cols)),
        jnp.concatenate((relation.target_indices, bound_rows)),
        source_size=program.num_variables,
        target_size=total_constraints,
        valid=jnp.concatenate(
            (relation.valid, jnp.ones((bound_cols.shape[0],), dtype=jnp.bool_))
        ),
    )
    coefficients = jnp.concatenate(
        (matrix.coefficients, bound_vals.astype(matrix.coefficients.dtype))
    )
    identifier = f"{matrix.operator_id}:folded-bounds"
    if isinstance(matrix, SparseCoordinateOperator):
        if not isinstance(matrix.target, ArraySpace):
            raise TypeError("Sparse bound folding requires an ArraySpace target.")
        target_dtype = matrix.target.dtype
        augmented_matrix: AbstractSparseLinearOperator = SparseCoordinateOperator(
            augmented_relation,
            coefficients,
            source=matrix.source,
            target=ArraySpace((total_constraints,), dtype=target_dtype),
            accumulation_dtype=matrix.accumulation_dtype,
            operator_id=identifier,
        )
    else:
        augmented_matrix = SparseLinearMap(
            augmented_relation,
            coefficients,
            operator_id=identifier,
        )
    rhs = jnp.concatenate(
        (
            program.constraint_rhs,
            program.lower_bounds[fixed],
            -program.lower_bounds[lower],
            program.upper_bounds[upper],
        ),
        axis=0,
    )
    return ConicProgram(
        program.quadratic,
        program.linear,
        augmented_matrix,
        rhs,
        _extended_bound_cone(program),
        bounds=Bounds(),
        problem_id=f"{program.problem_id}:folded-bounds",
        convexity_evidence=program.convexity_evidence,
    )


def _fold_conic_bounds(program: ConicProgram, /) -> ConicProgram:
    if not (
        program.fixed_bound_indices
        or program.lower_bound_indices
        or program.upper_bound_indices
    ):
        return program
    if program.constraint_is_sparse:
        return _fold_sparse_conic_bounds(program)
    return _fold_dense_conic_bounds(program)


def _objective_sensitivity_spec(
    problem: PortfolioProblem,
    compiled: PortfolioCompiled,
    /,
) -> tuple[Array, Array, float, Array | None, Array | None, bool]:
    """Return return-parameterization metadata for one continuous portfolio problem."""
    forecast = problem.forecast
    objective = problem.objective
    dtype = forecast.expected_returns.dtype
    weight_scale = compiled.weight_scale.astype(dtype)
    obj_scale = problem.scaling.objective_scale
    program = compiled.program
    quadratic_sparse = isinstance(program, ConicProgram) and program.quadratic_is_sparse

    if isinstance(objective, MeanVarianceObjective):
        base_returns = forecast.expected_returns.astype(dtype)
        eff_weight = objective.return_weight
        aversion = objective.risk_aversion
        benchmark: Array | None = None
        base_cov: Array | None = None
        dense_cov_ok = (not quadratic_sparse) and (aversion > 0.0)
    elif isinstance(objective, TrackingErrorObjective):
        base_returns = forecast.expected_returns.astype(dtype)
        eff_weight = objective.return_weight
        aversion = objective.tracking_aversion
        benchmark = objective.benchmark_weights.astype(dtype)
        dense_cov_ok = (not quadratic_sparse) and (aversion > 0.0)
        base_cov = forecast.dense_covariance().astype(dtype) if dense_cov_ok else None
    elif isinstance(
        objective,
        (
            WassersteinDROObjective,
            CVaRObjective,
            EVaRObjective,
            KLDivergenceRobustObjective,
            SpectralRiskObjective,
        ),
    ):
        if forecast.scenario_returns is None or forecast.scenario_probabilities is None:
            raise RuntimeError("Scenario objective is missing validated scenario data.")
        base_returns = forecast.scenario_probabilities.astype(
            dtype
        ) @ forecast.scenario_returns.astype(dtype)
        eff_weight = objective.return_weight + objective.risk_weight
        aversion = 0.0
        benchmark = None
        base_cov = None
        dense_cov_ok = False
    else:
        raise ValueError(
            f"{type(objective).__name__} is not supported for direct "
            "expected-return differentiation."
        )

    linear_scale = jnp.asarray(-obj_scale * eff_weight, dtype=dtype) * weight_scale
    return base_returns, linear_scale, aversion, benchmark, base_cov, dense_cov_ok


def _count_dense_linear_inequalities(problem: PortfolioProblem, /) -> int:
    constraints = problem.constraints
    if (
        constraints.linear_matrix is None
        or constraints.linear_lower is None
        or constraints.linear_upper is None
    ):
        return 0
    lows = np.asarray(constraints.linear_lower)
    highs = np.asarray(constraints.linear_upper)
    count = 0
    for idx in range(lows.shape[0]):
        is_eq = bool(
            np.isfinite(lows[idx]) and np.isfinite(highs[idx]) and lows[idx] == highs[idx]
        )
        if not is_eq:
            if bool(np.isfinite(highs[idx])):
                count += 1
            if bool(np.isfinite(lows[idx])):
                count += 1
    return count


def _conic_inequality_offset(conic: ConicProgram, /) -> int:
    if isinstance(conic.cone, ProductCone) and conic.cone.cones:
        if isinstance(conic.cone.cones[0], ZeroCone):
            return conic.cone.slices[0].stop
        return 0
    return 0


def _locate_reference_rhs_indices(
    problem: PortfolioProblem,
    compiled: PortfolioCompiled,
    canonical_program: QuadraticProgram | ConicProgram,
    /,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Locate and verify RHS row indices parameterized by ``current_weights``."""
    assets = problem.forecast.asset_count
    constraints = problem.constraints
    impact = problem.impact_term
    has_trade = constraints.turnover_limit is not None or (
        impact is not None and impact.spread_costs is not None
    )
    trade_indices: tuple[int, ...] = ()
    power_indices: tuple[int, ...] = ()
    ref = np.asarray(compiled.reference_weights, dtype=np.float64)
    con_scale = problem.scaling.constraint_scale

    if has_trade:
        ineq_start = (
            _count_dense_linear_inequalities(problem)
            if compiled.plan.lowering == "dense"
            else 0
        )
        if constraints.gross_limit is not None:
            ineq_start += 2 * assets + 1
        offset = (
            _conic_inequality_offset(canonical_program)
            if isinstance(canonical_program, ConicProgram)
            else 0
        )
        start = offset + ineq_start
        trade_indices = tuple(range(start, start + 2 * assets))
        rhs_vec = (
            np.asarray(canonical_program.constraint_rhs, dtype=np.float64)
            if isinstance(canonical_program, ConicProgram)
            else np.asarray(canonical_program.inequality_rhs, dtype=np.float64)
        )
        expected_trade = np.empty((2 * assets,), dtype=np.float64)
        expected_trade[0::2] = con_scale * ref
        expected_trade[1::2] = -con_scale * ref
        if not np.allclose(rhs_vec[list(trade_indices)], expected_trade, atol=1e-10):
            raise RuntimeError(
                "Compiled trade RHS rows did not match reference_weights layout."
            )

    if impact is not None:
        if not isinstance(canonical_program, ConicProgram) or not isinstance(
            canonical_program.cone, ProductCone
        ):
            raise RuntimeError("PowerImpactTerm requires a ProductCone ConicProgram.")
        power_rows = [
            block_slice.start + 2
            for block, block_slice in zip(
                canonical_program.cone.cones,
                canonical_program.cone.slices,
                strict=True,
            )
            if isinstance(block, PowerCone)
        ]
        if len(power_rows) < assets:
            raise RuntimeError("Compiled PowerCone blocks do not cover all assets.")
        power_indices = tuple(power_rows[:assets])
        rhs_vec = np.asarray(canonical_program.constraint_rhs, dtype=np.float64)
        if not np.allclose(rhs_vec[list(power_indices)], -ref, atol=1e-10):
            raise RuntimeError(
                "Compiled PowerCone RHS entries did not match reference_weights layout."
            )

    return trade_indices, power_indices


def _validate_mode_compatibility(
    mode: PortfolioDifferentiationMode,
    lowering: PortfolioLowering,
    compiled: PortfolioCompiled,
    /,
) -> None:
    match mode:
        case "qp_implicit":
            if lowering != "dense":
                raise ValueError("mode='qp_implicit' requires lowering='dense'.")
            if isinstance(compiled.program, ConicProgram):
                raise ValueError(
                    "mode='qp_implicit' requires a quadratic or linear portfolio "
                    "program; use 'conic_dense' or 'conic_matrix_free' instead."
                )
        case "conic_dense":
            if lowering != "dense":
                raise ValueError(
                    "mode='conic_dense' requires lowering='dense'; use "
                    "mode='conic_matrix_free' with lowering='sparse'."
                )
        case "conic_matrix_free":
            pass
        case unreachable:
            assert_never(unreachable)


def _validate_supported_objective(problem: PortfolioProblem, /) -> None:
    supported = (
        MeanVarianceObjective,
        TrackingErrorObjective,
        WassersteinDROObjective,
        CVaRObjective,
        EVaRObjective,
        KLDivergenceRobustObjective,
        SpectralRiskObjective,
    )
    if not isinstance(problem.objective, supported):
        raise ValueError(
            f"{type(problem.objective).__name__} is not supported for direct "
            "expected-return differentiation."
        )


def _resolve_mode_and_lowering(
    problem: PortfolioProblem,
    mode: PortfolioDifferentiationMode | None,
    lowering: PortfolioLowering | None,
    /,
) -> tuple[PortfolioDifferentiationMode, PortfolioLowering, PortfolioCompiled]:
    if problem.constraints.scenario_tree is not None:
        raise ValueError(
            "DifferentiablePortfolioLayer supports single-stage portfolios "
            "without a scenario tree."
        )
    _validate_supported_objective(problem)
    parsed_mode = (
        None if mode is None else parse(mode, PortfolioDifferentiationMode, "mode")
    )
    selected_lowering: PortfolioLowering = (
        ("sparse" if parsed_mode == "conic_matrix_free" else "dense")
        if lowering is None
        else parse(lowering, PortfolioLowering, "lowering")
    )
    compiled = compile_portfolio_problem(problem, lowering=selected_lowering)
    if isinstance(compiled.program, MixedIntegerProgram):
        raise ValueError(
            "DifferentiablePortfolioLayer requires a continuous convex portfolio "
            "program; discrete MIP constraints are unsupported."
        )
    if parsed_mode is not None:
        selected_mode = parsed_mode
    elif selected_lowering == "sparse":
        selected_mode = "conic_matrix_free"
    elif isinstance(compiled.program, ConicProgram):
        selected_mode = "conic_dense"
    else:
        selected_mode = "qp_implicit"
    _validate_mode_compatibility(selected_mode, selected_lowering, compiled)
    return selected_mode, selected_lowering, compiled


def _align_compiled_program(
    compiled: PortfolioCompiled,
    canonical: QuadraticProgram | ConicProgram,
    /,
) -> PortfolioCompiled:
    target_kind: PortfolioProgramKind = (
        "qp" if isinstance(canonical, QuadraticProgram) else "conic"
    )
    if compiled.plan.canonical_kind == target_kind and compiled.program is canonical:
        return compiled
    plan = (
        compiled.plan
        if compiled.plan.canonical_kind == target_kind
        else PortfolioPlan(
            variable_slices=compiled.plan.variable_slices,
            weight_shape=compiled.plan.weight_shape,
            canonical_kind=target_kind,
            objective_kind=compiled.plan.objective_kind,
            integer_indices=compiled.plan.integer_indices,
            binary_indices=compiled.plan.binary_indices,
            structure_id=compiled.plan.structure_id,
            lowering=compiled.plan.lowering,
        )
    )
    return PortfolioCompiled(
        canonical,
        plan,
        compiled.weight_scale,
        compiled.reference_weights,
        problem_id=compiled.problem_id,
        forecast_law_id=compiled.forecast_law_id,
        numeric_version=int(np.asarray(compiled.numeric_version)),
        objective_scale=compiled.objective_scale,
        constraint_scale=compiled.constraint_scale,
        objective_offset=compiled.objective_offset,
    )


def _resolve_policies(
    mode: PortfolioDifferentiationMode,
    solve_policy: ConvexSolvePolicy | None,
    differentiation_policy: ConvexDifferentiationPolicy | None,
    linear_policy: LinearSolvePolicy | None,
    svd_policy: SVDSolvePolicy | None,
    generalized_policy: ConicGeneralizedDerivativePolicy | None,
    stability: _StabilityBuilder | None,
    failure_mode: FailureMode | None,
    /,
) -> tuple[
    ConvexSolvePolicy,
    ConvexDifferentiationPolicy,
    LinearSolvePolicy | None,
    SVDSolvePolicy | None,
    _StabilityBuilder | None,
    FailureMode,
]:
    if failure_mode is None:
        resolved_failure: FailureMode = (
            "status" if linear_policy is None else linear_policy.failure.mode
        )
    else:
        resolved_failure = parse(failure_mode, FailureMode, "failure_mode")

    resolved_diff = (
        ConvexDifferentiationPolicy("active-set-kkt")
        if differentiation_policy is None
        else differentiation_policy
    )

    match mode:
        case "qp_implicit":
            if generalized_policy is not None:
                raise ValueError(
                    "generalized_policy is only supported for mode='conic_matrix_free'."
                )
            resolved_solve = (
                ConvexSolvePolicy(
                    DensePrimalDualQP(),
                    termination=ConvexTermination(
                        absolute=1e-9, relative=1e-9, maximum_steps=200
                    ),
                    failure=FailurePolicy("status"),
                )
                if solve_policy is None
                else solve_policy
            )
            return (
                resolved_solve,
                resolved_diff,
                linear_policy,
                svd_policy,
                None,
                resolved_failure,
            )
        case "conic_dense":
            if generalized_policy is not None:
                raise ValueError(
                    "generalized_policy is only supported for mode='conic_matrix_free'."
                )
            resolved_solve = (
                ConvexSolvePolicy(
                    NativeHomogeneousConic(),
                    termination=ConvexTermination(
                        absolute=1e-9, relative=1e-9, maximum_steps=200
                    ),
                    failure=FailurePolicy("status"),
                )
                if solve_policy is None
                else solve_policy
            )
            resolved_linear = (
                LinearSolvePolicy(DenseSVD(), failure=FailurePolicy(resolved_failure))
                if linear_policy is None
                else linear_policy
            )
            return (
                resolved_solve,
                resolved_diff,
                resolved_linear,
                svd_policy,
                None,
                resolved_failure,
            )
        case "conic_matrix_free":
            resolved_solve = (
                ConvexSolvePolicy(
                    NativeHomogeneousConic(),
                    termination=ConvexTermination(
                        absolute=1e-9, relative=1e-9, maximum_steps=200
                    ),
                    failure=FailurePolicy("status"),
                )
                if solve_policy is None
                else solve_policy
            )
            resolved_linear = (
                LinearSolvePolicy(
                    LSMR(),
                    tolerance=TolerancePolicy(
                        relative=1e-12, absolute=1e-13, max_steps=4000
                    ),
                    failure=FailurePolicy(resolved_failure),
                )
                if linear_policy is None
                else linear_policy
            )
            if stability is not None:
                resolved_stability: _StabilityBuilder = stability
            elif svd_policy is not None:
                resolved_stability = _PortfolioKKTStability(svd_policy)
            else:
                resolved_stability = _MatrixFreeLanczosKKTStability()
            return (
                resolved_solve,
                resolved_diff,
                resolved_linear,
                svd_policy,
                resolved_stability,
                resolved_failure,
            )
        case unreachable:
            assert_never(unreachable)


def _prepare_canonical_templates(
    mode: PortfolioDifferentiationMode,
    compiled: PortfolioCompiled,
    solve_policy: ConvexSolvePolicy,
    /,
) -> tuple[
    QuadraticProgram | None,
    ConicProgram | None,
    ConvexProgramTemplate | None,
]:
    program = compiled.program
    if isinstance(program, MixedIntegerProgram):
        raise ValueError("Discrete MIP programs cannot be differentiated.")
    match mode:
        case "qp_implicit":
            if isinstance(program, QuadraticProgram):
                qp = program
            elif isinstance(program, LinearProgram):
                qp = program.as_quadratic_program()
            else:
                raise ValueError("mode='qp_implicit' requires an LP or QP program.")
            return qp, None, None
        case "conic_dense":
            conic = (
                program
                if isinstance(program, ConicProgram)
                else program.canonical
                if isinstance(program, LinearProgram)
                else _qp_to_conic(program)
            )
            template = prepare_convex_template(conic, solve_policy)
            return None, conic, template
        case "conic_matrix_free":
            base_conic = (
                program
                if isinstance(program, ConicProgram)
                else program.canonical
                if isinstance(program, LinearProgram)
                else _qp_to_conic(program)
            )
            folded = _fold_conic_bounds(base_conic)
            template = prepare_convex_template(folded, solve_policy)
            return None, folded, template
        case unreachable:
            assert_never(unreachable)


def _qp_kkt_audit(
    qp: QuadraticProgram,
    primal: Array,
    regularization: float,
    active_tolerance: float,
    /,
) -> tuple[Array, Array, Array]:
    """Audit primal feasibility and active-set KKT residual from one QP primal."""
    dtype = primal.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    primal_finite = jnp.all(jnp.isfinite(primal))
    eq_res = _max_abs(qp.equality_matrix @ primal - qp.equality_rhs)
    ineq_slack = qp.inequality_rhs - qp.inequality_matrix @ primal
    ineq_viol = _max_abs(jnp.maximum(-ineq_slack, zero))
    primal_res = jnp.maximum(eq_res, ineq_viol)
    grad = qp.quadratic @ primal + regularization * primal + qp.linear
    m_eq = qp.equality_matrix.shape[0]
    m_ineq = qp.inequality_matrix.shape[0]
    if m_eq + m_ineq == 0:
        return jnp.maximum(primal_res, _max_abs(grad)), primal_finite, jnp.asarray(False)
    active = ineq_slack <= jnp.asarray(active_tolerance, dtype=dtype)
    a_act = jnp.where(active[:, None], qp.inequality_matrix, zero)
    a_stack = jnp.concatenate((qp.equality_matrix, a_act), axis=0)
    dual_solve = solve_linear(
        LeastSquaresProblem(
            DenseLinearOperator(a_stack.T),
            problem_id="portfolio-qp-kkt-dual-audit",
        ),
        -grad,
        policy=LinearSolvePolicy(DenseSVD(), failure=FailurePolicy("status")),
    )
    duals = dual_solve.value
    z_act = jnp.where(active, duals[m_eq:], zero)
    stationarity_res = _max_abs(grad + a_stack.T @ duals)
    dual_viol = _max_abs(jnp.maximum(-z_act, zero))
    comp_res = _max_abs(jnp.where(active, jnp.abs(ineq_slack * z_act), zero))
    kkt_res = jnp.maximum(
        jnp.maximum(primal_res, stationarity_res),
        jnp.maximum(dual_viol, comp_res),
    )
    ambiguous = jnp.any(
        active
        & (jnp.abs(z_act - ineq_slack) <= jnp.asarray(active_tolerance, dtype=dtype))
    )
    finite_all = primal_finite & jnp.isfinite(kkt_res)
    return kkt_res, finite_all, ambiguous


def _apply_trade_and_power_rhs_update(
    rhs: Array,
    delta_ref: Array,
    constraint_scale: float,
    trade_rhs_indices: tuple[int, ...],
    power_rhs_indices: tuple[int, ...],
    /,
) -> Array:
    updated = rhs
    if trade_rhs_indices:
        even_idx = jnp.asarray(trade_rhs_indices[0::2], dtype=jnp.int32)
        odd_idx = jnp.asarray(trade_rhs_indices[1::2], dtype=jnp.int32)
        scaled = jnp.asarray(constraint_scale, dtype=rhs.dtype) * delta_ref
        updated = updated.at[even_idx].add(scaled).at[odd_idx].add(-scaled)
    if power_rhs_indices:
        power_idx = jnp.asarray(power_rhs_indices, dtype=jnp.int32)
        updated = updated.at[power_idx].add(-delta_ref)
    return updated


def _extract_input_pullbacks(
    layer: DifferentiablePortfolioLayer,
    grad_linear: Array,
    grad_quadratic: Array | None,
    grad_rhs: Array,
    *,
    compute_covariance: bool,
    compute_current_weights: bool,
) -> tuple[Array, Array | None, Array | None]:
    n = layer.num_assets
    dtype = grad_linear.dtype
    grad_mu = layer.linear_return_scale * grad_linear[:n]

    grad_cov: Array | None = None
    if compute_covariance:
        if grad_quadratic is None:
            grad_cov = jnp.zeros((n, n), dtype=dtype)
        else:
            factor = jnp.asarray(
                2.0 * layer.objective_scale * layer.risk_aversion, dtype=dtype
            )
            scaled = (
                factor
                * layer.weight_scale[:, None]
                * grad_quadratic[:n, :n]
                * layer.weight_scale[None, :]
            )
            grad_cov = 0.5 * (scaled + scaled.T)
        if layer.benchmark_weights is not None:
            factor = jnp.asarray(
                -2.0 * layer.objective_scale * layer.risk_aversion, dtype=dtype
            )
            v = factor * (layer.weight_scale * grad_linear[:n])
            bench = layer.benchmark_weights
            grad_cov = grad_cov + 0.5 * (jnp.outer(v, bench) + jnp.outer(bench, v))

    grad_curr: Array | None = None
    if compute_current_weights:
        grad_curr = jnp.zeros((n,), dtype=dtype)
        if layer.trade_rhs_indices:
            even_idx = jnp.asarray(layer.trade_rhs_indices[0::2], dtype=jnp.int32)
            odd_idx = jnp.asarray(layer.trade_rhs_indices[1::2], dtype=jnp.int32)
            con_scale = jnp.asarray(layer.constraint_scale, dtype=dtype)
            grad_curr = grad_curr + con_scale * (grad_rhs[even_idx] - grad_rhs[odd_idx])
        if layer.power_rhs_indices:
            power_idx = jnp.asarray(layer.power_rhs_indices, dtype=jnp.int32)
            grad_curr = grad_curr - grad_rhs[power_idx]

    return grad_mu, grad_cov, grad_curr


@final
class DifferentiablePortfolioLayer(StrictModule):
    """Differentiable constrained portfolio optimization layer over native solvers.

    Wraps one compiled :class:`PortfolioProblem` template and differentiates
    optimal portfolio weights ``w*`` with respect to ``expected_returns`` (and
    optionally dense ``covariance`` and ``current_weights``) via implicit KKT
    differentiation.
    """

    problem: PortfolioProblem
    compiled: PortfolioCompiled
    qp_template: QuadraticProgram | None
    conic_template: ConicProgram | None
    convex_template: ConvexProgramTemplate | None
    base_expected_returns: Array
    linear_return_scale: Array
    weight_scale: Array
    base_reference_weights: Array
    benchmark_weights: Array | None
    base_covariance: Array | None
    solve_policy: ConvexSolvePolicy
    differentiation_policy: ConvexDifferentiationPolicy
    linear_policy: LinearSolvePolicy | None
    svd_policy: SVDSolvePolicy | None
    generalized_policy: ConicGeneralizedDerivativePolicy | None
    stability: _StabilityBuilder | None
    mode: PortfolioDifferentiationMode = eqx.field(static=True)
    lowering: PortfolioLowering = eqx.field(static=True)
    num_assets: int = eqx.field(static=True)
    risk_aversion: float = eqx.field(static=True)
    objective_scale: float = eqx.field(static=True)
    constraint_scale: float = eqx.field(static=True)
    regularity_tolerance: float = eqx.field(static=True)
    failure_mode: FailureMode = eqx.field(static=True)
    supports_dense_covariance: bool = eqx.field(static=True)
    trade_rhs_indices: tuple[int, ...] = eqx.field(static=True)
    power_rhs_indices: tuple[int, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        problem: PortfolioProblem,
        /,
        *,
        mode: PortfolioDifferentiationMode | None = None,
        solve_policy: ConvexSolvePolicy | None = None,
        differentiation_policy: ConvexDifferentiationPolicy | None = None,
        linear_policy: LinearSolvePolicy | None = None,
        lowering: PortfolioLowering | None = None,
        regularity_tolerance: float = 1e-7,
        svd_policy: SVDSolvePolicy | None = None,
        generalized_policy: ConicGeneralizedDerivativePolicy | None = None,
        stability: _StabilityBuilder | None = None,
        failure_mode: FailureMode | None = None,
    ) -> None:
        tolerance = finite_real_scalar(regularity_tolerance, "regularity_tolerance")
        if tolerance <= 0.0:
            raise ValueError("regularity_tolerance must be finite and positive.")

        selected_mode, selected_lowering, compiled = _resolve_mode_and_lowering(
            problem, mode, lowering
        )
        (
            resolved_solve,
            resolved_diff,
            resolved_linear,
            resolved_svd,
            resolved_stability,
            resolved_failure,
        ) = _resolve_policies(
            selected_mode,
            solve_policy,
            differentiation_policy,
            linear_policy,
            svd_policy,
            generalized_policy,
            stability,
            failure_mode,
        )
        qp_template, conic_template, convex_template = _prepare_canonical_templates(
            selected_mode, compiled, resolved_solve
        )
        if qp_template is not None:
            canonical: QuadraticProgram | ConicProgram = qp_template
        elif conic_template is not None:
            canonical = conic_template
        else:
            raise RuntimeError(
                "Canonical template preparation returned neither QP nor Conic program."
            )
        (
            base_returns,
            linear_scale,
            aversion,
            benchmark,
            base_cov,
            dense_cov_ok,
        ) = _objective_sensitivity_spec(problem, compiled)
        trade_indices, power_indices = _locate_reference_rhs_indices(
            problem, compiled, canonical
        )
        aligned_compiled = _align_compiled_program(compiled, canonical)
        dtype = base_returns.dtype
        self.problem = problem
        self.compiled = aligned_compiled
        self.qp_template = qp_template
        self.conic_template = conic_template
        self.convex_template = convex_template
        self.base_expected_returns = base_returns
        self.linear_return_scale = linear_scale
        self.weight_scale = compiled.weight_scale.astype(dtype)
        self.base_reference_weights = compiled.reference_weights.astype(dtype)
        self.benchmark_weights = benchmark
        self.base_covariance = base_cov
        self.solve_policy = resolved_solve
        self.differentiation_policy = resolved_diff
        self.linear_policy = resolved_linear
        self.svd_policy = resolved_svd
        self.generalized_policy = generalized_policy
        self.stability = resolved_stability
        self.mode = selected_mode
        self.lowering = selected_lowering
        self.num_assets = problem.forecast.asset_count
        self.risk_aversion = aversion
        self.objective_scale = problem.scaling.objective_scale
        self.constraint_scale = problem.scaling.constraint_scale
        self.regularity_tolerance = tolerance
        self.failure_mode = resolved_failure
        self.supports_dense_covariance = dense_cov_ok
        self.trade_rhs_indices = trade_indices
        self.power_rhs_indices = power_indices

    def _validate_inputs(
        self,
        expected_returns: ArrayLike,
        covariance: ArrayLike | None,
        current_weights: ArrayLike | None,
        /,
    ) -> tuple[Array, Array | None, Array | None]:
        dtype = self.base_expected_returns.dtype
        n = self.num_assets
        mu = _as_real_array(expected_returns, "expected_returns", shape=(n,), dtype=dtype)
        cov: Array | None = None
        if covariance is not None:
            if not self.supports_dense_covariance:
                raise ValueError(
                    "Dynamic dense covariance updates require a dense quadratic "
                    "MeanVarianceObjective or TrackingErrorObjective with positive "
                    "risk aversion."
                )
            cov = _as_real_array(covariance, "covariance", shape=(n, n), dtype=dtype)
        curr: Array | None = None
        if current_weights is not None:
            curr = _as_real_array(
                current_weights, "current_weights", shape=(n,), dtype=dtype
            )
        return mu, cov, curr

    def _decode_weights(self, primal: Array, /) -> Array:
        return primal[: self.num_assets] * self.weight_scale

    def _refresh_qp(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        /,
    ) -> QuadraticProgram:
        template = self.qp_template
        if template is None:
            raise RuntimeError("QP template is unavailable outside mode='qp_implicit'.")
        n = self.num_assets
        dtype = template.linear.dtype
        delta_mu = expected_returns - self.base_expected_returns
        linear = template.linear.at[:n].add(self.linear_return_scale * delta_mu)
        quadratic = template.quadratic
        if covariance is not None:
            cov_sym = 0.5 * (covariance + covariance.T)
            factor = jnp.asarray(
                2.0 * self.objective_scale * self.risk_aversion, dtype=dtype
            )
            block = (
                factor * self.weight_scale[:, None] * cov_sym * self.weight_scale[None, :]
            )
            quadratic = quadratic.at[:n, :n].set(block)
            if self.benchmark_weights is not None and self.base_covariance is not None:
                delta_cov = cov_sym - self.base_covariance
                linear = linear.at[:n].add(
                    -factor * (self.weight_scale * (delta_cov @ self.benchmark_weights))
                )
        ineq_rhs = template.inequality_rhs
        if current_weights is not None:
            delta_ref = current_weights - self.base_reference_weights
            ineq_rhs = _apply_trade_and_power_rhs_update(
                ineq_rhs,
                delta_ref,
                self.constraint_scale,
                self.trade_rhs_indices,
                (),
            )
        return eqx.tree_at(
            lambda prog: (prog.quadratic, prog.linear, prog.inequality_rhs),
            template,
            (quadratic, linear, ineq_rhs),
        )

    def _refresh_conic(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        /,
    ) -> ConicProgram:
        template = self.conic_template
        if template is None:
            raise RuntimeError("Conic template is unavailable in mode='qp_implicit'.")
        n = self.num_assets
        dtype = template.linear.dtype
        delta_mu = expected_returns - self.base_expected_returns
        linear = template.linear.at[:n].add(self.linear_return_scale * delta_mu)
        quadratic = template.quadratic
        if covariance is not None:
            if quadratic is None or isinstance(quadratic, AbstractSparseLinearOperator):
                raise ValueError(
                    "Dense covariance updates require a dense quadratic ConicProgram."
                )
            cov_sym = 0.5 * (covariance + covariance.T)
            factor = jnp.asarray(
                2.0 * self.objective_scale * self.risk_aversion, dtype=dtype
            )
            block = (
                factor * self.weight_scale[:, None] * cov_sym * self.weight_scale[None, :]
            )
            quadratic = quadratic.at[:n, :n].set(block)
            if self.benchmark_weights is not None and self.base_covariance is not None:
                delta_cov = cov_sym - self.base_covariance
                linear = linear.at[:n].add(
                    -factor * (self.weight_scale * (delta_cov @ self.benchmark_weights))
                )
        rhs = template.constraint_rhs
        if current_weights is not None:
            delta_ref = current_weights - self.base_reference_weights
            rhs = _apply_trade_and_power_rhs_update(
                rhs,
                delta_ref,
                self.constraint_scale,
                self.trade_rhs_indices,
                self.power_rhs_indices,
            )
        if quadratic is None:
            return eqx.tree_at(
                lambda prog: (prog.linear, prog.constraint_rhs),
                template,
                (linear, rhs),
            )
        return eqx.tree_at(
            lambda prog: (prog.quadratic, prog.linear, prog.constraint_rhs),
            template,
            (quadratic, linear, rhs),
        )

    def _solve_conic_execution(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        /,
    ) -> tuple[ConicProgram, PreparedConvexProgram, ConvexProgramExecution]:
        if any(
            isinstance(item, jax_core.Tracer)
            for item in (expected_returns, covariance, current_weights)
            if item is not None
        ):
            raise ValueError(
                f"mode={self.mode!r} conic execution binds audited host/conic "
                "sensitivity and cannot be traced inside jax.jit; call eagerly "
                "or use mode='qp_implicit' for fully jitted differentiation."
            )
        if self.convex_template is None:
            raise RuntimeError("Conic symbolic template is missing.")
        program = self._refresh_conic(expected_returns, covariance, current_weights)
        prepared = bind_convex_numeric(self.convex_template, program)
        execution = solve_prepared_convex_program(prepared)
        return program, prepared, execution

    def _bind_conic_sensitivity(
        self,
        prepared: PreparedConvexProgram,
        execution: ConvexProgramExecution,
        /,
        *,
        fixed_active_set: ConicActiveSetEvidence | None = None,
    ) -> _ConicSensitivity:
        match self.mode:
            case "conic_dense":
                return prepare_conic_sensitivity(
                    prepared,
                    execution,
                    linear=self.linear_policy,
                    representation="dense",
                    regularity_tolerance=self.regularity_tolerance,
                    fixed_active_set=fixed_active_set,
                )
            case "conic_matrix_free":
                return prepare_conic_sensitivity(
                    prepared,
                    execution,
                    linear=self.linear_policy,
                    representation="matrix-free",
                    stability=self.stability,
                    generalized=self.generalized_policy,
                    regularity_tolerance=self.regularity_tolerance,
                    fixed_active_set=fixed_active_set,
                )
            case "qp_implicit":
                raise RuntimeError(
                    "Conic sensitivity is unavailable in mode='qp_implicit'."
                )
            case unreachable:
                assert_never(unreachable)

    def _guard_forward_weights(
        self,
        primal: Array,
        successful: Array,
        /,
        *,
        message: str,
    ) -> Array:
        raw_weights = self._decode_weights(primal)
        ok = jnp.asarray(successful, dtype=jnp.bool_)
        weights = jnp.where(ok, raw_weights, jnp.full_like(raw_weights, jnp.nan))
        if self.failure_mode == "error":
            weights = eqx.error_if(weights, ~ok, message)
        return weights

    def _conic_pullback(
        self,
        sensitivity: _ConicSensitivity,
        weight_cotangent: Array,
        /,
        *,
        compute_covariance: bool,
        compute_current_weights: bool,
    ) -> tuple[Array, Array | None, Array | None, Array, Array]:
        n = self.num_assets
        n_var = sensitivity.num_variables
        dtype = self.base_expected_returns.dtype
        primal_cotangent = (
            jnp.zeros((n_var,), dtype=dtype)
            .at[:n]
            .set(weight_cotangent.astype(dtype) * self.weight_scale)
        )
        vjp_result = conic_primal_vjp(sensitivity, primal_cotangent)
        if not isinstance(vjp_result.value, ConicProgramData):
            raise TypeError("conic_primal_vjp did not return ConicProgramData.")
        grad_data = vjp_result.value
        grad_linear = grad_data.linear
        grad_quad = (
            grad_data.quadratic if isinstance(grad_data.quadratic, Array) else None
        )
        grad_rhs = grad_data.constraint_rhs
        status = vjp_result.status
        available = vjp_result.available

        grad_mu, grad_cov, grad_curr = _extract_input_pullbacks(
            self,
            grad_linear,
            grad_quad,
            grad_rhs,
            compute_covariance=compute_covariance,
            compute_current_weights=compute_current_weights,
        )
        return grad_mu, grad_cov, grad_curr, status, available

    def _conic_pushforward(
        self,
        program: ConicProgram,
        sensitivity: _ConicSensitivity,
        tangent: Array,
        /,
    ) -> tuple[Array, Array, Array]:
        n = self.num_assets
        zero_data = ConicProgramData.zeros_like(program)
        tangent_linear = zero_data.linear.at[:n].set(self.linear_return_scale * tangent)
        tangent_data = eqx.tree_at(lambda data: data.linear, zero_data, tangent_linear)
        jvp_result = conic_primal_jvp(sensitivity, tangent_data)
        if not isinstance(jvp_result.value, Array):
            raise TypeError("conic_primal_jvp did not return a primal tangent Array.")
        weight_dot = self._decode_weights(jvp_result.value)
        return weight_dot, jvp_result.status, jvp_result.available

    def _conic_forward_weights(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        /,
    ) -> Array:
        dtype = self.base_expected_returns.dtype
        n = self.num_assets
        use_cov = covariance is not None
        use_curr = current_weights is not None
        cov_arg = jnp.zeros((n, n), dtype=dtype) if covariance is None else covariance
        curr_arg = (
            jnp.zeros((n,), dtype=dtype) if current_weights is None else current_weights
        )
        # Hold the prepared sensitivity per invocation so MatrixFree Jaxpr leaves
        # stay outside custom_vjp array residuals without global mutable state.
        prepared_holder: list[_ConicSensitivity] = []

        @jax.custom_vjp
        def _apply(mu: Array, cov: Array, curr: Array) -> Array:
            _, _, execution = self._solve_conic_execution(
                mu,
                cov if use_cov else None,
                curr if use_curr else None,
            )
            return self._guard_forward_weights(
                execution.result.primal,
                execution.result.successful,
                message="Conic portfolio forward solve did not converge.",
            )

        def _fwd(mu: Array, cov: Array, curr: Array) -> tuple[Array, Array]:
            _, prepared, execution = self._solve_conic_execution(
                mu,
                cov if use_cov else None,
                curr if use_curr else None,
            )
            weights = self._guard_forward_weights(
                execution.result.primal,
                execution.result.successful,
                message="Conic portfolio forward solve did not converge.",
            )
            sensitivity = self._bind_conic_sensitivity(prepared, execution)
            prepared_holder.append(sensitivity)
            return weights, execution.result.primal

        def _bwd(residual: Array, weight_cotangent: Array) -> tuple[Array, Array, Array]:
            del residual
            sensitivity = prepared_holder[0]
            grad_mu, grad_cov, grad_curr, _, _ = self._conic_pullback(
                sensitivity,
                weight_cotangent,
                compute_covariance=use_cov,
                compute_current_weights=use_curr,
            )
            return (
                grad_mu,
                jnp.zeros_like(cov_arg) if grad_cov is None else grad_cov,
                jnp.zeros_like(curr_arg) if grad_curr is None else grad_curr,
            )

        _apply.defvjp(_fwd, _bwd)
        return _apply(expected_returns, cov_arg, curr_arg)

    def __call__(
        self,
        expected_returns: ArrayLike,
        *,
        covariance: ArrayLike | None = None,
        current_weights: ArrayLike | None = None,
    ) -> Array:
        """Compute optimal portfolio weights ``w*`` with implicit differentiation.

        ``mode='qp_implicit'`` supports both native ``jax.jvp`` and ``jax.vjp``
        under ``jax.jit``. Conic modes register a reverse-mode ``custom_vjp``;
        use :meth:`jvp` or :meth:`evaluate_with_sensitivity` for forward-mode
        conic pushforwards.
        """
        mu, cov, curr = self._validate_inputs(
            expected_returns, covariance, current_weights
        )
        match self.mode:
            case "qp_implicit":
                qp = self._refresh_qp(mu, cov, curr)
                primal = solve_quadratic_program_primal(
                    qp,
                    policy=self.solve_policy,
                    differentiation=self.differentiation_policy,
                )
                return self._decode_weights(primal)
            case "conic_dense" | "conic_matrix_free":
                return self._conic_forward_weights(mu, cov, curr)
            case unreachable:
                assert_never(unreachable)

    def _evaluate_qp_with_sensitivity(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        cotangent: Array | None,
        tangent: Array | None,
        /,
    ) -> DifferentiablePortfolioResult:
        qp = self._refresh_qp(expected_returns, covariance, current_weights)
        prepared_sens = prepare_qp_sensitivity(
            qp,
            policy=self.solve_policy,
            differentiation=self.differentiation_policy,
        )
        n = self.num_assets
        dtype = expected_returns.dtype
        tol = (
            self.solve_policy.termination.absolute
            + self.solve_policy.termination.relative
        )
        active_tol = max(
            self.differentiation_policy.active_tolerance,
            math.sqrt(max(tol, 1e-16)),
        )
        kkt_res, primal_finite, ambiguous = _qp_kkt_audit(
            qp,
            prepared_sens.primal,
            self.solve_policy.regularization,
            active_tol,
        )
        scale = jnp.maximum(
            jnp.asarray(1.0, dtype=dtype),
            jnp.maximum(_max_abs(qp.linear), _max_abs(qp.equality_rhs)),
        )
        kkt_tol = (
            jnp.maximum(
                jnp.asarray(100.0 * tol, dtype=dtype),
                jnp.asarray(1e-5, dtype=dtype),
            )
            * scale
        )
        valid = jnp.asarray(
            primal_finite & (prepared_sens.regular | (kkt_res <= kkt_tol)),
            dtype=jnp.bool_,
        )
        available = jnp.asarray(valid & prepared_sens.regular, dtype=jnp.bool_)
        sensitivity_status = jnp.where(
            ~valid,
            int(ConicSensitivityStatus.FORWARD_FAILED),
            jnp.where(
                available,
                int(ConicSensitivityStatus.REGULAR_FIXED_ACTIVE),
                jnp.where(
                    ambiguous,
                    int(ConicSensitivityStatus.AMBIGUOUS_ACTIVE_SET),
                    int(ConicSensitivityStatus.SINGULAR_KKT),
                ),
            ),
        ).astype(jnp.int32)
        weights = self._guard_forward_weights(
            prepared_sens.primal,
            valid,
            message="QP portfolio forward solve did not converge.",
        )

        vjp_mu: Array | None = None
        if cotangent is not None:
            primal_cot = (
                jnp.zeros((qp.num_variables,), dtype=dtype)
                .at[:n]
                .set(cotangent * self.weight_scale)
            )
            qp_grad = prepared_sens.vjp(primal_cot)
            raw_vjp = self.linear_return_scale * qp_grad.linear[:n]
            vjp_mu = jnp.where(available, raw_vjp, jnp.full_like(raw_vjp, jnp.nan))
            if self.failure_mode == "error":
                vjp_mu = eqx.error_if(
                    vjp_mu,
                    ~available,
                    "QP implicit sensitivity is unavailable for this portfolio point.",
                )

        jvp_weights: Array | None = None
        if tangent is not None:
            zero_qp = jax.tree.map(
                lambda leaf: jnp.zeros_like(leaf) if eqx.is_inexact_array(leaf) else leaf,
                qp,
            )
            tangent_linear = zero_qp.linear.at[:n].set(self.linear_return_scale * tangent)
            tangent_qp = eqx.tree_at(lambda prog: prog.linear, zero_qp, tangent_linear)
            primal_dot = prepared_sens.jvp(tangent_qp)
            raw_jvp = self._decode_weights(primal_dot)
            jvp_weights = jnp.where(available, raw_jvp, jnp.full_like(raw_jvp, jnp.nan))
            if self.failure_mode == "error":
                jvp_weights = eqx.error_if(
                    jvp_weights,
                    ~available,
                    "QP implicit sensitivity is unavailable for this portfolio point.",
                )

        ref_weights = (
            self.compiled.reference_weights
            if current_weights is None
            else current_weights
        )
        updated_compiled = eqx.tree_at(
            lambda comp: (comp.program, comp.reference_weights),
            self.compiled,
            (qp, ref_weights),
        )
        return DifferentiablePortfolioResult(
            weights=weights,
            compiled=updated_compiled,
            active_set=None,
            sensitivity_available=available,
            sensitivity_status=sensitivity_status,
            primal_vjp_expected_returns=vjp_mu,
            primal_jvp_weights=jvp_weights,
            kkt_residual=jnp.asarray(kkt_res, dtype=dtype),
            valid=valid,
        )

    def _evaluate_conic_with_sensitivity(
        self,
        expected_returns: Array,
        covariance: Array | None,
        current_weights: Array | None,
        cotangent: Array | None,
        tangent: Array | None,
        fixed_active_set: ConicActiveSetEvidence | None,
        /,
    ) -> DifferentiablePortfolioResult:
        program, prepared, execution = self._solve_conic_execution(
            expected_returns, covariance, current_weights
        )
        weights = self._guard_forward_weights(
            execution.result.primal,
            execution.result.successful,
            message="Conic portfolio forward solve did not converge.",
        )
        sensitivity = self._bind_conic_sensitivity(
            prepared, execution, fixed_active_set=fixed_active_set
        )
        active_set = sensitivity.active_set
        status = jnp.asarray(active_set.status, dtype=jnp.int32)
        regular_code = int(ConicSensitivityStatus.REGULAR_FIXED_ACTIVE)
        solvable = status == regular_code
        if self.mode == "conic_matrix_free" and self.generalized_policy is not None:
            solvable = solvable | (
                status == int(ConicSensitivityStatus.AMBIGUOUS_ACTIVE_SET)
            )
        available = jnp.asarray(solvable, dtype=jnp.bool_)

        vjp_mu: Array | None = None
        if cotangent is not None:
            vjp_mu, _, _, vjp_status, vjp_avail = self._conic_pullback(
                sensitivity,
                cotangent,
                compute_covariance=False,
                compute_current_weights=False,
            )
            status = jnp.asarray(vjp_status, dtype=jnp.int32)
            available = available & jnp.asarray(vjp_avail, dtype=jnp.bool_)

        jvp_weights: Array | None = None
        if tangent is not None:
            jvp_weights, jvp_status, jvp_avail = self._conic_pushforward(
                program, sensitivity, tangent
            )
            jvp_status_i32 = jnp.asarray(jvp_status, dtype=jnp.int32)
            status = (
                jvp_status_i32
                if cotangent is None
                else jnp.where(jvp_avail, status, jvp_status_i32)
            )
            available = available & jnp.asarray(jvp_avail, dtype=jnp.bool_)

        ref_weights = (
            self.compiled.reference_weights
            if current_weights is None
            else current_weights
        )
        updated_compiled = eqx.tree_at(
            lambda comp: (comp.program, comp.reference_weights),
            self.compiled,
            (program, ref_weights),
        )
        return DifferentiablePortfolioResult(
            weights=weights,
            compiled=updated_compiled,
            active_set=active_set,
            sensitivity_available=available,
            sensitivity_status=status,
            primal_vjp_expected_returns=vjp_mu,
            primal_jvp_weights=jvp_weights,
            kkt_residual=jnp.asarray(
                execution.result.kkt_residual_norm, dtype=expected_returns.dtype
            ),
            valid=jnp.asarray(execution.result.successful, dtype=jnp.bool_),
        )

    @checked
    def evaluate_with_sensitivity(
        self,
        expected_returns: ArrayLike,
        *,
        covariance: ArrayLike | None = None,
        current_weights: ArrayLike | None = None,
        cotangent: ArrayLike | None = None,
        tangent: ArrayLike | None = None,
        fixed_active_set: ConicActiveSetEvidence | None = None,
    ) -> DifferentiablePortfolioResult:
        """Solve the portfolio problem and audit active-set and derivative evidence."""
        mu, cov, curr = self._validate_inputs(
            expected_returns, covariance, current_weights
        )
        dtype = mu.dtype
        n = self.num_assets
        cot_arr = (
            None
            if cotangent is None
            else _as_real_array(cotangent, "cotangent", shape=(n,), dtype=dtype)
        )
        tan_arr = (
            None
            if tangent is None
            else _as_real_array(tangent, "tangent", shape=(n,), dtype=dtype)
        )
        match self.mode:
            case "qp_implicit":
                if fixed_active_set is not None:
                    raise ValueError(
                        "fixed_active_set is only supported for conic "
                        "differentiation modes."
                    )
                return self._evaluate_qp_with_sensitivity(mu, cov, curr, cot_arr, tan_arr)
            case "conic_dense" | "conic_matrix_free":
                return self._evaluate_conic_with_sensitivity(
                    mu, cov, curr, cot_arr, tan_arr, fixed_active_set
                )
            case unreachable:
                assert_never(unreachable)

    @checked
    def jvp(
        self,
        expected_returns: ArrayLike,
        tangent: ArrayLike,
        *,
        covariance: ArrayLike | None = None,
        current_weights: ArrayLike | None = None,
        fixed_active_set: ConicActiveSetEvidence | None = None,
    ) -> tuple[Array, Array]:
        """Return ``(weights, dw_star / d_expected_returns @ tangent)``."""
        evaluated = self.evaluate_with_sensitivity(
            expected_returns,
            covariance=covariance,
            current_weights=current_weights,
            tangent=tangent,
            fixed_active_set=fixed_active_set,
        )
        if evaluated.primal_jvp_weights is None:
            raise RuntimeError("JVP evaluation unexpectedly returned no tangent.")
        return evaluated.weights, evaluated.primal_jvp_weights

    @checked
    def vjp(
        self,
        expected_returns: ArrayLike,
        cotangent: ArrayLike,
        *,
        covariance: ArrayLike | None = None,
        current_weights: ArrayLike | None = None,
        fixed_active_set: ConicActiveSetEvidence | None = None,
    ) -> tuple[Array, Array]:
        """Return ``(weights, (dw_star / d_expected_returns)^T @ cotangent)``."""
        evaluated = self.evaluate_with_sensitivity(
            expected_returns,
            covariance=covariance,
            current_weights=current_weights,
            cotangent=cotangent,
            fixed_active_set=fixed_active_set,
        )
        if evaluated.primal_vjp_expected_returns is None:
            raise RuntimeError("VJP evaluation unexpectedly returned no cotangent.")
        return evaluated.weights, evaluated.primal_vjp_expected_returns

    @checked
    def sensitivity_evidence(
        self,
        expected_returns: ArrayLike,
        *,
        covariance: ArrayLike | None = None,
        current_weights: ArrayLike | None = None,
        fixed_active_set: ConicActiveSetEvidence | None = None,
    ) -> ConicActiveSetEvidence | None:
        """Return audited conic active-set evidence (or ``None`` for QP mode)."""
        return self.evaluate_with_sensitivity(
            expected_returns,
            covariance=covariance,
            current_weights=current_weights,
            fixed_active_set=fixed_active_set,
        ).active_set


@checked
def prepare_differentiable_portfolio(
    problem: PortfolioProblem,
    /,
    *,
    mode: PortfolioDifferentiationMode | None = None,
    solve_policy: ConvexSolvePolicy | None = None,
    differentiation_policy: ConvexDifferentiationPolicy | None = None,
    linear_policy: LinearSolvePolicy | None = None,
    lowering: PortfolioLowering | None = None,
    regularity_tolerance: float = 1e-7,
    svd_policy: SVDSolvePolicy | None = None,
    generalized_policy: ConicGeneralizedDerivativePolicy | None = None,
    stability: _StabilityBuilder | None = None,
    failure_mode: FailureMode | None = None,
) -> DifferentiablePortfolioLayer:
    """Prepare a reusable :class:`DifferentiablePortfolioLayer` from a template."""
    return DifferentiablePortfolioLayer(
        problem,
        mode=mode,
        solve_policy=solve_policy,
        differentiation_policy=differentiation_policy,
        linear_policy=linear_policy,
        lowering=lowering,
        regularity_tolerance=regularity_tolerance,
        svd_policy=svd_policy,
        generalized_policy=generalized_policy,
        stability=stability,
        failure_mode=failure_mode,
    )


@checked
def differentiable_portfolio_weights(
    layer: DifferentiablePortfolioLayer,
    expected_returns: ArrayLike,
    /,
    *,
    covariance: ArrayLike | None = None,
    current_weights: ArrayLike | None = None,
) -> Array:
    """Functional wrapper evaluating differentiable portfolio weights ``w*(mu)``."""
    return layer(
        expected_returns,
        covariance=covariance,
        current_weights=current_weights,
    )


__all__ = [
    "DifferentiablePortfolioLayer",
    "DifferentiablePortfolioResult",
    "PortfolioDifferentiationMode",
    "differentiable_portfolio_weights",
    "prepare_differentiable_portfolio",
]
