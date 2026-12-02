#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, cast, final, NamedTuple, NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import PyTree

from ..._iteration import (
    IterationCoordinates,
    IterationPhase,
    IterationPlan,
    IterationRecord,
    IterationRuntimeState,
    update_iteration,
)
from ..._precision import (
    PrecisionEvidenceEnvelope,
    PrecisionRequest,
    PrecisionResolution,
)
from ..._strict import StrictModule
from .._binding import LinearSolveTemplate
from .._equilibration import (
    build_transform,
    DiagonalSystemTransform,
    equilibrated_problem,
    EquilibrationPolicy,
    placeholder_transform,
)
from .._lowering import lower_operator_with_kind, LoweringKind
from .._operators import AbstractLinearOperator
from .._plans import (
    _DIRECT_BACKENDS,
    _lower_nullspace_policy,
    _method_supports_primal_factors,
    _refinement_child_policy,
    LinearSolvePlan,
)
from .._policies import (
    FGMRES,
    GMRES,
    LinearSolveControl,
)
from .._precision_scaling import (
    power_of_two_scale_columns,
    power_of_two_unscale_columns,
)
from .._preconditioner_properties import PreconditionerProperties
from .._preconditioners import AbstractPreconditioner
from .._preconditioning import PreconditionerRefreshKind, PreparedPreconditioner
from .._prepared import PreparedLinearSolve
from .._problems import LinearSystem
from .._properties import LinearCapabilityError
from .._refinement import (
    _DEFAULT_REFINEMENT_MAX_STEPS,
    IterativeRefinement,
    RefinementAcceptancePolicy,
    RefinementCriterion,
    RefinementDiagnostics,
)
from .._results import LinearIterationMetrics, LinearSolveStatus
from .._spaces import (
    _coordinate_dtype,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
    AbstractVectorSpace,
)
from ..krylov._results import KrylovBreakdownStatus
from ._compensated_residual import (
    compute_residual_columns,
    supports_compensated_residual,
    supports_float64_residual,
)


_CONTROL_BACKENDS = frozenset({"native-krylov", "native-refinement"})


@final
class _FactorOnlyOperatorStub(AbstractLinearOperator):
    """Metadata-only placeholder when direct factors drop matrix storage."""

    original_operator_type: type[AbstractLinearOperator] = eqx.field(static=True)

    def __init__(self, operator: AbstractLinearOperator, /) -> None:
        self.source = operator.source
        self.target = operator.target
        self.properties = operator.properties
        self.capabilities = operator.capabilities
        self.batch_shape = operator.batch_shape
        self.operator_id = operator.operator_id
        self.original_operator_type = type(operator)

    def mv(self, vector: PyTree[Any], /) -> NoReturn:
        del vector
        raise LinearCapabilityError(
            "Factor-only prepared operator does not retain matrix storage for mv."
        )

    def transpose_mv(self, vector: PyTree[Any], /) -> NoReturn:
        del vector
        raise LinearCapabilityError(
            "Factor-only prepared operator does not retain matrix storage for transpose_mv."
        )

    def adjoint_mv(self, vector: PyTree[Any], /) -> NoReturn:
        del vector
        raise LinearCapabilityError(
            "Factor-only prepared operator does not retain matrix storage for adjoint_mv."
        )

    def _materialize(self, /) -> NoReturn:
        raise LinearCapabilityError(
            "Factor-only prepared operator does not retain matrix storage."
        )


@final
class NativeRefinementRefreshSeed(StrictModule):
    """Problem-free child refresh state carried across nonlinear iterations."""

    child_preconditioner_arrays: AbstractPreconditioner | None
    child_preconditioner_static: AbstractPreconditioner | None = eqx.field(static=True)
    child_preconditioner_numeric_version: Array
    child_preconditioner_built_numeric_version: Array
    child_preconditioner_refresh_kind: str = eqx.field(static=True)
    child_numeric_version: Array
    nested_seed: NativeRefinementRefreshSeed | None
    numeric_version: Array

    @property
    def child_preconditioner(self) -> AbstractPreconditioner | None:
        return eqx.combine(
            self.child_preconditioner_arrays,
            self.child_preconditioner_static,
        )


@final
class NativeRefinementSymbolicState(StrictModule):
    """Coefficient-independent symbolic plans for composable iterative refinement."""

    child_template: LinearSolveTemplate
    fallback_template: LinearSolveTemplate | None
    equilibration: EquilibrationPolicy | None
    child_is_direct: bool = eqx.field(static=True)
    child_lowering_kind: LoweringKind = eqx.field(static=True)
    child_dtype: str = eqx.field(static=True)
    coordinate_dtype: str = eqx.field(static=True)
    device_bindable: bool = eqx.field(static=True)
    precision_evidence: PrecisionEvidenceEnvelope = eqx.field(static=True)


@final
class NativeRefinementState(StrictModule):
    """Prepared parent operator, equilibration transform, and reusable child solve."""

    problem: LinearSystem
    transform: DiagonalSystemTransform | None
    condition_before: Array
    condition_after: Array
    child_prepared: PreparedLinearSolve
    fallback_template: LinearSolveTemplate | None
    child_is_direct: bool = eqx.field(static=True)
    child_lowering_kind: LoweringKind = eqx.field(static=True)
    child_dtype: str = eqx.field(static=True)
    coordinate_dtype: str = eqx.field(static=True)
    precision_evidence: PrecisionEvidenceEnvelope = eqx.field(static=True)
    numeric_version: Array


@final
class NativeRefinementBackendOutput(StrictModule):
    """Execution output of the native-refinement provider."""

    value: Array
    status: Array
    iterations: Array
    refinement_steps: Array
    matvec_count: Array
    adjoint_matvec_count: Array
    rank: Array
    condition_estimate: Array
    singular_values: Array | None
    refinement: RefinementDiagnostics
    iteration_state: IterationRuntimeState | None


class _ChildSolveOutput(NamedTuple):
    value: Array
    status: Array
    iterations: Array
    matvec_count: Array


class _RefinementLimits(NamedTuple):
    rel_tol: Array
    abs_tol: Array
    structural_max_steps: int
    step_limit: Array
    min_steps: Array
    fixed_trip: bool
    has_control_max_steps: bool


class _Tier0Context(NamedTuple):
    state: NativeRefinementState
    original_operator: AbstractLinearOperator
    source_space: AbstractVectorSpace
    target_space: AbstractVectorSpace
    rhs: Array
    rhs_norm: Array
    threshold: Array
    acceptance: RefinementAcceptancePolicy
    limits: _RefinementLimits
    left_scale: Array | None
    right_scale: Array | None
    child_dtype: jnp.dtype
    child_backend: str
    iteration: IterationPlan | None
    transpose: bool
    adjoint: bool


class _Tier0Carry(NamedTuple):
    value: Array
    residual: Array
    residual_norm: Array
    applied_norm: Array
    converged: Array
    terminated: Array
    finite: Array
    fatal: Array
    fatal_status: Array
    t1_blocked: Array
    stagnated: Array
    violation_stopped: Array
    step: Array
    accepted_steps: Array
    rejected_steps: Array
    consecutive_stagnant: Array
    identity_substitutions: Array
    last_ratio: Array
    worst_ratio: Array
    child_status: Array
    child_iterations: Array
    child_matvecs: Array
    parent_matvecs: Array
    iteration_state: IterationRuntimeState | None


class _TierResult(NamedTuple):
    value: Array
    residual: Array
    residual_norm: Array
    applied_norm: Array
    converged: Array
    finite: Array
    active_tier: Array
    escalations: Array
    parent_matvecs: Array
    child_iterations: Array
    child_matvecs: Array
    terminal_status: Array
    last_child_status: Array


class _Tier1Config(NamedTuple):
    gmres_method: GMRES | FGMRES
    acceptance: RefinementAcceptancePolicy
    left_scale: Array | None
    right_scale: Array | None
    relative_tolerance: Array
    absolute_tolerance: Array
    plan_max_steps: int | None
    step_limit: Array
    has_control_max_steps: bool
    transpose: bool
    adjoint: bool
    fixed_trip: bool


class _Tier2Config(NamedTuple):
    acceptance: RefinementAcceptancePolicy
    relative_tolerance: Array
    absolute_tolerance: Array
    transpose: bool
    adjoint: bool
    fixed_trip: bool


def _refinement_method(plan: LinearSolvePlan, /) -> IterativeRefinement:
    method = plan.policy.method
    if not isinstance(method, IterativeRefinement):
        raise TypeError("native-refinement requires an IterativeRefinement method.")
    return method


def _column_inner(
    space: AbstractVectorSpace,
    left: Array,
    right: Array,
    /,
) -> Array:
    from .._runtime import _coordinate_inner

    return _coordinate_inner(space, left, right)


def _column_norm(space: AbstractVectorSpace, columns: Array, /) -> Array:
    from .._runtime import _coordinate_norm

    return _coordinate_norm(space, columns)


def _apply_riesz_if_needed(
    space: AbstractVectorSpace,
    columns: Array,
    /,
    *,
    inverse: bool,
) -> Array:
    if _has_euclidean_pairing(space):
        return columns
    from .._runtime import _inverse_riesz_coordinates, _riesz_coordinates

    return (
        _inverse_riesz_coordinates(space, columns)
        if inverse
        else _riesz_coordinates(space, columns)
    )


def _conjugate_scale_columns(
    space: AbstractVectorSpace,
    scale: Array,
    columns: Array,
    /,
) -> Array:
    """Apply ``G^{-1} diag(scale) G`` to columns (collapses to ``scale * columns`` if diagonal)."""
    if _has_diagonal_pairing(space):
        return scale[..., :, None] * columns
    rieszed = _apply_riesz_if_needed(space, columns, inverse=False)
    scaled = scale[..., :, None] * rieszed
    return _apply_riesz_if_needed(space, scaled, inverse=True)


def _lower_linear_system(
    problem: LinearSystem,
    child_dtype: jnp.dtype,
    /,
) -> tuple[LinearSystem, LoweringKind]:
    coord_dtype = _coordinate_dtype(problem.operator.source)
    if child_dtype == coord_dtype:
        return problem, "identity"
    lowered_op, kind = lower_operator_with_kind(problem.operator, child_dtype)
    nullspace = _lower_nullspace_policy(problem.nullspace_policy, child_dtype)
    lowered_problem = LinearSystem(
        lowered_op,
        nullspace_policy=nullspace,
        problem_id=f"{problem.problem_id}:lowered:{child_dtype.name}",
    )
    return lowered_problem, kind


def _build_precision_evidence(
    coord_dtype: jnp.dtype,
    child_dtype: jnp.dtype,
    acceptance: RefinementAcceptancePolicy,
    child_template: LinearSolveTemplate,
    /,
) -> PrecisionEvidenceEnvelope:
    is_complex = bool(jnp.issubdtype(coord_dtype, jnp.complexfloating))
    if acceptance.residual_accumulation == "float64":
        residual_role = "complex128" if is_complex else "float64"
    else:
        residual_role = coord_dtype.name
    roles: dict[str, str] = {
        "storage": coord_dtype.name,
        "compute": child_dtype.name,
        "residual": residual_role,
        "accumulation": residual_role,
        "certification": coord_dtype.name,
    }
    if child_template.plan.backend in _DIRECT_BACKENDS:
        roles["factorization"] = child_dtype.name
    request = PrecisionRequest("linalg-refinement", roles)
    resolution = PrecisionResolution(request, "native-refinement", roles)
    children: dict[str, PrecisionEvidenceEnvelope] = {}
    if isinstance(child_template.symbolic_state, NativeRefinementSymbolicState):
        children["child"] = child_template.symbolic_state.precision_evidence
    return PrecisionEvidenceEnvelope(
        resolution,
        roles,
        children=children,
    )


def analyze_native_refinement(
    problem: LinearSystem,
    plan: LinearSolvePlan,
    /,
) -> NativeRefinementSymbolicState:
    """Build symbolic templates for primary child and lazy fallback without factoring."""
    from .._runtime import prepare_template

    if not isinstance(problem, LinearSystem):
        raise TypeError("IterativeRefinement requires a LinearSystem.")
    method = _refinement_method(plan)
    coord_dtype = _coordinate_dtype(problem.operator.source)
    child_dtype = (
        coord_dtype if method.child_dtype is None else jnp.dtype(method.child_dtype)
    )
    eq_problem = (
        problem
        if method.equilibration is None
        else equilibrated_problem(
            problem,
            placeholder_transform(problem, method.equilibration),
            preserve_structure=True,
        )
    )
    child_problem, lowering_kind = _lower_linear_system(eq_problem, child_dtype)
    child_policy = _refinement_child_policy(
        method.child,
        plan.policy.differentiation.mode,
        plan.policy.require_device_binding,
    )
    child_template = prepare_template(
        child_problem,
        child_policy,
        rhs_layout=plan.rhs_layout,
    )
    child_is_direct = child_template.plan.backend in _DIRECT_BACKENDS
    fallback_template: LinearSolveTemplate | None = None
    if method.fallback is not None:
        fallback_policy = _refinement_child_policy(
            method.fallback,
            plan.policy.differentiation.mode,
            plan.policy.require_device_binding,
        )
        fallback_template = prepare_template(
            problem,
            fallback_policy,
            rhs_layout=plan.rhs_layout,
        )
    device_bindable = child_template.device_bindable and (
        fallback_template is None or fallback_template.device_bindable
    )
    evidence = _build_precision_evidence(
        coord_dtype,
        child_dtype,
        method.acceptance,
        child_template,
    )
    return NativeRefinementSymbolicState(
        child_template=child_template,
        fallback_template=fallback_template,
        equilibration=method.equilibration,
        child_is_direct=child_is_direct,
        child_lowering_kind=lowering_kind,
        child_dtype=child_dtype.name,
        coordinate_dtype=coord_dtype.name,
        device_bindable=device_bindable,
        precision_evidence=evidence,
    )


def _strip_direct_matrix_if_requested(
    child_prepared: PreparedLinearSolve,
    reuse_direct_factors_only: bool,
    /,
) -> PreparedLinearSolve:
    if not reuse_direct_factors_only:
        return child_prepared
    from ._jax_dense import DenseLUState

    if isinstance(child_prepared.state, DenseLUState):
        stripped_state = DenseLUState(
            matrix=None,
            factor=child_prepared.state.factor,
            pivots=child_prepared.state.pivots,
            singular=child_prepared.state.singular,
            batch_shape=child_prepared.state.batch_shape,
            matrix_finite=child_prepared.state.matrix_finite,
        )
        updated = eqx.tree_at(lambda item: item.state, child_prepared, stripped_state)
        child_problem = updated.problem
        if isinstance(child_problem, LinearSystem) and not isinstance(
            child_problem.operator, _FactorOnlyOperatorStub
        ):
            stub_problem = LinearSystem(
                _FactorOnlyOperatorStub(child_problem.operator),
                nullspace_policy=child_problem.nullspace_policy,
                problem_id=child_problem.problem_id,
            )
            updated = eqx.tree_at(lambda item: item.problem, updated, stub_problem)
        return updated
    return child_prepared


def _equilibrate_and_lower(
    problem: LinearSystem,
    method: IterativeRefinement,
    child_dtype: jnp.dtype,
    /,
) -> tuple[
    DiagonalSystemTransform | None,
    Array,
    Array,
    LinearSystem,
]:
    coord_dtype = _coordinate_dtype(problem.operator.source)
    real_dtype = jnp.empty((), dtype=coord_dtype).real.dtype
    if method.equilibration is None:
        transform: DiagonalSystemTransform | None = None
        condition_before = jnp.asarray(jnp.nan, dtype=real_dtype)
        condition_after = jnp.asarray(jnp.nan, dtype=real_dtype)
        eq_problem = problem
    else:
        transform, condition_before, condition_after = build_transform(
            problem,
            method.equilibration,
        )
        eq_problem = equilibrated_problem(problem, transform, preserve_structure=True)
    child_problem, _ = _lower_linear_system(eq_problem, child_dtype)
    return transform, condition_before, condition_after, child_problem


def bind_native_refinement(
    symbolic: NativeRefinementSymbolicState,
    problem: LinearSystem,
    plan: LinearSolvePlan,
    /,
    *,
    numeric_version: Any = 0,
) -> NativeRefinementState:
    """Equilibrate, lower, and bind the primary child solve (fallback stays lazy)."""
    from .._runtime import bind_numeric

    method = _refinement_method(plan)
    version = jnp.asarray(numeric_version, dtype=jnp.int32)
    transform, condition_before, condition_after, child_problem = _equilibrate_and_lower(
        problem, method, jnp.dtype(symbolic.child_dtype)
    )
    child_prepared = bind_numeric(
        symbolic.child_template,
        child_problem,
        numeric_version=version,
    )
    child_prepared = _strip_direct_matrix_if_requested(
        child_prepared,
        method.reuse_direct_factors_only,
    )
    return NativeRefinementState(
        problem=problem,
        transform=transform,
        condition_before=condition_before,
        condition_after=condition_after,
        child_prepared=child_prepared,
        fallback_template=symbolic.fallback_template,
        child_is_direct=symbolic.child_is_direct,
        child_lowering_kind=symbolic.child_lowering_kind,
        child_dtype=symbolic.child_dtype,
        coordinate_dtype=symbolic.coordinate_dtype,
        precision_evidence=symbolic.precision_evidence,
        numeric_version=version,
    )


def _seed_child_preconditioner(
    seed: NativeRefinementRefreshSeed,
    child_template: LinearSolveTemplate,
    child_problem: LinearSystem,
    /,
) -> PreparedPreconditioner | None:
    prec_plan = child_template.plan.preconditioner_plan
    if prec_plan is None:
        return None
    action = seed.child_preconditioner
    if action is None:
        raise ValueError(
            "Prepared refinement refresh seed is missing its child preconditioner."
        )
    policy = prec_plan.policy
    setup_operator = (
        None
        if policy.preconditioner is not None
        else policy.resolve_setup_operator(child_problem.operator)
    )
    return PreparedPreconditioner(
        action,
        setup_operator,
        prec_plan,
        numeric_version=seed.child_preconditioner_numeric_version,
        built_numeric_version=seed.child_preconditioner_built_numeric_version,
        refresh_kind=cast(
            PreconditionerRefreshKind, seed.child_preconditioner_refresh_kind
        ),
    )


def _refresh_child_prepared(
    symbolic: NativeRefinementSymbolicState,
    previous_state: NativeRefinementState | NativeRefinementRefreshSeed,
    child_problem: LinearSystem,
    /,
) -> PreparedLinearSolve:
    from .._runtime import (
        _operator_symbolic_contract,
        bind_numeric,
        refresh as refresh_linear,
    )

    if isinstance(previous_state, NativeRefinementRefreshSeed):
        prev_prec = _seed_child_preconditioner(
            previous_state, symbolic.child_template, child_problem
        )
        child_seed = PreparedLinearSolve(
            child_problem,
            symbolic.child_template,
            previous_state.nested_seed,
            preconditioning_state=prev_prec,
            numeric_version=previous_state.child_numeric_version,
        )
        return refresh_linear(child_seed, child_problem)

    prev_child = previous_state.child_prepared
    prev_op = prev_child.problem.operator
    if isinstance(prev_op, _FactorOnlyOperatorStub):
        if child_problem.problem_id != prev_child.problem.problem_id:
            raise ValueError("Numeric refreshes must preserve problem_id.")
        if type(
            child_problem.operator
        ) is not prev_op.original_operator_type or _operator_symbolic_contract(
            child_problem.operator
        ) != _operator_symbolic_contract(prev_op):
            raise ValueError("Numeric refreshes must preserve the symbolic solve plan.")
        return bind_numeric(
            symbolic.child_template,
            child_problem,
            numeric_version=prev_child.numeric_version + jnp.asarray(1, dtype=jnp.int32),
        )
    return refresh_linear(prev_child, child_problem)


def refresh_native_refinement(
    symbolic: NativeRefinementSymbolicState,
    previous_state: NativeRefinementState | NativeRefinementRefreshSeed | None,
    problem: LinearSystem,
    plan: LinearSolvePlan,
    /,
    *,
    numeric_version: Any = None,
) -> NativeRefinementState:
    """Re-equilibrate and refresh primary child factors while preserving templates."""
    if previous_state is None:
        return bind_native_refinement(
            symbolic,
            problem,
            plan,
            numeric_version=0 if numeric_version is None else numeric_version,
        )
    method = _refinement_method(plan)
    transform, condition_before, condition_after, child_problem = _equilibrate_and_lower(
        problem, method, jnp.dtype(symbolic.child_dtype)
    )
    child_prepared = _refresh_child_prepared(symbolic, previous_state, child_problem)
    child_prepared = _strip_direct_matrix_if_requested(
        child_prepared,
        method.reuse_direct_factors_only,
    )
    next_version = (
        previous_state.numeric_version + jnp.asarray(1, dtype=jnp.int32)
        if numeric_version is None
        else jnp.asarray(numeric_version, dtype=jnp.int32)
    )
    return NativeRefinementState(
        problem=problem,
        transform=transform,
        condition_before=condition_before,
        condition_after=condition_after,
        child_prepared=child_prepared,
        fallback_template=symbolic.fallback_template,
        child_is_direct=symbolic.child_is_direct,
        child_lowering_kind=symbolic.child_lowering_kind,
        child_dtype=symbolic.child_dtype,
        coordinate_dtype=symbolic.coordinate_dtype,
        precision_evidence=symbolic.precision_evidence,
        numeric_version=next_version,
    )


def release_native_refinement(state: NativeRefinementState, /) -> bool | Array:
    """Release any provider-owned resources held by the primary child state."""
    from ._provider import provider_for

    child_provider = provider_for(state.child_prepared.plan.backend)
    return child_provider.release(state.child_prepared.state)


def _has_host_sparse(template: LinearSolveTemplate, /) -> bool:
    return template.plan.uses_host_sparse


def _backend_supports_batched_transformed(backend: str, provider: Any, /) -> bool:
    return bool(provider.supports_batched_transformed) or backend == "jax-dense"


def supports_native_refinement_transformed(state: NativeRefinementState, /) -> bool:
    """Whether prepared child (and any lazy fallback) supports transpose/adjoint reuse."""
    from ._provider import provider_for

    batched = bool(state.problem.operator.batch_shape)
    child_backend = state.child_prepared.plan.backend
    child_provider = provider_for(child_backend)
    if not child_provider.supports_transformed(state.child_prepared.state):
        return False
    if batched and not _backend_supports_batched_transformed(
        child_backend, child_provider
    ):
        return False
    if state.fallback_template is not None:
        fb_plan = state.fallback_template.plan
        fb_provider = provider_for(fb_plan.backend)
        if batched and not _backend_supports_batched_transformed(
            fb_plan.backend, fb_provider
        ):
            return False
        if fb_plan.backend not in (
            "host-sparse",
            "cudss",
        ) and not _method_supports_primal_factors(
            state.problem,
            fb_plan.policy.method,
            resolved_plan=fb_plan,
        ):
            return False
    return True


def _apply_block(
    operator: AbstractLinearOperator,
    columns: Array,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> Array:
    if adjoint:
        return operator.adjoint_mv_block(columns)
    if transpose:
        return operator.transpose_mv_block(columns)
    return operator.mv_block(columns)


def _is_coordinate_transformed_state(child_state: Any, /) -> bool:
    from ._jax_dense import DenseLUState, DenseMixedPrecisionLUState
    from ._jax_sparse import HostSparseState

    return isinstance(
        child_state,
        (DenseLUState, DenseMixedPrecisionLUState, HostSparseState),
    )


def _extract_matvec_count(output: Any, status_shape: tuple[int, ...], /) -> Array:
    from ._lineax import LineaxBackendOutput
    from ._native_block_krylov import NativeBlockKrylovBackendOutput
    from ._native_krylov import NativeKrylovBackendOutput

    if isinstance(
        output,
        (
            NativeKrylovBackendOutput,
            NativeBlockKrylovBackendOutput,
            NativeRefinementBackendOutput,
            LineaxBackendOutput,
        ),
    ):
        return jnp.broadcast_to(
            jnp.asarray(output.matvec_count, dtype=jnp.int32),
            status_shape,
        )
    return jnp.zeros(status_shape, dtype=jnp.int32)


def _solve_child_columns(
    child_prepared: PreparedLinearSolve,
    rhs_columns: Array,
    /,
    *,
    transpose: bool,
    adjoint: bool,
    control: LinearSolveControl | None,
    apply_metric: bool = True,
) -> _ChildSolveOutput:
    """Invoke the prepared child provider directly on canonical coordinate columns."""
    from ._provider import provider_for

    provider = provider_for(child_prepared.plan.backend)
    status_shape = rhs_columns.shape[:-2] + (rhs_columns.shape[-1],)
    child_control = control if child_prepared.plan.backend in _CONTROL_BACKENDS else None
    if transpose or adjoint:
        metric_transform = (
            apply_metric
            and adjoint
            and _is_coordinate_transformed_state(child_prepared.state)
        )
        backend_rhs = (
            _apply_riesz_if_needed(
                child_prepared.problem.operator.source,
                rhs_columns,
                inverse=False,
            )
            if metric_transform
            else rhs_columns
        )
        output = provider.solve_transformed(
            child_prepared.state,
            backend_rhs,
            child_prepared.plan,
            adjoint=adjoint,
            control=child_control,
        )
        value = (
            _apply_riesz_if_needed(
                child_prepared.problem.operator.target,
                output.value,
                inverse=True,
            )
            if metric_transform
            else output.value
        )
    else:
        output = provider.solve(
            child_prepared.state,
            rhs_columns,
            child_prepared.plan,
            initial_guess=None,
            control=child_control,
        )
        value = output.value
    status = jnp.broadcast_to(
        jnp.asarray(output.status, dtype=jnp.int32),
        status_shape,
    )
    iterations = jnp.broadcast_to(
        jnp.asarray(output.iterations, dtype=jnp.int32),
        status_shape,
    )
    matvecs = _extract_matvec_count(output, status_shape)
    return _ChildSolveOutput(value, status, iterations, matvecs)


def _is_fatal_child_status(status: Array, /) -> Array:
    return (
        (status == int(LinearSolveStatus.BREAKDOWN))
        | (status == int(LinearSolveStatus.SINGULAR))
        | (status == int(LinearSolveStatus.NONFINITE_INPUT))
        | (status == int(LinearSolveStatus.NONFINITE_OUTPUT))
        | (status == int(LinearSolveStatus.CAPABILITY_REJECTED))
        | (status == int(LinearSolveStatus.INCOMPATIBLE_STRUCTURE))
        | (status == int(LinearSolveStatus.ADJOINT_FAILED))
    )


def _equilibration_scales(
    transform: DiagonalSystemTransform | None,
    coord_dtype: jnp.dtype,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> tuple[Array | None, Array | None]:
    if transform is None or transform.mode == "none":
        return None, None
    left = transform.left_scale.astype(coord_dtype)
    right = transform.right_scale.astype(coord_dtype)
    if transpose or adjoint:
        left, right = right, left
        if adjoint:
            left = jnp.conj(left)
            right = jnp.conj(right)
    return left, right


def _prepare_scaled_child_rhs(
    orig_source: AbstractVectorSpace,
    residual_columns: Array,
    left_scale: Array | None,
    /,
    *,
    adjoint: bool,
    coord_transformed_adjoint: bool,
) -> Array:
    if coord_transformed_adjoint:
        # (A*)^{-1} = G_V^{-1} D_L^H (A_tilde^H)^{-1} D_R^H G_U.
        work_rhs = _apply_riesz_if_needed(orig_source, residual_columns, inverse=False)
        return work_rhs if left_scale is None else left_scale[..., :, None] * work_rhs
    if left_scale is None:
        return residual_columns
    if adjoint:
        return _conjugate_scale_columns(orig_source, left_scale, residual_columns)
    return left_scale[..., :, None] * residual_columns


def _finalize_scaled_child_correction(
    orig_target: AbstractVectorSpace,
    correction: Array,
    right_scale: Array | None,
    /,
    *,
    adjoint: bool,
    coord_transformed_adjoint: bool,
) -> Array:
    if coord_transformed_adjoint:
        scaled = (
            correction if right_scale is None else right_scale[..., :, None] * correction
        )
        return _apply_riesz_if_needed(orig_target, scaled, inverse=True)
    if right_scale is None:
        return correction
    if adjoint:
        return _conjugate_scale_columns(orig_target, right_scale, correction)
    return right_scale[..., :, None] * correction


def _apply_child_with_scaling(
    state: NativeRefinementState,
    residual_columns: Array,
    acceptance: RefinementAcceptancePolicy,
    left_scale: Array | None,
    right_scale: Array | None,
    /,
    *,
    transpose: bool,
    adjoint: bool,
    control: LinearSolveControl | None,
) -> _ChildSolveOutput:
    coord_dtype = residual_columns.dtype
    child_dtype = jnp.dtype(state.child_dtype)
    orig_op = state.problem.operator
    coord_transformed_adjoint = adjoint and _is_coordinate_transformed_state(
        state.child_prepared.state
    )
    work_rhs = _prepare_scaled_child_rhs(
        orig_op.source,
        residual_columns,
        left_scale,
        adjoint=adjoint,
        coord_transformed_adjoint=coord_transformed_adjoint,
    )
    use_scaling = (
        acceptance.residual_scaling == "power-of-two" and child_dtype != coord_dtype
    )
    if use_scaling:
        scaled_rhs, exponents = power_of_two_scale_columns(
            work_rhs,
            target_dtype=child_dtype,
        )
    else:
        scaled_rhs = work_rhs.astype(child_dtype)
        exponents = jnp.zeros(
            residual_columns.shape[:-2] + (residual_columns.shape[-1],),
            dtype=jnp.int32,
        )
    child_out = _solve_child_columns(
        state.child_prepared,
        scaled_rhs,
        transpose=transpose,
        adjoint=adjoint,
        control=control,
        apply_metric=not coord_transformed_adjoint,
    )
    correction = (
        power_of_two_unscale_columns(
            child_out.value,
            exponents,
            output_dtype=coord_dtype,
        )
        if use_scaling
        else child_out.value.astype(coord_dtype)
    )
    correction = _finalize_scaled_child_correction(
        orig_op.target,
        correction,
        right_scale,
        adjoint=adjoint,
        coord_transformed_adjoint=coord_transformed_adjoint,
    )
    return _ChildSolveOutput(
        correction,
        child_out.status,
        child_out.iterations,
        child_out.matvec_count,
    )


def _effective_criterion(
    operator: AbstractLinearOperator,
    acceptance: RefinementAcceptancePolicy,
    /,
    *,
    transpose: bool,
) -> RefinementCriterion:
    # A^T is not self-adjoint in a non-Euclidean pairing G even when A is G-SPD.
    if (
        acceptance.criterion == "energy"
        and transpose
        and not _has_euclidean_pairing(operator.source)
    ):
        return "residual"
    return acceptance.criterion


def _compute_damping_alpha(
    operator: AbstractLinearOperator,
    target_space: AbstractVectorSpace,
    source_space: AbstractVectorSpace,
    residual: Array,
    direction: Array,
    acceptance: RefinementAcceptancePolicy,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> tuple[Array, int]:
    real_dtype = residual.real.dtype
    one = jnp.ones(residual.shape[:-2] + (residual.shape[-1],), dtype=real_dtype)
    if not acceptance.damping:
        return one, 0
    applied_d = _apply_block(operator, direction, transpose=transpose, adjoint=adjoint)
    criterion = _effective_criterion(operator, acceptance, transpose=transpose)
    match criterion:
        case "residual":
            numerator = jnp.real(_column_inner(target_space, residual, applied_d))
            denominator = jnp.real(_column_inner(target_space, applied_d, applied_d))
        case "energy":
            numerator = jnp.real(_column_inner(source_space, residual, direction))
            denominator = jnp.real(_column_inner(source_space, direction, applied_d))
        case _:
            assert_never(criterion)
    zero = jnp.zeros((), dtype=real_dtype)
    valid = jnp.isfinite(numerator) & jnp.isfinite(denominator) & (denominator > zero)
    safe_den = jnp.where(valid, denominator, jnp.ones_like(denominator))
    raw_alpha = jnp.where(valid, numerator / safe_den, one)
    positive = valid & (raw_alpha > zero)
    max_alpha = jnp.asarray(acceptance.max_damping, dtype=real_dtype)
    alpha = jnp.where(positive, jnp.minimum(raw_alpha, max_alpha), one)
    return alpha, 1


def _evaluate_acceptance(
    operator: AbstractLinearOperator,
    target_space: AbstractVectorSpace,
    source_space: AbstractVectorSpace,
    residual: Array,
    residual_norm: Array,
    candidate_residual_norm: Array,
    committed_displacement: Array,
    acceptance: RefinementAcceptancePolicy,
    /,
    *,
    transpose: bool,
    adjoint: bool,
) -> tuple[Array, Array, int]:
    """Return ``(contract_ok, strict_progress, extra_matvecs)`` per column."""
    real_dtype = residual_norm.dtype
    eps_p = jnp.asarray(jnp.finfo(real_dtype).eps, dtype=real_dtype)
    slack_factor = jnp.asarray(acceptance.ulp_slack, dtype=real_dtype) * eps_p
    one = jnp.ones((), dtype=real_dtype)
    criterion = _effective_criterion(operator, acceptance, transpose=transpose)
    match criterion:
        case "residual":
            contract_ok = candidate_residual_norm <= (one + slack_factor) * residual_norm
            stagnation_factor = jnp.asarray(
                acceptance.stagnation_threshold, dtype=real_dtype
            )
            strict_progress = candidate_residual_norm <= stagnation_factor * residual_norm
            return contract_ok, strict_progress, 0
        case "energy":
            # Monitor on the committed displacement h = y' - y to prevent silent
            # rounding stagnation when y + d == y in finite precision.
            h_norm = _column_norm(source_space, committed_displacement)
            h_nonzero = h_norm > jnp.zeros((), dtype=real_dtype)
            ah = _apply_block(
                operator,
                committed_displacement,
                transpose=transpose,
                adjoint=adjoint,
            )
            ah_norm = _column_norm(target_space, ah)
            quad = jnp.real(_column_inner(source_space, committed_displacement, ah))
            lin = jnp.real(_column_inner(source_space, residual, committed_displacement))
            delta_e = jnp.asarray(0.5, dtype=real_dtype) * quad - lin
            slack = slack_factor * (residual_norm * h_norm + ah_norm * h_norm)
            contract_ok = h_nonzero & jnp.isfinite(delta_e) & (delta_e <= slack)
            strict_progress = h_nonzero & jnp.isfinite(delta_e) & (delta_e < -slack)
            return contract_ok, strict_progress, 1
        case _:
            assert_never(criterion)


def _build_dynamic_control(
    acceptance: RefinementAcceptancePolicy,
    child_backend: str,
    child_dtype: jnp.dtype,
    residual_norm: Array,
    rhs_norm: Array,
    active: Array,
    relative_tolerance: Array,
    /,
) -> LinearSolveControl | None:
    if not acceptance.dynamic_child_tolerance or child_backend not in _CONTROL_BACKENDS:
        return None
    real_dtype = residual_norm.dtype
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    rel_res = residual_norm / jnp.maximum(rhs_norm, tiny)
    zero = jnp.zeros((), dtype=real_dtype)
    max_active_rel = jnp.max(jnp.where(active, rel_res, zero), initial=zero)
    child_real = jnp.empty((), dtype=child_dtype).real.dtype
    floor = jnp.asarray(2.0, dtype=real_dtype) * jnp.asarray(
        jnp.finfo(child_real).eps, dtype=real_dtype
    )
    ceiling = jnp.asarray(0.5, dtype=real_dtype)
    raw = relative_tolerance / jnp.maximum(max_active_rel, tiny)
    budget = jnp.clip(raw, floor, ceiling)
    budget = jnp.where(jnp.isfinite(budget), budget, floor)
    return LinearSolveControl(relative_tolerance=budget)


def _update_refinement_iteration(
    iteration: IterationPlan | None,
    iteration_state: IterationRuntimeState | None,
    step: Array,
    residual_norm: Array,
    rhs_norm: Array,
    status: Array,
    matvec_count: Array,
    active: Array,
    committed: Array,
    accepted_steps: Array,
    rejected_steps: Array,
    /,
) -> IterationRuntimeState | None:
    if (
        iteration is None
        or iteration_state is None
        or iteration.granularity != "inner-iteration"
    ):
        return iteration_state
    real_dtype = residual_norm.dtype
    zero_real = jnp.zeros((), dtype=real_dtype)
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    target_shape = iteration_state.initial.metrics.residual_norm.shape
    res_metric = residual_norm.reshape(target_shape)
    rhs_metric = rhs_norm.reshape(target_shape)
    rel_metric = jnp.where(
        rhs_metric > zero_real,
        res_metric / jnp.maximum(rhs_metric, tiny),
        res_metric,
    )
    status_metric = status.reshape(target_shape)
    mvs_metric = matvec_count.reshape(target_shape)
    active_metric = active.reshape(target_shape)
    any_committed = jnp.any(active & committed)
    phase = jnp.where(
        any_committed,
        int(IterationPhase.COMMIT),
        int(IterationPhase.ATTEMPT),
    ).astype(jnp.int32)
    metrics = LinearIterationMetrics(
        residual_norm=res_metric,
        relative_residual=rel_metric,
        normal_residual_norm=jnp.full(target_shape, jnp.nan, dtype=real_dtype),
        iterations=jnp.broadcast_to(step, target_shape),
        matvec_count=mvs_metric,
        adjoint_matvec_count=jnp.zeros(target_shape, dtype=jnp.int32),
        condition_estimate=jnp.full(target_shape, jnp.nan, dtype=real_dtype),
        breakdown_status=status_metric,
    )
    record = IterationRecord(
        IterationCoordinates(
            phase,
            step,
            attempt=step,
            accepted=jnp.max(accepted_steps, initial=zero_i32),
            rejected=jnp.max(rejected_steps, initial=zero_i32),
            active=active_metric,
            committed=any_committed,
            terminal=False,
        ),
        status_metric,
        metrics,
    )
    return update_iteration(iteration, iteration_state, record)


def _krylov_breakdown_to_status(
    breakdown: Array,
    converged: Array,
    finite: Array,
    /,
) -> Array:
    non_blocking = (breakdown == int(KrylovBreakdownStatus.NONE)) | (
        breakdown == int(KrylovBreakdownStatus.HAPPY)
    )
    status = jnp.full(
        breakdown.shape, int(LinearSolveStatus.MAXIMUM_STEPS_REACHED), dtype=jnp.int32
    )
    status = jnp.where(
        ~non_blocking,
        int(LinearSolveStatus.BREAKDOWN),
        status,
    )
    status = jnp.where(
        breakdown == int(KrylovBreakdownStatus.STAGNATION),
        int(LinearSolveStatus.STAGNATION),
        status,
    )
    status = jnp.where(
        (breakdown == int(KrylovBreakdownStatus.NONFINITE_ACTION)) | ~finite,
        int(LinearSolveStatus.NONFINITE_OUTPUT),
        status,
    )
    return jnp.where(converged & finite, int(LinearSolveStatus.SUCCESS), status).astype(
        jnp.int32
    )


def _resolve_tier1_step_budget(
    n: int, restart: int, config: _Tier1Config, /
) -> tuple[int, Array]:
    cycles = 4 if config.plan_max_steps is None else min(max(config.plan_max_steps, 1), 4)
    gmres_cap = min(n, max(restart * cycles, restart))
    if config.fixed_trip:
        max_steps = gmres_cap
        limit = (
            jnp.minimum(config.step_limit, jnp.asarray(max_steps, dtype=jnp.int32))
            if config.has_control_max_steps
            else jnp.asarray(max_steps, dtype=jnp.int32)
        )
        return max_steps, limit
    if config.has_control_max_steps:
        max_steps = n
        limit = jnp.minimum(
            jnp.maximum(config.step_limit, jnp.asarray(0, dtype=jnp.int32)),
            jnp.asarray(n, dtype=jnp.int32),
        )
        return max_steps, limit
    return gmres_cap, jnp.asarray(gmres_cap, dtype=jnp.int32)


def _tier1_merge_candidate(
    operand: _TierResult,
    needs_tier1: Array,
    cand_value: Array,
    cand_res: Array,
    cand_app: Array,
    target_space: AbstractVectorSpace,
    threshold: Array,
    gmres_iters: Array,
    gmres_mvs: Array,
    gmres_breakdown: Array,
    /,
) -> _TierResult:
    zero_i32 = jnp.zeros((), dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    cand_norm = _column_norm(target_space, cand_res)
    cand_app_norm = _column_norm(target_space, cand_app)
    cand_finite = jnp.all(jnp.isfinite(cand_value), axis=-2) & jnp.isfinite(cand_norm)
    cand_conv = cand_finite & (cand_norm <= threshold)
    improved = cand_finite & (
        (cand_norm < operand.residual_norm) | cand_conv | ~operand.finite
    )
    take = needs_tier1 & improved
    safe_val = jnp.where(take[None, :], cand_value, jnp.zeros_like(operand.value))
    safe_res = jnp.where(take[None, :], cand_res, jnp.zeros_like(operand.residual))
    t1_status = _krylov_breakdown_to_status(gmres_breakdown, cand_conv, cand_finite)
    t1_status = jnp.where(
        ~cand_conv
        & (operand.terminal_status == int(LinearSolveStatus.SINGULAR))
        & (gmres_breakdown == int(KrylovBreakdownStatus.NONE)),
        operand.terminal_status,
        t1_status,
    )
    return _TierResult(
        value=jnp.where(take[None, :], safe_val, operand.value),
        residual=jnp.where(take[None, :], safe_res, operand.residual),
        residual_norm=jnp.where(take, cand_norm, operand.residual_norm),
        applied_norm=jnp.where(take, cand_app_norm, operand.applied_norm),
        converged=operand.converged | (take & cand_conv),
        finite=jnp.where(take, cand_finite, operand.finite),
        active_tier=jnp.where(
            needs_tier1,
            one_i32,
            operand.active_tier,
        ),
        escalations=operand.escalations + needs_tier1.astype(jnp.int32),
        parent_matvecs=operand.parent_matvecs
        + jnp.where(needs_tier1, gmres_mvs + one_i32, zero_i32),
        child_iterations=operand.child_iterations
        + jnp.where(needs_tier1, gmres_iters, zero_i32),
        child_matvecs=operand.child_matvecs
        + jnp.where(needs_tier1, gmres_iters, zero_i32),
        terminal_status=jnp.where(needs_tier1, t1_status, operand.terminal_status),
        last_child_status=operand.last_child_status,
    )


def _run_tier1_gmres_ir(
    state: NativeRefinementState,
    operator: AbstractLinearOperator,
    target_space: AbstractVectorSpace,
    rhs: Array,
    current: _TierResult,
    needs_tier1: Array,
    config: _Tier1Config,
    /,
) -> _TierResult:
    """Shared-factor GMRES-IR reusing Tier-0 prepared factors without refactorization."""
    from ._native_krylov import _fgmres_raw

    # Only supported for unbatched operators (enforced at plan time).
    n = operator.source.size
    k = rhs.shape[-1]
    if n == 0 or k == 0:
        return current
    restart = min(max(config.gmres_method.restart, 1), n)
    max_gmres_steps, gmres_step_limit = _resolve_tier1_step_budget(n, restart, config)
    zero_real = jnp.zeros((), dtype=rhs.real.dtype)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def inner_fn(u: Array, v: Array) -> Array:
        return target_space.inner(target_space.unflatten(u), target_space.unflatten(v))

    def matvec_fn(v: Array) -> Array:
        col = v[:, None]
        _, applied = compute_residual_columns(
            operator,
            col,
            jnp.zeros_like(col),
            mode=config.acceptance.residual_accumulation,
            transpose=config.transpose,
            adjoint=config.adjoint,
        )
        return applied[:, 0]

    def precondition_fn(v: Array, _iter: Array) -> Array:
        out = _apply_child_with_scaling(
            state,
            v[:, None],
            config.acceptance,
            config.left_scale,
            config.right_scale,
            transpose=config.transpose,
            adjoint=config.adjoint,
            control=None,
        )
        return out.value[:, 0]

    def execute_tier1(operand: _TierResult) -> _TierResult:
        rhs_norm = _column_norm(target_space, rhs)
        threshold = config.absolute_tolerance + config.relative_tolerance * rhs_norm
        base_y = jnp.where(
            operand.finite[None, :], operand.value, jnp.zeros_like(operand.value)
        )
        base_r = jnp.where(operand.finite[None, :], operand.residual, rhs)
        masked_r = jnp.where(needs_tier1[None, :], base_r, jnp.zeros_like(base_r))

        def solve_one_column(col_idx: Array) -> tuple[Array, Array, Array, Array]:
            r0_col = masked_r[:, col_idx]
            delta, aux, _ = _fgmres_raw(
                matvec_fn,
                r0_col,
                jnp.zeros_like(r0_col),
                inner_fn,
                precondition_fn,
                max_gmres_steps,
                restart,
                config.gmres_method.stagnation_iterations,
                zero_real,
                threshold[col_idx],
                step_limit=gmres_step_limit,
                identity_preconditioner=False,
                orthogonalization=config.gmres_method.orthogonalization,
                driver="fixed-trip" if config.fixed_trip else "early-exit",
            )
            return delta, aux[0], one_i32 + aux[0] + aux[5], aux[4]

        delta_cols, gmres_iters, gmres_mvs, gmres_breakdown = jax.vmap(solve_one_column)(
            jnp.arange(k, dtype=jnp.int32)
        )
        cand_value = base_y + jnp.swapaxes(delta_cols, 0, 1)
        cand_res, cand_app = compute_residual_columns(
            operator,
            cand_value,
            rhs,
            mode=config.acceptance.residual_accumulation,
            transpose=config.transpose,
            adjoint=config.adjoint,
        )
        return _tier1_merge_candidate(
            operand,
            needs_tier1,
            cand_value,
            cand_res,
            cand_app,
            target_space,
            threshold,
            gmres_iters,
            gmres_mvs,
            gmres_breakdown,
        )

    return jax.lax.cond(
        jnp.any(needs_tier1),
        execute_tier1,
        lambda operand: operand,
        current,
    )


def _run_tier2_fallback(
    state: NativeRefinementState,
    operator: AbstractLinearOperator,
    target_space: AbstractVectorSpace,
    rhs: Array,
    current: _TierResult,
    needs_tier2: Array,
    config: _Tier2Config,
    /,
) -> _TierResult:
    """Lazy device-bound fallback solve invoked only when Tier 0/1 fails."""
    fallback_template = state.fallback_template
    if fallback_template is None:
        return current
    from .._runtime import bind_numeric
    from ._provider import provider_for

    zero_i32 = jnp.zeros((), dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def execute_tier2(operand: _TierResult) -> _TierResult:
        masked_rhs = jnp.where(needs_tier2[..., None, :], rhs, jnp.zeros_like(rhs))
        prepared_fb = bind_numeric(
            fallback_template,
            state.problem,
            numeric_version=state.numeric_version,
        )
        fb_out = _solve_child_columns(
            prepared_fb,
            masked_rhs,
            transpose=config.transpose,
            adjoint=config.adjoint,
            control=None,
        )
        fb_val, fb_status = jax.lax.optimization_barrier((fb_out.value, fb_out.status))
        released = provider_for(prepared_fb.plan.backend).release(prepared_fb.state)
        if eqx.is_array(released):
            fb_val, _ = jax.lax.optimization_barrier((fb_val, released))
        cand_value = fb_val
        cand_res, cand_app = compute_residual_columns(
            operator,
            cand_value,
            rhs,
            mode=config.acceptance.residual_accumulation,
            transpose=config.transpose,
            adjoint=config.adjoint,
        )
        cand_norm = _column_norm(target_space, cand_res)
        cand_app_norm = _column_norm(target_space, cand_app)
        rhs_norm = _column_norm(target_space, rhs)
        threshold = config.absolute_tolerance + config.relative_tolerance * rhs_norm
        cand_finite = jnp.all(jnp.isfinite(cand_value), axis=-2) & jnp.isfinite(cand_norm)
        admissible = cand_finite & ~_is_fatal_child_status(fb_status)
        cand_conv = admissible & (cand_norm <= threshold)
        improved = admissible & (
            (cand_norm <= operand.residual_norm) | cand_conv | ~operand.finite
        )
        take = needs_tier2 & improved
        safe_val = jnp.where(
            take[..., None, :], cand_value, jnp.zeros_like(operand.value)
        )
        safe_res = jnp.where(
            take[..., None, :], cand_res, jnp.zeros_like(operand.residual)
        )
        t2_status = jnp.where(
            cand_conv,
            int(LinearSolveStatus.SUCCESS),
            jnp.where(
                fb_status != int(LinearSolveStatus.SUCCESS),
                fb_status,
                jnp.where(
                    cand_finite,
                    int(LinearSolveStatus.RESIDUAL_TOO_LARGE),
                    int(LinearSolveStatus.NONFINITE_OUTPUT),
                ),
            ),
        ).astype(jnp.int32)
        return _TierResult(
            value=jnp.where(take[..., None, :], safe_val, operand.value),
            residual=jnp.where(take[..., None, :], safe_res, operand.residual),
            residual_norm=jnp.where(take, cand_norm, operand.residual_norm),
            applied_norm=jnp.where(take, cand_app_norm, operand.applied_norm),
            converged=operand.converged | (take & cand_conv),
            finite=jnp.where(take, cand_finite, operand.finite),
            active_tier=jnp.where(
                needs_tier2,
                jnp.asarray(2, dtype=jnp.int32),
                operand.active_tier,
            ),
            escalations=operand.escalations + needs_tier2.astype(jnp.int32),
            parent_matvecs=operand.parent_matvecs
            + jnp.where(needs_tier2, fb_out.matvec_count + one_i32, zero_i32),
            child_iterations=operand.child_iterations
            + jnp.where(needs_tier2, fb_out.iterations, zero_i32),
            child_matvecs=operand.child_matvecs,
            terminal_status=jnp.where(needs_tier2, t2_status, operand.terminal_status),
            last_child_status=jnp.where(
                needs_tier2, fb_status, operand.last_child_status
            ),
        )

    if _has_host_sparse(fallback_template):
        if bool(jax.device_get(jnp.any(needs_tier2))):
            return execute_tier2(current)
        return current
    return jax.lax.cond(
        jnp.any(needs_tier2),
        execute_tier2,
        lambda operand: operand,
        current,
    )


def _resolve_refinement_limits(
    plan: LinearSolvePlan,
    control: LinearSolveControl | None,
    real_dtype: jnp.dtype,
    /,
) -> _RefinementLimits:
    fixed_trip = plan.policy.differentiation.mode == "algorithmic"
    rel_tol_val = (
        plan.policy.tolerance.relative
        if control is None or control.relative_tolerance is None
        else control.relative_tolerance
    )
    abs_tol_val = (
        plan.policy.tolerance.absolute
        if control is None or control.absolute_tolerance is None
        else control.absolute_tolerance
    )
    structural_max_steps = (
        _DEFAULT_REFINEMENT_MAX_STEPS
        if plan.policy.tolerance.max_steps is None
        else plan.policy.tolerance.max_steps
    )
    if control is None or control.maximum_steps is None:
        has_control_max = False
        step_limit = jnp.asarray(structural_max_steps, dtype=jnp.int32)
    else:
        has_control_max = True
        requested_limit = jnp.asarray(control.maximum_steps, dtype=jnp.int32)
        step_limit = (
            jnp.minimum(
                requested_limit, jnp.asarray(structural_max_steps, dtype=jnp.int32)
            )
            if fixed_trip
            else requested_limit
        )
    min_steps = (
        jnp.asarray(plan.policy.tolerance.min_steps, dtype=jnp.int32)
        if control is None or control.minimum_steps is None
        else jnp.asarray(control.minimum_steps, dtype=jnp.int32)
    )
    return _RefinementLimits(
        rel_tol=jnp.asarray(rel_tol_val, dtype=real_dtype),
        abs_tol=jnp.asarray(abs_tol_val, dtype=real_dtype),
        structural_max_steps=structural_max_steps,
        step_limit=step_limit,
        min_steps=min_steps,
        fixed_trip=fixed_trip,
        has_control_max_steps=has_control_max,
    )


def _initialize_tier0_carry(
    ctx: _Tier0Context,
    initial_guess: Array | None,
    iteration_state: IterationRuntimeState | None,
    /,
) -> tuple[_Tier0Carry, Array, Array, Array]:
    coord_dtype = ctx.rhs.dtype
    real_dtype = ctx.rhs.real.dtype
    col_shape = ctx.rhs.shape[:-2] + (ctx.rhs.shape[-1],)
    rhs_finite = jnp.all(jnp.isfinite(ctx.rhs), axis=-2) & jnp.isfinite(ctx.rhs_norm)
    if initial_guess is None:
        y0 = jnp.zeros(
            ctx.rhs.shape[:-2] + (ctx.source_space.size, ctx.rhs.shape[-1]),
            dtype=coord_dtype,
        )
        r0 = ctx.rhs
        r0_norm = ctx.rhs_norm
        app0_norm = jnp.zeros(col_shape, dtype=real_dtype)
        init_mvs = jnp.zeros(col_shape, dtype=jnp.int32)
    else:
        y0 = initial_guess.astype(coord_dtype)
        r0, app0 = compute_residual_columns(
            ctx.original_operator,
            y0,
            ctx.rhs,
            mode=ctx.acceptance.residual_accumulation,
            transpose=ctx.transpose,
            adjoint=ctx.adjoint,
        )
        r0_norm = _column_norm(ctx.target_space, r0)
        app0_norm = _column_norm(ctx.target_space, app0)
        init_mvs = jnp.ones(col_shape, dtype=jnp.int32)

    init_finite = rhs_finite & jnp.all(jnp.isfinite(y0), axis=-2) & jnp.isfinite(r0_norm)
    init_converged = (
        init_finite & (r0_norm <= ctx.threshold) & (ctx.limits.min_steps == 0)
    )
    zero_i32 = jnp.zeros(col_shape, dtype=jnp.int32)
    zero_bool = jnp.zeros(col_shape, dtype=jnp.bool_)
    nan_real = jnp.full(col_shape, jnp.nan, dtype=real_dtype)
    zero_real = jnp.zeros(col_shape, dtype=real_dtype)
    success_i32 = jnp.full(col_shape, int(LinearSolveStatus.SUCCESS), dtype=jnp.int32)
    carry = _Tier0Carry(
        value=y0,
        residual=r0,
        residual_norm=r0_norm,
        applied_norm=app0_norm,
        converged=init_converged,
        terminated=init_converged | ~init_finite,
        finite=init_finite,
        fatal=zero_bool,
        fatal_status=success_i32,
        t1_blocked=zero_bool,
        stagnated=zero_bool,
        violation_stopped=zero_bool,
        step=jnp.asarray(0, dtype=jnp.int32),
        accepted_steps=zero_i32,
        rejected_steps=zero_i32,
        consecutive_stagnant=zero_i32,
        identity_substitutions=zero_i32,
        last_ratio=nan_real,
        worst_ratio=zero_real,
        child_status=success_i32,
        child_iterations=zero_i32,
        child_matvecs=zero_i32,
        parent_matvecs=init_mvs,
        iteration_state=iteration_state,
    )
    return carry, rhs_finite, init_finite, r0_norm


def _apply_zero_guard(
    direction: Array,
    active_rhs: Array,
    active: Array,
    fatal_now: Array,
    residual_norm: Array,
    source_space: AbstractVectorSpace,
    acceptance: RefinementAcceptancePolicy,
    /,
) -> tuple[Array, Array, Array]:
    real_dtype = residual_norm.dtype
    zero_real = jnp.zeros((), dtype=real_dtype)
    zero_bool = jnp.zeros_like(active)
    d_norm = _column_norm(source_space, direction)
    is_zero_d = active & ~fatal_now & (residual_norm > zero_real) & (d_norm == zero_real)
    if acceptance.zero_guard == "identity":
        return (
            jnp.where(is_zero_d[..., None, :], active_rhs, direction),
            is_zero_d,
            zero_bool,
        )
    return direction, zero_bool, is_zero_d


class _Tier0Proposal(NamedTuple):
    candidate: Array
    cand_res: Array
    cand_norm: Array
    cand_app_norm: Array
    committed_h: Array
    child_out: _ChildSolveOutput
    fatal_now: Array
    effective_fatal_status: Array
    t1_blocked_now: Array
    use_identity: Array
    cand_finite: Array
    step_mvs: int


def _tier0_propose_candidate(
    ctx: _Tier0Context,
    carry: _Tier0Carry,
    active: Array,
    /,
) -> _Tier0Proposal:
    coord_dtype = ctx.rhs.dtype
    active_rhs = jnp.where(
        active[..., None, :], carry.residual, jnp.zeros_like(carry.residual)
    )
    child_control = _build_dynamic_control(
        ctx.acceptance,
        ctx.child_backend,
        ctx.child_dtype,
        carry.residual_norm,
        ctx.rhs_norm,
        active,
        ctx.limits.rel_tol,
    )
    child_out = _apply_child_with_scaling(
        ctx.state,
        active_rhs,
        ctx.acceptance,
        ctx.left_scale,
        ctx.right_scale,
        transpose=ctx.transpose,
        adjoint=ctx.adjoint,
        control=child_control,
    )
    d_finite = jnp.all(jnp.isfinite(child_out.value), axis=-2)
    is_fatal = _is_fatal_child_status(child_out.status)
    fatal_now = active & (is_fatal | ~d_finite)
    # Numerically near-singular lowered factors (SINGULAR with finite directions)
    # remain valid GMRES-IR preconditioners in the Carson-Higham regime
    # kappa * u_f >= 1; non-finite directions or structural/input/breakdown
    # failures still block Tier 1.
    t1_blocked_now = active & (
        ~d_finite | (is_fatal & (child_out.status != int(LinearSolveStatus.SINGULAR)))
    )
    effective_fatal_status = jnp.where(
        is_fatal,
        child_out.status,
        jnp.asarray(int(LinearSolveStatus.NONFINITE_OUTPUT), dtype=jnp.int32),
    )
    direction, use_identity, zero_violation = _apply_zero_guard(
        child_out.value,
        active_rhs,
        active,
        fatal_now,
        carry.residual_norm,
        ctx.source_space,
        ctx.acceptance,
    )
    alpha, damp_mvs = _compute_damping_alpha(
        ctx.original_operator,
        ctx.target_space,
        ctx.source_space,
        carry.residual,
        direction,
        ctx.acceptance,
        transpose=ctx.transpose,
        adjoint=ctx.adjoint,
    )
    candidate = carry.value + alpha.astype(coord_dtype)[..., None, :] * direction
    committed_h = candidate - carry.value
    cand_res, cand_app = compute_residual_columns(
        ctx.original_operator,
        candidate,
        ctx.rhs,
        mode=ctx.acceptance.residual_accumulation,
        transpose=ctx.transpose,
        adjoint=ctx.adjoint,
    )
    cand_norm = _column_norm(ctx.target_space, cand_res)
    cand_app_norm = _column_norm(ctx.target_space, cand_app)
    cand_finite = (
        jnp.all(jnp.isfinite(candidate), axis=-2)
        & jnp.isfinite(cand_norm)
        & ~fatal_now
        & ~zero_violation
    )
    return _Tier0Proposal(
        candidate=candidate,
        cand_res=cand_res,
        cand_norm=cand_norm,
        cand_app_norm=cand_app_norm,
        committed_h=committed_h,
        child_out=child_out,
        fatal_now=fatal_now,
        effective_fatal_status=effective_fatal_status,
        t1_blocked_now=t1_blocked_now,
        use_identity=use_identity,
        cand_finite=cand_finite,
        step_mvs=1 + damp_mvs,
    )


def _tier0_provisional_status(
    next_converged: Array,
    fatal_now: Array,
    effective_fatal_status: Array,
    stagnated_or_violated: Array,
    exhausted: Array,
    /,
) -> Array:
    return jnp.where(
        next_converged,
        int(LinearSolveStatus.SUCCESS),
        jnp.where(
            fatal_now,
            effective_fatal_status,
            jnp.where(
                stagnated_or_violated,
                int(LinearSolveStatus.STAGNATION),
                jnp.where(
                    exhausted,
                    int(LinearSolveStatus.MAXIMUM_STEPS_REACHED),
                    int(LinearSolveStatus.SUCCESS),
                ),
            ),
        ),
    ).astype(jnp.int32)


class _Tier0Decision(NamedTuple):
    cand_conv: Array
    accept: Array
    ratio: Array
    next_consec: Array
    stagnated_now: Array
    violation_stopped_now: Array
    energy_mvs: int


def _tier0_certify_proposal(
    ctx: _Tier0Context,
    carry: _Tier0Carry,
    proposal: _Tier0Proposal,
    active: Array,
    next_step: Array,
    /,
) -> _Tier0Decision:
    real_dtype = ctx.rhs.real.dtype
    col_shape = ctx.rhs.shape[:-2] + (ctx.rhs.shape[-1],)
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    zero_i32 = jnp.zeros(col_shape, dtype=jnp.int32)
    cand_conv = (
        proposal.cand_finite
        & (proposal.cand_norm <= ctx.threshold)
        & (next_step >= ctx.limits.min_steps)
    )
    contract_ok, strict_progress, energy_mvs = _evaluate_acceptance(
        ctx.original_operator,
        ctx.target_space,
        ctx.source_space,
        carry.residual,
        carry.residual_norm,
        proposal.cand_norm,
        proposal.committed_h,
        ctx.acceptance,
        transpose=ctx.transpose,
        adjoint=ctx.adjoint,
    )
    ratio = proposal.cand_norm / jnp.maximum(carry.residual_norm, tiny)
    progress_ok = (
        jnp.ones(col_shape, dtype=jnp.bool_)
        if ctx.acceptance.progress_threshold is None
        else (
            (ratio <= jnp.asarray(ctx.acceptance.progress_threshold, dtype=real_dtype))
            | cand_conv
        )
    )
    accept = active & proposal.cand_finite & (contract_ok | cand_conv)
    good_progress = accept & strict_progress & progress_ok
    next_consec = jnp.where(
        active,
        jnp.where(
            good_progress | cand_conv, zero_i32, carry.consecutive_stagnant + one_i32
        ),
        carry.consecutive_stagnant,
    )
    stagnated_now = active & ~cand_conv & (next_consec >= ctx.acceptance.stagnation_steps)
    violated_now = active & ~accept & ~cand_conv
    violation_stopped_now = violated_now & jnp.asarray(
        ctx.acceptance.on_violation == "fallback", dtype=jnp.bool_
    )
    return _Tier0Decision(
        cand_conv=cand_conv,
        accept=accept,
        ratio=ratio,
        next_consec=next_consec,
        stagnated_now=stagnated_now,
        violation_stopped_now=violation_stopped_now,
        energy_mvs=energy_mvs,
    )


def _tier0_step(ctx: _Tier0Context, carry: _Tier0Carry, /) -> _Tier0Carry:
    col_shape = ctx.rhs.shape[:-2] + (ctx.rhs.shape[-1],)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    zero_i32 = jnp.zeros(col_shape, dtype=jnp.int32)

    active = (
        ~carry.terminated
        & ~carry.converged
        & carry.finite
        & (carry.step < ctx.limits.step_limit)
    )
    proposal = _tier0_propose_candidate(ctx, carry, active)
    next_step = carry.step + one_i32
    decision = _tier0_certify_proposal(ctx, carry, proposal, active, next_step)
    accept = decision.accept
    accept_mask = jax.lax.stop_gradient(accept)
    next_norm = jnp.where(accept_mask, proposal.cand_norm, carry.residual_norm)
    next_converged = carry.converged | (accept & decision.cand_conv)
    next_accepted = carry.accepted_steps + accept.astype(jnp.int32)
    next_rejected = carry.rejected_steps + (active & ~accept).astype(jnp.int32)
    step_mvs = jnp.asarray(proposal.step_mvs + decision.energy_mvs, dtype=jnp.int32)
    next_parent_mvs = carry.parent_matvecs + jnp.where(active, step_mvs, zero_i32)
    provisional_status = _tier0_provisional_status(
        next_converged,
        proposal.fatal_now,
        proposal.effective_fatal_status,
        decision.stagnated_now | decision.violation_stopped_now,
        active & ~next_converged & (next_step >= ctx.limits.step_limit),
    )
    next_iter_state = _update_refinement_iteration(
        ctx.iteration,
        carry.iteration_state,
        next_step,
        next_norm,
        ctx.rhs_norm,
        provisional_status,
        next_parent_mvs,
        active,
        accept,
        next_accepted,
        next_rejected,
    )
    user_stop = (
        jnp.asarray(False) if next_iter_state is None else next_iter_state.stop_requested
    )
    return _Tier0Carry(
        value=jnp.where(accept_mask[..., None, :], proposal.candidate, carry.value),
        residual=jnp.where(accept_mask[..., None, :], proposal.cand_res, carry.residual),
        residual_norm=next_norm,
        applied_norm=jnp.where(accept_mask, proposal.cand_app_norm, carry.applied_norm),
        converged=next_converged,
        terminated=(
            carry.terminated
            | (active & decision.cand_conv)
            | proposal.fatal_now
            | decision.stagnated_now
            | decision.violation_stopped_now
            | user_stop
        ),
        finite=carry.finite,
        fatal=carry.fatal | proposal.fatal_now,
        fatal_status=jnp.where(
            proposal.fatal_now, proposal.effective_fatal_status, carry.fatal_status
        ),
        t1_blocked=carry.t1_blocked | proposal.t1_blocked_now,
        stagnated=carry.stagnated | decision.stagnated_now,
        violation_stopped=carry.violation_stopped | decision.violation_stopped_now,
        step=next_step,
        accepted_steps=next_accepted,
        rejected_steps=next_rejected,
        consecutive_stagnant=decision.next_consec,
        identity_substitutions=carry.identity_substitutions
        + proposal.use_identity.astype(jnp.int32),
        last_ratio=jnp.where(accept, decision.ratio, carry.last_ratio),
        worst_ratio=jnp.where(
            accept, jnp.maximum(carry.worst_ratio, decision.ratio), carry.worst_ratio
        ),
        child_status=jnp.where(active, proposal.child_out.status, carry.child_status),
        child_iterations=carry.child_iterations
        + jnp.where(active, proposal.child_out.iterations, zero_i32),
        child_matvecs=carry.child_matvecs
        + jnp.where(active, proposal.child_out.matvec_count, zero_i32),
        parent_matvecs=next_parent_mvs,
        iteration_state=next_iter_state,
    )


def _run_tier0_refinement(
    ctx: _Tier0Context,
    init_carry: _Tier0Carry,
    /,
) -> _Tier0Carry:
    if ctx.limits.fixed_trip:
        return jax.lax.fori_loop(
            0,
            ctx.limits.structural_max_steps,
            lambda _idx, c: _tier0_step(ctx, c),
            init_carry,
        )

    def keep_running(carry: _Tier0Carry) -> Array:
        return jnp.any(
            ~carry.terminated
            & ~carry.converged
            & carry.finite
            & (carry.step < ctx.limits.step_limit)
        )

    if _has_host_sparse(ctx.state.child_prepared.template):
        carry = init_carry
        while bool(jax.device_get(keep_running(carry))):
            carry = _tier0_step(ctx, carry)
        return carry
    return jax.lax.while_loop(keep_running, lambda c: _tier0_step(ctx, c), init_carry)


def _resolve_tier0_status(
    final_t0: _Tier0Carry,
    rhs_finite: Array,
    init_finite: Array,
    stopped: Array,
    /,
) -> Array:
    col_shape = final_t0.converged.shape
    status = jnp.full(
        col_shape,
        int(LinearSolveStatus.MAXIMUM_STEPS_REACHED),
        dtype=jnp.int32,
    )
    status = jnp.where(
        final_t0.stagnated | final_t0.violation_stopped,
        int(LinearSolveStatus.STAGNATION),
        status,
    )
    status = jnp.where(final_t0.fatal, final_t0.fatal_status, status)
    status = jnp.where(
        stopped & ~final_t0.converged,
        int(LinearSolveStatus.USER_STOPPED),
        status,
    )
    status = jnp.where(
        ~init_finite,
        jnp.where(
            ~rhs_finite,
            int(LinearSolveStatus.NONFINITE_INPUT),
            int(LinearSolveStatus.NONFINITE_OUTPUT),
        ),
        status,
    )
    return jnp.where(final_t0.converged, int(LinearSolveStatus.SUCCESS), status).astype(
        jnp.int32
    )


def _assemble_refinement_output(
    ctx: _Tier0Context,
    final_t0: _Tier0Carry,
    tier_state: _TierResult,
    rhs_finite: Array,
    init_finite: Array,
    r0_norm: Array,
    /,
) -> NativeRefinementBackendOutput:
    real_dtype = ctx.rhs.real.dtype
    col_shape = ctx.rhs.shape[:-2] + (ctx.rhs.shape[-1],)
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    nan_real = jnp.full(col_shape, jnp.nan, dtype=real_dtype)
    value_finite = jnp.all(jnp.isfinite(tier_state.value), axis=-2) & jnp.isfinite(
        tier_state.residual_norm
    )
    status = tier_state.terminal_status
    status = jnp.where(
        ~value_finite & (status == int(LinearSolveStatus.SUCCESS)),
        int(LinearSolveStatus.NONFINITE_OUTPUT),
        status,
    )
    status = jnp.where(~rhs_finite, int(LinearSolveStatus.NONFINITE_INPUT), status)
    status = jnp.where(
        tier_state.converged & value_finite & init_finite,
        int(LinearSolveStatus.SUCCESS),
        status,
    )
    total_sweeps = final_t0.accepted_steps + final_t0.rejected_steps
    refinement_sweeps = jnp.maximum(total_sweeps - jnp.asarray(1, dtype=jnp.int32), 0)
    backward_error = tier_state.residual_norm / jnp.maximum(
        tier_state.applied_norm + ctx.rhs_norm,
        tiny,
    )
    worst_ratio = jnp.where(
        final_t0.accepted_steps > 0,
        final_t0.worst_ratio,
        nan_real,
    )
    row_spread = (
        jnp.asarray(jnp.nan, dtype=real_dtype)
        if ctx.state.transform is None
        else ctx.state.transform.row_spread.astype(real_dtype)
    )
    col_spread = (
        jnp.asarray(jnp.nan, dtype=real_dtype)
        if ctx.state.transform is None
        else ctx.state.transform.column_spread.astype(real_dtype)
    )
    refinement_diag = RefinementDiagnostics(
        initial_residual_norm=r0_norm,
        backward_error=backward_error,
        accepted_steps=final_t0.accepted_steps,
        rejected_steps=final_t0.rejected_steps,
        active_tier=tier_state.active_tier,
        escalations=tier_state.escalations,
        identity_substitutions=final_t0.identity_substitutions,
        last_contraction_ratio=final_t0.last_ratio,
        worst_contraction_ratio=worst_ratio,
        child_status=tier_state.last_child_status,
        child_iterations=tier_state.child_iterations,
        child_matvec_count=tier_state.child_matvecs,
        equilibration_row_spread=row_spread,
        equilibration_column_spread=col_spread,
        condition_before=ctx.state.condition_before.astype(real_dtype),
        condition_after=ctx.state.condition_after.astype(real_dtype),
        precision_evidence=ctx.state.precision_evidence,
    )
    zero_i32 = jnp.zeros(col_shape, dtype=jnp.int32)
    parent_mvs = zero_i32 if ctx.adjoint else tier_state.parent_matvecs
    adjoint_mvs = tier_state.parent_matvecs if ctx.adjoint else zero_i32
    return NativeRefinementBackendOutput(
        value=tier_state.value,
        status=status,
        iterations=total_sweeps,
        refinement_steps=refinement_sweeps,
        matvec_count=parent_mvs,
        adjoint_matvec_count=adjoint_mvs,
        rank=jnp.full(col_shape, -1, dtype=jnp.int32),
        condition_estimate=jnp.broadcast_to(
            ctx.state.condition_after.astype(real_dtype),
            col_shape,
        ),
        singular_values=None,
        refinement=refinement_diag,
        iteration_state=final_t0.iteration_state,
    )


def _solve_core(
    state: NativeRefinementState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
    *,
    initial_guess: Array | None,
    control: LinearSolveControl | None,
    iteration: IterationPlan | None,
    iteration_state: IterationRuntimeState | None,
    transpose: bool,
    adjoint: bool,
) -> NativeRefinementBackendOutput:
    method = _refinement_method(plan)
    acceptance = method.acceptance
    original_operator = state.problem.operator
    source_space, target_space = (
        (original_operator.target, original_operator.source)
        if (adjoint or transpose)
        else (original_operator.source, original_operator.target)
    )
    limits = _resolve_refinement_limits(plan, control, rhs.real.dtype)
    left_scale, right_scale = _equilibration_scales(
        state.transform,
        rhs.dtype,
        transpose=transpose,
        adjoint=adjoint,
    )
    rhs_norm = _column_norm(target_space, rhs)
    threshold = limits.abs_tol + limits.rel_tol * rhs_norm
    ctx = _Tier0Context(
        state=state,
        original_operator=original_operator,
        source_space=source_space,
        target_space=target_space,
        rhs=rhs,
        rhs_norm=rhs_norm,
        threshold=threshold,
        acceptance=acceptance,
        limits=limits,
        left_scale=left_scale,
        right_scale=right_scale,
        child_dtype=jnp.dtype(state.child_dtype),
        child_backend=state.child_prepared.plan.backend,
        iteration=iteration,
        transpose=transpose,
        adjoint=adjoint,
    )
    init_carry, rhs_finite, init_finite, r0_norm = _initialize_tier0_carry(
        ctx, initial_guess, iteration_state
    )
    final_t0 = _run_tier0_refinement(ctx, init_carry)
    stopped = (
        jnp.asarray(False)
        if final_t0.iteration_state is None
        else final_t0.iteration_state.stop_requested
    )
    t0_status = _resolve_tier0_status(final_t0, rhs_finite, init_finite, stopped)
    zero_i32 = jnp.zeros(rhs.shape[:-2] + (rhs.shape[-1],), dtype=jnp.int32)
    tier_state = _TierResult(
        value=final_t0.value,
        residual=final_t0.residual,
        residual_norm=final_t0.residual_norm,
        applied_norm=final_t0.applied_norm,
        converged=final_t0.converged,
        finite=final_t0.finite,
        active_tier=zero_i32,
        escalations=zero_i32,
        parent_matvecs=final_t0.parent_matvecs,
        child_iterations=final_t0.child_iterations,
        child_matvecs=final_t0.child_matvecs,
        terminal_status=t0_status,
        last_child_status=final_t0.child_status,
    )
    if method.gmres_fallback is not None:
        needs_t1 = init_finite & ~stopped & ~final_t0.t1_blocked & ~tier_state.converged
        tier_state = _run_tier1_gmres_ir(
            state,
            original_operator,
            target_space,
            rhs,
            tier_state,
            needs_t1,
            _Tier1Config(
                gmres_method=method.gmres_fallback,
                acceptance=acceptance,
                left_scale=left_scale,
                right_scale=right_scale,
                relative_tolerance=limits.rel_tol,
                absolute_tolerance=limits.abs_tol,
                plan_max_steps=plan.policy.tolerance.max_steps,
                step_limit=limits.step_limit,
                has_control_max_steps=limits.has_control_max_steps,
                transpose=transpose,
                adjoint=adjoint,
                fixed_trip=limits.fixed_trip,
            ),
        )
    if state.fallback_template is not None:
        needs_t2 = init_finite & ~stopped & ~tier_state.converged
        tier_state = _run_tier2_fallback(
            state,
            original_operator,
            target_space,
            rhs,
            tier_state,
            needs_t2,
            _Tier2Config(
                acceptance=acceptance,
                relative_tolerance=limits.rel_tol,
                absolute_tolerance=limits.abs_tol,
                transpose=transpose,
                adjoint=adjoint,
                fixed_trip=limits.fixed_trip,
            ),
        )
    return _assemble_refinement_output(
        ctx, final_t0, tier_state, rhs_finite, init_finite, r0_norm
    )


def solve_native_refinement(
    state: NativeRefinementState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
    *,
    initial_guess: Array | None = None,
    control: LinearSolveControl | None = None,
    iteration: IterationPlan | None = None,
    iteration_state: IterationRuntimeState | None = None,
) -> NativeRefinementBackendOutput:
    """Solve ``A y = b`` via composable multi-precision iterative refinement."""
    return _solve_core(
        state,
        rhs,
        plan,
        initial_guess=initial_guess,
        control=control,
        iteration=iteration,
        iteration_state=iteration_state,
        transpose=False,
        adjoint=False,
    )


def solve_native_refinement_transformed(
    state: NativeRefinementState,
    rhs: Array,
    plan: LinearSolvePlan,
    /,
    *,
    adjoint: bool,
    control: LinearSolveControl | None = None,
) -> NativeRefinementBackendOutput:
    """Solve ``A^T y = b`` or ``A^H y = b`` reusing prepared direct child factors."""
    if adjoint:
        acceptance = _refinement_method(plan).acceptance
        op = state.problem.operator
        if (
            acceptance.residual_accumulation == "compensated"
            and not supports_compensated_residual(op, adjoint=True)
        ):
            raise LinearCapabilityError(
                "residual_accumulation='compensated' adjoint requires Euclidean or diagonal pairings."
            )
        if (
            acceptance.residual_accumulation == "float64"
            and not supports_float64_residual(op, adjoint=True)
        ):
            raise LinearCapabilityError(
                "residual_accumulation='float64' adjoint requires Euclidean or diagonal pairings."
            )
    return _solve_core(
        state,
        rhs,
        plan,
        initial_guess=None,
        control=control,
        iteration=None,
        iteration_state=None,
        transpose=not adjoint,
        adjoint=adjoint,
    )


def _safe_child_preconditioner_apply(
    state: NativeRefinementState,
    acceptance: RefinementAcceptancePolicy,
    space: AbstractVectorSpace,
    residual: Any,
    /,
    *,
    adjoint: bool,
) -> Any:
    validated = space.validate(residual)
    col = space.flatten(validated)[:, None]
    left_scale, right_scale = _equilibration_scales(
        state.transform,
        col.dtype,
        transpose=False,
        adjoint=adjoint,
    )
    out = _apply_child_with_scaling(
        state,
        col,
        acceptance,
        left_scale,
        right_scale,
        transpose=False,
        adjoint=adjoint,
        control=None,
    )
    ok = ~_is_fatal_child_status(out.status) & jnp.all(jnp.isfinite(out.value), axis=-2)
    safe_out = jnp.where(ok[..., None, :], out.value, col)
    return space.unflatten(safe_out[:, 0])


@final
class _RefinementChildPreconditioner(AbstractPreconditioner):
    """Stopped Tier-0 child action without adjoint reuse."""

    state: NativeRefinementState
    acceptance: RefinementAcceptancePolicy

    def __init__(
        self,
        state: NativeRefinementState,
        acceptance: RefinementAcceptancePolicy,
        /,
    ) -> None:
        self.state = state
        self.acceptance = acceptance
        self.space = state.problem.operator.source
        self.properties = PreconditionerProperties(linear=False, stationary=False)
        self.preconditioner_id = (
            f"refinement-derivative:{state.problem.operator.operator_id}"
        )

    def apply(
        self,
        residual: Any,
        /,
        *,
        iteration: Any = None,
    ) -> Any:
        del iteration
        return _safe_child_preconditioner_apply(
            self.state, self.acceptance, self.space, residual, adjoint=False
        )


@final
class _AdjointRefinementChildPreconditioner(AbstractPreconditioner):
    """Stopped Tier-0 child action supporting Hilbert adjoint reuse."""

    state: NativeRefinementState
    acceptance: RefinementAcceptancePolicy

    def __init__(
        self,
        state: NativeRefinementState,
        acceptance: RefinementAcceptancePolicy,
        /,
    ) -> None:
        self.state = state
        self.acceptance = acceptance
        self.space = state.problem.operator.source
        self.properties = PreconditionerProperties(linear=False, stationary=False)
        self.preconditioner_id = (
            f"refinement-derivative-adjoint:{state.problem.operator.operator_id}"
        )

    def apply(
        self,
        residual: Any,
        /,
        *,
        iteration: Any = None,
    ) -> Any:
        del iteration
        return _safe_child_preconditioner_apply(
            self.state, self.acceptance, self.space, residual, adjoint=False
        )

    def apply_adjoint(
        self,
        residual: Any,
        /,
        *,
        iteration: Any = None,
    ) -> Any:
        del iteration
        return _safe_child_preconditioner_apply(
            self.state, self.acceptance, self.space, residual, adjoint=True
        )


def refinement_derivative_preconditioner(
    state: NativeRefinementState,
    plan: LinearSolvePlan,
    /,
) -> AbstractPreconditioner | None:
    """Return a stopped Tier-0 accelerator for ``route='krylov'`` derivative solves."""
    from ._provider import provider_for

    if state.problem.operator.batch_shape:
        return None
    method = _refinement_method(plan)
    stopped = jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_array(leaf) else leaf,
        state,
    )
    child_provider = provider_for(state.child_prepared.plan.backend)
    if child_provider.supports_transformed(state.child_prepared.state):
        return _AdjointRefinementChildPreconditioner(stopped, method.acceptance)
    return _RefinementChildPreconditioner(stopped, method.acceptance)


__all__ = [
    "NativeRefinementBackendOutput",
    "NativeRefinementRefreshSeed",
    "NativeRefinementState",
    "NativeRefinementSymbolicState",
    "analyze_native_refinement",
    "bind_native_refinement",
    "refinement_derivative_preconditioner",
    "refresh_native_refinement",
    "release_native_refinement",
    "solve_native_refinement",
    "solve_native_refinement_transformed",
    "supports_native_refinement_transformed",
]
