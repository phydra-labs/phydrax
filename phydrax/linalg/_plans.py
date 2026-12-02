#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from typing import Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp

from .._cuda_capabilities import windows_topology_refusal
from .._dtype_names import format_embeds, strictly_narrower
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..typing import parse
from ._assembly import assemble_sparse, SparseAssemblyPolicy
from ._bordered import _bordered_base
from ._costs import LinearCostEstimate
from ._dense_svd import economy_svd_workspace_bytes
from ._equilibration import (
    equilibrated_problem,
    equilibration_materialization_bytes,
    equilibration_storage_bytes,
    placeholder_transform,
    validate_equilibration,
)
from ._lowering import lower_operator_with_kind, lower_space
from ._operators import (
    AbstractLinearOperator,
    AdjointLinearOperator,
    BlockLinearOperator,
    ComposedLinearOperator,
    DenseLinearOperator,
    DiagonalLinearOperator,
    estimate_operator_action_cost,
    IdentityLinearOperator,
    ScaledLinearOperator,
    SumLinearOperator,
    TransposeLinearOperator,
)
from ._policies import (
    AbstractLinearMethod,
    AutoLinearMethod,
    BiCGStab,
    BlockCG,
    BlockGMRES,
    ConjugateGradient,
    Craig,
    DenseCholesky,
    DenseLU,
    DenseQR,
    DenseSVD,
    DifferentiationPolicy,
    FailurePolicy,
    FGMRES,
    GeneralizedLSMR,
    GMRES,
    LinearSolvePolicy,
    LSMR,
    MINRES,
    PCG,
    ProjectedPCG,
    SparseCholesky,
    SparseLDLT,
    SparseLU,
    SparseQR,
    StructuredDirect,
)
from ._preconditioner_properties import PreconditionerProperties
from ._preconditioning import (
    PreconditionerPlan,
    PreconditioningPolicy,
)
from ._problems import (
    _problem_structure,
    AbstractLinearProblem,
    LeastSquaresProblem,
    LinearSystem,
    MinimumNormProblem,
)
from ._properties import LinearCapabilityError
from ._refinement import IterativeRefinement
from ._spaces import (
    _coordinate_dtype,
    _has_diagonal_pairing,
    _has_euclidean_pairing,
    RHSLayout,
)
from ._sparse_contract import AbstractSparseLinearOperator
from ._sparse_lu_analysis import analyze_sparse_lu, SparseLUSymbolicAnalysis
from ._sparse_providers import sparse_provider_availability, SparseProviderName
from ._structured_operators import (
    _is_structured_exact,
    BandedLinearOperator,
    BlockDiagonalLinearOperator,
    DiagonalPlusLowRankLinearOperator,
    KroneckerLinearOperator,
    KroneckerSumLinearOperator,
    LocalBlockDiagonalLinearOperator,
    LowRankLinearOperator,
    PermutationLinearOperator,
    RowGramLinearOperator,
    StackedLinearOperator,
    SymmetricLowRankLinearOperator,
    TriangularLinearOperator,
    TridiagonalLinearOperator,
)
from ._subspaces import LinearSubspace, NullspacePolicy
from ._transform_operators import TransformDiagonalLinearOperator
from ._tree import TreeLinearOperator
from .backends._compensated_residual import (
    supports_compensated_residual,
    supports_float64_residual,
)


LinearBackend: TypeAlias = Literal[
    "jax-structured",
    "jax-dense",
    "jax-sparse",
    "host-sparse",
    "cudss",
    "cudss-mgmn",
    "native-krylov",
    "native-block-krylov",
    "native-refinement",
    "lineax",
]


def _derivative_uses_pcg(problem: AbstractLinearProblem, method: str, /) -> bool:
    """PCG admission plus Euclidean pairing certifies coordinate SPD solves."""
    return (
        method == "pcg"
        and _certified_self_adjoint(problem.operator)
        and _certified_positive_definite(problem.operator)
        and _has_euclidean_pairing(problem.operator.source)
        and _has_euclidean_pairing(problem.operator.target)
    )


class _RefinementSubplans(NamedTuple):
    child_plan: LinearSolvePlan
    fallback_plan: LinearSolvePlan | None
    eq_mat_bytes: int
    eq_storage_bytes: int
    lowered_copy_bytes: int
    equilibrated_copy_bytes: int


class LinearSolvePlan(StrictModule):
    """Immutable symbolic selection; all numerical state belongs to preparation."""

    policy: LinearSolvePolicy
    candidates: tuple[LinearCostEstimate, ...]
    preconditioner_plan: PreconditionerPlan | None
    rhs_layout: RHSLayout | None
    sparse_lu_analysis: SparseLUSymbolicAnalysis | None
    problem_id: str = eqx.field(static=True)
    problem_kind: str = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)
    problem_signature: str = eqx.field(static=True)
    backend: LinearBackend = eqx.field(static=True)
    method: str = eqx.field(static=True)
    derivative_pcg: bool = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    rejected: tuple[str, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    recycling_capacity: int = eqx.field(static=True)
    recycling_state_bytes: int = eqx.field(static=True)
    uses_host_sparse: bool = eqx.field(static=True)
    uses_non_traceable_backend: bool = eqx.field(static=True)
    primal_krylov_basis_bytes_per_rhs: int = eqx.field(static=True)
    supports_primal_factors: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        problem: AbstractLinearProblem,
        policy: LinearSolvePolicy,
        rhs_layout: RHSLayout | None = None,
        backend: LinearBackend,
        preconditioner_plan: PreconditionerPlan | None,
        method: str,
        reason: str,
        rejected: tuple[str, ...] = (),
        candidates: tuple[LinearCostEstimate, ...] = (),
        sparse_lu_analysis: SparseLUSymbolicAnalysis | None = None,
        refinement_subplans: _RefinementSubplans | None = None,
        primal_krylov_basis_bytes_per_rhs: int | None = None,
    ) -> None:
        backend = parse(backend, LinearBackend, "backend")
        values = (str(method), str(reason))
        if any(not value for value in values):
            raise ValueError("Plan method and reason must be non-empty.")
        if (policy.preconditioning is None) != (preconditioner_plan is None):
            raise ValueError(
                "Solve and preconditioner plans must agree on preconditioning."
            )
        preconditioned_space = (
            problem.operator.target if method == Craig().name else problem.operator.source
        )
        if (
            preconditioner_plan is not None
            and preconditioner_plan.space_id != preconditioned_space.space_id
        ):
            raise ValueError(
                "Preconditioner plan space must match the preconditioned solve space."
            )
        if rhs_layout is not None and not isinstance(rhs_layout, RHSLayout):
            raise TypeError("rhs_layout must be an RHSLayout or None.")
        self.policy = policy
        self.preconditioner_plan = preconditioner_plan
        self.candidates = candidates
        self.rhs_layout = rhs_layout
        self.sparse_lu_analysis = sparse_lu_analysis
        self.problem_id = problem.problem_id
        self.problem_kind = problem.kind
        self.operator_id = problem.operator.operator_id
        self.problem_signature = _problem_structure(problem)
        self.backend = backend
        self.method, self.reason = values
        # Derived from fingerprinted method/operator/space data and accepted by
        # the same true-residual contract, so it is excluded from plan identity.
        self.derivative_pcg = _derivative_uses_pcg(problem, method)
        self.rejected = tuple(str(value) for value in rejected)
        if refinement_subplans is not None:
            child_plan = refinement_subplans.child_plan
            fb_plan = refinement_subplans.fallback_plan
            self.recycling_capacity = max(
                child_plan.recycling_capacity,
                0 if fb_plan is None else fb_plan.recycling_capacity,
            )
            self.recycling_state_bytes = child_plan.recycling_state_bytes + (
                0 if fb_plan is None else fb_plan.recycling_state_bytes
            )
            self.uses_host_sparse = child_plan.uses_host_sparse or (
                fb_plan is not None and fb_plan.uses_host_sparse
            )
            self.uses_non_traceable_backend = child_plan.uses_non_traceable_backend or (
                fb_plan is not None and fb_plan.uses_non_traceable_backend
            )
            self.supports_primal_factors = child_plan.supports_primal_factors and (
                fb_plan is None or fb_plan.supports_primal_factors
            )
        else:
            self.recycling_capacity = (
                0 if policy.recycling is None else policy.recycling.capacity
            )
            self.recycling_state_bytes = _recycling_state_bytes(problem, policy)
            self.uses_host_sparse = backend == "host-sparse"
            self.uses_non_traceable_backend = backend in ("host-sparse", "lineax")
            self.supports_primal_factors = _backend_supports_primal_factors(
                problem, backend, method
            )
        if primal_krylov_basis_bytes_per_rhs is not None:
            self.primal_krylov_basis_bytes_per_rhs = primal_krylov_basis_bytes_per_rhs
        elif backend in ("native-krylov", "native-block-krylov", "lineax") and candidates:
            self.primal_krylov_basis_bytes_per_rhs = candidates[
                -1
            ].krylov_basis_bytes_per_rhs
        else:
            self.primal_krylov_basis_bytes_per_rhs = 0
        self.plan_id = canonical_fingerprint(
            {
                "problem": problem.problem_id,
                "kind": problem.kind,
                "problem_signature": self.problem_signature,
                "backend": backend,
                "method": _method_configuration(method, policy),
                **(
                    {}
                    if refinement_subplans is None
                    else {
                        "refinement_child_plan": refinement_subplans.child_plan.plan_id,
                        "refinement_fallback_plan": (
                            None
                            if refinement_subplans.fallback_plan is None
                            else refinement_subplans.fallback_plan.plan_id
                        ),
                    }
                ),
                "operator": problem.operator.operator_id,
                "source": problem.operator.source.space_id,
                "target": problem.operator.target.space_id,
                "rhs_layout": None if rhs_layout is None else rhs_layout.layout_id,
                "batch_shape": list(problem.operator.batch_shape),
                "properties": {
                    "diagonal": problem.operator.properties.diagonal,
                    "triangular": problem.operator.properties.triangular,
                    "self_adjoint": problem.operator.properties.self_adjoint,
                    "positive_definite": problem.operator.properties.positive_definite,
                    "positive_semidefinite": (
                        problem.operator.properties.positive_semidefinite
                    ),
                    "block_diagonal": problem.operator.properties.block_diagonal,
                    "rank": problem.operator.properties.rank,
                    "evidence": [
                        list(item) for item in problem.operator.properties.evidence
                    ],
                },
                "capabilities": {
                    "transpose": problem.operator.capabilities.transpose,
                    "adjoint": problem.operator.capabilities.adjoint,
                    "materialize": problem.operator.capabilities.materialize,
                },
                "rank_relative_cutoff": policy.rank.relative_cutoff,
                "rank_absolute_cutoff": policy.rank.absolute_cutoff,
                "require_full_rank": policy.rank.require_full_rank,
                "relative_tolerance": policy.tolerance.relative,
                "absolute_tolerance": policy.tolerance.absolute,
                "max_steps": policy.tolerance.max_steps,
                **(
                    {}
                    if policy.tolerance.residual_scaling == "rhs-norm"
                    else {"residual_scaling": policy.tolerance.residual_scaling}
                ),
                **(
                    {}
                    if policy.tolerance.min_steps == 0
                    else {"min_steps": policy.tolerance.min_steps}
                ),
                **(
                    {}
                    if policy.tolerance.check_frequency == 1
                    else {"check_frequency": policy.tolerance.check_frequency}
                ),
                **(
                    {}
                    if policy.precision is None
                    else {
                        "precision": {
                            "operator_dtype": policy.precision.operator_dtype,
                            "factorization_dtype": (policy.precision.factorization_dtype),
                            "preconditioner_dtype": (
                                policy.precision.preconditioner_dtype
                            ),
                            "krylov_dtype": policy.precision.krylov_dtype,
                            "residual_dtype": policy.precision.residual_dtype,
                            "accumulation_dtype": (policy.precision.accumulation_dtype),
                            "maximum_refinement_steps": (
                                policy.precision.maximum_refinement_steps
                            ),
                            "condition_limit": policy.precision.condition_limit,
                        }
                    }
                ),
                "preconditioning": (
                    None if preconditioner_plan is None else preconditioner_plan.plan_id
                ),
                **(
                    {}
                    if sparse_lu_analysis is None
                    else {"sparse_lu_analysis": sparse_lu_analysis.analysis_id}
                ),
                "recycling": (
                    None
                    if policy.recycling is None
                    else {
                        "capacity": policy.recycling.capacity,
                        "extraction": policy.recycling.extraction,
                        "refresh": policy.recycling.refresh,
                    }
                ),
                "differentiation": {
                    "mode": policy.differentiation.mode,
                    "derivative_solve": {
                        "relative_tolerance": (
                            policy.derivative_solve.relative_tolerance
                        ),
                        "absolute_tolerance": (
                            policy.derivative_solve.absolute_tolerance
                        ),
                        "maximum_steps": policy.derivative_solve.maximum_steps,
                        "nullspace_tolerance": (
                            policy.derivative_solve.nullspace_tolerance
                        ),
                        "require_nullspace": (policy.derivative_solve.require_nullspace),
                        "stability_certificate": (
                            None
                            if policy.derivative_solve.stability_lower_bound is None
                            else policy.derivative_solve.stability_lower_bound.certificate_id
                        ),
                        "route": policy.derivative_solve.route,
                    },
                },
                "failure": policy.failure.mode,
                "require_device_binding": policy.require_device_binding,
                "materialization": {
                    "max_entries": policy.materialization.max_entries,
                    "max_bytes": policy.materialization.max_bytes,
                    "max_workspace_bytes": policy.materialization.max_workspace_bytes,
                },
                "resources": {
                    "factorization_bytes": policy.resources.factorization_bytes,
                    "workspace_bytes": policy.resources.workspace_bytes,
                    "krylov_basis_bytes": policy.resources.krylov_basis_bytes,
                    "preconditioner_bytes": policy.resources.preconditioner_bytes,
                    "recycling_state_bytes": policy.resources.recycling_state_bytes,
                },
            }
        )


def plan(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy | None = None,
    /,
    *,
    rhs_layout: RHSLayout | None = None,
) -> LinearSolvePlan:
    """Select the first feasible candidate in deterministic capability order."""
    if not isinstance(problem, AbstractLinearProblem):
        raise TypeError("problem must be an AbstractLinearProblem.")
    policy_ = LinearSolvePolicy() if policy is None else policy
    if not isinstance(policy_, LinearSolvePolicy):
        raise TypeError("policy must be a LinearSolvePolicy.")
    if rhs_layout is not None and not isinstance(rhs_layout, RHSLayout):
        raise TypeError("rhs_layout must be an RHSLayout or None.")
    requested = policy_.method
    selected, reason, rejected = (
        _auto_method(problem, policy_)
        if isinstance(requested, AutoLinearMethod)
        else (requested, "explicit policy", ())
    )
    if policy_.recycling is not None:
        if not isinstance(selected, (GMRES, FGMRES)):
            raise ValueError("RecyclingPolicy requires GMRES or FGMRES.")
        if policy_.differentiation.mode == "algorithmic":
            raise ValueError(
                "Algorithmic differentiation through GCRO-DR is unsupported."
            )
        if policy_.preconditioning is not None:
            raise ValueError(
                "GCRO-DR recycling with a preconditioner is not yet supported."
            )
    preconditioned = _preconditioned_operator(problem, selected.name, policy_)
    refinement_subplans: _RefinementSubplans | None = None
    if isinstance(selected, IterativeRefinement):
        backend, refinement_subplans = _validate_iterative_refinement(
            problem,
            selected,
            policy_,
            problem.operator,
            policy_.preconditioning,
            rhs_layout,
        )
    else:
        backend = _validate_method(problem, selected, policy_, rhs_layout, preconditioned)
    _validate_tolerance_policy(problem, selected, backend, policy_)
    _validate_precision_policy(problem, selected, backend, policy_)
    _validate_derivative_route(
        problem, selected, policy_, refinement_subplans=refinement_subplans
    )
    if policy_.require_device_binding and backend in ("host-sparse", "lineax"):
        raise ValueError(
            f"Selected backend {backend!r} cannot bind numerical state on device."
        )
    preconditioner_plan = _make_preconditioner_plan(selected, policy_, preconditioned)
    sparse_lu_analysis = _sparse_lu_analysis(problem, selected, backend)
    selected_estimate, primal_krylov_bytes = _selected_estimate_with_primal_krylov(
        problem,
        selected,
        backend,
        policy_,
        preconditioner_plan,
        rhs_layout,
        reason,
        sparse_lu_analysis,
        refinement_subplans,
    )
    _require_selected_resources(
        selected_estimate,
        policy_,
        1 if rhs_layout is None else rhs_layout.size,
        backend=backend,
        primal_krylov_basis_bytes_per_rhs=primal_krylov_bytes,
    )
    estimates = tuple(_rejected_estimate(entry) for entry in rejected) + (
        selected_estimate,
    )
    return LinearSolvePlan(
        problem=problem,
        policy=policy_,
        backend=backend,
        preconditioner_plan=preconditioner_plan,
        rhs_layout=rhs_layout,
        method=selected.name,
        reason=reason,
        rejected=rejected,
        candidates=estimates,
        sparse_lu_analysis=sparse_lu_analysis,
        refinement_subplans=refinement_subplans,
        primal_krylov_basis_bytes_per_rhs=primal_krylov_bytes,
    )


def _sparse_lu_analysis(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    backend: LinearBackend,
    /,
) -> SparseLUSymbolicAnalysis | None:
    """Symbolic analysis for the sparse LU providers whose column ordering is owned.

    Host SuperLU factors the pre-permuted matrix with its natural ordering, so the
    symbolic fill bound applies to the executed factorization. UMFPACK and the
    JAX CPU route choose their own orderings and keep the dense bound.
    """
    if not (
        backend == "host-sparse"
        and isinstance(method, SparseLU)
        and method.provider in ("auto", "scipy-superlu")
    ):
        return None
    operator = problem.operator
    if not isinstance(operator, AbstractSparseLinearOperator):
        raise TypeError("Sparse LU symbolic analysis requires canonical sparse storage.")
    return analyze_sparse_lu(operator.sparse_storage())


def _default_native_krylov_max_steps(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    /,
) -> int:
    """Default structural step bound matching native-krylov when max_steps is None."""
    dimension = max(1, problem.operator.source.size)
    if isinstance(method, BiCGStab):
        return 10 * dimension
    if isinstance(method, (GMRES, FGMRES)):
        if policy.differentiation.mode == "algorithmic":
            return dimension
        return jnp.iinfo(jnp.int32).max
    return dimension


def _validate_tolerance_policy(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    backend: LinearBackend,
    policy: LinearSolvePolicy,
    /,
) -> None:
    tolerance = policy.tolerance
    has_krylov_controls = (
        tolerance.residual_scaling != "rhs-norm"
        or tolerance.min_steps > 0
        or tolerance.check_frequency > 1
    )
    if not has_krylov_controls:
        return
    if backend not in ("native-krylov", "native-refinement"):
        raise ValueError(
            "Non-default residual_scaling, min_steps, and check_frequency require "
            f"the 'native-krylov' or 'native-refinement' backend; selected {backend!r} ({method.name})."
        )
    if backend == "native-refinement" and (
        tolerance.residual_scaling != "rhs-norm" or tolerance.check_frequency > 1
    ):
        raise ValueError(
            "IterativeRefinement currently supports residual_scaling='rhs-norm' and check_frequency=1."
        )
    if isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)) or isinstance(
        method, (LSMR, GeneralizedLSMR, Craig)
    ):
        raise ValueError(
            "Non-default residual_scaling, min_steps, and check_frequency are only "
            f"supported for LinearSystem solves, not {type(problem).__name__} "
            f"({method.name})."
        )
    if policy.recycling is not None:
        raise ValueError(
            "Non-default residual_scaling, min_steps, and check_frequency are not "
            "supported with RecyclingPolicy."
        )
    if tolerance.max_steps is None and tolerance.min_steps > 0:
        structural_max_steps = _default_native_krylov_max_steps(problem, method, policy)
        if tolerance.min_steps > structural_max_steps:
            raise ValueError(
                f"TolerancePolicy.min_steps ({tolerance.min_steps}) exceeds the default "
                f"step limit ({structural_max_steps}) for {method.name}; specify an "
                f"explicit max_steps >= {tolerance.min_steps}."
            )


def _backend_supports_primal_factors(
    problem: AbstractLinearProblem,
    backend: LinearBackend,
    method_name: str,
    /,
) -> bool:
    if backend == "jax-dense":
        return method_name in (DenseLU().name, DenseCholesky().name)
    if backend == "jax-structured":
        return _bordered_base(problem.operator) is not None or (
            isinstance(problem.operator, BandedLinearOperator)
            and not problem.operator.batch_shape
        )
    if backend == "cudss":
        return True
    return False


def _method_supports_primal_factors(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    /,
    *,
    resolved_plan: LinearSolvePlan | None = None,
) -> bool:
    if resolved_plan is not None:
        return resolved_plan.supports_primal_factors
    if isinstance(method, (DenseLU, DenseCholesky)):
        return True
    if isinstance(method, StructuredDirect):
        return _bordered_base(problem.operator) is not None or (
            isinstance(problem.operator, BandedLinearOperator)
            and not problem.operator.batch_shape
        )
    if isinstance(method, IterativeRefinement):
        return _refinement_supports_primal_factors(problem, method)
    return False


def _refinement_supports_primal_factors(
    problem: AbstractLinearProblem,
    method: IterativeRefinement,
    /,
    *,
    refinement_subplans: _RefinementSubplans | None = None,
) -> bool:
    if not isinstance(problem, LinearSystem):
        return False
    if refinement_subplans is not None:
        child_ok = refinement_subplans.child_plan.supports_primal_factors
        fb_plan = refinement_subplans.fallback_plan
        return child_ok and (fb_plan is None or fb_plan.supports_primal_factors)
    if not _method_supports_primal_factors(problem, method.child.method):
        return False
    return method.fallback is None or _method_supports_primal_factors(
        problem, method.fallback.method
    )


def _validate_derivative_route(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    /,
    *,
    refinement_subplans: _RefinementSubplans | None = None,
) -> None:
    route = policy.derivative_solve.route
    match route:
        case "krylov":
            return
        case "primal-factors":
            structured_factors = isinstance(method, StructuredDirect) and (
                _bordered_base(problem.operator) is not None
                or (
                    isinstance(problem.operator, BandedLinearOperator)
                    and not problem.operator.batch_shape
                )
            )
            refinement_factors = isinstance(
                method, IterativeRefinement
            ) and _refinement_supports_primal_factors(
                problem,
                method,
                refinement_subplans=refinement_subplans,
            )
            if (
                not isinstance(method, (DenseLU, DenseCholesky))
                and not structured_factors
                and not refinement_factors
            ):
                raise ValueError(
                    "route='primal-factors' requires square direct dense, banded, bordered, "
                    f"or direct-child iterative refinement factors; the selected method is {method.name}."
                )
            if not isinstance(problem, LinearSystem):
                raise TypeError("route='primal-factors' requires a LinearSystem.")
            if problem.nullspace_policy is not None:
                raise ValueError(
                    "route='primal-factors' requires a LinearSystem without a "
                    "nullspace policy."
                )
        case _:
            raise ValueError(f"Unsupported derivative solve route {route!r}.")


def _validate_precision_policy(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    backend: LinearBackend,
    policy: LinearSolvePolicy,
    /,
) -> None:
    precision = policy.precision
    if precision is None:
        return

    rejection = "MixedPrecisionPolicy is capability-rejected"
    if isinstance(method, IterativeRefinement):
        raise LinearCapabilityError(
            f"{rejection}: configure IterativeRefinement precision via child_dtype, "
            "child.precision, and acceptance.residual_accumulation."
        )
    if isinstance(method, SparseLDLT):
        coordinate_dtype = _coordinate_dtype(problem.operator.source)
        requested_operator = (
            coordinate_dtype
            if precision.operator_dtype is None
            else jnp.dtype(precision.operator_dtype)
        )
        factorization_dtype = (
            coordinate_dtype
            if precision.factorization_dtype is None
            else jnp.dtype(precision.factorization_dtype)
        )
        if requested_operator != coordinate_dtype:
            raise LinearCapabilityError(
                f"{rejection}: operator_dtype must match stored sparse coordinates."
            )
        if factorization_dtype != coordinate_dtype:
            raise LinearCapabilityError(
                f"{rejection}: cuDSS currently requires factorization_dtype to match stored sparse coordinates."
            )
        if (
            precision.preconditioner_dtype is not None
            or precision.krylov_dtype is not None
        ):
            raise LinearCapabilityError(
                f"{rejection}: sparse LDLT has no preconditioner or Krylov storage."
            )
        return
    iterative_methods = (
        PCG,
        ProjectedPCG,
        MINRES,
        ConjugateGradient,
        BlockCG,
        GMRES,
        FGMRES,
        BiCGStab,
        BlockGMRES,
    )
    if isinstance(method, iterative_methods):
        if backend not in ("native-krylov", "native-block-krylov"):
            raise LinearCapabilityError(
                f"{rejection}: iterative mixed precision requires a native Krylov provider."
            )
        coordinate_dtype = _coordinate_dtype(problem.operator.source)
        requested_operator = (
            coordinate_dtype
            if precision.operator_dtype is None
            else jnp.dtype(precision.operator_dtype)
        )
        residual_dtype = (
            coordinate_dtype
            if precision.residual_dtype is None
            else jnp.dtype(precision.residual_dtype)
        )
        accumulation_dtype = (
            coordinate_dtype
            if precision.accumulation_dtype is None
            else jnp.dtype(precision.accumulation_dtype)
        )
        if requested_operator != coordinate_dtype:
            raise LinearCapabilityError(
                f"{rejection}: operator_dtype must match stored coordinates."
            )
        if residual_dtype != coordinate_dtype or accumulation_dtype != coordinate_dtype:
            raise LinearCapabilityError(
                f"{rejection}: native Krylov residual and accumulation must remain in the stored coordinate precision."
            )
        if precision.factorization_dtype is not None:
            raise LinearCapabilityError(
                f"{rejection}: iterative methods have no factorization stage."
            )
        if precision.preconditioner_dtype is None and precision.krylov_dtype is None:
            raise LinearCapabilityError(
                f"{rejection}: iterative precision requires a preconditioner or Krylov basis dtype."
            )
        if precision.krylov_dtype is not None:
            if not isinstance(method, (GMRES, FGMRES)):
                raise LinearCapabilityError(
                    f"{rejection}: compressed basis storage currently supports GMRES/FGMRES only."
                )
            krylov_dtype = jnp.dtype(precision.krylov_dtype)
            if not format_embeds(krylov_dtype, coordinate_dtype):
                raise LinearCapabilityError(
                    f"{rejection}: Krylov dtype must have the coordinate kind and no greater precision."
                )
        if precision.preconditioner_dtype is not None:
            if policy.preconditioning is None:
                raise LinearCapabilityError(
                    f"{rejection}: preconditioner_dtype requires preconditioning."
                )
            preconditioner_dtype = jnp.dtype(precision.preconditioner_dtype)
            if not format_embeds(preconditioner_dtype, coordinate_dtype):
                raise LinearCapabilityError(
                    f"{rejection}: preconditioner dtype must have the coordinate kind and no greater precision."
                )
        if precision.maximum_refinement_steps or precision.condition_limit is not None:
            raise LinearCapabilityError(
                f"{rejection}: iterative refinement controls apply only to DenseLU."
            )
        return
    if backend != "jax-dense" or not isinstance(method, DenseLU):
        raise LinearCapabilityError(
            f"{rejection}: only the jax-dense DenseLU provider is supported."
        )
    if not isinstance(problem, LinearSystem) or not isinstance(
        problem.operator,
        DenseLinearOperator,
    ):
        raise LinearCapabilityError(
            f"{rejection}: mixed-precision DenseLU requires explicit dense square "
            "storage and never materializes another operator."
        )
    if not (
        _has_euclidean_pairing(problem.operator.source)
        and _has_euclidean_pairing(problem.operator.target)
    ):
        raise LinearCapabilityError(
            f"{rejection}: mixed-precision refinement currently requires Euclidean source and target pairings."
        )
    if precision.preconditioner_dtype is not None:
        raise LinearCapabilityError(
            f"{rejection}: jax-dense DenseLU has no preconditioner arithmetic."
        )
    if precision.krylov_dtype is not None:
        raise LinearCapabilityError(
            f"{rejection}: jax-dense DenseLU has no Krylov arithmetic."
        )

    operator_dtype = jnp.dtype(problem.operator.matrix.dtype)
    requested_operator = (
        operator_dtype
        if precision.operator_dtype is None
        else jnp.dtype(precision.operator_dtype)
    )
    residual_dtype = (
        operator_dtype
        if precision.residual_dtype is None
        else jnp.dtype(precision.residual_dtype)
    )
    accumulation_dtype = (
        operator_dtype
        if precision.accumulation_dtype is None
        else jnp.dtype(precision.accumulation_dtype)
    )
    factorization_dtype = (
        operator_dtype
        if precision.factorization_dtype is None
        else jnp.dtype(precision.factorization_dtype)
    )
    if requested_operator != operator_dtype:
        raise LinearCapabilityError(
            f"{rejection}: operator_dtype={requested_operator.name!r} does not "
            f"match stored coordinates {operator_dtype.name!r}."
        )
    if residual_dtype != operator_dtype:
        raise LinearCapabilityError(
            f"{rejection}: jax-dense certification requires residual_dtype to match the stored operator precision."
        )
    if accumulation_dtype != operator_dtype:
        raise LinearCapabilityError(
            f"{rejection}: jax-dense refinement requires accumulation_dtype to match the stored operator precision."
        )
    factorization_supported = (
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
        jnp.dtype(jnp.complex64),
        jnp.dtype(jnp.complex128),
    )
    if factorization_dtype not in factorization_supported:
        raise LinearCapabilityError(
            f"{rejection}: jax-dense LU does not support factorization_dtype={factorization_dtype.name!r}."
        )
    if not format_embeds(factorization_dtype, operator_dtype):
        raise LinearCapabilityError(
            f"{rejection}: factorization_dtype must have the stored operator's "
            "real/complex kind and no greater precision."
        )
    lower_factorization = strictly_narrower(factorization_dtype, operator_dtype)
    if (
        precision.maximum_refinement_steps > 0 or precision.condition_limit is not None
    ) and not lower_factorization:
        raise LinearCapabilityError(
            f"{rejection}: refinement and condition screening require a lower factorization precision."
        )


def _craig_setup_operator(
    operator: AbstractLinearOperator,
    assembly: SparseAssemblyPolicy | None,
    /,
) -> AbstractLinearOperator:
    """Preconditioner setup operator ``B B*`` of the Craig route.

    Without ``assembly`` it is the matrix-free :class:`RowGramLinearOperator`
    (exact action and diagonal). With ``assembly`` it is the exact canonical
    sparse assembly of ``B B*`` under that policy, carrying the same
    self-adjoint and positive-semidefinite evidence.
    """
    gram = RowGramLinearOperator(operator)
    if assembly is None:
        return gram
    from ..sparse import SparseCoordinateOperator

    assembled = assemble_sparse(gram.gram, assembly)
    if not isinstance(assembled, SparseCoordinateOperator):
        raise TypeError("Craig setup assembly requires a SparseCoordinateOperator.")
    return SparseCoordinateOperator(
        assembled.relation,
        assembled.coefficients,
        source=gram.source,
        target=gram.target,
        properties=gram.properties,
        operator_id=f"{gram.operator_id}:assembled",
    )


def _preconditioned_operator(
    problem: AbstractLinearProblem,
    method_name: str,
    policy: LinearSolvePolicy,
    /,
) -> AbstractLinearOperator:
    """Operator whose source space the solve preconditioner acts on."""
    if method_name != Craig().name or policy.preconditioning is None:
        return problem.operator
    if not isinstance(problem, MinimumNormProblem):
        raise TypeError("Craig solves a MinimumNormProblem.")
    method = policy.method if isinstance(policy.method, Craig) else Craig()
    return _craig_setup_operator(problem.operator, method.assembly)


def _make_preconditioner_plan(
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    preconditioned: AbstractLinearOperator,
    /,
) -> PreconditionerPlan | None:
    preconditioning = policy.preconditioning
    if preconditioning is None:
        return None
    preconditioner_dtype = (
        None if policy.precision is None else policy.precision.preconditioner_dtype
    )
    if isinstance(method, (PCG, ProjectedPCG, MINRES, ConjugateGradient, BlockCG, Craig)):
        required_side: Literal["left", "right"] = "left"
    elif isinstance(method, (GMRES, FGMRES, BiCGStab, BlockGMRES)):
        required_side = "right"
    else:
        raise ValueError(f"{method.name} does not accept preconditioning.")
    if preconditioning.side not in ("auto", required_side):
        raise ValueError(
            f"{method.name} requires {required_side} preconditioning; got {preconditioning.side!r}."
        )
    return PreconditionerPlan(
        preconditioning,
        preconditioned,
        side=required_side,
        materialization=policy.materialization,
        compute_dtype=preconditioner_dtype,
    )


def _preconditioner_properties(
    operator: AbstractLinearOperator,
    policy: LinearSolvePolicy,
    /,
) -> PreconditionerProperties | None:
    if policy.preconditioning is None:
        return None
    if (
        policy.preconditioning.builder is not None
        and policy.precision is not None
        and policy.precision.preconditioner_dtype is not None
    ):
        compute_dtype = jnp.dtype(policy.precision.preconditioner_dtype)
        if format_embeds(compute_dtype, _coordinate_dtype(operator.source)):
            setup = policy.preconditioning.resolve_setup_operator(operator)
            return policy.preconditioning.builder.properties_for_lowered(
                setup,
                compute_dtype=compute_dtype.name,
            )
    return policy.preconditioning.properties_for(operator)


def _auto_method(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    /,
) -> tuple[AbstractLinearMethod, str, tuple[str, ...]]:
    operator = problem.operator
    from ._distributed_sparse import DistributedCSRLinearOperator

    if isinstance(operator, DistributedCSRLinearOperator):
        raise ValueError("Rank-local CSR requires explicit SparseLDLT MGMN execution.")
    rejected: list[str] = []
    projected_rejection = _projected_pcg_rejection(problem)
    if projected_rejection is None:
        preconditioner_properties = _preconditioner_properties(problem.operator, policy)
        if preconditioner_properties is None or (
            preconditioner_properties.certifies("positive_definite")
            and preconditioner_properties.certifies("self_adjoint")
            and preconditioner_properties.certifies("linear")
            and preconditioner_properties.certifies("stationary")
        ):
            return (
                ProjectedPCG(),
                "complete certified kernel with positive semidefinite quotient",
                (),
            )
        rejected.append(
            "projected-pcg: requires a fixed, linear, self-adjoint, positive-definite preconditioner"
        )
    elif (
        isinstance(problem, LinearSystem)
        and problem.nullspace_policy is not None
        and problem.nullspace_policy.certificate is not None
    ):
        rejected.append(f"projected-pcg: {projected_rejection}")
    if isinstance(problem, LinearSystem) and _is_structured_exact(operator):
        fits, explanation = _structured_candidate_fits(problem, policy)
        if fits:
            return StructuredDirect(), explanation, ()
        rejected.append(f"structured-direct: {explanation}")

    explicit = _is_explicit_operator(operator)
    if isinstance(problem, LinearSystem) and isinstance(
        operator, AbstractSparseLinearOperator
    ):
        if (
            _cuda_sparse_available()
            and policy.preconditioning is None
            and not _has_rank_cutoff(policy)
            and policy.failure.mode == "error"
        ):
            return SparseQR(), "canonical CSR with native CUDA sparse QR", ()
        rejected.append(
            "sparse-qr/jax-cuda: execution requires a selected CUDA compiler with the sparse QR kernel, no preconditioning, no numerical rank cutoff, and FailurePolicy('error'); singular CUDA QR raises instead of returning failure status"
        )
    if isinstance(problem, LinearSystem):
        dense_method: AbstractLinearMethod
        if _certified_positive_definite(operator) and _has_diagonal_pairing(
            operator.source
        ):
            dense_method = DenseCholesky()
        else:
            dense_method = DenseLU()
        if explicit and policy.preconditioning is None:
            fits, explanation = _dense_candidate_fits(problem, dense_method, policy)
            if fits:
                return dense_method, explanation, ()
            rejected.append(f"{dense_method.name}: {explanation}")
        elif explicit:
            rejected.append(
                f"{dense_method.name}: dense direct execution does not accept preconditioning"
            )
        properties = _preconditioner_properties(problem.operator, policy)
        preconditioner_is_positive = properties is None or properties.certifies(
            "positive_definite"
        )
        if _certified_positive_definite(operator) and preconditioner_is_positive:
            return PCG(), "positive-definite Krylov fallback", tuple(rejected)
        if _certified_self_adjoint(operator) and preconditioner_is_positive:
            return MINRES(), "self-adjoint indefinite Krylov fallback", tuple(rejected)
        if policy.preconditioning is not None:
            return (
                FGMRES(),
                "general flexible-preconditioned Krylov fallback",
                tuple(rejected),
            )
        if policy.differentiation.mode == "algorithmic" or not _has_diagonal_pairing(
            operator.source
        ):
            return (
                FGMRES(),
                "pairing-aware native Krylov fallback",
                tuple(rejected),
            )
        return GMRES(), "general square Krylov fallback", tuple(rejected)

    if isinstance(problem, MinimumNormProblem) and policy.preconditioning is not None:
        # Only the normal-equation route preserves the minimum-norm objective
        # under preconditioning (z = B* y stays in range(B*)).
        return (
            Craig(),
            "preconditioned normal-equation (Craig) minimum-norm route",
            tuple(rejected),
        )
    if isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)):
        if explicit and policy.preconditioning is None:
            fits, explanation = _dense_candidate_fits(problem, DenseSVD(), policy)
            if fits:
                return DenseSVD(), explanation, ()
            rejected.append(f"dense-svd: {explanation}")
        elif explicit:
            rejected.append(
                "dense-svd: dense direct execution does not accept preconditioning"
            )
        if _native_lsmr_eligible(problem, policy):
            return LSMR(), "real-Euclidean native LSMR envelope", tuple(rejected)
        return (
            GeneralizedLSMR(),
            "pairing-aware generalized least-squares Krylov fallback",
            tuple(rejected),
        )
    raise TypeError(f"Unsupported problem type {type(problem).__name__}.")


def _projected_pcg_rejection(problem: AbstractLinearProblem, /) -> str | None:
    if not isinstance(problem, LinearSystem):
        return "requires a LinearSystem"
    operator = problem.operator
    if not _certified_self_adjoint(operator):
        return "requires certified self-adjoint structure"
    if not operator.properties.certifies("positive_semidefinite"):
        return "requires certified positive semidefiniteness"
    nullspace = problem.nullspace_policy
    if nullspace is None or nullspace.right is None:
        return "requires an explicit right-nullspace policy"
    certificate = nullspace.certificate
    if certificate is None:
        return "requires a KernelCertificate"
    if not certificate.complete:
        return "requires a complete kernel/nullity certificate"
    if certificate.right.capacity == 0:
        return "requires a nonempty certified kernel"
    if certificate.right.subspace_id != nullspace.right.subspace_id:
        return "received a kernel certificate for a different right subspace"
    if certificate.operator_id != operator.operator_id:
        return "received a kernel certificate for a different operator structure"
    if not certificate.matches(operator):
        return "received a stale numerical kernel certificate"
    return None


def _validate_structured_direct(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem) or not _is_structured_exact(operator):
        raise ValueError(
            "StructuredDirect requires a LinearSystem with recognized exact structure."
        )
    if preconditioner is not None:
        raise ValueError("StructuredDirect does not accept preconditioners.")
    if _has_rank_cutoff(policy):
        raise ValueError("StructuredDirect cannot enforce a numerical rank cutoff.")
    if policy.rank.require_full_rank and not _certifies_full_rank(operator):
        raise ValueError(
            "StructuredDirect full-rank requirements need a full-rank certificate."
        )
    fits, explanation = _structured_candidate_fits(problem, policy)
    if not fits:
        raise ValueError(f"Selected structured method is infeasible: {explanation}.")
    return "jax-structured"


def _validate_dense_square(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    if preconditioner is not None:
        raise ValueError("Dense direct methods do not accept preconditioners.")
    if _has_rank_cutoff(policy):
        raise ValueError(
            "Dense square direct methods cannot enforce a numerical rank cutoff."
        )
    if not isinstance(problem, LinearSystem):
        raise TypeError(f"{method.name} requires a LinearSystem.")
    if isinstance(method, DenseCholesky) and not _certified_positive_definite(operator):
        raise ValueError("Dense Cholesky requires certified positive definiteness.")
    if isinstance(method, DenseCholesky) and not _has_diagonal_pairing(operator.source):
        raise ValueError(
            "Dense Cholesky requires a Euclidean or diagonal source pairing."
        )
    _require_dense_candidate(problem, method, policy)
    return "jax-dense"


def _validate_dense_rectangular(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    if preconditioner is not None:
        raise ValueError("Dense rectangular methods do not accept preconditioners.")
    if not isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)):
        raise TypeError(
            f"{method.name} requires least-squares or minimum-norm semantics."
        )
    if isinstance(method, DenseQR) and isinstance(problem, MinimumNormProblem):
        raise ValueError("Dense QR does not implement minimum-norm semantics.")
    if not _dense_metric_pairings_supported(problem, method):
        raise ValueError(
            "Dense rectangular methods require Euclidean or diagonal metric pairings."
        )
    _require_dense_candidate(problem, method, policy)
    if isinstance(method, DenseQR):
        assert isinstance(problem, LeastSquaresProblem)
        rows = operator.target.size + (
            0 if problem.regularizer is None else problem.regularizer.target.size
        )
        if rows < operator.source.size:
            raise ValueError("Dense QR requires at least as many rows as columns.")
    return "jax-dense"


def _validate_distributed_cudss(
    problem: AbstractLinearProblem,
    method: SparseQR | SparseLU | SparseCholesky | SparseLDLT,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    from .._execution_collectives import require_collective_lease
    from ..backends.cudss import cudss_availability
    from ._distributed_sparse import DistributedCSRLinearOperator

    if not isinstance(operator, DistributedCSRLinearOperator):
        raise TypeError("MGMN requires an explicit rank-local CSR operator.")
    if not isinstance(method, SparseLDLT) or method.execution.mode != "mgmn":
        raise ValueError("Rank-local CSR requires SparseLDLT with MGMN execution.")
    refusal = windows_topology_refusal(site_mpi=True)
    if refusal is not None:
        raise ValueError(refusal)
    if not isinstance(problem, LinearSystem) or problem.nullspace_policy is not None:
        raise ValueError("MGMN requires an unconstrained rank-local LinearSystem.")
    if preconditioner is not None or _has_rank_cutoff(policy):
        raise ValueError(
            "MGMN does not admit preconditioning or a numerical rank cutoff."
        )
    if not operator.storage.self_adjoint:
        raise ValueError("MGMN requires certified global self-adjoint CSR structure.")
    if policy.differentiation.mode == "algorithmic":
        raise ValueError(
            "MGMN exposes mathematical differentiation, not factorization AD."
        )
    group = method.execution.group
    if group is None:
        raise ValueError("MGMN requires an explicit execution group.")
    if len({host for _, host in group.process_host_ids}) > 1:
        raise ValueError(
            "MGMN currently requires authenticated same-host process supervision."
        )
    operator.binding.spec.require_group(group)
    if operator.binding.spec.provider_id != "cudss-mgmn":
        raise ValueError("MGMN requires a cuDSS-specific collective lease.")
    if group.process_indices[operator.storage.partition_index] != jax.process_index():
        raise ValueError("MGMN CSR row partition does not belong to this process.")
    require_collective_lease(operator.binding.spec)
    availability = cudss_availability(execution_mode="mgmn")
    if not availability.available:
        raise ValueError(availability.reason)
    return "cudss-mgmn"


def _validate_resident_cudss(
    method: SparseLDLT,
    policy: LinearSolvePolicy,
    operator: AbstractSparseLinearOperator,
    /,
) -> LinearBackend:
    """Admit local/MG CSR ownership before allocating provider resources."""
    if method.execution.mode == "mgmn":
        raise ValueError("MGMN requires rank-local DistributedCSRLinearOperator storage.")
    refusal = windows_topology_refusal(
        device_count=2 if method.execution.mode == "mg" else 1
    )
    if refusal is not None:
        raise ValueError(refusal)
    if not operator.properties.certifies("self_adjoint"):
        raise ValueError("SparseLDLT requires certified self-adjoint structure.")
    if operator.sparse_storage().index_width != 32:
        raise ValueError("cuDSS execution requires 32-bit CSR indices.")
    storage = operator.sparse_storage()
    batch_count = prod(storage.batch_shape)
    if max(storage.shape) * batch_count > jnp.iinfo(jnp.int32).max or (
        storage.nnz * batch_count > jnp.iinfo(jnp.int32).max
    ):
        raise ValueError("cuDSS expanded CSR dimensions overflow int32.")
    if method.execution.mode == "mg":
        from .backends._cudss_mg import mg_device_indices, require_mg_placement

        if storage.batch_shape:
            raise ValueError("cuDSS MG refuses matrix batches; use multiple RHS.")
        mg_device_indices(method.execution)
        require_mg_placement(
            method.execution, storage.values, storage.indptr, storage.indices
        )
    if policy.differentiation.mode == "algorithmic":
        raise ValueError(
            "SparseLDLT exposes mathematical differentiation, not an algorithmic factorization derivative."
        )
    availability = sparse_provider_availability(
        method.provider, execution_mode=method.execution.mode
    )
    if not availability.available:
        raise ValueError(availability.reason)
    return "cudss"


def _validate_native_sparse_provider(
    method: SparseQR | SparseLU | SparseCholesky | SparseLDLT,
    policy: LinearSolvePolicy,
    /,
) -> LinearBackend | None:
    """Enforce the selected native sparse provider's device and AD envelope."""
    if isinstance(method, SparseLU) and method.provider == "jax-cpu":
        if jax.default_backend() != "cpu":
            raise ValueError("SparseLU(provider='jax-cpu') requires the JAX CPU backend.")
        if policy.differentiation.mode == "algorithmic":
            raise ValueError(
                "SparseLU(provider='jax-cpu') exposes mathematical "
                "differentiation, not an algorithmic factorization derivative."
            )
        return "jax-sparse"
    if isinstance(method, SparseQR) and method.provider == "jax-cuda":
        availability = sparse_provider_availability("jax-cuda")
        if not availability.available:
            raise ValueError(
                f"SparseQR(provider='jax-cuda') requires a JAX CUDA sparse QR kernel. {availability.reason}"
            )
        if policy.differentiation.mode == "algorithmic":
            raise ValueError(
                "SparseQR exposes mathematical differentiation, not an algorithmic QR derivative."
            )
        return "jax-sparse"
    return None


def _validate_sparse_direct(
    problem: AbstractLinearProblem,
    method: SparseQR | SparseLU | SparseCholesky | SparseLDLT,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    from ._distributed_sparse import DistributedCSRLinearOperator

    if isinstance(operator, DistributedCSRLinearOperator):
        return _validate_distributed_cudss(
            problem, method, policy, operator, preconditioner
        )
    if not isinstance(problem, LinearSystem):
        raise TypeError(f"{method.name} requires a LinearSystem.")
    if not isinstance(operator, AbstractSparseLinearOperator):
        raise TypeError(f"{method.name} requires canonical sparse storage.")
    if _has_rank_cutoff(policy):
        raise ValueError("Sparse direct methods cannot enforce a numerical rank cutoff.")
    if operator.source.size != operator.target.size:
        raise ValueError(f"{method.name} requires a square operator.")
    if preconditioner is not None:
        raise ValueError("Sparse direct methods do not accept preconditioners.")
    if isinstance(method, SparseCholesky) and not operator.properties.certifies(
        "positive_definite"
    ):
        raise ValueError("SparseCholesky requires certified positive-definite structure.")
    if isinstance(method, SparseLDLT):
        return _validate_resident_cudss(method, policy, operator)
    native_backend = _validate_native_sparse_provider(method, policy)
    if native_backend is not None:
        return native_backend
    if policy.differentiation.mode != "none":
        raise ValueError(
            "Host sparse direct providers are non-JIT and require DifferentiationPolicy('none')."
        )
    if isinstance(method, SparseLU):
        provider: SparseProviderName = (
            "scipy-superlu" if method.provider == "auto" else method.provider
        )
    else:
        provider = method.provider
    availability = sparse_provider_availability(provider)
    if not availability.available:
        raise ValueError(availability.reason)
    return "host-sparse"


def _validate_block_krylov(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    rhs_layout: RHSLayout | None,
    /,
) -> LinearBackend:
    if rhs_layout is None or rhs_layout.size <= 1:
        raise ValueError(
            f"{method.name} requires a planned layout with multiple right-hand sides."
        )
    if not isinstance(problem, LinearSystem):
        raise TypeError(f"{method.name} requires a LinearSystem.")
    if policy.differentiation.mode == "algorithmic":
        raise ValueError(
            "Block Krylov rank transitions do not expose algorithmic differentiation."
        )
    if isinstance(method, BlockCG):
        if not (
            _certified_self_adjoint(operator) and _certified_positive_definite(operator)
        ):
            raise ValueError(
                "BlockCG requires certified self-adjoint positive-definite structure."
            )
        if preconditioner_properties is not None and not (
            preconditioner_properties.certifies("positive_definite")
            and preconditioner_properties.certifies("self_adjoint")
            and preconditioner_properties.certifies("linear")
            and preconditioner_properties.certifies("stationary")
        ):
            raise ValueError(
                "BlockCG requires a fixed, linear, self-adjoint, positive-definite left preconditioner."
            )
    elif preconditioner_properties is not None and not (
        preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError("BlockGMRES requires fixed linear right preconditioning.")
    return "native-block-krylov"


def _validate_projected_pcg(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    rejection = _projected_pcg_rejection(problem)
    if rejection is not None:
        raise ValueError(f"ProjectedPCG {rejection}.")
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("positive_definite")
        and preconditioner_properties.certifies("self_adjoint")
        and preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "ProjectedPCG requires a fixed, linear, self-adjoint, positive-definite preconditioner."
        )
    return "native-krylov"


def _validate_pcg(
    problem: AbstractLinearProblem,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("PCG requires a LinearSystem.")
    if not _certified_positive_definite(operator):
        raise ValueError("PCG requires certified positive definiteness.")
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("positive_definite")
        and preconditioner_properties.certifies("self_adjoint")
        and preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "PCG requires a fixed, linear, self-adjoint, positive-definite preconditioner."
        )
    return "native-krylov"


def _validate_minres(
    problem: AbstractLinearProblem,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("MINRES requires a LinearSystem.")
    if not _certified_self_adjoint(operator):
        raise ValueError("MINRES requires certified self-adjoint structure.")
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("positive_definite")
        and preconditioner_properties.certifies("self_adjoint")
        and preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "MINRES requires a fixed, linear, self-adjoint, positive-definite preconditioner."
        )
    return "native-krylov"


def _validate_fgmres(problem: AbstractLinearProblem, /) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("FGMRES requires a LinearSystem.")
    return "native-krylov"


def _validate_generalized_lsmr(
    problem: AbstractLinearProblem,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)):
        raise TypeError("GeneralizedLSMR requires least-squares semantics.")
    if preconditioner is not None:
        raise ValueError(
            "GeneralizedLSMR uses problem transforms, not solve preconditioners."
        )
    if not operator.capabilities.adjoint:
        raise ValueError("GeneralizedLSMR requires an explicit adjoint capability.")
    return "native-krylov"


def _validate_lsmr(
    problem: AbstractLinearProblem, policy: LinearSolvePolicy, /
) -> LinearBackend:
    if not _native_lsmr_eligible(problem, policy):
        raise ValueError(
            "Native LSMR requires real Euclidean spaces, no preconditioner, "
            "and no weighted or explicit regularized residual."
        )
    return "native-krylov"


def _validate_craig(
    problem: AbstractLinearProblem,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, MinimumNormProblem):
        raise TypeError("Craig solves a MinimumNormProblem.")
    if not operator.capabilities.adjoint:
        raise ValueError("Craig requires an explicit adjoint action.")
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("positive_definite")
        and preconditioner_properties.certifies("self_adjoint")
        and preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "Craig requires a fixed, linear, self-adjoint, positive-definite "
            "preconditioner of B B*."
        )
    return "native-krylov"


def _validate_conjugate_gradient(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("CG requires a LinearSystem.")
    if not _has_diagonal_pairing(operator.source):
        raise ValueError(
            "Lineax methods require a Euclidean or diagonal source pairing; "
            "use FGMRES for a general Hilbert pairing."
        )
    if not _certified_positive_definite(operator) or not _is_real(operator):
        raise ValueError(
            "Lineax CG requires a real certified positive-definite operator."
        )
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("positive_definite")
        and preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError("CG requires a fixed, linear, positive-definite preconditioner.")
    _reject_algorithmic_lineax(policy)
    return "lineax"


def _validate_gmres(
    problem: AbstractLinearProblem,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("GMRES requires a LinearSystem.")
    if not _has_diagonal_pairing(operator.source):
        raise ValueError(
            "GMRES requires a Euclidean or diagonal source pairing; use FGMRES for a general Hilbert pairing."
        )
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "GMRES requires fixed linear preconditioning; use FGMRES for variable or nonlinear actions."
        )
    return "native-krylov"


def _validate_bicgstab(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner_properties: PreconditionerProperties | None,
    /,
) -> LinearBackend:
    if not isinstance(problem, LinearSystem):
        raise TypeError("bicgstab requires a LinearSystem.")
    if not _has_diagonal_pairing(operator.source):
        raise ValueError("BiCGStab requires a Euclidean or diagonal source pairing.")
    if preconditioner_properties is not None and not (
        preconditioner_properties.certifies("linear")
        and preconditioner_properties.certifies("stationary")
    ):
        raise ValueError(
            "BiCGStab requires fixed linear preconditioning; use FGMRES for variable or nonlinear actions."
        )
    if policy.differentiation.mode == "algorithmic":
        raise ValueError(
            "BiCGStab does not expose the executed finite iteration derivative."
        )
    return "native-krylov"


def _validate_iterative_problem(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    /,
) -> None:
    if operator.batch_shape:
        raise ValueError("Iterative providers require explicit batched execution policy.")
    square_iterative = isinstance(
        method,
        (
            PCG,
            ProjectedPCG,
            MINRES,
            FGMRES,
            ConjugateGradient,
            GMRES,
            BiCGStab,
            BlockCG,
            BlockGMRES,
        ),
    )
    if (
        square_iterative
        and isinstance(problem, LinearSystem)
        and not operator.source.compatible(operator.target)
    ):
        raise ValueError(
            "Iterative LinearSystem methods require compatible source and target "
            "spaces; use a direct method or represent the map as an endomorphism."
        )
    if _has_rank_cutoff(policy):
        raise ValueError("Iterative providers cannot enforce a numerical rank cutoff.")
    if policy.rank.require_full_rank and not _certifies_full_rank(operator):
        raise ValueError(
            "Iterative full-rank requirements need a full-rank operator certificate."
        )


_DIRECT_BACKENDS: frozenset[LinearBackend] = frozenset(
    {
        "jax-dense",
        "jax-structured",
        "jax-sparse",
        "host-sparse",
        "cudss",
        "cudss-mgmn",
    }
)


def _lower_nullspace_policy(
    policy: NullspacePolicy | None,
    target_dtype: jnp.dtype,
    /,
) -> NullspacePolicy | None:
    if policy is None:
        return None
    right = (
        None
        if policy.right is None
        else LinearSubspace(
            lower_space(policy.right.space, target_dtype),
            policy.right.basis.astype(target_dtype),
            dimension=policy.right.dimension,
            subspace_id=f"{policy.right.subspace_id}:lowered:{target_dtype.name}",
        )
    )
    left = (
        None
        if policy.left is None
        else LinearSubspace(
            lower_space(policy.left.space, target_dtype),
            policy.left.basis.astype(target_dtype),
            dimension=policy.left.dimension,
            subspace_id=f"{policy.left.subspace_id}:lowered:{target_dtype.name}",
        )
    )
    return NullspacePolicy(
        right=right,
        left=left,
        certificate=None,
        compatibility=policy.compatibility,
        gauge=policy.gauge,
    )


def _refinement_child_policy(
    inner: LinearSolvePolicy,
    outer_diff_mode: str,
    outer_require_device_binding: bool,
    /,
) -> LinearSolvePolicy:
    diff_mode = "algorithmic" if outer_diff_mode == "algorithmic" else "none"
    require_device = outer_require_device_binding or inner.require_device_binding
    return LinearSolvePolicy(
        inner.method,
        tolerance=inner.tolerance,
        rank=inner.rank,
        materialization=inner.materialization,
        preconditioning=inner.preconditioning,
        recycling=inner.recycling,
        differentiation=DifferentiationPolicy(diff_mode),
        derivative_solve=inner.derivative_solve,
        failure=FailurePolicy("status"),
        resources=inner.resources,
        precision=inner.precision,
        require_device_binding=require_device,
    )


def _lowered_operator_copy_bytes(
    operator: AbstractLinearOperator,
    lowering_kind: str,
    child_dtype: jnp.dtype,
    /,
) -> int:
    if lowering_kind != "native-lowered":
        return 0
    if isinstance(operator, DenseLinearOperator):
        batch_count = prod(operator.batch_shape or (1,))
        return (
            batch_count
            * operator.target.size
            * operator.source.size
            * child_dtype.itemsize
        )
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap

    if isinstance(operator, (SparseCoordinateOperator, SparseLinearMap)):
        return operator.coefficients.size * child_dtype.itemsize
    return estimate_operator_action_cost(operator).storage_bytes


def _refinement_subplans(
    problem: LinearSystem,
    method: IterativeRefinement,
    policy: LinearSolvePolicy,
    rhs_layout: RHSLayout | None,
    /,
) -> _RefinementSubplans:
    coord_dtype = _coordinate_dtype(problem.operator.source)
    child_dtype = (
        coord_dtype if method.child_dtype is None else jnp.dtype(method.child_dtype)
    )
    if method.equilibration is None:
        eq_problem = problem
        eq_mat_bytes = 0
        eq_storage_bytes = 0
        equilibrated_copy_bytes = 0
    else:
        eq_problem = equilibrated_problem(
            problem,
            placeholder_transform(problem, method.equilibration),
            preserve_structure=True,
        )
        eq_mat_bytes = equilibration_materialization_bytes(
            problem.operator, method.equilibration
        )
        eq_storage_bytes = equilibration_storage_bytes(problem, method.equilibration)
        batch_count = prod(problem.operator.batch_shape or (1,))
        equilibrated_copy_bytes = (
            batch_count
            * problem.operator.target.size
            * problem.operator.source.size
            * coord_dtype.itemsize
            if (
                method.equilibration.mode != "none"
                and eq_mat_bytes == 0
                and isinstance(problem.operator, DenseLinearOperator)
            )
            else 0
        )
    if child_dtype == coord_dtype:
        child_problem = eq_problem
        lowered_copy_bytes = 0
    else:
        lowered_op, lowering_kind = lower_operator_with_kind(
            eq_problem.operator, child_dtype
        )
        child_problem = LinearSystem(
            lowered_op,
            nullspace_policy=_lower_nullspace_policy(
                eq_problem.nullspace_policy, child_dtype
            ),
            problem_id=f"{eq_problem.problem_id}:lowered:{child_dtype.name}",
        )
        lowered_copy_bytes = _lowered_operator_copy_bytes(
            lowered_op, lowering_kind, child_dtype
        )
    child_plan = plan(
        child_problem,
        _refinement_child_policy(
            method.child,
            policy.differentiation.mode,
            policy.require_device_binding,
        ),
        rhs_layout=rhs_layout,
    )
    fallback_plan = (
        None
        if method.fallback is None
        else plan(
            problem,
            _refinement_child_policy(
                method.fallback,
                policy.differentiation.mode,
                policy.require_device_binding,
            ),
            rhs_layout=rhs_layout,
        )
    )
    return _RefinementSubplans(
        child_plan=child_plan,
        fallback_plan=fallback_plan,
        eq_mat_bytes=eq_mat_bytes,
        eq_storage_bytes=eq_storage_bytes,
        lowered_copy_bytes=lowered_copy_bytes,
        equilibrated_copy_bytes=equilibrated_copy_bytes,
    )


def _plan_uses_host_sparse(subplan: LinearSolvePlan, /) -> bool:
    return subplan.uses_host_sparse


def _plan_uses_non_traceable_backend(subplan: LinearSolvePlan, /) -> bool:
    return subplan.uses_non_traceable_backend


def _validate_refinement_acceptance(
    operator: AbstractLinearOperator,
    method: IterativeRefinement,
    /,
) -> None:
    acceptance = method.acceptance
    if acceptance.criterion == "energy" and not (
        _certified_self_adjoint(operator) and _certified_positive_definite(operator)
    ):
        raise ValueError(
            "RefinementAcceptancePolicy(criterion='energy') requires a certified "
            "self-adjoint positive-definite operator."
        )
    if (
        acceptance.residual_accumulation == "compensated"
        and not supports_compensated_residual(operator)
    ):
        raise LinearCapabilityError(
            "residual_accumulation='compensated' is not supported for this operator structure."
        )
    if acceptance.residual_accumulation == "float64":
        if jax.dtypes.canonicalize_dtype(jnp.float64) != jnp.dtype(jnp.float64):
            raise LinearCapabilityError(
                "residual_accumulation='float64' requires x64 support."
            )
        if not supports_float64_residual(operator):
            raise LinearCapabilityError(
                "residual_accumulation='float64' is not supported for this operator structure."
            )


def _validate_refinement_gmres_fallback(
    operator: AbstractLinearOperator,
    method: IterativeRefinement,
    child_plan: LinearSolvePlan,
    /,
) -> None:
    gmres_fallback = method.gmres_fallback
    if gmres_fallback is None:
        return
    if operator.batch_shape:
        raise ValueError(
            "IterativeRefinement gmres_fallback does not support batched operators."
        )
    if not operator.source.compatible(operator.target):
        raise ValueError(
            "IterativeRefinement gmres_fallback requires compatible source and target spaces."
        )
    if _plan_uses_non_traceable_backend(child_plan):
        raise ValueError(
            "IterativeRefinement gmres_fallback requires a JAX-traceable child backend; "
            "use SparseLU(provider='jax-cpu') or a device-bindable child."
        )
    if isinstance(gmres_fallback, GMRES):
        if not _has_diagonal_pairing(operator.source):
            raise ValueError(
                "IterativeRefinement gmres_fallback=GMRES requires a Euclidean or "
                "diagonal source pairing; use FGMRES."
            )
        child_is_stationary = child_plan.backend in _DIRECT_BACKENDS and not (
            child_plan.backend == "jax-dense"
            and child_plan.policy.precision is not None
            and child_plan.policy.precision.maximum_refinement_steps > 0
        )
        if not child_is_stationary:
            raise ValueError(
                "IterativeRefinement gmres_fallback=GMRES requires a stationary direct "
                "child solver; use FGMRES for iterative or nested children."
            )


def _validate_iterative_refinement(
    problem: AbstractLinearProblem,
    method: IterativeRefinement,
    policy: LinearSolvePolicy,
    operator: AbstractLinearOperator,
    preconditioner: PreconditioningPolicy | None,
    rhs_layout: RHSLayout | None,
    /,
) -> tuple[LinearBackend, _RefinementSubplans]:
    if not isinstance(problem, LinearSystem):
        raise TypeError("IterativeRefinement requires a LinearSystem.")
    if preconditioner is not None:
        raise ValueError(
            "IterativeRefinement does not accept an outer preconditioner; "
            "attach preconditioning to child or fallback."
        )
    if _has_rank_cutoff(policy):
        raise ValueError("IterativeRefinement cannot enforce a numerical rank cutoff.")
    if policy.rank.require_full_rank and not _certifies_full_rank(operator):
        raise ValueError(
            "IterativeRefinement full-rank requirements need a full-rank operator certificate."
        )
    coord_dtype = _coordinate_dtype(operator.source)
    if strictly_narrower(coord_dtype, "float32"):
        raise LinearCapabilityError(
            "IterativeRefinement requires coordinate precision at least float32 "
            f"for certified residuals; got {coord_dtype.name!r}."
        )
    if method.child_dtype is not None:
        child_dtype = jnp.dtype(method.child_dtype)
        if not format_embeds(child_dtype, coord_dtype):
            raise LinearCapabilityError(
                f"IterativeRefinement child_dtype={child_dtype.name!r} does not embed "
                f"in coordinate precision {coord_dtype.name!r}."
            )
    _validate_refinement_acceptance(operator, method)
    if method.equilibration is not None:
        if operator.batch_shape:
            raise ValueError(
                "IterativeRefinement equilibration does not support batched operators."
            )
        validate_equilibration(problem, method.equilibration)
    subplans = _refinement_subplans(problem, method, policy, rhs_layout)
    if _plan_uses_host_sparse(subplans.child_plan) and (
        policy.differentiation.mode != "none"
    ):
        raise ValueError(
            "IterativeRefinement with a host-sparse child requires DifferentiationPolicy('none')."
        )
    if (
        subplans.fallback_plan is not None
        and _plan_uses_host_sparse(subplans.fallback_plan)
        and policy.differentiation.mode != "none"
    ):
        raise ValueError(
            "IterativeRefinement with a host-sparse fallback requires DifferentiationPolicy('none')."
        )
    _validate_refinement_gmres_fallback(operator, method, subplans.child_plan)
    return "native-refinement", subplans


def _validate_method(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    rhs_layout: RHSLayout | None,
    preconditioned: AbstractLinearOperator,
    /,
) -> LinearBackend:
    operator = problem.operator
    from ._distributed_sparse import DistributedCSRLinearOperator

    if isinstance(operator, DistributedCSRLinearOperator) and (
        not isinstance(method, SparseLDLT) or method.execution.mode != "mgmn"
    ):
        raise ValueError("Rank-local CSR requires explicit SparseLDLT MGMN execution.")
    preconditioner = policy.preconditioning
    preconditioner_properties = _preconditioner_properties(preconditioned, policy)
    if (
        isinstance(problem, MinimumNormProblem)
        and isinstance(method, (DenseSVD, LSMR, GeneralizedLSMR))
        and method.damping > 0.0
    ):
        raise ValueError(
            f"{method.name} damping is defined only for least-squares problems; it "
            "would replace the exact constrained minimum-norm objective."
        )
    if isinstance(method, StructuredDirect):
        return _validate_structured_direct(problem, policy, operator, preconditioner)
    if isinstance(method, (DenseLU, DenseCholesky)):
        return _validate_dense_square(problem, method, policy, operator, preconditioner)
    if isinstance(method, (DenseQR, DenseSVD)):
        return _validate_dense_rectangular(
            problem, method, policy, operator, preconditioner
        )
    if isinstance(method, (SparseQR, SparseLU, SparseCholesky, SparseLDLT)):
        return _validate_sparse_direct(problem, method, policy, operator, preconditioner)
    if isinstance(method, IterativeRefinement):
        backend, _ = _validate_iterative_refinement(
            problem, method, policy, operator, preconditioner, rhs_layout
        )
        return backend
    _validate_iterative_problem(problem, method, policy, operator)
    if isinstance(method, (BlockCG, BlockGMRES)):
        return _validate_block_krylov(
            problem, method, policy, operator, preconditioner_properties, rhs_layout
        )
    if isinstance(method, ProjectedPCG):
        return _validate_projected_pcg(problem, policy, preconditioner_properties)
    if isinstance(method, PCG):
        return _validate_pcg(problem, operator, preconditioner_properties)
    if isinstance(method, Craig):
        return _validate_craig(problem, operator, preconditioner_properties)
    if isinstance(method, MINRES):
        return _validate_minres(problem, operator, preconditioner_properties)
    if isinstance(method, FGMRES):
        return _validate_fgmres(problem)
    if isinstance(method, GeneralizedLSMR):
        return _validate_generalized_lsmr(problem, operator, preconditioner)
    if isinstance(method, LSMR):
        return _validate_lsmr(problem, policy)
    if isinstance(method, ConjugateGradient):
        return _validate_conjugate_gradient(
            problem, policy, operator, preconditioner_properties
        )
    if isinstance(method, GMRES):
        return _validate_gmres(problem, operator, preconditioner_properties)
    if isinstance(method, BiCGStab):
        return _validate_bicgstab(problem, policy, operator, preconditioner_properties)
    raise TypeError(f"Unsupported linear method {type(method).__name__}.")


def _reject_algorithmic_lineax(policy: LinearSolvePolicy, /) -> None:
    if policy.differentiation.mode == "algorithmic":
        raise ValueError(
            "Lineax does not expose the executed finite iteration derivative."
        )


def _native_lsmr_eligible(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    /,
) -> bool:
    if not isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)):
        return False
    if policy.preconditioning is not None:
        return False
    if not _is_real(problem.operator):
        return False
    if not _has_euclidean_pairing(problem.operator.source) or not _has_euclidean_pairing(
        problem.operator.target
    ):
        return False
    return not (
        isinstance(problem, LeastSquaresProblem)
        and (problem.weights is not None or problem.regularizer is not None)
    )


def _dense_metric_pairings_supported(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    /,
) -> bool:
    if not isinstance(problem, (LeastSquaresProblem, MinimumNormProblem)):
        return False
    target_supported = _has_diagonal_pairing(problem.operator.target)
    regularizer_supported = (
        not isinstance(problem, LeastSquaresProblem)
        or problem.regularizer is None
        or _has_diagonal_pairing(problem.regularizer.target)
    )
    if isinstance(method, DenseQR):
        return isinstance(problem, LeastSquaresProblem) and (
            target_supported and regularizer_supported
        )
    if isinstance(method, DenseSVD):
        return (
            _has_diagonal_pairing(problem.operator.source)
            and target_supported
            and regularizer_supported
        )
    return False


def _structured_dense_entries(operator: AbstractLinearOperator, /) -> int:
    bordered = _bordered_base(operator)
    if bordered is not None:
        return bordered.border.size + (
            0
            if isinstance(bordered.local_blocks, BandedLinearOperator)
            else bordered.local_blocks.size
        )
    if isinstance(operator, BandedLinearOperator):
        return 0
    if isinstance(operator, DiagonalPlusLowRankLinearOperator):
        return (
            0
            if operator.nonsingular_diagonal
            else operator.source.size * operator.target.size
        )
    if isinstance(operator, BlockDiagonalLinearOperator):
        return max(
            (_structured_dense_entries(block) for block in operator.blocks),
            default=0,
        )
    if isinstance(operator, KroneckerLinearOperator):
        return max(
            (_structured_dense_entries(factor) for factor in operator.factors),
            default=0,
        )
    if isinstance(operator, KroneckerSumLinearOperator):
        return sum(
            0
            if isinstance(factor, DenseLinearOperator)
            else factor.source.size * factor.target.size
            for factor in operator.factors
        )
    if isinstance(operator, LocalBlockDiagonalLinearOperator):
        return 0
    return 0


def _structured_factorization_entries(
    operator: AbstractLinearOperator,
    /,
) -> int:
    if isinstance(operator, TreeLinearOperator):
        return operator.source.size + 1
    if isinstance(operator, DenseLinearOperator):
        dimension = operator.source.size
        return dimension * dimension + dimension
    if isinstance(operator, BandedLinearOperator):
        dimension = operator.source.size
        factor_width = 2 * operator.lower_bandwidth + operator.upper_bandwidth + 1
        batch_count = prod(operator.batch_shape or (1,))
        return batch_count * (factor_width * dimension + dimension)
    if isinstance(operator, TridiagonalLinearOperator):
        return 5 * operator.source.size
    if isinstance(operator, TransformDiagonalLinearOperator):
        return operator.source.size + 1
    if isinstance(operator, DiagonalPlusLowRankLinearOperator):
        dimension = operator.source.size
        rank = operator.left_factor.shape[1]
        core_lu = rank * rank + rank
        woodbury = core_lu + dimension * rank + dimension
        if operator.nonsingular_diagonal:
            return woodbury
        dense_lu = dimension * dimension + dimension
        return dense_lu + woodbury
    if isinstance(operator, LocalBlockDiagonalLinearOperator):
        return operator.blocks.size + operator.num_blocks * operator.input_block_size
    if isinstance(operator, BlockDiagonalLinearOperator):
        return sum(_structured_factorization_entries(block) for block in operator.blocks)
    if isinstance(operator, KroneckerLinearOperator):
        return sum(
            _structured_factorization_entries(factor) for factor in operator.factors
        )
    if isinstance(operator, KroneckerSumLinearOperator):
        return (
            sum(
                factor.source.size * factor.source.size + 2 * factor.source.size
                for factor in operator.factors
            )
            + 2 * operator.source.size
            + 1
        )
    return 0


def _structured_factorization_bytes(
    operator: AbstractLinearOperator,
    /,
) -> int:
    itemsize = _coordinate_dtype(operator.source).itemsize
    if isinstance(operator, BlockDiagonalLinearOperator):
        return sum(_structured_factorization_bytes(block) for block in operator.blocks)
    if isinstance(operator, KroneckerLinearOperator):
        return sum(_structured_factorization_bytes(factor) for factor in operator.factors)
    bordered = _bordered_base(operator)
    if bordered is not None:
        layers, local, border = (
            bordered.num_blocks,
            bordered.local_size,
            bordered.border_size,
        )
        if isinstance(bordered.local_blocks, BandedLinearOperator):
            bands = bordered.local_blocks
            real_itemsize = jnp.empty((), dtype=bands.bands.dtype).real.dtype.itemsize
            lower, upper = bands.lower_bandwidth, bands.upper_bandwidth
            local_bytes = (
                layers * local * (2 * lower + upper + 1) * itemsize
                + layers * real_itemsize
            )
        else:
            real_itemsize = jnp.empty(
                (), dtype=bordered.local_blocks.dtype
            ).real.dtype.itemsize
            local_bytes = (
                bordered.local_blocks.size * itemsize + layers * local * real_itemsize
            )
        return (
            local_bytes
            + (layers * local + border) * jnp.dtype(jnp.int32).itemsize
            + (2 * layers + 1) * jnp.dtype(jnp.bool_).itemsize
            + (bordered.upper.size + bordered.border.size) * itemsize
        )
    if isinstance(operator, BandedLinearOperator):
        dimension = operator.source.size
        factor_width = 2 * operator.lower_bandwidth + operator.upper_bandwidth + 1
        batch_count = prod(operator.batch_shape or (1,))
        real_itemsize = (
            max(1, itemsize // 2)
            if jnp.issubdtype(operator.bands.dtype, jnp.complexfloating)
            else itemsize
        )
        return batch_count * (
            factor_width * dimension * itemsize
            + dimension * jnp.dtype(jnp.int32).itemsize
            + jnp.dtype(jnp.bool_).itemsize
            + real_itemsize
        )
    if isinstance(operator, TreeLinearOperator):
        return operator.source.size * itemsize + jnp.dtype(jnp.bool_).itemsize
    if isinstance(operator, TransformDiagonalLinearOperator):
        return operator.source.size * itemsize + jnp.dtype(jnp.bool_).itemsize
    if isinstance(operator, KroneckerSumLinearOperator):
        real_itemsize = (
            max(1, itemsize // 2)
            if jnp.issubdtype(
                _coordinate_dtype(operator.source),
                jnp.complexfloating,
            )
            else itemsize
        )
        factor_dimensions = tuple(factor.source.size for factor in operator.factors)
        return (
            sum(size * size * itemsize for size in factor_dimensions)
            + 2 * sum(factor_dimensions) * real_itemsize
            + operator.source.size * real_itemsize
            + (operator.source.size + 1) * jnp.dtype(jnp.bool_).itemsize
        )
    if isinstance(operator, LocalBlockDiagonalLinearOperator):
        real_itemsize = jnp.empty((), dtype=operator.blocks.dtype).real.dtype.itemsize
        return (
            operator.blocks.size * itemsize
            + operator.num_blocks
            * operator.input_block_size
            * jnp.dtype(jnp.int32).itemsize
            + operator.num_blocks * operator.input_block_size * real_itemsize
            + operator.num_blocks * jnp.dtype(jnp.bool_).itemsize
        )
    return _structured_factorization_entries(operator) * itemsize


def _structured_solve_workspace_bytes(
    operator: AbstractLinearOperator,
    /,
) -> int:
    itemsize = _coordinate_dtype(operator.source).itemsize
    if _bordered_base(operator) is not None:
        # Includes the larger transpose/adjoint reconstruction and pairing path.
        return 8 * operator.source.size * itemsize
    batch_count = (
        prod(operator.batch_shape or (1,))
        if isinstance(operator, BandedLinearOperator)
        else 1
    )
    if isinstance(operator, TransformDiagonalLinearOperator):
        return 3 * operator.source.size * itemsize
    if isinstance(operator, KroneckerSumLinearOperator):
        return 4 * operator.source.size * itemsize
    return batch_count * (operator.source.size + operator.target.size) * itemsize


def _structured_preparation_extra_bytes(operator: AbstractLinearOperator, /) -> int:
    bordered = _bordered_base(operator)
    if bordered is not None:
        return (bordered.border.size + bordered.upper.size) * _coordinate_dtype(
            operator.source
        ).itemsize
    if isinstance(operator, BlockDiagonalLinearOperator):
        return max(
            (_structured_preparation_extra_bytes(block) for block in operator.blocks),
            default=0,
        )
    if isinstance(operator, KroneckerLinearOperator):
        return max(
            (_structured_preparation_extra_bytes(factor) for factor in operator.factors),
            default=0,
        )
    return 0


def _structured_preparation_workspace_bytes(operator: AbstractLinearOperator, /) -> int:
    extra = _structured_preparation_extra_bytes(operator)
    return max(
        _structured_solve_workspace_bytes(operator),
        _structured_factorization_bytes(operator) + extra,
    )


def _has_rank_cutoff(policy: LinearSolvePolicy, /) -> bool:
    return (
        policy.rank.relative_cutoff is not None or policy.rank.absolute_cutoff is not None
    )


def _structured_candidate_fits(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    /,
) -> tuple[bool, str]:
    operator = problem.operator
    if policy.preconditioning is not None:
        return False, "structured direct execution does not accept preconditioners"
    if _has_rank_cutoff(policy):
        return False, "structured direct execution cannot enforce a rank cutoff"
    if policy.rank.require_full_rank and not _certifies_full_rank(operator):
        return False, "full-rank execution lacks a full-rank certificate"
    materialized_entries = _structured_dense_entries(operator)
    itemsize = _coordinate_dtype(operator.source).itemsize
    materialized_bytes = materialized_entries * itemsize
    factor_bytes = _structured_factorization_bytes(operator)
    if materialized_entries > policy.materialization.max_entries:
        return False, (
            f"fallback materialization requires {materialized_entries} entries"
        )
    if materialized_bytes > policy.materialization.max_bytes:
        return False, f"fallback materialization requires {materialized_bytes} bytes"
    if factor_bytes > policy.resources.factorization_bytes:
        return False, f"factorization estimate {factor_bytes} exceeds budget"
    workspace = _structured_preparation_workspace_bytes(operator)
    if workspace > policy.resources.workspace_bytes:
        return False, f"workspace estimate {workspace} exceeds budget"
    return True, "recognized exact structure fits declared budgets"


def _dense_candidate_fits(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    /,
) -> tuple[bool, str]:
    operator = problem.operator
    if isinstance(method, DenseCholesky) and not _has_diagonal_pairing(operator.source):
        return False, "Cholesky requires a coordinate-diagonal source pairing"
    if isinstance(method, (DenseQR, DenseSVD)) and not _dense_metric_pairings_supported(
        problem,
        method,
    ):
        return False, "rectangular dense factors require coordinate-diagonal metrics"
    if not operator.capabilities.materialize:
        return False, "operator does not declare materialization"
    rows, columns = operator.target.size, operator.source.size
    if isinstance(problem, LeastSquaresProblem) and problem.regularizer is not None:
        rows += problem.regularizer.target.size
        if not problem.regularizer.capabilities.materialize:
            return False, "regularizer does not declare materialization"
    itemsize = _coordinate_dtype(operator.source).itemsize
    factorization_itemsize = (
        itemsize
        if not isinstance(method, DenseLU)
        or policy.precision is None
        or policy.precision.factorization_dtype is None
        else jnp.dtype(policy.precision.factorization_dtype).itemsize
    )
    batch_count = prod(operator.batch_shape or (1,))
    requires_materialization = _requires_dense_materialization(problem)
    additional = (
        batch_count * rows * columns * itemsize if requires_materialization else 0
    )
    entries = batch_count * rows * columns
    if additional and entries > policy.materialization.max_entries:
        return False, f"materialization requires {entries} entries"
    if additional > policy.materialization.max_bytes:
        return False, f"materialization requires {additional} additional bytes"
    factor = batch_count * _factorization_bytes(
        method,
        rows,
        columns,
        factorization_itemsize,
    )
    if factor > policy.resources.factorization_bytes:
        return False, f"factorization estimate {factor} exceeds budget"
    workspace = batch_count * (
        economy_svd_workspace_bytes(rows, columns, factorization_itemsize)
        if isinstance(method, DenseSVD)
        else rows * columns * itemsize
    )
    if workspace > policy.resources.workspace_bytes:
        return False, f"workspace estimate {workspace} exceeds budget"
    return True, f"dense factors fit declared budgets ({factor} factor bytes)"


def _require_dense_candidate(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    /,
) -> None:
    fits, reason = _dense_candidate_fits(problem, method, policy)
    if not fits:
        raise ValueError(f"Selected dense method is infeasible: {reason}.")


def _factorization_bytes(
    method: AbstractLinearMethod,
    rows: int,
    columns: int,
    itemsize: int,
    /,
) -> int:
    rank = min(rows, columns)
    if isinstance(method, (DenseLU, DenseCholesky)):
        return columns * columns * itemsize
    if isinstance(method, DenseQR):
        return (rows * columns + columns * columns) * itemsize
    if isinstance(method, DenseSVD):
        return (rows * rank + rank + rank * columns) * itemsize
    return 0


def _requires_dense_materialization(problem: AbstractLinearProblem, /) -> bool:
    if not _stores_dense_matrix(problem.operator):
        return True
    return isinstance(problem, LeastSquaresProblem) and (
        problem.regularizer is not None and not _stores_dense_matrix(problem.regularizer)
    )


def _stores_dense_matrix(operator: AbstractLinearOperator, /) -> bool:
    if isinstance(operator, (DenseLinearOperator, TriangularLinearOperator)):
        return True
    if isinstance(operator, (TransposeLinearOperator, AdjointLinearOperator)):
        return _stores_dense_matrix(operator.operator)
    return False


def _sum_optional_cost(primary: int, fallback: int | None, /) -> int:
    return primary if fallback is None else primary + fallback


def _max_optional_cost(primary: int, fallback: int | None, /) -> int:
    return primary if fallback is None else max(primary, fallback)


def _refinement_selected_estimate(
    problem: LinearSystem,
    method: IterativeRefinement,
    policy: LinearSolvePolicy,
    rhs_layout: RHSLayout | None,
    reason: str,
    /,
    *,
    refinement_subplans: _RefinementSubplans | None = None,
) -> tuple[LinearCostEstimate, int]:
    rows, columns = problem.operator.target.size, problem.operator.source.size
    itemsize = _coordinate_dtype(problem.operator.source).itemsize
    batch_count = prod(problem.operator.batch_shape or (1,))
    operator_action_cost = estimate_operator_action_cost(problem.operator)
    subplans = (
        _refinement_subplans(problem, method, policy, rhs_layout)
        if refinement_subplans is None
        else refinement_subplans
    )
    child_plan = subplans.child_plan
    fallback_plan = subplans.fallback_plan
    child_est = child_plan.candidates[-1]
    fb_est = None if fallback_plan is None else fallback_plan.candidates[-1]
    gmres_ir_bytes = 0
    if method.gmres_fallback is not None and columns > 0:
        restart = min(max(method.gmres_fallback.restart, 1), columns)
        gmres_ir_bytes = (
            batch_count
            * ((2 * restart + 1) * columns + (restart + 1) * restart)
            * itemsize
        )
    fb_primal_krylov = (
        None if fallback_plan is None else fallback_plan.primal_krylov_basis_bytes_per_rhs
    )
    primal_krylov_bytes = max(
        _max_optional_cost(
            child_plan.primal_krylov_basis_bytes_per_rhs, fb_primal_krylov
        ),
        gmres_ir_bytes,
    )
    implicit_krylov_bytes = _implicit_storage_bytes(problem, policy, itemsize, method)
    krylov_basis_bytes_per_rhs = max(
        primal_krylov_bytes,
        _max_optional_cost(
            child_est.krylov_basis_bytes_per_rhs,
            None if fb_est is None else fb_est.krylov_basis_bytes_per_rhs,
        ),
        implicit_krylov_bytes,
    )
    parent_workspace = batch_count * 4 * (rows + columns) * itemsize
    solve_workspace_bytes_per_rhs = parent_workspace + _max_optional_cost(
        child_est.solve_workspace_bytes_per_rhs,
        None if fb_est is None else fb_est.solve_workspace_bytes_per_rhs,
    )
    operator_apply_workspace = max(
        operator_action_cost.apply_workspace_bytes_per_rhs,
        _max_optional_cost(
            child_est.operator_apply_workspace_bytes_per_rhs,
            None if fb_est is None else fb_est.operator_apply_workspace_bytes_per_rhs,
        ),
    )
    copy_bytes = subplans.lowered_copy_bytes + subplans.equilibrated_copy_bytes
    stripped_dense_lu = (
        method.reuse_direct_factors_only
        and child_plan.backend == "jax-dense"
        and child_plan.method == DenseLU().name
    )
    resident_copy_bytes = 0 if stripped_dense_lu else copy_bytes
    recycling_capacity = _max_optional_cost(
        child_plan.recycling_capacity,
        None if fallback_plan is None else fallback_plan.recycling_capacity,
    )
    recycling_state_bytes = _sum_optional_cost(
        child_plan.recycling_state_bytes,
        None if fallback_plan is None else fallback_plan.recycling_state_bytes,
    )
    fb_fields = (
        (None, None, None, None, None, None, None)
        if fb_est is None
        else (
            fb_est.additional_matrix_bytes,
            fb_est.factorization_bytes,
            fb_est.preparation_workspace_bytes,
            fb_est.preconditioner_storage_bytes,
            fb_est.preconditioner_preparation_workspace_bytes,
            fb_est.preconditioner_apply_workspace_bytes_per_rhs,
            fb_est.preconditioner_setup_matvec_count,
        )
    )
    estimate = LinearCostEstimate(
        provider="native-refinement",
        method=method.name,
        existing_storage_bytes=operator_action_cost.storage_bytes,
        additional_matrix_bytes=(
            _sum_optional_cost(child_est.additional_matrix_bytes, fb_fields[0])
            + subplans.eq_mat_bytes
            + resident_copy_bytes
        ),
        factorization_bytes=_sum_optional_cost(
            child_est.factorization_bytes, fb_fields[1]
        ),
        preparation_workspace_bytes=(
            _max_optional_cost(child_est.preparation_workspace_bytes, fb_fields[2])
            + subplans.eq_storage_bytes
            + copy_bytes
        ),
        solve_workspace_bytes_per_rhs=solve_workspace_bytes_per_rhs,
        operator_apply_workspace_bytes_per_rhs=operator_apply_workspace,
        krylov_basis_bytes_per_rhs=krylov_basis_bytes_per_rhs,
        preconditioner_storage_bytes=_sum_optional_cost(
            child_est.preconditioner_storage_bytes, fb_fields[3]
        ),
        preconditioner_preparation_workspace_bytes=_max_optional_cost(
            child_est.preconditioner_preparation_workspace_bytes, fb_fields[4]
        ),
        preconditioner_apply_workspace_bytes_per_rhs=_max_optional_cost(
            child_est.preconditioner_apply_workspace_bytes_per_rhs, fb_fields[5]
        ),
        preconditioner_setup_matvec_count=_sum_optional_cost(
            child_est.preconditioner_setup_matvec_count, fb_fields[6]
        ),
        recycling_capacity=recycling_capacity,
        recycling_state_bytes=recycling_state_bytes,
        row_blocks=_row_blocks(problem),
        forward_actions_per_rhs=None,
        adjoint_actions_per_rhs=None,
        certificate_storage_bytes=0,
        operation_class="iterative-refinement",
        accepted=True,
        reason=reason,
    )
    return estimate, primal_krylov_bytes


def _selected_estimate_with_primal_krylov(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    backend: LinearBackend,
    policy: LinearSolvePolicy,
    preconditioner_plan: PreconditionerPlan | None,
    rhs_layout: RHSLayout | None,
    reason: str,
    sparse_lu_analysis: SparseLUSymbolicAnalysis | None,
    refinement_subplans: _RefinementSubplans | None,
    /,
) -> tuple[LinearCostEstimate, int]:
    if backend == "native-refinement":
        if not isinstance(problem, LinearSystem) or not isinstance(
            method, IterativeRefinement
        ):
            raise TypeError(
                "native-refinement cost estimation requires a LinearSystem and IterativeRefinement."
            )
        return _refinement_selected_estimate(
            problem,
            method,
            policy,
            rhs_layout,
            reason,
            refinement_subplans=refinement_subplans,
        )
    estimate = _selected_estimate(
        problem,
        method,
        backend,
        policy,
        preconditioner_plan,
        rhs_layout,
        reason,
        sparse_lu_analysis,
    )
    primal_krylov = (
        estimate.krylov_basis_bytes_per_rhs
        if backend in ("native-krylov", "native-block-krylov", "lineax")
        else 0
    )
    return estimate, primal_krylov


def _selected_estimate(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    backend: LinearBackend,
    policy: LinearSolvePolicy,
    preconditioner_plan: PreconditionerPlan | None,
    rhs_layout: RHSLayout | None,
    reason: str,
    sparse_lu_analysis: SparseLUSymbolicAnalysis | None,
    /,
) -> LinearCostEstimate:
    if backend == "native-refinement":
        if not isinstance(problem, LinearSystem) or not isinstance(
            method, IterativeRefinement
        ):
            raise TypeError(
                "native-refinement cost estimation requires a LinearSystem and IterativeRefinement."
            )
        estimate, _ = _refinement_selected_estimate(
            problem, method, policy, rhs_layout, reason
        )
        return estimate
    rows, columns = problem.operator.target.size, problem.operator.source.size
    from ._distributed_sparse import DistributedCSRLinearOperator

    if isinstance(problem.operator, DistributedCSRLinearOperator):
        rows, columns = problem.operator.storage.global_shape
    if isinstance(problem, LeastSquaresProblem) and problem.regularizer is not None:
        rows += problem.regularizer.target.size
    itemsize = _coordinate_dtype(problem.operator.source).itemsize
    factorization_itemsize = (
        itemsize
        if policy.precision is None or policy.precision.factorization_dtype is None
        else jnp.dtype(policy.precision.factorization_dtype).itemsize
    )
    operator_action_cost = estimate_operator_action_cost(problem.operator)
    existing = operator_action_cost.storage_bytes
    batch_count = prod(problem.operator.batch_shape or (1,))
    dense_direct = backend == "jax-dense"
    regularizer_action_cost = None
    if isinstance(problem, LeastSquaresProblem) and problem.regularizer is not None:
        regularizer_action_cost = estimate_operator_action_cost(problem.regularizer)
        existing += regularizer_action_cost.storage_bytes
    sparse_direct = backend in ("jax-sparse", "host-sparse", "cudss", "cudss-mgmn")
    structured_direct = backend == "jax-structured"
    dense_requires_materialization = dense_direct and _requires_dense_materialization(
        problem
    )
    structured_dense_bytes = (
        _structured_dense_entries(problem.operator) * itemsize if structured_direct else 0
    )
    structured_factor_bytes = (
        _structured_factorization_bytes(problem.operator) if structured_direct else 0
    )
    iterative = backend in (
        "lineax",
        "native-krylov",
        "native-block-krylov",
    )
    if dense_direct:
        factorization_bytes = batch_count * _factorization_bytes(
            method,
            rows,
            columns,
            factorization_itemsize,
        )
        preparation_workspace_bytes = batch_count * (
            economy_svd_workspace_bytes(rows, columns, factorization_itemsize)
            if isinstance(method, DenseSVD)
            else rows * columns * itemsize
        )
    elif sparse_lu_analysis is not None:
        # George–Ng fill bound under the owned column ordering; one factor per batch.
        factorization_bytes = sparse_lu_analysis.factor_bytes(itemsize, batch_count)
        preparation_workspace_bytes = sparse_lu_analysis.workspace_bytes(itemsize)
    elif sparse_direct:
        # Provider-owned fill/scratch remain estimates, not enforced allocation
        # bounds. MG/MGMN never divide one global factor estimate across peers.
        sparse_factor_count = batch_count if backend in ("cudss", "cudss-mgmn") else 1
        per_factor_bytes = sparse_factor_count * rows * columns * itemsize
        capacity = method.factor_cache_capacity if isinstance(method, SparseLDLT) else 1
        factorization_bytes = capacity * per_factor_bytes
        preparation_workspace_bytes = per_factor_bytes
    elif structured_direct:
        factorization_bytes = structured_factor_bytes
        preparation_workspace_bytes = _structured_preparation_workspace_bytes(
            problem.operator
        )
    else:
        factorization_bytes = 0
        preparation_workspace_bytes = 0
    if (
        dense_direct
        and policy.precision is not None
        and policy.precision.maximum_refinement_steps > 0
    ):
        solve_workspace_bytes_per_rhs = batch_count * (
            2 * (rows + columns) * itemsize + columns * factorization_itemsize
        )
    else:
        solve_workspace_bytes_per_rhs = (
            _structured_solve_workspace_bytes(problem.operator)
            if structured_direct
            else batch_count * (rows + columns) * itemsize
        )
    rhs_width = 1 if rhs_layout is None else rhs_layout.size
    primal_krylov_bytes = (
        _krylov_storage_bytes(problem, method, policy, itemsize, rhs_width)
        if iterative
        else 0
    )
    implicit_krylov_bytes = _implicit_storage_bytes(problem, policy, itemsize, method)
    krylov_basis_bytes_per_rhs = max(primal_krylov_bytes, implicit_krylov_bytes)
    operator_apply_workspace_bytes_per_rhs = (
        max(
            operator_action_cost.apply_workspace_bytes_per_rhs,
            0
            if regularizer_action_cost is None
            else regularizer_action_cost.apply_workspace_bytes_per_rhs,
        )
        if iterative
        else 0
    )
    preconditioner_cost = (
        None if preconditioner_plan is None else preconditioner_plan.cost
    )
    forward_actions, adjoint_actions = _krylov_action_bounds(problem, method, policy)
    return LinearCostEstimate(
        provider=backend,
        method=method.name,
        existing_storage_bytes=existing,
        additional_matrix_bytes=(
            structured_dense_bytes
            if structured_direct
            else batch_count * rows * columns * itemsize
            if dense_requires_materialization
            else 0
        ),
        factorization_bytes=factorization_bytes,
        preparation_workspace_bytes=preparation_workspace_bytes,
        solve_workspace_bytes_per_rhs=solve_workspace_bytes_per_rhs,
        operator_apply_workspace_bytes_per_rhs=(operator_apply_workspace_bytes_per_rhs),
        krylov_basis_bytes_per_rhs=krylov_basis_bytes_per_rhs,
        preconditioner_storage_bytes=(
            0 if preconditioner_cost is None else preconditioner_cost.storage_bytes
        ),
        preconditioner_preparation_workspace_bytes=(
            0
            if preconditioner_cost is None
            else preconditioner_cost.preparation_workspace_bytes
        ),
        preconditioner_apply_workspace_bytes_per_rhs=(
            0
            if preconditioner_cost is None
            else preconditioner_cost.apply_workspace_bytes_per_rhs
        ),
        preconditioner_setup_matvec_count=(
            0 if preconditioner_cost is None else preconditioner_cost.setup_matvec_count
        ),
        recycling_capacity=(0 if policy.recycling is None else policy.recycling.capacity),
        recycling_state_bytes=_recycling_state_bytes(problem, policy),
        row_blocks=_row_blocks(problem),
        forward_actions_per_rhs=forward_actions,
        adjoint_actions_per_rhs=adjoint_actions,
        certificate_storage_bytes=(
            problem.rank_certificate.storage_bytes
            if isinstance(problem, MinimumNormProblem)
            and problem.rank_certificate is not None
            else 0
        ),
        operation_class=(
            "structured-direct"
            if structured_direct
            else "direct-factorization"
            if dense_direct or sparse_direct
            else "iterative-matvec"
        ),
        accepted=True,
        reason=reason,
    )


def _row_blocks(problem: AbstractLinearProblem, /) -> tuple[int, ...]:
    operator = problem.operator
    blocks = (
        tuple(block.target.size for block in operator.operators)
        if isinstance(operator, StackedLinearOperator) and operator.axis == "vertical"
        else (operator.target.size,)
    )
    if isinstance(problem, LeastSquaresProblem) and problem.regularizer is not None:
        blocks += (problem.regularizer.target.size,)
    return blocks


def _krylov_action_bounds(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    /,
) -> tuple[int | None, int | None]:
    """Forward and adjoint action bounds of one native Krylov right-hand side.

    LSMR executes ``steps + 3`` forward and ``steps + 2`` adjoint actions plus at
    most one true-quantity confirmation per step (``steps`` forward and
    ``steps`` adjoint); a least-squares acceptance reference adds one adjoint
    action. A minimum-norm LSMR solve adds its stationarity witness (``steps +
    2`` forward, ``steps + 3`` adjoint, plus its own ``steps`` confirmations of
    each). Craig applies ``B B*`` (one forward and one adjoint action) per step,
    per true-residual confirmation (at most ``steps``), and for its initial and
    final residuals, then one adjoint action for ``z = B* y``. Minimum-norm
    solves add the residual (one forward) plus left-null witness and
    normal-reference (two adjoint) actions of their acceptance audit.

    BiCGStab uses at most two search actions and one true-residual confirmation
    per step, plus its initial and final residual actions.
    """
    operator = problem.operator
    if isinstance(method, BiCGStab):
        steps = policy.tolerance.max_steps or 10 * max(1, operator.source.size)
        extra = 1 if policy.tolerance.residual_scaling == "l1-mean-shifted" else 0
        return 3 * steps + 2 + extra, 0
    steps = policy.tolerance.max_steps or max(operator.source.size, operator.target.size)
    if isinstance(method, Craig):
        gram_actions = steps + steps + 2
        return gram_actions + 1, gram_actions + 1 + 2
    if not isinstance(method, (LSMR, GeneralizedLSMR)):
        return None, None
    forward, adjoint_ = steps + 3, steps + 2
    if isinstance(problem, LeastSquaresProblem):
        return forward + steps, adjoint_ + steps + 1
    return (
        forward + steps + steps + 2 + steps + 1,
        adjoint_ + steps + steps + 3 + steps + 2,
    )


def _krylov_storage_bytes(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    itemsize: int,
    rhs_width: int,
    /,
) -> int:
    rows = problem.operator.target.size
    columns = problem.operator.source.size
    if isinstance(problem, LeastSquaresProblem) and problem.regularizer is not None:
        rows += problem.regularizer.target.size
    if isinstance(method, (FGMRES, GMRES)):
        restart = method.restart
        basis_itemsize = (
            itemsize
            if policy.precision is None or policy.precision.krylov_dtype is None
            else jnp.dtype(policy.precision.krylov_dtype).itemsize
        )
        preconditioned_entries = (
            0 if policy.preconditioning is None else restart * columns
        )
        basis_entries = (restart + 1) * columns + preconditioned_entries
        hessenberg_entries = (restart + 1) * restart
        primal = basis_entries * basis_itemsize + hessenberg_entries * itemsize
    elif isinstance(method, BlockGMRES):
        max_steps = policy.tolerance.max_steps or columns
        restart = min(method.restart, max_steps)
        block_width = min(columns, rhs_width)
        total_entries = (
            (2 * restart + 1) * columns * block_width
            + (restart + 1) * restart * block_width * block_width
            + (2 * restart + 1) * block_width * rhs_width
        )
        primal = ((total_entries + rhs_width - 1) // rhs_width) * itemsize
    elif isinstance(method, BlockCG):
        block_width = min(columns, rhs_width)
        total_entries = (
            10 * columns * block_width
            + 6 * block_width * block_width
            + 2 * block_width * rhs_width
        )
        primal = ((total_entries + rhs_width - 1) // rhs_width) * itemsize
    elif isinstance(method, (GeneralizedLSMR, LSMR)):
        primal = (5 * columns + 2 * rows) * itemsize
        if isinstance(problem, MinimumNormProblem):
            # The adjoint stationarity witness runs after the primal and retains
            # one multiplier per right-hand side.
            primal = max(primal, (5 * rows + 2 * columns) * itemsize) + rows * itemsize
    elif isinstance(method, MINRES):
        primal = 10 * columns * itemsize
    elif isinstance(method, (PCG, ProjectedPCG, ConjugateGradient)):
        primal = 6 * columns * itemsize
    elif isinstance(method, Craig):
        # PCG vectors and the multiplier in target coordinates plus z = B* y.
        primal = (7 * rows + columns) * itemsize
    elif isinstance(method, BiCGStab):
        primal = 10 * columns * itemsize
    else:
        primal = 0
    batch_count = prod(problem.operator.batch_shape or (1,))
    recycling = _recycling_krylov_bytes(problem, method, policy, itemsize)
    if policy.differentiation.mode not in ("mathematical", "rhs-only"):
        return batch_count * max(primal, recycling)
    if isinstance(problem, MinimumNormProblem):
        tangent = _minimum_norm_tangent_bytes(problem, itemsize)
    elif _derivative_uses_pcg(problem, method.name):
        tangent = 6 * columns * itemsize
    else:
        derivative_steps = policy.derivative_solve.maximum_steps or columns
        restart = _derivative_restart(method, derivative_steps, columns)
        tangent = ((2 * restart + 1) * columns + (restart + 1) * restart) * itemsize
    return batch_count * max(primal, tangent, recycling)


def _minimum_norm_tangent_bytes(problem: MinimumNormProblem, itemsize: int, /) -> int:
    """Per-column storage of one pseudoinverse tangent or cotangent solve.

    Two sequential zero-start LSMR solves (``A`` and ``A*``) plus the augmented
    primal/multiplier direction, its right-hand side, and the intermediate range
    vector.
    """
    rows = problem.operator.target.size
    columns = problem.operator.source.size
    lsmr = max(5 * columns + 2 * rows, 5 * rows + 2 * columns)
    return (lsmr + 4 * (columns + rows)) * itemsize


def _recycling_krylov_bytes(
    problem: AbstractLinearProblem,
    method: AbstractLinearMethod,
    policy: LinearSolvePolicy,
    itemsize: int,
    /,
) -> int:
    recycling = policy.recycling
    if recycling is None or not isinstance(method, (GMRES, FGMRES)):
        return 0
    source_size = problem.operator.source.size
    target_size = problem.operator.target.size
    max_steps = policy.tolerance.max_steps or source_size
    restart = min(method.restart, max_steps, source_size)
    capacity = recycling.capacity
    search_width = capacity + restart

    # Extraction retains an Arnoldi decomposition, its image basis, concatenated
    # retained/search bases, and the worst-case real harmonic-Ritz candidate pool.
    coordinate_entries = (
        (restart + 2) * source_size
        + (restart + 1) * restart
        + target_size * restart
        + (source_size + target_size) * search_width
        + 5 * (source_size + target_size) * capacity
    )
    # pinv/eig promote real inputs to complex values. Eight square work arrays
    # conservatively cover Gram, coupling, pseudoinverse, harmonic, and spectral
    # workspaces; the rectangular term covers selected Ritz coefficients.
    dtype = _coordinate_dtype(problem.operator.source)
    spectral_itemsize = (
        dtype.itemsize
        if jnp.issubdtype(dtype, jnp.complexfloating)
        else 2 * dtype.itemsize
    )
    spectral_entries = 8 * search_width * search_width + search_width * capacity
    return int(coordinate_entries * itemsize + spectral_entries * spectral_itemsize)


def _implicit_storage_bytes(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    itemsize: int,
    method: AbstractLinearMethod,
    /,
) -> int:
    if policy.differentiation.mode not in ("mathematical", "rhs-only"):
        return 0
    match policy.derivative_solve.route:
        case "primal-factors":
            return 0
        case "krylov":
            pass
        case route:
            raise ValueError(f"Unsupported derivative solve route {route!r}.")
    if isinstance(problem, LinearSystem) and isinstance(
        problem.operator, TreeLinearOperator
    ):
        return 0
    if isinstance(problem, MinimumNormProblem):
        return prod(problem.operator.batch_shape or (1,)) * _minimum_norm_tangent_bytes(
            problem, itemsize
        )
    dimension = problem.operator.source.size
    if _derivative_uses_pcg(problem, method.name):
        return prod(problem.operator.batch_shape or (1,)) * 6 * dimension * itemsize
    max_steps = policy.derivative_solve.maximum_steps or dimension
    restart = _derivative_restart(policy.method, max_steps, dimension)
    per_problem = ((2 * restart + 1) * dimension + (restart + 1) * restart) * itemsize
    return prod(problem.operator.batch_shape or (1,)) * per_problem


_DERIVATIVE_RESTART = 30


def _derivative_restart(
    method: AbstractLinearMethod, maximum_steps: int, dimension: int, /
) -> int:
    """Restart length of the ``route="krylov"`` implicit derivative GMRES.

    Native block methods run one unrestarted scalar GMRES per tangent column
    under the derivative step limit. GMRES and FGMRES keep at least their
    declared primal restart, so a system whose primal converges within that
    Krylov basis is not differentiated with a shorter, stalling restart; the
    planner already budgets that basis. Every other method restarts at 30.
    """
    if isinstance(method, (BlockCG, BlockGMRES)):
        return min(maximum_steps, dimension)
    if isinstance(method, (GMRES, FGMRES)):
        return min(max(_DERIVATIVE_RESTART, method.restart), maximum_steps, dimension)
    return min(_DERIVATIVE_RESTART, maximum_steps, dimension)


def _recycling_state_bytes(
    problem: AbstractLinearProblem,
    policy: LinearSolvePolicy,
    /,
) -> int:
    recycling = policy.recycling
    if recycling is None:
        return 0
    operator = problem.operator
    itemsize = _coordinate_dtype(operator.source).itemsize
    basis_bytes = (
        (operator.source.size + operator.target.size) * recycling.capacity * itemsize
    )
    scalar_bytes = 4 * jnp.dtype(jnp.int32).itemsize
    return int(basis_bytes + scalar_bytes)


def _require_selected_resources(
    estimate: LinearCostEstimate,
    policy: LinearSolvePolicy,
    rhs_count: int = 1,
    /,
    *,
    backend: LinearBackend,
    primal_krylov_basis_bytes_per_rhs: int | None = None,
) -> None:
    if primal_krylov_basis_bytes_per_rhs is not None:
        required_krylov_basis = max(
            rhs_count * primal_krylov_basis_bytes_per_rhs,
            estimate.krylov_basis_bytes_per_rhs,
        )
    else:
        basis_rhs_count = (
            rhs_count
            if backend in ("native-krylov", "native-block-krylov", "lineax")
            else 1
        )
        required_krylov_basis = basis_rhs_count * estimate.krylov_basis_bytes_per_rhs
    checks = (
        (
            "factorization",
            estimate.factorization_bytes,
            policy.resources.factorization_bytes,
        ),
        (
            "preparation workspace",
            estimate.preparation_workspace_bytes
            + estimate.preconditioner_preparation_workspace_bytes,
            policy.resources.workspace_bytes,
        ),
        (
            "solve workspace",
            rhs_count
            * (
                estimate.solve_workspace_bytes_per_rhs
                + estimate.operator_apply_workspace_bytes_per_rhs
                + estimate.preconditioner_apply_workspace_bytes_per_rhs
            ),
            policy.resources.workspace_bytes,
        ),
        (
            "Krylov basis",
            required_krylov_basis,
            policy.resources.krylov_basis_bytes,
        ),
        (
            "preconditioner state",
            estimate.preconditioner_storage_bytes,
            policy.resources.preconditioner_bytes,
        ),
        (
            "recycling state",
            estimate.recycling_state_bytes,
            policy.resources.recycling_state_bytes,
        ),
    )
    for name, required, available in checks:
        if required > available:
            raise ValueError(
                f"Selected {estimate.method} requires {required} {name} bytes, exceeding the policy budget {available}."
            )


def _rejected_estimate(entry: str, /) -> LinearCostEstimate:
    method, separator, reason = entry.partition(": ")
    return LinearCostEstimate(
        provider="candidate",
        method=method if separator else "unknown",
        operation_class="rejected",
        accepted=False,
        reason=reason if separator else entry,
    )


def _is_real(operator: AbstractLinearOperator, /) -> bool:
    return all(
        not jnp.issubdtype(spec.dtype, jnp.complexfloating)
        for spec in jax.tree.leaves(operator.source.structure())
        + jax.tree.leaves(operator.target.structure())
    )


def _is_explicit_operator(operator: AbstractLinearOperator, /) -> bool:
    if isinstance(
        operator,
        (
            DenseLinearOperator,
            DiagonalLinearOperator,
            IdentityLinearOperator,
            PermutationLinearOperator,
            TriangularLinearOperator,
            TridiagonalLinearOperator,
            TreeLinearOperator,
            BandedLinearOperator,
            LowRankLinearOperator,
            SymmetricLowRankLinearOperator,
            DiagonalPlusLowRankLinearOperator,
        ),
    ):
        return True
    if isinstance(
        operator,
        (TransposeLinearOperator, AdjointLinearOperator, ScaledLinearOperator),
    ):
        return _is_explicit_operator(operator.operator)
    if isinstance(operator, (SumLinearOperator, ComposedLinearOperator)):
        return _is_explicit_operator(operator.left) and _is_explicit_operator(
            operator.right
        )
    if isinstance(operator, BlockLinearOperator):
        return all(
            _is_explicit_operator(block)
            for row in operator.blocks
            for block in row
            if block is not None
        )
    if isinstance(
        operator,
        (
            BlockDiagonalLinearOperator,
            KroneckerLinearOperator,
            KroneckerSumLinearOperator,
        ),
    ):
        children = (
            operator.blocks
            if isinstance(operator, BlockDiagonalLinearOperator)
            else operator.factors
        )
        return all(_is_explicit_operator(child) for child in children)
    return False


def _cuda_sparse_available() -> bool:
    return sparse_provider_availability("jax-cuda").available


def _certified_positive_definite(operator: AbstractLinearOperator, /) -> bool:
    return operator.properties.certifies("positive_definite")


def _certified_self_adjoint(operator: AbstractLinearOperator, /) -> bool:
    return operator.properties.certifies("self_adjoint")


def _certified_rank(operator: AbstractLinearOperator, /) -> int | None:
    properties = operator.properties
    if properties.certifies("rank"):
        return properties.rank
    if _certified_positive_definite(operator):
        return operator.source.size
    return None


def _certifies_full_rank(operator: AbstractLinearOperator, /) -> bool:
    return _certified_rank(operator) == min(
        operator.source.size,
        operator.target.size,
    )


def _policy_configuration(policy: LinearSolvePolicy, /) -> dict[str, object]:
    precond = policy.preconditioning
    precond_payload: dict[str, object] | None = None
    if precond is not None:
        precond_payload = {
            "side": precond.side,
            "refresh": precond.refresh_policy,
            "preconditioner": (
                None
                if precond.preconditioner is None
                else precond.preconditioner.preconditioner_id
            ),
            "builder": None if precond.builder is None else precond.builder.builder_id,
            "setup_operator": (
                None
                if precond.setup_operator is None
                else precond.setup_operator.operator_id
            ),
        }
    return {
        "method": _method_configuration(policy.method.name, policy),
        "tolerance": {
            "relative": policy.tolerance.relative,
            "absolute": policy.tolerance.absolute,
            "max_steps": policy.tolerance.max_steps,
            "residual_scaling": policy.tolerance.residual_scaling,
            "min_steps": policy.tolerance.min_steps,
            "check_frequency": policy.tolerance.check_frequency,
        },
        "rank": {
            "relative_cutoff": policy.rank.relative_cutoff,
            "absolute_cutoff": policy.rank.absolute_cutoff,
            "require_full_rank": policy.rank.require_full_rank,
        },
        "materialization": {
            "max_entries": policy.materialization.max_entries,
            "max_bytes": policy.materialization.max_bytes,
            "max_workspace_bytes": policy.materialization.max_workspace_bytes,
        },
        "preconditioning": precond_payload,
        "recycling": (
            None
            if policy.recycling is None
            else {
                "capacity": policy.recycling.capacity,
                "extraction": policy.recycling.extraction,
                "refresh": policy.recycling.refresh,
            }
        ),
        "differentiation": {
            "mode": policy.differentiation.mode,
            "derivative_solve": {
                "relative_tolerance": policy.derivative_solve.relative_tolerance,
                "absolute_tolerance": policy.derivative_solve.absolute_tolerance,
                "maximum_steps": policy.derivative_solve.maximum_steps,
                "nullspace_tolerance": policy.derivative_solve.nullspace_tolerance,
                "require_nullspace": policy.derivative_solve.require_nullspace,
                "stability_certificate": (
                    None
                    if policy.derivative_solve.stability_lower_bound is None
                    else policy.derivative_solve.stability_lower_bound.certificate_id
                ),
                "route": policy.derivative_solve.route,
            },
        },
        "failure": policy.failure.mode,
        "resources": {
            "factorization_bytes": policy.resources.factorization_bytes,
            "workspace_bytes": policy.resources.workspace_bytes,
            "krylov_basis_bytes": policy.resources.krylov_basis_bytes,
            "preconditioner_bytes": policy.resources.preconditioner_bytes,
            "recycling_state_bytes": policy.resources.recycling_state_bytes,
        },
        "precision": (
            None
            if policy.precision is None
            else {
                "operator_dtype": policy.precision.operator_dtype,
                "factorization_dtype": policy.precision.factorization_dtype,
                "preconditioner_dtype": policy.precision.preconditioner_dtype,
                "krylov_dtype": policy.precision.krylov_dtype,
                "residual_dtype": policy.precision.residual_dtype,
                "accumulation_dtype": policy.precision.accumulation_dtype,
                "maximum_refinement_steps": policy.precision.maximum_refinement_steps,
                "condition_limit": policy.precision.condition_limit,
            }
        ),
        "require_device_binding": policy.require_device_binding,
    }


def _refinement_configuration(method: IterativeRefinement, /) -> dict[str, object]:
    eq = method.equilibration
    acc = method.acceptance
    gmres_fb = method.gmres_fallback
    return {
        "child": _policy_configuration(method.child),
        "child_dtype": method.child_dtype,
        "equilibration": (
            None
            if eq is None
            else {
                "mode": eq.mode,
                "max_steps": eq.max_steps,
                "tolerance": eq.tolerance,
                "minimum_scale": eq.minimum_scale,
                "maximum_scale": eq.maximum_scale,
                "diagnose_condition": eq.diagnose_condition,
                "materialization": {
                    "max_entries": eq.materialization.max_entries,
                    "max_bytes": eq.materialization.max_bytes,
                    "max_workspace_bytes": eq.materialization.max_workspace_bytes,
                },
            }
        ),
        "acceptance": {
            "criterion": acc.criterion,
            "on_violation": acc.on_violation,
            "residual_scaling": acc.residual_scaling,
            "residual_accumulation": acc.residual_accumulation,
            "zero_guard": acc.zero_guard,
            "ulp_slack": acc.ulp_slack,
            "progress_threshold": acc.progress_threshold,
            "damping": acc.damping,
            "max_damping": acc.max_damping,
            "stagnation_steps": acc.stagnation_steps,
            "stagnation_threshold": acc.stagnation_threshold,
            "dynamic_child_tolerance": acc.dynamic_child_tolerance,
        },
        "gmres_fallback": (
            None
            if gmres_fb is None
            else _method_configuration(
                gmres_fb.name,
                LinearSolvePolicy(gmres_fb),
            )
        ),
        "fallback": (
            None if method.fallback is None else _policy_configuration(method.fallback)
        ),
        "reuse_direct_factors_only": method.reuse_direct_factors_only,
    }


def _method_configuration(
    selected_name: str,
    policy: LinearSolvePolicy,
    /,
) -> dict[str, object]:
    method = policy.method
    if isinstance(method, AutoLinearMethod):
        defaults: dict[str, AbstractLinearMethod] = {
            GMRES().name: GMRES(),
            FGMRES().name: FGMRES(),
            LSMR().name: LSMR(),
            GeneralizedLSMR().name: GeneralizedLSMR(),
        }
        method = defaults.get(selected_name, method)
    configuration: dict[str, object] = {"name": selected_name}
    if isinstance(method, (GMRES, FGMRES)):
        configuration["restart"] = method.restart
        configuration["stagnation_iterations"] = method.stagnation_iterations
        configuration["orthogonalization"] = method.orthogonalization
    elif isinstance(method, BlockGMRES):
        configuration["restart"] = method.restart
    elif isinstance(method, (LSMR, GeneralizedLSMR)):
        configuration["condition_limit"] = method.condition_limit
        configuration["damping"] = method.damping
    elif isinstance(method, Craig):
        assembly = method.assembly
        configuration["assembly"] = (
            None
            if assembly is None
            else {
                "max_nnz": assembly.max_nnz,
                "max_bytes": assembly.max_bytes,
                "max_contributions": assembly.max_contributions,
                "max_workspace_bytes": assembly.max_workspace_bytes,
                "materialization": (
                    None
                    if assembly.materialization is None
                    else {
                        "max_entries": assembly.materialization.max_entries,
                        "max_bytes": assembly.materialization.max_bytes,
                        "max_workspace_bytes": assembly.materialization.max_workspace_bytes,
                    }
                ),
            }
        )
    elif isinstance(method, (SparseQR, SparseLU, SparseCholesky, SparseLDLT)):
        configuration["provider"] = method.provider
        if isinstance(method, SparseQR):
            configuration["reorder"] = method.reorder
        if isinstance(method, SparseLDLT):
            configuration["reordering"] = method.reordering
            configuration["memory_mode"] = method.memory_mode
            configuration["memory_policy"] = {
                "hybrid_device_limit_bytes": method.memory_policy.hybrid_device_limit_bytes,
                "host_limit_bytes": method.memory_policy.host_limit_bytes,
                "require_certified_bounds": method.memory_policy.require_certified_bounds,
            }
            configuration["execution"] = {
                "mode": method.execution.mode,
                "group": (
                    None
                    if method.execution.group is None
                    else method.execution.group.to_payload()
                ),
                "communication_library_path": method.execution.communication_library_path,
                "communication_library_sha256": method.execution.communication_library_sha256,
                "communication_build_identity": method.execution.communication_build_identity,
            }
            configuration["refinement_steps"] = method.refinement_steps
            configuration["factor_cache_capacity"] = method.factor_cache_capacity
    elif isinstance(method, IterativeRefinement):
        configuration.update(_refinement_configuration(method))
    return configuration


__all__ = ["LinearBackend", "LinearSolvePlan", "plan"]
