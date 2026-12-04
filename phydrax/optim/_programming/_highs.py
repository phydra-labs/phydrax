#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional HiGHS convex LP/QP/zero-nonneg conic and MILP adapters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any, TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from ...backends.highs import HiGHSPlan, prepare_highs, PreparedHiGHS
from ...linalg import AbstractSparseLinearOperator
from ._clarabel import _audit_result, _host_sparse_case
from ._cones import AbstractConvexCone, NonnegativeCone, ProductCone, ZeroCone
from ._mixed_integer import (
    MixedIntegerCandidate,
    MixedIntegerCertificate,
    MixedIntegerProgram,
    MixedIntegerProvenance,
    MixedIntegerResult,
    MixedIntegerStatus,
    MixedIntegerWork,
)
from ._mixed_integer_audit import audit_mixed_integer_candidate
from ._mixed_integer_policy import (
    AbstractMixedIntegerMethod,
    MixedIntegerMethodCapabilities,
)
from ._policy import ConvexSolvePolicy, HiGHSConvex
from ._problem import ConicProgram, LinearProgram
from ._quadratic import ConvexProgramResult


if TYPE_CHECKING:
    from ._mixed_integer_lifecycle import PreparedMixedIntegerProgram


@dataclass(frozen=True, slots=True)
class _PreparedHiGHSProgram:
    provider: PreparedHiGHS
    is_equality: np.ndarray


def _validate_highs_cone(cone: AbstractConvexCone, /) -> np.ndarray:
    blocks = cone.cones if isinstance(cone, ProductCone) else (cone,)
    slices = cone.slices if isinstance(cone, ProductCone) else (slice(0, cone.dimension),)
    is_equality = np.zeros(cone.dimension, dtype=np.bool_)
    for block, block_slice in zip(blocks, slices, strict=True):
        if isinstance(block, ZeroCone):
            is_equality[block_slice] = True
        elif isinstance(block, NonnegativeCone):
            is_equality[block_slice] = False
        else:
            raise ValueError(
                f"HiGHS does not support cone {type(block).__name__!r}; "
                "only ZeroCone and NonnegativeCone rows are admitted."
            )
    return is_equality


def _provider_plan(
    program: ConicProgram,
    policy: ConvexSolvePolicy,
    /,
) -> HiGHSPlan:
    method = policy.method
    if not isinstance(method, HiGHSConvex):
        raise TypeError("HiGHS adapter requires HiGHSConvex.")
    source = method.plan
    transformed_rows = (
        program.num_constraints
        + len(program.fixed_bound_indices)
        + len(program.lower_bound_indices)
        + len(program.upper_bound_indices)
    )
    audit_aggregation = transformed_rows + 1
    dtype_floor = float(np.finfo(np.dtype(program.linear.dtype)).eps)
    provider_floor = max(1e-10, dtype_floor)
    feasibility_tol = max(policy.termination.absolute / audit_aggregation, provider_floor)
    optimality_tol = max(
        min(
            policy.termination.absolute,
            policy.termination.relative
            if policy.termination.relative > 0.0
            else policy.termination.absolute,
        )
        / audit_aggregation,
        provider_floor,
    )
    return HiGHSPlan(
        max_iterations=policy.termination.maximum_steps,
        primal_feasibility_tolerance=feasibility_tol,
        dual_feasibility_tolerance=feasibility_tol,
        ipm_optimality_tolerance=optimality_tol,
        mip_abs_gap=source.mip_abs_gap,
        mip_rel_gap=source.mip_rel_gap,
        mip_max_nodes=source.mip_max_nodes,
        time_limit=source.time_limit,
        presolve=source.presolve,
        threads=source.threads,
        random_seed=source.random_seed,
        verbose=source.verbose,
    )


def prepare_highs_policy(
    program: ConicProgram,
    policy: ConvexSolvePolicy,
    /,
) -> _PreparedHiGHSProgram:
    """Prepare HiGHS settings and immutable zero/nonnegative row structure."""
    if not isinstance(program, ConicProgram):
        raise TypeError("program must be a ConicProgram.")
    is_equality = _validate_highs_cone(program.cone)
    capability = (
        "optimization.quadratic-program"
        if program.quadratic is not None or policy.regularization > 0.0
        else "optimization.linear-program"
    )
    prepared = prepare_highs(_provider_plan(program, policy), capability=capability)
    return _PreparedHiGHSProgram(prepared, is_equality)


def _status_token(status: object, /) -> str:
    return str(status).split(".")[-1].strip().lower()


def _configure_convex_highs(
    solver: Any,
    plan: HiGHSPlan,
    /,
    *,
    presolve_override: bool | None = None,
) -> None:
    presolve = plan.presolve if presolve_override is None else presolve_override
    solver.setOptionValue("output_flag", plan.verbose)
    solver.setOptionValue("presolve", "on" if presolve else "off")
    solver.setOptionValue("threads", plan.threads)
    solver.setOptionValue("random_seed", plan.random_seed)
    solver.setOptionValue(
        "primal_feasibility_tolerance", plan.primal_feasibility_tolerance
    )
    solver.setOptionValue("dual_feasibility_tolerance", plan.dual_feasibility_tolerance)
    solver.setOptionValue("ipm_optimality_tolerance", plan.ipm_optimality_tolerance)
    solver.setOptionValue("simplex_iteration_limit", plan.max_iterations)
    solver.setOptionValue("ipm_iteration_limit", plan.max_iterations)
    solver.setOptionValue("qp_iteration_limit", plan.max_iterations)
    if plan.time_limit is not None:
        solver.setOptionValue("time_limit", plan.time_limit)


def _convex_iteration_count(info: Any, /) -> int:
    simplex_iters = int(info.simplex_iteration_count)
    ipm_iters = int(info.ipm_iteration_count)
    try:
        qp_iters = int(info.qp_iteration_count)
    except AttributeError:
        qp_iters = 0
    return simplex_iters + ipm_iters + qp_iters


def _unpack_ray(raw: object, /) -> tuple[bool, np.ndarray]:
    if isinstance(raw, tuple):
        if len(raw) == 3:
            _, has_ray, values = raw
            return bool(has_ray), np.asarray(values, dtype=np.float64)
        if len(raw) == 2:
            has_ray, values = raw
            return bool(has_ray), np.asarray(values, dtype=np.float64)
    return False, np.empty(0, dtype=np.float64)


def _select_dual_ray(
    matrix: sp.csc_matrix,
    rhs: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    is_equality: np.ndarray,
    raw_ray: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lower_finite = np.isfinite(lower_bounds)
    upper_finite = np.isfinite(upper_bounds)
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for candidate in (-raw_ray, raw_ray):
        nonneg = candidate[~is_equality]
        if nonneg.size and float(np.min(nonneg)) < -1e-9:
            continue
        stationarity = np.asarray(matrix.T @ candidate, dtype=np.float64)
        lower_ray = np.where(lower_finite, np.maximum(stationarity, 0.0), 0.0)
        upper_ray = np.where(upper_finite, np.maximum(-stationarity, 0.0), 0.0)
        lower_term = np.where(lower_finite, lower_bounds, 0.0) * lower_ray
        upper_term = np.where(upper_finite, upper_bounds, 0.0) * upper_ray
        objective = float(
            np.dot(rhs, candidate) - np.sum(lower_term) + np.sum(upper_term)
        )
        if best is None or objective < best[0]:
            best = (objective, candidate, lower_ray, upper_ray)
    if best is not None:
        return best[1], best[2], best[3]
    fallback = -raw_ray
    stationarity = np.asarray(matrix.T @ fallback, dtype=np.float64)
    return (
        fallback,
        np.where(lower_finite, np.maximum(stationarity, 0.0), 0.0),
        np.where(upper_finite, np.maximum(-stationarity, 0.0), 0.0),
    )


def _select_primal_ray(linear: np.ndarray, raw_ray: np.ndarray, /) -> np.ndarray:
    if float(np.dot(linear, raw_ray)) > 0.0:
        return -raw_ray
    return raw_ray


def _populate_csc(target: Any, matrix: sp.csc_matrix, matrix_format: Any, /) -> None:
    target.format_ = matrix_format
    target.start_ = np.asarray(matrix.indptr, dtype=np.int32)
    target.index_ = np.asarray(matrix.indices, dtype=np.int32)
    target.value_ = np.asarray(matrix.data, dtype=np.float64)


def _host_quadratic_cases(
    program: ConicProgram, regularization: float, count: int, /
) -> tuple[tuple[sp.csr_matrix, ...], bool]:
    has_quadratic = program.quadratic is not None or regularization > 0.0
    if program.quadratic is None:
        quadratic = tuple(
            sp.csr_matrix(
                (program.num_variables, program.num_variables), dtype=np.float64
            )
            for _ in range(count)
        )
    elif isinstance(program.quadratic, AbstractSparseLinearOperator):
        quadratic = tuple(
            _host_sparse_case(program.quadratic, index, count) for index in range(count)
        )
    else:
        dense = np.asarray(program.quadratic, dtype=np.float64).reshape(
            (count, program.num_variables, program.num_variables)
        )
        quadratic = tuple(sp.csr_matrix(value, dtype=np.float64) for value in dense)
    if regularization > 0.0:
        shift = regularization * sp.eye(
            program.num_variables, dtype=np.float64, format="csr"
        )
        quadratic = tuple(value + shift for value in quadratic)
    return quadratic, has_quadratic


def _host_constraint_case(
    program: ConicProgram, batch_index: int, count: int, /
) -> sp.csc_matrix:
    if isinstance(program.constraint_matrix, AbstractSparseLinearOperator):
        return _host_sparse_case(program.constraint_matrix, batch_index, count).tocsc()
    dense = np.asarray(program.constraint_matrix, dtype=np.float64).reshape(
        (count, program.num_constraints, program.num_variables)
    )[batch_index]
    return sp.csc_matrix(dense, dtype=np.float64)


def _solve_single_convex_case(
    prepared: PreparedHiGHS,
    *,
    linear: np.ndarray,
    quadratic: sp.csr_matrix,
    has_quadratic: bool,
    matrix: sp.csc_matrix,
    rhs: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    is_equality: np.ndarray,
    max_iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, int]:
    num_variables = linear.shape[0]
    num_constraints = rhs.shape[0]
    module = prepared.module
    solver = module.Highs()
    _configure_convex_highs(solver, prepared.plan)
    infinity = float(solver.getInfinity())
    model = module.HighsModel()
    lp = model.lp_
    lp.num_col_ = num_variables
    lp.num_row_ = num_constraints
    lp.sense_ = module.ObjSense.kMinimize
    lp.col_cost_ = np.asarray(linear, dtype=np.float64)
    lp.col_lower_ = np.where(np.isfinite(lower_bounds), lower_bounds, -infinity)
    lp.col_upper_ = np.where(np.isfinite(upper_bounds), upper_bounds, infinity)
    lp.row_lower_ = np.where(is_equality, rhs, -infinity)
    lp.row_upper_ = np.asarray(rhs, dtype=np.float64)
    _populate_csc(lp.a_matrix_, matrix, module.MatrixFormat.kColwise)
    if has_quadratic:
        hessian_tril = sp.tril(quadratic).tocsc()
        model.hessian_.dim_ = num_variables
        _populate_csc(
            model.hessian_,
            hessian_tril,
            module.HessianFormat.kTriangular,
        )
    solver.passModel(model)
    solver.run()
    token = _status_token(solver.getModelStatus())
    info = solver.getInfo()
    raw_iterations = _convex_iteration_count(info)
    if token == "kunboundedorinfeasible" and prepared.plan.presolve:
        fallback_solver = module.Highs()
        _configure_convex_highs(fallback_solver, prepared.plan, presolve_override=False)
        fallback_solver.passModel(model)
        fallback_solver.run()
        solver = fallback_solver
        token = _status_token(solver.getModelStatus())
        info = solver.getInfo()
        raw_iterations += _convex_iteration_count(info)
    iterations = min(max(raw_iterations, 0), max_iterations)

    if token in ("kinfeasible", "kunboundedorinfeasible"):
        has_ray, raw_ray = _unpack_ray(solver.getDualRay())
        if has_ray and raw_ray.shape == (num_constraints,):
            dual, lower_dual, upper_dual = _select_dual_ray(
                matrix, rhs, lower_bounds, upper_bounds, is_equality, raw_ray
            )
            return (
                np.zeros(num_variables, dtype=np.float64),
                np.zeros(num_constraints, dtype=np.float64),
                dual,
                lower_dual,
                upper_dual,
                False,
                iterations,
            )

    if token in ("kunbounded", "kunboundedorinfeasible"):
        has_ray, raw_ray = _unpack_ray(solver.getPrimalRay())
        if has_ray and raw_ray.shape == (num_variables,):
            primal_ray = _select_primal_ray(linear, raw_ray)
            return (
                primal_ray,
                np.zeros(num_constraints, dtype=np.float64),
                np.zeros(num_constraints, dtype=np.float64),
                np.zeros(num_variables, dtype=np.float64),
                np.zeros(num_variables, dtype=np.float64),
                False,
                iterations,
            )

    solution = solver.getSolution()
    col_value = np.asarray(solution.col_value, dtype=np.float64)
    row_dual = np.asarray(solution.row_dual, dtype=np.float64)
    col_dual = np.asarray(solution.col_dual, dtype=np.float64)
    shift = None
    solver_rhs = rhs
    if (
        has_quadratic
        and token == "koptimal"
        and solution.value_valid
        and solution.dual_valid
        and iterations < max_iterations
    ):
        shifted_linear = linear + quadratic @ col_value
        stationarity = shifted_linear - matrix.T @ row_dual
        stationarity -= col_dual
        if np.max(np.abs(stationarity)) > prepared.plan.dual_feasibility_tolerance:
            # Keep HiGHS's diagonal stabilization, which is needed for singular
            # QPs, but center it on the first solution rather than the origin.
            time_limit = prepared.plan.time_limit
            remaining_time = (
                None if time_limit is None else time_limit - float(solver.getRunTime())
            )
            if remaining_time is None or remaining_time > 0.0:
                shifted_solver = module.Highs()
                _configure_convex_highs(shifted_solver, prepared.plan)
                shifted_solver.setOptionValue(
                    "qp_iteration_limit", max_iterations - iterations
                )
                if remaining_time is not None:
                    shifted_solver.setOptionValue("time_limit", remaining_time)
                shifted_rhs = rhs - matrix @ col_value
                lp.col_cost_ = shifted_linear
                lp.col_lower_ = lower_bounds - col_value
                lp.col_upper_ = upper_bounds - col_value
                lp.row_lower_ = np.where(is_equality, shifted_rhs, -infinity)
                lp.row_upper_ = shifted_rhs
                shifted_solver.passModel(model)
                shifted_solver.run()
                refinement_iterations = _convex_iteration_count(shifted_solver.getInfo())
                iterations = min(
                    iterations + max(refinement_iterations, 0), max_iterations
                )
                if _status_token(shifted_solver.getModelStatus()) == "koptimal":
                    refined = shifted_solver.getSolution()
                    if refined.value_valid and refined.dual_valid:
                        solution = refined
                        shift = col_value
                        col_value = np.asarray(refined.col_value, dtype=np.float64)
                        row_dual = np.asarray(refined.row_dual, dtype=np.float64)
                        col_dual = np.asarray(refined.col_dual, dtype=np.float64)
                        solver_rhs = shifted_rhs
    row_value = np.asarray(solution.row_value, dtype=np.float64)
    primal = (
        col_value
        if solution.value_valid and col_value.shape == (num_variables,)
        else np.full(num_variables, np.nan, dtype=np.float64)
    )
    if shift is not None:
        primal = primal + shift
    slack = (
        solver_rhs - row_value
        if row_value.shape == (num_constraints,)
        else rhs - np.asarray(matrix @ primal, dtype=np.float64)
    )
    dual = (
        -row_dual
        if solution.dual_valid and row_dual.shape == (num_constraints,)
        else np.full(num_constraints, np.nan, dtype=np.float64)
    )
    if solution.dual_valid and col_dual.shape == (num_variables,):
        lower_dual = np.maximum(col_dual, 0.0)
        upper_dual = np.maximum(-col_dual, 0.0)
    else:
        lower_dual = np.full(num_variables, np.nan, dtype=np.float64)
        upper_dual = lower_dual
    return (
        primal,
        slack,
        dual,
        lower_dual,
        upper_dual,
        token == "koptimal" and bool(solution.value_valid and solution.dual_valid),
        iterations,
    )


def solve_highs_program(
    program: ConicProgram,
    policy: ConvexSolvePolicy,
    /,
    *,
    prepared_backend: _PreparedHiGHSProgram | None = None,
) -> ConvexProgramResult:
    """Solve an LP, convex QP, or zero/nonneg conic program via HiGHS and audit."""
    if not isinstance(program, ConicProgram):
        raise TypeError("program must be a ConicProgram.")
    selected = (
        prepare_highs_policy(program, policy)
        if prepared_backend is None
        else prepared_backend
    )
    if not isinstance(selected, _PreparedHiGHSProgram):
        raise TypeError("prepared_backend must be prepared HiGHS program state or None.")
    expected_plan = _provider_plan(program, policy)
    if selected.provider.plan.plan_id != expected_plan.plan_id:
        raise ValueError("Prepared HiGHS state does not match the solve policy.")
    prepared = selected.provider
    is_equality = selected.is_equality
    count = math.prod(program.batch_shape) if program.batch_shape else 1
    linear = np.asarray(program.linear, dtype=np.float64).reshape(
        (count, program.num_variables)
    )
    rhs_all = np.asarray(program.constraint_rhs, dtype=np.float64).reshape(
        (count, program.num_constraints)
    )
    lower_all = np.asarray(program.lower_bounds, dtype=np.float64).reshape(
        (count, program.num_variables)
    )
    upper_all = np.asarray(program.upper_bounds, dtype=np.float64).reshape(
        (count, program.num_variables)
    )
    quadratic_cases, has_quadratic = _host_quadratic_cases(
        program, policy.regularization, count
    )

    primal_values: list[np.ndarray] = []
    slack_values: list[np.ndarray] = []
    dual_values: list[np.ndarray] = []
    lower_values: list[np.ndarray] = []
    upper_values: list[np.ndarray] = []
    solved_values: list[bool] = []
    iteration_values: list[int] = []
    input_finite_values: list[bool] = []

    for index in range(count):
        matrix = _host_constraint_case(program, index, count)
        rhs = rhs_all[index]
        input_finite = bool(
            np.all(np.isfinite(quadratic_cases[index].data))
            and np.all(np.isfinite(linear[index]))
            and np.all(np.isfinite(matrix.data))
            and np.all(np.isfinite(rhs))
            and not np.any(np.isnan(lower_all[index]))
            and not np.any(np.isnan(upper_all[index]))
        )
        input_finite_values.append(input_finite)
        if not input_finite:
            primal_values.append(np.full(program.num_variables, np.nan, dtype=np.float64))
            slack_values.append(
                np.full(program.num_constraints, np.nan, dtype=np.float64)
            )
            dual_values.append(np.full(program.num_constraints, np.nan, dtype=np.float64))
            lower_values.append(np.full(program.num_variables, np.nan, dtype=np.float64))
            upper_values.append(np.full(program.num_variables, np.nan, dtype=np.float64))
            solved_values.append(False)
            iteration_values.append(0)
            continue
        primal_i, slack_i, dual_i, lower_i, upper_i, solved_i, iters_i = (
            _solve_single_convex_case(
                prepared,
                linear=linear[index],
                quadratic=quadratic_cases[index],
                has_quadratic=has_quadratic,
                matrix=matrix,
                rhs=rhs,
                lower_bounds=lower_all[index],
                upper_bounds=upper_all[index],
                is_equality=is_equality,
                max_iterations=policy.termination.maximum_steps,
            )
        )
        primal_values.append(primal_i)
        slack_values.append(slack_i)
        dual_values.append(dual_i)
        lower_values.append(lower_i)
        upper_values.append(upper_i)
        solved_values.append(solved_i)
        iteration_values.append(iters_i)

    shape = program.batch_shape
    dtype = program.linear.dtype
    return _audit_result(
        program,
        jnp.asarray(np.stack(primal_values), dtype=dtype).reshape(
            shape + (program.num_variables,)
        ),
        jnp.asarray(np.stack(slack_values), dtype=dtype).reshape(
            shape + (program.num_constraints,)
        ),
        jnp.asarray(np.stack(dual_values), dtype=dtype).reshape(
            shape + (program.num_constraints,)
        ),
        jnp.asarray(np.stack(lower_values), dtype=dtype).reshape(
            shape + (program.num_variables,)
        ),
        jnp.asarray(np.stack(upper_values), dtype=dtype).reshape(
            shape + (program.num_variables,)
        ),
        jnp.asarray(solved_values, dtype=jnp.bool_).reshape(shape),
        jnp.asarray(iteration_values, dtype=jnp.int32).reshape(shape),
        policy,
        prepared.backend_version,
        backend="highs",
        input_finite=jnp.asarray(input_finite_values, dtype=jnp.bool_).reshape(shape),
    )


class HiGHSMixedInteger(AbstractMixedIntegerMethod):
    """Optional HiGHS MILP execution with provider-qualified global bounds."""

    plan: HiGHSPlan

    def __init__(
        self,
        plan: HiGHSPlan | None = None,
        /,
        *,
        mip_max_nodes: int = 100_000,
        time_limit: float | None = None,
        mip_abs_gap: float = 0.0,
        mip_rel_gap: float = 0.0,
        presolve: bool = True,
        threads: int = 1,
        random_seed: int = 0,
        verbose: bool = False,
    ) -> None:
        if plan is not None:
            if not isinstance(plan, HiGHSPlan):
                raise TypeError("plan must be a HiGHSPlan or None.")
            self.plan = plan
        else:
            self.plan = HiGHSPlan(
                mip_max_nodes=mip_max_nodes,
                time_limit=time_limit,
                mip_abs_gap=mip_abs_gap,
                mip_rel_gap=mip_rel_gap,
                presolve=presolve,
                threads=threads,
                random_seed=random_seed,
                verbose=verbose,
            )

    @property
    def method_id(self) -> str:
        return "highs-mixed-integer-linear"

    @property
    def backend(self) -> str:
        return "highs"

    @property
    def capabilities(self) -> MixedIntegerMethodCapabilities:
        return MixedIntegerMethodCapabilities(
            linear_program=True,
            quadratic_program=False,
            conic_program=False,
            warm_start=False,
            incumbent_start=True,
            partial_start=False,
            solution_pool=False,
            global_cuts=False,
            lazy_constraints=False,
            incremental_rows=False,
            prepared_refresh=False,
            infeasibility_certificates=False,
            independent_global_bound=False,
            exact_arithmetic=False,
            deterministic=self.plan.threads == 1,
        )

    @property
    def configuration(self) -> tuple[tuple[str, str], ...]:
        return (("highs_plan", self.plan.plan_id),)


@dataclass(slots=True)
class _HiGHSMixedIntegerState:
    prepared: PreparedHiGHS


def prepare_highs_mixed_integer(
    program: MixedIntegerProgram,
    method: HiGHSMixedInteger,
    /,
) -> _HiGHSMixedIntegerState:
    """Prepare HiGHS for a mixed-integer linear program."""
    if not isinstance(program.relaxation, LinearProgram):
        raise TypeError("HiGHSMixedInteger supports LinearProgram only.")
    return _HiGHSMixedIntegerState(
        prepare_highs(
            method.plan,
            capability="optimization.mixed-integer-linear-program",
        )
    )


def _configure_mip_highs(
    solver: Any,
    plan: HiGHSPlan,
    /,
    *,
    presolve_override: bool | None = None,
) -> None:
    presolve = plan.presolve if presolve_override is None else presolve_override
    solver.setOptionValue("output_flag", plan.verbose)
    solver.setOptionValue("presolve", "on" if presolve else "off")
    solver.setOptionValue("threads", plan.threads)
    solver.setOptionValue("random_seed", plan.random_seed)
    solver.setOptionValue("mip_abs_gap", plan.mip_abs_gap)
    solver.setOptionValue("mip_rel_gap", plan.mip_rel_gap)
    solver.setOptionValue("mip_max_nodes", plan.mip_max_nodes)
    if plan.time_limit is not None:
        solver.setOptionValue("time_limit", plan.time_limit)


def _mip_provider_status(status: object, /) -> MixedIntegerStatus:
    token = _status_token(status)
    if token == "koptimal":
        return MixedIntegerStatus.OPTIMAL
    if token == "kinfeasible":
        return MixedIntegerStatus.INFEASIBLE
    if token == "kunbounded":
        return MixedIntegerStatus.UNBOUNDED
    if token == "kunboundedorinfeasible":
        return MixedIntegerStatus.BACKEND_FAILURE
    if token in ("kobjectivebound", "kobjectivetarget"):
        return MixedIntegerStatus.GAP_REACHED
    if token in (
        "ktimelimit",
        "kiterationlimit",
        "ksolutionlimit",
        "kinterrupt",
        "kmemorylimit",
    ):
        return MixedIntegerStatus.WORK_LIMIT
    return MixedIntegerStatus.BACKEND_FAILURE


def _build_mip_lp(
    module: ModuleType,
    program: MixedIntegerProgram,
    relaxation: LinearProgram,
    infinity: float,
    /,
) -> Any:
    lp = module.HighsLp()
    num_variables = relaxation.num_variables
    num_equalities = relaxation.num_equalities
    num_inequalities = relaxation.num_inequalities
    lp.num_col_ = num_variables
    lp.num_row_ = num_equalities + num_inequalities
    lp.sense_ = module.ObjSense.kMinimize
    lp.col_cost_ = np.asarray(relaxation.linear, dtype=np.float64)

    integer = set(program.integer_indices)
    binary = set(program.binary_indices)
    lower = np.asarray(relaxation.lower_bounds, dtype=np.float64).copy()
    upper = np.asarray(relaxation.upper_bounds, dtype=np.float64).copy()
    var_types = []
    for index in range(num_variables):
        if index in binary:
            lower[index] = max(lower[index], 0.0) if np.isfinite(lower[index]) else 0.0
            upper[index] = min(upper[index], 1.0) if np.isfinite(upper[index]) else 1.0
            var_types.append(module.HighsVarType.kInteger)
        elif index in integer:
            var_types.append(module.HighsVarType.kInteger)
        else:
            var_types.append(module.HighsVarType.kContinuous)
    lp.col_lower_ = np.where(np.isfinite(lower), lower, -infinity)
    lp.col_upper_ = np.where(np.isfinite(upper), upper, infinity)
    lp.integrality_ = var_types

    eq_matrix = np.asarray(relaxation.equality_matrix, dtype=np.float64)
    eq_rhs = np.asarray(relaxation.equality_rhs, dtype=np.float64)
    ineq_matrix = np.asarray(relaxation.inequality_matrix, dtype=np.float64)
    ineq_rhs = np.asarray(relaxation.inequality_rhs, dtype=np.float64)
    stacked = np.concatenate((eq_matrix, ineq_matrix), axis=0)
    lp.row_lower_ = np.concatenate(
        (eq_rhs, np.full(num_inequalities, -infinity, dtype=np.float64))
    )
    lp.row_upper_ = np.concatenate((eq_rhs, ineq_rhs))
    _populate_csc(
        lp.a_matrix_,
        sp.csc_matrix(stacked, dtype=np.float64),
        module.MatrixFormat.kColwise,
    )
    return lp


def solve_highs_mixed_integer(
    prepared: PreparedMixedIntegerProgram,
    candidates: tuple[MixedIntegerCandidate, ...],
    /,
) -> MixedIntegerResult:
    """Solve a prepared MILP via HiGHS and independently audit its incumbent."""
    from ._mixed_integer_lifecycle import PreparedMixedIntegerProgram

    if not isinstance(prepared, PreparedMixedIntegerProgram):
        raise TypeError("prepared must be a PreparedMixedIntegerProgram.")
    method = prepared.plan.policy.method
    if not isinstance(method, HiGHSMixedInteger):
        raise TypeError("Prepared policy is not HiGHSMixedInteger.")
    state = prepared.template.method_state
    if not isinstance(state, _HiGHSMixedIntegerState):
        raise TypeError("Prepared HiGHS state is invalid.")
    program = prepared.program
    relaxation = program.relaxation
    if not isinstance(relaxation, LinearProgram):
        raise TypeError("HiGHSMixedInteger supports LinearProgram only.")

    module = state.prepared.module
    solver = module.Highs()
    _configure_mip_highs(solver, method.plan)
    infinity = float(solver.getInfinity())
    lp = _build_mip_lp(module, program, relaxation, infinity)
    solver.passModel(lp)

    audited_count = 0
    accepted_count = 0
    best_start: tuple[float, np.ndarray] | None = None
    for candidate in candidates:
        candidate_audit = audit_mixed_integer_candidate(
            program,
            candidate,
            prepared.plan.policy.certification,
        )
        audited_count += 1
        if not bool(np.asarray(candidate_audit.valid)):
            continue
        accepted_count += 1
        candidate_obj = float(np.asarray(candidate_audit.objective))
        candidate_primal = np.asarray(candidate_audit.primal, dtype=np.float64)
        if best_start is None or candidate_obj < best_start[0]:
            best_start = (candidate_obj, candidate_primal)
    if best_start is not None:
        start = module.HighsSolution()
        start.col_value = best_start[1].tolist()
        start.value_valid = True
        solver.setSolution(start)

    solver.run()
    raw_status = solver.getModelStatus()
    if _status_token(raw_status) == "kunboundedorinfeasible" and method.plan.presolve:
        fallback_solver = module.Highs()
        _configure_mip_highs(fallback_solver, method.plan, presolve_override=False)
        fallback_solver.passModel(lp)
        if best_start is not None:
            fallback_start = module.HighsSolution()
            fallback_start.col_value = best_start[1].tolist()
            fallback_start.value_valid = True
            fallback_solver.setSolution(fallback_start)
        fallback_solver.run()
        solver = fallback_solver
        raw_status = solver.getModelStatus()
    status = _mip_provider_status(raw_status)
    solution = solver.getSolution()
    info = solver.getInfo()
    provider_objective = float(info.objective_function_value)
    col_value = np.asarray(solution.col_value, dtype=np.float64)
    has_solution = bool(
        col_value.shape == (relaxation.num_variables,)
        and np.all(np.isfinite(col_value))
        and bool(solution.value_valid)
        and abs(provider_objective) <= np.finfo(np.dtype(relaxation.linear.dtype)).max
    )
    audit = None
    if has_solution:
        primal = jnp.asarray(col_value, dtype=relaxation.linear.dtype)
        reported = MixedIntegerCandidate(
            primal,
            reported_objective=provider_objective,
            source_kind="highs-solution",
            source_id=prepared.binding_id,
        )
        audit = audit_mixed_integer_candidate(
            program,
            reported,
            prepared.plan.policy.certification,
        )
        audited_count += 1
        accepted_count += int(bool(np.asarray(audit.valid)))
        if not bool(np.asarray(audit.valid)):
            audit = None

    lower_bound = float(info.mip_dual_bound)
    if status == MixedIntegerStatus.OPTIMAL:
        if audit is None:
            status = MixedIntegerStatus.CERTIFICATION_FAILURE
        elif provider_objective > lower_bound and (
            method.plan.mip_abs_gap > 0.0 or method.plan.mip_rel_gap > 0.0
        ):
            # HiGHS also uses kOptimal when its configured gap is met.
            status = MixedIntegerStatus.GAP_REACHED
    explored_nodes = max(int(info.mip_node_count), 0)
    objective = float("inf") if audit is None else float(np.asarray(audit.objective))
    if np.isfinite(objective) and np.isfinite(lower_bound):
        lower_bound = min(lower_bound, objective)
        absolute_gap = objective - lower_bound
        relative_gap = absolute_gap / max(abs(objective), 1.0)
    else:
        absolute_gap = float("inf")
        relative_gap = float("inf")
    provider_complete = status in (
        MixedIntegerStatus.OPTIMAL,
        MixedIntegerStatus.INFEASIBLE,
        MixedIntegerStatus.UNBOUNDED,
    )
    certificate = MixedIntegerCertificate(
        candidate_audit=audit,
        infeasibility_certified=jnp.asarray(False, dtype=jnp.bool_),
        global_bound_certified=jnp.asarray(False, dtype=jnp.bool_),
        search_complete=jnp.asarray(provider_complete, dtype=jnp.bool_),
        optimality_certified=jnp.asarray(False, dtype=jnp.bool_),
        provider_solved=jnp.asarray(
            status == MixedIntegerStatus.OPTIMAL, dtype=jnp.bool_
        ),
        proof_kind="provider-reported",
    )
    work = MixedIntegerWork(
        jnp.asarray(explored_nodes, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(audited_count, dtype=jnp.int32),
        jnp.asarray(accepted_count, dtype=jnp.int32),
    )
    provenance = MixedIntegerProvenance(
        program.program_id,
        program.structure_id,
        prepared.plan.policy.policy_id,
        method.method_id,
        method.backend,
        prepared.binding_id,
        prepared.numeric_version,
    )
    scalar_dtype = relaxation.linear.dtype
    primal_out = (
        jnp.full(
            (relaxation.num_variables,),
            jnp.nan,
            dtype=scalar_dtype,
        )
        if audit is None
        else audit.primal
    )
    return MixedIntegerResult(
        primal_out,
        jnp.asarray(objective, dtype=scalar_dtype),
        jnp.asarray(lower_bound, dtype=scalar_dtype),
        jnp.asarray(absolute_gap, dtype=scalar_dtype),
        jnp.asarray(relative_gap, dtype=scalar_dtype),
        jnp.asarray(int(status), dtype=jnp.int32),
        certificate,
        work,
        provenance,
        None,
        None,
    )


__all__ = [
    "HiGHSMixedInteger",
    "prepare_highs_mixed_integer",
    "prepare_highs_policy",
    "solve_highs_mixed_integer",
    "solve_highs_program",
]
